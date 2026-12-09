"""Train Lyra v2.

  python train.py --data processed_v2 --size small            # CPU
  python train.py --data processed_v2 --size base --epochs 80 # GPU (Colab/Kaggle is fine)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from lyra.data import CropSampler, load_split, split_train_val
from lyra.decode import decode_notes
from lyra.ema import EMA
from lyra.features import N_KEYS, BINS_PER_SEMITONE
from lyra.infer import pick_device, predict_probs
from lyra.metrics import evaluate_notes, frame_prf
from lyra.model import build_model, count_params


# ------------------------------------------------------------ augmentation
def augment(x, frame, onset, p_pitch=0.5, max_shift=3):
    """GPU-side augmentation on a batch: gain, noise, pitch shift (CQT roll), masking."""
    B, T, Fq = x.shape
    dev = x.device
    # random gain (loudness) -- shifts the dB range, then clips like real audio would
    gain = (torch.rand(B, 1, 1, device=dev) * 18 - 12) / 80.0
    x = (x + gain).clamp(0, 1)
    x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
    # pitch shift by whole semitones: roll CQT bins and label columns together
    for b in range(B):
        if np.random.rand() < p_pitch:
            s = int(np.random.randint(-max_shift, max_shift + 1))
            if s == 0:
                continue
            x[b] = torch.roll(x[b], s * BINS_PER_SEMITONE, dims=1)
            frame[b] = torch.roll(frame[b], s, dims=1)
            onset[b] = torch.roll(onset[b], s, dims=1)
            if s > 0:
                x[b, :, :s * BINS_PER_SEMITONE] = 0; frame[b, :, :s] = 0; onset[b, :, :s] = 0
            else:
                x[b, :, s * BINS_PER_SEMITONE:] = 0; frame[b, :, s:] = 0; onset[b, :, s:] = 0
    # SpecAugment-style masks (inputs only; targets unchanged)
    for b in range(B):
        if np.random.rand() < 0.5:
            w = np.random.randint(3, 16); f0 = np.random.randint(0, Fq - w)
            x[b, :, f0:f0 + w] = 0
        if np.random.rand() < 0.3:
            w = np.random.randint(2, 12); t0 = np.random.randint(0, max(1, T - w))
            x[b, t0:t0 + w, :] = 0
    return x, frame, onset


# ------------------------------------------------------------------ eval
def collect_probs(model, items, device):
    return [predict_probs(model, it["spec"], device) for it in items]


def score(items, probs, on_thr, fr_thr):
    ests = [decode_notes(o, f, on_thr, fr_thr) for o, f in probs]
    res = evaluate_notes([it["notes"] for it in items], ests)
    pred = np.concatenate([f > fr_thr for _, f in probs]); ref = np.concatenate([it["frame"] for it in items])
    res["frame"] = frame_prf(pred, ref)
    return res


def tune_thresholds(items, probs):
    best = (-1, 0.5, 0.5)
    for on in (0.3, 0.4, 0.5, 0.6, 0.7):
        for fr in (0.3, 0.4, 0.5, 0.6):
            r = score(items, probs, on, fr)
            obj = 0.5 * (r["note_onset"]["f1"] + r["note_onset_offset"]["f1"])
            if obj > best[0]:
                best = (obj, on, fr)
    return best[1], best[2]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="processed_v2")
    ap.add_argument("--out", default="runs/lyra")
    ap.add_argument("--size", default="small", choices=["small", "base", "large"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=400, help="frames per training crop (~9 s)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--epoch-mult", type=float, default=2.0, help="crops per epoch = mult * data/crop")
    ap.add_argument("--onset-pos-weight", type=float, default=6.0)
    ap.add_argument("--frame-pos-weight", type=float, default=2.0)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)

    items = load_split(os.path.join(a.data, "train"))
    train_items, val_items = split_train_val(items, a.val_frac, a.seed)
    print(f"device={dev}  train files={len(train_items)}  val files={len(val_items)}")
    sampler = CropSampler(train_items, a.crop, a.batch, a.seed)
    steps = sampler.steps_per_epoch(a.epoch_mult)

    model = build_model(a.size).to(dev)
    print(f"model={a.size}  params={count_params(model):,}  steps/epoch={steps}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.15)
    ema = EMA(model, decay=0.995)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    pw_on = torch.tensor(a.onset_pos_weight, device=dev); pw_fr = torch.tensor(a.frame_pos_weight, device=dev)

    history, best, bad = [], -1.0, 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for _ in range(steps):
            X, Fr, On = (torch.from_numpy(v).to(dev) for v in sampler.sample())
            if not a.no_augment:
                X, Fr, On = augment(X, Fr, On)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(X)
            lo = F.binary_cross_entropy_with_logits(out["onset"].float(), On, pos_weight=pw_on)
            lf = F.binary_cross_entropy_with_logits(out["frame"].float(), Fr, pos_weight=pw_fr)
            loss = lo + lf
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            tot += loss.item()
        # validate the EMA weights (these are what we ship)
        probs = collect_probs(ema.module, val_items, dev)
        r = score(val_items, probs, 0.5, 0.5)
        f_on = r["note_onset"]["f1"]
        history.append(dict(epoch=ep, loss=tot / steps, val_note_onset_f1=f_on,
                            val_note_onset_offset_f1=r["note_onset_offset"]["f1"],
                            val_frame_f1=r["frame"]["f1"]))
        print(f"ep {ep:3d}/{a.epochs}  loss {tot/steps:.4f}  val note-onset F1 {f_on:.3f}  "
              f"note+offset F1 {r['note_onset_offset']['f1']:.3f}  frame F1 {r['frame']['f1']:.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.save(dict(model=ema.module.state_dict(), size=a.size, epoch=ep,
                        thresholds=dict(onset=0.5, frame=0.5)), os.path.join(a.out, "last.pt"))
        score_now = f_on + 0.1 * r['frame']['f1']   # frame F1 breaks ties while note F1 is still ~0
        if score_now > best:
            best, bad = score_now, 0
            torch.save(dict(model=ema.module.state_dict(), size=a.size, epoch=ep,
                            thresholds=dict(onset=0.5, frame=0.5)), os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break
        json.dump(history, open(os.path.join(a.out, "history.json"), "w"), indent=1)

    # ---- tune decoding thresholds on validation data, then test ONCE
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev, weights_only=False)
    model = build_model(ck["size"]).to(dev); model.load_state_dict(ck["model"])
    on_thr, fr_thr = tune_thresholds(val_items, collect_probs(model, val_items, dev))
    ck["thresholds"] = dict(onset=on_thr, frame=fr_thr)
    torch.save(ck, os.path.join(a.out, "best.pt"))
    print(f"\ntuned thresholds on validation: onset={on_thr} frame={fr_thr}")
    results = dict(best_epoch=ck["epoch"], thresholds=ck["thresholds"], params=count_params(model))
    test_dir = os.path.join(a.data, "test")
    if os.path.isdir(test_dir):
        test_items = load_split(test_dir)
        results["test"] = score(test_items, collect_probs(model, test_items, dev), on_thr, fr_thr)
        t = results["test"]
        print("TEST  note-onset F1 {:.3f} (P {:.3f} R {:.3f}) | note+offset F1 {:.3f} | frame F1 {:.3f}".format(
            t["note_onset"]["f1"], t["note_onset"]["precision"], t["note_onset"]["recall"],
            t["note_onset_offset"]["f1"], t["frame"]["f1"]))
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
