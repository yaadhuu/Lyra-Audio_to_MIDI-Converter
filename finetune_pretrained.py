"""Fine-tune the MAESTRO-pretrained piano model on OMAPS.

  python finetune_pretrained.py --data data/OMAPS --out runs/finetune

The checkpoint and the decoding thresholds are chosen on a validation split of
the OMAPS training files. Epoch 0 (the untouched pretrained model) is a
candidate too, so fine-tuning can only be kept if it actually helps. The test
split is scored once, at the end.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from lyra.data import split_train_val
from lyra.infer import pick_device
from lyra.pretrained import (DEFAULT_CKPT, FPS, SR, load_items, load_note_model,
                             make_targets, note_loss, predict, score, tune_thresholds)


def sample_batch(items, p, batch, rng, seg):
    n_frames = seg * FPS // SR + 1
    X = np.zeros((batch, seg), np.float32)
    on = np.zeros((batch, n_frames, 88), np.float32); off = np.zeros_like(on); fr = np.zeros_like(on)
    for b in range(batch):
        it = items[rng.choice(len(items), p=p)]
        n = len(it["audio"])
        s = 0 if n <= seg else rng.randint(0, n - seg + 1)
        crop = it["audio"][s:s + seg]
        X[b, :len(crop)] = crop * rng.uniform(0.5, 1.2)    # gain augmentation
        on[b], off[b], fr[b] = make_targets(it["notes"], s / SR, n_frames)
    return X, on, off, fr


def freeze_batchnorm(model):
    """Keep the MAESTRO BatchNorm statistics; small fine-tuning batches would skew them."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/OMAPS")
    ap.add_argument("--out", default="runs/finetune")
    ap.add_argument("--init", default=DEFAULT_CKPT, help='checkpoint to start from ("scratch" for tests)')
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop-seconds", type=float, default=10.0, help="training crop length; lower it if memory runs out")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epoch-mult", type=float, default=1.0, help="crops per epoch = mult * train seconds / 10")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    dev = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)

    train, val = split_train_val(load_items(a.data, "train"), a.val_frac, a.seed)
    lens = np.array([len(it["audio"]) for it in train], np.float64)
    p = lens / lens.sum()
    seg = int(a.crop_seconds * SR)
    steps = max(1, math.ceil(a.epoch_mult * lens.sum() / seg / a.batch))
    print(f"device={dev}  train={len(train)}  val={len(val)}  steps/epoch={steps}")

    model, _ = load_note_model(a.init, dev)
    for q in model.velocity_model.parameters():     # OMAPS has no velocity labels
        q.requires_grad_(False)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps)
    # fp32 on purpose: under fp16 autocast the model's log-mel front end overflows,
    # the sigmoid outputs become NaN and the BCE kernel asserts on CUDA.

    def validate():
        return score(val, [predict(model, it["audio"], dev) for it in val])["note_onset"]["f1"]

    def save(epoch, thresholds=None):
        torch.save(dict(model=model.state_dict(), epoch=epoch, thresholds=thresholds),
                   os.path.join(a.out, "best.pth"))

    best = validate()
    history = [dict(epoch=0, loss=None, val_note_onset_f1=best)]
    print(f"ep   0  (pretrained, no fine-tuning)  val note-onset F1 {best:.4f}")
    save(0)
    for ep in range(1, a.epochs + 1):
        model.train(); freeze_batchnorm(model)
        t0, tot, skipped = time.time(), 0.0, 0
        for _ in range(steps):
            X, on, off, fr = (torch.from_numpy(v).to(dev) for v in sample_batch(train, p, a.batch, rng, seg))
            out = model(X)
            loss = note_loss(out, on, off, fr)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1; sched.step(); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        f = validate()
        history.append(dict(epoch=ep, loss=tot / max(1, steps - skipped), val_note_onset_f1=f))
        print(f"ep {ep:3d}  loss {tot / max(1, steps - skipped):.4f}  val note-onset F1 {f:.4f}  "
              f"skipped {skipped}  ({time.time() - t0:.0f}s)", flush=True)
        if f > best:
            best = f
            save(ep)
        json.dump(history, open(os.path.join(a.out, "history.json"), "w"), indent=1)

    # tune thresholds on validation, then score the test split once
    model, _ = load_note_model(os.path.join(a.out, "best.pth"), dev)
    ck = torch.load(os.path.join(a.out, "best.pth"), map_location="cpu", weights_only=False)
    thr = tune_thresholds(val, [predict(model, it["audio"], dev) for it in val])   # no shift: see README
    save(ck["epoch"], thr)
    print(f"best epoch {ck['epoch']}  thresholds tuned on validation: {thr}")
    results = dict(best_epoch=ck["epoch"], thresholds=thr, val_note_onset_f1=best)
    if os.path.isdir(os.path.join(a.data, "test")):
        test = load_items(a.data, "test")
        results["test"] = score(test, [predict(model, it["audio"], dev) for it in test],
                                thr["onset"], thr["frame"], thr["shift"])
        t = results["test"]
        print("TEST  note-onset F1 {:.4f} (P {:.4f} R {:.4f}) | note+offset F1 {:.4f} | frame F1 {:.4f}".format(
            t["note_onset"]["f1"], t["note_onset"]["precision"], t["note_onset"]["recall"],
            t["note_onset_offset"]["f1"], t["frame"]["f1"]))
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
