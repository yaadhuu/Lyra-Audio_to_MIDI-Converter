"""Pretrained baseline: the high-resolution piano transcription model of
Kong et al. (2021), trained on MAESTRO (about 200 hours of piano).

Used to score a strong baseline on OMAPS and to fine-tune on OMAPS. Only the
note model is used; the sustain-pedal model is not needed for note metrics.
"""
import os
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

SR = 16000
FPS = 100                      # model frame rate
SEG = 10 * SR                  # 10 s segments, as in the original model
SEG_FRAMES = SEG // (SR // FPS) + 1
MIN_MIDI = 21
CKPT_URL = ("https://zenodo.org/record/4034264/files/"
            "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1")
DEFAULT_CKPT = os.path.join("checkpoints", "kong_maestro.pth")


def download_checkpoint(path=DEFAULT_CKPT):
    if not os.path.exists(path) or os.path.getsize(path) < 1.6e8:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print("downloading MAESTRO checkpoint (~165 MB) ...")
        urllib.request.urlretrieve(CKPT_URL, path)
    return path


def load_note_model(ckpt=DEFAULT_CKPT, device="cpu"):
    """ckpt: the original MAESTRO checkpoint, a fine-tuned one saved by
    finetune_pretrained.py, or "scratch" for random weights (tests only).
    Returns (model, thresholds); thresholds are None unless tuned by fine-tuning."""
    from piano_transcription_inference.models import Regress_onset_offset_frame_velocity_CRNN
    model = Regress_onset_offset_frame_velocity_CRNN(frames_per_second=FPS, classes_num=88)
    thresholds = None
    if ckpt != "scratch":
        if ckpt == DEFAULT_CKPT:
            download_checkpoint(ckpt)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck["model"]
        model.load_state_dict(sd.get("note_model", sd))
        thresholds = ck.get("thresholds")
    return model.to(device).eval(), thresholds


def load_audio(path):
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


@torch.no_grad()
def predict(model, audio, device, batch=None):
    """audio (N,) at 16 kHz -> dict of (frames, 88) probabilities. Overlapping
    10 s windows with a 5 s hop; the centre half of each window is kept."""
    model.eval()
    batch = batch or (4 if torch.device(device).type == "cuda" else 1)
    n = len(audio)
    pad = int(np.ceil(n / SEG)) * SEG - n
    x = np.concatenate([audio, np.zeros(pad, np.float32)])
    segs = np.stack([x[s:s + SEG] for s in range(0, len(x) - SEG + 1, SEG // 2)])
    outs = {}
    for i in range(0, len(segs), batch):
        o = model(torch.from_numpy(segs[i:i + batch]).to(device))
        for k, v in o.items():
            outs.setdefault(k, []).append(v.float().cpu().numpy())
    res = {}
    for k, v in outs.items():
        v = np.concatenate(v)[:, :-1]          # drop the extra centre=True frame
        L = v.shape[1]
        if len(v) == 1:
            y = v[0]
        else:
            q = L // 4
            y = np.concatenate([v[0, :3 * q]] + [s[q:3 * q] for s in v[1:-1]] + [v[-1, q:]])
        res[k] = y[:int(np.ceil(n / SR * FPS))]
    return res


def decode(out, onset_thr=0.3, offset_thr=0.3, frame_thr=0.1, shift=0.0):
    """Model outputs -> [(onset_s, offset_s, midi_pitch)] with the original post-processor.
    shift (seconds) moves every note later; it corrects a constant timing bias
    and is calibrated on validation data, never on test."""
    from piano_transcription_inference.utilities import RegressionPostProcessor
    pp = RegressionPostProcessor(FPS, classes_num=88, onset_threshold=onset_thr,
                                 offset_threshold=offset_thr, frame_threshold=frame_thr,
                                 pedal_offset_threshold=0.2)
    notes, _ = pp.output_dict_to_midi_events(out)
    return shift_notes([(e["onset_time"], e["offset_time"], e["midi_note"]) for e in notes], shift)


def shift_notes(notes, d):
    """Move notes d seconds later, clamped at 0 s."""
    if not d:
        return notes
    return [(max(0.0, a + d), max(0.01, b + d), p) for a, b, p in notes]


# --------------------------------------------------------------- targets
def regression_target(times, n_frames, J=5):
    """Kong et al. regression target: 1 at the exact event time, falling
    linearly to 0 at J frames (50 ms) away. Keeps sub-frame timing."""
    t = np.arange(n_frames) / FPS
    times = np.sort(np.asarray(times, np.float64))
    if len(times) == 0:
        return np.zeros(n_frames, np.float32)
    idx = np.searchsorted(times, t)
    left = times[np.clip(idx - 1, 0, len(times) - 1)]
    right = times[np.clip(idx, 0, len(times) - 1)]
    d = np.minimum(np.abs(t - left), np.abs(t - right))
    return (1 - np.clip(d * FPS / J, 0, 1)).astype(np.float32)


def make_targets(notes, start_s, n_frames):
    """Notes (onset, offset, pitch) -> onset/offset regression and frame rolls
    for the window starting at start_s; each (n_frames, 88)."""
    on = np.zeros((n_frames, 88), np.float32)
    off = np.zeros_like(on)
    fr = np.zeros_like(on)
    notes = np.asarray(notes, np.float64).reshape(-1, 3)
    for k in range(88):
        nk = notes[notes[:, 2].astype(int) == k + MIN_MIDI]
        if not len(nk):
            continue
        on[:, k] = regression_target(nk[:, 0] - start_s, n_frames)
        off[:, k] = regression_target(nk[:, 1] - start_s, n_frames)
        for a, b in nk[:, :2] - start_s:
            fa, fb = max(0, int(round(a * FPS))), min(n_frames, int(round(b * FPS)) + 1)
            if fa < fb:
                fr[fa:fb, k] = 1
    return on, off, fr


def note_loss(out, on, off, fr):
    """BCE on the three heads that OMAPS labels cover (no velocity labels).
    Returns NaN (for the caller to skip the batch) if the model produced
    non-finite outputs, since the CUDA BCE kernel asserts on them."""
    ps = [out[k].float() for k in ("reg_onset_output", "reg_offset_output", "frame_output")]
    if not all(bool(torch.isfinite(p).all()) for p in ps):
        return torch.tensor(float("nan"), device=ps[0].device)
    return sum(F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y) for p, y in zip(ps, (on, off, fr)))


# ----------------------------------------------------------- evaluation
def load_items(root, split):
    """<root>/<split>/*.txt plus matching audio -> [dict(name, audio, notes)]."""
    import glob
    from .data import _find_audio, parse_annotations
    d = os.path.join(root, split)
    dirs = [d, os.path.join(d, "wav"), os.path.join(d, "wavs"), root]
    items = []
    for txt in sorted(glob.glob(os.path.join(d, "*.txt"))):
        stem = os.path.splitext(os.path.basename(txt))[0]
        audio = _find_audio(stem, dirs)
        if audio is None:
            continue
        items.append(dict(name=stem, audio=load_audio(audio), notes=parse_annotations(txt)))
    if not items:
        raise FileNotFoundError(f"no audio + .txt pairs in {d}")
    print(f"[{split}] {len(items)} files, {sum(len(i['audio']) for i in items) / SR / 60:.1f} min")
    return items


def score(items, outs, onset_thr=0.3, frame_thr=0.1, shift=0.0):
    """Note metrics (mir_eval, 50 ms onset tolerance) and frame metrics at 100 fps."""
    from .metrics import evaluate_notes, frame_prf
    ests = [decode(o, onset_thr, 0.3, frame_thr, shift) for o in outs]
    res = evaluate_notes([it["notes"] for it in items], ests)
    pred = np.concatenate([o["frame_output"] > frame_thr for o in outs])
    ref = np.concatenate([make_targets(it["notes"], 0.0, len(o["frame_output"]))[2]
                          for it, o in zip(items, outs)])
    res["frame"] = frame_prf(pred, ref > 0)
    return res


SHIFTS_MS = (-20, -10, 0, 10, 20, 30, 40)


def tune_thresholds(items, outs, shifts_ms=(0,)):
    """Grid search on VALIDATION data only. Objective: note-onset F1.
    With shifts_ms, also calibrates a constant onset shift (seconds in "shift")."""
    from .metrics import evaluate_notes
    refs = [it["notes"] for it in items]
    best = (-1.0, 0.3, 0.1, 0.0)
    for on in (0.2, 0.3, 0.4, 0.5, 0.6):
        for fr in (0.1, 0.2, 0.3, 0.4):
            ests = [decode(o, on, 0.3, fr) for o in outs]
            for ms in shifts_ms:
                d = ms / 1000.0
                f = evaluate_notes(refs, [shift_notes(e, d) for e in ests])["note_onset"]["f1"]
                if f > best[0]:
                    best = (f, on, fr, d)
    return dict(onset=best[1], frame=best[2], shift=best[3])
