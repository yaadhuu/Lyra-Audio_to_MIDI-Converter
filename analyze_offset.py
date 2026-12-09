"""Check for a constant time offset between audio and labels.

Shifts the predicted notes by -100..+100 ms and reports note-onset F1 for each
shift. A peak away from 0 ms means the audio and the labels are misaligned
(for example by the encoder delay of the mp4 audio). Run it on TRAIN files only,
so any correction is decided without looking at the test set.

  python analyze_offset.py --data data/OMAPS --split train --limit 20
"""
import argparse
import json
import os

import numpy as np

from lyra.infer import pick_device
from lyra.metrics import evaluate_notes
from lyra.pretrained import DEFAULT_CKPT, decode, load_items, load_note_model, predict

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/OMAPS")
ap.add_argument("--split", default="train")
ap.add_argument("--ckpt", default=DEFAULT_CKPT)
ap.add_argument("--limit", type=int, default=20, help="files to use")
ap.add_argument("--device", default="auto")
a = ap.parse_args()

dev = pick_device(a.device)
model, thr = load_note_model(a.ckpt, dev)
thr = thr or dict(onset=0.3, frame=0.1)
items = load_items(a.data, a.split)[:a.limit]
ests = [decode(predict(model, it["audio"], dev), thr["onset"], 0.3, thr["frame"]) for it in items]
refs = [it["notes"] for it in items]
rows = []
for ms in range(-100, 101, 10):
    s = ms / 1000.0
    shifted = [[(on + s, off + s, p) for on, off, p in e] for e in ests]
    r = evaluate_notes(refs, shifted)["note_onset"]
    rows.append(dict(shift_ms=ms, **r))
    print(f"labels later by {ms:+4d} ms   P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}")
best = max(rows, key=lambda r: r["f1"])
print(f"\nbest: labels are {best['shift_ms']:+d} ms relative to the audio (F1 {best['f1']:.3f}"
      f" vs {next(r['f1'] for r in rows if r['shift_ms'] == 0):.3f} at 0 ms)")
os.makedirs("runs", exist_ok=True)
json.dump(rows, open("runs/offset_sweep.json", "w"), indent=1)
