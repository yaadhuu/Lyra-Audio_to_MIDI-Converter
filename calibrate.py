"""Calibrate an existing checkpoint on VALIDATION data, then score the test split.

Tunes the onset/frame thresholds and a constant onset shift on the same
validation files finetune_pretrained.py held out (same seed and fraction),
stores them in the checkpoint, and scores the test split with them.

  python calibrate.py --ckpt runs/finetune/best.pth
  python calibrate.py --ckpt checkpoints/kong_maestro.pth --out runs/pretrained_calibrated.pth
"""
import argparse
import json
import os

import torch

from lyra.data import split_train_val
from lyra.infer import pick_device
from lyra.pretrained import SHIFTS_MS, load_items, load_note_model, predict, score, tune_thresholds

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", help="where to save the calibrated checkpoint (default: overwrite --ckpt)")
ap.add_argument("--data", default="data/OMAPS")
ap.add_argument("--val-frac", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto")
a = ap.parse_args()

dev = pick_device(a.device)
model, _ = load_note_model(a.ckpt, dev)
_, val = split_train_val(load_items(a.data, "train"), a.val_frac, a.seed)
thr = tune_thresholds(val, [predict(model, it["audio"], dev) for it in val], SHIFTS_MS)
print("calibrated on validation:", thr)

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
ck["thresholds"] = thr
out = a.out or a.ckpt
torch.save(ck, out)

test = load_items(a.data, "test")
res = dict(ckpt=out, thresholds=thr,
           test=score(test, [predict(model, it["audio"], dev) for it in test], thr["onset"], thr["frame"], thr["shift"]))
t = res["test"]
print("TEST  note-onset F1 {:.4f} (P {:.4f} R {:.4f}) | note+offset F1 {:.4f} | frame F1 {:.4f}".format(
    t["note_onset"]["f1"], t["note_onset"]["precision"], t["note_onset"]["recall"],
    t["note_onset_offset"]["f1"], t["frame"]["f1"]))
path = os.path.splitext(out)[0] + "_calibrated.json"
json.dump(res, open(path, "w"), indent=1)
print("saved", path)
