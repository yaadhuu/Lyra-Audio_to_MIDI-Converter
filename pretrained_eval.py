"""Score the MAESTRO-pretrained model (or a fine-tuned checkpoint) on OMAPS.

  python pretrained_eval.py --data data/OMAPS --split test
  python pretrained_eval.py --ckpt runs/finetune/best.pth --split test
"""
import argparse
import json
import os

from lyra.infer import pick_device
from lyra.pretrained import DEFAULT_CKPT, load_items, load_note_model, predict, score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/OMAPS")
ap.add_argument("--split", default="test")
ap.add_argument("--ckpt", default=DEFAULT_CKPT)
ap.add_argument("--device", default="auto")
ap.add_argument("--onset-thr", type=float)
ap.add_argument("--frame-thr", type=float)
ap.add_argument("--out", default="runs/pretrained_eval.json")
a = ap.parse_args()

dev = pick_device(a.device)
model, thr = load_note_model(a.ckpt, dev)
thr = thr or dict(onset=0.3, frame=0.1)   # original model's defaults
on = thr["onset"] if a.onset_thr is None else a.onset_thr
fr = thr["frame"] if a.frame_thr is None else a.frame_thr

items = load_items(a.data, a.split)
outs = [predict(model, it["audio"], dev) for it in items]
shift = thr.get("shift", 0.0)
res = dict(ckpt=a.ckpt, split=a.split, thresholds=dict(onset=on, frame=fr, shift=shift),
           **score(items, outs, on, fr, shift))
print(json.dumps(res, indent=1))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
