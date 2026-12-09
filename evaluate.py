"""Evaluate a checkpoint on a prepared split:  python evaluate.py --ckpt runs/lyra/best.pt --data processed_v2/test"""
import argparse, json
from lyra.data import load_split
from lyra.infer import load_checkpoint, pick_device
from train import collect_probs, score

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/lyra/best.pt")
ap.add_argument("--data", default="processed_v2/test")
ap.add_argument("--device", default="auto")
ap.add_argument("--onset-thr", type=float); ap.add_argument("--frame-thr", type=float)
a = ap.parse_args()
dev = pick_device(a.device)
model, ck = load_checkpoint(a.ckpt, dev)
on = ck["thresholds"]["onset"] if a.onset_thr is None else a.onset_thr
fr = ck["thresholds"]["frame"] if a.frame_thr is None else a.frame_thr
items = load_split(a.data)
res = score(items, collect_probs(model, items, dev), on, fr)
print(json.dumps(res, indent=1))
