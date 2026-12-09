"""Audio -> MIDI:  python transcribe.py song.wav --ckpt runs/lyra/best.pt --out song.mid"""
import argparse, os
from lyra.decode import decode_notes, notes_to_midi
from lyra.features import audio_file_to_features, FRAME_S
from lyra.infer import load_checkpoint, pick_device, predict_probs

ap = argparse.ArgumentParser()
ap.add_argument("audio"); ap.add_argument("--ckpt", default="runs/lyra/best.pt")
ap.add_argument("--out", default=None); ap.add_argument("--device", default="auto")
ap.add_argument("--onset-thr", type=float); ap.add_argument("--frame-thr", type=float)
ap.add_argument("--plot", default=None, help="save a piano-roll PNG here")
a = ap.parse_args()

dev = pick_device(a.device)
model, ck = load_checkpoint(a.ckpt, dev)
on_thr = ck["thresholds"]["onset"] if a.onset_thr is None else a.onset_thr
fr_thr = ck["thresholds"]["frame"] if a.frame_thr is None else a.frame_thr
spec = audio_file_to_features(a.audio)
onset_p, frame_p = predict_probs(model, spec, dev)
notes = decode_notes(onset_p, frame_p, on_thr, fr_thr)
out = a.out or os.path.splitext(a.audio)[0] + ".mid"
notes_to_midi(notes, out)
print(f"{len(notes)} notes over {len(spec) * FRAME_S:.1f}s -> {out}")
if a.plot:
    from lyra.plot import piano_roll_figure
    piano_roll_figure(spec, frame_p, notes).savefig(a.plot, dpi=110)
