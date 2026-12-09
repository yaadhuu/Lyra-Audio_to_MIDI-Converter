"""Gradio demo: upload piano audio, get a MIDI file and a piano roll.

    pip install gradio
    python app.py --ckpt runs/lyra/best.pt
Also works as a Hugging Face Space (put the checkpoint at checkpoints/lyra.pt).
"""
import argparse
import os
import tempfile

import gradio as gr

from lyra.decode import decode_notes, notes_to_midi
from lyra.features import FRAME_S, audio_file_to_features
from lyra.infer import load_checkpoint, pick_device, predict_probs
from lyra.plot import piano_roll_figure

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.environ.get("LYRA_CKPT", "checkpoints/lyra.pt"))
ap.add_argument("--device", default="auto")
args, _ = ap.parse_known_args()

device = pick_device(args.device)
model, ck = load_checkpoint(args.ckpt, device)
thr = ck["thresholds"]


def transcribe(audio_path, onset_thr, frame_thr):
    if not audio_path:
        raise gr.Error("Upload a piano recording first.")
    spec = audio_file_to_features(audio_path)
    onset_p, frame_p = predict_probs(model, spec, device)
    notes = decode_notes(onset_p, frame_p, onset_thr, frame_thr)
    out = os.path.join(tempfile.mkdtemp(), os.path.splitext(os.path.basename(audio_path))[0] + ".mid")
    notes_to_midi(notes, out)
    summary = f"{len(notes)} notes in {len(spec) * FRAME_S:.1f} s of audio"
    return out, piano_roll_figure(spec, frame_p, notes), summary


with gr.Blocks(title="Lyra: piano audio to MIDI") as demo:
    gr.Markdown("# Lyra\nPiano audio to MIDI with a CNN + BiGRU onset/frame model. Runs on CPU.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(type="filepath", label="Piano recording (wav, mp3, flac, mp4)")
            on = gr.Slider(0.1, 0.9, value=thr["onset"], step=0.05, label="Onset threshold")
            fr = gr.Slider(0.1, 0.9, value=thr["frame"], step=0.05, label="Frame threshold")
            btn = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            midi = gr.File(label="MIDI")
            info = gr.Markdown()
    roll = gr.Plot(label="Piano roll")
    btn.click(transcribe, [audio, on, fr], [midi, roll, info])

if __name__ == "__main__":
    demo.launch()
