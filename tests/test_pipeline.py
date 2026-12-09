"""Fast unit tests for the Lyra v2 pipeline (CPU, no dataset needed)."""
import numpy as np
import pytest
import torch

from lyra.data import make_targets, parse_annotations
from lyra.decode import decode_notes
from lyra.features import (BINS_PER_SEMITONE, FRAME_S, MIN_MIDI, N_BINS, N_KEYS, SR,
                           audio_to_features)
from lyra.metrics import evaluate_notes, frame_prf
from lyra.model import build_model, count_params


def tone(midi, dur=1.0):
    t = np.arange(int(dur * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t)).astype(np.float32)


def test_cqt_bins_align_with_piano_keys():
    # A4 (MIDI 69) must light up the 3 bins of key 69 - 21 = 48.
    x = audio_to_features(tone(69))
    assert x.shape[1] == N_BINS == N_KEYS * BINS_PER_SEMITONE
    assert x.min() >= 0 and x.max() <= 1
    key = int(np.argmax(x[10:-10].mean(0))) // BINS_PER_SEMITONE
    assert key == 69 - MIN_MIDI


def test_parse_annotations_skips_bad_lines(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0.5\t1.0\t60\nheader line\n1.0 2.0 64\n")
    notes = parse_annotations(p)
    assert notes.shape == (2, 3) and notes[1, 2] == 64


def test_targets_and_decode_round_trip():
    notes = [(0.5, 1.0, 60), (1.2, 1.6, 60), (0.8, 1.4, 67)]
    T = int(2.0 / FRAME_S)
    frame, onset = make_targets(notes, T)
    assert frame.shape == onset.shape == (T, N_KEYS)
    assert onset[:, 60 - MIN_MIDI].sum() == 4  # two onsets x 2 frames
    # Decoding perfect "probabilities" recovers every note, repeated notes stay separate.
    est = decode_notes(onset.astype(np.float32), frame.astype(np.float32))
    assert [p for _, _, p in est] == [60, 67, 60]
    res = evaluate_notes([notes], [est])
    assert res["note_onset"]["f1"] == pytest.approx(1.0)


def test_frame_prf():
    ref = np.zeros((10, 88), bool); ref[2:5, 40] = True
    pred = ref.copy(); pred[6, 40] = True
    r = frame_prf(pred, ref)
    assert r["recall"] == 1.0 and r["precision"] == pytest.approx(0.75)


@pytest.mark.parametrize("size", ["small", "base"])
def test_model_shapes(size):
    m = build_model(size).eval()
    with torch.no_grad():
        out = m(torch.rand(2, 50, N_BINS))
    assert out["onset"].shape == out["frame"].shape == (2, 50, N_KEYS)
    assert count_params(m) < 3_000_000


def test_pretrained_regression_targets():
    from lyra.pretrained import FPS, make_targets, regression_target
    r = regression_target([0.105], 30)
    assert r[10] == pytest.approx(0.9) and r[11] == pytest.approx(0.9)   # 5 ms from frames 10 and 11
    assert r[16] == 0 and r.max() < 1
    on, off, fr = make_targets([(0.1, 0.3, 60)], 0.0, 40)
    k = 60 - MIN_MIDI
    assert on[10, k] == pytest.approx(1.0) and off[30, k] == pytest.approx(1.0)
    assert fr[10:31, k].all() and fr[:, k].sum() == 21 and fr.sum() == 21
    assert FPS == 100


def test_pretrained_predict_and_decode_shapes():
    pytest.importorskip("piano_transcription_inference")
    from lyra.pretrained import SR, decode, load_note_model, predict
    model, thr = load_note_model("scratch", "cpu")
    out = predict(model, np.zeros(int(12.5 * SR), np.float32), "cpu")
    assert thr is None
    assert out["frame_output"].shape == (1250, 88)
    assert isinstance(decode(out), list)


def test_finetune_loop_runs_end_to_end(tmp_path, monkeypatch):
    """Runs finetune_pretrained.main() with a tiny stand-in for the 20M-parameter
    model, so the loop (targets, loss, selection, threshold tuning, test) is
    exercised on any machine."""
    pytest.importorskip("piano_transcription_inference")
    import json
    import sys
    import soundfile as sf
    import finetune_pretrained as ft
    from lyra.pretrained import SR as SR16

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.velocity_model = torch.nn.Linear(1, 88)
            self.heads = torch.nn.ModuleDict({k: torch.nn.Linear(1, 88) for k in
                                             ("reg_onset_output", "reg_offset_output", "frame_output")})

        def forward(self, x):
            e = x.unfold(1, 160, 160).pow(2).mean(-1, keepdim=True)          # (B, N//160, 1)
            e = torch.cat([e, e[:, -1:]], 1)                                  # centre=True frame count
            out = {k: torch.sigmoid(h(e)) for k, h in self.heads.items()}
            out["velocity_output"] = torch.sigmoid(self.velocity_model(e))
            return out

    rng = np.random.RandomState(0)
    for split, n in (("train", 4), ("test", 1)):
        (tmp_path / split).mkdir()
        for i in range(n):
            sf.write(tmp_path / split / f"{i:03d}.wav", 0.1 * tone(60 + i, 3.0)[::max(1, SR // SR16)], SR16)
            (tmp_path / split / f"{i:03d}.txt").write_text(f"0.5\t1.5\t{60 + i}\n2.0\t2.5\t{64 + i}\n")
    monkeypatch.setattr(ft, "load_note_model", lambda ckpt, dev: (Tiny().to(dev), None))
    monkeypatch.setattr(sys, "argv", ["ft", "--data", str(tmp_path), "--out", str(tmp_path / "run"),
                                      "--init", "scratch", "--epochs", "2", "--batch", "2",
                                      "--crop-seconds", "1", "--device", "cpu", "--val-frac", "0.25"])
    ft.main()
    res = json.load(open(tmp_path / "run" / "results.json"))
    assert set(res["thresholds"]) == {"onset", "frame", "shift"}
    assert 0 <= res["test"]["note_onset"]["f1"] <= 1
    assert len(json.load(open(tmp_path / "run" / "history.json"))) == 3     # epoch 0 + 2 epochs
