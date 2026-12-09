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
