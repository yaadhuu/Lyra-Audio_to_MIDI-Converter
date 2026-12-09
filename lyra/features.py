"""
Shared audio -> feature code.

The SAME functions are used for preprocessing, training, evaluation and
inference, so the model never sees a different normalisation at test time
(the old pipeline min-max normalised each file in preprocessing but used raw dB
in predict.py).

Feature: log-magnitude CQT, 3 bins per semitone. The first bin sits one third
of a semitone below A0 (MIDI 21), so bins 3*k .. 3*k+2 belong to piano key k
and the middle bin 3*k+1 is exactly on the key's pitch. The old features used
84 bins starting at C1 (MIDI 24), which could not even see the lowest 3 piano
keys and was misaligned with the 88 label columns.
"""
import numpy as np
import librosa

SR = 22050
HOP = 512
MIN_MIDI = 21
N_KEYS = 88
BINS_PER_SEMITONE = 3
BINS_PER_OCTAVE = 12 * BINS_PER_SEMITONE
N_BINS = N_KEYS * BINS_PER_SEMITONE          # 264
FMIN = float(librosa.midi_to_hz(MIN_MIDI - 1.0 / BINS_PER_SEMITONE))
FRAME_S = HOP / SR                           # seconds per frame (~23.2 ms)
# Peak-normalised audio gives CQT peaks up to about +40 dB, so the window is
# [-60, +40] dB; clipping at 0 dB would flatten every loud note.
DB_FLOOR = -60.0
DB_TOP = 40.0


def load_audio(path):
    """Load any audio/video file as mono float32 at SR, peak-normalised."""
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)


def audio_to_features(y):
    """Waveform -> (T, N_BINS) float32 in [0, 1] with a FIXED dB range."""
    cqt = np.abs(librosa.cqt(
        y, sr=SR, hop_length=HOP, fmin=FMIN,
        n_bins=N_BINS, bins_per_octave=BINS_PER_OCTAVE))
    db = 20.0 * np.log10(np.maximum(cqt, 1e-5))
    db = np.clip(db, DB_FLOOR, DB_TOP)
    x = (db - DB_FLOOR) / (DB_TOP - DB_FLOOR)
    return x.T.astype(np.float32)


def audio_file_to_features(path):
    return audio_to_features(load_audio(path))
