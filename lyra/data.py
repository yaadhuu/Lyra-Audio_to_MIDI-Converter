"""Data preparation, loading and batch sampling."""
import glob
import os
from multiprocessing import Pool

import numpy as np

from .features import (FRAME_S, MIN_MIDI, N_KEYS, N_BINS, BINS_PER_SEMITONE,
                       audio_file_to_features)

AUDIO_EXTS = (".wav", ".mp4", ".mp3", ".flac", ".m4a", ".ogg")
ONSET_LEN = 2   # frames marked as "onset" after each note start


# ----------------------------------------------------------------- labels
def parse_annotations(path):
    """Text file with `onset offset pitch` per line -> (N, 3) float array."""
    rows = []
    with open(path, "r") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 3:
                try:
                    rows.append((float(p[0]), float(p[1]), float(p[2])))
                except ValueError:
                    continue
    arr = np.array(rows, dtype=np.float64).reshape(-1, 3)
    return arr


def make_targets(notes, n_frames):
    """Frame-activity and onset targets, both (T, 88) uint8."""
    frame = np.zeros((n_frames, N_KEYS), np.uint8)
    onset = np.zeros((n_frames, N_KEYS), np.uint8)
    for on, off, pitch in notes:
        key = int(pitch) - MIN_MIDI
        if not 0 <= key < N_KEYS:
            continue
        a = int(round(on / FRAME_S))
        b = max(int(round(off / FRAME_S)), a + 1)
        if a >= n_frames:
            continue
        b = min(b, n_frames)
        frame[a:b, key] = 1
        onset[a:min(a + ONSET_LEN, n_frames), key] = 1
    return frame, onset


# ------------------------------------------------------------- preparation
def _find_audio(stem, dirs):
    for d in dirs:
        for ext in AUDIO_EXTS:
            p = os.path.join(d, stem + ext)
            if os.path.exists(p):
                return p
    return None


def _process(job):
    txt, audio, out = job
    if os.path.exists(out):
        return out, "skipped"
    try:
        spec = audio_file_to_features(audio)
        notes = parse_annotations(txt)
        frame, onset = make_targets(notes, spec.shape[0])
        np.savez(out, spec=spec.astype(np.float16), frame=frame,
                 onset=onset, notes=notes)
        return out, "ok"
    except Exception as e:  # keep going on a bad file
        return out, f"ERROR {e}"


def prepare_split(split, data_root, audio_root, out_root, workers=2):
    """data_root/<split>/*.txt + audio -> out_root/<split>/*.npz"""
    txt_dir = os.path.join(data_root, split)
    audio_dirs = [os.path.join(audio_root, split),
                  os.path.join(audio_root, split, "wavs"),
                  os.path.join(audio_root, split, "wav"),
                  audio_root]
    out_dir = os.path.join(out_root, split)
    os.makedirs(out_dir, exist_ok=True)
    jobs, missing = [], []
    for txt in sorted(glob.glob(os.path.join(txt_dir, "*.txt"))):
        stem = os.path.splitext(os.path.basename(txt))[0]
        audio = _find_audio(stem, audio_dirs)
        if audio is None:
            missing.append(stem)
            continue
        jobs.append((txt, audio, os.path.join(out_dir, stem + ".npz")))
    print(f"[{split}] {len(jobs)} files to process, {len(missing)} without audio")
    if missing:
        print("   no audio for:", ", ".join(missing[:10]), "..." if len(missing) > 10 else "")
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            for i, (o, s) in enumerate(pool.imap_unordered(_process, jobs), 1):
                print(f"  [{i}/{len(jobs)}] {os.path.basename(o)} {s}")
    else:
        for i, j in enumerate(jobs, 1):
            o, s = _process(j)
            print(f"  [{i}/{len(jobs)}] {os.path.basename(o)} {s}")


# ----------------------------------------------------------------- loading
def load_split(split_dir):
    """Load every .npz into memory -> list of dicts."""
    items = []
    for p in sorted(glob.glob(os.path.join(split_dir, "*.npz"))):
        z = np.load(p)
        spec = z["spec"]
        assert spec.shape[1] == N_BINS, (
            f"{p}: spectrogram has {spec.shape[1]} bins, expected {N_BINS}. "
            "Re-run prepare_data.py (the old 84-bin features are not compatible).")
        items.append(dict(name=os.path.basename(p)[:-4], spec=spec,
                          frame=z["frame"], onset=z["onset"], notes=z["notes"]))
    if not items:
        raise FileNotFoundError(f"No .npz files in {split_dir}. Run prepare_data.py first.")
    return items


def split_train_val(items, val_frac=0.1, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(items))
    n_val = max(1, int(round(len(items) * val_frac))) if len(items) > 1 else 0
    val = [items[i] for i in sorted(idx[:n_val])]
    train = [items[i] for i in sorted(idx[n_val:])]
    return train, val


class CropSampler:
    """Random fixed-length crops from in-memory files (fresh crops each epoch,
    instead of the old fixed 50%-overlap chunk list)."""

    def __init__(self, items, crop, batch, seed=0):
        self.items, self.crop, self.batch = items, crop, batch
        self.rng = np.random.RandomState(seed)
        lens = np.array([len(it["spec"]) for it in items], np.float64)
        self.p = lens / lens.sum()
        self.total_frames = int(lens.sum())

    def steps_per_epoch(self, multiplier=2.0):
        return max(1, int(np.ceil(multiplier * self.total_frames / (self.crop * self.batch))))

    def sample(self):
        L = self.crop
        X = np.zeros((self.batch, L, N_BINS), np.float32)
        F = np.zeros((self.batch, L, N_KEYS), np.float32)
        O = np.zeros((self.batch, L, N_KEYS), np.float32)
        for b in range(self.batch):
            it = self.items[self.rng.choice(len(self.items), p=self.p)]
            T = len(it["spec"])
            s = 0 if T <= L else self.rng.randint(0, T - L + 1)
            e = min(T, s + L)
            X[b, :e - s] = it["spec"][s:e]
            F[b, :e - s] = it["frame"][s:e]
            O[b, :e - s] = it["onset"][s:e]
        return X, F, O
