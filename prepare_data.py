"""Build training data: audio + `onset offset pitch` .txt files -> processed_data/*.npz

  python prepare_data.py --data-root data/OMAPS --out processed_v2
  python prepare_data.py --data-root data/OMAPS-labels --audio-root "C:/path/to/audio" --out processed_v2

data-root : folder with train/ and test/ containing the annotation .txt files
audio-root: where the audio lives (default: same as data-root). For each split it
            looks in <audio-root>/<split>/, <audio-root>/<split>/wavs/ and <audio-root>/.
            wav / mp4 / mp3 / flac / m4a all work, so your old processed_data/*/wavs is fine.
"""
import argparse
import os

from lyra.data import prepare_split

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/OMAPS")
    ap.add_argument("--audio-root", default=None)
    ap.add_argument("--out", default="processed_v2")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    for split in ("train", "test"):
        if os.path.isdir(os.path.join(a.data_root, split)):
            prepare_split(split, a.data_root, a.audio_root or a.data_root, a.out, a.workers)
