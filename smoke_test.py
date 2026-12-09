"""End-to-end test on SYNTHETIC audio (no dataset needed): prepare -> train -> eval -> MIDI.
   python smoke_test.py"""
import os, shutil, subprocess, sys
import numpy as np, soundfile as sf

SR = 22050
root = "smoke_data"; shutil.rmtree(root, ignore_errors=True)
rng = np.random.RandomState(0)

def synth(n_files, split, dur=20.0):
    os.makedirs(f"{root}/{split}", exist_ok=True)
    for i in range(n_files):
        y = np.zeros(int(dur * SR), np.float32); lines = []
        for _ in range(int(dur * 2.5)):
            pitch = int(rng.randint(40, 85)); on = rng.uniform(0, dur - 1.6); ln = rng.uniform(0.25, 1.4)
            t = np.arange(int(ln * SR)) / SR; f0 = 440 * 2 ** ((pitch - 69) / 12)
            w = sum(a * np.sin(2 * np.pi * f0 * h * t) for h, a in ((1, 1), (2, .5), (3, .3), (4, .15)))
            w *= np.exp(-3 * t / ln) * np.minimum(1, t / 0.01)
            s = int(on * SR); y[s:s + len(w)] += (0.3 * w)[:len(y) - s]
            lines.append(f"{on:.6f}\t{on + ln:.6f}\t{pitch}")
        sf.write(f"{root}/{split}/{i:03d}.wav", y, SR)
        open(f"{root}/{split}/{i:03d}.txt", "w").write("\n".join(lines))

synth(10, "train"); synth(3, "test")
py = sys.executable
run = lambda *c: subprocess.run([py, *c], check=True)
run("prepare_data.py", "--data-root", root, "--out", f"{root}/proc", "--workers", "2")
run("train.py", "--data", f"{root}/proc", "--out", f"{root}/run", "--size", "small", "--epochs", os.environ.get("E", "25"),
    "--crop", "256", "--batch", "8", "--epoch-mult", "3", "--patience", "40")
run("transcribe.py", f"{root}/test/000.wav", "--ckpt", f"{root}/run/best.pt", "--out", f"{root}/out.mid", "--plot", f"{root}/out.png", "--device", "cpu")
print("SMOKE TEST OK")
