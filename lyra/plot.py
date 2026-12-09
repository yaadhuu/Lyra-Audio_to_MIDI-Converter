"""Piano-roll figure shared by transcribe.py and the demo app."""
import numpy as np

from .features import FRAME_S, MIN_MIDI


def piano_roll_figure(spec, frame_p, notes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    ax[0].imshow(spec.T, aspect="auto", origin="lower"); ax[0].set_title("CQT (3 bins / semitone)")
    ax[1].imshow(frame_p.T, aspect="auto", origin="lower", vmin=0, vmax=1); ax[1].set_title("frame probability")
    roll = np.zeros_like(frame_p)
    for on, off, p in notes:
        roll[int(on / FRAME_S):int(off / FRAME_S) + 1, int(p) - MIN_MIDI] = 1
    ax[2].imshow(roll.T, aspect="auto", origin="lower"); ax[2].set_title("decoded notes")
    ax[2].set_xlabel(f"frame ({FRAME_S * 1000:.1f} ms)")
    fig.tight_layout()
    return fig
