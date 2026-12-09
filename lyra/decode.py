"""Turn onset/frame probabilities into notes and MIDI (replaces the three
missing postprocessing_*.py modules that predict.py imported)."""
import numpy as np
from scipy.signal import find_peaks

from .features import FRAME_S, MIN_MIDI, N_KEYS


def decode_notes(onset_p, frame_p, on_thr=0.5, fr_thr=0.5, min_frames=2):
    """Onset-gated decoding. A note starts at each onset peak and lasts while the
    frame probability stays above fr_thr (or until the next onset of that key).
    Returns a list of (onset_s, offset_s, midi_pitch)."""
    T = onset_p.shape[0]
    notes = []
    for k in range(N_KEYS):
        o = onset_p[:, k]
        if o.max() < on_thr:
            continue
        peaks, _ = find_peaks(o, height=on_thr, distance=3)
        if len(peaks) == 0:
            continue
        f = frame_p[:, k]
        for i, t in enumerate(peaks):
            nxt = peaks[i + 1] if i + 1 < len(peaks) else T
            e = t + 1
            while e < nxt and f[e] >= fr_thr:
                e += 1
            if e - t < min_frames:
                e = min(t + min_frames, T)
            notes.append((t * FRAME_S, e * FRAME_S, k + MIN_MIDI))
    notes.sort(key=lambda n: (n[0], n[2]))
    return notes


def notes_to_midi(notes, path, velocity=80, program=0):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program)
    for on, off, pitch in notes:
        inst.notes.append(pretty_midi.Note(velocity=velocity, pitch=int(pitch),
                                           start=float(on), end=float(max(off, on + 0.02))))
    pm.instruments.append(inst)
    pm.write(str(path))
    return pm
