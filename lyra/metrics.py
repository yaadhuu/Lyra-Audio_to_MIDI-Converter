import numpy as np
import librosa


def frame_prf(pred, ref):
    """Pooled frame-level precision / recall / F1 on boolean (T, 88) arrays."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    tp = int((pred & ref).sum()); fp = int((pred & ~ref).sum()); fn = int((~pred & ref).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), tp=tp, fp=fp, fn=fn)


def note_prf(ref_notes, est_notes, with_offset):
    """mir_eval note-level metrics (50 ms onset tolerance; offsets within 20%)."""
    import mir_eval
    ref = np.asarray([(a, max(b, a + 0.01), p) for a, b, p in ref_notes], float).reshape(-1, 3)
    est = np.asarray(est_notes, float).reshape(-1, 3)
    if len(ref) == 0:
        return None
    if len(est) == 0:
        return (0.0, 0.0, 0.0)
    est = est.copy(); est[:, 1] = np.maximum(est[:, 1], est[:, 0] + 0.01)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref[:, :2], librosa.midi_to_hz(ref[:, 2]), est[:, :2], librosa.midi_to_hz(est[:, 2]),
        onset_tolerance=0.05, offset_ratio=0.2 if with_offset else None)
    return (p, r, f)


def evaluate_notes(refs, ests):
    """Average per-file note metrics. refs/ests: lists of note lists."""
    out = {}
    for tag, off in (("note_onset", False), ("note_onset_offset", True)):
        vals = [note_prf(r, e, off) for r, e in zip(refs, ests)]
        vals = np.array([v for v in vals if v is not None])
        out[tag] = dict(precision=float(vals[:, 0].mean()), recall=float(vals[:, 1].mean()),
                        f1=float(vals[:, 2].mean())) if len(vals) else dict(precision=0, recall=0, f1=0)
    return out
