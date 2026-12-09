"""Inference helpers shared by train / evaluate / transcribe."""
import numpy as np
import torch

from .model import build_model


@torch.no_grad()
def predict_probs(model, spec, device, chunk=1500, ctx=96):
    """spec: (T, F) -> (onset_prob, frame_prob), each (T, 88). Long files are
    processed in overlapping chunks and only the centre of each chunk is kept."""
    model.eval()
    T = len(spec)
    x_all = torch.from_numpy(np.asarray(spec, np.float32))
    on_out = np.zeros((T, 88), np.float32); fr_out = np.zeros((T, 88), np.float32)
    for s in range(0, T, chunk):
        a, b = max(0, s - ctx), min(T, s + chunk + ctx)
        out = model(x_all[a:b].unsqueeze(0).to(device))
        on = torch.sigmoid(out["onset"][0].float()).cpu().numpy()
        fr = torch.sigmoid(out["frame"][0].float()).cpu().numpy()
        e = min(T, s + chunk)
        on_out[s:e] = on[s - a:e - a]; fr_out[s:e] = fr[s - a:e - a]
    return on_out, fr_out


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["size"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
