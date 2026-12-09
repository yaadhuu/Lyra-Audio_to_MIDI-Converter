"""
Lyra v2 network: a compact CNN front-end + two BiGRU stacks (onset, frame) in
the spirit of "Onsets and Frames". The frame stack is conditioned on the onset
predictions, so repeated notes and note starts are modelled explicitly.

Compared with the old 26.7M-parameter CNN-BiLSTM-attention model:
  * ~10x fewer parameters, and far fewer FLOPs (frequency is pooled early, so
    the recurrent layers see a few hundred features instead of 10,752)
  * full time resolution is kept (no 4x time pooling + interpolation)
  * explicit onset head (the old model could not tell two repeated notes apart)
"""
import torch
import torch.nn as nn

from .features import N_BINS, N_KEYS, BINS_PER_SEMITONE

SIZES = {
    "small": dict(ch=(16, 32, 48), d=192, h=96),     # CPU-friendly
    "base":  dict(ch=(32, 64, 96), d=256, h=128),    # single consumer GPU
    "large": dict(ch=(48, 96, 128), d=384, h=192),   # bigger GPU / best accuracy
}


def _conv(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


class Lyra(nn.Module):
    def __init__(self, size="base", dropout=0.2):
        super().__init__()
        cfg = SIZES[size]
        c1, c2, c3 = cfg["ch"]
        d, h = cfg["d"], cfg["h"]
        self.size = size
        # input layout: (B, 1, T, F); pooling is over frequency only
        self.stem = nn.Sequential(
            *_conv(1, c1),
            nn.MaxPool2d((1, BINS_PER_SEMITONE)),          # 264 -> 88 (1 bin / key)
            *_conv(c1, c2), *_conv(c2, c2),
            nn.MaxPool2d((1, 2)),                           # 88 -> 44
            nn.Dropout(dropout),
            *_conv(c2, c3),
            nn.Dropout(dropout),
        )
        f_out = N_BINS // BINS_PER_SEMITONE // 2
        self.proj = nn.Sequential(
            nn.Linear(c3 * f_out, d), nn.LayerNorm(d), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.onset_rnn = nn.GRU(d, h, batch_first=True, bidirectional=True)
        self.onset_head = nn.Linear(2 * h, N_KEYS)
        self.frame_rnn = nn.GRU(d + N_KEYS, h, batch_first=True, bidirectional=True)
        self.frame_head = nn.Linear(2 * h, N_KEYS)
        # start from the class prior so training does not collapse to "predict nothing"
        nn.init.constant_(self.onset_head.bias, -5.0)
        nn.init.constant_(self.frame_head.bias, -3.5)

    def forward(self, x):
        """x: (B, T, F) in [0,1] -> dict(onset=(B,T,88), frame=(B,T,88)) logits."""
        B, T, _ = x.shape
        z = self.stem(x.unsqueeze(1))                     # (B, C, T, F')
        z = z.permute(0, 2, 1, 3).reshape(B, T, -1)       # (B, T, C*F')
        feat = self.proj(z)
        on_h, _ = self.onset_rnn(feat)
        onset = self.onset_head(on_h)
        fr_in = torch.cat([feat, torch.sigmoid(onset).detach().to(feat.dtype)], dim=-1)
        fr_h, _ = self.frame_rnn(fr_in)
        frame = self.frame_head(fr_h)
        return {"onset": onset, "frame": frame}


def build_model(size="base"):
    return Lyra(size)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
