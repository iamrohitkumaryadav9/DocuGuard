"""The three networks. All are small and trained from scratch on a CPU."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FIND_SIZE, LAYOUT_SIZE = (256, 192), (480, 304)   # input sizes (width, height) of the two finders


def conv(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class TamperNet(nn.Module):
    """Looks at one full-resolution tile and answers two questions: edited or not, and where.

    Input is RGB plus three fixed high-pass filters (from the SRM family used in image
    forensics). They remove the picture content and leave the noise, where edits show up.
    """

    def __init__(self, residual: bool = True):
        super().__init__()
        k = torch.zeros(3, 1, 5, 5)
        k[0, 0, 1:4, 1:4] = torch.tensor([[-1., 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4
        k[1, 0] = torch.tensor([[-1., 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                                [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]) / 12
        k[2, 0, 2, 1:4] = torch.tensor([1., -2, 1]) / 2
        # Training runs in 16-bit, which rounds these twelfths. Rounding them here makes the filter
        # identical in 16-bit and 32-bit. Without this, card AUC fell from 0.89 to 0.78 in normal use.
        self.register_buffer("srm", k.to(torch.bfloat16).float())
        self.residual = residual
        self.s1 = nn.Sequential(conv(6 if residual else 3, 16), conv(16, 16))
        self.s2 = nn.Sequential(conv(16, 32, 2), conv(32, 32))
        self.s4 = nn.Sequential(conv(32, 64, 2), conv(64, 64))
        self.s8 = nn.Sequential(conv(64, 96, 2), conv(96, 96, d=2))
        self.lat = nn.Conv2d(64, 48, 1)
        self.top = nn.Conv2d(96, 48, 1)
        self.mask = nn.Sequential(conv(48, 32), nn.Conv2d(32, 1, 1))
        self.drop = nn.Dropout(.2)
        self.head = nn.Linear(193, 1)

    def forward(self, x):
        """x: uint8 or float RGB in 0..255, shape (N, 3, H, W). Returns (score logit, mask logits at 1/4)."""
        x = x.float()
        z = x / 127.5 - 1
        if self.residual:
            grey = (x * x.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
            z = torch.cat([z, F.conv2d(grey, self.srm, padding=2).clamp(-8, 8) / 4], 1)
        a = self.s4(self.s2(self.s1(z)))
        b = self.s8(a)
        up = F.interpolate(self.top(b), size=a.shape[-2:], mode="bilinear", align_corners=False)
        m = self.mask(F.relu(self.lat(a) + up))
        # a one-digit edit covers very little of the tile, so the strongest mask pixels go in directly
        peak = m.flatten(1).topk(12, 1).values.mean(1, keepdim=True)
        p = torch.cat([b.mean((2, 3)), b.amax((2, 3)), peak], 1)
        return self.head(self.drop(p)).squeeze(1), m


class SmallUNet(nn.Module):
    """Used twice: to find the card's corners, and to find text, photo and QR on the card."""

    def __init__(self, out: int, c: int = 16):
        super().__init__()
        self.d1, self.d2, self.d3 = conv(3, c, 2), nn.Sequential(conv(c, c * 2, 2), conv(c * 2, c * 2)), \
            nn.Sequential(conv(c * 2, c * 4, 2), conv(c * 4, c * 4))
        self.d4 = nn.Sequential(conv(c * 4, c * 6, 2), conv(c * 6, c * 6, d=2), conv(c * 6, c * 6, d=4))
        self.u3, self.u2, self.u1 = conv(c * 10, c * 4), conv(c * 6, c * 2), conv(c * 3, c * 2)
        self.out = nn.Conv2d(c * 2, out, 1)

    def forward(self, x):
        def up(t, like):
            return torch.cat([F.interpolate(t, size=like.shape[-2:], mode="bilinear", align_corners=False), like], 1)
        a = self.d1(x.float() / 127.5 - 1)
        b = self.d2(a)
        c = self.d3(b)
        y = self.u3(up(self.d4(c), c))
        return self.out(self.u1(up(self.u2(up(y, b)), a)))


def soft_argmax(heat):
    """Heatmaps (N, K, H, W) -> coordinates (N, K, 2) in 0..1."""
    n, k, h, w = heat.shape
    p = heat.view(n, k, -1).softmax(-1).view(n, k, h, w)
    xs = (torch.arange(w, device=heat.device) + .5) / w
    ys = (torch.arange(h, device=heat.device) + .5) / h
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1), p
