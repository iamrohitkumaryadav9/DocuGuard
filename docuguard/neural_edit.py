"""A tiny neural text painter, used to make a forgery type the detector never trains on.

It sees a photo patch with the text area blanked out, plus the shape and colour of the
new text, and paints the missing pixels. Train it with:  python -m docuguard.neural_edit
"""

from __future__ import annotations

import functools
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .capture import _desk, box_quad, capture, project  # noqa: F401

WEIGHTS = Path(__file__).parent.parent / "models" / "neural_text_painter.pt"


class Painter(nn.Module):
    def __init__(self, c=24):
        super().__init__()

        def block(i, o, s=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(4, o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.SiLU())
        self.a, self.b, self.c = block(8, c), block(c, c * 2, 2), block(c * 2, c * 4, 2)
        self.d = block(c * 4, c * 4, 2)
        self.u3, self.u2, self.u1 = block(c * 8, c * 2), block(c * 4, c), block(c * 2, c)
        self.out = nn.Conv2d(c, 3, 3, 1, 1)

    def forward(self, x):
        def up(t, like):
            return F.interpolate(t, size=like.shape[-2:], mode="bilinear", align_corners=False)
        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        d = self.d(c)
        y = self.u3(torch.cat([up(d, c), c], 1))
        y = self.u2(torch.cat([up(y, b), b], 1))
        y = self.u1(torch.cat([up(y, a), a], 1))
        return x[:, :3] + self.out(y)


def make_input(img, hole, ink, colour):
    """Channels: photo with the hole filled by its mean, hole mask, ink mask, ink colour."""
    f = img.astype(np.float32) / 255
    h = hole.astype(np.float32)[..., None]
    mean = (f * (1 - h)).sum((0, 1)) / max((1 - h).sum(), 1)
    base = f * (1 - h) + mean * h
    col = np.broadcast_to(np.asarray(colour, np.float32) / 255, f.shape)
    return np.concatenate([base, h, ink.astype(np.float32)[..., None] / 255, col], 2).transpose(2, 0, 1)


@functools.lru_cache(maxsize=1)
def _model():
    m = Painter()
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return m.eval()


def repaint(img, quad, ink, colour):
    p = quad
    x0, y0 = np.maximum(p.min(0).astype(int) - 24, 0)
    x1, y1 = p.max(0).astype(int) + 24
    w, h = (x1 - x0 + 7) // 8 * 8, (y1 - y0 + 7) // 8 * 8
    x0, y0 = min(x0, img.shape[1] - w), min(y0, img.shape[0] - h)
    hole = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(hole, np.round(quad).astype(np.int32), 1)
    s = np.s_[y0:y0 + h, x0:x0 + w]
    with torch.no_grad():
        y = _model()(torch.from_numpy(make_input(img[s], hole[s], ink[s], colour))[None])[0].numpy()
    soft = cv2.GaussianBlur(hole[s].astype(np.float32), (0, 0), 1.0)[..., None]
    out = img.copy()
    out[s] = np.clip(img[s] * (1 - soft) + y.transpose(1, 2, 0) * 255 * soft, 0, 255).astype(np.uint8)
    return out


def train(cards=260, steps=1500, seed=77):
    from .attacks import TEXT_KEYS, _ink_colour, _text_alpha, _warp_alpha
    from .issuer import Record
    from .render import load_font, render_card
    from .templates import SEEN
    torch.manual_seed(seed)
    X, Y, M = [], [], []
    for i in range(cards):
        prng, rng = random.Random(900_000 + i), np.random.default_rng(900_000 + i)
        t = SEEN[i % len(SEEN)]
        card = render_card(t, Record.random(prng, t.nationality), prng)
        img, H = capture(card.image, rng)
        for k in TEXT_KEYS:
            f = card.fields[k]
            ink = _warp_alpha(_text_alpha([(f.text, f.origin, load_font(t.font, card.size))]), H, img.shape)
            quad = project(box_quad((f.box[0] - 4, f.box[1] - 4, f.box[2] + 4, f.box[3] + 4)), H)
            cx, cy = quad.mean(0).astype(int)
            x0, y0 = np.clip(cx - 96, 0, img.shape[1] - 192), np.clip(cy - 40, 0, img.shape[0] - 80)
            hole = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(hole, np.round(quad).astype(np.int32), 1)
            s = np.s_[y0:y0 + 80, x0:x0 + 192]
            X.append(make_input(img[s], hole[s], ink[s], _ink_colour(img, ink, t.ink)))
            Y.append(img[s].transpose(2, 0, 1).astype(np.float32) / 255)
            M.append(hole[s][None].astype(np.float32))
    X, Y, M = (torch.from_numpy(np.stack(a)) for a in (X, Y, M))
    net = Painter()
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for step in range(steps):
        j = torch.randint(0, len(X), (12,))
        y = net(X[j])
        w = M[j] + .05
        loss = ((y - Y[j]).abs() * w).sum() / w.sum() / 3
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if step % 250 == 0 or step == steps - 1:
            print(f"painter step {step} loss {loss.item():.4f}", flush=True)
    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(), WEIGHTS)


if __name__ == "__main__":
    train()
