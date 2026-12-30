"""Turns a flat card into something that looks like a phone photo or a scan."""

from __future__ import annotations

import cv2
import numpy as np

from .templates import CARD_H, CARD_W

OUT_W, OUT_H = 1280, 960
CORNERS = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], np.float32)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def project(points, H) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def box_quad(box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def straighten(img, corners, size=(CARD_W, CARD_H)):
    """Undo the perspective. Used for reading text, never for the pixel analysis."""
    M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), box_quad((0, 0, *size)))
    return cv2.warpPerspective(img, M, size, flags=cv2.INTER_AREA)


def _desk(rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(50, 205) + rng.uniform(-28, 28, 3)
    kind = rng.integers(0, 3)
    if kind == 0:     # cloth or paper: soft blotches
        n = cv2.resize(rng.normal(0, 1, (24, 32, 1)).astype(np.float32), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    elif kind == 1:   # wood: long streaks
        n = cv2.resize(rng.normal(0, 1, (160, 5, 1)).astype(np.float32), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    else:             # plain table
        n = np.zeros((OUT_H, OUT_W), np.float32)
    return base + n[..., None] * rng.uniform(6, 20)


def capture(card: np.ndarray, rng: np.random.Generator):
    """Returns (photo, H) where H maps card coordinates to photo coordinates."""
    scan = rng.random() < .2
    width = rng.uniform(840, 1060)
    s = width / CARD_W
    c = np.array([OUT_W / 2, OUT_H / 2]) + rng.uniform(-1, 1, 2) * [60, 90]
    a = np.deg2rad(rng.uniform(-1, 1) if scan else rng.uniform(-6, 6))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = (CORNERS - [CARD_W / 2, CARD_H / 2]) * s @ R.T + c
    if not scan:
        dst = dst + rng.uniform(-1, 1, (4, 2)) * width * .025
    H = cv2.getPerspectiveTransform(CORNERS, dst.astype(np.float32))

    bg = np.full((OUT_H, OUT_W, 3), rng.uniform(225, 250), np.float64) if scan else _desk(rng)
    warped = cv2.warpPerspective(card, H, (OUT_W, OUT_H), flags=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), H, (OUT_W, OUT_H)) / 255.0
    if not scan:      # contact shadow
        sh = cv2.GaussianBlur(np.roll(alpha, (6, 5), (0, 1)), (0, 0), 9)
        bg = bg * (1 - .35 * sh[..., None])
    img = (bg * (1 - alpha[..., None]) + warped * alpha[..., None]).astype(np.float32)

    if not scan:
        yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
        gx, gy = rng.uniform(-.14, .14, 2)
        img *= (rng.uniform(.82, 1.06) + gx * (xx / OUT_W - .5) + gy * (yy / OUT_H - .5))[..., None]
        img *= rng.uniform(.95, 1.05, 3).astype(np.float32)
        if rng.random() < .25:   # glare
            gcx, gcy, r = rng.uniform(300, 980), rng.uniform(220, 740), rng.uniform(50, 130)
            img += (rng.uniform(25, 80) * np.exp(-((xx - gcx) ** 2 + (yy - gcy) ** 2) / (2 * r * r)))[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.35, .9))
    # shot noise grows with brightness; read noise does not. Slight blur mimics demosaicing.
    img = np.clip(img, 0, 255)
    sigma = np.sqrt(rng.uniform(.4, 3.0) + img * rng.uniform(.004, .05)) * (.5 if scan else 1)
    noise = cv2.GaussianBlur(rng.standard_normal(img.shape, np.float32) * sigma.astype(np.float32), (0, 0), .5) * 1.5
    img = img + noise
    if rng.random() < .5:   # phone sharpening
        img = img + rng.uniform(.2, .7) * (img - cv2.GaussianBlur(img, (0, 0), 1.2))
    return jpeg(np.clip(img, 0, 255).astype(np.uint8), rng.integers(86, 98)), H


def benign_local(img: np.ndarray, quads: list, rng: np.random.Generator) -> np.ndarray:
    """Harmless local changes, applied to genuine AND forged photos at the same rate.

    In v1 a compression patch appeared only on forged cards, so the model learned the
    patch. Applying it to both classes means it no longer says anything about the label.
    """
    out = img.copy()
    q = quads[rng.integers(len(quads))] + rng.uniform(-15, 15, (1, 2))
    x0, y0 = np.maximum(q.min(0).astype(int) - 8, 0)
    x1, y1 = q.max(0).astype(int) + 8
    patch = out[y0:y1, x0:x1]
    if patch.size == 0:
        return out
    if rng.random() < .6:
        patch = jpeg(patch, rng.integers(35, 80))
    else:                    # a smudge on the lens or card
        patch = cv2.GaussianBlur(patch, (0, 0), rng.uniform(.5, 1.0))
    out[y0:y1, x0:x1] = patch
    return out


def editor_save(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A second save. Both classes get it, so 'saved twice' is not a clue either."""
    f = img.astype(np.float32)
    if rng.random() < .3:
        f = (f - 128) * rng.uniform(.88, 1.12) + 128 + rng.uniform(-14, 14)
    return jpeg(np.clip(f, 0, 255).astype(np.uint8), rng.integers(80, 98))


def transport(img: np.ndarray, rng: np.random.Generator):
    """How the file reaches us. Returns (image, scale)."""
    r = rng.random()
    if r < .45:
        return img, 1.0
    if r < .75:
        return jpeg(img, rng.integers(60, 95)), 1.0
    s = rng.uniform(.75, 1.0)   # messaging app: smaller, then compressed
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return jpeg(small, rng.integers(65, 88)), s
