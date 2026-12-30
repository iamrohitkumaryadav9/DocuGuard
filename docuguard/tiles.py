"""Cuts full-resolution tiles from the ORIGINAL photo, one or more per field.

The photo is never resized or straightened for this step, because resampling wipes out
the noise pattern that gives an edit away.
"""

from __future__ import annotations

import cv2
import numpy as np

TILE_H, TILE_W = 64, 224


def centres(quad, kind: str) -> list:
    q = np.asarray(quad, np.float32)
    if kind == "photo":                       # four rows, including the top and bottom edges
        top, bottom = q[:2].mean(0), q[2:].mean(0)
        return [top + (bottom - top) * f for f in (.1, .37, .63, .9)]
    left, right = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
    width = np.linalg.norm(right - left)
    if width <= TILE_W - 26:
        return [(left + right) / 2]
    u = (right - left) / width
    return [left + u * (TILE_W / 2 - 16), right - u * (TILE_W / 2 - 16)]


def cut(img: np.ndarray, centre) -> tuple:
    """Returns (tile, x0, y0). Pads by reflection if the tile hangs over the edge."""
    x0, y0 = int(round(centre[0] - TILE_W / 2)), int(round(centre[1] - TILE_H / 2))
    H, W = img.shape[:2]
    if 0 <= x0 <= W - TILE_W and 0 <= y0 <= H - TILE_H:
        return img[y0:y0 + TILE_H, x0:x0 + TILE_W], x0, y0
    pad = cv2.copyMakeBorder(img, TILE_H, TILE_H, TILE_W, TILE_W, cv2.BORDER_REFLECT_101)
    cx, cy = int(np.clip(x0 + TILE_W, 0, W + TILE_W)), int(np.clip(y0 + TILE_H, 0, H + TILE_H))
    return pad[cy:cy + TILE_H, cx:cx + TILE_W], cx - TILE_W, cy - TILE_H


def edit_mask(edits, x0, y0) -> np.ndarray:
    m = np.zeros((TILE_H, TILE_W), np.uint8)
    for e in edits:
        cv2.fillConvexPoly(m, np.round(np.asarray(e) - [x0, y0]).astype(np.int32), 1)
    return m
