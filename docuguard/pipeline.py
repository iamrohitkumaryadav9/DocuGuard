"""The whole process: find the card, inspect the pixels, check the facts, decide."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from . import logic
from .capture import box_quad, project, straighten
from .nets import FIND_SIZE, LAYOUT_SIZE, SmallUNet, TamperNet, soft_argmax
from .templates import CARD_H, CARD_W
from .tiles import TILE_H, TILE_W, centres, cut

MODELS = Path(__file__).parent.parent / "models"


@dataclass
class Region:
    kind: str            # "text" or "photo"
    quad: np.ndarray     # in photo coordinates
    box: tuple           # in straightened card coordinates
    score: float = 0.0


@dataclass
class Result:
    decision: str        # "accept", "review" or "reject"
    reasons: list
    pixel_score: float   # 0 to 1, higher means more likely edited
    checks: list
    regions: list
    corners: np.ndarray | None = None
    pixel_status: str = "unknown"
    mask: np.ndarray | None = field(default=None, repr=False)

    def as_dict(self) -> dict:
        return {
            "decision": self.decision, "reasons": self.reasons, "pixel_score": round(self.pixel_score, 4),
            "pixel_status": self.pixel_status,
            "checks": [asdict(c) for c in self.checks],
            "regions": [{"kind": r.kind, "score": round(r.score, 4), "quad": np.round(r.quad, 1).tolist()} for r in self.regions],
        }


def plausible_card(c: np.ndarray, picture_area: float) -> bool:
    """A photographed card is a slightly skewed rectangle about 1.59 times as wide as it is high."""
    top, right, bottom, left = (max(np.linalg.norm(c[i] - c[(i + 1) % 4]), 1e-6) for i in range(4))
    aspect = (top + bottom) / (left + right)
    return bool(cv2.contourArea(c.astype(np.float32)) > .12 * picture_area and cv2.isContourConvex(np.round(c).astype(np.int32))
                and .84 < top / bottom < 1.19 and .84 < left / right < 1.19 and 1.2 < aspect < 2.1)


def join_words(boxes: list) -> list:
    """Parts of one value that were found separately ("2001-5582" next to "9954") become one box."""
    out = []
    for b in sorted(boxes):
        for i, o in enumerate(out):
            height = max(o[3] - o[1], b[3] - b[1])
            same_line = min(o[3], b[3]) - max(o[1], b[1]) > .5 * height
            if same_line and b[0] - o[2] < 1.1 * height:
                out[i] = (min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3]))
                break
        else:
            out.append(b)
    return out


def _load(net, path):
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


class DocuGuard:
    def __init__(self, models: Path = MODELS, tamper: str = "tamper_seed0.pt"):
        self.finder = _load(SmallUNet(4), models / "card_finder.pt")
        self.layout = _load(SmallUNet(4, 12), models / "layout_finder.pt")
        self.tamper = _load(TamperNet(), models / tamper)
        cfg = models / "thresholds.json"
        t = json.loads(cfg.read_text()) if cfg.exists() else {"review": .5, "reject": .9}
        self.t_review, self.t_reject = t["review"], t["reject"]

    # --- step 1: where is the card, and what is on it? -----------------------
    def find_card(self, img):
        h, w = img.shape[:2]
        x = cv2.resize(img, FIND_SIZE, interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            xy, _ = soft_argmax(self.finder(torch.from_numpy(x.transpose(2, 0, 1).copy())[None]))
        c = xy[0].numpy() * [w, h]
        return c, plausible_card(c, w * h)

    def find_regions(self, img, corners):
        """Returns (regions, qr_box). Works from shapes, so it does not need to know the card design."""
        flat = straighten(img, corners, LAYOUT_SIZE)
        with torch.inference_mode():
            seg = self.layout(torch.from_numpy(flat.transpose(2, 0, 1).copy())[None]).argmax(1)[0].numpy().astype(np.uint8)
        sx, sy = CARD_W / seg.shape[1], CARD_H / seg.shape[0]
        back = cv2.getPerspectiveTransform(box_quad((0, 0, CARD_W, CARD_H)), np.asarray(corners, np.float32))
        regions, qr = [], None
        for cls, min_area in ((1, 12), (2, 500), (3, 500)):
            m = (seg == cls).astype(np.uint8)
            if cls == 1:                 # join the letters and words of one value
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
            n, _, st, _ = cv2.connectedComponentsWithStats(m)
            found = sorted((s for s in st[1:n] if s[4] >= min_area), key=lambda s: -s[4])
            boxes = [(x * sx, y * sy, (x + w) * sx, (y + h) * sy) for x, y, w, h, _ in found[:24 if cls == 1 else 1]]
            for box in join_words(boxes) if cls == 1 else boxes:
                if cls == 3:
                    qr = box
                else:
                    regions.append(Region("text" if cls == 1 else "photo", project(box_quad(box), back), box))
        return regions, qr

    # --- step 2: pixels ----------------------------------------------------------
    def score_regions(self, img, regions, want_mask=False):
        tiles, owner, at = [], [], []
        for i, r in enumerate(regions):
            for c in centres(r.quad, r.kind):
                t, x0, y0 = cut(img, c)
                tiles.append(t)
                owner.append(i)
                at.append((x0, y0))
        mask = np.zeros(img.shape[:2], np.float32) if want_mask else None
        if not tiles:
            return mask
        with torch.inference_mode():
            s, m = self.tamper(torch.from_numpy(np.stack(tiles).transpose(0, 3, 1, 2).copy()))
        s = torch.sigmoid(s).numpy()
        for i, p in zip(owner, s):
            regions[i].score = max(regions[i].score, float(p))
        if want_mask:
            for (x0, y0), mm, p in zip(at, torch.sigmoid(m)[:, 0].numpy(), s):
                if p < self.t_review:        # below the calibrated limit the mask is only noise
                    continue
                big = cv2.resize(mm, (TILE_W, TILE_H))
                X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + TILE_W, img.shape[1]), min(y0 + TILE_H, img.shape[0])
                if X1 > X0 and Y1 > Y0:
                    a = mask[Y0:Y1, X0:X1]
                    np.maximum(a, big[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], out=a)
        return mask

    # --- step 3: facts -------------------------------------------------------------
    def check_facts(self, img, corners, regions, qr_box):
        flat = straighten(img, corners)

        def crop(b, pad):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            return flat[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]
        payload = logic.read_qr(img, crop(qr_box, 14) if qr_box else None)
        lines = logic.read_lines([c for c in (crop(r.box, 6) for r in regions if r.kind == "text") if min(c.shape[:2]) > 5])
        photo = next((crop(r.box, 0) for r in regions if r.kind == "photo"), None)
        return logic.run_checks(payload, lines, photo)

    def __call__(self, img: np.ndarray, want_mask=False) -> Result:
        """img: RGB uint8 array."""
        side = max(img.shape[:2])
        if side > 2200:                      # keep memory bounded; ordinary uploads are untouched
            img = cv2.resize(img, None, fx=2200 / side, fy=2200 / side, interpolation=cv2.INTER_AREA)
        corners, ok = self.find_card(img)
        regions, qr = self.find_regions(img, corners) if ok else ([], None)
        if not ok or not any(r.kind == "text" for r in regions):
            return Result("review", ["No supported card found in the picture"], 0.0, [], [],
                          mask=np.zeros(img.shape[:2], np.float32) if want_mask else None)
        mask = self.score_regions(img, regions, want_mask)
        checks = self.check_facts(img, corners, regions, qr)
        score = max(r.score for r in regions)
        status = "fail" if score >= self.t_reject else "unknown" if score >= self.t_review else "pass"
        return Result(*self.decide(score, checks), score, checks, regions, corners, status, mask)

    def decide(self, score: float, checks: list):
        failed = [c.detail for c in checks if c.status == "fail"]
        unknown = [c.detail for c in checks if c.status == "unknown"]
        if failed or score >= self.t_reject:
            return "reject", failed + (["Pixels look edited"] if score >= self.t_reject else [])
        if unknown or score >= self.t_review:
            return "review", unknown + (["Pixels look slightly unusual"] if score >= self.t_review else [])
        return "accept", ["All checks passed"]


def overlay(img: np.ndarray, result: Result, limit: float) -> np.ndarray:
    """Red where the network sees editing, plus a box around each field that scores above `limit`."""
    if result.mask is None:
        raise ValueError("run the pipeline with want_mask=True")
    if img.shape[:2] != result.mask.shape:
        img = cv2.resize(img, result.mask.shape[::-1], interpolation=cv2.INTER_AREA)
    a = np.clip((result.mask - .3) / .7, 0, 1)[..., None] * .65
    out = (img * (1 - a) + np.array([230, 30, 30]) * a).astype(np.uint8)
    for r in result.regions:
        if r.score >= limit:
            cv2.polylines(out, [np.round(r.quad).astype(np.int32)], True, (230, 30, 30), 2, cv2.LINE_AA)
    return np.ascontiguousarray(out)
