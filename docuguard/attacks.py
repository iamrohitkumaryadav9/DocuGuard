"""Realistic edits, made on the photo of a card, as a forger with an image editor would.

Every attack takes the captured photo and returns (forged photo, list of edited quads).
Nothing is stamped on top to make detection easier: whatever traces remain (noise that
does not match, a broken JPEG grid, softer edges) are traces the edit really leaves.
"""

from __future__ import annotations

import datetime as dt
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .capture import box_quad, capture, jpeg, project
from .issuer import Record
from .render import Card, load_font, portrait, render_card, value_text
from .templates import CARD_H, CARD_W, SEEN

TEXT_KEYS = ["surname", "given", "dob", "id_number", "issue", "expiry"]
DIGIT_KEYS = ["dob", "id_number", "issue", "expiry"]


# --- helpers ----------------------------------------------------------------
def _roi(quads, shape, pad=14):
    p = np.concatenate(quads)
    x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - pad, 0)
    x1, y1 = np.ceil(p.max(0)).astype(int) + pad
    return x0, y0, min(x1, shape[1]), min(y1, shape[0])


def _warp_alpha(alpha_card, H, shape):
    return cv2.warpPerspective(alpha_card, H, (shape[1], shape[0]), flags=cv2.INTER_AREA)


def _text_alpha(glyphs) -> np.ndarray:
    """glyphs: list of (text, origin, font). Returns a card-sized mask of the ink."""
    im = Image.new("L", (CARD_W, CARD_H), 0)
    d = ImageDraw.Draw(im)
    for text, origin, font in glyphs:
        d.text(origin, text, font=font, fill=255)
    return np.asarray(im)


def _feather(quad, shape, blur) -> np.ndarray:
    m = np.zeros(shape[:2], np.float32)
    cv2.fillConvexPoly(m, np.round(quad).astype(np.int32), 1.0, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), blur) if blur > .2 else m


def _erase(img, ink, roi):
    """Remove ink by filling from the surroundings, like an editor's healing brush."""
    x0, y0, x1, y1 = roi
    m = cv2.dilate((ink[y0:y1, x0:x1] > 12).astype(np.uint8), np.ones((5, 5), np.uint8))
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.inpaint(img[y0:y1, x0:x1].copy(), m, 4, cv2.INPAINT_TELEA)
    return out


def _ink_colour(img, ink, default):
    px = img[ink > 215]
    return np.median(px, 0) if len(px) > 20 else np.array(default, np.float64)


def _draw_ink(img, ink_new, colour, rng, roi):
    x0, y0, x1, y1 = roi
    a = cv2.GaussianBlur(ink_new[y0:y1, x0:x1].astype(np.float32) / 255, (0, 0), rng.uniform(.4, .95))[..., None]
    a = np.clip(a * rng.uniform(.95, 1.05), 0, 1)
    out = img.astype(np.float32).copy()
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + np.asarray(colour, np.float32) * a
    return out


def _maybe_noise(f, quads, rng, p=.5):
    """About half of forgers try to hide the edit by adding noise."""
    if rng.random() < p:
        x0, y0, x1, y1 = _roi(quads, f.shape, 4)
        n = cv2.GaussianBlur(rng.normal(0, 1, (y1 - y0, x1 - x0, 3)).astype(np.float32), (0, 0), .5) * 1.5
        f[y0:y1, x0:x1] += n * rng.uniform(.8, 3.2)
    return np.clip(f, 0, 255).astype(np.uint8)


def _new_value(key, rec: Record, rng: random.Random) -> Record:
    new = Record.random(rng, rec.nationality)
    out = Record(**vars(rec))
    while getattr(new, key) == getattr(rec, key):
        new = Record.random(rng, rec.nationality)
    setattr(out, key, getattr(new, key))
    return out


def _digit_change(card: Card, key: str, rng: random.Random):
    """Pick one digit of a date or ID number and a different digit to replace it with."""
    text = card.fields[key].text
    spots = [i for i, c in enumerate(text) if c.isdigit()]
    rng.shuffle(spots)
    for i in spots:
        options = list("0123456789".replace(text[i], ""))
        rng.shuffle(options)
        for ch in options:
            new = text[:i] + ch + text[i + 1:]
            if key == "id_number":
                return i, new
            try:
                d = dt.datetime.strptime(new.title(), card.template.date_format)
                if 1940 <= d.year <= 2045:
                    return i, new
            except ValueError:
                pass
    raise ValueError("no valid digit change")


# --- text attacks -----------------------------------------------------------
def make_donor(card, record, rng, prng):
    """A photo of another card with the same design, to steal a field from."""
    donor = render_card(card.template, record, prng)
    return (donor, *capture(donor.image, rng))


def field_splice(img, H, card, rng, prng, key=None, donor=None):
    """Paste a field from a photo of another card, colour-matched to this one."""
    key = key or prng.choice(TEXT_KEYS)
    donor, dimg, dH = donor or make_donor(card, _new_value(key, card.record, prng), rng, prng)
    a, b = card.fields[key].box, donor.fields[key].box
    box = (min(a[0], b[0]) - 6, min(a[1], b[1]) - 5, max(a[2], b[2]) + 6, max(a[3], b[3]) + 5)
    M = H @ np.linalg.inv(dH)
    patch = cv2.warpPerspective(dimg, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR).astype(np.float32)
    quad = project(box_quad(box), H)
    m = _feather(quad, img.shape, rng.uniform(0, 1.6))
    band = (m > .5) & (cv2.erode((m > .5).astype(np.uint8), np.ones((7, 7))) == 0)
    if band.sum() > 30:   # match brightness and colour along the seam
        patch *= (np.median(img[band], 0) / np.maximum(np.median(patch[band], 0), 1)).astype(np.float32)
    out = img * (1 - m[..., None]) + patch * m[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), [quad]


def field_retype(img, H, card, rng, prng, key=None):
    """Erase a whole value and type a new one in the same or a similar font."""
    t, key = card.template, key or prng.choice(TEXT_KEYS)
    f, font = card.fields[key], load_font(card.template.font, card.size)
    text = value_text(t, _new_value(key, card.record, prng), key)
    if prng.random() < .3:
        # training fonts only: fonts reserved for the new-design tests must never leak into training
        new_font = load_font(prng.choice(sorted({x.font for x in SEEN} - {t.font})), card.size)
    else:
        new_font = font
    old = _warp_alpha(_text_alpha([(f.text, f.origin, font)]), H, img.shape)
    o = (f.origin[0] + prng.uniform(-1, 1), f.origin[1] + prng.uniform(-1, 1))
    new_card = _text_alpha([(text, o, new_font)])
    ys, xs = np.nonzero(new_card > 40)
    box = (min(f.box[0], xs.min()) - 2, min(f.box[1], ys.min()) - 2, max(f.box[2], xs.max()) + 2, max(f.box[3], ys.max()) + 2)
    quad = project(box_quad(box), H)
    roi = _roi([quad], img.shape)
    out = _draw_ink(_erase(img, old, roi), _warp_alpha(new_card, H, img.shape), _ink_colour(img, old, t.ink), rng, roi)
    return _maybe_noise(out, [quad], rng), [quad]


def digit_edit(img, H, card, rng, prng, key=None):
    """Change a single digit of a date or the ID number."""
    key = key or prng.choice(DIGIT_KEYS)
    f, font = card.fields[key], load_font(card.template.font, card.size)
    i, new = _digit_change(card, key, prng)
    cb = f.chars[i]
    origin = (f.origin[0] + font.getlength(f.text[:i]), f.origin[1])
    old = _warp_alpha(_text_alpha([(f.text[i], origin, font)]), H, img.shape)
    ink = _warp_alpha(_text_alpha([(new[i], origin, font)]), H, img.shape)
    quad = project(box_quad((cb[0] - 3, cb[1] - 3, cb[2] + 3, cb[3] + 3)), H)
    roi = _roi([quad], img.shape)
    out = _draw_ink(_erase(img, old, roi), ink, _ink_colour(img, old, card.template.ink), rng, roi)
    return _maybe_noise(out, [quad], rng), [quad]


def digit_copy_move(img, H, card, rng, prng, only=None):
    """Copy a digit from elsewhere on the same photo. Noise and colour match perfectly."""
    pool = [(k, i, c) for k in ("id_number", "dob", "issue", "expiry")
            for i, c in enumerate(card.fields[k].text) if c.isdigit()]
    for _ in range(60):
        key = only or prng.choice(DIGIT_KEYS)
        i, new = _digit_change(card, key, prng)
        src = [(k, j) for k, j, c in pool if c == new[i] and (k, j) != (key, i)]
        if src:
            break
    else:
        return digit_edit(img, H, card, rng, prng, only)
    k, j = prng.choice(src)
    f, font = card.fields[key], load_font(card.template.font, card.size)
    ox, oy = (card.fields[k].origin[0] + font.getlength(card.fields[k].text[:j]), card.fields[k].origin[1])
    tx, ty = f.origin[0] + font.getlength(f.text[:i]), f.origin[1]
    a, b = f.chars[i], card.fields[k].chars[j]
    box = (min(a[0], b[0] - ox + tx) - 1, min(a[1], b[1] - oy + ty) - 2,
           max(a[2], b[2] - ox + tx) + 1, max(a[3], b[3] - oy + ty) + 2)
    quad = project(box_quad(box), H)
    src_quad = project(box_quad((box[0] - tx + ox, box[1] - ty + oy, box[2] - tx + ox, box[3] - ty + oy)), H)
    shift = np.round(quad.mean(0) - src_quad.mean(0)).astype(int)   # editors move whole pixels
    moved = np.roll(img, (shift[1], shift[0]), (0, 1)).astype(np.float32)
    m = _feather(quad, img.shape, rng.uniform(.3, 1.2))[..., None]
    return np.clip(img * (1 - m) + moved * m, 0, 255).astype(np.uint8), [quad]


# --- photo attacks ----------------------------------------------------------
def _donor_photo(card, prng, rng):
    """Another face, saved at some other size and quality before it is pasted."""
    face = portrait(prng)
    s = rng.uniform(.6, 1.6)
    face = cv2.resize(face, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return jpeg(face, rng.integers(60, 96)).astype(np.float32)


def _photo_layer(img, H, card, face):
    x0, y0, x1, y1 = card.template.photo
    S = np.array([[(x1 - x0) / face.shape[1], 0, x0], [0, (y1 - y0) / face.shape[0], y0], [0, 0, 1]], np.float64)
    return cv2.warpPerspective(face, H @ S, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)


def photo_swap(img, H, card, rng, prng):
    layer = _photo_layer(img, H, card, _donor_photo(card, prng, rng))
    x0, y0, x1, y1 = card.template.photo
    quad = project(box_quad((x0 + 1, y0 + 1, x1 - 1, y1 - 1)), H)
    m = _feather(quad, img.shape, rng.uniform(0, 1.4))[..., None]
    gain = rng.uniform(.88, 1.06, 3) * rng.uniform(.95, 1.03)
    out = _maybe_noise(img * (1 - m) + np.clip(layer * gain, 0, 255) * m, [quad], rng)
    return out, [quad]


def photo_blend(img, H, card, rng, prng):
    """Face-swap style: only the face area changes, blended softly into the old photo."""
    layer = _photo_layer(img, H, card, _donor_photo(card, prng, rng))
    x0, y0, x1, y1 = card.template.photo
    w, h = x1 - x0, y1 - y0
    m = np.zeros((CARD_H, CARD_W), np.float32)
    c = (int(x0 + w * .5), int(y0 + h * rng.uniform(.4, .48)))
    ax = (int(w * rng.uniform(.26, .34)), int(h * rng.uniform(.26, .34)))
    cv2.ellipse(m, c, ax, 0, 0, 360, 1.0, -1)
    m = _warp_alpha(cv2.GaussianBlur(m, (0, 0), rng.uniform(3, 9)), H, img.shape)[..., None] * rng.uniform(.65, 1)
    quad = project(box_quad((c[0] - ax[0], c[1] - ax[1], c[0] + ax[0], c[1] + ax[1])), H)
    old, new = (img * m).sum((0, 1)), (layer * m).sum((0, 1))   # move the new face towards the old colours
    layer = np.clip(layer * (1 + rng.uniform(.5, 1) * (old / np.maximum(new, 1) - 1)), 0, 255)
    return np.clip(img * (1 - m) + layer * m, 0, 255).astype(np.uint8), [quad]


# --- held-out attack ----------------------------------------------------------
def neural_text(img, H, card, rng, prng):
    """A small neural network repaints the whole text area with a new value.

    Used ONLY for testing, to see how the detector copes with an attack it never met.
    The network is ours and tiny. It is not a diffusion model.
    """
    from .neural_edit import repaint
    t, key = card.template, prng.choice(TEXT_KEYS)
    f, font = card.fields[key], load_font(card.template.font, card.size)
    text = value_text(t, _new_value(key, card.record, prng), key)
    ink_card = _text_alpha([(text, f.origin, font)])
    ys, xs = np.nonzero(ink_card > 40)
    box = (min(f.box[0], xs.min()) - 4, min(f.box[1], ys.min()) - 4, max(f.box[2], xs.max()) + 4, max(f.box[3], ys.max()) + 4)
    quad = project(box_quad(box), H)
    old = _warp_alpha(_text_alpha([(f.text, f.origin, font)]), H, img.shape)
    out = repaint(img, quad, _warp_alpha(ink_card, H, img.shape), _ink_colour(img, old, t.ink))
    return out, [quad]


TRAIN_ATTACKS = {f.__name__: f for f in
                 (field_splice, field_retype, digit_edit, digit_copy_move, photo_swap, photo_blend)}
HELD_OUT = {"neural_text": neural_text}
ATTACKS = TRAIN_ATTACKS | HELD_OUT
