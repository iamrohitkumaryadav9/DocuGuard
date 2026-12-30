"""Draws a genuine card, flat and clean. The camera comes later, in capture.py."""

from __future__ import annotations

import functools
import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np
import segno
from PIL import Image, ImageDraw, ImageFont

from .issuer import Record, photo_descriptor, sign_payload
from .templates import CARD_H, CARD_W, FIELD_LABELS, FONT_DIR, Template, format_id


@functools.lru_cache(maxsize=256)
def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """Fonts ship with the package, so cards look the same on Windows, macOS and Linux."""
    return ImageFont.truetype(str(FONT_DIR / name), size)


@dataclass
class FieldInfo:
    text: str
    box: tuple                       # x0, y0, x1, y1 of the inked value
    origin: tuple                    # where the text was drawn
    chars: list = field(default_factory=list)


@dataclass
class Card:
    image: np.ndarray
    template: Template
    record: Record
    fields: dict
    size: int
    portrait: np.ndarray


def portrait(rng: random.Random, w: int = 240, h: int = 312) -> np.ndarray:
    """A made-up face drawn from shapes. No real person is used anywhere."""
    s = 2
    W, H = w * s, h * s
    bg = tuple(rng.randint(175, 235) for _ in range(3))
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    tone = rng.random()
    skin = tuple(int(a + (b - a) * tone) for a, b in zip((242, 208, 184), (96, 62, 44)))
    shade = tuple(int(c * .82) for c in skin)
    hair = rng.choice([(24, 20, 18), (60, 38, 22), (120, 78, 40), (150, 150, 150), (180, 130, 70)])
    shirt = tuple(rng.randint(20, 210) for _ in range(3))
    cx, cy = W * rng.uniform(.46, .54), H * rng.uniform(.38, .46)
    rx, ry = W * rng.uniform(.19, .27), H * rng.uniform(.19, .25)
    style = rng.randint(0, 3)
    if style == 1:   # long hair behind the head
        d.rounded_rectangle([cx - rx * 1.35, cy - ry * 1.1, cx + rx * 1.35, cy + ry * 1.9], rx * .8, fill=hair)
    d.rectangle([cx - rx * .42, cy + ry * .7, cx + rx * .42, cy + ry * 1.55], fill=shade)
    sw = rng.uniform(1.6, 2.2)
    d.ellipse([cx - rx * sw, cy + ry * 1.3, cx + rx * sw, cy + ry * 4], fill=shirt)
    if rng.random() < .5:
        d.polygon([(cx - rx * .5, cy + ry * 1.34), (cx + rx * .5, cy + ry * 1.34), (cx, cy + ry * 1.95)], fill=skin)
    d.ellipse([cx - rx * 1.12, cy - ry * .15, cx - rx * .85, cy + ry * .25], fill=shade)
    d.ellipse([cx + rx * .85, cy - ry * .15, cx + rx * 1.12, cy + ry * .25], fill=shade)
    if style != 3:
        d.ellipse([cx - rx * 1.1, cy - ry * 1.2, cx + rx * 1.1, cy + ry * .5], fill=hair)
    d.ellipse([cx - rx, cy - ry * (.88 if style != 3 else 1), cx + rx, cy + ry], fill=skin)
    if style == 2:   # fringe
        d.pieslice([cx - rx * 1.02, cy - ry * 1.15, cx + rx * 1.02, cy + ry * .3], 180, 360, fill=hair)
    ey, ex, er = cy - ry * rng.uniform(.0, .12), rx * rng.uniform(.38, .5), rx * rng.uniform(.13, .18)
    iris = rng.choice([(50, 32, 20), (70, 90, 60), (60, 90, 130)])
    for sgn in (-1, 1):
        x = cx + sgn * ex
        d.ellipse([x - er * 1.4, ey - er * .8, x + er * 1.4, ey + er * .8], fill=(245, 245, 245))
        d.ellipse([x - er * .65, ey - er * .75, x + er * .65, ey + er * .75], fill=iris)
        d.line([x - er * 1.6, ey - er * 2, x + er * 1.6, ey - er * rng.uniform(1.9, 2.5)], fill=hair, width=int(er * .5))
    d.line([(cx, ey + er), (cx - rx * .1, cy + ry * .3), (cx + rx * .1, cy + ry * .32)], fill=shade, width=5)
    mw = rx * rng.uniform(.28, .48)
    d.arc([cx - mw, cy + ry * .38, cx + mw, cy + ry * .68], 15, 165, fill=(150, 62, 62), width=9)
    if rng.random() < .3:
        for sgn in (-1, 1):
            x = cx + sgn * ex
            d.ellipse([x - er * 2, ey - er * 1.8, x + er * 2, ey + er * 1.8], outline=(25, 25, 25), width=6)
        d.line([cx - ex + er * 2, ey, cx + ex - er * 2, ey], fill=(25, 25, 25), width=6)
    if rng.random() < .25:
        d.chord([cx - rx * .8, cy + ry * .1, cx + rx * .8, cy + ry * 1.02], 20, 160, fill=hair)
    a = cv2.resize(np.asarray(im), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    # soft side light plus skin-like texture, so the photo is not flat vector art
    nrng = np.random.default_rng(rng.getrandbits(32))
    light = np.linspace(rng.uniform(.82, 1.1), rng.uniform(.82, 1.1), w)[None, :, None]
    tex = cv2.resize(nrng.normal(0, 1, (h // 6, w // 6, 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(a * light, (0, 0), .8) + tex[..., None] * 4 + nrng.normal(0, 1.6, (h, w, 1))
    return np.clip(a, 0, 255).astype(np.uint8)


def _background(t: Template, rng: random.Random) -> Image.Image:
    base = tuple(int(np.clip(c + rng.randint(-8, 8), 0, 255)) for c in t.base)
    im = Image.new("RGB", (CARD_W, CARD_H), base)
    d = ImageDraw.Draw(im)
    ink = tuple(int(c * .9) for c in base)
    ph = rng.uniform(0, 6.28)
    if t.pattern == "waves":
        for i in range(-2, 34):
            d.line([(x, i * 20 + 14 * math.sin(x * .013 + i * .5 + ph)) for x in range(0, CARD_W + 8, 8)], fill=ink)
    elif t.pattern == "rings":
        ox, oy = rng.randint(300, 700), rng.randint(200, 450)
        for r in range(20, 900, 16):
            d.ellipse([ox - r, oy - r * .8, ox + r, oy + r * .8], outline=ink)
    elif t.pattern == "grid":
        for x in range(-600, CARD_W + 600, 24):
            d.line([(x, 0), (x + 420, CARD_H)], fill=ink)
            d.line([(x, 0), (x - 420, CARD_H)], fill=ink)
    else:
        for i in range(-2, 34):
            for sg in (1, -1):
                d.line([(x, i * 21 + sg * 9 * math.sin(x * .024 + ph)) for x in range(0, CARD_W + 8, 8)], fill=ink)
    return im


def value_text(t: Template, rec: Record, key: str) -> str:
    v = getattr(rec, key)
    if key == "id_number":
        return format_id(v, t.id_style)
    return v.strftime(t.date_format).upper() if key in ("dob", "issue", "expiry") else v


def char_boxes(font, text: str, origin: tuple) -> list:
    x, y = origin
    out = []
    for i, ch in enumerate(text):
        x0 = x + font.getlength(text[:i])
        b = font.getbbox(ch)
        out.append((x0 + b[0], y + b[1], x0 + b[2], y + b[3]))
    return out


def render_card(t: Template, rec: Record, rng: random.Random, qr_key=None, face: np.ndarray | None = None) -> Card:
    im = _background(t, rng)
    d = ImageDraw.Draw(im)
    hx0, hy0, hx1, hy1 = t.header_box
    d.rectangle(t.header_box, fill=t.header)
    if hx1 - hx0 > hy1 - hy0:
        d.text((40, (hy0 + hy1) / 2), t.title, font=load_font(t.font, 36), fill=(255, 255, 255), anchor="lm")
        d.text((960, (hy0 + hy1) / 2), "SPECIMEN", font=load_font(t.label_font, 20), fill=(235, 235, 235), anchor="rm")
    else:  # header runs down the side
        strip = Image.new("RGB", (hy1 - hy0, hx1 - hx0), t.header)
        ImageDraw.Draw(strip).text((40, (hx1 - hx0) / 2), t.title + "  SPECIMEN", font=load_font(t.font, 36),
                                   fill=(255, 255, 255), anchor="lm")
        im.paste(strip.rotate(90, expand=True), (hx0, hy0))

    x0, y0, x1, y1 = t.photo
    face = portrait(rng) if face is None else face
    photo = cv2.resize(face, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    im.paste(Image.fromarray(photo), (x0, y0))
    d.rectangle([x0 - 1, y0 - 1, x1, y1], outline=(110, 110, 110))

    size = t.size + rng.randint(-1, 1)
    font, lf = load_font(t.font, size), load_font(t.label_font, 16)
    fields = {}
    for key, (fx, fy) in t.fields.items():
        d.text((fx, fy), FIELD_LABELS[key], font=lf, fill=(90, 90, 90))
        text, origin = value_text(t, rec, key), (fx, fy + 20)
        d.text(origin, text, font=font, fill=t.ink)
        fields[key] = FieldInfo(text, d.textbbox(origin, text, font=font), origin, char_boxes(font, text, origin))

    payload = sign_payload(rec, photo_descriptor(photo), qr_key)
    qr = segno.make(payload, error="l", micro=False, boost_error=False)
    m = np.array([[c for c in row] for row in qr.matrix_iter(border=2)], np.uint8)
    side = t.qr[2] - t.qr[0]
    q = cv2.resize(np.where(m > 0, 20, 255).astype(np.uint8), (side * 2, side * 2), interpolation=cv2.INTER_NEAREST)
    im.paste(Image.fromarray(cv2.resize(q, (side, side), interpolation=cv2.INTER_AREA)).convert("RGB"), t.qr[:2])
    return Card(np.asarray(im).copy(), t, rec, fields, size, face)
