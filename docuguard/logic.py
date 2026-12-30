"""Checks that need no forensics: does the card agree with itself?

A perfect edit can leave no trace in the pixels, but the forger cannot sign a new QR code.
Each check returns "pass", "fail" or "unknown". Unknown means "could not read it", never "fine".
"""

from __future__ import annotations

import datetime as dt
import functools
from dataclasses import dataclass

import numpy as np

from .issuer import QRPayload, descriptor_similarity, parse_payload, photo_descriptor, verhoeff_valid

DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%d %b %Y")
# From validation: 99% of genuine photos score above 0.89. Between the two limits a person decides,
# because glare can disturb the match and refusing a genuine holder is the worse mistake.
PHOTO_FAIL, PHOTO_PASS = .70, .90
CONFUSABLE = str.maketrans("OQIL|ZSBG", "001112586")

NAMES = {"id_number": "ID number", "issue": "Date of issue", "expiry": "Date of expiry", "dob": "Date of birth",
         "nationality": "Nationality", "surname": "Surname", "given": "Given name", "sex": "Sex"}


@dataclass
class Check:
    name: str
    status: str
    detail: str


@functools.lru_cache(maxsize=1)
def _ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def read_lines(crops: list) -> list:
    """OCR for already cropped single lines. Returns [(text, confidence), ...]."""
    if not crops:
        return []
    engine = _ocr()                      # the attribute was renamed between package versions
    out, _ = (getattr(engine, "text_rec", None) or engine.text_recognizer)([np.ascontiguousarray(c[..., ::-1]) for c in crops])
    return [(str(r[0]), float(r[1])) for r in out]


def read_qr(img: np.ndarray, crop: np.ndarray | None = None) -> QRPayload | None:
    import cv2
    import zxingcpp
    tries = [img]
    if crop is not None and crop.size:
        big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        tries += [crop, big, np.clip(big + .8 * (big.astype(np.float32) - cv2.GaussianBlur(big, (0, 0), 2)), 0, 255).astype(np.uint8)]
    for t in tries:
        for r in zxingcpp.read_barcodes(np.ascontiguousarray(t), formats=zxingcpp.BarcodeFormat.QRCode):
            p = parse_payload(r.text)
            if p is not None:
                return p
    return None


def _norm(s: str) -> str:
    return "".join(c for c in s.upper() if c.isalnum())


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def _versions(key: str, value) -> list:
    if isinstance(value, dt.date):
        return [_norm(value.strftime(f)) for f in DATE_FORMATS]
    return [_norm(value)]


def match_field(key: str, expected, lines: list, taken: set) -> tuple:
    """Compare one signed value with the printed lines. Returns (status, line index, printed text)."""
    numeric = key in ("id_number", "dob", "issue", "expiry")
    best = (99, None, 0, "")
    for i, (text, conf) in enumerate(lines):
        if i in taken:
            continue
        got = _norm(text)
        for want in _versions(key, expected):
            d = _distance(got, want)
            if d and numeric and len(got) == len(want):   # forgive O/0 and similar OCR slips
                fixed = "".join(g.translate(CONFUSABLE) if w.isdigit() else g for g, w in zip(got, want))
                d = min(d, _distance(fixed, want))
            if (d, -conf) < (best[0], -best[2]):
                best = (d, i, conf, text)
    d, i, conf, text = best
    if i is None:
        return "unknown", None, ""
    if d == 0:
        return "pass", i, text
    return "fail" if conf >= .80 else "unknown", i, text


def run_checks(payload: QRPayload | None, lines: list, photo: np.ndarray | None, today: dt.date | None = None) -> list:
    if payload is None:
        return [Check("qr_signature", "unknown", "No readable DocuGuard QR code, so the printed data cannot be verified")]
    if not payload.signature_ok:
        return [Check("qr_signature", "fail", "The QR code was not signed by the issuer")]
    rec, checks = payload.record, [Check("qr_signature", "pass", "Signed by the issuer")]
    results, taken = {}, set()
    keys = ["id_number", "issue", "expiry", "dob", "nationality", "surname", "given", "sex"]
    for strict in (True, False):          # exact matches claim their line first
        for k in keys:
            if k in results:
                continue
            status, i, text = match_field(k, getattr(rec, k), lines, taken)
            if strict and status != "pass":
                continue
            results[k] = (status, text)
            if i is not None:
                taken.add(i)
    for k in keys:
        status, text = results[k]
        if k == "sex" and status == "fail":
            status = "unknown"            # a single letter is too easy for OCR to misread
        note = {"pass": "matches the signed value", "unknown": "could not be read clearly"}.get(
            status, f"printed '{text}' differs from the signed value")
        checks.append(Check(f"text_{k}", status, f"{NAMES[k]} {note}"))
    if photo is None or photo.size == 0:
        checks.append(Check("photo", "unknown", "Photo not found"))
    else:
        s = descriptor_similarity(photo_descriptor(photo), payload.descriptor)
        st = "pass" if s >= PHOTO_PASS else "fail" if s < PHOTO_FAIL else "unknown"
        checks.append(Check("photo", st, f"Photo: similarity to the signed photo {s:.2f}"))
    ok = verhoeff_valid(rec.id_number)
    checks.append(Check("id_check_digit", "pass" if ok else "fail", "ID number check digit"))
    ok = rec.dob < rec.issue < rec.expiry
    checks.append(Check("date_order", "pass" if ok else "fail", "Birth, issue and expiry are in order"))
    if today and rec.expiry < today:
        checks.append(Check("expired", "unknown", "The card has expired"))
    return checks
