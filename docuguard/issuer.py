"""The fictional card issuer: records, check digits and the signed QR code.

Real schemes such as Aadhaar's Secure QR work on the same idea: the issuer signs
the holder's details, so anyone can detect a change without calling a server.
The format here is our own and is not compatible with any real document.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
from dataclasses import dataclass

import cv2
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# This key signs FICTIONAL demo cards only. It is derived from a public string on
# purpose, so that anyone can regenerate the dataset. It protects nothing.
_DEMO_KEY = Ed25519PrivateKey.from_private_bytes(
    hashlib.sha256(b"docuguard public demo issuer - not a secret").digest()
)
PUBLIC_KEY = _DEMO_KEY.public_key()

SURNAMES = """ADEYEMI ALVARO BANERJI BELLAMY CASTELLO CHAUDHRY DELACROIX DOMINGO EKLUND FARROW
FERREIRA GUPTE HALVORSEN HARGROVE IBANEZ IYENGAR JANKOWSKI KAPOOR KOVALENKO LINDQVIST MARCHETTI
MENDOZA MIRZA NAKAGAWA NORDSTROM OKONKWO OYELARAN PAVLENKO PEMBERTON QURESHI RADCLIFFE RAJPUT
SANTORO SCHNEIDER SILVEIRA TAKAHASHI THORNTON UPADHYAY VALDERRAMA VASQUEZ WHITLOCK YAMAMOTO ZIELINSKI""".split()
GIVEN = """AARAV ADA ALINA AMARA ANIKA ARJUN BEATRIZ BRUNO CAMILA CEDRIC DARIA DIEGO ELIF ESTHER FARAH
FELIX GAURI HANA HUGO INES ISHAAN JONAS KAVYA LEILA LUCIA MATEO MEERA MILAN NADIA NIKHIL OLIVIA OSCAR
PRANAV RAFAEL RHEA ROHAN SAANVI SELMA TARA TOMAS UMA VIKTOR WANDA YUSUF ZOYA""".split()

_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    """Verhoeff check: catches every single-digit error and adjacent swap."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_digit(digits: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


@dataclass
class Record:
    surname: str
    given: str
    dob: dt.date
    sex: str
    nationality: str
    id_number: str
    issue: dt.date
    expiry: dt.date

    @staticmethod
    def random(rng: random.Random, nationality: str) -> Record:
        day = dt.timedelta(days=1)
        body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
        issue = dt.date(2019, 1, 1) + day * rng.randint(0, 365 * 7)
        return Record(
            surname=rng.choice(SURNAMES), given=rng.choice(GIVEN),
            dob=dt.date(1955, 1, 1) + day * rng.randint(0, 365 * 50),
            sex=rng.choice("MF"), nationality=nationality,
            id_number=body + verhoeff_digit(body), issue=issue,
            expiry=issue.replace(year=issue.year + 10, day=min(issue.day, 28)),
        )


# --- photo descriptor -------------------------------------------------------
DESC_W, DESC_H = 8, 10


def photo_descriptor(photo_rgb: np.ndarray) -> np.ndarray:
    """An 8x10 grey thumbnail in 4 bits per pixel: 40 bytes, survives a phone photo."""
    grey = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (DESC_W, DESC_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(small, [2, 98])
    return np.clip((small - lo) / max(hi - lo, 1.0) * 15, 0, 15).round().astype(np.uint8)


def descriptor_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation after removing a brightness slope, so uneven light does not matter."""
    ys, xs = np.mgrid[0:DESC_H, 0:DESC_W]
    basis = np.stack([np.ones(ys.size), xs.ravel(), ys.ravel()], 1).astype(np.float64)

    def flat(d):
        v = d.astype(np.float64).ravel()
        return v - basis @ np.linalg.lstsq(basis, v, rcond=None)[0]

    x, y = flat(a), flat(b)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))


# --- signed payload ---------------------------------------------------------
_B45 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def b45encode(data: bytes) -> str:
    out = []
    for i in range(0, len(data) - 1, 2):
        n = data[i] * 256 + data[i + 1]
        out += [_B45[n % 45], _B45[n // 45 % 45], _B45[n // 2025]]
    if len(data) % 2:
        out += [_B45[data[-1] % 45], _B45[data[-1] // 45]]
    return "".join(out)


def b45decode(text: str) -> bytes:
    v = [_B45.index(c) for c in text]
    if len(v) % 3 == 1:
        raise ValueError("bad base45 length")
    out = bytearray()
    for i in range(0, len(v), 3):
        if i + 2 < len(v):
            out += divmod_bytes(v[i] + v[i + 1] * 45 + v[i + 2] * 2025)
        else:
            out.append(v[i] + v[i + 1] * 45)
    return bytes(out)


def divmod_bytes(n: int) -> bytes:
    if n > 65535:
        raise ValueError("bad base45 value")
    return n.to_bytes(2, "big")


def sign_payload(rec: Record, descriptor: np.ndarray, key: Ed25519PrivateKey | None = None) -> str:
    body = "|".join(["DG2", rec.surname, rec.given, rec.dob.strftime("%Y%m%d"), rec.sex, rec.nationality,
                     rec.id_number, rec.issue.strftime("%Y%m%d"), rec.expiry.strftime("%Y%m%d")]).encode()
    nib = descriptor.ravel()
    packed = bytes((nib[0::2] << 4 | nib[1::2]).tolist())
    message = bytes([len(body)]) + body + packed
    return b45encode(message + (key or _DEMO_KEY).sign(message))


@dataclass
class QRPayload:
    record: Record
    descriptor: np.ndarray
    signature_ok: bool


def parse_payload(text: str) -> QRPayload | None:
    """Returns None when the QR is not one of ours (for example, a web link)."""
    try:
        raw = b45decode(text)
        n = raw[0]
        body, packed, sig = raw[1:1 + n], raw[1 + n:1 + n + 40], raw[1 + n + 40:]
        parts = body.decode("ascii").split("|")
        if parts[0] != "DG2" or len(parts) != 9 or len(packed) != 40 or len(sig) != 64:
            return None

        def day(s):
            return dt.datetime.strptime(s, "%Y%m%d").date()

        rec = Record(parts[1], parts[2], day(parts[3]), parts[4], parts[5], parts[6], day(parts[7]), day(parts[8]))
    except (ValueError, IndexError, UnicodeDecodeError):
        return None
    try:
        PUBLIC_KEY.verify(sig, raw[:1 + n + 40])
        ok = True
    except InvalidSignature:
        ok = False
    arr = np.frombuffer(packed, np.uint8)
    desc = np.stack([arr >> 4, arr & 15], 1).reshape(DESC_H, DESC_W)
    return QRPayload(rec, desc, ok)
