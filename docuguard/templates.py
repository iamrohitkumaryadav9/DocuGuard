"""Fourteen fictional card designs: eight for training, three for development, three only for the final test.

No design copies a real document, and none of the countries exist.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path

CARD_W, CARD_H = 1000, 630
FONT_DIR = Path(__file__).parent / "assets" / "fonts"
FIELD_LABELS = {
    "surname": "SURNAME", "given": "GIVEN NAME", "dob": "DATE OF BIRTH", "sex": "SEX",
    "nationality": "NATIONALITY", "id_number": "ID NUMBER", "issue": "DATE OF ISSUE", "expiry": "DATE OF EXPIRY",
}


@dataclass(frozen=True)
class Template:
    name: str
    title: str
    nationality: str
    font: str
    label_font: str
    size: int
    ink: tuple
    base: tuple          # card background colour
    header: tuple        # header colour
    header_box: tuple
    photo: tuple
    qr: tuple
    fields: dict         # key -> (x, y) of the label; the value sits below it
    date_format: str
    id_style: str        # "space", "hyphen" or "plain"
    pattern: str         # "waves", "rings", "grid" or "weave"
    role: str = "train"  # "train", "dev" or "final"


def _col(x, y, step, keys):
    return {k: (x, y + i * step) for i, k in enumerate(keys)}


_S, _G, _D, _X, _N, _I, _IS, _E = FIELD_LABELS
F, L = "FiraSans-Regular.ttf", "LiberationSans-Regular.ttf"

TEMPLATES = [
    Template("avaloria", "REPUBLIC OF AVALORIA", "AVALORIAN", "FiraSans-Bold.ttf", F, 30, (22, 24, 32),
             (214, 228, 240), (32, 58, 104), (0, 0, 1000, 88), (40, 125, 260, 405), (735, 365, 965, 595),
             _col(295, 120, 78, [_S, _G, _D, _X, _N]) | _col(640, 120, 78, [_I, _IS, _E]),
             "%d/%m/%Y", "space", "waves"),
    Template("norvania", "KINGDOM OF NORVANIA", "NORVANIAN", "LiberationSans-Bold.ttf", L, 29, (15, 15, 15),
             (238, 226, 214), (120, 40, 44), (0, 0, 1000, 80), (745, 110, 960, 385), (40, 365, 270, 595),
             _col(40, 105, 78, [_S, _G, _I]) | _col(400, 105, 78, [_D, _X, _N, _IS, _E]),
             "%d %b %Y", "plain", "rings"),
    Template("solmere", "SOLMERE CITIZEN CARD", "SOLMERIAN", "LiberationSerif-Bold.ttf", F, 32, (30, 20, 50),
             (226, 238, 222), (28, 92, 72), (0, 550, 1000, 630), (45, 40, 255, 310), (725, 30, 955, 260),
             _col(290, 35, 80, [_S, _G, _D, _X, _N]) | _col(620, 285, 80, [_I, _IS, _E]),
             "%d.%m.%Y", "hyphen", "grid"),
    Template("drakovar", "DRAKOVAR FEDERATION", "DRAKOVARI", "AnonymousPro-Bold.ttf", L, 31, (12, 30, 50),
             (232, 220, 238), (72, 44, 110), (0, 0, 1000, 84), (390, 125, 600, 395), (735, 365, 965, 595),
             _col(40, 115, 80, [_S, _G, _D, _X, _N, _IS]) | _col(640, 115, 80, [_I, _E]),
             "%Y-%m-%d", "space", "weave"),
    Template("isla_verdana", "ISLA VERDANA", "VERDANAN", "CrimsonText-SemiBold.ttf", F, 34, (20, 40, 30),
             (240, 236, 210), (170, 110, 30), (0, 0, 120, 630), (155, 45, 365, 315), (155, 370, 385, 600),
             _col(420, 40, 82, [_S, _G, _D, _X, _N, _IS]) | _col(700, 286, 82, [_I, _E]),
             "%d %b %Y", "hyphen", "waves"),
    Template("tessaly", "TESSALY UNION", "TESSALIAN", "LiberationMono-Bold.ttf", L, 26, (10, 10, 10),
             (222, 224, 228), (60, 66, 78), (0, 0, 1000, 76), (740, 330, 955, 600), (735, 90, 960, 315),
             _col(45, 100, 84, [_S, _G, _D, _X, _N, _E]) | _col(400, 100, 84, [_I, _IS]),
             "%d-%m-%Y", "plain", "rings"),
    Template("kestria", "STATE OF KESTRIA", "KESTRIAN", "FiraSans-Bold.ttf", L, 28, (60, 18, 24),
             (246, 222, 226), (150, 36, 80), (0, 0, 1000, 70), (45, 330, 255, 600), (290, 370, 520, 600),
             _col(45, 92, 78, [_S, _G, _I]) | _col(560, 92, 78, [_D, _X, _N, _IS, _E]),
             "%d/%m/%Y", "hyphen", "weave"),
    Template("ondara", "ONDARA NATIONAL ID", "ONDARAN", "LiberationSans-Bold.ttf", F, 31, (14, 34, 60),
             (208, 234, 236), (16, 100, 116), (0, 0, 1000, 92), (40, 120, 255, 395), (740, 120, 970, 350),
             _col(290, 115, 80, [_S, _G, _D, _X, _N, _IS]) | _col(600, 435, 80, [_I, _E]),
             "%d.%m.%Y", "space", "grid"),
    # ---- development designs: never trained on, but looked at while building the system ----
    Template("mirrowen", "MIRROWEN COMMONWEALTH", "MIRROWEN", "Carlito-Bold.ttf", L, 33, (24, 24, 24),
             (236, 240, 206), (84, 96, 24), (0, 0, 1000, 82), (40, 320, 250, 590), (40, 88, 262, 310),
             _col(310, 105, 80, [_S, _G, _D, _X, _N, _IS]) | _col(650, 105, 80, [_I, _E]),
             "%d %b %Y", "space", "waves", "dev"),
    Template("quillan", "GRAND DUCHY OF QUILLAN", "QUILLANESE", "Cardo-Bold.ttf", F, 29, (40, 26, 16),
             (240, 224, 200), (96, 60, 30), (0, 546, 1000, 630), (760, 35, 965, 300), (740, 312, 968, 540),
             _col(45, 35, 80, [_S, _G, _D, _X, _N, _IS]) | _col(400, 35, 80, [_I, _E]),
             "%d-%m-%Y", "hyphen", "grid", "dev"),
    Template("zephyra", "ZEPHYRA FREE CITY", "ZEPHYRAN", "ArchivoBlack-Regular.ttf", L, 25, (10, 20, 60),
             (216, 216, 244), (44, 44, 150), (0, 0, 1000, 78), (400, 330, 605, 600), (745, 370, 970, 595),
             _col(45, 100, 80, [_S, _G, _D, _X, _N, _IS]) | _col(660, 100, 80, [_I, _E]),
             "%d/%m/%Y", "plain", "weave", "dev"),
    # ---- final test designs: drawn late in development and used once, for the final test ----
    Template("borealis", "BOREALIS UNION", "BOREALIAN", "Inter-Bold.otf", F, 27, (18, 30, 44),
             (222, 236, 246), (18, 70, 96), (880, 0, 1000, 630), (620, 40, 830, 310), (40, 370, 270, 600),
             _col(40, 35, 80, [_S, _G, _I, _N]) | _col(330, 35, 80, [_D, _X, _IS, _E]),
             "%d.%m.%Y", "hyphen", "rings", "final"),
    Template("cindermoor", "PRINCIPALITY OF CINDERMOOR", "CINDERMOOR", "DejaVuSerif-Bold.ttf", L, 25, (44, 14, 14),
             (244, 232, 226), (128, 58, 20), (0, 0, 1000, 74), (300, 110, 510, 380), (40, 110, 270, 340),
             _col(560, 100, 80, [_S, _G, _D, _X, _N, _I]) | _col(40, 440, 80, [_IS, _E]),
             "%d %b %Y", "space", "weave", "final"),
    Template("lunaria", "LUNARIA CITY STATE", "LUNARIAN", "DejaVuSans-Bold.ttf", F, 25, (16, 16, 40),
             (230, 226, 206), (52, 52, 70), (0, 556, 1000, 630), (395, 40, 600, 305), (735, 300, 965, 530),
             _col(40, 35, 82, [_N, _I, _S, _G, _D, _X]) | _col(660, 35, 82, [_IS, _E]),
             "%Y-%m-%d", "plain", "waves", "final"),
]
BY_NAME = {t.name: t for t in TEMPLATES}
SEEN, DEV, FINAL = ([t for t in TEMPLATES if t.role == r] for r in ("train", "dev", "final"))


def random_template(rng: random.Random) -> Template:
    """A made-up layout. Teaches the layout finder about shapes instead of eight fixed positions."""
    for _ in range(500):
        side = rng.random() < .25
        header = rng.choice([(0, 0, 120, 630), (880, 0, 1000, 630)]) if side else \
            rng.choice([(0, 0, 1000, rng.randint(66, 96)), (0, 630 - rng.randint(66, 96), 1000, 630)])
        pw, q = rng.randint(180, 240), rng.randint(200, 245)
        ph = int(pw * rng.uniform(1.22, 1.34))
        boxes = [header]

        def place(w, h, boxes=boxes):
            for _ in range(60):
                x, y = rng.randint(25, 975 - w), rng.randint(25, 605 - h)
                b = (x, y, x + w, y + h)
                if all(min(b[2], o[2]) + 6 < max(b[0], o[0]) or min(b[3], o[3]) + 6 < max(b[1], o[1]) for o in boxes):
                    boxes.append(b)
                    return b
            return None
        photo, qr = place(pw, ph), place(q, q)
        n, step = rng.randint(4, 6), rng.randint(66, 82)
        a = photo and qr and place(300, n * step)
        b = a and place(300, (8 - n) * step)
        if not b:
            continue
        keys = list(FIELD_LABELS)
        rng.shuffle(keys)
        base = rng.choice(SEEN)
        light = tuple(rng.randint(200, 248) for _ in range(3))
        dark = tuple(rng.randint(10, 170) for _ in range(3))
        return replace(base, name="random", photo=photo, qr=qr, header_box=header, base=light, header=dark,
                       fields=_col(a[0], a[1], step, keys[:n]) | _col(b[0], b[1], step, keys[n:]),
                       font=rng.choice(SEEN).font, size=rng.randint(24, 33), pattern=rng.choice(SEEN).pattern,
                       date_format=rng.choice(SEEN).date_format, id_style=rng.choice(SEEN).id_style)
    raise RuntimeError("no free layout found")


def format_id(digits: str, style: str) -> str:
    sep = {"space": " ", "hyphen": "-", "plain": ""}[style]
    return sep.join(digits[i:i + 4] for i in range(0, 12, 4))
