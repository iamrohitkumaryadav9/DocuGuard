"""Draws the five example photos for the demo page and the README picture.

    python benchmarks/make_samples.py

They are examples, not evidence: for each edit the script takes the first card where the edit is
rejected by the full system. For real error rates see reports/results.json.
"""

import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docuguard.attacks import ATTACKS  # noqa: E402
from docuguard.capture import capture, editor_save  # noqa: E402
from docuguard.issuer import Record  # noqa: E402
from docuguard.pipeline import DocuGuard, overlay  # noqa: E402
from docuguard.render import render_card  # noqa: E402
from docuguard.templates import SEEN  # noqa: E402

PICK = {"genuine": (None, "accept"), "digit_edit": ("digit_edit", "reject"), "photo_swap": ("photo_swap", "reject"),
        "copy_move": ("digit_copy_move", "reject"), "neural_text": ("neural_text", "reject")}


def main():
    dg, out = DocuGuard(), ROOT / "demo/samples"
    out.mkdir(parents=True, exist_ok=True)
    panels = []
    for n, (name, (attack, want)) in enumerate(PICK.items()):
        for i in range(60):
            seed = 77_000_000 + n * 1000 + i
            prng, rng = random.Random(seed), np.random.default_rng(seed)
            t = SEEN[(n * 3 + i) % len(SEEN)]
            card = render_card(t, Record.random(prng, t.nationality), prng)
            img, H = capture(card.image, rng)
            if attack:
                img, _ = ATTACKS[attack](img, H, card, rng, prng)
            img = editor_save(img, rng)
            cv2.imwrite(str(out / f"{name}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
            img = cv2.imread(str(out / f"{name}.jpg"))[..., ::-1].copy()
            r = dg(img, want_mask=True)
            shown = max((x.score for x in r.regions), default=0) >= dg.t_review
            if r.decision == want and (shown or not attack or attack == "digit_copy_move"):
                break
        else:
            raise SystemExit(f"no example found for {name}")
        print(name, t.name, r.decision, r.reasons, f"(card {i + 1})")
        panels.append(cv2.resize(overlay(img, r, dg.t_review), (640, 480), interpolation=cv2.INTER_AREA))
    pick = [panels[0], panels[1], panels[2]]
    cv2.imwrite(str(ROOT / "reports/examples.jpg"), np.hstack(pick)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
