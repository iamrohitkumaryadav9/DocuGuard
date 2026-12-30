"""Builds the dataset.

    python -m docuguard.dataset --out data

Rules that keep the test honest:
  * one identity is one group: its genuine photo and its forged twin stay in the same split
  * genuine and forged photos pass through the same camera, second save, harmless local
    changes and delivery steps, with the same probabilities
  * three card designs and one attack type appear only in their own test splits
  * three more designs were used while developing; results on them are not reported as test results
"""

from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .attacks import HELD_OUT, TRAIN_ATTACKS
from .capture import CORNERS, benign_local, box_quad, capture, editor_save, project, transport
from .issuer import Record
from .render import render_card
from .templates import DEV, FINAL, SEEN

SPLITS = {  # name: (identities, templates, attacks)
    "train": (2000, SEEN, TRAIN_ATTACKS),
    "val": (300, SEEN, TRAIN_ATTACKS),
    "test": (400, SEEN, TRAIN_ATTACKS),
    "dev_new_design": (300, DEV, TRAIN_ATTACKS),
    "test_new_attack": (300, SEEN, HELD_OUT),
    "test_new_design": (300, FINAL, TRAIN_ATTACKS),
}


def _finish(img, quads, seed):
    """The shared path for BOTH classes. `seed` never depends on the label."""
    rng = np.random.default_rng(seed)
    img = editor_save(img, rng)
    if rng.random() < .35:
        img = benign_local(img, quads, rng)
    return transport(img, rng)


def make_group(split: str, index: int, seed: int, out: Path | None = None):
    """One identity: a genuine photo and a forged one. Returns [(image, row), ...]."""
    _, templates, attacks = SPLITS[split]
    gid = seed * 1_000_000 + list(SPLITS).index(split) * 100_000 + index
    prng, rng = random.Random(gid), np.random.default_rng(gid)
    t = templates[index % len(templates)]
    card = render_card(t, Record.random(prng, t.nationality), prng)
    genuine, H1 = capture(card.image, rng)
    # half of the forgeries start from the same photo, half from a second photo of the card
    source, H2 = (genuine, H1) if rng.random() < .5 else capture(card.image, rng)
    name = list(attacks)[(index // len(templates)) % len(attacks)]
    forged, edits = attacks[name](source, H2, card, rng, prng)

    result = []
    for label, img, H, ed, attack in ((0, genuine, H1, [], "none"), (1, forged, H2, edits, name)):
        quads = [project(box_quad(f.box), H) for f in card.fields.values()] + [project(box_quad(t.photo), H)]
        final, s = _finish(img, quads, gid * 2 + int(rng.integers(0, 1 << 30)))

        def q(p, s=s):
            return np.round(np.asarray(p) * s, 1).tolist()
        row = {
            "file": f"{split}/{gid}_{label}.jpg", "group": gid, "split": split, "label": label, "attack": attack,
            "template": t.name, "corners": q(project(CORNERS, H)),
            "fields": {k: {"text": f.text, "quad": q(project(box_quad(f.box), H)), "box": [round(v, 1) for v in f.box]}
                       for k, f in card.fields.items()},
            "photo": q(project(box_quad(t.photo), H)), "qr": q(project(box_quad(t.qr), H)),
            "edits": [q(e) for e in ed],
        }
        if out is not None:
            (out / split).mkdir(parents=True, exist_ok=True)
            # quality 97 keeps the file as close as possible to the simulated upload
            cv2.imwrite(str(out / row["file"]), final[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
        result.append((final, row))
    return result


def _job(a):
    cv2.setNumThreads(1)
    return [r for _, r in make_group(*a)]


def build(out: Path, scale: float = 1.0, seed: int = 7, workers: int = 2, splits=None):
    jobs = [(s, i, seed, out) for s, (n, _, _) in SPLITS.items() if splits is None or s in splits
            for i in range(max(12, int(n * scale)))]
    rows = []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap(_job, jobs, chunksize=8)):
            rows += r
            if (k + 1) % 400 == 0:
                print(f"{k + 1}/{len(jobs)} identities", flush=True)
    path = out / "manifest.jsonl"
    if splits is not None and path.exists():     # adding or replacing single splits
        rows = [r for r in load_manifest(out) if r["split"] not in splits] + rows
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} images -> {out}")
    return rows


def load_manifest(root: Path, split: str | None = None) -> list:
    with open(Path(root) / "manifest.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if split is None or r["split"] == split]


def read_image(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., ::-1].copy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--scale", type=float, default=1.0, help="0.1 builds a small set for a quick try")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--splits", nargs="*", choices=list(SPLITS), help="build only these")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    build(a.out, a.scale, a.seed, a.workers, a.splits)
