"""Reproduces why version 1 (94% accuracy) could not be trusted. Uses the original v1 weights.

    python benchmarks/v1_failure.py
"""

import contextlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legacy_v1" / "src"))
import build_dataset  # noqa: E402
import synth_id_generator as gen  # noqa: E402
import tamper  # noqa: E402
from dataset import ela_transform, rgb_transform  # noqa: E402
from features import compute_ela  # noqa: E402
from model import DocuGuardFusionModel  # noqa: E402

if not any(Path(p).exists() for p in gen.FONT_CANDIDATES[:2]):
    print("note: v1 needs the Linux DejaVu fonts; numbers will differ on this system")
net = DocuGuardFusionModel()
net.load_state_dict(torch.load(ROOT / "legacy_v1/models/docuguard_best.pt", map_location="cpu", weights_only=True))
net.eval()


def jpg(im, q=97):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def score(images):
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), 32):
            part = images[i:i + 32]
            out += net(torch.stack([rgb_transform(x) for x in part]),
                       torch.stack([ela_transform(compute_ela(x)) for x in part])).tolist()
    return np.array(out)


rep = {}
df = pd.read_csv(ROOT / "legacy_v1/data/manifest.csv")
df["seed"] = df.filename.str.extract(r"_(\d+)")[0]
test, train_ids = df[df.split == "test"], set(df[df.split == "train"].seed)
rep["test_images_with_twin_in_train"] = [int(test.seed.isin(train_ids).sum()), len(test)]

with tempfile.TemporaryDirectory() as tmp:
    sys.argv = ["x", "--n", "2000", "--out", tmp]
    with contextlib.redirect_stdout(io.StringIO()):
        build_dataset.main()
    good = [Image.open(f"{tmp}/raw/{f}").convert("RGB") for f in test[test.label == 0].filename]
    bad = [Image.open(f"{tmp}/raw/{f}").convert("RGB") for f in test[test.label == 1].filename]
changes = {
    "unchanged": lambda x: x,
    "JPEG quality 90": lambda x: jpg(x, 90),
    "JPEG quality 75": lambda x: jpg(x, 75),
    "20% brighter": lambda x: jpg(ImageEnhance.Brightness(x).enhance(1.2)),
    "rotated 2 degrees": lambda x: jpg(x.rotate(2, 3, fillcolor=(120, 120, 120))),
}
rep["changes"] = {}
for name, f in changes.items():
    g, b = score([f(x) for x in good]), score([f(x) for x in bad])
    rep["changes"][name] = {"genuine_flagged": float((g >= 0).mean()), "forged_caught": float((b >= 0).mean()),
                            "auc": float(roc_auc_score([0] * len(g) + [1] * len(b), np.r_[g, b]))}
    print(name, rep["changes"][name], flush=True)

# The shortcut: the same photo swap, with and without the compression patch v1 stamped on every forgery
random.seed(5)
plain, patched = [], []
for i in range(300):
    im, _, av = gen.render_card(gen.IDRecord.random(12_440_000 + i))
    other, _, _ = gen.render_card(gen.IDRecord.random(12_640_000 + i))
    im = im.copy()
    im.paste(other.crop(av), av[:2])
    plain.append(jpg(im))
    patched.append(jpg(tamper.inject_compression_artifact(im, av, random.randint(35, 65))))
rep["photo_swap_caught"] = {"with_patch": float((score(patched) >= 0).mean()), "without_patch": float((score(plain) >= 0).mean())}
print(rep["photo_swap_caught"])
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/v1_failure.json").write_text(json.dumps(rep, indent=1))
