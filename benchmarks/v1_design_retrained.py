"""Baseline: the v1 design (whole image shrunk to 160x160 plus a 96x96 ELA map), retrained on v2 data.

    python benchmarks/v1_design_retrained.py --data data
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "legacy_v1" / "src")]
from features import compute_ela  # noqa: E402
from model import DocuGuardFusionModel  # noqa: E402

from docuguard.dataset import load_manifest, read_image  # noqa: E402
from docuguard.metrics import summary, threshold_at_bpcer  # noqa: E402


def prep(path):
    cv2.setNumThreads(1)
    img = Image.fromarray(read_image(path))
    return (np.asarray(img.resize((160, 160), Image.BILINEAR)).transpose(2, 0, 1),
            np.asarray(compute_ela(img).resize((96, 96), Image.BILINEAR))[None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    torch.manual_seed(0)
    sets = {}
    with Pool(2) as pool:
        for s in ("train", "val", "test", "test_new_design", "test_new_attack"):
            rows = load_manifest(a.data, s)
            x = pool.map(prep, [a.data / r["file"] for r in rows], 16)
            sets[s] = (rows, *[torch.from_numpy(np.stack(z)) for z in zip(*x)], np.array([r["label"] for r in rows]))
    print("data ready", flush=True)

    def norm(t):
        return t.float() / 127.5 - 1

    net = DocuGuardFusionModel()

    def scores(s):
        net.eval()
        _, r, e, _ = sets[s]
        with torch.inference_mode():
            return torch.cat([net(norm(r[i:i + 64]), norm(e[i:i + 64])) for i in range(0, len(r), 64)]).numpy()
    _, R, E, y = sets["train"]
    y = torch.from_numpy(y).float()
    n, bs = len(y), 32
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * (n // bs))
    best, state = 0, None
    for ep in range(a.epochs):
        net.train()
        for j in torch.randperm(n)[:n // bs * bs].view(-1, bs):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(norm(R[j]), norm(E[j])), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        auc = roc_auc_score(sets["val"][3], scores("val"))
        print(f"epoch {ep} loss {loss.item():.3f} val AUC {auc:.3f}", flush=True)
        if auc > best:
            best, state = auc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    v = scores("val")
    t = threshold_at_bpcer(v[sets["val"][3] == 0], .05)
    rep = {}
    for s in ("test", "test_new_design", "test_new_attack"):
        p, lab = scores(s), sets[s][3]
        rep[s] = summary(p[lab == 0], p[lab == 1], [r["attack"] for r in sets[s][0] if r["label"]], t)
        print(s, {k: round(x, 3) for k, x in rep[s].items() if isinstance(x, float)}, flush=True)
    (ROOT / "reports/v1_design_retrained.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
