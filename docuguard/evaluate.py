"""Runs every test and writes reports/results.json.

    python -m docuguard.evaluate --data data

Thresholds are chosen on the validation split only, then frozen in models/thresholds.json.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from .capture import jpeg
from .dataset import load_manifest, read_image
from .metrics import apcer, bpcer, summary, threshold_at_bpcer
from .nets import TamperNet
from .pipeline import DocuGuard, Region, _load
from .tiles import centres, cut, edit_mask

TESTS = ("test", "test_new_design", "test_new_attack")
REVIEW_BPCER, REJECT_BPCER = .05, .01


def _tone(k):
    return lambda x: jpeg(np.clip(x.astype(np.float32) * k, 0, 255).astype(np.uint8), 95)


def _rotate(x):
    h, w = x.shape[:2]
    return jpeg(cv2.warpAffine(x, cv2.getRotationMatrix2D((w / 2, h / 2), 3, .97), (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE), 95)


ROBUSTNESS = {
    "unchanged": lambda x: x,
    "JPEG quality 90": lambda x: jpeg(x, 90),
    "JPEG quality 75": lambda x: jpeg(x, 75),
    "JPEG quality 50": lambda x: jpeg(x, 50),
    "resized to 70%, quality 75": lambda x: jpeg(cv2.resize(x, None, fx=.7, fy=.7, interpolation=cv2.INTER_AREA), 75),
    "20% brighter": _tone(1.2),
    "20% darker": _tone(.8),
    "blurred (sigma 1)": lambda x: jpeg(cv2.GaussianBlur(x, (0, 0), 1), 95),
    "rotated 3 degrees": _rotate,
}
_G = {}


def _init(models, nets):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _G["dg"] = DocuGuard(models)
    _G["nets"] = {n: _load(TamperNet(residual="rgb" not in n), models / f"{n}.pt") for n in nets}


def _one(job):
    """One photo -> pixel score from every trained network, plus the logic checks."""
    path, transform, facts, truth = job
    dg = _G["dg"]
    img = ROBUSTNESS[transform](read_image(path))
    corners, ok = dg.find_card(img)
    regions, qr = dg.find_regions(img, corners) if ok else ([], None)
    out = {"found": bool(ok and regions), "scores": {}, "checks": {}}
    if not out["found"]:
        out["scores"] = dict.fromkeys(_G["nets"], 0.0)
        return out
    for name, net in _G["nets"].items():
        dg.tamper = net
        for r in regions:
            r.score = 0.0
        dg.score_regions(img, regions)
        out["scores"][name] = max(r.score for r in regions)
        if name == "tamper_seed0":
            top = max(regions, key=lambda r: r.score).quad.astype(np.float32)
            out["hit"] = any(cv2.intersectConvexConvex(top, np.asarray(e, np.float32))[0] > 0 for e in truth["edits"])
    if truth["perfect"]:      # ablation: what if the card and its fields were located perfectly?
        dg.tamper = _G["nets"]["tamper_seed0"]
        gt = [Region("text", np.array(q), ()) for q in truth["fields"]] + [Region("photo", np.array(truth["photo"]), ())]
        dg.score_regions(img, gt)
        out["perfect"] = max(r.score for r in gt)
    if facts:
        out["checks"] = {c.name: (c.status, c.detail) for c in dg.check_facts(img, corners, regions, qr)}
    return out


def collect(root, rows, pool, transform="unchanged", facts=True, perfect=False):
    jobs = [(root / r["file"], transform, facts,
             {"edits": r["edits"], "perfect": perfect, "fields": [f["quad"] for f in r["fields"].values()],
              "photo": r["photo"]}) for r in rows]
    return list(pool.imap(_one, jobs, chunksize=4))


def split_scores(rows, res, net):
    s, y = np.array([r["scores"][net] for r in res]), np.array([r["label"] for r in rows])
    return s[y == 0], s[y == 1], [r["attack"] for r in rows if r["label"]]


def decisions(rows, res, dg, use=("pixels", "facts")):
    """Share of accept / review / reject for genuine and forged cards."""
    from .logic import Check
    out = {"genuine": [], "forged": []}
    for r, p in zip(rows, res):
        checks = [Check(k, *v) for k, v in p["checks"].items()] if "facts" in use else []
        d = dg.decide(p["scores"]["tamper_seed0"] if "pixels" in use else 0.0, checks)[0] if p["found"] else "review"
        out["forged" if r["label"] else "genuine"].append(d)
    return {k: {d: float(np.mean([x == d for x in v])) for d in ("accept", "review", "reject")} for k, v in out.items()}


def audit(root, rows, models):
    """Can a card be called forged for the wrong reason? Both numbers should be close to 0.5."""
    feats, y, g = [], [], []
    net = _load(TamperNet(), models / "tamper_seed0.pt")
    clean, clean_y = [], []
    for r in rows:
        img = read_image(root / r["file"])
        grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp = grey - cv2.GaussianBlur(grey, (0, 0), 1)
        dx = np.abs(np.diff(grey, axis=1)).mean(0)
        feats.append([(root / r["file"]).stat().st_size, *img.shape[:2], *img.mean((0, 1)), *img.std((0, 1)), hp.std(),
                      np.abs(hp).mean(), np.percentile(np.abs(hp), 25), dx[7::8].mean() / dx.mean(),
                      *[np.abs(img.astype(int) - jpeg(img, q)).mean() for q in (95, 85, 70)]])
        y.append(r["label"])
        g.append(r["group"])
        for f in r["fields"].values():
            t, x0, y0 = cut(img, centres(f["quad"], "text")[0])
            if edit_mask(r["edits"], x0, y0).sum() == 0:
                clean.append(t)
                clean_y.append(r["label"])
    p = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=2), np.array(feats), y,
                          groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    with torch.inference_mode():
        s = np.concatenate([net(torch.from_numpy(np.stack(clean[i:i + 64]).transpose(0, 3, 1, 2).copy()))[0].numpy()
                            for i in range(0, len(clean), 64)])
    return {"whole_file_statistics_auc": float(roc_auc_score(y, p)),
            "untouched_fields_auc": float(roc_auc_score(clean_y, s))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    nets = sorted(p.stem for p in a.models.glob("tamper_seed*.pt"))
    seeds = [n for n in nets if "rgb" not in n]
    rep = {"seeds": seeds}
    with get_context("spawn").Pool(a.workers, _init, (a.models, nets)) as pool:
        val = load_manifest(a.data, "val")
        vres = collect(a.data, val, pool)
        th = {}
        for n in nets:
            g = split_scores(val, vres, n)[0]
            th[n] = {"review": threshold_at_bpcer(g, REVIEW_BPCER), "reject": threshold_at_bpcer(g, REJECT_BPCER)}
        (a.models / "thresholds.json").write_text(json.dumps(
            {**th["tamper_seed0"], "note": f"chosen on validation: BPCER {REVIEW_BPCER} and {REJECT_BPCER}"}, indent=1))
        rep["thresholds"] = th
        sim = {k: [float(p["checks"]["photo"][1].split()[-1]) for r, p in zip(val, vres)
                   if p["checks"].get("photo", ("", ""))[1].startswith("Photo: similarity") and r["attack"] != "photo_blend"
                   and (r["attack"] == "photo_swap") == k]
               for k in (False, True)}
        rep["photo_similarity_val"] = {"same_photo_1st_percentile": float(np.percentile(sim[False], 1)),
                                       "swapped_photo_median": float(np.median(sim[True])),
                                       "swapped_photo_95th_percentile": float(np.percentile(sim[True], 95))}
        dg = DocuGuard(a.models)
        kept = {}
        for s in TESTS:
            rows = load_manifest(a.data, s)
            res = kept[s] = collect(a.data, rows, pool, perfect=True)
            d = {"found_card": float(np.mean([p["found"] for p in res]))}
            per = {n: summary(*split_scores(rows, res, n), th[n]["review"]) for n in nets}
            d["pixels"] = per["tamper_seed0"]
            d["pixels_all_seeds"] = {m: {"mean": float(np.mean([per[n][m] for n in seeds])),
                                         "std": float(np.std([per[n][m] for n in seeds]))}
                                     for m in ("auc", "eer", "bpcer", "apcer", "apcer_worst")}
            if any("rgb" in n for n in nets):
                d["pixels_rgb_only"] = next(per[n] for n in nets if "rgb" in n)
            pf = np.array([p.get("perfect", 0.0) for p in res])
            yl = np.array([r["label"] for r in rows])
            d["auc_with_perfect_field_location"] = float(roc_auc_score(yl, pf))
            d["points_at_edited_field"] = float(np.mean([p.get("hit", False) for r, p in zip(rows, res) if r["label"]]))
            d["decisions"] = {"pixels_only": decisions(rows, res, dg, ("pixels",)),
                              "facts_only": decisions(rows, res, dg, ("facts",)),
                              "both": decisions(rows, res, dg)}
            d["accepted_forged_by_attack"] = {
                k: decisions([r for r in rows if r["attack"] in (k,)], [p for r, p in zip(rows, res) if r["attack"] == k], dg)
                ["forged"]["accept"] for k in sorted({r["attack"] for r in rows if r["label"]})}
            fails = [k for r, p in zip(rows, res) if not r["label"] for k, v in p["checks"].items() if v[0] == "fail"]
            d["false_fails_on_genuine"] = {k: fails.count(k) for k in sorted(set(fails))}
            rep[s] = d
            print(s, json.dumps({k: round(v, 3) for k, v in d["pixels"].items() if isinstance(v, float)}), flush=True)
            print("   ", json.dumps(d["decisions"]["both"]), flush=True)
        rows = load_manifest(a.data, "test")[:400]
        rep["robustness"] = {}
        for name in ROBUSTNESS:
            res = kept["test"][:400] if name == "unchanged" else collect(a.data, rows, pool, name)
            g, f, at = split_scores(rows, res, "tamper_seed0")
            t = th["tamper_seed0"]["review"]
            rep["robustness"][name] = {"auc": summary(g, f, at, t, boot=0)["auc"], "bpcer": bpcer(g, t), "apcer": apcer(f, t),
                                       "decisions": decisions(rows, res, dg)}
            print(name, {k: round(v, 3) for k, v in rep["robustness"][name].items() if k != "decisions"}, flush=True)
    rep["audit"] = audit(a.data, load_manifest(a.data, "test"), a.models)
    print("audit", rep["audit"], flush=True)
    (a.out / "results.json").write_text(json.dumps(rep, indent=1))
    keep = {s: [{"file": r["file"], "label": r["label"], "attack": r["attack"], **p} for r, p in zip(load_manifest(a.data, s), v)]
            for s, v in kept.items()}
    (a.data / "predictions.json").write_text(json.dumps(keep))


if __name__ == "__main__":
    main()
