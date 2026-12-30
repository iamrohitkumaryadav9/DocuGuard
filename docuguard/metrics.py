"""Error rates named as in ISO/IEC 30107-3.

APCER: share of forged cards that are accepted as genuine, reported per attack type.
BPCER: share of genuine cards that are wrongly flagged.
EER:   the error rate at the threshold where the two are equal.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def apcer(forged: np.ndarray, t: float) -> float:
    return float(np.mean(np.asarray(forged) < t))


def bpcer(genuine: np.ndarray, t: float) -> float:
    return float(np.mean(np.asarray(genuine) >= t))


def eer(genuine, forged) -> float:
    ts = np.unique(np.concatenate([genuine, forged, [np.inf]]))
    a = np.searchsorted(np.sort(forged), ts, "left") / len(forged)
    b = 1 - np.searchsorted(np.sort(genuine), ts, "left") / len(genuine)
    i = np.argmin(np.abs(a - b))
    return float((a[i] + b[i]) / 2)


def threshold_at_bpcer(genuine, target: float) -> float:
    """Smallest threshold that flags at most `target` of the genuine cards."""
    g = np.sort(np.asarray(genuine))
    k = int(np.floor(target * len(g)))
    return float(np.nextafter(g[len(g) - k - 1], np.inf))


def summary(genuine, forged, attacks, t: float, groups=None, boot: int = 1000, seed: int = 0) -> dict:
    genuine, forged, attacks = np.asarray(genuine), np.asarray(forged), np.asarray(attacks)
    y = np.r_[np.zeros(len(genuine)), np.ones(len(forged))]
    per = {a: apcer(forged[attacks == a], t) for a in sorted(set(attacks))}
    out = {"auc": float(roc_auc_score(y, np.r_[genuine, forged])), "eer": eer(genuine, forged),
           "bpcer": bpcer(genuine, t), "apcer": apcer(forged, t), "apcer_worst": max(per.values()),
           "apcer_by_attack": per, "n_genuine": len(genuine), "n_forged": len(forged)}
    if boot:      # resample identities, not photos, because a genuine photo and its twin are related
        assert len(genuine) == len(forged)
        rng, stats = np.random.default_rng(seed), []
        for _ in range(boot):
            i = rng.integers(0, len(genuine), len(genuine))
            stats.append((roc_auc_score(y, np.r_[genuine[i], forged[i]]), eer(genuine[i], forged[i])))
        lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
        out["auc_ci95"], out["eer_ci95"] = [float(lo[0]), float(hi[0])], [float(lo[1]), float(hi[1])]
    return out
