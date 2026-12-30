"""Writes the result tables in README.md and the charts in reports/ from the JSON files.

    python benchmarks/make_report.py

Numbers are never typed by hand. tests/test_report.py fails if README and JSON disagree.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"field_splice": "Field pasted from another card", "field_retype": "Field erased and retyped",
         "digit_edit": "One digit redrawn", "digit_copy_move": "One digit copied from the same photo",
         "photo_swap": "Photo replaced", "photo_blend": "Face blended into the photo",
         "neural_text": "Text repainted by a neural network (never trained on)"}
SETS = {"test": "Known designs", "test_new_design": "New designs", "test_new_attack": "New attack type"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def load():
    def read(n):
        p = ROOT / "reports" / n
        return json.loads(p.read_text()) if p.exists() else None
    return read("results.json"), read("v1_failure.json"), read("v1_design_retrained.json")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def tables() -> dict:
    r, v1, base = load()
    out = {}
    c = v1["changes"]
    out["v1"] = table(["Change to the photo", "Genuine cards wrongly flagged by v1"],
                      [[k.capitalize() if k[0].islower() else k, pct(v["genuine_flagged"])] for k, v in c.items()])
    w = v1["photo_swap_caught"]
    out["patch"] = table(["The same 300 photo swaps", "Caught by v1"], [["With the compression patch", pct(w["with_patch"])],
                                                                       ["Without it", pct(w["without_patch"])]])
    rows = []
    for s, name in SETS.items():
        p, a = r[s]["pixels"], r[s]["pixels_all_seeds"]
        rows.append([name, f"{a['auc']['mean']:.3f} ± {a['auc']['std']:.3f}", pct(a["eer"]["mean"]), pct(p["bpcer"]), pct(p["apcer"]),
                     pct(p["apcer_worst"]), f"{base[s]['auc']:.3f}"])
    out["pixels"] = table(["Test set", f"AUC ({len(r['seeds'])} seeds)", "EER", "BPCER", "APCER", "Worst-attack APCER", "v1 design retrained, AUC"], rows)
    rows = []
    for s, name in SETS.items():
        d = r[s]["decisions"]
        for k, label in (("pixels_only", "Pixels only"), ("facts_only", "Signed data only"), ("both", "**Both**")):
            g, f = d[k]["genuine"], d[k]["forged"]
            rows.append([name, label, pct(g["accept"]), pct(g["review"]), pct(g["reject"]), pct(f["accept"]), pct(f["review"]), pct(f["reject"])])
    out["decisions"] = table(["Test set", "Checks used", "Genuine: accept", "review", "reject", "Forged: accept", "review", "reject"], rows)
    per = {**r["test"]["pixels"]["apcer_by_attack"], **r["test_new_attack"]["pixels"]["apcer_by_attack"]}
    acc = {**r["test"]["accepted_forged_by_attack"], **r["test_new_attack"]["accepted_forged_by_attack"]}
    new = r["test_new_design"]["pixels"]["apcer_by_attack"]
    out["attacks"] = table(["Attack", "Missed by pixels, known designs", "Missed by pixels, new designs", "Accepted by the full system, known designs"],
                           [[NAMES[k], pct(per[k]), pct(new[k]) if k in new else "not tested", pct(acc[k])] for k in NAMES])
    out["robust"] = table(["Change to the photo", "AUC", "BPCER", "APCER", "Genuine rejected by the full system", "Forged accepted by the full system"],
                          [[k[0].upper() + k[1:], f"{v['auc']:.3f}", pct(v["bpcer"]), pct(v["apcer"]), pct(v["decisions"]["genuine"]["reject"]),
                            pct(v["decisions"]["forged"]["accept"])] for k, v in r["robustness"].items()])
    a = r["audit"]
    out["audit"] = table(["Test", "AUC"], [
        ["Guess the label from file size, noise level, brightness and compression", f"{a['whole_file_statistics_auc']:.3f}"],
        ["TamperNet's score on untouched fields: forged cards against genuine cards", f"{a['untouched_fields_auc']:.3f}"]])
    return out


def fill(text: str) -> str:
    for k, t in tables().items():
        text, n = re.subn(rf"<!-- {k} -->.*?<!-- /{k} -->", lambda m, k=k, t=t: f"<!-- {k} -->\n{t}\n<!-- /{k} -->", text, flags=re.S)
        assert n == 1, f"README has no marker for {k}"
    return text


def charts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r, v1, _ = load()
    ink, soft, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": ink, "axes.edgecolor": "#cccccc",
                         "xtick.color": soft, "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})

    def bars(path, title, labels, series, xlabel):
        n, h = len(series), .8 / len(series)
        fig, ax = plt.subplots(figsize=(8.6, .62 * len(labels) * max(1, n * .62) + 1.5), dpi=150)
        for i, (name, vals, col) in enumerate(series):
            y = [j + (i - (n - 1) / 2) * h for j in range(len(labels))]
            ax.barh(y, vals, h * .86, color=col, label=name)
            for a, v in zip(y, vals):
                ax.text(v + 1, a, f"{v:.0f}%" if v >= 10 or v == 0 else f"{v:.1f}%", va="center", color=soft, fontsize=9.5)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=12.5, pad=26 if n > 1 else 10, x=0)
        if n > 1:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=n, frameon=False, fontsize=10, borderaxespad=.2)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    pairs = [("Unchanged", "unchanged", "unchanged"), ("JPEG quality 90", "JPEG quality 90", "JPEG quality 90"),
             ("JPEG quality 75", "JPEG quality 75", "JPEG quality 75"), ("20% brighter", "20% brighter", "20% brighter"),
             ("Rotated 2 to 3 degrees", "rotated 2 degrees", "rotated 3 degrees")]
    bars(ROOT / "reports/v1_vs_v2.png", "Genuine cards wrongly flagged by the pixel model", [p[0] for p in pairs],
         [("Version 1", [100 * v1["changes"][p[1]]["genuine_flagged"] for p in pairs], orange),
          ("Version 2", [100 * r["robustness"][p[2]]["bpcer"] for p in pairs], blue)], "")
    pix = {**r["test"]["pixels"]["apcer_by_attack"], **r["test_new_attack"]["pixels"]["apcer_by_attack"]}
    acc = {**r["test"]["accepted_forged_by_attack"], **r["test_new_attack"]["accepted_forged_by_attack"]}
    bars(ROOT / "reports/missed_by_attack.png", "Forged cards that get through (known designs)",
         [NAMES[k].replace(" (never trained on)", "\n(never trained on)") for k in NAMES],
         [("Pixel model alone", [100 * pix[k] for k in NAMES], orange),
          ("Pixels plus signed-data checks", [100 * acc[k] for k in NAMES], blue)], "")


if __name__ == "__main__":
    p = ROOT / "README.md"
    p.write_text(fill(p.read_text(encoding="utf-8")), encoding="utf-8")
    charts()
    print("README and charts updated")
