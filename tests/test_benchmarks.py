import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))


def test_fantasyid_runner_on_a_tiny_copy_of_its_format(tmp_path, make_card):
    """Checks the code path only. It says nothing about accuracy on the real dataset."""
    import fantasyid

    from docuguard.attacks import photo_swap
    for split, ids in (("train", range(6)), ("test", range(6, 9))):
        rows = []
        for i in ids:
            card, img, H, prng, rng = make_card(i)
            for name, im, lab, typ in ((f"c{i}", img, 0, ""), (f"c{i}-d1", photo_swap(img, H, card, rng, prng)[0], 1, "digital_1")):
                p = f"{split}/{name}.jpg"
                (tmp_path / split).mkdir(exist_ok=True)
                cv2.imwrite(str(tmp_path / p), im[300:620, 300:900, ::-1])
                rows.append([p, lab, typ])
        with open(tmp_path / f"{split}.csv", "w", newline="") as f:
            csv.writer(f).writerows([["path", "is_attack", "attack_type"], *rows])
    tr, va, te = fantasyid.load(tmp_path)
    assert not set(tr.card) & set(va.card) and len(te) == 6
    for mode in ("zero-shot", "finetune"):
        rep = fantasyid.main(["--root", str(tmp_path), "--mode", mode, "--epochs", "1", "--out", str(tmp_path / "out")])
        assert rep["n_genuine"] == rep["n_forged"] == 3 and 0 <= rep["auc"] <= 1
