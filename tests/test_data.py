import random

import numpy as np
import pytest

from docuguard import dataset
from docuguard.attacks import HELD_OUT, TRAIN_ATTACKS, _digit_change
from docuguard.templates import DEV, FINAL, SEEN, TEMPLATES, random_template


def test_cards_are_readable_and_nothing_overlaps(make_card):
    for i, t in enumerate(TEMPLATES):
        card = make_card(i, t)[0]
        boxes = [f.box for f in card.fields.values()] + [t.photo, t.qr, t.header_box]
        for a in range(len(boxes)):
            assert boxes[a][2] <= 1000 and boxes[a][3] <= 630, t.name
            for b in range(a):
                p, q = boxes[a], boxes[b]
                assert min(p[2], q[2]) <= max(p[0], q[0]) or min(p[3], q[3]) <= max(p[1], q[1]), t.name
        # v1 drew 4-pixel text on Windows because its fonts were missing
        assert all(f.box[3] - f.box[1] > 14 for f in card.fields.values())


@pytest.mark.parametrize("name", list(TRAIN_ATTACKS))
def test_attacks_change_only_the_area_they_report(make_card, name):
    for i in range(3):
        card, img, H, prng, rng = make_card(i)
        out, quads = TRAIN_ATTACKS[name](img, H, card, rng, prng)
        assert out.shape == img.shape and out.dtype == np.uint8
        changed = np.abs(out.astype(int) - img).max(2) > 12
        ys, xs = np.nonzero(changed)
        assert len(ys) > 5, "the attack must be visible in the pixels"
        q = np.concatenate(quads)
        assert xs.min() > q[:, 0].min() - 30 and xs.max() < q[:, 0].max() + 30
        assert ys.min() > q[:, 1].min() - 30 and ys.max() < q[:, 1].max() + 30


def test_digit_change_always_differs(make_card):
    card = make_card(0)[0]
    for s in range(30):
        key = random.Random(s).choice(["dob", "id_number", "expiry"])
        i, new = _digit_change(card, key, random.Random(s))
        old = card.fields[key].text
        assert new != old and len(new) == len(old) and [a != b for a, b in zip(old, new)].count(True) == 1


def test_twins_share_a_split_and_a_group():
    a, b = (r for _, r in dataset.make_group("test", 3, 7))
    assert (a["label"], b["label"]) == (0, 1)
    assert a["group"] == b["group"] and a["split"] == b["split"]
    ids = {s: set() for s in dataset.SPLITS}
    for k, s in enumerate(dataset.SPLITS):
        ids[s] = {7_000_000 + k * 100_000 + i for i in range(dataset.SPLITS[s][0])}
    names = list(ids)
    assert all(not ids[x] & ids[y] for x in names for y in names if x != y)


def test_held_out_items_never_reach_training():
    for split in ("train", "val"):
        _, templates, attacks = dataset.SPLITS[split]
        assert not set(attacks) & set(HELD_OUT)
        assert not {t.name for t in templates} & {t.name for t in DEV + FINAL}
    assert {t.font for t in SEEN}.isdisjoint({t.font for t in DEV + FINAL})


def test_generation_is_repeatable():
    a, b = dataset.make_group("val", 5, 7), dataset.make_group("val", 5, 7)
    assert all((x[0] == y[0]).all() and x[1] == y[1] for x, y in zip(a, b))


def test_random_layouts_are_valid(make_card):
    for i in range(20):
        t = random_template(random.Random(i))
        assert len(t.fields) == 8 and make_card(i, t)[0].image.shape == (630, 1000, 3)


def test_final_designs_are_in_one_split_only():
    used = [s for s, (_, templates, _) in dataset.SPLITS.items() if set(t.name for t in templates) & {t.name for t in FINAL}]
    assert used == ["test_new_design"]


def test_reserved_fonts_are_never_used_to_make_training_data(monkeypatch):
    """Guards against a real leak found during development: retyped fields used reserved fonts."""
    from docuguard import attacks, render, train
    used, real = set(), render.load_font

    def spy(name, size):
        used.add(name)
        return real(name, size)
    monkeypatch.setattr(render, "load_font", spy)
    monkeypatch.setattr(attacks, "load_font", spy)
    for i in range(12):
        dataset.make_group("train", i, 7)
        train.make_pairs(i)
    assert len(used) > 4 and not used & {t.font for t in DEV + FINAL}
