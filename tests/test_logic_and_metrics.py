import datetime as dt

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from docuguard import logic, metrics
from docuguard.issuer import photo_descriptor
from docuguard.render import portrait
from docuguard.templates import TEMPLATES


def status(checks, name):
    return next(c.status for c in checks if c.name == name)


@pytest.fixture(scope="module")
def flat(make_card):
    card = make_card(0)[0]
    x0, y0, x1, y1 = card.template.photo
    lines = [(f.text, .99) for f in card.fields.values()]
    return card, logic.read_qr(card.image), lines, card.image[y0:y1, x0:x1]


@pytest.mark.parametrize("i", range(len(TEMPLATES)))
def test_every_design_passes_when_genuine(make_card, i):
    card = make_card(i, TEMPLATES[i])[0]
    x0, y0, x1, y1 = card.template.photo
    checks = logic.run_checks(logic.read_qr(card.image), [(f.text, .99) for f in card.fields.values()], card.image[y0:y1, x0:x1])
    assert {c.status for c in checks} == {"pass"}, checks


def test_one_changed_digit_is_caught(flat):
    card, payload, lines, photo = flat
    t = card.fields["dob"].text
    new = t[:-1] + ("1" if t[-1] != "1" else "2")
    lines = [(new if x == t else x, c) for x, c in lines]
    assert status(logic.run_checks(payload, lines, photo), "text_dob") == "fail"


def test_unsure_ocr_is_not_called_a_forgery(flat):
    card, payload, lines, photo = flat
    t = card.fields["surname"].text
    lines = [("X" + x[1:], .4) if x == t else (x, c) for x, c in lines]
    assert status(logic.run_checks(payload, lines, photo), "text_surname") == "unknown"


def test_swapped_photo_is_caught(flat):
    import random
    _, payload, lines, photo = flat
    for s in range(100, 130):                       # different enough faces must not pass
        assert status(logic.run_checks(payload, lines, portrait(random.Random(s))), "photo") != "pass" or \
            logic.descriptor_similarity(photo_descriptor(portrait(random.Random(s))), payload.descriptor) >= logic.PHOTO_PASS


def test_self_made_qr_is_rejected(make_card):
    card = make_card(0, qr_key=Ed25519PrivateKey.generate())[0]
    checks = logic.run_checks(logic.read_qr(card.image), [], None)
    assert [c.status for c in checks] == ["fail"]


def test_missing_qr_is_unknown_not_pass():
    assert [c.status for c in logic.run_checks(None, [], None)] == ["unknown"]


def test_expired_card_is_flagged(flat):
    _, payload, lines, photo = flat
    assert status(logic.run_checks(payload, lines, photo, today=dt.date(2099, 1, 1)), "expired") == "unknown"


def test_error_rates_on_a_known_case():
    g, f = np.array([.1, .2, .3, .9]), np.array([.2, .7, .8, .95])
    assert metrics.bpcer(g, .5) == .25 and metrics.apcer(f, .5) == .25
    assert metrics.eer(g, f) == pytest.approx(.25)
    t = metrics.threshold_at_bpcer(np.arange(100) / 100, .05)
    assert metrics.bpcer(np.arange(100) / 100, t) == .05
    s = metrics.summary(g, f, list("aabb"), .5, boot=20)
    assert s["apcer_worst"] == .5 and s["apcer_by_attack"] == {"a": .5, "b": 0.0}


def test_threshold_handles_tied_scores():
    g = np.zeros(50)
    assert metrics.bpcer(g, metrics.threshold_at_bpcer(g, .05)) == 0


def test_impossible_card_shapes_are_not_trusted():
    from docuguard.pipeline import plausible_card
    good = np.array([[100, 100], [900, 120], [890, 630], [95, 600]], float)
    assert plausible_card(good, 1280 * 960)
    for i in range(4):
        bad = good.copy()
        bad[i] = bad[i] * .6 + good.mean(0) * .4        # one corner pulled into the card
        assert not plausible_card(bad, 1280 * 960)
