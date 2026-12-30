import random

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from docuguard import issuer


@pytest.fixture
def signed():
    rec = issuer.Record.random(random.Random(1), "AVALORIAN")
    desc = np.arange(80).reshape(10, 8).astype(np.uint8) % 16
    return rec, desc, issuer.sign_payload(rec, desc)


def test_round_trip(signed):
    rec, desc, text = signed
    p = issuer.parse_payload(text)
    assert p.signature_ok and p.record == rec and (p.descriptor == desc).all()


def test_changed_data_breaks_the_signature(signed):
    raw = bytearray(issuer.b45decode(signed[2]))
    raw[raw.index(b"|M|" if b"|M|" in raw else b"|F|") + 1] ^= ord("M") ^ ord("F")
    assert issuer.parse_payload(issuer.b45encode(bytes(raw))).signature_ok is False


def test_another_key_is_not_trusted(signed):
    rec, desc, _ = signed
    assert issuer.parse_payload(issuer.sign_payload(rec, desc, Ed25519PrivateKey.generate())).signature_ok is False


@pytest.mark.parametrize("text", ["", "https://example.com", "A", "ABC", ":::", "é"])
def test_foreign_qr_codes_are_ignored(text):
    assert issuer.parse_payload(text) is None


def test_check_digit_catches_every_single_digit_change():
    n = issuer.Record.random(random.Random(3), "X").id_number
    assert issuer.verhoeff_valid(n)
    for i in range(12):
        for d in "0123456789".replace(n[i], ""):
            assert not issuer.verhoeff_valid(n[:i] + d + n[i + 1:])
