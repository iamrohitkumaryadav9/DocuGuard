import random

import numpy as np
import pytest

from docuguard.capture import capture
from docuguard.issuer import Record
from docuguard.render import render_card
from docuguard.templates import TEMPLATES


@pytest.fixture(scope="session")
def make_card():
    def make(i=0, template=None, qr_key=None):
        t = template or TEMPLATES[i % len(TEMPLATES)]
        prng = random.Random(1000 + i)
        card = render_card(t, Record.random(prng, t.nationality), prng, qr_key=qr_key)
        img, H = capture(card.image, np.random.default_rng(1000 + i))
        return card, img, H, prng, np.random.default_rng(2000 + i)
    return make
