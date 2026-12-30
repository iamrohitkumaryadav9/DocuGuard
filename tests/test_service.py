import base64
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docuguard.api import MAX_BYTES, app

SAMPLES = Path(__file__).parents[1] / "demo" / "samples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def send(client, data, explain=False):
    return client.post("/verify", params={"explain": explain}, files={"file": ("x.jpg", data, "image/jpeg")})


def test_health_and_demo_page(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "DocuGuard" in client.get("/").text


def test_samples_get_the_right_answer(client):
    assert send(client, (SAMPLES / "genuine.jpg").read_bytes()).json()["decision"] == "accept"
    for name in ("digit_edit", "photo_swap", "copy_move", "neural_text"):
        r = send(client, (SAMPLES / f"{name}.jpg").read_bytes()).json()
        assert r["decision"] == "reject" and r["reasons"], name


def test_genuine_card_survives_a_resave(client):
    """The v1 model rejected every genuine card after this."""
    buf = io.BytesIO()
    Image.open(SAMPLES / "genuine.jpg").save(buf, "JPEG", quality=85)
    assert send(client, buf.getvalue()).json()["decision"] != "reject"


def test_users_never_get_each_others_picture(client):
    """v1 wrote every overlay to one shared file in /tmp."""
    files = [(SAMPLES / f"{n}.jpg").read_bytes() for n in ("genuine", "photo_swap", "digit_edit", "copy_move")] * 2

    def one(data):
        r = send(client, data, True)
        assert r.headers["cache-control"] == "no-store"
        got = Image.open(io.BytesIO(base64.b64decode(r.json()["overlay_jpeg_base64"]))).convert("RGB")
        own = Image.open(io.BytesIO(data)).convert("RGB")
        return got.size == own.size and np.abs(np.asarray(got).astype(int) - np.asarray(own)).mean() < 8
    with ThreadPoolExecutor(4) as ex:
        assert all(ex.map(one, files))


def test_bad_uploads_get_clear_errors(client):
    assert send(client, b"not an image").status_code == 400
    assert send(client, b"0" * (MAX_BYTES + 20_000)).status_code == 413
    buf = io.BytesIO()
    Image.new("RGB", (50, 50)).save(buf, "PNG")
    assert send(client, buf.getvalue()).status_code == 400


def test_a_picture_without_a_card_goes_to_a_human(client):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (600, 800, 3), np.uint8)).save(buf, "JPEG")
    assert send(client, buf.getvalue()).json()["decision"] == "review"
