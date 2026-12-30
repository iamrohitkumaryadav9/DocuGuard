"""HTTP service and demo page.

    uvicorn docuguard.api:app --port 8000      then open http://localhost:8000

ID photos are sensitive, so nothing is written to disk and responses must not be cached.
"""

from __future__ import annotations

import base64
import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from . import __version__
from .pipeline import DocuGuard, overlay

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
DEMO = Path(__file__).parent.parent / "demo"
_state: dict = {}
_slots = threading.BoundedSemaphore(int(os.environ.get("DOCUGUARD_MAX_PARALLEL", "2")))


@asynccontextmanager
async def lifespan(_: FastAPI):
    _state["model"] = DocuGuard()       # fail at start-up, not on the first request
    yield
    _state.clear()


app = FastAPI(title="DocuGuard", version=__version__, lifespan=lifespan,
              description="Tamper detection for fictional ID cards. Research demo, not a KYC product.")
origins = [o for o in os.environ.get("DOCUGUARD_CORS_ORIGINS", "").split(",") if o]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"])


@app.middleware("http")
async def private_responses(request: Request, call_next):
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BYTES + 10_000:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "File is larger than 10 MB"}, 413)
    response = await call_next(request)
    if request.url.path == "/verify":
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    try:
        im = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP"))
        if im.width * im.height > MAX_PIXELS:
            raise HTTPException(413, "Image has too many pixels")
        im = ImageOps.exif_transpose(im).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Could not read the file as a JPEG, PNG or WebP image") from None
    if min(im.size) < 200:
        raise HTTPException(400, "Image is too small to inspect")
    return np.asarray(im).copy()


@app.get("/health")
def health():
    return {"status": "ok" if "model" in _state else "loading", "version": __version__}


@app.post("/verify")
def verify(file: UploadFile = File(...), explain: bool = False):
    """Returns accept, review or reject, with reasons. `explain=true` adds a marked-up picture."""
    img = decode(file.file.read(MAX_BYTES + 1))
    with _slots:
        result = _state["model"](img, want_mask=explain)
    body = result.as_dict()
    if explain:
        ok, buf = cv2.imencode(".jpg", overlay(img, result, _state["model"].t_review)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        body["overlay_jpeg_base64"] = base64.b64encode(buf.tobytes()).decode()
    return body


if DEMO.exists():
    app.mount("/samples", StaticFiles(directory=DEMO / "samples", check_dir=False), name="samples")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(DEMO / "index.html")
