FROM python:3.12-slim

# libgl1 and libglib2.0-0 are needed by OpenCV, which the OCR package pulls in
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY docuguard/ docuguard/
# CPU-only PyTorch keeps the image several GB smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e .
COPY models/ models/
COPY demo/ demo/

RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "docuguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
