FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GLYPHEDIT_HOSTED=1 \
    GLYPHEDIT_DATA=/home/glyphedit/data HOME=/home/glyphedit \
    GLYPHEDIT_OCR=onnx GLYPHEDIT_MODELS=/models OMP_NUM_THREADS=2 MALLOC_ARENA_MAX=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 glyph \
    && mkdir -p /home/glyphedit/data && chown -R glyph:glyph /home/glyphedit
WORKDIR /app
COPY requirements-hosted.txt tools/fetch_models.py ./
RUN python -m pip install --no-cache-dir -r requirements-hosted.txt && python fetch_models.py /models
COPY . .
COPY --from=frontend /build/dist ./frontend/dist
USER glyph
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --no-access-log"]
