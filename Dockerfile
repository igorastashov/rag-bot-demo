# syntax=docker/dockerfile:1
ARG PYTHON_BASE=python:3.12-slim

FROM ${PYTHON_BASE} AS runtime
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    antiword tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng libreoffice-writer fonts-liberation fonts-crosextra-carlito \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install \
    --disable-pip-version-check --index-url "$TORCH_INDEX_URL" torch==2.8.0
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGR_AGENT_CORE=0.7.1+g1775f8b \
    python -m pip install --disable-pip-version-check -r requirements.txt

FROM node:22-alpine AS frontend
WORKDIR /web
COPY ui/package.json ui/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY ui/index.html ui/vite.config.js ./
COPY ui/src ./src
RUN npm run build

FROM runtime
COPY app ./app
COPY --from=frontend /web/dist ./ui/dist
EXPOSE 8501
HEALTHCHECK --start-period=20s CMD ["python", "-c", "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/api/health', timeout=5).status == 200"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8501"]
