ARG PYTHON_BASE=python:3.12-slim
FROM ${PYTHON_BASE} AS resources
ARG TABLE_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
USER root
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
RUN python -m pip install --no-cache-dir --index-url "${TABLE_TORCH_INDEX_URL}" torch==2.10.0 torchvision==0.25.0
RUN python -m pip install --no-cache-dir docling==2.156.0 pdfplumber
WORKDIR /opt/tables
COPY models.py .
RUN python models.py && mkdir -p /ipc && chown 65532:65532 /ipc
FROM resources
RUN apt-get update && apt-get install -y --no-install-recommends fontconfig fonts-liberation fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN getent group 65532 >/dev/null || groupadd -g 65532 tables
RUN getent passwd 65532 >/dev/null || useradd -u 65532 -g 65532 -d /tmp -s /usr/sbin/nologin tables
COPY rows.py server.py ./
ENV HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf
USER 65532:65532
CMD ["python", "server.py"]
