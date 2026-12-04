FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1
RUN pip install --no-cache-dir matplotlib==3.10.7 && mkdir -p /ipc && chown 65532:65532 /ipc
COPY server.py worker.py /opt/analysis/
USER 65532:65532
CMD ["python", "-I", "/opt/analysis/server.py"]
