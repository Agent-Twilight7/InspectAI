# InspectAI inference service (FastAPI).
#
# CPU (default):
#   docker build -t inspectai .
# GPU (needs NVIDIA Container Toolkit on the host):
#   docker build -t inspectai:gpu --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 .
#
# No dataset, memory banks or pretrained weights are baked into the image:
# mount ./artifacts read-only and a cache volume for the backbone weights.
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    INSPECTAI_ARTIFACTS_DIR=/app/artifacts \
    INSPECTAI_DEVICE=auto \
    INSPECTAI_LOG_JSON=1 \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install torch==2.6.0 torchvision==0.21.0 --index-url ${TORCH_INDEX_URL} \
    && pip install -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY app.py .

RUN useradd --create-home --uid 1000 inspect \
    && mkdir -p /cache /app/artifacts \
    && chown -R inspect /cache /app
USER inspect

VOLUME ["/app/artifacts", "/cache"]
EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
