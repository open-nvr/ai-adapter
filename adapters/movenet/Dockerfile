# syntax=docker/dockerfile:1.7
# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# MoveNet pose adapter: 17 body points per boxed person, on a model that
# may be used commercially (see NOTICE.md).
#
# Build from the repository root:
#   docker build -f adapters/movenet/Dockerfile -t movenet-adapter .
#
# Run:
#   docker run --rm -p 9015:9015 -e OPENNVR_ADAPTER_TOKEN=secret movenet-adapter
#
# The model file (12 MB) is inside the image, fetched at build from the
# publisher and checked against the sum below, so the container needs no
# network at run time. There is one flavour: the model runs on the CPU
# through LiteRT.
FROM python:3.11-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir \
        fastapi==0.127.0 \
        uvicorn==0.40.0 \
        pydantic==2.12.5 \
        httpx==0.28.1 \
        python-multipart==0.0.20 \
        numpy==1.26.4 \
        opencv-python-headless==4.10.0.84 \
        ai-edge-litert==2.5.0

ADD --checksum=sha256:41641538679ec79b07d4101e591dda47d098c09af29607674b2a40b8a3798dd3 \
    https://www.kaggle.com/api/v1/models/google/movenet/tfLite/singlepose-thunder-tflite-float16/1/download/4.tflite \
    /models/movenet_singlepose_thunder_float16_4.tflite

COPY adapters/movenet/  ./adapters/movenet/

COPY opennvr_adapter_sdk/  ./opennvr_adapter_sdk/
RUN pip install --no-cache-dir ./opennvr_adapter_sdk

ENV PYTHONPATH=/app \
    OPENNVR_ADAPTER_TOKEN="" \
    OPENNVR_MOVENET_MODEL_DIR=/models \
    OPENNVR_MOVENET_MODEL_URL=""

EXPOSE 9015
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import httpx, sys; sys.exit(0 if httpx.get('http://127.0.0.1:9015/health', timeout=2).status_code == 200 else 1)"
CMD ["uvicorn", "adapters.movenet.main:app", "--host", "0.0.0.0", "--port", "9015"]
