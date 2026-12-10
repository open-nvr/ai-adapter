# syntax=docker/dockerfile:1.7
# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# SFace face-recognition adapter: YuNet + SFace from the OpenCV Zoo,
# models that may be used commercially (see NOTICE.md).
#
# Build from the repository root:
#   docker build -f adapters/sface/Dockerfile -t sface-adapter .
#
# Run:
#   docker run --rm -p 9014:9014 -e OPENNVR_ADAPTER_TOKEN=secret \
#       -v sface_faces:/data sface-adapter
#
# The two model files (39 MB together) are inside the image, fetched at
# build from the OpenCV Zoo and checked against the sums below, so the
# container needs no network at run time. There is one flavour: both
# models run on the CPU through OpenCV.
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
        opencv-python-headless==4.10.0.84

ADD --checksum=sha256:8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
    /models/face_detection_yunet_2023mar.onnx
ADD --checksum=sha256:0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx \
    /models/face_recognition_sface_2021dec.onnx

# The face database, the /faces/* routes and the result builders are the
# InsightFace adapter's own code (ours, AGPL). The insightface package
# and its model pack are not installed.
COPY adapters/insightface/__init__.py adapters/insightface/face_db.py \
     adapters/insightface/face_routes.py adapters/insightface/service.py \
     ./adapters/insightface/
COPY adapters/sface/  ./adapters/sface/

COPY opennvr_adapter_sdk/  ./opennvr_adapter_sdk/
RUN pip install --no-cache-dir ./opennvr_adapter_sdk

ENV PYTHONPATH=/app \
    OPENNVR_ADAPTER_TOKEN="" \
    OPENNVR_SFACE_MODEL_DIR=/models \
    OPENNVR_SFACE_YUNET_URL="" \
    OPENNVR_SFACE_SFACE_URL="" \
    OPENNVR_SFACE_FACE_DB=/data/faces.json

EXPOSE 9014
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import httpx, sys; sys.exit(0 if httpx.get('http://127.0.0.1:9014/health', timeout=2).status_code == 200 else 1)"
CMD ["uvicorn", "adapters.sface.main:app", "--host", "0.0.0.0", "--port", "9014"]
