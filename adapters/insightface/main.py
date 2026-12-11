# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
InsightFace face-recognition adapter — contract-compliant FastAPI service.

The face logic lives in ``adapters/insightface/service.py``; the SDK
provides everything else — auth, metrics, correlation_id, the six
mandatory contract endpoints, body parsing, error envelope
translation, lifespan.

This adapter ALSO exposes a few face-DB CRUD routes that aren't in
the contract: register, list, get, delete. They're auth-protected
by the SDK's ``AuthAndCorrelationMiddleware`` exactly like the
contract endpoints — the middleware gates every path except the
documented open ones. The legacy adapter exposed these under
``/faces/*`` and the Smart Doorbell example expects the same URLs,
so we preserve them.

Run locally:
    OPENNVR_ADAPTER_TOKEN=secret \\
    python -m uvicorn adapters.insightface.main:app --host 0.0.0.0 --port 9005

Conformance check:
    python -m conformance http://localhost:9005 --token $OPENNVR_ADAPTER_TOKEN
"""
from __future__ import annotations

import logging
import os

from adapters.insightface.face_db import FaceDB
from adapters.insightface.face_routes import mount_face_routes
from adapters.insightface.service import (
    MAX_IMAGE_BYTES,
    InsightFaceService,
)
from opennvr_adapter_sdk.providers import accelerator_available  # noqa: E402
from opennvr_adapter_sdk import (
    AdapterApp,
    BodyShape,
    Cost,
    FairQueuing,
    Permissions,
    Scheduling,
)

logger = logging.getLogger(__name__)

# Where the face DB persists between restarts. Operators override via
# ``OPENNVR_INSIGHTFACE_FACE_DB`` (use ``""`` for in-memory only).
_FACE_DB_PATH_DEFAULT = os.path.join("model_weights", "insightface_faces.json")
_FACE_DB_PATH = os.getenv("OPENNVR_INSIGHTFACE_FACE_DB", _FACE_DB_PATH_DEFAULT)
# Resolve to absolute so KAI-C's operator-approval UI surfaces a path
# operators can interpret without knowing the container CWD.
_FACE_DB_PATH_ABS = os.path.abspath(_FACE_DB_PATH) if _FACE_DB_PATH else ""
_SHARED_FACE_DB = FaceDB(storage_path=_FACE_DB_PATH_ABS or None)


def _build_service() -> InsightFaceService:
    """Factory used by AdapterApp's lazy lifespan. Re-binds the shared
    FaceDB to the service so the inference path and the CRUD routes
    see the same registered faces."""
    return InsightFaceService(face_db=_SHARED_FACE_DB)


_adapter_app = AdapterApp(
    service_factory=_build_service,
    name="insightface-recognition",
    version="1.0.0",
    vendor="open-nvr",
    license="AGPL-3.0",
    model_card_url="https://github.com/deepinsight/insightface",
    tasks_advertised=[
        "face_detection",
        "face_recognition",
        "face_embedding",
        "face_identify",
    ],
    body_shape=BodyShape.IMAGE,
    max_body_bytes=MAX_IMAGE_BYTES,
    permissions=Permissions(
        # CPU works; GPU users override via the OPENNVR_INSIGHTFACE_CTX
        # env var. We declare gpu=False here so KAI-C registers us
        # without a GPU-grant prompt; operators with GPU upgrade can
        # add the permission grant via a config edit.
        # §8 — truthful for the build: the -intel flavour (OpenVINO on the
        # iGPU/NPU) or a CUDA build declares gpu=True, the cpu image False.
        gpu=accelerator_available(),
        network_egress=[],
        # The face DB file path on disk — declared so KAI-C
        # sovereignty knows the adapter writes here. Absolute path
        # so the approval prompt is unambiguous regardless of CWD.
        host_filesystem=[_FACE_DB_PATH_ABS] if _FACE_DB_PATH_ABS else [],
        shared_memory_paths=[],
        host_metadata=False,
    ),
    scheduling=Scheduling(
        max_inflight=1,
        preferred_batch_size=1,
        fair_queuing=FairQueuing.PER_CAMERA,
    ),
    cost=Cost(currency="USD"),
    supports_stream=False,
)

app = _adapter_app.fastapi_app


# ── Face DB CRUD ────────────────────────────────────────────────────
#
# The /faces/* routes (register, list, get, edit, delete) live in
# face_routes.py, shared with the SFace adapter. They use the same
# FaceDB instance as the inference path, so a register call is seen by
# the next /infer face_recognition call.

mount_face_routes(
    app,
    adapter_app=_adapter_app,
    face_db=_SHARED_FACE_DB,
    max_image_bytes=MAX_IMAGE_BYTES,
    model_label="InsightFace",
)


# PEP 562 module-level __getattr__ — exposes ``_service`` as a synthetic
# attribute so test fixtures that reach into ``main._service`` keep
# working post-SDK-refactor. Same idiom as the YOLOv8 / fast-plate-ocr
# adapters.
def __getattr__(name: str):
    if name == "_service":
        return _adapter_app.service
    if name == "_face_db":
        return _SHARED_FACE_DB
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
