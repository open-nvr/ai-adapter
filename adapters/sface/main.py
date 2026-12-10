# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
SFace face-recognition adapter: the InsightFace adapter's tasks and
``/faces/*`` routes on models that may be used commercially (YuNet and
SFace from the OpenCV Zoo).

The face logic is in ``service.py`` and ``engine.py``; the SDK provides
auth, metrics, the contract endpoints and the error envelope.

Run locally:
    OPENNVR_ADAPTER_TOKEN=secret \\
    python -m uvicorn adapters.sface.main:app --host 0.0.0.0 --port 9014

Conformance check:
    python -m conformance http://localhost:9014 --token $OPENNVR_ADAPTER_TOKEN
"""
from __future__ import annotations

import os

from adapters.insightface.face_db import FaceDB
from adapters.insightface.face_routes import mount_face_routes
from adapters.sface.service import MAX_IMAGE_BYTES, SFaceService
from opennvr_adapter_sdk import (
    AdapterApp,
    BodyShape,
    Cost,
    FairQueuing,
    Permissions,
    Scheduling,
)

# Its own file, never the InsightFace adapter's: templates from the two
# models cannot be compared. OPENNVR_SFACE_FACE_DB moves it ("" keeps the
# database in memory only).
_FACE_DB_PATH_DEFAULT = os.path.join("model_weights", "sface_faces.json")
_FACE_DB_PATH = os.getenv("OPENNVR_SFACE_FACE_DB", _FACE_DB_PATH_DEFAULT)
_FACE_DB_PATH_ABS = os.path.abspath(_FACE_DB_PATH) if _FACE_DB_PATH else ""
_SHARED_FACE_DB = FaceDB(storage_path=_FACE_DB_PATH_ABS or None)


def _build_service() -> SFaceService:
    return SFaceService(face_db=_SHARED_FACE_DB)


def _egress() -> list[str]:
    """The model files are fetched on first boot unless both addresses
    are turned off (the published image has the files inside)."""
    fetching = any(os.environ.get(name, "x").strip() for name in
                   ("OPENNVR_SFACE_YUNET_URL", "OPENNVR_SFACE_SFACE_URL"))
    return ["media.githubusercontent.com"] if fetching else []


_adapter_app = AdapterApp(
    service_factory=_build_service,
    name="sface-recognition",
    version="0.1.0",
    vendor="open-nvr",
    license="AGPL-3.0",
    model_card_url="https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface",
    tasks_advertised=[
        "face_detection",
        "face_recognition",
        "face_embedding",
        "face_identify",
    ],
    body_shape=BodyShape.IMAGE,
    max_body_bytes=MAX_IMAGE_BYTES,
    permissions=Permissions(
        gpu=False,
        network_egress=_egress(),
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

mount_face_routes(
    app,
    adapter_app=_adapter_app,
    face_db=_SHARED_FACE_DB,
    max_image_bytes=MAX_IMAGE_BYTES,
    model_label="SFace",
)


def __getattr__(name: str):
    """``_service`` and ``_face_db`` for tests, as the other adapters do."""
    if name == "_service":
        return _adapter_app.service
    if name == "_face_db":
        return _SHARED_FACE_DB
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
