# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
MoveNet pose adapter: 17 body points per boxed person, on a model that
may be used commercially (MoveNet, Google, Apache-2.0).

The pose logic is in ``service.py`` and ``engine.py``; the SDK provides
auth, metrics, the contract endpoints and the error envelope.

Run locally:
    OPENNVR_ADAPTER_TOKEN=secret \\
    python -m uvicorn adapters.movenet.main:app --host 0.0.0.0 --port 9015

Conformance check:
    python -m conformance http://localhost:9015 --token $OPENNVR_ADAPTER_TOKEN
"""
from __future__ import annotations

import os

from adapters.movenet.service import MAX_IMAGE_BYTES, MoveNetService
from opennvr_adapter_sdk import (
    AdapterApp,
    BodyShape,
    Cost,
    FairQueuing,
    Permissions,
    Scheduling,
)


def _egress() -> list[str]:
    """The model file is fetched on first boot unless the address is
    turned off (the published image has the file inside)."""
    fetching = os.environ.get("OPENNVR_MOVENET_MODEL_URL", "x").strip()
    return ["www.kaggle.com", "storage.googleapis.com"] if fetching else []


_adapter_app = AdapterApp(
    service_factory=MoveNetService,
    name="movenet-pose-estimation",
    version="0.1.0",
    vendor="open-nvr",
    license="AGPL-3.0",
    model_card_url="https://www.kaggle.com/models/google/movenet",
    tasks_advertised=["pose_estimation"],
    body_shape=BodyShape.IMAGE,
    max_body_bytes=MAX_IMAGE_BYTES,
    permissions=Permissions(
        gpu=False,
        network_egress=_egress(),
        host_filesystem=[],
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


def __getattr__(name: str):
    """``_service`` for tests, as the other adapters do."""
    if name == "_service":
        return _adapter_app.service
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
