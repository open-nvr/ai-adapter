# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Fixtures for the MoveNet adapter tests.

The model is replaced by a fake engine that returns canned body points,
so the tests need no model file, no LiteRT and no network. The engine's
own arithmetic (the square cut for a box, mapping points back to the
picture, the checksum guard) is tested directly in
``test_movenet_service.py``; the real model is exercised only when
``OPENNVR_MOVENET_TEST_MODELS`` names a folder that holds it.
"""
from __future__ import annotations

import importlib
import io
import sys
from pathlib import Path

import pytest


class FakeEngine:
    """Stands in for ``MoveNetEngine``: ``calls`` records how it was asked."""

    model = "thunder"
    size = 256

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def run(self, image_bytes, boxes=None, frame_size=None, *, fractions=False):
        if not image_bytes.startswith(b"\xff\xd8"):
            from adapters.movenet.engine import ImageDecodeError
            raise ImageDecodeError("could not decode image bytes (expected JPEG / PNG / WebP)")
        self.calls.append({"boxes": [list(b) for b in (boxes or [])], "fractions": fractions})
        if frame_size is not None:
            frame_size["w"], frame_size["h"] = 320, 240
        boxes = boxes or [[0.0, 0.0, 320.0, 240.0]]
        return [{"bbox": [float(v) for v in box], "score": 0.8, "points_seen": 17,
                 "keypoints": [[10.0 + i, 20.0 + i, 0.8] for i in range(17)]} for box in boxes]


def solid_jpeg(width: int = 320, height: int = 240) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 200, 200)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture
def movenet_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENNVR_MOVENET_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENNVR_MOVENET_MODEL_URL", "")
    monkeypatch.delenv("OPENNVR_MOVENET_MODEL", raising=False)
    monkeypatch.delenv("OPENNVR_MOVENET_THREADS", raising=False)
    return {"engine": FakeEngine(), "sample_jpeg": solid_jpeg()}


def boot_app(env, monkeypatch: pytest.MonkeyPatch):
    for name in ("adapters.movenet.engine", "adapters.movenet.service", "adapters.movenet.main"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    import adapters.movenet.engine as engine_module
    import adapters.movenet.main as main_module

    monkeypatch.setattr(engine_module, "ensure_model", lambda *a, **k: "movenet.tflite")
    monkeypatch.setattr(engine_module.MoveNetEngine, "load",
                        classmethod(lambda cls, *a, **k: env["engine"]))
    from fastapi.testclient import TestClient
    return TestClient(main_module.app), main_module


@pytest.fixture
def movenet_app(movenet_environment, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENNVR_ADAPTER_TOKEN", raising=False)
    client, _ = boot_app(movenet_environment, monkeypatch)
    with client:
        yield client
