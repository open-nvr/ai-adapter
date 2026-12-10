# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Fixtures for the SFace adapter tests.

The two OpenCV models are replaced by a fake engine that returns canned
faces, so the tests need no model files and no network. The engine's own
arithmetic (merging two detection passes, the checksum guard) is tested
directly in ``test_sface_service.py``; the real models are exercised only
when ``OPENNVR_SFACE_TEST_MODELS`` names a folder that holds them.
"""
from __future__ import annotations

import importlib
import io
import sys
from pathlib import Path

import pytest

# Two templates of the adapter's size whose cosine similarity is 0.
EMBEDDING_ALICE: list[float] = [0.125 if i < 64 else 0.0 for i in range(128)]
EMBEDDING_BOB: list[float] = [0.0 if i < 64 else 0.125 for i in range(128)]


def face(embedding: list[float] | None = EMBEDDING_ALICE, *, confidence: float = 0.95,
         bbox: tuple[int, int, int, int] = (100, 120, 200, 240)) -> dict:
    entry = {"bbox": list(bbox), "confidence": confidence,
             "landmarks": [[110, 130], [140, 130], [125, 160], [115, 180], [135, 180]]}
    if embedding is not None:
        entry["embedding"] = list(embedding)
    return entry


class FakeEngine:
    """Stands in for ``SFaceEngine``: ``faces`` is what the next picture
    holds, ``calls`` records how it was asked."""

    def __init__(self) -> None:
        self.faces: list[dict] = [face()]
        self.calls: list[dict] = []
        self.det_size = 1920

    def run(self, image_bytes, frame_size=None, *, detect_only=False):
        if not image_bytes.startswith(b"\xff\xd8"):
            from adapters.sface.engine import ImageDecodeError
            raise ImageDecodeError("could not decode image bytes (expected JPEG / PNG / WebP)")
        self.calls.append({"detect_only": detect_only})
        if frame_size is not None:
            frame_size["w"], frame_size["h"] = 320, 240
        out = [dict(f) for f in self.faces]
        if detect_only:
            for f in out:
                f.pop("embedding", None)
        return out


def solid_jpeg(width: int = 320, height: int = 240) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 200, 200)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture
def sface_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A sandboxed face database and a fake engine in place of the models."""
    monkeypatch.setenv("OPENNVR_SFACE_FACE_DB", str(tmp_path / "faces.json"))
    monkeypatch.setenv("OPENNVR_SFACE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENNVR_SFACE_YUNET_URL", "")
    monkeypatch.setenv("OPENNVR_SFACE_SFACE_URL", "")
    monkeypatch.delenv("OPENNVR_SFACE_DET_SIZE", raising=False)
    engine = FakeEngine()
    return {"engine": engine, "db_path": tmp_path / "faces.json", "sample_jpeg": solid_jpeg()}


def boot_app(env, monkeypatch: pytest.MonkeyPatch):
    for name in ("adapters.sface.engine", "adapters.sface.service", "adapters.sface.main"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    import adapters.sface.engine as engine_module
    import adapters.sface.main as main_module

    monkeypatch.setattr(engine_module, "ensure_models", lambda *a, **k: ("yunet", "sface"))
    monkeypatch.setattr(engine_module.SFaceEngine, "load",
                        classmethod(lambda cls, *a, **k: env["engine"]))
    from fastapi.testclient import TestClient
    return TestClient(main_module.app), main_module


@pytest.fixture
def sface_app(sface_environment, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENNVR_ADAPTER_TOKEN", raising=False)
    client, _ = boot_app(sface_environment, monkeypatch)
    with client:
        yield client
