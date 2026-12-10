# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The SFace adapter: the InsightFace adapter's tasks and routes on
YuNet and SFace."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from conformance.runner import CheckOutcome, ConformanceRunner
from tests._sface_service_fixtures import (  # noqa: F401
    EMBEDDING_ALICE,
    EMBEDDING_BOB,
    boot_app,
    face,
    sface_app,
    sface_environment,
)


def _infer(client, jpeg: bytes, **fields):
    return client.post("/infer", data={"params": json.dumps(fields)},
                       files={"frame": ("f.jpg", jpeg, "image/jpeg")})


def _register(client, jpeg: bytes, person_id: str, name: str):
    return client.post("/faces/register", data={"person_id": person_id, "name": name},
                       files={"frame": ("p.jpg", jpeg, "image/jpeg")})


# ── Contract ────────────────────────────────────────────────────────


def test_conforms_to_the_contract(sface_app):
    runner = ConformanceRunner(base_url="", client=sface_app)
    try:
        report = runner.run_all()
    finally:
        runner.close()
    failures = [r for r in report.results if r.outcome == CheckOutcome.FAIL]
    assert not failures, "\n".join(f"{r.name}: {r.detail}" for r in failures)


def test_capabilities_name_the_four_face_tasks(sface_app):
    caps = sface_app.get("/capabilities").json()
    assert caps["adapter"]["name"] == "sface-recognition"
    assert caps["model"]["name"] == "yunet-sface"
    assert set(caps["tasks_advertised"]) == {
        "face_detection", "face_recognition", "face_embedding", "face_identify"}
    assert caps["permissions"]["gpu"] is False


# ── Tasks ───────────────────────────────────────────────────────────


def test_detection_computes_no_template(sface_app, sface_environment):
    body = _infer(sface_app, sface_environment["sample_jpeg"]).json()
    assert body["result"]["task"] == "face_detection"
    assert body["result"]["face_count"] == 1
    assert "embedding" not in body["result"]["faces"][0]
    assert sface_environment["engine"].calls[-1] == {"detect_only": True}


def test_embedding_is_128_numbers(sface_app, sface_environment):
    body = _infer(sface_app, sface_environment["sample_jpeg"], task="face_embedding").json()
    assert len(body["result"]["embedding"]) == 128
    assert body["model_name"] == "yunet-sface"


def test_recognition_finds_an_enrolled_person_and_not_a_stranger(sface_app, sface_environment):
    jpeg, engine = sface_environment["sample_jpeg"], sface_environment["engine"]
    assert _register(sface_app, jpeg, "alice", "Alice").status_code == 200

    hit = _infer(sface_app, jpeg, task="face_recognition").json()["result"]
    assert hit["recognized"] is True and hit["person_id"] == "alice"
    assert hit["threshold"] == pytest.approx(0.43)
    assert hit["model_pack"] == "yunet-sface"

    engine.faces = [face(EMBEDDING_BOB)]
    miss = _infer(sface_app, jpeg, task="face_recognition").json()["result"]
    assert miss["recognized"] is False and miss["similarity"] == pytest.approx(0.0)


def test_identify_looks_up_every_face(sface_app, sface_environment):
    jpeg, engine = sface_environment["sample_jpeg"], sface_environment["engine"]
    _register(sface_app, jpeg, "alice", "Alice")
    engine.faces = [face(EMBEDDING_ALICE), face(EMBEDDING_BOB, bbox=(10, 10, 60, 70))]
    result = _infer(sface_app, jpeg, task="face_identify").json()["result"]
    assert result["face_count"] == 2 and result["recognized_count"] == 1
    assert result["frame"] == {"w": 320, "h": 240}
    assert [f["person_id"] for f in result["faces"]] == ["alice", None]


def test_identify_without_matching_only_detects(sface_app, sface_environment):
    result = _infer(sface_app, sface_environment["sample_jpeg"],
                    task="face_identify", match="false").json()["result"]
    assert result["registered_faces"] is None
    assert sface_environment["engine"].calls[-1] == {"detect_only": True}


def test_faces_below_the_confidence_floor_are_dropped(sface_app, sface_environment):
    sface_environment["engine"].faces = [face(confidence=0.4)]
    assert _infer(sface_app, sface_environment["sample_jpeg"]).json()["result"]["face_count"] == 0


def test_bad_requests_get_the_contract_error(sface_app, sface_environment):
    jpeg = sface_environment["sample_jpeg"]
    assert _infer(sface_app, jpeg, task="face_swap").status_code == 400
    assert _infer(sface_app, jpeg, task="face_recognition", threshold="2").status_code == 400
    assert _infer(sface_app, b"not a picture").status_code == 400


def test_registering_a_group_photo_is_refused(sface_app, sface_environment):
    sface_environment["engine"].faces = [face(EMBEDDING_ALICE), face(EMBEDDING_BOB)]
    resp = _register(sface_app, sface_environment["sample_jpeg"], "alice", "Alice")
    assert resp.status_code == 422 and "2 faces" in resp.json()["detail"]


# ── Load ────────────────────────────────────────────────────────────


def test_a_database_enrolled_with_another_model_is_refused(sface_environment, monkeypatch):
    """512-number templates are InsightFace's. Loading them here would
    fail on the first frame; the adapter says why at start instead."""
    sface_environment["db_path"].write_text(json.dumps({"schema_version": 2, "records": [{
        "person_id": "alice", "name": "Alice", "category": "family",
        "embeddings": [[0.1] * 512], "metadata": {}}]}))
    client, main_module = boot_app(sface_environment, monkeypatch)
    assert len(main_module._face_db) == 1
    with client:
        health = client.get("/health").json()
        assert health["status"] == "error"
        resp = _infer(client, sface_environment["sample_jpeg"])
        assert resp.status_code == 503 and "512" in resp.text


def test_a_bad_det_size_is_a_load_failure(sface_environment, monkeypatch):
    monkeypatch.setenv("OPENNVR_SFACE_DET_SIZE", "banana")
    client, _ = boot_app(sface_environment, monkeypatch)
    with client:
        assert client.get("/health").json()["status"] == "error"


# ── Engine ──────────────────────────────────────────────────────────


def test_det_size_from_env(monkeypatch):
    from adapters.sface import engine

    monkeypatch.delenv("OPENNVR_SFACE_DET_SIZE", raising=False)
    assert engine.det_size_from_env() == engine.DEFAULT_DET_SIZE
    monkeypatch.setenv("OPENNVR_SFACE_DET_SIZE", "1280")
    assert engine.det_size_from_env() == 1280
    monkeypatch.setenv("OPENNVR_SFACE_DET_SIZE", "100")
    with pytest.raises(ValueError):
        engine.det_size_from_env()


def test_merge_keeps_the_higher_score_of_one_face_found_twice():
    import numpy as np
    from adapters.sface import engine

    def row(x, y, w, h, score):
        return [x, y, w, h] + [0.0] * 10 + [score]

    rows = np.asarray([row(100, 100, 50, 50, 0.80),      # fine pass
                       row(102, 101, 50, 50, 0.95),      # the same face, coarse pass
                       row(400, 100, 40, 40, 0.70)], dtype=np.float32)
    kept = engine._merge(rows)
    assert sorted(round(float(r[14]), 2) for r in kept) == [0.70, 0.95]


def test_a_model_file_with_the_wrong_sum_is_removed(tmp_path):
    from adapters.sface import engine

    (tmp_path / engine.YUNET_FILE).write_bytes(b"not the model")
    (tmp_path / engine.SFACE_FILE).write_bytes(b"not the model")
    with pytest.raises(ValueError, match="SHA-256"):
        engine.ensure_models(str(tmp_path), "", "")
    assert not (tmp_path / engine.YUNET_FILE).exists()


def test_missing_models_with_fetching_off_say_so(tmp_path):
    from adapters.sface import engine

    with pytest.raises(FileNotFoundError):
        engine.ensure_models(str(tmp_path), "", "")


_MODELS = os.environ.get("OPENNVR_SFACE_TEST_MODELS", "")


@pytest.mark.skipif(not _MODELS, reason="set OPENNVR_SFACE_TEST_MODELS to a folder with the two model files")
def test_the_real_models_read_a_blank_wall_as_no_face():
    import cv2
    import numpy as np
    from adapters.sface import engine

    yunet, sface = engine.ensure_models(_MODELS, "", "")
    real = engine.SFaceEngine.load(yunet, sface)
    wall = cv2.imencode(".jpg", np.full((720, 1280, 3), 180, np.uint8))[1].tobytes()
    size: dict = {}
    assert real.run(wall, size) == []
    assert size == {"w": 1280, "h": 720}
    assert Path(yunet).name == engine.YUNET_FILE
