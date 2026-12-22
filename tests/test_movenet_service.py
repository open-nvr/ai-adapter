# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The MoveNet adapter: body points for each boxed person."""
from __future__ import annotations

import json
import os

import pytest

from conformance.runner import CheckOutcome, ConformanceRunner
from tests._movenet_service_fixtures import (  # noqa: F401
    boot_app,
    movenet_app,
    movenet_environment,
    solid_jpeg,
)


def _infer(client, jpeg: bytes, **fields):
    return client.post("/infer", data={"params": json.dumps(fields)},
                       files={"frame": ("f.jpg", jpeg, "image/jpeg")})


# ── Contract ────────────────────────────────────────────────────────


def test_conforms_to_the_contract(movenet_app):
    runner = ConformanceRunner(base_url="", client=movenet_app)
    try:
        report = runner.run_all()
    finally:
        runner.close()
    failures = [r for r in report.results if r.outcome == CheckOutcome.FAIL]
    assert not failures, "\n".join(f"{r.name}: {r.detail}" for r in failures)


def test_capabilities(movenet_app):
    caps = movenet_app.get("/capabilities").json()
    assert caps["adapter"]["name"] == "movenet-pose-estimation"
    assert caps["model"]["name"] == "movenet-singlepose"
    assert caps["model"]["modalities_out"] == ["keypoints"]
    assert caps["tasks_advertised"] == ["pose_estimation"]
    assert caps["permissions"]["gpu"] is False
    # The address is turned off in the test environment, as in the image.
    assert caps["permissions"]["network_egress"] == []


# ── The task ────────────────────────────────────────────────────────


def test_one_person_per_box_in_the_order_sent(movenet_app, movenet_environment):
    boxes = [[10, 20, 110, 220], [150, 30, 250, 230]]
    r = _infer(movenet_app, movenet_environment["sample_jpeg"], boxes=boxes)
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert [p["bbox"] for p in result["persons"]] == [[float(v) for v in b] for b in boxes]
    assert len(result["persons"][0]["keypoints"]) == 17
    assert result["keypoint_names"][0] == "nose" and result["keypoint_names"][16] == "right_ankle"
    assert result["frame"] == {"w": 320, "h": 240}
    assert result["boxes_given"] is True
    assert movenet_environment["engine"].calls == [
        {"boxes": [[float(v) for v in b] for b in boxes], "fractions": False}]


def test_no_box_reads_the_whole_picture_and_says_so(movenet_app, movenet_environment):
    r = _infer(movenet_app, movenet_environment["sample_jpeg"])
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert len(result["persons"]) == 1
    assert result["boxes_given"] is False


def test_fraction_boxes_are_passed_as_fractions(movenet_app, movenet_environment):
    r = _infer(movenet_app, movenet_environment["sample_jpeg"],
               boxes=[[0.1, 0.2, 0.4, 0.9]], box_units="fraction")
    assert r.status_code == 200, r.text
    assert movenet_environment["engine"].calls[0]["fractions"] is True


@pytest.mark.parametrize("fields,code", [
    ({"boxes": "10,20,30,40"}, "invalid_boxes"),
    ({"boxes": [[10, 20, 30]]}, "invalid_boxes"),
    ({"boxes": [[10, 20, "30", 40]]}, "invalid_boxes"),
    ({"boxes": [[30, 20, 10, 40]]}, "invalid_boxes"),
    ({"boxes": [[10, 20, 30, 40]], "box_units": "fraction"}, "invalid_boxes"),
    ({"boxes": [[10, 20, 30, 40]], "box_units": "percent"}, "invalid_box_units"),
    ({"boxes": [[0, 0, 10, 10]] * 17}, "too_many_boxes"),
    ({"task": "object_detection"}, "unsupported_task"),
])
def test_bad_requests_are_refused_with_a_reason(movenet_app, movenet_environment, fields, code):
    r = _infer(movenet_app, movenet_environment["sample_jpeg"], **fields)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == code
    assert movenet_environment["engine"].calls == []


def test_not_a_picture(movenet_app):
    r = _infer(movenet_app, b"not an image")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_image"


def test_bad_model_name_is_a_load_failure_with_the_reason(movenet_environment, monkeypatch):
    monkeypatch.setenv("OPENNVR_MOVENET_MODEL", "huge")
    monkeypatch.delenv("OPENNVR_ADAPTER_TOKEN", raising=False)
    client, _ = boot_app(movenet_environment, monkeypatch)
    with client:
        assert client.get("/health").json()["status"] == "error"
        r = _infer(client, movenet_environment["sample_jpeg"])
        assert r.status_code == 503
        assert "OPENNVR_MOVENET_MODEL" in r.json()["error"]["message"]


# ── The engine's arithmetic ─────────────────────────────────────────


def test_square_is_a_quarter_larger_and_centred():
    from adapters.movenet.engine import square_for

    left, top, side = square_for((100, 100, 200, 300))
    assert side == 250                      # the long side, 200, times 1.25
    assert (left, top) == (25, 75)          # centred on (150, 200)


def test_points_come_back_in_picture_pixels_and_stay_inside():
    from adapters.movenet.engine import to_picture

    raw = [(0.5, 0.5, 0.9), (0.0, 0.0, 0.4), (1.0, 1.0, 1.7)]     # y, x, score
    out = to_picture(raw, left=-50, top=100, side=200, width=120, height=250)
    assert out[0] == [50.0, 200.0, 0.9]
    assert out[1] == [0.0, 100.0, 0.4]      # x = -50 is pulled to the edge
    assert out[2] == [120.0, 250.0, 1.0]    # beyond the picture, and a score above 1


def test_a_wrong_checksum_removes_the_file(tmp_path):
    from adapters.movenet import engine

    name = engine.MODELS["thunder"][0]
    (tmp_path / name).write_bytes(b"not the model")
    with pytest.raises(ValueError, match="SHA-256"):
        engine.ensure_model(str(tmp_path), "thunder", "")
    assert not (tmp_path / name).exists()


def test_a_missing_file_with_fetching_off_is_an_error(tmp_path):
    from adapters.movenet import engine

    with pytest.raises(FileNotFoundError):
        engine.ensure_model(str(tmp_path), "thunder", "")


# ── The real model, only where it is present ────────────────────────


@pytest.mark.skipif(not os.environ.get("OPENNVR_MOVENET_TEST_MODELS"),
                    reason="set OPENNVR_MOVENET_TEST_MODELS to a folder with the model file")
def test_real_model_reads_a_box():
    from adapters.movenet import engine

    path = engine.ensure_model(os.environ["OPENNVR_MOVENET_TEST_MODELS"], "thunder", "")
    eng = engine.MoveNetEngine.load(path)
    frame: dict = {}
    persons = eng.run(solid_jpeg(640, 480), [[0.25, 0.1, 0.75, 0.9]], frame, fractions=True)
    assert frame == {"w": 640, "h": 480}
    assert persons[0]["bbox"] == [160.0, 48.0, 480.0, 432.0]
    assert len(persons[0]["keypoints"]) == 17
    assert persons[0]["points_seen"] <= 3    # a grey picture holds nobody
