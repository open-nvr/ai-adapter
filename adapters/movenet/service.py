# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
MoveNetService: 17 body points per person from a model that may be used
commercially (MoveNet, Google, Apache-2.0).

One task, ``pose_estimation``, with the ``yolo-pose`` adapter's result
shape. The difference an app must know: MoveNet reads one person per
crop and finds nobody by itself. Send ``boxes`` (the person boxes
OpenNVR's detector already made); with none, the whole picture is read
as a single person.

Parameters of ``/infer``:

* ``boxes``: a list of ``[x1, y1, x2, y2]``, at most ``MAX_BOXES``.
* ``box_units``: ``"pixels"`` (default) or ``"fraction"`` (0..1 of the
  picture, the form OpenNVR's detections use).
"""
from __future__ import annotations

import logging
import os
import platform
import threading
import time
from datetime import datetime, timezone
from typing import Any

from opennvr_adapter_sdk import (
    AdapterService,
    ErrorCategory,
    HardwareEvaluationResponse,
    HardwareVerdict,
    HealthStatus,
    InferResponse,
    ModelInfo,
    ServiceError,
)

from adapters.movenet import engine as movenet_engine
from adapters.movenet.engine import KEYPOINTS, MODELS, ImageDecodeError, MoveNetEngine

logger = logging.getLogger(__name__)

__all__ = ["MAX_BOXES", "MAX_IMAGE_BYTES", "MODEL_NAME", "MoveNetService"]

MODEL_NAME: str = "movenet-singlepose"
MAX_IMAGE_BYTES: int = 10 * 1024 * 1024
DEFAULT_MODEL_DIR: str = os.path.join("model_weights", "movenet")
# Each box is one run of the model (about 80 ms for Thunder on four ARM
# cores; see the README), and requests are answered one at a time. A
# crowded frame is the app's to thin out, not this adapter's to queue.
MAX_BOXES: int = 16
_TASK = "pose_estimation"
_UNITS = ("pixels", "fraction")


class MoveNetService(AdapterService):
    """SDK pose service backed by MoveNet on LiteRT."""

    def __init__(self) -> None:
        self._engine: MoveNetEngine | None = None
        self._load_state: HealthStatus = HealthStatus.LOADING
        self._load_error: str | None = None
        self._fingerprint: str | None = None
        self._model: str = movenet_engine.DEFAULT_MODEL
        self._threads: int = movenet_engine.DEFAULT_THREADS
        self._model_dir: str = (
            os.getenv("OPENNVR_MOVENET_MODEL_DIR", "").strip() or DEFAULT_MODEL_DIR)
        self._lock = threading.Lock()
        self._started_at: datetime = datetime.now(timezone.utc)

    # ── AdapterService impl ────────────────────────────────────────

    def load(self) -> None:
        with self._lock:
            if self._load_state == HealthStatus.OK:
                return
            self.metrics.register_counter(
                "adapter_pose_persons_total", "People whose body points were read.")
            try:
                self._model = movenet_engine.model_from_env()
                self._threads = movenet_engine.threads_from_env()
                # Unset: the publisher's address. "": no fetching, the file
                # is expected in the model folder (the published image).
                url = os.environ.get("OPENNVR_MOVENET_MODEL_URL")
                path = movenet_engine.ensure_model(
                    self._model_dir, self._model, None if url is None else url.strip())
                self._engine = MoveNetEngine.load(path, self._model, self._threads)
                self._fingerprint = f"sha256:{MODELS[self._model][2]}"
                self._load_state = HealthStatus.OK
                self._load_error = None
                logger.info("MoveNetService ready: model=%s dir=%s threads=%d",
                            self._model, self._model_dir, self._threads)
            except Exception as exc:
                self._load_state = HealthStatus.ERROR
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("MoveNetService failed to load")

    def is_ready(self) -> bool:
        return self._load_state == HealthStatus.OK

    def health_status(self) -> HealthStatus:
        return self._load_state

    def fingerprint(self) -> str | None:
        return self._fingerprint

    def _version(self) -> str:
        return f"{self._model}-v4" if self._model.endswith("int8") else f"{self._model}-float16-v4"

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            name=MODEL_NAME,
            version=self._version(),
            framework="litert",
            modalities_in=["image"],
            # The platform's word for body points; yolo-pose uses the same.
            modalities_out=["keypoints"],
            fingerprint=self._fingerprint,
        )

    def hardware_evaluation(self) -> HardwareEvaluationResponse:
        if self._load_state == HealthStatus.OK:
            verdict = HardwareVerdict.OK
            reasoning = "MoveNet runs on the CPU through LiteRT; the model is loaded."
        elif self._load_state == HealthStatus.LOADING:
            verdict = HardwareVerdict.WARN
            reasoning = self._load_error or "Model still loading."
        else:
            verdict = HardwareVerdict.BLOCKED
            reasoning = f"Model failed to load: {self._load_error}"
        now = datetime.now(timezone.utc)
        return HardwareEvaluationResponse(
            verdict=verdict,
            reasoning=reasoning,
            checked_at=now,
            details={
                "gpu_required": False,
                "gpu_in_use": False,
                "cpu_count": os.cpu_count() or 0,
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "model": f"{MODEL_NAME}-{self._model}",
                "threads": self._threads,
                "max_boxes": MAX_BOXES,
                "adapter_uptime_seconds": int((now - self._started_at).total_seconds()),
            },
        )

    def infer(self, payload: dict[str, Any]) -> InferResponse:
        """Read the body points of each boxed person in one picture.
        ``payload['__file__']`` holds the image bytes."""
        if not self.is_ready() or self._engine is None:
            transient = self._load_state == HealthStatus.LOADING
            raise ServiceError(
                ErrorCategory.MODEL_ERROR,
                code="model_not_loaded",
                message=self._load_error or "MoveNet model not yet loaded",
                transient=transient,
                http_status=503,
                retry_after_ms=2000 if transient else None,
            )

        image_bytes = payload.get("__file__")
        if not image_bytes:
            raise ServiceError(
                ErrorCategory.TRANSPORT_ERROR,
                code="missing_image",
                message=(
                    "movenet expects an image in the request body "
                    "(multipart 'frame' field or JSON 'frame_b64'). "
                    "No image bytes were provided."
                ),
                transient=False,
                http_status=400,
            )

        task = (payload.get("task") or _TASK).strip()
        if task != _TASK:
            raise ServiceError(
                ErrorCategory.NOT_SUPPORTED,
                code="unsupported_task",
                message=f"task {task!r} is not supported; this adapter answers {_TASK!r}",
                transient=False,
                http_status=400,
            )

        boxes, fractions = _boxes(payload)
        started = time.monotonic()
        frame_size: dict[str, int] = {}
        try:
            persons = self._engine.run(image_bytes, boxes, frame_size, fractions=fractions)
        except ImageDecodeError as exc:
            raise ServiceError(
                ErrorCategory.TRANSPORT_ERROR,
                code="invalid_image",
                message=str(exc),
                transient=False,
                http_status=400,
            ) from exc
        except Exception as exc:
            logger.exception("movenet inference failed")
            raise ServiceError(
                ErrorCategory.MODEL_ERROR,
                code="inference_failed",
                message=f"movenet raised during inference: {exc}",
                transient=True,
                http_status=500,
                retry_after_ms=1000,
            ) from exc
        elapsed_ms = int((time.monotonic() - started) * 1000)

        try:
            self.metrics.inc_counter("adapter_pose_persons_total", len(persons))
        except Exception:  # pragma: no cover - metrics must never break infer
            pass

        return InferResponse(
            model_name=MODEL_NAME,
            model_version=self._version(),
            inference_ms=elapsed_ms,
            result={
                "persons": persons,
                "keypoint_names": list(KEYPOINTS),
                "frame": frame_size,
                # False: the caller sent no box and the whole picture was
                # read as one person, which is only right for a close view.
                "boxes_given": bool(boxes),
            },
        )


def _bad(code: str, message: str) -> ServiceError:
    return ServiceError(ErrorCategory.TRANSPORT_ERROR, code=code, message=message,
                        transient=False, http_status=400)


def _boxes(payload: dict[str, Any]) -> tuple[list[list[float]], bool]:
    """The caller's boxes, checked, and whether they are fractions."""
    units = str(payload.get("box_units") or "pixels").strip().lower()
    if units not in _UNITS:
        raise _bad("invalid_box_units", f"box_units must be one of {list(_UNITS)}; got {units!r}")
    raw = payload.get("boxes")
    if raw is None or raw == []:
        return [], units == "fraction"
    if not isinstance(raw, list):
        raise _bad("invalid_boxes", "boxes must be a list of [x1, y1, x2, y2]")
    if len(raw) > MAX_BOXES:
        raise _bad("too_many_boxes",
                   f"at most {MAX_BOXES} boxes are read per picture; got {len(raw)}")
    out: list[list[float]] = []
    for box in raw:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box)):
            raise _bad("invalid_boxes", f"each box must be four numbers [x1, y1, x2, y2]; got {box!r}")
        x1, y1, x2, y2 = (float(v) for v in box)
        if any(v != v or v in (float("inf"), float("-inf")) for v in (x1, y1, x2, y2)):
            raise _bad("invalid_boxes", f"a box holds a value that is not a number: {box!r}")
        if x2 <= x1 or y2 <= y1:
            raise _bad("invalid_boxes", f"a box must have x2 > x1 and y2 > y1; got {box!r}")
        if units == "fraction" and (min(x1, y1) < -0.5 or max(x2, y2) > 1.5):
            raise _bad("invalid_boxes",
                       f"box_units is 'fraction' but {box!r} is not within the picture (0..1)")
        out.append([x1, y1, x2, y2])
    return out, units == "fraction"
