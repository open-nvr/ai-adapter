# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
SFaceService: face detection and recognition from models that may be
used commercially without a licence fee (YuNet and SFace, OpenCV Zoo).

It answers the same four tasks as the InsightFace adapter, with the same
result shapes, so an app can be pointed at either:

* ``face_detection`` (default): every face's box, score and landmarks.
* ``face_recognition``: the best face, looked up in the face database.
* ``face_embedding``: the best face's 128-number template.
* ``face_identify``: every face in the frame, each looked up.

The result builders and the face database are the InsightFace adapter's
own (they know nothing of the model). What differs is the engine, the
template size (128, not 512) and the default threshold. A database
enrolled with one adapter cannot be read by the other: templates from
two models are not comparable, and this service refuses to load a
database whose templates are not 128 numbers long.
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

from adapters.insightface.face_db import FaceDB
from adapters.insightface.service import (
    DEFAULT_MAX_FACES,
    MAX_IMAGE_BYTES,
    _MAX_FACES_LIMIT,
    _build_detection_result,
    _build_embedding_result,
    _build_identify_result,
    _build_recognition_result,
    _truthy,
)
from adapters.sface import engine as sface_engine
from adapters.sface.engine import EMBEDDING_SIZE, MODEL_VERSION, ImageDecodeError, SFaceEngine

logger = logging.getLogger(__name__)

__all__ = ["MAX_IMAGE_BYTES", "MODEL_NAME", "SFaceService"]

MODEL_NAME: str = "yunet-sface"
DEFAULT_MODEL_DIR: str = os.path.join("model_weights", "sface")
DEFAULT_MIN_FACE_CONFIDENCE: float = 0.6
# Stricter than OpenCV's published 0.363, which is tuned for comparing
# two photos. Against a gallery of 100 people, 0.363 gave a name to about
# one stranger in six in our LFW test; 0.43 brought that to about one in
# 100 and cost under 1 % of correct matches on faces 32 px wide or more.
# Not comparable with the InsightFace adapter's 0.5: the two models score
# on different scales.
DEFAULT_RECOGNITION_THRESHOLD: float = 0.43

_SUPPORTED_TASKS: tuple[str, ...] = (
    "face_detection",
    "face_recognition",
    "face_embedding",
    "face_identify",
)


class SFaceService(AdapterService):
    """SDK face-recognition service backed by YuNet and SFace."""

    def __init__(
        self,
        face_db: FaceDB | None = None,
        min_face_confidence: float = DEFAULT_MIN_FACE_CONFIDENCE,
        recognition_threshold: float = DEFAULT_RECOGNITION_THRESHOLD,
    ) -> None:
        self._min_face_confidence: float = float(min_face_confidence)
        self._recognition_threshold: float = float(recognition_threshold)
        self._engine: SFaceEngine | None = None
        self._load_state: HealthStatus = HealthStatus.LOADING
        self._load_error: str | None = None
        self._fingerprint: str | None = None
        self._det_size: int = sface_engine.DEFAULT_DET_SIZE
        self._model_dir: str = (
            os.getenv("OPENNVR_SFACE_MODEL_DIR", "").strip() or DEFAULT_MODEL_DIR)
        self._yunet_url: str = _url_from_env("OPENNVR_SFACE_YUNET_URL", sface_engine.YUNET_URL)
        self._sface_url: str = _url_from_env("OPENNVR_SFACE_SFACE_URL", sface_engine.SFACE_URL)
        self._lock = threading.Lock()
        self._started_at: datetime = datetime.now(timezone.utc)
        self._face_db: FaceDB = face_db if face_db is not None else FaceDB()

    # ── AdapterService impl ────────────────────────────────────────

    def load(self) -> None:
        with self._lock:
            if self._load_state == HealthStatus.OK:
                return
            self.metrics.register_counter(
                "adapter_faces_total",
                "Faces processed, by pipeline stage.",
                label_key="stage",
                allowed_values=("detected", "recognized", "unrecognized"))
            try:
                _check_templates(self._face_db)
                self._det_size = sface_engine.det_size_from_env()
                yunet, sface = sface_engine.ensure_models(
                    self._model_dir, self._yunet_url, self._sface_url)
                self._engine = SFaceEngine.load(yunet, sface, self._det_size)
                self._fingerprint = f"sha256:{sface_engine.SFACE_SHA256}"
                self._load_state = HealthStatus.OK
                self._load_error = None
                logger.info("SFaceService ready: model_dir=%s det_size=%d",
                            self._model_dir, self._det_size)
            except Exception as exc:
                self._load_state = HealthStatus.ERROR
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("SFaceService failed to load")

    def is_ready(self) -> bool:
        return self._load_state == HealthStatus.OK

    def health_status(self) -> HealthStatus:
        return self._load_state

    def fingerprint(self) -> str | None:
        return self._fingerprint

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            name=MODEL_NAME,
            version=MODEL_VERSION,
            framework="opencv-dnn",
            modalities_in=["image"],
            modalities_out=["bbox_classes", "text"],
            fingerprint=self._fingerprint,
        )

    def hardware_evaluation(self) -> HardwareEvaluationResponse:
        if self._load_state == HealthStatus.OK:
            verdict = HardwareVerdict.OK
            reasoning = "YuNet and SFace run on the CPU through OpenCV; both models loaded."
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
                "model": MODEL_NAME,
                "embedding_size": EMBEDDING_SIZE,
                "det_size": self._det_size,
                "min_face_confidence": self._min_face_confidence,
                "recognition_threshold": self._recognition_threshold,
                "registered_faces": len(self._face_db),
                "adapter_uptime_seconds": int((now - self._started_at).total_seconds()),
            },
        )

    def infer(self, payload: dict[str, Any]) -> InferResponse:
        """Run a face task on one picture. ``payload['__file__']`` holds
        the image bytes; ``task`` chooses the task (default
        ``face_detection``)."""
        if not self.is_ready() or self._engine is None:
            transient = self._load_state == HealthStatus.LOADING
            raise ServiceError(
                ErrorCategory.MODEL_ERROR,
                code="model_not_loaded",
                message=self._load_error or "SFace model not yet loaded",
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
                    "sface expects an image in the request body "
                    "(multipart 'frame' field or JSON 'frame_b64'). "
                    "No image bytes were provided."
                ),
                transient=False,
                http_status=400,
            )

        task = (payload.get("task") or "face_detection").strip()
        if task not in _SUPPORTED_TASKS:
            raise ServiceError(
                ErrorCategory.NOT_SUPPORTED,
                code="unsupported_task",
                message=(
                    f"task {task!r} is not supported; "
                    f"choose one of {list(_SUPPORTED_TASKS)}"
                ),
                transient=False,
                http_status=400,
            )

        # face_detection needs no template, and face_identify with
        # match=false asks only where the faces are.
        match = task != "face_identify" or _truthy(payload.get("match", True))
        detect_only = task == "face_detection" or not match
        started = time.monotonic()
        frame_size: dict[str, int] = {}
        try:
            faces = self._engine.run(image_bytes, frame_size, detect_only=detect_only)
        except ImageDecodeError as exc:
            raise ServiceError(
                ErrorCategory.TRANSPORT_ERROR,
                code="invalid_image",
                message=str(exc),
                transient=False,
                http_status=400,
            ) from exc
        except Exception as exc:
            logger.exception("sface inference failed")
            raise ServiceError(
                ErrorCategory.MODEL_ERROR,
                code="inference_failed",
                message=f"sface raised during inference: {exc}",
                transient=True,
                http_status=500,
                retry_after_ms=1000,
            ) from exc

        faces = [f for f in faces if f["confidence"] >= self._min_face_confidence]
        elapsed_ms = int((time.monotonic() - started) * 1000)

        if task == "face_detection":
            result = _build_detection_result(faces)
        elif task == "face_embedding":
            result = _build_embedding_result(faces)
        elif task == "face_identify":
            threshold = self._resolve_threshold(payload)
            result = _build_identify_result(
                faces, self._face_db if match else None, threshold,
                frame=frame_size,
                min_face_px=self._resolve_int(payload, "min_face_px", 0, 0, 4096),
                max_faces=self._resolve_int(
                    payload, "max_faces", DEFAULT_MAX_FACES, 1, _MAX_FACES_LIMIT),
                category=(str(payload.get("category") or "").strip() or None),
            )
        else:  # face_recognition
            result = _build_recognition_result(
                faces, self._face_db, self._resolve_threshold(payload))

        # The InsightFace adapter reports its pack under this key; an app
        # that shows which model answered reads the same field here.
        result["model_pack"] = MODEL_NAME
        try:
            self.metrics.inc_counter(
                "adapter_faces_total", len(faces), label_value="detected")
            if task == "face_recognition" and faces:
                self.metrics.inc_counter(
                    "adapter_faces_total", 1,
                    label_value="recognized" if result.get("recognized") else "unrecognized")
            elif task == "face_identify" and result["faces"]:
                hits = sum(1 for f in result["faces"] if f["recognized"])
                if hits:
                    self.metrics.inc_counter(
                        "adapter_faces_total", hits, label_value="recognized")
                if len(result["faces"]) - hits:
                    self.metrics.inc_counter(
                        "adapter_faces_total", len(result["faces"]) - hits,
                        label_value="unrecognized")
        except Exception:  # pragma: no cover - metrics must never break infer
            pass

        return InferResponse(
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            inference_ms=elapsed_ms,
            result=result,
        )

    # ── Helpers ────────────────────────────────────────────────────

    def _resolve_threshold(self, payload: dict[str, Any]) -> float:
        raw = payload.get("threshold")
        if raw is None:
            return self._recognition_threshold
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ServiceError(
                ErrorCategory.TRANSPORT_ERROR,
                code="invalid_threshold",
                message=f"threshold must be a float; got {raw!r}",
                transient=False,
                http_status=400,
            ) from None
        if not (0.0 < value <= 1.0):
            raise ServiceError(
                ErrorCategory.TRANSPORT_ERROR,
                code="threshold_out_of_range",
                message=f"threshold must be in (0.0, 1.0]; got {value}",
                transient=False,
                http_status=400,
            )
        return value

    def _resolve_int(
        self, payload: dict[str, Any], key: str, default: int, low: int, high: int
    ) -> int:
        raw = payload.get(key)
        if raw is None:
            return default
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = None
        if value is None or isinstance(raw, bool) or not (low <= value <= high):
            raise ServiceError(
                ErrorCategory.TRANSPORT_ERROR,
                code=f"invalid_{key}",
                message=f"{key} must be an integer in [{low}, {high}]; got {raw!r}",
                transient=False,
                http_status=400,
            )
        return value

    @property
    def face_db(self) -> FaceDB:
        return self._face_db


def _url_from_env(name: str, default: str) -> str:
    """The download address: the default, a mirror, or "" to turn
    fetching off (the files are then expected in the model folder)."""
    value = os.environ.get(name)
    return default if value is None else value.strip()


def _check_templates(face_db: FaceDB) -> None:
    """Refuse a database enrolled with another model. Its templates are a
    different length, and matching a 128-number template against them
    would fail on the first frame instead of here, with the reason."""
    for record in face_db.list_records():
        for sample in record.embeddings:
            if len(sample) != EMBEDDING_SIZE:
                raise ValueError(
                    f"the face database holds a template of {len(sample)} numbers for "
                    f"{record.person_id!r}; this adapter uses {EMBEDDING_SIZE}. It was "
                    "enrolled with another model (InsightFace uses 512). Point "
                    "OPENNVR_SFACE_FACE_DB at a new file and enrol again.")
