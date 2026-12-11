# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
YuNet + SFace through OpenCV: find the faces in a picture and turn each
into a 128-number template.

Both models come from the OpenCV Zoo under licences that allow commercial
use (YuNet: MIT, SFace: Apache-2.0; see NOTICE.md). That is the reason
this adapter exists beside the InsightFace one, whose model pack is for
non-commercial research unless a licence is bought.

The engine returns faces in the same shape as the InsightFace adapter's
``_run_insightface`` (``bbox`` as ``[x1, y1, x2, y2]`` pixels,
``confidence``, five ``landmarks``, a unit-length ``embedding``), so the
result builders and the face database are shared between the two.

Two detection passes
--------------------
YuNet finds faces of roughly 10 to 300 pixels at the scale it is given.
A classroom frame has small faces and must be read near full size; an
enrolment photo from a phone has one face of 1000 pixels that YuNet
misses at full size. So each picture is read twice: once at up to
``det_size`` on its long side, and, when the picture is larger than the
coarse size, once shrunk to it. The two lists are merged, and where both
passes found the same face the higher score is kept.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Any

from opennvr_adapter_sdk.model_fetch import ensure_model_file

logger = logging.getLogger(__name__)

_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
YUNET_URL = f"{_ZOO}/face_detection_yunet/{YUNET_FILE}"
SFACE_URL = f"{_ZOO}/face_recognition_sface/{SFACE_FILE}"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"

MODEL_VERSION = "opencv-zoo/yunet-2023mar+sface-2021dec"
EMBEDDING_SIZE = 128

# Long side, in pixels, of the fine pass. A 1080p frame is read as it is.
DEFAULT_DET_SIZE = 1920
DET_SIZE_RANGE = (320, 3840)
# Long side of the coarse pass that finds large faces.
COARSE_SIZE = 640
# The detector's own floor. The service applies the caller's threshold
# on top; this only keeps the candidate list short.
DETECTOR_SCORE_FLOOR = 0.5
_NMS_IOU = 0.3
_TOP_K = 5000


class ImageDecodeError(Exception):
    """The bytes are not a picture OpenCV can read."""


def det_size_from_env() -> int:
    """OPENNVR_SFACE_DET_SIZE, validated. A bad value is a load failure
    with the reason on /health, not a silent fall back to the default."""
    raw = os.getenv("OPENNVR_SFACE_DET_SIZE", "").strip()
    if not raw:
        return DEFAULT_DET_SIZE
    low, high = DET_SIZE_RANGE
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not low <= value <= high:
        raise ValueError(
            f"OPENNVR_SFACE_DET_SIZE must be an integer in [{low}, {high}]; got {raw!r}")
    return value


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_models(model_dir: str, yunet_url: str = YUNET_URL, sface_url: str = SFACE_URL,
                  *, verify: bool = True) -> tuple[str, str]:
    """The two model files in ``model_dir``, fetched when missing and
    checked against the published sums. A file with the wrong sum is
    removed, so the next boot fetches it again instead of loading it."""
    paths = []
    for name, url, want in ((YUNET_FILE, yunet_url, YUNET_SHA256),
                            (SFACE_FILE, sface_url, SFACE_SHA256)):
        path = ensure_model_file(os.path.join(model_dir, name), url, label=name, logger=logger)
        if verify:
            got = _sha256(path)
            if got != want:
                os.remove(path)
                raise ValueError(
                    f"{name} has SHA-256 {got}, expected {want}; the file was removed")
        paths.append(path)
    return paths[0], paths[1]


class SFaceEngine:
    """The two OpenCV models and the lock that keeps one picture at a
    time going through them (OpenCV's face classes are not thread-safe,
    and ``/faces/register`` runs beside ``/infer``)."""

    def __init__(self, detector: Any, recogniser: Any, det_size: int = DEFAULT_DET_SIZE) -> None:
        self._detector = detector
        self._recogniser = recogniser
        self.det_size = int(det_size)
        self._lock = threading.Lock()

    @classmethod
    def load(cls, yunet_path: str, sface_path: str, det_size: int = DEFAULT_DET_SIZE) -> "SFaceEngine":
        import cv2

        detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (320, 320), DETECTOR_SCORE_FLOOR, _NMS_IOU, _TOP_K)
        recogniser = cv2.FaceRecognizerSF.create(sface_path, "")
        return cls(detector, recogniser, det_size)

    # ── Detection ──────────────────────────────────────────────────

    def _detect_at(self, image: Any, long_side: int) -> Any:
        """YuNet's rows for ``image`` read at ``long_side`` pixels, in the
        coordinates of ``image`` itself. Each row: x, y, w, h, ten landmark
        numbers, score."""
        import cv2
        import numpy as np

        h, w = image.shape[:2]
        scale = min(1.0, long_side / float(max(h, w)))
        if scale < 1.0:
            seen = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                              interpolation=cv2.INTER_AREA)
        else:
            seen = image
        self._detector.setInputSize((seen.shape[1], seen.shape[0]))
        _, rows = self._detector.detect(seen)
        if rows is None:
            return np.zeros((0, 15), dtype=np.float32)
        rows = np.asarray(rows, dtype=np.float32).copy()
        rows[:, :14] /= scale
        return rows

    def _detect(self, image: Any) -> Any:
        import numpy as np

        rows = self._detect_at(image, self.det_size)
        if max(image.shape[:2]) > COARSE_SIZE and self.det_size > COARSE_SIZE:
            rows = _merge(np.vstack([rows, self._detect_at(image, COARSE_SIZE)]))
        return rows

    # ── One picture ────────────────────────────────────────────────

    def run(self, image_bytes: bytes, frame_size: dict[str, int] | None = None,
            *, detect_only: bool = False) -> list[dict[str, Any]]:
        """Every face in the picture, one dict each. ``frame_size``, when
        given, is filled with the decoded ``w`` and ``h``. With
        ``detect_only`` no template is computed."""
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ImageDecodeError("could not decode image bytes (expected JPEG / PNG / WebP)")
        h, w = image.shape[:2]
        if frame_size is not None:
            frame_size["h"], frame_size["w"] = int(h), int(w)

        out: list[dict[str, Any]] = []
        with self._lock:
            for row in self._detect(image):
                x, y, fw, fh = (float(v) for v in row[:4])
                entry: dict[str, Any] = {
                    "bbox": [int(max(0.0, x)), int(max(0.0, y)),
                             int(min(float(w), x + fw)), int(min(float(h), y + fh))],
                    "confidence": round(float(row[14]), 4),
                    "landmarks": [[int(row[4 + 2 * i]), int(row[5 + 2 * i])] for i in range(5)],
                }
                if not detect_only:
                    aligned = self._recogniser.alignCrop(image, row)
                    vector = np.asarray(self._recogniser.feature(aligned), dtype=np.float32).flatten()
                    norm = float(np.linalg.norm(vector))
                    if norm > 1e-12:
                        entry["embedding"] = [float(v) for v in (vector / norm).tolist()]
                out.append(entry)
        return out


def _merge(rows: Any) -> Any:
    """Drop the lower-scored row of each pair that covers the same face."""
    import cv2
    import numpy as np

    if len(rows) < 2:
        return rows
    keep = cv2.dnn.NMSBoxes(
        [[float(v) for v in r[:4]] for r in rows], [float(r[14]) for r in rows],
        score_threshold=0.0, nms_threshold=_NMS_IOU)
    return rows[sorted(int(i) for i in np.asarray(keep).flatten())]
