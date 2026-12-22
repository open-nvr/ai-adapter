# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
MoveNet through LiteRT: 17 body points for one person per crop.

MoveNet (Google, Apache-2.0; see NOTICE.md) reads ONE person in a square
picture. It has no person detector of its own, so the caller says where
the people are: each box is cut out as a square a quarter larger than the
box, padded with black where it leaves the picture, and read on its own.
With no box the whole picture is read as one person.

OpenNVR's detection pipeline already produces a box for every person it
tracks, so an app passes those boxes and this adapter stays one small
model on the CPU.

The result has the shape of the ``yolo-pose`` adapter's (``bbox``,
``score``, ``keypoints`` as ``[x, y, confidence]`` in pixels of the whole
picture, COCO order), so an app can be pointed at either.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Any, Sequence

from opennvr_adapter_sdk.model_fetch import ensure_model_file

logger = logging.getLogger(__name__)

_KAGGLE = "https://www.kaggle.com/api/v1/models/google/movenet/tfLite"
# name: (file kept on disk, download address, SHA-256, input side in pixels)
# "thunder" is the one our measurements were made with and the one inside
# the published image. "thunder-int8" is Google's 8-bit build of the same
# network: about three times faster on an ARM CPU, and its points have
# only been compared with "thunder" on single frames, not measured.
MODELS: dict[str, tuple[str, str, str, int]] = {
    "thunder": (
        "movenet_singlepose_thunder_float16_4.tflite",
        f"{_KAGGLE}/singlepose-thunder-tflite-float16/1/download/4.tflite",
        "41641538679ec79b07d4101e591dda47d098c09af29607674b2a40b8a3798dd3",
        256,
    ),
    "thunder-int8": (
        "movenet_singlepose_thunder_int8_4.tflite",
        f"{_KAGGLE}/singlepose-thunder-tflite-int8/1/download/4.tflite",
        "b72fed22707cd6fb94b5a248b9bddb9c062b9f445471b4fa263407cf6d222011",
        256,
    ),
    "lightning": (
        "movenet_singlepose_lightning_float16_4.tflite",
        f"{_KAGGLE}/singlepose-lightning-tflite-float16/1/download/4.tflite",
        "0fac2226112d0371903ca86e3853cec24ef603a0b2f96f589b180f0ebdd135ab",
        192,
    ),
}
DEFAULT_MODEL = "thunder"
# Thunder took 190 ms a box on one thread and 80 ms on four (ARM64 Linux
# container on an Apple M1 Pro); beyond four we did not measure.
DEFAULT_THREADS = 4

KEYPOINTS: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

# The square read for a box is this much larger than the box's long side,
# so a raised arm or a foot just outside the detector's box is still seen.
CROP_MARGIN = 1.25
# A point scoring at least this counts towards ``points_seen``.
SEEN = 0.3


class ImageDecodeError(Exception):
    """The bytes are not a picture OpenCV can read."""


def model_from_env() -> str:
    """OPENNVR_MOVENET_MODEL, validated. A bad value is a load failure
    with the reason on /health, not a silent fall back to the default."""
    raw = os.getenv("OPENNVR_MOVENET_MODEL", "").strip().lower()
    if not raw:
        return DEFAULT_MODEL
    if raw not in MODELS:
        raise ValueError(
            f"OPENNVR_MOVENET_MODEL must be one of {sorted(MODELS)}; got {raw!r}")
    return raw


def threads_from_env() -> int:
    raw = os.getenv("OPENNVR_MOVENET_THREADS", "").strip()
    if not raw:
        return DEFAULT_THREADS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if not 1 <= value <= 64:
        raise ValueError(f"OPENNVR_MOVENET_THREADS must be an integer in [1, 64]; got {raw!r}")
    return value


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_dir: str, model: str = DEFAULT_MODEL, url: str | None = None,
                 *, verify: bool = True) -> str:
    """The model file in ``model_dir``, fetched when missing and checked
    against the published sum. A file with the wrong sum is removed, so
    the next boot fetches it again instead of loading it."""
    name, default_url, want, _ = MODELS[model]
    path = ensure_model_file(os.path.join(model_dir, name),
                             default_url if url is None else url, label=name, logger=logger)
    if verify:
        got = _sha256(path)
        if got != want:
            os.remove(path)
            raise ValueError(f"{name} has SHA-256 {got}, expected {want}; the file was removed")
    return path


def square_for(box: Sequence[float], margin: float = CROP_MARGIN) -> tuple[int, int, int]:
    """The square read for ``box`` (x1, y1, x2, y2 in pixels): its left,
    top and side. It may leave the picture; the part outside is black."""
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(8, int(round(max(x2 - x1, y2 - y1) * margin)))
    left = int(round((x1 + x2) / 2 - side / 2))
    top = int(round((y1 + y2) / 2 - side / 2))
    return left, top, side


def to_picture(raw: Any, left: int, top: int, side: int, width: int, height: int) -> list[list[float]]:
    """MoveNet's 17 rows (y, x, score as fractions of the square) as
    ``[x, y, score]`` in pixels of the whole picture, kept inside it."""
    out = []
    for y, x, score in raw:
        px = min(max(left + float(x) * side, 0.0), float(width))
        py = min(max(top + float(y) * side, 0.0), float(height))
        out.append([round(px, 1), round(py, 1), round(min(max(float(score), 0.0), 1.0), 4)])
    return out


class MoveNetEngine:
    """The interpreter and the lock that keeps one crop at a time going
    through it (a LiteRT interpreter is not thread-safe)."""

    def __init__(self, interpreter: Any, model: str = DEFAULT_MODEL) -> None:
        self._interpreter = interpreter
        self.model = model
        self._input = interpreter.get_input_details()[0]
        self._output = interpreter.get_output_details()[0]["index"]
        self.size = int(self._input["shape"][1])
        self._lock = threading.Lock()

    @classmethod
    def load(cls, path: str, model: str = DEFAULT_MODEL, threads: int = DEFAULT_THREADS) -> "MoveNetEngine":
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(model_path=path, num_threads=threads)
        interpreter.allocate_tensors()
        return cls(interpreter, model)

    def _read(self, image: Any, box: Sequence[float]) -> list[list[float]]:
        import cv2
        import numpy as np

        height, width = image.shape[:2]
        left, top, side = square_for(box)
        crop = np.zeros((side, side, 3), dtype=np.uint8)
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(width, left + side), min(height, top + side)
        if x1 > x0 and y1 > y0:
            crop[y0 - top:y1 - top, x0 - left:x1 - left] = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(
            cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB)
        self._interpreter.set_tensor(self._input["index"], rgb[None].astype(self._input["dtype"]))
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._output)[0, 0]
        return to_picture(raw, left, top, side, width, height)

    def run(self, image_bytes: bytes, boxes: Sequence[Sequence[float]] | None = None,
            frame_size: dict[str, int] | None = None, *, fractions: bool = False,
            ) -> list[dict[str, Any]]:
        """One entry per box, in the order given. ``boxes`` are pixels, or
        0..1 of the picture with ``fractions``. With no box the whole
        picture is one person. ``frame_size``, when given, is filled with
        the decoded ``w`` and ``h``."""
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ImageDecodeError("could not decode image bytes (expected JPEG / PNG / WebP)")
        height, width = image.shape[:2]
        if frame_size is not None:
            frame_size["h"], frame_size["w"] = int(height), int(width)
        if not boxes:
            boxes, fractions = [[0.0, 0.0, float(width), float(height)]], False

        out: list[dict[str, Any]] = []
        with self._lock:
            for box in boxes:
                x1, y1, x2, y2 = (float(v) for v in box)
                if fractions:
                    x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
                x1, x2 = min(max(x1, 0.0), float(width)), min(max(x2, 0.0), float(width))
                y1, y2 = min(max(y1, 0.0), float(height)), min(max(y2, 0.0), float(height))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    # Nothing of the box is in the picture. The entry stays,
                    # so the answers line up with the boxes that were sent.
                    points = [[0.0, 0.0, 0.0] for _ in KEYPOINTS]
                else:
                    points = self._read(image, (x1, y1, x2, y2))
                scores = [p[2] for p in points]
                out.append({
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "score": round(sum(scores) / len(scores), 4),
                    "points_seen": sum(1 for s in scores if s >= SEEN),
                    "keypoints": points,
                })
        return out
