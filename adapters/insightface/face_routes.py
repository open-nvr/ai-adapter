# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
The ``/faces/*`` routes of a face adapter: register, list, get, edit,
delete. They are not in the adapter contract; the Smart Doorbell and
Attendly enrol people through them.

The routes know nothing of the model. They ask the adapter's own service
for a ``face_embedding`` and keep what it returns in a ``FaceDB``, so the
InsightFace adapter and the SFace adapter mount the same ones, each over
its own service and its own database file.

Auth: the SDK's ``AuthAndCorrelationMiddleware`` gates every request
except ``/health`` and the grace-window ``/capabilities`` and
``/hardware/evaluation``. That covers ``/faces/*``, so the handlers do
not check the token again.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from adapters.insightface.face_db import FaceDB
from opennvr_adapter_sdk import AdapterApp, ServiceError


def mount_face_routes(
    app: FastAPI,
    *,
    adapter_app: AdapterApp,
    face_db: FaceDB,
    max_image_bytes: int,
    model_label: str,
) -> None:
    """Add the ``/faces/*`` routes to ``app``. ``face_db`` must be the
    instance the adapter's service matches against, so a registration is
    seen by the next ``/infer``."""

    @app.post("/faces/register")
    async def register_face(
        frame: UploadFile = File(..., description="JPEG/PNG face image"),
        person_id: str = Form(..., description="Stable id used in recognition responses"),
        name: str = Form("", description="Display name (required unless appending to an existing person)"),
        category: str = Form("", description="e.g. 'family' / 'friend' / 'watchlist'; unknown when blank on a new person"),
        metadata: str = Form("{}", description="Optional JSON object string"),
        append: bool = Form(False, description="Add this photo to an existing person "
                                               "instead of replacing them"),
    ) -> dict[str, Any]:
        """Register a person from a photo, or add a photo to them.

        Multipart-only (the natural shape for a file upload). Without
        ``append`` this replaces the person's samples — the historical
        behaviour, right for "start over after a haircut". With ``append``
        the sample is added to the person's set and matching uses the best
        of them, which is how a doorbell learns the porch camera's own
        angles and lighting one capture at a time."""
        person_id_clean = person_id.strip()
        name_clean = name.strip()
        if not person_id_clean:
            raise HTTPException(status_code=400, detail="person_id is required")
        if not name_clean and not (append and face_db.get(person_id_clean)):
            raise HTTPException(status_code=400, detail="name is required")

        try:
            metadata_obj = json.loads(metadata) if metadata else {}
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=400,
                detail="metadata must be a valid JSON object string",
            )
        if not isinstance(metadata_obj, dict):
            raise HTTPException(
                status_code=400,
                detail="metadata must be a JSON object (not array / primitive)",
            )

        image_bytes = await frame.read()
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="frame upload was empty",
            )
        if len(image_bytes) > max_image_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"frame exceeds {max_image_bytes}-byte limit",
            )

        # Reuse the service's embedding path so we don't duplicate the
        # image-decode + face-detect code. Run on a worker thread so a
        # slow CPU-bound ONNX pass doesn't block the event loop while
        # other adapter routes (/capabilities polls, etc.) are waiting.
        service = adapter_app.service
        if not service.is_ready():
            raise HTTPException(
                status_code=503,
                detail=f"{model_label} model not yet loaded",
            )
        try:
            embedding_response = await asyncio.to_thread(
                service.infer, {"__file__": image_bytes, "task": "face_embedding"}
            )
        except ServiceError as exc:
            # Translate the typed envelope into an HTTP error the CLI
            # subcommand can print as a one-liner — the SDK's automatic
            # ServiceError translation only runs for /infer routes.
            raise HTTPException(status_code=exc.http_status, detail=exc.message)
        embedding = embedding_response.result.get("embedding")
        if embedding is None:
            raise HTTPException(
                status_code=422,
                detail="no face detected in the supplied image",
            )
        # Refuse multi-face enrollment outright — enrolling the highest-
        # confidence face from a group photo is almost always a mistake
        # (you'd end up registering Alice but with a frame the operator
        # thinks contains Bob). The operator should crop or reshoot.
        face_count = embedding_response.result.get("face_count")
        if isinstance(face_count, int) and face_count > 1:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"image contains {face_count} faces; enrolment requires "
                    "exactly one face — crop the image to a single subject "
                    "or reshoot, then retry"
                ),
            )

        record = face_db.register(
            person_id=person_id_clean,
            name=name_clean,
            embedding=embedding,
            category=(category or ("" if append else "unknown")).strip(),
            metadata=metadata_obj,
            append=append,
        )
        return {
            "ok": True,
            "face": record.to_public_dict(),
            "face_bbox": embedding_response.result.get("face_bbox"),
        }


    @app.delete("/faces/{person_id}/samples/{index}")
    async def delete_face_sample(person_id: str, index: int) -> dict[str, Any]:
        """Drop one sample from a person — a capture that turned out to be
        someone else, or a blurry one. The last sample cannot be removed."""
        try:
            record = face_db.remove_sample(person_id, index)
        except IndexError:
            raise HTTPException(status_code=404, detail=f"no sample {index} on {person_id!r}") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        if record is None:
            raise HTTPException(status_code=404, detail=f"no registered face with person_id={person_id!r}")
        return {"ok": True, "face": record.to_public_dict()}


    @app.get("/faces")
    async def list_faces(category: str | None = None) -> dict[str, Any]:
        """List registered faces. Optional ``?category=family`` filter."""
        faces = [r.to_public_dict() for r in face_db.list_records(category=category)]
        return {"faces": faces, "count": len(faces)}


    @app.get("/faces/{person_id}")
    async def get_face(person_id: str) -> dict[str, Any]:
        record = face_db.get(person_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"no registered face with person_id={person_id!r}",
            )
        return {"face": record.to_public_dict()}


    @app.patch("/faces/{person_id}")
    async def update_face(person_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        """Edit name / category / metadata without a new photo (the Smart
        Doorbell's People page: rename, move to watchlist, set an expiry,
        add notes). JSON body; absent fields are untouched, metadata is
        merged, a metadata key sent as null is removed. The embedding never
        changes here — re-register for that."""
        if not isinstance(changes, dict):
            raise HTTPException(status_code=422, detail="body must be a JSON object")
        unknown = set(changes) - {"name", "category", "metadata"}
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"unknown field(s): {', '.join(sorted(unknown))}",
            )
        metadata = changes.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise HTTPException(status_code=422, detail="metadata must be a JSON object")
        try:
            record = face_db.update(
                person_id,
                name=changes.get("name"),
                category=changes.get("category"),
                metadata=metadata,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"no registered face with person_id={person_id!r}",
            )
        return {"ok": True, "face": record.to_public_dict()}


    @app.delete("/faces/{person_id}")
    async def delete_face(person_id: str) -> dict[str, Any]:
        removed = face_db.delete(person_id)
        if not removed:
            raise HTTPException(
                status_code=404,
                detail=f"no registered face with person_id={person_id!r}",
            )
        return {"ok": True, "person_id": person_id}
