"""HTTP handlers for the interactive image labeller (queue, image serving, upload, save, retrain)."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import karu
from karu import web
from karu.storage import FileNotFoundOnDiskError, PathTraversalError, normalize_storage_path
from karu_contrib.ml import ModelRegistry

from app.ml.classifier import ClassifierStore
from app.ml.detector import localize_target
from app.ml.labeller import LabellerStore
from app.workflows.train_classifier import TrainClassifierWorkflow

_VIEW_PATH = Path(__file__).resolve().parent.parent / "views" / "labeller.html"
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


async def page(request: web.Request) -> web.Response:
    """Serve the interactive HTML image labeller UI."""
    del request
    return web.html(_VIEW_PATH.read_text(encoding="utf-8"))


async def queue(request: web.Request) -> web.Response:
    """Return the active-learning labelling queue (sorted by uncertainty when a model head is active)."""
    del request
    app = karu.require_app("labeller.queue")
    store = karu.services_of(LabellerStore)
    head = karu.services_of(ClassifierStore).active
    registry = karu.services_of(ModelRegistry) if head is not None else None
    items = await store.list_items(app.storage.disk("datasets"), head=head, registry=registry)
    counts = {
        "total": len(items),
        "labeled": sum(1 for i in items if i["human_label"] is not None),
        "unlabeled": sum(1 for i in items if i["human_label"] is None),
        "wheat": sum(1 for i in items if i["human_label"] == "wheat"),
        "not_wheat": sum(1 for i in items if i["human_label"] == "not_wheat"),
        "skip": sum(1 for i in items if i["human_label"] == "skip"),
    }
    return web.json_response(
        {
            "sorted_by": "uncertainty" if head is not None else "path",
            "counts": counts,
            "items": items,
        }
    )


async def show_image(request: web.Request) -> web.Response:
    """Serve a dataset image safely by normalized storage path."""
    raw_path = request.query_params.get("path", "")
    try:
        clean = normalize_storage_path(raw_path)
        data = await karu.require_app("labeller.image").storage.disk("datasets").get(clean)
    except PathTraversalError:
        return web.json_response({"error": "Invalid image path."}, status=400)
    except FileNotFoundOnDiskError:
        return web.json_response({"error": "Image not found."}, status=404)

    media_type = "image/png" if clean.lower().endswith(".png") else "image/jpeg"
    return web.Response(
        body=data,
        status=200,
        headers={
            "Content-Type": media_type,
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox; default-src 'none'",
        },
    )


async def upload(request: web.Request) -> web.Response:
    """Upload a new image into datasets/uploads/ and optionally pre-label it with DINOv2."""
    raw = await request.body()
    if not raw:
        return web.json_response({"error": "Empty upload body."}, status=422)
    if len(raw) > _MAX_UPLOAD_BYTES:
        return web.json_response({"error": "Upload exceeds 10 MiB limit."}, status=413)

    ext = "png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "jpg"
    rel_path = f"wheat_dataset/uploads/{secrets.token_hex(8)}.{ext}"
    app = karu.require_app("labeller.upload")
    await app.storage.disk("datasets").put(rel_path, raw)

    suggestion: dict[str, Any] | None = None
    head = karu.services_of(ClassifierStore).active
    if head is not None:
        registry = karu.services_of(ModelRegistry)
        features = await registry.predict("dinov2-spatial", raw, timeout=15.0)
        cls_out = head.predict(features["cls"])
        spatial = localize_target(features["patches"], head, target_label="wheat")
        suggestion = {**cls_out, "boxes": spatial["boxes"], "wheat_coverage_pct": spatial["wheat_coverage_pct"]}

    return web.json_response({"path": rel_path, "suggestion": suggestion}, status=201)


async def store_label(request: web.Request) -> web.Response:
    """Save a human label and optional bounding boxes for an image."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Expected JSON body."}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "Expected JSON object."}, status=422)

    path = body.get("path")
    label = body.get("label")
    if not isinstance(path, str) or not isinstance(label, str):
        return web.json_response({"error": "Both 'path' and 'label' strings are required."}, status=422)

    app = karu.require_app("labeller.store")
    store = karu.services_of(LabellerStore)
    try:
        record = await store.save_label(
            app.storage.disk("datasets"),
            path,
            label,
            boxes=body.get("boxes"),
        )
    except PathTraversalError:
        return web.json_response({"error": "Invalid image path."}, status=400)
    except FileNotFoundOnDiskError:
        return web.json_response({"error": "Image not found."}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=422)

    return web.json_response(record.to_dict(), status=200)


async def retrain(request: web.Request) -> web.Response:
    """Start TrainClassifierWorkflow using the current human-labeled dataset."""
    del request
    app = karu.require_app("labeller.retrain")
    store = karu.services_of(LabellerStore)
    try:
        splits = await store.build_training_payload(app.storage.disk("datasets"))
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=422)

    run_id = await app.workflows.start(
        TrainClassifierWorkflow,
        {
            "train": splits["train"],
            "val": splits["val"],
            "require_approval": False,
            "min_accuracy": 0.5,
        },
    )
    return web.json_response(
        {
            "run_id": run_id,
            "train_count": len(splits["train"]),
            "val_count": len(splits["val"]),
        },
        status=202,
    )
