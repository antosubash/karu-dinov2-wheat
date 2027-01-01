"""HTTP API handler for DINOv2 spatial wheat detection (classification + 16x16 heatmap + boxes)."""

from __future__ import annotations

import time

import karu
from karu import web
from karu_contrib.ml import ModelRegistry

from app.ml.classifier import ClassifierStore
from app.ml.detector import localize_target

_MAX_IMAGE_BYTES = 5 * 1024 * 1024


async def store(request: web.Request) -> web.Response:
    """Detect and localize wheat regions in an uploaded image via DINOv2-small patch tokens."""
    raw = await request.body()
    if not raw:
        return web.json_response({"error": "Empty image body."}, status=422)
    if len(raw) > _MAX_IMAGE_BYTES:
        return web.json_response({"error": "Image exceeds 5 MiB limit."}, status=413)

    head = karu.services_of(ClassifierStore).active
    if head is None:
        return web.json_response(
            {"error": "Classifier head is not trained/promoted yet."}, status=503
        )

    registry = karu.services_of(ModelRegistry)
    t0 = time.perf_counter()
    features = await registry.predict("dinov2-spatial", raw, timeout=15.0)
    classification = head.predict(features["cls"])
    spatial = localize_target(features["patches"], head, target_label="wheat")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return web.json_response(
        {
            **classification,
            **spatial,
            "embedding_dim": len(features["cls"]),
            "latency_ms": latency_ms,
        }
    )
