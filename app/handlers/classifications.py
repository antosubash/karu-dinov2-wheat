"""HTTP API handler for DINOv2 image classification."""

from __future__ import annotations

import time

import karu
from karu import web
from karu_contrib.ml import ModelRegistry

from app.ml.classifier import ClassifierStore

_MAX_IMAGE_BYTES = 5 * 1024 * 1024


async def store(request: web.Request) -> web.Response:
    """Classify an uploaded image via MicroBatched DINOv2 + active PrototypeClassifier head."""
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
    embedding = await registry.predict("dinov2", raw, timeout=15.0)
    prediction = head.predict(embedding)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return web.json_response(
        {
            **prediction,
            "embedding_dim": len(embedding),
            "latency_ms": latency_ms,
        }
    )
