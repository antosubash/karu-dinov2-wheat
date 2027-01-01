"""End-to-end tests for the DINOv2-small image classifier & durable ML workflow on Karu."""

from __future__ import annotations

import asyncio
import io
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import pytest
from karu.queue import Worker
from karu.testing import TestClient
from karu_contrib.ml.testing import fake_ml
from PIL import Image, ImageDraw

from app.bootstrap import APP_ROOT, create_app
from app.workflows.train_classifier import TrainClassifierWorkflow

CLASSES = ("checkerboard", "concentric_rings", "diagonal_stripes", "starburst_dots")


def _render_class_image(label: str, seed: int) -> bytes:
    """Render a distinct 256x256 synthetic image for ``label`` with randomized style/colors."""
    rng = random.Random(seed)
    bg = (rng.randint(215, 255), rng.randint(215, 255), rng.randint(215, 255))
    fg = (rng.randint(10, 90), rng.randint(10, 90), rng.randint(10, 90))
    accent = (rng.randint(120, 210), rng.randint(20, 110), rng.randint(20, 110))
    img = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(img)

    if label == "checkerboard":
        cell = rng.choice((24, 32, 40))
        ox, oy = rng.randint(0, 8), rng.randint(0, 8)
        for y in range(0, 256, cell):
            for x in range(0, 256, cell):
                if ((x // cell) + (y // cell)) % 2 == 0:
                    draw.rectangle([x + ox, y + oy, x + ox + cell - 2, y + oy + cell - 2], fill=fg)
    elif label == "concentric_rings":
        cx, cy = 128 + rng.randint(-12, 12), 128 + rng.randint(-12, 12)
        step = rng.choice((18, 22, 26))
        for r in range(110, 12, -step):
            color = fg if (r // step) % 2 == 0 else accent
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=6)
    elif label == "diagonal_stripes":
        spacing = rng.choice((22, 28, 34))
        width = rng.choice((8, 11))
        for offset in range(-256, 512, spacing):
            draw.line([(offset, 0), (offset + 256, 256)], fill=fg, width=width)
    elif label == "starburst_dots":
        cx, cy = 128 + rng.randint(-10, 10), 128 + rng.randint(-10, 10)
        for i in range(16):
            angle = (2.0 * math.pi * i) / 16.0
            for dist in (40, 75, 105):
                px = int(cx + math.cos(angle) * dist)
                py = int(cy + math.sin(angle) * dist)
                rad = rng.randint(5, 8)
                draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=accent if dist == 75 else fg)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _drain_worker(app: Any) -> int:
    worker = Worker(app.queue, queues=("default",), stop_when_empty=True, log_jobs=False)
    return await worker.run()


async def test_fast_ml_workflow_with_fake_ml(tmp_path: Path) -> None:
    """Fast unit/feature test of TrainClassifierWorkflow + /api/classify using fake_ml()."""
    app = create_app(load_mode="lazy", storage_root=tmp_path)
    async with TestClient(app) as client:
        # Deterministic synthetic embeddings keyed by image byte length
        class_vecs = {
            "cat": [1.0, 0.0, 0.0, 0.0],
            "dog": [0.0, 1.0, 0.0, 0.0],
        }

        def _fake_dinov2(raw: bytes) -> list[float]:
            return class_vecs["cat"] if raw.startswith(b"CAT") else class_vecs["dog"]

        with fake_ml(client, {"dinov2": _fake_dinov2}) as ml:
            # Before training, /api/classify returns 503
            res_unready = await client.post("/api/classify", content=b"CAT-query")
            res_unready.assert_status(503)

            async with client.scope():
                ds = app.storage.disk("datasets")
                await ds.put("train/c1.bin", b"CAT-1")
                await ds.put("train/c2.bin", b"CAT-2")
                await ds.put("train/d1.bin", b"DOG-1")
                await ds.put("train/d2.bin", b"DOG-2")
                await ds.put("val/c3.bin", b"CAT-3")
                await ds.put("val/d3.bin", b"DOG-3")

                run_id = await app.workflows.start(
                    TrainClassifierWorkflow,
                    {
                        "train": [
                            {"path": "train/c1.bin", "label": "cat"},
                            {"path": "train/c2.bin", "label": "cat"},
                            {"path": "train/d1.bin", "label": "dog"},
                            {"path": "train/d2.bin", "label": "dog"},
                        ],
                        "val": [
                            {"path": "val/c3.bin", "label": "cat"},
                            {"path": "val/d3.bin", "label": "dog"},
                        ],
                        "require_approval": False,
                    },
                )
            await _drain_worker(app)

            async with client.scope():
                status = await app.workflows.status(run_id)
            assert status is not None and status.status == "completed"
            assert status.result["status"] == "promoted"
            assert status.result["val_accuracy"] == 1.0

            res_cat = await client.post("/api/classify", content=b"CAT-unseen")
            res_cat.assert_status(200)
            assert res_cat.json()["label"] == "cat"
            assert res_cat.json()["confidence"] > 0.99

            res_dog = await client.post("/api/classify", content=b"DOG-unseen")
            res_dog.assert_status(200)
            assert res_dog.json()["label"] == "dog"
            ml.assert_predicted("dinov2")


async def test_real_dinov2_onnx_workflow_approval_and_classification(tmp_path: Path) -> None:
    """Full end-to-end test using REAL DINOv2-small ONNX, stage_artifact(), workflow approval, and /api/classify."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    # Copy the verified 24MB ONNX artifact into this test's isolated storage root
    src_onnx = APP_ROOT / "storage" / "models" / "dinov2-small-q8.onnx"
    if not src_onnx.is_file():
        pytest.skip("DINOv2 ONNX weights not downloaded; see README Quickstart step 2")
    shutil.copy2(src_onnx, models_dir / "dinov2-small-q8.onnx")

    app = create_app(
        load_mode="eager",
        batch_size=8,
        batch_wait_ms=8.0,
        max_workers=2,
        storage_root=tmp_path,
    )

    async with TestClient(app) as client:
        # 1. Verify /up and /ready report DINOv2-small ONNX loaded & ready!
        (await client.get("/up")).assert_status(200)
        ready = await client.get("/ready")
        ready.assert_status(200)
        assert ready.json()["checks"]["ml"] == "ok"

        # 2. Populate train (4/class = 16 images) and val (2/class = 8 images) in karu.storage
        train_items: list[dict[str, str]] = []
        val_items: list[dict[str, str]] = []
        async with client.scope():
            ds = app.storage.disk("datasets")
            for c_idx, label in enumerate(CLASSES):
                for i in range(4):
                    path = f"train/{label}_{i}.png"
                    await ds.put(path, _render_class_image(label, seed=100 * c_idx + i))
                    train_items.append({"path": path, "label": label})
                for i in range(2):
                    path = f"val/{label}_{i}.png"
                    await ds.put(path, _render_class_image(label, seed=1000 + 100 * c_idx + i))
                    val_items.append({"path": path, "label": label})

            # 3. Start durable ML training workflow with human-in-the-loop promotion gate
            t0 = time.perf_counter()
            run_id = await app.workflows.start(
                TrainClassifierWorkflow,
                {
                    "train": train_items,
                    "val": val_items,
                    "require_approval": True,
                    "min_accuracy": 0.75,
                },
            )
        await _drain_worker(app)
        train_elapsed = time.perf_counter() - t0

        async with client.scope():
            waiting = await app.workflows.status(run_id)
        assert waiting is not None and waiting.status == "waiting"

        # 4. Approve promotion and resume workflow (embedding extraction is replayed from journal, NOT re-run!)
        t_resume = time.perf_counter()
        async with client.scope():
            await app.workflows.signal(run_id, "promote", {"approved": True})
        await _drain_worker(app)
        resume_elapsed = time.perf_counter() - t_resume

        async with client.scope():
            done = await app.workflows.status(run_id)
        assert done is not None and done.status == "completed"
        assert done.result["status"] == "promoted"
        assert done.result["val_accuracy"] >= 0.875
        assert done.result["num_classes"] == 4
        # Replay was fast because DINOv2 forward passes were NOT re-executed!
        assert resume_elapsed < train_elapsed

        # 5. Classify 8 unseen held-out test images via POST /api/classify concurrently (MicroBatched!)
        test_pairs = [
            (label, _render_class_image(label, seed=9000 + 100 * c_idx + i))
            for c_idx, label in enumerate(CLASSES)
            for i in range(2)
        ]
        t_inf = time.perf_counter()
        responses = await asyncio.gather(
            *(client.post("/api/classify", content=raw) for _, raw in test_pairs)
        )
        inf_elapsed_ms = (time.perf_counter() - t_inf) * 1000.0

        correct = 0
        for (expected_label, _), res in zip(test_pairs, responses, strict=True):
            res.assert_status(200)
            body = res.json()
            assert body["embedding_dim"] == 384
            if body["label"] == expected_label:
                correct += 1

        test_acc = correct / len(test_pairs)
        print(
            f"\n[REAL DINOv2-small ONNX] "
            f"train(24 imgs)={train_elapsed:.2f}s | "
            f"approval_resume={resume_elapsed * 1000:.1f}ms | "
            f"val_acc={done.result['val_accuracy']:.1%} | "
            f"unseen_test_acc={test_acc:.1%} ({correct}/{len(test_pairs)}) | "
            f"8_concurrent_http={inf_elapsed_ms:.1f}ms"
        )
        assert test_acc >= 0.875
