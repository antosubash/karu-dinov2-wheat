"""End-to-end tests for the Karu DINOv2 interactive image labeller & active-learning loop."""

from __future__ import annotations

import io
from pathlib import Path

from karu.queue import Worker
from karu.testing import TestClient
from karu_contrib.ml.testing import fake_ml
from PIL import Image

from app.bootstrap import create_app


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def test_labeller_end_to_end_active_learning_loop(tmp_path: Path) -> None:
    """Upload -> queue -> serve image -> label + boxes -> retrain -> classify & detect."""
    app = create_app(load_mode="lazy", storage_root=tmp_path)
    wheat_bytes_1 = _make_png((220, 190, 80), (32, 32))
    wheat_bytes_2 = _make_png((210, 180, 70), (36, 36))
    weed_bytes_1 = _make_png((40, 140, 50), (40, 40))
    weed_bytes_2 = _make_png((30, 120, 45), (44, 44))

    wheat_set = {wheat_bytes_1, wheat_bytes_2}
    wheat_vec = [1.0, 0.0, 0.0, 0.0]
    weed_vec = [0.0, 1.0, 0.0, 0.0]

    def _fake_embed(raw: bytes) -> list[float]:
        return wheat_vec if raw in wheat_set else weed_vec

    def _fake_spatial(raw: bytes) -> dict[str, object]:
        cls_vec = _fake_embed(raw)
        # 256 (16x16) patch vectors: center patches match cls_vec, border patches are weed_vec
        patches = []
        for idx in range(256):
            r, c = divmod(idx, 16)
            if raw in wheat_set and 4 <= r <= 11 and 4 <= c <= 11:
                patches.append(wheat_vec)
            else:
                patches.append(weed_vec)
        return {"cls": cls_vec, "patches": patches}

    async with TestClient(app) as client:
        with fake_ml(client, {"dinov2": _fake_embed, "dinov2-spatial": _fake_spatial}):

            # 1. Labeller HTML UI loads
            ui = await client.get("/labeller")
            assert ui.status_code == 200
            assert "Karu DINOv2 Wheat Labeller" in ui.text

            # 2. Retrain before labeling returns 422
            early_retrain = await client.post("/api/labeller/retrain")
            assert early_retrain.status_code == 422

            # 3. Upload 4 images (2 wheat, 2 not_wheat)
            uploaded: list[tuple[str, str, bytes]] = []
            for label, raw in (
                ("wheat", wheat_bytes_1),
                ("wheat", wheat_bytes_2),
                ("not_wheat", weed_bytes_1),
                ("not_wheat", weed_bytes_2),
            ):
                up = await client.post("/api/labeller/upload", content=raw)
                assert up.status_code == 201
                body = up.json()
                assert body["path"].startswith("wheat_dataset/uploads/")
                assert body["suggestion"] is None  # no trained head yet
                uploaded.append((body["path"], label, raw))

            # 4. Queue lists all 4 uploads as unlabeled
            q = await client.get("/api/labeller/queue")
            assert q.status_code == 200
            q_data = q.json()
            assert q_data["counts"]["total"] == 4
            assert q_data["counts"]["unlabeled"] == 4
            assert q_data["counts"]["labeled"] == 0

            # 5. Image endpoint serves bytes with safe sandbox headers
            first_path, _, first_bytes = uploaded[0]
            img_res = await client.get(f"/api/labeller/image?path={first_path}")
            assert img_res.status_code == 200
            assert img_res.content == first_bytes
            assert img_res.headers["x-content-type-options"] == "nosniff"
            assert "sandbox" in img_res.headers["content-security-policy"]

            # 6. Label all 4 images (with bounding boxes on wheat images)
            for path, label, _ in uploaded:
                boxes = [{"x1": 0.2, "y1": 0.25, "x2": 0.8, "y2": 0.75, "label": "wheat"}] if label == "wheat" else []
                save = await client.post(
                    "/api/labeller/labels",
                    json={"path": path, "label": label, "boxes": boxes},
                )
                assert save.status_code == 200
                saved = save.json()
                assert saved["label"] == label
                assert len(saved["boxes"]) == len(boxes)

            # Queue counts updated
            q2 = await client.get("/api/labeller/queue")
            assert q2.json()["counts"] == {
                "total": 4,
                "labeled": 4,
                "unlabeled": 0,
                "wheat": 2,
                "not_wheat": 2,
                "skip": 0,
            }

            # 7. Trigger retrain workflow & drain worker
            retrain = await client.post("/api/labeller/retrain")
            assert retrain.status_code == 202
            retrain_body = retrain.json()
            assert retrain_body["run_id"]
            assert retrain_body["train_count"] >= 2
            assert retrain_body["val_count"] >= 2

            worker = Worker(app.queue, queues=("default",), stop_when_empty=True, log_jobs=False)
            await worker.run()

            # 8. Newly trained head serves /api/classify and /api/detect
            cls_wheat = await client.post("/api/classify", content=wheat_bytes_1)
            assert cls_wheat.status_code == 200
            assert cls_wheat.json()["label"] == "wheat"

            det_wheat = await client.post("/api/detect", content=wheat_bytes_1)
            assert det_wheat.status_code == 200
            det_body = det_wheat.json()
            assert det_body["label"] == "wheat"
            assert det_body["wheat_coverage_pct"] > 0.0
            assert len(det_body["boxes"]) == 1

            # 9. Subsequent upload receives an automatic DINOv2 AI suggestion
            up_after = await client.post("/api/labeller/upload", content=wheat_bytes_1)
            assert up_after.status_code == 201
            assert up_after.json()["suggestion"]["label"] == "wheat"
            assert len(up_after.json()["suggestion"]["boxes"]) == 1


async def test_labeller_security_and_validation(tmp_path: Path) -> None:
    """Reject path traversal, invalid labels, and malformed bounding boxes."""
    app = create_app(load_mode="lazy", storage_root=tmp_path)
    raw = _make_png((100, 150, 200))

    async with TestClient(app) as client:
        up = await client.post("/api/labeller/upload", content=raw)
        assert up.status_code == 201
        valid_path = up.json()["path"]

        # Path traversal on GET /api/labeller/image
        bad_img = await client.get("/api/labeller/image?path=../models/dinov2-small-q8.onnx")
        assert bad_img.status_code == 400

        # Path traversal on POST /api/labeller/labels
        bad_save = await client.post(
            "/api/labeller/labels",
            json={"path": "../../etc/passwd", "label": "wheat"},
        )
        assert bad_save.status_code == 400

        # Invalid label
        bad_label = await client.post(
            "/api/labeller/labels",
            json={"path": valid_path, "label": "corn"},
        )
        assert bad_label.status_code == 422

        # Inverted box coordinates (x2 <= x1)
        bad_box_1 = await client.post(
            "/api/labeller/labels",
            json={"path": valid_path, "label": "wheat", "boxes": [{"x1": 0.6, "y1": 0.1, "x2": 0.4, "y2": 0.5}]},
        )
        assert bad_box_1.status_code == 422

        # Out-of-range box coordinates (> 1.0)
        bad_box_2 = await client.post(
            "/api/labeller/labels",
            json={"path": valid_path, "label": "wheat", "boxes": [{"x1": 0.1, "y1": 0.1, "x2": 1.2, "y2": 0.5}]},
        )
        assert bad_box_2.status_code == 422


async def test_labeller_queue_sorts_unlabeled_by_uncertainty(tmp_path: Path) -> None:
    """After training, GET /api/labeller/queue surfaces lowest-confidence unlabeled images first."""
    app = create_app(load_mode="lazy", storage_root=tmp_path)
    wheat_img = _make_png((220, 190, 80), (32, 32))
    weed_img = _make_png((40, 140, 50), (36, 36))
    easy_img = _make_png((230, 200, 90), (40, 40))
    borderline_img = _make_png((130, 165, 65), (44, 44))

    vectors = {
        wheat_img: [1.0, 0.0, 0.0, 0.0],
        weed_img: [0.0, 1.0, 0.0, 0.0],
        easy_img: [0.99, 0.01, 0.0, 0.0],
        borderline_img: [0.52, 0.48, 0.0, 0.0],
    }

    dinov2_calls = 0

    def _embed(raw: bytes) -> list[float]:
        nonlocal dinov2_calls
        dinov2_calls += 1
        return vectors[raw]

    async with TestClient(app) as client:
        with fake_ml(
            client,
            {
                "dinov2": _embed,
                "dinov2-spatial": lambda raw: {"cls": vectors[raw], "patches": [vectors[raw]] * 256},
            },
        ):
            # Before training, queue sorts by path
            up_w = (await client.post("/api/labeller/upload", content=wheat_img)).json()["path"]
            up_n = (await client.post("/api/labeller/upload", content=weed_img)).json()["path"]
            q_before = (await client.get("/api/labeller/queue")).json()
            assert q_before["sorted_by"] == "path"
            assert q_before["items"][0]["ai_confidence"] is None

            # Label seed pair and retrain
            assert (await client.post("/api/labeller/labels", json={"path": up_w, "label": "wheat"})).status_code == 200
            assert (await client.post("/api/labeller/labels", json={"path": up_n, "label": "not_wheat"})).status_code == 200
            assert (await client.post("/api/labeller/retrain")).status_code == 202
            await Worker(app.queue, queues=("default",), stop_when_empty=True, log_jobs=False).run()

            # Upload an easy image and a borderline image
            up_easy = (await client.post("/api/labeller/upload", content=easy_img)).json()["path"]
            up_borderline = (await client.post("/api/labeller/upload", content=borderline_img)).json()["path"]

            # Queue should now sort by uncertainty, placing the borderline image at index 0
            q_after = (await client.get("/api/labeller/queue")).json()
            assert q_after["sorted_by"] == "uncertainty"
            unlabeled = [it for it in q_after["items"] if it["human_label"] is None]
            assert [it["path"] for it in unlabeled] == [up_borderline, up_easy]
            assert unlabeled[0]["ai_confidence"] < unlabeled[1]["ai_confidence"]
            assert unlabeled[0]["uncertainty"] > unlabeled[1]["uncertainty"]

            # Second queue call reuses per-App embedding cache (no new dinov2 calls)
            calls_before = dinov2_calls
            q_cached = (await client.get("/api/labeller/queue")).json()
            assert q_cached["items"][0]["path"] == up_borderline
            assert dinov2_calls == calls_before
