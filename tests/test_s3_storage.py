"""Tests verifying Karu S3Disk stores models, heads, datasets, labels, and uploads end-to-end."""

from __future__ import annotations

import io

import obstore
import pytest
from karu.queue import Worker
from karu.storage import S3Config, S3Disk
from karu.testing import TestClient
from karu_contrib.ml.testing import fake_ml
from PIL import Image

from app.bootstrap import build_storage_disks, create_app, s3_config_from_env


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_s3_env_wires_s3disk_for_models_and_datasets(tmp_path) -> None:
    """S3_* env vars wire Karu S3Disk for models, datasets, and root s3 with clean prefixes."""
    cfg = s3_config_from_env(
        {
            "S3_BUCKET": "karu-wheat-ml",
            "S3_ENDPOINT": "http://127.0.0.1:9000",
            "S3_REGION": "us-east-1",
            "S3_ACCESS_KEY_ID": "rustfsadmin",
            "S3_SECRET_ACCESS_KEY": "rustfsadmin",
            "S3_PREFIX": "dinov2-wheat",
            "S3_ALLOW_HTTP": "true",
            "S3_FORCE_PATH_STYLE": "true",
        }
    )
    assert cfg is not None
    disks = build_storage_disks(s3=cfg, storage_root=tmp_path)

    assert isinstance(disks["s3"], S3Disk)
    assert isinstance(disks["models"], S3Disk)
    assert isinstance(disks["datasets"], S3Disk)
    assert disks["models"].config.bucket == "karu-wheat-ml"
    assert disks["models"].config.prefix == "dinov2-wheat/models"
    assert disks["datasets"].config.prefix == "dinov2-wheat/datasets"

    # Fail closed on plaintext http:// without S3_ALLOW_HTTP=true
    with pytest.raises(ValueError, match="not encrypted"):
        s3_config_from_env(
            {
                "S3_BUCKET": "karu-wheat-ml",
                "S3_ENDPOINT": "http://127.0.0.1:9000",
                "S3_ALLOW_HTTP": "false",
            }
        )


async def test_full_active_learning_loop_stored_in_karu_s3_disk() -> None:
    """Every upload, label, bounding box, candidate head, and promoted head is persisted in Karu S3Disk."""
    s3_cfg = S3Config(bucket="karu-wheat-ml", prefix="dinov2-wheat")
    app = create_app(load_mode="lazy", s3=s3_cfg)

    # Share one Rust obstore MemoryStore across models & datasets S3Disks to inspect every stored S3 key
    shared_bucket = obstore.store.MemoryStore()
    models_disk = app.storage.disk("models")
    datasets_disk = app.storage.disk("datasets")
    assert isinstance(models_disk, S3Disk)
    assert isinstance(datasets_disk, S3Disk)
    models_disk._store = shared_bucket
    datasets_disk._store = shared_bucket

    wheat_img = _make_png((220, 190, 80), (32, 32))
    weed_img = _make_png((40, 140, 50), (36, 36))
    borderline_img = _make_png((130, 165, 65), (40, 40))

    vectors = {
        wheat_img: [1.0, 0.0, 0.0, 0.0],
        weed_img: [0.0, 1.0, 0.0, 0.0],
        borderline_img: [0.55, 0.45, 0.0, 0.0],
    }

    async with TestClient(app) as client:
        with fake_ml(
            client,
            {
                "dinov2": lambda raw: vectors[raw],
                "dinov2-spatial": lambda raw: {"cls": vectors[raw], "patches": [vectors[raw]] * 256},
            },
        ):
            # 1. Upload images -> stored in S3 under dinov2-wheat/datasets/wheat_dataset/uploads/...
            up_w = (await client.post("/api/labeller/upload", content=wheat_img)).json()["path"]
            up_n = (await client.post("/api/labeller/upload", content=weed_img)).json()["path"]
            up_b = (await client.post("/api/labeller/upload", content=borderline_img)).json()["path"]

            # 2. Fetch uploaded image back from S3Disk
            img_res = await client.get(f"/api/labeller/image?path={up_w}")
            assert img_res.status_code == 200
            assert img_res.content == wheat_img

            # 3. Save labels & boxes -> stored in S3 under dinov2-wheat/datasets/wheat_dataset/labels.json
            assert (
                await client.post(
                    "/api/labeller/labels",
                    json={"path": up_w, "label": "wheat", "boxes": [{"x1": 0.1, "y1": 0.1, "x2": 0.9, "y2": 0.9}]},
                )
            ).status_code == 200
            assert (
                await client.post("/api/labeller/labels", json={"path": up_n, "label": "not_wheat", "boxes": []})
            ).status_code == 200

            # 4. Retrain workflow -> reads images from S3Disk and saves candidate + promoted head.json to S3Disk
            retrain = await client.post("/api/labeller/retrain")
            assert retrain.status_code == 202
            await Worker(app.queue, queues=("default",), stop_when_empty=True, log_jobs=False).run()

            # 5. Uncertainty-sorted queue + live classification & detection work directly off S3Disk
            q = (await client.get("/api/labeller/queue")).json()
            assert q["sorted_by"] == "uncertainty"
            assert q["items"][0]["path"] == up_b

            cls_res = await client.post("/api/classify", content=wheat_img)
            assert cls_res.status_code == 200
            assert cls_res.json()["label"] == "wheat"

    # Verify every single object key actually landed in the S3 bucket under the expected prefixes
    stored_keys = sorted(meta["path"] for chunk in obstore.list(shared_bucket) for meta in chunk)
    assert f"dinov2-wheat/datasets/{up_w}" in stored_keys
    assert f"dinov2-wheat/datasets/{up_n}" in stored_keys
    assert f"dinov2-wheat/datasets/{up_b}" in stored_keys
    assert "dinov2-wheat/datasets/wheat_dataset/labels.json" in stored_keys
    assert "dinov2-wheat/models/head.json" in stored_keys
    assert any(k.startswith("dinov2-wheat/models/candidates/") for k in stored_keys)
