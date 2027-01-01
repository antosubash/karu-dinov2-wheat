"""Bootstrap wiring for the DINOv2 image classifier Karu application."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from typing import Any

import karu
from karu import App, Options, Registrar, Routes
from karu._internal.json import SecretStr
from karu.config.env import read_testing_env
from karu.queue import MemoryDriver
from karu.storage import Disk, LocalDisk, S3Config, S3Disk
from karu.workflow.store_memory import MemoryWorkflowStore
from karu_ml import MLModels, MLPackage, ModelSpec

from app.handlers import classifications, detections, labeller
from app.ml.classifier import ClassifierStore
from app.ml.dinov2 import (
    embed_batch,
    embed_with_patches_batch,
    load_dinov2_session,
    unload_dinov2_session,
)
from app.ml.labeller import LabellerStore
from app.workflows.train_classifier import TrainClassifierWorkflow

APP_ROOT = Path(__file__).resolve().parent.parent


def s3_config_from_env(environ: dict[str, str] | None = None) -> S3Config | None:
    """Build a Karu ``S3Config`` from standard ``S3_*`` environment variables when ``S3_BUCKET`` is set."""
    src = environ if environ is not None else dict(os.environ)
    bucket = src.get("S3_BUCKET", "").strip()
    if not bucket:
        return None
    endpoint = src.get("S3_ENDPOINT", "").strip() or None
    allow_http = src.get("S3_ALLOW_HTTP", "").strip().lower() in {"1", "true", "yes"}
    path_style_raw = src.get("S3_FORCE_PATH_STYLE", "").strip().lower()
    force_path_style = True if path_style_raw in {"1", "true", "yes"} else (False if path_style_raw in {"0", "false", "no"} else None)
    return S3Config(
        bucket=bucket,
        endpoint=endpoint,
        region=src.get("S3_REGION", "us-east-1").strip() or "us-east-1",
        access_key_id=src.get("S3_ACCESS_KEY_ID", "").strip(),
        secret_access_key=SecretStr(src.get("S3_SECRET_ACCESS_KEY", "").strip()),
        session_token=SecretStr(src.get("S3_SESSION_TOKEN", "").strip()),
        prefix=src.get("S3_PREFIX", "").strip(),
        allow_http=allow_http,
        force_path_style=force_path_style,
    )


def build_storage_disks(*, s3: S3Config | None, storage_root: Path) -> dict[str, Disk]:
    """Return ``models`` and ``datasets`` disks backed by Karu ``S3Disk`` when configured, else ``LocalDisk``."""
    if s3 is not None:
        base = s3.prefix.strip("/")
        models_prefix = f"{base}/models" if base else "models"
        datasets_prefix = f"{base}/datasets" if base else "datasets"
        return {
            "s3": S3Disk(s3),
            "models": S3Disk(replace(s3, prefix=models_prefix)),
            "datasets": S3Disk(replace(s3, prefix=datasets_prefix)),
        }
    return {
        "models": LocalDisk(storage_root / "models"),
        "datasets": LocalDisk(storage_root / "datasets"),
    }


def create_app(
    *,
    load_mode: str = "eager",
    batch_size: int = 8,
    batch_wait_ms: float = 8.0,
    max_workers: int = 2,
    storage_root: Path | None = None,
    s3: S3Config | None = None,
    disks: dict[str, Disk] | None = None,
) -> App:
    """Build an isolated Karu App wired with DINOv2-small ONNX + TrainClassifierWorkflow + Karu S3 storage."""
    root = storage_root or (APP_ROOT / "storage")
    resolved_s3 = s3 if s3 is not None else (None if storage_root is not None else s3_config_from_env())
    resolved_disks = disks if disks is not None else build_storage_disks(s3=resolved_s3, storage_root=root)

    def _register(r: Registrar) -> None:
        r.services(ClassifierStore())
        r.services(LabellerStore())
        models = karu.builder(r, MLModels)
        models.register(
            ModelSpec(
                name="dinov2",
                loader=load_dinov2_session,
                batch_fn=embed_batch,
                unloader=unload_dinov2_session,
                load_mode=load_mode,  # type: ignore[arg-type]
                max_workers=max_workers,
                max_queued=64,
                batch_size=batch_size,
                batch_wait_ms=batch_wait_ms,
                timeout=30.0,
                groups=(),
            )
        )
        models.register(
            ModelSpec(
                name="dinov2-spatial",
                loader=load_dinov2_session,
                batch_fn=embed_with_patches_batch,
                unloader=unload_dinov2_session,
                load_mode=load_mode,  # type: ignore[arg-type]
                max_workers=max_workers,
                max_queued=64,
                batch_size=batch_size,
                batch_wait_ms=batch_wait_ms,
                timeout=30.0,
                groups=(),
            )
        )

    def _bare(router: Any) -> None:
        router.get("/labeller", labeller.page)

    def _api(router: Any) -> None:
        router.post("/classify", classifications.store)
        router.post("/detect", detections.store)
        router.get("/labeller/queue", labeller.queue)
        router.get("/labeller/image", labeller.show_image)
        router.post("/labeller/upload", labeller.upload)
        router.post("/labeller/labels", labeller.store_label)
        router.post("/labeller/retrain", labeller.retrain)

    return App(
        Options(
            env=read_testing_env({"QUEUE_DRIVER": "memory", "WORKFLOW_STORE": "memory"}),
            base_path=APP_ROOT,
            packages=(MLPackage(),),
            register=_register,
            routes=Routes(bare=_bare, api=_api, health="/up", ready="/ready"),
            queue_connections={"memory": MemoryDriver()},
            disks=resolved_disks,
            workflows=(TrainClassifierWorkflow,),
            workflow_store=lambda _: MemoryWorkflowStore(),
        )
    )
