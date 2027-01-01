"""DINOv2-small ONNX preprocessing, safe SHA-256 staging, and batched embedding inference."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort
from karu_contrib.ml import StagedArtifact, stage_artifact
from PIL import Image

# Verified SHA-256 of Xenova/dinov2-small onnx/model_quantized.onnx
DINOV2_SMALL_Q8_SHA256 = "3afdc8bc63b50558d6e5770f5b799bb82455c2311183a2de43803f343a29d917"
DINOV2_EMBEDDING_DIM = 384

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_SHORTEST_EDGE = 256
_CROP_SIZE = 224
_MAX_PIXELS = 25_000_000


@dataclass(slots=True)
class DinoV2Handle:
    """Holds the ONNX Runtime session and its private staged artifact directory."""

    session: ort.InferenceSession
    staged: StagedArtifact | None = None


def preprocess_image(raw_bytes: bytes) -> np.ndarray:
    """Decode and preprocess raw image bytes into a ``(3, 224, 224)`` float32 CHW tensor."""
    Image.MAX_IMAGE_PIXELS = _MAX_PIXELS
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w < h:
            new_w = _SHORTEST_EDGE
            new_h = max(_CROP_SIZE, int(round(h * (_SHORTEST_EDGE / w))))
        else:
            new_h = _SHORTEST_EDGE
            new_w = max(_CROP_SIZE, int(round(w * (_SHORTEST_EDGE / h))))
        resized = rgb.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
        left = (new_w - _CROP_SIZE) // 2
        top = (new_h - _CROP_SIZE) // 2
        cropped = resized.crop((left, top, left + _CROP_SIZE, top + _CROP_SIZE))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return (chw - _IMAGENET_MEAN) / _IMAGENET_STD


async def load_dinov2_session(
    *,
    disk: str = "models",
    path: str = "dinov2-small-q8.onnx",
    expected_sha256: str = DINOV2_SMALL_Q8_SHA256,
    intra_op_threads: int = 2,
) -> DinoV2Handle:
    """Stage DINOv2-small ONNX with SHA-256 verification and open an ONNX Runtime session."""
    import karu

    storage_disk = karu.require_app("dinov2.load").storage.disk(disk)
    staged = await stage_artifact(
        storage_disk,
        path,
        expected_sha256=expected_sha256,
        allowed_disks=(disk,),
        disk_name=disk,
        max_bytes=128 * 1024 * 1024,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(staged.path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return DinoV2Handle(session=session, staged=staged)


def unload_dinov2_session(handle: Any) -> None:
    """Release the ONNX session and remove the private staged artifact directory."""
    if isinstance(handle, DinoV2Handle) and handle.staged is not None:
        handle.staged.cleanup()


def embed_batch(handle: DinoV2Handle, raw_images: Sequence[bytes]) -> list[list[float]]:
    """Run one vectorized DINOv2-small forward pass and return L2-normalized 384-dim CLS vectors."""
    if not raw_images:
        return []
    batch = np.stack([preprocess_image(raw) for raw in raw_images], axis=0)
    (hidden,) = handle.session.run(["last_hidden_state"], {"pixel_values": batch})
    cls_tokens = np.asarray(hidden, dtype=np.float32)[:, 0, :]
    norms = np.linalg.norm(cls_tokens, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normalized = cls_tokens / norms
    return normalized.tolist()


def embed_with_patches_batch(
    handle: DinoV2Handle, raw_images: Sequence[bytes]
) -> list[dict[str, Any]]:
    """Return both L2-normalized CLS vector (384) and 16x16 spatial patch vectors (256x384)."""
    if not raw_images:
        return []
    batch = np.stack([preprocess_image(raw) for raw in raw_images], axis=0)
    (hidden,) = handle.session.run(["last_hidden_state"], {"pixel_values": batch})
    arr = np.asarray(hidden, dtype=np.float32)

    cls_tokens = arr[:, 0, :]
    cls_norms = np.linalg.norm(cls_tokens, axis=1, keepdims=True)
    cls_normed = cls_tokens / np.where(cls_norms == 0.0, 1.0, cls_norms)

    patch_tokens = arr[:, 1:, :]  # [B, 256, 384] -> 16x16 spatial grid
    patch_norms = np.linalg.norm(patch_tokens, axis=2, keepdims=True)
    patch_normed = patch_tokens / np.where(patch_norms == 0.0, 1.0, patch_norms)

    return [
        {"cls": cls_normed[i].tolist(), "patches": patch_normed[i].tolist()}
        for i in range(len(raw_images))
    ]
