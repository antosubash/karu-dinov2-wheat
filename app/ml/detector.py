"""DINOv2 16x16 spatial patch heatmap, connected-component bounding boxes, and overlay renderer."""

from __future__ import annotations

import io
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from app.ml.classifier import PrototypeClassifier

_GRID = 16
_CROP_SIZE = 224
_SHORTEST_EDGE = 256


def localize_target(
    patches: Sequence[Sequence[float]],
    classifier: PrototypeClassifier,
    *,
    target_label: str = "wheat",
    threshold: float = 0.55,
    min_patches: int = 2,
) -> dict[str, Any]:
    """Project 256 DINOv2 spatial patch tokens onto prototype centroids to localize ``target_label``."""
    if target_label not in classifier.labels:
        raise ValueError(f"Target label {target_label!r} not in classifier labels {classifier.labels}.")
    target_idx = classifier.labels.index(target_label)

    patch_mat = np.asarray(patches, dtype=np.float32)  # [256, 384]
    centroids = np.asarray(classifier.centroids, dtype=np.float32)  # [C, 384]
    logits = (patch_mat @ centroids.T) * classifier.temperature
    logits = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    target_probs = probs[:, target_idx].reshape(_GRID, _GRID)

    mask = target_probs >= threshold
    visited = np.zeros((_GRID, _GRID), dtype=bool)
    boxes: list[dict[str, Any]] = []

    for r in range(_GRID):
        for c in range(_GRID):
            if not mask[r, c] or visited[r, c]:
                continue
            queue: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            cells: list[tuple[int, int]] = []
            while queue:
                cr, cc = queue.popleft()
                cells.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < _GRID and 0 <= nc < _GRID and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            if len(cells) < min_patches:
                continue
            r_min = min(cr for cr, _ in cells)
            r_max = max(cr for cr, _ in cells) + 1
            c_min = min(cc for _, cc in cells)
            c_max = max(cc for _, cc in cells) + 1
            mean_score = float(np.mean([target_probs[cr, cc] for cr, cc in cells]))
            boxes.append(
                {
                    "x1": round(c_min / _GRID, 4),
                    "y1": round(r_min / _GRID, 4),
                    "x2": round(c_max / _GRID, 4),
                    "y2": round(r_max / _GRID, 4),
                    "score": round(mean_score, 4),
                    "patch_count": len(cells),
                }
            )

    boxes.sort(key=lambda b: (-b["score"], -b["patch_count"]))
    coverage = float(np.mean(mask))
    heatmap = [[round(float(target_probs[r, c]), 3) for c in range(_GRID)] for r in range(_GRID)]
    return {
        "target_label": target_label,
        "wheat_coverage_pct": round(coverage * 100.0, 1),
        "box_count": len(boxes),
        "boxes": boxes,
        "heatmap_16x16": heatmap,
    }


def _center_crop_224(raw_bytes: bytes) -> Image.Image:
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
        return resized.crop((left, top, left + _CROP_SIZE, top + _CROP_SIZE))


def render_overlay_png(
    raw_bytes: bytes,
    heatmap_16x16: Sequence[Sequence[float]],
    boxes: Sequence[dict[str, Any]],
) -> bytes:
    """Render a 224x224 PNG with a semi-transparent wheat heatmap and bounding boxes."""
    base = _center_crop_224(raw_bytes).convert("RGBA")
    hm = np.asarray(heatmap_16x16, dtype=np.float32)  # [16, 16] in [0, 1]
    overlay_small = np.zeros((_GRID, _GRID, 4), dtype=np.uint8)
    # Warm gold/amber tint proportional to wheat probability above 0.45
    strength = np.clip((hm - 0.45) / 0.55, 0.0, 1.0)
    overlay_small[:, :, 0] = 245
    overlay_small[:, :, 1] = 175
    overlay_small[:, :, 2] = 25
    overlay_small[:, :, 3] = (strength * 125.0).astype(np.uint8)

    overlay_img = Image.fromarray(overlay_small, mode="RGBA").resize(
        (_CROP_SIZE, _CROP_SIZE), resample=Image.Resampling.BILINEAR
    )
    blended = Image.alpha_composite(base, overlay_img).convert("RGB")
    draw = ImageDraw.Draw(blended)
    for box in boxes:
        x1 = int(round(box["x1"] * _CROP_SIZE))
        y1 = int(round(box["y1"] * _CROP_SIZE))
        x2 = int(round(box["x2"] * _CROP_SIZE)) - 1
        y2 = int(round(box["y2"] * _CROP_SIZE)) - 1
        draw.rectangle([x1, y1, x2, y2], outline=(255, 210, 40), width=2)

    buf = io.BytesIO()
    blended.save(buf, format="PNG")
    return buf.getvalue()
