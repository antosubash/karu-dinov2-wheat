"""Per-App image labelling store with active-learning queue and bounding-box validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from karu import dates
from karu.storage import Disk, normalize_storage_path

VALID_LABELS = frozenset({"wheat", "not_wheat", "skip"})
_LABELS_FILE = "wheat_dataset/labels.json"
_MANIFEST_FILE = "wheat_dataset/manifest.json"


@dataclass(frozen=True, slots=True)
class LabelRecord:
    """One human-verified image label and optional normalized bounding boxes."""

    path: str
    label: str
    boxes: tuple[dict[str, Any], ...]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "label": self.label,
            "boxes": list(self.boxes),
            "updated_at": self.updated_at,
        }


def validate_boxes(raw_boxes: Any) -> tuple[dict[str, Any], ...]:
    """Validate normalized [0, 1] bounding boxes ``{x1, y1, x2, y2, label?}``."""
    if raw_boxes is None:
        return ()
    if not isinstance(raw_boxes, list):
        raise ValueError("boxes must be a list of bounding-box objects.")
    cleaned: list[dict[str, Any]] = []
    for item in raw_boxes:
        if not isinstance(item, dict):
            raise ValueError("Each box must be a JSON object.")
        try:
            x1 = float(item["x1"])
            y1 = float(item["y1"])
            x2 = float(item["x2"])
            y2 = float(item["y2"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Each box must define numeric x1, y1, x2, y2.") from exc
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
            raise ValueError("Box coordinates must be finite floats in [0.0, 1.0].")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Box must satisfy x2 > x1 and y2 > y1.")
        label = str(item.get("label", "wheat")).strip() or "wheat"
        cleaned.append(
            {
                "x1": round(x1, 4),
                "y1": round(y1, 4),
                "x2": round(x2, 4),
                "y2": round(y2, 4),
                "label": label,
            }
        )
    return tuple(cleaned)


class LabellerStore:
    """Persists human labels & bounding boxes on a Karu storage disk (zero globals)."""

    def __init__(self, *, labels_path: str = _LABELS_FILE) -> None:
        self._labels_path = labels_path
        self._embedding_cache: dict[str, list[float]] = {}

    async def load_labels(self, disk: Disk) -> dict[str, LabelRecord]:
        try:
            raw = await disk.get(self._labels_path)
        except Exception:
            return {}
        data = json.loads(raw.decode("utf-8"))
        records: dict[str, LabelRecord] = {}
        for path, entry in data.items():
            records[path] = LabelRecord(
                path=path,
                label=str(entry["label"]),
                boxes=tuple(entry.get("boxes", ())),
                updated_at=str(entry.get("updated_at", "")),
            )
        return records

    async def save_label(
        self,
        disk: Disk,
        path: str,
        label: str,
        *,
        boxes: Any = None,
    ) -> LabelRecord:
        clean_path = normalize_storage_path(path)
        clean_label = label.strip().lower()
        if clean_label not in VALID_LABELS:
            raise ValueError(f"Invalid label {label!r}; expected one of {sorted(VALID_LABELS)}.")
        valid_boxes = validate_boxes(boxes)
        # Ensure the referenced image exists on disk
        await disk.stat(clean_path)

        records = await self.load_labels(disk)
        record = LabelRecord(
            path=clean_path,
            label=clean_label,
            boxes=valid_boxes,
            updated_at=dates.now().isoformat(),
        )
        records[clean_path] = record
        payload = {k: v.to_dict() for k, v in sorted(records.items())}
        await disk.put(self._labels_path, json.dumps(payload, indent=2).encode("utf-8"))
        return record

    async def _embed_for_uncertainty(self, disk: Disk, registry: Any, path: str) -> list[float] | None:
        cached = self._embedding_cache.get(path)
        if cached is not None:
            return cached
        try:
            raw = await disk.get(path)
            vec = await registry.predict("dinov2", raw, timeout=15.0)
        except Exception:
            return None
        result = [float(v) for v in vec]
        self._embedding_cache[path] = result
        return result

    async def list_items(
        self,
        disk: Disk,
        *,
        head: Any = None,
        registry: Any = None,
    ) -> list[dict[str, Any]]:
        """List all known images merged with human labels, ranking unlabeled items by uncertainty when a head is active."""
        import asyncio

        labels = await self.load_labels(disk)
        seen: dict[str, dict[str, Any]] = {}

        try:
            manifest_raw = await disk.get(_MANIFEST_FILE)
            manifest = json.loads(manifest_raw.decode("utf-8"))
            for split in ("test", "val", "train"):
                for entry in manifest.get(split, ()):
                    p = entry["path"]
                    seen[p] = {
                        "path": p,
                        "split": split,
                        "source": entry.get("source", split),
                        "manifest_label": entry.get("label"),
                    }
        except Exception:
            pass

        try:
            for uploaded in await disk.list("wheat_dataset/uploads"):
                if uploaded not in seen:
                    seen[uploaded] = {
                        "path": uploaded,
                        "split": "upload",
                        "source": "upload",
                        "manifest_label": None,
                    }
        except Exception:
            pass

        for p, rec in labels.items():
            if p not in seen:
                seen[p] = {"path": p, "split": "upload", "source": "upload", "manifest_label": None}

        items: list[dict[str, Any]] = []
        for p, meta in sorted(seen.items()):
            rec = labels.get(p)
            items.append(
                {
                    **meta,
                    "human_label": rec.label if rec is not None else None,
                    "boxes": list(rec.boxes) if rec is not None else [],
                    "updated_at": rec.updated_at if rec is not None else None,
                    "ai_label": None,
                    "ai_confidence": None,
                    "uncertainty": None,
                }
            )

        if head is not None and registry is not None:
            unlabeled = [item for item in items if item["human_label"] is None]
            if unlabeled:
                embeddings = await asyncio.gather(
                    *(self._embed_for_uncertainty(disk, registry, item["path"]) for item in unlabeled)
                )
                for item, vec in zip(unlabeled, embeddings, strict=True):
                    if vec is None:
                        continue
                    pred = head.predict(vec)
                    conf = float(pred["confidence"])
                    item["ai_label"] = pred["label"]
                    item["ai_confidence"] = round(conf, 4)
                    item["uncertainty"] = round(1.0 - conf, 4)

        # Unlabeled first; when scored, lowest confidence (highest uncertainty) surfaces at the very top
        items.sort(
            key=lambda item: (
                item["human_label"] is not None,
                item["ai_confidence"] if item["ai_confidence"] is not None else 2.0,
                item["path"],
            )
        )
        return items

    async def build_training_payload(self, disk: Disk) -> dict[str, list[dict[str, str]]]:
        """Build train/val splits from human-labeled wheat/not_wheat records."""
        labels = await self.load_labels(disk)
        by_class: dict[str, list[dict[str, str]]] = {"wheat": [], "not_wheat": []}
        for rec in labels.values():
            if rec.label in by_class:
                by_class[rec.label].append({"path": rec.path, "label": rec.label})

        if not by_class["wheat"] or not by_class["not_wheat"]:
            raise ValueError("Need at least one 'wheat' and one 'not_wheat' labeled image to retrain.")

        train: list[dict[str, str]] = []
        val: list[dict[str, str]] = []
        for cls_items in by_class.values():
            cls_items.sort(key=lambda x: x["path"])
            if len(cls_items) == 1:
                train.extend(cls_items)
                val.extend(cls_items)
            else:
                split_at = max(1, int(len(cls_items) * 0.75))
                train.extend(cls_items[:split_at])
                val.extend(cls_items[split_at:])
        return {"train": train, "val": val}
