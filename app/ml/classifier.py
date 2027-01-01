"""Pure-NumPy cosine-prototype classifier head over 384-dim DINOv2 embeddings (zero pickle)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class PrototypeClassifier:
    """L2-normalized class-centroid head serialized cleanly as JSON."""

    labels: tuple[str, ...]
    centroids: tuple[tuple[float, ...], ...]
    temperature: float = 12.0

    def predict(self, embedding: Sequence[float]) -> dict[str, Any]:
        vec = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        matrix = np.asarray(self.centroids, dtype=np.float32)
        logits = (matrix @ vec) * self.temperature
        shifted = logits - float(np.max(logits))
        probs = np.exp(shifted)
        probs = probs / float(np.sum(probs))
        best_idx = int(np.argmax(probs))
        return {
            "label": self.labels[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "scores": {
                label: round(float(prob), 4)
                for label, prob in zip(self.labels, probs, strict=True)
            },
        }

    def to_json(self) -> str:
        return json.dumps(
            {
                "labels": list(self.labels),
                "centroids": [list(c) for c in self.centroids],
                "temperature": self.temperature,
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> PrototypeClassifier:
        data = json.loads(raw)
        return cls(
            labels=tuple(str(lbl) for lbl in data["labels"]),
            centroids=tuple(tuple(float(v) for v in row) for row in data["centroids"]),
            temperature=float(data.get("temperature", 12.0)),
        )


def fit_prototypes(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    temperature: float = 12.0,
) -> PrototypeClassifier:
    """Compute L2-normalized class centroids from DINOv2 embeddings."""
    if not embeddings or len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must be non-empty and have equal length.")
    grouped: dict[str, list[np.ndarray]] = {}
    for emb, label in zip(embeddings, labels, strict=True):
        vec = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        grouped.setdefault(label, []).append(vec)

    sorted_labels = tuple(sorted(grouped))
    centroids: list[tuple[float, ...]] = []
    for label in sorted_labels:
        mean_vec = np.mean(np.stack(grouped[label], axis=0), axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0.0:
            mean_vec = mean_vec / norm
        centroids.append(tuple(float(v) for v in mean_vec.tolist()))
    return PrototypeClassifier(
        labels=sorted_labels,
        centroids=tuple(centroids),
        temperature=temperature,
    )


def evaluate_accuracy(
    classifier: PrototypeClassifier,
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[str],
) -> float:
    """Return top-1 classification accuracy on a labeled validation set."""
    if not embeddings:
        return 0.0
    correct = sum(
        1
        for emb, expected in zip(embeddings, labels, strict=True)
        if classifier.predict(emb)["label"] == expected
    )
    return correct / len(embeddings)


class ClassifierStore:
    """Per-App holder for the active promoted PrototypeClassifier head (zero globals)."""

    def __init__(self) -> None:
        self._active: PrototypeClassifier | None = None
        self._active_sha256: str | None = None

    @property
    def active(self) -> PrototypeClassifier | None:
        return self._active

    @property
    def active_sha256(self) -> str | None:
        return self._active_sha256

    def set_active(self, classifier: PrototypeClassifier, sha256: str) -> None:
        self._active = classifier
        self._active_sha256 = sha256
