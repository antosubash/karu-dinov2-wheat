"""Measure real improvement across active-learning rounds using the Karu labeller + DINOv2 ONNX."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from karu.queue import Worker
from karu.testing import TestClient

from app.bootstrap import APP_ROOT, create_app
from app.ml.classifier import ClassifierStore
from app.ml.dinov2 import embed_batch, load_dinov2_session


def _eval_head(head: Any, test_items: list[dict[str, Any]], test_vecs: dict[str, list[float]]) -> dict[str, Any]:
    correct = 0
    fp = 0
    fn = 0
    margins: list[float] = []
    by_source: dict[str, list[bool]] = {}
    wheat_idx = head.labels.index("wheat")
    not_wheat_idx = head.labels.index("not_wheat")
    centroids = np.asarray(head.centroids, dtype=np.float32)

    for item in test_items:
        vec = np.asarray(test_vecs[item["path"]], dtype=np.float32)
        pred = head.predict(vec)
        is_ok = pred["label"] == item["label"]
        correct += int(is_ok)
        if item["label"] == "not_wheat" and pred["label"] == "wheat":
            fp += 1
        if item["label"] == "wheat" and pred["label"] == "not_wheat":
            fn += 1
        by_source.setdefault(item["source"], []).append(is_ok)

        sims = centroids @ vec
        true_sim = float(sims[wheat_idx] if item["label"] == "wheat" else sims[not_wheat_idx])
        other_sim = float(sims[not_wheat_idx] if item["label"] == "wheat" else sims[wheat_idx])
        margins.append(true_sim - other_sim)

    src_acc = {k: round(100.0 * sum(v) / len(v), 1) for k, v in sorted(by_source.items())}
    return {
        "accuracy_pct": round(100.0 * correct / len(test_items), 1),
        "correct": correct,
        "total": len(test_items),
        "fp": fp,
        "fn": fn,
        "mean_margin": round(float(np.mean(margins)), 4),
        "by_source": src_acc,
    }


async def main() -> None:
    manifest = json.loads((APP_ROOT / "storage/datasets/wheat_dataset/manifest.json").read_text(encoding="utf-8"))
    pool = list(manifest["train"]) + list(manifest["val"])
    test_items = list(manifest["test"])

    # Pre-embed pool + test once for uncertainty scoring and fast evaluation
    # (the actual retraining still runs through POST /api/labeller/retrain + real DINOv2 ONNX!)
    import onnxruntime as ort
    from types import SimpleNamespace

    session = ort.InferenceSession(
        str(APP_ROOT / "storage/models/dinov2-small-q8.onnx"),
        providers=["CPUExecutionProvider"],
    )
    handle = SimpleNamespace(session=session)
    all_items = pool + test_items
    all_bytes = [(APP_ROOT / "storage/datasets" / it["path"]).read_bytes() for it in all_items]
    all_vecs_list = embed_batch(handle, all_bytes)
    vecs = {it["path"]: vec for it, vec in zip(all_items, all_vecs_list, strict=True)}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        shutil.copytree(APP_ROOT / "storage/datasets", tmp_root / "datasets")
        (tmp_root / "models").mkdir(parents=True)
        shutil.copy2(APP_ROOT / "storage/models/dinov2-small-q8.onnx", tmp_root / "models/dinov2-small-q8.onnx")

        app = create_app(load_mode="eager", storage_root=tmp_root)
        async with TestClient(app) as client:
            labeled_paths: set[str] = set()

            async def _label_and_retrain(batch: list[dict[str, Any]], round_name: str) -> dict[str, Any]:
                for item in batch:
                    res = await client.post(
                        "/api/labeller/labels",
                        json={"path": item["path"], "label": item["label"], "boxes": []},
                    )
                    assert res.status_code == 200, res.text
                    labeled_paths.add(item["path"])

                ret = await client.post("/api/labeller/retrain")
                assert ret.status_code == 202, ret.text
                worker = Worker(app.queue, queues=("default",), stop_when_empty=True, log_jobs=False)
                await worker.run()

                import karu

                async with client.scope():
                    head = karu.services_of(ClassifierStore).active
                assert head is not None
                metrics = _eval_head(head, test_items, vecs)
                print(
                    f"[{round_name:24s}] labeled={len(labeled_paths):2d} | "
                    f"acc={metrics['accuracy_pct']:5.1f}% ({metrics['correct']}/{metrics['total']}) | "
                    f"FP={metrics['fp']} FN={metrics['fn']} | margin={metrics['mean_margin']:+.4f} | "
                    f"sources={metrics['by_source']}"
                )
                return metrics

            # Round 0: Cold biased seed (2 global_wheat + 2 beans — never saw crop_weed or greenhouse_weed!)
            seed_wheat = [it for it in pool if it["source"] == "global_wheat"][:2]
            seed_beans = [it for it in pool if it["source"] == "beans"][:2]
            await _label_and_retrain(seed_wheat + seed_beans, "Round 0 (4 seed)")

            # Rounds 1-3: Active learning — pick top-k most uncertain unlabeled items (lowest confidence)
            for rnd, k in ((1, 4), (2, 4), (3, 8)):
                import karu

                async with client.scope():
                    head = karu.services_of(ClassifierStore).active
                assert head is not None
                unlabeled = [it for it in pool if it["path"] not in labeled_paths]
                scored = []
                for it in unlabeled:
                    pred = head.predict(vecs[it["path"]])
                    scored.append((pred["confidence"], it))
                scored.sort(key=lambda x: x[0])  # lowest confidence = highest uncertainty
                picked = [it for _, it in scored[:k]]
                picked_sources = {}
                for it in picked:
                    picked_sources[it["source"]] = picked_sources.get(it["source"], 0) + 1
                print(f"  -> Round {rnd} uncertainty sampler picked {k} items: {picked_sources}")
                await _label_and_retrain(picked, f"Round {rnd} (+{k} active)")


if __name__ == "__main__":
    asyncio.run(main())
