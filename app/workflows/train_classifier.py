"""Durable ML training workflow: extract DINOv2 embeddings -> fit head -> approve -> promote."""

from __future__ import annotations

import hashlib
from typing import Any

import karu
from karu import workflow
from karu_contrib.ml import ModelRegistry

from app.ml.classifier import ClassifierStore, PrototypeClassifier, evaluate_accuracy, fit_prototypes


class TrainClassifierWorkflow(workflow.Workflow):
    """End-to-end durable training & promotion pipeline for the DINOv2 classifier head."""

    name = "ml.train_dinov2_classifier"

    async def run(self, ctx: workflow.WorkflowContext, payload: dict[str, Any]) -> dict[str, Any]:
        train_items: list[dict[str, str]] = payload["train"]
        val_items: list[dict[str, str]] = payload["val"]
        dataset_disk = str(payload.get("dataset_disk", "datasets"))
        models_disk = str(payload.get("models_disk", "models"))
        require_approval = bool(payload.get("require_approval", False))
        min_accuracy = float(payload.get("min_accuracy", 0.75))

        # Step 1: Extract real DINOv2 embeddings for train + validation sets in batches.
        async def _extract_embeddings() -> dict[str, Any]:
            app = karu.require_app("train_classifier.extract")
            registry = karu.services_of(ModelRegistry)
            disk = app.storage.disk(dataset_disk)

            train_bytes = [await disk.get(item["path"]) for item in train_items]
            val_bytes = [await disk.get(item["path"]) for item in val_items]

            train_embs = await registry.predict_batch("dinov2", train_bytes)
            val_embs = await registry.predict_batch("dinov2", val_bytes)
            return {
                "train_embs": [list(vec) for vec in train_embs],
                "train_labels": [item["label"] for item in train_items],
                "val_embs": [list(vec) for vec in val_embs],
                "val_labels": [item["label"] for item in val_items],
            }

        extracted: dict[str, Any] = await ctx.step("extract_embeddings", _extract_embeddings)

        # Step 2: Fit L2-normalized class prototypes and evaluate validation accuracy.
        async def _fit_and_eval() -> dict[str, Any]:
            head = fit_prototypes(extracted["train_embs"], extracted["train_labels"])
            val_acc = evaluate_accuracy(head, extracted["val_embs"], extracted["val_labels"])
            head_json = head.to_json()
            sha256 = hashlib.sha256(head_json.encode("utf-8")).hexdigest()
            return {
                "head_json": head_json,
                "sha256": sha256,
                "val_accuracy": round(val_acc, 4),
                "num_classes": len(head.labels),
                "labels": list(head.labels),
            }

        trained: dict[str, Any] = await ctx.step("fit_and_eval", _fit_and_eval)

        # Step 3: Persist candidate head artifact to storage.
        candidate_path = f"candidates/head-{trained['sha256'][:12]}.json"

        async def _save_candidate() -> dict[str, Any]:
            app = karu.require_app("train_classifier.save")
            await app.storage.disk(models_disk).put(
                candidate_path, trained["head_json"].encode("utf-8")
            )
            return {"candidate_path": candidate_path, "sha256": trained["sha256"]}

        await ctx.step("save_candidate", _save_candidate)

        if trained["val_accuracy"] < min_accuracy:
            return {
                "status": "rejected_low_accuracy",
                "val_accuracy": trained["val_accuracy"],
                "min_accuracy": min_accuracy,
                "candidate_path": candidate_path,
            }

        # Optional human-in-the-loop promotion gate (survives worker restarts!).
        if require_approval:
            decision = await ctx.wait_for_signal("promote", key="promote_gate")
            if not isinstance(decision, dict) or decision.get("approved") is not True:
                return {
                    "status": "promotion_denied",
                    "val_accuracy": trained["val_accuracy"],
                    "candidate_path": candidate_path,
                }

        # Step 4: Promote verified head to active production serving.
        async def _promote() -> dict[str, Any]:
            app = karu.require_app("train_classifier.promote")
            raw = await app.storage.disk(models_disk).get(candidate_path)
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != trained["sha256"]:
                raise RuntimeError("Candidate head SHA-256 mismatch during promotion.")
            head = PrototypeClassifier.from_json(raw.decode("utf-8"))
            await app.storage.disk(models_disk).put("head.json", raw)
            karu.services_of(ClassifierStore).set_active(head, actual_sha)
            return {"promoted": True, "sha256": actual_sha}

        await ctx.step("promote_head", _promote)

        return {
            "status": "promoted",
            "val_accuracy": trained["val_accuracy"],
            "num_classes": trained["num_classes"],
            "labels": trained["labels"],
            "sha256": trained["sha256"],
            "candidate_path": candidate_path,
        }
