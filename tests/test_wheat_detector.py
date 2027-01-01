"""End-to-end hard-negative wheat classification & DINOv2 16x16 spatial localization test."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from karu.queue import Worker
from karu.testing import TestClient

from app.bootstrap import APP_ROOT, create_app
from app.ml.detector import render_overlay_png
from app.workflows.train_classifier import TrainClassifierWorkflow


def _b64_png(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _b64_jpg(data: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _write_html_report(
    report_path: Path,
    summary: dict[str, Any],
    per_source: dict[str, tuple[int, int]],
    visual_cards: list[dict[str, Any]],
) -> None:
    source_rows = "\n".join(
        f"<tr><td><code>{src}</code></td><td>{ok}/{tot}</td><td>{(ok / tot * 100):.1f}%</td></tr>"
        for src, (ok, tot) in sorted(per_source.items())
    )
    cards_html = "\n".join(
        f"""
        <div class="card {'ok' if c['ok'] else 'miss'}">
          <div class="card-head">
            <span class="badge {'wheat' if c['pred'] == 'wheat' else 'neg'}">{c['pred']}</span>
            <span class="meta">{c['source']} · conf {c['conf']:.3f} · coverage {c['coverage']:.1f}% · {c['boxes']} box(es)</span>
          </div>
          <div class="pair">
            <figure><img src="{c['orig_uri']}" alt="original"><figcaption>Original ({c['expected']})</figcaption></figure>
            <figure><img src="{c['overlay_uri']}" alt="heatmap"><figcaption>DINOv2 16×16 Heatmap + Boxes</figcaption></figure>
          </div>
        </div>
        """
        for c in visual_cards
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DINOv2-small Wheat Detector — Hard-Negative & Spatial Localization Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin: 0 0 8px; font-size: 22px; }}
  p.sub {{ margin: 0 0 20px; color: #94a3b8; font-size: 14px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .stat {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .stat .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: #94a3b8; }}
  .stat .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 520px; margin-bottom: 24px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #334155; font-size: 13px; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 12px; }}
  .card.miss {{ border-color: #ef4444; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; text-transform: uppercase; }}
  .badge.wheat {{ background: #f59e0b33; color: #fbbf24; border: 1px solid #f59e0b; }}
  .badge.neg {{ background: #10b98133; color: #34d399; border: 1px solid #10b981; }}
  .meta {{ font-size: 12px; color: #94a3b8; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  figure {{ margin: 0; }}
  figure img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 8px; display: block; }}
  figcaption {{ font-size: 11px; color: #94a3b8; margin-top: 4px; text-align: center; }}
</style>
</head>
<body>
  <h1>DINOv2-small Wheat Detector — Hard-Negative & Spatial Localization</h1>
  <p class="sub">Karu + <code>karu-contrib[ml]</code> + <code>karu.workflow</code> · Real Hugging Face photos (Global Wheat vs. Crop Weeds, Greenhouse Weeds, and Beans)</p>
  <div class="stats">
    <div class="stat"><div class="k">Unseen Test Acc</div><div class="v">{summary['test_acc']:.1%}</div></div>
    <div class="stat"><div class="k">Precision / Recall</div><div class="v">{summary['precision']:.0%} / {summary['recall']:.0%}</div></div>
    <div class="stat"><div class="k">Train (88 imgs)</div><div class="v">{summary['train_s']:.2f}s</div></div>
    <div class="stat"><div class="k">Approval Resume</div><div class="v">{summary['resume_ms']:.1f}ms</div></div>
    <div class="stat"><div class="k">Wheat Coverage</div><div class="v">{summary['avg_wheat_cov']:.1f}% vs {summary['avg_neg_cov']:.1f}%</div></div>
  </div>
  <table>
    <thead><tr><th>Dataset Source</th><th>Correct</th><th>Accuracy</th></tr></thead>
    <tbody>{source_rows}</tbody>
  </table>
  <div class="grid">{cards_html}</div>
</body>
</html>"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")


async def test_real_wheat_detector_hard_negatives_and_spatial_localization() -> None:
    onnx_path = APP_ROOT / "storage" / "models" / "dinov2-small-q8.onnx"
    manifest_path = APP_ROOT / "storage" / "datasets" / "wheat_dataset" / "manifest.json"
    if not onnx_path.is_file() or not manifest_path.is_file():
        pytest.skip("DINOv2 ONNX weights or wheat dataset not downloaded; see README Quickstart step 2")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    app = create_app(load_mode="eager", batch_size=4, batch_wait_ms=8.0, max_workers=2)
    async with TestClient(app) as client:
        ready = await client.get("/ready")
        ready.assert_status(200)
        assert ready.json()["checks"]["ml"] == "ok"

        t0 = time.perf_counter()
        async with client.scope():
            run_id = await app.workflows.start(
                TrainClassifierWorkflow,
                {
                    "train": manifest["train"],
                    "val": manifest["val"],
                    "require_approval": True,
                    "min_accuracy": 0.85,
                },
            )
        worker = Worker(app.queue, queues=("default",), stop_when_empty=True, log_jobs=False)
        await worker.run()
        train_s = time.perf_counter() - t0

        async with client.scope():
            waiting = await app.workflows.status(run_id)
        assert waiting is not None and waiting.status == "waiting"

        t_res = time.perf_counter()
        async with client.scope():
            await app.workflows.signal(run_id, "promote", {"approved": True})
        await worker.run()
        resume_ms = (time.perf_counter() - t_res) * 1000.0

        async with client.scope():
            done = await app.workflows.status(run_id)
        assert done is not None and done.status == "completed"
        assert done.result["status"] == "promoted"

        # Evaluate all 32 unseen test images via POST /api/detect (classification + 16x16 spatial localization!)
        test_items = manifest["test"]
        raw_images = [
            (APP_ROOT / "storage" / "datasets" / item["path"]).read_bytes() for item in test_items
        ]

        t_inf = time.perf_counter()
        responses = await asyncio.gather(
            *(client.post("/api/detect", content=raw) for raw in raw_images)
        )
        inf_ms = (time.perf_counter() - t_inf) * 1000.0

        tp = fp = tn = fn = 0
        per_source_ok: dict[str, int] = defaultdict(int)
        per_source_tot: dict[str, int] = defaultdict(int)
        wheat_covs: list[float] = []
        neg_covs: list[float] = []
        visual_cards: list[dict[str, Any]] = []
        picked_sources: dict[str, int] = defaultdict(int)

        print("\n--- Hard-Negative Wheat Detection & Spatial Localization (32 unseen HF photos) ---")
        for item, raw, res in zip(test_items, raw_images, responses, strict=True):
            res.assert_status(200)
            body = res.json()
            assert len(body["heatmap_16x16"]) == 16
            assert len(body["heatmap_16x16"][0]) == 16

            pred = body["label"]
            expected = item["label"]
            source = item.get("source", expected)
            conf = body["confidence"]
            cov = body["wheat_coverage_pct"]
            boxes = body["boxes"]

            per_source_tot[source] += 1
            is_ok = pred == expected
            if is_ok:
                per_source_ok[source] += 1
            if expected == "wheat":
                wheat_covs.append(cov)
                if pred == "wheat":
                    tp += 1
                else:
                    fn += 1
            else:
                neg_covs.append(cov)
                if pred == "wheat":
                    fp += 1
                else:
                    tn += 1

            # Pick 2 sample images from each source (8 cards total) for the visual HTML report
            if picked_sources[source] < 2:
                picked_sources[source] += 1
                overlay_png = render_overlay_png(raw, body["heatmap_16x16"], boxes)
                visual_cards.append(
                    {
                        "source": source,
                        "expected": expected,
                        "pred": pred,
                        "conf": conf,
                        "coverage": cov,
                        "boxes": len(boxes),
                        "ok": is_ok,
                        "orig_uri": _b64_jpg(raw),
                        "overlay_uri": _b64_png(overlay_png),
                    }
                )

        acc = (tp + tn) / len(test_items)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        avg_wheat_cov = sum(wheat_covs) / len(wheat_covs)
        avg_neg_cov = sum(neg_covs) / len(neg_covs)

        per_source = {src: (per_source_ok[src], per_source_tot[src]) for src in per_source_tot}
        for src, (ok, tot) in sorted(per_source.items()):
            print(f"  source={src:18s} {ok}/{tot} ({ok / tot:.1%})")
        print(
            f"Summary: train(88 real imgs)={train_s:.2f}s | approval_resume={resume_ms:.1f}ms | "
            f"val_acc={done.result['val_accuracy']:.1%} | test_acc={acc:.1%} "
            f"(TP={tp}, FP={fp}, TN={tn}, FN={fn}, P={precision:.1%}, R={recall:.1%}) | "
            f"avg_wheat_cov={avg_wheat_cov:.1f}% vs avg_neg_cov={avg_neg_cov:.1f}% | "
            f"32_concurrent_detect={inf_ms:.1f}ms"
        )

        report_env = os.environ.get("WHEAT_REPORT_PATH")
        if report_env:
            _write_html_report(
                Path(report_env),
                {
                    "test_acc": acc,
                    "precision": precision,
                    "recall": recall,
                    "train_s": train_s,
                    "resume_ms": resume_ms,
                    "avg_wheat_cov": avg_wheat_cov,
                    "avg_neg_cov": avg_neg_cov,
                },
                per_source,
                visual_cards,
            )

        assert acc >= 0.875
        assert avg_wheat_cov > avg_neg_cov + 20.0
