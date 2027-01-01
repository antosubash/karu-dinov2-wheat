"""Fetch a 120-image public wheat vs. hard-negative crops/weeds dataset from Hugging Face."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2

DATASETS_DIR = Path(__file__).resolve().parent.parent / "storage" / "datasets" / "wheat_dataset"

WHEAT_SOURCE = ("yinsights8/global-wheat-detection-hf", "default", "train", "global_wheat", 60)
HARD_NEGATIVE_SOURCES = (
    ("Rishi210904/Crop_Weed_classification", "default", "train", "crop_weed", 20),
    ("Project-AgML/greenhouse_crop_weed_classification", "default", "train", "greenhouse_weed", 20),
    ("AI-Lab-Makerere/beans", "default", "train", "beans", 20),
)


async def _fetch_image_urls(
    client: httpx2.AsyncClient,
    dataset: str,
    config: str,
    split: str,
    source_tag: str,
    count: int,
) -> list[tuple[str, str]]:
    resp = await client.get(
        "https://datasets-server.huggingface.co/rows",
        params={"dataset": dataset, "config": config, "split": split, "offset": 0, "length": count},
    )
    resp.raise_for_status()
    payload = resp.json()
    urls: list[tuple[str, str]] = []
    for entry in payload.get("rows", []):
        row = entry.get("row", {})
        img = row.get("image")
        if isinstance(img, dict) and isinstance(img.get("src"), str):
            urls.append((img["src"], source_tag))
    return urls


async def _download_many(
    client: httpx2.AsyncClient,
    items: list[tuple[str, str]],
    label: str,
    split_counts: tuple[int, int, int],
) -> dict[str, list[dict[str, str]]]:
    n_train, n_val, n_test = split_counts
    # Interleave sources across train/val/test so every split contains all hard-negative sources
    splits: list[tuple[str, int]] = []
    total = n_train + n_val + n_test
    for idx in range(total):
        if idx % 15 < 8 and sum(1 for s, _ in splits if s == "train") < n_train:
            splits.append(("train", idx))
        elif idx % 15 < 11 and sum(1 for s, _ in splits if s == "val") < n_val:
            splits.append(("val", idx))
        elif sum(1 for s, _ in splits if s == "test") < n_test:
            splits.append(("test", idx))
        elif sum(1 for s, _ in splits if s == "train") < n_train:
            splits.append(("train", idx))
        else:
            splits.append(("val", idx))

    manifest: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    sem = asyncio.Semaphore(12)

    async def _one(split: str, idx: int, url: str, source_tag: str) -> None:
        rel = f"wheat_dataset/{split}/{label}_{source_tag}_{idx:02d}.jpg"
        dest = DATASETS_DIR.parent / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with sem:
            resp = await client.get(url, follow_redirects=True)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        manifest[split].append({"path": rel, "label": label, "source": source_tag})

    await asyncio.gather(
        *(
            _one(split, idx, url, tag)
            for (split, idx), (url, tag) in zip(splits, items, strict=False)
        )
    )
    for split in manifest:
        manifest[split].sort(key=lambda item: item["path"])
    return manifest


async def main() -> None:
    async with httpx2.AsyncClient(timeout=30.0) as client:
        wheat_items = await _fetch_image_urls(client, *WHEAT_SOURCE)
        neg_items: list[tuple[str, str]] = []
        for ds, cfg, split, tag, count in HARD_NEGATIVE_SOURCES:
            try:
                fetched = await _fetch_image_urls(client, ds, cfg, split, tag, count)
                print(f"Fetched {len(fetched)} URLs from {ds} ({tag})")
                neg_items.extend(fetched)
            except Exception as exc:
                print(f"Skipping {ds}: {exc}")

        n = min(len(wheat_items), len(neg_items), 60)
        # Split 32 train / 12 val / 16 test per class (120 images total)
        split_counts = (32, 12, 16) if n == 60 else (n // 2, n // 4, n - (n // 2) - (n // 4))
        wheat_manifest = await _download_many(client, wheat_items[:n], "wheat", split_counts)
        neg_manifest = await _download_many(client, neg_items[:n], "not_wheat", split_counts)

    combined: dict[str, Any] = {
        split: wheat_manifest[split] + neg_manifest[split]
        for split in ("train", "val", "test")
    }
    manifest_path = DATASETS_DIR / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(
        f"Downloaded {len(combined['train'])} train, {len(combined['val'])} val, "
        f"{len(combined['test'])} test images -> {manifest_path}"
    )


if __name__ == "__main__":
    asyncio.run(main())
