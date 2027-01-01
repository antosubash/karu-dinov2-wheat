"""Upload local models (ONNX + head.json) and datasets into the configured Karu S3Disk."""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.bootstrap import APP_ROOT, build_storage_disks, s3_config_from_env


async def main() -> None:
    cfg = s3_config_from_env()
    if cfg is None:
        raise SystemExit("Set S3_BUCKET (and S3_ENDPOINT / S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY) first.")

    disks = build_storage_disks(s3=cfg, storage_root=APP_ROOT / "storage")
    for disk_name in ("models", "datasets"):
        local_dir = APP_ROOT / "storage" / disk_name
        if not local_dir.exists():
            continue
        disk = disks[disk_name]
        uploaded = 0
        for file_path in sorted(local_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(local_dir).as_posix()
            await disk.put(rel, file_path.read_bytes())
            uploaded += 1
        print(f"Synced {uploaded} files -> Karu S3Disk({disk_name!r}, bucket={cfg.bucket!r})")


if __name__ == "__main__":
    asyncio.run(main())
