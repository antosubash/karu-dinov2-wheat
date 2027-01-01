# Karu DINOv2 Wheat Detector & Active-Learning Labeller

A full-stack ML application built on [**Karu**](https://github.com/antosubash/karu), [`karu-contrib[ml]`](https://github.com/antosubash/karu-contrib), `karu.workflow`, and Karu `S3Disk` (`obstore`).

It uses a quantized **DINOv2-small ONNX** vision backbone (`Xenova/dinov2-small`, 24 MB int8) for:
- **Image classification** (`POST /api/classify`) using a pure-NumPy cosine-prototype head (zero pickle)
- **Zero-shot spatial localization** (`POST /api/detect`) via DINOv2's `16 × 16` patch tokens, producing heatmaps, connected-component bounding boxes, and wheat coverage percentages
- **Interactive active-learning image labeller** (`GET /labeller`) with `W`/`N`/`S` keyboard shortcuts, click-and-drag bounding-box drawing, DINOv2 heatmap overlay, **uncertainty-first queue sorting**, and one-click retraining via `TrainClassifierWorkflow`
- **Karu `S3Disk` storage** for everything (`models` and `datasets` prefixes — ONNX weights, candidate & promoted heads, dataset images, manifest, human labels, bounding boxes, and uploads)

## Active-Learning Results (Real Hugging Face Agricultural Dataset)

Evaluated on 32 unseen test photos across 4 real Hugging Face datasets (`global_wheat`, `crop_weed`, `greenhouse_weed`, `beans`) via [`scripts/eval_learning_loop.py`](scripts/eval_learning_loop.py):

| Round | Labeled Images | Uncertainty Sampler Picked | Unseen Test Accuracy | False Positives | `greenhouse_weed` Acc | Mean Cosine Margin |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Round 0** (cold seed) | 4 | 2 `global_wheat`, 2 `beans` | **87.5%** (28/32) | 4 | **0.0%** | `+0.4268` |
| **Round 1** (+4 active) | 8 | 2 `greenhouse_weed`, 2 `crop_weed` | **100.0%** (32/32) | **0** | **100.0%** | `+0.4256` |
| **Round 2** (+4 active) | 12 | 4 `greenhouse_weed` | **100.0%** (32/32) | 0 | 100.0% | **`+0.4590`** |
| **Round 3** (+8 active) | 20 | 6 `global_wheat`, 2 `beans` | **100.0%** (32/32) | 0 | 100.0% | **`+0.5059`** |

## Quickstart

### 1. Install dependencies
```bash
uv sync --dev
```

### 2. Download DINOv2-small ONNX & real Hugging Face wheat dataset
```bash
mkdir -p storage/models
curl -L https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model_quantized.onnx \
  -o storage/models/dinov2-small-q8.onnx

PYTHONPATH=. uv run python scripts/fetch_wheat_dataset.py
```

### 3. (Optional) Configure Karu S3 Storage (`S3Disk`)
Copy `.env.example` to `.env` and set your S3 / RustFS / MinIO / R2 credentials, then sync local models and datasets into S3:
```bash
cp .env.example .env
PYTHONPATH=. uv run python scripts/sync_to_s3.py
```
When `S3_BUCKET` is set, both `models` (`<prefix>/models`) and `datasets` (`<prefix>/datasets`) are backed by Karu `S3Disk`.

### 4. Run tests
```bash
PYTHONPATH=. uv run pytest -v
```

## API Endpoints

| Endpoint | Description |
| :--- | :--- |
| `GET /labeller` | Interactive dark-mode image labeller UI (`W`/`N`/`S`, drag boxes, heatmap toggle) |
| `GET /api/labeller/queue` | Active-learning queue sorted by lowest model confidence (highest uncertainty) |
| `GET /api/labeller/image?path=...` | Safe image serving with path-traversal protection and sandboxed CSP headers |
| `POST /api/labeller/upload` | Upload new image + automatic DINOv2 spatial suggestion |
| `POST /api/labeller/labels` | Validate & save human label (`wheat` / `not_wheat` / `skip`) and normalized bounding boxes |
| `POST /api/labeller/retrain` | Trigger durable `TrainClassifierWorkflow` (`202 Accepted` + `run_id`) |
| `POST /api/classify` | Classify image bytes with active prototype head |
| `POST /api/detect` | Spatial `16 × 16` wheat heatmap, coverage %, and connected-component bounding boxes |
| `GET /up`, `GET /ready` | Liveness and `karu-contrib[ml]` model readiness checks |
