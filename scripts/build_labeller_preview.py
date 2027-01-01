"""Generate a self-contained interactive HTML labeller preview with real DINOv2 ONNX outputs."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import onnxruntime as ort
from PIL import Image

from app.ml.classifier import PrototypeClassifier
from app.ml.detector import localize_target
from app.ml.dinov2 import embed_with_patches_batch

import sys

APP_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (APP_ROOT / "wheat_labeller_preview.html")


def _encode_jpeg_data_uri(raw: bytes, max_width: int = 560) -> str:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def main() -> None:
    manifest = json.loads((APP_ROOT / "storage/datasets/wheat_dataset/manifest.json").read_text(encoding="utf-8"))
    head = PrototypeClassifier.from_json((APP_ROOT / "storage/models/head.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(
        str(APP_ROOT / "storage/models/dinov2-small-q8.onnx"),
        providers=["CPUExecutionProvider"],
    )

    # Pick 2 unseen test images from each of the 4 real Hugging Face sources
    selected: list[dict[str, Any]] = []
    per_source: dict[str, int] = {}
    for entry in manifest["test"]:
        src = entry.get("source", "unknown")
        if per_source.get(src, 0) < 2:
            per_source[src] = per_source.get(src, 0) + 1
            selected.append(entry)
        if len(selected) >= 8:
            break

    raw_images = [
        (APP_ROOT / "storage/datasets" / entry["path"]).read_bytes()
        for entry in selected
    ]
    from types import SimpleNamespace

    spatial_outputs = embed_with_patches_batch(SimpleNamespace(session=session), raw_images)

    items: list[dict[str, Any]] = []
    for entry, raw, feat in zip(selected, raw_images, spatial_outputs, strict=True):
        cls_out = head.predict(feat["cls"])
        loc = localize_target(feat["patches"], head, target_label="wheat")
        items.append(
            {
                "path": entry["path"],
                "source": entry.get("source", "test"),
                "ground_truth": entry["label"],
                "human_label": None,
                "boxes": [],
                "data_uri": _encode_jpeg_data_uri(raw),
                "ai": {
                    "label": cls_out["label"],
                    "confidence": cls_out["confidence"],
                    "wheat_coverage_pct": loc["wheat_coverage_pct"],
                    "boxes": loc["boxes"],
                    "heatmap": loc["heatmap_16x16"],
                },
            }
        )

    # Sort by uncertainty (lowest confidence first) so the hardest photos appear at the top
    items.sort(key=lambda it: (it["ai"]["confidence"], it["path"]))

    payload_json = json.dumps(items)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Karu DINOv2 Wheat Image Labeller — Interactive Preview</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --green: #10b981; --red: #f43f5e; --amber: #f59e0b; --blue: #38bdf8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh;
    display: flex; flex-direction: column; overflow: hidden;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 12px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }}
  .pill {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #1e3a5f; color: var(--blue); font-weight: 600; }}
  .stats {{ display: flex; gap: 14px; font-size: 13px; color: var(--muted); }}
  .stats b {{ color: var(--text); }}
  .header-actions {{ display: flex; gap: 8px; align-items: center; }}
  button {{
    border: 1px solid var(--border); background: var(--card); color: var(--text);
    padding: 7px 12px; border-radius: 8px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: all .15s;
  }}
  button:hover {{ border-color: var(--blue); }}
  button.primary {{ background: #0284c7; border-color: #0284c7; color: #fff; }}
  button.primary:hover {{ background: #0369a1; }}
  button.wheat {{ background: rgba(16,185,129,.18); border-color: var(--green); color: #6ee7b7; }}
  button.wheat:hover {{ background: rgba(16,185,129,.32); }}
  button.not-wheat {{ background: rgba(244,63,94,.18); border-color: var(--red); color: #fda4af; }}
  button.not-wheat:hover {{ background: rgba(244,63,94,.32); }}
  button.skip {{ background: rgba(245,158,11,.15); border-color: var(--amber); color: #fcd34d; }}
  button.skip:hover {{ background: rgba(245,158,11,.28); }}

  main {{ flex: 1; display: grid; grid-template-columns: 245px 1fr 290px; min-height: 0; }}
  aside {{ background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }}
  aside.right {{ border-right: none; border-left: 1px solid var(--border); padding: 14px; gap: 14px; overflow-y: auto; }}
  .filters {{ display: flex; gap: 5px; padding: 10px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
  .filters button {{ font-size: 11px; padding: 4px 8px; }}
  .filters button.active {{ background: var(--blue); color: #0f172a; border-color: var(--blue); }}
  .queue-list {{ flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 4px; }}
  .q-item {{
    padding: 8px 10px; border-radius: 8px; cursor: pointer; font-size: 12px;
    border: 1px solid transparent; display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }}
  .q-item:hover {{ background: var(--card); }}
  .q-item.active {{ background: #1e293b; border-color: var(--blue); }}
  .q-name {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }}
  .tag {{ font-size: 10px; padding: 2px 6px; border-radius: 999px; font-weight: 700; text-transform: uppercase; }}
  .tag.wheat {{ background: rgba(16,185,129,.2); color: #6ee7b7; }}
  .tag.not_wheat {{ background: rgba(244,63,94,.2); color: #fda4af; }}
  .tag.skip {{ background: rgba(245,158,11,.2); color: #fcd34d; }}
  .tag.none {{ background: #334155; color: var(--muted); }}

  .stage-wrap {{ display: flex; flex-direction: column; min-height: 0; background: #060a14; }}
  .stage-bar {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px; border-bottom: 1px solid var(--border); background: var(--panel);
    font-size: 12px; color: var(--muted);
  }}
  .canvas-area {{
    flex: 1; display: flex; align-items: center; justify-content: center;
    padding: 16px; position: relative; overflow: hidden;
  }}
  .img-box {{ position: relative; display: inline-block; max-width: 100%; max-height: 100%; user-select: none; }}
  .img-box img {{ display: block; max-width: 100%; max-height: calc(100vh - 210px); border-radius: 8px; }}
  .img-box canvas {{
    position: absolute; inset: 0; width: 100%; height: 100%;
    cursor: crosshair; border-radius: 8px;
  }}
  .action-bar {{
    display: flex; align-items: center; justify-content: center; gap: 10px;
    padding: 12px; background: var(--panel); border-top: 1px solid var(--border); flex-wrap: wrap;
  }}
  .kbd {{ font-size: 10px; opacity: .8; border: 1px solid currentColor; padding: 1px 5px; border-radius: 4px; margin-left: 5px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .card h3 {{ font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-bottom: 8px; }}
  .kv {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 6px; }}
  .box-row {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; padding: 5px 8px; background: #0f172a; border-radius: 6px; margin-bottom: 5px;
  }}
  .box-row button {{ padding: 2px 6px; font-size: 11px; }}
  #toast {{
    position: fixed; bottom: 18px; right: 18px; background: #0f172a; border: 1px solid var(--blue);
    color: var(--text); padding: 9px 14px; border-radius: 8px; font-size: 12px;
    opacity: 0; pointer-events: none; transition: opacity .2s; z-index: 50;
  }}
  #toast.show {{ opacity: 1; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Karu DINOv2 Wheat Labeller</span>
    <span class="pill">Sorted by: Uncertainty · 8 Real HF Test Photos</span>
  </div>
  <div class="stats" id="stats"></div>
  <div class="header-actions">
    <button onclick="exportLabels()">Export labels.json</button>
    <button class="primary" onclick="simulateRetrain()">Simulate Retrain</button>
  </div>
</header>

<main>
  <aside>
    <div class="filters" id="filters">
      <button class="active" data-filter="all">All</button>
      <button data-filter="unlabeled">Unlabeled</button>
      <button data-filter="wheat">Wheat</button>
      <button data-filter="not_wheat">Not Wheat</button>
      <button data-filter="skip">Skip</button>
    </div>
    <div class="queue-list" id="queueList"></div>
  </aside>

  <section class="stage-wrap">
    <div class="stage-bar">
      <span id="currentPath"></span>
      <div style="display:flex;gap:8px;align-items:center">
        <button id="heatmapBtn" onclick="toggleHeatmap()">Heatmap: ON <span class="kbd">H</span></button>
        <button onclick="acceptAiBoxes()">Accept AI Boxes</button>
        <button onclick="clearBoxes()">Clear Boxes</button>
      </div>
    </div>
    <div class="canvas-area">
      <div class="img-box">
        <img id="photo" alt="Dataset image">
        <canvas id="overlay"></canvas>
      </div>
    </div>
    <div class="action-bar">
      <button onclick="step(-1)">&larr; Prev</button>
      <button class="wheat" onclick="saveLabel('wheat')">Wheat <span class="kbd">W</span></button>
      <button class="not-wheat" onclick="saveLabel('not_wheat')">Not Wheat <span class="kbd">N</span></button>
      <button class="skip" onclick="saveLabel('skip')">Skip <span class="kbd">S</span></button>
      <button onclick="step(1)">Next &rarr;</button>
    </div>
  </section>

  <aside class="right">
    <div class="card">
      <h3>DINOv2-small ONNX Prediction</h3>
      <div id="aiPanel"></div>
    </div>
    <div class="card">
      <h3>Bounding Boxes (click &amp; drag)</h3>
      <div id="boxList" style="font-size:12px;color:var(--muted)">No boxes drawn yet.</div>
    </div>
    <div class="card">
      <h3>Shortcuts</h3>
      <div class="kv"><span>Label Wheat</span><b>W</b></div>
      <div class="kv"><span>Label Not Wheat</span><b>N</b></div>
      <div class="kv"><span>Skip Image</span><b>S</b></div>
      <div class="kv"><span>Toggle Heatmap</span><b>H</b></div>
      <div class="kv"><span>Delete Last Box</span><b>Backspace</b></div>
      <div class="kv"><span>Navigate</span><b>&larr; / &rarr;</b></div>
    </div>
  </aside>
</main>
<div id="toast"></div>

<script>
const ITEMS = {payload_json};
let filtered = [...ITEMS];
let activeIdx = 0;
let currentFilter = 'all';
let showHeatmap = true;
let dragStart = null;
let dragCurr = null;

const photo = document.getElementById('photo');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');

function toast(msg) {{
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2800);
}}

function updateStats() {{
  const total = ITEMS.length;
  const labeled = ITEMS.filter(i => i.human_label).length;
  const wheat = ITEMS.filter(i => i.human_label === 'wheat').length;
  const notWheat = ITEMS.filter(i => i.human_label === 'not_wheat').length;
  document.getElementById('stats').innerHTML =
    `Total <b>${{total}}</b> · Labeled <b>${{labeled}}</b> · Unlabeled <b>${{total - labeled}}</b> · Wheat <b style="color:var(--green)">${{wheat}}</b> · Not Wheat <b style="color:var(--red)">${{notWheat}}</b>`;
}}

function applyFilter(filter, keepPath = null) {{
  currentFilter = filter;
  document.querySelectorAll('#filters button').forEach(b => b.classList.toggle('active', b.dataset.filter === filter));
  filtered = ITEMS.filter(it => {{
    if (filter === 'all') return true;
    if (filter === 'unlabeled') return !it.human_label;
    return it.human_label === filter;
  }});
  filtered.sort((a, b) => {{
    const al = a.human_label ? 1 : 0, bl = b.human_label ? 1 : 0;
    if (al !== bl) return al - bl;
    return a.ai.confidence - b.ai.confidence;
  }});
  if (keepPath) {{
    const idx = filtered.findIndex(i => i.path === keepPath);
    activeIdx = idx >= 0 ? idx : 0;
  }} else if (activeIdx >= filtered.length) {{
    activeIdx = Math.max(0, filtered.length - 1);
  }}
  updateStats();
  renderQueue();
  if (filtered.length) loadItem(activeIdx);
}}

function renderQueue() {{
  const el = document.getElementById('queueList');
  el.innerHTML = filtered.map((it, i) => {{
    const lbl = it.human_label || 'none';
    const shortName = `${{it.source}} · ${{it.path.split('/').pop()}}`;
    let badge = `<span class="tag ${{lbl}}">${{it.human_label || 'new'}}</span>`;
    if (!it.human_label) {{
      const pct = Math.round(it.ai.confidence * 100);
      badge = `<span class="tag ${{pct < 85 ? 'skip' : 'none'}}" title="AI confidence (${{it.ai.label}})">${{pct}}%</span>`;
    }}
    return `<div class="q-item ${{i === activeIdx ? 'active' : ''}}" onclick="loadItem(${{i}})">
      <span class="q-name" title="${{it.path}}">${{shortName}}</span>
      ${{badge}}
    </div>`;
  }}).join('');
}}

function loadItem(idx) {{
  if (idx < 0 || idx >= filtered.length) return;
  activeIdx = idx;
  const item = filtered[idx];
  document.getElementById('currentPath').textContent = `${{item.path}}  (${{item.source}})`;
  const ai = item.ai;
  document.getElementById('aiPanel').innerHTML = `
    <div class="kv"><span>Prediction</span><b style="color:${{ai.label === 'wheat' ? 'var(--green)' : 'var(--red)'}}">${{ai.label}}</b></div>
    <div class="kv"><span>Confidence</span><b>${{(ai.confidence * 100).toFixed(1)}}%</b></div>
    <div class="kv"><span>Wheat Coverage</span><b>${{ai.wheat_coverage_pct}}%</b></div>
    <div class="kv"><span>AI Boxes</span><b>${{ai.boxes.length}}</b></div>
    <div class="kv"><span>Dataset Source</span><b>${{item.source}}</b></div>
  `;
  photo.src = item.data_uri;
  renderQueue();
  renderBoxList();
}}

photo.onload = () => {{
  canvas.width = photo.clientWidth;
  canvas.height = photo.clientHeight;
  redraw();
}};
window.addEventListener('resize', () => {{
  if (photo.clientWidth) {{
    canvas.width = photo.clientWidth;
    canvas.height = photo.clientHeight;
    redraw();
  }}
}});

function redraw() {{
  const item = filtered[activeIdx];
  if (!item) return;
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (showHeatmap && item.ai.heatmap) {{
    const grid = item.ai.heatmap;
    const rows = grid.length, cols = grid[0].length;
    const cw = w / cols, ch = h / rows;
    for (let r = 0; r < rows; r++) {{
      for (let c = 0; c < cols; c++) {{
        const v = grid[r][c];
        if (v > 0.35) {{
          ctx.fillStyle = `rgba(16, 185, 129, ${{(v - 0.25) * 0.6}})`;
          ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
        }}
      }}
    }}
  }}

  // Dashed AI boxes as subtle guide
  for (const b of item.ai.boxes) {{
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    ctx.strokeRect(b.x1 * w, b.y1 * h, (b.x2 - b.x1) * w, (b.y2 - b.y1) * h);
    ctx.setLineDash([]);
  }}

  // Human-drawn / accepted boxes
  for (const b of item.boxes) {{
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(b.x1 * w, b.y1 * h, (b.x2 - b.x1) * w, (b.y2 - b.y1) * h);
    ctx.fillStyle = 'rgba(16, 185, 129, 0.16)';
    ctx.fillRect(b.x1 * w, b.y1 * h, (b.x2 - b.x1) * w, (b.y2 - b.y1) * h);
    ctx.fillStyle = '#10b981';
    ctx.fillRect(b.x1 * w, Math.max(0, b.y1 * h - 18), 54, 18);
    ctx.fillStyle = '#04120c';
    ctx.font = 'bold 11px sans-serif';
    ctx.fillText(b.label || 'wheat', b.x1 * w + 5, Math.max(13, b.y1 * h - 5));
  }}

  if (dragStart && dragCurr) {{
    const x = Math.min(dragStart.x, dragCurr.x) * w;
    const y = Math.min(dragStart.y, dragCurr.y) * h;
    ctx.strokeStyle = '#38bdf8';
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, Math.abs(dragCurr.x - dragStart.x) * w, Math.abs(dragCurr.y - dragStart.y) * h);
    ctx.setLineDash([]);
  }}
}}

function normPt(e) {{
  const r = canvas.getBoundingClientRect();
  return {{
    x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
    y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
  }};
}}
canvas.addEventListener('mousedown', e => {{ dragStart = normPt(e); dragCurr = dragStart; }});
canvas.addEventListener('mousemove', e => {{ if (dragStart) {{ dragCurr = normPt(e); redraw(); }} }});
window.addEventListener('mouseup', () => {{
  if (!dragStart || !dragCurr) return;
  const item = filtered[activeIdx];
  const x1 = Math.min(dragStart.x, dragCurr.x), x2 = Math.max(dragStart.x, dragCurr.x);
  const y1 = Math.min(dragStart.y, dragCurr.y), y2 = Math.max(dragStart.y, dragCurr.y);
  dragStart = null; dragCurr = null;
  if (item && x2 - x1 > 0.02 && y2 - y1 > 0.02) {{
    item.boxes.push({{x1: +x1.toFixed(4), y1: +y1.toFixed(4), x2: +x2.toFixed(4), y2: +y2.toFixed(4), label: 'wheat'}});
    renderBoxList();
  }}
  redraw();
}});

function renderBoxList() {{
  const item = filtered[activeIdx];
  const el = document.getElementById('boxList');
  if (!item || !item.boxes.length) {{ el.innerHTML = 'No human boxes yet. Drag on image or click "Accept AI Boxes".'; return; }}
  el.innerHTML = item.boxes.map((b, i) => `
    <div class="box-row">
      <span>#${{i+1}} [${{b.x1.toFixed(2)}}, ${{b.y1.toFixed(2)}} &rarr; ${{b.x2.toFixed(2)}}, ${{b.y2.toFixed(2)}}]</span>
      <button onclick="removeBox(${{i}})">&times;</button>
    </div>`).join('');
}}
function removeBox(i) {{ filtered[activeIdx].boxes.splice(i, 1); renderBoxList(); redraw(); }}
function clearBoxes() {{ filtered[activeIdx].boxes = []; renderBoxList(); redraw(); }}
function acceptAiBoxes() {{
  const item = filtered[activeIdx];
  item.boxes = item.ai.boxes.map(b => ({{x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2, label: 'wheat'}}));
  renderBoxList(); redraw();
  toast(`Adopted ${{item.boxes.length}} DINOv2 boxes`);
}}
function toggleHeatmap() {{
  showHeatmap = !showHeatmap;
  document.getElementById('heatmapBtn').innerHTML = `Heatmap: ${{showHeatmap ? 'ON' : 'OFF'}} <span class="kbd">H</span>`;
  redraw();
}}
function saveLabel(label) {{
  const item = filtered[activeIdx];
  if (!item) return;
  item.human_label = label;
  if (label === 'not_wheat') item.boxes = [];
  toast(`Saved "${{label}}" for ${{item.path.split('/').pop()}}`);
  const nextPath = filtered[activeIdx + 1] ? filtered[activeIdx + 1].path : item.path;
  applyFilter(currentFilter, nextPath);
}}
function step(delta) {{
  const next = activeIdx + delta;
  if (next >= 0 && next < filtered.length) loadItem(next);
}}
function exportLabels() {{
  const out = {{}};
  for (const it of ITEMS) {{
    if (it.human_label) out[it.path] = {{path: it.path, label: it.human_label, boxes: it.boxes}};
  }}
  const blob = new Blob([JSON.stringify(out, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'labels.json';
  a.click();
  toast(`Exported ${{Object.keys(out).length}} labels to labels.json`);
}}
function simulateRetrain() {{
  const w = ITEMS.filter(i => i.human_label === 'wheat').length;
  const nw = ITEMS.filter(i => i.human_label === 'not_wheat').length;
  if (!w || !nw) {{ toast('Label at least 1 Wheat and 1 Not Wheat image first.'); return; }}
  toast(`Ready for POST /api/labeller/retrain (${{w}} wheat + ${{nw}} not_wheat)`);
}}

document.querySelectorAll('#filters button').forEach(b => b.addEventListener('click', () => applyFilter(b.dataset.filter)));
window.addEventListener('keydown', e => {{
  const k = e.key.toLowerCase();
  if (k === 'w') saveLabel('wheat');
  else if (k === 'n') saveLabel('not_wheat');
  else if (k === 's') saveLabel('skip');
  else if (k === 'h') toggleHeatmap();
  else if (e.key === 'ArrowRight') step(1);
  else if (e.key === 'ArrowLeft') step(-1);
  else if (e.key === 'Backspace' && filtered[activeIdx]?.boxes.length) removeBox(filtered[activeIdx].boxes.length - 1);
}});

applyFilter('all');
</script>
</body>
</html>
"""
    ARTIFACT_OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {ARTIFACT_OUT} ({len(html) / 1024:.1f} KiB) with {len(items)} real HF test images.")


if __name__ == "__main__":
    main()
