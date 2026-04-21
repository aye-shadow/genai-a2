"""
Assignment 2 - Question 1: Flask Web Interface for CycleGAN
============================================================
Provides a user-friendly UI to:
  • Upload an image (or capture from webcam)
  • Auto-detect whether it is a sketch or a real face
  • Translate it to the other domain using the trained CycleGAN

Run:
    python q1_flask_app.py

Then open http://localhost:5000 in your browser.
"""

import io
import os
import base64

import torch
from flask import Flask, render_template_string, request, jsonify
from PIL import Image

from q1_cyclegan import load_generators, translate_image, cfg

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = Flask(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load generators once at startup
CHECKPOINT = os.path.join(cfg.checkpoint_dir, "latest.pth")
if os.path.exists(CHECKPOINT):
    G_AB, G_BA = load_generators(CHECKPOINT, device=DEVICE)
    print(f"Loaded checkpoint: {CHECKPOINT}")
else:
    G_AB = G_BA = None
    print("WARNING: No checkpoint found. Train the model first.")


# ─────────────────────────────────────────────
# HTML template (single-file for portability)
# ─────────────────────────────────────────────

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>CycleGAN – Face ↔ Sketch</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; color: #333; }
    header { background: #1a1a2e; color: #fff; padding: 1.2rem 2rem; }
    header h1 { font-size: 1.6rem; }
    header p  { font-size: 0.9rem; opacity: 0.7; margin-top: 0.3rem; }
    .container { max-width: 900px; margin: 2rem auto; padding: 0 1rem; }
    .card { background: #fff; border-radius: 12px; padding: 2rem;
            box-shadow: 0 2px 12px rgba(0,0,0,.08); margin-bottom: 1.5rem; }
    .card h2 { margin-bottom: 1rem; font-size: 1.1rem; color: #1a1a2e; }
    .upload-area { border: 2px dashed #aaa; border-radius: 8px; padding: 2rem;
                   text-align: center; cursor: pointer; transition: border-color .2s; }
    .upload-area:hover { border-color: #4a90e2; }
    input[type=file] { display: none; }
    .btn { display: inline-block; padding: .7rem 1.8rem; border: none;
           border-radius: 8px; cursor: pointer; font-size: 1rem;
           background: #4a90e2; color: #fff; transition: background .2s; }
    .btn:hover { background: #357abd; }
    .btn:disabled { background: #aaa; cursor: not-allowed; }
    .preview-row { display: flex; gap: 1.5rem; flex-wrap: wrap; margin-top: 1rem; }
    .preview-box { flex: 1; min-width: 200px; text-align: center; }
    .preview-box img { max-width: 100%; border-radius: 8px;
                       border: 1px solid #ddd; }
    .preview-box p { margin-top: .5rem; font-size: .85rem; color: #666; }
    .badge { display: inline-block; padding: .3rem .8rem; border-radius: 20px;
             font-size: .8rem; font-weight: 600; margin-top: .5rem; }
    .badge-face   { background: #d4edda; color: #155724; }
    .badge-sketch { background: #cce5ff; color: #004085; }
    #webcam-section video, #webcam-section canvas { border-radius: 8px; }
    .spinner { display: none; margin: 1rem auto; width: 40px; height: 40px;
               border: 4px solid #ddd; border-top-color: #4a90e2;
               border-radius: 50%; animation: spin .8s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error { color: #c0392b; margin-top: .5rem; font-size: .9rem; }
  </style>
</head>
<body>
<header>
  <h1>CycleGAN – Face ↔ Sketch Translator</h1>
  <p>Upload a real face or a sketch. The model auto-detects the type and translates it.</p>
</header>

<div class="container">

  <!-- Upload card -->
  <div class="card">
    <h2>📁 Upload Image</h2>
    <div class="upload-area" id="drop-zone" onclick="document.getElementById('file-input').click()">
      <p>Click or drag &amp; drop an image here</p>
      <p style="font-size:.8rem;color:#999;margin-top:.4rem">JPG / PNG / WEBP</p>
    </div>
    <input type="file" id="file-input" accept="image/*" onchange="handleFile(this.files[0])"/>
  </div>

  <!-- Webcam card -->
  <div class="card" id="webcam-section">
    <h2>📷 Live Camera</h2>
    <button class="btn" onclick="startCamera()" id="cam-btn">Start Camera</button>
    <button class="btn" onclick="captureFrame()" id="cap-btn" style="display:none;margin-left:.5rem">
      Capture &amp; Translate
    </button>
    <div style="margin-top:1rem">
      <video id="video" width="320" height="240" autoplay style="display:none"></video>
      <canvas id="canvas" width="320" height="240" style="display:none"></canvas>
    </div>
  </div>

  <!-- Result card -->
  <div class="card" id="result-card" style="display:none">
    <h2>🖼️ Translation Result</h2>
    <div class="spinner" id="spinner"></div>
    <div class="preview-row" id="preview-row"></div>
    <p class="error" id="error-msg"></p>
  </div>

</div>

<script>
// ── Drag-and-drop ──────────────────────────────────────────────────────────
const dropZone = document.getElementById('drop-zone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.style.borderColor='#4a90e2'; });
dropZone.addEventListener('dragleave', () => { dropZone.style.borderColor='#aaa'; });
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.style.borderColor = '#aaa';
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});

// ── File upload ────────────────────────────────────────────────────────────
function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => translate(e.target.result);
  reader.readAsDataURL(file);
}

// ── Webcam ─────────────────────────────────────────────────────────────────
let stream = null;
async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: true });
  const video = document.getElementById('video');
  video.srcObject = stream;
  video.style.display = 'block';
  document.getElementById('cam-btn').style.display = 'none';
  document.getElementById('cap-btn').style.display = 'inline-block';
}

function captureFrame() {
  const video  = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  translate(canvas.toDataURL('image/jpeg'));
}

// ── Send to backend ────────────────────────────────────────────────────────
async function translate(dataUrl) {
  document.getElementById('result-card').style.display = 'block';
  document.getElementById('spinner').style.display     = 'block';
  document.getElementById('preview-row').innerHTML     = '';
  document.getElementById('error-msg').textContent     = '';

  try {
    const resp = await fetch('/translate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl })
    });
    const data = await resp.json();
    document.getElementById('spinner').style.display = 'none';

    if (data.error) {
      document.getElementById('error-msg').textContent = data.error;
      return;
    }

    const badgeClass = data.direction.includes('Sketch') && data.direction.includes('Real')
      ? 'badge-sketch' : 'badge-face';

    document.getElementById('preview-row').innerHTML = `
      <div class="preview-box">
        <img src="${dataUrl}" alt="Input"/>
        <p>Input</p>
      </div>
      <div class="preview-box">
        <img src="data:image/png;base64,${data.output}" alt="Output"/>
        <p>Output</p>
        <span class="badge ${badgeClass}">${data.direction}</span>
      </div>`;
  } catch (err) {
    document.getElementById('spinner').style.display = 'none';
    document.getElementById('error-msg').textContent = 'Server error: ' + err.message;
  }
}
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/translate", methods=["POST"])
def translate():
    """
    Accepts a base64-encoded image, runs CycleGAN inference,
    and returns the translated image as base64 + direction label.
    """
    if G_AB is None or G_BA is None:
        return jsonify({"error": "Model not loaded. Train the model first."}), 503

    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided."}), 400

    try:
        # Decode base64 data URL  (e.g. "data:image/jpeg;base64,/9j/...")
        header, encoded = data["image"].split(",", 1)
        img_bytes = base64.b64decode(encoded)
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Run translation
        out_img, direction = translate_image(pil_img, G_AB, G_BA, device=DEVICE)

        # Encode output as base64 PNG
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        out_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return jsonify({"output": out_b64, "direction": direction})

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
