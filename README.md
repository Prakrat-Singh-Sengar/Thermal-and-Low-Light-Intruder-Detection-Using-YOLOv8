# YOLOv8 Real-Time Thermal & Low-Light Intruder Detection

Real-time computer vision surveillance pipeline targeting **~91% mAP@0.5** and **<=120 ms end-to-end latency** on an **NVIDIA RTX 3050 6GB** laptop GPU, with **Google Colab Free** checkpoint-resumable training for a curated **40k thermal & low-light dataset** and **asynchronous Gemini API** incident verification.

## Architecture

1. **Threaded Video Ingestion (`src/intruder_cv/pipeline/ingestion.py`)**
   - Dedicated capture threads for RTSP, webcam, or video files using a small bounded queue (`queue_size=2`) that drops stale frames when inference lags, preventing buffer lag buildup.
2. **Low-Light & Thermal Preprocessing (`src/intruder_cv/pipeline/preprocess.py`)**
   - Letterbox resize (`640x640`), Y-channel auto-gamma LUT for dark scenes, and CLAHE contrast normalization (`<5 ms` per frame).
3. **YOLOv8 + ByteTrack + ROI Intrusion (`detector.py`, `intrusion.py`)**
   - Supports `.pt` (FP16 CUDA), `.onnx` (ONNX Runtime GPU), and `.engine` (TensorRT FP16) with polygonal ROI zone checking and per-track alert cooldowns.
4. **Async Gemini Incident Verifier (`alerts/gemini_verifier.py`)**
   - Runs in a background queue completely outside the 120 ms frame loop so cloud API latency never stalls real-time video inference.
5. **Dataset Curation & Auto-Labeling (`data/converters.py`, `data/curate.py`, `data/auto_label.py`)**
   - Unifies Pascal VOC XML (LLVIP), COCO JSON (FLIR ADAS), ExDark TXT, and KAIST/custom YOLO annotations into class `0: intruder`, deduplicates consecutive video frames with 64-bit dHash, and produces stratified `train/val/test` splits.

---

## Local Setup (Windows + RTX 3050 6GB)

> **Important:** PyTorch CUDA and ONNX Runtime GPU require **Python 3.10–3.12** (Python 3.15 is not yet supported by PyTorch binary wheels). Create a Python 3.11 or 3.12 virtual environment before installing dependencies.

```powershell
# 1. Create a Python 3.11 venv (uv auto-downloads Python 3.11 if needed)
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA 12.4 for RTX 3050
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install project & dependencies
uv pip install -e ".[dev]"

# 4. Configure Gemini API key (optional; pipeline runs locally without it)
copy .env.example .env
```

---

## Step 1: Curate the 40k Thermal & Low-Light Dataset

Place downloaded free datasets under `data/raw/`:
- `data/raw/llvip/` (`Annotations/*.xml`, `infrared/{train,test}/*.jpg`)
- `data/raw/flir/` (FLIR ADAS Thermal COCO JSON + thermal images)
- `data/raw/exdark/` (`images/`, `annotations/`)
- `data/raw/kaist_yolo/` and `data/raw/custom/` (optional YOLO-formatted images + labels)

Optionally pseudo-label your own unlabeled night/thermal clips:
```powershell
python scripts/auto_label_videos.py --videos path/to/raw_clips --out data/raw/custom
```

Then unify, deduplicate, and split into `data/processed/unified_40k`:
```powershell
python scripts/prepare_dataset.py --max-images 40000 --hamming-thresh 4
```

---

## Step 2: Train on Google Colab Free (with Resume Safety)

1. Upload `data/processed/unified_40k` to Google Drive under `MyDrive/thermal-intruder-yolo/unified_40k`.
2. Open `notebooks/train_colab_yolov8.ipynb` in Google Colab (T4 GPU runtime).
3. Training saves `last.pt` to Google Drive after every epoch (`save_period=1`). If Colab disconnects, simply re-run the training cell — it automatically resumes from `last.pt`.
4. Download the exported `best.pt` / `best.onnx` into `models/`.

If you have `best.pt` locally and want TensorRT/ONNX export on your RTX 3050:
```powershell
python scripts/export_model.py --weights models/best.pt --format onnx --half
```

---

## Step 3: Benchmark Latency & Launch Live Dashboard

Benchmark end-to-end latency against the 120 ms budget:
```powershell
python scripts/benchmark_latency.py --weights yolov8n.pt --frames 100
```

Start the FastAPI live surveillance server + dashboard (`http://127.0.0.1:8000`):
```powershell
python scripts/run_surveillance.py --source 0 --weights yolov8n.pt
# Or with a night/thermal video file or RTSP stream:
python scripts/run_surveillance.py --source path/to/night_test.mp4 --weights models/best.onnx
```

---

## Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```
