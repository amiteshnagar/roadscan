# RoadScan

End-to-end road damage detection system with a reproducible MLOps pipeline for detecting **D00** (longitudinal crack), **D10** (transverse crack), **D20** (alligator crack), and **D40** (pothole) on the RDD2022 dataset.

## Architecture

```mermaid
flowchart LR
    A[RDD2022 Figshare<br/>India + Japan] --> B[DVC Pipeline<br/>download -> prepare -> report]
    B --> C[YOLO Dataset<br/>18,212 images / 23,300 boxes]
    C --> D[YOLOv8n/s/m Training<br/>Colab GPU or CPU Smoke]
    D --> E[MLflow Tracking & Registry<br/>params, PR curves, weights]
    E --> F{Quality Gate<br/>mAP@50 &gt; Prod<br/>D40 recall &gt;= Prod}
    F -- Pass --> G[ONNX Export +<br/>20-Image PyTorch Parity]
    G --> H[FastAPI + ONNX Runtime<br/>/predict /health /metrics]
    H --> I[Nginx / HTML5 Canvas UI]
    H --> J[Prometheus + Grafana]
    H --> K[JSONL Metadata Logs<br/>no raw images by default]
    K --> L[Evidently Drift Report]
    K --> M[Low-Confidence Relabel Queue]
    N[Caddy HTTPS Proxy] --> I
    N --> H
```

## Target Classes (RDD2022)

| Code | Class ID | Label | Total Boxes (India + Japan) |
| --- | --- | --- | --- |
| `D00` | `0` | `longitudinal_crack` | 5,604 |
| `D10` | `1` | `transverse_crack` | 4,047 |
| `D20` | `2` | `alligator_crack` | 8,219 |
| `D40` | `3` | `pothole` | 5,430 |

## Dataset Summary (`reports/data_summary.json`)

- **Subsets:** `India` (7,706 images) + `Japan` (10,506 images) = **18,212 images** (`0` missing XMLs)
- **Empty-image ratio:** `38.92%` (`7,089` negative images preserved across splits)
- **Stratified Splits (seed `42`):** `train` = 12,748 | `val` = 2,732 | `test` = 2,732 | `smoke` = 50 (`35 / 7 / 8`)
- **Non-target labels filtered:** `D44` (5,057), `D50` (3,581), `D43` (793), `D01` (179), `D11` (45), `D0w0` (1)

## Clean-Clone Setup & Commands

### 1. Environment Setup (Python 3.11)

```bash
git clone <YOUR_REPO_URL> RoadScan
cd RoadScan
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[all]"
cp .env.example .env
```

### 2. Data Pipeline (DVC)

```bash
dvc repro
dvc metrics show
```

### 3. Training & MLflow Tracking

- **CPU Smoke Test (1 epoch, 50 images):**

```bash
python -m roadscan.train --smoke
```

- **Full GPU Run (Google Colab):** Open [notebooks/roadscan_colab_train.ipynb](notebooks/roadscan_colab_train.ipynb) on a GPU runtime, which pulls/reproduces the DVC dataset, trains `yolov8n.pt` / `yolov8s.pt` / `yolov8m.pt` driven by `params.yaml`, and logs parameters, per-class metrics, PR curves, and `best.pt` to MLflow.

### 4. Evaluation, Quality Gate & ONNX Export

```bash
# Smoke verification on local CPU smoke weights
python -m roadscan.evaluate --smoke
python -m roadscan.export_onnx --smoke --data-yaml data/processed/data.yaml --samples 20

# Full evaluation + MLflow Production promotion + ONNX export (after GPU run)
python -m roadscan.evaluate --weights models/best.pt
python -m roadscan.gate --metrics-file reports/eval_metrics.json
python -m roadscan.export_onnx --weights models/best.pt
```

### 5. Inference API & Frontend UI

```bash
# Local serving (set MODEL_PATH=models/smoke/best.onnx if using smoke weights)
uvicorn roadscan.api.app:app --host 0.0.0.0 --port 8000
# Open http://127.0.0.1:8000/
```

**Fixed API Contract:**

- `POST /predict` (`multipart/form-data` `file`):
  ```json
  {
    "detections": [
      {"class": "pothole", "code": "D40", "confidence": 0.94, "bbox": [10.0, 20.0, 120.0, 140.0]}
    ],
    "image": {"width": 720, "height": 720},
    "model_version": "v1.0.0",
    "latency_ms": 42.1
  }
  ```
- `GET /health` — liveness & model status
- `GET /model-info` — active model path, `imgsz`, thresholds, and class map
- `GET /metrics` — Prometheus exposition metrics (`roadscan_requests_total`, `roadscan_inference_latency_seconds`, `roadscan_detections_per_image`, `roadscan_detection_mean_confidence`)

### 6. Monitoring, Drift & Relabeling

```bash
# Generate Evidently drift report against training baseline
python -m roadscan.monitoring.drift --smoke --build-baseline

# Export low-confidence / zero-detection samples + YOLO pre-labels
python -m roadscan.monitoring.relabel_export --smoke
```

### 7. Docker Compose & Single-VM HTTPS Deployment

```bash
# Local full stack (API + MLflow + Frontend + Prometheus + Grafana)
docker compose up --build

# Single-VM production deployment with Caddy automatic HTTPS
docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --build
```

See [docs/deployment.md](docs/deployment.md) for VM firewall, Let's Encrypt domain setup, SSH tunneling for Grafana/MLflow, and zero-rebuild model updates.

### 8. Render Cloud Deployment (External ONNX Model Storage)

Model weights (`*.onnx`, `*.pt`, `models/`) are intentionally excluded from Git. On PaaS hosts such as Render, host the ONNX model externally (for example, as a **GitHub Release** asset, S3 object, or Hugging Face direct download URL) and download it during the **build command** via `roadscan.download_model`:

1. Upload `models/smoke/best.onnx` (1-epoch CPU smoke-test artifact) or your Colab-trained `models/best.onnx` (production artifact) to external storage and copy its direct download URL.
2. Configure Render using [render.yaml](render.yaml) or these service settings:
   - **Build Command:** `pip install --upgrade pip && pip install . && python -m roadscan.download_model`
   - **Start Command:** `uvicorn roadscan.api.app:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
3. Set Render Environment Variables:
   - `PYTHON_VERSION=3.11.9`
   - `MODEL_DOWNLOAD_URL=<direct-https-url-to-onnx-file>`
   - `MODEL_PATH=models/smoke/best.onnx` *(smoke artifact)* or `models/best.onnx` *(production artifact)*
   - `MODEL_VERSION=smoke-v0` *(smoke artifact)* or `v1.0.0` *(production artifact)*

> **Important:** `models/smoke/best.onnx` is a 1-epoch CPU smoke-test model intended only for pipeline and deployment verification. Replace `MODEL_DOWNLOAD_URL`, `MODEL_PATH`, and `MODEL_VERSION` once your full GPU model is trained and exported.

### 9. Linting, Tests & E2E Smoke Check

```bash
ruff check .
ruff format --check .
pytest -v
python scripts/smoke_e2e.py
```

## Results Table (From Logged MLflow Runs)

All values below come directly from `sqlite:///mlflow.db` (`experiment: roadscan-yolov8`) and `reports/smoke_onnx_parity.json`:

| Run Name | MLflow Run ID | Mode / Split | Variant | Epochs | mAP@50 | Pothole (`D40`) Recall | ONNX Parity (20 test imgs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `yolov8n_smoke` | `affbab57563b45309775968c45542f31` | CPU smoke (`val`, 7 imgs) | `yolov8n.pt` | 1 | 0.0000 | 0.0000 | — |
| `eval_smoke` | `a42e04c5295d48359dd3ef47c245dfe0` | CPU smoke (`test`, 8 imgs) | `yolov8n.pt` | 1 | 0.0000 | 0.0000 | `passed=true` (`max_abs_diff=0.001892`) |
| `yolov8n_full` | *Run Colab notebook* | Full GPU (`test`, 2,732 imgs) | `yolov8n.pt` | 50 | *Pending GPU run* | *Pending GPU run* | *Pending GPU run* |

> **Note:** Local verification intentionally used a 1-epoch CPU smoke run (`35` train / `7` val / `8` test images) per project constraints. Run [notebooks/roadscan_colab_train.ipynb](notebooks/roadscan_colab_train.ipynb) on GPU to populate full 50-epoch metrics and register the Production checkpoint.

## Known Limitations

- **Local CPU Hardware:** Full 50-epoch training across 12,748 images requires a CUDA GPU via Colab/Kaggle; local `models/smoke/best.onnx` is an uncalibrated 1-epoch smoke artifact.
- **DVC Local Remote:** `.dvc/config` points to a local `.dvc_store` directory by default; configure an S3/GCS/DagsHub remote for shared team or cloud CI pulls without re-downloading from Figshare.
- **Docker Verification Host:** Docker & Compose configurations are tested via CI (`ubuntu-latest`) and structural tests; local Windows host does not run a Docker daemon.
- **Privacy Default:** `SAVE_RAW_PREDICTION_IMAGES` defaults to `false`, so production log-based relabel export only copies images when raw capture is explicitly enabled or `--images-dir` is supplied.

## Roadmap

1. Execute 50-epoch GPU training runs in Colab for `yolov8n.pt`, `yolov8s.pt`, and `yolov8m.pt` and compare PR curves in MLflow.
2. Promote the winning model through `roadscan.gate` and export production `models/best.onnx`.
3. Configure a persistent cloud DVC remote (S3 / GCS / DagsHub) for automated CI/CD model training workflows.
4. Expand dataset coverage to the remaining RDD2022 subsets (`Czech`, `Norway`, `United_States`, `China_MotorBike`, `China_Drone`).
5. Automate scheduled Evidently drift checks and active-learning relabeling batches into CVAT/Label Studio.

## Dataset Citation & License

- **Dataset:** RDD2022 (Crowdsensing-based Road Damage Detection Challenge 2022), Figshare DOI: `10.6084/m9.figshare.21431547` (CC BY 4.0).
- **Reference:** Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024), *RDD2022: A multi-national image dataset for automatic road damage detection*.
