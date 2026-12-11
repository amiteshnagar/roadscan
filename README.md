# RoadScan

End-to-end road damage detection system powered by YOLOv8, ONNX Runtime, FastAPI, MLflow, DVC, Prometheus, Grafana, and Evidently.

## Target Classes (RDD2022)

| Code | Class ID | Description |
| --- | --- | --- |
| `D00` | `0` | Longitudinal crack |
| `D10` | `1` | Transverse crack |
| `D20` | `2` | Alligator crack |
| `D40` | `3` | Pothole |

## Stack

- **Language:** Python 3.11
- **Modeling & Inference:** Ultralytics YOLOv8, PyTorch, ONNX Runtime
- **Data & Experiments:** DVC, MLflow
- **Serving & UI:** FastAPI, Uvicorn, HTML/CSS/JS (`frontend/index.html`)
- **Monitoring & Drift:** Prometheus, Grafana, Evidently
- **Tooling & CI/CD:** Ruff, Pytest, pre-commit, Pydantic Settings, Docker, GitHub Actions

## Project Setup (Phase 0)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env
```

### Linting & Tests

```bash
ruff check .
ruff format --check .
pytest -v
```
