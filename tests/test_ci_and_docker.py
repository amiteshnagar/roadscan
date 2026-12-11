"""Tests validating multi-stage Docker, Compose, CI/CD workflows, and slim imports."""

import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_multistage_docker_and_compose_configs() -> None:
    """Multi-stage Dockerfile, .dockerignore, nginx.conf, and compose stack are valid."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.count("FROM python:3.11-slim") == 2
    assert "AS builder" in dockerfile
    assert "AS runtime" in dockerfile
    assert "roadscan.api.app:app" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "data/" in dockerignore
    assert ".venv/" in dockerignore

    nginx_conf = (REPO_ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_pass http://api:8000" in nginx_conf

    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"api", "mlflow", "frontend"}.issubset(services.keys())
    assert "8000:8000" in services["api"]["ports"]
    assert "5000:5000" in services["mlflow"]["ports"]
    assert "3000:80" in services["frontend"]["ports"]


def test_github_actions_workflows() -> None:
    """CI and manual train+gate workflows parse cleanly and contain required jobs."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "lint-and-test" in ci["jobs"]
    assert "build-and-push" in ci["jobs"]
    assert "push: true" in ci_path.read_text(encoding="utf-8")

    steps_text = "\n".join(
        step.get("run", "") for job in ci["jobs"].values() for step in job.get("steps", [])
    )
    assert "ruff check ." in steps_text
    assert "pytest -v" in steps_text

    train_path = REPO_ROOT / ".github" / "workflows" / "train-and-gate.yml"
    train_wf = yaml.safe_load(train_path.read_text(encoding="utf-8"))
    # PyYAML parses bare `on:` key as True if unquoted, or "on" string
    on_block = train_wf.get("on", train_wf.get(True, {}))
    assert "workflow_dispatch" in on_block
    train_text = train_path.read_text(encoding="utf-8")
    assert "roadscan.train" in train_text
    assert "roadscan.evaluate" in train_text
    assert "roadscan.gate" in train_text
    assert "roadscan.export_onnx" in train_text


def test_api_runtime_does_not_import_heavy_ml_libs() -> None:
    """Importing the serving app must not pull in torch or ultralytics."""
    code = (
        "import sys; "
        "import roadscan.api.app; "
        "assert 'torch' not in sys.modules, 'torch imported by API'; "
        "assert 'ultralytics' not in sys.modules, 'ultralytics imported by API'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
