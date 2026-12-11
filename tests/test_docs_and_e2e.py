"""Tests validating Phase 8 deployment configs, README completeness, and E2E smoke script."""

from pathlib import Path

import pytest
import yaml
from scripts.smoke_e2e import run_smoke_e2e

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prod_compose_and_caddy_config() -> None:
    """Single-VM production compose overlay defines Caddy HTTPS and loopback-bound services."""
    prod_compose = yaml.safe_load(
        (REPO_ROOT / "deploy" / "docker-compose.prod.yml").read_text(encoding="utf-8")
    )
    services = prod_compose["services"]
    assert "caddy" in services
    assert "80:80" in services["caddy"]["ports"]
    assert "443:443" in services["caddy"]["ports"]
    assert "127.0.0.1:3001:3000" in services["grafana"]["ports"]
    assert "127.0.0.1:5000:5000" in services["mlflow"]["ports"]

    caddyfile = (REPO_ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert "reverse_proxy api:8000" in caddyfile
    assert "reverse_proxy frontend:80" in caddyfile
    assert "Strict-Transport-Security" in caddyfile

    assert (REPO_ROOT / "docs" / "deployment.md").exists()


def test_readme_contains_required_sections() -> None:
    """README includes Mermaid diagram, setup, API contract, MLflow results, and roadmap."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in readme
    assert "Clean-Clone Setup" in readme
    assert "POST /predict" in readme
    assert "Results Table" in readme
    assert "affbab57563b45309775968c45542f31" in readme
    assert "a42e04c5295d48359dd3ef47c245dfe0" in readme
    assert "Known Limitations" in readme
    assert "Roadmap" in readme


def test_smoke_e2e_script_runs_cleanly() -> None:
    """scripts/smoke_e2e.py succeeds end-to-end when smoke ONNX weights are present."""
    smoke_onnx = REPO_ROOT / "models" / "smoke" / "best.onnx"
    full_onnx = REPO_ROOT / "models" / "best.onnx"
    if not smoke_onnx.exists() and not full_onnx.exists():
        pytest.skip("No local ONNX model available for E2E smoke test")

    result = run_smoke_e2e()
    assert result["status"] == "ok"
    assert isinstance(result["latency_ms"], float)
