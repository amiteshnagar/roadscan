"""Quality gate and MLflow Model Registry promotion for RoadScan."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException

from roadscan.config import REPO_ROOT, ParamsConfig, get_settings, load_params


@dataclass(frozen=True)
class GateDecision:
    """Result of evaluating a candidate model against the production quality gate."""

    passed: bool
    reason: str
    candidate_map50: float
    candidate_pothole_recall: float
    baseline_map50: float | None
    baseline_pothole_recall: float | None
    registered_version: str | None = None
    mlflow_run_id: str | None = None


def evaluate_quality_gate(
    candidate_metrics: dict[str, float],
    production_metrics: dict[str, float] | None,
    min_map50: float,
) -> tuple[bool, str]:
    """Apply the promotion rule: beat Production mAP@50 and do not regress pothole recall.

    When no Production model exists yet, require ``candidate_map50 >= min_map50``.
    """
    cand_map50 = float(candidate_metrics.get("map50", 0.0))
    cand_pothole_recall = float(candidate_metrics.get("class_D40_recall", 0.0))

    if cand_map50 < min_map50:
        return (
            False,
            f"Candidate mAP@50 ({cand_map50:.4f}) is below minimum threshold ({min_map50:.4f}).",
        )

    if production_metrics is None:
        return (
            True,
            f"No existing Production model; candidate mAP@50 ({cand_map50:.4f}) "
            f"meets minimum threshold ({min_map50:.4f}).",
        )

    prod_map50 = float(production_metrics.get("map50", 0.0))
    prod_pothole_recall = float(production_metrics.get("class_D40_recall", 0.0))

    if cand_map50 <= prod_map50:
        return (
            False,
            f"Candidate mAP@50 ({cand_map50:.4f}) does not beat current Production "
            f"mAP@50 ({prod_map50:.4f}).",
        )

    if cand_pothole_recall < prod_pothole_recall:
        return (
            False,
            f"Candidate pothole (D40) recall ({cand_pothole_recall:.4f}) regressed below "
            f"Production ({prod_pothole_recall:.4f}).",
        )

    return (
        True,
        f"Gate passed: mAP@50 improved ({prod_map50:.4f} -> {cand_map50:.4f}) and "
        f"pothole recall maintained/improved ({prod_pothole_recall:.4f} -> "
        f"{cand_pothole_recall:.4f}).",
    )


def get_production_metrics(
    client: mlflow.tracking.MlflowClient,
    model_name: str,
) -> dict[str, float] | None:
    """Fetch mAP@50 and pothole recall for the current Production model version."""
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except MlflowException:
        return None

    prod_versions = [v for v in versions if getattr(v, "current_stage", "") == "Production"]
    if not prod_versions:
        return None

    latest_prod = max(prod_versions, key=lambda v: int(v.version))
    if not latest_prod.run_id:
        return None

    run = client.get_run(latest_prod.run_id)
    run_metrics = run.data.metrics
    return {
        "map50": float(run_metrics.get("test_map50", run_metrics.get("map50", 0.0))),
        "class_D40_recall": float(
            run_metrics.get("test_class_D40_recall", run_metrics.get("class_D40_recall", 0.0))
        ),
    }


def promote_model_if_passed(
    params: ParamsConfig,
    candidate_metrics: dict[str, float],
    weights_path: Path,
    run_id: str | None = None,
    tracking_uri: str | None = None,
    min_map50_override: float | None = None,
) -> GateDecision:
    """Check quality gate and register/promote candidate model to MLflow Production."""
    settings = get_settings()
    resolved_uri = tracking_uri or settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    client = mlflow.tracking.MlflowClient(tracking_uri=resolved_uri)

    model_name = params.eval.registered_model_name
    min_map50 = params.eval.min_map50 if min_map50_override is None else min_map50_override

    prod_metrics = get_production_metrics(client=client, model_name=model_name)
    passed, reason = evaluate_quality_gate(
        candidate_metrics=candidate_metrics,
        production_metrics=prod_metrics,
        min_map50=min_map50,
    )

    cand_map50 = float(candidate_metrics.get("map50", 0.0))
    cand_pothole_recall = float(candidate_metrics.get("class_D40_recall", 0.0))
    base_map50 = prod_metrics["map50"] if prod_metrics is not None else None
    base_recall = prod_metrics["class_D40_recall"] if prod_metrics is not None else None

    if not passed:
        return GateDecision(
            passed=False,
            reason=reason,
            candidate_map50=cand_map50,
            candidate_pothole_recall=cand_pothole_recall,
            baseline_map50=base_map50,
            baseline_pothole_recall=base_recall,
            mlflow_run_id=run_id,
        )

    if not weights_path.exists():
        raise FileNotFoundError(f"Cannot register missing weights at {weights_path}")

    resolved_run_id = run_id
    if resolved_run_id is None:
        with mlflow.start_run(run_name="gate_promotion") as active_run:
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in candidate_metrics.items()})
            mlflow.log_artifact(str(weights_path), artifact_path="weights")
            resolved_run_id = active_run.info.run_id
    else:
        # Ensure metrics and weights exist on the referenced run
        existing_artifacts = [
            a.path for a in client.list_artifacts(resolved_run_id, path="weights")
        ]
        if not existing_artifacts:
            client.log_artifact(resolved_run_id, str(weights_path), artifact_path="weights")

    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(model_name)

    source_uri = f"runs:/{resolved_run_id}/weights/{weights_path.name}"
    mv = client.create_model_version(
        name=model_name,
        source=source_uri,
        run_id=resolved_run_id,
        description=reason,
    )
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Production",
        archive_existing_versions=True,
    )
    client.set_registered_model_alias(
        name=model_name,
        alias="production",
        version=mv.version,
    )

    return GateDecision(
        passed=True,
        reason=reason,
        candidate_map50=cand_map50,
        candidate_pothole_recall=cand_pothole_recall,
        baseline_map50=base_map50,
        baseline_pothole_recall=base_recall,
        registered_version=str(mv.version),
        mlflow_run_id=resolved_run_id,
    )


def main() -> None:
    """CLI entrypoint for evaluating the MLflow quality gate."""
    parser = argparse.ArgumentParser(description="Run MLflow promotion quality gate")
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=REPO_ROOT / "reports" / "eval_metrics.json",
        help="Path to evaluation metrics JSON produced by roadscan.evaluate",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Weights file to register if gate passes",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Existing MLflow run ID")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "gate_decision.json",
        help="Where to write gate decision JSON",
    )
    args = parser.parse_args()

    params = load_params()
    payload: dict[str, Any] = json.loads(args.metrics_file.read_text(encoding="utf-8"))
    flat_metrics: dict[str, float] = payload["flat_metrics"]
    weights = args.weights or Path(payload["weights"])
    run_id = args.run_id or payload.get("mlflow_run_id")

    decision = promote_model_if_passed(
        params=params,
        candidate_metrics=flat_metrics,
        weights_path=weights,
        run_id=run_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(asdict(decision), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(asdict(decision), indent=2))
    if not decision.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
