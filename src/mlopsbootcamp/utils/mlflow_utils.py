"""Helper functions for MLflow logging in RAG experiments."""

from __future__ import annotations

import os
import statistics
from typing import Any

import mlflow

from mlopsbootcamp.config import PROJECT_ROOT


def init_experiment(experiment_name: str, tracking_uri: str) -> str:
    """Set up MLflow tracking and create/get the experiment.

    Parameters
    ----------
    experiment_name:
        Name of the MLflow experiment.
    tracking_uri:
        MLflow tracking URI (local path or remote server URL).

    Returns
    -------
    str
        The experiment ID.
    """
    mlflow.set_tracking_uri(tracking_uri)

    # Enable OpenAI auto-tracing (captures all LLM calls via OpenAI SDK)
    try:
        mlflow.openai.autolog()
    except Exception:
        pass  # Tracing is optional — don't fail if it's not available

    # Set artifact root to project root so artifacts don't scatter
    artifact_root = os.path.join(PROJECT_ROOT, "mlruns_artifacts")

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            experiment_name,
            artifact_location=artifact_root,
        )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_name)
    return experiment_id


def log_rag_experiment(
    params: dict[str, Any],
    metrics: dict[str, float],
    artifacts: dict[str, str] | None = None,
) -> str:
    """Log a full RAG experiment run to MLflow.

    Parameters
    ----------
    params:
        Dictionary of hyper-parameters / config values to log.
    metrics:
        Dictionary of metric name -> value pairs.
    artifacts:
        Optional mapping of artifact name -> local file path.  Each file
        is uploaded as an MLflow artifact.

    Returns
    -------
    str
        The MLflow run ID.
    """
    # Use the active run if one exists, otherwise start a new one
    active = mlflow.active_run()
    if active:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifacts:
            for _name, path in artifacts.items():
                mlflow.log_artifact(path)
        return active.info.run_id
    else:
        with mlflow.start_run() as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if artifacts:
                for _name, path in artifacts.items():
                    mlflow.log_artifact(path)
            return run.info.run_id


def log_latency_metrics(latencies: list[float]) -> dict[str, float]:
    """Compute and log latency percentile metrics to the active MLflow run.

    If no active run exists the metrics are computed but only returned (not
    logged).

    Parameters
    ----------
    latencies:
        List of latency measurements in seconds.

    Returns
    -------
    dict
        Dictionary with keys ``latency_avg``, ``latency_p50``, and
        ``latency_p95``.
    """
    if not latencies:
        return {"latency_avg": 0.0, "latency_p50": 0.0, "latency_p95": 0.0}

    sorted_lats = sorted(latencies)
    avg = statistics.mean(sorted_lats)
    p50 = statistics.median(sorted_lats)

    # P95 via nearest-rank
    idx_95 = int(len(sorted_lats) * 0.95) - 1
    idx_95 = max(0, min(idx_95, len(sorted_lats) - 1))
    p95 = sorted_lats[idx_95]

    metrics = {
        "latency_avg": round(avg, 4),
        "latency_p50": round(p50, 4),
        "latency_p95": round(p95, 4),
    }

    # Log to active run if one exists
    if mlflow.active_run() is not None:
        mlflow.log_metrics(metrics)

    return metrics
