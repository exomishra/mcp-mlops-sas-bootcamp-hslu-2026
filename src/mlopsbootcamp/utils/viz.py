"""Visualisation helpers for RAG pipeline experiments."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_latency_histogram(
    latencies: list[float],
    title: str = "Latency Distribution",
) -> plt.Figure:
    """Plot a histogram of latency values.

    Parameters
    ----------
    latencies:
        List of latency measurements in seconds.
    title:
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(latencies, bins="auto", edgecolor="black", alpha=0.7)
    ax.set_xlabel("Latency (s)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.axvline(np.median(latencies), color="red", linestyle="--", label=f"Median: {np.median(latencies):.3f}s")
    ax.axvline(np.mean(latencies), color="orange", linestyle="--", label=f"Mean: {np.mean(latencies):.3f}s")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_latency_comparison(
    sequential: list[float],
    concurrent: list[float],
) -> plt.Figure:
    """Plot side-by-side latency histograms for sequential vs concurrent runs.

    Parameters
    ----------
    sequential:
        Latency measurements from sequential execution.
    concurrent:
        Latency measurements from concurrent execution.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    axes[0].hist(sequential, bins="auto", edgecolor="black", alpha=0.7, color="steelblue")
    axes[0].set_title("Sequential")
    axes[0].set_xlabel("Latency (s)")
    axes[0].set_ylabel("Count")
    axes[0].axvline(np.median(sequential), color="red", linestyle="--", label=f"Median: {np.median(sequential):.3f}s")
    axes[0].legend()

    axes[1].hist(concurrent, bins="auto", edgecolor="black", alpha=0.7, color="coral")
    axes[1].set_title("Concurrent")
    axes[1].set_xlabel("Latency (s)")
    axes[1].axvline(np.median(concurrent), color="red", linestyle="--", label=f"Median: {np.median(concurrent):.3f}s")
    axes[1].legend()

    fig.suptitle("Latency Comparison: Sequential vs Concurrent", fontsize=14)
    fig.tight_layout()
    return fig


def plot_scores_histogram(
    scores: list[float],
    title: str = "Score Distribution",
) -> plt.Figure:
    """Plot a histogram of evaluation scores.

    Parameters
    ----------
    scores:
        List of evaluation scores (typically 0-1).
    title:
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(scores, bins=np.arange(0, 1.1, 0.1), edgecolor="black", alpha=0.7, color="mediumseagreen")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.axvline(np.mean(scores), color="red", linestyle="--", label=f"Mean: {np.mean(scores):.3f}")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_experiment_comparison(experiments: list[dict[str, Any]]) -> plt.Figure:
    """Bar chart comparing metrics across multiple MLflow experiments.

    Parameters
    ----------
    experiments:
        List of dicts, each with ``name`` (str) and ``metrics`` (dict of
        metric-name -> value).  Example::

            [
                {"name": "exp-A", "metrics": {"accuracy": 0.8, "latency_avg": 1.2}},
                {"name": "exp-B", "metrics": {"accuracy": 0.9, "latency_avg": 0.8}},
            ]

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    if not experiments:
        fig, ax = plt.subplots()
        ax.set_title("No experiments to compare")
        return fig

    names = [e["name"] for e in experiments]
    metric_keys = list(experiments[0]["metrics"].keys())
    n_metrics = len(metric_keys)
    x = np.arange(len(names))
    width = 0.8 / max(n_metrics, 1)

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 2), 6))

    for i, metric in enumerate(metric_keys):
        values = [e["metrics"].get(metric, 0) for e in experiments]
        ax.bar(x + i * width, values, width, label=metric)

    ax.set_xlabel("Experiment")
    ax.set_ylabel("Value")
    ax.set_title("Experiment Comparison")
    ax.set_xticks(x + width * (n_metrics - 1) / 2)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    return fig
