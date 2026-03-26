"""Latency benchmarking helpers for the RAG serving endpoint.

Students call these functions from notebooks to measure how the API
performs under sequential and concurrent load, without needing to
manage async code themselves.
"""

from __future__ import annotations

import concurrent.futures
import statistics
import time
from typing import Any

import httpx


# ---------------------------------------------------------------------------
# Sequential benchmark
# ---------------------------------------------------------------------------

def send_sequential(url: str, questions: list[str]) -> list[float]:
    """Send questions one-by-one and return per-request latencies.

    Parameters
    ----------
    url:
        Full URL of the ``/ask`` endpoint, e.g.
        ``"http://localhost:8000/ask"``.
    questions:
        List of question strings to send.

    Returns
    -------
    list[float]
        Latency in **seconds** for each request.
    """
    latencies: list[float] = []
    with httpx.Client(timeout=120.0) as client:
        for q in questions:
            start = time.perf_counter()
            response = client.post(url, json={"question": q})
            elapsed = time.perf_counter() - start
            response.raise_for_status()
            latencies.append(round(elapsed, 4))
    return latencies


# ---------------------------------------------------------------------------
# Concurrent benchmark
# ---------------------------------------------------------------------------

def _send_one_thread(args: tuple) -> float:
    """Send a single request in its own thread. Reuses a shared connection pool."""
    url, question, client = args
    start = time.perf_counter()
    response = client.post(url, json={"question": question})
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    return round(elapsed, 4)


def send_concurrent(url: str, questions: list[str]) -> list[float]:
    """Send all questions concurrently and return per-request latencies.

    Uses a thread pool with a **shared** httpx.Client (single connection
    pool with keep-alive). This gives true concurrent I/O without
    async event loop conflicts in Jupyter.

    For an I/O-bound server (calling an external LLM API like Groq/OpenAI),
    concurrent requests should complete in roughly the time of the slowest
    single request — much faster than sequential.

    Parameters
    ----------
    url:
        Full URL of the ``/ask`` endpoint, e.g.
        ``"http://localhost:8000/ask"``.
    questions:
        List of question strings to send.

    Returns
    -------
    list[float]
        Latency in **seconds** for each request.
    """
    # Shared client with connection pooling — all threads reuse connections
    with httpx.Client(
        timeout=120.0,
        limits=httpx.Limits(max_connections=len(questions), max_keepalive_connections=len(questions)),
    ) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(questions)) as pool:
            args = [(url, q, client) for q in questions]
            results = list(pool.map(_send_one_thread, args))
    return results


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_latency_stats(latencies: list[float]) -> dict[str, float]:
    """Compute summary statistics for a list of latencies.

    Parameters
    ----------
    latencies:
        List of latency values (in seconds).

    Returns
    -------
    dict
        Keys: ``"p50"``, ``"p95"``, ``"avg"``, ``"min"``, ``"max"``
        — all in seconds, rounded to 4 decimal places.
    """
    if not latencies:
        return {"p50": 0.0, "p95": 0.0, "avg": 0.0, "min": 0.0, "max": 0.0}

    sorted_lat = sorted(latencies)
    n = len(sorted_lat)

    return {
        "p50": round(statistics.median(sorted_lat), 4),
        "p95": round(sorted_lat[int(n * 0.95)] if n > 1 else sorted_lat[0], 4),
        "avg": round(statistics.mean(sorted_lat), 4),
        "min": round(sorted_lat[0], 4),
        "max": round(sorted_lat[-1], 4),
    }
