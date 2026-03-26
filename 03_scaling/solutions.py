"""
Solutions for Block 6: Scaling — FastAPI Serving & Latency
==========================================================

Reference implementations for all TASKs in
03_scaling/01_fastapi_serving.ipynb.

DO NOT look at these until you've tried implementing them yourself!
Use these to check your work or get unstuck.
"""

import time
import mlflow

from mlopsbootcamp.config import load_config
from mlopsbootcamp.serving.latency import send_sequential, send_concurrent, compute_latency_stats
from mlopsbootcamp.utils.mlflow_utils import init_experiment, log_latency_metrics

_config = load_config()


# ---------------------------------------------------------------------------
# TASK 1: handle_ask function (cell id: rcgxsw7w1o9)
# ---------------------------------------------------------------------------

def mock_pipeline(question: str) -> dict:
    """Simulates a slow RAG pipeline (stand-in for the real one)."""
    time.sleep(0.5)  # Simulate LLM latency
    return {"answer": f"Mock answer to: {question}", "context": ["chunk1", "chunk2"]}


def handle_ask(question: str) -> dict:
    """Simulate the /ask endpoint logic.

    Parameters
    ----------
    question : str
        The user's question.

    Returns
    -------
    dict
        With keys "answer", "context", "latency_ms".
    """
    start = time.perf_counter()
    result = mock_pipeline(question)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "answer": result["answer"],
        "context": result["context"],
        "latency_ms": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# TASK 2: send_sequential call (cell id: geci707ofcp)
# ---------------------------------------------------------------------------
# Replace the line in the notebook with:
#
#   seq_latencies = send_sequential(ASK_URL, eval_questions)


# ---------------------------------------------------------------------------
# TASK 3: send_concurrent call (cell id: c7tdfdfznad)
# ---------------------------------------------------------------------------
# Replace the line in the notebook with:
#
#   conc_latencies = send_concurrent(ASK_URL, eval_questions)


# ---------------------------------------------------------------------------
# TASK 4: MLflow logging (cell id: d4g8vmz1iys)
# ---------------------------------------------------------------------------
# Paste this into the notebook cell (inside the if-block):

def log_latency_to_mlflow(seq_latencies, conc_latencies, eval_questions):
    """Log sequential and concurrent latency metrics to MLflow."""
    init_experiment("rag-serving-latency", _config.mlflow.tracking_uri)

    # Log sequential metrics
    with mlflow.start_run(run_name="sequential"):
        mlflow.log_params({
            "mode": "sequential",
            "num_questions": len(eval_questions),
        })
        log_latency_metrics(seq_latencies)

    # Log concurrent metrics
    with mlflow.start_run(run_name="concurrent"):
        mlflow.log_params({
            "mode": "concurrent",
            "num_questions": len(eval_questions),
        })
        log_latency_metrics(conc_latencies)

    print("Latency metrics logged to MLflow.")
