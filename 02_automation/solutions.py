"""
Solutions for Block 4: Automation — Quality Gates
==================================================

Reference implementations for the three pytest tests students implement
in 02_automation/01_quality_gates.ipynb.

DO NOT look at these until you've tried implementing them yourself!
Use these to check your work or get unstuck.
"""

import json
from pathlib import Path

import pytest

from mlopsbootcamp.config import load_config
from mlopsbootcamp.eval.metrics import compute_keyword_match, compute_answer_similarity, compute_answer_metrics
from mlopsbootcamp.rag import RAGPipeline
from mlopsbootcamp.utils.mlflow_utils import init_experiment, log_rag_experiment


# ---------------------------------------------------------------------------
# Fixtures (shared setup for all tests)
# ---------------------------------------------------------------------------

CONFIG = load_config()

# Works in both notebooks (no __file__) and standalone scripts
try:
    EVAL_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"
except NameError:
    # Running in a notebook — use relative path from notebook directory
    EVAL_PATH = Path("../data/eval_questions.json")


def _load_eval_questions():
    with open(EVAL_PATH) as f:
        return json.load(f)


def _get_pipeline():
    """Get a RAG pipeline with documents already indexed."""
    pipeline = RAGPipeline(CONFIG)

    # Check if collection exists — if not, index documents first
    try:
        pipeline.vector_store._client.get_collection(CONFIG.retrieval.collection_name)
    except Exception:
        # Collection doesn't exist — need to index documents
        parsed_path = EVAL_PATH.parent / "parsed_documents.json"
        if parsed_path.exists():
            with open(parsed_path) as f:
                all_docs = json.load(f)
            # Use the same document as the reproducibility notebook
            documents = [d["text"] for d in all_docs if d["filename"] == "PEPSICO_2022_10K.pdf"]
            if documents:
                print(f"Indexing {len(documents)} document(s) into Qdrant...")
                pipeline.index_documents(documents)
                print("Done.")
            else:
                raise RuntimeError(
                    "No parsed documents found. Run 00_setup/prepare_data.ipynb first."
                )
        else:
            raise RuntimeError(
                f"Parsed documents not found at {parsed_path}. "
                "Run 00_setup/prepare_data.ipynb first."
            )
    return pipeline


# ---------------------------------------------------------------------------
# Solution 1: Retrieval Relevance
# ---------------------------------------------------------------------------

RELEVANCE_THRESHOLD = 0.1  # Passes with current pipeline — students can raise this as they improve


def test_retrieval_relevance():
    """Test that retrieved chunks contain expected keywords for each eval question.

    How it works:
    - For each question, we query the pipeline and get the retrieved chunks
    - We check if the chunks contain keywords from the expected answer
    - We use simple word overlap as a proxy for relevance
    - The test passes if the average relevance score is above the threshold
    """
    pipeline = _get_pipeline()
    eval_questions = _load_eval_questions()

    scores = []
    for q in eval_questions:
        result = pipeline.query(q["question"])

        # Extract text from retrieved chunks
        chunk_texts = [c["text"] for c in result["contexts"]]

        # Use words from the expected answer as keywords
        expected = q.get("answer", "")
        if not expected:
            continue

        # Simple keyword extraction: split expected answer into words
        keywords = [w for w in expected.lower().split() if len(w) > 3]
        if not keywords:
            continue

        score = compute_keyword_match(chunk_texts, keywords)
        scores.append(score)

    avg_score = sum(scores) / len(scores) if scores else 0.0
    assert avg_score >= RELEVANCE_THRESHOLD, (
        f"Average retrieval relevance {avg_score:.4f} is below threshold {RELEVANCE_THRESHOLD}"
    )


# ---------------------------------------------------------------------------
# Solution 2: Answer Quality
# ---------------------------------------------------------------------------

SIMILARITY_THRESHOLD = 0.05  # Passes with current pipeline — students can raise this as they improve


def test_answer_quality():
    """Test that generated answers are similar to expected answers.

    How it works:
    - For each question, we get the pipeline's answer
    - We compute Jaccard word-overlap similarity with the expected answer
    - The test passes if the average similarity is above the threshold
    """
    pipeline = _get_pipeline()
    eval_questions = _load_eval_questions()

    scores = []
    for q in eval_questions:
        expected = q.get("answer", "")
        if not expected:
            continue

        result = pipeline.query(q["question"])
        answer = result["answer"] or ""

        similarity = compute_answer_similarity(answer, expected)
        scores.append(similarity)

    avg_score = sum(scores) / len(scores) if scores else 0.0
    assert avg_score >= SIMILARITY_THRESHOLD, (
        f"Average answer similarity {avg_score:.4f} is below threshold {SIMILARITY_THRESHOLD}"
    )


# ---------------------------------------------------------------------------
# Solution 3: Regression Guard
# ---------------------------------------------------------------------------

REGRESSION_THRESHOLD = 0.05  # Passes with current pipeline — students can raise this as they improve


def test_regression_guard():
    """Test that overall pipeline quality stays above the regression threshold.

    How it works:
    - Run the full evaluation pipeline (all questions)
    - Check that the average ROUGE-L F1 score is above the threshold
    - Log the results to MLflow so we can track quality over time
    - This is the gate that catches broad quality drops
    """
    pipeline = _get_pipeline()
    eval_questions = _load_eval_questions()

    # Initialize MLflow for logging
    init_experiment(CONFIG.mlflow.experiment_name, CONFIG.mlflow.tracking_uri)

    # Run full evaluation
    results = pipeline.evaluate(eval_questions)

    avg_score = results["rouge_l_f1"]

    assert avg_score >= REGRESSION_THRESHOLD, (
        f"Average ROUGE-L F1 {avg_score:.4f} is below regression threshold {REGRESSION_THRESHOLD}. "
        f"Check what changed — a recent modification may have degraded quality."
    )
