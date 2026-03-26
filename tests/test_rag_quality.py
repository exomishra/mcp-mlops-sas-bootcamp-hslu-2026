"""Quality gate tests for the RAG pipeline.

These tests run as part of the pre-commit hook. If any test fails,
the commit is blocked -- preventing bad changes from being checked in.
"""
import json
from pathlib import Path

import pytest

from mlopsbootcamp.config import load_config
from mlopsbootcamp.rag import RAGPipeline
from mlopsbootcamp.eval import compute_keyword_match, compute_answer_similarity

# ---------------------------------------------------------------------------
# Fixtures (shared setup)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline():
    """Create and return a configured RAG pipeline."""
    config = load_config()
    return RAGPipeline(config)

@pytest.fixture(scope="module")
def eval_questions():
    """Load the evaluation questions."""
    eval_path = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"
    with open(eval_path) as f:
        return json.load(f)

# ---------------------------------------------------------------------------
# Thresholds — set low to match current pipeline reality.
# Students: raise these as you improve the pipeline!
# ---------------------------------------------------------------------------

RELEVANCE_THRESHOLD = 0.1
SIMILARITY_THRESHOLD = 0.05
REGRESSION_THRESHOLD = 0.05

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_retrieval_relevance(pipeline, eval_questions):
    """Retrieved chunks must contain expected keywords."""
    # TASK: Implement this test (copy your implementation from the notebook)
    pass

def test_answer_quality(pipeline, eval_questions):
    """Generated answers must be similar to expected answers."""
    # TASK: Implement this test (copy your implementation from the notebook)
    pass

def test_regression_guard(pipeline, eval_questions):
    """Overall pipeline quality must stay above the regression threshold."""
    # TASK: Implement this test (copy your implementation from the notebook)
    pass
