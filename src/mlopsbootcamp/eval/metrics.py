"""Evaluation metrics for RAG pipeline quality assessment.

Provides lightweight, dependency-free metrics that students can use to
measure retrieval and generation quality in their experiments.
"""

from __future__ import annotations

import re
from typing import Any


def compute_keyword_match(
    retrieved_chunks: list[str],
    expected_keywords: list[str],
) -> float:
    """Fraction of expected keywords found in the retrieved text.

    Each keyword is matched case-insensitively as a whole word against
    the concatenated retrieved chunks.

    Parameters
    ----------
    retrieved_chunks:
        List of text chunks returned by the retriever.
    expected_keywords:
        Keywords that should appear in the retrieved context.

    Returns
    -------
    float
        A score in [0.0, 1.0] representing the fraction of expected
        keywords that were found.
    """
    if not expected_keywords:
        return 1.0

    combined_text = " ".join(retrieved_chunks).lower()
    found = sum(
        1
        for kw in expected_keywords
        if kw.lower() in combined_text
    )
    return found / len(expected_keywords)


def compute_answer_similarity(answer: str, expected_answer: str) -> float:
    """Word-overlap (Jaccard) similarity between two answers.

    Both strings are lowercased and split into word tokens before
    computing the Jaccard index: ``|intersection| / |union|``.

    Parameters
    ----------
    answer:
        The generated answer.
    expected_answer:
        The reference / gold answer.

    Returns
    -------
    float
        Jaccard similarity in [0.0, 1.0].
    """
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower()))

    tokens_a = _tokenize(answer)
    tokens_b = _tokenize(expected_answer)

    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def _tokenize(text: str) -> list[str]:
    """Lowercase and split into word tokens."""
    return re.findall(r"\w+", text.lower())


def compute_rouge_l(answer: str, expected: str) -> dict[str, float]:
    """Compute ROUGE-L (longest common subsequence) precision, recall, and F1.

    Parameters
    ----------
    answer:
        The generated answer.
    expected:
        The reference / gold answer.

    Returns
    -------
    dict
        Keys: ``precision``, ``recall``, ``f1``.
    """
    gen_tokens = _tokenize(answer)
    ref_tokens = _tokenize(expected)

    if not gen_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Compute LCS length using dynamic programming
    m, n = len(ref_tokens), len(gen_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == gen_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    precision = lcs_len / len(gen_tokens) if gen_tokens else 0.0
    recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_token_precision_recall_f1(answer: str, expected: str) -> dict[str, float]:
    """Compute token-level precision, recall, and F1 between answer and expected.

    Parameters
    ----------
    answer:
        The generated answer.
    expected:
        The reference / gold answer.

    Returns
    -------
    dict
        Keys: ``precision``, ``recall``, ``f1``.
    """
    gen_tokens = set(_tokenize(answer))
    ref_tokens = set(_tokenize(expected))

    if not gen_tokens and not ref_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not gen_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    common = gen_tokens & ref_tokens
    precision = len(common) / len(gen_tokens)
    recall = len(common) / len(ref_tokens)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_answer_metrics(answer: str, expected: str) -> dict[str, float]:
    """Compute all answer quality metrics: containment, ROUGE-L, token P/R/F1.

    Parameters
    ----------
    answer:
        The generated answer.
    expected:
        The reference / gold answer.

    Returns
    -------
    dict
        Keys: ``exact_match``, ``rouge_l_precision``, ``rouge_l_recall``,
        ``rouge_l_f1``, ``token_precision``, ``token_recall``, ``token_f1``.
    """
    # Exact containment (binary)
    exact = 1.0 if expected.lower() in (answer or "").lower() else 0.0

    # ROUGE-L
    rouge = compute_rouge_l(answer or "", expected)

    # Token-level P/R/F1
    token_prf = compute_token_precision_recall_f1(answer or "", expected)

    return {
        "exact_match": exact,
        "rouge_l_precision": rouge["precision"],
        "rouge_l_recall": rouge["recall"],
        "rouge_l_f1": rouge["f1"],
        "token_precision": token_prf["precision"],
        "token_recall": token_prf["recall"],
        "token_f1": token_prf["f1"],
    }


def compute_aggregate_score(results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-question evaluation results into summary statistics.

    Each element in *results* is expected to contain at least:

    - ``"relevance"`` (int or float, 1-5 scale)
    - ``"faithfulness"`` (int or float, 1-5 scale)

    Parameters
    ----------
    results:
        A list of per-question result dicts, typically produced by
        :class:`~mlopsbootcamp.eval.judge.LLMJudge`.

    Returns
    -------
    dict
        A dict with keys ``"mean_relevance"``, ``"mean_faithfulness"``,
        and ``"overall_score"`` (the average of the two means,
        normalised to [0, 1]).
    """
    if not results:
        return {
            "mean_relevance": 0.0,
            "mean_faithfulness": 0.0,
            "overall_score": 0.0,
        }

    relevance_scores = [
        float(r["relevance"]) for r in results if "relevance" in r
    ]
    faithfulness_scores = [
        float(r["faithfulness"]) for r in results if "faithfulness" in r
    ]

    mean_rel = (
        sum(relevance_scores) / len(relevance_scores)
        if relevance_scores
        else 0.0
    )
    mean_faith = (
        sum(faithfulness_scores) / len(faithfulness_scores)
        if faithfulness_scores
        else 0.0
    )

    # Normalise from 1-5 scale to 0-1
    overall = (mean_rel + mean_faith) / 2.0 / 5.0

    return {
        "mean_relevance": round(mean_rel, 4),
        "mean_faithfulness": round(mean_faith, 4),
        "overall_score": round(overall, 4),
    }
