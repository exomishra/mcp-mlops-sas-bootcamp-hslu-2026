"""LLM-as-a-Judge evaluation for RAG answers.

Uses an LLMClient (or any object that exposes ``chat_json``) to have
a language model score or compare generated answers.
"""

from __future__ import annotations

from typing import Any, Protocol


# ---------------------------------------------------------------------------
# Typing helper — any object with a chat_json method works
# ---------------------------------------------------------------------------

class _LLMClient(Protocol):
    """Structural type for the LLM client dependency."""

    def chat_json(self, messages: list[dict[str, Any]]) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SCORING_SYSTEM_PROMPT = (
    "You are a strict but fair evaluator of question-answering systems. "
    "You will be given a question, the context that was retrieved, and the "
    "answer that the system generated. Your job is to rate the answer on "
    "two criteria:\n\n"
    "1. **Relevance** (1-5): How relevant is the answer to the question? "
    "A score of 5 means the answer directly and completely addresses the "
    "question. A score of 1 means the answer is completely off-topic.\n\n"
    "2. **Faithfulness** (1-5): How faithful is the answer to the provided "
    "context? A score of 5 means every claim in the answer is supported by "
    "the context. A score of 1 means the answer fabricates information not "
    "in the context.\n\n"
    "Respond ONLY with a JSON object in this exact format:\n"
    '{"relevance": <int>, "faithfulness": <int>, "reasoning": "<brief explanation>"}'
)

_SCORING_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Retrieved Context:\n{context}\n\n"
    "Generated Answer:\n{answer}"
)

_PAIRWISE_SYSTEM_PROMPT = (
    "You are a careful evaluator comparing two answers to the same question. "
    "Decide which answer is better overall, considering accuracy, "
    "completeness, and clarity.\n\n"
    "Respond ONLY with a JSON object in this exact format:\n"
    '{"winner": "A" or "B", "reasoning": "<brief explanation>"}'
)

_PAIRWISE_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Answer A:\n{answer_a}\n\n"
    "Answer B:\n{answer_b}"
)


# ---------------------------------------------------------------------------
# LLMJudge
# ---------------------------------------------------------------------------

class LLMJudge:
    """Use a language model to evaluate RAG-generated answers.

    Parameters
    ----------
    llm_client:
        An object that exposes a ``chat_json`` method (e.g.
        :class:`~mlopsbootcamp.utils.llm.LLMClient`).
    criteria:
        Optional list of criteria names.  Currently unused but reserved
        for future customisation of scoring prompts.
    """

    def __init__(
        self,
        llm_client: _LLMClient,
        criteria: list[str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.criteria = criteria or ["relevance", "faithfulness"]

    # ------------------------------------------------------------------
    # Single-answer scoring
    # ------------------------------------------------------------------

    def score_answer(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> dict[str, Any]:
        """Score a single answer for relevance and faithfulness.

        Parameters
        ----------
        question:
            The user question.
        context:
            The concatenated retrieved context that was fed to the LLM.
        answer:
            The generated answer to evaluate.

        Returns
        -------
        dict
            ``{"relevance": int, "faithfulness": int, "reasoning": str}``
        """
        messages = [
            {"role": "system", "content": _SCORING_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _SCORING_USER_TEMPLATE.format(
                    question=question,
                    context=context,
                    answer=answer,
                ),
            },
        ]
        result = self.llm_client.chat_json(messages)
        return _normalise_score(result)

    # ------------------------------------------------------------------
    # Pairwise comparison
    # ------------------------------------------------------------------

    def pairwise_compare(
        self,
        question: str,
        answer_a: str,
        answer_b: str,
    ) -> dict[str, Any]:
        """Compare two answers and pick a winner.

        Parameters
        ----------
        question:
            The user question.
        answer_a:
            First candidate answer.
        answer_b:
            Second candidate answer.

        Returns
        -------
        dict
            ``{"winner": "A" | "B", "reasoning": str}``
        """
        messages = [
            {"role": "system", "content": _PAIRWISE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _PAIRWISE_USER_TEMPLATE.format(
                    question=question,
                    answer_a=answer_a,
                    answer_b=answer_b,
                ),
            },
        ]
        result = self.llm_client.chat_json(messages)
        return _normalise_pairwise(result)

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_batch(
        self,
        eval_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Run :meth:`score_answer` on every item in a batch.

        Each dict in *eval_results* must contain at least:

        - ``"question"`` (str)
        - ``"context"`` (str)
        - ``"answer"`` (str)

        The method returns a new list where each element is the original
        dict augmented with ``"relevance"``, ``"faithfulness"``, and
        ``"reasoning"`` keys.

        Parameters
        ----------
        eval_results:
            List of dicts, one per evaluation example.

        Returns
        -------
        list[dict]
            The input dicts enriched with judge scores.
        """
        scored: list[dict[str, Any]] = []
        for item in eval_results:
            score = self.score_answer(
                question=item["question"],
                context=item["context"],
                answer=item["answer"],
            )
            scored.append({**item, **score})
        return scored


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise_score(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure the score dict has the expected keys and types."""
    return {
        "relevance": int(result.get("relevance", 1)),
        "faithfulness": int(result.get("faithfulness", 1)),
        "reasoning": str(result.get("reasoning", "")),
    }


def _normalise_pairwise(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure the pairwise dict has the expected keys and types."""
    winner = str(result.get("winner", "A")).upper()
    if winner not in ("A", "B"):
        winner = "A"
    return {
        "winner": winner,
        "reasoning": str(result.get("reasoning", "")),
    }
