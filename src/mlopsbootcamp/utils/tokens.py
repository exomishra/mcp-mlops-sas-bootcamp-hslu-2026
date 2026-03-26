"""Lightweight token-counting utilities (no external tokenizer needed)."""

from __future__ import annotations

import re


def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Return an approximate token count for *text*.

    Uses a simple heuristic: split on whitespace and punctuation boundaries
    then estimate ~4 characters per token.  This is intentionally rough and
    avoids pulling in ``tiktoken`` or any other heavy dependency.

    Parameters
    ----------
    text:
        The input string to tokenise.
    model:
        Model name (accepted for API compatibility but not used by this
        heuristic implementation).

    Returns
    -------
    int
        Estimated number of tokens.
    """
    if not text:
        return 0

    # Split on whitespace and punctuation boundaries to get word-like pieces,
    # then apply the ~4 chars/token rule.
    tokens = re.findall(r"\S+", text)
    char_count = sum(len(t) for t in tokens)

    # Roughly 4 characters per token for English text
    return max(1, char_count // 4)
