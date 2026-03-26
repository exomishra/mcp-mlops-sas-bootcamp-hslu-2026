"""
Solutions for Block 6: Assistant — Context Management
======================================================

Reference implementations for all TASKs in
06_assistant/01_context_management.ipynb.

DO NOT look at these until you've tried implementing them yourself!
Use these to check your work or get unstuck.

NOTE: These functions use count_tokens() from mlopsbootcamp.utils.tokens.
When pasting into the notebook, that import is already available.
"""

from mlopsbootcamp.utils.tokens import count_tokens


# ---------------------------------------------------------------------------
# TASK 1: build_context_naive (cell id: d31fwkbtfy)
# ---------------------------------------------------------------------------

def build_context_naive(system_prompt, messages, docs, token_budget):
    """Build context with a naive strategy: system + all messages + docs, truncate.

    Parameters
    ----------
    system_prompt : str
        The system prompt (always included).
    messages : list[dict]
        Conversation history (list of {"role": ..., "content": ...}).
    docs : list[str]
        Retrieved documents to include as context.
    token_budget : int
        Maximum total tokens allowed.

    Returns
    -------
    list[dict]
        Message list ready to send to the LLM.
    """
    result = [{"role": "system", "content": system_prompt}]
    tokens_used = count_tokens(system_prompt)

    # Add all conversation messages
    for msg in messages:
        msg_tokens = count_tokens(msg["content"])
        if tokens_used + msg_tokens > token_budget:
            break
        result.append(msg)
        tokens_used += msg_tokens

    # Add documents that fit within remaining budget
    docs_that_fit = []
    for doc in docs:
        doc_tokens = count_tokens(doc)
        # Reserve some space for the "Context documents:\n\n" prefix
        if tokens_used + doc_tokens + 10 > token_budget:
            break
        docs_that_fit.append(doc)
        tokens_used += doc_tokens

    if docs_that_fit:
        docs_text = "Context documents:\n\n" + "\n\n".join(docs_that_fit)
        result.append({"role": "user", "content": docs_text})

    return result


# ---------------------------------------------------------------------------
# TASK 2: build_context_keep_first (cell id: c2wxvqqabqb)
# ---------------------------------------------------------------------------

def build_context_keep_first(system_prompt, messages, docs, token_budget):
    """Smarter strategy: always keep the first message + last N messages + docs.

    Parameters
    ----------
    system_prompt : str
    messages : list[dict]
    docs : list[str]
    token_budget : int

    Returns
    -------
    list[dict]
    """
    result = [{"role": "system", "content": system_prompt}]
    tokens_used = count_tokens(system_prompt)

    # Always include the first message
    if messages:
        first_msg = messages[0]
        first_tokens = count_tokens(first_msg["content"])
        result.append(first_msg)
        tokens_used += first_tokens

    # Reserve ~40% of remaining budget for documents
    remaining = token_budget - tokens_used
    history_budget = int(remaining * 0.6)
    docs_budget = remaining - history_budget

    # Fill conversation from the end (most recent first), skipping messages[0]
    history_messages = []
    history_tokens = 0
    for msg in reversed(messages[1:]):
        msg_tokens = count_tokens(msg["content"])
        if history_tokens + msg_tokens > history_budget:
            break
        history_messages.insert(0, msg)
        history_tokens += msg_tokens

    result.extend(history_messages)
    tokens_used += history_tokens

    # Add documents that fit
    docs_that_fit = []
    doc_tokens_used = 0
    for doc in docs:
        doc_tokens = count_tokens(doc)
        if doc_tokens_used + doc_tokens > docs_budget:
            break
        docs_that_fit.append(doc)
        doc_tokens_used += doc_tokens

    if docs_that_fit:
        docs_text = "Context documents:\n\n" + "\n\n".join(docs_that_fit)
        result.append({"role": "user", "content": docs_text})

    return result


# ---------------------------------------------------------------------------
# TASK 3: build_context_dynamic (cell id: 546y36ddav3)
# ---------------------------------------------------------------------------

def build_context_dynamic(system_prompt, messages, docs, token_budget):
    """Dynamic allocation: adjust history/docs ratio based on the query.

    Parameters
    ----------
    system_prompt : str
    messages : list[dict]
    docs : list[str]
    token_budget : int

    Returns
    -------
    list[dict]
    """
    result = [{"role": "system", "content": system_prompt}]
    tokens_used = count_tokens(system_prompt)

    # Always include the first message
    if messages:
        first_msg = messages[0]
        first_tokens = count_tokens(first_msg["content"])
        result.append(first_msg)
        tokens_used += first_tokens

    # Detect if the latest user message is a follow-up
    last_user_msg = ""
    for msg in reversed(messages):
        if msg["role"] == "user":
            last_user_msg = msg["content"].lower()
            break

    follow_up_indicators = [
        "it", "that", "the second", "the first", "the third",
        "more about", "going back", "earlier", "you said",
        "you mentioned", "above", "previous", "this",
    ]
    is_follow_up = any(indicator in last_user_msg for indicator in follow_up_indicators)

    # Set budget split based on query type
    remaining = token_budget - tokens_used
    if is_follow_up:
        history_budget = int(remaining * 0.7)
        docs_budget = remaining - history_budget
    else:
        history_budget = int(remaining * 0.3)
        docs_budget = remaining - history_budget

    # Fill conversation from the end (most recent first), skip messages[0]
    history_messages = []
    history_tokens = 0
    for msg in reversed(messages[1:]):
        msg_tokens = count_tokens(msg["content"])
        if history_tokens + msg_tokens > history_budget:
            break
        history_messages.insert(0, msg)
        history_tokens += msg_tokens

    result.extend(history_messages)

    # Add documents that fit
    docs_that_fit = []
    doc_tokens_used = 0
    for doc in docs:
        doc_tokens = count_tokens(doc)
        if doc_tokens_used + doc_tokens > docs_budget:
            break
        docs_that_fit.append(doc)
        doc_tokens_used += doc_tokens

    if docs_that_fit:
        docs_text = "Context documents:\n\n" + "\n\n".join(docs_that_fit)
        result.append({"role": "user", "content": docs_text})

    return result


# ---------------------------------------------------------------------------
# TASK 4: summarise_messages + build_context_with_summary (cell id: n2w490hotrc)
# ---------------------------------------------------------------------------

def summarise_messages(messages_to_summarise, llm_client):
    """Use the LLM to summarise a list of conversation messages into a short paragraph.

    Parameters
    ----------
    messages_to_summarise : list[dict]
        Messages to compress.
    llm_client : LLMClient
        The LLM client (from the notebook's `llm` variable).

    Returns
    -------
    str
        A brief summary of the conversation so far.
    """
    # Build a text representation of the messages
    conversation_text = ""
    for msg in messages_to_summarise:
        role = msg["role"].capitalize()
        conversation_text += f"{role}: {msg['content']}\n\n"

    summary_messages = [
        {
            "role": "system",
            "content": (
                "Summarise the following conversation in 2-3 sentences. "
                "Preserve key facts, numbers, and the user's original intent. "
                "Be concise."
            ),
        },
        {
            "role": "user",
            "content": conversation_text,
        },
    ]

    summary = llm_client.chat(summary_messages)
    return summary


def build_context_with_summary(system_prompt, messages, docs, token_budget,
                               llm_client=None):
    """Strategy with summarisation: summarise old messages instead of dropping them.

    Parameters
    ----------
    system_prompt : str
    messages : list[dict]
    docs : list[str]
    token_budget : int
    llm_client : LLMClient, optional
        Required for summarisation. Pass the notebook's `llm` variable.
        If None, falls back to keep_first strategy.

    Returns
    -------
    list[dict]
    """
    # If we have 4 or fewer messages, no need to summarise
    if len(messages) <= 4 or llm_client is None:
        return build_context_keep_first(system_prompt, messages, docs, token_budget)

    result = [{"role": "system", "content": system_prompt}]
    tokens_used = count_tokens(system_prompt)

    # Keep the last 3 messages verbatim (recent context)
    recent_messages = messages[-3:]
    old_messages = messages[:-3]

    # Summarise older messages
    summary = summarise_messages(old_messages, llm_client)
    summary_msg = {
        "role": "system",
        "content": f"Summary of earlier conversation:\n{summary}",
    }
    summary_tokens = count_tokens(summary_msg["content"])
    result.append(summary_msg)
    tokens_used += summary_tokens

    # Add recent messages
    for msg in recent_messages:
        msg_tokens = count_tokens(msg["content"])
        if tokens_used + msg_tokens > token_budget:
            break
        result.append(msg)
        tokens_used += msg_tokens

    # Add documents with remaining budget
    docs_that_fit = []
    for doc in docs:
        doc_tokens = count_tokens(doc)
        if tokens_used + doc_tokens + 10 > token_budget:
            break
        docs_that_fit.append(doc)
        tokens_used += doc_tokens

    if docs_that_fit:
        docs_text = "Context documents:\n\n" + "\n\n".join(docs_that_fit)
        result.append({"role": "user", "content": docs_text})

    return result


# ---------------------------------------------------------------------------
# Usage note for build_context_with_summary in the notebook:
# ---------------------------------------------------------------------------
# Because this strategy needs the LLM client, you need to wrap it when
# passing to run_all_conversations:
#
#   from functools import partial
#   build_summary = partial(build_context_with_summary, llm_client=llm)
#   all_strategy_results["summary"] = run_all_conversations(build_summary, "summary")
