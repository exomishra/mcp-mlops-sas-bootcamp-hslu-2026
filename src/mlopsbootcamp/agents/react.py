"""Prompt-based ReAct agent for small local LLMs.

Small models (< 14B parameters, e.g. qwen3.5:4b, gemma3:1b) are unreliable
with native tool-calling APIs.  This module uses a **prompt-based** approach
instead:

1. The system prompt instructs the LLM to emit ``TOOL: name(args)`` when it
   wants to call a tool, or ``ANSWER: <text>`` when it is done.
2. A regex parser (:func:`parse_tool_call`, :func:`parse_answer`) extracts the
   structured parts from the raw LLM text.
3. If parsing fails the agent re-prompts the LLM **once** with a format
   reminder before giving up on that iteration.
"""

from __future__ import annotations

import re
import time
from typing import Any

from mlopsbootcamp.agents.tools import ToolRegistry


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

# Matches:  TOOL: name(args)  — args may be empty or multi-word.
_TOOL_RE = re.compile(
    r"TOOL\s*:\s*(\w+)\(([^)]*)\)",
    re.IGNORECASE,
)

# Matches:  ANSWER: <everything until end of string>
_ANSWER_RE = re.compile(
    r"ANSWER\s*:\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)


def parse_tool_call(text: str) -> tuple[str, str] | None:
    """Extract a tool call from LLM output.

    Looks for the pattern ``TOOL: name(args)`` anywhere in *text*.

    Returns
    -------
    tuple[str, str] | None
        ``(tool_name, args_string)`` on success, ``None`` when no match.
    """
    match = _TOOL_RE.search(text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return None


def parse_answer(text: str) -> str | None:
    """Extract a final answer from LLM output.

    Looks for the pattern ``ANSWER: <text>`` anywhere in *text*.

    Returns
    -------
    str | None
        The answer text on success, ``None`` when no match.
    """
    match = _ANSWER_RE.search(text)
    if match:
        return match.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

_FORMAT_REMINDER = (
    "Your response must contain exactly one of the following formats:\n"
    "  TOOL: tool_name(arguments)\n"
    "  ANSWER: your final answer\n"
    "Please try again."
)


class ReActAgent:
    """A ReAct (Reason + Act) agent driven by prompt-based tool calling.

    Parameters
    ----------
    llm_client:
        Any object that exposes a ``chat(messages: list[dict]) -> dict``
        method (or compatible).  The returned dict must contain at least
        ``{"content": str}`` and optionally ``{"usage": {"total_tokens": int}}``.
    tools:
        A :class:`~mlopsbootcamp.agents.tools.ToolRegistry` with the tools
        the agent is allowed to use.
    max_iterations:
        Safety cap on reasoning steps to prevent infinite loops.
    verbose:
        When ``True`` each step is printed to stdout for debugging.
    """

    def __init__(
        self,
        llm_client: Any,
        tools: ToolRegistry,
        max_iterations: int = 10,
        verbose: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.tools = tools
        self.max_iterations = max_iterations
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def build_system_prompt(self) -> str:
        """Create the ReAct system prompt.

        The prompt explains the thought/action/observation loop and lists
        all available tools so the LLM knows what it can call.
        """
        tools_block = self.tools.list_tools()
        return (
            "You are a helpful assistant that solves tasks step by step.\n"
            "You have access to the following tools:\n"
            f"{tools_block}\n"
            "\n"
            "To use a tool, write EXACTLY this format on its own line:\n"
            "  TOOL: tool_name(arguments)\n"
            "\n"
            "After you see the tool's output (OBSERVATION), continue reasoning.\n"
            "When you have the final answer, write EXACTLY:\n"
            "  ANSWER: your final answer here\n"
            "\n"
            "Always think step-by-step. Each response should contain either\n"
            "one TOOL call OR one ANSWER — never both."
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, task: str) -> dict[str, Any]:
        """Execute the ReAct loop for *task* and return a result dict.

        Returns
        -------
        dict
            ``{"answer": str, "steps": list[dict], "total_tokens": int,
            "total_latency": float}``

            Each entry in *steps* is::

                {"thought": str, "action": str,
                 "observation": str, "latency": float}
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": task},
        ]

        steps: list[dict[str, Any]] = []
        total_tokens = 0
        total_latency = 0.0

        for iteration in range(1, self.max_iterations + 1):
            # --- LLM call ---------------------------------------------------
            t0 = time.perf_counter()
            raw = self.llm_client.chat(messages)
            latency = time.perf_counter() - t0
            total_latency += latency

            # OllamaClient.chat() returns str; accept both str and dict
            if isinstance(raw, dict):
                content = raw.get("content", "")
                total_tokens += raw.get("usage", {}).get("total_tokens", 0)
            else:
                content = str(raw)

            if self.verbose:
                print(f"\n--- Step {iteration} ({latency:.2f}s) ---")
                print(content)

            # --- Try to parse a final answer --------------------------------
            answer = parse_answer(content)
            if answer is not None:
                steps.append({
                    "thought": content,
                    "action": "ANSWER",
                    "observation": answer,
                    "latency": latency,
                })
                return {
                    "answer": answer,
                    "steps": steps,
                    "total_tokens": total_tokens,
                    "total_latency": total_latency,
                }

            # --- Try to parse a tool call -----------------------------------
            tool_call = parse_tool_call(content)

            if tool_call is None:
                # Parsing failed — re-prompt once with a format reminder.
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": _FORMAT_REMINDER})

                t0 = time.perf_counter()
                retry_raw = self.llm_client.chat(messages)
                retry_latency = time.perf_counter() - t0
                total_latency += retry_latency
                if isinstance(retry_raw, dict):
                    retry_content = retry_raw.get("content", "")
                    total_tokens += retry_raw.get("usage", {}).get("total_tokens", 0)
                else:
                    retry_content = str(retry_raw)

                if self.verbose:
                    print(f"\n--- Retry ({retry_latency:.2f}s) ---")
                    print(retry_content)

                # Check the retry for an answer first.
                answer = parse_answer(retry_content)
                if answer is not None:
                    steps.append({
                        "thought": retry_content,
                        "action": "ANSWER",
                        "observation": answer,
                        "latency": retry_latency,
                    })
                    return {
                        "answer": answer,
                        "steps": steps,
                        "total_tokens": total_tokens,
                        "total_latency": total_latency,
                    }

                tool_call = parse_tool_call(retry_content)
                if tool_call is None:
                    # Still unparseable — record and continue.
                    steps.append({
                        "thought": retry_content,
                        "action": "PARSE_FAILURE",
                        "observation": "Could not parse LLM output after retry.",
                        "latency": latency + retry_latency,
                    })
                    messages.append({"role": "assistant", "content": retry_content})
                    continue

                # Use the retry content going forward.
                content = retry_content
                latency += retry_latency

            # --- Execute the tool -------------------------------------------
            tool_name, tool_args = tool_call
            observation = self.tools.execute(tool_name, tool_args)

            if self.verbose:
                print(f"  -> {tool_name}({tool_args})")
                print(f"  => {observation}")

            steps.append({
                "thought": content,
                "action": f"{tool_name}({tool_args})",
                "observation": observation,
                "latency": latency,
            })

            # Feed the observation back into the conversation.
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": f"OBSERVATION: {observation}",
            })

        # Exhausted iterations without a final answer.
        return {
            "answer": "[Agent stopped] Maximum iterations reached without a final answer.",
            "steps": steps,
            "total_tokens": total_tokens,
            "total_latency": total_latency,
        }
