"""Tool registry and built-in tools for the ReAct agent.

Small local models (< 14B parameters) are unreliable with native tool-calling
APIs.  Instead, the agent instructs the LLM to emit ``TOOL: name(args)`` in
plain text and a regex parser extracts the call.  This module provides the
dataclass, registry, and a handful of built-in tool functions.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from typing import Callable


# ---------------------------------------------------------------------------
# Tool dataclass
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    """Describes a single tool the agent can invoke.

    Attributes
    ----------
    name:
        Short, snake_case identifier used in ``TOOL: name(args)``.
    description:
        One-line human-readable explanation shown to the LLM.
    function:
        The Python callable that implements the tool.
    args_description:
        Free-text description of the expected arguments so the LLM
        knows what to pass (e.g. ``"expression: str — a math expression"``).
    """

    name: str
    description: str
    function: Callable
    args_description: str


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Container that stores tools and exposes them to the agent loop."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool to the registry."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Look up a tool by *name*.  Returns ``None`` when not found."""
        return self._tools.get(name)

    def list_tools(self) -> str:
        """Format every registered tool as a readable block for the LLM prompt.

        Example output::

            - calculator(expression: str): Evaluate a math expression.
            - get_current_date(): Return today's date.
        """
        lines: list[str] = []
        for tool in self._tools.values():
            lines.append(
                f"- {tool.name}({tool.args_description}): {tool.description}"
            )
        return "\n".join(lines)

    def execute(self, name: str, args: str) -> str:
        """Execute the tool identified by *name*, passing *args* as a string.

        Returns the tool's string output, or an error message if the tool
        is not found or raises an exception.
        """
        tool = self.get(name)
        if tool is None:
            return f"[ERROR] Unknown tool: {name}"
        try:
            # Strip surrounding whitespace; pass empty string when no args.
            args = args.strip()
            if args:
                return str(tool.function(args))
            return str(tool.function())
        except Exception as exc:  # noqa: BLE001
            return f"[ERROR] Tool '{name}' raised an exception: {exc}"


# ---------------------------------------------------------------------------
# Built-in tool functions
# ---------------------------------------------------------------------------

# Allowed names / operators for the calculator to avoid arbitrary code exec.
_CALC_ALLOWED_NAMES: dict[str, object] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
}

_CALC_SAFE_PATTERN = re.compile(
    r"^[\d\s\+\-\*\/\%\.\(\)\,eE]+$"
)


def calculator(expression: str) -> str:
    """Evaluate a math *expression* safely and return the result as a string.

    Only arithmetic operators and a small whitelist of builtins are allowed.
    """
    expression = expression.strip().strip("'\"")
    if not _CALC_SAFE_PATTERN.match(expression):
        return f"[ERROR] Unsafe expression: {expression}"
    try:
        result = eval(expression, {"__builtins__": {}}, _CALC_ALLOWED_NAMES)  # noqa: S307
        return str(result)
    except Exception as exc:  # noqa: BLE001
        return f"[ERROR] Could not evaluate '{expression}': {exc}"


def document_search(query: str) -> str:
    """Search documents using the RAG pipeline.

    This is a placeholder implementation.  In production, wire this to the
    retrieval chain so the agent can look up domain-specific information.
    """
    query = query.strip().strip("'\"")
    return (
        f"[document_search] No retrieval backend configured. "
        f"Query received: '{query}'"
    )


def get_current_date() -> str:
    """Return today's date in ISO-8601 format."""
    return datetime.date.today().isoformat()


# ---------------------------------------------------------------------------
# Convenience: build a registry pre-loaded with the built-in tools.
# ---------------------------------------------------------------------------

def create_default_registry() -> ToolRegistry:
    """Return a :class:`ToolRegistry` populated with the built-in tools."""
    registry = ToolRegistry()
    registry.register(Tool(
        name="calculator",
        description="Evaluate a math expression and return the numeric result.",
        function=calculator,
        args_description="expression: str",
    ))
    registry.register(Tool(
        name="document_search",
        description="Search the document store for information relevant to a query.",
        function=document_search,
        args_description="query: str",
    ))
    registry.register(Tool(
        name="get_current_date",
        description="Return today's date in YYYY-MM-DD format.",
        function=get_current_date,
        args_description="",
    ))
    return registry
