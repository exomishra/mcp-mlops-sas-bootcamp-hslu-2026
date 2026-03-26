"""Simple key-value memory store for the ReAct agent.

The agent can persist intermediate facts across reasoning steps using
``write_memory`` and ``read_memory`` tool functions.  The backing store
is an in-process dictionary — no external dependencies required.
"""

from __future__ import annotations

from mlopsbootcamp.agents.tools import Tool


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------

class MemoryStore:
    """In-memory key-value store for agent scratch-pad data.

    Keys and values are both plain strings.
    """

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def write(self, key: str, value: str) -> None:
        """Store a *value* under *key* (overwrites if key exists)."""
        self._store[key] = value

    def read(self, key: str) -> str | None:
        """Retrieve the value associated with *key*, or ``None``."""
        return self._store.get(key)

    def list_keys(self) -> list[str]:
        """Return all stored keys."""
        return list(self._store.keys())

    def to_string(self) -> str:
        """Format all stored memories as a human-readable string."""
        if not self._store:
            return "(memory is empty)"
        lines = [f"  {k}: {v}" for k, v in self._store.items()]
        return "\n".join(lines)

    def clear(self) -> None:
        """Remove all entries from the store."""
        self._store.clear()


# ---------------------------------------------------------------------------
# Singleton-ish default store (can be replaced at runtime)
# ---------------------------------------------------------------------------

_default_memory = MemoryStore()


def get_default_memory() -> MemoryStore:
    """Return the module-level default :class:`MemoryStore`."""
    return _default_memory


def set_default_memory(store: MemoryStore) -> None:
    """Replace the module-level default :class:`MemoryStore`."""
    global _default_memory  # noqa: PLW0603
    _default_memory = store


# ---------------------------------------------------------------------------
# Tool functions (wired to the default memory store)
# ---------------------------------------------------------------------------

def read_memory(key: str) -> str:
    """Read a value from agent memory by *key*.

    Returns the stored value, or a not-found message.
    """
    key = key.strip().strip("'\"")
    value = _default_memory.read(key)
    if value is None:
        return f"[memory] No entry found for key: '{key}'"
    return value


def write_memory(key_value: str) -> str:
    """Write a key-value pair to agent memory.

    Expects the format ``key: value``.  The first colon separates key from
    value; everything after the first colon (stripped) is the value.
    """
    key_value = key_value.strip().strip("'\"")
    if ":" not in key_value:
        return "[ERROR] Expected format 'key: value' but no colon found."
    key, value = key_value.split(":", maxsplit=1)
    key = key.strip()
    value = value.strip()
    if not key:
        return "[ERROR] Key must not be empty."
    _default_memory.write(key, value)
    return f"[memory] Stored '{key}' = '{value}'"


# ---------------------------------------------------------------------------
# Register memory tools into an existing ToolRegistry
# ---------------------------------------------------------------------------

def register_memory_tools(registry) -> None:
    """Add ``read_memory`` and ``write_memory`` tools to *registry*."""
    registry.register(Tool(
        name="read_memory",
        description="Read a value from agent memory by key.",
        function=read_memory,
        args_description="key: str",
    ))
    registry.register(Tool(
        name="write_memory",
        description="Write a key-value pair to agent memory. Format: 'key: value'.",
        function=write_memory,
        args_description="key_value: str — format 'key: value'",
    ))
