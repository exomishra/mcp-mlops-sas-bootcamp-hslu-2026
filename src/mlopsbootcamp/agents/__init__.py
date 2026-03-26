"""Agent framework — prompt-based ReAct agent for small local LLMs."""

from mlopsbootcamp.agents.memory import (
    MemoryStore,
    get_default_memory,
    read_memory,
    register_memory_tools,
    set_default_memory,
    write_memory,
)
from mlopsbootcamp.agents.react import ReActAgent, parse_answer, parse_tool_call
from mlopsbootcamp.agents.tools import (
    Tool,
    ToolRegistry,
    calculator,
    create_default_registry,
    document_search,
    get_current_date,
)

__all__ = [
    # tools
    "Tool",
    "ToolRegistry",
    "calculator",
    "create_default_registry",
    "document_search",
    "get_current_date",
    # react
    "ReActAgent",
    "parse_tool_call",
    "parse_answer",
    # memory
    "MemoryStore",
    "get_default_memory",
    "set_default_memory",
    "read_memory",
    "write_memory",
    "register_memory_tools",
]
