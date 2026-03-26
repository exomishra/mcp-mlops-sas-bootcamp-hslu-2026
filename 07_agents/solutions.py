"""
Solutions for Block 8: Agents — ReAct Agent with Planning and Memory
=====================================================================

Reference implementations for all TASKs in
07_agents/01_react_agent.ipynb.

DO NOT look at these until you've tried implementing them yourself!
Use these to check your work or get unstuck.
"""

import time

from mlopsbootcamp.agents import (
    ReActAgent,
    Tool,
    ToolRegistry,
    create_default_registry,
    MemoryStore,
    register_memory_tools,
    set_default_memory,
)


# ---------------------------------------------------------------------------
# TASK 1: Add a custom tool — string_length (cell id: ipytxqiwv8q)
# ---------------------------------------------------------------------------

def string_length(text: str) -> str:
    """Count the number of characters in a string."""
    # Strip surrounding quotes that the agent might include
    cleaned = text.strip().strip("'\"")
    return str(len(cleaned))


# To register in the notebook:
#
#   registry.register(Tool(
#       name="string_length",
#       description="Count the number of characters in a string. Returns the character count as a number.",
#       function=string_length,
#       args_description="text: the string to measure (e.g., 'hello')",
#   ))


# ---------------------------------------------------------------------------
# TASK 2: generate_plan (cell id: 573fjxa30l8)
# ---------------------------------------------------------------------------

def generate_plan(llm_client, task, tools_description):
    """Ask the LLM to produce a step-by-step plan for a task.

    Parameters
    ----------
    llm_client : LLMClient
        The LLM client.
    task : str
        The task description.
    tools_description : str
        Formatted list of available tools (from registry.list_tools()).

    Returns
    -------
    str
        The plan as a numbered list.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a planning assistant. Given a task and a list of "
                "available tools, produce a concise step-by-step plan. "
                "Each step should be a single action using one tool. "
                "Output ONLY a numbered list (1. 2. 3. etc.). "
                "Do not explain or add commentary."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task: {task}\n\n"
                f"Available tools:\n{tools_description}\n\n"
                "Plan:"
            ),
        },
    ]
    plan = llm_client.chat(messages)
    return plan


# ---------------------------------------------------------------------------
# TASK 3: run_planned_agent (cell id: 573fjxa30l8)
# ---------------------------------------------------------------------------

def run_planned_agent(llm_client, registry, task, max_iterations=10, verbose=True):
    """Run a ReAct agent with a planning pre-step.

    Parameters
    ----------
    llm_client : LLMClient
    registry : ToolRegistry
    task : str
    max_iterations : int
    verbose : bool

    Returns
    -------
    dict
        Same format as ReActAgent.run() but with an additional "plan" key.
    """
    # Step 1: Generate a plan
    tools_desc = registry.list_tools()
    plan = generate_plan(llm_client, task, tools_desc)

    if verbose:
        print("=== Generated Plan ===")
        print(plan)
        print("=" * 40)
        print()

    # Step 2: Create a modified task that includes the plan
    planned_task = (
        f"{task}\n\n"
        f"Here is your plan — follow it step by step:\n{plan}\n\n"
        f"Execute the plan now."
    )

    # Step 3: Create and run the agent
    agent = ReActAgent(llm_client, registry, max_iterations=max_iterations, verbose=verbose)
    result = agent.run(planned_task)

    # Step 4: Add the plan to the result
    result["plan"] = plan
    return result
