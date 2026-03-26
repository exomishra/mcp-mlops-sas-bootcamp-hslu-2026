"""MCP Client — connects to the MCP tools server and asks a question.

Usage:
    python run_mcp_client.py "What's 42 times 17?"
    python run_mcp_client.py "How many miles is a marathon (42.195 km)?"
    python run_mcp_client.py "What is the capital of Switzerland?"
"""

import asyncio
import json
import os
import sys

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI


async def run_with_tools(question: str, server_script: str = "mcp_tools_server.py") -> str:
    """Connect to MCP server, send question to LLM with tools, return answer."""

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Discover tools
            tools_response = await session.list_tools()
            print(f"Connected to MCP server. Tools available:")
            for tool in tools_response.tools:
                print(f"  - {tool.name}: {tool.description}")

            # Convert to OpenAI format
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.inputSchema,
                    },
                }
                for t in tools_response.tools
            ]

            # Call LLM
            config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "rag_pipeline.yaml")
            import yaml
            with open(config_path) as f:
                config = yaml.safe_load(f)

            llm_config = config.get("llm", {})
            provider = llm_config.get("provider", "groq")

            if provider == "openai":
                api_key = os.environ.get("OPENAI_API_KEY")
                base_url = llm_config.get("base_url", "https://api.openai.com/v1")
            elif provider == "groq":
                api_key = os.environ.get("GROQ_API_KEY")
                base_url = llm_config.get("base_url", "https://api.groq.com/openai/v1")
            else:
                api_key = "ollama"
                base_url = llm_config.get("base_url", "http://localhost:11434/v1")

            model = llm_config.get("model", "llama-3.3-70b-versatile")

            client = OpenAI(base_url=base_url, api_key=api_key)

            messages = [
                {"role": "system", "content": "You are a helpful assistant. Use tools when needed for calculations or conversions."},
                {"role": "user", "content": question},
            ]

            print(f"\nQuestion: {question}")
            print(f"LLM: {provider} / {model}")
            print("Sending to LLM with tool definitions...")

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=openai_tools,
                temperature=0.1,
            )

            message = response.choices[0].message

            if message.tool_calls:
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    print(f"\nLLM calls tool: {tool_name}({tool_args})")

                    result = await session.call_tool(tool_name, tool_args)
                    result_text = result.content[0].text
                    print(f"Tool returned: {result_text}")

                    messages.append(message.model_dump())
                    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result_text})

                final = client.chat.completions.create(model=model, messages=messages, temperature=0.1)
                answer = final.choices[0].message.content
            else:
                answer = message.content
                print("\nLLM answered directly (no tool needed).")

            print(f"\nAnswer: {answer}")
            return answer


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "What's 42 times 17?"
    asyncio.run(run_with_tools(question))
