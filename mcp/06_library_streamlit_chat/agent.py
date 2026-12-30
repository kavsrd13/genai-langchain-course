"""LLM agent for general chat — uses Azure OpenAI."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from openai import AzureOpenAI, OpenAI

import mcp_client

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

SYSTEM_PROMPT = """You are a friendly library assistant for a digital library system.
You help users find books, check availability, manage loans, and discover new reads.
The library has 10 books across categories: Programming, Databases, Data Science,
Artificial Intelligence, Software Design, Soft Skills, Mathematics, Web Development, Cloud.
Keep answers concise and helpful. If unsure, suggest the user try searching or browsing the catalog."""


def _build_client():
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "")
    api_key  = os.getenv("AZURE_OPENAI_API_KEY")  or os.getenv("AZURE_AI_FOUNDRY_API_KEY")
    model    = os.getenv("AZURE_OPENAI_DEPLOYMENT") or os.getenv("AZURE_AI_FOUNDRY_MODEL", "gpt-4.1")
    version  = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

    if endpoint.rstrip("/").endswith("/openai/v1"):
        client = OpenAI(base_url=endpoint, api_key=api_key)
    else:
        client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=version)

    return client, model


def chat(user_message: str, history: list[dict]) -> str:
    """Send message + history to LLM and return the reply text."""
    client, model = _build_client()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history[-10:]:          # keep last 10 turns for context
        if msg["role"] in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(model=model, messages=messages, temperature=0.7)
    return response.choices[0].message.content or "I couldn't generate a response."


async def _recommend_books(user_message: str) -> tuple[str, list[str]]:
    client, model = _build_client()
    activity = ["MCP prompt: recommend_books"]

    async with sse_client(mcp_client.MCP_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            prompt = await session.get_prompt("recommend_books", arguments={"topic": user_message})
            messages = [
                {"role": message.role, "content": message.content.text}
                for message in prompt.messages
                if message.content.type == "text"
            ]
            if not messages:
                raise RuntimeError("The MCP recommendation prompt returned no text.")

            available_tools = await session.list_tools()
            allowed = {"search_books", "check_availability"}
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema,
                    },
                }
                for tool in available_tools.tools
                if tool.name in allowed
            ]
            if {tool["function"]["name"] for tool in tools} != allowed:
                raise RuntimeError("The MCP server is missing recommendation tools.")
            tools.append({
                "type": "function",
                "function": {
                    "name": "read_library_catalog",
                    "description": "Read the library://books MCP resource.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            })

            for _ in range(10):
                response = client.chat.completions.create(
                    model=model, messages=messages, tools=tools, tool_choice="auto"
                )
                message = response.choices[0].message
                if not message.tool_calls:
                    if not message.content:
                        raise RuntimeError("The model returned an empty recommendation.")
                    return message.content, activity

                messages.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in message.tool_calls
                    ],
                })
                for call in message.tool_calls:
                    name = call.function.name
                    arguments = json.loads(call.function.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError(f"Invalid arguments for {name}.")
                    if name == "read_library_catalog":
                        if arguments:
                            raise ValueError("read_library_catalog does not accept arguments.")
                        result = await session.read_resource("library://books")
                        parts = [part.text for part in result.contents if hasattr(part, "text")]
                        activity.append("MCP resource: library://books")
                    elif name in allowed:
                        result = await session.call_tool(name, arguments=arguments)
                        parts = [part.text for part in result.content if part.type == "text"]
                        if result.isError:
                            raise RuntimeError(f"MCP tool {name} failed: {' '.join(parts)}")
                        activity.append(f"MCP tool: {name}")
                    else:
                        raise ValueError(f"Unexpected recommendation tool: {name}")
                    if not parts:
                        raise RuntimeError(f"No text returned by {name}.")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": "\n".join(parts),
                    })

    raise RuntimeError("The recommendation exceeded the tool-call limit.")


def recommend_books(user_message: str) -> tuple[str, list[str]]:
    """Run the MCP recommendation prompt and its read-only tools."""
    return asyncio.run(_recommend_books(user_message))
