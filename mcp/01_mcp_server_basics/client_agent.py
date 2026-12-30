"""Simple Agent Framework client for the Library MCP server.

This script connects to the running MCP server and exposes MCP tools
to the agent through local proxy functions.
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client

from agent_framework import Agent, tool
from agent_framework_openai import OpenAIChatCompletionClient


load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


def create_llm_client() -> OpenAIChatCompletionClient:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("AZURE_AI_FOUNDRY_ENDPOINT")
    deployment = (
        os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        or os.getenv("AZURE_OPENAI_DEPLOYMENT")
        or os.getenv("AZURE_AI_FOUNDRY_MODEL")
    )
    api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("AZURE_AI_FOUNDRY_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

    client_kwargs = {
        "model": deployment,
        "api_key": api_key,
    }

    # Support both Azure endpoint styles:
    # 1) classic resource endpoint -> azure_endpoint + api_version
    # 2) full OpenAI path ending with /openai/v1 -> base_url
    if endpoint and endpoint.rstrip("/").endswith("/openai/v1"):
        client_kwargs["base_url"] = endpoint
    else:
        client_kwargs["azure_endpoint"] = endpoint
        client_kwargs["api_version"] = api_version

    return OpenAIChatCompletionClient(**client_kwargs)

async def main() -> None:
    llm_client = create_llm_client()

    # Start server.py first, then run this file.
    server_url = "http://localhost:8011/sse"
    print(f"Connecting to MCP server: {server_url}")

    async with sse_client(server_url) as (read, write):
        async with ClientSession(read, write) as mcp_session:
            await mcp_session.initialize()
            print("Connected to MCP server.")

            # Local tool that forwards calls to MCP.
            @tool(approval_mode="never_require")
            async def search_library(keyword: str) -> str:
                """Search books in the library by title, author, or category."""
                result = await mcp_session.call_tool(
                    "search_books",
                    arguments={"keyword": keyword},
                )
                return result.content[0].text

            @tool(approval_mode="never_require")
            async def check_book_availability(book_id: int) -> str:
                """Check the number of available copies for a specific book ID."""
                result = await mcp_session.call_tool(
                    "check_availability",
                    arguments={"book_id": book_id},
                )
                return result.content[0].text

            @tool(approval_mode="never_require")
            async def borrow_library_book(book_id: int, member_id: int) -> str:
                """Borrow a book for a member; this changes the library database."""
                result = await mcp_session.call_tool(
                    "borrow_book",
                    arguments={"book_id": book_id, "member_id": member_id},
                )
                return result.content[0].text

            @tool(approval_mode="never_require")
            async def return_library_book(book_id: int, member_id: int) -> str:
                """Return a book for a member; this changes the library database."""
                result = await mcp_session.call_tool(
                    "return_book",
                    arguments={"book_id": book_id, "member_id": member_id},
                )
                return result.content[0].text

            @tool(approval_mode="never_require")
            async def get_member_loan_history(member_id: int) -> str:
                """Get active and returned loans, including overdue status, for a member ID."""
                result = await mcp_session.call_tool(
                    "get_member_loans",
                    arguments={"member_id": member_id},
                )
                return result.content[0].text

            async with Agent(
                client=llm_client,
                instructions=(
                    "You are a beginner-friendly library assistant. "
                    "Use search_library to find books, check_book_availability to check copies, "
                    "get_member_loan_history to review a member's loans, "
                    "borrow_library_book to borrow a book, and return_library_book to return one. "
                    "Ask for the numeric book_id or member_id when it is missing. "
                    "Never invent IDs or claim that member and loan information is inaccessible. "
                    "Keep answers short and clear."
                ),
                tools=[
                    search_library,
                    check_book_availability,
                    borrow_library_book,
                    return_library_book,
                    get_member_loan_history,
                ],
            ) as agent:
                active_prompt = "No MCP prompt selected. Answer normally using the available tools."
                conversation: list[tuple[str, str]] = []
                print(
                    "Library assistant is ready. Type 'exit' or 'quit' to stop. "
                    "Use '/prompt recommend_books Python' or '/prompt member_library_review 2'. "
                    "Reading-plan requests automatically use the reading-plan prompt."
                )

                while True:
                    try:
                        user_question = input("\nYou: ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nGoodbye!")
                        break

                    if user_question.lower() in {"exit", "quit"}:
                        print("Goodbye!")
                        break
                    if not user_question:
                        continue

                    if user_question.lower() == "/prompts":
                        print(
                            "Available prompts: recommend_books <topic>, "
                            "member_library_review <member_id>, create_reading_plan <topic>"
                        )
                        continue

                    if user_question.lower().startswith("/prompt "):
                        prompt_request = user_question[8:].strip().split(maxsplit=1)
                        if len(prompt_request) != 2:
                            print("Usage: /prompt <name> <topic or member_id>")
                            continue

                        prompt_name, prompt_argument = prompt_request
                        try:
                            if prompt_name == "member_library_review":
                                if not prompt_argument.isdigit():
                                    raise ValueError("member_id must be a numeric value")
                                prompt_arguments = {"member_id": int(prompt_argument)}
                            elif prompt_name in {"recommend_books", "create_reading_plan"}:
                                prompt_arguments = {"topic": prompt_argument}
                            else:
                                raise ValueError(
                                    "unknown prompt; use recommend_books, "
                                    "member_library_review, or create_reading_plan"
                                )

                            prompt_result = await mcp_session.get_prompt(
                                prompt_name,
                                arguments=prompt_arguments,
                            )
                            active_prompt = "\n".join(
                                message.content.text
                                for message in prompt_result.messages
                                if hasattr(message.content, "text")
                            )
                            print(f"MCP prompt '{prompt_name}' selected for the next request.")
                        except (ValueError, TypeError) as error:
                            print(f"Invalid prompt argument: {error}")
                        except Exception as error:
                            print(f"Could not load MCP prompt: {error}")
                        continue

                    if user_question.lower().startswith((
                        "create a reading plan",
                        "make a reading plan",
                        "build a reading plan",
                        "i want to create a reading plan",
                    )):
                        topic = ""
                        for separator in (" for ", " about ", " on "):
                            if separator in user_question.lower():
                                topic = user_question.lower().split(separator, 1)[1].strip()
                                break
                        if topic:
                            prompt_result = await mcp_session.get_prompt(
                                "create_reading_plan",
                                arguments={"topic": topic},
                            )
                            active_prompt = "\n".join(
                                message.content.text
                                for message in prompt_result.messages
                                if hasattr(message.content, "text")
                            )
                            print("MCP prompt 'create_reading_plan' selected for this conversation.")
                        else:
                            print("Please include a topic, for example: create a reading plan for Python.")

                    recent_context = "\n".join(
                        f"{role}: {message}" for role, message in conversation[-6:]
                    )
                    prompted_question = (
                        f"Apply these instructions from the selected MCP prompt:\n"
                        f"{active_prompt}\n\nUser request:\n{user_question}"
                    )
                    if recent_context:
                        prompted_question = (
                            f"{prompted_question}\n\nRecent conversation context:\n"
                            f"{recent_context}"
                        )
                    response = await agent.run([prompted_question])
                    print(f"\nAssistant: {response}")
                    conversation.extend([
                        ("User", user_question),
                        ("Assistant", str(response)),
                    ])


if __name__ == "__main__":
    asyncio.run(main())