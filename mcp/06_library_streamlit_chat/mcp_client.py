"""Synchronous MCP client helpers — wraps async MCP calls for use in Streamlit."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.sse import sse_client

MCP_URL = "http://127.0.0.1:8013/sse"


def _run(coro) -> Any:
    """Run an async coroutine from synchronous (Streamlit) code."""
    return asyncio.run(coro)


async def _call_tool(name: str, args: dict) -> str:
    async with sse_client(MCP_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments=args)
            return result.content[0].text


async def _read_resource(uri: str) -> str:
    async with sse_client(MCP_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.read_resource(uri)
            return result.contents[0].text


def get_all_books() -> list[dict]:
    """Return all books as a list of dicts (via list_books_json tool)."""
    raw = _run(_call_tool("list_books_json", {}))
    return json.loads(raw)


def search_books(keyword: str) -> str:
    return _run(_call_tool("search_books", {"keyword": keyword}))


def check_availability(book_id: int) -> str:
    return _run(_call_tool("check_availability", {"book_id": book_id}))


def borrow_book(book_id: int, member_id: int) -> str:
    return _run(_call_tool("borrow_book", {"book_id": book_id, "member_id": member_id}))


def return_book(book_id: int, member_id: int) -> str:
    return _run(_call_tool("return_book", {"book_id": book_id, "member_id": member_id}))


def get_member_loans(member_id: int) -> str:
    return _run(_call_tool("get_member_loans", {"member_id": member_id}))


def is_server_up() -> bool:
    try:
        _run(_read_resource("library://books"))
        return True
    except Exception:
        return False
