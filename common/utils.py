"""Utility helpers for token counting, cost estimation, timing, and pretty printing."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import tiktoken
from langchain_core.messages import BaseMessage

# Approximate USD pricing per 1,000,000 tokens (for educational cost estimation in L3.1)
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "llama3.2": {"input": 0.00, "output": 0.00},  # Local Ollama = $0 API cost
    "mistral": {"input": 0.00, "output": 0.00},   # Local Ollama = $0 API cost
}


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count BPE tokens in ``text`` using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def estimate_cost(
    input_tokens: int,
    output_tokens: int = 0,
    model: str = "gpt-4o-mini",
) -> float:
    """Estimate USD cost for a single LLM call using ``MODEL_PRICING_PER_1M``."""
    rates = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["gpt-4o-mini"])
    input_cost = (input_tokens / 1_000_000) * rates["input"]
    output_cost = (output_tokens / 1_000_000) * rates["output"]
    return round(input_cost + output_cost, 8)


@contextmanager
def timed(label: str = "Elapsed") -> Iterator[dict[str, float]]:
    """Context manager that measures wall-clock seconds and prints a summary."""
    result: dict[str, float] = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start
        print(f"[{label}] {result['seconds']:.3f}s")


def print_header(title: str, char: str = "=", width: int = 72) -> None:
    """Print a clean section banner in notebooks or CLI scripts."""
    line = char * width
    print(f"\n{line}\n{title}\n{line}")


def print_messages(messages: list[BaseMessage | dict[str, Any]]) -> None:
    """Pretty-print a list of LangChain or dict chat messages."""
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role", "unknown")).upper()
            content = msg.get("content", "")
            print(f"[{role}] {content}")
            continue
        role = msg.type.upper()
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            names = ", ".join(f"{tc['name']}({tc['args']})" for tc in tool_calls)
            print(f"[{role} -> TOOL_CALL] {names}")
        else:
            name = getattr(msg, "name", None)
            prefix = f"{role} ({name})" if name else role
            print(f"[{prefix}] {msg.content}")
