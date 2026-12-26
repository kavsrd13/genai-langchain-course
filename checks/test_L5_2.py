"""Checks for Lab L5.2: Conversation Memory."""

from langchain_core.runnables.history import RunnableWithMessageHistory
from checks.nb_helper import load_lab_namespace


def test_l5_2_conversation_memory():
    ns = load_lab_namespace("L5_2_conversation_memory.ipynb")
    assert isinstance(ns.get("chat_chain"), RunnableWithMessageHistory), "chat_chain must use RunnableWithMessageHistory"
    store = ns.get("history_store")
    assert isinstance(store, dict) and len(store) >= 1, "history_store must have at least one session"
    first_hist = next(iter(store.values()))
    assert len(first_hist.messages) >= 4, "Expected at least 4 stored messages across 2 turns"

    turn2 = str(ns.get("turn2_reply", "")).lower()
    assert "priya" in turn2 or "1044" in turn2, f"Expected turn2_reply to recall Priya / 1044, got: {turn2}"
