"""Checks for Lab L7.3: HelpDesk RAG App."""

from checks.nb_helper import load_lab_namespace


def test_l7_3_helpdesk_rag_app():
    ns = load_lab_namespace("L7_3_helpdesk_rag_app.ipynb")
    assert ns.get("agent") is not None
    reply = str(ns.get("rag_agent_reply", "")).lower()
    assert "privacy" in reply or "encrypt" in reply or "never sold" in reply or "sold" in reply

    at = ns.get("at")
    assert at is not None and not at.exception
    assert len(at.chat_message) >= 2
