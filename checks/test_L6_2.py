"""Checks for Lab L6.2: HelpDesk Agent."""

from checks.nb_helper import load_lab_namespace


def test_l6_2_helpdesk_agent():
    ns = load_lab_namespace("L6_2_helpdesk_agent.ipynb")
    assert ns.get("helpdesk_agent") is not None, "helpdesk_agent must be created"
    answer = str(ns.get("agent_answer", ""))
    assert len(answer.strip()) > 10
    assert "1042" in answer and ("2026-12-28" in answer or "Transit" in answer or "Northwind" in answer)
