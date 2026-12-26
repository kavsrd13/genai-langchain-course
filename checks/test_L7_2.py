"""Checks for Lab L7.2: RAG Q&A with Citations."""

from checks.nb_helper import load_lab_namespace


def test_l7_2_rag_citations():
    ns = load_lab_namespace("L7_2_rag_qa_citations.ipynb")
    assert callable(ns.get("rag_answer"))
    pol = ns.get("policy_res", {})
    unk = ns.get("unknown_res", {})
    assert isinstance(pol, dict) and pol.get("sources")
    assert "warranty" in pol.get("answer", "").lower() or "1-year" in pol.get("answer", "").lower()
    assert "don't know" in unk.get("answer", "").lower() or "do not know" in unk.get("answer", "").lower()
