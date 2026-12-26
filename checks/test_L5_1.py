"""Checks for Lab L5.1: LCEL Ticket Classification Chain."""

from pydantic import BaseModel
from checks.nb_helper import load_lab_namespace


def test_l5_1_lcel_triage():
    ns = load_lab_namespace("L5_1_lcel_triage_chain.ipynb")
    assert ns.get("triage_chain") is not None, "triage_chain must be defined"
    res = ns.get("sample_result")
    assert isinstance(res, BaseModel), "sample_result must be a Pydantic BaseModel"
    data = res.model_dump()
    assert data.get("category") and data.get("priority") and data.get("reason")
