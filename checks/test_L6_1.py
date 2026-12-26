"""Checks for Lab L6.1: Custom Tools."""

from langchain_core.tools import BaseTool
from checks.nb_helper import load_lab_namespace


def test_l6_1_custom_tools():
    ns = load_lab_namespace("L6_1_custom_tools.ipynb")
    t1 = ns.get("lookup_order")
    t2 = ns.get("compute_refund_estimate")
    assert isinstance(t1, BaseTool), "lookup_order must be decorated with @tool"
    assert isinstance(t2, BaseTool), "compute_refund_estimate must be decorated with @tool"
    assert len(t1.description) > 10 and len(t2.description) > 10
    assert "1042" in str(ns.get("order_out", ""))
    assert "130" in str(ns.get("refund_out", ""))
