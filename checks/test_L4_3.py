"""Checks for Lab L4.3: Context-Grounded Q&A with Abstention."""

from checks.nb_helper import load_lab_namespace


def test_l4_3_grounded_qa():
    ns = load_lab_namespace("L4_3_grounded_qa.ipynb")
    fn = ns.get("answer_from_context")
    assert callable(fn)

    in_ctx = str(ns.get("ans_in_context", "")).lower()
    out_ctx = str(ns.get("ans_out_of_context", "")).lower()
    assert "30" in in_ctx or "return" in in_ctx, "In-context answer must reflect the 30-day return policy"
    assert "don't know" in out_ctx or "do not know" in out_ctx or "not" in out_ctx, (
        "Out-of-context answer must abstain with 'I don't know'"
    )
