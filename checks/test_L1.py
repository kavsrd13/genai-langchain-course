"""Checks for Lab L1: Comparing Rules, ML, and LLMs."""

import pandas as pd
from checks.nb_helper import load_lab_namespace


def test_l1_functions_and_table():
    ns = load_lab_namespace("L1_spam_comparison.ipynb")
    assert callable(ns.get("rule_predict")), "Define rule_predict(text)"
    assert callable(ns.get("llm_predict")), "Define llm_predict(text)"
    assert ns["rule_predict"]("FREE prize claim now!") in {"spam", "ham"}
    assert ns["llm_predict"]("Hello friend, see you at lunch.") in {"spam", "ham"}

    df = ns.get("results_df")
    assert isinstance(df, pd.DataFrame), "results_df must be a pandas DataFrame"
    assert len(df) == 10, "results_df must evaluate 10 messages"
    for col in ["text", "true_label", "rule_pred", "ml_pred", "llm_pred"]:
        assert col in df.columns, f"Missing column: {col}"
    assert set(df["llm_pred"].unique()).issubset({"spam", "ham"})
