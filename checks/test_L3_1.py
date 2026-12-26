"""Checks for Lab L3.1: Token Counting and Cost Estimation."""

import pandas as pd
from checks.nb_helper import load_lab_namespace


def test_l3_1_token_costs():
    ns = load_lab_namespace("L3_1_token_counting_and_cost.ipynb")
    fn = ns.get("analyze_prompts")
    assert callable(fn), "Define analyze_prompts()"

    df = ns.get("cost_df")
    assert isinstance(df, pd.DataFrame), "cost_df must be a DataFrame"
    assert len(df) == 5, "cost_df must contain 5 rows"
    for col in ["prompt", "input_tokens", "output_tokens", "estimated_cost_usd"]:
        assert col in df.columns, f"Missing column: {col}"
    assert (df["input_tokens"] > 0).all()
    assert (df["estimated_cost_usd"] > 0).all()
