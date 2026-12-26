"""Checks for Lab L3.3: Model Comparison."""

import pandas as pd
from checks.nb_helper import load_lab_namespace


def test_l3_3_model_comparison():
    ns = load_lab_namespace("L3_3_model_comparison.ipynb")
    fn = ns.get("compare_models")
    assert callable(fn), "Define compare_models(prompts, model_a, model_b)"

    df = ns.get("comparison_df")
    assert isinstance(df, pd.DataFrame), "comparison_df must be a DataFrame"
    assert len(df) == 5, "comparison_df must have 5 rows"
    for col in ["prompt", "model_a_output", "model_a_latency_s", "model_b_output", "model_b_latency_s"]:
        assert col in df.columns, f"Missing column: {col}"
    assert df["model_a_output"].str.len().min() > 0
    assert df["model_b_output"].str.len().min() > 0
