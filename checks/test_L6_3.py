"""Checks for Lab L6.3: Agent Edge Cases."""

import pandas as pd
from checks.nb_helper import load_lab_namespace


def test_l6_3_agent_edge_cases():
    ns = load_lab_namespace("L6_3_agent_edge_cases.ipynb")
    df = ns.get("eval_df")
    assert isinstance(df, pd.DataFrame), "eval_df must be a DataFrame"
    assert len(df) == 5, "eval_df must contain all 5 tricky questions"
    for col in ["category", "question", "tools_called", "final_answer"]:
        assert col in df.columns, f"Missing column: {col}"
    assert df["final_answer"].str.len().min() > 5
