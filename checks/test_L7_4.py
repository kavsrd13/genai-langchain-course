"""Checks for Lab L7.4: Chunk Size Experiment."""

import pandas as pd
from checks.nb_helper import load_lab_namespace


def test_l7_4_chunk_experiment():
    ns = load_lab_namespace("L7_4_chunk_size_experiment.ipynb")
    df = ns.get("chunk_results_df")
    assert isinstance(df, pd.DataFrame) and len(df) == 3
    for col in ["chunk_size", "num_chunks", "hits", "hit_rate_at_2"]:
        assert col in df.columns
    assert (df["hit_rate_at_2"] >= 0.5).all()
