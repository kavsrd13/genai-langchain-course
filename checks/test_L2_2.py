"""Checks for Lab L2.2: Experiment Tracking with MLflow."""

import mlflow
import pandas as pd
from checks.nb_helper import load_lab_namespace


def test_l2_2_mlflow_tracking():
    ns = load_lab_namespace("L2_2_mlflow_experiment_tracking.ipynb")
    run_id = ns.get("run_id")
    assert isinstance(run_id, str) and len(run_id) > 8, "run_id must be a valid MLflow run ID"

    metrics = ns.get("metrics", {})
    for key in ["test_accuracy", "test_precision", "test_recall", "test_f1"]:
        assert key in metrics, f"Missing metric: {key}"
        assert 0.5 <= metrics[key] <= 1.0

    runs_df = ns.get("runs_df")
    assert isinstance(runs_df, pd.DataFrame) and len(runs_df) >= 1

    mlflow.set_tracking_uri(ns["tracking_uri"])
    logged = mlflow.get_run(run_id)
    assert "test_accuracy" in logged.data.metrics
