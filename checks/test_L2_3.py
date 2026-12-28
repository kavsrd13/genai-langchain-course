"""Checks for Lab L2.3: AutoML Churn Classification with FLAML & MLflow."""

import mlflow
from checks.nb_helper import load_lab_namespace


def test_l2_3_flaml_automl():
    ns = load_lab_namespace("L2_3_flaml_automl_churn.ipynb")
    run_id = ns.get("run_id")
    assert isinstance(run_id, str) and len(run_id) > 8, "run_id must be a valid MLflow run ID"
    assert ns.get("best_estimator"), "best_estimator must be populated by FLAML AutoML"

    metrics = ns.get("metrics", {})
    for key in [
        "validation_f1",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
    ]:
        assert key in metrics, f"Missing metric: {key}"
        assert 0.0 <= metrics[key] <= 1.0, f"Unexpected value for {key}: {metrics[key]}"
    assert metrics["test_accuracy"] >= 0.60, f"Low test_accuracy: {metrics['test_accuracy']}"
    assert metrics["test_roc_auc"] >= 0.60, f"Low test_roc_auc: {metrics['test_roc_auc']}"

    mlflow.set_tracking_uri(ns["tracking_uri"])
    logged = mlflow.get_run(run_id)
    assert logged.data.params.get("best_estimator") == ns["best_estimator"]
    assert "test_roc_auc" in logged.data.metrics
