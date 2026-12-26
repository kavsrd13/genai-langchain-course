"""Checks for Lab L2: Supervised ML Lifecycle."""

from pathlib import Path
from checks.nb_helper import load_lab_namespace


def test_l2_model_lifecycle():
    ns = load_lab_namespace("L2_ml_classifier_lifecycle.ipynb")
    metrics = ns.get("metrics")
    assert isinstance(metrics, dict), "metrics must be a dict"
    for key in ["accuracy", "precision", "recall"]:
        assert key in metrics, f"metrics missing '{key}'"
        assert 0.5 <= metrics[key] <= 1.0, f"metrics['{key}'] out of expected range: {metrics[key]}"

    model_path = Path(ns["model_path"])
    assert model_path.exists(), f"Saved joblib file not found at {model_path}"
    assert ns.get("reloaded_model") is not None, "Reloaded model must not be None"

    preds = list(ns.get("predictions", []))
    assert len(preds) == 5, "predictions must contain 5 rows"
    assert all(p in (0, 1) for p in preds), "predictions must be binary 0 or 1"
