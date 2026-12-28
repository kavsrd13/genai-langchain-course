"""Build L2.2 (MLflow Experiment Tracking) and L2.3 (FLAML AutoML + MLflow) labs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nb_utils import BOOTSTRAP_CODE, lab_check_cell, save_notebook


def build_mlflow_flaml_labs() -> list[Path]:
    created: list[Path] = []

    # ------------------------------------------------------------------
    # L2.2: Experiment Tracking with MLflow on customer_churn.csv
    # ------------------------------------------------------------------
    l22_intro = (
        "# Lab L2.2: Experiment Tracking with MLflow\n\n"
        "- **Estimated time:** 25 minutes\n"
        "- **Objective:** Train a `LogisticRegression` churn classifier on `data/customer_churn.csv` and track "
        "parameters, metrics, and the model artifact with **MLflow**.\n\n"
        "### Background\n"
        "When iterating on features or hyperparameters, ad-hoc print statements quickly get lost. **MLflow** records "
        "every training run's parameters, metrics, and serialized model in a queryable tracking store and web UI.\n\n"
        "### Steps\n"
        "1. Complete **Step 0** below if you haven't cloned the repo and verified `setup_check.py` yet.\n"
        "2. *(Optional Live UI)* Open a second terminal in `genai-langchain-course/` and run:\n"
        "   ```bash\n"
        "   python -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow_tracking.db\n"
        "   ```\n"
        "   Then set `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` (otherwise this notebook uses a self-contained local SQLite store automatically).\n"
        "3. Load `data/customer_churn.csv` and split into stratified train/test sets.\n"
        "4. Configure `mlflow.set_tracking_uri(...)`, `mlflow.set_experiment('MLflow Churn Quickstart')`, and `mlflow.sklearn.autolog()`.\n"
        "5. Train `LogisticRegression` inside `with mlflow.start_run(...) as run:` and log test metrics (`test_accuracy`, `test_precision`, `test_recall`, `test_f1`).\n"
        "6. Query the run back using `mlflow.get_run(run.info.run_id)` and `mlflow.search_runs(...)`, save (`Ctrl+S`), and run the check cell."
    )

    l22_setup = '''import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "tenure_months",
    "monthly_spend",
    "support_tickets",
    "days_since_last_order",
    "loyalty_member",
]

data_path = COURSE_ROOT / "data" / "customer_churn.csv"
df = pd.read_csv(data_path)
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["churned"], test_size=0.25, random_state=42, stratify=df["churned"]
)

# Use a live MLflow server if MLFLOW_TRACKING_URI is set; otherwise use a local SQLite store
default_db = Path(tempfile.mkdtemp(prefix="mlflow_l22_")) / "mlflow_tracking.db"
tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{default_db.as_posix()}")
print("Dataset rows:", len(df), "| Train:", len(X_train), "| Test:", len(X_test))
print("Tracking URI:", tracking_uri)'''

    l22_starter = '''# Step 1: Point MLflow to tracking_uri, set experiment "MLflow Churn Quickstart", and enable sklearn autologging
# TODO: Call mlflow.set_tracking_uri(tracking_uri), mlflow.set_experiment("MLflow Churn Quickstart"), and mlflow.sklearn.autolog()

params = {"solver": "lbfgs", "max_iter": 1000, "random_state": 42}
run_id = None
metrics: dict[str, float] = {}
runs_df = pd.DataFrame()

# TODO: Start an MLflow run named "churn-logistic-regression", fit LogisticRegression(**params),
# predict on X_test, compute test_accuracy/test_precision/test_recall/test_f1, and call mlflow.log_metrics(metrics).
# Then query runs_df = mlflow.search_runs(experiment_names=["MLflow Churn Quickstart"]).

print("Run ID:", run_id)
print("Metrics:", metrics)
runs_df'''

    l22_solution = '''mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("MLflow Churn Quickstart")
mlflow.sklearn.autolog(log_models=True)

params = {"solver": "lbfgs", "max_iter": 1000, "random_state": 42}

with mlflow.start_run(run_name="churn-logistic-regression") as run:
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
    }
    mlflow.log_metrics(metrics)
    run_id = run.info.run_id

logged_run = mlflow.get_run(run_id)
runs_df = mlflow.search_runs(experiment_names=["MLflow Churn Quickstart"])

print(f"Run ID: {run_id}")
print(f"Logged params count: {len(logged_run.data.params)}")
for name, value in metrics.items():
    print(f"  {name}: {value:.4f}")
runs_df[["run_id", "status", "metrics.test_accuracy", "metrics.test_f1"]]'''

    l22_expected = (
        "### Expected Output\n"
        "`run_id` is a non-empty MLflow run ID, `metrics` includes `test_accuracy`, `test_precision`, `test_recall`, "
        "and `test_f1`, and `runs_df` contains at least 1 logged run.\n\n"
        "### Optional Stretch\n"
        "Start the MLflow UI (`python -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow_tracking.db`), "
        "run a second `LogisticRegression(C=0.2)` experiment, and compare both runs at `http://127.0.0.1:5000`."
    )

    for folder, body in [("starter", l22_starter), ("solutions", l22_solution)]:
        rel = f"labs/{folder}/L2_2_mlflow_experiment_tracking.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l22_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l22_setup),
            ("code", body),
            ("markdown", l22_expected),
            ("code", lab_check_cell("L2_2", rel)),
        ]))

    # ------------------------------------------------------------------
    # L2.3: AutoML Churn Classification with FLAML + MLflow Tracking
    # ------------------------------------------------------------------
    l23_intro = (
        "# Lab L2.3: AutoML Churn Classification with FLAML & MLflow\n\n"
        "- **Estimated time:** 30 minutes\n"
        "- **Objective:** Use **FLAML** (`flaml.AutoML`) on `data/customer_churn.csv` to automatically search algorithms "
        "and hyperparameters within a fixed time budget, and log the winning model, metrics, confusion matrix, and trial log to **MLflow**.\n\n"
        "### Background\n"
        "**FLAML** (Fast and Lightweight AutoML) searches across learners like LightGBM, XGBoost, Random Forest, and "
        "Extra Trees efficiently under a wall-clock `time_budget`. Pairing FLAML with MLflow gives you reproducible, "
        "auditable AutoML runs.\n\n"
        "### Steps\n"
        "1. Complete **Step 0** below if setting up from scratch (ensure `flaml[automl]==2.8.0` and `mlflow==3.19.0` are installed via `requirements.txt`).\n"
        "2. *(Optional Live UI)* Start the MLflow server in a separate terminal if you want to inspect artifacts in the browser (`http://127.0.0.1:5000`).\n"
        "3. Load `data/customer_churn.csv` and split 75/25 stratified (`random_state=42`).\n"
        "4. Configure `AutoML()` for `task='classification'`, `metric='f1'`, `time_budget=15`, `eval_method='holdout'`, `seed=42`, `mlflow_logging=False`.\n"
        "5. Evaluate on `X_test` (`validation_f1`, `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `test_roc_auc`).\n"
        "6. Log params, metrics, `best_config.json`, `test_confusion_matrix.json`, `flaml_trials.log`, and the FLAML model (`mlflow.sklearn.log_model(...)`), save (`Ctrl+S`), and run the check cell."
    )

    l23_setup = '''import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from flaml import AutoML
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURES = [
    "tenure_months",
    "monthly_spend",
    "support_tickets",
    "days_since_last_order",
    "loyalty_member",
]

dataset_path = COURSE_ROOT / "data" / "customer_churn.csv"
data = pd.read_csv(dataset_path)
X_train, X_test, y_train, y_test = train_test_split(
    data[FEATURES], data["churned"], test_size=0.25, random_state=42, stratify=data["churned"]
)

time_budget = int(os.environ.get("FLAML_TIME_BUDGET", "15"))
default_db = Path(tempfile.mkdtemp(prefix="mlflow_l23_")) / "mlflow_tracking.db"
tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{default_db.as_posix()}")
print(f"Loaded {len(data)} churn rows | Time budget: {time_budget}s")'''

    l23_starter = '''# TODO 1: Configure MLflow tracking URI and set experiment "Customer Churn AutoML"
# mlflow.set_tracking_uri(tracking_uri)
# mlflow.set_experiment("Customer Churn AutoML")

automl = AutoML()
metrics: dict[str, float] = {}
best_estimator = None
run_id = None

# TODO 2: Inside a TemporaryDirectory and `with mlflow.start_run(run_name="flaml-churn-classification") as run:`:
#   - Fit `automl.fit(X_train=X_train, y_train=y_train, task="classification", metric="f1",
#     time_budget=time_budget, eval_method="holdout", seed=42, n_jobs=1, verbose=1,
#     log_file_name=str(trial_log), log_type="all", mlflow_logging=False)`
#   - Compute `predictions = automl.predict(X_test)` and `probabilities = automl.predict_proba(X_test)[:, 1]`
#   - Populate `metrics` with validation_f1, test_accuracy, test_precision, test_recall, test_f1, test_roc_auc
#   - Log params, metrics, best_config.json, test_confusion_matrix.json, trial_log artifact, and model via mlflow.sklearn.log_model

print("Best estimator:", best_estimator)
print("Metrics:", metrics)'''

    l23_solution = '''mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("Customer Churn AutoML")

with tempfile.TemporaryDirectory(prefix="flaml-churn-") as temp_dir:
    trial_log = Path(temp_dir) / "flaml_trials.log"
    with mlflow.start_run(run_name="flaml-churn-classification") as run:
        automl = AutoML()
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            task="classification",
            metric="f1",
            time_budget=time_budget,
            eval_method="holdout",
            seed=42,
            n_jobs=1,
            verbose=1,
            log_file_name=str(trial_log),
            log_type="all",
            mlflow_logging=False,
        )

        predictions = automl.predict(X_test)
        probabilities = automl.predict_proba(X_test)[:, 1]
        metrics = {
            "validation_f1": float(1 - automl.best_loss),
            "test_accuracy": float(accuracy_score(y_test, predictions)),
            "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
            "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
            "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
        }
        mlflow.log_params(
            {
                "best_estimator": automl.best_estimator,
                "time_budget_seconds": time_budget,
                "optimization_metric": "f1",
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(automl.best_config, "best_config.json")
        mlflow.log_dict(
            {"labels": [0, 1], "matrix": confusion_matrix(y_test, predictions).tolist()},
            "test_confusion_matrix.json",
        )
        mlflow.log_artifact(str(trial_log))
        mlflow.sklearn.log_model(
            automl,
            name="model",
            input_example=X_test.head(3),
            serialization_format="cloudpickle",
        )
        run_id = run.info.run_id
        best_estimator = automl.best_estimator

logged_run = mlflow.get_run(run_id)
print(f"Run ID: {run_id}")
print(f"Best estimator: {best_estimator}")
print(f"Best config: {automl.best_config}")
for name, value in metrics.items():
    print(f"  {name}: {value:.4f}")'''

    l23_expected = (
        "### Expected Output\n"
        "`best_estimator` is a non-empty estimator name (e.g. `lgbm`, `xgboost`, `rf`, or `extra_tree`), "
        "`metrics` contains all 6 keys (`test_f1` & `test_roc_auc` > 0.65), and `logged_run` contains the logged params & metrics.\n\n"
        "### Optional Stretch\n"
        "Set `FLAML_TIME_BUDGET=60` and restrict `estimator_list=['lgbm', 'rf', 'xgboost']` to compare accuracy vs search speed."
    )

    for folder, body in [("starter", l23_starter), ("solutions", l23_solution)]:
        rel = f"labs/{folder}/L2_3_flaml_automl_churn.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l23_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l23_setup),
            ("code", body),
            ("markdown", l23_expected),
            ("code", lab_check_cell("L2_3", rel)),
        ]))

    return created


if __name__ == "__main__":
    labs = build_mlflow_flaml_labs()
    print(f"Created {len(labs)} MLflow & FLAML lab notebooks.")
