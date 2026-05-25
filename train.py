"""
Basic experiment tracking example using scikit-learn + custom CSV/JSON logger.

Dataset: Iris
Model: RandomForestClassifier
Tracking:
  - Hyperparameters are written to experiments/experiment_log.jsonl and experiment_log.csv
  - Metrics are written to the same log files
  - Trained model artifact is saved under models/
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


EXPERIMENT_DIR = Path("experiments")
MODEL_DIR = Path("models")
JSONL_LOG = EXPERIMENT_DIR / "experiment_log.jsonl"
CSV_LOG = EXPERIMENT_DIR / "experiment_log.csv"


def flatten_for_csv(record: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested params/metrics so the record is easy to inspect in a CSV file."""
    flat_record = {
        "run_id": record["run_id"],
        "timestamp_utc": record["timestamp_utc"],
        "dataset": record["dataset"],
        "model_name": record["model_name"],
        "artifact_path": record["artifact_path"],
    }

    for key, value in record["hyperparameters"].items():
        flat_record[f"param_{key}"] = value

    for key, value in record["metrics"].items():
        flat_record[f"metric_{key}"] = value

    return flat_record


def log_experiment(record: Dict[str, Any]) -> None:
    """Append one experiment run to JSONL and CSV logs."""
    EXPERIMENT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    with JSONL_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=None) + "\n")

    csv_row = flatten_for_csv(record)
    file_exists = CSV_LOG.exists()

    with CSV_LOG.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(csv_row)


def main() -> None:
    # 1. Load a small built-in dataset.
    iris = load_iris()
    X, y = iris.data, iris.target

    # 2. Define hyperparameters for this training run.
    hyperparameters = {
        "n_estimators": 100,
        "max_depth": 3,
        "random_state": 42,
        "test_size": 0.2,
    }

    # 3. Split data into train/test sets for reproducible evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=hyperparameters["test_size"],
        random_state=hyperparameters["random_state"],
        stratify=y,
    )

    # 4. Train a simple model.
    model = RandomForestClassifier(
        n_estimators=hyperparameters["n_estimators"],
        max_depth=hyperparameters["max_depth"],
        random_state=hyperparameters["random_state"],
    )
    model.fit(X_train, y_train)

    # 5. Evaluate model performance.
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
    }

    # 6. Save the trained model as an artifact.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    artifact_path = MODEL_DIR / f"iris_random_forest_{run_id}.joblib"
    joblib.dump(model, artifact_path)

    # 7. Log experiment metadata, hyperparameters, metrics, and artifact path.
    experiment_record = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Iris",
        "model_name": "RandomForestClassifier",
        "hyperparameters": hyperparameters,
        "metrics": metrics,
        "artifact_path": str(artifact_path),
    }

    log_experiment(experiment_record)

    print("Experiment tracking complete.")
    print(f"Run ID: {run_id}")
    print(f"Metrics: {metrics}")
    print(f"Logs saved to: {JSONL_LOG} and {CSV_LOG}")
    print(f"Model artifact saved to: {artifact_path}")


if __name__ == "__main__":
    main()
