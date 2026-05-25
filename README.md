# Basic ML Experiment Tracking

This repository demonstrates a lightweight experiment tracking workflow for a simple machine learning model.

## What it does

- Uses the built-in Iris dataset from scikit-learn
- Trains a `RandomForestClassifier`
- Logs hyperparameters such as `n_estimators`, `max_depth`, `random_state`, and `test_size`
- Logs metrics such as `accuracy` and `macro_f1`
- Saves the trained model artifact as a `.joblib` file
- Stores experiment logs in both JSONL and CSV formats

## Project structure

```text
.
├── train.py
├── requirements.txt
├── experiments/
│   ├── experiment_log.csv
│   └── experiment_log.jsonl
├── models/
│   └── iris_random_forest_<run_id>.joblib
└── screenshots/
    └── logged_experiment_data.png
```

## How to run

```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows

pip install -r requirements.txt
python train.py
```

## How to view logged experiment data

Open either of these files after running the script:

```text
experiments/experiment_log.csv
experiments/experiment_log.jsonl
```

The CSV is easiest to inspect in Excel, Google Sheets, VS Code, or any text editor.

## Example output

The script prints the run ID, metrics, log file paths, and model artifact path after each training run.
