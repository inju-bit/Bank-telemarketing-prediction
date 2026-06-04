"""
predict.py
==========
Load the trained, tuned XGBoost pipeline (saved as a .joblib) and use it.

What this script does:
  1. Loads models/xgboost_tuned_pipeline.joblib
  2. Prints the pipeline structure + tuned hyperparameters
  3. Scores client records (predicts subscription probability)
  4. Applies the profit-optimal decision threshold (0.345) to flag
     who to call, and writes the results to reports/predictions.csv

Usage
-----
    # Score the built-in dataset (demo):
    python predict.py

    # Score your own file (same columns as the training data, ';' separated):
    python predict.py path/to/new_clients.csv

Requirements: joblib, xgboost, scikit-learn, pandas
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths (work whether you run from the project root or from src/)
# --------------------------------------------------------------------------- #
THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
MODEL_PATH = ROOT / "models" / "xgboost_tuned_pipeline.joblib"
DEFAULT_DATA = ROOT / "data" / "bank-additional-full.csv"
OUTPUT_PATH = ROOT / "reports" / "predictions.csv"

# Profit-optimal threshold found during training (see reports/results.json).
# A client is flagged "call" if predicted probability >= this value.
DECISION_THRESHOLD = 0.345

# Columns that are not model inputs and must be dropped before scoring.
DROP_BEFORE_SCORING = ["y", "duration"]  # 'y' = true label, 'duration' = leakage


def load_model():
    """Open the saved .joblib pipeline."""
    if not MODEL_PATH.exists():
        sys.exit(f"ERROR: model not found at {MODEL_PATH}\n"
                 f"Run train.py first to create it.")
    print(f"Loading model from: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)


def describe_model(model):
    """Print what's inside the pipeline."""
    print("\n" + "=" * 60)
    print("MODEL CONTENTS")
    print("=" * 60)
    print("Pipeline steps :", list(model.named_steps.keys()))
    clf = model.named_steps["classifier"]
    params = clf.get_params()
    print("\nTuned XGBoost hyperparameters:")
    for k in ["n_estimators", "max_depth", "learning_rate",
              "min_child_weight", "subsample", "colsample_bytree"]:
        print(f"  {k:<18}: {params.get(k)}")


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering the model expects.

    Mirrors data_preprocessing.engineer_features so the saved scaler/encoder
    receive exactly the columns they were fitted on.
    """
    df = df.copy()
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df.loc[df["pdays"] == 999, "pdays"] = 0
    df = df.drop(columns=[c for c in DROP_BEFORE_SCORING if c in df.columns],
                 errors="ignore")
    return df


def main():
    # Which data to score: a file passed on the command line, else the demo set.
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA
    if not data_path.exists():
        sys.exit(f"ERROR: data file not found at {data_path}")

    model = load_model()
    describe_model(model)

    print("\n" + "=" * 60)
    print("SCORING")
    print("=" * 60)
    raw = pd.read_csv(data_path, sep=";")
    print(f"Loaded {len(raw):,} records from {data_path.name}")

    features = prepare_features(raw)
    proba = model.predict_proba(features)[:, 1]           # P(subscribe)
    decision = (proba >= DECISION_THRESHOLD).astype(int)  # 1 = call this client

    # Build a tidy results table.
    results = raw.copy()
    results["subscribe_probability"] = proba.round(4)
    results["recommended_action"] = [
        "CALL" if d == 1 else "skip" for d in decision
    ]

    n_call = int(decision.sum())
    print(f"\nThreshold for 'CALL' : {DECISION_THRESHOLD}")
    print(f"Clients flagged CALL : {n_call:,} of {len(raw):,} "
          f"({n_call / len(raw) * 100:.1f}%)")
    print(f"Mean predicted prob  : {proba.mean():.4f}")

    # Show the 10 highest-probability clients.
    cols = ["age", "job", "subscribe_probability", "recommended_action"]
    cols = [c for c in cols if c in results.columns]
    print("\nTop 10 clients by subscription probability:")
    print(results.sort_values("subscribe_probability", ascending=False)
          [cols].head(10).to_string(index=False))

    results.to_csv(OUTPUT_PATH, index=False)
    print(f"\nFull predictions written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
