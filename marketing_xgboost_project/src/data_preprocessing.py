"""
data_preprocessing.py
=====================
Loading, cleaning, and feature-engineering utilities.

Design choices
--------------
* "unknown" string tokens are treated as a genuine category rather than imputed.
  In this dataset "unknown" is informative (e.g. clients who decline to state a
  default status behave differently), so collapsing it into the mode would
  destroy signal. The one-hot encoder therefore keeps it as its own column.
* 'pdays' uses the sentinel 999 to mean "not previously contacted". We add an
  explicit boolean flag so the model is not forced to treat 999 as a large
  numeric distance.
* All transformation logic is wrapped in an sklearn ColumnTransformer so the
  exact same steps are applied to train and test folds without leakage.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def load_raw() -> pd.DataFrame:
    """Read the semicolon-delimited UCI file into a DataFrame."""
    df = pd.read_csv(config.RAW_DATA_PATH, sep=";")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features and drop the leakage column.

    Returns a copy; the input frame is left untouched.
    """
    df = df.copy()

    # Explicit "was this client previously contacted?" flag.
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    # Replace the 999 sentinel with 0 so the scaler is not skewed by it; the
    # flag above preserves the information that contact never happened.
    df.loc[df["pdays"] == 999, "pdays"] = 0

    # Drop leakage feature(s).
    df = df.drop(columns=config.LEAKAGE_FEATURES, errors="ignore")

    return df


def split_X_y(df: pd.DataFrame):
    """Separate features from the binary target (1 = subscribed)."""
    y = (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)
    X = df.drop(columns=[config.TARGET])
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: scale numerics, one-hot encode categoricals.

    The engineered 'was_contacted_before' flag is numeric and passed through.
    """
    numeric_features = config.NUMERIC_FEATURES + ["was_contacted_before"]

    numeric_pipe = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_pipe = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


if __name__ == "__main__":
    # Smoke test
    raw = load_raw()
    feat = engineer_features(raw)
    X, y = split_X_y(feat)
    print("Raw shape          :", raw.shape)
    print("After engineering  :", feat.shape)
    print("Feature matrix     :", X.shape)
    print("Positive rate      : %.4f" % y.mean())
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    print("Transformed matrix :", Xt.shape)
