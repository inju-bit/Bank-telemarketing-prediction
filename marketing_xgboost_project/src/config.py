"""
config.py
=========
Central configuration for the Bank Telemarketing Response Prediction project.

All paths, column groupings, and modelling constants live here so that every
script in the pipeline shares a single source of truth.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Directory layout
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

for _d in (FIG_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH = DATA_DIR / "bank-additional-full.csv"

# --------------------------------------------------------------------------- #
# Target
# --------------------------------------------------------------------------- #
TARGET = "y"
POSITIVE_LABEL = "yes"

# --------------------------------------------------------------------------- #
# Feature groupings
# --------------------------------------------------------------------------- #
# NOTE on data leakage:
# 'duration' is the call length in seconds. The dataset authors warn that it is
# only known AFTER a call has finished, by which point the outcome is already
# decided. Including it produces an unrealistically high score that cannot be
# reproduced in production (the model would need a feature it can never observe
# before deciding whom to call). We therefore DROP it for the deployable model
# and quantify its leakage effect separately in the report.
LEAKAGE_FEATURES = ["duration"]

NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

# Values that are semantically "missing" even though stored as a string.
UNKNOWN_TOKEN = "unknown"

# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Hyperparameter grid for GridSearchCV.
PARAM_GRID = {
    "classifier__n_estimators": [300, 600],
    "classifier__max_depth": [4, 6, 8],
    "classifier__learning_rate": [0.03, 0.1],
    "classifier__min_child_weight": [1, 5],
    "classifier__subsample": [0.8],
    "classifier__colsample_bytree": [0.8],
}

# Business cost-benefit assumptions used for threshold optimisation.
# These are illustrative figures for a term-deposit campaign and are documented
# in the report so the reader can substitute their own economics.
VALUE_PER_CONVERSION = 80.0   # expected margin (GBP) from one subscription
COST_PER_CONTACT = 5.0        # cost (GBP) of one telemarketing contact
