"""
train.py
========
End-to-end training and evaluation pipeline.

Stages
------
1. Load + engineer features, stratified train/test split.
2. Baseline XGBoost (sensible defaults + class-imbalance weighting).
3. GridSearchCV hyperparameter optimisation (5-fold, ROC-AUC).
4. Evaluate baseline vs tuned model on the held-out test set.
5. Business-driven decision-threshold optimisation (expected profit).
6. SHAP explainability.
7. Persist the fitted pipeline and a machine-readable results.json.

Metrics: we report Accuracy (because it was the original brief) alongside the
metrics that actually matter under 1:8 class imbalance -- ROC-AUC, PR-AUC
(average precision), precision, recall and F1. Accuracy alone is misleading
here: a model that always predicts "no" scores 88.7% accuracy yet is useless.
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config
from data_preprocessing import (
    build_preprocessor,
    engineer_features,
    load_raw,
    split_X_y,
)

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 150
RESULTS: dict = {}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def evaluate(name, model, X_test, y_test, threshold=0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
        "threshold": round(float(threshold), 4),
    }
    print(f"\n[{name}]  threshold={threshold:.3f}")
    for k, v in metrics.items():
        print(f"   {k:<10}: {v}")
    return metrics


def scale_pos_weight(y) -> float:
    neg, pos = (y == 0).sum(), (y == 1).sum()
    return float(neg / pos)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_confusion(y_test, pred, title, fname):
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=15)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No", "Yes"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No", "Yes"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.savefig(config.FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr(y_test, proba_base, proba_tuned):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # ROC
    for proba, label, color in [
        (proba_base, "Baseline", "#888888"),
        (proba_tuned, "Tuned (GridSearchCV)", "#2E5EAA"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        axes[0].plot(fpr, tpr, color=color, lw=2.5, label=f"{label} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve")
    axes[0].legend(loc="lower right")

    # PR
    for proba, label, color in [
        (proba_base, "Baseline", "#888888"),
        (proba_tuned, "Tuned (GridSearchCV)", "#2E5EAA"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        axes[1].plot(rec, prec, color=color, lw=2.5, label=f"{label} (AP={ap:.3f})")
    axes[1].axhline(y_test.mean(), color="#E07A3F", ls="--",
                    label=f"Baseline rate ({y_test.mean():.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve")
    axes[1].legend(loc="upper right")

    fig.savefig(config.FIG_DIR / "07_roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)


def optimise_threshold(y_test, proba):
    """Pick the probability threshold that maximises expected campaign profit.

    profit = (#true positives * value) - (#contacts * cost)
    where 'contacts' = everyone we predict will subscribe.
    """
    v, c = config.VALUE_PER_CONVERSION, config.COST_PER_CONTACT
    thresholds = np.linspace(0.05, 0.95, 181)
    profits = []
    for t in thresholds:
        pred = proba >= t
        tp = int(((pred == 1) & (y_test == 1)).sum())
        contacts = int(pred.sum())
        profits.append(tp * v - contacts * c)
    profits = np.array(profits)
    best_idx = int(profits.argmax())
    best_t = float(thresholds[best_idx])

    # profit at the naive 0.5 threshold and at "call everyone"
    pred_all = np.ones_like(y_test)
    profit_call_all = int((y_test == 1).sum()) * v - len(y_test) * c

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, profits, color="#2E5EAA", lw=2.5)
    ax.axvline(best_t, color="#E07A3F", ls="--",
               label=f"Optimal threshold = {best_t:.2f}")
    ax.axhline(profit_call_all, color="#888888", ls=":",
               label=f"Call-everyone profit = £{profit_call_all:,.0f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Expected test-set profit (£)")
    ax.set_title("Threshold optimisation for campaign profit")
    ax.legend()
    fig.savefig(config.FIG_DIR / "09_threshold_profit.png", bbox_inches="tight")
    plt.close(fig)

    return best_t, float(profits[best_idx]), float(profit_call_all)


def shap_analysis(pipeline, X_test):
    """TreeExplainer SHAP on a sample; saves a summary bar + beeswarm plot."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = pre.get_feature_names_out()

    sample = X_test.sample(min(2000, len(X_test)), random_state=config.RANDOM_STATE)
    X_trans = pre.transform(sample)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_trans)

    # Beeswarm
    plt.figure()
    shap.summary_plot(shap_values, X_trans, feature_names=feature_names,
                      show=False, max_display=15)
    plt.title("SHAP feature impact (beeswarm)")
    plt.savefig(config.FIG_DIR / "08_shap_beeswarm.png", bbox_inches="tight")
    plt.close()

    # Mean |SHAP| bar
    plt.figure()
    shap.summary_plot(shap_values, X_trans, feature_names=feature_names,
                      plot_type="bar", show=False, max_display=15)
    plt.title("Mean absolute SHAP value (global importance)")
    plt.savefig(config.FIG_DIR / "08b_shap_bar.png", bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:15]
    top = [{"feature": str(feature_names[i]), "mean_abs_shap": round(float(mean_abs[i]), 4)}
           for i in order]
    return top


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    print("=" * 70)
    print("BANK TELEMARKETING RESPONSE PREDICTION  |  XGBoost pipeline")
    print("=" * 70)

    # ---- 1. Data ---------------------------------------------------------- #
    df = engineer_features(load_raw())
    X, y = split_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE,
    )
    print(f"\nTrain: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    spw = scale_pos_weight(y_train)
    print(f"scale_pos_weight (neg/pos): {spw:.2f}")
    RESULTS["dataset"] = {
        "n_rows": int(len(df)),
        "n_features_raw": int(X.shape[1]),
        "subscription_rate": round(float(y.mean()), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "scale_pos_weight": round(spw, 2),
    }

    base_xgb_kwargs = dict(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=spw,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )

    # ---- 2. Baseline ------------------------------------------------------ #
    print("\n" + "-" * 70 + "\nStage 2: Baseline XGBoost\n" + "-" * 70)
    baseline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            **base_xgb_kwargs)),
    ])
    baseline.fit(X_train, y_train)
    base_metrics = evaluate("Baseline @0.5", baseline, X_test, y_test)
    RESULTS["baseline"] = base_metrics

    # ---- 3. GridSearchCV -------------------------------------------------- #
    print("\n" + "-" * 70 + "\nStage 3: GridSearchCV optimisation\n" + "-" * 70)
    n_combos = np.prod([len(v) for v in config.PARAM_GRID.values()])
    print(f"Grid: {int(n_combos)} combinations x {config.CV_FOLDS} folds "
          f"= {int(n_combos)*config.CV_FOLDS} fits")

    search_pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", XGBClassifier(**base_xgb_kwargs)),
    ])
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    grid = GridSearchCV(
        search_pipe, config.PARAM_GRID, scoring="roc_auc",
        cv=cv, n_jobs=-1, verbose=1, refit=True,
    )
    t_grid = time.time()
    grid.fit(X_train, y_train)
    grid_secs = time.time() - t_grid
    print(f"\nGridSearchCV finished in {grid_secs:.1f}s")
    print(f"Best CV ROC-AUC : {grid.best_score_:.4f}")
    print("Best params     :")
    best_params = {k.replace('classifier__', ''): v
                   for k, v in grid.best_params_.items()}
    for k, v in best_params.items():
        print(f"   {k}: {v}")

    tuned = grid.best_estimator_
    tuned_metrics = evaluate("Tuned @0.5", tuned, X_test, y_test)
    RESULTS["tuned"] = tuned_metrics
    RESULTS["grid_search"] = {
        "best_cv_roc_auc": round(float(grid.best_score_), 4),
        "best_params": best_params,
        "n_fits": int(n_combos) * config.CV_FOLDS,
        "seconds": round(grid_secs, 1),
    }

    # ---- 4. Curves + confusion ------------------------------------------- #
    proba_base = baseline.predict_proba(X_test)[:, 1]
    proba_tuned = tuned.predict_proba(X_test)[:, 1]
    plot_roc_pr(y_test, proba_base, proba_tuned)
    plot_confusion(y_test, (proba_tuned >= 0.5).astype(int),
                   "Tuned model confusion matrix (threshold 0.5)",
                   "10_confusion_tuned.png")

    # ---- 5. Threshold optimisation --------------------------------------- #
    print("\n" + "-" * 70 + "\nStage 5: Business threshold optimisation\n" + "-" * 70)
    best_t, best_profit, profit_all = optimise_threshold(y_test, proba_tuned)
    profit_metrics = evaluate("Tuned @optimal", tuned, X_test, y_test, threshold=best_t)
    uplift = best_profit - profit_all
    print(f"\nExpected profit @optimal threshold : £{best_profit:,.0f}")
    print(f"Expected profit calling everyone   : £{profit_all:,.0f}")
    print(f"Profit uplift vs call-everyone     : £{uplift:,.0f} "
          f"({uplift/abs(profit_all)*100:+.1f}%)")
    RESULTS["business"] = {
        "value_per_conversion": config.VALUE_PER_CONVERSION,
        "cost_per_contact": config.COST_PER_CONTACT,
        "optimal_threshold": round(best_t, 3),
        "profit_optimal": round(best_profit, 0),
        "profit_call_everyone": round(profit_all, 0),
        "profit_uplift": round(uplift, 0),
        "metrics_at_optimal": profit_metrics,
    }

    # ---- 6. SHAP ---------------------------------------------------------- #
    print("\n" + "-" * 70 + "\nStage 6: SHAP explainability\n" + "-" * 70)
    top_shap = shap_analysis(tuned, X_test)
    print("Top 10 features by mean |SHAP|:")
    for row in top_shap[:10]:
        print(f"   {row['feature']:<28} {row['mean_abs_shap']}")
    RESULTS["shap_top_features"] = top_shap

    # ---- 7. Persist ------------------------------------------------------- #
    print("\n" + "-" * 70 + "\nStage 7: Persisting artifacts\n" + "-" * 70)
    model_path = config.MODEL_DIR / "xgboost_tuned_pipeline.joblib"
    joblib.dump(tuned, model_path)
    print(f"  model  -> {model_path.name}")

    # Classification report as text
    report = classification_report(
        y_test, (proba_tuned >= best_t).astype(int),
        target_names=["no", "yes"], digits=4)
    (config.REPORT_DIR / "classification_report.txt").write_text(report)
    print("  text   -> classification_report.txt")

    RESULTS["runtime_seconds"] = round(time.time() - t0, 1)
    with open(config.REPORT_DIR / "results.json", "w") as f:
        json.dump(RESULTS, f, indent=2)
    print("  json   -> results.json")

    print(f"\nDONE in {RESULTS['runtime_seconds']}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
