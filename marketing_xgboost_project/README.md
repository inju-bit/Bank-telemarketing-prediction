# Predicting Bank Telemarketing Success with XGBoost

**An end-to-end marketing-analytics pipeline that predicts which clients will subscribe to a term deposit, optimises the model with `GridSearchCV`, and translates the predictions into a profit-maximising contact strategy.**

---

## 1. Project at a glance

| | |
|---|---|
| **Problem** | Direct telemarketing campaigns are expensive. The bank wants to call only the clients most likely to subscribe to a term deposit, instead of calling everyone. |
| **Data** | UCI *Bank Marketing* dataset — **41,188 real campaign records**, 20 features, from a Portuguese bank (May 2008 – Nov 2010). Source: Moro, Cortez & Rita (2014). |
| **Task** | Binary classification — will a client subscribe (`yes` / `no`)? |
| **Core challenge** | Severe class imbalance (only **11.3%** subscribe) and a hidden data-leakage trap (`duration`). |
| **Model** | `XGBoost` with class-imbalance weighting, tuned via 5-fold `GridSearchCV` (120 model fits). |
| **Explainability** | `SHAP` (TreeExplainer) for global and local feature attribution. |
| **Business layer** | Decision-threshold optimisation against a cost/benefit model → **+29.5% campaign profit** vs calling everyone. |

---

## 2. Headline results

The model was tuned on **ROC-AUC** rather than accuracy, because under 1:8 imbalance accuracy is misleading — a model that blindly predicts "no" already scores **88.7%** accuracy while finding *zero* subscribers.

| Metric (held-out test set, n = 8,238) | Baseline XGBoost | Tuned (GridSearchCV) |
|---|---|---|
| **ROC-AUC** | 0.7955 | **0.8153** |
| **PR-AUC (avg. precision)** | 0.4701 | **0.4872** |
| Recall (subscribers found) | 0.620 | **0.660** |
| Accuracy | 0.853 | 0.840 |
| Best CV ROC-AUC | — | 0.7969 |

> **Why accuracy dips slightly while ROC-AUC rises:** tuning improved the model's *ranking* ability (it separates subscribers from non-subscribers better, which is what ROC-AUC and PR-AUC measure). Raw accuracy is dominated by the 88.7% majority class and is not the right success metric for an imbalanced targeting problem. This distinction is the whole point of the project.

**Best hyperparameters found by GridSearchCV:**
`n_estimators=300`, `max_depth=4`, `learning_rate=0.03`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`.

---

## 3. The business punchline

A good ROC-AUC is not the deliverable — *more profit* is. Using an illustrative campaign economics model (£80 expected margin per subscription, £5 cost per call), the optimal decision threshold is **0.345**, not the default 0.5:

| Strategy | Expected test-set profit |
|---|---|
| Call **everyone** (8,238 clients) | £33,050 |
| Call only model-flagged clients @ threshold 0.345 | **£42,785** |
| **Profit uplift** | **+£9,735 (+29.5%)** |

![Threshold optimisation](figures/09_threshold_profit.png)

At the profit-optimal threshold the model **captures 80% of all subscribers** (recall = 0.80) while contacting far fewer people than a blanket campaign.

---

## 4. The data-leakage finding (the part that signals seniority)

The dataset contains a feature called `duration` — the length of the marketing call in seconds. It is enormously predictive… and **completely unusable in production**:

> You only know how long a call lasted *after* it has finished — by which point the client has already said yes or no. A model trained on `duration` needs a feature it can never observe at decision time.

I quantified the trap by training the model both ways:

| Model | ROC-AUC | Accuracy | Deployable? |
|---|---|---|---|
| **With `duration`** | 0.9499 | 0.8864 | ❌ Data leakage |
| **Without `duration`** (this project) | 0.8153 | 0.8403 | ✅ Yes |

Reporting the 0.95 number would have looked more impressive on a CV — and would have been wrong. The deployable 0.82 is the honest, defensible result.

---

## 5. What drives a subscription? (SHAP)

![SHAP beeswarm](figures/08_shap_beeswarm.png)

The top drivers are macro-economic and contact-history signals, not demographics:

1. **`nr.employed`** (number of people employed) — *low* employment (recessionary periods) strongly increases subscription likelihood; clients save more when the economy is weak.
2. **`euribor3m`** (3-month Euribor rate) — *low* interbank rates push clients toward fixed deposits.
3. **`emp.var.rate`** (employment variation rate) — same economic-cycle story.
4. **`contact = cellular`** — clients reached on mobile convert better than landline.
5. **`campaign`** (number of contacts this campaign) — *more* calls *reduce* the odds; over-contacting backfires.
6. **`poutcome = success`** — a previous successful campaign is a powerful positive signal.

**Actionable takeaways for the marketing team:**
- Lean into campaigns during low-rate / weak-employment windows.
- Prioritise mobile contact channels.
- Cap the number of contacts per client — diminishing and then negative returns.
- Re-target clients who converted in a previous campaign.

---

## 6. Exploratory analysis highlights

| Class imbalance | Subscription rate by month |
|---|---|
| ![target](figures/01_target_balance.png) | ![month](figures/03_rate_by_month.png) |

| Subscription rate by previous outcome | Correlation structure |
|---|---|
| ![poutcome](figures/04_rate_by_poutcome.png) | ![corr](figures/06_correlation_heatmap.png) |

---

## 7. Methodology (pipeline)

```
raw CSV (41,188 × 21)
   │
   ├─ feature engineering
   │     • was_contacted_before flag (from pdays==999 sentinel)
   │     • drop `duration` (leakage)
   │
   ├─ stratified 80/20 train-test split
   │
   ├─ ColumnTransformer
   │     • StandardScaler on 10 numeric features
   │     • OneHotEncoder on 10 categoricals ("unknown" kept as a category)
   │
   ├─ XGBoost classifier (scale_pos_weight = 7.88 for imbalance)
   │
   ├─ GridSearchCV  (24 param combos × 5 folds = 120 fits, scoring=ROC-AUC)
   │
   ├─ evaluation: ROC, PR, confusion matrix, classification report
   ├─ threshold optimisation against profit model
   └─ SHAP explainability + persisted .joblib pipeline
```

Everything from scaling to encoding lives **inside** the sklearn `Pipeline`, so each cross-validation fold is fit only on its own training data — no leakage from preprocessing.

---

## 8. Repository structure

```
marketing_xgboost_project/
├── README.md                     ← you are here
├── requirements.txt
├── data/
│   └── bank-additional-full.csv  ← 41,188 records (UCI)
├── src/
│   ├── config.py                 ← paths, feature groups, param grid
│   ├── data_preprocessing.py     ← loading, feature engineering, ColumnTransformer
│   ├── eda.py                    ← exploratory figures
│   └── train.py                  ← baseline → GridSearchCV → eval → SHAP → save
├── figures/                      ← 11 generated plots
├── models/
│   └── xgboost_tuned_pipeline.joblib
└── reports/
    ├── results.json              ← all metrics, machine-readable
    ├── classification_report.txt
    └── methodology_report.md     ← full technical write-up
```

---

## 9. How to reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (data is already in data/, sourced from UCI)

# 3. Run exploratory analysis  → figures/
python src/eda.py

# 4. Train, tune, evaluate, explain  → models/, reports/, figures/
python src/train.py
```

Runtime: ~4–5 minutes end-to-end on a standard laptop (GridSearchCV dominates at ~250s).

---

## 10. Tech stack

`Python` · `pandas` · `scikit-learn` (Pipeline, ColumnTransformer, GridSearchCV) · `XGBoost` · `SHAP` · `matplotlib` · `seaborn`

---

## 11. Data citation

> Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* **Decision Support Systems**, 62, 22–31.
> Dataset: UCI Machine Learning Repository — Bank Marketing (ID 222).

---

## 12. Skills demonstrated

- End-to-end supervised-ML workflow on a real, messy, imbalanced dataset
- Leak-free preprocessing with `ColumnTransformer` + `Pipeline`
- Hyperparameter optimisation with `GridSearchCV` and proper cross-validation
- **Choosing and defending the right evaluation metric** under class imbalance
- **Identifying and removing data leakage** — and quantifying its effect
- Model explainability with SHAP and translating it into business actions
- **Converting model scores into a profit-optimised decision policy**
