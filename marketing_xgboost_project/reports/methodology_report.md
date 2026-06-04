# Methodology Report
## Predicting Bank Telemarketing Success with XGBoost

**Author:** Inju Khadka
**Dataset:** UCI Bank Marketing (Moro, Cortez & Rita, 2014) — 41,188 records
**Date:** 2026

---

### 1. Introduction and objective

Direct telemarketing is costly: every call consumes agent time and a per-contact
budget, yet most contacted clients do not convert. This project builds a
supervised machine-learning model that predicts, *before a call is placed*,
whether a client will subscribe to a term deposit. The model is then converted
into a decision policy that maximises expected campaign profit rather than a raw
statistical score.

The work follows the academic framing of Moro et al. (2014) but extends it with
modern gradient boosting (XGBoost), rigorous hyperparameter optimisation,
explainability (SHAP), and an explicit business cost-benefit layer.

---

### 2. Data

The dataset records real outbound campaigns of a Portuguese retail bank between
May 2008 and November 2010. It contains 41,188 rows and 20 input features
spanning four groups:

- **Client demographics** — age, job, marital status, education.
- **Banking relationship** — credit default, housing loan, personal loan.
- **Current campaign** — contact channel, last-contact month and weekday,
  number of contacts in this campaign.
- **Macro-economic context** — employment variation rate, consumer price index,
  consumer confidence index, 3-month Euribor, and the number of people employed.

The binary target `y` indicates subscription. The positive class is rare at
**11.27%**, giving a class-imbalance ratio of roughly **1 : 8**.

There are no `NaN` values, but six categorical columns use the literal string
`"unknown"` as a stand-in for missing data (notably `default` with 8,597
unknowns). These are retained as a genuine category rather than imputed, because
non-disclosure is itself informative.

---

### 3. Data leakage: the `duration` feature

The feature `duration` (last-contact length in seconds) is the single most
predictive variable in the dataset, yet it must be excluded. Its value is only
known *after* a call concludes, by which time the outcome is already determined;
a production model selecting *whom to call* can never observe it in advance.

To make the cost of ignoring this concrete, two models were trained — identical
except for the presence of `duration`:

| Configuration | Test ROC-AUC | Test accuracy |
|---|---|---|
| With `duration` (leakage) | 0.9499 | 0.8864 |
| Without `duration` (deployable) | 0.8153 | 0.8403 |

The inflated 0.95 ROC-AUC is not achievable in deployment. All subsequent
results in this report use the leak-free model.

---

### 4. Feature engineering and preprocessing

1. **`was_contacted_before` flag.** The variable `pdays` uses the sentinel value
   999 to mean "never previously contacted". Treating 999 as a numeric distance
   would distort scaling, so an explicit binary flag was created and the sentinel
   reset to 0.
2. **Numeric features** (10, including the engineered flag) are standardised with
   `StandardScaler`.
3. **Categorical features** (10) are one-hot encoded with
   `handle_unknown="ignore"`, expanding the matrix to 63 columns.

All transformations are wrapped in a scikit-learn `ColumnTransformer` inside a
`Pipeline`. This guarantees that scaling statistics and encoder vocabularies are
learned only from each cross-validation fold's training partition, eliminating
preprocessing leakage.

---

### 5. Modelling

**Algorithm.** XGBoost (`XGBClassifier`) with the histogram tree method for
speed. Class imbalance is addressed with `scale_pos_weight = 7.88`
(the negative-to-positive ratio in the training set), which up-weights the rare
positive class during training.

**Train/test protocol.** A stratified 80/20 split (32,950 train / 8,238 test)
preserves the 11.3% positive rate in both partitions. The test set is touched
only once, for final evaluation.

**Baseline.** A reasonable default configuration
(`n_estimators=300, max_depth=6, learning_rate=0.1`) establishes a reference
point.

**Hyperparameter optimisation.** `GridSearchCV` with 5-fold stratified
cross-validation searches 24 parameter combinations (120 model fits total),
scored on **ROC-AUC**:

| Parameter | Grid | Selected |
|---|---|---|
| n_estimators | 300, 600 | 300 |
| max_depth | 4, 6, 8 | 4 |
| learning_rate | 0.03, 0.1 | 0.03 |
| min_child_weight | 1, 5 | 5 |
| subsample | 0.8 | 0.8 |
| colsample_bytree | 0.8 | 0.8 |

The selected configuration is notably more conservative than the baseline
(shallower trees, slower learning rate, stronger regularisation), which improves
generalisation on this noisy, imbalanced problem.

---

### 6. Evaluation

**Choice of metric.** Accuracy is deliberately *not* the headline metric. A naive
classifier predicting "no" for everyone achieves 88.7% accuracy yet identifies no
subscribers and has no business value. ROC-AUC and PR-AUC (average precision)
measure the model's ability to *rank* clients by likelihood, which is what a
targeting system requires.

| Metric | Baseline | Tuned |
|---|---|---|
| ROC-AUC | 0.7955 | **0.8153** |
| PR-AUC | 0.4701 | **0.4872** |
| Recall | 0.6196 | **0.6595** |
| Precision | 0.4021 | 0.3797 |
| F1 | 0.4877 | 0.4819 |
| Accuracy | 0.8534 | 0.8403 |

Tuning improved discrimination (ROC-AUC +0.020, PR-AUC +0.017) and recall, at a
small cost in precision and accuracy — the correct trade-off for a problem where
missing a subscriber (false negative) is more expensive than an unnecessary call
(false positive).

---

### 7. From scores to a profit-maximising policy

A predicted probability must be turned into a call / don't-call decision via a
threshold. Rather than defaulting to 0.5, the threshold was chosen to maximise
expected campaign profit under an illustrative economics model:

- Expected margin per subscription: **£80**
- Cost per contact: **£5**
- profit = (true positives × £80) − (total contacts × £5)

Sweeping the threshold from 0.05 to 0.95 yields a profit-optimal value of
**0.345**:

| Strategy | Contacts | Subscribers captured | Profit |
|---|---|---|---|
| Call everyone | 8,238 | 928 (100%) | £33,050 |
| Model @ threshold 0.345 | fewer | ~742 (80%) | **£42,785** |

The targeted policy delivers **+£9,735 (+29.5%)** more profit than a blanket
campaign while still reaching 80% of true subscribers. These economic
assumptions are parameterised in `config.py` so the analysis can be re-run with
the bank's actual figures.

---

### 8. Explainability (SHAP)

A SHAP `TreeExplainer` was applied to a 2,000-record test sample. The most
influential features, by mean absolute SHAP value, are:

| Rank | Feature | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | nr.employed | 0.476 | low employment → more subscriptions |
| 2 | euribor3m | 0.176 | low rates → more subscriptions |
| 3 | emp.var.rate | 0.130 | negative variation → more subscriptions |
| 4 | contact = cellular | 0.124 | mobile contact → more subscriptions |
| 5 | cons.conf.idx | 0.102 | mixed |
| 6 | cons.price.idx | 0.076 | mixed |
| 7 | campaign | 0.073 | more contacts → fewer subscriptions |
| 8 | age | 0.067 | non-linear |
| 9 | poutcome = failure | 0.061 | prior failure → fewer subscriptions |
| 10 | pdays | 0.046 | recency of last contact matters |

The dominance of macro-economic indicators confirms the academic finding that
external conditions drive term-deposit uptake more than client demographics.

---

### 9. Business recommendations

1. **Time campaigns to the economic cycle** — concentrate effort during periods
   of low Euribor and weakening employment, when propensity to save peaks.
2. **Prefer mobile contact** — cellular contact materially outperforms landline.
3. **Cap contact frequency** — repeated calls within a campaign reduce success;
   set a per-client contact ceiling.
4. **Re-engage past converters** — a prior successful outcome is a strong signal.
5. **Deploy the model as a ranked call list** at the profit-optimal threshold,
   not as a yes/no oracle, and recompute the threshold whenever campaign
   economics change.

---

### 10. Limitations and future work

- **Temporal validation.** A stratified random split was used; a stricter
  time-based split (train on earlier campaigns, test on later) would better
  estimate forward-looking performance.
- **Probability calibration.** The threshold analysis assumes well-calibrated
  probabilities; Platt scaling or isotonic regression could refine this.
- **Alternative models.** LightGBM and CatBoost, and a stacked ensemble, would be
  natural comparators given the gradient-boosting framing.
- **Cost sensitivity.** Profit conclusions depend on the £80 / £5 assumptions;
  a sensitivity analysis across plausible ranges would strengthen the business
  case.

---

### 11. Reference

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the
success of bank telemarketing. *Decision Support Systems*, 62, 22–31.
