# CV / Portfolio Wording

Copy-and-adapt phrasing for your CV, LinkedIn, or interview talking points.
All numbers below are the real, reproducible results from this project.

---

## Option A — concise CV bullets (project entry)

**Bank Telemarketing Response Prediction — XGBoost | Python, scikit-learn, SHAP**

- Built an end-to-end classification pipeline on the UCI Bank Marketing dataset
  (41,188 real campaign records) to predict term-deposit subscription, handling
  1:8 class imbalance with `scale_pos_weight` weighting.
- Optimised XGBoost via 5-fold `GridSearchCV` (120 model fits), improving
  test ROC-AUC from 0.796 to 0.815 and recall to 66%.
- Identified and removed a data-leakage feature (`duration`), quantifying that
  its inclusion falsely inflated ROC-AUC to 0.95, and documented the deployable
  0.82 as the honest result.
- Converted model scores into a profit-optimised contact policy
  (cost-benefit threshold tuning), delivering a **+29.5% projected campaign
  profit uplift** over an untargeted "call everyone" baseline.
- Explained predictions with SHAP, surfacing macro-economic drivers
  (employment level, Euribor rate) as the dominant signals and translating them
  into actionable marketing recommendations.

---

## Option B — one-line CV version

> *Marketing-response prediction (XGBoost): tuned via GridSearchCV to 0.82
> ROC-AUC on 41k real bank records; SHAP explainability; profit-optimised
> targeting policy (+29.5% projected campaign profit). Python, scikit-learn.*

---

## Option C — the original brief, corrected and strengthened

Your draft line was:

> "Marketing Analysis — Utilised the XGBoost algorithm for market analysis,
> initially achieving an accuracy and later optimising it with grid search CV."

A stronger, defensible version (because a sharp interviewer *will* ask "what
accuracy, and why accuracy?"):

> "Developed an XGBoost model for direct-marketing response prediction on 41k
> real bank-campaign records; tuned hyperparameters with GridSearchCV (5-fold
> CV), prioritising ROC-AUC over accuracy due to severe class imbalance, and
> translated the model into a profit-maximising contact strategy."

---

## Interview talking points (so you can defend it)

1. **"Why not accuracy?"** — Because 88.7% of clients say no, a model that
   predicts "no" for everyone is 88.7% accurate and useless. ROC-AUC / PR-AUC
   measure ranking quality, which is what a targeting model needs.

2. **"What was the hardest part?"** — Spotting the `duration` leak. It's the most
   predictive feature, but you only know call length *after* the call, so it
   can't inform who to call. Removing it dropped ROC-AUC from 0.95 to 0.82 — the
   honest, usable number.

3. **"What's the business impact?"** — Calling only model-flagged clients at the
   profit-optimal threshold (0.345, not 0.5) captured 80% of subscribers and
   raised projected profit 29.5% over a blanket campaign.

4. **"What would you do next?"** — Time-based validation split, probability
   calibration, and benchmarking LightGBM/CatBoost ensembles.
