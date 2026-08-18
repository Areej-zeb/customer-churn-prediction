# Project Progress Summary

**Assignment:** Week 6 · Task 1 — Churn Prediction: Feature Engineering & Model Training
**Dataset:** [E-Commerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) (Kaggle)
**Last updated:** 17 August 2026

---

## Status at a glance

| # | Phase | Status |
|---|---|---|
| 1 | Dataset Selection | **Complete** |
| 2 | Data Ingestion & EDA | **Complete** |
| 3 | Feature Engineering & Preprocessing (+ split, save to S3) | **Complete locally** — S3 upload pending credentials |
| 4 | Model Training & Hyperparameter Tuning (SageMaker XGBoost) | **Complete** |
| 5 | Model Evaluation (F1, ROC AUC, precision, recall, confusion matrix) | **Complete** |
| 6 | Batch Inference (SageMaker Batch Transform) | **Complete** |
| 7 | MLOps Pipeline Conceptualisation (diagram + explanation) | **Complete** |

**All 7 assignment steps complete.**

---

## Phase 1 — Dataset Selection (complete)

Selected the Kaggle E-Commerce Customer Churn dataset over the suggested Telco dataset. It ships as
`E Commerce Dataset.xlsx` — an **Excel workbook, not a CSV** — with two sheets: `E Comm` (the data) and
`Data Dict` (the data dictionary).

**Shape:** 5,630 customers × 20 columns. Binary target `Churn`.

---

## Phase 2 — Data Ingestion & EDA (complete)

Performed locally per the assignment brief. All S3 work was deliberately deferred to Phase 3.

### Deliverables

| Artifact | Path |
|---|---|
| Executed EDA notebook (62 cells, 10 figures) | `notebooks/01_eda.ipynb` |
| Findings, decision log & figure gallery | `reports/eda_report.md` |
| Figures | `reports/figures/01–10*.png` |
| Flat raw snapshot | `data/raw/ecommerce_churn_raw.csv` |
| Canonicalised dataset (Phase 3 input) | `data/interim/ecommerce_churn_canonicalized.csv` |
| Config: paths, column roles, DQ constants | `src/config.py` |
| Ingestion & canonicalisation helpers | `src/data_loader.py` |

The notebook runs end to end with zero errors. `src/` holds the reusable logic so Phase 3 starts from an
identical frame rather than re-deriving the schema.

### What the EDA established

**Structure is clean.** 5,630 unique customers, zero duplicate rows, zero duplicate IDs, all 20 columns
classified by role. `CustomerID` is a surrogate key and is excluded from the feature set.

**Three data-quality defects found and given remedies:**

1. **Missing values** — 7 numeric columns at 4.46–5.45% each. Because the gaps land on different customers,
   **33% of rows carry at least one null**, so deletion is off the table. Critically, missingness is *itself
   predictive*: customers missing `WarehouseToHome` churn at 33.5% vs 16.1% when present, and `CouponUsed`
   runs 14pp the other way. Phase 3 will add `_was_missing` indicator flags rather than imputing silently.

2. **Duplicate category labels** — three columns encoded the same category twice (`Phone`/`Mobile Phone`,
   `CC`/`Credit Card`, `COD`/`Cash on Delivery`, `Mobile`/`Mobile Phone`). Unmerged this would have created
   **4 redundant one-hot columns**, splitting each signal in half. Fixed in Phase 2 and persisted, since it is
   a data-correctness issue rather than a modelling choice.

3. **Outliers and semantics** — `WarehouseToHome` has two impossible values (126, 127 km) after a clean gap
   at 36; cap at the 99th percentile. `Tenure == 0` on 508 rows is **not** missing data — those are new
   customers, and they churn at 53.5% against a 16.8% base rate.

**Target imbalance: 16.84% churn (4.94 : 1).** This is the constraint that shapes everything downstream.
A model predicting "nobody churns" scores 83.16% accuracy, so accuracy is disqualified.

**Signal.** All 8 categorical/ordinal features are significant at 5% (chi-square); `Complain` is strongest
(Cramér's V = 0.250). 7 of 10 numeric features are significant (Mann-Whitney U). By mutual information,
`CashbackAmount` (0.142) and `Tenure` (0.116) dominate.

### Feature engineering: 7 accepted, 1 rejected

Seven candidates were validated and carried forward: `IsNewCustomer`, `TenureBucket`, `CashbackPerOrder`,
`CouponRate`, `OrdersPerTenureMonth`, `DaysPerOrder`, `EngagementScore`. On the mutual-information ranking,
**`CashbackPerOrder` scores highest of any feature — original or engineered — and 4 of the top 6 are
engineered.**

One candidate was **rejected**. `ComplainUnsatisfied` (complaint + low satisfaction) was proposed on the
assumption the two signals compound. Testing the full 2×2 showed the opposite:

| Complain | LowSatisfaction | n | churn % |
|---|---|---|---|
| 1 | False | 1,062 | **36.53** |
| 1 | True | 542 | 22.14 |

The interaction scores a 1.31x lift against **1.88x** for the raw `Complain` flag alone — it carves the
high-churn complainer group and keeps the weaker half. The root cause is that **`SatisfactionScore` runs
backwards** in this dataset: score 5 churns most (23.8%), score 1 least (11.5%). Either the field is
reverse-coded at source or the survey fires ahead of churn; the data dictionary does not disambiguate. The
raw feature is kept (it is significant) but no hand-built interactions will be layered on it.

### Decisions locked in for Phases 3–5

| Decision | Rationale |
|---|---|
| Stratify every split on `Churn` | Keeps the class ratio stable across train/validation/test |
| `scale_pos_weight = 4.939` | XGBoost positive-class reweighting; cheaper and less noisy than SMOTE |
| Headline metrics: PR AUC, ROC AUC, F1, Recall | PR AUC ignores true negatives, which dominate here |
| Fit all preprocessing on train only | Fitting on the full dataset leaks across the split boundary |
| Tune the decision threshold, do not assume 0.5 | A missed churner costs more than a wasted retention offer |
| Drop `CustomerID` from features | Surrogate key; ordering artefacts can leak, no causal signal |

---

## Phase 3 — Feature Engineering & Preprocessing (complete locally)

All decisions were approved before implementation. Only the S3 upload remains, blocked on credentials.

### Deliverables

| Artifact | Path |
|---|---|
| Executed preprocessing notebook (36 cells) | `notebooks/02_feature_engineering.ipynb` |
| Leakage-safe pipeline class | `src/preprocessing.py` |
| S3 helpers | `src/s3_utils.py` |
| S3 upload CLI | `src/upload_to_s3.py` |
| Training set (target first, no header) | `data/processed/train.csv` |
| Validation set | `data/processed/validation.csv` |
| Test set (sealed until Phase 5) | `data/processed/test.csv` |
| Batch Transform input (features only) | `data/processed/batch_input.csv` |
| Ground-truth labels for batch scoring | `data/processed/test_labels.csv` |
| Column order + provenance | `data/processed/feature_names.json` |
| Fitted medians / scaler stats | `artifacts/preprocessor.json` |

### Approved decisions as implemented

| Area | Decision |
|---|---|
| Missing values | Median imputed from **train only**, plus 7 `_was_missing` indicator flags |
| Columns dropped | `CustomerID` only |
| Outliers | **None removed** — every extreme value is physically plausible |
| Engineered features | All 7 built |
| Split | 70 / 15 / 15 stratified on `Churn` |
| Encoding | One-hot without `drop_first`; ordinals kept as integers |
| Scaling | `StandardScaler` on 15 continuous columns, fitted on train only |

### Results

**19 original columns → 49 model-ready features:** 17 one-hot categorical, 10 scaled original numerics,
7 missingness flags, 6 one-hot `TenureBucket`, 5 scaled engineered numerics, 2 ordinal, 2 binary.

| Split | Rows | Churners | Churn rate | `scale_pos_weight` |
|---|---|---|---|---|
| Train | 3,940 | 663 | 16.83% | **4.943** |
| Validation | 844 | 142 | 16.82% | 4.944 |
| Test | 846 | 143 | 16.90% | 4.916 |

Churn rate holds within **0.078 pp** across all three splits.

### Two implementation details worth recording

1. **`OrdersPerTenureMonth` divides by `Tenure + 1`, not `Tenure`.** The Phase 2 prototype used raw `Tenure`,
   which produced NaN for all 508 zero-tenure customers — precisely the highest-churn segment (52.9% in
   train). The `+1` keeps every row.
2. **Missingness flags are computed before imputation.** Once nulls are filled the signal is unrecoverable,
   and it is substantial: in the training split, missing `WarehouseToHome` shifts churn +12.2 pp while
   missing `CouponUsed` shifts it −14.2 pp.

### Leakage verification — all passed

Row count preserved · identical columns across splits · no NaN · no infinities · `CustomerID` removed ·
target absent from feature matrix · no zero-variance columns · train scaled to mean 0/std 1 · **validation
NOT re-centred** (mean offset 0.043, proving the scaler carried training statistics across rather than
refitting on the holdout).

### Pipeline sanity check

Not Phase 4 modelling — purely a check that the processed data is learnable rather than flattened by a bug.

| Model | Validation ROC AUC | Validation PR AUC |
|---|---|---|
| Logistic Regression (baseline) | 0.8791 | 0.6713 |
| XGBoost (default params) | **0.9579** | **0.8691** |

Against a random-guess floor of 0.500 ROC AUC / 0.168 PR AUC. The data carries strong signal, and XGBoost's
margin over the linear baseline confirms the relationships are non-linear — consistent with the Phase 2
finding that `SatisfactionScore` behaves non-monotonically.

---

## Phase 4 — Training & Hyperparameter Tuning (complete)

Run entirely through the **AWS Console**, because the installed `sagemaker` SDK is v3.20.0, which removed the
classic `Estimator` API that the assignment workflow assumes. The console calls the same underlying API.

Runbook: `reports/phase4_console_runbook.md`

### Two tuning jobs

| | XGBoost | Linear Learner (logistic regression) |
|---|---|---|
| Tuning job | `churn-xgb-hpo-1-areej` | `churn-linear-hpo-1-areej` |
| Best trial | `...-016-a560916e` | `...-014-442dd4cd` |
| Trials | 20 (3 parallel) | 15 (3 parallel) |
| Strategy | Bayesian | Bayesian |
| Objective | `validation:logloss` = **0.12902** | `validation:binary_f_beta` = **0.63816** |
| Imbalance handling | `scale_pos_weight = 4.943` | `positive_example_weight_mult = auto` |
| Training time (best) | 37 s | 39 s |

### Best XGBoost hyperparameters

| Parameter | Value | Range given |
|---|---|---|
| `max_depth` | **10** | 3–10 (ceiling) |
| `eta` | 0.0372 | 0.01–0.3 |
| `subsample` | 0.5400 | 0.5–1.0 |
| `colsample_bytree` | 0.8624 | 0.5–1.0 |
| `min_child_weight` | **1.0** | 1–10 (floor) |
| `gamma` | **0.0** | 0–5 (floor) |

### Three console gotchas worth recording

1. **`validation:auc` is not selectable** despite appearing in the console dropdown. The `Tabular - XGBoost`
   algorithm defines its own narrower `metric_definitions` and the create call fails with
   `ValidationException: ... isn't present in the metric definitions`. Used `validation:logloss` (Minimize).
2. **`min_child_weight` is Continuous, not Integer** — it is a sum of hessian weights, not a row count.
3. **Resource limits live in Step 3**, not beside the instance settings in Step 2.

---

## Phases 5 & 6 — Batch Inference & Evaluation (complete)

Notebook: `notebooks/03_evaluation.ipynb` · Runbook: `reports/phase56_console_runbook.md`

Both models scored the **846 sealed test customers** via SageMaker Batch Transform, then were evaluated on
identical metrics with identical code. The test set had not been touched since the Phase 3 split.

**Batch Transform rather than a real-time endpoint** satisfies the brief's cost-sensitivity requirement: it
provisions, scores, and shuts down. Total inference cost ~$0.02, and nothing accrues afterwards.

### Test-set results

| Metric | XGBoost | Linear Learner | Difference |
|---|---|---|---|
| **ROC AUC** | **0.9934** | 0.9367 | +0.0567 |
| **PR AUC** | **0.9777** | 0.8093 | +0.1683 |
| **F1** | **0.9301** | 0.6667 | +0.2634 |
| Precision | **0.9301** | 0.5388 | +0.3913 |
| Recall | **0.9301** | 0.8741 | +0.0559 |
| Accuracy | **0.9764** | 0.8522 | +0.1241 |
| Log loss | **0.0746** | 0.3233 | −0.2486 |

Baselines for context: majority-class accuracy 83.10%, random ROC AUC 0.500, random PR AUC 0.169.

### Confusion matrices (threshold 0.5, of 143 actual churners)

| | XGBoost | Linear Learner |
|---|---|---|
| Churners caught (TP) | **133** | 125 |
| Churners missed (FN) | **10** | 18 |
| Wasted offers (FP) | **10** | 107 |
| Correctly left alone (TN) | 693 | 596 |

**XGBoost wins on every metric.** The decisive gap is precision: Linear Learner flags 232 customers to catch
125 churners, wasting 107 retention offers, while XGBoost catches 133 with only 10 wasted. XGBoost's
precision and recall being identical (0.9301) is arithmetic coincidence — FP and FN both happen to be 10.

The ~8-point ROC AUC gap predicted in Phase 3 held up directionally, and it is evidence the churn
relationships are **non-linear** — consistent with the Phase 2 finding that `SatisfactionScore` behaves
non-monotonically, which a linear model structurally cannot represent.

### The overfitting risk did not materialise

Phase 4 flagged that the tuner chose the least-regularised corner of every range (`max_depth` at its ceiling,
`min_child_weight` and `gamma` at their floors). Comparing like with like — SageMaker's reported validation
logloss is *weighted* by `scale_pos_weight`, so the test figure was computed on the same basis:

| | Weighted logloss |
|---|---|
| Validation (SageMaker) | 0.12902 |
| Test (same basis) | **0.11910** |
| Gap | **−7.7%** (test slightly *better*) |

No degradation. The low `eta` (0.037), `subsample = 0.54` and `early_stopping_rounds = 20` provided enough
regularisation to offset the deep trees. A 7.7% swing on ~845-row splits is ordinary sampling variation.

### Threshold tuning

0.5 is an arbitrary default that assumes balanced classes and equal error costs — neither holds here.

| Criterion | Threshold | Recall | Precision | Churners missed |
|---|---|---|---|---|
| Default | 0.50 | 0.930 | 0.930 | 10 |
| Max F1 | 0.61 | 0.902 | 0.970 | 14 |
| **Min cost (FN 5x FP)** | **0.30** | **0.979** | 0.859 | **3** |

At a 5:1 cost ratio, dropping the threshold to **0.30** cuts churners missed from 10 to **3** — costing 23
wasted offers instead of 10, for a **36.7% reduction in expected cost**.

Sensitivity analysis shows the optimum **plateaus at 0.30 for every cost ratio at or above 5:1**, so the
recommendation is robust and does not depend on pinning the ratio precisely.

### A note on the absolute numbers

ROC AUC 0.9934 is high for churn modelling. Two things support it being genuine rather than leakage: the
Phase 3 integrity checks all passed (including the validation-not-re-centred test), and this particular
Kaggle dataset is widely reported to yield 96–98% accuracy with tree ensembles. The signal is real but the
dataset is unusually clean — worth stating plainly rather than presenting these as typical production
numbers.

### Outputs

| Artifact | Path |
|---|---|
| Evaluation notebook | `notebooks/03_evaluation.ipynb` |
| Metric comparison table | `reports/phase5_model_comparison.csv` |
| Machine-readable results | `reports/phase5_evaluation.json` |
| Confusion matrices | `reports/figures/12_confusion_matrices.png` |
| ROC + PR curves | `reports/figures/13_roc_pr_curves.png` |
| Threshold tuning | `reports/figures/14_threshold_tuning.png` |
| Model comparison | `reports/figures/15_model_comparison.png` |
| Raw predictions | `data/predictions/` |

---

## Environment

| Component | Status |
|---|---|
| Python 3.10.11 | Ready |
| pandas, numpy, scikit-learn, xgboost, scipy, matplotlib, seaborn, openpyxl | Installed |
| JupyterLab 4.4.2, nbconvert, nbformat | Installed |
| boto3 1.43.44 | Installed |
| AWS CLI 2.36.5 | Installed |

### Open blockers for Phase 3+

1. **AWS credentials are expired** (`ExpiredToken` on `sts get-caller-identity`) — needs refreshing before
   anything can touch S3.
2. **S3 bucket name and AWS region** not yet chosen.
3. **`sagemaker` SDK is not installed** — required from Phase 4 onward, not for Phase 3 local work:

```bash
pip install sagemaker
```

---

## AWS resources created

| Resource | Name |
|---|---|
| S3 bucket | `week-6-customerchurn-areej` (us-east-1, public access blocked, SSE-S3) |
| Execution role | `AmazonSageMaker-ExecutionRole-20260817T050781` |
| Tuning jobs | `churn-xgb-hpo-1-areej`, `churn-linear-hpo-1-areej` |
| Models | `churn-xgb-best-model-areej`, `churn-linear-best-model-areej` |
| Transform jobs | `churn-xgb-batch-1-areej`, `churn-linear-batch-2-areej` |

**No endpoints exist**, so nothing is accruing charges.

### Running cost

| Phase | Item | Approx. |
|---|---|---|
| 4 | XGBoost HPO, 20 trials | $0.30 |
| 4 | Linear Learner HPO, 15 trials | $0.20 |
| 6 | Two batch transform jobs | $0.02 |
| — | S3 storage | negligible |
| | **Total** | **~$0.52** |

---

## Phase 7 — MLOps Pipeline Design (complete)

Design deliverable: `reports/phase7_mlops_pipeline.md` (5 architecture diagrams, 520 lines)

### Structure: two pipelines, not one

Training and inference have different cadences, inputs and failure modes, so they are separated. Combining
them would mean retraining nightly — 30x the cost for no benefit, since churn patterns do not shift daily.

| | Training pipeline | Inference pipeline |
|---|---|---|
| Runs | Monthly, or on drift alert | Nightly |
| Duration | ~35 min | ~5 min |
| Cost/run | ~$0.32 | ~$0.02 |
| Failure impact | No new model; incumbent keeps serving | No scores tonight; retry |

### Training pipeline — 6 steps

1. **DataValidation** (`ProcessingStep`) — schema and quality gates before anything expensive runs
2. **Preprocessing** (`ProcessingStep`) — runs `src/preprocessing.py` unchanged; emits the split datasets
   **and `preprocessor.joblib`**
3. **HyperparameterTuning** (`TuningStep`) — XGBoost, Bayesian, 20 trials, `validation:logloss`
4. **Evaluation** (`ProcessingStep`) — scores the sealed test set, emits a `PropertyFile`
5. **QualityGate** (`ConditionStep`) — PR AUC ≥ 0.90 **and** recall ≥ 0.85
6. **RegisterModel** / **FailStep** — register as `PendingManualApproval`, or halt and alert

### Key design decisions

| Decision | Rationale |
|---|---|
| Gate reads the **test** set, not validation | Validation was consumed by HPO — 20 trials were ranked against it, so the winner is optimistically biased there by construction |
| Two gate conditions, not one | PR AUC alone can stay high while the model is useless at any usable threshold; recall alone is gamed by flagging everyone |
| `scale_pos_weight` computed, never hardcoded | It is a property of the data. If churn drifts to 22%, the correct weight changes from 4.943 to ~3.5 |
| Manual approval before production | The gate catches statistical failure, not commercial nonsense (e.g. high recall achieved by flagging every high-value customer) |
| Batch Transform over an endpoint | An always-on `ml.m5.large` endpoint costs ~$83/month idle; nightly batch costs ~$0.60 |

### The gap this design closes

**Training/serving skew.** `preprocessor.joblib` — the fitted medians, category lists and scaler statistics
— must be persisted and reused at inference. Phases 2–6 avoided this hole only by accident: `batch_input.csv`
was preprocessed in the same run that built the training data. Real incoming records arrive raw. Re-fitting
those statistics at inference would produce a different feature space from the one the model learned, and it
would not error — it would return confident, wrong answers.

The design document includes an honest gap analysis marking which capabilities exist today versus which are
new: preprocessing logic and leakage safety carry over unchanged; preprocessor persistence, the raw→features
inference path, computed `scale_pos_weight`, the quality gate, model registry and monitoring are all gaps.

### Also covered

Data flow and S3 layout · lineage tracking · EventBridge/CodePipeline/drift triggering · Model Monitor and
the **label-lag problem** (true performance is unmeasurable until customers have had time to churn, making
drift the only leading indicator) · security review (flagging that the execution role's `s3:*` on
`arn:aws:s3:::*` should be scoped down) · per-step cost breakdown · v2 implementation sketch.

**Estimated running cost: ~$0.92/month** — one training run plus 30 nightly inference runs.
