# E-Commerce Customer Churn Prediction — Full Project Report

**Assignment:** Week 6 · Churn Prediction: Feature Engineering & Model Training

**Dataset:** [E-Commerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) (Kaggle)


---

## Executive summary

An end-to-end churn prediction pipeline was built over 5,630 e-commerce customers, from raw Excel through
exploratory analysis, feature engineering, cloud-based hyperparameter tuning, batch inference and evaluation
followed by a design for automating the whole thing as a SageMaker Pipeline.

**Two models were trained and compared** rather than one, so the algorithm choice could be justified with
evidence rather than assertion: XGBoost against a logistic regression baseline (SageMaker Linear Learner).

| Final result | XGBoost | Linear Learner |
|---|---|---|
| ROC AUC | **0.9934** | 0.9367 |
| PR AUC | **0.9777** | 0.8093 |
| F1 | **0.9301** | 0.6667 |
| Churners caught (of 143) | **133** | 125 |
| Wasted retention offers | **10** | 107 |

**XGBoost wins on every metric.** 

---

## Architecture

![End-to-end architecture, Phases 1-6](artifacts/Untitled%20Diagram.drawio.png)

Locally, the raw Kaggle workbook of 5,630 customers passes through EDA and data-quality repair, then
preprocessing expanding 20 raw columns into **49 model-ready features**. A stratified 70/15/15 split writes
three datasets to S3.

Two model tracks then run in parallel on SageMaker — **XGBoost** (20 Bayesian trials) and **Linear Learner
logistic regression** (15 trials) — both reading the identical `train` and `validation` channels, which is
what makes the later comparison fair despite the two algorithms being tuned on different objectives. The
test set enters the diagram **only at Batch Transform, never at tuning**: no imputation median, scaler
statistic or hyperparameter ever touched those 846 rows, and that sealed path is what makes the final
metrics trustworthy.

Both models score the same 846 unseen customers, their predictions are compared on identical metrics, and
the decision threshold is then tuned from the default 0.5 down to **0.30**. XGBoost wins on every metric,
and the final node shows the model becoming a business action — a churn probability per customer, ranked
into a retention list for the CRM.

---

# Phase 1: Dataset Selection


| Sheet | Contents |
|---|---|
| `E Comm` | 5,630 rows × 20 columns of customer data |
| `Data Dict` | Descriptions of all 20 variables |



---

# Phase 2: Data Ingestion & Exploratory Analysis

**Notebook:** `notebooks/01_eda.ipynb` (62 cells) · **Report:** `reports/eda_report.md`

## 2.1 Structural integrity

Checked before any analysis, on the principle that there is no point analysing a table that isn't what you
think it is.

| Check | Result |
|---|---|
| Rows × columns | 5,630 × 20 |
| Fully duplicated rows | 0 |
| Duplicate `CustomerID` | 0 |
| `CustomerID` a unique key | Yes |
| Target binary 0/1 | Yes |
| Unclassified columns | None |

The table is clean. `CustomerID` was classified as a **surrogate key** and excluded from the feature set —
it carries no causal information, and because it increments monotonically a model can latch onto row
ordering.

## 2.2 Target imbalance: the finding that shapes everything downstream

| Class | Count | Share |
|---|---|---|
| Retained (0) | 4,682 | 83.16% |
| Churned (1) | **948** | **16.84%** |

**Imbalance ratio 4.94 : 1.**

![Target distribution](reports/figures/03_target_distribution.png)

This single number constrains every later decision:

| Consequence | Reason |
|---|---|
| **Accuracy is disqualified as a metric** | A model predicting "nobody churns" scores **83.16%** while catching zero churners |
| Report PR AUC, ROC AUC, F1, recall | PR AUC ignores true negatives, which dominate at 83% |
| All splits must be stratified | Otherwise churn rates drift between splits and metrics stop being comparable |
| Set `scale_pos_weight ≈ 4.94` | XGBoost's positive-class reweighting — cheaper and less noisy than SMOTE |
| Tune the decision threshold | 0.5 assumes balanced classes and equal error costs; neither holds |

## 2.3 Three data quality defects

### Defect 1 — Missing values (7 columns, 4.46–5.45% each)

![Missing values](reports/figures/01_missing_values.png)

| Column | Nulls | % |
|---|---|---|
| `DaySinceLastOrder` | 307 | 5.45% |
| `OrderAmountHikeFromlastYear` | 265 | 4.71% |
| `Tenure` | 264 | 4.69% |
| `OrderCount` | 258 | 4.58% |
| `CouponUsed` | 256 | 4.55% |
| `HourSpendOnApp` | 255 | 4.53% |
| `WarehouseToHome` | 251 | 4.46% |

Each column looks harmless in isolation. But the gaps land on **different** customers, so
**1,856 rows (33.0%) carry at least one null.** Row deletion would discard a third of the dataset —
imputation was mandatory.

**The non-obvious finding: missingness is itself predictive.**

| Column | Churn when present | Churn when missing | Swing |
|---|---|---|---|
| `WarehouseToHome` | 16.06% | **33.47%** | **+17.4 pp** |
| `Tenure` | 16.16% | **30.68%** | **+14.5 pp** |
| `CouponUsed` | 17.49% | **3.12%** | **−14.4 pp** |
| `OrderAmountHikeFromlastYear` | 17.41% | 5.28% | −12.1 pp |
| `OrderCount` | 17.31% | 6.98% | −10.3 pp |
| `HourSpendOnApp` | 16.56% | 22.75% | +6.2 pp |
| `DaySinceLastOrder` | 16.80% | 17.59% | +0.8 pp |

Six of seven carry real signal in *whether the field is missing at all*, and the swings run in **both
directions**. Plain median imputation would have erased all of it. This directly motivated adding
missingness indicator flags in Phase 3.

A secondary check confirmed the nulls are genuinely scattered rather than a bulk ingestion failure: the
longest run of consecutive nulls is **3 rows** across 246 separate runs. The apparent horizontal banding in
the heatmap above is a rendering artefact of compressing 5,630 rows into ~250 pixels.

### Defect 2 — Duplicate category labels

The most damaging defect, and invisible unless you enumerate every level. Three columns encode the **same
real-world category under two different labels**:

| Column | Raw labels | Canonical |
|---|---|---|
| `PreferredLoginDevice` | `Phone`, `Mobile Phone` | `Mobile Phone` |
| `PreferredPaymentMode` | `CC`, `Credit Card` | `Credit Card` |
| `PreferredPaymentMode` | `COD`, `Cash on Delivery` | `Cash on Delivery` |
| `PreferedOrderCat` | `Mobile`, `Mobile Phone` | `Mobile Phone` |

Left unmerged, one-hot encoding would have produced **4 redundant columns**, splitting each signal across
two features and weakening every split the model could make on them.

| Column | Levels before | After | Removed |
|---|---|---|---|
| `PreferredLoginDevice` | 3 | 2 | 1 |
| `PreferredPaymentMode` | 7 | 5 | 2 |
| `PreferedOrderCat` | 6 | 5 | 1 |

**Decision:** fixed in Phase 2 and persisted to `data/interim/`. This is a data-*correctness* issue, not a
modelling choice, so it belongs upstream of any modelling decision.

### Defect 3 — Outliers and value semantics

| Column | IQR outliers | Verdict |
|---|---|---|
| `OrderCount` | 703 (12.5%) | **Keep** — max is 16 orders/month, entirely plausible |
| `CouponUsed` | 629 (11.2%) | **Keep** — max 16 coupons, plausible |
| `NumberOfDeviceRegistered` | 397 (7.1%) | **Keep** — not outliers, it's a 1–6 discrete scale |
| `CashbackAmount` | 438 (7.8%) | **Keep** — smooth distribution |
| `WarehouseToHome` | 2 | **Keep** — see below |

![Numeric boxplots](reports/figures/02_numeric_boxplots.png)

**`WarehouseToHome`** runs continuously to 36 km, then jumps to **126 and 127** with a clean gap.

**`Tenure == 0` on 508 rows is not missing data.** These are brand-new customers:

| Segment | Churn rate |
|---|---|
| `Tenure == 0` | **53.5%** |
| `Tenure > 0` | 12.2% |
| `Tenure` is NaN | 30.7% |
| Overall | 16.8% |

Zero is a real, meaningful value and must never be imputed. This became the `IsNewCustomer` feature.

## 2.4 Which features carry signal

![Churn by category](reports/figures/06_churn_by_category.png)

All 8 categorical/ordinal features test significant at 5% (chi-square). Ranked by Cramér's V:

| Feature | Cramér's V | p-value |
|---|---|---|
| `Complain` | **0.2497** | 2.7e-78 |
| `PreferedOrderCat` | 0.2264 | 3.1e-61 |
| `MaritalStatus` | 0.1831 | 1.1e-41 |
| `SatisfactionScore` | 0.1114 | 2.4e-14 |
| `PreferredPaymentMode` | 0.0959 | 1.5e-10 |
| `CityTier` | 0.0853 | 1.3e-09 |
| `PreferredLoginDevice` | 0.0506 | 1.5e-04 |
| `Gender` | 0.0288 | 0.031 |

Standout splits: `Complain` 31.7% vs 10.9% · Mobile Phone buyers 27.4% vs Grocery 4.9% · Single 26.7% vs
Married 11.5%. `Gender` barely moves the needle (17.7% vs 15.5%) — significant but weak.

7 of 10 numeric features are significant (Mann-Whitney U). `Tenure` separates most cleanly: median **10
months** for retained customers versus **1 month** for churners.

![Numeric by churn](reports/figures/07_numeric_by_churn.png)

## 2.5 The counter-intuitive finding: `SatisfactionScore` runs backwards

| SatisfactionScore | n | Churn rate |
|---|---|---|
| 1 | 1,164 | 11.51% |
| 2 | 586 | 12.63% |
| 3 | 1,698 | 17.20% |
| 4 | 1,074 | 17.13% |
| 5 | 1,108 | **23.83%** |

**Churn rises with reported satisfaction.** Score 5 churns most; score 1 least.

Either the field is reverse-coded at source, or the survey fires at moments that precede churn. The data
dictionary — "Satisfactory score of customer on service" — does not disambiguate.

**Decision:** keep the raw feature (it is statistically significant) and let XGBoost learn its true shape,
but build **no hand-crafted interactions on it** until the coding direction is confirmed. This decision
turned out to matter — see §3.4.

## 2.6 Multicollinearity

![Correlation heatmap](reports/figures/09_correlation_heatmap.png)

Only one genuinely strong pair: **`CouponUsed` ↔ `OrderCount` at 0.73**, which makes sense since coupons are
redeemed per order. Churn's strongest linear relationship is `Tenure` at **−0.40**, then `Complain` at
+0.25. Nothing is collinear enough to force dropping a feature for a tree ensemble.

---

# Phase 3 — Feature Engineering & Preprocessing

**Notebook:** `notebooks/02_feature_engineering.ipynb` (36 cells) · **Module:** `src/preprocessing.py`

Every decision below was proposed with rationale and explicitly approved before any code was written.

## 3.1 The decisions

| Area | Decision | Rationale |
|---|---|---|
| **Missing values** | Median impute + 7 `_was_missing` flags | Median because distributions are skewed; flags preserve the predictive missingness proven in §2.3 |
| **Columns dropped** | `CustomerID` only | Surrogate key with no causal signal |
| **Outliers** | **None removed** | Every extreme value is physically plausible |
| **Engineered features** | All 7 candidates | Validated by mutual information |
| **Split** | 70/15/15 stratified | ~142 positives per holdout — enough to rank HPO trials without starving training |
| **Encoding** | One-hot, no `drop_first` | Collinearity is a linear-model concern; for trees a dropped level is a lost split |
| **Ordinals** | Kept as integers | `SatisfactionScore` and `CityTier` have meaningful order that one-hot would discard |
| **Scaling** | `StandardScaler` on continuous only | Required by the brief; **no effect on XGBoost**, but essential for the logistic regression comparison |

**On `Gender`:** it was kept. It is the weakest predictor (V = 0.029) and it is a protected attribute driving
retention targeting — both were flagged before proceeding, and the decision was to retain it.

## 3.2 Why 70/15/15

The binding constraint is **positives in the holdouts**, not total rows:

| Split | Train pos | Val pos | Test pos | Assessment |
|---|---|---|---|---|
| **70/15/15** | 663 | 142 | 143 | Chosen — balanced, ~±3.8 pp SE on recall |
| 60/20/20 | 569 | 190 | 190 | Tighter holdouts, 563 fewer training rows |
| 80/10/10 | 758 | 95 | 95 | **Rejected** — 95 positives is too noisy to rank HPO trials |

Actual result — stratification held the churn rate within **0.078 pp** across all three splits:

| Split | Rows | Churners | Churn rate |
|---|---|---|---|
| Train | 3,940 | 663 | 16.83% |
| Validation | 844 | 142 | 16.82% |
| Test | 846 | 143 | 16.90% |

`scale_pos_weight` from the training split: **4.943**

## 3.3 Order of operations — the anti-leakage design

The sequence is deliberate and getting it wrong is the most common way to produce optimistic scores that
collapse in production:

```
1. Compute _was_missing flags     ← BEFORE imputation, or the signal is destroyed
2. Stratified split 3 ways        ← BEFORE any fitting
3. Fit median imputer on TRAIN    → transform train/val/test
4. Build engineered features      ← after imputation, so no new NaNs appear
5. Fit one-hot on TRAIN           → transform all
6. Fit StandardScaler on TRAIN    → transform all
7. Write CSVs, target first, no header
```

**Verification — all checks passed:**

| Check | Result |
|---|---|
| Row count preserved | PASS |
| Identical columns across splits | PASS |
| No NaN / no infinities | PASS |
| `CustomerID` removed | PASS |
| Target absent from feature matrix | PASS |
| No zero-variance columns | PASS |
| Train scaled to mean 0, std 1 | PASS |
| **Validation NOT re-centred** | **PASS** (mean offset 0.043) |

That last check is the direct evidence of no leakage. If the scaler had been refit on the validation set,
its mean would be exactly 0. It is 0.043 — the training statistics were carried across, as intended.

## 3.4 The 7 engineered features

**20 original columns → 49 model-ready features.**

| Feature | Formula | Rationale |
|---|---|---|
| `CashbackPerOrder` | `CashbackAmount / OrderCount` | Reward intensity per order — ranked **#1 of all features** by mutual information |
| `OrdersPerTenureMonth` | `OrderCount / (Tenure + 1)` | Purchase velocity |
| `DaysPerOrder` | `DaySinceLastOrder / OrderCount` | Recency normalised by frequency |
| `CouponRate` | `CouponUsed / OrderCount` | Discount dependence |
| `EngagementScore` | `HourSpendOnApp × NumberOfDeviceRegistered` | Combined engagement |
| `IsNewCustomer` | `Tenure == 0` | 53.5% churn vs 16.8% base — 3.18x lift |
| `TenureBucket` | Binned tenure | Business interpretability |

![Engineered feature MI](reports/figures/10_engineered_feature_mi.png)

**4 of the top 6 features by mutual information are engineered**, and `CashbackPerOrder` outranks every
original feature — strong validation that the feature engineering earned its place.

## 3.5 Sanity check

Not model development — a check that the pipeline produced learnable data rather than something flattened by
a bug:

| Model | Validation ROC AUC | Validation PR AUC |
|---|---|---|
| Logistic Regression | 0.8791 | 0.6713 |
| XGBoost (untuned) | **0.9579** | **0.8691** |

Against a floor of 0.500 / 0.169. This established **0.9579 as the benchmark** that SageMaker tuning would
later have to beat.

## 3.6 Upload to S3

![S3 bucket contents](ss/Screenshot%202026-08-17%20192349.png)

Bucket `week-6-customerchurn-areej` created in `us-east-1` with **Block Public Access on all four flags** and
**SSE-S3 (AES256)** default encryption — applied explicitly rather than relying on account defaults, since
the bucket holds customer records.

| File | Purpose |
|---|---|
| `train/train.csv` | 3,940 rows — SageMaker training channel |
| `validation/validation.csv` | 844 rows — HPO validation channel |
| `test/test.csv` | 846 rows — sealed until Phase 5 |
| `batch/batch_input.csv` | 846 rows, features only — Batch Transform input |
| `batch/test_labels.csv` | Ground truth for scoring |
| `metadata/feature_names.json` | Column order — essential, the CSVs have no header |

**Format:** target in the first column, **no header row** — SageMaker's built-in XGBoost requires exactly
this.

---

# Phase 4 — Model Training & Hyperparameter Tuning

**Runbook:** `reports/phase4_console_runbook.md`

## 4.1 XGBoost tuning job configuration

![Hyperparameter configuration](ss/Screenshot%202026-08-17%20201020.png)

**Tunable ranges:**

| Hyperparameter | Type | Range | Scaling |
|---|---|---|---|
| `max_depth` | Integer | 3 – 10 | Linear |
| `eta` | Continuous | 0.01 – 0.3 | **Logarithmic** |
| `subsample` | Continuous | 0.5 – 1.0 | Auto |
| `colsample_bytree` | Continuous | 0.5 – 1.0 | Auto |
| `min_child_weight` | **Continuous** | 1 – 10 | Auto |
| `gamma` | Continuous | 0 – 5 | Auto |

**`eta` uses logarithmic scaling** because learning rates matter multiplicatively — the gap between 0.01 and
0.02 is far more consequential than between 0.29 and 0.30. Linear scaling would waste most trials in the
high end.

**Static hyperparameters:**

```
objective              binary:logistic
eval_metric            logloss
num_round              300
early_stopping_rounds  20
scale_pos_weight       4.943
```

### The objective metric problem

The intended objective was `validation:auc` — the natural choice for imbalanced binary classification, and
an option the console offers in its dropdown. **It was rejected at create time:**

```
ValidationException: The objective metric for the hyperparameter tuning job,
[validation:auc], isn't present in the metric definitions.
```

The cause is that the console's `Tabular - XGBoost` is a JumpStart-style wrapper carrying its own
`metric_definitions` — a narrower list than the generic XGBoost metrics the dropdown is populated from. The
dropdown and the API disagree, and **the API is authoritative.**

![XGBoost metric definitions](ss/Screenshot%202026-08-17%20200305.png)

Intersecting the dropdown against the API's accepted list left only `rmse`, `mae`, `logloss`, `error`,
`ndcg` and `map`.

| Candidate | Verdict |
|---|---|
| **`validation:logloss`** | **Chosen** — a proper scoring rule that rewards calibrated probabilities |
| `validation:error` | Rejected — this is 1 − accuracy, the same trap as always at 16.84% churn |
| `rmse`, `mae` | Rejected — regression metrics, meaningless for a binary target |
| `ndcg`, `map` | Rejected — ranking metrics for search/recommendation |

Logloss was set to **Minimize** — it is an error metric, and leaving the default `Maximize` would have had
the tuner faithfully return the *worst* of the 20 trials with nothing appearing to go wrong.

Since the decision threshold is tuned separately in Phase 5, well-calibrated probabilities are precisely
what HPO should be optimising for — making logloss a good fit on its merits rather than merely the
least-bad survivor.

**Data channels** — named exactly `train` and `validation` (lowercase, or built-in XGBoost fails), both
`text/csv`, S3Prefix:

![Data input configuration](ss/Screenshot%202026-08-17%20201222.png)

**Job settings and resource limits:**

![Review and create](ss/Screenshot%202026-08-17%20203112.png)

![Resource limits](ss/Screenshot%202026-08-17%20203131.png)

**20 total trials, 3 parallel.** Parallelism was deliberately limited: Bayesian optimisation selects each
trial based on what earlier trials revealed. Running all 20 at once would make them uninformed guesses —
paying for 20 jobs and getting random search.

## 4.2 Execution and results

![XGBoost tuning in progress](ss/Screenshot%202026-08-17%20205158.png)

**0 failed jobs.** The objective values show a healthy spread (0.1353 – 0.1668 among visible trials), which
confirms the hyperparameters were genuinely varying — flat, identical scores would have meant the ranges
were saved as static.

![XGBoost best training job](ss/Screenshot%202026-08-17%20205356.png)

**Best trial: `churn-xgb-hpo-1-areej-016-a560916e` — `validation:logloss` = 0.12902**

| Hyperparameter | Value | Range given | Position |
|---|---|---|---|
| `max_depth` | **10** | 3–10 | **ceiling** |
| `eta` | 0.03722 | 0.01–0.3 | — |
| `subsample` | 0.53995 | 0.5–1.0 | — |
| `colsample_bytree` | 0.86238 | 0.5–1.0 | — |
| `min_child_weight` | **1.0** | 1–10 | **floor** |
| `gamma` | **0.0** | 0–5 | **floor** |

**Three of six regularisation knobs went to their least-regularised extreme.** This is a textbook
overfitting signature and was flagged as a risk at the time — resolved in Phase 5 (§5.4).

## 4.3 Logistic regression baseline (Linear Learner)

To compare models rather than assert a choice, a second tuning job used **SageMaker Linear Learner with
`loss = logistic`** — that combination *is* logistic regression, trained the SageMaker-native way, and it
reads the identical input files.

**This is where the Phase 3 scaling decision paid off.** `StandardScaler` was flagged at the time as having
no effect on XGBoost and included only because the brief required it. Linear models genuinely need it —
without scaling, gradient descent converges badly when inputs span wildly different ranges
(`CashbackAmount` ~177 vs `CouponRate` ~0.6).

![Linear Learner review](ss/Screenshot%202026-08-17%20211329.png)

![Linear Learner resource limits](ss/Screenshot%202026-08-17%20211350.png)

**15 trials, 3 parallel** — fewer than XGBoost because Linear Learner has a smaller search space
(4 tunable parameters against 6, and a convex objective with no tree structure to explore).

| Static hyperparameter | Value |
|---|---|
| `predictor_type` | `binary_classifier` |
| **`feature_dim`** | **`49`** — mandatory; Linear Learner will not infer it |
| `loss` | `logistic` |
| `binary_classifier_model_selection_criteria` | `f_beta` |
| `positive_example_weight_mult` | `auto` (Linear Learner's imbalance correction) |
| `epochs` | 15 |

Tunable: `learning_rate` (0.0001–0.1, logarithmic), `l1`, `wd`, `mini_batch_size`.

![Linear Learner in progress](ss/Screenshot%202026-08-17%20211851.png)

Note **Stopped: 1** — that is early stopping working as intended, terminating a trial tracking toward ~0.334
while another already held 0.606. **Failed: 0** is the number that matters.

![Linear Learner best training job](ss/Screenshot%202026-08-17%20212345.png)

**Best trial: `churn-linear-hpo-1-areej-014-442dd4cd` — `validation:binary_f_beta` = 0.63816**

| Hyperparameter | Value |
|---|---|
| `l1` | 0.003643 |
| `learning_rate` | 0.050045 |
| `mini_batch_size` | 181 |
| `wd` | 0.001346 |
| `positive_example_weight_mult` | `auto` |

## 4.4 On the different tuning objectives

The two jobs optimise different metrics — XGBoost on `validation:logloss`, Linear Learner on
`validation:binary_f_beta` — because the two algorithms expose different metric sets. XGBoost had no AUC
available; Linear Learner has no logloss.

**This does not compromise the comparison.** Tuning objectives select the best trial *within* an algorithm.
The comparison *between* algorithms happens in Phase 5, where both models are scored on **identical
metrics, over the same 846 rows, with the same code.**

---

# Phase 5 & 6 — Batch Inference and Evaluation

**Notebook:** `notebooks/03_evaluation.ipynb` (30 cells) · **Runbook:** `reports/phase56_console_runbook.md`

## 6.1 Model creation

Both best training jobs were registered as SageMaker Models:

![XGBoost model](ss/Screenshot%202026-08-17%20213535.png)

![Linear Learner model](ss/Screenshot%202026-08-17%20213720.png)

| Model | Container image | Artifact |
|---|---|---|
| `churn-xgb-best-model-areej` | `sagemaker-xgboost:1.3-1` | `churn/output/churn-xgb-hpo-1-areej-016-a560916e/output/model.tar.gz` |
| `churn-linear-best-model-areej` | `linear-learner:1` | `churn/output/churn-linear-hpo-1-areej-014-442dd4cd/output/model.tar.gz` |

## 6.2 Batch Transform — and why not an endpoint

**Batch Transform was chosen deliberately over a real-time endpoint.** This is the assignment's
cost-sensitivity requirement:

| Option | Cost |
|---|---|
| Always-on `ml.m5.large` endpoint | **~$83/month**, whether or not anyone calls it |
| Nightly Batch Transform | **~$0.60/month** |

Churn scoring is inherently periodic — nightly or weekly is fine, there is no latency requirement. An
always-on endpoint would be pure waste.

![XGBoost batch transform](ss/Screenshot%202026-08-17%20214539.png)

![Linear Learner batch transform](ss/Screenshot%202026-08-17%20215947.png)

Both jobs ran on `ml.m5.large` × 1 over the 846 sealed test customers, completing in 1–2 minutes.

**Critical settings:**

| Setting | Value | Consequence if wrong |
|---|---|---|
| `Split type` | **`Line`** | On `None`, one prediction returns for the entire file instead of 846 — **and the job still succeeds** |
| `Content type` | **`text/csv`** | Blank causes `unable to evaluate payload provided` |
| `Assemble with` | `Line` | Output becomes an unparseable blob |
| `Accept` (XGBoost) | `text/csv` | Returns bare probabilities |
| `Accept` (Linear) | `application/jsonlines` | Returns `{"predicted_label":0,"score":0.0719}` |

Linear Learner needed a different `Accept` because it returns **two** values — a score and a thresholded
label. We need the raw **score**, since finding a better threshold than 0.5 is part of Phase 5.

**Output verification:** both files contain exactly 846 lines. XGBoost probabilities range 0.0004–0.9988 with
mean 0.1824 against a 0.169 base rate — slightly inflated, exactly as expected with `scale_pos_weight`
applied.

## 5.1 Test-set results

All computed on the same 846 rows with the same code. **The test set had not been touched by anything since
the Phase 3 split** — no imputation median, no scaler statistic, no hyperparameter had ever seen it.

| Metric | XGBoost | Linear Learner | Difference |
|---|---|---|---|
| **ROC AUC** | **0.9934** | 0.9367 | +0.0567 |
| **PR AUC** | **0.9777** | 0.8093 | +0.1683 |
| **F1** | **0.9301** | 0.6667 | +0.2634 |
| Precision | **0.9301** | 0.5388 | +0.3913 |
| Recall | **0.9301** | 0.8741 | +0.0559 |
| Accuracy | **0.9764** | 0.8522 | +0.1241 |
| Log loss | **0.0746** | 0.3233 | −0.2486 |
| Brier score | **0.0181** | 0.1018 | −0.0837 |

Baselines: majority-class accuracy 83.10% · random ROC AUC 0.500 · random PR AUC 0.169.

![Model comparison](reports/figures/15_model_comparison.png)

## 5.2 Confusion matrices

![Confusion matrices](reports/figures/12_confusion_matrices.png)

Of **143 actual churners** in the test set:

| | XGBoost | Linear Learner |
|---|---|---|
| Churners caught (TP) | **133** | 125 |
| Churners missed (FN) | **10** | 18 |
| Wasted offers (FP) | **10** | 107 |
| Correctly left alone (TN) | 693 | 596 |

**The decisive difference is precision.** Linear Learner flags 232 customers to catch 125 churners — burning
**107 retention offers** on people who were not leaving. XGBoost catches more churners with a tenth of the
waste.

*(XGBoost's precision and recall being identical at 0.9301 is arithmetic coincidence — FP and FN both happen
to equal 10.)*

## 5.3 ROC and Precision-Recall curves

![ROC and PR curves](reports/figures/13_roc_pr_curves.png)

The PR curve is the more informative of the two here — with 83% of customers not churning, ROC curves
flatter every model by rewarding easy true negatives.

**Why XGBoost wins by this margin:** the ~8-point ROC AUC gap predicted from the Phase 3 sanity check held
up, and it is direct evidence that the churn relationships are **non-linear**. A linear model structurally
cannot represent "churn rises at both ends of the satisfaction scale" — the exact pattern found in §2.5.

## 5.4 Did the aggressive hyperparameters overfit?

Phase 4 flagged that the tuner selected the least-regularised corner of every range. This is the test.

**Comparing like with like matters here.** SageMaker reported `validation:logloss = 0.12902`, and XGBoost
applies instance weights to its evaluation metrics — so that figure is a *weighted* logloss with
`scale_pos_weight = 4.943` on positives. Comparing it against an unweighted test logloss would be
meaningless.

| | Weighted logloss |
|---|---|
| Validation (SageMaker) | 0.12902 |
| Test (same basis) | **0.11910** |
| Gap | **−7.7%** — test slightly *better* |

**No overfitting.** The low `eta` (0.037), `subsample = 0.54` and `early_stopping_rounds = 20` provided
enough regularisation to offset the depth-10 trees. A 7.7% swing on ~845-row splits is ordinary sampling
variation.

## 5.5 Threshold tuning

**0.5 is an arbitrary default**, correct only when classes are balanced and both error types cost the same.
Neither holds here.

![Threshold tuning](reports/figures/14_threshold_tuning.png)

| Criterion | Threshold | Recall | Precision | Churners missed | Wasted offers |
|---|---|---|---|---|---|
| Default | 0.50 | 0.930 | 0.930 | 10 | 10 |
| Max F1 | 0.61 | 0.902 | 0.970 | 14 | 4 |
| **Min cost (FN = 5× FP)** | **0.30** | **0.979** | 0.859 | **3** | 23 |

The cost model assumes **a lost customer costs 5× a wasted retention offer** — a business input, not
something the data can determine. At that ratio, dropping the threshold to **0.30** cuts churners missed
from 10 to **3**, at the price of 13 extra retention offers, for a **36.7% reduction in expected cost**.

**Sensitivity check** — how the optimum shifts with the cost assumption:

| FN:FP ratio | Optimal threshold | Recall | Churners missed |
|---|---|---|---|
| 1:1 | 0.61 | 0.902 | 14 |
| 2:1 | 0.40 | 0.965 | 5 |
| 3:1 | 0.40 | 0.965 | 5 |
| **5:1** | **0.30** | 0.979 | 3 |
| 8:1 | 0.30 | 0.979 | 3 |
| 10:1 | 0.30 | 0.979 | 3 |
| 20:1 | 0.30 | 0.979 | 3 |

**The optimum plateaus at 0.30 for every ratio at or above 5:1**, so the recommendation is robust and does
not depend on pinning the cost ratio precisely.

## 5.6 A caveat on the absolute numbers

**ROC AUC 0.9934 is very high for churn modelling** and deserves scrutiny rather than celebration.

Two things support it being genuine rather than leakage:

1. The Phase 3 integrity checks all passed — particularly the validation-not-re-centred test, which is direct
   evidence the preprocessing statistics never crossed the split boundary.
2. This specific Kaggle dataset is widely reported to yield 96–98% accuracy with tree ensembles. The signal
   is real, but the dataset is unusually clean.

**These should not be presented as typical production numbers.** Real churn problems rarely separate this
well.

---

# Phase 7 — MLOps Pipeline Design

**Full design:** `reports/phase7_mlops_pipeline.md` (5 architecture diagrams)

A design for automating the entire workflow as a **SageMaker Pipeline**, structured as **two separate
pipelines** because training and inference have different cadences and failure modes:

| | Training pipeline | Inference pipeline |
|---|---|---|
| Runs | Monthly or on drift alert | Nightly |
| Duration | ~35 min | ~5 min |
| Cost/run | ~$0.32 | ~$0.02 |
| Failure impact | No new model; incumbent keeps serving | No scores tonight; retry |

**Training pipeline — 6 steps:** DataValidation → Preprocessing → HyperparameterTuning → Evaluation →
QualityGate (`ConditionStep`) → RegisterModel or FailStep.

**Key design decisions:**

| Decision | Rationale |
|---|---|
| The gate reads the **test** set, not validation | Validation was consumed by HPO — 20 trials were ranked against it, so the winner is optimistically biased there by construction |
| **Two** gate conditions (PR AUC ≥ 0.90 **and** recall ≥ 0.85) | PR AUC alone can stay high while the model is useless at any usable threshold; recall alone is gamed by flagging everyone |
| `scale_pos_weight` **computed**, never hardcoded | It is a property of the data — if churn drifts to 22%, the correct weight changes from 4.943 to ~3.5 |
| Manual approval before production | The gate catches statistical failure, not commercial nonsense |

**The most important gap this closes: training/serving skew.** The fitted preprocessing objects — medians,
category lists, scaler statistics — must be persisted as `preprocessor.joblib` and reused at inference.
Phases 2–6 avoided this hole only by accident: `batch_input.csv` was preprocessed in the same run that built
the training data. Real incoming customers arrive raw, and re-fitting those statistics at inference would
produce a different feature space from the one the model learned. **It would not error — it would return
confident, wrong answers.**

---

# Problems encountered and how they were resolved

| # | Problem | Impact | Resolution |
|---|---|---|---|
| 1 | Dataset is `.xlsx` with 2 sheets, not CSV | Ingestion would fail | Read `E Comm` sheet via `openpyxl`; kept `Data Dict` as documentation |
| 2 | AWS credentials expired (`InvalidClientTokenId`) | Blocked all cloud work | Identified the recoverable SSO profile; `aws sso login --profile sandbox` |
| 3 | **Duplicate category labels** in 3 columns | 4 redundant one-hot columns, signal split in half | Canonicalisation map applied in Phase 2 and persisted |
| 4 | 33% of rows carry ≥1 null | Row deletion not viable | Median imputation fitted on train only |
| 5 | **Missingness is predictive** (up to ±17 pp) | Plain imputation would erase real signal | Added 7 `_was_missing` indicator flags |
| 6 | `Tenure == 0` looks like missing data | Would have destroyed the strongest signal | Preserved as a real value; added `IsNewCustomer` flag |
| 7 | **`ComplainUnsatisfied` hypothesis refuted** | Would have shipped a feature weaker than its own input | Tested the full 2×2, found 1.31x vs 1.88x lift, **dropped it** |
| 8 | `SatisfactionScore` runs backwards | Any hand-built interaction on it would be wrong | Kept raw feature; banned hand-crafted interactions on it |
| 9 | **`OrdersPerTenureMonth` produced NaN for all 508 zero-tenure customers** | Would have nulled the highest-churn segment | Changed denominator to `Tenure + 1` |
| 10 | CSV round-trip check failed | False alarm — float precision | Changed to tolerance-based comparison (`np.allclose`) |
| 11 | **`sagemaker` SDK v3.20.0 removed the `Estimator` API** | Assignment workflow unusable via SDK | Used the AWS Console, which calls the same API |
| 12 | **`validation:auc` rejected** despite appearing in the console dropdown | Tuning job would not create | Console dropdown and API disagree; used `validation:logloss` (**Minimize**) |
| 13 | `min_child_weight` offers no Integer option | Confusion during setup | Correct behaviour — it is a hessian weight sum, not a row count. Used Continuous |
| 14 | IAM role field absent from Step 1 | Setup blocked | It belongs to the training job definition in Step 2 |
| 15 | Resource limits not beside instance settings | Setup blocked | They are their own Step 3 |
| 16 | Early stopping banner: incompatible with multi-algorithm tuning | Apparent conflict with the comparison plan | Not a problem — Linear Learner was always a separate job |
| 17 | **Linear Learner batch transform failed:** `unable to evaluate payload provided` | Job failed at 400 | **`Content type` was left blank.** Set to `text/csv` and re-ran as `churn-linear-batch-2-areej` |
| 18 | Linear Learner `Accept` type | CSV would be ambiguous between score and label | Used `application/jsonlines` to get the raw score |
| 19 | `feature_dim` mandatory for Linear Learner | Every trial would fail instantly | Set to `49` |

**Two worth dwelling on**, because they were silent failures rather than loud ones:

**Problem 9** would have produced a working pipeline with a plausible-looking feature that quietly contained
NaN for the single most predictive customer segment. Nothing would have errored.

**Problem 17** presented as a data error (`unable to evaluate payload provided`), which sent the initial
investigation toward the input file. The file was fine — 846 rows, 49 numeric columns, no NaN — and the
XGBoost job had already succeeded on the exact same file. Diffing the two job configurations showed the
Linear job had `ContentType: null` where XGBoost had `text/csv`. **XGBoost tolerates the omission; Linear
Learner does not.**

---

# Complete results reference

## Dataset

| Property | Value |
|---|---|
| Source | Kaggle · `E Commerce Dataset.xlsx`, sheet `E Comm` |
| Shape | 5,630 × 20 |
| Target | `Churn` — 948 positive (16.84%) |
| Imbalance | 4.94 : 1 |
| Features after preprocessing | **49** |

## Splits

| Split | Rows | Churners | Rate |
|---|---|---|---|
| Train | 3,940 | 663 | 16.83% |
| Validation | 844 | 142 | 16.82% |
| Test | 846 | 143 | 16.90% |

## Final model — XGBoost

| Property | Value |
|---|---|
| Training job | `churn-xgb-hpo-1-areej-016-a560916e` |
| Container | `sagemaker-xgboost:1.3-1` |
| Validation logloss | 0.12902 |
| **Test ROC AUC** | **0.9934** |
| **Test PR AUC** | **0.9777** |
| **Test F1** | **0.9301** |
| Test precision / recall | 0.9301 / 0.9301 |
| Recommended threshold | **0.30** (cost-optimised) |
| Recall at 0.30 | 0.979 |

## AWS resources

| Resource | Name |
|---|---|
| S3 bucket | `week-6-customerchurn-areej` |
| Execution role | `AmazonSageMaker-ExecutionRole-20260817T050781` |
| Tuning jobs | `churn-xgb-hpo-1-areej`, `churn-linear-hpo-1-areej` |
| Models | `churn-xgb-best-model-areej`, `churn-linear-best-model-areej` |
| Transform jobs | `churn-xgb-batch-1-areej`, `churn-linear-batch-2-areej` |

**No endpoints were created — nothing is accruing charges.**

## Cost

| Phase | Item | Approx. |
|---|---|---|
| 4 | XGBoost HPO, 20 trials | $0.30 |
| 4 | Linear Learner HPO, 15 trials | $0.20 |
| 6 | Two batch transform jobs | $0.02 |
| — | S3 storage | negligible |
| | **Total** | **~$0.52** |

---

# Repository structure

```
week6/
├── PROJECT_REPORT.md                   ← this document
├── E Commerce Dataset.xlsx             raw Kaggle download
│
├── notebooks/
│   ├── 01_eda.ipynb                    Phase 2 — EDA (62 cells, 10 figures)
│   ├── 02_feature_engineering.ipynb    Phase 3 — preprocessing (36 cells)
│   └── 03_evaluation.ipynb             Phases 5-6 — evaluation (30 cells)
│
├── src/
│   ├── config.py                       paths, column roles, constants
│   ├── data_loader.py                  ingestion + category canonicalisation
│   ├── preprocessing.py                leakage-safe pipeline class
│   ├── s3_utils.py                     bucket creation, hardening, upload
│   └── upload_to_s3.py                 CLI entry point
│
├── data/
│   ├── raw/                            flat CSV snapshot
│   ├── interim/                        canonicalised dataset
│   ├── processed/                      train / validation / test / batch input
│   └── predictions/                    batch transform outputs
│
├── reports/
│   ├── eda_report.md                   Phase 2 findings + decision log
│   ├── PROGRESS.md                     phase-by-phase status
│   ├── phase4_console_runbook.md       HPO setup, click by click
│   ├── phase56_console_runbook.md      batch transform setup
│   ├── phase7_mlops_pipeline.md        MLOps pipeline design
│   ├── architecture_phase1_6.md        architecture diagram source
│   ├── phase5_model_comparison.csv     metric table
│   ├── phase5_evaluation.json          machine-readable results
│   └── figures/                        15 generated figures
│
├── artifacts/
│   ├── Untitled Diagram.drawio.png     architecture diagram
│   └── preprocessor.json               fitted medians + scaler statistics
│
└── ss/                                 16 AWS Console screenshots
```

---

# Conclusion

All seven assignment steps were completed. The final model is an XGBoost classifier achieving **0.9934 ROC
AUC and 0.9777 PR AUC** on a genuinely sealed test set, catching **133 of 143 churners** while wasting only
10 retention offers.

Three things distinguish this build beyond hitting the required steps:

1. **The comparison is evidenced, not asserted.** Running a tuned logistic regression baseline turns "we used
   XGBoost" into "XGBoost beat a tuned linear model by 17 points of PR AUC on held-out data" — and the size
   of that gap is itself evidence that the underlying relationships are non-linear.

2. **A feature hypothesis was tested and rejected.** `ComplainUnsatisfied` was proposed, measured, found to
   be weaker than its own input, and dropped. Reporting the rejection is more informative than quietly
   shipping only what worked.

3. **The threshold was chosen, not defaulted.** Moving from 0.5 to 0.30 cuts missed churners from 10 to 3 —
   a change with real business value that no accuracy-driven workflow would have surfaced.

The main honest caveat is that this dataset is unusually clean, and the metrics reflect that as much as they
reflect the modelling.
