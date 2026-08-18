# Phase 2 — EDA Findings & Decision Log

**Project:** E-Commerce Customer Churn Prediction  
**Dataset:** Kaggle — E Commerce Dataset.xlsx (sheet `E Comm`)  
**Shape:** 5,630 rows x 20 columns  
**Target:** `Churn` — 948 positive / 4,682 negative (16.84% churn)

---

## 1. Structural integrity

| Check | Result |
|---|---|
| Rows / columns | 5,630 / 20 |
| Fully duplicated rows | 0 |
| Duplicate CustomerID | 0 |
| CustomerID unique key | Yes |
| Unclassified columns | None |

`CustomerID` is a surrogate key, excluded from the feature set.

## 2. Data quality issues and remedies

### 2.1 Missing values

7 numeric columns carry nulls (4.46%–5.45% each). **1,856 rows (33.0%) have at least one null**, so row deletion is not viable.

| Column | Nulls | % |
|---|---|---|
| `DaySinceLastOrder` | 307 | 5.45% |
| `OrderAmountHikeFromlastYear` | 265 | 4.71% |
| `Tenure` | 264 | 4.69% |
| `OrderCount` | 258 | 4.58% |
| `CouponUsed` | 256 | 4.55% |
| `HourSpendOnApp` | 255 | 4.53% |
| `WarehouseToHome` | 251 | 4.46% |

**Missingness is not random — it is predictive.** Churn rate conditioned on whether a field is missing:

| Column | churn % when present | churn % when missing | difference |
|---|---|---|---|
| `WarehouseToHome` | 16.06% | 33.47% | +17.41 pp |
| `Tenure` | 16.16% | 30.68% | +14.52 pp |
| `CouponUsed` | 17.49% | 3.12% | -14.37 pp |
| `OrderAmountHikeFromlastYear` | 17.41% | 5.28% | -12.13 pp |
| `OrderCount` | 17.31% | 6.98% | -10.33 pp |
| `HourSpendOnApp` | 16.56% | 22.75% | +6.19 pp |
| `DaySinceLastOrder` | 16.80% | 17.59% | +0.79 pp |

Customers missing `WarehouseToHome` churn at 33.5% versus 16.1% when present — and `CouponUsed` runs strongly the other way. Imputing these silently would erase real signal.

**Decisions:**

1. Median-impute in Phase 3 inside a scikit-learn `Pipeline`, so imputation statistics are learned on the training split only and applied to validation/test — never fit on the full dataset (that would leak information across the split boundary).
2. **Add binary `<column>_was_missing` indicator flags** for the affected columns so the model can use the missingness signal the table above demonstrates.

### 2.2 Duplicate category labels

Three columns encoded the same category under two labels. Unmerged, one-hot encoding would create **4 redundant columns** and split each signal across duplicates.

| Column | Raw label | Canonical label |
|---|---|---|
| `PreferredLoginDevice` | `Phone` | `Mobile Phone` |
| `PreferredPaymentMode` | `CC` | `Credit Card` |
| `PreferredPaymentMode` | `COD` | `Cash on Delivery` |
| `PreferedOrderCat` | `Mobile` | `Mobile Phone` |

**Decision:** applied in Phase 2 (`data_loader.canonicalize_categories`) and persisted to `data/interim/`. This is a data-correctness fix, not a modelling choice, so it belongs upstream.

### 2.3 Outliers and value semantics

- **`WarehouseToHome`** — distribution runs to 36 then jumps to 126/127 with a clean gap. 2 rows affected. *Decision:* cap at the 99th percentile in Phase 3; too few rows to justify dropping.
- **`Tenure == 0`** — 508 rows. **Not missing data.** These are new customers churning at 53.5% vs 12.2% for tenured customers. *Decision:* preserve zero as a real value; add an `IsNewCustomer` flag.
- **Right skew** — `CouponUsed` (2.55) and `OrderCount` (2.20). *Decision:* `log1p` optional — XGBoost is invariant to monotonic transforms, so low priority.

## 3. Target imbalance

- Churn rate **16.84%** — imbalance ratio **4.94 : 1**
- Majority-class baseline accuracy is **83.16%** — accuracy is disqualified as a metric

**Decisions carried into Phase 3–5:**

| Decision | Rationale |
|---|---|
| Stratify every split on `Churn` | Keeps class ratio stable across train/val/test |
| `scale_pos_weight = 4.939` | XGBoost positive-class reweighting; cheaper and less noisy than SMOTE |
| Headline metrics: PR AUC, ROC AUC, F1, Recall | PR AUC ignores true negatives, which dominate here |
| Tune the decision threshold, do not assume 0.5 | A missed churner costs more than a wasted retention offer |

## 4. Predictive signal

All 8 of 8 categorical/ordinal features test significant at 5% (chi-square). Strongest by Cramér's V: **`Complain`** (V = 0.250).

7 of 10 numeric features test significant (Mann-Whitney U).

**Top 5 by mutual information:**

| Rank | Feature | MI |
|---|---|---|
| 1 | `CashbackAmount` | 0.1425 |
| 2 | `Tenure` | 0.1157 |
| 3 | `Complain` | 0.0287 |
| 4 | `DaySinceLastOrder` | 0.0263 |
| 5 | `PreferedOrderCat` | 0.0260 |

## 5. Engineered feature candidates for Phase 3

| Feature | Definition | Evidence | Verdict |
|---|---|---|---|
| `IsNewCustomer` | `Tenure == 0` | 53.5% churn vs 16.8% base (3.2x lift) | **Accept** |
| `TenureBucket` | Binned tenure | Churn drops sharply with tenure (53.5% at 0 -> 7.5% by 4-6 months); 24+ months has zero churners (n=429) | **Accept** |
| `CashbackPerOrder` | `CashbackAmount / OrderCount` | Normalises reward by activity | Accept |
| `CouponRate` | `CouponUsed / OrderCount` | Discount dependence | Accept |
| `OrdersPerTenureMonth` | `OrderCount / Tenure` | Purchase velocity | Accept |
| `DaysPerOrder` | `DaySinceLastOrder / OrderCount` | Recency normalised by frequency | Accept |
| `EngagementScore` | `HourSpendOnApp * NumberOfDeviceRegistered` | Combined engagement | Accept |
| `ComplainUnsatisfied` | `Complain == 1 AND SatisfactionScore <= 2` | 1.31x lift vs 1.88x for raw `Complain` alone | **REJECT** |

All are built from current-state columns only — no target leakage.

### 5.1 Refuted hypothesis: `ComplainUnsatisfied`

The expectation was that complaint + low satisfaction would compound. **The data says the opposite,** consistently in both branches:

| Complain | LowSatisfaction | n | churn % |
|---|---|---|---|
| 0 | False | 2,818 | 12.49% |
| 0 | True | 1,208 | 7.28% |
| 1 | False | 1,062 | 36.53% |
| 1 | True | 542 | 22.14% |

The interaction (1.31x) is **weaker** than raw `Complain` (1.88x) — it splits the high-churn complainer group and retains the weaker half. Rejected.

### 5.2 Counter-intuitive finding: `SatisfactionScore` direction

Churn *rises* with reported satisfaction. Score **5** churns at **23.83%** — the highest of any level — while score 1 churns at 11.51%.

| SatisfactionScore | n | churn % |
|---|---|---|
| 1 | 1,164 | 11.51% |
| 2 | 586 | 12.63% |
| 3 | 1,698 | 17.20% |
| 4 | 1,074 | 17.13% |
| 5 | 1,108 | 23.83% |

Either the field is reverse-coded at source or the survey fires at moments preceding churn; the data dictionary does not disambiguate. **Decision:** keep the raw feature (significant, Cramér's V = 0.111) and let XGBoost learn the true shape directly. Build **no** hand-crafted interactions on it until its coding is confirmed.

## 6. Figure gallery (presentation notes)

All figures live in `reports/figures/`. Each carries **what it shows** and a **talking point** for the deck.

### Figure 1 — Missing values

![Missing values](figures/01_missing_values.png)

**Shows:** Left, the share of rows missing each field (7 columns, 4.46%–5.45%). Right, where those gaps fall across all 5,630 customers.

**Talking point:** Each column looks harmless alone, but the gaps land on *different* customers — 1,856 rows (33%) are missing at least one field, so deleting rows is not an option. The longest run of consecutive nulls is 3 rows, which rules out a bulk ingestion failure and points to genuinely scattered gaps.

### Figure 2 — Numeric spread and outliers

![Numeric boxplots](figures/02_numeric_boxplots.png)

**Shows:** Boxplot of every numeric feature, exposing spread and extreme values.

**Talking point:** `CouponUsed` and `OrderCount` have long right tails (11–12% of rows flagged by the IQR rule) — these are real heavy-tailed counts, not errors, so we keep them. `WarehouseToHome` is the exception: two impossible values at 126 and 127 km.

### Figure 3 — Target distribution

![Target distribution](figures/03_target_distribution.png)

**Shows:** 4,682 retained vs 948 churned — 16.84% churn, a 4.94 : 1 imbalance.

**Talking point:** The most consequential slide in the deck. Because a model that predicts *nobody churns* already scores 83.16% accuracy, accuracy is disqualified as a metric. This one number forces stratified splits, `scale_pos_weight = 4.94`, and PR AUC / recall as headline metrics.

### Figure 4 — Numeric distributions

![Numeric distributions](figures/04_numeric_distributions.png)

**Shows:** Histogram of each numeric feature with the median marked in red.

**Talking point:** Most features are right-skewed counts. The one to point at is `Tenure`: a pronounced spike at zero that is *not* missing data — those are 508 brand-new customers, and they turn out to be the strongest churn signal in the dataset.

### Figure 5 — Categorical distributions

![Categorical distributions](figures/05_categorical_distributions.png)

**Shows:** Level counts for every categorical and ordinal feature, *after* label canonicalisation.

**Talking point:** This is the post-fix picture — `PreferredLoginDevice` now has 2 levels instead of 3, `PreferredPaymentMode` 5 instead of 7. Also note how uneven the level sizes are: UPI (414) and Grocery (410) are small groups, so their churn rates need reading with care.

### Figure 6 — Churn rate by category

![Churn by category](figures/06_churn_by_category.png)

**Shows:** Churn rate for every level against the 16.8% base line (dashed). Red = above base. Every bar is annotated with its sample size.

**Talking point:** The clearest signal slide. `Complain` splits hardest — 31.7% vs 10.9%. Mobile Phone buyers churn at 27.4% against Grocery's 4.9%; Single customers 26.7% vs Married 11.5%. Gender barely moves the needle (17.7% vs 15.5%). And `SatisfactionScore` runs **backwards** — score 5 churns most.

### Figure 7 — Numeric features by churn outcome

![Numeric by churn](figures/07_numeric_by_churn.png)

**Shows:** Each numeric feature split into retained vs churned.

**Talking point:** `Tenure` separates the two classes more cleanly than anything else — median 10 months for retained customers versus 1 month for churners. `CashbackAmount` and `DaySinceLastOrder` also shift down for churners, while `HourSpendOnApp` and `CouponUsed` barely move at all.

### Figure 8 — Mutual information (original features)

![Mutual information](figures/08_mutual_information.png)

**Shows:** All 18 original features ranked by mutual information with churn — a measure that captures **non-linear** dependence, unlike correlation.

**Talking point:** Two features carry most of the signal: `CashbackAmount` (0.142) and `Tenure` (0.116). Everything else sits below 0.03. Useful as a sanity check before modelling, though not a substitute for proper feature selection on preprocessed data.

### Figure 9 — Correlation matrix

![Correlation heatmap](figures/09_correlation_heatmap.png)

**Shows:** Spearman correlation between all numeric/ordinal features and the target.

**Talking point:** Only one genuinely strong pair — `CouponUsed` ↔ `OrderCount` at **0.73**, which makes sense since coupons are redeemed per order. Churn's strongest linear relationship is `Tenure` at **−0.40**, then `Complain` at +0.25. Nothing here is collinear enough to force dropping a feature for XGBoost.

### Figure 10 — Engineered vs original features

![Engineered feature MI](figures/10_engineered_feature_mi.png)

**Shows:** The engineered candidates (orange) ranked against the original features (blue) on the same mutual-information scale.

**Talking point:** The payoff slide. **`CashbackPerOrder` ranks #1 overall**, above every raw feature, and **4 of the top 6 are engineered**. It also shows the failure honestly: `ComplainUnsatisfied` sits near zero at the bottom of the chart — which is exactly why it was rejected rather than shipped.

## 7. Handoff to Phase 3

**Input:** `data/interim/ecommerce_churn_canonicalized.csv`

1. Drop `CustomerID`
2. Build the **accepted** engineered features from §5 (exclude the rejected `ComplainUnsatisfied`)
3. Stratified split 70/15/15 into train/validation/test
4. Fit imputation + encoding + scaling **on train only**, transform val/test
5. One-hot encode categoricals; leave ordinals as integers
6. Write `train.csv`, `validation.csv`, `test.csv` to S3 — target as the **first column, no header** (SageMaker built-in XGBoost requires this)

---

*Generated by `notebooks/01_eda.ipynb`.*