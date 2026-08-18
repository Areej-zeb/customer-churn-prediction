# Customer Churn Prediction

End-to-end machine learning pipeline predicting e-commerce customer churn, built on **AWS SageMaker** — from
raw data through exploratory analysis, feature engineering, hyperparameter tuning, batch inference and
evaluation, plus an MLOps pipeline design for automating the whole workflow.

**Two models were trained and compared** so the algorithm choice is backed by evidence rather than
assertion: XGBoost against a tuned logistic regression baseline.

| Metric (sealed test set) | XGBoost | Logistic Regression |
|---|---|---|
| ROC AUC | **0.9934** | 0.9367 |
| PR AUC | **0.9777** | 0.8093 |
| F1 | **0.9301** | 0.6667 |
| Churners caught (of 143) | **133** | 125 |
| Wasted retention offers | **10** | 107 |

---

## Architecture

![End-to-end architecture](artifacts/Untitled%20Diagram.drawio.png)

Local preparation (blue) → **Amazon S3** as the single handoff (orange) → **SageMaker** tuning and inference
(green) → evaluation. The test set enters only at Batch Transform, never at tuning — nothing fitted ever
saw those 846 rows.

---

## Dataset

[E-Commerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) (Kaggle)

| Property | Value |
|---|---|
| Customers | 5,630 |
| Raw columns | 20 |
| Features after engineering | **49** |
| Churn rate | 16.84% (948 churners) |
| Class imbalance | 4.94 : 1 |

---

## What the project covers

**Exploratory analysis** — a full data-quality audit that surfaced three defects: duplicate category labels
encoding the same value twice (`CC` vs `Credit Card`), nulls across 7 columns affecting 33% of rows, and
`Tenure == 0` masquerading as missing data when it is in fact the strongest churn signal in the dataset
(53.5% churn vs a 16.8% base rate).

**Feature engineering** — median imputation with missingness indicator flags (missingness turned out to be
predictive, swinging churn by up to 17 percentage points), one-hot encoding, scaling, and seven derived
features. `CashbackPerOrder` ranks first of all 49 features by mutual information.

**Leakage-safe preprocessing** — every fitted statistic (imputation medians, encoder categories, scaler
mean/std) is learned on the training split only. Verified by an explicit check that the validation set is
*not* re-centred.

**Hyperparameter tuning** — Bayesian optimisation on SageMaker, 20 trials for XGBoost and 15 for Linear
Learner, with `scale_pos_weight = 4.943` handling the class imbalance.

**Cost-sensitive inference** — SageMaker Batch Transform rather than a real-time endpoint: ~$0.60/month
against ~$83/month for an always-on endpoint, for a workload that only needs nightly scoring.

**Threshold tuning** — moving the decision threshold from the default 0.5 to **0.30** cuts missed churners
from 10 to 3, a 36.7% reduction in expected business cost.

**MLOps design** — a SageMaker Pipeline design automating ingestion through conditional model registration,
including the quality gate, drift-triggered retraining, and the training/serving skew problem that a manual
workflow hides.

---

## Repository structure

```
├── PROJECT_REPORT.md                   full write-up — every decision, result and problem
├── E Commerce Dataset.xlsx             raw dataset
│
├── notebooks/
│   ├── 01_eda.ipynb                    exploratory analysis and data quality audit
│   ├── 02_feature_engineering.ipynb    preprocessing, feature engineering, splits
│   └── 03_evaluation.ipynb             model comparison and threshold tuning
│
├── src/
│   ├── config.py                       paths, column roles, constants
│   ├── data_loader.py                  ingestion and category canonicalisation
│   ├── preprocessing.py                leakage-safe preprocessing pipeline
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
│   ├── eda_report.md                   EDA findings and decision log
│   ├── phase4_console_runbook.md       SageMaker HPO setup, step by step
│   ├── phase56_console_runbook.md      batch transform setup
│   ├── phase7_mlops_pipeline.md        MLOps pipeline design
│   └── figures/                        15 generated figures
│
├── artifacts/                          architecture diagram, fitted preprocessor stats
└── ss/                                 AWS Console screenshots
```

---

## Running it

```bash
pip install -r requirements.txt
```

Run the notebooks in order — `01_eda` → `02_feature_engineering` → `03_evaluation`. The first two run
entirely locally; the third reads batch transform outputs from `data/predictions/`.

To upload the processed datasets to your own S3 bucket:

```bash
python -m src.upload_to_s3 --bucket YOUR_BUCKET --region us-east-1 --create-bucket
```

Training and tuning were run through the AWS Console — `reports/phase4_console_runbook.md` documents every
setting, including the non-obvious ones that cause silent failures.

---

## Notes on the results

ROC AUC of 0.9934 is high for churn modelling and worth reading with care. The leakage checks all pass, and
this specific dataset is widely reported to yield 96–98% accuracy with tree ensembles — the signal is real,
but the dataset is unusually clean. These should not be taken as typical production numbers.

The ~17-point PR AUC gap between XGBoost and logistic regression is itself a finding: it is evidence the
churn relationships are non-linear, consistent with `SatisfactionScore` behaving non-monotonically (score 5
churns *most*, at 23.8%), which a linear model structurally cannot represent.

Full detail, including a feature hypothesis that was tested and rejected, is in
[PROJECT_REPORT.md](PROJECT_REPORT.md).
