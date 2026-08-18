# Phases 5 & 6 — Console Runbook: Batch Inference & Model Evaluation

**Goal:** run both tuned models over the 846 sealed test customers using **SageMaker Batch Transform**, then
score them on identical metrics.

Phases 5 and 6 fold together because Batch Transform produces the predictions that the evaluation scores.
This also satisfies the brief's *cost-sensitive deployment* requirement: Batch Transform spins an instance
up, scores the batch, and shuts down — unlike a real-time endpoint, which bills 24/7 whether or not anyone
calls it.

---

## Reference values

| Item | Value |
|---|---|
| Region | `us-east-1` |
| Bucket | `week-6-customerchurn-areej` |
| Batch input | `s3://week-6-customerchurn-areej/churn/batch/batch_input.csv` |
| Rows to score | 846 (features only, no target, no header) |
| Instance | `ml.m5.large`, count `1` |

### The two winning training jobs

| Model | Training job | Objective |
|---|---|---|
| XGBoost | `churn-xgb-hpo-1-areej-016-a560916e` | `validation:logloss` = 0.12902 |
| Linear Learner | `churn-linear-hpo-1-areej-014-442dd4cd` | `validation:binary_f_beta` = 0.63816 |

---

# Part 1 — Create the two models

Repeat this twice, once per model.

## 1.1 — XGBoost model

1. **SageMaker AI** → **Training** → **Hyperparameter tuning jobs** → `churn-xgb-hpo-1-areej`
2. Open the **Best training job** tab
3. Click **Create model** (top right)

| Field | Value |
|---|---|
| Model name | `churn-xgb-best-model` |
| IAM role | `AmazonSageMaker-ExecutionRole-20260817T050781` |

Leave the container image and model artifact **exactly as pre-filled** — the console populates them from the
training job. They should read:

```
Image     683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.3-1
Artifact  s3://week-6-customerchurn-areej/churn/output/
          churn-xgb-hpo-1-areej-016-a560916e/output/model.tar.gz
```

Click **Create model**.

## 1.2 — Linear Learner model

Same path, but from the `churn-linear-hpo-1-areej` tuning job.

| Field | Value |
|---|---|
| Model name | `churn-linear-best-model` |
| IAM role | `AmazonSageMaker-ExecutionRole-20260817T050781` |

Pre-filled values should read:

```
Image     382416733822.dkr.ecr.us-east-1.amazonaws.com/linear-learner:1
Artifact  s3://week-6-customerchurn-areej/churn/output/
          churn-linear-hpo-1-areej-014-442dd4cd/output/model.tar.gz
```

> A SageMaker **Model** is just metadata pointing at a container image and an artifact in S3. Creating one
> costs nothing and starts no compute — billing only begins when a transform job or endpoint uses it.

---

# Part 2 — Run the Batch Transform jobs

## 2.1 — XGBoost batch transform

**SageMaker AI** → **Inference** → **Batch transform jobs** → **Create batch transform job**

### Job configuration

| Field | Value |
|---|---|
| Job name | `churn-xgb-batch-1` |
| Model name | `churn-xgb-best-model` |
| Instance type | `ml.m5.large` |
| Instance count | `1` |
| Max payload size (MB) | `6` (default) |
| Batch strategy | `MultiRecord` (default) |

### Input data configuration

| Field | Value |
|---|---|
| S3 data type | **S3Prefix** |
| **Split type** | **Line** |
| Content type | `text/csv` |
| Compression | None |
| S3 location | `s3://week-6-customerchurn-areej/churn/batch/batch_input.csv` |

> **`Split type = Line` is the critical setting and it defaults to `None`.**
>
> Left on `None`, SageMaker sends the entire 302 KB file as one single record. XGBoost then returns **one
> prediction for the whole file** instead of 846. The job succeeds, the output looks plausible, and the
> evaluation is silently meaningless. This is the most common Batch Transform mistake.
>
> Set to `Line` and each CSV row becomes its own record — 846 rows in, 846 predictions out.

### Output data configuration

| Field | Value |
|---|---|
| S3 output path | `s3://week-6-customerchurn-areej/churn/predictions/xgboost/` |
| **Accept** | `text/csv` |
| **Assemble with** | **Line** |
| Encryption key | None |

> `Assemble with = Line` is the mirror of `Split type` — it joins the individual predictions back into one
> newline-delimited file rather than concatenating them into a single unreadable blob.

Click **Create job**. Runtime is ~3–4 minutes, nearly all of it instance provisioning.

## 2.2 — Linear Learner batch transform

Identical, with three changes:

| Field | Value |
|---|---|
| Job name | `churn-linear-batch-2-areej` |
| Model name | `churn-linear-best-model-areej` |
| **Accept** | **`application/jsonlines`** |

Everything else is the same — same input file, `Split type = Line`, **`Content type = text/csv`**,
`Assemble with = Line`, `ml.m5.large`.

> ### Do not leave Content type blank
>
> The console does not mark **Content type** as required and it defaults to empty. Left blank, the job fails
> a few seconds in with:
>
> ```
> ClientError: 400
> Message: unable to evaluate payload provided
> ```
>
> With no content type declared, Linear Learner cannot tell how to parse the bytes it receives. The error
> points at the payload, which misleadingly suggests the data is malformed — the data is fine, the
> *declaration* is missing.
>
> XGBoost happens to tolerate this; Linear Learner does not. Set it explicitly to `text/csv` on both jobs.
>
> Transform jobs cannot be edited after creation, so a failed job has to be recreated under a new name.

Output path: `s3://week-6-customerchurn-areej/churn/predictions/linear/`

> **Why a different Accept type.** The two algorithms return different shapes. XGBoost emits a bare
> probability per line, which CSV handles fine. Linear Learner returns *two* values — a `score` and a
> `predicted_label` — and under `text/csv` it is ambiguous which you get. `application/jsonlines` returns
> one explicit JSON object per line:
>
> ```
> {"score": 0.0731, "predicted_label": 0}
> ```
>
> We need the **`score`**, not the label. The label is thresholded at 0.5, and part of Phase 5 is finding a
> better threshold than 0.5 for an imbalanced problem — that requires the raw probability.

---

# Part 3 — Verify the output

Once both jobs show **Completed**, check the row counts. This is the step that catches a wrong `Split type`.

```bash
aws s3 ls s3://week-6-customerchurn-areej/churn/predictions/ --recursive --profile sandbox
```

Two files should exist, named after the input:

```
churn/predictions/xgboost/batch_input.csv.out
churn/predictions/linear/batch_input.csv.out
```

**Each must contain exactly 846 lines.** If either has 1 line, `Split type` was left on `None` — fix it and
re-run that job.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| Output file has 1 line instead of 846 | `Split type` left on `None` |
| Output is one long unbroken blob | `Assemble with` left on `None` |
| `ClientError: 400 — unable to evaluate payload provided` | **`Content type` was left blank.** Set it to `text/csv`. Despite the wording, the input data is not the problem |
| Linear output has labels but no scores | `Accept` left as default instead of `application/jsonlines` |
| Prediction count is 847 | A header row is present in the input — ours has none, so this shouldn't occur |
| `AccessDenied` | Wrong execution role on the model |

---

## When both jobs are done

Tell me and I'll pull both prediction files down and produce the Phase 5 evaluation:

- ROC AUC, PR AUC, F1, precision, recall — **both models, identical code, same 846 rows**
- Confusion matrices at the default 0.5 threshold
- ROC and precision-recall curves, overlaid for comparison
- **Threshold tuning** — 0.5 is arbitrary and almost certainly wrong at 16.84% churn; we find the cut-off
  that best balances catching churners against wasted retention offers
- A verdict on the overfitting risk flagged in Phase 4: the XGBoost winner chose `max_depth = 10`,
  `min_child_weight = 1.0` and `gamma = 0.0` — the least-regularised corner of every range it was given.
  The gap between its validation logloss and its test-set performance is the evidence either way.

### Cost so far

| Phase | Item | Approx. |
|---|---|---|
| 4 | XGBoost HPO, 20 trials | $0.30 |
| 4 | Linear Learner HPO, 15 trials | $0.20 |
| 6 | Two batch transform jobs | $0.02 |
| — | S3 storage | negligible |
| | **Total** | **~$0.52** |

No endpoints were created, so nothing is accruing charges once the transform jobs finish.
