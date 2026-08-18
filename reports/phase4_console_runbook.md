# Phase 4 — Console Runbook: Training & Hyperparameter Tuning

**Approach:** AWS Console (SageMaker AI), no SDK required.
**Why:** the installed `sagemaker` SDK is v3.20.0, which removed the classic `Estimator` API. The console
calls the same underlying AWS API, so nothing is lost — and it produces clean screenshots for the write-up.

---

## Before you start — reference values

Copy these; you'll paste them repeatedly.

| Item | Value |
|---|---|
| **Region** | `us-east-1` |
| **Bucket** | `week-6-customerchurn-areej` |
| **Execution role** | `AmazonSageMaker-ExecutionRole-20260817T050781` |
| **Train channel** | `s3://week-6-customerchurn-areej/churn/train/` |
| **Validation channel** | `s3://week-6-customerchurn-areej/churn/validation/` |
| **Output path** | `s3://week-6-customerchurn-areej/churn/output/` |
| **Instance type** | `ml.m5.xlarge` |
| **`scale_pos_weight`** | `4.943` |

> Make sure you're in **us-east-1** (top-right region selector) before anything else. SageMaker resources are
> region-scoped, and the bucket lives in us-east-1.

---

## Step 1 — Open the tuning job wizard

1. AWS Console → search **SageMaker AI** → open it
2. Left nav → **Training** → **Hyperparameter tuning jobs**
3. Click **Create hyperparameter tuning job**

---

## Step 2 — Job settings

| Field | Value |
|---|---|
| Name | `churn-xgb-hpo-1-areej` |
| Tuning strategy | **Bayesian** |
| Warm start | Not enabled |
| Early stopping | **Auto** |

> **There is no IAM role field on this page** — it belongs to the *training job definition* in the next
> step. If you're looking for it here, keep going.
>
> **Set Early stopping to `Auto`, not `Off`.** It terminates trials that are clearly not going to beat the
> current best, trimming cost with no downside. This is distinct from the `early_stopping_rounds`
> hyperparameter added later: that stops boosting rounds *within* one trial, this stops whole trials.

**Why Bayesian:** each round of trials learns from previous results rather than sampling blindly, which
matters when the budget is only 20 jobs. Random search would need far more trials to cover 6 dimensions.

Click **Next**.

---

## Step 3 — Training job definition

Click **Add training job definition**. The role and algorithm are configured here.

| Field | Value |
|---|---|
| Definition name | `churn-xgb-def-1` |
| **IAM role** | **`AmazonSageMaker-ExecutionRole-20260817T050781`** |

### Algorithm

| Field | Value |
|---|---|
| Algorithm source | **Amazon SageMaker built-in algorithm** |
| Algorithm | **`Tabular - XGBoost`** |
| Version | Whatever the console offers (`v1.3` is fine) |
| Input mode | **File** |

> The console presents the algorithm and version as one dropdown entry, e.g. `Tabular - XGBoost : v1.3`.
> Any 1.x version works — `scale_pos_weight`, `early_stopping_rounds`, `eval_metric=auc` and
> `objective=binary:logistic` are all supported throughout the 1.x line, and the CSV input format is
> unchanged. Do not hunt for a specific version.
>
> For **Part B**, the entry you want in this same dropdown is `Tabular - Linear Learner`.

### Objective metric

| Field | Value |
|---|---|
| Metric | `validation:logloss` |
| Type | **Minimize** |

> ### The objective-metric trap
>
> **`validation:auc` does not work here**, despite appearing in the console dropdown. The console populates
> that dropdown from a generic XGBoost metric list, but the `Tabular - XGBoost` algorithm defines its own
> narrower `metric_definitions`. Selecting AUC fails at create time with:
>
> ```
> ValidationException: The objective metric for the hyperparameter tuning job,
> [validation:auc], isn't present in the metric definitions.
> ```
>
> The dropdown and the API disagree. **The API is authoritative.** Intersecting the two leaves only:
> `rmse`, `mae`, `logloss`, `error`, `ndcg`, `map`.
>
> **Choose `validation:logloss` and set the type to `Minimize`.**
>
> | Rejected option | Why |
> |---|---|
> | `validation:error` | This is 1 − accuracy. At 16.84% churn, predicting "nobody churns" scores 83.16% accuracy while catching zero churners — tuning on it selects the worst model |
> | `validation:rmse`, `validation:mae` | Regression metrics; meaningless for a binary target |
> | `validation:ndcg`, `validation:map` | Ranking metrics for search/recommendation, not classification |
>
> **`Minimize` is not optional.** Logloss is an error metric where lower is better. Left on `Maximize`, the
> tuner will correctly identify and return the *worst* of the 20 trials.
>
> Logloss is a good fit on its merits, not merely the least-bad survivor. It is a **proper scoring rule**:
> it rewards well-calibrated probabilities rather than performance at one arbitrary cut-off. Since the
> decision threshold gets tuned separately in Phase 5, good probability estimates are exactly what HPO
> should be optimising for. It also honours `scale_pos_weight`, so the imbalance correction still applies.
>
> Must be `validation:`, never `train:` — optimising on training metrics selects whichever trial overfits
> hardest.
>
> **The tuning objective does not constrain evaluation.** ROC AUC, PR AUC, F1, precision, recall and the
> confusion matrix are all still computed in Phase 5 from raw predictions. XGBoost and Linear Learner are
> tuned on different objectives, which is fine — what must match is the *evaluation*, and both are scored on
> identical metrics against the same 846 sealed test rows.

### Hyperparameter ranges

Add each of these as a **tunable** hyperparameter:

| Hyperparameter | Type | Min | Max | Scaling | What it controls |
|---|---|---|---|---|---|
| `max_depth` | Integer | `3` | `10` | Auto | Tree depth — the main overfitting lever |
| `eta` | Continuous | `0.01` | `0.3` | **Logarithmic** | Learning rate |
| `subsample` | Continuous | `0.5` | `1.0` | Auto | Row sampling per tree |
| `colsample_bytree` | Continuous | `0.5` | `1.0` | Auto | Column sampling per tree |
| `min_child_weight` | **Continuous** | `1` | `10` | Auto | Minimum leaf weight — regularisation |
| `gamma` | Continuous | `0` | `5` | Auto | Minimum loss reduction to split |

> **`eta` uses logarithmic scaling** because learning rates matter multiplicatively — the gap between 0.01
> and 0.02 is far more consequential than between 0.29 and 0.30. Linear scaling would waste most trials in
> the high end where differences barely register.

> **`min_child_weight` is Continuous, not Integer** — the console offers no Integer option for it and that
> is correct. In XGBoost it is the minimum sum of instance *hessian weight* in a child, a float rather than
> a row count. SageMaker types it continuous over 0–120. Only `max_depth` is a true Integer range here
> (SageMaker caps it at 10).

### Static hyperparameters

Add each of these as a **static** hyperparameter:

| Hyperparameter | Value | Why |
|---|---|---|
| `objective` | `binary:logistic` | Binary classification returning probabilities |
| `eval_metric` | `logloss` | Drives `early_stopping_rounds` — see note below |
| `num_round` | `300` | Upper bound on boosting rounds |
| `early_stopping_rounds` | `20` | Stops a trial once validation AUC stalls — saves money |
| `scale_pos_weight` | `4.943` | The 4.94:1 imbalance ratio from the **training split** |

> **Why `eval_metric = logloss` and not `auc`.** This hyperparameter drives XGBoost's internal
> `early_stopping_rounds`, which is a separate mechanism from the tuning objective:
>
> - **objective metric** (`validation:logloss`) — how the tuner ranks the 20 trials against each other
> - **`eval_metric`** (`logloss`) — how XGBoost decides when to stop adding trees *within* one trial
>
> Setting both to logloss means a trial stops when the same signal the tuner cares about stops improving.
> Leaving `eval_metric` as `auc` would not error, it would simply early-stop on a metric nothing downstream
> reads.

> **`scale_pos_weight = 4.943` is the key line.** It tells XGBoost to weight each churner ~5x a non-churner,
> correcting for the imbalance. Without it the model optimises for the 83% majority and under-predicts churn.
> It is deliberately **static, not tuned** — it's a known property of the data, not a free parameter.

Click **Next**.

---

## Step 4 — Input data configuration

Create **two** channels. This is the step most likely to trip you up — take care with content type.

### Channel 1

| Field | Value |
|---|---|
| Channel name | `train` |
| Content type | `text/csv` |
| Compression | None |
| Record wrapper | None |
| S3 data type | **S3Prefix** |
| S3 location | `s3://week-6-customerchurn-areej/churn/train/` |

### Channel 2

| Field | Value |
|---|---|
| Channel name | `validation` |
| Content type | `text/csv` |
| Compression | None |
| Record wrapper | None |
| S3 data type | **S3Prefix** |
| S3 location | `s3://week-6-customerchurn-areej/churn/validation/` |

> The channel names must be exactly `train` and `validation` (lowercase). Built-in XGBoost looks for those
> literal names — `Train` or `val` will fail. The `validation` channel is also what `early_stopping_rounds`
> and the `validation:auc` objective depend on.
>
> **Content type must be `text/csv`.** Our files have the target in the first column and no header row,
> which is exactly what this expects.

Click **Next**.

---

## Step 5 — Output, resources and limits

> **The wizard splits resources across two different steps.** Its actual structure is:
>
> ```
> Step 1  Define job settings              <- name, early stopping, strategy
> Step 2  Create training job definition
>           Configure algorithm and parameters   <- IAM role, algorithm, hyperparameters
>           Define data input and output         <- train/validation channels, output path
>           Configure resources                  <- instance type, count, volume, spot
> Step 3  Configure tuning job resources    <- MAX JOBS / MAX PARALLEL JOBS
> Step 4  Review and create
> ```
>
> **Max jobs (20) and max parallel jobs (3) are in Step 3**, not alongside the instance type in Step 2.
> The Step 2 resource page controls what *each individual trial* gets; Step 3 governs the search as a whole.

### Output data configuration

| Field | Value |
|---|---|
| S3 output path | `s3://week-6-customerchurn-areej/churn/output/` |
| Encryption key | None (bucket already has SSE-S3 default encryption) |

### Resource configuration

| Field | Value |
|---|---|
| Instance type | `ml.m5.xlarge` |
| Instance count | `1` |
| Additional volume size per instance | `5` GB |
| Encryption key | No custom encryption |
| Managed spot training | **Disabled** |

> **Leave Managed spot training off.** It cuts compute cost ~70%, but each trial runs 3-4 minutes and the
> whole job costs about $0.30 — so the saving is pennies while introducing interruption risk and
> unpredictable queue times across a 20-trial Bayesian search. Worth one line in the write-up as a cost
> lever you evaluated and declined with reasons; that is the kind of judgement the "cost-sensitive" part of
> the brief is looking for.

### Resource limits

| Field | Value |
|---|---|
| Maximum training jobs | **20** |
| Maximum parallel training jobs | **3** |
| Max runtime per training job | `3600` seconds |

> **Why 3 parallel and not 20.** Bayesian optimisation picks each trial based on what earlier trials
> revealed. Running all 20 at once would make them all uninformed guesses — you'd have paid for 20 jobs and
> got random search. Three at a time keeps it converging while still finishing in ~25 minutes.

Click **Next** → review → **Create hyperparameter tuning job**.

---

## Step 6 — Monitor

The job list shows status `InProgress`. Expect **~25–35 minutes** for all 20 trials.

Click into the tuning job to see:

- **Training jobs** tab — every trial, its status, and its `validation:auc`
- **Best training job** tab — the winning trial and its hyperparameters

### What to capture for the assignment

1. The tuning job overview showing 20 completed trials
2. The **Best training job** panel — hyperparameters and objective value
3. The training-jobs table sorted by `validation:auc`, showing the spread between best and worst

### Expected result

The tuning job reports **validation logloss**, where **lower is better**. Do not compare this number to the
0.9579 ROC AUC from the Phase 3 sanity check — they are different scales measuring different things. ROC AUC
gets computed in Phase 5 from the actual predictions, and *that* is the number to hold against 0.9579.

What to sanity-check instead:

- **The trials should show a clear spread.** If all 20 land on near-identical logloss, the hyperparameters
  probably aren't varying — check that the ranges were saved as tunable rather than static.
- **The best trial should be meaningfully better than the worst.** That spread is the evidence tuning did
  something, and it's worth a screenshot for the write-up.
- **Watch for a degenerate result.** Logloss around 0.45 combined with a model that predicts one class for
  everything means the target column isn't first, or a header row crept into the CSV.

Phase 5 is where the real verdict lands: if tuned XGBoost cannot beat the untuned local baseline of 0.9579
ROC AUC on the test set, something upstream is wrong.

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ClientError: Unable to read data` | Content type isn't `text/csv`, or S3 path is missing its trailing `/` |
| All trials fail instantly | Channel names aren't exactly `train` / `validation` |
| `AccessDenied` on S3 | Wrong execution role selected in Step 2 |
| `ValidationException: objective metric ... isn't present in the metric definitions` | You selected `validation:auc`. The console offers it but this algorithm does not emit it — use `validation:logloss` |
| Tuner returns an obviously bad model | Objective type left on `Maximize` for logloss. It must be **Minimize** |
| Objective metric never reports | The `validation` channel is missing or misnamed |
| All trials show identical scores | Hyperparameter ranges were saved as static instead of tunable |

---

## Part B — Logistic Regression baseline (SageMaker Linear Learner)

To compare models, run a **second** tuning job using SageMaker's built-in **Linear Learner** with
`loss = logistic` — that combination *is* logistic regression, trained the SageMaker-native way.

The input files need no changes: Linear Learner reads the same `text/csv` layout (target first, no header)
from the same two channels.

> **Your Phase 3 scaling now pays off.** `StandardScaler` was flagged at the time as having no effect on
> XGBoost, included only because the brief asked for it. Linear models are a different story — without
> feature scaling, gradient descent converges badly when inputs span wildly different ranges
> (`CashbackAmount` ~177 vs `CouponRate` ~0.6). The data is already in the right shape for this.

### Create the second tuning job

Same path: **Training → Hyperparameter tuning jobs → Create**.

| Field | Value |
|---|---|
| Name | `churn-linear-hpo-1` |
| IAM role | `AmazonSageMaker-ExecutionRole-20260817T050781` |
| Tuning strategy | **Bayesian** |
| Algorithm | **Linear Learner** (built-in) |
| Input mode | **File** |
| Objective metric | `validation:binary_f_beta` |
| Type | **Maximize** |

> **`binary_f_beta` at `f_beta = 1.0` is F1 — the same objective the XGBoost job uses.** Both models are
> therefore tuned on identical criteria, which makes the comparison clean. Linear Learner's other options
> (`objective_loss`, `binary_classification_accuracy`, `precision`, `recall`) are all worse fits: accuracy
> is useless at 16.84% churn, and precision or recall alone can be gamed by shifting the threshold.
>
> Both models are then scored on **identical metrics we compute ourselves** against the sealed test set in
> Phase 5 — same 846 rows, same code.

### Static hyperparameters

| Hyperparameter | Value | Why |
|---|---|---|
| `predictor_type` | `binary_classifier` | Binary classification |
| **`feature_dim`** | **`49`** | **Required.** Our feature count — the job fails without it |
| `loss` | `logistic` | This is what makes it logistic regression |
| `binary_classifier_model_selection_criteria` | `f_beta` | Matches the tuning objective |
| `f_beta` | `1.0` | F1 |
| `positive_example_weight_mult` | `balanced` | Linear Learner's equivalent of `scale_pos_weight` — computes the 4.94:1 ratio automatically |
| `epochs` | `15` | Ample for 3,940 rows |
| `normalize_data` | `true` | Harmless; data is already standardised |

> **`feature_dim = 49` is mandatory and easy to miss.** Unlike XGBoost, Linear Learner will not infer the
> feature count from the data. Get it wrong and every trial fails immediately.

### Hyperparameter ranges

| Hyperparameter | Type | Min | Max | Scaling |
|---|---|---|---|---|
| `learning_rate` | Continuous | `0.0001` | `0.1` | **Logarithmic** |
| `l1` | Continuous | `0.0` | `0.01` | Auto |
| `wd` | Continuous | `0.0` | `0.01` | Auto |
| `mini_batch_size` | Integer | `100` | `1000` | Auto |

`l1` is Lasso regularisation, `wd` is weight decay (L2/Ridge). Tuning both lets the search settle anywhere
between plain, Lasso, Ridge and Elastic Net logistic regression.

### Channels, output and resources

Identical to the XGBoost job — same `train` / `validation` channels, same `text/csv`, same output path,
same `ml.m5.xlarge`.

### Resource limits

| Field | Value |
|---|---|
| Maximum training jobs | **15** |
| Maximum parallel training jobs | **3** |

> 15 rather than 20 because Linear Learner has a much smaller search space — 4 tunable parameters against
> XGBoost's 6, and a convex objective with no tree structure to explore. Extra trials add little. Adds about
> **$0.20**, bringing the total for both jobs to roughly **$0.50**.

### What to expect

The Phase 3 local sanity check already previews the outcome:

| Model | Validation ROC AUC | Validation PR AUC |
|---|---|---|
| Logistic Regression | 0.8791 | 0.6713 |
| XGBoost | **0.9579** | **0.8691** |

**XGBoost will almost certainly win**, and by a wide margin — roughly 8 points of ROC AUC. Running the
comparison properly is still worth doing: it turns "we picked XGBoost" into "we picked XGBoost because it
beat a tuned linear baseline by 8 AUC points on held-out data," which is a much stronger claim. It also
demonstrates *why* — the gap is evidence that the churn relationships are non-linear, consistent with the
Phase 2 finding that `SatisfactionScore` behaves non-monotonically.

If the tuned Linear Learner lands near 0.88 and XGBoost near 0.96, that is the expected and correct result,
not a problem to fix.

---

## After the jobs complete

Send me, for **both** tuning jobs:

1. The best trial's **hyperparameters**
2. Its **objective value** (`validation:auc` for XGBoost, `validation:binary_f_beta` for Linear Learner)
3. The **model artifact S3 path** (on the best training job's detail page, under *Output*)

Then I'll take it into:

- **Phase 5** — score **both** models on the sealed test set using identical metrics: ROC AUC, PR AUC,
  F1, precision, recall, confusion matrices, ROC and PR curves overlaid, plus threshold tuning on the winner
- **Phase 6** — Batch Transform over `churn/batch/batch_input.csv` (846 unseen customers)
- **Phase 7** — the SageMaker Pipeline design and diagram

The test set has not been touched by anything so far — it stays sealed until Phase 5, which is what makes
its numbers trustworthy. Crucially, **both models get scored on the same 846 rows with the same code**,
which is the only way the comparison means anything.

### Summary of both jobs

| | XGBoost | Linear Learner (logistic) |
|---|---|---|
| Job name | `churn-xgb-hpo-1-areej` | `churn-linear-hpo-1` |
| Tuning objective | `validation:logloss` (**Minimize**) | `validation:binary_f_beta` (Maximize) |
| Trials | 20, 3 parallel | 15, 3 parallel |
| Imbalance handling | `scale_pos_weight = 4.943` | `positive_example_weight_mult = balanced` |
| Required extras | — | **`feature_dim = 49`** |
| Approx. cost | $0.30 | $0.20 |
