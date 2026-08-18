# Phase 7 — MLOps Pipeline Design

## Automating the E-Commerce Churn Prediction Workflow with SageMaker Pipelines

**Assignment:** Week 6 · Task 1, step 7 — *Based on your developed model, create a detailed design (diagram
and explanation) for a SageMaker Pipeline that would automate this churn prediction workflow, from data
ingestion to model deployment/registration. Explain how data flows through it.*

---

## 1. What this replaces

Phases 2–6 were executed as a sequence of manual acts: a notebook run locally, a CSV uploaded by hand, a
tuning job configured through eleven console screens, a batch transform whose `Content type` field was left
blank and failed. It produced a good model — **test PR AUC 0.9777** — but the process is not repeatable by
anyone else, not auditable, and not runnable on a schedule.

The gap is concrete. Reproducing today's result requires a person to remember that `Split type` must be
`Line`, that `scale_pos_weight` is `4.943`, that `feature_dim` is `49`, and that the objective metric must be
`validation:logloss` rather than the `validation:auc` the console offers. None of that is written into
anything executable.

A SageMaker Pipeline turns that sequence into a **directed acyclic graph of typed steps**, versioned in
source control, with artifacts and lineage tracked automatically.

### Design objectives

| Objective | How the pipeline delivers it |
|---|---|
| **Reproducibility** | Every step is code; parameters are pipeline inputs, not console clicks |
| **Auditability** | SageMaker Lineage records which data produced which model |
| **Safety** | A model cannot reach production without clearing an automated quality gate |
| **Automation** | Scheduled retraining without human involvement |
| **Cost control** | Right-sized instances per step; Batch Transform over always-on endpoints |

---

## 2. Two pipelines, not one

The most important structural decision. Training and inference have fundamentally different cadences,
inputs, and failure modes, so they are separate pipelines:

| | Training pipeline | Inference pipeline |
|---|---|---|
| **Runs** | Monthly, or on drift alert | Nightly |
| **Input** | Full labelled history | Current unlabelled customers |
| **Output** | A registered model version | Churn scores + a retention list |
| **Duration** | ~30–40 min (HPO dominates) | ~5 min |
| **Cost per run** | ~$0.50 | ~$0.02 |
| **Failure impact** | No new model; the existing one keeps serving | No scores tonight; retry tomorrow |

Combining them would mean retraining every night — 30x the cost for no benefit, since churn patterns do not
shift daily — and would couple a routine scoring job to a fragile 20-trial tuning job.

---

## 3. Training pipeline architecture

```mermaid
flowchart TD
    RAW["S3 · raw<br/>ecommerce_churn_raw.csv"] --> VAL

    subgraph SM["SageMaker Pipeline · churn-training-pipeline"]
        VAL["1 · ProcessingStep<br/><b>DataValidation</b><br/>schema, nulls, drift vs baseline"]
        PREP["2 · ProcessingStep<br/><b>Preprocessing</b><br/>canonicalise · flags · split · fit-on-train"]
        TUNE["3 · TuningStep<br/><b>HyperparameterTuning</b><br/>XGBoost · Bayesian · 20 trials"]
        EVAL["4 · ProcessingStep<br/><b>Evaluation</b><br/>score sealed test set"]
        COND{"5 · ConditionStep<br/><b>QualityGate</b><br/>PR AUC ≥ 0.90<br/>AND recall ≥ 0.85"}
        REG["6a · ModelStep<br/><b>RegisterModel</b><br/>status: PendingManualApproval"]
        FAIL["6b · FailStep<br/><b>Halt</b><br/>SNS alert, incumbent keeps serving"]

        VAL --> PREP --> TUNE --> EVAL --> COND
        COND -->|pass| REG
        COND -->|fail| FAIL
    end

    PREP -.-> ART["S3 · artifacts<br/>preprocessor.joblib"]
    REG --> MR["Model Registry<br/>churn-prediction-models"]
    ART -.-> INF["consumed by<br/>inference pipeline"]
    MR --> INF
```

### Step 1 — DataValidation (`ProcessingStep`)

**Instance:** `ml.t3.medium` · **Runtime:** ~2 min

Runs before anything expensive, so bad data fails in two minutes rather than after a 30-minute tuning job.

Checks, all derived from the Phase 2 audit:

| Check | Expected | Action on breach |
|---|---|---|
| Row count | ≥ 5,000 | Fail |
| Column set | Exactly the 20 known columns | Fail |
| `CustomerID` uniqueness | 100% | Fail |
| Target present, binary 0/1 | Yes | Fail |
| Churn rate | 10–25% | Warn — a shift outside this band means the population changed |
| Null rate per column | ≤ 10% | Warn |
| Categorical levels | Subset of known levels | Warn — a new level means a schema change upstream |

**Output:** `validation_report.json` plus a pass/fail flag.

> **Why the churn-rate band is a warning, not a failure.** Our baseline is 16.84%. A drift to 22% could be a
> genuine business emergency worth modelling, or an upstream data bug. The pipeline should surface it loudly
> and continue, not silently refuse to train.

### Step 2 — Preprocessing (`ProcessingStep`)

**Instance:** `ml.m5.xlarge` · **Runtime:** ~3 min

Runs `src/preprocessing.py` unchanged — the same `ChurnPreprocessor` class used in Phase 3. This is the
point of having factored it into a module rather than leaving it in a notebook.

Sequence, and the order is load-bearing:

1. Canonicalise duplicate category labels (`CC` → `Credit Card`, etc.)
2. Compute 7 `_was_missing` indicator flags — **before** imputation, or the signal is destroyed
3. **Stratified 70/15/15 split** — before any fitting
4. Fit median imputer, one-hot encoder and `StandardScaler` **on train only**
5. Transform validation and test with those fitted statistics
6. Build the 7 engineered features
7. Write CSVs with target first and no header

**Outputs:** `train.csv`, `validation.csv`, `test.csv`, `batch_input.csv`, `test_labels.csv`,
`feature_names.json`, and — critically — **`preprocessor.joblib`**.

> ### The most important artifact in the entire pipeline
>
> `preprocessor.joblib` holds the fitted medians, one-hot category lists and scaler mean/std. Without it
> persisted and reused, the inference pipeline would have to re-fit those statistics on whatever data it
> happens to see tonight — producing a **different feature space** from the one the model was trained on.
>
> That is **training/serving skew**, and it is the single most common way production ML silently degrades.
> The model would not error. It would return confident, wrong answers.
>
> Phase 6 sidestepped this because `batch_input.csv` was preprocessed offline in the same run that produced
> the training data. A production pipeline has no such luxury and must pass this artifact forward explicitly.

### Step 3 — HyperparameterTuning (`TuningStep`)

**Instance:** `ml.m5.xlarge` × 1 per trial · **Runtime:** ~25 min · **Cost:** ~$0.30

| Setting | Value | Source |
|---|---|---|
| Algorithm | Built-in XGBoost | — |
| Strategy | Bayesian | Learns from prior trials; 20 is too few for random search |
| Objective | `validation:logloss` (**Minimize**) | AUC is unavailable on this algorithm |
| Max jobs / parallel | 20 / 3 | Parallelism above 3 degrades Bayesian search into random search |
| `scale_pos_weight` | **4.943** | Computed from the training split, not hardcoded |
| Early stopping | `Auto` + `early_stopping_rounds = 20` | Two independent mechanisms |

Tunable ranges as validated in Phase 4: `max_depth` 3–10 (Integer), `eta` 0.01–0.3 (log), `subsample`
0.5–1.0, `colsample_bytree` 0.5–1.0, `min_child_weight` 1–10 (**Continuous**), `gamma` 0–5.

> **`scale_pos_weight` must be computed, never hardcoded.** It is a property of the incoming data. If churn
> drifts from 16.84% to 22%, the correct weight changes from 4.943 to ~3.5. A hardcoded constant would
> quietly mis-weight every future model. The preprocessing step emits it as a pipeline property.

**Cheaper variant:** for routine monthly retraining where the data has not shifted much, swap `TuningStep`
for a plain `TrainingStep` using the last known-good hyperparameters — ~$0.02 instead of ~$0.30. Reserve
full HPO for quarterly runs or drift-triggered retraining.

### Step 4 — Evaluation (`ProcessingStep`)

**Instance:** `ml.m5.large` · **Runtime:** ~3 min

Loads the best model artifact, scores the **sealed test set**, and emits a `PropertyFile` the condition step
can read.

Metrics computed: ROC AUC, PR AUC, F1, precision, recall, accuracy, log loss, Brier score, confusion matrix,
and the cost-optimal threshold.

> **The gate reads the test set, not validation.** Validation was consumed by HPO — 20 trials were ranked
> against it, so the winner is optimistically biased on that data by construction. Gating on it would be
> grading the exam with the answer key. The test set is the only genuinely held-out estimate.

### Step 5 — QualityGate (`ConditionStep`)

Two conditions, both required:

```python
ConditionGreaterThanOrEqualTo(left=test_pr_auc, right=0.90)
ConditionGreaterThanOrEqualTo(left=test_recall, right=0.85)
```

| Gate | Threshold | Rationale |
|---|---|---|
| PR AUC | ≥ 0.90 | Current model achieves **0.9777**. The gate sits well below that but far above the 0.169 random baseline — it catches breakage, not normal variation |
| Recall | ≥ 0.85 | A missed churner is the expensive error. Current model: **0.9301** |

**Why two gates.** PR AUC alone is threshold-independent and could stay high while the model becomes useless
at any usable operating point. Recall alone could be gamed by flagging everyone. Together they constrain both
ranking quality and practical utility.

**A stronger production variant:** gate against the **incumbent** rather than a fixed number —
`new_pr_auc >= champion_pr_auc - 0.01`. This prevents slow degradation across many retrains, each
individually clearing an absolute bar while trending downward.

### Step 6a — RegisterModel (`ModelStep`)

Registers into the `churn-prediction-models` package group with **`ApprovalStatus = PendingManualApproval`**.

Recorded alongside the artifact:

- Full metric set from Step 4
- Winning hyperparameters
- S3 URIs of the exact train/validation/test data used
- The `preprocessor.joblib` URI — **bundled with the model, never versioned separately**
- Container image URI and pipeline execution ARN

> **Why manual approval rather than auto-deploy.** The quality gate catches statistical failure. It cannot
> catch a model that is statistically excellent and commercially wrong — for example one that achieves high
> recall by flagging every high-value customer, generating a retention spend nobody budgeted. A human
> reviewing the metrics card takes thirty seconds and is the cheapest insurance in the system.
>
> Auto-approval is defensible once the gate has proven itself over many cycles. It is not where to start.

### Step 6b — Halt (`FailStep`)

On gate failure: publish to SNS with the metrics that failed, and stop. **The incumbent model keeps
serving** — a failed retrain is a non-event for production, which is exactly the desired property.

---

## 4. Inference pipeline

```mermaid
flowchart LR
    NEW["S3 · incoming<br/>tonight's customers<br/>(raw, unlabelled)"] --> PRE

    subgraph INF["SageMaker Pipeline · churn-inference-pipeline"]
        PRE["1 · ProcessingStep<br/><b>ApplyPreprocessor</b><br/>transform() only, never fit()"]
        TRANS["2 · TransformStep<br/><b>BatchTransform</b><br/>ml.m5.large"]
        POST["3 · ProcessingStep<br/><b>Postprocess</b><br/>threshold 0.30 · rank · join IDs"]
        PRE --> TRANS --> POST
    end

    ART["S3 · preprocessor.joblib<br/>(from training run)"] -.-> PRE
    MR["Model Registry<br/>latest <b>Approved</b>"] -.-> TRANS
    POST --> OUT["S3 · predictions"]
    OUT --> CRM["Retention campaign<br/>CRM / marketing"]
    OUT --> MON["Model Monitor<br/>drift baseline"]
```

**Step 1 — ApplyPreprocessor.** Loads `preprocessor.joblib` and calls **`transform()` only**. Never `fit()`.
This is the guard against training/serving skew described above.

**Step 2 — BatchTransform.** Resolves the latest `Approved` model package from the registry — it does not
hardcode a model ARN, so approving a new version in the registry is what promotes it to production.

Settings that Phase 6 proved matter:

| Setting | Value | Consequence if wrong |
|---|---|---|
| `SplitType` | **`Line`** | Left as `None`, one prediction returns for the entire file instead of one per customer — and the job still succeeds |
| `ContentType` | **`text/csv`** | Left blank, the job fails with the misleading `unable to evaluate payload provided` |
| `AssembleWith` | `Line` | Output becomes an unparseable blob |

**Step 3 — Postprocess.** Applies the **0.30 threshold** from the Phase 5 cost analysis rather than the 0.5
default, joins predictions back to `CustomerID`, ranks by churn probability, and writes the retention list.

> The threshold is a **pipeline parameter, not a constant**. It encodes a business cost ratio (a lost
> customer ≈ 5 retention offers) which marketing may revise. Phase 5's sensitivity analysis showed the
> optimum plateaus at 0.30 for every ratio at or above 5:1, so it is robust — but it belongs in
> configuration, not in code.

---

## 5. How data flows

```mermaid
flowchart TD
    subgraph S3["S3 · week-6-customerchurn-areej"]
        R["/churn/raw/"]
        P["/churn/processed/RUN_ID/"]
        A["/churn/artifacts/RUN_ID/"]
        M["/churn/models/RUN_ID/"]
        E["/churn/evaluation/RUN_ID/"]
        PR["/churn/predictions/DATE/"]
    end

    R -->|read| S1["DataValidation"]
    S1 -->|write| P
    P -->|train + validation| S3T["Tuning"]
    S1 -->|write preprocessor| A
    S3T -->|model.tar.gz| M
    M --> S4["Evaluation"]
    P -->|test| S4
    S4 -->|metrics.json| E
    E --> GATE{"Gate"}
    GATE -->|pass| REG["Model Registry"]
    REG -.->|approved| BT["Batch Transform"]
    A -.->|preprocessor| BT
    BT --> PR
```

**S3 is the only medium of exchange between steps.** SageMaker Pipelines pass *references* — S3 URIs — not
data. Step *n* writes to S3 and exposes the URI as a property; step *n+1* declares that property as an input,
and SageMaker infers the dependency edge from it. Nothing is held in memory across steps.

Two consequences worth stating:

1. **Every intermediate artifact is partitioned by run ID**, so a run from three months ago can be
   reconstructed exactly — which data, which preprocessor, which model, which metrics.
2. **The dependency graph is inferred, not declared.** Because Step 4 consumes Step 3's model URI, SageMaker
   knows Evaluation must follow Tuning. There is no manual ordering to get wrong.

### Lineage

SageMaker ML Lineage Tracking records the graph automatically. For any registered model version it answers:
which raw dataset, which preprocessing code version, which hyperparameters, which metrics, which pipeline
execution, approved by whom. That is the audit trail a regulator or a post-incident review asks for, and it
is free — a property of using the pipeline rather than something to build.

---

## 6. Triggering and scheduling

```mermaid
flowchart LR
    SCHED["EventBridge<br/>monthly cron"] --> TP["Training pipeline"]
    DRIFT["Model Monitor<br/>drift alarm"] --> TP
    CODE["CodePipeline<br/>on git push to main"] --> TP
    MANUAL["Manual<br/>console / SDK"] --> TP

    NIGHTLY["EventBridge<br/>nightly 02:00"] --> IP["Inference pipeline"]
    ARRIVE["S3 event<br/>new data lands"] --> IP
```

| Trigger | Target | Cadence | Rationale |
|---|---|---|---|
| EventBridge cron | Training | Monthly | Churn behaviour shifts over quarters, not days |
| Model Monitor drift alarm | Training | Event-driven | Retrain when the data actually changes, not on a calendar |
| CodePipeline on merge | Training | Per change | Preprocessing or feature changes must be revalidated end to end |
| EventBridge cron | Inference | Nightly 02:00 | Fresh scores each morning for the retention team |
| S3 event notification | Inference | On arrival | For irregular upstream delivery |

---

## 7. Monitoring and the retraining loop

```mermaid
flowchart LR
    A["Production<br/>batch inference"] --> B["Model Monitor<br/>data quality + drift"]
    B --> C{"Drift or<br/>degradation?"}
    C -->|no| A
    C -->|yes| D["Trigger training<br/>pipeline"]
    D --> E{"Quality gate"}
    E -->|pass| F["Register ·<br/>pending approval"]
    E -->|fail| G["Alert ·<br/>incumbent keeps serving"]
    F --> H["Human review"]
    H -->|approve| A
```

**Baseline** is captured from the training data during the preprocessing step — the same feature statistics
computed in Phase 2 (medians, distributions, category frequencies).

What to watch:

| Signal | Detects | Response |
|---|---|---|
| **Feature drift** | Input distributions moving from baseline | Investigate; retrain if sustained |
| **Prediction drift** | Predicted churn rate leaving 10–25% | Investigate immediately — often an upstream data bug, not real behaviour change |
| **Data quality** | Nulls, new categorical levels, schema changes | Alert; the validation step will fail the next run anyway |
| **Ground-truth performance** | Actual PR AUC once churn outcomes are known | The real signal — everything above is a proxy for it |

> ### The label-lag problem
>
> True performance cannot be measured until customers have had time to actually churn. If churn is defined
> over a 30-day window, tonight's predictions cannot be scored for a month.
>
> This is why drift monitoring matters: it is the only *leading* indicator available. Everything else is
> retrospective. The practical arrangement is to monitor drift daily as an early warning, and reconcile
> against ground truth monthly as the authoritative measure.

---

## 8. Security and cost

### Security

| Control | Implementation | Status |
|---|---|---|
| Encryption at rest | SSE-S3 (AES256) with bucket keys | **Already applied** |
| Public access | All four Block Public Access flags | **Already applied** |
| Encryption in transit | TLS on all SageMaker/S3 traffic | Default |
| Least privilege | Per-step execution roles scoped to specific prefixes | **Gap** — the current role grants `s3:*` on `arn:aws:s3:::*` |
| Network isolation | Run jobs in a VPC with S3 VPC endpoints | Recommended for customer PII |
| Secrets | No credentials in code; roles only | Satisfied |

> **The one real security finding.** The execution role's custom policy grants S3 actions on
> `arn:aws:s3:::*` — every bucket in the account. It worked conveniently for this assignment, but production
> should scope each step's role to the specific prefixes it needs. The preprocessing step has no business
> reading the model registry bucket.

### Cost

| Component | Instance | Runtime | Per run |
|---|---|---|---|
| DataValidation | `ml.t3.medium` | 2 min | ~$0.002 |
| Preprocessing | `ml.m5.xlarge` | 3 min | ~$0.012 |
| HPO (20 trials) | `ml.m5.xlarge` | 25 min | ~$0.30 |
| Evaluation | `ml.m5.large` | 3 min | ~$0.006 |
| **Training pipeline total** | | ~35 min | **~$0.32** |
| **Inference pipeline** | `ml.m5.large` | 5 min | **~$0.02** |

**Monthly:** one training run (~$0.32) + 30 inference runs (~$0.60) ≈ **$0.92**, plus negligible S3.

Levers already taken or available:

- **Batch Transform instead of a real-time endpoint** — the single biggest saving. An always-on
  `ml.m5.large` endpoint costs ~$83/month whether or not anyone calls it, against ~$0.60/month for nightly
  batch. Churn scoring is inherently periodic; there is no latency requirement to justify an endpoint.
- **`TrainingStep` instead of `TuningStep`** for routine retrains — ~$0.02 rather than ~$0.30.
- **Managed spot training** — up to 70% off. Evaluated and **declined**: our trials run 37 seconds, so the
  saving is fractions of a cent against real interruption risk. Worth revisiting only if the dataset grows
  by orders of magnitude.
- **Right-sized instances per step** — validation needs no more than `ml.t3.medium`.

---

## 9. Honest gap analysis

What the current implementation does versus what this design requires:

| Capability | Phases 2–6 | Pipeline design | Gap |
|---|---|---|---|
| Preprocessing logic | `src/preprocessing.py` | Same module, in a ProcessingStep | **None** — reusable as written |
| Split + leakage safety | Implemented and verified | Same | **None** |
| Fitted preprocessor persisted | `artifacts/preprocessor.json` (stats only) | `preprocessor.joblib`, bundled with the model | **Real gap** — must serialise the fitted object, not just its statistics |
| Raw → features at inference | Done offline in the same run | ProcessingStep applying `transform()` | **Real gap** — the current `batch_input.csv` was pre-transformed |
| `scale_pos_weight` | Hardcoded `4.943` in the console | Computed and passed as a step property | **Real gap** |
| Quality gate | Human reading a notebook | `ConditionStep`, automated | **Real gap** |
| Model registry | None — models created ad hoc | Versioned with metrics and approval | **Real gap** |
| Monitoring | None | Model Monitor + drift alarms | **Real gap** |
| Orchestration | Eleven console screens | DAG in source control | **Real gap** |

**The two that would bite first in production** are the preprocessor persistence and the raw-to-features
path at inference. Everything Phase 6 scored had already been transformed by the same process that built the
training data. Real incoming customer records arrive raw, and the *only* correct way to featurise them is
with the exact fitted objects from the training run. Getting this wrong produces no error — just steadily
wrong predictions.

---

## 10. Implementation sketch

Structure only, to show how the pieces connect:

```python
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import ParameterString, ParameterFloat
from sagemaker.workflow.steps import ProcessingStep, TuningStep
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet

# ---- Parameters: everything configurable, nothing hardcoded ----------------
input_data    = ParameterString("InputData",  default_value="s3://.../churn/raw/")
pr_auc_gate   = ParameterFloat("MinPrAuc",    default_value=0.90)
recall_gate   = ParameterFloat("MinRecall",   default_value=0.85)
threshold     = ParameterFloat("DecisionThreshold", default_value=0.30)

# ---- 1-2. Validate, then preprocess --------------------------------------
step_validate  = ProcessingStep(name="DataValidation",  ...)
step_preprocess = ProcessingStep(name="Preprocessing",  ...)   # runs src/preprocessing.py

# ---- 3. HPO, reading scale_pos_weight from the preprocessing step ---------
step_tune = TuningStep(name="HyperparameterTuning", tuner=tuner, inputs={
    "train":      TrainingInput(step_preprocess.properties...["train"].S3Output.S3Uri),
    "validation": TrainingInput(step_preprocess.properties...["validation"].S3Output.S3Uri),
})

# ---- 4. Evaluate on the SEALED test set ----------------------------------
step_eval = ProcessingStep(name="Evaluation", property_files=[evaluation_report], ...)

# ---- 5. Gate: both conditions must hold ----------------------------------
step_gate = ConditionStep(
    name="QualityGate",
    conditions=[
        ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name=step_eval.name, property_file=evaluation_report,
                         json_path="metrics.pr_auc"), right=pr_auc_gate),
        ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name=step_eval.name, property_file=evaluation_report,
                         json_path="metrics.recall"), right=recall_gate),
    ],
    if_steps=[step_register],
    else_steps=[FailStep(name="Halt", error_message="Model below quality gate")],
)

Pipeline(
    name="churn-training-pipeline",
    parameters=[input_data, pr_auc_gate, recall_gate, threshold],
    steps=[step_validate, step_preprocess, step_tune, step_eval, step_gate],
).upsert(role_arn=ROLE)
```

> **Note on SDK version.** This uses the SageMaker Python SDK v2 API. The environment used for Phases 2–6
> has v3.20.0 installed, which restructured these modules — `sagemaker.workflow` now lives under
> `sagemaker.mlops.workflow`, and the `Estimator` class was removed entirely. Implementing this pipeline
> would require either pinning `sagemaker>=2,<3` or porting to the v3 `ModelTrainer` API.

---

## 11. Summary

The workflow built by hand across Phases 2–6 maps onto **six pipeline steps** plus a separate three-step
inference pipeline. The design adds four things the manual process fundamentally cannot provide:

1. **An automated quality gate** — no model reaches production without clearing PR AUC ≥ 0.90 and
   recall ≥ 0.85 on a genuinely held-out test set
2. **A versioned model registry** with metrics, lineage and human approval
3. **Persisted preprocessing artifacts**, closing the training/serving skew hole that the current
   implementation only avoids by accident of running everything in one pass
4. **Drift-triggered retraining**, so the model responds to the data changing rather than to a calendar

Running cost is approximately **$0.92/month** — dominated by choosing Batch Transform over an always-on
endpoint, which alone is the difference between roughly $1 and roughly $84 per month.
