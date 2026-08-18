# Phases 1–6 — As-Built Architecture

The workflow **as actually executed**: local EDA and preprocessing, S3 as the data backbone, SageMaker for
tuning and batch inference, local evaluation.

This is distinct from `phase7_mlops_pipeline.md`, which designs the *automated* pipeline that would replace
these manual steps.

---

## Diagram 1 — Full architecture

```mermaid
flowchart TD

%% ============ LOCAL: PHASES 1-3 ============
subgraph LOCAL["LOCAL ENVIRONMENT — Phases 1 to 3"]
  direction TB
  SRC["<b>Phase 1 · Dataset Selection</b><br/>Kaggle E-Commerce Churn<br/>E Commerce Dataset.xlsx<br/>5,630 rows x 20 columns"]
  EDA["<b>Phase 2 · Ingestion and EDA</b><br/>notebooks/01_eda.ipynb<br/>src/data_loader.py"]
  EDAOUT["Canonicalised dataset<br/>4 duplicate category labels merged<br/>eda_report.md · 10 figures"]
  FE["<b>Phase 3 · Feature Engineering</b><br/>notebooks/02_feature_engineering.ipynb<br/>src/preprocessing.py"]
  FEOUT["19 columns to 49 features<br/>median impute plus 7 missing flags<br/>one-hot · StandardScaler<br/>stratified 70/15/15"]
  SRC --> EDA --> EDAOUT --> FE --> FEOUT
end

%% ============ S3 ============
subgraph S3["AMAZON S3 — week-6-customerchurn-areej · us-east-1 · SSE-S3 · public access blocked"]
  direction TB
  TRAIN["churn/train/train.csv<br/>3,940 rows"]
  VALID["churn/validation/validation.csv<br/>844 rows"]
  BATCH["churn/batch/batch_input.csv<br/>846 rows · features only"]
  LABELS["churn/batch/test_labels.csv<br/>ground truth"]
  MODELS["churn/output/<br/>model.tar.gz"]
  PREDS["churn/predictions/<br/>xgboost/ and linear/"]
end

%% ============ SAGEMAKER: PHASES 4 AND 6 ============
subgraph SM["AMAZON SAGEMAKER"]
  direction TB
  subgraph HPO["Phase 4 · Hyperparameter Tuning · Bayesian"]
    direction TB
    XGBHPO["churn-xgb-hpo-1-areej<br/>XGBoost · 20 trials · 3 parallel<br/>objective validation:logloss<br/>scale_pos_weight 4.943"]
    LINHPO["churn-linear-hpo-1-areej<br/>Linear Learner · 15 trials<br/>objective validation:binary_f_beta<br/>loss logistic · feature_dim 49"]
  end
  subgraph BT["Phase 6 · Batch Transform · ml.m5.large"]
    direction TB
    XGBBT["churn-xgb-batch-1-areej<br/>SplitType Line · text/csv"]
    LINBT["churn-linear-batch-2-areej<br/>Accept application/jsonlines"]
  end
end

%% ============ LOCAL: PHASE 5 ============
subgraph EVAL["LOCAL — Phase 5 Evaluation"]
  direction TB
  NB["notebooks/03_evaluation.ipynb"]
  RES["<b>XGBoost</b> ROC AUC 0.9934 · PR AUC 0.9777 · F1 0.9301<br/><b>Linear</b> ROC AUC 0.9367 · PR AUC 0.8093 · F1 0.6667<br/>confusion matrices · cost threshold 0.30"]
  NB --> RES
end

%% ============ FLOWS ============
FEOUT -->|"python -m src.upload_to_s3"| TRAIN
FEOUT --> VALID
FEOUT --> BATCH
FEOUT --> LABELS

TRAIN --> XGBHPO
VALID --> XGBHPO
TRAIN --> LINHPO
VALID --> LINHPO

XGBHPO -->|"best trial 016"| MODELS
LINHPO -->|"best trial 014"| MODELS

MODELS --> XGBBT
MODELS --> LINBT
BATCH --> XGBBT
BATCH --> LINBT

XGBBT --> PREDS
LINBT --> PREDS

PREDS -->|"aws s3 cp"| NB
LABELS --> NB

IAM["IAM Execution Role<br/>AmazonSageMaker-ExecutionRole-20260817T050781"] -.->|assumed by| SM

%% ============ STYLING ============
classDef localBox fill:#E8F0FE,stroke:#4C72B0,stroke-width:2px,color:#1a1a1a
classDef s3Box fill:#FFF4E6,stroke:#DD8452,stroke-width:2px,color:#1a1a1a
classDef smBox fill:#E8F5E9,stroke:#55A868,stroke-width:2px,color:#1a1a1a
classDef resultBox fill:#FCE8E8,stroke:#C44E52,stroke-width:2px,color:#1a1a1a
classDef iamBox fill:#F0E8F5,stroke:#8172B3,stroke-width:2px,color:#1a1a1a

class SRC,EDA,EDAOUT,FE,FEOUT localBox
class TRAIN,VALID,BATCH,LABELS,MODELS,PREDS s3Box
class XGBHPO,LINHPO,XGBBT,LINBT smBox
class NB,RES resultBox
class IAM iamBox
```

---

## Diagram 2 — Simplified, phase-oriented

For slides where the full version is too dense.

```mermaid
flowchart LR
    P1["<b>Phase 1</b><br/>Dataset<br/>Selection"]
    P2["<b>Phase 2</b><br/>Ingestion<br/>and EDA"]
    P3["<b>Phase 3</b><br/>Feature Eng.<br/>and Split"]
    P4["<b>Phase 4</b><br/>Training<br/>and HPO"]
    P5["<b>Phase 5</b><br/>Evaluation"]
    P6["<b>Phase 6</b><br/>Batch<br/>Inference"]

    P1 --> P2 --> P3 --> P4 --> P6 --> P5

    P1 -.- L1["Kaggle xlsx<br/>5,630 x 20"]
    P2 -.- L2["Local notebook<br/>16.84% churn found"]
    P3 -.- L3["49 features<br/>70/15/15 to S3"]
    P4 -.- L4["SageMaker HPO<br/>XGBoost vs Linear"]
    P6 -.- L6["Batch Transform<br/>846 unseen rows"]
    P5 -.- L5["ROC AUC 0.9934<br/>threshold 0.30"]

    classDef phase fill:#4C72B0,stroke:#2a4a7a,stroke-width:2px,color:#ffffff
    classDef note fill:#F5F5F5,stroke:#BBBBBB,stroke-width:1px,color:#333333
    class P1,P2,P3,P4,P5,P6 phase
    class L1,L2,L3,L4,L5,L6 note
```

> **Note the execution order.** Phase 6 (Batch Transform) runs *before* Phase 5 (Evaluation), because the
> transform job is what produces the predictions the evaluation scores. The assignment numbers them the
> other way round, which is worth a footnote on the slide.

---

## Diagram 3 — Data lineage

Every dataset from raw file to final metrics, and what transformed it.

```mermaid
flowchart TD
    A["E Commerce Dataset.xlsx<br/>sheet: E Comm<br/>5,630 x 20"]
    B["ecommerce_churn_raw.csv<br/>flat snapshot"]
    C["ecommerce_churn_canonicalized.csv<br/>duplicate labels merged"]
    D["train.csv · 3,940<br/>663 churners"]
    E["validation.csv · 844<br/>142 churners"]
    F["test.csv · 846<br/>143 churners"]
    G["batch_input.csv<br/>846 x 49 · no target"]
    H["test_labels.csv<br/>846 labels"]
    I["preprocessor.json<br/>medians · scaler stats"]
    J["xgboost predictions<br/>846 probabilities"]
    K["linear predictions<br/>846 jsonlines"]
    L["phase5_evaluation.json<br/>final metrics"]

    A -->|"data_loader.load_raw"| B
    B -->|"canonicalize_categories"| C
    C -->|"stratified_split"| D
    C -->|"stratified_split"| E
    C -->|"stratified_split"| F
    D -->|"fit imputer, encoder, scaler"| I
    I -.->|"transform only"| E
    I -.->|"transform only"| F
    F -->|"drop target"| G
    F -->|"target only"| H
    G -->|"Batch Transform"| J
    G -->|"Batch Transform"| K
    J --> L
    K --> L
    H --> L

    classDef raw fill:#FFF4E6,stroke:#DD8452,color:#1a1a1a
    classDef split fill:#E8F0FE,stroke:#4C72B0,color:#1a1a1a
    classDef pred fill:#E8F5E9,stroke:#55A868,color:#1a1a1a
    classDef final fill:#FCE8E8,stroke:#C44E52,stroke-width:2px,color:#1a1a1a
    class A,B,C raw
    class D,E,F,G,H,I split
    class J,K pred
    class L final
```

> The dotted arrows from `preprocessor.json` carry the leakage-safety rule: imputation medians, one-hot
> categories and scaler statistics are **fitted on `train.csv` only**, then applied unchanged to validation
> and test. Solid arrows create data; dotted arrows apply learned statistics.
