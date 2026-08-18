# End-to-End Architecture — Phases 1–6

Churn prediction workflow as implemented: local ingestion and preparation, S3 as the handoff, SageMaker for
tuning and inference, local evaluation.

```mermaid
flowchart TB

    subgraph LOCAL["LOCAL ENVIRONMENT  ·  Phases 1-3"]
        direction TB
        RAW["<b>Kaggle Dataset</b><br/>E Commerce Dataset.xlsx<br/>5,630 customers × 20 columns"]
        EDA["<b>Phase 2 · EDA & Data Quality</b><br/>merged duplicate category labels<br/>33% of rows carry nulls<br/>churn rate 16.84% → 4.94:1 imbalance"]
        PREP["<b>Phase 3 · Preprocessing</b><br/>median impute + 7 missingness flags<br/>one-hot encode · StandardScaler<br/>+7 engineered features<br/><i>fitted on TRAIN only</i>"]
        SPLIT["<b>Stratified Split 70/15/15</b><br/>20 columns → <b>49 features</b>"]
        RAW --> EDA --> PREP --> SPLIT
    end

    subgraph S3["AMAZON S3  ·  week-6-customerchurn-areej"]
        direction TB
        TR["<b>train.csv</b><br/>3,940 rows"]
        VA["<b>validation.csv</b><br/>844 rows"]
        TE["<b>batch_input.csv</b><br/>846 rows · sealed until Phase 5"]
    end

    SPLIT --> TR
    SPLIT --> VA
    SPLIT --> TE

    subgraph SM["AMAZON SAGEMAKER  ·  Phase 4 — Hyperparameter Tuning"]
        direction TB
        HPO1["<b>XGBoost HPO</b><br/>Bayesian · 20 trials<br/>objective: validation:logloss<br/>scale_pos_weight = 4.943"]
        HPO2["<b>Linear Learner HPO</b><br/>Bayesian · 15 trials<br/>objective: validation:binary_f_beta<br/>loss = logistic"]
        M1["<b>Best XGBoost</b><br/>logloss 0.129"]
        M2["<b>Best Logistic</b><br/>F1 0.638"]
        HPO1 --> M1
        HPO2 --> M2
    end

    TR --> HPO1
    VA --> HPO1
    TR --> HPO2
    VA --> HPO2

    subgraph BATCH["SAGEMAKER BATCH TRANSFORM  ·  Phase 6"]
        direction TB
        BT1["Score 846 unseen customers"]
        BT2["Score 846 unseen customers"]
    end

    M1 --> BT1
    M2 --> BT2
    TE --> BT1
    TE --> BT2

    subgraph EVAL["EVALUATION  ·  Phase 5"]
        direction TB
        CMP["<b>Head-to-head comparison</b><br/>identical metrics, identical code<br/>ROC AUC · PR AUC · F1 · confusion matrix"]
        THR["<b>Threshold tuning</b><br/>0.50 → <b>0.30</b><br/>churners missed 10 → 3"]
        WIN["<b>WINNER — XGBoost</b><br/>ROC AUC 0.9934 · PR AUC 0.9777<br/>133 of 143 churners caught"]
        CMP --> THR --> WIN
    end

    BT1 --> CMP
    BT2 --> CMP

    WIN --> OUT["<b>Churn probability per customer</b><br/>ranked retention list → CRM"]

    classDef localCls  fill:#E8F0FE,stroke:#4C72B0,stroke-width:1.5px,color:#12233F
    classDef s3Cls     fill:#FFF1E3,stroke:#DD8452,stroke-width:1.5px,color:#4A2A10
    classDef smCls     fill:#E9F6EC,stroke:#55A868,stroke-width:1.5px,color:#14361F
    classDef evalCls   fill:#F2ECFB,stroke:#8172B3,stroke-width:1.5px,color:#2C2145
    classDef winCls    fill:#C44E52,stroke:#7E2F32,stroke-width:2px,color:#FFFFFF
    classDef outCls    fill:#2F3A46,stroke:#151C24,stroke-width:2px,color:#FFFFFF

    class RAW,EDA,PREP,SPLIT localCls
    class TR,VA,TE s3Cls
    class HPO1,HPO2,M1,M2,BT1,BT2 smCls
    class CMP,THR evalCls
    class WIN winCls
    class OUT outCls
```

## Reading the diagram

**Left-to-right by environment.** Blue is local, orange is S3, green is SageMaker, purple is evaluation.
S3 is the only boundary crossing — nothing moves between local and AWS except through it.

**The two parallel model tracks** are the comparison. Both read the *same* train and validation channels and
both score the *same* 846 test rows, which is what makes the head-to-head fair despite the two algorithms
being tuned on different objectives (XGBoost has no AUC available; Linear Learner has no logloss).

**The sealed path.** `batch_input.csv` is drawn entering only at Batch Transform, never at tuning. Nothing
fitted — no imputation median, no scaler statistic, no hyperparameter — ever saw those 846 rows. That is what
makes the final metrics trustworthy.

**The last two nodes are where the model becomes a decision.** A probability alone is not an action; the 0.30
threshold converts it into a ranked retention list, and that threshold came from a cost analysis rather than
the 0.5 default.
