"""Phase 3 preprocessing pipeline for the E-Commerce churn dataset.

Everything that *learns* from data (imputation medians, one-hot category lists,
scaler statistics) is fitted on the training split only and then applied to
validation and test. That boundary is the whole point of this module: fitting on
the full dataset would leak information from the holdouts into training.

Step order matters and is deliberate:

    1. missingness flags   - captured BEFORE imputation, or the signal is lost
    2. median imputation   - medians learned on train
    3. derived features    - built on imputed values so no new NaNs appear
    4. one-hot encoding    - category list fixed by train
    5. standard scaling    - mean/std learned on train

Approved decisions this implements (see reports/eda_report.md):
    - median impute + keep 7 `_was_missing` indicator flags
    - drop CustomerID only
    - build all 7 engineered features
    - no outlier removal: every extreme value here is physically plausible
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config as C


class ChurnPreprocessor:
    """Leakage-safe preprocessing for the churn dataset.

    Usage:
        pre = ChurnPreprocessor()
        X_train = pre.fit_transform(train_df)
        X_val = pre.transform(val_df)
    """

    def __init__(self):
        self.medians_: dict[str, float] | None = None
        self.engineered_medians_: dict[str, float] | None = None
        self.onehot_columns_: list[str] | None = None
        self.scaler_: StandardScaler | None = None
        self.feature_names_: list[str] | None = None
        self.fitted_ = False

    # ------------------------------------------------------------------
    # Stateless steps - identical for train/val/test, no fitting involved
    # ------------------------------------------------------------------
    @staticmethod
    def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
        """Record which values were missing, before anything fills them in.

        The EDA showed missingness is predictive (customers missing
        WarehouseToHome churn at 33.5% vs 16.1%), so this has to run first.
        """
        out = df.copy()
        for col in C.COLS_WITH_NULLS:
            out[f"{col}{C.MISSING_FLAG_SUFFIX}"] = out[col].isna().astype(int)
        return out

    @staticmethod
    def engineer(df: pd.DataFrame) -> pd.DataFrame:
        """Build the 7 approved derived features.

        Runs after imputation, so OrderCount is guaranteed non-null and >= 1
        and no division produces NaN.
        """
        out = df.copy()

        # Ratio features - normalise raw totals by activity level.
        out["CashbackPerOrder"] = out.CashbackAmount / out.OrderCount
        out["DaysPerOrder"] = out.DaySinceLastOrder / out.OrderCount
        out["CouponRate"] = out.CouponUsed / out.OrderCount

        # Tenure + 1 in the denominator, never raw Tenure: 508 customers have
        # Tenure == 0 and they are the highest-churn segment in the dataset.
        # Dividing by Tenure would turn exactly that group into NaN.
        out["OrdersPerTenureMonth"] = out.OrderCount / (out.Tenure + 1)

        out["EngagementScore"] = out.HourSpendOnApp * out.NumberOfDeviceRegistered

        # Tenure == 0 is a real value (new customer), not missing data.
        out["IsNewCustomer"] = (out.Tenure == 0).astype(int)

        out["TenureBucket"] = pd.cut(
            out.Tenure,
            bins=C.TENURE_BUCKET_BINS,
            labels=C.TENURE_BUCKET_LABELS,
        ).astype(str)

        return out

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, train: pd.DataFrame) -> "ChurnPreprocessor":
        """Learn imputation medians, category lists and scaler stats from train."""
        df = train.drop(columns=C.DROP_COLUMNS + [C.TARGET], errors="ignore")

        # 1. Medians for the seven columns carrying nulls.
        self.medians_ = {c: float(df[c].median()) for c in C.COLS_WITH_NULLS}

        # 2. Apply flags + imputation, then engineer, so we can learn the
        #    remaining statistics on the same frame the transform will produce.
        work = self.add_missing_flags(df)
        work = work.fillna(self.medians_)
        work = self.engineer(work)

        # Defensive: guard against inf leaking in from any ratio feature.
        work[C.ENGINEERED_NUMERIC] = work[C.ENGINEERED_NUMERIC].replace(
            [np.inf, -np.inf], np.nan
        )
        self.engineered_medians_ = {
            c: float(work[c].median()) for c in C.ENGINEERED_NUMERIC
        }
        work = work.fillna(self.engineered_medians_)

        # 3. Fix the one-hot column set from train.
        encoded = pd.get_dummies(
            work, columns=C.CATEGORICAL + C.ENGINEERED_CATEGORICAL, dtype=int
        )
        self.onehot_columns_ = list(encoded.columns)

        # 4. Scaler on continuous columns only. Ordinals, binaries, flags and
        #    one-hot columns are left alone - scaling them adds nothing.
        self.scaler_ = StandardScaler().fit(encoded[C.SCALE_COLUMNS])

        self.feature_names_ = list(encoded.columns)
        self.fitted_ = True
        return self

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted pipeline. Never learns anything new."""
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform().")

        work = df.drop(columns=C.DROP_COLUMNS + [C.TARGET], errors="ignore")

        work = self.add_missing_flags(work)
        work = work.fillna(self.medians_)
        work = self.engineer(work)

        work[C.ENGINEERED_NUMERIC] = work[C.ENGINEERED_NUMERIC].replace(
            [np.inf, -np.inf], np.nan
        )
        work = work.fillna(self.engineered_medians_)

        encoded = pd.get_dummies(
            work, columns=C.CATEGORICAL + C.ENGINEERED_CATEGORICAL, dtype=int
        )

        # Align to the training column set: unseen levels are dropped, levels
        # absent from this split are added as zero columns.
        encoded = encoded.reindex(columns=self.feature_names_, fill_value=0)

        encoded[C.SCALE_COLUMNS] = self.scaler_.transform(encoded[C.SCALE_COLUMNS])
        return encoded

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train).transform(train)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Serialisable snapshot of everything the pipeline learned."""
        return {
            "medians": self.medians_,
            "engineered_medians": self.engineered_medians_,
            "feature_names": self.feature_names_,
            "n_features": len(self.feature_names_),
            "scaled_columns": C.SCALE_COLUMNS,
            "scaler_mean": dict(zip(C.SCALE_COLUMNS, self.scaler_.mean_.tolist())),
            "scaler_scale": dict(zip(C.SCALE_COLUMNS, self.scaler_.scale_.tolist())),
        }

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)


# ----------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------
def stratified_split(
    df: pd.DataFrame,
    train_size: float = C.TRAIN_SIZE,
    val_size: float = C.VAL_SIZE,
    random_state: int = C.RANDOM_STATE,
):
    """Split into train/validation/test, stratified on the target.

    Done in two stages: hold out (val + test) first, then halve it. Stratifying
    keeps the 16.84% churn rate stable across all three splits, without which
    the metrics would not be comparable.
    """
    holdout_size = 1.0 - train_size

    train, holdout = train_test_split(
        df,
        test_size=holdout_size,
        stratify=df[C.TARGET],
        random_state=random_state,
    )

    # Split the holdout so that val ends up at `val_size` of the original.
    val_share_of_holdout = val_size / holdout_size
    val, test = train_test_split(
        holdout,
        test_size=1.0 - val_share_of_holdout,
        stratify=holdout[C.TARGET],
        random_state=random_state,
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def to_sagemaker_csv(X: pd.DataFrame, y: pd.Series, path) -> None:
    """Write in the layout SageMaker's built-in XGBoost expects.

    Target in the first column, no header row, no index.
    """
    out = pd.concat([y.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    out.to_csv(path, index=False, header=False)
