"""Central configuration for the E-Commerce churn project.

Keeps paths, column groupings and data-quality constants in one place so the
EDA notebook (Phase 2) and the preprocessing pipeline (Phase 3) agree on the
schema instead of each re-deriving it.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_XLSX = PROJECT_ROOT / "E Commerce Dataset.xlsx"
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"

RAW_CSV = DATA_RAW / "ecommerce_churn_raw.csv"
INTERIM_CSV = DATA_INTERIM / "ecommerce_churn_canonicalized.csv"

SHEET_DATA = "E Comm"
SHEET_DICT = "Data Dict"

for _d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, ARTIFACTS, REPORTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------
IDENTIFIER = "CustomerID"
TARGET = "Churn"

# Free-form categoricals -> one-hot in Phase 3
CATEGORICAL = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]

# Already 0/1
BINARY = ["Complain"]

# Integer-coded with a meaningful order -> keep as-is, no one-hot needed
ORDINAL = ["SatisfactionScore", "CityTier"]

# Continuous / count features
NUMERIC = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

# Everything usable as a model input (identifier deliberately excluded)
FEATURES = CATEGORICAL + BINARY + ORDINAL + NUMERIC

# --------------------------------------------------------------------------
# Data-quality constants (discovered during the Phase 2 audit)
# --------------------------------------------------------------------------

# Same real-world category encoded under two different labels. Left unmerged
# this inflates the one-hot matrix and splits signal across duplicate columns.
CATEGORY_CANONICAL_MAP = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}

# Columns carrying NaNs in the source file (~4.5-5.5% each)
COLS_WITH_NULLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

# WarehouseToHome jumps 36 -> 126 with nothing in between. Suspicious, but 126 km
# is physically possible, so per the agreed rule (remove only values that cannot be
# real) these rows are KEPT. Retained purely for reporting in the EDA notebook.
WAREHOUSE_DISTANCE_MAX_PLAUSIBLE = 50

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Phase 3: split and feature-engineering settings
# --------------------------------------------------------------------------
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Columns dropped from the feature matrix (approved: CustomerID only).
DROP_COLUMNS = [IDENTIFIER]

# Engineered feature names, in build order.
ENGINEERED_NUMERIC = [
    "CashbackPerOrder",
    "OrdersPerTenureMonth",
    "DaysPerOrder",
    "CouponRate",
    "EngagementScore",
]
ENGINEERED_BINARY = ["IsNewCustomer"]
ENGINEERED_CATEGORICAL = ["TenureBucket"]

TENURE_BUCKET_BINS = [-0.1, 0, 3, 6, 12, 24, 1000]
TENURE_BUCKET_LABELS = ["0_new", "1-3", "4-6", "7-12", "13-24", "24plus"]

# Suffix for the missingness indicator flags.
MISSING_FLAG_SUFFIX = "_was_missing"

# Continuous columns that get StandardScaler applied.
SCALE_COLUMNS = NUMERIC + ENGINEERED_NUMERIC
