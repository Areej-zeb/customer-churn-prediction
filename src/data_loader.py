"""Ingestion and canonicalisation helpers for the E-Commerce churn dataset.

Phase 2 uses these to load and audit the raw file; Phase 3 reuses the exact
same functions so the preprocessing pipeline starts from an identical frame.
"""

from __future__ import annotations

import pandas as pd

from . import config as C


def load_raw(from_csv: bool = False) -> pd.DataFrame:
    """Load the customer table.

    Reads the Excel source by default. Pass ``from_csv=True`` to read the
    flattened CSV snapshot instead (faster, and the format SageMaker wants).
    """
    if from_csv and C.RAW_CSV.exists():
        return pd.read_csv(C.RAW_CSV)
    return pd.read_excel(C.RAW_XLSX, sheet_name=C.SHEET_DATA)


def load_data_dictionary() -> pd.DataFrame:
    """Return the 'Data Dict' sheet as a tidy Variable/Description frame."""
    raw = pd.read_excel(C.RAW_XLSX, sheet_name=C.SHEET_DICT)
    # The sheet has two leading blank columns and uses row 0 as its header.
    tidy = raw.iloc[1:, 2:4].dropna(how="all").copy()
    tidy.columns = ["Variable", "Description"]
    return tidy.reset_index(drop=True)


def canonicalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate labels that denote the same category.

    e.g. PreferredPaymentMode carries both 'CC' and 'Credit Card'. Returns a
    copy; the input frame is left untouched.
    """
    out = df.copy()
    for column, mapping in C.CATEGORY_CANONICAL_MAP.items():
        if column in out.columns:
            out[column] = out[column].replace(mapping)
    return out


def schema_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: role, dtype, null count/%, and cardinality."""

    def role_of(col: str) -> str:
        if col == C.IDENTIFIER:
            return "identifier"
        if col == C.TARGET:
            return "target"
        if col in C.CATEGORICAL:
            return "categorical"
        if col in C.BINARY:
            return "binary"
        if col in C.ORDINAL:
            return "ordinal"
        if col in C.NUMERIC:
            return "numeric"
        return "unclassified"

    return pd.DataFrame(
        {
            "role": [role_of(c) for c in df.columns],
            "dtype": df.dtypes.astype(str),
            "nulls": df.isna().sum(),
            "null_pct": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(),
        }
    )


def category_collisions() -> pd.DataFrame:
    """Tabulate the duplicate-label problems found during the Phase 2 audit."""
    rows = [
        {"column": col, "raw_label": raw, "canonical_label": canon}
        for col, mapping in C.CATEGORY_CANONICAL_MAP.items()
        for raw, canon in mapping.items()
    ]
    return pd.DataFrame(rows)
