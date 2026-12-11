"""Safe dataset ingestion, schema validation, deduplication, and leakage removal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CSV_SEPARATOR,
    EXPECTED_RAW_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_RAW_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    VALID_CATEGORIES,
)


@dataclass(frozen=True)
class DataLoadAudit:
    """Audit trail emitted whenever the raw dataset is loaded and cleaned."""

    raw_rows: int
    raw_cols: int
    exact_duplicates_removed: int
    clean_rows: int
    dropped_leakage_columns: list[str]
    positive_count: int
    negative_count: int
    positive_rate: float
    post_leakage_feature_collisions: int


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load bank-additional-full.csv with strict semicolon delimiter and schema verification."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path, sep=CSV_SEPARATOR)

    actual_cols = set(df.columns)
    missing_cols = EXPECTED_RAW_COLUMNS - actual_cols
    unexpected_cols = actual_cols - EXPECTED_RAW_COLUMNS
    if missing_cols or unexpected_cols:
        raise ValueError(
            f"Schema mismatch in {path.name}. Missing: {sorted(missing_cols)}, "
            f"Unexpected: {sorted(unexpected_cols)}"
        )

    if df.isna().any().any():
        na_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Unexpected missing values detected in columns: {na_cols}")

    target_values = set(df[TARGET_COLUMN].unique())
    if not target_values.issubset({"yes", "no"}):
        raise ValueError(f"Unexpected target values in '{TARGET_COLUMN}': {sorted(target_values)}")

    for col, allowed in VALID_CATEGORIES.items():
        observed = set(df[col].unique())
        invalid = observed - set(allowed)
        if invalid:
            raise ValueError(f"Unexpected categories in '{col}': {sorted(invalid)}")

    for col in NUMERIC_RAW_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column '{col}' expected numeric dtype, got {df[col].dtype}")

    return df


def prepare_modeling_dataset(
    path: Path = RAW_DATA_PATH,
) -> Tuple[pd.DataFrame, pd.Series, DataLoadAudit]:
    """
    Load raw dataset, remove exact duplicate rows, drop leakage columns (`duration`),
    and encode target `y` as binary int (yes=1, no=0).

    Returns:
        X: Pre-call feature DataFrame strictly excluding `duration` and `y`.
        y: Binary Series (0/1) aligned with X.
        audit: DataLoadAudit summarizing row counts and cleaning operations.
    """
    raw_df = load_raw_dataset(path)
    raw_rows, raw_cols = raw_df.shape

    # Step 1: Remove exact duplicate records across all raw columns BEFORE splitting.
    dedup_df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
    exact_duplicates_removed = raw_rows - len(dedup_df)

    # Step 2: Drop post-call leakage column(s) strictly prior to feature engineering.
    dropped_leakage = [c for c in LEAKAGE_COLUMNS if c in dedup_df.columns]
    clean_df = dedup_df.drop(columns=dropped_leakage)

    # Track how many distinct customers share identical pre-call features + target
    # (kept intentionally because different real contacts can share demographic/macro profiles).
    post_leakage_collisions = int(clean_df.duplicated().sum())

    # Step 3: Separate features and binary target.
    X = clean_df[RAW_FEATURE_COLUMNS].copy()
    y = (clean_df[TARGET_COLUMN] == "yes").astype(np.int64)
    y.name = TARGET_COLUMN

    # Hard assertion guarding against leakage.
    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in X.columns, f"CRITICAL LEAKAGE: '{leak_col}' remained in X!"

    pos_count = int(y.sum())
    neg_count = int((y == 0).sum())
    audit = DataLoadAudit(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        exact_duplicates_removed=exact_duplicates_removed,
        clean_rows=len(X),
        dropped_leakage_columns=dropped_leakage,
        positive_count=pos_count,
        negative_count=neg_count,
        positive_rate=round(pos_count / len(X), 6),
        post_leakage_feature_collisions=post_leakage_collisions,
    )
    return X, y, audit


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create reproducible stratified train/test split with reset indices."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def chronological_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Create out-of-time diagnostic split preserving original chronological row order
    (May 2008 -> Nov 2010) to measure robustness under macroeconomic regime shifts.
    """
    split_idx = int(len(X) * (1.0 - test_size))
    return (
        X.iloc[:split_idx].reset_index(drop=True),
        X.iloc[split_idx:].reset_index(drop=True),
        y.iloc[:split_idx].reset_index(drop=True),
        y.iloc[split_idx:].reset_index(drop=True),
    )
