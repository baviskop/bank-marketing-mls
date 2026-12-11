"""Leakage-free custom Scikit-Learn feature engineering and preprocessing pipeline."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_RAW_FEATURES,
    LEAKAGE_COLUMNS,
    PDAYS_SENTINEL,
    RAW_FEATURE_COLUMNS,
)

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "age",
    "campaign",
    "campaign_log1p",
    "previous",
    "total_contacts",
    "was_previously_contacted",
    "has_prior_campaign",
    "pdays_recency_score",
    "is_youth_or_senior",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

ENGINEERED_CATEGORICAL_FEATURES: list[str] = CATEGORICAL_RAW_FEATURES + ["pdays_bin"]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless domain feature transformer tailored to Bank Marketing pre-call data.

    Key design decisions:
    - Explicitly rejects leakage columns (`duration`) if passed.
    - Replaces raw `pdays == 999` sentinel with:
        * `was_previously_contacted` (0/1 indicator)
        * `pdays_recency_score` (1 / (1 + pdays) when contacted else 0.0)
        * `pdays_bin` ('never', '0_5d', '6_10d', '11plus_d')
    - Captures `has_prior_campaign` (previous > 0), since 4,110 rows have pdays==999 yet previous>0.
    - Adds `campaign_log1p`, `total_contacts`, and `is_youth_or_senior` (U-shaped age conversion).
    - Preserves `"unknown"` as an explicit valid categorical value.
    """

    def __init__(self, pdays_sentinel: int = PDAYS_SENTINEL) -> None:
        self.pdays_sentinel = pdays_sentinel

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainFeatureEngineer":
        self._validate_input(X)
        self.output_columns_: list[str] = (
            ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)
        df = X[RAW_FEATURE_COLUMNS].copy()

        # Sentinel-aware pdays engineering (never pass raw 999 to downstream estimators)
        pdays = pd.to_numeric(df["pdays"], errors="coerce").fillna(self.pdays_sentinel)
        contacted_mask = pdays != self.pdays_sentinel

        df["was_previously_contacted"] = contacted_mask.astype(np.int64)
        df["pdays_recency_score"] = np.where(
            contacted_mask,
            1.0 / (1.0 + np.clip(pdays, 0.0, None)),
            0.0,
        )

        # Categorical recency bins for non-linear interpretability
        pdays_bin = np.full(len(df), "never", dtype=object)
        pdays_bin[(contacted_mask) & (pdays <= 5)] = "0_5d"
        pdays_bin[(contacted_mask) & (pdays > 5) & (pdays <= 10)] = "6_10d"
        pdays_bin[(contacted_mask) & (pdays > 10)] = "11plus_d"
        df["pdays_bin"] = pdays_bin

        # Prior & current campaign engagement features
        campaign = pd.to_numeric(df["campaign"], errors="coerce").fillna(1.0).clip(lower=0.0)
        previous = pd.to_numeric(df["previous"], errors="coerce").fillna(0.0).clip(lower=0.0)
        df["campaign_log1p"] = np.log1p(campaign)
        df["has_prior_campaign"] = (previous > 0).astype(np.int64)
        df["total_contacts"] = campaign + previous

        # Demographic domain feature capturing U-shaped age propensity (students & retirees)
        age = pd.to_numeric(df["age"], errors="coerce").fillna(40.0)
        df["is_youth_or_senior"] = ((age < 25) | (age >= 60)).astype(np.int64)

        # Ensure categoricals keep explicit "unknown" string and drop raw pdays sentinel
        for col in ENGINEERED_CATEGORICAL_FEATURES:
            df[col] = df[col].fillna("unknown").astype(str)

        return df[ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES]

    def get_feature_names_out(
        self, input_features: Optional[Iterable[str]] = None
    ) -> np.ndarray:
        return np.asarray(
            ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES, dtype=object
        )

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, received {type(X).__name__}")
        for leak_col in LEAKAGE_COLUMNS:
            if leak_col in X.columns:
                raise ValueError(
                    f"Data leakage violation: column '{leak_col}' is forbidden in feature pipeline."
                )
        missing = [c for c in RAW_FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required pre-call input columns: {missing}")


def build_preprocessing_pipeline(scale_numeric: bool = True) -> Pipeline:
    """
    Build an unfitted Scikit-Learn preprocessing pipeline that must be fit strictly
    on training folds/splits only.
    """
    numeric_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ENGINEERED_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("domain_features", DomainFeatureEngineer()),
            ("column_transform", column_transformer),
        ]
    )
