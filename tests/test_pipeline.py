"""Unit and integrity tests for data loading, leakage prevention, feature engineering, and saved model."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import (
    CUSTOMER_PRESETS,
    EVAL_SUMMARY_PATH,
    LEAKAGE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    PDAYS_SENTINEL,
    RAW_FEATURE_COLUMNS,
)
from src.data_loader import prepare_modeling_dataset, stratified_train_test_split
from src.features import DomainFeatureEngineer, build_preprocessing_pipeline
from src.inference import BankMarketingPredictor


def test_data_loader_deduplicates_and_drops_duration() -> None:
    X, y, audit = prepare_modeling_dataset()

    assert audit.raw_rows == 41188
    assert audit.exact_duplicates_removed == 12
    assert audit.clean_rows == 41176
    assert len(X) == 41176
    assert len(y) == 41176
    assert list(X.columns) == RAW_FEATURE_COLUMNS
    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in X.columns
    assert set(y.unique()) == {0, 1}
    assert 0.11 < audit.positive_rate < 0.12


def test_domain_feature_engineer_blocks_duration_leakage() -> None:
    sample = pd.DataFrame([CUSTOMER_PRESETS["mid_tier_seasonal"]["features"]])
    sample_with_leak = sample.copy()
    sample_with_leak["duration"] = 320

    fe = DomainFeatureEngineer()
    with pytest.raises(ValueError, match="duration"):
        fe.fit(sample_with_leak)
    with pytest.raises(ValueError, match="duration"):
        fe.fit(sample).transform(sample_with_leak)


def test_pdays_sentinel_and_unknown_category_handling() -> None:
    row_never = dict(CUSTOMER_PRESETS["mid_tier_seasonal"]["features"], pdays=PDAYS_SENTINEL, default="unknown")
    row_recent = dict(CUSTOMER_PRESETS["high_propensity_repeat"]["features"], pdays=4, default="no")
    df = pd.DataFrame([row_never, row_recent])

    fe = DomainFeatureEngineer()
    out = fe.fit_transform(df)

    # Raw sentinel pdays must not leak through
    assert "pdays" not in out.columns
    assert out.loc[0, "was_previously_contacted"] == 0
    assert out.loc[0, "pdays_recency_score"] == 0.0
    assert out.loc[0, "pdays_bin"] == "never"

    assert out.loc[1, "was_previously_contacted"] == 1
    assert np.isclose(out.loc[1, "pdays_recency_score"], 1.0 / 5.0)
    assert out.loc[1, "pdays_bin"] == "0_5d"

    # Explicit "unknown" preserved as a valid categorical level
    assert out.loc[0, "default"] == "unknown"


def test_preprocessing_pipeline_handles_unseen_categories_cleanly() -> None:
    X, y, _ = prepare_modeling_dataset()
    X_train, X_test, _, _ = stratified_train_test_split(X, y)

    prep = build_preprocessing_pipeline(scale_numeric=True)
    prep.fit(X_train.iloc[:500])

    # Inject an unseen category at inference time -> OHE must ignore without crashing
    X_edge = X_test.iloc[:5].copy()
    X_edge.loc[0, "job"] = "unseen_role_xyz"
    transformed = prep.transform(X_edge)
    assert transformed.shape[0] == 5
    assert np.isfinite(transformed).all()


def test_saved_calibrated_model_bounds_and_zero_leakage() -> None:
    assert MODEL_PIPELINE_PATH.exists(), "Saved model pipeline missing"
    assert MODEL_METADATA_PATH.exists(), "Saved model metadata missing"
    assert EVAL_SUMMARY_PATH.exists(), "Saved eval summary missing"

    model = joblib.load(MODEL_PIPELINE_PATH)
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    eval_summary = json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Confirm no leakage column entered fitted pipeline
    base_pipe = (
        model.calibrated_classifiers_[0].estimator
        if hasattr(model, "calibrated_classifiers_")
        else model
    )
    f_names = [
        str(f)
        for f in base_pipe.named_steps["preprocessor"]
        .named_steps["column_transform"]
        .get_feature_names_out()
    ]
    assert not any("duration" in f for f in f_names)
    assert "pdays" not in f_names

    # Predict across holdout subset: verify bounds [0, 1] and non-degenerate ranking
    X, y, _ = prepare_modeling_dataset()
    _, X_test, _, _ = stratified_train_test_split(X, y)
    probs = model.predict_proba(X_test.iloc[:200])[:, 1]
    assert probs.shape == (200,)
    assert np.isfinite(probs).all()
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0
    assert float(probs.std()) > 0.05

    # Verify realistic honest calibrated performance metrics
    cal_m = eval_summary["holdout_metrics"]["calibrated_champion"]
    assert 0.40 <= cal_m["pr_auc"] <= 0.65
    assert 0.75 <= cal_m["roc_auc"] <= 0.88
    assert cal_m["brier_score"] < 0.09
    assert metadata["calibration_method"] in {"sigmoid", "isotonic", "uncalibrated"}


def test_predictor_persona_ordering_and_local_drivers() -> None:
    predictor = BankMarketingPredictor()
    res_high = predictor.predict_single(CUSTOMER_PRESETS["high_propensity_repeat"]["features"])
    res_mid = predictor.predict_single(CUSTOMER_PRESETS["mid_tier_seasonal"]["features"])
    res_low = predictor.predict_single(CUSTOMER_PRESETS["low_propensity_cold"]["features"])

    assert 0.0 <= res_low["probability"] < res_mid["probability"] < res_high["probability"] <= 1.0
    assert res_high["priority_tier"] == "High"
    assert res_low["priority_tier"] == "Low"
    assert len(res_high["top_drivers"]) == 6
    assert all(d["direction"] in {"positive", "negative"} for d in res_high["top_drivers"])
