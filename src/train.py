"""Model benchmarking (5-fold Stratified CV), probability calibration, and artifact export."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import (
    CALIBRATION_CV_FOLDS,
    CUSTOMER_PRESETS,
    CV_FOLDS,
    DEFAULT_CALL_COST,
    DEFAULT_HIGH_TIER_THRESHOLD,
    DEFAULT_MEDIUM_TIER_THRESHOLD,
    DEFAULT_REVENUE_PER_CONVERSION,
    EVAL_SUMMARY_PATH,
    LEAKAGE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    SAMPLE_BATCH_PATH,
    VALID_CATEGORIES,
    ensure_directories,
)
from src.data_loader import prepare_modeling_dataset, stratified_train_test_split
from src.evaluate import compute_ece, compute_top_k_lift
from src.features import build_preprocessing_pipeline

logger = logging.getLogger(__name__)


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """
    Construct candidate model pipelines across linear, bagging, and gradient-boosting families.
    Every pipeline encapsulates preprocessing strictly inside the CV loop.
    """
    candidates: dict[str, Pipeline] = {
        "LogisticRegression_L2": Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.5,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "LogisticRegression_Balanced": Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=14,
                        min_samples_leaf=10,
                        max_features="sqrt",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(scale_numeric=False)),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        learning_rate=0.04,
                        max_iter=350,
                        max_leaf_nodes=31,
                        min_samples_leaf=30,
                        l2_regularization=1.5,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=25,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    try:
        from lightgbm import LGBMClassifier

        candidates["LightGBM"] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(scale_numeric=False)),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=350,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=35,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=0.5,
                        reg_lambda=2.0,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        )
    except ImportError:
        logger.warning("LightGBM not available; continuing with Scikit-Learn boosters.")

    try:
        from xgboost import XGBClassifier

        candidates["XGBoost"] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(scale_numeric=False)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=350,
                        learning_rate=0.03,
                        max_depth=5,
                        min_child_weight=12,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=0.5,
                        reg_lambda=2.5,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    except ImportError:
        logger.warning("XGBoost not available; continuing without XGBoost.")

    return candidates


def benchmark_models_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidates: dict[str, Pipeline],
) -> list[dict[str, Any]]:
    """Run strict 5-fold Stratified CV on X_train only; collect fold stats and OOF probability quality."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_arr = y_train.values
    results: list[dict[str, Any]] = []

    for name, base_pipeline in candidates.items():
        t0 = time.perf_counter()
        oof_probs = np.zeros(len(X_train), dtype=np.float64)
        fold_pr_aucs: list[float] = []
        fold_roc_aucs: list[float] = []

        for train_idx, val_idx in skf.split(X_train, y_arr):
            pipe = clone(base_pipeline)
            pipe.fit(X_train.iloc[train_idx], y_arr[train_idx])
            val_probs = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            oof_probs[val_idx] = val_probs
            fold_pr_aucs.append(float(average_precision_score(y_arr[val_idx], val_probs)))
            fold_roc_aucs.append(float(roc_auc_score(y_arr[val_idx], val_probs)))

        elapsed = time.perf_counter() - t0
        oof_probs_clipped = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)

        row = {
            "model_name": name,
            "cv_pr_auc_mean": round(float(np.mean(fold_pr_aucs)), 5),
            "cv_pr_auc_std": round(float(np.std(fold_pr_aucs)), 5),
            "cv_roc_auc_mean": round(float(np.mean(fold_roc_aucs)), 5),
            "cv_roc_auc_std": round(float(np.std(fold_roc_aucs)), 5),
            "cv_brier_score": round(float(brier_score_loss(y_arr, oof_probs_clipped)), 5),
            "cv_log_loss": round(float(log_loss(y_arr, oof_probs_clipped)), 5),
            "cv_ece": round(float(compute_ece(y_arr, oof_probs_clipped, n_bins=10)), 5),
            "cv_top_10_lift": round(float(compute_top_k_lift(y_arr, oof_probs_clipped, 0.10)), 3),
            "cv_top_20_lift": round(float(compute_top_k_lift(y_arr, oof_probs_clipped, 0.20)), 3),
            "fit_time_sec": round(float(elapsed), 2),
        }
        results.append(row)
        logger.info(
            "CV %-28s | PR-AUC=%.4f±%.4f | ROC-AUC=%.4f | Brier=%.4f | ECE=%.4f | Top20Lift=%.2fx | %.1fs",
            name,
            row["cv_pr_auc_mean"],
            row["cv_pr_auc_std"],
            row["cv_roc_auc_mean"],
            row["cv_brier_score"],
            row["cv_ece"],
            row["cv_top_20_lift"],
            elapsed,
        )

    # Sort descending by primary metric: PR-AUC
    results.sort(key=lambda r: float(r["cv_pr_auc_mean"]), reverse=True)
    return results


def select_calibration_method_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    champion_pipeline: Pipeline,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Compare uncalibrated vs Platt (`sigmoid`) vs `isotonic` calibration strictly inside
    5-fold outer CV on the training split (zero test-set peeking).
    """
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_arr = y_train.values
    methods = ["uncalibrated", "sigmoid", "isotonic"]
    oof_store: dict[str, np.ndarray] = {m: np.zeros(len(X_train), dtype=np.float64) for m in methods}

    for train_idx, val_idx in skf.split(X_train, y_arr):
        X_tr, y_tr = X_train.iloc[train_idx], y_arr[train_idx]
        X_va = X_train.iloc[val_idx]

        # Uncalibrated fold pipeline
        uncal = clone(champion_pipeline)
        uncal.fit(X_tr, y_tr)
        oof_store["uncalibrated"][val_idx] = uncal.predict_proba(X_va)[:, 1]

        # Inner CV calibration for sigmoid & isotonic
        for method in ("sigmoid", "isotonic"):
            cal = CalibratedClassifierCV(
                estimator=clone(champion_pipeline),
                method=method,
                cv=3,
            )
            cal.fit(X_tr, y_tr)
            oof_store[method][val_idx] = cal.predict_proba(X_va)[:, 1]

    benchmark: list[dict[str, Any]] = []
    for method in methods:
        probs = np.clip(oof_store[method], 1e-6, 1.0 - 1e-6)
        benchmark.append(
            {
                "method": method,
                "cv_brier_score": round(float(brier_score_loss(y_arr, probs)), 5),
                "cv_ece": round(float(compute_ece(y_arr, probs, n_bins=10)), 5),
                "cv_log_loss": round(float(log_loss(y_arr, probs)), 5),
                "cv_pr_auc": round(float(average_precision_score(y_arr, probs)), 5),
                "cv_roc_auc": round(float(roc_auc_score(y_arr, probs)), 5),
            }
        )

    # Prefer calibrated method (`sigmoid` or `isotonic`) with lowest Brier (and strong PR-AUC);
    # keep uncalibrated only if it strictly beats both on Brier and ECE.
    uncal_pr = next(b["cv_pr_auc"] for b in benchmark if b["method"] == "uncalibrated")
    eligible = [b for b in benchmark if b["cv_pr_auc"] >= uncal_pr - 0.006]
    chosen = min(eligible, key=lambda b: (b["cv_brier_score"], b["cv_ece"], b["cv_log_loss"]))

    logger.info("Calibration CV comparison: %s -> selected '%s'", benchmark, chosen["method"])
    return str(chosen["method"]), benchmark


def export_sample_batch(X_test: pd.DataFrame, y_test: pd.Series, n_rows: int = 60) -> Path:
    """Create a realistic, stratified 60-row sample CSV (without target or duration) for UI batch scoring."""
    rng = np.random.default_rng(RANDOM_STATE)
    pos_idx = np.where(y_test.values == 1)[0]
    neg_idx = np.where(y_test.values == 0)[0]
    # Include slightly enriched mix (15 positives, 45 negatives) so demo users see High/Med/Low tiers clearly
    n_pos = min(15, len(pos_idx))
    n_neg = min(n_rows - n_pos, len(neg_idx))
    chosen = np.concatenate(
        [
            rng.choice(pos_idx, size=n_pos, replace=False),
            rng.choice(neg_idx, size=n_neg, replace=False),
        ]
    )
    rng.shuffle(chosen)
    sample_df = X_test.iloc[chosen][RAW_FEATURE_COLUMNS].copy().reset_index(drop=True)
    sample_df.insert(0, "customer_id", [f"LEAD-{1001 + i}" for i in range(len(sample_df))])
    sample_df.to_csv(SAMPLE_BATCH_PATH, index=False)
    return SAMPLE_BATCH_PATH


def run_training() -> dict[str, Any]:
    """Execute end-to-end training: load -> split -> CV benchmark -> calibrate -> export artifacts."""
    ensure_directories()

    # 1. Safe loading, exact deduplication, strict leakage removal
    X, y, audit = prepare_modeling_dataset()
    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y)

    logger.info(
        "Dataset ready: %d total clean rows (%d train / %d test, pos rate=%.2f%%)",
        audit.clean_rows,
        len(X_train),
        len(X_test),
        audit.positive_rate * 100.0,
    )

    # 2. Candidate 5-fold Stratified CV benchmark
    candidates = build_candidate_pipelines()
    cv_benchmark = benchmark_models_cv(X_train, y_train, candidates)
    champion_name = cv_benchmark[0]["model_name"]
    champion_base_pipe = clone(candidates[champion_name])
    logger.info("Selected champion model by CV PR-AUC: %s (%.4f)", champion_name, cv_benchmark[0]["cv_pr_auc_mean"])

    # 3. Calibration selection strictly on training data via nested CV
    chosen_cal_method, cal_benchmark = select_calibration_method_cv(
        X_train, y_train, champion_base_pipe
    )

    # 4. Fit final models on full 80% training split
    uncalibrated_champion = clone(champion_base_pipe)
    uncalibrated_champion.fit(X_train, y_train)

    logistic_baseline = clone(candidates["LogisticRegression_L2"])
    logistic_baseline.fit(X_train, y_train)

    if chosen_cal_method == "uncalibrated":
        final_model: Any = uncalibrated_champion
    else:
        final_model = CalibratedClassifierCV(
            estimator=clone(champion_base_pipe),
            method=chosen_cal_method,
            cv=CALIBRATION_CV_FOLDS,
        )
        final_model.fit(X_train, y_train)

    # Verify zero leakage in fitted feature names
    col_tf = uncalibrated_champion.named_steps["preprocessor"].named_steps["column_transform"]
    transformed_features = [str(f) for f in col_tf.get_feature_names_out()]
    for leak_col in LEAKAGE_COLUMNS:
        assert not any(leak_col in f for f in transformed_features), (
            f"Leakage feature '{leak_col}' detected in fitted pipeline!"
        )

    # 5. Export final calibrated pipeline & sample batch
    joblib.dump(final_model, MODEL_PIPELINE_PATH)
    export_sample_batch(X_test, y_test, n_rows=60)

    # 6. Score untouched holdout set once to persist test predictions for evaluate.py
    y_prob_cal = final_model.predict_proba(X_test)[:, 1]
    y_prob_uncal = uncalibrated_champion.predict_proba(X_test)[:, 1]
    y_prob_base = logistic_baseline.predict_proba(X_test)[:, 1]

    # Store seed test predictions so evaluate.py has exact uncalibrated & baseline comparisons
    seed_eval_payload = {
        "test_predictions": {
            "y_true": [int(v) for v in y_test.values.tolist()],
            "y_prob_calibrated": [round(float(v), 6) for v in y_prob_cal.tolist()],
            "y_prob_uncalibrated": [round(float(v), 6) for v in y_prob_uncal.tolist()],
            "y_prob_logistic_baseline": [round(float(v), 6) for v in y_prob_base.tolist()],
        }
    }
    EVAL_SUMMARY_PATH.write_text(json.dumps(seed_eval_payload, indent=2), encoding="utf-8")

    metadata: dict[str, Any] = {
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion_model_name": champion_name,
        "champion_cv_pr_auc": cv_benchmark[0]["cv_pr_auc_mean"],
        "calibration_method": chosen_cal_method,
        "calibration_cv_folds": CALIBRATION_CV_FOLDS,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "raw_feature_count": len(RAW_FEATURE_COLUMNS),
        "transformed_feature_count": len(transformed_features),
        "raw_features": RAW_FEATURE_COLUMNS,
        "leakage_columns_dropped": LEAKAGE_COLUMNS,
        "data_audit": asdict(audit),
        "cv_benchmark": cv_benchmark,
        "calibration_benchmark": cal_benchmark,
        "default_roi_assumptions": {
            "call_cost": DEFAULT_CALL_COST,
            "revenue_per_conversion": DEFAULT_REVENUE_PER_CONVERSION,
            "high_tier_threshold": DEFAULT_HIGH_TIER_THRESHOLD,
            "medium_tier_threshold": DEFAULT_MEDIUM_TIER_THRESHOLD,
        },
        "valid_categories": VALID_CATEGORIES,
        "customer_presets": CUSTOMER_PRESETS,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Exported model pipeline to %s and metadata to %s", MODEL_PIPELINE_PATH, MODEL_METADATA_PATH)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    meta = run_training()
    print("\n=== 5-FOLD STRATIFIED CV BENCHMARK ===")
    df_cv = pd.DataFrame(meta["cv_benchmark"])
    print(df_cv.to_string(index=False))
    print(f"\nChampion: {meta['champion_model_name']} | Calibration: {meta['calibration_method']}")
