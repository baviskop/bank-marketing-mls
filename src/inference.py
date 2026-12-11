"""Production inference engine: calibrated scoring, priority tiering, ROI sim & local SHAP drivers."""

from __future__ import annotations

import io
import json
import logging
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import (
    DEFAULT_CALL_COST,
    DEFAULT_HIGH_TIER_THRESHOLD,
    DEFAULT_MEDIUM_TIER_THRESHOLD,
    DEFAULT_REVENUE_PER_CONVERSION,
    EVAL_SUMMARY_PATH,
    LEAKAGE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    NUMERIC_RAW_FEATURES,
    PDAYS_SENTINEL,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    VALID_CATEGORIES,
)
from src.evaluate import simulate_roi_curve

logger = logging.getLogger(__name__)

# Friendly labels for aggregated raw/domain driver groups
DRIVER_LABELS: dict[str, str] = {
    "age": "Customer Age",
    "job": "Occupation",
    "marital": "Marital Status",
    "education": "Education Level",
    "default": "Credit Default Status",
    "housing": "Housing Loan",
    "loan": "Personal Loan",
    "contact": "Contact Channel",
    "month": "Campaign Month",
    "day_of_week": "Day of Week",
    "campaign": "Current Campaign Calls",
    "pdays": "Prior Contact Recency",
    "previous": "Prior Campaign Contacts",
    "poutcome": "Previous Campaign Outcome",
    "emp.var.rate": "Employment Var. Rate",
    "cons.price.idx": "Consumer Price Index",
    "cons.conf.idx": "Consumer Confidence Idx",
    "euribor3m": "Euribor 3M Rate",
    "nr.employed": "Employment Level (Macro)",
}


def _map_transformed_to_raw_group(transformed_name: str) -> str:
    """Map an engineered or one-hot transformed feature name back to its logical raw feature."""
    if transformed_name in ("age", "is_youth_or_senior"):
        return "age"
    if transformed_name in ("campaign", "campaign_log1p"):
        return "campaign"
    if transformed_name in (
        "pdays_recency_score",
        "was_previously_contacted",
    ) or transformed_name.startswith("pdays_bin_"):
        return "pdays"
    if transformed_name in ("previous", "has_prior_campaign", "total_contacts"):
        return "previous"
    for raw_col in RAW_FEATURE_COLUMNS:
        if transformed_name == raw_col or transformed_name.startswith(f"{raw_col}_"):
            return raw_col
    return transformed_name


def _format_customer_feature_value(raw_key: str, row_dict: dict[str, Any]) -> str:
    """Render a clean human-readable display string for a customer's feature value."""
    val = row_dict.get(raw_key)
    if raw_key == "pdays":
        try:
            num = int(float(val))
            return "Never contacted (999)" if num == PDAYS_SENTINEL else f"{num} days ago"
        except (TypeError, ValueError):
            return str(val)
    if isinstance(val, float):
        return f"{val:.3f}" if raw_key in ("euribor3m", "cons.price.idx") else f"{val:.1f}"
    return str(val)


class BankMarketingPredictor:
    """Loads calibrated sklearn pipeline and metadata to serve fast predictions & ROI simulations."""

    def __init__(
        self,
        pipeline_path: Path = MODEL_PIPELINE_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
        eval_summary_path: Path = EVAL_SUMMARY_PATH,
    ) -> None:
        if not pipeline_path.exists():
            raise FileNotFoundError(
                f"Model pipeline artifact missing at {pipeline_path}. Run `python -m src.train` first."
            )
        self.pipeline: Any = joblib.load(pipeline_path)
        self.metadata: dict[str, Any] = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )
        self.eval_summary: dict[str, Any] = (
            json.loads(eval_summary_path.read_text(encoding="utf-8"))
            if eval_summary_path.exists()
            else {}
        )

        self.default_threshold: float = float(
            self.metadata.get("optimal_profit_threshold", 0.055)
        )
        roi_cfg = self.metadata.get("default_roi_assumptions", {})
        self.default_call_cost: float = float(roi_cfg.get("call_cost", DEFAULT_CALL_COST))
        self.default_revenue: float = float(
            roi_cfg.get("revenue_per_conversion", DEFAULT_REVENUE_PER_CONVERSION)
        )
        self.high_tier_threshold: float = float(
            roi_cfg.get("high_tier_threshold", DEFAULT_HIGH_TIER_THRESHOLD)
        )
        self.medium_tier_threshold: float = float(
            roi_cfg.get("medium_tier_threshold", DEFAULT_MEDIUM_TIER_THRESHOLD)
        )

        # Cache holdout arrays for sub-10ms live ROI simulation
        preds = self.eval_summary.get("test_predictions", {})
        self._holdout_y_true = np.asarray(preds.get("y_true", []), dtype=np.int64)
        self._holdout_y_prob = np.asarray(preds.get("y_prob_calibrated", []), dtype=np.float64)

        # Pre-initialize lightweight TreeExplainers for fast (<10ms) single-record local SHAP
        self._explainer_folds: list[tuple[Any, Any, list[str]]] = []
        self._init_local_explainers()

    def _init_local_explainers(self) -> None:
        """Build cached SHAP TreeExplainers for each fold estimator inside the calibrated model."""
        fold_pipes = (
            [cc.estimator for cc in self.pipeline.calibrated_classifiers_]
            if hasattr(self.pipeline, "calibrated_classifiers_")
            else [self.pipeline]
        )
        for pipe in fold_pipes:
            try:
                pre = pipe.named_steps["preprocessor"]
                clf = pipe.named_steps["classifier"]
                f_names = [
                    str(f) for f in pre.named_steps["column_transform"].get_feature_names_out()
                ]
                explainer = shap.TreeExplainer(clf)
                self._explainer_folds.append((pre, explainer, f_names))
            except Exception as exc:  # pragma: no cover - fallback for non-tree models
                logger.warning("Skipping TreeExplainer init for fold: %s", exc)

    def assign_priority_tier(self, probability: float) -> str:
        """Classify calibrated subscription probability into High / Medium / Low call priority."""
        if probability >= self.high_tier_threshold:
            return "High"
        if probability >= self.medium_tier_threshold:
            return "Medium"
        return "Low"

    def recommend_action(self, probability: float, threshold: float) -> str:
        """Return clear business action string aligned with threshold and priority tier."""
        if probability >= max(threshold, self.high_tier_threshold):
            return "Call Now — High Priority"
        if probability >= threshold:
            return "Call — Positive Expected Value"
        return "Skip — Below Threshold"

    def compute_local_drivers(
        self,
        X_single: pd.DataFrame,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """
        Compute aggregated local SHAP contributions for a single customer row,
        mapped back to human-readable raw business features.
        """
        if not self._explainer_folds:
            return []

        raw_row = X_single.iloc[0].to_dict()
        grouped_impacts: dict[str, list[float]] = {}

        for pre, explainer, f_names in self._explainer_folds:
            X_trans = pre.transform(X_single)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="LightGBM binary classifier with TreeExplainer shap values output",
                    category=UserWarning,
                )
                sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                sv_row = np.asarray(sv[1])[0]
            elif getattr(sv, "ndim", 2) == 3:
                sv_row = np.asarray(sv)[0, :, 1]
            else:
                sv_row = np.asarray(sv)[0]

            fold_grouped: dict[str, float] = {}
            for fname, sval in zip(f_names, sv_row):
                raw_group = _map_transformed_to_raw_group(fname)
                fold_grouped[raw_group] = fold_grouped.get(raw_group, 0.0) + float(sval)

            for grp, val in fold_grouped.items():
                grouped_impacts.setdefault(grp, []).append(val)

        averaged = [
            {
                "feature": grp,
                "label": DRIVER_LABELS.get(grp, grp),
                "value": _format_customer_feature_value(grp, raw_row),
                "impact": round(float(np.mean(vals)), 4),
                "direction": "positive" if float(np.mean(vals)) >= 0 else "negative",
            }
            for grp, vals in grouped_impacts.items()
        ]
        averaged.sort(key=lambda d: abs(float(d["impact"])), reverse=True)
        return averaged[:top_k]

    def predict_single(
        self,
        features: dict[str, Any],
        threshold: Optional[float] = None,
        call_cost: Optional[float] = None,
        revenue_per_conversion: Optional[float] = None,
        top_k_drivers: int = 6,
    ) -> dict[str, Any]:
        """Score a single customer, compute expected profit, tier, and local SHAP drivers."""
        for leak_col in LEAKAGE_COLUMNS:
            if leak_col in features:
                raise ValueError(
                    f"Field '{leak_col}' is forbidden to prevent post-call target leakage."
                )

        use_threshold = self.default_threshold if threshold is None else float(threshold)
        use_cost = self.default_call_cost if call_cost is None else float(call_cost)
        use_rev = self.default_revenue if revenue_per_conversion is None else float(revenue_per_conversion)

        df = pd.DataFrame([features])[RAW_FEATURE_COLUMNS]
        prob = float(np.clip(self.pipeline.predict_proba(df)[0, 1], 0.0, 1.0))
        expected_profit = prob * use_rev - use_cost
        tier = self.assign_priority_tier(prob)
        action = self.recommend_action(prob, use_threshold)
        drivers = self.compute_local_drivers(df, top_k=top_k_drivers)

        return {
            "probability": round(prob, 5),
            "probability_pct": round(prob * 100.0, 2),
            "priority_tier": tier,
            "recommended_action": action,
            "should_call": bool(prob >= use_threshold),
            "expected_profit": round(expected_profit, 2),
            "threshold_used": round(use_threshold, 4),
            "call_cost": round(use_cost, 2),
            "revenue_per_conversion": round(use_rev, 2),
            "top_drivers": drivers,
        }

    def predict_batch(
        self,
        records_df: pd.DataFrame,
        threshold: Optional[float] = None,
        call_cost: Optional[float] = None,
        revenue_per_conversion: Optional[float] = None,
        customer_ids: Optional[list[str]] = None,
        warnings: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Score a batch DataFrame, rank leads descending by probability, and summarize campaign KPIs."""
        if records_df.empty:
            raise ValueError("Batch input contains zero customer rows.")

        for leak_col in LEAKAGE_COLUMNS:
            if leak_col in records_df.columns:
                raise ValueError(
                    f"Column '{leak_col}' must be removed prior to scoring to prevent leakage."
                )

        use_threshold = self.default_threshold if threshold is None else float(threshold)
        use_cost = self.default_call_cost if call_cost is None else float(call_cost)
        use_rev = self.default_revenue if revenue_per_conversion is None else float(revenue_per_conversion)

        X_batch = records_df[RAW_FEATURE_COLUMNS].copy()
        probs = np.clip(self.pipeline.predict_proba(X_batch)[:, 1], 0.0, 1.0)

        ids = (
            customer_ids
            if customer_ids is not None and len(customer_ids) == len(X_batch)
            else [f"LEAD-{i + 1:04d}" for i in range(len(X_batch))]
        )

        rows: list[dict[str, Any]] = []
        tier_counts = {"High": 0, "Medium": 0, "Low": 0}
        for idx, (cid, prob) in enumerate(zip(ids, probs)):
            p = float(prob)
            tier = self.assign_priority_tier(p)
            tier_counts[tier] += 1
            should_call = bool(p >= use_threshold)
            ev = p * use_rev - use_cost
            rec = X_batch.iloc[idx]
            rows.append(
                {
                    "customer_id": str(cid),
                    "probability": round(p, 5),
                    "probability_pct": round(p * 100.0, 2),
                    "priority_tier": tier,
                    "should_call": should_call,
                    "recommended_action": self.recommend_action(p, use_threshold),
                    "expected_profit": round(ev, 2),
                    "age": int(rec["age"]),
                    "job": str(rec["job"]),
                    "contact": str(rec["contact"]),
                    "month": str(rec["month"]),
                    "poutcome": str(rec["poutcome"]),
                    "campaign": int(rec["campaign"]),
                    "euribor3m": round(float(rec["euribor3m"]), 3),
                }
            )

        # Rank call queue highest probability first
        rows.sort(key=lambda r: float(r["probability"]), reverse=True)
        for rank, r in enumerate(rows, start=1):
            r["rank"] = rank

        total_leads = len(rows)
        called_rows = [r for r in rows if r["should_call"]]
        recommended_calls = len(called_rows)
        calls_saved = total_leads - recommended_calls
        exp_conv_called = sum(float(r["probability"]) for r in called_rows)
        exp_conv_all = float(probs.sum())
        est_cost = recommended_calls * use_cost
        est_rev = exp_conv_called * use_rev
        est_profit = est_rev - est_cost
        call_all_profit = exp_conv_all * use_rev - total_leads * use_cost

        return {
            "summary": {
                "total_leads": total_leads,
                "recommended_calls": recommended_calls,
                "calls_saved": calls_saved,
                "calls_saved_pct": round(calls_saved / total_leads * 100.0, 2),
                "expected_conversions_called": round(exp_conv_called, 2),
                "expected_conversions_all": round(exp_conv_all, 2),
                "expected_capture_pct": round(
                    (exp_conv_called / exp_conv_all * 100.0) if exp_conv_all > 0 else 0.0, 2
                ),
                "estimated_cost": round(est_cost, 2),
                "estimated_revenue": round(est_rev, 2),
                "estimated_net_profit": round(est_profit, 2),
                "call_all_estimated_profit": round(call_all_profit, 2),
                "profit_uplift_vs_call_all": round(est_profit - call_all_profit, 2),
                "threshold_used": round(use_threshold, 4),
                "call_cost": round(use_cost, 2),
                "revenue_per_conversion": round(use_rev, 2),
                "tier_breakdown": tier_counts,
            },
            "warnings": warnings or [],
            "predictions": rows,
        }

    def simulate_roi(
        self,
        call_cost: float = DEFAULT_CALL_COST,
        revenue_per_conversion: float = DEFAULT_REVENUE_PER_CONVERSION,
        threshold: Optional[float] = None,
        capacity_pct: float = 100.0,
    ) -> dict[str, Any]:
        """Run real-time ROI & capacity simulation on saved calibrated holdout probabilities."""
        if len(self._holdout_y_true) == 0 or len(self._holdout_y_prob) == 0:
            raise RuntimeError("Holdout evaluation arrays missing in eval_summary.json.")
        sim = simulate_roi_curve(
            y_true=self._holdout_y_true,
            y_prob=self._holdout_y_prob,
            call_cost=call_cost,
            revenue_per_conversion=revenue_per_conversion,
            selected_threshold=threshold,
            capacity_pct=capacity_pct,
        )
        sim["decile_lift_table"] = self.eval_summary.get("decile_lift_table", [])
        return sim

    def get_model_info(self) -> dict[str, Any]:
        """Return rich metadata, CV benchmark, holdout metrics, lift deciles, and presets."""
        return {
            "model_version": self.metadata.get("model_version", "1.0.0"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "champion_model_name": self.metadata.get("champion_model_name"),
            "calibration_method": self.metadata.get("calibration_method"),
            "train_size": self.metadata.get("train_size"),
            "test_size": self.metadata.get("test_size"),
            "raw_feature_count": self.metadata.get("raw_feature_count"),
            "transformed_feature_count": self.metadata.get("transformed_feature_count"),
            "leakage_columns_dropped": self.metadata.get("leakage_columns_dropped", LEAKAGE_COLUMNS),
            "optimal_profit_threshold": self.default_threshold,
            "default_roi_assumptions": self.metadata.get("default_roi_assumptions", {}),
            "data_audit": self.metadata.get("data_audit", {}),
            "cv_benchmark": self.metadata.get("cv_benchmark", []),
            "calibration_benchmark": self.metadata.get("calibration_benchmark", []),
            "holdout_metrics": self.eval_summary.get("holdout_metrics", {}),
            "decile_lift_table": self.eval_summary.get("decile_lift_table", []),
            "roi_scenarios": self.eval_summary.get("roi_scenarios", []),
            "shap_top_features": self.eval_summary.get("shap_analysis", {}).get("top_features", []),
            "out_of_time_diagnostic": self.eval_summary.get("out_of_time_diagnostic", {}),
            "valid_categories": self.metadata.get("valid_categories", VALID_CATEGORIES),
            "customer_presets": self.metadata.get("customer_presets", {}),
            "figures": [
                {"name": fname, "url": f"/figures/{fname}"}
                for fname in self.eval_summary.get("figures", [])
            ],
        }


def parse_uploaded_csv(raw_bytes: bytes) -> tuple[pd.DataFrame, Optional[list[str]], list[str]]:
    """
    Parse an uploaded CSV file (auto-detecting `;` vs `,`), safely strip any post-call
    leakage columns (`duration`) or target (`y`) with explicit warnings, and validate schema.
    """
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded CSV file is empty.")

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","

    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]

    warnings: list[str] = []
    for leak_col in LEAKAGE_COLUMNS:
        if leak_col in df.columns:
            df = df.drop(columns=[leak_col])
            warnings.append(
                f"Leakage guard: stripped column '{leak_col}' from uploaded CSV before scoring."
            )

    if TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])
        warnings.append(f"Stripped target column '{TARGET_COLUMN}' from uploaded CSV before scoring.")

    customer_ids: Optional[list[str]] = None
    if "customer_id" in df.columns:
        customer_ids = df["customer_id"].astype(str).tolist()

    missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required pre-call columns: {missing_cols}"
        )

    for num_col in NUMERIC_RAW_FEATURES:
        coerced = pd.to_numeric(df[num_col], errors="coerce")
        if coerced.isna().any():
            bad_count = int(coerced.isna().sum())
            raise ValueError(
                f"Column '{num_col}' contains {bad_count} non-numeric or missing value(s)."
            )
        df[num_col] = coerced

    return df[RAW_FEATURE_COLUMNS].copy(), customer_ids, warnings


@lru_cache(maxsize=1)
def get_predictor() -> BankMarketingPredictor:
    """Return cached singleton BankMarketingPredictor instance."""
    return BankMarketingPredictor()
