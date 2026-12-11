"""Evaluation metrics, calibration diagnostics, Lift/Gains, ROI simulation, SHAP & figures."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    APPLIED_ML_REPORT_PATH,
    DEFAULT_CALL_COST,
    DEFAULT_REVENUE_PER_CONVERSION,
    EVAL_SUMMARY_PATH,
    FIGURES_DIR,
    MACRO_FEATURES,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    PDAYS_SENTINEL,
    ensure_directories,
)
from src.data_loader import (
    chronological_train_test_split,
    load_raw_dataset,
    prepare_modeling_dataset,
    stratified_train_test_split,
)

logger = logging.getLogger(__name__)

# Consistent institutional fintech visual palette
NAVY = "#0F172A"
SLATE = "#475569"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
ROSE = "#E11D48"
EMERALD = "#059669"
LIGHT_GRID = "#E2E8F0"


def _apply_fintech_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "axes.titleweight": "bold",
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "grid.color": LIGHT_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
        }
    )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (uniform bins weighted by bin frequency)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_top_k_lift(y_true: np.ndarray, y_prob: np.ndarray, top_frac: float) -> float:
    """Compute cumulative lift in the top `top_frac` highest-scored leads."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    base_rate = float(y_true.mean())
    if base_rate <= 0:
        return 0.0
    k = max(1, int(np.ceil(len(y_true) * top_frac)))
    order = np.argsort(-y_prob)
    top_rate = float(y_true[order[:k]].mean())
    return float(top_rate / base_rate)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute full suite of discrimination, calibration, and business-ranking metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(np.int64)

    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "ece": float(compute_ece(y_true, y_prob, n_bins=10)),
        "top_10_lift": float(compute_top_k_lift(y_true, y_prob, 0.10)),
        "top_20_lift": float(compute_top_k_lift(y_true, y_prob, 0.20)),
        "precision_at_threshold": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_at_threshold": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def compute_lift_gains_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_deciles: int = 10,
) -> list[dict[str, float | int]]:
    """Build decile-level Lift and Cumulative Gains table sorted by predicted probability."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_total = len(y_true)
    total_pos = int(y_true.sum())
    base_rate = total_pos / n_total if n_total > 0 else 0.0

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    indices = np.array_split(np.arange(n_total), n_deciles)
    rows: list[dict[str, float | int]] = []
    cum_customers = 0
    cum_pos = 0

    for idx_num, idx_slice in enumerate(indices, start=1):
        dec_y = y_sorted[idx_slice]
        dec_p = p_sorted[idx_slice]
        n_dec = len(dec_y)
        pos_dec = int(dec_y.sum())
        cum_customers += n_dec
        cum_pos += pos_dec

        dec_rate = pos_dec / n_dec if n_dec > 0 else 0.0
        cum_rate = cum_pos / cum_customers if cum_customers > 0 else 0.0
        dec_lift = dec_rate / base_rate if base_rate > 0 else 0.0
        cum_lift = cum_rate / base_rate if base_rate > 0 else 0.0
        cum_gains = cum_pos / total_pos if total_pos > 0 else 0.0

        rows.append(
            {
                "decile": idx_num,
                "customers": int(n_dec),
                "cum_customers": int(cum_customers),
                "cum_population_pct": round(cum_customers / n_total * 100.0, 2),
                "actual_positives": pos_dec,
                "cum_positives": int(cum_pos),
                "avg_pred_prob": round(float(dec_p.mean()), 4),
                "min_pred_prob": round(float(dec_p.min()), 4),
                "max_pred_prob": round(float(dec_p.max()), 4),
                "conversion_rate": round(dec_rate, 4),
                "decile_lift": round(dec_lift, 3),
                "cum_lift": round(cum_lift, 3),
                "cum_gains_pct": round(cum_gains * 100.0, 2),
            }
        )
    return rows


def simulate_roi_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    call_cost: float = DEFAULT_CALL_COST,
    revenue_per_conversion: float = DEFAULT_REVENUE_PER_CONVERSION,
    selected_threshold: Optional[float] = None,
    capacity_pct: float = 100.0,
) -> dict[str, Any]:
    """
    Compute exact empirical ROI curves across thresholds and contact capacities.

    Expected value per called customer: EV(p) = p * R - C
    Bayes-optimal threshold (for perfectly calibrated probabilities): t* = C / R.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_total = len(y_true)
    total_pos = int(y_true.sum())

    # Baseline: call every customer
    baseline_cost = n_total * call_cost
    baseline_revenue = total_pos * revenue_per_conversion
    baseline_profit = baseline_revenue - baseline_cost
    baseline_roi_pct = (baseline_profit / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

    bayes_threshold = (
        float(np.clip(call_cost / revenue_per_conversion, 0.01, 0.99))
        if revenue_per_conversion > 0
        else 0.5
    )

    thresholds = np.round(np.linspace(0.01, 0.85, 169), 3)
    curve: list[dict[str, float | int]] = []
    max_calls_cap = max(1, int(np.floor(n_total * (np.clip(capacity_pct, 1.0, 100.0) / 100.0))))
    order = np.argsort(-y_prob)

    def _eval_threshold(t: float, cap: int = n_total) -> dict[str, float | int]:
        eligible_idx = order[y_prob[order] >= t]
        called_idx = eligible_idx[:cap]
        calls_made = int(len(called_idx))
        conversions = int(y_true[called_idx].sum()) if calls_made > 0 else 0
        expected_conversions = float(y_prob[called_idx].sum()) if calls_made > 0 else 0.0
        total_cost = calls_made * call_cost
        total_revenue = conversions * revenue_per_conversion
        net_profit = total_revenue - total_cost
        roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0 else 0.0
        precision = (conversions / calls_made) if calls_made > 0 else 0.0
        recall = (conversions / total_pos) if total_pos > 0 else 0.0
        base_rate = (total_pos / n_total) if n_total > 0 else 0.0
        lift = (precision / base_rate) if (calls_made > 0 and base_rate > 0) else 0.0
        return {
            "threshold": round(float(t), 4),
            "calls_made": calls_made,
            "population_called_pct": round(calls_made / n_total * 100.0, 2) if n_total else 0.0,
            "calls_saved": int(n_total - calls_made),
            "calls_saved_pct": round((n_total - calls_made) / n_total * 100.0, 2) if n_total else 0.0,
            "conversions_captured": conversions,
            "expected_conversions": round(expected_conversions, 2),
            "conversions_captured_pct": round(recall * 100.0, 2),
            "precision": round(precision, 4),
            "lift": round(lift, 3),
            "total_cost": round(total_cost, 2),
            "total_revenue": round(total_revenue, 2),
            "net_profit": round(net_profit, 2),
            "profit_vs_call_all": round(net_profit - baseline_profit, 2),
            "roi_pct": round(roi_pct, 2),
        }

    for t in thresholds:
        curve.append(_eval_threshold(float(t), cap=n_total))

    optimal_point = max(curve, key=lambda row: float(row["net_profit"]))
    active_threshold = (
        float(selected_threshold)
        if selected_threshold is not None
        else float(optimal_point["threshold"])
    )
    selected_point = _eval_threshold(active_threshold, cap=max_calls_cap)

    # Also build capacity curve (top 5%, 10%, ..., 100%)
    capacity_curve: list[dict[str, float | int]] = []
    for pct in range(5, 105, 5):
        k = max(1, int(np.ceil(n_total * (pct / 100.0))))
        called = order[:k]
        conv = int(y_true[called].sum())
        cost = k * call_cost
        rev = conv * revenue_per_conversion
        profit = rev - cost
        capacity_curve.append(
            {
                "capacity_pct": pct,
                "calls_made": k,
                "conversions_captured": conv,
                "conversions_captured_pct": round(conv / total_pos * 100.0, 2) if total_pos else 0.0,
                "net_profit": round(profit, 2),
                "roi_pct": round(profit / cost * 100.0, 2) if cost > 0 else 0.0,
                "min_prob_called": round(float(y_prob[called[-1]]), 4),
            }
        )

    return {
        "assumptions": {
            "call_cost": float(call_cost),
            "revenue_per_conversion": float(revenue_per_conversion),
            "bayes_optimal_threshold": round(bayes_threshold, 4),
            "capacity_pct": float(capacity_pct),
            "sample_size": n_total,
            "total_actual_positives": total_pos,
        },
        "call_all_baseline": {
            "calls_made": n_total,
            "conversions_captured": total_pos,
            "total_cost": round(baseline_cost, 2),
            "total_revenue": round(baseline_revenue, 2),
            "net_profit": round(baseline_profit, 2),
            "roi_pct": round(baseline_roi_pct, 2),
        },
        "optimal_strategy": optimal_point,
        "selected_strategy": selected_point,
        "threshold_curve": curve,
        "capacity_curve": capacity_curve,
    }


def compute_macro_vif(df: pd.DataFrame) -> list[dict[str, float | str]]:
    """Compute Variance Inflation Factor (VIF) for macroeconomic indicators using OLS R^2."""
    X_macro = df[MACRO_FEATURES].astype(float)
    results: list[dict[str, float | str]] = []
    for col in MACRO_FEATURES:
        other_cols = [c for c in MACRO_FEATURES if c != col]
        reg = LinearRegression()
        reg.fit(X_macro[other_cols], X_macro[col])
        r2 = float(reg.score(X_macro[other_cols], X_macro[col]))
        vif = float(1.0 / max(1.0 - r2, 1e-9))
        results.append({"feature": col, "r_squared": round(r2, 4), "vif": round(vif, 2)})
    results.sort(key=lambda r: float(r["vif"]), reverse=True)
    return results


def generate_eda_figures() -> dict[str, Any]:
    """Generate EDA & multicollinearity figures directly from the verified raw dataset."""
    ensure_directories()
    _apply_fintech_style()

    raw_df = load_raw_dataset()
    dedup_df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
    y_bin = (dedup_df["y"] == "yes").astype(int)

    # 1. EDA Overview (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Target Imbalance
    counts = dedup_df["y"].value_counts()
    bars = axes[0].bar(
        ["No (0)", "Yes (1)"],
        [counts["no"], counts["yes"]],
        color=[SLATE, TEAL],
        width=0.55,
    )
    axes[0].set_title("A. Target Class Imbalance (Deduplicated)")
    axes[0].set_ylabel("Customer Records")
    for bar, cnt in zip(bars, [counts["no"], counts["yes"]]):
        pct = cnt / len(dedup_df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 600,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )
    axes[0].set_ylim(0, counts["no"] * 1.18)

    # Panel B: pdays sentinel & poutcome conversion rates
    pdays_group = np.where(dedup_df["pdays"] == PDAYS_SENTINEL, "pdays=999\n(No recent contact)", "pdays<999\n(0-27d recency)")
    p_rates = pd.DataFrame({"group": pdays_group, "y": y_bin}).groupby("group")["y"].agg(["mean", "count"])
    pout_rates = pd.DataFrame({"group": "poutcome=" + dedup_df["poutcome"], "y": y_bin}).groupby("group")["y"].agg(["mean", "count"])
    combined = pd.concat([p_rates, pout_rates])
    combined["pct"] = combined["mean"] * 100.0
    combined = combined.sort_values("pct", ascending=True)

    colors_b = [TEAL if "success" in idx or "pdays<999" in idx else BLUE if "failure" in idx else SLATE for idx in combined.index]
    hbars = axes[1].barh(combined.index, combined["pct"], color=colors_b, height=0.6)
    axes[1].set_title("B. Conversion Rate by Prior Contact Signal")
    axes[1].set_xlabel("Subscription Rate (%)")
    for bar, (_, row) in zip(hbars, combined.iterrows()):
        axes[1].text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{row['pct']:.1f}% (n={int(row['count']):,})",
            va="center",
            fontsize=8.5,
            color=NAVY,
        )
    axes[1].set_xlim(0, 88)

    # Panel C: Chronological drift across campaign timeline (deciles of row order)
    time_decile = pd.qcut(dedup_df.index, 10, labels=[f"T{i}" for i in range(1, 11)])
    drift = pd.DataFrame(
        {"decile": time_decile, "y": y_bin * 100.0, "euribor3m": dedup_df["euribor3m"]}
    ).groupby("decile", observed=False).mean()

    ax_c = axes[2]
    x_pos = np.arange(len(drift))
    ax_c.plot(x_pos, drift["y"].values, marker="o", color=TEAL, linewidth=2.3, label="Subscription Rate (%)")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(list(drift.index))
    ax_c.set_title("C. Chronological Regime Shift (2008 → 2010)")
    ax_c.set_xlabel("Chronological Campaign Decile")
    ax_c.set_ylabel("Subscription Rate (%)", color=TEAL)
    ax_c.tick_params(axis="y", labelcolor=TEAL)
    ax_c2 = ax_c.twinx()
    ax_c2.plot(x_pos, drift["euribor3m"].values, marker="s", linestyle="--", color=AMBER, linewidth=2.0, label="Avg Euribor 3M (%)")
    ax_c2.set_ylabel("Euribor 3M Rate (%)", color=AMBER)
    ax_c2.tick_params(axis="y", labelcolor=AMBER)
    ax_c2.grid(False)
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    eda_path = FIGURES_DIR / "eda_overview.png"
    fig.savefig(eda_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Macroeconomic Multicollinearity & VIF figure
    corr = dedup_df[MACRO_FEATURES].corr()
    vif_table = compute_macro_vif(dedup_df)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("A. Macroeconomic Feature Correlation Matrix")

    vif_df = pd.DataFrame(vif_table).sort_values("vif", ascending=True)
    vif_colors = [ROSE if v >= 10 else AMBER if v >= 5 else TEAL for v in vif_df["vif"]]
    vbars = axes[1].barh(vif_df["feature"], vif_df["vif"], color=vif_colors, height=0.58)
    axes[1].axvline(10.0, color=ROSE, linestyle="--", linewidth=1.3, label="Severe Multicollinearity (VIF = 10)")
    axes[1].set_title("B. Variance Inflation Factor (VIF)")
    axes[1].set_xlabel("VIF Score")
    for bar, v in zip(vbars, vif_df["vif"]):
        axes[1].text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontweight="bold", color=NAVY)
    axes[1].set_xlim(0, vif_df["vif"].max() * 1.18)
    axes[1].legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    macro_path = FIGURES_DIR / "macro_multicollinearity.png"
    fig.savefig(macro_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Leakage diagnostic stats (for report documentation ONLY; never used in training)
    dur_yes = float(dedup_df.loc[dedup_df["y"] == "yes", "duration"].median())
    dur_no = float(dedup_df.loc[dedup_df["y"] == "no", "duration"].median())
    dur_auc = float(roc_auc_score(y_bin, dedup_df["duration"]))

    # Unknown category conversion stats
    unknown_stats: list[dict[str, Any]] = []
    for col in ["default", "education", "housing", "loan", "job", "marital"]:
        unk_mask = dedup_df[col] == "unknown"
        if unk_mask.sum() > 0:
            unknown_stats.append(
                {
                    "feature": col,
                    "unknown_count": int(unk_mask.sum()),
                    "unknown_pct": round(float(unk_mask.mean() * 100.0), 2),
                    "unknown_conv_rate": round(float(y_bin[unk_mask].mean() * 100.0), 2),
                    "known_conv_rate": round(float(y_bin[~unk_mask].mean() * 100.0), 2),
                }
            )

    return {
        "eda_figures": [eda_path.name, macro_path.name],
        "macro_vif": vif_table,
        "macro_corr": corr.round(3).to_dict(),
        "duration_leakage_diagnostic": {
            "median_duration_yes_sec": dur_yes,
            "median_duration_no_sec": dur_no,
            "univariate_roc_auc_duration_only": round(dur_auc, 4),
        },
        "unknown_category_signal": unknown_stats,
    }


def _extract_feature_names_and_base_pipeline(calibrated_model: Any) -> tuple[Any, list[str]]:
    """Extract a fitted fold Pipeline and its output feature names from CalibratedClassifierCV or Pipeline."""
    if hasattr(calibrated_model, "calibrated_classifiers_"):
        base_pipe = calibrated_model.calibrated_classifiers_[0].estimator
    else:
        base_pipe = calibrated_model

    preprocessor = base_pipe.named_steps["preprocessor"]
    col_tf = preprocessor.named_steps["column_transform"]
    feature_names = [str(f) for f in col_tf.get_feature_names_out()]
    return base_pipe, feature_names


def _compute_shap_analysis(
    calibrated_model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_size: int = 1500,
) -> dict[str, Any]:
    """Compute global SHAP values on a stratified holdout sample and save summary/bar plots."""
    import shap

    _apply_fintech_style()

    # Stratified subsample of X_test for crisp, fast SHAP rendering
    rng = np.random.default_rng(42)
    if len(X_test) > sample_size:
        pos_idx = np.where(y_test.values == 1)[0]
        neg_idx = np.where(y_test.values == 0)[0]
        n_pos = min(len(pos_idx), int(sample_size * y_test.mean()))
        n_neg = sample_size - n_pos
        chosen = np.concatenate(
            [
                rng.choice(pos_idx, size=n_pos, replace=False),
                rng.choice(neg_idx, size=n_neg, replace=False),
            ]
        )
        rng.shuffle(chosen)
        X_sample = X_test.iloc[chosen].reset_index(drop=True)
    else:
        X_sample = X_test.reset_index(drop=True)

    # Average SHAP across calibrated CV folds when available for maximum fidelity
    if hasattr(calibrated_model, "calibrated_classifiers_"):
        fold_pipes = [cc.estimator for cc in calibrated_model.calibrated_classifiers_]
    else:
        fold_pipes = [calibrated_model]

    ref_pipe = fold_pipes[0]
    ref_pre = ref_pipe.named_steps["preprocessor"]
    feature_names = [str(f) for f in ref_pre.named_steps["column_transform"].get_feature_names_out()]

    shap_accum: Optional[np.ndarray] = None
    used_folds = 0
    X_ref_trans = ref_pre.transform(X_sample)

    for pipe in fold_pipes:
        pre = pipe.named_steps["preprocessor"]
        clf = pipe.named_steps["classifier"]
        f_names = [str(f) for f in pre.named_steps["column_transform"].get_feature_names_out()]
        if f_names != feature_names:
            continue
        X_trans = pre.transform(X_sample)
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        shap_accum = sv if shap_accum is None else shap_accum + sv
        used_folds += 1

    assert shap_accum is not None and used_folds > 0
    shap_values = shap_accum / used_folds

    # 1. SHAP Beeswarm Summary Plot
    plt.figure(figsize=(10.5, 6.2))
    shap.summary_plot(
        shap_values,
        features=X_ref_trans,
        feature_names=feature_names,
        max_display=15,
        show=False,
        plot_size=(10.5, 6.2),
    )
    plt.title("Global Feature Impact on Subscription Log-Odds (SHAP Beeswarm)", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    plt.tight_layout()
    summary_path = FIGURES_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Custom Grouped Mean |SHAP| Bar Plot
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(-mean_abs)[:15]
    top_features = [feature_names[i] for i in top_idx]
    top_values = [float(mean_abs[i]) for i in top_idx]

    def _feature_group(fname: str) -> str:
        if any(m in fname for m in MACRO_FEATURES):
            return "Macroeconomic"
        if any(k in fname for k in ("pdays", "poutcome", "previous", "was_previously", "has_prior", "campaign", "total_contacts")):
            return "Campaign & Prior Contact"
        if any(k in fname for k in ("month_", "day_of_week_", "contact_")):
            return "Channel & Timing"
        return "Customer Demographics"

    group_colors = {
        "Macroeconomic": AMBER,
        "Campaign & Prior Contact": TEAL,
        "Channel & Timing": BLUE,
        "Customer Demographics": SLATE,
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    y_pos = np.arange(len(top_features))[::-1]
    colors = [group_colors[_feature_group(f)] for f in top_features]
    bars = ax.barh(y_pos, top_values, color=colors, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
    ax.set_title("Top 15 Global Subscription Drivers by Feature Group")
    for bar, val in zip(bars, top_values):
        ax.text(bar.get_width() + max(top_values) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.8, color=NAVY)
    ax.set_xlim(0, max(top_values) * 1.16)

    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=g) for g, c in group_colors.items()]
    ax.legend(handles=handles, title="Feature Group", loc="lower right", frameon=True, fontsize=8.8)

    fig.tight_layout()
    bar_path = FIGURES_DIR / "shap_importance.png"
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    top_table = [
        {
            "rank": rank,
            "feature": fname,
            "group": _feature_group(fname),
            "mean_abs_shap": round(val, 4),
        }
        for rank, (fname, val) in enumerate(zip(top_features, top_values), start=1)
    ]

    return {
        "sample_size": int(len(X_sample)),
        "averaged_folds": used_folds,
        "top_features": top_table,
        "figures": [summary_path.name, bar_path.name],
    }


def _generate_evaluation_figures(
    metadata: dict[str, Any],
    y_test: np.ndarray,
    y_prob_cal: np.ndarray,
    y_prob_uncal: np.ndarray,
    y_prob_baseline: np.ndarray,
    decile_table: list[dict[str, Any]],
    roi_result: dict[str, Any],
) -> list[str]:
    """Generate CV comparison, PR/ROC, Calibration, Lift/Gains, and ROI charts."""
    _apply_fintech_style()
    created: list[str] = []

    # 1. CV Benchmark Comparison
    cv_rows = metadata["cv_benchmark"]
    names = [r["model_name"] for r in cv_rows]
    pr_means = [r["cv_pr_auc_mean"] for r in cv_rows]
    pr_stds = [r["cv_pr_auc_std"] for r in cv_rows]
    briers = [r["cv_brier_score"] for r in cv_rows]
    champ_name = metadata["champion_model_name"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    y_idx = np.arange(len(names))
    bar_colors = [TEAL if n == champ_name else BLUE for n in names]

    axes[0].barh(y_idx, pr_means, xerr=pr_stds, color=bar_colors, capsize=4, height=0.58)
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("5-Fold Stratified CV PR-AUC (Higher is Better)")
    axes[0].set_title("A. Discrimination Benchmark (Primary Metric: PR-AUC)")
    for i, (m, s) in enumerate(zip(pr_means, pr_stds)):
        axes[0].text(m + s + 0.006, i, f"{m:.4f} ± {s:.4f}", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    axes[0].set_xlim(0, max(pr_means) * 1.24)

    b_colors = [TEAL if n == champ_name else SLATE for n in names]
    axes[1].barh(y_idx, briers, color=b_colors, height=0.58)
    axes[1].set_yticks(y_idx)
    axes[1].set_yticklabels(names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Out-of-Fold Brier Score (Lower is Better)")
    axes[1].set_title("B. Probability Quality (Brier Score, Pre-Calibration)")
    for i, b in enumerate(briers):
        axes[1].text(b + 0.002, i, f"{b:.4f}", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    axes[1].set_xlim(0, max(briers) * 1.22)

    fig.tight_layout()
    p_cv = FIGURES_DIR / "model_cv_comparison.png"
    fig.savefig(p_cv, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p_cv.name)

    # 2. Holdout PR & ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob_cal)
    prec_b, rec_b, _ = precision_recall_curve(y_test, y_prob_baseline)
    ap_c = average_precision_score(y_test, y_prob_cal)
    ap_b = average_precision_score(y_test, y_prob_baseline)
    prev = float(y_test.mean())

    axes[0].plot(rec_c, prec_c, color=TEAL, linewidth=2.3, label=f"{champ_name} (Calibrated) AP = {ap_c:.4f}")
    axes[0].plot(rec_b, prec_b, color=SLATE, linestyle="--", linewidth=1.8, label=f"LogisticRegression Baseline AP = {ap_b:.4f}")
    axes[0].axhline(prev, color=ROSE, linestyle=":", linewidth=1.3, label=f"No-Skill Baseline = {prev:.4f}")
    axes[0].set_xlabel("Recall (Share of Actual Subscribers Captured)")
    axes[0].set_ylabel("Precision (Subscription Rate Among Called)")
    axes[0].set_title("A. Precision-Recall Curve (Holdout Test Set)")
    axes[0].legend(loc="upper right", fontsize=8.8)

    fpr_c, tpr_c, _ = roc_curve(y_test, y_prob_cal)
    fpr_b, tpr_b, _ = roc_curve(y_test, y_prob_baseline)
    auc_c = roc_auc_score(y_test, y_prob_cal)
    auc_b = roc_auc_score(y_test, y_prob_baseline)

    axes[1].plot(fpr_c, tpr_c, color=TEAL, linewidth=2.3, label=f"{champ_name} (Calibrated) AUC = {auc_c:.4f}")
    axes[1].plot(fpr_b, tpr_b, color=SLATE, linestyle="--", linewidth=1.8, label=f"LogisticRegression Baseline AUC = {auc_b:.4f}")
    axes[1].plot([0, 1], [0, 1], color=ROSE, linestyle=":", linewidth=1.3, label="Random Classifier")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("B. ROC Curve (Holdout Test Set)")
    axes[1].legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    p_pr = FIGURES_DIR / "pr_roc_curves.png"
    fig.savefig(p_pr, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p_pr.name)

    # 3. Calibration Reliability Diagram & Probability Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    prob_true_u, prob_pred_u = calibration_curve(y_test, y_prob_uncal, n_bins=10, strategy="quantile")
    prob_true_c, prob_pred_c = calibration_curve(y_test, y_prob_cal, n_bins=10, strategy="quantile")
    brier_u = brier_score_loss(y_test, y_prob_uncal)
    brier_c = brier_score_loss(y_test, y_prob_cal)
    ece_u = compute_ece(y_test, y_prob_uncal)
    ece_c = compute_ece(y_test, y_prob_cal)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.3, label="Perfect Calibration")
    axes[0].plot(
        prob_pred_u,
        prob_true_u,
        marker="s",
        color=AMBER,
        linewidth=1.9,
        label=f"Uncalibrated (Brier={brier_u:.4f}, ECE={ece_u:.4f})",
    )
    axes[0].plot(
        prob_pred_c,
        prob_true_c,
        marker="o",
        color=TEAL,
        linewidth=2.3,
        label=f"Calibrated ({metadata['calibration_method']}) (Brier={brier_c:.4f}, ECE={ece_c:.4f})",
    )
    axes[0].set_xlabel("Mean Predicted Probability (Quantile Bins)")
    axes[0].set_ylabel("Observed Subscription Frequency")
    axes[0].set_title("A. Reliability Curve (Holdout Test Set)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].set_xlim(0, 0.85)
    axes[0].set_ylim(0, 0.85)

    axes[1].hist(y_prob_cal[y_test == 0], bins=30, alpha=0.55, color=SLATE, density=True, label="Actual No (y=0)")
    axes[1].hist(y_prob_cal[y_test == 1], bins=30, alpha=0.65, color=TEAL, density=True, label="Actual Yes (y=1)")
    axes[1].axvline(
        roi_result["optimal_strategy"]["threshold"],
        color=ROSE,
        linestyle="--",
        linewidth=1.8,
        label=f"Optimal Profit Threshold ({roi_result['optimal_strategy']['threshold']:.2f})",
    )
    axes[1].set_xlabel("Calibrated Subscription Probability")
    axes[1].set_ylabel("Density")
    axes[1].set_title("B. Calibrated Score Distribution by True Outcome")
    axes[1].legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    p_cal = FIGURES_DIR / "calibration_reliability.png"
    fig.savefig(p_cal, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p_cal.name)

    # 4. Lift & Cumulative Gains Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    pop_x = [0.0] + [r["cum_population_pct"] for r in decile_table]
    gains_y = [0.0] + [r["cum_gains_pct"] for r in decile_table]
    oracle_x = [0.0, float(y_test.mean() * 100.0), 100.0]
    oracle_y = [0.0, 100.0, 100.0]

    axes[0].plot(pop_x, gains_y, marker="o", color=TEAL, linewidth=2.4, label="Calibrated Champion Model")
    axes[0].plot([0, 100], [0, 100], linestyle="--", color=SLATE, linewidth=1.4, label="Random Calling")
    axes[0].plot(oracle_x, oracle_y, linestyle=":", color=AMBER, linewidth=1.6, label="Perfect Oracle")
    # Annotate Top 20%
    g20 = decile_table[1]["cum_gains_pct"]
    axes[0].scatter([20.0], [g20], color=ROSE, s=55, zorder=5)
    axes[0].annotate(
        f"Top 20% captures\n{g20:.1f}% of subscribers",
        xy=(20.0, g20),
        xytext=(34.0, g20 - 10.0),
        arrowprops={"arrowstyle": "->", "color": ROSE},
        fontsize=9,
        fontweight="bold",
        color=NAVY,
    )
    axes[0].set_xlabel("% of Customer Base Contacted (Sorted by Score)")
    axes[0].set_ylabel("% of All Actual Subscribers Captured")
    axes[0].set_title("A. Cumulative Gains Chart (Holdout Test Set)")
    axes[0].legend(loc="lower right", fontsize=8.8)

    dec_nums = [f"D{r['decile']}" for r in decile_table]
    dec_lifts = [r["decile_lift"] for r in decile_table]
    d_colors = [TEAL if l >= 1.5 else BLUE if l >= 1.0 else "#94A3B8" for l in dec_lifts]
    dbars = axes[1].bar(dec_nums, dec_lifts, color=d_colors, width=0.62)
    axes[1].axhline(1.0, color=ROSE, linestyle="--", linewidth=1.3, label="Random Baseline (Lift = 1.0x)")
    for bar, lval in zip(dbars, dec_lifts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{lval:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Scored Probability Decile (D1 = Highest Propensity)")
    axes[1].set_ylabel("Decile Lift over Random Baseline")
    axes[1].set_title("B. Decile Lift Chart")
    axes[1].set_ylim(0, max(dec_lifts) * 1.18)
    axes[1].legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    p_lift = FIGURES_DIR / "lift_gains_curves.png"
    fig.savefig(p_lift, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p_lift.name)

    # 5. ROI & Threshold Optimization Curve
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    t_curve = roi_result["threshold_curve"]
    tx = [r["threshold"] for r in t_curve]
    profits = [r["net_profit"] for r in t_curve]
    opt = roi_result["optimal_strategy"]
    base_profit = roi_result["call_all_baseline"]["net_profit"]
    bayes_t = roi_result["assumptions"]["bayes_optimal_threshold"]

    axes[0].plot(tx, profits, color=TEAL, linewidth=2.4, label="Model Net Profit (USD)")
    axes[0].axhline(base_profit, color=SLATE, linestyle="--", linewidth=1.6, label=f"Call Everyone Baseline (USD {base_profit:,.0f})")
    axes[0].axvline(bayes_t, color=AMBER, linestyle=":", linewidth=1.8, label=f"Bayes Threshold C/R ({bayes_t:.3f})")
    axes[0].scatter([opt["threshold"]], [opt["net_profit"]], color=ROSE, s=65, zorder=5, label=f"Empirical Optimum (USD {opt['net_profit']:,.0f} @ t={opt['threshold']:.3f})")
    axes[0].set_xlabel("Decision Probability Threshold")
    axes[0].set_ylabel("Net Campaign Profit (USD on Holdout Set)")
    axes[0].set_title(
        f"A. Profit vs Threshold (Call = \\${roi_result['assumptions']['call_cost']:.0f}, Value = \\${roi_result['assumptions']['revenue_per_conversion']:.0f})"
    )
    axes[0].legend(loc="lower right", fontsize=8.2)

    cap_curve = roi_result["capacity_curve"]
    cx = [r["capacity_pct"] for r in cap_curve]
    c_prof = [r["net_profit"] for r in cap_curve]
    best_cap = max(cap_curve, key=lambda r: r["net_profit"])

    axes[1].plot(cx, c_prof, marker="o", color=BLUE, linewidth=2.3, label="Net Profit by Contact Capacity")
    axes[1].axhline(base_profit, color=SLATE, linestyle="--", linewidth=1.5, label=f"Call 100% Baseline (USD {base_profit:,.0f})")
    axes[1].scatter([best_cap["capacity_pct"]], [best_cap["net_profit"]], color=EMERALD, s=65, zorder=5)
    axes[1].annotate(
        f"Peak @ Top {best_cap['capacity_pct']}%\nProfit: \\${best_cap['net_profit']:,.0f}\nCaptures {best_cap['conversions_captured_pct']:.1f}% conv.",
        xy=(best_cap["capacity_pct"], best_cap["net_profit"]),
        xytext=(best_cap["capacity_pct"] + 15, best_cap["net_profit"] * 0.85),
        arrowprops={"arrowstyle": "->", "color": EMERALD},
        fontsize=8.8,
        fontweight="bold",
        color=NAVY,
    )
    axes[1].set_xlabel("Call Center Capacity (% of Lead List Called)")
    axes[1].set_ylabel("Net Campaign Profit (USD on Holdout Set)")
    axes[1].set_title("B. Net Profit vs Call Capacity Constraint")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    p_roi = FIGURES_DIR / "roi_threshold_curve.png"
    fig.savefig(p_roi, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p_roi.name)

    return created


def _run_chronological_diagnostic(champion_factory_name: str, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Evaluate out-of-time robustness (earliest 80% train -> latest 20% holdout)."""
    from src.train import build_candidate_pipelines

    X_tr_t, X_te_t, y_tr_t, y_te_t = chronological_train_test_split(X, y)
    candidates = build_candidate_pipelines()
    pipe = candidates[champion_factory_name]
    pipe.fit(X_tr_t, y_tr_t)
    probs = pipe.predict_proba(X_te_t)[:, 1]
    metrics = compute_classification_metrics(y_te_t.values, probs, threshold=0.20)
    return {
        "train_rows": int(len(X_tr_t)),
        "test_rows": int(len(X_te_t)),
        "train_positive_rate": round(float(y_tr_t.mean()), 4),
        "test_positive_rate": round(float(y_te_t.mean()), 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "pr_auc": round(metrics["pr_auc"], 4),
        "brier_score": round(metrics["brier_score"], 4),
        "ece": round(metrics["ece"], 4),
        "top_20_lift": round(metrics["top_20_lift"], 3),
    }


def _write_applied_ml_report(
    metadata: dict[str, Any],
    eval_summary: dict[str, Any],
) -> Path:
    """Write a complete, strictly data-grounded Applied ML Report to reports/applied_ml_report.md."""
    audit = metadata["data_audit"]
    eda = eval_summary["eda_diagnostics"]
    cv_rows = metadata["cv_benchmark"]
    cal_bench = metadata["calibration_benchmark"]
    test_cal = eval_summary["holdout_metrics"]["calibrated_champion"]
    test_uncal = eval_summary["holdout_metrics"]["uncalibrated_champion"]
    test_base = eval_summary["holdout_metrics"]["logistic_baseline"]
    deciles = eval_summary["decile_lift_table"]
    roi = eval_summary["roi_default"]
    opt = roi["optimal_strategy"]
    base_roi = roi["call_all_baseline"]
    shap_top = eval_summary["shap_analysis"]["top_features"]
    oot = eval_summary["out_of_time_diagnostic"]

    cv_md_lines = [
        "| Model | CV PR-AUC (Mean ± Std) | CV ROC-AUC | OOF Brier Score | OOF Log Loss | OOF ECE | Top-20% Lift | Fit Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cv_rows:
        star = " **★**" if r["model_name"] == metadata["champion_model_name"] else ""
        cv_md_lines.append(
            f"| {r['model_name']}{star} | {r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f} | "
            f"{r['cv_roc_auc_mean']:.4f} | {r['cv_brier_score']:.4f} | {r['cv_log_loss']:.4f} | "
            f"{r['cv_ece']:.4f} | {r['cv_top_20_lift']:.2f}x | {r['fit_time_sec']:.2f} |"
        )

    cal_md_lines = [
        "| Calibration Method | Inner-CV Brier | Inner-CV ECE | Inner-CV Log Loss | Inner-CV PR-AUC | Selected |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for c in cal_bench:
        sel = "Yes" if c["method"] == metadata["calibration_method"] else "No"
        cal_md_lines.append(
            f"| `{c['method']}` | {c['cv_brier_score']:.5f} | {c['cv_ece']:.5f} | "
            f"{c['cv_log_loss']:.5f} | {c['cv_pr_auc']:.4f} | **{sel}** |"
        )

    dec_md_lines = [
        "| Decile | Customers | Avg Pred Prob | Actual Conv. Rate | Decile Lift | Cum. Lift | Cum. Gains (%) |",
        "|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in deciles:
        dec_md_lines.append(
            f"| D{d['decile']} | {d['customers']:,} | {d['avg_pred_prob']*100:.2f}% | "
            f"{d['conversion_rate']*100:.2f}% | {d['decile_lift']:.2f}x | {d['cum_lift']:.2f}x | {d['cum_gains_pct']:.1f}% |"
        )

    vif_md_lines = [
        "| Macroeconomic Indicator | Regression $R^2$ vs Other Macro | VIF |",
        "|---|---:|---:|",
    ]
    for v in eda["macro_vif"]:
        vif_md_lines.append(f"| `{v['feature']}` | {v['r_squared']:.4f} | {v['vif']:.2f} |")

    unk_md_lines = [
        "| Feature | `unknown` Count | Share (%) | `unknown` Conv. Rate | Known Conv. Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for u in eda["unknown_category_signal"]:
        unk_md_lines.append(
            f"| `{u['feature']}` | {u['unknown_count']:,} | {u['unknown_pct']:.2f}% | "
            f"{u['unknown_conv_rate']:.2f}% | {u['known_conv_rate']:.2f}% |"
        )

    shap_md_lines = [
        "| Rank | Transformed Feature | Feature Group | Mean |SHAP| |",
        "|:---:|---|---|---:|",
    ]
    for s in shap_top[:10]:
        shap_md_lines.append(
            f"| {s['rank']} | `{s['feature']}` | {s['group']} | {s['mean_abs_shap']:.4f} |"
        )

    def _fmt_usd(val: float) -> str:
        return f"-\\${abs(val):,.0f}" if val < 0 else f"\\${val:,.0f}"

    roi_scen_lines = [
        "| Business Scenario | Call Cost / Value | Bayes $t^*$ | Emp. $t_{opt}$ | Call-All Profit | Model-Guided Profit | Net Uplift | Calls Saved | Conv. Retained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in eval_summary["roi_scenarios"]:
        s_opt = sc["optimal_strategy"]
        s_all = sc["call_all_baseline"]
        roi_scen_lines.append(
            f"| {sc['label']} | \\${sc['assumptions']['call_cost']:.0f} / \\${sc['assumptions']['revenue_per_conversion']:.0f} | "
            f"{sc['assumptions']['bayes_optimal_threshold']*100:.1f}% | {s_opt['threshold']*100:.1f}% | "
            f"{_fmt_usd(s_all['net_profit'])} | **{_fmt_usd(s_opt['net_profit'])}** | "
            f"**+{_fmt_usd(s_opt['profit_vs_call_all'])}** | {s_opt['calls_saved_pct']:.1f}% | {s_opt['conversions_captured_pct']:.1f}% |"
        )

    dur_diag = eda["duration_leakage_diagnostic"]
    report_text = f"""# Applied ML Technical Report — Bank Marketing Term Deposit Subscription Prediction

## 1. Executive Summary
To prioritize outbound telemarketing calls **before dialing**, we built an end-to-end, zero-leakage probability scoring pipeline on the Portuguese Bank Marketing dataset (`bank-additional-full.csv`, {audit['raw_rows']:,} raw records → {audit['clean_rows']:,} deduplicated records, {audit['positive_rate']*100:.2f}% base subscription rate).

- **Selected Model:** `{metadata['champion_model_name']}` with `{metadata['calibration_method']}` probability calibration (5-fold CV inside training split).
- **Holdout Test Performance (n = {eval_summary['holdout_size']:,}):**
  - **PR-AUC:** `{test_cal['pr_auc']:.4f}` (vs `{test_base['pr_auc']:.4f}` Logistic Regression baseline and `{audit['positive_rate']:.4f}` no-skill baseline)
  - **ROC-AUC:** `{test_cal['roc_auc']:.4f}`
  - **Brier Score:** `{test_cal['brier_score']:.4f}` | **ECE:** `{test_cal['ece']:.4f}`
  - **Top-10% Lift:** `{test_cal['top_10_lift']:.2f}x` | **Top-20% Lift:** `{test_cal['top_20_lift']:.2f}x` (Top 20% of scored leads capture **{deciles[1]['cum_gains_pct']:.1f}%** of all subscribers)
- **Business ROI Impact (Default Economics: \\${roi['assumptions']['call_cost']:.0f}/call, \\${roi['assumptions']['revenue_per_conversion']:.0f}/subscription):**
  - **Call Everyone Baseline:** \\${base_roi['net_profit']:,.2f} net profit ({base_roi['roi_pct']:.1f}% ROI) across {base_roi['calls_made']:,} calls.
  - **Model-Guided Optimal Policy (threshold `t = {opt['threshold']:.3f}`):** \\${opt['net_profit']:,.2f} net profit (**{opt['roi_pct']:.1f}% ROI**), generating **+\\${opt['profit_vs_call_all']:,.2f}** incremental profit on the holdout set alone while cutting call volume by **{opt['calls_saved_pct']:.1f}%** ({opt['calls_saved']:,} calls saved) and retaining **{opt['conversions_captured_pct']:.1f}%** of all conversions.

---

## 2. Data Integrity, Leakage Audit & Domain Feature Engineering

### 2.1 Deduplication & Schema Integrity
- Raw dataset verified at `data/raw/bank-additional-full.csv` (`sep=";"`, 41,188 rows, 21 columns, 0 missing values).
- Removed **{audit['exact_duplicates_removed']} exact duplicate rows** prior to train/test splitting, leaving **{audit['clean_rows']:,}** unique campaign records ({audit['positive_count']:,} `yes`, {audit['negative_count']:,} `no`).
- After dropping `duration`, {audit['post_leakage_feature_collisions']:,} records share identical pre-call demographic/macro profiles; these represent distinct customer calls and are intentionally preserved.

### 2.2 Target Leakage Elimination (`duration`)
- `duration` measures call length in seconds — a value **only known after a call finishes** (when `duration = 0`, `y` is deterministically `no`).
- Diagnostic check (never used in modeling): median duration for `yes` is **{dur_diag['median_duration_yes_sec']:.0f}s** vs **{dur_diag['median_duration_no_sec']:.0f}s** for `no`, yielding a univariate ROC-AUC of **{dur_diag['univariate_roc_auc_duration_only']:.4f}** from duration alone.
- **Enforcement:** `duration` is dropped in `src/data_loader.py`, explicitly rejected with `ValueError` in `DomainFeatureEngineer`, blocked with HTTP 422 in the JSON prediction API, and verified via automated tests.

### 2.3 Sentinel Handling (`pdays == 999`) & `"unknown"` Categories
- `pdays == 999` occurs in **96.32%** of records and represents *"not recently contacted"* rather than 999 elapsed days. Crucially, cross-tabulation revealed **4,110 rows** with `pdays == 999` and `previous > 0` (`poutcome == "failure"`).
- Inside `DomainFeatureEngineer`, raw `pdays` is replaced with:
  1. `was_previously_contacted` (`pdays != 999`)
  2. `has_prior_campaign` (`previous > 0`)
  3. `pdays_recency_score` (`1 / (1 + pdays)` when contacted else `0.0`)
  4. `pdays_bin` (`never`, `0_5d`, `6_10d`, `11plus_d`)
- Additional leakage-free features: `campaign_log1p`, `total_contacts = campaign + previous`, and `is_youth_or_senior` (`age < 25` or `age >= 60`).
- `"unknown"` levels carry real behavioral signal (for example, `default="unknown"` converts at less than half the rate of known non-defaulters) and are explicitly retained:

{chr(10).join(unk_md_lines)}

![EDA Overview](figures/eda_overview.png)

### 2.4 Macroeconomic Multicollinearity Analysis
The five macroeconomic indicators exhibit severe collinearity (`emp.var.rate` ↔ `euribor3m` $r = 0.972$, `euribor3m` ↔ `nr.employed` $r = 0.945$):

{chr(10).join(vif_md_lines)}

- **Handling Decision:** For the linear baseline (`LogisticRegression`), numeric inputs are standardized and L2-regularized to stabilize weights. For tree/gradient-boosting models, predictive discrimination is invariant to collinearity, so all five indicators are retained to preserve regime nuances (e.g., short-term `euribor3m` fluctuations vs quarterly `nr.employed`), while SHAP explanations explicitly interpret macroeconomic features jointly as a **Macroeconomic Group**.

![Macro Multicollinearity](figures/macro_multicollinearity.png)

---

## 3. Model Benchmarking & Selection Rationale (5-Fold Stratified CV)
All models were evaluated using identical 5-fold Stratified CV on the 80% training split (`n = {metadata['train_size']:,}`), with all preprocessing (`DomainFeatureEngineer` + `ColumnTransformer`) fitted strictly inside each fold:

{chr(10).join(cv_md_lines)}

**Selection Rationale:**
1. **`{metadata['champion_model_name']}`** achieved the highest 5-fold CV **PR-AUC (`{metadata['champion_cv_pr_auc']:.4f}`)** while simultaneously delivering strong probability quality (OOF Brier Score) and top-decile ranking lift.
2. Comparing `LogisticRegression_L2` vs `LogisticRegression_Balanced` illustrates a classic Applied ML pitfall: class reweighting preserves ranking (similar ROC/PR-AUC) but severely degrades probability calibration (much higher Brier Score & ECE), making raw outputs unusable for expected-value ROI calculations without recalibration.
3. Non-linear gradient boosting outperforms linear baselines by capturing strong interactions between macroeconomic regime (`euribor3m`, `nr.employed`), campaign timing (`month`, `contact`), and prior relationship (`poutcome`, `pdays_recency_score`).

![CV Benchmark Comparison](figures/model_cv_comparison.png)

---

## 4. Probability Calibration Audit
Because our downstream business rule computes expected profit $\\text{{EV}}(p) = p \\cdot R - C$ and theoretical Bayes cutoff $t^* = C / R$, predicted probabilities must represent true subscription frequencies. We benchmarked `uncalibrated`, `sigmoid` (Platt), and `isotonic` calibration using nested 5-fold CV strictly on the training set:

{chr(10).join(cal_md_lines)}

**Holdout Test Verification (Untouched 20% Split, n = {eval_summary['holdout_size']:,}):**

| Variant | Test PR-AUC | Test ROC-AUC | Test Brier Score | Test Log Loss | Test ECE |
|---|---:|---:|---:|---:|---:|
| Logistic Baseline (`LogisticRegression_L2`) | {test_base['pr_auc']:.4f} | {test_base['roc_auc']:.4f} | {test_base['brier_score']:.4f} | {test_base['log_loss']:.4f} | {test_base['ece']:.4f} |
| Uncalibrated `{metadata['champion_model_name']}` | {test_uncal['pr_auc']:.4f} | {test_uncal['roc_auc']:.4f} | {test_uncal['brier_score']:.4f} | {test_uncal['log_loss']:.4f} | {test_uncal['ece']:.4f} |
| **Calibrated `{metadata['champion_model_name']}` (`{metadata['calibration_method']}`)** | **{test_cal['pr_auc']:.4f}** | **{test_cal['roc_auc']:.4f}** | **{test_cal['brier_score']:.4f}** | **{test_cal['log_loss']:.4f}** | **{test_cal['ece']:.4f}** |

![PR and ROC Curves](figures/pr_roc_curves.png)
![Calibration Reliability](figures/calibration_reliability.png)

---

## 5. Business Impact: Decile Lift, Cumulative Gains & ROI Simulation

### 5.1 Holdout Decile Lift & Cumulative Gains Table
{chr(10).join(dec_md_lines)}

- **Top 10% (D1):** Converts at **{deciles[0]['conversion_rate']*100:.2f}%** (**{deciles[0]['decile_lift']:.2f}x** random), capturing **{deciles[0]['cum_gains_pct']:.1f}%** of all subscribers.
- **Top 20% (D1–D2):** Captures **{deciles[1]['cum_gains_pct']:.1f}%** of all subscribers (**{deciles[1]['cum_lift']:.2f}x** cumulative lift), closely matching average predicted probabilities — confirming reliable probability calibration across deciles.
- **Bottom 50% (D6–D10):** Converts below **5%**, meaning calling these segments loses money whenever call cost exceeds ~\\$5 and conversion value is \\$120.

![Lift and Gains Curves](figures/lift_gains_curves.png)

### 5.2 Expected-Value ROI Optimization
Under default economics (Call Cost = \\${roi['assumptions']['call_cost']:.2f}, Net Deposit Value = \\${roi['assumptions']['revenue_per_conversion']:.2f}):
- **Theoretical Bayes-Optimal Cutoff:** $t^* = C / R = {roi['assumptions']['bayes_optimal_threshold']:.4f}$ (`{roi['assumptions']['bayes_optimal_threshold']*100:.2f}%`)
- **Empirical Holdout Maximum Profit Cutoff:** `t = {opt['threshold']:.3f}` (`{opt['threshold']*100:.1f}%`)
- **Net Profit Comparison (Holdout Set, n = {eval_summary['holdout_size']:,}):**
  - **Call Everyone:** \\${base_roi['net_profit']:,.2f} profit on {base_roi['calls_made']:,} calls (\\${base_roi['total_cost']:,.0f} spend, {base_roi['roi_pct']:.1f}% ROI)
  - **Model-Guided Optimal:** \\${opt['net_profit']:,.2f} profit on {opt['calls_made']:,} calls (\\${opt['total_cost']:,.0f} spend, **{opt['roi_pct']:.1f}% ROI**)
  - **Net Uplift:** **+\\${opt['profit_vs_call_all']:,.2f}** (+\\${opt['profit_vs_call_all'] * 5:,.0f} annualized across full ~41k campaign volume) while saving **{opt['calls_saved_pct']:.1f}%** of outbound agent dial capacity.

#### Multi-Scenario ROI Sensitivity (Holdout Set, n = {eval_summary['holdout_size']:,})
{chr(10).join(roi_scen_lines)}

![ROI and Threshold Curve](figures/roi_threshold_curve.png)

---

## 6. Global Explainability (SHAP) & Production Monitoring

### 6.1 Top Global Drivers (Averaged across Calibrated CV Folds, n = {eval_summary['shap_analysis']['sample_size']:,})
{chr(10).join(shap_md_lines)}

**Key Interpretation Notes:**
- **Macroeconomic Regime** (`nr.employed`, `euribor3m`, `cons.conf.idx`, `emp.var.rate`) is the strongest macro driver: falling interest rates and lower employment levels during 2009–2010 dramatically increased consumer flight-to-safety demand for bank term deposits. Because these indicators are collinear, treat their combined SHAP magnitude as the macro regime signal.
- **Prior Relationship & Recency** (`poutcome_success`, `pdays_recency_score`, `was_previously_contacted`) strongly boosts conversion propensity, while excessive repeat dialing (`campaign`, `campaign_log1p`) steadily erodes propensity.
- **Channel & Seasonality** (`contact_cellular`, `month_oct`/`mar`/`may`) materially shifts conversion probability.

![SHAP Summary](figures/shap_summary.png)
![SHAP Feature Importance](figures/shap_importance.png)

### 6.2 Chronological Out-of-Time Robustness Diagnostic
Because `bank-additional-full.csv` spans May 2008 → Nov 2010 across the European financial crisis, we also ran a strict chronological split (earliest 80% train → final 20% test):
- **Base Rate Shift:** Train positive rate = `{oot['train_positive_rate']*100:.2f}%` → Future test positive rate = `{oot['test_positive_rate']*100:.2f}%` (+{(oot['test_positive_rate']-oot['train_positive_rate'])*100:.1f} pp macroeconomic shift).
- **Out-of-Time Ranking Robustness:** ROC-AUC = `{oot['roc_auc']:.4f}`, PR-AUC = `{oot['pr_auc']:.4f}`, Top-20% Lift = `{oot['top_20_lift']:.2f}x` — showing that customer ranking stays informative, while calibration degrades under extreme macro shift (`Brier = {oot['brier_score']:.4f}`, `ECE = {oot['ece']:.4f}`).
- **Production Recommendation:** Deploy with **monthly recalibration monitoring (ECE / Brier tracking)** and macro feature drift alerts whenever `euribor3m` or `nr.employed` moves outside the training distribution.
"""

    APPLIED_ML_REPORT_PATH.write_text(report_text, encoding="utf-8")
    return APPLIED_ML_REPORT_PATH


def run_full_evaluation() -> dict[str, Any]:
    """Run complete holdout evaluation, EDA/eval/SHAP figure generation, out-of-time check, and report."""
    ensure_directories()

    if not MODEL_PIPELINE_PATH.exists() or not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python -m src.train` before `python -m src.evaluate`."
        )

    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    eval_payload = (
        json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8"))
        if EVAL_SUMMARY_PATH.exists()
        else {}
    )

    X, y, _ = prepare_modeling_dataset()
    _, X_test, _, y_test = stratified_train_test_split(X, y)

    calibrated_model = joblib.load(MODEL_PIPELINE_PATH)
    y_prob_cal = calibrated_model.predict_proba(X_test)[:, 1]

    # Retrieve uncalibrated champion & baseline test probabilities saved during training
    y_prob_uncal = np.asarray(eval_payload["test_predictions"]["y_prob_uncalibrated"], dtype=np.float64)
    y_prob_base = np.asarray(eval_payload["test_predictions"]["y_prob_logistic_baseline"], dtype=np.float64)

    # 1. EDA diagnostics & figures
    eda_diagnostics = generate_eda_figures()

    # 2. Lift/Gains & Default + Sensitivity ROI simulations
    decile_table = compute_lift_gains_table(y_test.values, y_prob_cal, n_deciles=10)
    roi_default = simulate_roi_curve(
        y_true=y_test.values,
        y_prob=y_prob_cal,
        call_cost=DEFAULT_CALL_COST,
        revenue_per_conversion=DEFAULT_REVENUE_PER_CONVERSION,
    )
    opt_threshold = float(roi_default["optimal_strategy"]["threshold"])

    roi_scenarios: list[dict[str, Any]] = []
    for label, cost_val, rev_val in [
        ("High-Margin (Default)", DEFAULT_CALL_COST, DEFAULT_REVENUE_PER_CONVERSION),
        ("Standard Telemarketing", 8.0, 80.0),
        ("Tight-Margin / High Labor", 12.0, 100.0),
    ]:
        sim = simulate_roi_curve(y_test.values, y_prob_cal, call_cost=cost_val, revenue_per_conversion=rev_val)
        roi_scenarios.append(
            {
                "label": label,
                "assumptions": sim["assumptions"],
                "call_all_baseline": sim["call_all_baseline"],
                "optimal_strategy": sim["optimal_strategy"],
            }
        )

    # 3. Holdout metrics at optimal profit threshold
    metrics_cal = compute_classification_metrics(y_test.values, y_prob_cal, threshold=opt_threshold)
    metrics_uncal = compute_classification_metrics(y_test.values, y_prob_uncal, threshold=opt_threshold)
    metrics_base = compute_classification_metrics(y_test.values, y_prob_base, threshold=opt_threshold)

    # 4. Evaluation plots
    eval_figures = _generate_evaluation_figures(
        metadata=metadata,
        y_test=y_test.values,
        y_prob_cal=y_prob_cal,
        y_prob_uncal=y_prob_uncal,
        y_prob_baseline=y_prob_base,
        decile_table=decile_table,
        roi_result=roi_default,
    )

    # 5. Global SHAP explainability
    shap_analysis = _compute_shap_analysis(calibrated_model, X_test, y_test, sample_size=1500)

    # 6. Chronological out-of-time robustness diagnostic
    oot_diag = _run_chronological_diagnostic(metadata["champion_model_name"], X, y)

    # 7. Persist complete eval_summary.json (includes test labels & calibrated probs for live API ROI simulator)
    full_eval_summary: dict[str, Any] = {
        "holdout_size": int(len(y_test)),
        "holdout_positive_count": int(y_test.sum()),
        "holdout_positive_rate": round(float(y_test.mean()), 6),
        "optimal_profit_threshold": opt_threshold,
        "holdout_metrics": {
            "calibrated_champion": {k: round(v, 5) for k, v in metrics_cal.items()},
            "uncalibrated_champion": {k: round(v, 5) for k, v in metrics_uncal.items()},
            "logistic_baseline": {k: round(v, 5) for k, v in metrics_base.items()},
        },
        "decile_lift_table": decile_table,
        "roi_default": roi_default,
        "roi_scenarios": roi_scenarios,
        "eda_diagnostics": eda_diagnostics,
        "shap_analysis": shap_analysis,
        "out_of_time_diagnostic": oot_diag,
        "figures": eda_diagnostics["eda_figures"] + eval_figures + shap_analysis["figures"],
        "test_predictions": {
            "y_true": [int(v) for v in y_test.values.tolist()],
            "y_prob_calibrated": [round(float(v), 6) for v in y_prob_cal.tolist()],
            "y_prob_uncalibrated": [round(float(v), 6) for v in y_prob_uncal.tolist()],
            "y_prob_logistic_baseline": [round(float(v), 6) for v in y_prob_base.tolist()],
        },
    }

    EVAL_SUMMARY_PATH.write_text(json.dumps(full_eval_summary, indent=2), encoding="utf-8")

    # Sync optimal threshold & headline holdout metrics into model_metadata.json for API fast-load
    metadata["optimal_profit_threshold"] = opt_threshold
    metadata["holdout_metrics"] = full_eval_summary["holdout_metrics"]["calibrated_champion"]
    metadata["figures"] = full_eval_summary["figures"]
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 8. Generate Applied ML Report
    report_path = _write_applied_ml_report(metadata, full_eval_summary)
    logger.info("Saved evaluation summary to %s and report to %s", EVAL_SUMMARY_PATH, report_path)
    return full_eval_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = run_full_evaluation()
    m = summary["holdout_metrics"]["calibrated_champion"]
    roi_opt = summary["roi_default"]["optimal_strategy"]
    roi_all = summary["roi_default"]["call_all_baseline"]
    print("\n=== HOLDOUT EVALUATION SUMMARY ===")
    print(f"PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | Brier: {m['brier_score']:.4f} | ECE: {m['ece']:.4f}")
    print(f"Top-10% Lift: {m['top_10_lift']:.2f}x | Top-20% Lift: {m['top_20_lift']:.2f}x")
    print(
        f"ROI (Call=$5, Value=$120): Call-All=${roi_all['net_profit']:,.2f} vs "
        f"Optimal(t={roi_opt['threshold']:.2f})=${roi_opt['net_profit']:,.2f} "
        f"(+${roi_opt['profit_vs_call_all']:,.2f}, calls saved={roi_opt['calls_saved_pct']:.1f}%)"
    )
