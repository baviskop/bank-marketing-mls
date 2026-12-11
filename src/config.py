"""Central configuration: paths, feature schemas, modeling parameters, and ROI defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Directory structure
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "bank-additional-full.csv"
ARTIFACTS_DIR: Path = ROOT_DIR / "artifacts"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Artifact file paths
MODEL_PIPELINE_PATH: Path = ARTIFACTS_DIR / "model_pipeline.joblib"
MODEL_METADATA_PATH: Path = ARTIFACTS_DIR / "model_metadata.json"
EVAL_SUMMARY_PATH: Path = ARTIFACTS_DIR / "eval_summary.json"
SAMPLE_BATCH_PATH: Path = ARTIFACTS_DIR / "sample_batch.csv"
APPLIED_ML_REPORT_PATH: Path = REPORTS_DIR / "applied_ml_report.md"

# Dataset schema & leakage controls
CSV_SEPARATOR: str = ";"
TARGET_COLUMN: str = "y"
LEAKAGE_COLUMNS: list[str] = ["duration"]
PDAYS_SENTINEL: int = 999

NUMERIC_RAW_FEATURES: list[str] = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

CATEGORICAL_RAW_FEATURES: list[str] = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

MACRO_FEATURES: list[str] = [
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

RAW_FEATURE_COLUMNS: list[str] = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

EXPECTED_RAW_COLUMNS: set[str] = set(RAW_FEATURE_COLUMNS + LEAKAGE_COLUMNS + [TARGET_COLUMN])

VALID_CATEGORIES: dict[str, list[str]] = {
    "job": [
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ],
    "marital": ["divorced", "married", "single", "unknown"],
    "education": [
        "basic.4y",
        "basic.6y",
        "basic.9y",
        "high.school",
        "illiterate",
        "professional.course",
        "university.degree",
        "unknown",
    ],
    "default": ["no", "unknown", "yes"],
    "housing": ["no", "unknown", "yes"],
    "loan": ["no", "unknown", "yes"],
    "contact": ["cellular", "telephone"],
    "month": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "poutcome": ["failure", "nonexistent", "success"],
}

# Experiment & split settings
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
CALIBRATION_CV_FOLDS: int = 5

# Business ROI defaults (interactive in web dashboard)
DEFAULT_CALL_COST: float = 5.0
DEFAULT_REVENUE_PER_CONVERSION: float = 120.0
DEFAULT_HIGH_TIER_THRESHOLD: float = 0.30
DEFAULT_MEDIUM_TIER_THRESHOLD: float = 0.12

# Realistic preset personas for UI & API testing (zero leakage, realistic macro profiles)
CUSTOMER_PRESETS: dict[str, dict[str, Any]] = {
    "high_propensity_repeat": {
        "label": "High-Propensity Repeat Subscriber",
        "description": "Retired university graduate with prior successful deposit conversion in a low-Euribor environment.",
        "features": {
            "age": 64,
            "job": "retired",
            "marital": "married",
            "education": "university.degree",
            "default": "no",
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "month": "oct",
            "day_of_week": "thu",
            "campaign": 1,
            "pdays": 3,
            "previous": 2,
            "poutcome": "success",
            "emp.var.rate": -3.4,
            "cons.price.idx": 92.431,
            "cons.conf.idx": -26.9,
            "euribor3m": 0.72,
            "nr.employed": 5017.5,
        },
    },
    "mid_tier_seasonal": {
        "label": "Mid-Tier Seasonal Prospect",
        "description": "Young professional reached via mobile during spring rate-cut cycle with no prior campaign history.",
        "features": {
            "age": 33,
            "job": "admin.",
            "marital": "single",
            "education": "university.degree",
            "default": "no",
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "month": "apr",
            "day_of_week": "tue",
            "campaign": 2,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": -1.8,
            "cons.price.idx": 93.075,
            "cons.conf.idx": -47.1,
            "euribor3m": 1.405,
            "nr.employed": 5099.1,
        },
    },
    "low_propensity_cold": {
        "label": "Low-Propensity Cold Contact",
        "description": "Landline cold contact with repeated unanswered calls during a high-Euribor tightening regime.",
        "features": {
            "age": 46,
            "job": "blue-collar",
            "marital": "married",
            "education": "basic.9y",
            "default": "unknown",
            "housing": "no",
            "loan": "yes",
            "contact": "telephone",
            "month": "may",
            "day_of_week": "mon",
            "campaign": 6,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.4,
            "cons.price.idx": 94.465,
            "cons.conf.idx": -41.8,
            "euribor3m": 4.961,
            "nr.employed": 5228.1,
        },
    },
}


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    for directory in (ARTIFACTS_DIR, REPORTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
