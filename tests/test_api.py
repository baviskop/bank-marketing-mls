"""Automated FastAPI endpoint, validation, CSV upload, ROI simulation, and UI serving tests."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import CUSTOMER_PRESETS, SAMPLE_BATCH_PATH


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_ui_serving(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["champion_model_name"] is not None

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Term Deposit Propensity Studio" in r_ui.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200


def test_model_info_and_figure_serving(client: TestClient) -> None:
    res = client.get("/api/v1/model-info")
    assert res.status_code == 200
    info = res.json()

    assert len(info["cv_benchmark"]) >= 4
    assert len(info["decile_lift_table"]) == 10
    assert len(info["figures"]) >= 8
    assert info["default_roi_assumptions"]["call_cost"] == 5.0
    assert info["default_roi_assumptions"]["revenue_per_conversion"] == 120.0

    # Verify at least one rendered PNG figure is served cleanly
    first_fig_url = info["figures"][0]["url"]
    r_fig = client.get(first_fig_url)
    assert r_fig.status_code == 200
    assert r_fig.headers["content-type"].startswith("image/png")


def test_single_predict_success_and_bounds(client: TestClient) -> None:
    payload = {
        "customer": CUSTOMER_PRESETS["high_propensity_repeat"]["features"],
        "call_cost": 5.0,
        "revenue_per_conversion": 120.0,
    }
    res = client.post("/api/v1/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert 0.0 <= data["probability"] <= 1.0
    assert data["priority_tier"] == "High"
    assert data["should_call"] is True
    assert data["expected_profit"] > 0
    assert len(data["top_drivers"]) == 6


def test_single_predict_rejects_duration_leakage(client: TestClient) -> None:
    leaked_customer = dict(CUSTOMER_PRESETS["mid_tier_seasonal"]["features"], duration=412)
    res = client.post("/api/v1/predict", json={"customer": leaked_customer})
    assert res.status_code == 422
    assert "duration" in res.text.lower()


def test_single_predict_rejects_invalid_category_and_range(client: TestClient) -> None:
    bad_age = dict(CUSTOMER_PRESETS["mid_tier_seasonal"]["features"], age=5)
    assert client.post("/api/v1/predict", json={"customer": bad_age}).status_code == 422

    bad_job = dict(CUSTOMER_PRESETS["mid_tier_seasonal"]["features"], job="astronaut")
    assert client.post("/api/v1/predict", json={"customer": bad_job}).status_code == 422


def test_batch_json_predict(client: TestClient) -> None:
    payload = {
        "customers": [
            {"customer_id": "C-LOW", "features": CUSTOMER_PRESETS["low_propensity_cold"]["features"]},
            {"customer_id": "C-HIGH", "features": CUSTOMER_PRESETS["high_propensity_repeat"]["features"]},
            {"customer_id": "C-MID", "features": CUSTOMER_PRESETS["mid_tier_seasonal"]["features"]},
        ],
        "call_cost": 5.0,
        "revenue_per_conversion": 120.0,
    }
    res = client.post("/api/v1/predict/batch", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["summary"]["total_leads"] == 3
    # Ranked descending by probability -> C-HIGH must be rank #1
    assert data["predictions"][0]["customer_id"] == "C-HIGH"
    assert data["predictions"][0]["rank"] == 1
    assert data["predictions"][-1]["customer_id"] == "C-LOW"


def test_csv_upload_sample_and_duration_stripping(client: TestClient) -> None:
    # 1. Sample CSV download & scoring
    r_dl = client.get("/api/v1/sample-csv")
    assert r_dl.status_code == 200

    res = client.post(
        "/api/v1/predict/csv",
        files={"file": ("sample_batch.csv", r_dl.content, "text/csv")},
        data={"threshold": "0.055", "call_cost": "5", "revenue_per_conversion": "120"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["summary"]["total_leads"] == 60
    assert body["warnings"] == []

    # 2. Semicolon-delimited CSV containing `duration` and `y` -> gracefully stripped with warnings
    sample_df = pd.read_csv(SAMPLE_BATCH_PATH).head(8)
    sample_df["duration"] = 250
    sample_df["y"] = "no"
    semi_csv = sample_df.to_csv(index=False, sep=";").encode("utf-8")

    res2 = client.post(
        "/api/v1/predict/csv",
        files={"file": ("raw_semicolon.csv", io.BytesIO(semi_csv), "text/csv")},
    )
    assert res2.status_code == 200
    body2 = res2.json()
    assert body2["summary"]["total_leads"] == 8
    assert any("duration" in w.lower() for w in body2["warnings"])
    assert any("target column" in w.lower() for w in body2["warnings"])


def test_csv_upload_rejects_missing_columns(client: TestClient) -> None:
    bad_csv = b"age,job\n35,admin.\n"
    res = client.post(
        "/api/v1/predict/csv",
        files={"file": ("incomplete.csv", io.BytesIO(bad_csv), "text/csv")},
    )
    assert res.status_code == 422
    assert "missing required" in res.text.lower()


def test_roi_simulator_endpoint(client: TestClient) -> None:
    res = client.post(
        "/api/v1/roi/simulate",
        json={
            "call_cost": 5.0,
            "revenue_per_conversion": 120.0,
            "threshold": 0.055,
            "capacity_pct": 100.0,
        },
    )
    assert res.status_code == 200
    sim = res.json()

    assert sim["call_all_baseline"]["calls_made"] == 8236
    assert sim["optimal_strategy"]["net_profit"] > sim["call_all_baseline"]["net_profit"]
    assert len(sim["threshold_curve"]) > 50
    assert len(sim["capacity_curve"]) == 20

    # Tight-margin scenario ($12 / $100) must turn Call-All loss into strong positive profit
    res_tight = client.post(
        "/api/v1/roi/simulate",
        json={"call_cost": 12.0, "revenue_per_conversion": 100.0},
    )
    assert res_tight.status_code == 200
    tight = res_tight.json()
    assert tight["call_all_baseline"]["net_profit"] < 0
    assert tight["optimal_strategy"]["net_profit"] > 40000
