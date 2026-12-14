# Bank Marketing Subscription Prediction — Applied ML & Decision Support Dashboard

End-to-end applied machine learning system for **pre-call term-deposit subscription scoring**, **probability calibration**, **SHAP explainability**, and **interactive campaign ROI optimization** on the UCI Portuguese Bank Marketing dataset (`bank-additional-full.csv`).

## Key Applied ML Highlights
- **Strict Zero-Leakage Guarantee:** Drops post-call `duration` unconditionally before feature engineering (`duration` alone has a univariate ROC-AUC of `0.8184`), enforces rejection inside `DomainFeatureEngineer` (`ValueError`) and JSON inference (`HTTP 422`), and auto-strips `duration` with a warning on uploaded CSV batches.
- **Domain-Aware Preprocessing (`src/features.py`):** Deduplicates `12` exact duplicate rows (`41,188 -> 41,176`), engineers `pdays == 999` sentinel signals (`was_previously_contacted`, `has_prior_campaign`, `pdays_recency_score`, `pdays_bin`), retains `"unknown"` categories explicitly, and encapsulates all transforms inside a Scikit-Learn `Pipeline` fit strictly on training folds.
- **Calibrated Model Selection (`src/train.py`):** 5-fold Stratified CV benchmark across 4 models (linear, bagging, gradient boosting); selects **`LightGBM` + `sigmoid` (Platt) calibration** (nested CV Brier `0.07693`, Holdout Test **PR-AUC `0.4907`**, **ROC-AUC `0.8126`**, **Brier `0.0751`**, **Top-20% Lift `3.34x`** capturing **66.8%** of all subscribers).
- **Business-Aligned ROI Optimization (`src/evaluate.py`):** Under default economics (`$5`/call, `$120`/subscription), model-guided targeting lifts campaign ROI from `170.4%` to `342.0%` (`+$3,080` net uplift on the 8,236-row holdout set while saving `48.0%` of outbound calls). Under tighter margins (`$12`/call, `$100`/subscription), it turns a `-$6,032` loss into `+$42,608` net profit.
- **Zero-Build Full-Stack Launch (`api/` + `frontend/`):** Single Uvicorn command serves the FastAPI backend, Swagger `/docs`, diagnostic figures, and a 4-tab Fintech Decision Support Dashboard.

---

## Repository Structure
```text
bank-marketing-mls/
├── data/raw/bank-additional-full.csv   # UCI Bank Marketing dataset (sep=";")
├── src/
│   ├── config.py                       # Paths, schemas, ROI defaults ($5 / $120), presets
│   ├── data_loader.py                  # Strict loader, deduplication, leakage drop
│   ├── features.py                     # Custom sklearn transformers & ColumnTransformer
│   ├── train.py                        # 5-fold CV benchmark, calibration, artifact export
│   ├── evaluate.py                     # Holdout metrics, Lift/Gains, ROI, SHAP, ML report
│   └── inference.py                    # Calibrated scoring, priority tiers, local SHAP drivers
├── api/
│   ├── main.py                         # FastAPI routes + static dashboard & figure mounts
│   └── schemas.py                      # Strict Pydantic v2 contracts (blocks `duration`)
├── frontend/
│   ├── index.html                      # 4-tab Fintech Dashboard (Tailwind + Chart.js CDN)
│   ├── app.js                          # ES6 client: presets, CSV batching, live ROI charts
│   └── styles.css                      # Gauge styling and responsive layout polish
├── artifacts/                          # Serialized pipeline, metadata, eval summary, sample CSV
├── reports/
│   ├── figures/                        # 9 high-DPI EDA, PR/ROC, Calibration, Lift, ROI, SHAP PNGs
│   └── applied_ml_report.md            # Complete Applied ML technical & business report
├── tests/
│   ├── test_pipeline.py                # Leakage, sentinel, schema, probability & persona tests
│   └── test_api.py                     # FastAPI endpoints, 422 leakage guard, CSV & ROI tests
└── requirements.txt
```

---

## Quickstart (Windows PowerShell)

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Reproduce Training, Calibration & Full Evaluation (Optional — artifacts already exported)
```powershell
python -m src.train
python -m src.evaluate
```

### 3. Launch Web Dashboard + FastAPI + Swagger (Single Command)
```powershell
uvicorn api.main:app --reload
```
- **Web Dashboard:** `http://127.0.0.1:8000/`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### 4. Run Automated Test Suite
```powershell
pytest -v
```

---

## Core API Endpoints
| Method & Endpoint | Description |
|---|---|
| `GET /` | 4-tab Fintech Decision Support Dashboard |
| `GET /health` | Service readiness & loaded model metadata |
| `GET /api/v1/model-info` | CV benchmark, holdout metrics, decile lift, presets & figure URLs |
| `POST /api/v1/predict` | Single-lead calibrated probability, EV profit, tier & local SHAP drivers (rejects `duration` with HTTP 422) |
| `POST /api/v1/predict/batch` | JSON batch scoring & ranked call queue |
| `POST /api/v1/predict/csv` | Multipart CSV upload (`;` or `,`), auto-strips `duration`/`y` with warning |
| `POST /api/v1/roi/simulate` | Live holdout profit curve, capacity curve & Call-All comparison |
| `GET /api/v1/sample-csv` | Download 60-lead demo CSV batch |

See [reports/applied_ml_report.md](reports/applied_ml_report.md) for the full technical audit, macroeconomic VIF analysis, calibration study, SHAP interpretation, and chronological out-of-time robustness diagnostic.


  [data/raw/bank-additional-full.csv]
                  │
                  ▼
     1. GIAI ĐOẠN HUẤN LUYỆN (Offline)
     config.py ──► data_loader.py ──► features.py ──► train.py
                                                        │
                                                        ▼ (xuất ra artifacts/)
                                              model_pipeline.joblib
                                              model_metadata.json
                                              eval_summary.json
                                              sample_batch.csv
                                                        │
                                                        ▼
     2. GIAI ĐOẠN ĐÁNH GIÁ & BÁO CÁO (Offline)
     evaluate.py ──► đọc artifacts/ & data/ ──► cập nhật eval_summary.json
                                                xuất biểu đồ (reports/figures/*.png)
                                                xuất báo cáo (reports/applied_ml_report.md)
                                                        │
                                                        ▼
     3. GIAI ĐOẠN PHỤC VỤ / PRODUCTION (Online)
     frontend/ (index.html, app.js, styles.css)
         ▲  │ (HTTP JSON / CSV)
         │  ▼
     api/main.py (+ api/schemas.py) ──► src/inference.py ──► đọc model_pipeline.joblib