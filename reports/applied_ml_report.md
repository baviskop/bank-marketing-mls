# Applied ML Technical Report — Bank Marketing Term Deposit Subscription Prediction

## 1. Executive Summary
To prioritize outbound telemarketing calls **before dialing**, we built an end-to-end, zero-leakage probability scoring pipeline on the Portuguese Bank Marketing dataset (`bank-additional-full.csv`, 41,188 raw records → 41,176 deduplicated records, 11.27% base subscription rate).

- **Selected Model:** `LightGBM` with `sigmoid` probability calibration (5-fold CV inside training split).
- **Holdout Test Performance (n = 8,236):**
  - **PR-AUC:** `0.4907` (vs `0.4531` Logistic Regression baseline and `0.1127` no-skill baseline)
  - **ROC-AUC:** `0.8126`
  - **Brier Score:** `0.0751` | **ECE:** `0.0106`
  - **Top-10% Lift:** `4.75x` | **Top-20% Lift:** `3.34x` (Top 20% of scored leads capture **66.8%** of all subscribers)
- **Business ROI Impact (Default Economics: \$5/call, \$120/subscription):**
  - **Call Everyone Baseline:** \$70,180.00 net profit (170.4% ROI) across 8,236 calls.
  - **Model-Guided Optimal Policy (threshold `t = 0.055`):** \$73,260.00 net profit (**342.0% ROI**), generating **+\$3,080.00** incremental profit on the holdout set alone while cutting call volume by **48.0%** (3,952 calls saved) and retaining **85.0%** of all conversions.

---

## 2. Data Integrity, Leakage Audit & Domain Feature Engineering

### 2.1 Deduplication & Schema Integrity
- Raw dataset verified at `data/raw/bank-additional-full.csv` (`sep=";"`, 41,188 rows, 21 columns, 0 missing values).
- Removed **12 exact duplicate rows** prior to train/test splitting, leaving **41,176** unique campaign records (4,639 `yes`, 36,537 `no`).
- After dropping `duration`, 1,772 records share identical pre-call demographic/macro profiles; these represent distinct customer calls and are intentionally preserved.

### 2.2 Target Leakage Elimination (`duration`)
- `duration` measures call length in seconds — a value **only known after a call finishes** (when `duration = 0`, `y` is deterministically `no`).
- Diagnostic check (never used in modeling): median duration for `yes` is **449s** vs **164s** for `no`, yielding a univariate ROC-AUC of **0.8184** from duration alone.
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

| Feature | `unknown` Count | Share (%) | `unknown` Conv. Rate | Known Conv. Rate |
|---|---:|---:|---:|---:|
| `default` | 8,596 | 20.88% | 5.15% | 12.88% |
| `education` | 1,730 | 4.20% | 14.51% | 11.12% |
| `housing` | 990 | 2.40% | 10.81% | 11.28% |
| `loan` | 990 | 2.40% | 10.81% | 11.28% |
| `job` | 330 | 0.80% | 11.21% | 11.27% |
| `marital` | 80 | 0.19% | 15.00% | 11.26% |

![EDA Overview](figures/eda_overview.png)

### 2.4 Macroeconomic Multicollinearity Analysis
The five macroeconomic indicators exhibit severe collinearity (`emp.var.rate` ↔ `euribor3m` $r = 0.972$, `euribor3m` ↔ `nr.employed` $r = 0.945$):

| Macroeconomic Indicator | Regression $R^2$ vs Other Macro | VIF |
|---|---:|---:|
| `euribor3m` | 0.9843 | 63.86 |
| `emp.var.rate` | 0.9696 | 32.90 |
| `nr.employed` | 0.9675 | 30.74 |
| `cons.price.idx` | 0.8411 | 6.29 |
| `cons.conf.idx` | 0.6149 | 2.60 |

- **Handling Decision:** For the linear baseline (`LogisticRegression`), numeric inputs are standardized and L2-regularized to stabilize weights. For tree/gradient-boosting models, predictive discrimination is invariant to collinearity, so all five indicators are retained to preserve regime nuances (e.g., short-term `euribor3m` fluctuations vs quarterly `nr.employed`), while SHAP explanations explicitly interpret macroeconomic features jointly as a **Macroeconomic Group**.

![Macro Multicollinearity](figures/macro_multicollinearity.png)

---

## 3. Model Benchmarking & Selection Rationale (5-Fold Stratified CV)
All models were evaluated using identical 5-fold Stratified CV on the 80% training split (`n = 32,940`), with all preprocessing (`DomainFeatureEngineer` + `ColumnTransformer`) fitted strictly inside each fold:

| Model | CV PR-AUC (Mean ± Std) | CV ROC-AUC | OOF Brier Score | OOF Log Loss | OOF ECE | Top-20% Lift | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM **★** | 0.4703 ± 0.0137 | 0.8006 | 0.0770 | 0.2723 | 0.0040 | 3.21x | 7.53 |
| RandomForest | 0.4677 ± 0.0143 | 0.7993 | 0.0770 | 0.2726 | 0.0054 | 3.19x | 5.76 |
| XGBoost | 0.4676 ± 0.0162 | 0.8010 | 0.0770 | 0.2724 | 0.0039 | 3.19x | 12.63 |
| HistGradientBoosting | 0.4657 ± 0.0149 | 0.8005 | 0.0771 | 0.2725 | 0.0029 | 3.21x | 4.59 |
| LogisticRegression_L2 | 0.4494 ± 0.0138 | 0.7904 | 0.0787 | 0.2781 | 0.0054 | 3.11x | 1.61 |
| LogisticRegression_Balanced | 0.4451 ± 0.0133 | 0.7912 | 0.1647 | 0.5223 | 0.2779 | 3.13x | 1.53 |

**Selection Rationale:**
1. **`LightGBM`** achieved the highest 5-fold CV **PR-AUC (`0.4703`)** while simultaneously delivering strong probability quality (OOF Brier Score) and top-decile ranking lift.
2. Comparing `LogisticRegression_L2` vs `LogisticRegression_Balanced` illustrates a classic Applied ML pitfall: class reweighting preserves ranking (similar ROC/PR-AUC) but severely degrades probability calibration (much higher Brier Score & ECE), making raw outputs unusable for expected-value ROI calculations without recalibration.
3. Non-linear gradient boosting outperforms linear baselines by capturing strong interactions between macroeconomic regime (`euribor3m`, `nr.employed`), campaign timing (`month`, `contact`), and prior relationship (`poutcome`, `pdays_recency_score`).

![CV Benchmark Comparison](figures/model_cv_comparison.png)

---

## 4. Probability Calibration Audit
Because our downstream business rule computes expected profit $\text{EV}(p) = p \cdot R - C$ and theoretical Bayes cutoff $t^* = C / R$, predicted probabilities must represent true subscription frequencies. We benchmarked `uncalibrated`, `sigmoid` (Platt), and `isotonic` calibration using nested 5-fold CV strictly on the training set:

| Calibration Method | Inner-CV Brier | Inner-CV ECE | Inner-CV Log Loss | Inner-CV PR-AUC | Selected |
|---|---:|---:|---:|---:|:---:|
| `uncalibrated` | 0.07698 | 0.00399 | 0.27235 | 0.4674 | **No** |
| `sigmoid` | 0.07693 | 0.00572 | 0.27235 | 0.4679 | **Yes** |
| `isotonic` | 0.07700 | 0.00165 | 0.27271 | 0.4642 | **No** |

**Holdout Test Verification (Untouched 20% Split, n = 8,236):**

| Variant | Test PR-AUC | Test ROC-AUC | Test Brier Score | Test Log Loss | Test ECE |
|---|---:|---:|---:|---:|---:|
| Logistic Baseline (`LogisticRegression_L2`) | 0.4531 | 0.8010 | 0.0778 | 0.2737 | 0.0133 |
| Uncalibrated `LightGBM` | 0.4891 | 0.8120 | 0.0751 | 0.2653 | 0.0088 |
| **Calibrated `LightGBM` (`sigmoid`)** | **0.4907** | **0.8126** | **0.0751** | **0.2653** | **0.0106** |

![PR and ROC Curves](figures/pr_roc_curves.png)
![Calibration Reliability](figures/calibration_reliability.png)

---

## 5. Business Impact: Decile Lift, Cumulative Gains & ROI Simulation

### 5.1 Holdout Decile Lift & Cumulative Gains Table
| Decile | Customers | Avg Pred Prob | Actual Conv. Rate | Decile Lift | Cum. Lift | Cum. Gains (%) |
|:---:|---:|---:|---:|---:|---:|---:|
| D1 | 824 | 51.23% | 53.52% | 4.75x | 4.75x | 47.5% |
| D2 | 824 | 19.37% | 21.72% | 1.93x | 3.34x | 66.8% |
| D3 | 824 | 9.13% | 7.77% | 0.69x | 2.46x | 73.7% |
| D4 | 824 | 7.18% | 6.07% | 0.54x | 1.98x | 79.1% |
| D5 | 824 | 6.10% | 5.83% | 0.52x | 1.69x | 84.3% |
| D6 | 824 | 5.28% | 3.88% | 0.34x | 1.46x | 87.7% |
| D7 | 823 | 4.56% | 3.89% | 0.34x | 1.30x | 91.2% |
| D8 | 823 | 3.91% | 3.16% | 0.28x | 1.17x | 94.0% |
| D9 | 823 | 3.27% | 3.28% | 0.29x | 1.08x | 96.9% |
| D10 | 823 | 2.46% | 3.52% | 0.31x | 1.00x | 100.0% |

- **Top 10% (D1):** Converts at **53.52%** (**4.75x** random), capturing **47.5%** of all subscribers.
- **Top 20% (D1–D2):** Captures **66.8%** of all subscribers (**3.34x** cumulative lift), closely matching average predicted probabilities — confirming reliable probability calibration across deciles.
- **Bottom 50% (D6–D10):** Converts below **5%**, meaning calling these segments loses money whenever call cost exceeds ~\$5 and conversion value is \$120.

![Lift and Gains Curves](figures/lift_gains_curves.png)

### 5.2 Expected-Value ROI Optimization
Under default economics (Call Cost = \$5.00, Net Deposit Value = \$120.00):
- **Theoretical Bayes-Optimal Cutoff:** $t^* = C / R = 0.0417$ (`4.17%`)
- **Empirical Holdout Maximum Profit Cutoff:** `t = 0.055` (`5.5%`)
- **Net Profit Comparison (Holdout Set, n = 8,236):**
  - **Call Everyone:** \$70,180.00 profit on 8,236 calls (\$41,180 spend, 170.4% ROI)
  - **Model-Guided Optimal:** \$73,260.00 profit on 4,284 calls (\$21,420 spend, **342.0% ROI**)
  - **Net Uplift:** **+\$3,080.00** (+\$15,400 annualized across full ~41k campaign volume) while saving **48.0%** of outbound agent dial capacity.

#### Multi-Scenario ROI Sensitivity (Holdout Set, n = 8,236)
| Business Scenario | Call Cost / Value | Bayes $t^*$ | Emp. $t_{opt}$ | Call-All Profit | Model-Guided Profit | Net Uplift | Calls Saved | Conv. Retained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| High-Margin (Default) | \$5 / \$120 | 4.2% | 5.5% | \$70,180 | **\$73,260** | **+\$3,080** | 48.0% | 85.0% |
| Standard Telemarketing | \$8 / \$80 | 10.0% | 11.0% | \$8,352 | **\$36,448** | **+\$28,096** | 80.0% | 66.8% |
| Tight-Margin / High Labor | \$12 / \$100 | 12.0% | 13.0% | -\$6,032 | **\$42,608** | **+\$48,640** | 82.2% | 64.9% |

![ROI and Threshold Curve](figures/roi_threshold_curve.png)

---

## 6. Global Explainability (SHAP) & Production Monitoring

### 6.1 Top Global Drivers (Averaged across Calibrated CV Folds, n = 1,500)
| Rank | Transformed Feature | Feature Group | Mean |SHAP| |
|:---:|---|---|---:|
| 1 | `nr.employed` | Macroeconomic | 0.2658 |
| 2 | `euribor3m` | Macroeconomic | 0.2593 |
| 3 | `contact_cellular` | Channel & Timing | 0.1486 |
| 4 | `emp.var.rate` | Macroeconomic | 0.0894 |
| 5 | `age` | Customer Demographics | 0.0813 |
| 6 | `cons.conf.idx` | Macroeconomic | 0.0662 |
| 7 | `month_may` | Channel & Timing | 0.0652 |
| 8 | `cons.price.idx` | Macroeconomic | 0.0547 |
| 9 | `campaign` | Campaign & Prior Contact | 0.0540 |
| 10 | `total_contacts` | Campaign & Prior Contact | 0.0485 |

**Key Interpretation Notes:**
- **Macroeconomic Regime** (`nr.employed`, `euribor3m`, `cons.conf.idx`, `emp.var.rate`) is the strongest macro driver: falling interest rates and lower employment levels during 2009–2010 dramatically increased consumer flight-to-safety demand for bank term deposits. Because these indicators are collinear, treat their combined SHAP magnitude as the macro regime signal.
- **Prior Relationship & Recency** (`poutcome_success`, `pdays_recency_score`, `was_previously_contacted`) strongly boosts conversion propensity, while excessive repeat dialing (`campaign`, `campaign_log1p`) steadily erodes propensity.
- **Channel & Seasonality** (`contact_cellular`, `month_oct`/`mar`/`may`) materially shifts conversion probability.

![SHAP Summary](figures/shap_summary.png)
![SHAP Feature Importance](figures/shap_importance.png)

### 6.2 Chronological Out-of-Time Robustness Diagnostic
Because `bank-additional-full.csv` spans May 2008 → Nov 2010 across the European financial crisis, we also ran a strict chronological split (earliest 80% train → final 20% test):
- **Base Rate Shift:** Train positive rate = `6.38%` → Future test positive rate = `30.83%` (+24.5 pp macroeconomic shift).
- **Out-of-Time Ranking Robustness:** ROC-AUC = `0.6566`, PR-AUC = `0.4520`, Top-20% Lift = `1.75x` — showing that customer ranking stays informative, while calibration degrades under extreme macro shift (`Brier = 0.2470`, `ECE = 0.2127`).
- **Production Recommendation:** Deploy with **monthly recalibration monitoring (ECE / Brier tracking)** and macro feature drift alerts whenever `euribor3m` or `nr.employed` moves outside the training distribution.
