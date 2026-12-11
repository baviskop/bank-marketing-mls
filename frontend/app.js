/**
 * Bank Marketing Propensity Studio — Modular ES6 Dashboard Controller
 * Connects directly to FastAPI endpoints (zero build step required).
 */

const state = {
  modelInfo: null,
  lastBatchFile: null,
  lastBatchResult: null,
  lastRoiSim: null,
  profitChart: null,
  gainsChart: null,
  roiDebounceTimer: null,
};

const FIGURE_CATALOG = {
  "pr_roc_curves.png": { title: "Holdout PR & ROC Curves", group: "performance" },
  "calibration_reliability.png": { title: "Calibration Reliability & Score Density", group: "performance" },
  "lift_gains_curves.png": { title: "Cumulative Gains & Decile Lift", group: "performance" },
  "roi_threshold_curve.png": { title: "Profit vs Threshold & Call Capacity", group: "performance" },
  "model_cv_comparison.png": { title: "5-Fold CV Model Benchmark", group: "performance" },
  "shap_summary.png": { title: "SHAP Global Beeswarm Drivers", group: "explainability" },
  "shap_importance.png": { title: "Top 15 SHAP Drivers by Group", group: "explainability" },
  "eda_overview.png": { title: "EDA: Class Imbalance, Prior Contact & Drift", group: "eda" },
  "macro_multicollinearity.png": { title: "Macroeconomic Correlation & VIF", group: "eda" },
};

const ROI_PRESETS = {
  default: { cost: 5, rev: 120, thresh: 0.055, cap: 100 },
  standard: { cost: 8, rev: 80, thresh: 0.11, cap: 100 },
  tight: { cost: 12, rev: 100, thresh: 0.13, cap: 100 },
};

function fmtUSD(val, decimals = 0) {
  const num = Number(val);
  const abs = Math.abs(num).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return num < 0 ? `-$${abs}` : `$${abs}`;
}

function fmtSignedUSD(val, decimals = 0) {
  const num = Number(val);
  const prefix = num > 0 ? "+" : num < 0 ? "-" : "";
  const abs = Math.abs(num).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${prefix}$${abs}`;
}

function tierBadgeClass(tier) {
  if (tier === "High") return "bg-emerald-100 text-emerald-800 border border-emerald-200";
  if (tier === "Medium") return "bg-amber-100 text-amber-800 border border-amber-200";
  return "bg-slate-100 text-slate-700 border border-slate-200";
}

// =========================================================================
// TAB NAVIGATION & MODAL
// =========================================================================
function initNavigation() {
  const tabs = document.querySelectorAll(".nav-tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("btn-jump-roi")?.addEventListener("click", () => switchTab("roi"));

  const modal = document.getElementById("figure-modal");
  document.getElementById("modal-close-btn")?.addEventListener("click", () => modal.classList.add("hidden"));
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") modal?.classList.add("hidden");
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("hidden", panel.id !== `tab-${tabName}`);
  });
  if (tabName === "roi" && !state.lastRoiSim) {
    runRoiSimulation();
  }
}

// =========================================================================
// TAB 1: MODEL OVERVIEW & BENCHMARKS
// =========================================================================
async function loadModelInfo() {
  const res = await fetch("/api/v1/model-info");
  if (!res.ok) throw new Error("Failed to load model metadata");
  const info = await res.json();
  state.modelInfo = info;

  // Header badge
  const badge = document.getElementById("header-model-badge");
  badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-400"></span>${info.champion_model_name} · ${info.calibration_method} Calibrated`;

  // KPI cards
  const hm = info.holdout_metrics?.calibrated_champion || {};
  const audit = info.data_audit || {};
  const deciles = info.decile_lift_table || [];
  const defaultScen = (info.roi_scenarios || [])[0];

  document.getElementById("kpi-pr-auc").textContent = (hm.pr_auc ?? 0).toFixed(4);
  document.getElementById("kpi-pr-sub").textContent = `vs ${(audit.positive_rate ?? 0.1127).toFixed(4)} no-skill baseline`;
  document.getElementById("kpi-roc-auc").textContent = (hm.roc_auc ?? 0).toFixed(4);
  document.getElementById("kpi-roc-sub").textContent = `Holdout n = ${(info.test_size ?? 8236).toLocaleString()}`;
  document.getElementById("kpi-brier").textContent = (hm.brier_score ?? 0).toFixed(4);
  document.getElementById("kpi-ece-sub").textContent = `ECE: ${(hm.ece ?? 0).toFixed(4)} (${info.calibration_method})`;
  document.getElementById("kpi-lift20").textContent = `${(hm.top_20_lift ?? 0).toFixed(2)}x`;
  if (deciles[1]) {
    document.getElementById("kpi-capture20").textContent = `Captures ${deciles[1].cum_gains_pct.toFixed(1)}% of subscribers`;
  }
  if (defaultScen) {
    const opt = defaultScen.optimal_strategy;
    document.getElementById("kpi-profit").textContent = fmtUSD(opt.net_profit);
    document.getElementById("kpi-profit-sub").textContent = `${fmtSignedUSD(opt.profit_vs_call_all)} uplift · ${opt.roi_pct.toFixed(0)}% ROI`;
  }

  document.getElementById("audit-clean-rows").textContent = (audit.clean_rows ?? 41176).toLocaleString();
  document.getElementById("audit-pos-rate").textContent = `${((audit.positive_rate ?? 0.1127) * 100).toFixed(2)}%`;

  renderCvTable(info.cv_benchmark || [], info.champion_model_name);
  renderDecileTable(deciles);
  renderFigureGallery(info.figures || [], "all");

  // Populate Tab 2 dropdowns & presets
  populateSingleScorerControls(info);
}

function renderCvTable(rows, championName) {
  const tbody = document.getElementById("cv-table-body");
  tbody.innerHTML = rows
    .map((r) => {
      const isChamp = r.model_name === championName;
      const badBrier = r.cv_brier_score > 0.12;
      return `
        <tr class="${isChamp ? "bg-teal-50/60 font-medium" : "hover:bg-slate-50"}">
          <td class="px-4 py-2.5 text-slate-900">
            ${r.model_name}
            ${isChamp ? '<span class="ml-1.5 px-1.5 py-0.5 text-[10px] rounded bg-teal-600 text-white font-semibold">CHAMPION</span>' : ""}
          </td>
          <td class="px-3 py-2.5 text-right text-slate-900">${r.cv_pr_auc_mean.toFixed(4)} <span class="text-slate-400">±${r.cv_pr_auc_std.toFixed(3)}</span></td>
          <td class="px-3 py-2.5 text-right text-slate-700">${r.cv_roc_auc_mean.toFixed(4)}</td>
          <td class="px-3 py-2.5 text-right ${badBrier ? "text-rose-600 font-semibold" : "text-slate-700"}">${r.cv_brier_score.toFixed(4)}</td>
          <td class="px-3 py-2.5 text-right ${badBrier ? "text-rose-600 font-semibold" : "text-slate-700"}">${r.cv_ece.toFixed(4)}</td>
          <td class="px-3 py-2.5 text-right text-teal-700 font-semibold">${r.cv_top_20_lift.toFixed(2)}x</td>
        </tr>
      `;
    })
    .join("");
}

function renderDecileTable(deciles) {
  const tbody = document.getElementById("decile-table-body");
  tbody.innerHTML = deciles
    .map((d) => {
      const highlight = d.decile <= 2 ? "bg-emerald-50/40" : "";
      return `
        <tr class="${highlight} hover:bg-slate-50">
          <td class="px-3 py-2 font-semibold text-slate-900">D${d.decile}</td>
          <td class="px-3 py-2 text-right text-slate-600">${(d.avg_pred_prob * 100).toFixed(1)}%</td>
          <td class="px-3 py-2 text-right font-semibold text-slate-900">${(d.conversion_rate * 100).toFixed(1)}%</td>
          <td class="px-3 py-2 text-right font-semibold ${d.decile_lift >= 1.5 ? "text-teal-700" : "text-slate-500"}">${d.decile_lift.toFixed(2)}x</td>
          <td class="px-3 py-2 text-right text-slate-700">${d.cum_gains_pct.toFixed(1)}%</td>
        </tr>
      `;
    })
    .join("");
}

function renderFigureGallery(figures, groupFilter) {
  const container = document.getElementById("figures-gallery");
  const filtered = figures.filter((f) => {
    const meta = FIGURE_CATALOG[f.name] || { title: f.name, group: "performance" };
    return groupFilter === "all" || meta.group === groupFilter;
  });

  container.innerHTML = filtered
    .map((f) => {
      const meta = FIGURE_CATALOG[f.name] || { title: f.name, group: "other" };
      return `
        <div class="figure-card group border border-slate-200 rounded-xl overflow-hidden bg-slate-50 cursor-pointer" data-fig-url="${f.url}" data-fig-title="${meta.title}">
          <div class="px-3.5 py-2 bg-white border-b border-slate-100 flex items-center justify-between">
            <span class="text-xs font-semibold text-slate-800">${meta.title}</span>
            <span class="text-[10px] uppercase text-slate-400 group-hover:text-teal-600 font-medium">Zoom ⤢</span>
          </div>
          <div class="p-2 bg-white">
            <img src="${f.url}" alt="${meta.title}" loading="lazy" class="w-full h-auto rounded" />
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".figure-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.getElementById("modal-fig-title").textContent = card.dataset.figTitle;
      document.getElementById("modal-fig-img").src = card.dataset.figUrl;
      document.getElementById("figure-modal").classList.remove("hidden");
    });
  });
}

function initFigureFilters() {
  document.querySelectorAll(".fig-filter").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".fig-filter").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("bg-slate-900", active);
        b.classList.toggle("text-white", active);
        b.classList.toggle("bg-slate-100", !active);
        b.classList.toggle("text-slate-700", !active);
      });
      renderFigureGallery(state.modelInfo?.figures || [], btn.dataset.figGroup);
    });
  });
}

// =========================================================================
// TAB 2: SINGLE CUSTOMER SCORER
// =========================================================================
function populateSingleScorerControls(info) {
  const cats = info.valid_categories || {};
  Object.entries(cats).forEach(([field, options]) => {
    const sel = document.getElementById(`f-${field}`);
    if (!sel) return;
    sel.innerHTML = options.map((opt) => `<option value="${opt}">${opt}</option>`).join("");
  });

  // Sync optimal threshold & default ROI assumptions from config
  const optT = info.optimal_profit_threshold ?? 0.055;
  const roiDef = info.default_roi_assumptions || {};
  document.getElementById("s-threshold").value = optT;
  document.getElementById("s-call-cost").value = roiDef.call_cost ?? 5;
  document.getElementById("s-conv-value").value = roiDef.revenue_per_conversion ?? 120;
  document.getElementById("b-threshold").value = optT;
  document.getElementById("b-call-cost").value = roiDef.call_cost ?? 5;
  document.getElementById("b-conv-value").value = roiDef.revenue_per_conversion ?? 120;

  // Render persona preset buttons
  const presets = info.customer_presets || {};
  const presetBox = document.getElementById("preset-buttons");
  const pillStyles = {
    high_propensity_repeat: "bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border-emerald-200",
    mid_tier_seasonal: "bg-amber-50 hover:bg-amber-100 text-amber-800 border-amber-200",
    low_propensity_cold: "bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-300",
  };

  presetBox.innerHTML = Object.entries(presets)
    .map(
      ([key, p]) => `
      <button type="button" data-preset-key="${key}" title="${p.description}" class="preset-btn px-3 py-1.5 rounded-lg text-xs font-semibold border transition ${pillStyles[key] || pillStyles.low_propensity_cold}">
        ${p.label}
      </button>
    `
    )
    .join("");

  presetBox.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(presets[btn.dataset.presetKey].features);
      submitSinglePrediction();
    });
  });

  // Apply default preset silently & run initial prediction so panel isn't empty
  const firstKey = Object.keys(presets)[0];
  if (firstKey) {
    applyPreset(presets[firstKey].features);
    submitSinglePrediction();
  }
}

function applyPreset(features) {
  const form = document.getElementById("single-scorer-form");
  Object.entries(features).forEach(([key, val]) => {
    const el = form.querySelector(`[name="${key}"]`);
    if (el) el.value = val;
  });
}

function initSingleScorerForm() {
  document.getElementById("btn-pdays-999")?.addEventListener("click", () => {
    document.getElementById("f-pdays").value = 999;
  });

  document.getElementById("single-scorer-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    submitSinglePrediction();
  });
}

async function submitSinglePrediction() {
  const errBox = document.getElementById("single-error");
  errBox.classList.add("hidden");

  const form = document.getElementById("single-scorer-form");
  const fd = new FormData(form);
  const intFields = new Set(["age", "campaign", "pdays", "previous"]);
  const floatFields = new Set(["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]);

  const customer = {};
  for (const [k, v] of fd.entries()) {
    if (intFields.has(k)) customer[k] = parseInt(v, 10);
    else if (floatFields.has(k)) customer[k] = parseFloat(v);
    else customer[k] = v;
  }

  const payload = {
    customer,
    threshold: parseFloat(document.getElementById("s-threshold").value),
    call_cost: parseFloat(document.getElementById("s-call-cost").value),
    revenue_per_conversion: parseFloat(document.getElementById("s-conv-value").value),
  };

  try {
    const res = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    }
    renderSingleResult(data);
  } catch (err) {
    errBox.textContent = `Prediction failed: ${err.message}`;
    errBox.classList.remove("hidden");
  }
}

function renderSingleResult(data) {
  // Animate semicircular gauge (arc length = pi * 90 = 282.74)
  const arcLen = 282.74;
  const prob = Math.max(0, Math.min(1, data.probability));
  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = (arcLen * (1 - prob)).toFixed(2);
  arc.style.stroke = data.priority_tier === "High" ? "#059669" : data.priority_tier === "Medium" ? "#d97706" : "#64748b";
  document.getElementById("gauge-pct-text").textContent = `${data.probability_pct.toFixed(1)}%`;

  // Priority badge
  const badge = document.getElementById("res-tier-badge");
  badge.textContent = `${data.priority_tier} Priority`;
  badge.className = `px-2.5 py-0.5 rounded-full text-xs font-semibold ${tierBadgeClass(data.priority_tier)}`;

  // Action banner
  const banner = document.getElementById("res-action-banner");
  banner.textContent = data.recommended_action;
  if (data.should_call && data.priority_tier === "High") {
    banner.className = "mt-2 rounded-lg p-3 text-center text-sm font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200";
  } else if (data.should_call) {
    banner.className = "mt-2 rounded-lg p-3 text-center text-sm font-semibold bg-teal-50 text-teal-800 border border-teal-200";
  } else {
    banner.className = "mt-2 rounded-lg p-3 text-center text-sm font-semibold bg-rose-50 text-rose-800 border border-rose-200";
  }

  // EV & Cutoff
  const evEl = document.getElementById("res-ev-profit");
  evEl.textContent = fmtSignedUSD(data.expected_profit, 2);
  evEl.className = `mt-1 text-xl font-bold tabular-nums ${data.expected_profit >= 0 ? "text-emerald-700" : "text-rose-600"}`;
  document.getElementById("res-threshold").textContent = `${(data.threshold_used * 100).toFixed(1)}%`;

  // Local SHAP drivers
  const list = document.getElementById("local-drivers-list");
  const drivers = data.top_drivers || [];
  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.impact)), 0.05);

  list.innerHTML = drivers
    .map((d) => {
      const pct = Math.min(100, (Math.abs(d.impact) / maxAbs) * 100);
      const isPos = d.direction === "positive";
      const barColor = isPos ? "bg-emerald-500" : "bg-rose-500";
      const valColor = isPos ? "text-emerald-700" : "text-rose-700";
      const sign = isPos ? "+" : "";
      return `
        <div class="space-y-1">
          <div class="flex items-center justify-between gap-2">
            <div class="truncate">
              <span class="font-semibold text-slate-800">${d.label}</span>
              <span class="text-slate-400 ml-1">(${d.value})</span>
            </div>
            <span class="font-bold tabular-nums shrink-0 ${valColor}">${sign}${d.impact.toFixed(3)}</span>
          </div>
          <div class="w-full bg-slate-100 rounded-full h-2 overflow-hidden">
            <div class="${barColor} h-2 rounded-full transition-all duration-300" style="width: ${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

// =========================================================================
// TAB 3: BATCH CALL LIST PRIORITIZER
// =========================================================================
function initBatchControls() {
  const dropzone = document.getElementById("csv-dropzone");
  const fileInput = document.getElementById("csv-file-input");

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleBatchFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dropzone-active");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dropzone-active");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleBatchFile(file);
  });

  document.getElementById("btn-load-sample-batch").addEventListener("click", async () => {
    const res = await fetch("/api/v1/sample-csv");
    const blob = await res.blob();
    const sampleFile = new File([blob], "sample_batch.csv", { type: "text/csv" });
    await handleBatchFile(sampleFile);
  });

  document.getElementById("btn-rescore-batch").addEventListener("click", () => {
    if (state.lastBatchFile) handleBatchFile(state.lastBatchFile);
  });

  document.getElementById("b-tier-filter").addEventListener("change", renderBatchTable);
  document.getElementById("batch-search").addEventListener("input", renderBatchTable);
  document.getElementById("btn-export-batch").addEventListener("click", exportPrioritizedCsv);
}

async function handleBatchFile(file) {
  state.lastBatchFile = file;
  document.getElementById("csv-filename-label").textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  document.getElementById("btn-rescore-batch").disabled = false;

  const warnBox = document.getElementById("batch-warnings");
  const errBox = document.getElementById("batch-error");
  warnBox.classList.add("hidden");
  errBox.classList.add("hidden");

  const fd = new FormData();
  fd.append("file", file);
  fd.append("threshold", document.getElementById("b-threshold").value);
  fd.append("call_cost", document.getElementById("b-call-cost").value);
  fd.append("revenue_per_conversion", document.getElementById("b-conv-value").value);

  try {
    const res = await fetch("/api/v1/predict/csv", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    }
    state.lastBatchResult = data;
    document.getElementById("btn-export-batch").disabled = false;

    if (data.warnings?.length) {
      warnBox.innerHTML = data.warnings.map((w) => `<div>⚠ ${w}</div>`).join("");
      warnBox.classList.remove("hidden");
    }

    renderBatchSummary(data.summary);
    renderBatchTable();
  } catch (err) {
    errBox.textContent = `CSV scoring error: ${err.message}`;
    errBox.classList.remove("hidden");
  }
}

function renderBatchSummary(s) {
  document.getElementById("batch-kpis").classList.remove("hidden");
  document.getElementById("bk-total").textContent = s.total_leads.toLocaleString();
  document.getElementById("bk-tiers").textContent = `High: ${s.tier_breakdown.High} · Med: ${s.tier_breakdown.Medium} · Low: ${s.tier_breakdown.Low}`;
  document.getElementById("bk-calls").textContent = s.recommended_calls.toLocaleString();
  document.getElementById("bk-saved").textContent = `${s.calls_saved_pct.toFixed(1)}% calls saved (${s.calls_saved})`;
  document.getElementById("bk-conv").textContent = s.expected_conversions_called.toFixed(1);
  document.getElementById("bk-capture").textContent = `${s.expected_capture_pct.toFixed(1)}% of total expected conv.`;
  document.getElementById("bk-cost").textContent = fmtUSD(s.estimated_cost, 0);
  document.getElementById("bk-rev").textContent = `Est. Revenue: ${fmtUSD(s.estimated_revenue, 0)}`;
  document.getElementById("bk-profit").textContent = fmtUSD(s.estimated_net_profit, 2);
  document.getElementById("bk-uplift").textContent = `${fmtSignedUSD(s.profit_uplift_vs_call_all, 2)} vs Call-All`;
}

function renderBatchTable() {
  const tbody = document.getElementById("batch-table-body");
  if (!state.lastBatchResult) return;

  const filterVal = document.getElementById("b-tier-filter").value;
  const query = document.getElementById("batch-search").value.trim().toLowerCase();

  const rows = state.lastBatchResult.predictions.filter((r) => {
    if (filterVal === "call" && !r.should_call) return false;
    if (["High", "Medium", "Low"].includes(filterVal) && r.priority_tier !== filterVal) return false;
    if (query) {
      const hay = `${r.customer_id} ${r.job} ${r.month} ${r.contact} ${r.poutcome}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="px-4 py-8 text-center text-slate-400">No leads match current filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .slice(0, 500)
    .map((r) => {
      const barColor = r.priority_tier === "High" ? "bg-emerald-500" : r.priority_tier === "Medium" ? "bg-amber-500" : "bg-slate-400";
      const actBadge = r.should_call
        ? '<span class="px-2 py-0.5 rounded bg-teal-50 text-teal-800 border border-teal-200 font-semibold">Call</span>'
        : '<span class="px-2 py-0.5 rounded bg-slate-100 text-slate-500 font-medium">Skip</span>';
      return `
        <tr class="hover:bg-slate-50">
          <td class="px-4 py-2.5 font-semibold text-slate-500">#${r.rank}</td>
          <td class="px-3 py-2.5 font-semibold text-slate-900">${r.customer_id}</td>
          <td class="px-3 py-2.5">
            <div class="flex items-center gap-2">
              <span class="font-bold text-slate-900 w-12">${r.probability_pct.toFixed(1)}%</span>
              <div class="w-16 h-1.5 rounded-full bg-slate-100 overflow-hidden">
                <div class="${barColor} h-1.5 rounded-full" style="width:${Math.min(100, r.probability_pct)}%"></div>
              </div>
            </div>
          </td>
          <td class="px-3 py-2.5"><span class="px-2 py-0.5 rounded-full text-[11px] font-semibold ${tierBadgeClass(r.priority_tier)}">${r.priority_tier}</span></td>
          <td class="px-3 py-2.5">${actBadge}</td>
          <td class="px-3 py-2.5 text-right font-semibold ${r.expected_profit >= 0 ? "text-emerald-700" : "text-rose-600"}">${fmtSignedUSD(r.expected_profit, 2)}</td>
          <td class="px-3 py-2.5 text-slate-700">${r.age}y · ${r.job}</td>
          <td class="px-3 py-2.5 text-slate-600">${r.contact} · ${r.month}</td>
          <td class="px-3 py-2.5 text-slate-600">${r.poutcome}</td>
          <td class="px-3 py-2.5 text-right text-slate-600">${r.euribor3m.toFixed(3)}</td>
        </tr>
      `;
    })
    .join("");
}

function exportPrioritizedCsv() {
  if (!state.lastBatchResult) return;
  const cols = [
    "rank",
    "customer_id",
    "probability",
    "probability_pct",
    "priority_tier",
    "should_call",
    "recommended_action",
    "expected_profit",
    "age",
    "job",
    "contact",
    "month",
    "poutcome",
    "campaign",
    "euribor3m",
  ];
  const lines = [cols.join(",")];
  state.lastBatchResult.predictions.forEach((row) => {
    lines.push(cols.map((c) => `"${String(row[c] ?? "").replace(/"/g, '""')}"`).join(","));
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "prioritized_call_list.csv";
  a.click();
  URL.revokeObjectURL(url);
}

// =========================================================================
// TAB 4: INTERACTIVE ROI & THRESHOLD SIMULATOR
// =========================================================================
function initRoiSimulator() {
  const sliders = ["sl-cost", "sl-rev", "sl-thresh", "sl-cap"];
  sliders.forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      updateSliderReadouts();
      clearTimeout(state.roiDebounceTimer);
      state.roiDebounceTimer = setTimeout(runRoiSimulation, 90);
    });
  });

  document.querySelectorAll(".roi-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = ROI_PRESETS[btn.dataset.roiPreset];
      if (!p) return;
      document.getElementById("sl-cost").value = p.cost;
      document.getElementById("sl-rev").value = p.rev;
      document.getElementById("sl-thresh").value = p.thresh;
      document.getElementById("sl-cap").value = p.cap;

      document.querySelectorAll(".roi-preset").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("bg-teal-600", active);
        b.classList.toggle("text-white", active);
        b.classList.toggle("bg-slate-100", !active);
        b.classList.toggle("text-slate-700", !active);
      });
      updateSliderReadouts();
      runRoiSimulation();
    });
  });

  document.getElementById("btn-snap-optimal").addEventListener("click", () => {
    if (!state.lastRoiSim) return;
    const optT = state.lastRoiSim.optimal_strategy.threshold;
    document.getElementById("sl-thresh").value = Math.min(0.6, Math.max(0.01, optT));
    document.getElementById("sl-cap").value = 100;
    updateSliderReadouts();
    runRoiSimulation();
  });

  updateSliderReadouts();
}

function updateSliderReadouts() {
  const cost = parseFloat(document.getElementById("sl-cost").value);
  const rev = parseFloat(document.getElementById("sl-rev").value);
  const thresh = parseFloat(document.getElementById("sl-thresh").value);
  const cap = parseInt(document.getElementById("sl-cap").value, 10);

  document.getElementById("val-cost").textContent = `$${cost.toFixed(2)}`;
  document.getElementById("val-rev").textContent = `$${rev.toFixed(0)}`;
  document.getElementById("val-thresh").textContent = `${(thresh * 100).toFixed(1)}%`;
  document.getElementById("val-cap").textContent = `${cap}%`;
  const bayes = Math.min(99, Math.max(1, (cost / rev) * 100));
  document.getElementById("val-bayes-hint").textContent = `Bayes t* = ${bayes.toFixed(1)}%`;
}

async function runRoiSimulation() {
  const payload = {
    call_cost: parseFloat(document.getElementById("sl-cost").value),
    revenue_per_conversion: parseFloat(document.getElementById("sl-rev").value),
    threshold: parseFloat(document.getElementById("sl-thresh").value),
    capacity_pct: parseFloat(document.getElementById("sl-cap").value),
  };

  const res = await fetch("/api/v1/roi/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const sim = await res.json();
  state.lastRoiSim = sim;

  renderRoiCards(sim);
  renderRoiCharts(sim);
}

function renderRoiCards(sim) {
  const base = sim.call_all_baseline;
  const sel = sim.selected_strategy;
  const opt = sim.optimal_strategy;

  document.getElementById("roi-base-profit").textContent = fmtUSD(base.net_profit, 0);
  document.getElementById("roi-base-meta").innerHTML = `
    <div>Calls: <strong>${base.calls_made.toLocaleString()}</strong> (100%)</div>
    <div>Conversions: <strong>${base.conversions_captured.toLocaleString()}</strong> · ROI: <strong>${base.roi_pct.toFixed(1)}%</strong></div>
    <div>Total Spend: ${fmtUSD(base.total_cost, 0)}</div>
  `;

  document.getElementById("roi-sel-profit").textContent = fmtUSD(sel.net_profit, 0);
  document.getElementById("roi-sel-profit").className = `mt-2 text-2xl font-bold tabular-nums ${sel.net_profit >= 0 ? "text-emerald-700" : "text-rose-600"}`;
  const upliftBadge = document.getElementById("roi-sel-uplift");
  upliftBadge.textContent = `${fmtSignedUSD(sel.profit_vs_call_all, 0)} vs Call-All`;
  upliftBadge.className = `px-2 py-0.5 rounded-full text-xs font-bold tabular-nums border ${
    sel.profit_vs_call_all >= 0
      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
      : "bg-rose-50 text-rose-700 border-rose-200"
  }`;
  document.getElementById("roi-sel-meta").innerHTML = `
    <div>Calls: <strong>${sel.calls_made.toLocaleString()}</strong> (${sel.calls_saved_pct.toFixed(1)}% saved)</div>
    <div>Conv. Captured: <strong>${sel.conversions_captured.toLocaleString()}</strong> (${sel.conversions_captured_pct.toFixed(1)}%) · Lift: <strong>${sel.lift.toFixed(2)}x</strong></div>
    <div>Spend: ${fmtUSD(sel.total_cost, 0)} · ROI: <strong>${sel.roi_pct.toFixed(1)}%</strong></div>
  `;

  document.getElementById("roi-opt-thresh").textContent = `t* = ${(opt.threshold * 100).toFixed(1)}%`;
  document.getElementById("roi-opt-profit").textContent = fmtUSD(opt.net_profit, 0);
  document.getElementById("roi-opt-meta").innerHTML = `
    <div>Calls: <strong>${opt.calls_made.toLocaleString()}</strong> (${opt.calls_saved_pct.toFixed(1)}% saved)</div>
    <div>Conv. Captured: <strong>${opt.conversions_captured.toLocaleString()}</strong> (${opt.conversions_captured_pct.toFixed(1)}%)</div>
    <div>Max Uplift: <strong class="text-emerald-400">${fmtSignedUSD(opt.profit_vs_call_all, 0)}</strong> · ROI: <strong>${opt.roi_pct.toFixed(1)}%</strong></div>
  `;
}

function renderRoiCharts(sim) {
  const curve = sim.threshold_curve.filter((pt) => pt.threshold <= 0.65);
  const labels = curve.map((pt) => `${(pt.threshold * 100).toFixed(1)}%`);
  const profits = curve.map((pt) => pt.net_profit);
  const baseLine = curve.map(() => sim.call_all_baseline.net_profit);

  // Highlight closest point to active threshold
  const selT = sim.selected_strategy.threshold;
  let closestIdx = 0;
  let minDiff = Infinity;
  curve.forEach((pt, idx) => {
    const diff = Math.abs(pt.threshold - selT);
    if (diff < minDiff) {
      minDiff = diff;
      closestIdx = idx;
    }
  });
  const activePoints = curve.map((_, idx) => (idx === closestIdx ? sim.selected_strategy.net_profit : null));

  const ctx1 = document.getElementById("roi-profit-chart").getContext("2d");
  if (state.profitChart) state.profitChart.destroy();
  state.profitChart = new Chart(ctx1, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Model Net Profit ($)",
          data: profits,
          borderColor: "#0d9488",
          backgroundColor: "rgba(13, 148, 136, 0.12)",
          fill: true,
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 2.5,
        },
        {
          label: "Call Everyone Baseline",
          data: baseLine,
          borderColor: "#64748b",
          borderDash: [6, 4],
          pointRadius: 0,
          borderWidth: 1.6,
        },
        {
          label: "Your Active Strategy",
          data: activePoints,
          borderColor: "#e11d48",
          backgroundColor: "#e11d48",
          pointRadius: 7,
          showLine: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${fmtUSD(ctx.parsed.y, 0)}`,
          },
        },
      },
      scales: {
        x: { ticks: { maxTicksLimit: 10, font: { size: 10 } }, grid: { display: false } },
        y: {
          ticks: {
            font: { size: 10 },
            callback: (val) => fmtUSD(val, 0),
          },
        },
      },
    },
  });

  // Chart 2: Cumulative Gains vs Random
  const capCurve = sim.capacity_curve || [];
  const capLabels = ["0%", ...capCurve.map((c) => `${c.capacity_pct}%`)];
  const modelGains = [0, ...capCurve.map((c) => c.conversions_captured_pct)];
  const randomGains = [0, ...capCurve.map((c) => c.capacity_pct)];

  const ctx2 = document.getElementById("roi-gains-chart").getContext("2d");
  if (state.gainsChart) state.gainsChart.destroy();
  state.gainsChart = new Chart(ctx2, {
    type: "line",
    data: {
      labels: capLabels,
      datasets: [
        {
          label: "Calibrated Model Gains (%)",
          data: modelGains,
          borderColor: "#2563eb",
          backgroundColor: "rgba(37, 99, 235, 0.10)",
          fill: true,
          tension: 0.25,
          pointRadius: 3,
          borderWidth: 2.5,
        },
        {
          label: "Random Calling (%)",
          data: randomGains,
          borderColor: "#94a3b8",
          borderDash: [5, 4],
          pointRadius: 0,
          borderWidth: 1.5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(1)}%`,
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "% of Lead List Called", font: { size: 11 } }, grid: { display: false } },
        y: {
          min: 0,
          max: 100,
          title: { display: true, text: "% of Actual Subscribers Captured", font: { size: 11 } },
          ticks: { callback: (v) => `${v}%` },
        },
      },
    },
  });
}

// =========================================================================
// BOOTSTRAP
// =========================================================================
document.addEventListener("DOMContentLoaded", async () => {
  initNavigation();
  initFigureFilters();
  initSingleScorerForm();
  initBatchControls();
  initRoiSimulator();

  try {
    await loadModelInfo();
  } catch (err) {
    console.error("Dashboard initialization error:", err);
  }
});
