/**
 * resultsTab.js — Official Experimental Benchmarks, Before/After Matrix,
 * Interactive T0 Threshold & ROC-AUC Explorer, Live Confusion Matrix,
 * Per-Sample Results Table (clickable -> Live Demo), and Matplotlib Figure Gallery.
 */

import { getLang, t } from "../i18n/i18n.js";
import {
  drawAccuracyVsSnr,
  drawBandwidthScatter,
  drawRocCurve,
  drawThresholdSweep,
} from "./plots.js";

const RUN_LABELS = {
  baseline_x_baseline: {
    vi: "Baseline v1.0 (20 mẫu) × stft_baseline",
    en: "Baseline v1.0 (20 samples) × stft_baseline",
  },
  baseline_x_advanced: {
    vi: "Baseline v1.0 (20 mẫu) × stft_advanced",
    en: "Baseline v1.0 (20 samples) × stft_advanced",
  },
  adv3c_x_baseline: {
    vi: "3C rotor_50_150 (100 mẫu) × stft_baseline [Trước]",
    en: "3C rotor_50_150 (100 samples) × stft_baseline [Before]",
  },
  adv3c_x_advanced: {
    vi: "3C rotor_50_150 (100 mẫu) × stft_advanced [Sau]",
    en: "3C rotor_50_150 (100 samples) × stft_advanced [After]",
  },
  team3b_x_advanced: {
    vi: "Chấm chéo 3B hard_100pts (100 mẫu) × stft_advanced",
    en: "Cross-Team 3B hard_100pts (100 samples) × stft_advanced",
  },
};

export function initResultsTab(bundle, onInspectSample) {
  let activeRunKey = "adv3c_x_advanced";
  let sweptT0 = bundle.benchmarks[activeRunKey]?.T0_hz ?? 1464.8;
  let tableFilter = "all";

  const el = (id) => document.getElementById(id);

  function renderSummaryMatrix() {
    const tbody = el("res-matrix-body");
    if (!tbody) return;
    const isVi = getLang() === "vi";
    tbody.innerHTML = bundle.summary_matrix
      .map((row) => {
        const hl = row.highlight === "after" ? "row-after" : row.highlight === "before" ? "row-before" : "";
        const mae =
          row.rotor_mae_hz !== null && row.rotor_mae_hz !== undefined
            ? `${row.rotor_mae_hz.toFixed(3)} Hz` + (row.rotor_rmse_hz ? ` <span class="muted">(${row.rotor_rmse_hz.toFixed(2)})</span>` : "")
            : "—";
        const auc = row.roc_auc !== null && row.roc_auc !== undefined ? row.roc_auc.toFixed(3) : "—";
        const tm = row.time_avg_ms !== null && row.time_avg_ms !== undefined ? `${row.time_avg_ms.toFixed(1)} ms` : "—";
        const selectable = Boolean(bundle.benchmarks[row.id]);
        return `
          <tr class="${hl} ${selectable ? "clickable-row" : ""}" ${selectable ? `data-pick-run="${row.id}"` : ""}>
            <td><strong>${isVi ? row.dataset_label_vi : row.dataset_label_en}</strong></td>
            <td class="mono">${row.config_label}</td>
            <td class="mono"><strong>${row.accuracy_pct.toFixed(1)}%</strong></td>
            <td class="mono">${row.uav_f1?.toFixed(3) ?? "—"}</td>
            <td class="mono">${row.bird_f1?.toFixed(3) ?? "—"}</td>
            <td class="mono">${mae}</td>
            <td class="mono">${auc}</td>
            <td class="mono">${tm}</td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-pick-run]").forEach((tr) => {
      tr.addEventListener("click", () => {
        selectRun(tr.dataset.pickRun);
      });
    });
  }

  function populateRunSelect() {
    const sel = el("res-run-select");
    if (!sel) return;
    const lang = getLang();
    sel.innerHTML = Object.entries(RUN_LABELS)
      .filter(([k]) => Boolean(bundle.benchmarks[k]))
      .map(
        ([k, lbl]) =>
          `<option value="${k}" ${k === activeRunKey ? "selected" : ""}>${lbl[lang]}</option>`
      )
      .join("");
  }

  function selectRun(key) {
    if (!bundle.benchmarks[key]) return;
    activeRunKey = key;
    sweptT0 = bundle.benchmarks[key].T0_hz ?? 1464.8;
    const sel = el("res-run-select");
    if (sel) sel.value = key;
    const slider = el("res-t0-slider");
    if (slider) slider.value = sweptT0;
    renderInteractiveExplorer();
    renderSampleTable();
  }

  function computeSweptStats(bm, T0) {
    const valid = bm.rows.filter((r) => r.bandwidth_hz !== null && (r.true_class === "uav" || r.true_class === "bird"));
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (const r of valid) {
      const predUav = r.bandwidth_hz > T0;
      if (r.true_class === "uav") {
        if (predUav) tp++; else fn++;
      } else {
        if (predUav) fp++; else tn++;
      }
    }
    const nPos = tp + fn || 1;
    const nNeg = tn + fp || 1;
    const acc = (100 * (tp + tn)) / (nPos + nNeg);
    const tpr = tp / nPos;
    const fpr = fp / nNeg;
    const precU = tp + fp > 0 ? tp / (tp + fp) : 0;
    const f1U = precU + tpr > 0 ? (2 * precU * tpr) / (precU + tpr) : 0;
    return { tp, fp, tn, fn, acc, tpr, fpr, precU, f1U };
  }

  function renderInteractiveExplorer() {
    const bm = bundle.benchmarks[activeRunKey];
    if (!bm) return;

    const sliderVal = el("res-t0-val");
    if (sliderVal) sliderVal.textContent = `${Number(sweptT0).toFixed(1)} Hz`;

    const safeEl = el("res-safe-band");
    const safeBand = bm.roc?.acc_100pct_T0_range_hz ?? null;
    if (safeEl) {
      safeEl.innerHTML = safeBand
        ? `${t("res_safe_band")} <strong class="mono ok-txt">${safeBand[0].toFixed(1)} – ${safeBand[1].toFixed(1)} Hz</strong>`
        : `<span class="muted">${t("res_no_safe_band")}</span>`;
    }

    const st = computeSweptStats(bm, sweptT0);
    const calPt = bm.roc ? { fpr: bm.roc.T0_fpr, tpr: bm.roc.T0_tpr } : null;

    // Live Confusion Matrix (bandwidth-swept for binary + note if 3B full harmonic differs)
    const cmWrap = el("res-cm-box");
    if (cmWrap) {
      const isCalibratedAndHarm = activeRunKey === "team3b_x_advanced" && Math.abs(sweptT0 - bm.T0_hz) < 1;
      const cm = isCalibratedAndHarm
        ? bm.confusion_matrix.rows_true_cols_pred
        : [
            [st.tp, st.fn, 0],
            [st.fp, st.tn, 0],
            [0, 0, 0],
          ];
      const dispAcc = isCalibratedAndHarm ? bm.accuracy_pct : st.acc;
      const dispF1 = isCalibratedAndHarm ? bm.per_class.uav.f1 : st.f1U;
      const modeTag = isCalibratedAndHarm ? "B + Harmonic Comb" : `B > ${sweptT0.toFixed(0)} Hz`;

      cmWrap.innerHTML = `
        <div class="cm-metrics-row">
          <div><span>Accuracy (${modeTag})</span><strong class="mono">${dispAcc.toFixed(1)}%</strong></div>
          <div><span>UAV F1</span><strong class="mono">${dispF1.toFixed(3)}</strong></div>
          <div><span>TPR / FPR</span><strong class="mono">${(st.tpr * 100).toFixed(0)}% / ${(st.fpr * 100).toFixed(0)}%</strong></div>
        </div>
        <table class="cm-table">
          <thead>
            <tr><th>${t("res_cm_true")} \\ ${t("res_cm_pred")}</th><th>UAV</th><th>Bird</th><th>Clutter</th></tr>
          </thead>
          <tbody>
            <tr><th>UAV</th><td class="cm-diag">${cm[0][0]}</td><td class="${cm[0][1] ? "cm-err" : ""}">${cm[0][1]}</td><td>${cm[0][2]}</td></tr>
            <tr><th>Bird</th><td class="${cm[1][0] ? "cm-err" : ""}">${cm[1][0]}</td><td class="cm-diag">${cm[1][1]}</td><td>${cm[1][2]}</td></tr>
            <tr><th>Clutter</th><td>${cm[2][0]}</td><td>${cm[2][1]}</td><td class="cm-diag">${cm[2][2]}</td></tr>
          </tbody>
        </table>
      `;
    }

    drawRocCurve(el("res-canvas-roc"), {
      curve: bm.roc?.curve || [],
      auc: bm.roc?.auc,
      activePoint: { fpr: st.fpr, tpr: st.tpr },
      calPoint: calPt,
      T0Hz: sweptT0,
      title: t("plot_roc_title"),
    });

    drawThresholdSweep(el("res-canvas-sweep"), {
      rows: bm.rows,
      activeT0: sweptT0,
      safeBand,
      title: t("plot_sweep_title"),
    });

    const canInspect = bm.has_signal_files !== false;
    drawBandwidthScatter(el("res-canvas-scatter"), {
      rows: bm.rows,
      activeT0: sweptT0,
      title: t("plot_scatter_title"),
      tooltipEl: el("res-scatter-tooltip"),
      onClickSample: canInspect ? onInspectSample : null,
    });

    drawAccuracyVsSnr(el("res-canvas-accsnr"), {
      rows: bm.rows,
      title: t("plot_accsnr_title"),
    });
  }

  function renderSampleTable() {
    const tbody = el("res-samples-body");
    const bm = bundle.benchmarks[activeRunKey];
    if (!tbody || !bm) return;
    const canInspect = bm.has_signal_files !== false;

    const filtered = bm.rows.filter((r) => {
      if (tableFilter === "errors") return !r.correct;
      if (tableFilter === "uav" || tableFilter === "bird") return r.true_class === tableFilter;
      return true;
    });

    tbody.innerHTML = filtered
      .map((r) => {
        const frotErr =
          r.true_f_rot_hz !== null && r.est_f_rot_hz !== null
            ? Math.abs(r.est_f_rot_hz - r.true_f_rot_hz)
            : null;
        const badFrot = frotErr !== null && frotErr > 1.0;
        return `
          <tr class="${!r.correct ? "row-before" : ""}">
            <td class="mono"><strong>${r.sample_id}</strong></td>
            <td class="mono">${r.snr_db !== null ? r.snr_db.toFixed(2) : "—"}</td>
            <td><span class="cls-badge cls-${r.true_class}">${r.true_class.toUpperCase()}</span></td>
            <td>
              <span class="cls-badge cls-${r.pred_class}">${r.pred_class.toUpperCase()}</span>
              <span class="match-chip ${r.correct ? "ok" : "bad"}">${r.correct ? "✓" : "✗"}</span>
            </td>
            <td class="mono">${r.bandwidth_hz !== null ? r.bandwidth_hz.toFixed(1) : "—"}</td>
            <td class="mono">${r.true_f_rot_hz !== null ? r.true_f_rot_hz.toFixed(2) : "—"}</td>
            <td class="mono ${badFrot ? "bad-txt" : ""}">${r.est_f_rot_hz !== null ? r.est_f_rot_hz.toFixed(2) : "—"}</td>
            <td>
              ${
                canInspect
                  ? `<button class="btn-tiny" data-inspect-sid="${r.sample_id}">${t("res_inspect")}</button>`
                  : '<span class="muted small">3B ext</span>'
              }
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-inspect-sid]").forEach((btn) => {
      btn.addEventListener("click", () => onInspectSample(btn.dataset.inspectSid));
    });
  }

  function renderFiguresGallery() {
    const grid = el("res-figures-grid");
    const modal = el("figure-modal");
    const modalImg = el("figure-modal-img");
    const modalCap = el("figure-modal-cap");
    if (!grid) return;

    grid.innerHTML = (bundle.figures || [])
      .map(
        (fig) => `
        <figure class="fig-card" data-fig-src="./${fig.file}" data-fig-key="${fig.key}">
          <img src="./${fig.file}" alt="${t(`fig_${fig.key}`)}" loading="lazy" />
          <figcaption>${t(`fig_${fig.key}`)}</figcaption>
        </figure>`
      )
      .join("");

    grid.querySelectorAll(".fig-card").forEach((card) => {
      card.addEventListener("click", () => {
        if (!modal || !modalImg || !modalCap) return;
        modalImg.src = card.dataset.figSrc;
        modalCap.textContent = t(`fig_${card.dataset.figKey}`);
        modal.classList.remove("hidden");
      });
    });
  }

  // Event listeners
  el("res-run-select")?.addEventListener("change", (e) => selectRun(e.target.value));
  el("res-t0-slider")?.addEventListener("input", (e) => {
    sweptT0 = Number(e.target.value);
    renderInteractiveExplorer();
  });
  el("res-t0-reset")?.addEventListener("click", () => {
    const bm = bundle.benchmarks[activeRunKey];
    sweptT0 = bm?.T0_hz ?? 1464.8;
    const slider = el("res-t0-slider");
    if (slider) slider.value = sweptT0;
    renderInteractiveExplorer();
  });
  el("res-table-filter")?.addEventListener("change", (e) => {
    tableFilter = e.target.value;
    renderSampleTable();
  });

  // Modal close
  el("figure-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "figure-modal" || e.target.id === "figure-modal-close") {
      el("figure-modal").classList.add("hidden");
    }
  });

  renderSummaryMatrix();
  populateRunSelect();
  renderFiguresGallery();
  renderSampleTable();

  return {
    onActivate() {
      const slider = el("res-t0-slider");
      if (slider) slider.value = sweptT0;
      renderInteractiveExplorer();
    },
    onLangChange() {
      renderSummaryMatrix();
      populateRunSelect();
      renderInteractiveExplorer();
      renderSampleTable();
      renderFiguresGallery();
    },
    onThemeChange: renderInteractiveExplorer,
    onResize: renderInteractiveExplorer,
  };
}
