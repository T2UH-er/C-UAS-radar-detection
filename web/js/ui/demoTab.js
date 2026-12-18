/**
 * demoTab.js — Live DSP Algorithm Demo, Side-by-Side Baseline vs Advanced Comparison,
 * Drag & Drop CSV/NPY (+JSON) Upload, and 4-Code Baseline v1.0 Validator.
 */

import { getLang, t } from "../i18n/i18n.js";
import { buildFaultFixture, serializeToCsv } from "../dsp/validator.js";
import { drawCombScore, drawHermFft, drawMeanSpectrum, drawSpectrogram } from "./plots.js";

const C0 = 299_792_458.0;

export function initDemoTab(bundle, dspWorker) {
  const signalCache = new Map(); // sample_id -> Float32Array (interleaved)
  const sampleIndex = new Map(); // sample_id -> { dataset, meta }

  for (const [dsId, ds] of Object.entries(bundle.datasets)) {
    for (const s of ds.samples) {
      sampleIndex.set(s.sample_id, { dataset: dsId, meta: s });
    }
  }

  const state = {
    sourceMode: "dataset", // 'dataset' | 'upload'
    datasetId: "rotor_50_150",
    classFilter: "all",
    searchText: "",
    selectedSampleId: "STR_20261215_421",
    activePlotConfig: "advanced", // 'baseline' | 'advanced'
    colormap: "turbo",
    mdZoomMs: 200, // 200 | 1000
    p4Mode: "fft", // 'fft' | 'comb'
    // Active loaded signal & results
    currentSignal: null, // { sample_id, fs, f32, gt, validation, format }
    lastResults: null,   // { baseline, advanced }
    lastError: null,
  };

  const els = {
    featuredWrap: document.getElementById("demo-featured-cases"),
    modeDatasetBtn: document.getElementById("demo-src-dataset"),
    modeUploadBtn: document.getElementById("demo-src-upload"),
    datasetPane: document.getElementById("demo-dataset-pane"),
    uploadPane: document.getElementById("demo-upload-pane"),
    dsSelect: document.getElementById("demo-ds-select"),
    clsFilter: document.getElementById("demo-class-filter"),
    searchInput: document.getElementById("demo-search-input"),
    sampleSelect: document.getElementById("demo-sample-select"),
    dropZone: document.getElementById("demo-drop-zone"),
    fileInput: document.getElementById("demo-file-input"),
    npyFsInput: document.getElementById("demo-npy-fs"),
    valBanner: document.getElementById("demo-validator-banner"),
    compareGrid: document.getElementById("demo-compare-grid"),
    plotCfgBase: document.getElementById("demo-plot-cfg-base"),
    plotCfgAdv: document.getElementById("demo-plot-cfg-adv"),
    cmapSelect: document.getElementById("demo-colormap"),
    mdZoomSelect: document.getElementById("demo-md-zoom"),
    p4ModeSelect: document.getElementById("demo-p4-mode"),
    hoverReadout: document.getElementById("demo-hover-readout"),
    cRaw: document.getElementById("demo-canvas-raw"),
    cMd: document.getElementById("demo-canvas-md"),
    cPmean: document.getElementById("demo-canvas-pmean"),
    cP4: document.getElementById("demo-canvas-p4"),
    dlCsvBtn: document.getElementById("demo-dl-csv"),
    dlJsonBtn: document.getElementById("demo-dl-json"),
  };

  function renderFeaturedCases() {
    if (!els.featuredWrap) return;
    const isVi = getLang() === "vi";
    els.featuredWrap.innerHTML = bundle.featured_cases
      .map(
        (fc) => `
        <button class="case-pill ${state.selectedSampleId === fc.sample_id && state.sourceMode === "dataset" ? "active" : ""}"
                data-sid="${fc.sample_id}" title="${isVi ? fc.desc_vi : fc.desc_en}">
          <span class="case-id mono">${fc.sample_id}</span>
          <span class="case-tag">${isVi ? fc.tag_vi : fc.tag_en}</span>
        </button>`
      )
      .join("");

    els.featuredWrap.querySelectorAll(".case-pill").forEach((btn) => {
      btn.addEventListener("click", () => loadSampleById(btn.dataset.sid));
    });
  }

  function populateDatasetControls() {
    const isVi = getLang() === "vi";
    if (els.dsSelect) {
      els.dsSelect.innerHTML = Object.values(bundle.datasets)
        .map((ds) => `<option value="${ds.id}" ${ds.id === state.datasetId ? "selected" : ""}>${isVi ? ds.name_vi : ds.name_en}</option>`)
        .join("");
    }
    populateSampleDropdown();
  }

  function populateSampleDropdown() {
    if (!els.sampleSelect) return;
    const ds = bundle.datasets[state.datasetId];
    const q = state.searchText.trim().toLowerCase();
    const filtered = ds.samples.filter((s) => {
      if (state.classFilter !== "all" && s.class !== state.classFilter) return false;
      if (q && !s.sample_id.toLowerCase().includes(q)) return false;
      return true;
    });

    els.sampleSelect.innerHTML = filtered
      .map((s) => {
        const frotStr = s.rotor_freq !== null ? ` · f_rot=${s.rotor_freq.toFixed(1)} Hz` : "";
        return `<option value="${s.sample_id}" ${s.sample_id === state.selectedSampleId ? "selected" : ""}>
          ${s.sample_id}  [${s.class.toUpperCase()}]  SNR=${s.snr_db} dB${frotStr}
        </option>`;
      })
      .join("");

    if (filtered.length && !filtered.some((s) => s.sample_id === state.selectedSampleId)) {
      state.selectedSampleId = filtered[0].sample_id;
      els.sampleSelect.value = state.selectedSampleId;
    }
  }

  async function fetchSignalF32(sampleId) {
    if (signalCache.has(sampleId)) return signalCache.get(sampleId);
    const resp = await fetch(`./data/signals/${sampleId}.f32`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${sampleId}.f32`);
    const buf = await resp.arrayBuffer();
    const f32 = new Float32Array(buf);
    signalCache.set(sampleId, f32);
    return f32;
  }

  async function loadSampleById(sampleId) {
    const entry = sampleIndex.get(sampleId);
    if (!entry) return;
    state.sourceMode = "dataset";
    state.datasetId = entry.dataset;
    state.selectedSampleId = sampleId;
    state.classFilter = "all";
    state.searchText = "";
    if (els.clsFilter) els.clsFilter.value = "all";
    if (els.searchInput) els.searchInput.value = "";
    syncSourceModeUi();
    populateDatasetControls();
    renderFeaturedCases();

    state.lastError = null;
    try {
      const f32 = await fetchSignalF32(sampleId);
      state.currentSignal = {
        sample_id: sampleId,
        fs: entry.meta.fs_hz,
        f32,
        gt: entry.meta,
        format: entry.meta.format,
        validation: {
          sample_id: sampleId,
          fs: entry.meta.fs_hz,
          n_samples: entry.meta.n_samples,
          shape: [1, entry.meta.n_samples],
          dtype: "complex64",
          format: entry.meta.format,
          warnings: [],
        },
      };
      await runDetectionOnCurrent();
    } catch (err) {
      state.lastError = { code: "load_error", message: err.message };
      renderValidatorBanner();
    }
  }

  async function loadCustomSignal(sampleObj) {
    state.sourceMode = "upload";
    syncSourceModeUi();
    state.lastError = null;
    state.currentSignal = sampleObj;
    await runDetectionOnCurrent();
  }

  async function runDetectionOnCurrent() {
    if (!state.currentSignal) return;
    const copyBuf = state.currentSignal.f32.slice().buffer;
    const data = await dspWorker.call(
      "detect_dual",
      {
        interleaved: copyBuf,
        fs: state.currentSignal.fs,
        activeMode: state.activePlotConfig,
        cfgBaseline: bundle.configs.stft_baseline,
        cfgAdvanced: bundle.configs.stft_advanced,
      },
      [copyBuf]
    );
    state.lastResults = data;
    renderValidatorBanner();
    renderComparisonCards();
    renderPlots();
  }

  async function handleFileUpload(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const sigFile = files.find((f) => /\.(csv|npy)$/i.test(f.name)) || files[0];
    const metaFile = files.find((f) => /\.json$/i.test(f.name)) || null;
    const fsOverride = Number(els.npyFsInput?.value) || 10000.0;

    state.lastError = null;
    try {
      let signalText = null;
      let signalBuffer = null;
      const transfers = [];
      if (sigFile.name.toLowerCase().endsWith(".npy")) {
        signalBuffer = await sigFile.arrayBuffer();
        transfers.push(signalBuffer);
      } else {
        signalText = await sigFile.text();
      }
      let metaJson = null;
      if (metaFile) {
        metaJson = JSON.parse(await metaFile.text());
      }

      const res = await dspWorker.call(
        "validate_and_detect",
        {
          upload: {
            signalFilename: sigFile.name,
            signalText,
            signalBuffer,
            metaFilename: metaFile?.name ?? null,
            metaJson,
            fsOverride,
          },
          activeMode: state.activePlotConfig,
          cfgBaseline: bundle.configs.stft_baseline,
          cfgAdvanced: bundle.configs.stft_advanced,
        },
        transfers
      );

      state.currentSignal = {
        sample_id: res.validation.sample_id,
        fs: res.validation.fs,
        f32: new Float32Array(res.interleaved),
        gt: null,
        format: res.validation.format,
        validation: res.validation,
      };
      state.lastResults = { baseline: res.baseline, advanced: res.advanced };
      renderValidatorBanner();
      renderComparisonCards();
      renderPlots();
    } catch (err) {
      state.lastError = err;
      renderValidatorBanner();
    }
  }

  async function triggerFaultFixture(code) {
    state.sourceMode = "upload";
    syncSourceModeUi();
    state.lastError = null;
    try {
      const fixture = buildFaultFixture(code);
      await dspWorker.call("validate_and_detect", {
        upload: fixture,
        activeMode: state.activePlotConfig,
        cfgBaseline: bundle.configs.stft_baseline,
        cfgAdvanced: bundle.configs.stft_advanced,
      });
    } catch (err) {
      state.lastError = err;
      renderValidatorBanner();
    }
  }

  function renderValidatorBanner() {
    if (!els.valBanner) return;
    if (state.lastError) {
      els.valBanner.className = "val-banner val-error";
      els.valBanner.innerHTML = `
        <div class="val-title">
          <span class="val-pill err-pill">${state.lastError.code || "error"}</span>
          <strong>${t("demo_val_fail")}</strong>
        </div>
        <div class="val-msg mono">${state.lastError.message}</div>
      `;
      return;
    }
    const v = state.currentSignal?.validation;
    if (!v) return;
    const warnHtml = v.warnings?.length
      ? `<div class="val-warn">⚠ ${v.warnings.join(" | ")}</div>`
      : "";
    const gt = state.currentSignal.gt;
    const gtInfo = gt
      ? ` · GT: <strong>${gt.class.toUpperCase()}</strong> · SNR=${gt.snr_db} dB` +
        (gt.rotor_freq ? ` · f_rot=${gt.rotor_freq.toFixed(2)} Hz` : "") +
        ` · el=${gt.elevation_deg}°`
      : "";
    els.valBanner.className = "val-banner val-ok";
    els.valBanner.innerHTML = `
      <div class="val-title">
        <span class="val-pill ok-pill">PASS</span>
        <strong>${t("demo_val_pass")}</strong>
      </div>
      <div class="val-msg mono">
        ${v.sample_id} (.${v.format}) · shape=[${v.shape.join(", ")}] · ${v.dtype} · fs=${v.fs.toFixed(0)} Hz${gtInfo}
      </div>
      ${warnHtml}
    `;
  }

  function renderComparisonCards() {
    if (!els.compareGrid || !state.lastResults) return;
    const gt = state.currentSignal?.gt;
    const cards = [
      { key: "baseline", title: t("demo_cfg_base"), res: state.lastResults.baseline, isAdv: false },
      { key: "advanced", title: t("demo_cfg_adv"), res: state.lastResults.advanced, isAdv: true },
    ];

    els.compareGrid.innerHTML = cards
      .map(({ key, title, res, isAdv }) => {
        const cls = res.predicted_class || "—";
        const isCorrect = gt ? cls === gt.class : null;
        const matchTag =
          isCorrect === null
            ? ""
            : `<span class="match-chip ${isCorrect ? "ok" : "bad"}">${isCorrect ? t("tel_match") : t("tel_mismatch")}</span>`;

        const frotStr =
          res.rotor_freq_hz !== null
            ? `${res.rotor_freq_hz.toFixed(2)} Hz <span class="muted">(${Math.round(res.rotor_freq_hz * 60)} RPM)</span>`
            : "—";
        let frotErrHtml = "";
        if (gt?.rotor_freq && res.rotor_freq_hz !== null) {
          const err = Math.abs(res.rotor_freq_hz - gt.rotor_freq);
          const bad = err > 1.0;
          frotErrHtml = `<div class="sub-err ${bad ? "bad" : "ok"}">${t("tel_err_prefix")}: ${err.toFixed(2)} Hz</div>`;
        }

        const fbodyErr =
          gt?.true_body_doppler_hz !== undefined && gt?.true_body_doppler_hz !== null
            ? `<div class="sub-err muted">GT: ${gt.true_body_doppler_hz.toFixed(1)} Hz</div>`
            : "";

        let clutStatus = t("tel_clut_disabled");
        if (isAdv) {
          clutStatus = res.clutter_filtered
            ? `<span class="warn-txt">${t("tel_clut_on", { hz: res.clutter_notch_hz.toFixed(0) })}</span>`
            : t("tel_clut_off");
        }

        const srcLabel =
          res.decision_source === "harmonic_comb"
            ? t("tel_src_harm")
            : res.decision_source === "clutter_only"
            ? t("tel_src_clut")
            : t("tel_src_bw");

        const harmTxt =
          res.harmonic_welch_score !== null
            ? `${res.harmonic_welch_score.toFixed(2)} / ${res.harmonic_fft_score.toFixed(2)}`
            : "—";

        const active = state.activePlotConfig === key;
        return `
          <div class="compare-card ${active ? "active-card" : ""}" data-select-cfg="${key}">
            <div class="compare-head">
              <span class="cfg-label">${title}</span>
              <div class="pred-group">
                <span class="cls-badge cls-${cls}">${cls.toUpperCase()}</span>
                ${matchTag}
              </div>
            </div>
            <div class="tel-grid">
              <div class="tel-item">
                <span class="tel-k">${t("tel_bw")}</span>
                <span class="tel-v mono">${res.bandwidth_hz.toFixed(1)} Hz <span class="muted">/ T0 ${res.threshold_T0_hz}</span></span>
                <div class="sub-err muted">${srcLabel}</div>
              </div>
              <div class="tel-item">
                <span class="tel-k">${t("tel_frot")}</span>
                <span class="tel-v mono">${frotStr}</span>
                ${frotErrHtml}
              </div>
              <div class="tel-item">
                <span class="tel-k">${t("tel_fbody")}</span>
                <span class="tel-v mono">${res.f_body_hz.toFixed(1)} Hz</span>
                ${fbodyErr}
              </div>
              <div class="tel-item">
                <span class="tel-k">${t("tel_conf")}</span>
                <span class="tel-v mono">${res.confidence_score !== null ? (res.confidence_score * 100).toFixed(1) + "%" : "—"}</span>
                <div class="conf-bar"><span style="width:${((res.confidence_score || 0) * 100).toFixed(1)}%"></span></div>
              </div>
              <div class="tel-item">
                <span class="tel-k">${t("tel_clutter")}</span>
                <span class="tel-v mono small">${clutStatus}</span>
              </div>
              <div class="tel-item">
                <span class="tel-k">${isAdv ? t("tel_harm") : t("tel_time")}</span>
                <span class="tel-v mono small">${isAdv ? harmTxt + ` · ${res.processing_time_ms.toFixed(1)} ms` : `${res.processing_time_ms.toFixed(1)} ms`}</span>
              </div>
            </div>
          </div>`;
      })
      .join("");

    els.compareGrid.querySelectorAll(".compare-card").forEach((card) => {
      card.addEventListener("click", () => {
        const cfg = card.dataset.selectCfg;
        if (cfg !== state.activePlotConfig) {
          state.activePlotConfig = cfg;
          syncPlotCfgBtns();
          runDetectionOnCurrent();
        }
      });
    });
  }

  function renderPlots() {
    if (!state.lastResults || !state.currentSignal) return;
    const res = state.lastResults[state.activePlotConfig];
    if (!res?.maps) return;
    const m = res.maps;
    const gt = state.currentSignal.gt;
    const fs = state.currentSignal.fs;

    // (a) Raw STFT
    drawSpectrogram(els.cRaw, {
      dataDb: m.rawDb,
      nFreq: m.nFreq,
      nTime: m.nTime,
      f: m.f,
      t: m.t,
      vmax: m.rawMax,
      dynRange: 60,
      colormap: state.colormap,
      title: `${t("plot_raw_title")} — ${state.currentSignal.sample_id}`,
      xLabel: t("plot_axis_time_s"),
      yLabel: t("plot_axis_freq_khz"),
      overlayLineHz: res.predicted_class !== "clutter" ? res.f_body_hz : null,
      overlayLabel: `f_body = ${res.f_body_hz.toFixed(0)} Hz`,
      notchBandHz: res.clutter_filtered ? res.clutter_notch_hz : null,
      readoutEl: els.hoverReadout,
    });

    // (b) Micro-Doppler STFT
    const zoomS = state.mdZoomMs >= 1000 ? null : state.mdZoomMs / 1000;
    drawSpectrogram(els.cMd, {
      dataDb: m.mdDb,
      nFreq: m.nFreq,
      nTime: m.nTime,
      f: m.f,
      t: m.t,
      vmax: m.mdMax,
      dynRange: 50,
      colormap: state.colormap,
      maxTimeS: zoomS,
      timeUnit: zoomS ? "ms" : "s",
      title: `${t("plot_md_title")} (${state.mdZoomMs} ms)`,
      xLabel: zoomS ? t("plot_axis_time_ms") : t("plot_axis_time_s"),
      yLabel: t("plot_axis_md_khz"),
      readoutEl: els.hoverReadout,
    });

    // (c) Mean Spectrum P_mean + Bandwidth
    const floorDb = 10 * Math.log10(Math.max(res.noise_floor, 1e-20));
    const thrDb = floorDb + (res.bw_threshold_db ?? 3.0);
    drawMeanSpectrum(els.cPmean, {
      f: m.f,
      pMeanDb: m.pMeanDb,
      noiseFloorDb: floorDb,
      thresholdDb: thrDb,
      fLoHz: res.f_lo_hz,
      fHiHz: res.f_hi_hz,
      bwHz: res.bandwidth_hz,
      T0Hz: res.threshold_T0_hz,
      title: t("plot_pmean_title"),
      xLabel: t("plot_axis_md_khz"),
      yLabel: t("plot_axis_power_db"),
      floorLabel: t("plot_legend_floor"),
      thrLabel: `${t("plot_legend_thr")} (+${res.bw_threshold_db} dB)`,
    });

    // (d) UAV 1s FFT HERM / Comb Score OR Bird/Clutter zoomed +-1 kHz
    const lam = C0 / (bundle.configs.baseline_generator.from_baseline.fc_hz || 5.8e9);
    const LBlade = bundle.configs.baseline_generator.agreed_supplement.drone.blade_length_m || 0.12;
    const fFlap = bundle.configs.baseline_generator.from_baseline.bird.flapping_freq_hz || 5.0;

    if (res.predicted_class === "uav" && m.fftDisp) {
      if (state.p4Mode === "comb" && m.combCurve) {
        drawCombScore(els.cP4, {
          combCurve: m.combCurve,
          trueSpacingHz: gt?.rotor_freq ? gt.rotor_freq * 2 : null,
          title: t("plot_comb_title"),
          xLabel: t("plot_axis_delta_hz"),
          yLabel: t("plot_axis_score"),
        });
      } else {
        const fTipTheory =
          gt?.rotor_freq && gt?.elevation_deg !== null && gt?.elevation_deg !== undefined
            ? (2 * 2 * Math.PI * gt.rotor_freq * LBlade * Math.cos((gt.elevation_deg * Math.PI) / 180)) / lam
            : null;
        drawHermFft(els.cP4, {
          fftDisp: m.fftDisp,
          spacingHz: res.line_spacing_hz,
          rotorFreqHz: res.rotor_freq_hz,
          nBlades: 2,
          fTipTheoryHz: fTipTheory,
          title: t("plot_herm_uav_title"),
          xLabel: t("plot_axis_md_khz"),
          yLabel: t("plot_axis_fft_db"),
          fTipLabel: t("plot_legend_ftip"),
          kDeltaLabel: t("plot_legend_kdelta"),
        });
      }
    } else {
      const fWingTheory =
        gt?.class === "bird" && gt?.flap_amplitude_deg && gt?.wing_length_m
          ? (2 * ((gt.flap_amplitude_deg * Math.PI) / 180) * 2 * Math.PI * fFlap * gt.wing_length_m) / lam
          : null;
      drawMeanSpectrum(els.cP4, {
        f: m.f,
        pMeanDb: m.pMeanDb,
        noiseFloorDb: floorDb,
        thresholdDb: thrDb,
        fLoHz: res.f_lo_hz,
        fHiHz: res.f_hi_hz,
        bwHz: res.bandwidth_hz,
        T0Hz: null,
        zoomHz: 1000,
        wingTheoryHz: fWingTheory,
        wingLabel: t("plot_legend_wing"),
        title: t("plot_bird_zoom_title"),
        xLabel: t("plot_axis_md_hz"),
        yLabel: t("plot_axis_power_db"),
        floorLabel: t("plot_legend_floor"),
        thrLabel: `${t("plot_legend_thr")} (+${res.bw_threshold_db} dB)`,
      });
    }
  }

  function syncSourceModeUi() {
    const isDs = state.sourceMode === "dataset";
    els.modeDatasetBtn?.classList.toggle("active", isDs);
    els.modeUploadBtn?.classList.toggle("active", !isDs);
    els.datasetPane?.classList.toggle("hidden", !isDs);
    els.uploadPane?.classList.toggle("hidden", isDs);
  }

  function syncPlotCfgBtns() {
    els.plotCfgBase?.classList.toggle("active", state.activePlotConfig === "baseline");
    els.plotCfgAdv?.classList.toggle("active", state.activePlotConfig === "advanced");
  }

  // Event bindings
  els.modeDatasetBtn?.addEventListener("click", () => {
    state.sourceMode = "dataset";
    syncSourceModeUi();
    renderFeaturedCases();
  });
  els.modeUploadBtn?.addEventListener("click", () => {
    state.sourceMode = "upload";
    syncSourceModeUi();
    renderFeaturedCases();
  });

  els.dsSelect?.addEventListener("change", () => {
    state.datasetId = els.dsSelect.value;
    populateSampleDropdown();
    if (els.sampleSelect?.value) loadSampleById(els.sampleSelect.value);
  });
  els.clsFilter?.addEventListener("change", () => {
    state.classFilter = els.clsFilter.value;
    populateSampleDropdown();
    if (els.sampleSelect?.value) loadSampleById(els.sampleSelect.value);
  });
  els.searchInput?.addEventListener("input", () => {
    state.searchText = els.searchInput.value;
    populateSampleDropdown();
  });
  els.sampleSelect?.addEventListener("change", () => {
    if (els.sampleSelect.value) loadSampleById(els.sampleSelect.value);
  });

  // Upload & Drag/Drop
  els.fileInput?.addEventListener("change", () => handleFileUpload(els.fileInput.files));
  if (els.dropZone) {
    els.dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropZone.classList.add("drag-over");
    });
    els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("drag-over"));
    els.dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("drag-over");
      handleFileUpload(e.dataTransfer.files);
    });
  }

  document.querySelectorAll("[data-fault-code]").forEach((btn) => {
    btn.addEventListener("click", () => triggerFaultFixture(btn.dataset.faultCode));
  });

  els.plotCfgBase?.addEventListener("click", () => {
    if (state.activePlotConfig !== "baseline") {
      state.activePlotConfig = "baseline";
      syncPlotCfgBtns();
      runDetectionOnCurrent();
    }
  });
  els.plotCfgAdv?.addEventListener("click", () => {
    if (state.activePlotConfig !== "advanced") {
      state.activePlotConfig = "advanced";
      syncPlotCfgBtns();
      runDetectionOnCurrent();
    }
  });
  els.cmapSelect?.addEventListener("change", () => {
    state.colormap = els.cmapSelect.value;
    renderPlots();
  });
  els.mdZoomSelect?.addEventListener("change", () => {
    state.mdZoomMs = Number(els.mdZoomSelect.value);
    renderPlots();
  });
  els.p4ModeSelect?.addEventListener("change", () => {
    state.p4Mode = els.p4ModeSelect.value;
    renderPlots();
  });

  // Downloads
  els.dlCsvBtn?.addEventListener("click", () => {
    if (!state.currentSignal?.f32) return;
    const f32 = state.currentSignal.f32;
    const N = f32.length >> 1;
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < N; i++) { re[i] = f32[i * 2]; im[i] = f32[i * 2 + 1]; }
    const csv = serializeToCsv(re, im, state.currentSignal.fs);
    downloadBlob(new Blob([csv], { type: "text/csv;charset=utf-8" }), `${state.currentSignal.sample_id}.csv`);
  });

  els.dlJsonBtn?.addEventListener("click", () => {
    if (!state.lastResults || !state.currentSignal) return;
    const r = state.lastResults[state.activePlotConfig];
    const out = {
      sample_id: state.currentSignal.sample_id,
      config: state.activePlotConfig === "advanced" ? "configs/stft_advanced.json" : "configs/stft_baseline.json",
      predicted_class: r.predicted_class,
      confidence_score: r.confidence_score !== null ? Number(r.confidence_score.toFixed(4)) : null,
      estimated_doppler_shift_hz: Number(r.f_body_hz.toFixed(2)),
      estimated_rotor_freq_hz: r.rotor_freq_hz !== null ? Number(r.rotor_freq_hz.toFixed(2)) : null,
      processing_time_ms: Number(r.processing_time_ms.toFixed(2)),
      micro_doppler_bandwidth_hz: Number(r.bandwidth_hz.toFixed(1)),
      threshold_T0_hz: r.threshold_T0_hz,
    };
    downloadBlob(
      new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }),
      `${state.currentSignal.sample_id}_${state.activePlotConfig}.json`
    );
  });

  syncSourceModeUi();
  syncPlotCfgBtns();
  renderFeaturedCases();
  populateDatasetControls();

  let initialized = false;
  return {
    onActivate() {
      if (!initialized) {
        initialized = true;
        loadSampleById(state.selectedSampleId);
      } else {
        renderPlots();
      }
    },
    inspectSample(sampleId) {
      initialized = true;
      loadSampleById(sampleId);
    },
    inspectSimulated(sampleObj) {
      initialized = true;
      loadCustomSignal(sampleObj);
    },
    onLangChange() {
      renderFeaturedCases();
      populateDatasetControls();
      renderValidatorBanner();
      renderComparisonCards();
      renderPlots();
    },
    onThemeChange: renderPlots,
    onResize: renderPlots,
  };
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
