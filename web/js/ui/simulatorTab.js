/**
 * simulatorTab.js — Interactive Real-Time 3D CW Radar Micro-Doppler Simulator.
 * Synthesizes real complex I/Q signals in a Web Worker and runs both Baseline & Advanced DSP live.
 */

import { t } from "../i18n/i18n.js";
import { serializeToCsv } from "../dsp/validator.js";
import { drawCombScore, drawHermFft, drawMeanSpectrum, drawSpectrogram, drawWaveform } from "./plots.js";

const PRESETS = {
  std_uav: {
    target_type: "uav", rotor_freq_hz: 110, blade_length_m: 0.12, n_blades_per_rotor: 2,
    rotor_jitter_pct: 0, root_concentrated_3b: false,
    snr_db: 10, speed_mps: 10, aspect_angle_deg: 25, elevation_deg: 15, clutter_level: "none",
  },
  low_uav: {
    target_type: "uav", rotor_freq_hz: 52, blade_length_m: 0.12, n_blades_per_rotor: 2,
    rotor_jitter_pct: 0, root_concentrated_3b: false,
    snr_db: 0, speed_mps: 8, aspect_angle_deg: 20, elevation_deg: 18, clutter_level: "none",
  },
  alias_uav: {
    target_type: "uav", rotor_freq_hz: 158, blade_length_m: 0.12, n_blades_per_rotor: 2,
    rotor_jitter_pct: 0, root_concentrated_3b: false,
    snr_db: 12, speed_mps: 14, aspect_angle_deg: 5, elevation_deg: 5, clutter_level: "none",
  },
  uav_3b: {
    target_type: "uav", rotor_freq_hz: 105, blade_length_m: 0.12, n_blades_per_rotor: 2,
    rotor_jitter_pct: 0, root_concentrated_3b: true,
    snr_db: 4, speed_mps: 10, aspect_angle_deg: 25, elevation_deg: 15, clutter_level: "none",
  },
  bird: {
    target_type: "bird", flapping_freq_hz: 5, flap_amplitude_deg: 35, wing_length_m: 0.35, bird_scatter_points: 7,
    snr_db: 12, speed_mps: 9, aspect_angle_deg: 25, elevation_deg: 18, clutter_level: "none",
  },
  clutter: {
    target_type: "clutter", snr_db: 10, speed_mps: 0, aspect_angle_deg: 0, elevation_deg: 15, clutter_level: "medium",
  },
  uav_clutter: {
    target_type: "uav", rotor_freq_hz: 115, blade_length_m: 0.12, n_blades_per_rotor: 2,
    rotor_jitter_pct: 0, root_concentrated_3b: false,
    snr_db: 8, speed_mps: 12, aspect_angle_deg: 15, elevation_deg: 15, clutter_level: "high",
  },
};

export function initSimulatorTab(bundle, dspWorker, onSendToDemo) {
  const params = {
    ...PRESETS.std_uav,
    flapping_freq_hz: 5.0,
    flap_amplitude_deg: 35.0,
    wing_length_m: 0.35,
    bird_scatter_points: 7,
    seed: 2026,
  };

  let activeMode = "advanced";
  let colormap = "turbo";
  let p4Mode = "fft";
  let lastData = null;
  let lastF32 = null;
  let debounceTimer = null;
  let runSeq = 0;

  const el = (id) => document.getElementById(id);

  function syncInputsFromParams() {
    el("sim-target-type").value = params.target_type;
    el("sim-snr").value = params.snr_db;
    el("sim-speed").value = params.speed_mps;
    el("sim-aspect").value = params.aspect_angle_deg;
    el("sim-elev").value = params.elevation_deg;
    el("sim-frot").value = params.rotor_freq_hz;
    el("sim-blade-len").value = params.blade_length_m;
    el("sim-nblades").value = params.n_blades_per_rotor;
    el("sim-jitter").value = params.rotor_jitter_pct;
    el("sim-3b-mode").checked = Boolean(params.root_concentrated_3b);
    el("sim-flap-f").value = params.flapping_freq_hz;
    el("sim-flap-amp").value = params.flap_amplitude_deg;
    el("sim-wing-len").value = params.wing_length_m;
    el("sim-bird-pts").value = params.bird_scatter_points;
    el("sim-clutter").value = params.clutter_level;
    updateReadoutSpans();
    toggleTargetControlGroups();
  }

  function updateReadoutSpans() {
    el("val-sim-snr").textContent = `${params.snr_db} dB`;
    el("val-sim-speed").textContent = `${params.speed_mps} m/s`;
    el("val-sim-aspect").textContent = `${params.aspect_angle_deg}°`;
    el("val-sim-elev").textContent = `${params.elevation_deg}°`;
    el("val-sim-frot").textContent = `${params.rotor_freq_hz} Hz (${Math.round(params.rotor_freq_hz * 60)} RPM)`;
    el("val-sim-blade-len").textContent = `${Number(params.blade_length_m).toFixed(2)} m`;
    el("val-sim-jitter").textContent = `${params.rotor_jitter_pct}%`;
    el("val-sim-flap-f").textContent = `${params.flapping_freq_hz} Hz`;
    el("val-sim-flap-amp").textContent = `${params.flap_amplitude_deg}°`;
    el("val-sim-wing-len").textContent = `${Number(params.wing_length_m).toFixed(2)} m`;
  }

  function toggleTargetControlGroups() {
    el("sim-uav-controls")?.classList.toggle("hidden", params.target_type !== "uav");
    el("sim-bird-controls")?.classList.toggle("hidden", params.target_type !== "bird");
  }

  function scheduleRun(immediate = false) {
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(runSimulation, immediate ? 0 : 45);
  }

  async function runSimulation() {
    const seq = ++runSeq;
    // Clone configs and adapt n_blades_per_rotor if user tests 3-blade rotor
    const cfgBase = structuredClone(bundle.configs.stft_baseline);
    const cfgAdv = structuredClone(bundle.configs.stft_advanced);
    if (params.target_type === "uav" && params.n_blades_per_rotor === 3) {
      cfgBase.detector.n_blades_per_rotor = 3;
      cfgAdv.detector.n_blades_per_rotor = 3;
      cfgAdv.detector.rotor_search_hz = [140, 460];
    }

    const res = await dspWorker.call("simulate_and_detect", {
      simParams: { ...params },
      activeMode,
      cfgBaseline: cfgBase,
      cfgAdvanced: cfgAdv,
    });
    if (seq !== runSeq) return; // stale response superseded by newer slider move
    lastF32 = new Float32Array(res.interleaved);
    lastData = res;
    renderPhysicsBar();
    renderVerdictBar();
    renderPlots();
  }

  function renderPhysicsBar() {
    if (!lastData) return;
    const p = lastData.physics;
    const wrap = el("sim-physics-bar");
    const warn = el("sim-aliasing-banner");
    if (wrap) {
      wrap.innerHTML = `
        <div class="phys-pill"><span>${t("sim_phys_fbody")}</span><strong class="mono">${p.f_body_hz.toFixed(1)} Hz</strong></div>
        <div class="phys-pill"><span>${t("sim_phys_ftip")}</span><strong class="mono">±${p.f_tip_hz.toFixed(0)} Hz</strong></div>
        <div class="phys-pill"><span>${t("sim_phys_total")}</span><strong class="mono ${p.is_aliasing ? "bad-txt" : ""}">${p.f_total_max_hz.toFixed(0)} Hz</strong></div>
        <div class="phys-pill"><span>${t("sim_phys_margin")}</span><strong class="mono ${p.is_aliasing ? "bad-txt" : "ok-txt"}">${p.nyquist_margin_hz >= 0 ? "+" : ""}${p.nyquist_margin_hz.toFixed(0)} Hz</strong></div>
      `;
    }
    if (warn) {
      warn.classList.toggle("hidden", !p.is_aliasing);
      warn.textContent = `⚠ ${t("sim_aliasing_warn")}`;
    }
  }

  function renderVerdictBar() {
    if (!lastData) return;
    const wrap = el("sim-verdict-grid");
    if (!wrap) return;
    const tr = lastData.truth;
    const cards = [
      { key: "baseline", title: t("demo_cfg_base"), res: lastData.baseline, isAdv: false },
      { key: "advanced", title: t("demo_cfg_adv"), res: lastData.advanced, isAdv: true },
    ];

    wrap.innerHTML = cards
      .map(({ key, title, res, isAdv }) => {
        const cls = res.predicted_class || "—";
        const ok = cls === tr.class;
        const frotTxt = res.rotor_freq_hz !== null ? `${res.rotor_freq_hz.toFixed(2)} Hz` : "—";
        const clutTxt = !isAdv
          ? t("tel_clut_disabled")
          : res.clutter_filtered
          ? t("tel_clut_on", { hz: res.clutter_notch_hz.toFixed(0) })
          : t("tel_clut_off");

        return `
          <div class="compare-card ${activeMode === key ? "active-card" : ""}" data-sim-cfg="${key}">
            <div class="compare-head">
              <span class="cfg-label">${title}</span>
              <div class="pred-group">
                <span class="cls-badge cls-${cls}">${cls.toUpperCase()}</span>
                <span class="match-chip ${ok ? "ok" : "bad"}">${ok ? t("tel_match") : t("tel_mismatch")}</span>
              </div>
            </div>
            <div class="tel-grid compact">
              <div class="tel-item"><span class="tel-k">${t("tel_bw")}</span><span class="tel-v mono">${res.bandwidth_hz.toFixed(0)} Hz</span></div>
              <div class="tel-item"><span class="tel-k">${t("tel_frot")}</span><span class="tel-v mono">${frotTxt}</span></div>
              <div class="tel-item"><span class="tel-k">${t("tel_fbody")}</span><span class="tel-v mono">${res.f_body_hz.toFixed(1)} Hz</span></div>
              <div class="tel-item"><span class="tel-k">${t("tel_clutter")}</span><span class="tel-v mono small">${clutTxt}</span></div>
            </div>
          </div>`;
      })
      .join("");

    wrap.querySelectorAll(".compare-card").forEach((c) => {
      c.addEventListener("click", () => {
        const cfg = c.dataset.simCfg;
        if (cfg !== activeMode) {
          activeMode = cfg;
          syncModeBtns();
          scheduleRun(true);
        }
      });
    });
  }

  function renderPlots() {
    if (!lastData) return;
    const res = lastData[activeMode];
    if (!res?.maps) return;
    const m = res.maps;
    const p = lastData.physics;
    const tr = lastData.truth;

    drawSpectrogram(el("sim-canvas-raw"), {
      dataDb: m.rawDb, nFreq: m.nFreq, nTime: m.nTime, f: m.f, t: m.t, vmax: m.rawMax,
      dynRange: 60, colormap,
      title: t("plot_raw_title"), xLabel: t("plot_axis_time_s"), yLabel: t("plot_axis_freq_khz"),
      overlayLineHz: res.predicted_class !== "clutter" ? res.f_body_hz : null,
      overlayLabel: `f_body = ${res.f_body_hz.toFixed(0)} Hz`,
      notchBandHz: res.clutter_filtered ? res.clutter_notch_hz : null,
      readoutEl: el("sim-hover-readout"),
    });

    drawSpectrogram(el("sim-canvas-md"), {
      dataDb: m.mdDb, nFreq: m.nFreq, nTime: m.nTime, f: m.f, t: m.t, vmax: m.mdMax,
      dynRange: 50, colormap, maxTimeS: 0.2, timeUnit: "ms",
      title: `${t("plot_md_title")} (200 ms)`, xLabel: t("plot_axis_time_ms"), yLabel: t("plot_axis_md_khz"),
      readoutEl: el("sim-hover-readout"),
    });

    const floorDb = 10 * Math.log10(Math.max(res.noise_floor, 1e-20));
    const thrDb = floorDb + (res.bw_threshold_db ?? 3.0);
    drawMeanSpectrum(el("sim-canvas-pmean"), {
      f: m.f, pMeanDb: m.pMeanDb, noiseFloorDb: floorDb, thresholdDb: thrDb,
      fLoHz: res.f_lo_hz, fHiHz: res.f_hi_hz, bwHz: res.bandwidth_hz, T0Hz: res.threshold_T0_hz,
      title: t("plot_pmean_title"), xLabel: t("plot_axis_md_khz"), yLabel: t("plot_axis_power_db"),
      floorLabel: t("plot_legend_floor"), thrLabel: `${t("plot_legend_thr")} (+${res.bw_threshold_db} dB)`,
    });

    if (res.predicted_class === "uav" && m.fftDisp) {
      if (p4Mode === "comb" && m.combCurve) {
        drawCombScore(el("sim-canvas-p4"), {
          combCurve: m.combCurve,
          trueSpacingHz: tr.rotor_freq ? tr.rotor_freq * params.n_blades_per_rotor : null,
          title: t("plot_comb_title"), xLabel: t("plot_axis_delta_hz"), yLabel: t("plot_axis_score"),
        });
      } else {
        drawHermFft(el("sim-canvas-p4"), {
          fftDisp: m.fftDisp, spacingHz: res.line_spacing_hz, rotorFreqHz: res.rotor_freq_hz,
          nBlades: params.n_blades_per_rotor, fTipTheoryHz: tr.class === "uav" ? p.f_tip_hz : null,
          title: t("plot_herm_uav_title"), xLabel: t("plot_axis_md_khz"), yLabel: t("plot_axis_fft_db"),
          fTipLabel: t("plot_legend_ftip"), kDeltaLabel: t("plot_legend_kdelta"),
        });
      }
    } else {
      drawMeanSpectrum(el("sim-canvas-p4"), {
        f: m.f, pMeanDb: m.pMeanDb, noiseFloorDb: floorDb, thresholdDb: thrDb,
        fLoHz: res.f_lo_hz, fHiHz: res.f_hi_hz, bwHz: res.bandwidth_hz, T0Hz: null,
        zoomHz: 1000, wingTheoryHz: tr.class === "bird" ? p.f_tip_hz : null,
        wingLabel: t("plot_legend_wing"),
        title: t("plot_bird_zoom_title"), xLabel: t("plot_axis_md_hz"), yLabel: t("plot_axis_power_db"),
        floorLabel: t("plot_legend_floor"), thrLabel: `${t("plot_legend_thr")} (+${res.bw_threshold_db} dB)`,
      });
    }

    drawWaveform(el("sim-canvas-wave"), {
      waveI: m.waveI, waveQ: m.waveQ, fs: lastData.fs, title: t("sim_wave_title"),
    });
  }

  function syncModeBtns() {
    el("sim-cfg-base")?.classList.toggle("active", activeMode === "baseline");
    el("sim-cfg-adv")?.classList.toggle("active", activeMode === "advanced");
  }

  // Bind preset buttons
  document.querySelectorAll("[data-sim-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.simPreset];
      if (!p) return;
      Object.assign(params, p);
      syncInputsFromParams();
      scheduleRun(true);
    });
  });

  // Bind sliders & inputs
  const bindRange = (id, key, parse = Number) => {
    const input = el(id);
    if (!input) return;
    input.addEventListener("input", () => {
      params[key] = parse(input.value);
      updateReadoutSpans();
      scheduleRun(false);
    });
  };
  bindRange("sim-snr", "snr_db");
  bindRange("sim-speed", "speed_mps");
  bindRange("sim-aspect", "aspect_angle_deg");
  bindRange("sim-elev", "elevation_deg");
  bindRange("sim-frot", "rotor_freq_hz");
  bindRange("sim-blade-len", "blade_length_m");
  bindRange("sim-jitter", "rotor_jitter_pct");
  bindRange("sim-flap-f", "flapping_freq_hz");
  bindRange("sim-flap-amp", "flap_amplitude_deg");
  bindRange("sim-wing-len", "wing_length_m");

  el("sim-target-type")?.addEventListener("change", (e) => {
    params.target_type = e.target.value;
    toggleTargetControlGroups();
    scheduleRun(true);
  });
  el("sim-nblades")?.addEventListener("change", (e) => {
    params.n_blades_per_rotor = Number(e.target.value);
    scheduleRun(true);
  });
  el("sim-bird-pts")?.addEventListener("change", (e) => {
    params.bird_scatter_points = Number(e.target.value);
    scheduleRun(true);
  });
  el("sim-clutter")?.addEventListener("change", (e) => {
    params.clutter_level = e.target.value;
    scheduleRun(true);
  });
  el("sim-3b-mode")?.addEventListener("change", (e) => {
    params.root_concentrated_3b = e.target.checked;
    scheduleRun(true);
  });
  el("sim-seed-btn")?.addEventListener("click", () => {
    params.seed = Math.floor(Math.random() * 90000) + 1000;
    scheduleRun(true);
  });

  el("sim-cfg-base")?.addEventListener("click", () => {
    activeMode = "baseline";
    syncModeBtns();
    scheduleRun(true);
  });
  el("sim-cfg-adv")?.addEventListener("click", () => {
    activeMode = "advanced";
    syncModeBtns();
    scheduleRun(true);
  });
  el("sim-colormap")?.addEventListener("change", (e) => {
    colormap = e.target.value;
    renderPlots();
  });
  el("sim-p4-mode")?.addEventListener("change", (e) => {
    p4Mode = e.target.value;
    renderPlots();
  });

  el("sim-dl-csv")?.addEventListener("click", () => {
    if (!lastF32 || !lastData) return;
    const N = lastF32.length >> 1;
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < N; i++) { re[i] = lastF32[i * 2]; im[i] = lastF32[i * 2 + 1]; }
    const csv = serializeToCsv(re, im, lastData.fs);
    const fname = `STR_20261218_SIM_${params.target_type.toUpperCase()}.csv`;
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url; a.download = fname;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  el("sim-send-demo")?.addEventListener("click", () => {
    if (!lastF32 || !lastData || !onSendToDemo) return;
    onSendToDemo({
      sample_id: `SIM_${params.target_type.toUpperCase()}_${params.seed}`,
      fs: lastData.fs,
      f32: new Float32Array(lastF32),
      gt: {
        ...lastData.truth,
        fs_hz: lastData.fs,
        n_samples: lastF32.length >> 1,
      },
      format: "sim",
      validation: {
        sample_id: `SIM_${params.target_type.toUpperCase()}_${params.seed}`,
        fs: lastData.fs,
        n_samples: lastF32.length >> 1,
        shape: [1, lastF32.length >> 1],
        dtype: "complex64",
        format: "simulated",
        warnings: [],
      },
    });
  });

  syncInputsFromParams();
  syncModeBtns();

  let initialized = false;
  return {
    onActivate() {
      if (!initialized) {
        initialized = true;
        scheduleRun(true);
      } else {
        renderPlots();
      }
    },
    onLangChange() {
      renderPhysicsBar();
      renderVerdictBar();
      renderPlots();
    },
    onThemeChange: renderPlots,
    onResize: renderPlots,
  };
}
