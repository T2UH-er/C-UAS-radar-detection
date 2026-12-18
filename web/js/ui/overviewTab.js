/**
 * overviewTab.js — Overview, Interactive 6-Stage DSP Pipeline, Nyquist Budget,
 * Baseline/Advanced Parameters, Defense FAQ, and Team 3C Roster.
 */

import { getLang, t } from "../i18n/i18n.js";

const PIPELINE_STEPS = [
  {
    id: "s0",
    shortKey: "pipe_s0_short",
    tagKey: "pipe_s0_tag",
    titleKey: "pipe_s0_title",
    bodyKey: "pipe_s0_body",
    formula: "S_sym(k) = min(P̄(+kΔf), P̄(−kΔf))  →  fc_notch = min(210, max(120, edge + 35)) Hz",
    params: "clutter_adaptive=true · detect=6.0 dB · edge=4.5 dB · target_peak_margin=8.0 dB",
    badge: "adv",
  },
  {
    id: "s1",
    shortKey: "pipe_s1_short",
    tagKey: "pipe_s1_tag",
    titleKey: "pipe_s1_title",
    bodyKey: "pipe_s1_body",
    formula: "f_coarse = argmax P̄_STFT(f)   →   f_body = argmax_{|f−f_coarse| ≤ Δf} |FFT_{16384}(x·w_Hann)|",
    params: "STFT bin = 39.06 Hz · Refined FFT grid = 0.61 Hz",
    badge: "base",
  },
  {
    id: "s2",
    shortKey: "pipe_s2_short",
    tagKey: "pipe_s2_tag",
    titleKey: "pipe_s2_title",
    bodyKey: "pipe_s2_body",
    formula: "y[n] = HPF_{Butter,4,50Hz} { x[n] · exp(−j 2π f_body n / fs) }  (zero-phase sosfiltfilt)",
    params: "highpass_order=4 · body_highpass_hz=50.0 Hz · zero-phase SOS",
    badge: "base",
  },
  {
    id: "s3",
    shortKey: "pipe_s3_short",
    tagKey: "pipe_s3_tag",
    titleKey: "pipe_s3_title",
    bodyKey: "pipe_s3_body",
    formula: "S_md[k, m] = STFT_{Hann}(y)  ∈  ℂ^{256 × 309},   Δt = 3.2 ms,   Δf_grid = 39.0625 Hz",
    params: "window=Periodic Hann · nperseg=128 (12.8 ms) · noverlap=96 (75%) · hop=32 · nfft=256",
    badge: "lock",
  },
  {
    id: "s4",
    shortKey: "pipe_s4_short",
    tagKey: "pipe_s4_tag",
    titleKey: "pipe_s4_title",
    bodyKey: "pipe_s4_body",
    formula: "B_mD = f_max − f_min  (P̄ > floor · 10^{k/10})   ∨   HarmonicGapComb(Welch 1024, FFT 1s)",
    params: "Base: median + 3.0 dB | Adv: p20 + 2.2 dB + Welch>1.5 / FFT>1.2",
    badge: "adv",
  },
  {
    id: "s5",
    shortKey: "pipe_s5_short",
    tagKey: "pipe_s5_tag",
    titleKey: "pipe_s5_title",
    bodyKey: "pipe_s5_body",
    formula: "class = 'uav' if (B_mD > T_0 ∨ Harm_UAV) else 'bird',   conf = σ(|B_mD − T_0| / 0.1 T_0)",
    params: "Baseline T0 = 2246.1 Hz · Advanced T0 = 1464.8 Hz",
    badge: "base",
  },
  {
    id: "s6",
    shortKey: "pipe_s6_short",
    tagKey: "pipe_s6_tag",
    titleKey: "pipe_s6_title",
    bodyKey: "pipe_s6_body",
    formula: "score(Δ) = mean_k L(±kΔ) − 1.15 · max_q mean_k L(±(k+q)Δ),   f_rot = Δ / N_b",
    params: "nfft=32768 (~0.31 Hz) · Adv search=[95, 305] Hz · fmin=80 Hz · step 0.25 → 0.01 Hz",
    badge: "adv",
  },
];

export function initOverviewTab(bundle, navigateTo) {
  let activeStepId = "s0";

  function renderPipeline() {
    const strip = document.getElementById("pipeline-steps");
    const detail = document.getElementById("pipeline-detail");
    if (!strip || !detail) return;

    strip.innerHTML = PIPELINE_STEPS.map(
      (s, idx) => `
      <button class="pipe-node ${s.id === activeStepId ? "active" : ""}" data-step="${s.id}">
        <span class="pipe-badge badge-${s.badge}">${t(s.tagKey)}</span>
        <span class="pipe-name">${t(s.shortKey)}</span>
      </button>
      ${idx < PIPELINE_STEPS.length - 1 ? '<span class="pipe-arrow" aria-hidden="true">→</span>' : ""}
    `
    ).join("");

    strip.querySelectorAll(".pipe-node").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeStepId = btn.dataset.step;
        renderPipeline();
      });
    });

    const cur = PIPELINE_STEPS.find((s) => s.id === activeStepId) || PIPELINE_STEPS[0];
    detail.innerHTML = `
      <div class="pipe-detail-head">
        <h4>${t(cur.titleKey)}</h4>
        <span class="pipe-badge badge-${cur.badge}">${t(cur.tagKey)}</span>
      </div>
      <p class="pipe-detail-body">${t(cur.bodyKey)}</p>
      <div class="formula-box"><code>${cur.formula}</code></div>
      <div class="pipe-params-line"><span>Config:</span> <code>${cur.params}</code></div>
    `;
  }

  function renderParamsTable() {
    const tbody = document.getElementById("params-table-body");
    if (!tbody) return;
    const baseCfg = bundle.configs.stft_baseline;
    const advCfg = bundle.configs.stft_advanced;
    const genBase = bundle.configs.baseline_generator;
    const isVi = getLang() === "vi";

    const rows = [
      [isVi ? "Loại radar & sóng mang fc" : "Radar type & carrier fc", "CW · 5.8 GHz (λ = 5.17 cm)", "CW · 5.8 GHz (λ = 5.17 cm)"],
      [isVi ? "Tần số lấy mẫu fs / thời lượng T" : "Sampling rate fs / duration T", "10 kHz (I/Q ±5 kHz) · 1.0 s (10,000 pts)", "10 kHz (I/Q ±5 kHz) · 1.0 s (10,000 pts)"],
      [isVi ? "STFT cố định (Baseline v1.0)" : "Locked STFT (Baseline v1.0)", "Hann · 128 / 96 (75%) / hop 32 / nfft 256", "Hann · 128 / 96 (75%) / hop 32 / nfft 256"],
      [isVi ? "Dải tốc độ rotor UAV f_rot" : "UAV rotor speed range f_rot", "80 – 130 Hz (4,800 – 7,800 RPM)", "50 – 150 Hz (3,000 – 9,000 RPM)"],
      [isVi ? "Điểm tán xạ (UAV / Chim)" : "Scatterers (UAV / Bird)", "UAV: 9 pts (1 body + 8 tips) · Bird: 5/7/9 pts", "UAV: 9 pts (3C) / 100 pts (3B) · Bird: 5–9 pts"],
      [isVi ? "Sàn nhiễu & Ngưỡng băng thông" : "Noise floor & BW threshold", `median + ${baseCfg.detector.bw_threshold_db} dB`, `percentile 20% + ${advCfg.detector.bw_threshold_db} dB`],
      [isVi ? "Ngưỡng phân loại T0" : "Classification threshold T0", `${baseCfg.detector.T0_hz} Hz`, `${advCfg.detector.T0_hz} Hz`],
      [isVi ? "Dải quét lược HERM & phạt" : "HERM comb range & penalty", `[${baseCfg.detector.rotor_search_hz.join(", ")}] Hz · fmin ${baseCfg.detector.rotor_line_fmin_hz} Hz · w=1.0`, `[${advCfg.detector.rotor_search_hz.join(", ")}] Hz · fmin ${advCfg.detector.rotor_line_fmin_hz} Hz · w=${advCfg.detector.comb_penalty_weight}`],
      [isVi ? "Lọc Clutter thích nghi & Lớp 3" : "Adaptive Clutter & 3rd Class", isVi ? "Tắt (clutter = 0)" : "Disabled (clutter = 0)", `Adaptive notch 120–210 Hz + '${isVi ? "clutter" : "clutter"}' class`],
      [isVi ? "Lược hài trừ khe trống (3B)" : "Harmonic Gap Comb (Team 3B)", isVi ? "Không" : "Disabled", `Welch 1024 (>${advCfg.advanced.harmonic_welch_threshold}) ∨ FFT 1s (>${advCfg.advanced.harmonic_fft_threshold})`],
      [isVi ? "Dải SNR huấn luyện & đánh giá" : "SNR range (AWGN)", `${genBase.from_baseline.snr_db_range[0]} → +${genBase.from_baseline.snr_db_range[1]} dB`, `${genBase.from_baseline.snr_db_range[0]} → +${genBase.from_baseline.snr_db_range[1]} dB`],
    ];

    tbody.innerHTML = rows
      .map(
        ([name, b, a]) => `
        <tr>
          <td><strong>${name}</strong></td>
          <td class="mono">${b}</td>
          <td class="mono accent-cell">${a}</td>
        </tr>`
      )
      .join("");
  }

  function renderFaq() {
    const container = document.getElementById("faq-list");
    if (!container) return;
    const items = [1, 2, 3, 4, 5];
    container.innerHTML = items
      .map(
        (n, i) => `
        <details class="faq-item" ${i === 0 ? "open" : ""}>
          <summary>${t(`faq_${n}_q`)}</summary>
          <p>${t(`faq_${n}_a`)}</p>
        </details>`
      )
      .join("");
  }

  function renderTeam() {
    const tbody = document.getElementById("team-table-body");
    if (!tbody) return;
    const members = bundle.team?.members || [];
    tbody.innerHTML = members
      .map(
        (m) => `
        <tr>
          <td><strong>${m.name}</strong></td>
          <td class="mono">${m.student_id}</td>
          <td>${m.responsibility}</td>
          <td><a href="https://github.com/${m.github}" target="_blank" rel="noopener" class="gh-link">@${m.github}</a></td>
        </tr>`
      )
      .join("");
  }

  // Hero CTA buttons
  document.getElementById("hero-go-demo")?.addEventListener("click", () => navigateTo("demo"));
  document.getElementById("hero-go-sim")?.addEventListener("click", () => navigateTo("simulator"));
  document.getElementById("hero-go-results")?.addEventListener("click", () => navigateTo("results"));

  function renderAll() {
    renderPipeline();
    renderParamsTable();
    renderFaq();
    renderTeam();
  }

  renderAll();
  return { onLangChange: renderAll, onThemeChange: () => {} };
}
