/**
 * plots.js — High-DPI Canvas 2D scientific visualization suite (zero external dependencies).
 * Provides: Spectrograms (Turbo/Jet/Viridis + hover crosshair), Mean Spectrum P(f),
 * 1s FFT HERM & Comb Score, Time-Domain Waveform, ROC, T0 Sweep, B-vs-SNR Scatter, Acc-vs-SNR.
 */

// ---------------------------------------------------------------------------
// Colormaps (256 x RGB Uint8Array)
// ---------------------------------------------------------------------------
function makeLut(stops) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
    lut[i * 3] = Math.round(s0[1] + f * (s1[1] - s0[1]));
    lut[i * 3 + 1] = Math.round(s0[2] + f * (s1[2] - s0[2]));
    lut[i * 3 + 2] = Math.round(s0[3] + f * (s1[3] - s0[3]));
  }
  return lut;
}

const COLORMAPS = {
  turbo: makeLut([
    [0.0, 48, 18, 59],
    [0.15, 65, 68, 170],
    [0.3, 42, 142, 240],
    [0.45, 27, 208, 213],
    [0.6, 122, 240, 102],
    [0.75, 240, 205, 58],
    [0.88, 245, 106, 28],
    [1.0, 122, 4, 3],
  ]),
  jet: makeLut([
    [0.0, 0, 0, 128],
    [0.125, 0, 0, 255],
    [0.375, 0, 255, 255],
    [0.625, 255, 255, 0],
    [0.875, 255, 0, 0],
    [1.0, 128, 0, 0],
  ]),
  viridis: makeLut([
    [0.0, 68, 1, 84],
    [0.25, 59, 82, 139],
    [0.5, 33, 145, 140],
    [0.75, 94, 201, 98],
    [1.0, 253, 231, 37],
  ]),
};

function getThemeColors() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return isLight
    ? {
        bg: "#ffffff",
        plotBg: "#f8fafc",
        text: "#0f172a",
        muted: "#475569",
        grid: "rgba(15, 23, 42, 0.10)",
        axis: "rgba(15, 23, 42, 0.30)",
        line: "#0f172a",
        uav: "#e11d48",
        bird: "#059669",
        clutter: "#d97706",
        accent: "#0284c7",
        accentFill: "rgba(2, 132, 199, 0.15)",
        goldFill: "rgba(245, 158, 11, 0.22)",
        birdFill: "rgba(5, 150, 105, 0.16)",
        uavFill: "rgba(225, 29, 72, 0.14)",
        crosshair: "rgba(15, 23, 42, 0.65)",
      }
    : {
        bg: "#0f172a",
        plotBg: "#0b1120",
        text: "#e2e8f0",
        muted: "#94a3b8",
        grid: "rgba(148, 163, 184, 0.13)",
        axis: "rgba(148, 163, 184, 0.35)",
        line: "#e2e8f0",
        uav: "#fb7185",
        bird: "#34d399",
        clutter: "#fbbf24",
        accent: "#38bdf8",
        accentFill: "rgba(56, 189, 248, 0.18)",
        goldFill: "rgba(251, 191, 36, 0.18)",
        birdFill: "rgba(52, 211, 153, 0.16)",
        uavFill: "rgba(251, 113, 133, 0.16)",
        crosshair: "rgba(248, 250, 252, 0.72)",
      };
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.round(rect.width || canvas.clientWidth || 480));
  const h = Math.max(180, Math.round(rect.height || canvas.clientHeight || 260));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h, dpr };
}

function niceTicks(min, max, targetCount = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min];
  const rawStep = (max - min) / Math.max(1, targetCount);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step;
  if (norm <= 1.2) step = 1 * mag;
  else if (norm <= 2.5) step = 2 * mag;
  else if (norm <= 5.5) step = 5 * mag;
  else step = 10 * mag;
  const start = Math.ceil((min - 1e-9) / step) * step;
  const ticks = [];
  for (let v = start; v <= max + 1e-9; v += step) {
    ticks.push(Math.abs(v) < 1e-10 ? 0 : v);
  }
  return ticks;
}

function fmtTick(v) {
  if (Math.abs(v) >= 1000) return String(Math.round(v));
  if (Number.isInteger(v)) return String(v);
  return Number(v.toFixed(2)).toString();
}

function drawAxesFrame(ctx, box, theme, { xMin, xMax, yMin, yMax, xLabel, yLabel, title, xTicks = null, yTicks = null }) {
  const { x, y, w, h } = box;
  ctx.fillStyle = theme.plotBg;
  ctx.fillRect(x, y, w, h);

  const xt = xTicks ?? niceTicks(xMin, xMax, 5);
  const yt = yTicks ?? niceTicks(yMin, yMax, 5);

  ctx.strokeStyle = theme.grid;
  ctx.lineWidth = 1;
  ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
  ctx.fillStyle = theme.muted;

  // Vertical grid & X ticks
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const tv of xt) {
    const px = x + ((tv - xMin) / (xMax - xMin)) * w;
    if (px < x - 1 || px > x + w + 1) continue;
    ctx.beginPath();
    ctx.moveTo(px, y);
    ctx.lineTo(px, y + h);
    ctx.stroke();
    ctx.fillText(fmtTick(tv), px, y + h + 5);
  }

  // Horizontal grid & Y ticks
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tv of yt) {
    const py = y + h - ((tv - yMin) / (yMax - yMin)) * h;
    if (py < y - 1 || py > y + h + 1) continue;
    ctx.beginPath();
    ctx.moveTo(x, py);
    ctx.lineTo(x + w, py);
    ctx.stroke();
    ctx.fillText(fmtTick(tv), x - 6, py);
  }

  // Border
  ctx.strokeStyle = theme.axis;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  // Title
  if (title) {
    ctx.fillStyle = theme.text;
    ctx.font = "600 12px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(title, x, 7);
  }

  // Axis labels
  ctx.fillStyle = theme.muted;
  ctx.font = "11px 'Inter', system-ui, sans-serif";
  if (xLabel) {
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(xLabel, x + w / 2, box.canvasH - 3);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(12, y + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
}

function drawLegend(ctx, box, theme, items, pos = "top-right") {
  if (!items || !items.length) return;
  ctx.font = "10.5px 'Inter', system-ui, sans-serif";
  let maxW = 0;
  for (const it of items) {
    const tw = ctx.measureText(it.label).width;
    if (tw > maxW) maxW = tw;
  }
  const pad = 7;
  const rowH = 15;
  const lw = maxW + 28 + pad * 2;
  const lh = items.length * rowH + pad * 1.6;
  const lx = pos.includes("left") ? box.x + 8 : box.x + box.w - lw - 8;
  const ly = pos.includes("bottom") ? box.y + box.h - lh - 8 : box.y + 8;

  ctx.save();
  ctx.fillStyle = theme.bg === "#ffffff" ? "rgba(255,255,255,0.88)" : "rgba(15,23,42,0.84)";
  ctx.strokeStyle = theme.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(lx, ly, lw, lh, 5);
  ctx.fill();
  ctx.stroke();

  items.forEach((it, idx) => {
    const cy = ly + pad + idx * rowH + 5;
    if (it.type === "box") {
      ctx.fillStyle = it.color;
      ctx.fillRect(lx + pad, cy - 4, 14, 8);
    } else if (it.type === "dot") {
      ctx.fillStyle = it.color;
      ctx.beginPath();
      ctx.arc(lx + pad + 7, cy, 3.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.strokeStyle = it.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(it.dash || []);
      ctx.beginPath();
      ctx.moveTo(lx + pad, cy);
      ctx.lineTo(lx + pad + 16, cy);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = theme.text;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, lx + pad + 21, cy);
  });
  ctx.restore();
}

// ---------------------------------------------------------------------------
// 1. Spectrogram Heatmap (with cached offscreen image + interactive crosshair)
// ---------------------------------------------------------------------------
export function drawSpectrogram(canvas, opts) {
  const {
    dataDb, nFreq, nTime, f, t, vmax, dynRange = 60,
    colormap = "turbo", maxTimeS = null, timeUnit = "s",
    title = "", xLabel = "", yLabel = "",
    overlayLineHz = null, overlayLabel = null,
    notchBandHz = null, readoutEl = null,
  } = opts;

  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 52, y: 26, w: w - 102, h: h - 62, canvasH: h };
  const tEnd = maxTimeS !== null ? Math.min(maxTimeS, t[nTime - 1]) : t[nTime - 1];
  const tStart = t[0];
  let nTimeVis = nTime;
  if (maxTimeS !== null) {
    nTimeVis = 1;
    while (nTimeVis < nTime && t[nTimeVis] <= maxTimeS) nTimeVis++;
  }

  const fMinK = f[0] / 1000;
  const fMaxK = -f[0] / 1000; // symmetric +-fs/2
  const vmin = vmax - dynRange;
  const lut = COLORMAPS[colormap] || COLORMAPS.turbo;

  // Build pixel buffer [nTimeVis x nFreq] (row 0 = top = highest freq)
  const off = document.createElement("canvas");
  off.width = nTimeVis;
  off.height = nFreq;
  const octx = off.getContext("2d");
  const img = octx.createImageData(nTimeVis, nFreq);
  const px = img.data;
  const invSpan = 255.0 / Math.max(dynRange, 1e-6);

  for (let fi = 0; fi < nFreq; fi++) {
    const destRow = (nFreq - 1 - fi) * nTimeVis;
    const srcRow = fi * nTime;
    for (let ti = 0; ti < nTimeVis; ti++) {
      const v = dataDb[srcRow + ti];
      const idx = Math.max(0, Math.min(255, Math.round((v - vmin) * invSpan)));
      const p4 = (destRow + ti) * 4;
      px[p4] = lut[idx * 3];
      px[p4 + 1] = lut[idx * 3 + 1];
      px[p4 + 2] = lut[idx * 3 + 2];
      px[p4 + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  const xScale = timeUnit === "ms" ? 1000 : 1;
  const xMin = tStart * xScale;
  const xMax = tEnd * xScale;

  function renderBase() {
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, w, h);
    drawAxesFrame(ctx, box, theme, {
      xMin, xMax, yMin: fMinK, yMax: fMaxK, xLabel, yLabel, title,
    });
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, box.x + 1, box.y + 1, box.w - 2, box.h - 2);
    ctx.restore();

    // Optional adaptive clutter notch shaded zone
    if (notchBandHz && notchBandHz > 0) {
      const yTop = box.y + box.h - ((notchBandHz / 1000 - fMinK) / (fMaxK - fMinK)) * box.h;
      const yBot = box.y + box.h - ((-notchBandHz / 1000 - fMinK) / (fMaxK - fMinK)) * box.h;
      ctx.save();
      ctx.fillStyle = "rgba(251, 191, 36, 0.20)";
      ctx.fillRect(box.x + 1, yTop, box.w - 2, Math.max(2, yBot - yTop));
      ctx.strokeStyle = "#fbbf24";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(box.x, yTop); ctx.lineTo(box.x + box.w, yTop);
      ctx.moveTo(box.x, yBot); ctx.lineTo(box.x + box.w, yBot);
      ctx.stroke();
      ctx.restore();
    }

    // Optional body Doppler dashed line
    if (overlayLineHz !== null && Number.isFinite(overlayLineHz)) {
      const fk = overlayLineHz / 1000;
      const py = box.y + box.h - ((fk - fMinK) / (fMaxK - fMinK)) * box.h;
      if (py >= box.y && py <= box.y + box.h) {
        ctx.save();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(box.x, py);
        ctx.lineTo(box.x + box.w, py);
        ctx.stroke();
        ctx.setLineDash([]);
        if (overlayLabel) {
          ctx.font = "600 10px 'JetBrains Mono', monospace";
          const tw = ctx.measureText(overlayLabel).width;
          ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
          ctx.fillRect(box.x + 6, Math.max(box.y + 3, py - 15), tw + 8, 14);
          ctx.fillStyle = "#f8fafc";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(overlayLabel, box.x + 10, Math.max(box.y + 10, py - 8));
        }
        ctx.restore();
      }
    }

    // Colorbar
    const cbX = box.x + box.w + 10;
    const cbW = 10;
    for (let j = 0; j < box.h; j++) {
      const idx = Math.max(0, Math.min(255, Math.round((1 - j / box.h) * 255)));
      ctx.fillStyle = `rgb(${lut[idx * 3]},${lut[idx * 3 + 1]},${lut[idx * 3 + 2]})`;
      ctx.fillRect(cbX, box.y + j, cbW, 1.5);
    }
    ctx.strokeStyle = theme.axis;
    ctx.strokeRect(cbX + 0.5, box.y + 0.5, cbW - 1, box.h - 1);
    ctx.fillStyle = theme.muted;
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`${Math.round(vmax)}`, cbX + cbW + 4, box.y + 5);
    ctx.fillText(`${Math.round((vmax + vmin) / 2)}`, cbX + cbW + 4, box.y + box.h / 2);
    ctx.fillText(`${Math.round(vmin)}`, cbX + cbW + 4, box.y + box.h - 5);
    ctx.fillText("dB", cbX, box.y - 8);
  }

  renderBase();

  // Interactive hover crosshair
  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    renderBase();
    if (mx >= box.x && mx <= box.x + box.w && my >= box.y && my <= box.y + box.h) {
      const u = (mx - box.x) / box.w;
      const v = 1 - (my - box.y) / box.h;
      const ti = Math.max(0, Math.min(nTimeVis - 1, Math.round(u * (nTimeVis - 1))));
      const fi = Math.max(0, Math.min(nFreq - 1, Math.round(v * (nFreq - 1))));
      const valDb = dataDb[fi * nTime + ti];
      const tDisp = timeUnit === "ms" ? `${(t[ti] * 1000).toFixed(1)} ms` : `${t[ti].toFixed(3)} s`;
      const fDisp = `${(f[fi] / 1000).toFixed(2)} kHz`;

      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(mx, box.y); ctx.lineTo(mx, box.y + box.h);
      ctx.moveTo(box.x, my); ctx.lineTo(box.x + box.w, my);
      ctx.stroke();
      ctx.restore();

      if (readoutEl) {
        readoutEl.textContent = `t = ${tDisp}  |  f = ${fDisp}  |  ${valDb.toFixed(1)} dB`;
      }
    }
  };
  canvas.onmouseleave = () => {
    renderBase();
  };
}

// ---------------------------------------------------------------------------
// 2. Mean Spectrum P_mean(f) + Bandwidth Span + T0 reference
// ---------------------------------------------------------------------------
export function drawMeanSpectrum(canvas, opts) {
  const {
    f, pMeanDb, noiseFloorDb, thresholdDb, fLoHz, fHiHz, bwHz, T0Hz,
    title = "", xLabel = "", yLabel = "", floorLabel = "Floor", thrLabel = "Threshold",
    zoomHz = null, wingTheoryHz = null, wingLabel = null,
  } = opts;

  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 54, y: 26, w: w - 70, h: h - 62, canvasH: h };
  const useHz = zoomHz !== null;
  const xMin = useHz ? -zoomHz : f[0] / 1000;
  const xMax = useHz ? zoomHz : -f[0] / 1000;

  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < f.length; i++) {
    const xv = useHz ? f[i] : f[i] / 1000;
    if (xv < xMin || xv > xMax) continue;
    if (pMeanDb[i] < yMin) yMin = pMeanDb[i];
    if (pMeanDb[i] > yMax) yMax = pMeanDb[i];
  }
  if (!Number.isFinite(yMin)) { yMin = -80; yMax = 0; }
  yMin = Math.floor((Math.min(yMin, noiseFloorDb - 3)) / 5) * 5;
  yMax = Math.ceil((Math.max(yMax, thresholdDb + 5)) / 5) * 5;

  drawAxesFrame(ctx, box, theme, { xMin, xMax, yMin, yMax, xLabel, yLabel, title });

  const toX = (xv) => box.x + ((xv - xMin) / (xMax - xMin)) * box.w;
  const toY = (yv) => box.y + box.h - ((yv - yMin) / (yMax - yMin)) * box.h;

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
  ctx.clip();

  // Optional theoretical bird wingtip band
  if (wingTheoryHz && wingTheoryHz > 0) {
    const x1 = toX(useHz ? -wingTheoryHz : -wingTheoryHz / 1000);
    const x2 = toX(useHz ? wingTheoryHz : wingTheoryHz / 1000);
    ctx.fillStyle = theme.birdFill;
    ctx.fillRect(x1, box.y, x2 - x1, box.h);
  }

  // Detected bandwidth shaded region
  if (fLoHz !== null && fHiHz !== null && !useHz) {
    const x1 = toX(fLoHz / 1000);
    const x2 = toX(fHiHz / 1000);
    ctx.fillStyle = theme.accentFill;
    ctx.fillRect(x1, box.y, Math.max(2, x2 - x1), box.h);
  }

  // Reference +-T0/2 dashed vertical lines
  if (T0Hz && !useHz) {
    ctx.strokeStyle = theme.clutter;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    for (const sgn of [-1, 1]) {
      const tx = toX((sgn * T0Hz * 0.5) / 1000);
      ctx.beginPath();
      ctx.moveTo(tx, box.y);
      ctx.lineTo(tx, box.y + box.h);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // Noise floor line
  ctx.strokeStyle = theme.muted;
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  ctx.moveTo(box.x, toY(noiseFloorDb));
  ctx.lineTo(box.x + box.w, toY(noiseFloorDb));
  ctx.stroke();

  // Threshold line
  ctx.strokeStyle = theme.clutter;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(box.x, toY(thresholdDb));
  ctx.lineTo(box.x + box.w, toY(thresholdDb));
  ctx.stroke();
  ctx.setLineDash([]);

  // P_mean curve
  ctx.strokeStyle = theme.line;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < f.length; i++) {
    const xv = useHz ? f[i] : f[i] / 1000;
    if (xv < xMin || xv > xMax) continue;
    const px = toX(xv);
    const py = toY(pMeanDb[i]);
    if (!started) { ctx.moveTo(px, py); started = true; }
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  const legend = [
    { label: thrLabel, color: theme.clutter, dash: [5, 3] },
  ];
  if (!useHz && bwHz !== null) {
    legend.push({ label: `B = ${bwHz.toFixed(0)} Hz (T0=${T0Hz?.toFixed(0) ?? "—"})`, color: theme.accent, type: "box" });
  }
  if (wingTheoryHz && wingLabel) {
    legend.push({ label: `${wingLabel} (±${wingTheoryHz.toFixed(0)} Hz)`, color: theme.bird, type: "box" });
  } else {
    legend.push({ label: floorLabel, color: theme.muted, dash: [2, 3] });
  }
  drawLegend(ctx, box, theme, legend, "top-right");
}

// ---------------------------------------------------------------------------
// 3. Panel (d): 1s FFT + HERM Comb Lines  OR  Comb Score(Δ) Curve
// ---------------------------------------------------------------------------
export function drawHermFft(canvas, opts) {
  const {
    fftDisp, spacingHz, rotorFreqHz, nBlades = 2, fTipTheoryHz = null,
    title = "", xLabel = "", yLabel = "", fTipLabel = "f_tip", kDeltaLabel = "k·Δ",
  } = opts;

  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 54, y: 26, w: w - 70, h: h - 62, canvasH: h };
  const fPos = fftDisp.fPos;
  const dbPos = fftDisp.dbPos;
  const fhK = fPos[fPos.length - 1] / 1000;
  const xMax = fTipTheoryHz ? Math.min(fhK, (fTipTheoryHz / 1000) * 1.18) : fhK;
  const xMin = 0;
  const yMin = -60;
  const yMax = 3;

  drawAxesFrame(ctx, box, theme, { xMin, xMax, yMin, yMax, xLabel, yLabel, title });
  const toX = (fk) => box.x + ((fk - xMin) / (xMax - xMin)) * box.w;
  const toY = (db) => box.y + box.h - ((db - yMin) / (yMax - yMin)) * box.h;

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
  ctx.clip();

  // Estimated harmonic comb lines k * Δ
  if (spacingHz && spacingHz > 10) {
    ctx.strokeStyle = theme.uav;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    const maxK = Math.floor((xMax * 1000) / spacingHz);
    for (let k = 1; k <= maxK; k++) {
      const px = toX((k * spacingHz) / 1000);
      ctx.beginPath();
      ctx.moveTo(px, box.y);
      ctx.lineTo(px, box.y + box.h);
      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;
  }

  // Theoretical f_tip line
  if (fTipTheoryHz && fTipTheoryHz / 1000 <= xMax) {
    const px = toX(fTipTheoryHz / 1000);
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(px, box.y);
    ctx.lineTo(px, box.y + box.h);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // 1s FFT spectrum curve
  ctx.strokeStyle = theme.line;
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < fPos.length; i++) {
    const fk = fPos[i] / 1000;
    if (fk > xMax) break;
    const px = toX(fk);
    const py = toY(Math.max(yMin, dbPos[i]));
    if (!started) { ctx.moveTo(px, py); started = true; }
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  const legend = [];
  if (spacingHz) {
    legend.push({
      label: `${kDeltaLabel} (Δ=${spacingHz.toFixed(1)} → f_rot=${rotorFreqHz?.toFixed(2) ?? "—"} Hz)`,
      color: theme.uav,
    });
  }
  if (fTipTheoryHz) {
    legend.push({ label: `${fTipLabel} = ${fTipTheoryHz.toFixed(0)} Hz`, color: theme.accent, dash: [5, 3] });
  }
  drawLegend(ctx, box, theme, legend, "bottom-left");
}

export function drawCombScore(canvas, opts) {
  const { combCurve, trueSpacingHz = null, title = "", xLabel = "", yLabel = "" } = opts;
  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 54, y: 26, w: w - 70, h: h - 62, canvasH: h };
  if (!combCurve || !combCurve.deltas?.length) {
    drawAxesFrame(ctx, box, theme, { xMin: 50, xMax: 350, yMin: -5, yMax: 25, xLabel, yLabel, title });
    return;
  }

  const { deltas, scores, bestDelta } = combCurve;
  const xMin = deltas[0];
  const xMax = deltas[deltas.length - 1];
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const s of scores) {
    if (s !== null && Number.isFinite(s)) {
      if (s < yMin) yMin = s;
      if (s > yMax) yMax = s;
    }
  }
  if (!Number.isFinite(yMin)) { yMin = -10; yMax = 20; }
  const padY = Math.max(2, (yMax - yMin) * 0.12);
  yMin -= padY;
  yMax += padY;

  drawAxesFrame(ctx, box, theme, { xMin, xMax, yMin, yMax, xLabel, yLabel, title });
  const toX = (d) => box.x + ((d - xMin) / (xMax - xMin)) * box.w;
  const toY = (s) => box.y + box.h - ((s - yMin) / (yMax - yMin)) * box.h;

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
  ctx.clip();

  if (trueSpacingHz && trueSpacingHz >= xMin && trueSpacingHz <= xMax) {
    const tx = toX(trueSpacingHz);
    ctx.strokeStyle = theme.bird;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(tx, box.y); ctx.lineTo(tx, box.y + box.h);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (bestDelta && bestDelta >= xMin && bestDelta <= xMax) {
    const bx = toX(bestDelta);
    ctx.strokeStyle = theme.uav;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(bx, box.y); ctx.lineTo(bx, box.y + box.h);
    ctx.stroke();
  }

  ctx.strokeStyle = theme.accent;
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < deltas.length; i++) {
    const s = scores[i];
    if (s === null || !Number.isFinite(s)) { started = false; continue; }
    const px = toX(deltas[i]);
    const py = toY(s);
    if (!started) { ctx.moveTo(px, py); started = true; }
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  const legend = [{ label: `Peak Δ = ${bestDelta?.toFixed(2)} Hz`, color: theme.uav }];
  if (trueSpacingHz) {
    legend.push({ label: `True Δ = ${trueSpacingHz.toFixed(2)} Hz`, color: theme.bird, dash: [5, 3] });
  }
  drawLegend(ctx, box, theme, legend, "top-right");
}

// ---------------------------------------------------------------------------
// 4. Time-Domain I/Q Waveform Preview (50 ms)
// ---------------------------------------------------------------------------
export function drawWaveform(canvas, { waveI, waveQ, fs, title = "" }) {
  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 48, y: 24, w: w - 62, h: h - 52, canvasH: h };
  let amp = 0.5;
  for (let i = 0; i < waveI.length; i++) {
    amp = Math.max(amp, Math.abs(waveI[i]), Math.abs(waveQ[i]));
  }
  amp = Math.ceil(amp * 1.15 * 10) / 10;
  const maxMs = ((waveI.length - 1) / fs) * 1000;

  drawAxesFrame(ctx, box, theme, {
    xMin: 0, xMax: maxMs, yMin: -amp, yMax: amp,
    xLabel: "t [ms]", yLabel: "I / Q", title,
  });

  const toX = (i) => box.x + (i / (waveI.length - 1)) * box.w;
  const toY = (v) => box.y + box.h - ((v + amp) / (2 * amp)) * box.h;

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
  ctx.clip();

  for (const [arr, col] of [[waveI, theme.accent], [waveQ, theme.uav]]) {
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const px = toX(i);
      const py = toY(arr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.restore();

  drawLegend(ctx, box, theme, [
    { label: "I(t)", color: theme.accent },
    { label: "Q(t)", color: theme.uav },
  ], "top-right");
}

// ---------------------------------------------------------------------------
// 5. Evaluation Charts: ROC, Threshold Sweep, B-vs-SNR Scatter, Acc-vs-SNR
// ---------------------------------------------------------------------------
export function drawRocCurve(canvas, { curve, auc, activePoint, calPoint, T0Hz, title = "" }) {
  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 52, y: 26, w: w - 68, h: h - 62, canvasH: h };
  drawAxesFrame(ctx, box, theme, {
    xMin: -0.02, xMax: 1.02, yMin: -0.02, yMax: 1.02,
    xLabel: "FPR (Bird → UAV)", yLabel: "TPR (UAV Recall)", title,
    xTicks: [0, 0.2, 0.4, 0.6, 0.8, 1.0],
    yTicks: [0, 0.2, 0.4, 0.6, 0.8, 1.0],
  });

  const toX = (v) => box.x + ((v + 0.02) / 1.04) * box.w;
  const toY = (v) => box.y + box.h - ((v + 0.02) / 1.04) * box.h;

  // Chance diagonal
  ctx.strokeStyle = theme.muted;
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  ctx.lineTo(toX(1), toY(1));
  ctx.stroke();
  ctx.setLineDash([]);

  if (curve?.length) {
    // AUC shaded area
    ctx.fillStyle = theme.accentFill;
    ctx.beginPath();
    ctx.moveTo(toX(curve[0].fpr), toY(0));
    for (const p of curve) ctx.lineTo(toX(p.fpr), toY(p.tpr));
    ctx.lineTo(toX(curve[curve.length - 1].fpr), toY(0));
    ctx.closePath();
    ctx.fill();

    // ROC line
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    curve.forEach((p, idx) => {
      const px = toX(p.fpr);
      const py = toY(p.tpr);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Calibrated T0 ring
  if (calPoint) {
    ctx.strokeStyle = theme.muted;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(toX(calPoint.fpr), toY(calPoint.tpr), 7, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Swept T0 operating point
  if (activePoint) {
    ctx.fillStyle = theme.uav;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(toX(activePoint.fpr), toY(activePoint.tpr), 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  drawLegend(ctx, box, theme, [
    { label: `ROC (AUC = ${auc?.toFixed(3) ?? "—"})`, color: theme.accent },
    { label: `T0 = ${T0Hz.toFixed(0)} Hz (TPR ${(activePoint.tpr * 100).toFixed(0)}%, FPR ${(activePoint.fpr * 100).toFixed(0)}%)`, color: theme.uav, type: "dot" },
  ], "bottom-right");
}

export function drawThresholdSweep(canvas, { rows, activeT0, safeBand, title = "" }) {
  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 52, y: 26, w: w - 68, h: h - 62, canvasH: h };
  const valid = rows.filter((r) => r.bandwidth_hz !== null && (r.true_class === "uav" || r.true_class === "bird"));
  const maxBw = Math.max(8500, ...valid.map((r) => r.bandwidth_hz)) * 1.03;

  drawAxesFrame(ctx, box, theme, {
    xMin: 0, xMax: maxBw, yMin: -3, yMax: 105,
    xLabel: "T0 [Hz] (B > T0 → UAV)", yLabel: "[%]", title,
    yTicks: [0, 25, 50, 75, 100],
  });

  const toX = (v) => box.x + (v / maxBw) * box.w;
  const toY = (v) => box.y + box.h - ((v + 3) / 108) * box.h;

  // Gold 100% Accuracy band
  if (safeBand && safeBand.length === 2) {
    ctx.fillStyle = theme.goldFill;
    ctx.fillRect(toX(safeBand[0]), box.y + 1, toX(safeBand[1]) - toX(safeBand[0]), box.h - 2);
  }

  const nPos = valid.filter((r) => r.true_class === "uav").length || 1;
  const nNeg = valid.filter((r) => r.true_class === "bird").length || 1;
  const steps = 240;
  const ptsTpr = [];
  const ptsFpr = [];
  const ptsAcc = [];
  for (let i = 0; i <= steps; i++) {
    const T = (i / steps) * maxBw;
    let tp = 0, fp = 0;
    for (const r of valid) {
      const predPos = r.bandwidth_hz > T;
      if (r.true_class === "uav" && predPos) tp++;
      if (r.true_class === "bird" && predPos) fp++;
    }
    const tn = nNeg - fp;
    ptsTpr.push([T, (100 * tp) / nPos]);
    ptsFpr.push([T, (100 * fp) / nNeg]);
    ptsAcc.push([T, (100 * (tp + tn)) / (nPos + nNeg)]);
  }

  for (const [pts, col, dash] of [
    [ptsTpr, theme.uav, []],
    [ptsFpr, theme.bird, []],
    [ptsAcc, theme.line, [5, 3]],
  ]) {
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.9;
    ctx.setLineDash(dash);
    ctx.beginPath();
    pts.forEach(([tx, ty], i) => {
      if (i === 0) ctx.moveTo(toX(tx), toY(ty));
      else ctx.lineTo(toX(tx), toY(ty));
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Swept T0 vertical cursor
  const cx = toX(Math.min(maxBw, Math.max(0, activeT0)));
  ctx.strokeStyle = theme.clutter;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, box.y);
  ctx.lineTo(cx, box.y + box.h);
  ctx.stroke();

  const legend = [
    { label: "TPR (UAV)", color: theme.uav },
    { label: "FPR (Bird)", color: theme.bird },
    { label: "Accuracy", color: theme.line, dash: [5, 3] },
  ];
  if (safeBand) {
    legend.push({ label: `100%: ${safeBand[0].toFixed(0)}–${safeBand[1].toFixed(0)} Hz`, color: theme.clutter, type: "box" });
  }
  drawLegend(ctx, box, theme, legend, "bottom-left");
}

export function drawBandwidthScatter(canvas, { rows, activeT0, title = "", onClickSample = null, tooltipEl = null }) {
  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 56, y: 26, w: w - 72, h: h - 62, canvasH: h };
  const valid = rows.filter((r) => r.bandwidth_hz !== null);
  const hasSnr = valid.some((r) => r.snr_db !== null);
  const xMin = hasSnr ? -6 : 0;
  const xMax = hasSnr ? 21 : Math.max(10, valid.length + 1);
  const yMax = Math.max(8500, ...valid.map((r) => r.bandwidth_hz)) * 1.06;

  drawAxesFrame(ctx, box, theme, {
    xMin, xMax, yMin: -200, yMax,
    xLabel: hasSnr ? "SNR [dB]" : "Sample #", yLabel: "B_mD [Hz]", title,
  });

  const toX = (v) => box.x + ((v - xMin) / (xMax - xMin)) * box.w;
  const toY = (v) => box.y + box.h - ((v + 200) / (yMax + 200)) * box.h;

  // Threshold horizontal line
  const ty = toY(activeT0);
  if (ty >= box.y && ty <= box.y + box.h) {
    ctx.strokeStyle = theme.clutter;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(box.x, ty);
    ctx.lineTo(box.x + box.w, ty);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const pts = valid.map((r, idx) => {
    const xv = hasSnr ? r.snr_db : idx + 1;
    return {
      r,
      px: toX(xv),
      py: toY(r.bandwidth_hz),
    };
  });

  for (const p of pts) {
    const isUav = p.r.true_class === "uav";
    const predUav = p.r.bandwidth_hz > activeT0;
    const wrong = predUav !== isUav;
    ctx.fillStyle = isUav ? theme.uav : theme.bird;
    ctx.beginPath();
    ctx.arc(p.px, p.py, wrong ? 5.2 : 3.8, 0, Math.PI * 2);
    ctx.fill();
    if (wrong) {
      ctx.strokeStyle = theme.clutter;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  drawLegend(ctx, box, theme, [
    { label: "UAV", color: theme.uav, type: "dot" },
    { label: "Bird", color: theme.bird, type: "dot" },
    { label: `T0 = ${activeT0.toFixed(0)} Hz`, color: theme.clutter, dash: [5, 3] },
  ], "top-right");

  const findNearest = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = null;
    let bestD = 12;
    for (const p of pts) {
      const d = Math.hypot(p.px - mx, p.py - my);
      if (d < bestD) { bestD = d; best = p; }
    }
    return best;
  };

  canvas.style.cursor = "default";
  canvas.onmousemove = (ev) => {
    const hit = findNearest(ev);
    canvas.style.cursor = hit && onClickSample ? "pointer" : "default";
    if (tooltipEl) {
      if (hit) {
        const s = hit.r;
        const snrTxt = s.snr_db !== null ? `SNR ${s.snr_db} dB | ` : "";
        tooltipEl.textContent = `${s.sample_id} (${s.true_class.toUpperCase()}) · ${snrTxt}B = ${s.bandwidth_hz} Hz · f_rot = ${s.est_f_rot_hz ?? "—"} Hz`;
      } else {
        tooltipEl.textContent = "";
      }
    }
  };
  canvas.onclick = (ev) => {
    if (!onClickSample) return;
    const hit = findNearest(ev);
    if (hit) onClickSample(hit.r.sample_id);
  };
}

export function drawAccuracyVsSnr(canvas, { rows, title = "" }) {
  const { ctx, w, h } = setupCanvas(canvas);
  const theme = getThemeColors();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const box = { x: 52, y: 26, w: w - 68, h: h - 62, canvasH: h };
  const withSnr = rows.filter((r) => r.snr_db !== null);
  if (!withSnr.length) {
    drawAxesFrame(ctx, box, theme, { xMin: -5, xMax: 20, yMin: 0, yMax: 105, xLabel: "SNR [dB]", yLabel: "Accuracy [%]", title });
    ctx.fillStyle = theme.muted;
    ctx.font = "12px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("SNR metadata not included in external challenge GT", box.x + box.w / 2, box.y + box.h / 2);
    return;
  }

  const edges = [-5, 0, 5, 10, 15, 20.01];
  drawAxesFrame(ctx, box, theme, {
    xMin: -5, xMax: 20, yMin: 0, yMax: 105,
    xLabel: "SNR [dB]", yLabel: "Accuracy / Recall [%]", title,
    xTicks: [-5, 0, 5, 10, 15, 20],
    yTicks: [0, 25, 50, 75, 100],
  });

  const toX = (v) => box.x + ((v + 5) / 25) * box.w;
  const toY = (v) => box.y + box.h - (v / 105) * box.h;

  const series = [
    { cls: "uav", col: theme.uav, label: "UAV" },
    { cls: "bird", col: theme.bird, label: "Bird" },
    { cls: null, col: theme.line, label: "Overall", dash: [4, 3] },
  ];

  for (const s of series) {
    const pts = [];
    for (let i = 0; i < edges.length - 1; i++) {
      const lo = edges[i];
      const hi = edges[i + 1];
      const sub = withSnr.filter((r) => r.snr_db >= lo && r.snr_db < hi && (s.cls ? r.true_class === s.cls : true));
      if (sub.length) {
        const acc = (100 * sub.filter((r) => r.correct).length) / sub.length;
        pts.push([(lo + Math.min(hi, 20)) / 2, acc]);
      }
    }
    if (!pts.length) continue;
    ctx.strokeStyle = s.col;
    ctx.lineWidth = 2;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    pts.forEach(([x, y], idx) => {
      if (idx === 0) ctx.moveTo(toX(x), toY(y));
      else ctx.lineTo(toX(x), toY(y));
    });
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = s.col;
    for (const [x, y] of pts) {
      ctx.beginPath();
      ctx.arc(toX(x), toY(y), 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  drawLegend(ctx, box, theme, series.map((s) => ({ label: s.label, color: s.col, dash: s.dash })), "bottom-right");
}
