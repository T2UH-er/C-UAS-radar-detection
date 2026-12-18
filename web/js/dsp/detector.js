/**
 * detector.js — 1:1 JavaScript port of src/algorithm/cuas_detector.py.
 * Supports both Baseline (stft_baseline.json) and Advanced Integrated
 * (stft_advanced.json: 50-150 Hz rotor, adaptive clutter filter + 3rd class,
 * and dual-scale harmonic gap comb detector for Team 3B hard_100pts).
 */

import {
  fftComplex,
  fftfreqShifted,
  fftshift,
  median,
  nextPow2,
  percentile,
  symmetricHann,
} from "./fft.js";
import { butterSOS, sosfiltfiltComplex } from "./filter.js";
import { baselineStft, welchPsd } from "./stft.js";

const COMB_FRACTIONS = [1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4];

/**
 * Reflect index matching scipy.ndimage mode='reflect' (d c b a | a b c d | d c b a).
 */
function reflectIndex(idx, n) {
  if (n <= 1) return 0;
  let i = idx;
  while (i < 0 || i >= n) {
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - 1 - i;
  }
  return i;
}

/**
 * O(N) sliding window maximum matching scipy.ndimage.maximum_filter1d(arr, size, mode='reflect').
 */
export function maximumFilter1d(arr, size) {
  const n = arr.length;
  if (size <= 1 || n === 0) return Float64Array.from(arr);
  const left = Math.floor(size / 2);
  const right = size - 1 - left;
  const extLen = n + left + right;
  const ext = new Float64Array(extLen);
  for (let i = 0; i < extLen; i++) {
    ext[i] = arr[reflectIndex(i - left, n)];
  }

  const out = new Float64Array(n);
  const deque = new Int32Array(extLen);
  let head = 0;
  let tail = 0;

  for (let i = 0; i < extLen; i++) {
    const val = ext[i];
    while (tail > head && ext[deque[tail - 1]] <= val) tail--;
    deque[tail++] = i;
    if (deque[head] <= i - size) head++;
    if (i >= size - 1) {
      out[i - (size - 1)] = ext[deque[head]];
    }
  }
  return out;
}

/**
 * Fast sliding median matching scipy.ndimage.median_filter(arr, size, mode='reflect').
 * Maintains a sorted Float64Array window via binary search insert/remove: O(N * size) typed ops.
 */
export function medianFilter1d(arr, size) {
  const n = arr.length;
  if (size <= 1 || n === 0) return Float64Array.from(arr);
  const left = Math.floor(size / 2);
  const right = size - 1 - left;
  const extLen = n + left + right;
  const ext = new Float64Array(extLen);
  for (let i = 0; i < extLen; i++) {
    ext[i] = arr[reflectIndex(i - left, n)];
  }

  const win = Float64Array.from(ext.subarray(0, size));
  win.sort();
  const out = new Float64Array(n);
  const mid = size >> 1;
  const isOdd = (size & 1) === 1;

  out[0] = isOdd ? win[mid] : 0.5 * (win[mid - 1] + win[mid]);

  for (let i = 1; i < n; i++) {
    const oldVal = ext[i - 1];
    const newVal = ext[i + size - 1];
    if (oldVal !== newVal) {
      // Binary search for oldVal
      let lo = 0, hi = size - 1;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (win[m] < oldVal) lo = m + 1;
        else hi = m;
      }
      const delIdx = lo;

      // Binary search for insertion point of newVal (after removing delIdx)
      lo = 0; hi = size;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (win[m] < newVal) lo = m + 1;
        else hi = m;
      }
      let insIdx = lo;
      if (insIdx > delIdx) {
        insIdx--;
        if (insIdx > delIdx) {
          win.copyWithin(delIdx, delIdx + 1, insIdx + 1);
        }
        win[insIdx] = newVal;
      } else if (insIdx < delIdx) {
        win.copyWithin(insIdx + 1, insIdx, delIdx);
        win[insIdx] = newVal;
      } else {
        win[delIdx] = newVal;
      }
    }
    out[i] = isOdd ? win[mid] : 0.5 * (win[mid - 1] + win[mid]);
  }
  return out;
}

/**
 * [0-Adv helper] Symmetric clutter edge detection around 0 Hz.
 */
export function detectClutterEdgeHz(re, im, fs, stftCfg, advCfg) {
  const { f, P_mean: Pm } = baselineStft(re, im, fs, stftCfg);
  const floor = percentile(Pm, 20.0);
  const n = f.length;
  let zeroIdx = 0;
  let minAbs = Math.abs(f[0]);
  for (let i = 1; i < n; i++) {
    const a = Math.abs(f[i]);
    if (a < minAbs) { minAbs = a; zeroIdx = i; }
  }
  const df = f[1] - f[0];

  const detectDb = advCfg.clutter_detect_db ?? 6.0;
  const edgeDb = advCfg.clutter_edge_db ?? 4.5;
  const maxNotch = advCfg.clutter_max_notch_hz ?? 210.0;
  const maxBins = Math.max(1, Math.ceil(maxNotch / df));

  const innerSym = [];
  for (const k of [1, 2]) {
    if (zeroIdx - k >= 0 && zeroIdx + k < n) {
      innerSym.push(Math.min(Pm[zeroIdx - k], Pm[zeroIdx + k]));
    }
  }
  if (innerSym.length === 0) return 0.0;
  const innerDb = 10.0 * Math.log10((Math.max(...innerSym) + 1e-30) / (floor + 1e-30));
  if (innerDb < detectDb) return 0.0;

  let edgeBin = 1;
  for (let k = 1; k <= maxBins; k++) {
    if (zeroIdx - k < 0 || zeroIdx + k >= n) break;
    const symVal = Math.min(Pm[zeroIdx - k], Pm[zeroIdx + k]);
    const symDb = 10.0 * Math.log10((symVal + 1e-30) / (floor + 1e-30));
    if (symDb >= edgeDb) edgeBin = k;
    else break;
  }
  return edgeBin * df;
}

/**
 * [0-Adv] Suppress dynamic clutter around 0 Hz before body Doppler estimation.
 */
export function suppressClutter(re, im, fs, advCfg, stftCfg = null) {
  const baseNotch = advCfg.clutter_notch_hz ?? 120.0;
  const order = advCfg.clutter_notch_order ?? 4;
  if (baseNotch <= 0.0) {
    return { re, im, filtered: false, notchHz: 0.0, edgeHz: 0.0 };
  }

  let fcNotch = baseNotch;
  let edgeHz = 0.0;
  if (advCfg.clutter_adaptive && stftCfg) {
    edgeHz = detectClutterEdgeHz(re, im, fs, stftCfg, advCfg);
    if (edgeHz <= 0.0) {
      return { re, im, filtered: false, notchHz: 0.0, edgeHz: 0.0 };
    }
    const marginHz = advCfg.clutter_notch_margin_hz ?? 35.0;
    const maxNotch = advCfg.clutter_max_notch_hz ?? 210.0;
    fcNotch = Math.min(maxNotch, Math.max(baseNotch, edgeHz + marginHz));
  }

  const sos = butterSOS(order, fcNotch, fs, "highpass");
  const clean = sosfiltfiltComplex(sos, re, im);
  return { re: clean.re, im: clean.im, filtered: true, notchHz: fcNotch, edgeHz };
}

/**
 * [0b-Adv] Check if cleaned signal contains no moving target ('clutter').
 */
export function isClutterOnly(re, im, fs, stftCfg, advCfg) {
  const { P_mean: Pm } = baselineStft(re, im, fs, stftCfg);
  const floor = percentile(Pm, 20.0);
  let peak = Pm[0];
  for (let i = 1; i < Pm.length; i++) if (Pm[i] > peak) peak = Pm[i];
  const marginDb = 10.0 * Math.log10((peak + 1e-30) / (floor + 1e-30));
  const thrDb = advCfg.target_peak_margin_db ?? 8.0;
  const isClut = marginDb < thrDb;
  const conf = 1.0 / (1.0 + Math.exp(-Math.abs(thrDb - marginDb) / 2.0));
  return { isClut, conf, marginDb };
}

/**
 * [1] Estimate body Doppler via STFT peak + long FFT refinement within +-1 STFT bin.
 */
export function estimateBodyDoppler(re, im, fs, stftCfg) {
  const { f, P_mean: Pm } = baselineStft(re, im, fs, stftCfg);
  let maxIdx = 0;
  for (let i = 1; i < Pm.length; i++) {
    if (Pm[i] > Pm[maxIdx]) maxIdx = i;
  }
  const fCoarse = f[maxIdx];
  const df = f[1] - f[0];

  const N = re.length;
  const nfft = nextPow2(N);
  const win = symmetricHann(N);
  const xwRe = new Float64Array(N);
  const xwIm = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    xwRe[i] = re[i] * win[i];
    xwIm[i] = im[i] * win[i];
  }
  const X = fftComplex(xwRe, xwIm, nfft);
  const Xre = fftshift(X.re);
  const Xim = fftshift(X.im);
  const fx = fftfreqShifted(nfft, fs);

  let bestF = fCoarse;
  let bestMag2 = -1.0;
  for (let i = 0; i < nfft; i++) {
    if (Math.abs(fx[i] - fCoarse) <= df) {
      const mag2 = Xre[i] * Xre[i] + Xim[i] * Xim[i];
      if (mag2 > bestMag2) {
        bestMag2 = mag2;
        bestF = fx[i];
      }
    }
  }
  return { fBody: bestF, fCoarse };
}

/**
 * [2] Shift body Doppler to 0 Hz and suppress with 4th-order Butterworth HPF.
 */
export function extractMicroDoppler(re, im, fs, fBody, det) {
  const N = re.length;
  const xbRe = new Float64Array(N);
  const xbIm = new Float64Array(N);
  const w0 = (-2.0 * Math.PI * fBody) / fs;
  for (let n = 0; n < N; n++) {
    const ang = w0 * n;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    xbRe[n] = re[n] * c - im[n] * s;
    xbIm[n] = re[n] * s + im[n] * c;
  }
  const sos = butterSOS(det.highpass_order, det.body_highpass_hz, fs, "highpass");
  return sosfiltfiltComplex(sos, xbRe, xbIm);
}

/**
 * [4] Micro-Doppler bandwidth B = f_max - f_min of bins exceeding floor * 10^(k_db/10).
 */
export function microDopplerBandwidth(f, P_mean, kDb, advCfg = null) {
  const method = advCfg?.bw_method ?? "median";
  let floor;
  if (method === "percentile") {
    const q = advCfg?.bw_percentile ?? 20.0;
    floor = percentile(P_mean, q);
  } else {
    floor = median(P_mean);
  }
  const thr = floor * Math.pow(10.0, kDb / 10.0);
  let fLo = null;
  let fHi = null;
  for (let i = 0; i < f.length; i++) {
    if (P_mean[i] > thr) {
      if (fLo === null) fLo = f[i];
      fHi = f[i];
    }
  }
  if (fLo === null) return { bw: 0.0, fLo: null, fHi: null, floor };
  return { bw: fHi - fLo, fLo, fHi, floor };
}

/**
 * Shared 1s FFT power spectrum computation (nfft = 2^ceil(log2(2*N))).
 */
function computeLongFftPower(yRe, yIm, fs) {
  const N = yRe.length;
  const nfft = nextPow2(2 * N);
  const win = symmetricHann(N);
  const xwRe = new Float64Array(N);
  const xwIm = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    xwRe[i] = yRe[i] * win[i];
    xwIm[i] = yIm[i] * win[i];
  }
  const Y = fftComplex(xwRe, xwIm, nfft);
  const half = nfft >> 1;
  const P = new Float64Array(nfft);
  let pMax = 0.0;
  for (let k = 0; k < nfft; k++) {
    const src = (k + half) & (nfft - 1);
    const pw = Y.re[src] * Y.re[src] + Y.im[src] * Y.im[src];
    P[k] = pw;
    if (pw > pMax) pMax = pw;
  }
  return { P, pMax, nfft, f0: -fs / 2.0, df: fs / nfft };
}

/**
 * [4b-Adv] Dual-scale harmonic gap comb detector (Welch PSD 1024 + 1s FFT)
 * matching cuas_detector.harmonic_gap_comb_score().
 */
export function harmonicGapCombScore(yRe, yIm, fs, det, advCfg, longFft = null) {
  const N = yRe.length;
  const nperseg = Math.min(Math.round(advCfg.harmonic_welch_nperseg ?? 1024), N);
  const noverlap = Math.floor(0.75 * nperseg);
  const nfftW = Math.max(2048, nextPow2(2 * nperseg));

  const { fw, Pw } = welchPsd(yRe, yIm, fs, nperseg, noverlap, nfftW);
  const df = fw[1] - fw[0];
  const f0W = fw[0];
  const floorG = percentile(Pw, 25.0);
  const Lw = new Float64Array(fw.length);
  for (let i = 0; i < fw.length; i++) {
    Lw[i] = 10.0 * Math.log10((Pw[i] + 1e-30) / (floorG + 1e-30));
  }

  const wBins = Math.max(3, Math.round(22.0 / df) | 1);
  const shiftBins = Math.max(2, Math.round(26.0 / df));
  const medS = medianFilter1d(Lw, wBins);
  const base2Sh = new Float64Array(fw.length);
  for (let i = 0; i < fw.length; i++) {
    const leftVal = i >= shiftBins ? medS[i - shiftBins] : medS[i];
    const rightVal = i + shiftBins < fw.length ? medS[i + shiftBins] : medS[i];
    base2Sh[i] = Math.max(0.0, leftVal, rightVal);
  }

  const LwPk = maximumFilter1d(Lw, 3);
  const LProm = new Float64Array(fw.length);
  for (let i = 0; i < fw.length; i++) LProm[i] = LwPk[i] - base2Sh[i];

  const valBins = Math.max(3, Math.round(30.0 / df) | 1);
  const LwVal = medianFilter1d(Lw, valBins);

  const [lo, hi] = det.rotor_search_hz ?? [95.0, 305.0];
  const fmin = det.rotor_line_fmin_hz ?? 80.0;
  const dzW = advCfg.harmonic_welch_deadzone_db ?? 1.8;

  // Bird energy fill in [60, 100] Hz gap
  let intSum = 0.0;
  let intCnt = 0;
  for (let i = 0; i < fw.length; i++) {
    const af = Math.abs(fw[i]);
    if (af >= 60.0 && af <= 100.0) {
      intSum += Math.max(0.0, Lw[i] - 1.5);
      intCnt++;
    }
  }
  const intFill = intCnt > 0 ? intSum / intCnt : 0.0;

  let bestWScore = -Infinity;
  let bestWDelta = lo;
  for (let d = lo; d <= hi + 1e-9; d += 1.0) {
    let evK1 = 0.0;
    let evK2p = 0.0;
    for (let k = 1; k <= 6; k++) {
      const Fp = d * k;
      if (Fp < fmin || Fp > 0.48 * fs) continue;
      const ip = Math.max(0, Math.min(fw.length - 1, Math.round((Fp - f0W) / df)));
      const im = Math.max(0, Math.min(fw.length - 1, Math.round((-Fp - f0W) / df)));
      const Fv = Math.max(65.0, d * (k - 0.5));
      const ivp = Math.max(0, Math.min(fw.length - 1, Math.round((Fv - f0W) / df)));
      const ivm = Math.max(0, Math.min(fw.length - 1, Math.round((-Fv - f0W) / df)));

      const ep = Math.min(LProm[ip], LwPk[ip] - Math.max(0.0, LwVal[ivp]));
      const em = Math.min(LProm[im], LwPk[im] - Math.max(0.0, LwVal[ivm]));
      const vp = Math.max(0.0, ep - dzW);
      const vm = Math.max(0.0, em - dzW);
      const ev = Math.min(vp, vm) + 0.25 * (vp + vm);
      if (k === 1) evK1 = ev;
      else evK2p += ev;
    }
    const birdDamp = evK2p < 1.5 && d < 160.0 ? 0.7 * intFill : 0.0;
    const sc = Math.max(0.0, evK1 - birdDamp) + evK2p;
    if (sc > bestWScore) {
      bestWScore = sc;
      bestWDelta = d;
    }
  }

  // Scale 2: 1s long FFT
  const fftObj = longFft ?? computeLongFftPower(yRe, yIm, fs);
  const { P: PHr, nfft: nfftHr, f0: f0Hr, df: dfHr } = fftObj;
  const medPHr = median(PHr);
  const LHr = new Float64Array(nfftHr);
  for (let i = 0; i < nfftHr; i++) {
    LHr[i] = 10.0 * Math.log10((PHr[i] + 1e-30) / (medPHr + 1e-30));
  }

  const wHr = Math.max(5, Math.round(20.0 / dfHr) | 1);
  const shHr = Math.max(3, Math.round(22.0 / dfHr));
  const medHr = medianFilter1d(LHr, wHr);
  const LHrPk = maximumFilter1d(LHr, 2 * Math.round(1.5 / dfHr) + 1);
  const LpHr = new Float64Array(nfftHr);
  for (let i = 0; i < nfftHr; i++) {
    const lv = i >= shHr ? medHr[i - shHr] : medHr[i];
    const rv = i + shHr < nfftHr ? medHr[i + shHr] : medHr[i];
    LpHr[i] = LHrPk[i] - Math.max(0.0, lv, rv);
  }

  const dzHr = advCfg.harmonic_fft_deadzone_db ?? 9.5;
  let bestHrScore = -Infinity;
  let bestHrDelta = lo;
  for (let d = lo; d <= hi + 1e-9; d += 0.5) {
    let evK1 = 0.0;
    let evK2p = 0.0;
    for (let k = 1; k <= 4; k++) {
      const Fp = d * k;
      if (Fp < fmin || Fp > 0.48 * fs) continue;
      const ip2 = Math.max(0, Math.min(nfftHr - 1, Math.round((Fp - f0Hr) / dfHr)));
      const im2 = Math.max(0, Math.min(nfftHr - 1, Math.round((-Fp - f0Hr) / dfHr)));
      const ip25 = Math.max(0, Math.min(nfftHr - 1, Math.round((Fp - 5.0 - f0Hr) / dfHr)));
      const im25 = Math.max(0, Math.min(nfftHr - 1, Math.round((-Fp + 5.0 - f0Hr) / dfHr)));
      const vp2 = Math.max(0.0, LpHr[ip2] - Math.max(dzHr, 0.7 * LpHr[ip25] + 4.0));
      const vm2 = Math.max(0.0, LpHr[im2] - Math.max(dzHr, 0.7 * LpHr[im25] + 4.0));
      const ev = Math.min(vp2, vm2) + 0.15 * (vp2 + vm2);
      if (k === 1) evK1 = ev;
      else evK2p += ev;
    }
    const birdDamp2 = evK2p < 1.5 && d < 160.0 ? 1.0 * intFill : 0.0;
    const sc = Math.max(0.0, evK1 - birdDamp2) + evK2p;
    if (sc > bestHrScore) {
      bestHrScore = sc;
      bestHrDelta = d;
    }
  }

  return {
    w_score: bestWScore,
    w_delta: bestWDelta,
    hr_score: bestHrScore,
    hr_delta: bestHrDelta,
  };
}

/**
 * Evaluate HERM comb score(Δ) = mean_k Lm(+-kΔ) - pen_weight * max_q mean_k Lm(+-(k+q)Δ).
 */
function combScore(Lm, f0, df, cands, fmin, fmax, penWeight = 1.0) {
  const nLm = Lm.length;
  const nCands = cands.length;
  const cMin = cands[0];
  const kmax = Math.floor(fmax / cMin) + 1;
  const score = new Float64Array(nCands);

  for (let ci = 0; ci < nCands; ci++) {
    const d = cands[ci];
    let lineSum = 0.0;
    let nLine = 0;
    for (let k = 1; k <= kmax; k++) {
      const F = d * k;
      if (F < fmin) continue;
      if (F > fmax) break;
      const ip = Math.max(0, Math.min(nLm - 1, Math.round((F - f0) / df)));
      const im = Math.max(0, Math.min(nLm - 1, Math.round((-F - f0) / df)));
      lineSum += Lm[ip] + Lm[im];
      nLine += 2;
    }
    if (nLine < 4) {
      score[ci] = -Infinity;
      continue;
    }
    const lineMean = lineSum / nLine;

    let pen = -Infinity;
    for (let qi = 0; qi < COMB_FRACTIONS.length; qi++) {
      const q = COMB_FRACTIONS[qi];
      let pSum = 0.0;
      let pCnt = 0;
      for (let k = 0; k <= kmax; k++) {
        const F = d * (k + q);
        if (F < fmin) continue;
        if (F > fmax) break;
        const ip = Math.max(0, Math.min(nLm - 1, Math.round((F - f0) / df)));
        const im = Math.max(0, Math.min(nLm - 1, Math.round((-F - f0) / df)));
        pSum += Lm[ip] + Lm[im];
        pCnt += 2;
      }
      if (pCnt > 0) {
        const m = pSum / pCnt;
        if (m > pen) pen = m;
      }
    }
    score[ci] = Number.isFinite(pen) ? lineMean - penWeight * pen : -Infinity;
  }
  return score;
}

/**
 * Refine spacing Δ around delta0 (+-4 Hz, step 0.01 Hz) on 1s FFT (k=1..nHarm).
 */
function refineSpacing1s(fftObj, fs, delta0, fmin, nHarm = 3) {
  const { P, pMax, nfft, f0, df } = fftObj;
  const L = new Float64Array(nfft);
  const floor = 1e-12 * pMax + 1e-300;
  for (let i = 0; i < nfft; i++) L[i] = 10.0 * Math.log10(P[i] + floor);

  const Lm = maximumFilter1d(L, 2 * Math.round(1.0 / df) + 1);
  const start = Math.max(fmin, delta0 - 4.0);
  const stop = Math.min(0.48 * fs, delta0 + 4.0);
  let bestDelta = delta0;
  let bestSc = -Infinity;

  for (let d = start; d <= stop + 1e-9; d += 0.01) {
    let num = 0.0;
    let den = 0.0;
    for (let k = 1; k <= nHarm; k++) {
      const F = d * k;
      if (F >= fmin && F <= 0.48 * fs) {
        const ip = Math.max(0, Math.min(nfft - 1, Math.round((F - f0) / df)));
        const im = Math.max(0, Math.min(nfft - 1, Math.round((-F - f0) / df)));
        const w = 1.0 / k;
        num += (Lm[ip] + Lm[im]) * w;
        den += 2.0 * w;
      }
    }
    const sc = num / Math.max(den, 1e-9);
    if (sc > bestSc) {
      bestSc = sc;
      bestDelta = d;
    }
  }
  return bestDelta;
}

/**
 * [6] Estimate rotor frequency f_rot = Δ / N_b via 1s FFT HERM comb.
 */
export function estimateRotorFreq(yRe, yIm, fs, fEdge, det, longFft = null, keepCurve = false) {
  const [lo, hi] = det.rotor_search_hz;
  const fmin = det.rotor_line_fmin_hz;
  const fmax = Math.min(fEdge ? fEdge : fs / 2.0, 0.98 * (fs / 2.0));
  if (fmax <= fmin + 2 * lo) {
    return { rotor: null, spacing: null, combCurve: null };
  }

  const fftObj = longFft ?? computeLongFftPower(yRe, yIm, fs);
  const { P, pMax, nfft, f0, df } = fftObj;
  const L = new Float64Array(nfft);
  const floor = 1e-12 * pMax + 1e-300;
  for (let i = 0; i < nfft; i++) L[i] = 10.0 * Math.log10(P[i] + floor);

  const penWeight = det.comb_penalty_weight ?? 1.0;
  let spacing = null;
  let combCurve = null;

  const passes = [
    { step: 0.25, wHz: 4.0, span: null },
    { step: 0.01, wHz: 1.0, span: 0.3 },
  ];

  for (const { step, wHz, span } of passes) {
    const Lm = maximumFilter1d(L, 2 * Math.round(wHz / df) + 1);
    const cStart = span === null ? lo : Math.max(lo, spacing - span);
    const cStop = span === null ? hi : Math.min(hi, spacing + span);
    const count = Math.floor((cStop - cStart + 1e-9) / step) + 1;
    const cands = new Float64Array(count);
    for (let i = 0; i < count; i++) cands[i] = cStart + i * step;

    const sc = combScore(Lm, f0, df, cands, fmin, fmax, penWeight);
    let bestIdx = -1;
    let bestVal = -Infinity;
    for (let i = 0; i < count; i++) {
      if (Number.isFinite(sc[i]) && sc[i] > bestVal) {
        bestVal = sc[i];
        bestIdx = i;
      }
    }
    if (bestIdx < 0) return { rotor: null, spacing: null, combCurve };
    spacing = cands[bestIdx];

    if (keepCurve && span === null) {
      // Subsample coarse curve (step 1 Hz) for fast plotting
      const deltas = [];
      const scores = [];
      for (let i = 0; i < count; i += 4) {
        let localMax = sc[i];
        for (let j = 1; j < 4 && i + j < count; j++) {
          if (sc[i + j] > localMax) localMax = sc[i + j];
        }
        deltas.push(cands[i]);
        scores.push(Number.isFinite(localMax) ? localMax : null);
      }
      combCurve = { deltas, scores, bestDelta: spacing };
    }
  }

  return {
    rotor: spacing / Math.round(det.n_blades_per_rotor),
    spacing,
    combCurve,
  };
}

/**
 * Downsample 1s FFT positive-frequency spectrum preserving peaks for UI rendering.
 */
function buildFftDisplay(fftObj, maxPoints = 2000) {
  const { P, pMax, nfft, f0, df } = fftObj;
  const half = nfft >> 1;
  // Positive side: indices [half .. nfft-1], frequencies [0 .. fs/2)
  const nPos = nfft - half;
  const stride = Math.max(1, Math.floor(nPos / maxPoints));
  const outLen = Math.ceil(nPos / stride);
  const fPos = new Float32Array(outLen);
  const dbPos = new Float32Array(outLen);
  const ref = Math.max(pMax, 1e-300);

  for (let i = 0; i < outLen; i++) {
    const start = half + i * stride;
    const end = Math.min(nfft, start + stride);
    let bestP = P[start];
    let bestK = start;
    for (let k = start + 1; k < end; k++) {
      if (P[k] > bestP) {
        bestP = P[k];
        bestK = k;
      }
    }
    fPos[i] = f0 + bestK * df;
    dbPos[i] = 10.0 * Math.log10(Math.max(bestP / ref, 1e-12));
  }
  return { fPos, dbPos };
}

/**
 * Full C-UAS DSP detection pipeline matching src/algorithm/cuas_detector.py::detect().
 */
export function detect(reIn, imIn, fs, cfg, keepMaps = false) {
  const tStart = performance.now();
  const stftCfg = cfg.stft;
  const det = cfg.detector;
  const advCfg = cfg.advanced || {};

  const N = reIn.length;
  let meanRe = 0.0;
  let meanIm = 0.0;
  for (let i = 0; i < N; i++) {
    meanRe += reIn[i];
    meanIm += imIn[i];
  }
  meanRe /= N;
  meanIm /= N;

  const xRawRe = new Float64Array(N);
  const xRawIm = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    xRawRe[i] = reIn[i] - meanRe;
    xRawIm[i] = imIn[i] - meanIm;
  }

  let xRe = xRawRe;
  let xIm = xRawIm;

  // [0-Adv] Adaptive dynamic clutter filter
  let clutterFiltered = false;
  let clutterNotchHz = 0.0;
  let clutterEdgeHz = 0.0;
  if (advCfg.clutter_filter_enabled) {
    const res = suppressClutter(xRe, xIm, fs, advCfg, stftCfg);
    xRe = res.re;
    xIm = res.im;
    clutterFiltered = res.filtered;
    clutterNotchHz = res.notchHz;
    clutterEdgeHz = res.edgeHz;
  }

  // [0b-Adv] Clutter-only 3rd class check
  if (advCfg.clutter_class_enabled) {
    const clut = isClutterOnly(xRe, xIm, fs, stftCfg, advCfg);
    if (clut.isClut) {
      const stMd = baselineStft(xRe, xIm, fs, stftCfg);
      const out = {
        bandwidth_hz: 0.0,
        f_lo_hz: null,
        f_hi_hz: null,
        noise_floor: median(stMd.P_mean),
        f_body_hz: 0.0,
        f_body_coarse_hz: 0.0,
        predicted_class: "clutter",
        confidence_score: clut.conf,
        rotor_freq_hz: null,
        line_spacing_hz: null,
        harmonic_welch_score: null,
        harmonic_fft_score: null,
        decision_source: "clutter_only",
        clutter_filtered: clutterFiltered,
        clutter_notch_hz: clutterNotchHz,
        clutter_edge_hz: clutterEdgeHz,
        clutter_margin_db: clut.marginDb,
        processing_time_ms: performance.now() - tStart,
      };
      if (keepMaps) {
        const stRaw = baselineStft(xRawRe, xRawIm, fs, stftCfg);
        out.maps = packMaps(stRaw, stMd, null, null, xRe, xIm);
      }
      return out;
    }
  }

  // [1] Body Doppler
  const { fBody, fCoarse } = estimateBodyDoppler(xRe, xIm, fs, stftCfg);
  // [2] Extract micro-Doppler
  const y = extractMicroDoppler(xRe, xIm, fs, fBody, det);
  // [3] Micro-Doppler STFT
  const stMd = baselineStft(y.re, y.im, fs, stftCfg);
  // [4] Bandwidth
  const { bw, fLo, fHi, floor } = microDopplerBandwidth(stMd.f, stMd.P_mean, det.bw_threshold_db, advCfg);

  // Share 1s FFT across harmonic_gap_comb_score, estimate_rotor_freq, and UI display
  let longFft = null;
  const needLongFft = Boolean(advCfg.harmonic_comb_enabled) || keepMaps;
  if (needLongFft) {
    longFft = computeLongFftPower(y.re, y.im, fs);
  }

  // [4b-Adv] Harmonic gap comb detector
  let harm = null;
  if (advCfg.harmonic_comb_enabled) {
    harm = harmonicGapCombScore(y.re, y.im, fs, det, advCfg, longFft);
  }

  // [5] Decision
  const T0 = det.T0_hz;
  let pred = null;
  let conf = null;
  let bwUav = false;
  let harmUav = false;
  let decisionSource = "bandwidth";

  if (T0 !== null && T0 !== undefined) {
    bwUav = bw > T0;
    const wThr = advCfg.harmonic_welch_threshold ?? 1.5;
    const hrThr = advCfg.harmonic_fft_threshold ?? 1.2;
    if (harm !== null) {
      harmUav = harm.w_score > wThr || harm.hr_score > hrThr;
    }
    pred = bwUav || harmUav ? "uav" : "bird";
    const scale = det.confidence_scale_hz || 0.1 * T0;
    if (pred === "uav" && !bwUav && harm !== null) {
      decisionSource = "harmonic_comb";
      const ratio = Math.max(
        harm.w_score / Math.max(wThr, 1e-6),
        harm.hr_score / Math.max(hrThr, 1e-6)
      );
      conf = 1.0 / (1.0 + Math.exp(-(ratio - 1.0) / 0.5));
    } else {
      conf = 1.0 / (1.0 + Math.exp(-Math.abs(bw - T0) / scale));
    }
  }

  // [6] Rotor frequency estimation
  let rotor = null;
  let spacing = null;
  let combCurve = null;
  if (pred === "uav" || pred === null) {
    if (!longFft) longFft = computeLongFftPower(y.re, y.im, fs);
    const fEdge = fLo !== null ? Math.max(Math.abs(fLo), Math.abs(fHi)) : null;
    if (pred === "uav" && !bwUav && harm !== null) {
      const hrThrVal = advCfg.harmonic_fft_threshold ?? 1.2;
      const delta0 = harm.hr_score > hrThrVal ? harm.hr_delta : harm.w_delta;
      spacing = refineSpacing1s(longFft, fs, delta0, det.rotor_line_fmin_hz);
      rotor = spacing / Math.round(det.n_blades_per_rotor);
      if (keepMaps) {
        const tmp = estimateRotorFreq(y.re, y.im, fs, fEdge, det, longFft, true);
        combCurve = tmp.combCurve;
      }
    } else {
      const res = estimateRotorFreq(y.re, y.im, fs, fEdge, det, longFft, keepMaps);
      rotor = res.rotor;
      spacing = res.spacing;
      combCurve = res.combCurve;
    }
  }

  const out = {
    bandwidth_hz: bw,
    f_lo_hz: fLo,
    f_hi_hz: fHi,
    noise_floor: floor,
    f_body_hz: fBody,
    f_body_coarse_hz: fCoarse,
    predicted_class: pred,
    confidence_score: conf,
    rotor_freq_hz: pred === "uav" ? rotor : null,
    line_spacing_hz: spacing,
    harmonic_welch_score: harm ? harm.w_score : null,
    harmonic_fft_score: harm ? harm.hr_score : null,
    harmonic_welch_delta: harm ? harm.w_delta : null,
    harmonic_fft_delta: harm ? harm.hr_delta : null,
    decision_source: decisionSource,
    clutter_filtered: clutterFiltered,
    clutter_notch_hz: clutterNotchHz,
    clutter_edge_hz: clutterEdgeHz,
    threshold_T0_hz: T0,
    bw_threshold_db: det.bw_threshold_db,
    processing_time_ms: performance.now() - tStart,
  };

  if (keepMaps) {
    const stRaw = baselineStft(xRawRe, xRawIm, fs, stftCfg);
    const fftDisp = longFft ? buildFftDisplay(longFft) : null;
    out.maps = packMaps(stRaw, stMd, fftDisp, combCurve, xRawRe, xRawIm);
  }
  return out;
}

function packMaps(stRaw, stMd, fftDisp, combCurve, waveRe, waveIm) {
  const nTotal = stRaw.nFreq * stRaw.nTime;
  const rawDb = new Float32Array(nTotal);
  const mdDb = new Float32Array(nTotal);
  let rawMax = -Infinity;
  let mdMax = -Infinity;

  for (let i = 0; i < nTotal; i++) {
    const r = 10.0 * Math.log10(Math.max(stRaw.P[i], 1e-20));
    const m = 10.0 * Math.log10(Math.max(stMd.P[i], 1e-20));
    rawDb[i] = r;
    mdDb[i] = m;
    if (r > rawMax) rawMax = r;
    if (m > mdMax) mdMax = m;
  }

  const pMeanDb = new Float32Array(stMd.nFreq);
  for (let i = 0; i < stMd.nFreq; i++) {
    pMeanDb[i] = 10.0 * Math.log10(Math.max(stMd.P_mean[i], 1e-20));
  }

  const waveLen = Math.min(500, waveRe.length); // first 50 ms at 10 kHz
  const wI = new Float32Array(waveLen);
  const wQ = new Float32Array(waveLen);
  for (let i = 0; i < waveLen; i++) {
    wI[i] = waveRe[i];
    wQ[i] = waveIm[i];
  }

  return {
    f: Float32Array.from(stMd.f),
    t: Float32Array.from(stMd.t),
    nFreq: stMd.nFreq,
    nTime: stMd.nTime,
    rawDb,
    rawMax,
    mdDb,
    mdMax,
    pMeanDb,
    fftDisp,
    combCurve,
    waveI: wI,
    waveQ: wQ,
  };
}
