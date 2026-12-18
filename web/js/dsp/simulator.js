/**
 * simulator.js — 3D Physical CW Radar Micro-Doppler Signal Simulator
 * Ported from src/data_generator/baseline/generate_baseline.py with optional
 * dynamic clutter, rotor jitter, and root-concentrated blade modeling (3B style).
 */

import { butterSOS, sosfiltfiltComplex } from "./filter.js";

export const C0 = 299_792_458.0;
export const FC_DEFAULT_HZ = 5.8e9;
export const FS_DEFAULT_HZ = 10_000.0;

/**
 * Deterministic Mulberry32 PRNG + Box-Muller Gaussian generator.
 */
export function createRng(seed = 2026) {
  let state = (seed >>> 0) || 1;
  let spare = null;

  function random() {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
  }

  function uniform(lo, hi) {
    return lo + (hi - lo) * random();
  }

  function randn() {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = random();
    while (v <= 1e-12) v = random();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const ang = 2.0 * Math.PI * v;
    spare = mag * Math.sin(ang);
    return mag * Math.cos(ang);
  }

  return { random, uniform, randn };
}

function unit3(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}

function buildGeometry(params) {
  const R0 = params.range_m ?? 200.0;
  const az = ((params.azimuth_deg ?? 15.0) * Math.PI) / 180.0;
  const el = ((params.elevation_deg ?? 15.0) * Math.PI) / 180.0;
  const v = params.speed_mps ?? 10.0;
  const alpha = ((params.aspect_angle_deg ?? 25.0) * Math.PI) / 180.0;
  const approaching = params.approaching !== false;

  const u = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
  const p0 = [R0 * u[0], R0 * u[1], R0 * u[2]];
  const uH = unit3([u[0], u[1], 0.0]);
  const nH = [-uH[1], uH[0], 0.0];
  const sgn = approaching ? -1.0 : 1.0;
  const h = unit3([
    sgn * Math.cos(alpha) * uH[0] + Math.sin(alpha) * nH[0],
    sgn * Math.cos(alpha) * uH[1] + Math.sin(alpha) * nH[1],
    0.0,
  ]);
  const vel = [v * h[0], v * h[1], v * h[2]];
  const vRad = -(vel[0] * u[0] + vel[1] * u[1] + vel[2] * u[2]);
  return { R0, az, el, v, alpha, p0, h, vel, vRad };
}

function addPointEcho(re, im, px, py, pz, amp, fourPiOverLam, N) {
  for (let n = 0; n < N; n++) {
    const R = Math.hypot(px[n], py[n], pz[n]);
    const ph = -fourPiOverLam * R;
    re[n] += amp * Math.cos(ph);
    im[n] += amp * Math.sin(ph);
  }
}

/**
 * Generate a 1-second CW radar complex I/Q signal for:
 *   targetType: 'uav' | 'bird' | 'clutter'
 * Returns { re, im, fs, truth, physics }
 */
export function simulateScenario(params = {}) {
  const fs = params.fs_hz ?? FS_DEFAULT_HZ;
  const fc = params.fc_hz ?? FC_DEFAULT_HZ;
  const duration = params.duration_s ?? 1.0;
  const N = Math.round(duration * fs);
  const lam = C0 / fc;
  const fourPiOverLam = (4.0 * Math.PI) / lam;
  const rng = createRng(params.seed ?? 2026);
  const targetType = params.target_type ?? "uav";
  const snrDb = params.snr_db ?? 10.0;

  const sRe = new Float64Array(N);
  const sIm = new Float64Array(N);
  const geo = buildGeometry(params);
  const trueBodyDoppler = (2.0 * geo.vRad) / lam;

  let truth = {
    class: targetType,
    snr_db: snrDb,
    range_m: geo.R0,
    elevation_deg: (geo.el * 180.0) / Math.PI,
    aspect_angle_deg: (geo.alpha * 180.0) / Math.PI,
    radial_velocity: geo.vRad,
    true_body_doppler_hz: targetType === "clutter" ? 0.0 : trueBodyDoppler,
    rotor_freq: null,
    flapping_freq: null,
    flap_amplitude_deg: null,
    wing_length_m: null,
    n_scatter_points: 0,
  };

  let fTipTheory = 0.0;

  if (targetType === "uav") {
    const fRot = params.rotor_freq_hz ?? 110.0;
    const nBlades = Math.round(params.n_blades_per_rotor ?? 2);
    const L = params.blade_length_m ?? 0.12;
    const arm = 0.16;
    const bladeAmp = params.blade_amp_rel_body ?? 0.25;
    const jitterPct = params.rotor_jitter_pct ?? 0.0;
    const rootConcentrated = Boolean(params.root_concentrated_3b);
    const M = rootConcentrated ? 10 : 1; // 1 tip point (Baseline/3C) vs 10 root-weighted pts (3B demo)

    const h = geo.h;
    const sAx = [-h[1], h[0], 0.0];
    const spin = [1, -1, 1, -1];

    // Body scatterer
    const bx = new Float64Array(N);
    const by = new Float64Array(N);
    const bz = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      const t = n / fs;
      bx[n] = geo.p0[0] + geo.vel[0] * t;
      by[n] = geo.p0[1] + geo.vel[1] * t;
      bz[n] = geo.p0[2] + geo.vel[2] * t;
    }
    addPointEcho(sRe, sIm, bx, by, bz, 1.0, fourPiOverLam, N);

    // Radial weights along blade
    const rPts = [];
    const aPts = [];
    if (rootConcentrated) {
      // Simulate 3B-style blade where scatter amplitude drops steeply toward the tip (1 / r^2)
      let wSum = 0.0;
      for (let m = 1; m <= M; m++) {
        const rr = (L * m) / M;
        const w = 1.0 / (m * m);
        rPts.push(rr);
        aPts.push(w);
        wSum += w;
      }
      for (let m = 0; m < M; m++) aPts[m] = (bladeAmp * aPts[m]) / wSum;
    } else {
      rPts.push(L);
      aPts.push(bladeAmp);
    }

    const px = new Float64Array(N);
    const py = new Float64Array(N);
    const pz = new Float64Array(N);

    for (let i = 0; i < 4; i++) {
      const ang = Math.PI / 4.0 + (i * Math.PI) / 2.0;
      const hubDx = arm * (Math.cos(ang) * h[0] + Math.sin(ang) * sAx[0]);
      const hubDy = arm * (Math.cos(ang) * h[1] + Math.sin(ang) * sAx[1]);
      const phi0 = rng.uniform(0.0, 2.0 * Math.PI);
      const jitterFactor = jitterPct > 0 ? 1.0 + rng.uniform(-jitterPct, jitterPct) / 100.0 : 1.0;
      const frI = fRot * jitterFactor;

      for (let b = 0; b < nBlades; b++) {
        const basePh = phi0 + (2.0 * Math.PI * b) / nBlades;
        const omega = spin[i] * 2.0 * Math.PI * frI;
        for (let m = 0; m < M; m++) {
          const rr = rPts[m];
          const amp = aPts[m];
          for (let n = 0; n < N; n++) {
            const ph = omega * (n / fs) + basePh;
            const c = Math.cos(ph);
            const s = Math.sin(ph);
            px[n] = bx[n] + hubDx + rr * (c * h[0] + s * sAx[0]);
            py[n] = by[n] + hubDy + rr * (c * h[1] + s * sAx[1]);
            pz[n] = bz[n];
          }
          addPointEcho(sRe, sIm, px, py, pz, amp, fourPiOverLam, N);
        }
      }
    }

    fTipTheory = (2.0 * (2.0 * Math.PI * fRot * L) * Math.cos(geo.el)) / lam;
    truth.rotor_freq = fRot;
    truth.n_scatter_points = 1 + 4 * nBlades * M;
  } else if (targetType === "bird") {
    const fFlap = params.flapping_freq_hz ?? 5.0;
    const flapDeg = params.flap_amplitude_deg ?? 35.0;
    const A = (flapDeg * Math.PI) / 180.0;
    const Lw = params.wing_length_m ?? 0.35;
    const nTotal = Math.round(params.bird_scatter_points ?? 7);
    const K = Math.max(1, Math.floor((nTotal - 1) / 2));
    const aW = 0.3;

    const h = geo.h;
    const sAx = [-h[1], h[0], 0.0];
    const phi0 = rng.uniform(0.0, 2.0 * Math.PI);

    const bx = new Float64Array(N);
    const by = new Float64Array(N);
    const bz = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      const t = n / fs;
      bx[n] = geo.p0[0] + geo.vel[0] * t;
      by[n] = geo.p0[1] + geo.vel[1] * t;
      bz[n] = geo.p0[2] + geo.vel[2] * t;
    }
    addPointEcho(sRe, sIm, bx, by, bz, 1.0, fourPiOverLam, N);

    const px = new Float64Array(N);
    const py = new Float64Array(N);
    const pz = new Float64Array(N);
    const omega = 2.0 * Math.PI * fFlap;

    for (const side of [1.0, -1.0]) {
      for (let k = 1; k <= K; k++) {
        const rr = (Lw * k) / K;
        for (let n = 0; n < N; n++) {
          const th = A * Math.sin(omega * (n / fs) + phi0);
          const ct = Math.cos(th);
          const st = Math.sin(th);
          px[n] = bx[n] + rr * side * ct * sAx[0];
          py[n] = by[n] + rr * side * ct * sAx[1];
          pz[n] = bz[n] + rr * st;
        }
        addPointEcho(sRe, sIm, px, py, pz, aW, fourPiOverLam, N);
      }
    }

    fTipTheory = (2.0 * A * 2.0 * Math.PI * fFlap * Lw) / lam;
    truth.flapping_freq = fFlap;
    truth.flap_amplitude_deg = flapDeg;
    truth.wing_length_m = Lw;
    truth.n_scatter_points = 1 + 2 * K;
  }

  // Signal power for target (if present)
  let pSig = 0.0;
  for (let i = 0; i < N; i++) pSig += sRe[i] * sRe[i] + sIm[i] * sIm[i];
  pSig /= N;

  // Dynamic clutter injection (either clutter-only or target + clutter)
  const clutterLevel = targetType === "clutter" ? (params.clutter_level === "none" ? "medium" : (params.clutter_level ?? "medium")) : (params.clutter_level ?? "none");
  const clutterPresets = {
    low: { sigmaHz: 20.0, scrDb: 6.0 },
    medium: { sigmaHz: 40.0, scrDb: 0.0 },
    high: { sigmaHz: 60.0, scrDb: -5.0 },
  };

  let cRe = null;
  let cIm = null;
  if (clutterLevel !== "none" && clutterPresets[clutterLevel]) {
    const preset = clutterPresets[clutterLevel];
    const fcClut = Math.min(0.45 * fs, preset.sigmaHz);
    const wRe = new Float64Array(N);
    const wIm = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      wRe[i] = rng.randn();
      wIm[i] = rng.randn();
    }
    const sosLp = butterSOS(4, fcClut, fs, "lowpass");
    const filt = sosfiltfiltComplex(sosLp, wRe, wIm);
    let pC = 0.0;
    for (let i = 0; i < N; i++) pC += filt.re[i] * filt.re[i] + filt.im[i] * filt.im[i];
    pC = Math.max(pC / N, 1e-12);

    const targetRefPower = targetType === "clutter" ? 1.0 : Math.max(pSig, 1e-6);
    const desiredClutPower = targetType === "clutter"
      ? 1.0
      : targetRefPower / Math.pow(10.0, preset.scrDb / 10.0);
    const gain = Math.sqrt(desiredClutPower / pC);
    cRe = new Float64Array(N);
    cIm = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      cRe[i] = filt.re[i] * gain;
      cIm[i] = filt.im[i] * gain;
    }
  }

  // Combine target + clutter + AWGN
  const refPower = targetType === "clutter" ? 1.0 : Math.max(pSig, 1e-12);
  const sigma2 = refPower / Math.pow(10.0, snrDb / 10.0);
  const noiseStd = Math.sqrt(sigma2 / 2.0);

  const outRe = new Float64Array(N);
  const outIm = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let r = sRe[i] + noiseStd * rng.randn();
    let im = sIm[i] + noiseStd * rng.randn();
    if (cRe) {
      r += cRe[i];
      im += cIm[i];
    }
    // Quantize through float32 just like saved Baseline complex64
    outRe[i] = Math.fround(r);
    outIm[i] = Math.fround(im);
  }

  const fMaxTotal = Math.abs(truth.true_body_doppler_hz) + fTipTheory;
  const nyquistHz = fs / 2.0;

  return {
    re: outRe,
    im: outIm,
    fs,
    truth,
    physics: {
      lambda_m: lam,
      nyquist_hz: nyquistHz,
      f_body_hz: truth.true_body_doppler_hz,
      f_tip_hz: fTipTheory,
      f_total_max_hz: fMaxTotal,
      nyquist_margin_hz: nyquistHz - fMaxTotal,
      is_aliasing: fMaxTotal >= nyquistHz,
      clutter_level: clutterLevel,
    },
  };
}
