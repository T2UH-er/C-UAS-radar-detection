/**
 * filter.js — Exact digital Butterworth SOS design + zero-phase sosfiltfilt
 * matching scipy.signal.butter(..., output='sos') and scipy.signal.sosfiltfilt.
 */

/**
 * Design an even-order digital Butterworth IIR filter as Second-Order Sections.
 * Returns Array of [b0, b1, b2, 1, a1, a2].
 * Supports btype = 'highpass' | 'lowpass'.
 */
export function butterSOS(order, fc, fs, btype = "highpass") {
  if (order % 2 !== 0 || order < 2) {
    throw new Error(`butterSOS requires even order >= 2, got ${order}`);
  }
  if (fc <= 0 || fc >= fs / 2) {
    throw new Error(`Cutoff frequency fc=${fc} must be in (0, fs/2=${fs / 2})`);
  }
  const W = Math.tan((Math.PI * fc) / fs);
  const W2 = W * W;
  const nSec = order / 2;
  const sections = [];

  for (let m = 0; m < nSec; m++) {
    // Analog prototype conjugate pole angles in left half-plane
    const theta = (Math.PI * (2 * m + order + 1)) / (2 * order);
    const c = -2.0 * Math.cos(theta); // > 0
    const a0 = 1.0 + c * W + W2;
    const a1 = (2.0 * (W2 - 1.0)) / a0;
    const a2 = (1.0 - c * W + W2) / a0;

    let b0, b1, b2;
    if (btype === "highpass") {
      b0 = 1.0 / a0;
      b1 = -2.0 / a0;
      b2 = 1.0 / a0;
    } else if (btype === "lowpass") {
      b0 = W2 / a0;
      b1 = (2.0 * W2) / a0;
      b2 = W2 / a0;
    } else {
      throw new Error(`Unsupported btype: ${btype}`);
    }
    sections.push([b0, b1, b2, 1.0, a1, a2]);
  }
  return sections;
}

/**
 * Steady-state initial conditions matching scipy.signal.sosfilt_zi(sos).
 * For each section (Direct Form II Transposed), solves (I - A) zi = b - a*b0
 * scaled by cumulative DC gain of preceding sections.
 */
export function sosfiltZi(sos) {
  const zi = [];
  let scale = 1.0;
  for (let s = 0; s < sos.length; s++) {
    const [b0, b1, b2, , a1, a2] = sos[s];
    const denom = 1.0 + a1 + a2;
    const yss = (b0 + b1 + b2) / denom;
    const z1 = b2 - a2 * yss;
    const z0 = b1 - a1 * yss + z1;
    zi.push([z0 * scale, z1 * scale]);
    scale *= yss;
  }
  return zi;
}

/**
 * Direct Form II Transposed SOS filter matching scipy.signal.sosfilt(sos, x, zi=zi).
 */
export function sosfilt(sos, x, ziInit = null) {
  const n = x.length;
  let cur = Float64Array.from(x);
  const out = new Float64Array(n);

  for (let s = 0; s < sos.length; s++) {
    const [b0, b1, b2, , a1, a2] = sos[s];
    let z0 = ziInit ? ziInit[s][0] : 0.0;
    let z1 = ziInit ? ziInit[s][1] : 0.0;
    for (let i = 0; i < n; i++) {
      const xi = cur[i];
      const yi = b0 * xi + z0;
      z0 = b1 * xi - a1 * yi + z1;
      z1 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
    if (s < sos.length - 1) {
      cur.set(out);
    }
  }
  return out;
}

/**
 * Zero-phase forward-backward SOS filter matching scipy.signal.sosfiltfilt(sos, x).
 * Uses odd extension of length padlen = 3 * (2 * nSections + 1) and sosfilt_zi.
 */
export function sosfiltfilt(sos, x) {
  const n = x.length;
  const nSec = sos.length;
  const ntaps = 2 * nSec + 1;
  const padlen = Math.min(3 * ntaps, n - 1);

  // Odd extension: left = 2*x[0] - x[padlen..1], right = 2*x[n-1] - x[n-2..n-1-padlen]
  const extLen = n + 2 * padlen;
  const ext = new Float64Array(extLen);
  const x0 = x[0];
  const xn = x[n - 1];
  for (let i = 0; i < padlen; i++) {
    ext[i] = 2.0 * x0 - x[padlen - i];
  }
  ext.set(x, padlen);
  for (let i = 0; i < padlen; i++) {
    ext[padlen + n + i] = 2.0 * xn - x[n - 2 - i];
  }

  const ziUnit = sosfiltZi(sos);

  // Forward pass
  const ziFwd = ziUnit.map(([z0, z1]) => [z0 * ext[0], z1 * ext[0]]);
  const fwd = sosfilt(sos, ext, ziFwd);

  // Reverse
  const rev = new Float64Array(extLen);
  for (let i = 0; i < extLen; i++) {
    rev[i] = fwd[extLen - 1 - i];
  }

  // Backward pass
  const ziBwd = ziUnit.map(([z0, z1]) => [z0 * rev[0], z1 * rev[0]]);
  const bwd = sosfilt(sos, rev, ziBwd);

  // Reverse back and unpad
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    y[i] = bwd[extLen - 1 - (padlen + i)];
  }
  return y;
}

/**
 * Apply real sosfiltfilt independently to complex (re, im) arrays.
 */
export function sosfiltfiltComplex(sos, re, im) {
  return {
    re: sosfiltfilt(sos, re),
    im: sosfiltfilt(sos, im),
  };
}
