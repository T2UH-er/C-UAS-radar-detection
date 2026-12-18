/**
 * fft.js — Radix-2 Cooley-Tukey Complex FFT, window functions, and array helpers.
 * Designed for 1:1 numerical parity with NumPy/SciPy in browser and Node.js.
 */

const _twiddleCache = new Map();

function getPlan(n) {
  let plan = _twiddleCache.get(n);
  if (plan) return plan;
  if ((n & (n - 1)) !== 0 || n < 2) {
    throw new Error(`FFT size must be a power of 2 >= 2, got ${n}`);
  }
  const bits = Math.round(Math.log2(n));
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2);
  const sin = new Float64Array(n / 2);
  for (let k = 0; k < n / 2; k++) {
    const ang = (-2.0 * Math.PI * k) / n;
    cos[k] = Math.cos(ang);
    sin[k] = Math.sin(ang);
  }
  plan = { n, rev, cos, sin };
  _twiddleCache.set(n, plan);
  return plan;
}

/**
 * In-place complex Radix-2 FFT on (re, im) Float64Arrays of length N = 2^k.
 */
export function fftInPlace(re, im) {
  const n = re.length;
  const { rev, cos, sin } = getPlan(n);

  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < half; j++) {
        const twIdx = j * step;
        const wr = cos[twIdx];
        const wi = sin[twIdx];
        const k = i + j;
        const l = k + half;
        const vr = re[l] * wr - im[l] * wi;
        const vi = re[l] * wi + im[l] * wr;
        re[l] = re[k] - vr;
        im[l] = im[k] - vi;
        re[k] += vr;
        im[k] += vi;
      }
    }
  }
}

/**
 * Zero-padded complex FFT returning { re, im } of length nfft.
 */
export function fftComplex(reIn, imIn, nfft) {
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const len = Math.min(reIn.length, nfft);
  for (let i = 0; i < len; i++) {
    re[i] = reIn[i];
    im[i] = imIn[i];
  }
  fftInPlace(re, im);
  return { re, im };
}

/**
 * Matches np.fft.fftshift for 1D arrays (even or odd length).
 */
export function fftshift(arr) {
  const n = arr.length;
  const mid = Math.floor((n + 1) / 2);
  const out = new Float64Array(n);
  for (let i = 0; i < n - mid; i++) out[i] = arr[i + mid];
  for (let i = 0; i < mid; i++) out[n - mid + i] = arr[i];
  return out;
}

/**
 * Matches np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)) for even n.
 */
export function fftfreqShifted(n, fs) {
  const f = new Float64Array(n);
  const df = fs / n;
  const half = Math.floor(n / 2);
  for (let i = 0; i < n; i++) {
    f[i] = (i - half) * df;
  }
  return f;
}

/**
 * Periodic Hann window: matches scipy.signal.get_window("hann", M, fftbins=True)
 * used by scipy.signal.stft and scipy.signal.welch.
 */
export function periodicHann(M) {
  const w = new Float64Array(M);
  for (let n = 0; n < M; n++) {
    w[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / M));
  }
  return w;
}

/**
 * Symmetric Hann window: matches numpy.hanning(M).
 */
export function symmetricHann(M) {
  const w = new Float64Array(M);
  if (M === 1) {
    w[0] = 1.0;
    return w;
  }
  const denom = M - 1;
  for (let n = 0; n < M; n++) {
    w[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / denom));
  }
  return w;
}

/**
 * Matches np.percentile(arr, q) with default linear interpolation.
 */
export function percentile(arr, q) {
  const sorted = Float64Array.from(arr);
  sorted.sort();
  const n = sorted.length;
  if (n === 0) return NaN;
  if (n === 1) return sorted[0];
  const pos = (q / 100.0) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

export function median(arr) {
  return percentile(arr, 50.0);
}

export function nextPow2(n) {
  return 1 << Math.ceil(Math.log2(Math.max(1, n)));
}

export function toDb(val, floor = 1e-20) {
  return 10.0 * Math.log10(Math.max(val, floor));
}
