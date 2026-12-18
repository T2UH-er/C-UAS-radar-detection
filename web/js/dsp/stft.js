/**
 * stft.js — Complex two-sided STFT and Welch PSD matching
 * scipy.signal.stft(..., return_onesided=False, scaling='spectrum')
 * and scipy.signal.welch(..., return_onesided=False, scaling='spectrum').
 */

import { fftInPlace, fftfreqShifted, periodicHann } from "./fft.js";

export const BASELINE_STFT = {
  window: "Hanning",
  nperseg: 128,
  noverlap: 96,
  hop_size: 32,
  nfft: 256,
};

/**
 * Baseline two-sided complex STFT.
 * Returns:
 *   f      : Float64Array [nfft] (fftshifted, -fs/2 .. fs/2 - df)
 *   t      : Float64Array [nFrames] (frame centers in seconds)
 *   P      : Float64Array [nfft * nFrames] row-major |S[freq, frame]|^2
 *   P_mean : Float64Array [nfft] mean power over time
 *   nFreq  : nfft
 *   nTime  : nFrames
 */
export function baselineStft(reIn, imIn, fs, stftCfg = null) {
  const nperseg = stftCfg?.nperseg ?? BASELINE_STFT.nperseg;
  const noverlap = stftCfg?.noverlap ?? BASELINE_STFT.noverlap;
  const nfft = stftCfg?.nfft ?? BASELINE_STFT.nfft;
  const hop = nperseg - noverlap;
  const N = reIn.length;

  const nFrames = Math.floor((N - nperseg) / hop) + 1;
  if (nFrames < 1) {
    throw new Error(`Signal length ${N} < nperseg ${nperseg}`);
  }

  const win = periodicHann(nperseg);
  let winSum = 0.0;
  for (let i = 0; i < nperseg; i++) winSum += win[i];
  const invScale2 = 1.0 / (winSum * winSum);

  const f = fftfreqShifted(nfft, fs);
  const t = new Float64Array(nFrames);
  const P = new Float64Array(nfft * nFrames);
  const P_mean = new Float64Array(nfft);
  const bufRe = new Float64Array(nfft);
  const bufIm = new Float64Array(nfft);
  const half = nfft >> 1;

  for (let m = 0; m < nFrames; m++) {
    const start = m * hop;
    t[m] = (start + nperseg * 0.5) / fs;
    bufRe.fill(0.0);
    bufIm.fill(0.0);
    for (let i = 0; i < nperseg; i++) {
      const wi = win[i];
      bufRe[i] = reIn[start + i] * wi;
      bufIm[i] = imIn[start + i] * wi;
    }
    fftInPlace(bufRe, bufIm);

    // Store fftshifted |S|^2 directly in row-major [freq * nFrames + m]
    for (let k = 0; k < nfft; k++) {
      const src = (k + half) & (nfft - 1);
      const pw = (bufRe[src] * bufRe[src] + bufIm[src] * bufIm[src]) * invScale2;
      P[k * nFrames + m] = pw;
      P_mean[k] += pw;
    }
  }

  const invFrames = 1.0 / nFrames;
  for (let k = 0; k < nfft; k++) {
    P_mean[k] *= invFrames;
  }

  return { f, t, P, P_mean, nFreq: nfft, nTime: nFrames };
}

/**
 * Two-sided complex Welch PSD matching:
 *   scipy.signal.welch(y, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap,
 *                      nfft=nfft, return_onesided=False, detrend=False, scaling='spectrum')
 * followed by fftshift(fw), fftshift(Pw).
 */
export function welchPsd(reIn, imIn, fs, nperseg, noverlap, nfft) {
  const N = reIn.length;
  const segLen = Math.min(nperseg, N);
  const hop = Math.max(1, segLen - noverlap);
  const nFrames = Math.floor((N - segLen) / hop) + 1;

  const win = periodicHann(segLen);
  let winSum = 0.0;
  for (let i = 0; i < segLen; i++) winSum += win[i];
  const invScale2 = 1.0 / (winSum * winSum);

  const fw = fftfreqShifted(nfft, fs);
  const Pw = new Float64Array(nfft);
  const bufRe = new Float64Array(nfft);
  const bufIm = new Float64Array(nfft);
  const half = nfft >> 1;

  for (let m = 0; m < nFrames; m++) {
    const start = m * hop;
    bufRe.fill(0.0);
    bufIm.fill(0.0);
    for (let i = 0; i < segLen; i++) {
      const wi = win[i];
      bufRe[i] = reIn[start + i] * wi;
      bufIm[i] = imIn[start + i] * wi;
    }
    fftInPlace(bufRe, bufIm);

    for (let k = 0; k < nfft; k++) {
      const src = (k + half) & (nfft - 1);
      Pw[k] += (bufRe[src] * bufRe[src] + bufIm[src] * bufIm[src]) * invScale2;
    }
  }

  const invFrames = 1.0 / nFrames;
  for (let k = 0; k < nfft; k++) {
    Pw[k] *= invFrames;
  }
  return { fw, Pw };
}
