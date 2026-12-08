"""
micro_doppler_bw.py
===================
Pure DSP pipeline matching Agreement.xlsx:
  STFT (Hanning, nperseg=128, overlap=75%, hop=32, nfft=256)
    --> Micro-Doppler extraction (adaptive Gaussian noise floor separation)
    --> Compute Micro-Doppler Bandwidth B_mD (Hz)
    --> Classify against calibrated threshold T0:
          B_mD < T0  -> "bird"
          B_mD >= T0 -> "uav"

Also estimates:
  - estimated_doppler_shift_hz (body Doppler peak with parabolic refinement)
  - estimated_rotor_freq_hz    (HERM comb frequency when predicted == "uav")
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import stft


def compute_stft_spectrogram(
    iq_signal: np.ndarray,
    fs: float,
    stft_params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute two-sided fftshifted STFT power spectrogram using exact Agreement params.
    Returns: (freqs_hz, times_s, sxx_power)
    """
    iq_1d = np.asarray(iq_signal, dtype=np.complex128).reshape(-1)
    win_name = str(stft_params.get("window", "Hanning")).lower()
    window = "hann" if "han" in win_name else win_name
    nperseg = int(stft_params.get("nperseg", 128))
    noverlap = int(stft_params.get("noverlap", 96))
    nfft = int(stft_params.get("nfft", 256))

    freqs, times, zxx = stft(
        iq_1d,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        return_onesided=False,
        boundary=None,
        padded=False,
    )
    freqs = np.fft.fftshift(freqs)
    zxx = np.fft.fftshift(zxx, axes=0)
    sxx_power = np.abs(zxx) ** 2
    return freqs, times, sxx_power


def _effective_stft_looks(nperseg: int, hop_size: int, n_frames: int) -> float:
    """
    Compute Welch effective number of independent STFT frames for Hann window
    variance reduction under circular complex AWGN.
    """
    w = np.hanning(nperseg)
    norm_w2 = float(np.sum(w ** 2))
    inv_eff = 1.0 / max(1, n_frames)
    max_lag = (nperseg - 1) // hop_size
    for m in range(1, max_lag + 1):
        shift = m * hop_size
        if shift >= nperseg:
            break
        rho = float(np.sum(w[: nperseg - shift] * w[shift:]) / (norm_w2 + 1e-12))
        weight = (n_frames - m) / max(1, n_frames)
        inv_eff += 2.0 * (weight / max(1, n_frames)) * (rho ** 2)
    return float(1.0 / max(inv_eff, 1e-12))


def estimate_micro_doppler_bandwidth(
    freqs: np.ndarray,
    sxx_power: np.ndarray,
    stft_params: Dict[str, Any],
    noise_sigma_multiplier: float = 4.0,
    peak_dynamic_range_db: float = 25.0,
) -> Tuple[float, Dict[str, Any]]:
    """
    Extract the Micro-Doppler Bandwidth B_mD (Hz) from the STFT power spectrogram.

    Steps:
      1. Average STFT power over time frames -> P_avg(f) (suppresses AWGN variance).
      2. Estimate Gaussian noise floor mu_n from the 20th percentile of P_avg(f)
         with analytical Welch order-statistic bias correction.
      3. Combine the Gaussian noise gate (mu_n + k_sigma * sigma_n) with a
         relative dynamic-range gate (peak - 25 dB) so Hann window sidelobes
         (-31.5 dB) never cause false widening at high SNR (+20 dB).
      4. Suppress isolated 1-bin noise outliers (require neighbor or high peak).
      5. Measure total frequency span (f_max - f_min + df) of active bins.
    """
    nperseg = int(stft_params.get("nperseg", 128))
    hop_size = int(stft_params.get("hop_size", 32))
    n_frames = sxx_power.shape[1]
    df = float(freqs[1] - freqs[0])

    # 1. Time-averaged power spectrum
    p_avg = np.mean(sxx_power, axis=1)

    # 2. Robust Gaussian noise floor estimation (immune to wide UAV spectra)
    m_eff = _effective_stft_looks(nperseg=nperseg, hop_size=hop_size, n_frames=n_frames)
    # 20th percentile of N(mu, mu^2/m_eff) sits at mu * (1 - 0.8416 / sqrt(m_eff))
    q20_factor = max(0.5, 1.0 - 0.8416 / np.sqrt(m_eff))
    p_q20 = float(np.percentile(p_avg, 20.0))
    mu_n = p_q20 / q20_factor
    sigma_n = mu_n / np.sqrt(m_eff)

    # 3. Combined noise gate + dynamic range gate (suppresses Hann -31.5 dB sidelobes at high SNR)
    peak_idx = int(np.argmax(p_avg))
    peak_lin = float(p_avg[peak_idx])
    noise_gate_lin = mu_n + noise_sigma_multiplier * sigma_n
    rel_gate_lin = peak_lin * (10.0 ** (-peak_dynamic_range_db / 10.0))
    threshold_lin = max(noise_gate_lin, rel_gate_lin)
    raw_active = p_avg > threshold_lin

    # 4. Always include the global peak (body echo) and remove isolated single-bin noise spikes
    raw_active[peak_idx] = True

    cleaned_active = np.zeros_like(raw_active, dtype=bool)
    n_bins = len(raw_active)
    for i in range(n_bins):
        if not raw_active[i]:
            continue
        has_left = (i > 0) and raw_active[i - 1]
        has_right = (i < n_bins - 1) and raw_active[i + 1]
        # Keep bin if part of a >=2-bin cluster or very strong discrete HERM peak (> 12 sigma)
        is_strong_peak = p_avg[i] > (mu_n + 12.0 * sigma_n)
        if has_left or has_right or is_strong_peak:
            cleaned_active[i] = True

    cleaned_active[peak_idx] = True
    active_freqs = freqs[cleaned_active]

    if len(active_freqs) == 0:
        bw_hz = 0.0
        f_lo = float(freqs[peak_idx])
        f_hi = float(freqs[peak_idx])
    else:
        f_lo = float(np.min(active_freqs))
        f_hi = float(np.max(active_freqs))
        bw_hz = float((f_hi - f_lo) + df)

    # Sub-bin parabolic interpolation around STFT body peak
    if 0 < peak_idx < n_bins - 1:
        y0, y1, y2 = np.log(p_avg[peak_idx - 1 : peak_idx + 2] + 1e-18)
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        f_body_est = float(freqs[peak_idx] + delta * df)
    else:
        f_body_est = float(freqs[peak_idx])

    info = {
        "p_avg": p_avg,
        "noise_floor_lin": mu_n,
        "noise_sigma_lin": sigma_n,
        "threshold_lin": threshold_lin,
        "active_mask": cleaned_active,
        "active_bin_count": int(np.sum(cleaned_active)),
        "f_min_active_hz": f_lo,
        "f_max_active_hz": f_hi,
        "f_body_est_hz": f_body_est,
    }
    return bw_hz, info


def _estimate_uav_rotor_freq(
    iq_signal: np.ndarray,
    fs: float,
    f_body: float,
    num_blades: int = 2,
    f_rot_range: Tuple[float, float] = (75.0, 140.0),
) -> float:
    """
    Estimate UAV rotor rotation frequency (Hz) from full-window 1-Hz Doppler spectrum
    using a HERM harmonic comb at f_body ± k * (num_blades * f_rot).
    """
    iq_1d = np.asarray(iq_signal, dtype=np.complex128).reshape(-1)
    n = len(iq_1d)
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(iq_1d * win))
    freqs_hr = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    df = float(freqs_hr[1] - freqs_hr[0])
    f_min = float(freqs_hr[0])

    power_db = 10.0 * np.log10((np.abs(spec) ** 2) / (np.sum(win ** 2) + 1e-12) + 1e-18)
    floor_db = float(np.median(power_db))
    excess_db = np.clip(power_db - floor_db, 0.0, None)
    # Zero out body mainlobe so it doesn't bias comb
    excess_db[np.abs(freqs_hr - f_body) < 40.0] = 0.0

    half_win = max(1, int(round(3.5 / df)))
    candidates = np.arange(f_rot_range[0], f_rot_range[1] + 0.25, 0.5)
    harmonics = np.arange(1, 9)

    best_score = -1.0
    best_f_rot = 0.0
    for f_r in candidates:
        spacing = num_blades * f_r
        vals = []
        odd_hits = 0
        for k in harmonics:
            side_vals = []
            for sign in (1.0, -1.0):
                f_t = f_body + sign * k * spacing
                if abs(f_t) > (fs / 2.0 - 40.0):
                    continue
                idx = int(round((f_t - f_min) / df))
                lo = max(0, idx - half_win)
                hi = min(len(freqs_hr), idx + half_win + 1)
                side_vals.append(float(np.max(excess_db[lo:hi])))
            if side_vals:
                vk = float(np.mean(side_vals))
                vals.append(vk)
                if (k % 2 == 1) and vk >= 8.0:
                    odd_hits += 1
        if len(vals) < 3:
            continue
        penalty = 1.0 if odd_hits >= 2 else 0.55
        score = penalty * (0.6 * float(np.mean(vals)) + 0.4 * float(np.median(vals)))
        if score > best_score:
            best_score = score
            best_f_rot = float(f_r)
    return best_f_rot


def detect_uav_or_bird(
    iq_tensor: np.ndarray,
    fs: float,
    config: Dict[str, Any],
    sample_id: str = "UNKNOWN",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Run full pure-DSP detection pipeline per Agreement.xlsx:
      STFT -> Micro-Doppler -> Bandwidth -> Compare against T0.
    """
    t0 = time.perf_counter()

    stft_params = config["stft_params"]
    algo_cfg = config["algorithm"]
    k_sigma = float(algo_cfg.get("noise_sigma_multiplier", 4.0))
    peak_dr_db = float(algo_cfg.get("peak_dynamic_range_db", 25.0))
    t0_hz = algo_cfg.get("bandwidth_threshold_T0_hz")
    if t0_hz is None:
        raise ValueError(
            "bandwidth_threshold_T0_hz is null in config. "
            "Run `python src/algorithm/calibrate_threshold.py` first!"
        )
    t0_hz = float(t0_hz)

    freqs, times, sxx_power = compute_stft_spectrogram(iq_tensor, fs=fs, stft_params=stft_params)
    bw_hz, info = estimate_micro_doppler_bandwidth(
        freqs=freqs,
        sxx_power=sxx_power,
        stft_params=stft_params,
        noise_sigma_multiplier=k_sigma,
        peak_dynamic_range_db=peak_dr_db,
    )

    f_body = info["f_body_est_hz"]

    # Threshold decision per Agreement.xlsx: B_mD < T0 -> bird; B_mD >= T0 -> uav
    if bw_hz >= t0_hz:
        pred_class = "uav"
        num_blades = int(config["target_models"]["uav"].get("n_blades_per_rotor", 2))
        f_rot_lo, f_rot_hi = config["target_models"]["uav"].get("rotor_freq_hz_range", [80.0, 130.0])
        est_rotor_freq = _estimate_uav_rotor_freq(
            iq_signal=iq_tensor,
            fs=fs,
            f_body=f_body,
            num_blades=num_blades,
            f_rot_range=(float(f_rot_lo) - 5.0, float(f_rot_hi) + 5.0),
        )
        margin = (bw_hz - t0_hz) / max(t0_hz * 0.5, 100.0)
    else:
        pred_class = "bird"
        est_rotor_freq = 0.0
        margin = (t0_hz - bw_hz) / max(t0_hz * 0.5, 100.0)

    confidence = float(np.clip(0.55 + 0.44 * np.tanh(margin), 0.50, 0.995))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result = {
        "sample_id": sample_id,
        "predicted_class": pred_class,
        "confidence_score": round(confidence, 4),
        "estimated_doppler_shift_hz": round(f_body, 2),
        "estimated_rotor_freq_hz": round(est_rotor_freq, 2),
        "processing_time_ms": round(elapsed_ms, 3),
    }

    diagnostics = {
        "bandwidth_hz": round(bw_hz, 2),
        "threshold_T0_hz": t0_hz,
        "active_bin_count": info["active_bin_count"],
        "f_min_active_hz": round(info["f_min_active_hz"], 2),
        "f_max_active_hz": round(info["f_max_active_hz"], 2),
        "freqs_stft": freqs,
        "times_stft": times,
        "sxx_db": 10.0 * np.log10(sxx_power + 1e-18),
        "p_avg_db": 10.0 * np.log10(info["p_avg"] + 1e-18),
        "threshold_db": float(10.0 * np.log10(info["threshold_lin"] + 1e-18)),
    }
    return result, diagnostics
