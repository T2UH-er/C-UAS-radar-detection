"""
calibrate_threshold.py
======================
Calibrate the optimal Micro-Doppler Bandwidth threshold T0 (Hz) for separating
Bird (B_mD < T0) vs UAV (B_mD >= T0) without any AI/ML training.

Per the parameter table:
  - Simulates an independent calibration batch (default 50 uav + 50 bird)
    across the full SNR range [-5, 20] dB and kinematic distributions.
  - Sweeps candidate thresholds T across the empirical bandwidth range to find
    the threshold T0 that maximizes classification accuracy and margin between
    max(Bird) / min(UAV) distributions.
  - Updates `algorithm.bandwidth_threshold_T0_hz` in `configs/stft_hanning_128.json`.
  - Saves calibration distribution plot to `artifacts/calibration_T0_distribution.png`.

Run from repo root:
  python src/algorithm/calibrate_threshold.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.algorithm.micro_doppler_bw import (
    compute_stft_spectrogram,
    estimate_micro_doppler_bandwidth,
)
from src.data_generator.cw_simulator import (
    load_config,
    simulate_bird_iq,
    simulate_uav_iq,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Micro-Doppler Bandwidth threshold T0")
    parser.add_argument(
        "--config",
        default=os.path.join(REPO_ROOT, "configs", "stft_hanning_128.json"),
        help="Path to configuration JSON",
    )
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=None,
        help="Calibration samples per class (defaults to config dataset_sizes.calibration_per_class)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng()  # No fixed seed per user preference

    n_per_class = (
        args.n_per_class
        if args.n_per_class is not None
        else int(cfg["dataset_sizes"].get("calibration_per_class", 50))
    )

    fs = float(cfg["radar"]["fs_hz"])
    stft_params = cfg["stft_params"]
    k_sigma = float(cfg["algorithm"].get("noise_sigma_multiplier", 4.0))
    peak_dr_db = float(cfg["algorithm"].get("peak_dynamic_range_db", 25.0))
    snr_lo, snr_hi = cfg["environment"]["advanced_snr_range_db"]
    uav_cfg = cfg["target_models"]["uav"]
    bird_cfg = cfg["target_models"]["bird"]

    print("=" * 64)
    print(f"  Calibrating Micro-Doppler Bandwidth Threshold T0 ({n_per_class}/class)")
    print("=" * 64)

    uav_bws = []
    bird_bws = []
    snr_grid = np.linspace(float(snr_lo), float(snr_hi), n_per_class)

    for k in range(n_per_class):
        snr_db = float(snr_grid[k])

        # --- Simulate calibration UAV ---
        iq_uav, _ = simulate_uav_iq(
            config=cfg,
            speed_mps=float(rng.uniform(*uav_cfg["speed_mps_range"])),
            aspect_angle_deg=float(rng.uniform(*uav_cfg["aspect_angle_deg_range"])),
            rotor_freq_hz=float(rng.uniform(*uav_cfg["rotor_freq_hz_range"])),
            snr_db=snr_db,
            rng=rng,
        )
        freqs, _, sxx_uav = compute_stft_spectrogram(iq_uav, fs=fs, stft_params=stft_params)
        bw_uav, _ = estimate_micro_doppler_bandwidth(freqs, sxx_uav, stft_params, k_sigma, peak_dr_db)
        uav_bws.append(bw_uav)

        # --- Simulate calibration Bird ---
        pts_lo, pts_hi = bird_cfg["points_per_wing_range"]
        iq_bird, _ = simulate_bird_iq(
            config=cfg,
            speed_mps=float(rng.uniform(*bird_cfg["speed_mps_range"])),
            aspect_angle_deg=float(rng.uniform(*bird_cfg["aspect_angle_deg_range"])),
            flapping_freq_hz=float(bird_cfg["flapping_freq_hz"]),
            flap_angle_deg=float(rng.uniform(*bird_cfg["flap_angle_deg_range"])),
            points_per_wing=int(rng.integers(int(pts_lo), int(pts_hi) + 1)),
            snr_db=snr_db,
            rng=rng,
        )
        freqs, _, sxx_bird = compute_stft_spectrogram(iq_bird, fs=fs, stft_params=stft_params)
        bw_bird, _ = estimate_micro_doppler_bandwidth(freqs, sxx_bird, stft_params, k_sigma, peak_dr_db)
        bird_bws.append(bw_bird)

    uav_arr = np.array(uav_bws, dtype=np.float64)
    bird_arr = np.array(bird_bws, dtype=np.float64)

    print(f"  Bird BW (Hz): min={bird_arr.min():.1f}, median={np.median(bird_arr):.1f}, max={bird_arr.max():.1f}")
    print(f"  UAV  BW (Hz): min={uav_arr.min():.1f}, median={np.median(uav_arr):.1f}, max={uav_arr.max():.1f}")

    # Sweep 1D thresholds to maximize accuracy (and pick midpoint of optimal plateau for best margin)
    all_vals = np.concatenate([bird_arr, uav_arr])
    t_candidates = np.linspace(float(all_vals.min()), float(all_vals.max()), 500)
    accs = []
    for t_val in t_candidates:
        correct_bird = np.sum(bird_arr < t_val)
        correct_uav = np.sum(uav_arr >= t_val)
        accs.append(100.0 * (correct_bird + correct_uav) / (2.0 * n_per_class))
    accs_arr = np.array(accs)
    best_acc = float(np.max(accs_arr))
    best_t_candidates = t_candidates[accs_arr == best_acc]
    # Midpoint of optimal plateau maximizes separation margin
    t0_opt = float(0.5 * (best_t_candidates.min() + best_t_candidates.max()))
    t0_opt = round(t0_opt, 2)

    print(f"\n  Optimal Threshold T0 = {t0_opt:.2f} Hz  (Calibration Acc = {best_acc:.2f}%)")
    if bird_arr.max() < uav_arr.min():
        print(f"  Clean separation gap: [{bird_arr.max():.1f} Hz .. {uav_arr.min():.1f} Hz]")

    # Update config JSON
    cfg["algorithm"]["bandwidth_threshold_T0_hz"] = t0_opt
    cfg["algorithm"]["calibration_accuracy_pct"] = round(best_acc, 2)
    with open(args.config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"  Updated config → {args.config}")

    # Plot calibration bandwidth distributions + T0 line
    art_dir = os.path.join(REPO_ROOT, "artifacts")
    os.makedirs(art_dir, exist_ok=True)
    plot_path = os.path.join(art_dir, "calibration_T0_distribution.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.linspace(0.0, max(float(uav_arr.max()) * 1.05, 5000.0), 30)
    ax1.hist(bird_arr, bins=bins, alpha=0.7, color="#2ca02c", label=f"Bird (n={n_per_class})")
    ax1.hist(uav_arr, bins=bins, alpha=0.7, color="#1f77b4", label=f"UAV (n={n_per_class})")
    ax1.axvline(t0_opt, color="#d62728", linestyle="--", linewidth=2.2, label=f"T0 = {t0_opt:.1f} Hz")
    ax1.set_xlabel("Micro-Doppler Bandwidth (Hz)")
    ax1.set_ylabel("Sample Count")
    ax1.set_title("Bandwidth Distribution & Threshold T0", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_candidates, accs_arr, color="#9467bd", linewidth=2.0)
    ax2.axvline(t0_opt, color="#d62728", linestyle="--", linewidth=2.0, label=f"Optimal T0 = {t0_opt:.1f} Hz ({best_acc:.1f}%)")
    ax2.set_xlabel("Candidate Threshold T (Hz)")
    ax2.set_ylabel("Calibration Accuracy (%)")
    ax2.set_title("Threshold Sweep Curve", fontweight="bold")
    ax2.set_ylim(40, 105)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Pure-DSP Threshold Calibration (SNR -5 to +20 dB, fc=5.8 GHz, fs=10 kHz)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot → {plot_path}")


if __name__ == "__main__":
    main()
