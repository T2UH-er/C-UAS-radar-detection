"""
generate_advanced.py
====================
Generate the Advanced CW Doppler dataset: 10 UAV + 10 Bird = 20 samples
with randomized kinematics (speed U[5,15], aspect U[0,60], rotor_freq U[80,130])
and SNR sweep across [-5, 20] dB, keeping wing_length_m = 0.3 m.

Run from repo root:
  python src/data_generator/generate_advanced.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_generator.cw_simulator import (
    load_config,
    save_sample_package,
    simulate_bird_iq,
    simulate_uav_iq,
)

DATE_TAG = "20261208"


def main() -> None:
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "stft_hanning_128.json"))
    rng = np.random.default_rng()  # No fixed seed per user preference

    n_per_class = int(cfg["dataset_sizes"]["advanced_per_class"])
    snr_lo, snr_hi = cfg["environment"]["advanced_snr_range_db"]
    snr_grid = np.linspace(float(snr_lo), float(snr_hi), n_per_class)
    geom_cfg = cfg["geometry"]
    uav_cfg = cfg["target_models"]["uav"]
    bird_cfg = cfg["target_models"]["bird"]

    rows = []
    idx = 101

    print("=" * 64)
    print(f"  Generating ADVANCED CW Dataset ({n_per_class} uav + {n_per_class} bird)")
    print(f"  SNR sweep: {snr_lo:.0f} dB .. {snr_hi:.0f} dB | Randomized kinematics")
    print("=" * 64)

    # 1. UAV (10 samples)
    for k in range(n_per_class):
        sample_id = f"STR_{DATE_TAG}_{idx:03d}"
        snr_db = float(snr_grid[k])
        speed = float(rng.uniform(*uav_cfg["speed_mps_range"]))
        aspect = float(rng.uniform(*uav_cfg["aspect_angle_deg_range"]))
        f_rot = float(rng.uniform(*uav_cfg["rotor_freq_hz_range"]))
        rng_m = float(rng.uniform(*geom_cfg["range_m_range"]))
        az = float(rng.uniform(*geom_cfg["azimuth_deg_range"]))
        el = float(rng.uniform(*geom_cfg["elevation_deg_range"]))

        iq, v_rad = simulate_uav_iq(
            config=cfg,
            speed_mps=speed,
            aspect_angle_deg=aspect,
            rotor_freq_hz=f_rot,
            snr_db=snr_db,
            rng=rng,
        )
        rows.append(
            save_sample_package(
                repo_root=REPO_ROOT,
                split_rel_dir="data/advanced",
                sample_id=sample_id,
                iq_tensor=iq,
                config=cfg,
                geometry={"range": rng_m, "azimuth": az, "elevation": el},
                snr_db=snr_db,
                ground_truth={
                    "class": "uav",
                    "num_rotors": int(uav_cfg["num_rotors"]),
                    "rotor_freq": f_rot,
                    "flapping_freq": None,
                    "motion_state": "forward_flight",
                    "radial_velocity": v_rad,
                    "aspect_angle_deg": aspect,
                },
            )
        )
        idx += 1
    print(f"  [uav]  ✓ {n_per_class} samples")

    # 2. Bird (10 samples)
    for k in range(n_per_class):
        sample_id = f"STR_{DATE_TAG}_{idx:03d}"
        snr_db = float(snr_grid[k])
        speed = float(rng.uniform(*bird_cfg["speed_mps_range"]))
        aspect = float(rng.uniform(*bird_cfg["aspect_angle_deg_range"]))
        f_flap = float(bird_cfg["flapping_freq_hz"])
        flap_ang = float(rng.uniform(*bird_cfg["flap_angle_deg_range"]))
        pts_lo, pts_hi = bird_cfg["points_per_wing_range"]
        n_pts = int(rng.integers(int(pts_lo), int(pts_hi) + 1))
        rng_m = float(rng.uniform(*geom_cfg["range_m_range"]))
        az = float(rng.uniform(*geom_cfg["azimuth_deg_range"]))
        el = float(rng.uniform(*geom_cfg["elevation_deg_range"]))

        iq, v_rad = simulate_bird_iq(
            config=cfg,
            speed_mps=speed,
            aspect_angle_deg=aspect,
            flapping_freq_hz=f_flap,
            flap_angle_deg=flap_ang,
            points_per_wing=n_pts,
            snr_db=snr_db,
            rng=rng,
        )
        rows.append(
            save_sample_package(
                repo_root=REPO_ROOT,
                split_rel_dir="data/advanced",
                sample_id=sample_id,
                iq_tensor=iq,
                config=cfg,
                geometry={"range": rng_m, "azimuth": az, "elevation": el},
                snr_db=snr_db,
                ground_truth={
                    "class": "bird",
                    "num_rotors": None,
                    "rotor_freq": None,
                    "flapping_freq": f_flap,
                    "motion_state": "forward_flight",
                    "radial_velocity": v_rad,
                    "aspect_angle_deg": aspect,
                },
            )
        )
        idx += 1
    print(f"  [bird] ✓ {n_per_class} samples")

    csv_path = os.path.join(REPO_ROOT, "data", "advanced", "advanced_summary.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"  Saved {len(rows)} advanced samples → data/advanced/ & data/tests/")
    print(f"  Summary CSV → {csv_path}")


if __name__ == "__main__":
    main()

