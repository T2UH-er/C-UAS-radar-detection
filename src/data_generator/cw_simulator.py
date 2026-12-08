"""
cw_simulator.py
===============
Physical baseband I/Q signal simulator for Continuous Wave (CW) Doppler Radar.

Implements the exact parameters from Agreement.xlsx & configs/stft_hanning_128.json:
  - Radar: CW, fc = 5.8 GHz, fs = 10 kHz, duration = 1.0 s (10,000 samples, complex64)
  - Noise: Complex Gaussian AWGN (no clutter added: Cluster = 0)
  - 2 Target Classes:
      * "uav"  : 4 rotors (arm_length=0.16 m), 2 blades/rotor (blade_length=0.12 m),
                 12 scatter points per blade rod, blade_amp_rel_body=0.25, straight flight
      * "bird" : 2 flapping wings (wing_length=0.3 m), f_flap=5.0 Hz,
                 flap angle in [15, 45] deg, 5-9 scatter points per wing,
                 wing_point_amp_rel_body=0.3, straight flight
  - No fixed random seed (uses system entropy via np.random.default_rng()).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Tuple

import numpy as np

C_LIGHT = 3.0e8  # m/s


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _add_complex_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add circularly symmetric complex Gaussian AWGN at the requested SNR (dB)."""
    sig_power = float(np.mean(np.abs(signal) ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    sigma = np.sqrt(noise_power / 2.0)
    noise = sigma * (
        rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)
    )
    return signal + noise


def simulate_uav_iq(
    config: Dict[str, Any],
    speed_mps: float,
    aspect_angle_deg: float,
    rotor_freq_hz: float,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Simulate CW Doppler complex I/Q signal for a 4-rotor UAV in straight flight.
    Each blade is discretized into `points_per_blade` (12) point scatterers.
    """
    if rng is None:
        rng = np.random.default_rng()

    radar = config["radar"]
    uav_cfg = config["target_models"]["uav"]

    fc = float(radar["fc_hz"])
    fs = float(radar["fs_hz"])
    dur = float(radar["duration_s"])
    lam = C_LIGHT / fc
    n_samples = int(round(fs * dur))
    t = np.arange(n_samples, dtype=np.float64) / fs

    num_rotors = int(uav_cfg["num_rotors"])
    arm_length_m = float(uav_cfg["arm_length_m"])
    n_blades = int(uav_cfg["n_blades_per_rotor"])
    blade_length_m = float(uav_cfg["blade_length_m"])
    points_per_blade = int(uav_cfg["points_per_blade"])
    blade_amp_rel_body = float(uav_cfg["blade_amp_rel_body"])

    theta = np.deg2rad(aspect_angle_deg)
    cos_theta = np.cos(theta)
    v_radial = speed_mps * cos_theta
    fd_body = 2.0 * v_radial / lam

    # 1. Body echo (amplitude = 1.0)
    phi_body = 2.0 * np.pi * fd_body * t + rng.uniform(0.0, 2.0 * np.pi)
    s_body = 1.0 * np.exp(1j * phi_body)

    # 2. 4 rotors placed at X-config arms (length = arm_length_m), each with 2 blades x 12 points
    hub_angles = np.deg2rad([45.0, 135.0, 225.0, 315.0])[:num_rotors]
    r_points = np.linspace(blade_length_m / points_per_blade, blade_length_m, points_per_blade)
    a_point = blade_amp_rel_body / np.sqrt(points_per_blade)

    s_rotors = np.zeros(n_samples, dtype=np.complex128)
    for m_idx, alpha_m in enumerate(hub_angles):
        f_r = rotor_freq_hz * rng.uniform(0.995, 1.005)
        rot_dir = 1.0 if (m_idx % 2 == 0) else -1.0
        omega_r = rot_dir * 2.0 * np.pi * f_r
        phi_r0 = rng.uniform(0.0, 2.0 * np.pi)
        hub_offset = arm_length_m * np.cos(alpha_m - theta)

        for b in range(n_blades):
            phi_rb = phi_r0 + b * (2.0 * np.pi / n_blades)
            angle_t = omega_r * t + phi_rb
            radial_disp = hub_offset + np.outer(r_points, cos_theta * np.sin(angle_t))
            phi_blade = (4.0 * np.pi / lam) * radial_disp
            s_rotors += a_point * np.sum(np.exp(1j * phi_blade), axis=0)

    s_rotors *= np.exp(1j * phi_body)
    s_target = s_body + s_rotors

    # 3. Pure complex Gaussian AWGN (no clutter added)
    s_noisy = _add_complex_awgn(s_target, snr_db=snr_db, rng=rng)
    return s_noisy.reshape(1, n_samples).astype(np.complex64), float(v_radial)


def simulate_bird_iq(
    config: Dict[str, Any],
    speed_mps: float,
    aspect_angle_deg: float,
    flapping_freq_hz: float,
    flap_angle_deg: float,
    points_per_wing: int,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Simulate CW Doppler complex I/Q signal for a 2-wing flapping bird.
    Each wing (length=0.3 m) is discretized into `points_per_wing` (5..9) scatterers.
    """
    if rng is None:
        rng = np.random.default_rng()

    radar = config["radar"]
    bird_cfg = config["target_models"]["bird"]

    fc = float(radar["fc_hz"])
    fs = float(radar["fs_hz"])
    dur = float(radar["duration_s"])
    lam = C_LIGHT / fc
    n_samples = int(round(fs * dur))
    t = np.arange(n_samples, dtype=np.float64) / fs

    n_wings = int(bird_cfg["n_wings"])
    wing_length_m = float(bird_cfg["wing_length_m"])
    wing_amp_rel = float(bird_cfg["wing_point_amp_rel_body"])

    theta = np.deg2rad(aspect_angle_deg)
    cos_theta = np.cos(theta)
    psi_max = np.deg2rad(flap_angle_deg)
    v_radial = speed_mps * cos_theta
    fd_body = 2.0 * v_radial / lam

    omega_f = 2.0 * np.pi * flapping_freq_hz
    phi_flap0 = rng.uniform(0.0, 2.0 * np.pi)

    # 1. Body echo with gentle wingbeat bobbing
    phi_bob = (4.0 * np.pi / lam) * 0.004 * np.sin(omega_f * t + phi_flap0)
    phi_body = 2.0 * np.pi * fd_body * t + rng.uniform(0.0, 2.0 * np.pi)
    s_body = 1.0 * np.exp(1j * (phi_body + phi_bob))

    # 2. Two wings discretized into 5-9 scatterer points per wing
    r_points = np.linspace(wing_length_m / points_per_wing, wing_length_m, points_per_wing)
    a_point = wing_amp_rel / np.sqrt(points_per_wing)

    s_wings = np.zeros(n_samples, dtype=np.complex128)
    wing_sides = [1.0, -1.0][:n_wings]
    rcs_mod = 1.0 + 0.35 * np.cos(omega_f * t + phi_flap0)

    for side in wing_sides:
        for p_idx, r_p in enumerate(r_points):
            lag = 0.08 * p_idx
            disp_p = (
                r_p
                * psi_max
                * (
                    np.sin(omega_f * t + phi_flap0 - lag)
                    + 0.12 * np.sin(2.0 * (omega_f * t + phi_flap0 - lag))
                )
            )
            phi_p = side * (4.0 * np.pi / lam) * disp_p * cos_theta
            weight = 1.0 - 0.08 * (p_idx / max(1, points_per_wing - 1))
            s_wings += (a_point * weight) * rcs_mod * np.exp(1j * phi_p)

    s_wings *= np.exp(1j * phi_body)
    s_target = s_body + s_wings

    # 3. Pure complex Gaussian AWGN (no clutter added)
    s_noisy = _add_complex_awgn(s_target, snr_db=snr_db, rng=rng)
    return s_noisy.reshape(1, n_samples).astype(np.complex64), float(v_radial)


def save_sample_package(
    repo_root: str,
    split_rel_dir: str,
    sample_id: str,
    iq_tensor: np.ndarray,
    config: Dict[str, Any],
    geometry: Dict[str, float],
    snr_db: float,
    ground_truth: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Save hybrid tensor + JSON package per Agreement.xlsx v1.0:
      - <split_rel_dir>/<sample_id>.npy
      - <split_rel_dir>/<sample_id>.json
      - data/tests/<sample_id>_gt.json
    """
    split_abs_dir = os.path.join(repo_root, split_rel_dir)
    tests_abs_dir = os.path.join(repo_root, "data", "tests")
    os.makedirs(split_abs_dir, exist_ok=True)
    os.makedirs(tests_abs_dir, exist_ok=True)

    tensor_rel_path = f"{split_rel_dir}/{sample_id}.npy".replace("\\", "/")
    tensor_abs_path = os.path.join(split_abs_dir, f"{sample_id}.npy")
    meta_abs_path = os.path.join(split_abs_dir, f"{sample_id}.json")
    gt_abs_path = os.path.join(tests_abs_dir, f"{sample_id}_gt.json")

    np.save(tensor_abs_path, iq_tensor)

    meta_record = {
        "sample_id": sample_id,
        "version": config.get("version", "v1.0"),
        "timestamp": round(time.time(), 3),
        "fs": float(config["radar"]["fs_hz"]),
        "fc": float(config["radar"]["fc_hz"]),
        "stft_params": config["stft_params"],
        "tensor_file": tensor_rel_path,
        "tensor_shape": list(iq_tensor.shape),
        "dtype": str(iq_tensor.dtype),
        "scale": "linear",
        "range": round(float(geometry["range"]), 2),
        "azimuth": round(float(geometry["azimuth"]), 2),
        "elevation": round(float(geometry["elevation"]), 2),
        "snr_db": round(float(snr_db), 2),
        "clutter_level": "none",
    }
    with open(meta_abs_path, "w", encoding="utf-8") as f:
        json.dump(meta_record, f, indent=2)

    gt_record = {
        "sample_id": sample_id,
        "version": config.get("version", "v1.0"),
        "class": ground_truth["class"],
        "num_rotors": ground_truth.get("num_rotors"),
        "rotor_freq": (
            round(float(ground_truth["rotor_freq"]), 3)
            if ground_truth.get("rotor_freq") is not None
            else None
        ),
        "flapping_freq": (
            round(float(ground_truth["flapping_freq"]), 3)
            if ground_truth.get("flapping_freq") is not None
            else None
        ),
        "motion_state": ground_truth.get("motion_state", "forward_flight"),
        "radial_velocity": round(float(ground_truth["radial_velocity"]), 3),
        "aspect_angle_deg": round(float(ground_truth["aspect_angle_deg"]), 2),
        "snr_db": meta_record["snr_db"],
    }
    with open(gt_abs_path, "w", encoding="utf-8") as f:
        json.dump(gt_record, f, indent=2)

    return {
        "sample_id": sample_id,
        "split": os.path.basename(split_rel_dir),
        "class": gt_record["class"],
        "snr_db": meta_record["snr_db"],
        "radial_velocity_mps": gt_record["radial_velocity"],
        "aspect_angle_deg": gt_record["aspect_angle_deg"],
        "rotor_freq_hz": gt_record["rotor_freq"],
        "flapping_freq_hz": gt_record["flapping_freq"],
        "range_m": meta_record["range"],
        "azimuth_deg": meta_record["azimuth"],
        "elevation_deg": meta_record["elevation"],
        "tensor_file": tensor_rel_path,
    }

