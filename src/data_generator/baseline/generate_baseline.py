"""
generate_baseline.py — Sinh dữ liệu I/Q radar CW cho UAV 4 cánh và chim (Baseline v1.0).

Chạy (từ gốc repo):
    python src/data_generator/baseline/generate_baseline.py --split eval
    python src/data_generator/baseline/generate_baseline.py --split train
    python src/data_generator/baseline/generate_baseline.py --split eval --json   # thêm .json kiểu Baseline

    split=eval  → data/baseline/<sample_id>.csv  +  data/tests/<sample_id>_gt.json
    split=train → data/train/...  (tập riêng chỉ để dò ngưỡng T0, KHÔNG dùng để chấm)

    <sample_id>.csv   : tín hiệu, 3 cột t_s, I, Q (10 000 dòng = 1 s ở fs = 10 kHz) — đầu vào thuật toán
    <sample_id>_gt.json: nhãn thật + thông số kịch bản (SNR, vận tốc, góc, f_rot, ...) — chỉ evaluator đọc
    danh_sach_mau_<split>.csv: bảng tóm tắt mọi mẫu (nhãn, SNR, vận tốc, f_rot, ...)
    --json (tùy chọn) : ghi thêm <sample_id>.json metadata + manifest_<split>.json theo gói dữ liệu Baseline
                        (cho nhóm nào vẫn chạy lệnh --input <json>); thuật toán của nhóm 3C không cần.

Mô hình tín hiệu (radar CW, 1 kênh I/Q phức, băng gốc):

    s(t) = Σ_k a_k · exp(-j 4π R_k(t) / λ)  +  w(t),     w ~ CN(0, σ²)  (Gauss, Baseline)

    R_k(t) = |p_k(t)|  khoảng cách từ radar (gốc tọa độ) đến điểm tán xạ thứ k.
    Doppler tức thời của điểm k:  f_k(t) = -(2/λ) dR_k/dt   (tiến lại gần → f > 0)

  UAV  : 1 điểm thân (a=1) + 4 rotor × N_b lá × M điểm/lá, bay thẳng đều.
         Đang dùng N_b = 2, M = 1 (điểm ở mũi lá) → 9 điểm (Baseline: 5–9 điểm phản xạ).
  Chim : 1 điểm thân (a=1) + 2 cánh × K điểm/cánh, vỗ cánh θ(t)=A·sin(2π f_flap t+φ0),
         tổng số điểm 1+2K ∈ {5, 7, 9}  (Baseline: 5–9 điểm phản xạ).
  Clutter = 0 (Baseline) → không sinh lớp 'clutter'.

Các tham số Baseline.xlsx v1.0 chưa ghi (thời lượng, tốc độ rotor, chiều dài lá, ...) nằm trong khối
'agreed_supplement' của configs/baseline_generator.json: 3 nhóm chốt bổ sung ngày 2026-12-08,
xem docs/data-model.md §2b.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cuas_common import (C0, REPO_ROOT, SCHEMA_VERSION, BASELINE_STFT,  # noqa: E402
                                load_json, save_json, save_tensor_csv)

ID_DATE = "20261208"          # phần YYYYMMDD của sample_id (cố định để tái lập)
TIMESTAMP0 = 1765152000.0     # Unix s, 2026-12-08 00:00 UTC (mốc tái lập)


# ---------------------------------------------------------------------------
# Hình học chung
# ---------------------------------------------------------------------------
def unit(v):
    return v / np.linalg.norm(v)


def draw_geometry(rng, supp):
    """Vị trí ban đầu, hướng bay, vận tốc. Bay thẳng đều: p(t) = p0 + v·h·t."""
    R0 = rng.uniform(*supp["range_m"])
    az = np.deg2rad(rng.uniform(*supp["azimuth_deg"]))
    el = np.deg2rad(rng.uniform(*supp["elevation_deg"]))
    v = rng.uniform(*supp["speed_mps"])
    alpha = np.deg2rad(rng.uniform(*supp["aspect_angle_deg"]))
    approach = rng.random() < 0.5

    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])  # LOS
    p0 = R0 * u
    u_h = unit(np.array([u[0], u[1], 0.0]))           # LOS chiếu lên mặt phẳng ngang
    n_h = np.array([-u_h[1], u_h[0], 0.0])            # vuông góc LOS, nằm ngang
    sgn = -1.0 if approach else 1.0
    h = unit(sgn * np.cos(alpha) * u_h + np.sin(alpha) * n_h)   # hướng bay (ngang)
    vel = v * h
    # radial_velocity: dương = tiến lại gần radar (→ Doppler dương), tại t = 0
    v_rad = -float(np.dot(vel, u))
    return dict(R0=R0, az=az, el=el, v=v, alpha=alpha, p0=p0, h=h, vel=vel, v_rad=v_rad)


def echo_from_points(P, amp, lam):
    """
    P   : [K, 3, N] quỹ đạo các điểm tán xạ
    amp : [K]       biên độ phản xạ (tỉ lệ √RCS, tương đối so với thân)
    trả về s(t) = Σ a_k exp(-j4πR_k/λ)
    """
    R = np.sqrt(np.sum(P ** 2, axis=1))          # [K, N]
    return np.sum(amp[:, None] * np.exp(-1j * 4.0 * np.pi * R / lam), axis=0)


# ---------------------------------------------------------------------------
# UAV 4 cánh quạt
# ---------------------------------------------------------------------------
def simulate_uav(t, geo, cfg_d, rng, lam):
    fr = rng.uniform(*cfg_d["rotor_freq_hz"])             # tần số quay [vòng/s]
    Nb = int(cfg_d["n_blades_per_rotor"])
    L = cfg_d["blade_length_m"]
    arm = cfg_d["arm_length_m"]
    M = int(cfg_d["points_per_blade"])
    a_pt = cfg_d["blade_amp_rel_body"] / M                # mỗi cánh tổng biên độ = blade_amp

    body = geo["p0"][:, None] + geo["vel"][:, None] * t[None, :]   # [3, N]
    h = geo["h"]
    s_ax = np.array([-h[1], h[0], 0.0])                            # trục ngang vuông góc h
    pts, amps = [body[None]], [1.0]
    r = np.linspace(L / M, L, M)                                   # M điểm dọc lá, điểm cuối ở mũi (M=1 → chỉ mũi lá)
    spin = [+1, -1, +1, -1]                                        # rotor chéo quay ngược chiều
    for i in range(4):                                             # cấu hình X
        ang = np.pi / 4 + i * np.pi / 2
        hub = body + (arm * (np.cos(ang) * h + np.sin(ang) * s_ax))[:, None]
        phi0 = rng.uniform(0, 2 * np.pi)
        for b in range(Nb):
            phi = spin[i] * 2 * np.pi * fr * t + phi0 + 2 * np.pi * b / Nb     # [N]
            dirv = (np.cos(phi)[None, :] * h[:, None] + np.sin(phi)[None, :] * s_ax[:, None])  # [3,N]
            for rr in r:
                pts.append((hub + rr * dirv)[None])
                amps.append(a_pt)
    P = np.concatenate(pts, axis=0)
    s = echo_from_points(P, np.asarray(amps), lam)
    truth = dict(num_rotors=4, rotor_freq=float(fr), flapping_freq=None,
                 n_scatter_points=int(P.shape[0]))
    return s, truth


# ---------------------------------------------------------------------------
# Chim
# ---------------------------------------------------------------------------
def simulate_bird(t, geo, base_b, cfg_b, rng, lam):
    f_flap = float(base_b["flapping_freq_hz"])                      # 5 Hz (Baseline)
    A = np.deg2rad(rng.uniform(*base_b["flap_amplitude_deg_range"]))  # 15–45° (Baseline)
    n_lo, n_hi = base_b["num_scatter_points_range"]                 # 5–9 (Baseline)
    n_total = int(rng.choice([n for n in range(n_lo, n_hi + 1) if (n - 1) % 2 == 0]))
    K = (n_total - 1) // 2                                          # điểm / cánh
    Lw = rng.uniform(*cfg_b["wing_length_m"])
    a_w = cfg_b["wing_point_amp_rel_body"]

    body = geo["p0"][:, None] + geo["vel"][:, None] * t[None, :]
    h = geo["h"]
    s_ax = np.array([-h[1], h[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    phi0 = rng.uniform(0, 2 * np.pi)
    theta = A * np.sin(2 * np.pi * f_flap * t + phi0)               # góc vỗ (dihedral)
    pts, amps = [body[None]], [1.0]
    r = np.linspace(Lw / K, Lw, K)
    for side in (+1, -1):                                           # cánh phải / trái
        dirv = side * np.cos(theta)[None, :] * s_ax[:, None] + np.sin(theta)[None, :] * z[:, None]
        for rr in r:
            pts.append((body + rr * dirv)[None])
            amps.append(a_w)
    P = np.concatenate(pts, axis=0)
    s = echo_from_points(P, np.asarray(amps), lam)
    truth = dict(num_rotors=None, rotor_freq=None, flapping_freq=f_flap,
                 n_scatter_points=int(P.shape[0]), flap_amplitude_deg=float(np.rad2deg(A)),
                 wing_length_m=float(Lw))
    return s, truth


# ---------------------------------------------------------------------------
def add_awgn(s, snr_db, rng):
    """Nhiễu Gauss phức: SNR = P_signal / P_noise trên toàn băng fs."""
    Ps = np.mean(np.abs(s) ** 2)
    sigma2 = Ps / 10 ** (snr_db / 10)
    w = np.sqrt(sigma2 / 2) * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
    return s + w


def generate(cfg, split, out_root: Path, start_index: int, write_json: bool = False):
    base, supp = cfg["from_baseline"], cfg["agreed_supplement"]
    fs, fc = float(base["fs_hz"]), float(base["fc_hz"])
    lam = C0 / fc
    N = int(round(supp["duration_s"] * fs))
    t = np.arange(N) / fs

    if split == "eval":
        n_per, seed = supp["n_samples_per_class_eval"], supp["seed_eval"]
        data_dir, gt_dir = out_root / "data" / "baseline", out_root / "data" / "tests"
    else:
        n_per, seed = supp["n_samples_per_class_train"], supp["seed_train"]
        data_dir = gt_dir = out_root / "data" / "train"
    data_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    labels = ["uav"] * n_per + ["bird"] * n_per
    rng.shuffle(labels)
    manifest = []
    for i, cls in enumerate(labels):
        idx = start_index + i
        sid = f"STR_{ID_DATE}_{idx:03d}"
        geo = draw_geometry(rng, supp)
        if cls == "uav":
            s, tr = simulate_uav(t, geo, supp["drone"], rng, lam)
            motion = base["drone"]["motion_state"]
        else:
            s, tr = simulate_bird(t, geo, base["bird"], supp["bird"], rng, lam)
            motion = base["bird"]["motion_state"]
        if cls == "uav":                                    # kiểm tra số điểm phản xạ theo Baseline (dòng 32)
            lo, hi = base["drone"]["num_scatter_points_range"]
            if not lo <= tr["n_scatter_points"] <= hi:
                raise ValueError(f"drone có {tr['n_scatter_points']} điểm, ngoài [{lo}, {hi}] của Baseline")
        snr_db = float(rng.uniform(*base["snr_db_range"]))
        x = add_awgn(s, snr_db, rng).astype(np.complex64)[None, :]     # [channels=1, time]

        rel = (data_dir / f"{sid}.csv").relative_to(out_root).as_posix()
        save_tensor_csv(data_dir / f"{sid}.csv", x, fs)               # 3 cột t_s, I, Q
        meta = {
            "sample_id": sid,
            "version": SCHEMA_VERSION,
            "timestamp": TIMESTAMP0 + idx,
            "fs": fs,
            "stft_params": dict(BASELINE_STFT),
            "tensor_file": rel,
            "tensor_shape": list(x.shape),
            "dtype": str(x.dtype),
            "tensor_format": "csv: 3 cột t_s, I, Q → đọc thành complex64 [1, N] = I + jQ",
            "scale": "linear",
            "radar_type": base["radar_type"],
            "range": round(geo["R0"], 2),
            "azimuth": round(float(np.rad2deg(geo["az"])), 2),
            "elevation": round(float(np.rad2deg(geo["el"])), 2),
            "radial_velocity": round(geo["v_rad"], 3),
            "snr_db": round(snr_db, 2),
            "clutter_level": "none",
            "fc": fc / 1e9,                       # GHz (đơn vị theo Baseline)
        }
        gt = {
            "sample_id": sid,
            "class": cls,
            "num_rotors": tr["num_rotors"],
            "rotor_freq": tr["rotor_freq"],
            "flapping_freq": tr["flapping_freq"],
            "motion_state": motion,
            "radial_velocity": round(geo["v_rad"], 3),
            "true_body_doppler_hz": round(2 * geo["v_rad"] / lam, 2),
            "n_scatter_points": tr["n_scatter_points"],
            # thông số kịch bản (trước nằm trong .json metadata) — evaluator dùng snr_db để vẽ Acc theo SNR
            "snr_db": meta["snr_db"],
            "range": meta["range"],
            "azimuth": meta["azimuth"],
            "elevation": meta["elevation"],
        }
        for k in ("flap_amplitude_deg", "wing_length_m"):
            if k in tr:
                gt[k] = round(tr[k], 3)
        if write_json:
            save_json(meta, data_dir / f"{sid}.json")
        save_json(gt, gt_dir / f"{sid}_gt.json")
        manifest.append({"sample_id": sid, "file": f"{sid}.csv", "class": cls, "snr_db": meta["snr_db"],
                         "radial_velocity": gt["radial_velocity"],
                         "body_doppler_hz": gt["true_body_doppler_hz"],
                         "rotor_freq": gt["rotor_freq"],
                         "flap_amplitude_deg": gt.get("flap_amplitude_deg"),
                         "n_scatter_points": gt["n_scatter_points"],
                         "range_m": meta["range"], "elevation_deg": meta["elevation"]})
        print(f"{sid}  {cls:4s}  SNR={snr_db:6.2f} dB  v_r={geo['v_rad']:6.2f} m/s  "
              f"f_D,body={gt['true_body_doppler_hz']:8.1f} Hz")
    if write_json:
        save_json({"split": split, "seed": seed, "fc_GHz": fc / 1e9, "fs_Hz": fs,
                   "duration_s": supp["duration_s"], "samples": manifest},
                  data_dir / f"manifest_{split}.json")
    # Bảng tóm tắt dạng CSV (mở bằng Excel) — 1 dòng / mẫu
    cols = list(manifest[0].keys())
    with open(data_dir / f"danh_sach_mau_{split}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in manifest:
            f.write(",".join("" if row[c] is None else str(round(row[c], 3) if isinstance(row[c], float) else row[c])
                             for c in cols) + "\n")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline_generator.json"))
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--start-index", type=int, default=None,
                    help="chỉ số XXX đầu tiên (mặc định eval=1, train=501)")
    ap.add_argument("--out-root", default=str(REPO_ROOT))
    ap.add_argument("--json", action="store_true",
                    help="ghi thêm <sample_id>.json metadata kiểu Baseline (mặc định chỉ ghi .csv)")
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    start = a.start_index if a.start_index is not None else (1 if a.split == "eval" else 501)
    generate(cfg, a.split, Path(a.out_root), start, write_json=a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
