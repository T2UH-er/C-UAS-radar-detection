"""
generate_advanced.py — Sinh dữ liệu I/Q radar CW mức Advanced (nhóm 3C):
  • 3 mức độ khó : low / medium / high  (và chế độ gộp all = 45 mẫu)
  • 3 lớp mục tiêu: uav / bird / clutter (clutter-only không có mục tiêu)
  • Mở rộng vật lý: Clutter tĩnh + động băng hẹp quanh 0 Hz (SCR, σ_c) & tăng số điểm phản xạ thân/cánh.
  • Định dạng đầu ra y hệt Baseline v1.0:
      data/advanced/<level>/<sample_id>.csv        (3 cột t_s, I, Q, 10 000 dòng, fs = 10 kHz)
      data/tests/advanced/<level>/<sample_id>_gt.json  (nhãn thật + thông số kịch bản)
      data/advanced/<level>/danh_sach_mau_<level>.csv  (bảng tóm tắt Excel)

Ví dụ chạy (từ gốc repo):
  python src/data_generator/advanced/generate_advanced.py --level low
  python src/data_generator/advanced/generate_advanced.py --level medium
  python src/data_generator/advanced/generate_advanced.py --level high
  python src/data_generator/advanced/generate_advanced.py --level all --export-challenge artifacts/challenge_Team-3C

Quét cô lập ảnh hưởng số điểm phản xạ (dành cho Người 1):
  python src/data_generator/advanced/generate_advanced.py --level low --no-clutter \
         --drone-body-points 9 --points-per-blade 12 --bird-body-points 7 --points-per-wing 15 \
         --out-tag scatter_high
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cuas_common import (BASELINE_STFT, C0, REPO_ROOT, SCHEMA_VERSION,  # noqa: E402
                                load_json, save_json, save_tensor_csv)
from data_generator.baseline.generate_baseline import (draw_geometry,  # noqa: E402
                                                     echo_from_points)

LEVEL_ORDER = ("low", "medium", "high")


# ---------------------------------------------------------------------------
# Tạo điểm phản xạ thân cho UAV & Chim (mở rộng từ 1 điểm của Baseline)
# ---------------------------------------------------------------------------
def _uav_body_offsets(n_body: int, arm: float, rng: np.random.Generator) -> np.ndarray:
    """Trả về mảng [n_body, 3] tọa độ cục bộ (theo trục h, s_ax, z) của các điểm thân UAV."""
    base_pts = [[0.0, 0.0, 0.0]]  # tâm thân (pin / bộ điều khiển)
    # 4 hub động cơ trên cấu hình X ở khoảng cách arm
    for i in range(4):
        ang = np.pi / 4 + i * np.pi / 2
        base_pts.append([arm * np.cos(ang), arm * np.sin(ang), 0.0])
    # 4 điểm khung / càng đáp lệch dưới thân 5 cm
    for i in range(4):
        ang = i * np.pi / 2
        base_pts.append([0.10 * np.cos(ang), 0.10 * np.sin(ang), -0.05])
    if n_body <= len(base_pts):
        return np.asarray(base_pts[:n_body], dtype=float)
    extra = rng.uniform(low=[-0.12, -0.12, -0.06], high=[0.12, 0.12, 0.04],
                        size=(n_body - len(base_pts), 3))
    return np.vstack([np.asarray(base_pts, dtype=float), extra])


def simulate_uav_advanced(t, geo, base_drone_cfg, level_drone_cfg, rng, lam):
    """UAV 4 rotor mở rộng: n_body điểm thân + 4 rotor × N_b lá × M điểm/lá.

    Chuẩn hóa biên độ theo căn bậc hai số điểm (1/√N_body, blade_amp/√M) để:
      - Bảo toàn công suất trung bình thân (~1.0) và lá quạt tương đương Baseline.
      - Tái hiện thăng giáng RCS thân (speckle) và hiện tượng chớp lá đồng pha (blade flash) khi M lớn.
    """
    fr = float(rng.uniform(*base_drone_cfg["rotor_freq_hz"]))
    Nb = int(base_drone_cfg["n_blades_per_rotor"])
    L = float(base_drone_cfg["blade_length_m"])
    arm = float(base_drone_cfg["arm_length_m"])
    n_body = max(1, int(level_drone_cfg["body_scatter_points"]))
    M = max(1, int(level_drone_cfg["points_per_blade"]))

    a_body = 1.0 / np.sqrt(n_body)
    a_blade_pt = float(base_drone_cfg["blade_amp_rel_body"]) / np.sqrt(M)

    body = geo["p0"][:, None] + geo["vel"][:, None] * t[None, :]  # [3, N]
    h = geo["h"]
    s_ax = np.array([-h[1], h[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])

    pts, amps = [], []
    offsets = _uav_body_offsets(n_body, arm, rng)
    for ox, oy, oz in offsets:
        shift = (ox * h + oy * s_ax + oz * z)[:, None]
        pts.append((body + shift)[None])
        amps.append(a_body)

    r = np.linspace(L / M, L, M)
    spin = (+1, -1, +1, -1)
    for i in range(4):
        ang = np.pi / 4 + i * np.pi / 2
        hub = body + (arm * (np.cos(ang) * h + np.sin(ang) * s_ax))[:, None]
        phi0 = rng.uniform(0, 2 * np.pi)
        for b in range(Nb):
            phi = spin[i] * 2 * np.pi * fr * t + phi0 + 2 * np.pi * b / Nb
            dirv = np.cos(phi)[None, :] * h[:, None] + np.sin(phi)[None, :] * s_ax[:, None]
            for rr in r:
                pts.append((hub + rr * dirv)[None])
                amps.append(a_blade_pt)

    P = np.concatenate(pts, axis=0)
    s = echo_from_points(P, np.asarray(amps), lam)
    truth = dict(
        num_rotors=4,
        rotor_freq=fr,
        flapping_freq=None,
        n_body_points=n_body,
        points_per_blade=M,
        n_scatter_points=int(P.shape[0]),
    )
    return s, truth


def simulate_bird_advanced(t, geo, base_bird_cfg, supp_bird_cfg, level_bird_cfg, bob_amp_m, rng, lam):
    """Chim mở rộng: n_body điểm dọc thân (có nhún nhẹ ngược pha vỗ cánh) + 2 cánh × K điểm/cánh."""
    f_flap = float(base_bird_cfg["flapping_freq_hz"])
    A = float(np.deg2rad(rng.uniform(*base_bird_cfg["flap_amplitude_deg_range"])))
    Lw = float(rng.uniform(*supp_bird_cfg["wing_length_m"]))
    n_body = max(1, int(level_bird_cfg["body_scatter_points"]))
    K = max(1, int(level_bird_cfg["points_per_wing"]))

    a_body = 1.0 / np.sqrt(n_body)
    # Baseline có trung vị K = 3 điểm/cánh (tổng 5/7/9 điểm) → chuẩn hóa theo √(3/K) giữ tỷ số công suất cánh/thân
    a_wing_pt = float(supp_bird_cfg["wing_point_amp_rel_body"]) * np.sqrt(3.0 / K)

    body = geo["p0"][:, None] + geo["vel"][:, None] * t[None, :]
    h = geo["h"]
    s_ax = np.array([-h[1], h[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    phi0 = float(rng.uniform(0, 2 * np.pi))
    theta = A * np.sin(2 * np.pi * f_flap * t + phi0)
    bob = -float(bob_amp_m) * np.sin(2 * np.pi * f_flap * t + phi0)  # nhún thân nhẹ ngược pha cánh

    pts, amps = [], []
    body_axis = np.linspace(-0.15, 0.15, n_body) if n_body > 1 else np.array([0.0])
    for dx in body_axis:
        p_b = body + (dx * h)[:, None] + bob[None, :] * z[:, None]
        pts.append(p_b[None])
        amps.append(a_body)

    r = np.linspace(Lw / K, Lw, K)
    for side in (+1, -1):
        dirv = side * np.cos(theta)[None, :] * s_ax[:, None] + np.sin(theta)[None, :] * z[:, None]
        for rr in r:
            pts.append((body + bob[None, :] * z[:, None] + rr * dirv)[None])
            amps.append(a_wing_pt)

    P = np.concatenate(pts, axis=0)
    s = echo_from_points(P, np.asarray(amps), lam)
    truth = dict(
        num_rotors=None,
        rotor_freq=None,
        flapping_freq=f_flap,
        n_body_points=n_body,
        points_per_wing=K,
        n_scatter_points=int(P.shape[0]),
        flap_amplitude_deg=float(np.rad2deg(A)),
        wing_length_m=Lw,
    )
    return s, truth


# ---------------------------------------------------------------------------
# Mô hình Clutter (tĩnh DC + động phổ Gauss quanh 0 Hz) & AWGN tham chiếu P_ref
# ---------------------------------------------------------------------------
def generate_clutter_waveform(
    n_samples: int,
    fs: float,
    p_ref: float,
    scr_db: float,
    doppler_sigma_hz: float,
    static_power_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sinh tín hiệu clutter phức có tổng công suất P_clutter = P_ref / 10^(SCR/10).

    - static_power_ratio: phần công suất nằm ở thành phần tĩnh DC (f = 0 Hz, nhà cửa/mặt đất).
    - (1 - static_power_ratio): clutter động băng hẹp (cây cối đung đưa trong gió),
      phổ công suất Gauss |H(f)|² = exp(-f² / (2·σ_c²)).
    """
    p_clutter = p_ref / (10.0 ** (scr_db / 10.0))
    ratio = float(np.clip(static_power_ratio, 0.0, 1.0))

    c_static = np.sqrt(ratio * p_clutter) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
    if ratio >= 1.0 or doppler_sigma_hz <= 0.0:
        return np.full(n_samples, c_static, dtype=np.complex128)

    z = rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
    freqs = np.fft.fftfreq(n_samples, d=1.0 / fs)
    H = np.exp(-0.25 * (freqs / float(doppler_sigma_hz)) ** 2)
    c_dyn = np.fft.ifft(np.fft.fft(z) * H)
    p_dyn_cur = float(np.mean(np.abs(c_dyn) ** 2))
    if p_dyn_cur > 0.0:
        c_dyn = c_dyn * np.sqrt(((1.0 - ratio) * p_clutter) / p_dyn_cur)
    return c_static + c_dyn


def add_awgn_ref(s: np.ndarray, p_ref: float, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Cộng nhiễu Gauss phức theo SNR = P_ref / P_noise (không tính gộp công suất clutter vào P_ref)."""
    sigma2 = p_ref / (10.0 ** (snr_db / 10.0))
    w = np.sqrt(sigma2 / 2.0) * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
    return s + w


def _clear_old_samples(data_dir: Path, gt_dir: Path) -> None:
    """Xóa các mẫu STR_* cũ trong thư mục đích trước khi sinh mới để tránh lẫn file cũ."""
    for p in data_dir.glob("STR_*.csv"):
        p.unlink(missing_ok=True)
    for p in data_dir.glob("STR_*.json"):
        p.unlink(missing_ok=True)
    for p in gt_dir.glob("STR_*_gt.json"):
        p.unlink(missing_ok=True)


def _write_summary_csv(manifest: list[dict], out_path: Path) -> None:
    if not manifest:
        return
    cols = list(manifest[0].keys())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in manifest:
            f.write(",".join(
                "" if row[c] is None else str(round(row[c], 3) if isinstance(row[c], float) else row[c])
                for c in cols
            ) + "\n")


def generate_level(
    adv_cfg: dict,
    base_cfg: dict,
    level_name: str,
    out_root: Path,
    out_tag: str | None = None,
    overrides: dict | None = None,
    write_json: bool = False,
) -> list[dict]:
    """Sinh dữ liệu cho 1 mức (low / medium / high) và trả về danh sách manifest."""
    overrides = overrides or {}
    base, supp = base_cfg["from_baseline"], base_cfg["agreed_supplement"]
    lvl = adv_cfg["levels"][level_name]

    fs, fc = float(base["fs_hz"]), float(base["fc_hz"])
    lam = C0 / fc
    N = int(round(supp["duration_s"] * fs))
    t = np.arange(N) / fs
    id_date = str(adv_cfg.get("id_date", "20261215"))
    ts0 = float(adv_cfg.get("timestamp0", 1765756800.0))
    p_ref_clutter = float(adv_cfg.get("clutter_reference_power", 1.0))
    bob_amp_m = float(adv_cfg.get("bird_body_bob_amp_m", 0.01))

    no_clutter = bool(overrides.get("no_clutter", False))
    n_per = int(overrides["n_per_class"]) if overrides.get("n_per_class") is not None else int(lvl["n_samples_per_class"])
    if overrides.get("no_clutter_class"):
        n_clutter = 0
    elif overrides.get("n_clutter") is not None:
        n_clutter = int(overrides["n_clutter"])
    elif no_clutter:
        # Tắt clutter (thí nghiệm cô lập điểm phản xạ) thì mặc định không sinh lớp clutter-only
        n_clutter = 0
    else:
        n_clutter = int(lvl.get("n_clutter_samples", 0))

    drone_lvl = dict(lvl["drone"])
    bird_lvl = dict(lvl["bird"])
    if overrides.get("drone_body_points") is not None:
        drone_lvl["body_scatter_points"] = int(overrides["drone_body_points"])
    if overrides.get("points_per_blade") is not None:
        drone_lvl["points_per_blade"] = int(overrides["points_per_blade"])
    if overrides.get("bird_body_points") is not None:
        bird_lvl["body_scatter_points"] = int(overrides["bird_body_points"])
    if overrides.get("points_per_wing") is not None:
        bird_lvl["points_per_wing"] = int(overrides["points_per_wing"])

    seed = int(overrides["seed"]) if overrides.get("seed") is not None else int(lvl["seed"])
    start_index = int(lvl["start_index"])
    folder_tag = out_tag or level_name

    data_dir = out_root / "data" / "advanced" / folder_tag
    gt_dir = out_root / "data" / "tests" / "advanced" / folder_tag
    data_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    _clear_old_samples(data_dir, gt_dir)

    rng = np.random.default_rng(seed)
    labels = ["uav"] * n_per + ["bird"] * n_per + ["clutter"] * n_clutter
    rng.shuffle(labels)

    clutter_cfg = lvl["clutter"]
    manifest = []
    for i, cls in enumerate(labels):
        idx = start_index + i
        sid = f"STR_{id_date}_{idx:03d}"
        snr_db = float(rng.uniform(*lvl["snr_db_range"]))

        if cls == "clutter":
            scr_db = float(rng.uniform(*clutter_cfg["scr_db_range"]))
            sigma_c = float(rng.uniform(*clutter_cfg["doppler_sigma_hz_range"]))
            static_ratio = float(clutter_cfg.get("static_power_ratio", 0.5))
            c = generate_clutter_waveform(N, fs, p_ref_clutter, scr_db, sigma_c, static_ratio, rng)
            x = add_awgn_ref(c, p_ref_clutter, snr_db, rng).astype(np.complex64)[None, :]
            geo = dict(R0=0.0, az=0.0, el=0.0, v_rad=0.0)
            tr = dict(num_rotors=None, rotor_freq=None, flapping_freq=None,
                      n_body_points=0, n_scatter_points=0)
            motion = "static_clutter"
            clutter_label = level_name
        else:
            geo = draw_geometry(rng, supp)
            if cls == "uav":
                s_target, tr = simulate_uav_advanced(t, geo, supp["drone"], drone_lvl, rng, lam)
                motion = base["drone"]["motion_state"]
            else:
                s_target, tr = simulate_bird_advanced(
                    t, geo, base["bird"], supp["bird"], bird_lvl, bob_amp_m, rng, lam
                )
                motion = base["bird"]["motion_state"]

            p_sig = float(np.mean(np.abs(s_target) ** 2))
            if no_clutter:
                scr_db, sigma_c = None, None
                s_total = s_target
                clutter_label = "none"
            else:
                scr_db = float(rng.uniform(*clutter_cfg["scr_db_range"]))
                sigma_c = float(rng.uniform(*clutter_cfg["doppler_sigma_hz_range"]))
                static_ratio = float(clutter_cfg.get("static_power_ratio", 0.5))
                c = generate_clutter_waveform(N, fs, p_sig, scr_db, sigma_c, static_ratio, rng)
                s_total = s_target + c
                clutter_label = level_name
            x = add_awgn_ref(s_total, p_sig, snr_db, rng).astype(np.complex64)[None, :]

        rel = (data_dir / f"{sid}.csv").relative_to(out_root).as_posix()
        save_tensor_csv(data_dir / f"{sid}.csv", x, fs)

        meta = {
            "sample_id": sid,
            "version": SCHEMA_VERSION,
            "timestamp": ts0 + idx,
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
            "clutter_level": clutter_label,
            "fc": fc / 1e9,
        }
        gt = {
            "sample_id": sid,
            "class": cls,
            "num_rotors": tr["num_rotors"],
            "rotor_freq": tr["rotor_freq"],
            "flapping_freq": tr["flapping_freq"],
            "motion_state": motion,
            "radial_velocity": round(geo["v_rad"], 3),
            "true_body_doppler_hz": round(2.0 * geo["v_rad"] / lam, 2),
            "n_scatter_points": tr["n_scatter_points"],
            "n_body_points": tr["n_body_points"],
            "snr_db": meta["snr_db"],
            "clutter_level": clutter_label,
            "scr_db": None if scr_db is None else round(scr_db, 2),
            "clutter_sigma_hz": None if sigma_c is None else round(sigma_c, 2),
            "range": meta["range"],
            "azimuth": meta["azimuth"],
            "elevation": meta["elevation"],
        }
        for k in ("points_per_blade", "points_per_wing", "flap_amplitude_deg", "wing_length_m"):
            if k in tr:
                gt[k] = round(tr[k], 3) if isinstance(tr[k], float) else tr[k]

        if write_json:
            save_json(meta, data_dir / f"{sid}.json")
        save_json(gt, gt_dir / f"{sid}_gt.json")

        row = {
            "sample_id": sid,
            "file": f"{sid}.csv",
            "level": level_name,
            "class": cls,
            "snr_db": meta["snr_db"],
            "clutter_level": clutter_label,
            "scr_db": gt["scr_db"],
            "clutter_sigma_hz": gt["clutter_sigma_hz"],
            "n_scatter_points": gt["n_scatter_points"],
            "n_body_points": gt["n_body_points"],
            "points_per_blade": gt.get("points_per_blade"),
            "points_per_wing": gt.get("points_per_wing"),
            "radial_velocity": gt["radial_velocity"],
            "body_doppler_hz": gt["true_body_doppler_hz"],
            "rotor_freq": gt["rotor_freq"],
        }
        manifest.append(row)
        scr_txt = "   none" if scr_db is None else f"{scr_db:6.2f}"
        print(
            f"[{folder_tag:6s}] {sid}  {cls:7s}  SNR={snr_db:6.2f} dB  SCR={scr_txt} dB  "
            f"pts={tr['n_scatter_points']:3d}  f_D={gt['true_body_doppler_hz']:7.1f} Hz"
        )

    if write_json:
        save_json(
            {"level": folder_tag, "seed": seed, "fc_GHz": fc / 1e9, "fs_Hz": fs,
             "duration_s": supp["duration_s"], "samples": manifest},
            data_dir / f"manifest_{folder_tag}.json",
        )
    _write_summary_csv(manifest, data_dir / f"danh_sach_mau_{folder_tag}.csv")
    return manifest


def merge_all_levels(out_root: Path, combined_manifest: list[dict], write_json: bool = False) -> None:
    """Gộp cả 3 mức low/medium/high vào data/advanced/all và data/tests/advanced/all."""
    all_data = out_root / "data" / "advanced" / "all"
    all_gt = out_root / "data" / "tests" / "advanced" / "all"
    all_data.mkdir(parents=True, exist_ok=True)
    all_gt.mkdir(parents=True, exist_ok=True)
    _clear_old_samples(all_data, all_gt)

    for lvl in LEVEL_ORDER:
        src_d = out_root / "data" / "advanced" / lvl
        src_g = out_root / "data" / "tests" / "advanced" / lvl
        for p in sorted(src_d.glob("STR_*.csv")):
            shutil.copy2(p, all_data / p.name)
        if write_json:
            for p in sorted(src_d.glob("STR_*.json")):
                meta = load_json(p)
                meta["tensor_file"] = f"data/advanced/all/{p.stem}.csv"
                save_json(meta, all_data / p.name)
        for p in sorted(src_g.glob("STR_*_gt.json")):
            shutil.copy2(p, all_gt / p.name)
    _write_summary_csv(combined_manifest, all_data / "danh_sach_mau_all.csv")


def export_challenge_package(out_root: Path, export_dir: Path, adv_cfg: dict, base_cfg: dict) -> None:
    """Xuất gói Challenge Data SẠCH (3 folder low/medium/high + README.md), KHÔNG chứa đáp án."""
    export_dir = Path(export_dir)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for lvl in LEVEL_ORDER:
        src_d = out_root / "data" / "advanced" / lvl
        dst_d = export_dir / lvl
        dst_d.mkdir(parents=True, exist_ok=True)
        csvs = sorted(src_d.glob("STR_*.csv"))
        for p in csvs:
            shutil.copy2(p, dst_d / p.name)
        counts[lvl] = len(csvs)

    base = base_cfg["from_baseline"]
    readme = f"""# Challenge Dataset — Team 3C (C-UAS CW Doppler Radar)

## 1. Cấu trúc thư mục
Gói dữ liệu thử thách gồm **{sum(counts.values())} mẫu** chia thành 3 mức độ khó (không kèm nhãn thật):

```text
Team-3C/
├── README.md
├── low/      ({counts['low']} file CSV: STR_{adv_cfg['id_date']}_101 .. {100 + counts['low']:03d})
├── medium/   ({counts['medium']} file CSV: STR_{adv_cfg['id_date']}_201 .. {200 + counts['medium']:03d})
└── high/     ({counts['high']} file CSV: STR_{adv_cfg['id_date']}_301 .. {300 + counts['high']:03d})
```

## 2. Định dạng tín hiệu (theo chuẩn Baseline v1.0)
- **Radar:** CW Doppler, $f_c = {base['fc_hz']/1e9:.1f}$ GHz, $f_s = {base['fs_hz']/1e3:.0f}$ kHz, thời lượng $T = 1.0$ s ($10\\,000$ mẫu).
- **File tín hiệu:** `.csv` gồm đúng **3 cột `t_s,I,Q`** (tín hiệu phức $x[n] = I[n] + j Q[n]$).
- **STFT khuyến nghị (Baseline v1.0):** `Hanning`, `nperseg = 128`, `noverlap = 96` (75%), `hop_size = 32`, `nfft = 256`.
- **Các lớp có mặt:** 3 lớp cân bằng (`uav`, `bird`, `clutter` — mẫu chỉ có clutter nền & nhiễu, không có mục tiêu).

## 3. Cấu hình vật lý 3 mức & Lý do thực tế
So với Baseline (`clutter = 0`, 9 điểm UAV / 5–9 điểm chim), bộ Challenge mô phỏng sát môi trường radar thực tế theo 2 trục mở rộng đã thống nhất:
1. **Clutter tĩnh + clutter động băng hẹp quanh 0 Hz:** mô phỏng phản xạ từ mặt đất/nhà cửa (`0 Hz`) kết hợp tán cây/lá rung theo gió (phổ công suất Gauss có độ lệch chuẩn $\\sigma_c$ từ 10 đến 60 Hz).
2. **Tăng mật độ điểm phản xạ trên thân & cánh:** rải nhiều điểm phản xạ dọc thân và dọc cánh/lá quạt (lên đến 12 điểm/lá, khoảng cách $1\\text{{ cm}} < \\lambda/2$) để tái hiện hiệu ứng thăng giáng RCS thân và hiện tượng chớp lá (*blade flash*).

| Mức độ | Dải SCR [dB] | $\\sigma_c$ clutter [Hz] | Điểm UAV (thân + lá) | Điểm Chim (thân + cánh) | Dải SNR [dB] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `low` | `+5` .. `+10` | `10` .. `20` | 29 (`5` + `4×2×3`) | 15 (`3` + `2×6`) | `5` .. `20` |
| `medium` | `-3` .. `+3` | `20` .. `40` | 49 (`9` + `4×2×5`) | 23 (`5` + `2×9`) | `0` .. `15` |
| `high` | `-10` .. `-5` | `30` .. `60` | 105 (`9` + `4×2×12`) | 37 (`7` + `2×15`) | `-5` .. `10` |

## 4. Hướng dẫn chạy nhanh
Mỗi nhóm có thể chạy lần lượt trên từng thư mục `low/`, `medium/`, `high/` (hoặc gộp cả 3 vì tên file không trùng nhau) và nộp kết quả dạng CSV 3 cột (`filename, label_goc, label_du_doan`) hoặc JSON dự đoán theo `sample_id`.
"""
    (export_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"\n[Challenge Export] Đã xuất gói sạch ({sum(counts.values())} file CSV, không chứa đáp án) → {export_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "advanced_generator.json"))
    ap.add_argument("--level", choices=["low", "medium", "high", "all"], default="all")
    ap.add_argument("--out-root", default=str(REPO_ROOT))
    ap.add_argument("--out-tag", default=None,
                    help="tên thư mục con tùy chọn trong data/advanced/<out-tag> (chỉ dùng với 1 mức)")
    ap.add_argument("--no-clutter", action="store_true",
                    help="tắt clutter (dùng để cô lập ảnh hưởng số điểm phản xạ)")
    ap.add_argument("--no-clutter-class", action="store_true",
                    help="không sinh lớp clutter-only (chỉ sinh 2 lớp uav & bird)")
    ap.add_argument("--drone-body-points", type=int, default=None)
    ap.add_argument("--points-per-blade", type=int, default=None)
    ap.add_argument("--bird-body-points", type=int, default=None)
    ap.add_argument("--points-per-wing", type=int, default=None)
    ap.add_argument("--n-per-class", type=int, default=None)
    ap.add_argument("--n-clutter", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--json", action="store_true",
                    help="ghi thêm <sample_id>.json metadata + manifest_<level>.json")
    ap.add_argument("--export-challenge", default=None,
                    help="xuất gói Challenge Data sạch (3 folder low/medium/high + README.md, không kèm đáp án)")
    a = ap.parse_args(argv)

    adv_cfg = load_json(a.config)
    base_cfg_path = Path(adv_cfg["baseline_config"])
    if not base_cfg_path.is_absolute():
        base_cfg_path = REPO_ROOT / base_cfg_path
    base_cfg = load_json(base_cfg_path)
    out_root = Path(a.out_root)

    overrides = dict(
        no_clutter=a.no_clutter,
        no_clutter_class=a.no_clutter_class,
        drone_body_points=a.drone_body_points,
        points_per_blade=a.points_per_blade,
        bird_body_points=a.bird_body_points,
        points_per_wing=a.points_per_wing,
        n_per_class=a.n_per_class,
        n_clutter=a.n_clutter,
        seed=a.seed,
    )

    if a.level == "all":
        if a.out_tag:
            print("[lỗi] --out-tag chỉ dùng khi chọn 1 mức (low / medium / high)", file=sys.stderr)
            return 2
        combined = []
        for lvl in LEVEL_ORDER:
            combined.extend(generate_level(adv_cfg, base_cfg, lvl, out_root, overrides=overrides, write_json=a.json))
        merge_all_levels(out_root, combined, write_json=a.json)
        print(f"Done: tổng {len(combined)} mẫu (low/medium/high + gộp tại data/advanced/all)")
    else:
        rows = generate_level(adv_cfg, base_cfg, a.level, out_root, out_tag=a.out_tag,
                              overrides=overrides, write_json=a.json)
        print(f"Done: {len(rows)} mẫu → data/advanced/{a.out_tag or a.level}")

    if a.export_challenge:
        export_challenge_package(out_root, Path(a.export_challenge), adv_cfg, base_cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
