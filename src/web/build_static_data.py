"""
build_static_data.py — Đóng gói dữ liệu tĩnh cho Interactive Web Showcase (web/).

Đọc trực tiếp từ Single Source of Truth của repo (configs/, data/, artifacts/, GROUP_INFO.md),
chạy lại đánh giá sạch bằng chính src/algorithm/cuas_detector.py để lấy đủ thông số từng mẫu,
và xuất:
  - web/data/bundle.json             : cấu hình, thông tin nhóm, 4+ tổ hợp benchmark, ROC, danh mục 120 mẫu
  - web/data/signals/<sample_id>.f32 : tín hiệu nhị phân float32 xen kẽ [I0, Q0, ...] (80 KB/mẫu, tải lười)
  - web/assets/figures/*.png         : bản sao các biểu đồ Matplotlib gốc để đối chiếu

Chạy từ thư mục gốc repo:
    python src/web/build_static_data.py
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from common.cuas_common import CLASSES, list_signal_files, load_json, load_sample  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402
from evaluator.evaluate import confusion, prf, roc_sweep  # noqa: E402


def parse_group_info(path: Path) -> dict:
    """Đọc thông tin đội & danh sách thành viên từ GROUP_INFO.md."""
    info = {"team_id": "3C", "topic": "C-UAS radar detection", "contact": "", "members": []}
    if not path.exists():
        return info
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("- Team ID:"):
            info["team_id"] = s.split(":", 1)[1].strip()
        elif s.startswith("- Topic:"):
            info["topic"] = s.split(":", 1)[1].strip()
        elif s.startswith("- Contact person:"):
            info["contact"] = s.split(":", 1)[1].strip()
        elif s.startswith("|") and not s.startswith("|---") and not s.lower().startswith("| name"):
            cols = [c.strip() for c in s.strip("|").split("|")]
            if len(cols) >= 4 and cols[0]:
                info["members"].append({
                    "name": cols[0],
                    "student_id": cols[1],
                    "responsibility": cols[2],
                    "github": cols[3],
                })
    return info


def _round_opt(v, nd=3):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return None
        return round(float(v), nd)
    return v


def evaluate_dataset(data_dir: Path, gt_dir: Path, cfg: dict, signals_out_dir: Path | None = None,
                     export_signals: bool = False) -> tuple[dict, list[dict]]:
    """Chạy detect() thật trên cả tập dữ liệu, trả về (benchmark_summary, samples_meta)."""
    sig_files = list_signal_files(data_dir)
    rows = []
    samples_meta = []
    yt, yp = [], []
    roc_bw, roc_pos = [], []
    mae_err = []
    times_ms = []

    for sig_path in sig_files:
        sid = sig_path.stem
        gt_path = gt_dir / f"{sid}_gt.json"
        if not gt_path.exists():
            continue
        meta, x = load_sample(sig_path, gt_path)
        gt = load_json(gt_path)
        fs = float(meta["fs"])

        if export_signals and signals_out_dir is not None:
            x1d = np.asarray(x, dtype=np.complex64).reshape(-1)
            interleaved = np.empty(x1d.size * 2, dtype="<f4")
            interleaved[0::2] = x1d.real
            interleaved[1::2] = x1d.imag
            (signals_out_dir / f"{sid}.f32").write_bytes(interleaved.tobytes())

        t0 = time.perf_counter()
        r = detect(x, fs, cfg)
        dt_ms = (time.perf_counter() - t0) * 1e3
        times_ms.append(dt_ms)

        true_cls = gt["class"]
        pred_cls = r["predicted_class"]
        yt.append(true_cls)
        yp.append(pred_cls)

        if true_cls in ("uav", "bird") and r["bandwidth_hz"] is not None:
            roc_bw.append(float(r["bandwidth_hz"]))
            roc_pos.append(true_cls == "uav")

        if true_cls == "uav" and gt.get("rotor_freq") is not None and r["rotor_freq_hz"] is not None:
            mae_err.append(float(r["rotor_freq_hz"]) - float(gt["rotor_freq"]))

        snr = gt.get("snr_db", meta.get("snr_db"))
        rows.append({
            "sample_id": sid,
            "true_class": true_cls,
            "pred_class": pred_cls,
            "correct": true_cls == pred_cls,
            "snr_db": _round_opt(snr, 2),
            "bandwidth_hz": _round_opt(r["bandwidth_hz"], 1),
            "confidence": _round_opt(r["confidence_score"], 4),
            "true_f_body_hz": _round_opt(gt.get("true_body_doppler_hz"), 2),
            "est_f_body_hz": _round_opt(r["f_body_hz"], 2),
            "true_f_rot_hz": _round_opt(gt.get("rotor_freq"), 2),
            "est_f_rot_hz": _round_opt(r["rotor_freq_hz"], 2),
            "harmonic_welch_score": _round_opt(r.get("harmonic_welch_score"), 3),
            "harmonic_fft_score": _round_opt(r.get("harmonic_fft_score"), 3),
            "time_ms": round(dt_ms, 2),
        })

        if export_signals:
            samples_meta.append({
                "sample_id": sid,
                "format": sig_path.suffix.lstrip("."),
                "fs_hz": fs,
                "n_samples": int(np.asarray(x).size),
                "class": true_cls,
                "snr_db": _round_opt(snr, 2),
                "radial_velocity": _round_opt(gt.get("radial_velocity"), 3),
                "true_body_doppler_hz": _round_opt(gt.get("true_body_doppler_hz"), 2),
                "rotor_freq": _round_opt(gt.get("rotor_freq"), 3),
                "flapping_freq": _round_opt(gt.get("flapping_freq"), 2),
                "flap_amplitude_deg": _round_opt(gt.get("flap_amplitude_deg"), 2),
                "wing_length_m": _round_opt(gt.get("wing_length_m"), 3),
                "n_scatter_points": gt.get("n_scatter_points"),
                "range_m": _round_opt(gt.get("range"), 2),
                "azimuth_deg": _round_opt(gt.get("azimuth"), 2),
                "elevation_deg": _round_opt(gt.get("elevation"), 2),
            })

    cm = confusion(yt, yp)
    per_class = {}
    for i, c in enumerate(CLASSES):
        p, rec, f1 = prf(cm, i)
        per_class[c] = {
            "precision": _round_opt(p, 4),
            "recall": _round_opt(rec, 4),
            "f1": _round_opt(f1, 4),
            "support": int(cm[i].sum()),
        }

    err = np.asarray(mae_err, dtype=float)
    T0 = float(cfg["detector"]["T0_hz"])

    roc_data = None
    if roc_bw and any(roc_pos) and not all(roc_pos):
        roc = roc_sweep(roc_bw, roc_pos)
        bw_arr = np.asarray(roc_bw, dtype=float)
        y_arr = np.asarray(roc_pos, dtype=bool)
        gap = [round(float(bw_arr[~y_arr].max()), 1), round(float(bw_arr[y_arr].min()), 1)] \
            if bw_arr[y_arr].min() > bw_arr[~y_arr].max() else None
        tp0 = int(((bw_arr > T0) & y_arr).sum())
        fp0 = int(((bw_arr > T0) & ~y_arr).sum())
        roc_data = {
            "auc": round(float(roc["auc"]), 4),
            "n_pos": int(roc["n_pos"]),
            "n_neg": int(roc["n_neg"]),
            "T0_hz": T0,
            "T0_tpr": round(tp0 / roc["n_pos"], 4),
            "T0_fpr": round(fp0 / roc["n_neg"], 4),
            "acc_100pct_T0_range_hz": gap,
            "curve": [
                {
                    "threshold": round(float(roc["threshold"][i]), 1),
                    "tpr": round(float(roc["tpr"][i]), 4),
                    "fpr": round(float(roc["fpr"][i]), 4),
                    "acc": round(float(roc["acc"][i]), 2),
                }
                for i in range(roc["threshold"].size)
            ],
        }

    summary = {
        "n_valid": len(rows),
        "n_rejected": 0,
        "accuracy_pct": round(100.0 * float(np.trace(cm)) / max(int(cm.sum()), 1), 2),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(CLASSES), "rows_true_cols_pred": cm.tolist()},
        "rotor_freq_MAE_hz": _round_opt(float(np.mean(np.abs(err))) if err.size else None, 4),
        "rotor_freq_RMSE_hz": _round_opt(float(np.sqrt(np.mean(err ** 2))) if err.size else None, 4),
        "rotor_freq_n": int(err.size),
        "time_avg_ms": round(float(np.mean(times_ms)), 2) if times_ms else None,
        "T0_hz": T0,
        "roc": roc_data,
        "rows": rows,
    }
    return summary, samples_meta


def load_team_3b_evaluation() -> dict | None:
    """Đọc kết quả chấm chính thức trên bộ thách đấu nhóm 3B (hard_100pts) nếu tồn tại."""
    eval_dir = REPO_ROOT / "artifacts" / "evaluation_3B"
    pred_dir = REPO_ROOT / "artifacts" / "predictions_3B"
    metrics_path = eval_dir / "metrics.json"
    results_path = eval_dir / "results.csv"
    roc_path = eval_dir / "roc_curve.csv"
    if not metrics_path.exists() or not results_path.exists():
        return None

    m = load_json(metrics_path)
    rows = []
    with open(results_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = Path(r["filename"]).stem
            pred_path = pred_dir / f"{sid}.json"
            p = load_json(pred_path) if pred_path.exists() else {}
            rows.append({
                "sample_id": sid,
                "true_class": r["label_goc"],
                "pred_class": r["label_du_doan"],
                "correct": r["label_goc"] == r["label_du_doan"],
                "snr_db": None,
                "bandwidth_hz": _round_opt(p.get("micro_doppler_bandwidth_hz"), 1),
                "confidence": _round_opt(p.get("confidence_score"), 4),
                "true_f_body_hz": None,
                "est_f_body_hz": _round_opt(p.get("estimated_doppler_shift_hz"), 2),
                "true_f_rot_hz": None,
                "est_f_rot_hz": _round_opt(p.get("estimated_rotor_freq_hz"), 2),
                "harmonic_welch_score": _round_opt(p.get("harmonic_welch_score"), 3),
                "harmonic_fft_score": _round_opt(p.get("harmonic_fft_score"), 3),
                "time_ms": _round_opt(p.get("processing_time_ms"), 2),
            })

    roc_curve = []
    if roc_path.exists():
        with open(roc_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                roc_curve.append({
                    "threshold": round(float(r["threshold_T0_hz"]), 1),
                    "tpr": round(float(r["TPR"]), 4),
                    "fpr": round(float(r["FPR"]), 4),
                    "acc": round(float(r["accuracy_pct"]), 2),
                })

    roc_obj = m.get("roc")
    if roc_obj is not None:
        roc_obj = dict(roc_obj)
        roc_obj["auc"] = round(float(roc_obj["auc"]), 4)
        roc_obj["curve"] = roc_curve

    return {
        "n_valid": m["n_valid"],
        "n_rejected": m["n_rejected"],
        "accuracy_pct": round(float(m["accuracy_pct"]), 2),
        "per_class": m["per_class"],
        "confusion_matrix": m["confusion_matrix"],
        "rotor_freq_MAE_hz": _round_opt(m.get("rotor_freq_MAE_hz"), 4),
        "rotor_freq_RMSE_hz": _round_opt(m.get("rotor_freq_RMSE_hz"), 4),
        "rotor_freq_n": m.get("rotor_freq_n", 0),
        "time_avg_ms": _round_opt(m.get("time_avg_ms"), 2),
        "T0_hz": roc_obj["T0_hz"] if roc_obj else 1464.8,
        "roc": roc_obj,
        "rows": rows,
        "has_signal_files": False,
    }


def copy_figures(out_fig_dir: Path) -> list[dict]:
    """Sao chép các biểu đồ Matplotlib gốc vào web/assets/figures/."""
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        ("fig_pipeline_examples.png", REPO_ROOT / "artifacts" / "figures" / "fig_pipeline_examples.png",
         "pipeline_baseline"),
        ("fig_T0_calibration.png", REPO_ROOT / "artifacts" / "figures" / "fig_T0_calibration.png",
         "t0_calibration"),
        ("fig_dataset_overview.png", REPO_ROOT / "artifacts" / "figures" / "fig_dataset_overview.png",
         "dataset_overview"),
        ("fig_examples_adv_after.png",
         REPO_ROOT / "artifacts" / "advanced" / "rotor_50_150" / "stft_advanced" / "fig_examples.png",
         "pipeline_adv_after"),
        ("fig_roc_adv_after.png",
         REPO_ROOT / "artifacts" / "advanced" / "rotor_50_150" / "stft_advanced" / "evaluation" / "roc_auc.png",
         "roc_adv_after"),
        ("fig_roc_3b.png",
         REPO_ROOT / "artifacts" / "evaluation_3B" / "roc_auc.png",
         "roc_3b"),
    ]
    copied = []
    for dst_name, src, key in candidates:
        if src.exists():
            shutil.copy2(src, out_fig_dir / dst_name)
            copied.append({"key": key, "file": f"assets/figures/{dst_name}"})
    return copied


def main() -> int:
    web_root = REPO_ROOT / "web"
    data_out = web_root / "data"
    signals_out = data_out / "signals"
    figs_out = web_root / "assets" / "figures"
    signals_out.mkdir(parents=True, exist_ok=True)

    # Xóa file .f32 cũ nếu có để tránh rác
    for old in signals_out.glob("*.f32"):
        old.unlink()

    cfg_base = load_json(REPO_ROOT / "configs" / "stft_baseline.json")
    cfg_adv = load_json(REPO_ROOT / "configs" / "stft_advanced.json")
    gen_base = load_json(REPO_ROOT / "configs" / "baseline_generator.json")
    gen_adv = load_json(REPO_ROOT / "configs" / "advanced_generator.json")
    team_info = parse_group_info(REPO_ROOT / "GROUP_INFO.md")

    print("[1/4] Đánh giá & xuất tín hiệu Baseline v1.0 (20 mẫu .csv)...")
    base_dir = REPO_ROOT / "data" / "baseline"
    base_gt = REPO_ROOT / "data" / "tests"
    eval_base_x_base, base_samples = evaluate_dataset(base_dir, base_gt, cfg_base, signals_out, export_signals=True)
    eval_base_x_adv, _ = evaluate_dataset(base_dir, base_gt, cfg_adv, None, export_signals=False)

    print("[2/4] Đánh giá & xuất tín hiệu Advanced 3C rotor_50_150 (100 mẫu .npy)...")
    adv_dir = REPO_ROOT / "data" / "advanced" / "rotor_50_150"
    adv_gt = REPO_ROOT / "data" / "tests" / "advanced" / "rotor_50_150"
    eval_adv_x_base, adv_samples = evaluate_dataset(adv_dir, adv_gt, cfg_base, signals_out, export_signals=True)
    eval_adv_x_adv, _ = evaluate_dataset(adv_dir, adv_gt, cfg_adv, None, export_signals=False)

    print("[3/4] Đọc kết quả chấm chéo nhóm 3B (hard_100pts) & sao chép biểu đồ gốc...")
    eval_3b = load_team_3b_evaluation()
    figures = copy_figures(figs_out)

    # Bảng tiến hóa tổng hợp (khớp README.md)
    summary_matrix = [
        {
            "id": "baseline_x_baseline",
            "dataset_key": "baseline",
            "dataset_label_vi": "Baseline v1.0 (20 mẫu .csv)",
            "dataset_label_en": "Baseline v1.0 (20 .csv samples)",
            "config_key": "stft_baseline",
            "config_label": "stft_baseline.json",
            "n_valid": eval_base_x_base["n_valid"],
            "accuracy_pct": eval_base_x_base["accuracy_pct"],
            "uav_f1": eval_base_x_base["per_class"]["uav"]["f1"],
            "bird_f1": eval_base_x_base["per_class"]["bird"]["f1"],
            "rotor_mae_hz": eval_base_x_base["rotor_freq_MAE_hz"],
            "rotor_rmse_hz": eval_base_x_base["rotor_freq_RMSE_hz"],
            "roc_auc": eval_base_x_base["roc"]["auc"] if eval_base_x_base["roc"] else None,
            "time_avg_ms": eval_base_x_base["time_avg_ms"],
        },
        {
            "id": "baseline_x_advanced",
            "dataset_key": "baseline",
            "dataset_label_vi": "Baseline v1.0 (20 mẫu .csv)",
            "dataset_label_en": "Baseline v1.0 (20 .csv samples)",
            "config_key": "stft_advanced",
            "config_label": "stft_advanced.json",
            "n_valid": eval_base_x_adv["n_valid"],
            "accuracy_pct": eval_base_x_adv["accuracy_pct"],
            "uav_f1": eval_base_x_adv["per_class"]["uav"]["f1"],
            "bird_f1": eval_base_x_adv["per_class"]["bird"]["f1"],
            "rotor_mae_hz": eval_base_x_adv["rotor_freq_MAE_hz"],
            "rotor_rmse_hz": eval_base_x_adv["rotor_freq_RMSE_hz"],
            "roc_auc": eval_base_x_adv["roc"]["auc"] if eval_base_x_adv["roc"] else None,
            "time_avg_ms": eval_base_x_adv["time_avg_ms"],
        },
        {
            "id": "adv3c_x_baseline",
            "dataset_key": "rotor_50_150",
            "dataset_label_vi": "3C rotor_50_150 (100 mẫu .npy)",
            "dataset_label_en": "3C rotor_50_150 (100 .npy samples)",
            "config_key": "stft_baseline",
            "config_label": "stft_baseline.json (Trước)",
            "n_valid": eval_adv_x_base["n_valid"],
            "accuracy_pct": eval_adv_x_base["accuracy_pct"],
            "uav_f1": eval_adv_x_base["per_class"]["uav"]["f1"],
            "bird_f1": eval_adv_x_base["per_class"]["bird"]["f1"],
            "rotor_mae_hz": eval_adv_x_base["rotor_freq_MAE_hz"],
            "rotor_rmse_hz": eval_adv_x_base["rotor_freq_RMSE_hz"],
            "roc_auc": eval_adv_x_base["roc"]["auc"] if eval_adv_x_base["roc"] else None,
            "time_avg_ms": eval_adv_x_base["time_avg_ms"],
            "highlight": "before",
        },
        {
            "id": "adv3c_x_advanced",
            "dataset_key": "rotor_50_150",
            "dataset_label_vi": "3C rotor_50_150 (100 mẫu .npy)",
            "dataset_label_en": "3C rotor_50_150 (100 .npy samples)",
            "config_key": "stft_advanced",
            "config_label": "stft_advanced.json (Sau)",
            "n_valid": eval_adv_x_adv["n_valid"],
            "accuracy_pct": eval_adv_x_adv["accuracy_pct"],
            "uav_f1": eval_adv_x_adv["per_class"]["uav"]["f1"],
            "bird_f1": eval_adv_x_adv["per_class"]["bird"]["f1"],
            "rotor_mae_hz": eval_adv_x_adv["rotor_freq_MAE_hz"],
            "rotor_rmse_hz": eval_adv_x_adv["rotor_freq_RMSE_hz"],
            "roc_auc": eval_adv_x_adv["roc"]["auc"] if eval_adv_x_adv["roc"] else None,
            "time_avg_ms": eval_adv_x_adv["time_avg_ms"],
            "highlight": "after",
        },
        {
            "id": "team3b_baseline_ref",
            "dataset_key": "team3b",
            "dataset_label_vi": "3B hard_100pts (100 mẫu .npy)",
            "dataset_label_en": "3B hard_100pts (100 .npy samples)",
            "config_key": "stft_baseline",
            "config_label": "stft_baseline.json",
            "n_valid": 100,
            "accuracy_pct": 58.0,
            "uav_f1": 0.276,
            "bird_f1": 0.704,
            "rotor_mae_hz": None,
            "rotor_rmse_hz": None,
            "roc_auc": 0.917,
            "time_avg_ms": None,
            "highlight": "before",
        },
        {
            "id": "team3b_adv_bw_ref",
            "dataset_key": "team3b",
            "dataset_label_vi": "3B hard_100pts (100 mẫu .npy)",
            "dataset_label_en": "3B hard_100pts (100 .npy samples)",
            "config_key": "stft_advanced_bw",
            "config_label": "stft_advanced (chỉ B)",
            "n_valid": 100,
            "accuracy_pct": 80.0,
            "uav_f1": 0.750,
            "bird_f1": 0.833,
            "rotor_mae_hz": None,
            "rotor_rmse_hz": None,
            "roc_auc": 0.917,
            "time_avg_ms": None,
        },
    ]
    if eval_3b is not None:
        summary_matrix.append({
            "id": "team3b_x_advanced",
            "dataset_key": "team3b",
            "dataset_label_vi": "3B hard_100pts (100 mẫu .npy)",
            "dataset_label_en": "3B hard_100pts (100 .npy samples)",
            "config_key": "stft_advanced",
            "config_label": "stft_advanced (+ Lược hài)",
            "n_valid": eval_3b["n_valid"],
            "accuracy_pct": eval_3b["accuracy_pct"],
            "uav_f1": _round_opt(eval_3b["per_class"]["uav"]["f1"], 3),
            "bird_f1": _round_opt(eval_3b["per_class"]["bird"]["f1"], 3),
            "rotor_mae_hz": eval_3b["rotor_freq_MAE_hz"],
            "rotor_rmse_hz": eval_3b["rotor_freq_RMSE_hz"],
            "roc_auc": eval_3b["roc"]["auc"] if eval_3b["roc"] else None,
            "time_avg_ms": eval_3b["time_avg_ms"],
            "highlight": "after",
        })

    # Featured case studies trong tập mẫu thật
    featured_cases = [
        {
            "sample_id": "STR_20261215_421",
            "dataset": "rotor_50_150",
            "tag_vi": "Cứu UAV SNR -3.6 dB (Bỏ sót → Đúng 100%)",
            "tag_en": "Low-SNR UAV Recovery (-3.6 dB Miss → Hit)",
            "desc_vi": "Baseline dùng median + 3 dB cắt băng thông còn 78.1 Hz (nhầm thành chim). Advanced dùng p20 + 2.2 dB khôi phục B = 2734.4 Hz và đo f_rot = 70.07 Hz (thật 70.08 Hz).",
            "desc_en": "Baseline median + 3 dB shrinks bandwidth to 78.1 Hz (missed as bird). Advanced p20 + 2.2 dB recovers B = 2734.4 Hz and measures f_rot = 70.07 Hz (true 70.08 Hz).",
        },
        {
            "sample_id": "STR_20261215_409",
            "dataset": "rotor_50_150",
            "tag_vi": "Khắc phục khóa hài 5× (285.3 → 57.2 Hz)",
            "tag_en": "5× Harmonic Locking Fix (285.3 → 57.2 Hz)",
            "desc_vi": "UAV quay chậm 57.16 Hz: Baseline quét [20, 600] Hz bị khóa nhầm bội hài 5× = 285.26 Hz. Advanced giới hạn [95, 305] Hz + phạt 1.15 khóa chính xác 57.20 Hz.",
            "desc_en": "Low-RPM UAV (57.16 Hz): Baseline search [20, 600] Hz locks onto 5× harmonic (285.26 Hz). Advanced [95, 305] Hz + 1.15 penalty nails 57.20 Hz.",
        },
        {
            "sample_id": "STR_20261208_007",
            "dataset": "baseline",
            "tag_vi": "UAV Baseline điển hình (122.5 Hz, 16 dB)",
            "tag_en": "Classic Baseline UAV (122.5 Hz, 16 dB)",
            "desc_vi": "Vạch ngang HERM sắc nét trên toàn dải ±3.6 kHz, ước lượng f_rot sai < 0.05 Hz.",
            "desc_en": "Crisp horizontal HERM spectral lines across ±3.6 kHz with < 0.05 Hz rotor error.",
        },
        {
            "sample_id": "STR_20261208_010",
            "dataset": "baseline",
            "tag_vi": "Chim vỗ cánh 5 Hz (17.9 dB)",
            "tag_en": "Flapping Bird 5 Hz (17.9 dB)",
            "desc_vi": "Băng thông micro-Doppler hẹp quanh thân (< 400 Hz), tách biệt hoàn toàn khỏi UAV.",
            "desc_en": "Narrow micro-Doppler bandwidth (< 400 Hz) around body, cleanly separated from UAV.",
        },
    ]

    bundle = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repo_url": "https://github.com/T2UH-er/C-UAS-radar-detection",
        "team": team_info,
        "configs": {
            "stft_baseline": cfg_base,
            "stft_advanced": cfg_adv,
            "baseline_generator": gen_base,
            "advanced_generator": gen_adv,
        },
        "datasets": {
            "baseline": {
                "id": "baseline",
                "name_vi": "Baseline v1.0 (80–130 Hz, 20 mẫu)",
                "name_en": "Baseline v1.0 (80–130 Hz, 20 samples)",
                "samples": base_samples,
            },
            "rotor_50_150": {
                "id": "rotor_50_150",
                "name_vi": "Advanced 3C rotor_50_150 (50–150 Hz, 100 mẫu)",
                "name_en": "Advanced 3C rotor_50_150 (50–150 Hz, 100 samples)",
                "samples": adv_samples,
            },
        },
        "featured_cases": featured_cases,
        "benchmarks": {
            "baseline_x_baseline": eval_base_x_base,
            "baseline_x_advanced": eval_base_x_adv,
            "adv3c_x_baseline": eval_adv_x_base,
            "adv3c_x_advanced": eval_adv_x_adv,
            "team3b_x_advanced": eval_3b,
        },
        "summary_matrix": summary_matrix,
        "clutter_stress_note": {
            "n_samples": 140,
            "scr_range_db": [-8, 5],
            "accuracy_pct": 98.6,
            "false_clutter_on_clean": 0,
        },
        "figures": figures,
    }

    print("[4/4] Ghi web/data/bundle.json...")
    (data_out / "bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    bundle_kb = (data_out / "bundle.json").stat().st_size / 1024
    n_f32 = len(list(signals_out.glob("*.f32")))
    f32_mb = sum(p.stat().st_size for p in signals_out.glob("*.f32")) / (1024 * 1024)
    print(f"XONG! bundle.json = {bundle_kb:.1f} KB | {n_f32} file .f32 ({f32_mb:.2f} MB) | {len(figures)} hình gốc.")
    print(f"  Baseline × Baseline : Acc={eval_base_x_base['accuracy_pct']}%  MAE={eval_base_x_base['rotor_freq_MAE_hz']} Hz")
    print(f"  Baseline × Advanced : Acc={eval_base_x_adv['accuracy_pct']}%  MAE={eval_base_x_adv['rotor_freq_MAE_hz']} Hz")
    print(f"  3C 50-150 × Baseline: Acc={eval_adv_x_base['accuracy_pct']}%  MAE={eval_adv_x_base['rotor_freq_MAE_hz']} Hz")
    print(f"  3C 50-150 × Advanced: Acc={eval_adv_x_adv['accuracy_pct']}%  MAE={eval_adv_x_adv['rotor_freq_MAE_hz']} Hz")
    if eval_3b:
        print(f"  3B hard_100 × Adv   : Acc={eval_3b['accuracy_pct']}%  MAE={eval_3b['rotor_freq_MAE_hz']} Hz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
