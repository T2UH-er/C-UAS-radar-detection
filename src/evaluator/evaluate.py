"""
evaluate.py
===========
Automated Validator & 2-Class Evaluator (uav vs bird) per Agreement.xlsx.

Exports:
  - artifacts/predictions_3col.csv       (3 columns: Filename, label_goc, label_du_doan)
  - artifacts/evaluation_detailed.csv    (full per-sample metrics & bandwidth)
  - artifacts/evaluation_summary.json    (Agreement metrics summary)
  - artifacts/predictions/<split>/<sample_id>_pred.json
  - artifacts/cw_stft_uav_vs_bird.png
  - artifacts/cw_bandwidth_eval_vs_T0.png
  - artifacts/cw_confusion_matrix.png
  - artifacts/cw_snr_accuracy.png

Run from repo root:
  python src/evaluator/evaluate.py
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.algorithm.micro_doppler_bw import detect_uav_or_bird
from src.evaluator.validator import validate_sample

CLASSES = ["uav", "bird"]


def evaluate_split(
    split_name: str,
    split_dir: str,
    tests_dir: str,
    config: Dict[str, Any],
    pred_out_dir: str,
) -> Dict[str, Any]:
    meta_files = sorted(glob.glob(os.path.join(split_dir, "STR_*.json")))
    os.makedirs(pred_out_dir, exist_ok=True)

    records: List[Dict[str, Any]] = []
    invalid_logs: List[Dict[str, Any]] = []
    demo_diags: Dict[str, Dict[str, Any]] = {}

    for meta_path in meta_files:
        sample_id = os.path.splitext(os.path.basename(meta_path))[0]
        gt_path = os.path.join(tests_dir, f"{sample_id}_gt.json")

        is_valid, errs, meta, gt, iq_tensor = validate_sample(
            meta_json_path=meta_path,
            gt_json_path=gt_path,
            config=config,
            repo_root=REPO_ROOT,
        )
        if not is_valid or meta is None or gt is None or iq_tensor is None:
            invalid_logs.append({"sample_id": sample_id, "errors": errs})
            continue

        result, diag = detect_uav_or_bird(
            iq_tensor=iq_tensor,
            fs=float(meta["fs"]),
            config=config,
            sample_id=sample_id,
        )

        pred_path = os.path.join(pred_out_dir, f"{sample_id}_pred.json")
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        gt_class = str(gt["class"])
        if gt_class not in demo_diags:
            demo_diags[gt_class] = {"result": result, "gt": gt, "diag": diag}

        gt_f_rot = gt.get("rotor_freq")
        f_rot_err = (
            abs(float(result["estimated_rotor_freq_hz"]) - float(gt_f_rot))
            if (gt_class == "uav" and gt_f_rot is not None and result["predicted_class"] == "uav")
            else None
        )

        records.append(
            {
                "Filename": f"{sample_id}.npy",
                "split": split_name,
                "sample_id": sample_id,
                "label_goc": gt_class,
                "label_du_doan": result["predicted_class"],
                "correct": int(gt_class == result["predicted_class"]),
                "bandwidth_hz": diag["bandwidth_hz"],
                "threshold_T0_hz": diag["threshold_T0_hz"],
                "confidence_score": result["confidence_score"],
                "snr_db": float(meta["snr_db"]),
                "gt_radial_velocity": float(gt.get("radial_velocity", 0.0)),
                "est_doppler_hz": result["estimated_doppler_shift_hz"],
                "gt_rotor_freq_hz": gt_f_rot,
                "est_rotor_freq_hz": result["estimated_rotor_freq_hz"],
                "rotor_freq_abs_err_hz": f_rot_err,
                "processing_time_ms": result["processing_time_ms"],
            }
        )

    y_true = [r["label_goc"] for r in records]
    y_pred = [r["label_du_doan"] for r in records]

    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    f_errs = [r["rotor_freq_abs_err_hz"] for r in records if r["rotor_freq_abs_err_hz"] is not None]
    mae_hz = float(np.mean(f_errs)) if f_errs else 0.0
    rmse_hz = float(np.sqrt(np.mean(np.square(f_errs)))) if f_errs else 0.0
    avg_ms = float(np.mean([r["processing_time_ms"] for r in records])) if records else 0.0

    metrics = {
        "split": split_name,
        "total_files": len(meta_files),
        "valid_samples": len(records),
        "invalid_samples": len(invalid_logs),
        "invalid_logs": invalid_logs,
        "accuracy_pct": round(acc, 2),
        "per_class": {
            cls: {
                "precision": round(float(prec[i]), 4),
                "recall": round(float(rec[i]), 4),
                "f1_score": round(float(f1[i]), 4),
                "support": int(supp[i]),
            }
            for i, cls in enumerate(CLASSES)
        },
        "macro_f1": round(float(np.mean(f1)), 4),
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": cm.tolist(),
        "rotor_freq_mae_hz": round(mae_hz, 3),
        "rotor_freq_rmse_hz": round(rmse_hz, 3),
        "avg_processing_time_ms": round(avg_ms, 3),
    }
    return {"metrics": metrics, "records": records, "demo_diags": demo_diags}


def plot_stft_comparison(demo_diags: Dict[str, Dict[str, Any]], out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for row_idx, cls in enumerate(CLASSES):
        item = demo_diags.get(cls)
        if item is None:
            continue
        diag = item["diag"]
        res = item["result"]
        gt = item["gt"]

        # Col 0: STFT Spectrogram
        ax_sp = axes[row_idx, 0]
        freqs = diag["freqs_stft"]
        times = diag["times_stft"]
        sxx_db = diag["sxx_db"]
        vmax = float(np.max(sxx_db))
        im = ax_sp.pcolormesh(
            times, freqs / 1e3, sxx_db,
            shading="auto", cmap="turbo", vmin=vmax - 40.0, vmax=vmax,
        )
        plt.colorbar(im, ax=ax_sp, label="dB")
        ax_sp.axhline(diag["f_min_active_hz"] / 1e3, color="white", linestyle="--", linewidth=1.1)
        ax_sp.axhline(diag["f_max_active_hz"] / 1e3, color="white", linestyle="--", linewidth=1.1, label="Active BW bounds")
        ax_sp.set_ylabel("Doppler (kHz)")
        if row_idx == 1:
            ax_sp.set_xlabel("Time (s)")
        ax_sp.set_title(f"{cls.upper()} ({res['sample_id']}) — STFT Spectrogram", fontweight="bold")
        ax_sp.legend(fontsize=8, loc="upper right")

        # Col 1: Time-averaged power spectrum & Bandwidth vs T0
        ax_bw = axes[row_idx, 1]
        p_avg_db = diag["p_avg_db"]
        thr_db = diag["threshold_db"]
        ax_bw.plot(freqs / 1e3, p_avg_db, color="#1f77b4", linewidth=1.2, label="Time-avg STFT power")
        ax_bw.axhline(thr_db, color="red", linestyle="--", linewidth=1.2, label="Gaussian noise gate")
        ax_bw.axvspan(
            diag["f_min_active_hz"] / 1e3,
            diag["f_max_active_hz"] / 1e3,
            color="orange", alpha=0.22,
            label=f"BW = {diag['bandwidth_hz']:.0f} Hz (T0={diag['threshold_T0_hz']:.0f} Hz)",
        )
        ax_bw.set_ylabel("Power (dB)")
        if row_idx == 1:
            ax_bw.set_xlabel("Doppler Frequency (kHz)")
        gt_txt = f"f_rot={gt['rotor_freq']:.0f} Hz" if cls == "uav" else f"f_flap={gt['flapping_freq']:.1f} Hz"
        ax_bw.set_title(
            f"Pred: {res['predicted_class'].upper()} ({gt_txt}) | BW={diag['bandwidth_hz']:.0f} Hz",
            fontweight="bold",
        )
        ax_bw.grid(True, alpha=0.3)
        ax_bw.legend(fontsize=8, loc="upper right")

    fig.suptitle("CW Doppler STFT Micro-Doppler & Bandwidth Extraction (fc=5.8 GHz, fs=10 kHz)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_bandwidth_vs_threshold(df_all: pd.DataFrame, t0_hz: float, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for cls, color, marker in [("bird", "#2ca02c", "o"), ("uav", "#1f77b4", "^")]:
        sub = df_all[df_all["label_goc"] == cls]
        ax.scatter(
            sub["snr_db"], sub["bandwidth_hz"],
            c=color, marker=marker, s=65, alpha=0.85, edgecolors="k", linewidth=0.5,
            label=f"{cls.upper()} (n={len(sub)})",
        )
    ax.axhline(t0_hz, color="#d62728", linestyle="--", linewidth=2.0, label=f"Threshold T0 = {t0_hz:.1f} Hz")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Measured Micro-Doppler Bandwidth (Hz)")
    ax.set_title("Micro-Doppler Bandwidth Separation Across Baseline & Advanced Samples", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(base_res: Dict[str, Any], adv_res: Dict[str, Any], out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, res, title in [
        (axes[0], base_res, f"Baseline (SNR=15 dB, n=20)\nAcc = {base_res['metrics']['accuracy_pct']:.1f}%"),
        (axes[1], adv_res, f"Advanced (SNR -5..20 dB, n=20)\nAcc = {adv_res['metrics']['accuracy_pct']:.1f}%"),
    ]:
        cm = np.array(res["metrics"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels([c.upper() for c in CLASSES])
        ax.set_yticklabels([c.upper() for c in CLASSES])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(title, fontweight="bold")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.suptitle("2-Class Pure-DSP Confusion Matrices (UAV vs Bird)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_snr_performance(df_adv: pd.DataFrame, out_path: str) -> None:
    df_adv = df_adv.copy()
    df_adv["snr_bin"] = df_adv["snr_db"].round(1)
    snr_vals = sorted(df_adv["snr_bin"].unique())
    accs = [100.0 * df_adv[df_adv["snr_bin"] == s]["correct"].mean() for s in snr_vals]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(snr_vals, accs, marker="o", linewidth=2.2, color="#1f77b4")
    for x, y in zip(snr_vals, accs):
        ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("Advanced Split Accuracy Across SNR [-5, 20] dB", fontweight="bold")
    ax.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_metrics(m: Dict[str, Any]) -> None:
    print(f"\n--- {m['split'].upper()} EVALUATION ---")
    print(f"  Valid samples   : {m['valid_samples']} / {m['total_files']} (invalid={m['invalid_samples']})")
    print(f"  Accuracy (2-cls): {m['accuracy_pct']:.2f}%  |  Macro F1: {m['macro_f1']:.4f}")
    print(f"  UAV Rotor Freq  : MAE = {m['rotor_freq_mae_hz']:.3f} Hz  |  RMSE = {m['rotor_freq_rmse_hz']:.3f} Hz")
    print(f"  Avg Proc Time   : {m['avg_processing_time_ms']:.2f} ms / sample")
    for cls in CLASSES:
        pc = m["per_class"][cls]
        print(f"    {cls:6s}: P={pc['precision']:.4f}  R={pc['recall']:.4f}  F1={pc['f1_score']:.4f}  (n={pc['support']})")
    print(f"  Confusion Matrix (rows=GT, cols=Pred, {CLASSES}): {m['confusion_matrix']}")


def main() -> None:
    cfg_path = os.path.join(REPO_ROOT, "configs", "stft_hanning_128.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    tests_dir = os.path.join(REPO_ROOT, "data", "tests")
    art_dir = os.path.join(REPO_ROOT, "artifacts")
    os.makedirs(art_dir, exist_ok=True)

    print("=" * 64)
    print("  C-UAS CW Doppler Pure-DSP Evaluator (2-Class: uav / bird)")
    print("=" * 64)

    base_res = evaluate_split(
        "baseline",
        os.path.join(REPO_ROOT, "data", "baseline"),
        tests_dir,
        config,
        os.path.join(art_dir, "predictions", "baseline"),
    )
    adv_res = evaluate_split(
        "advanced",
        os.path.join(REPO_ROOT, "data", "advanced"),
        tests_dir,
        config,
        os.path.join(art_dir, "predictions", "advanced"),
    )

    print_metrics(base_res["metrics"])
    print_metrics(adv_res["metrics"])

    # 1. Save summary JSON
    summary_path = os.path.join(art_dir, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"baseline": base_res["metrics"], "advanced": adv_res["metrics"]}, f, indent=2)

    # 2. Save detailed CSV & required 3-column CSV (Agreement.xlsx row 26)
    df_all = pd.DataFrame(base_res["records"] + adv_res["records"])
    detailed_csv = os.path.join(art_dir, "evaluation_detailed.csv")
    df_all.to_csv(detailed_csv, index=False)

    csv_3col = os.path.join(art_dir, "predictions_3col.csv")
    df_all[["Filename", "label_goc", "label_du_doan"]].to_csv(csv_3col, index=False)

    # 3. Plots
    t0_hz = float(config["algorithm"]["bandwidth_threshold_T0_hz"])
    plot_stft_comparison(base_res["demo_diags"], os.path.join(art_dir, "cw_stft_uav_vs_bird.png"))
    plot_bandwidth_vs_threshold(df_all, t0_hz, os.path.join(art_dir, "cw_bandwidth_eval_vs_T0.png"))
    plot_confusion_matrices(base_res, adv_res, os.path.join(art_dir, "cw_confusion_matrix.png"))
    plot_snr_performance(df_all[df_all["split"] == "advanced"], os.path.join(art_dir, "cw_snr_accuracy.png"))

    print("\nSaved artifacts:")
    print(f"  - {csv_3col} (3-column CSV per Agreement.xlsx)")
    print(f"  - {detailed_csv}")
    print(f"  - {summary_path}")


if __name__ == "__main__":
    main()
