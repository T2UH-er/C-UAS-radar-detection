"""
evaluate.py — Trình đánh giá tự động (sheet Evaluator_Metrics của Baseline v1.0).

    python src/evaluator/evaluate.py --pred-dir artifacts/predictions --gt-dir data/tests \
                                     --data-dir data/baseline --out-dir artifacts/evaluation

Đầu ra:
  results.csv         3 cột: filename, label_goc, label_du_doan   (yêu cầu dòng 26 Baseline)
  metrics.json        Acc, P/R/F1 từng lớp, CM 3×3, MAE/RMSE rotor_freq, Time_avg, ROC–AUC, lỗi validator
  roc_curve.csv       ROC: mỗi dòng = 1 ngưỡng T0 → TP, FP, TN, FN, TPR, FPR, Accuracy
  confusion_matrix.png, accuracy_vs_snr.png, roc_auc.png
  evaluator.log       các mẫu bị loại (mismatch_id, invalid_tensor_shape, corrupted_data_nan,
                      out_of_range_parameter)

ROC–AUC (uav = lớp dương, điểm số = bandwidth micro-Doppler B trong file dự đoán):
  quét ngưỡng T0 từ cao xuống thấp, mỗi T0 dự đoán "uav nếu B > T0" →
  TPR = uav đoán đúng / tổng uav,  FPR = chim bị đoán nhầm là uav / tổng chim.
  AUC = diện tích dưới đường ROC = xác suất 1 drone ngẫu nhiên có B lớn hơn 1 chim ngẫu nhiên
  (1.0 = tách hoàn toàn, 0.5 = đoán mò). Ngưỡng được đặt giữa 2 giá trị B liên tiếp nên đường ROC
  đi qua đủ mọi điểm làm việc có thể có.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import (CLASSES, REPO_ROOT, BaselineError,  # noqa: E402
                                find_signal_file, load_json, load_sample, save_json)


def confusion(y_true, y_pred, labels=CLASSES):
    cm = np.zeros((len(labels), len(labels)), dtype=int)       # hàng = thật, cột = dự đoán
    for a, b in zip(y_true, y_pred):
        cm[labels.index(a), labels.index(b)] += 1
    return cm


def prf(cm, i):
    tp = cm[i, i]
    p = tp / cm[:, i].sum() if cm[:, i].sum() else None        # Precision
    r = tp / cm[i, :].sum() if cm[i, :].sum() else None        # Recall
    f1 = 2 * p * r / (p + r) if p is not None and r is not None and (p + r) > 0 else None
    return p, r, f1


def roc_sweep(score, is_pos):
    """ROC khi quét ngưỡng: dự đoán dương (uav) nếu score > T.

    Ngưỡng = trên giá trị lớn nhất (không mẫu nào dương), giữa mọi cặp giá trị liên tiếp, dưới giá trị
    nhỏ nhất (mọi mẫu dương) → đủ mọi điểm làm việc. Trả về dict các mảng (ngưỡng giảm dần) + AUC.
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(is_pos, dtype=bool)
    u = np.unique(s)                                                    # tăng dần
    thr = np.concatenate([[u[-1] + 1.0], ((u[:-1] + u[1:]) / 2)[::-1], [u[0] - 1.0]])
    pred = s[None, :] > thr[:, None]                                    # [ngưỡng, mẫu]
    tp = (pred & y).sum(axis=1); fp = (pred & ~y).sum(axis=1)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    tn, fn = n_neg - fp, n_pos - tp
    tpr, fpr = tp / n_pos, fp / n_neg
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))       # hình thang (mẫu hòa → ½)
    acc = 100.0 * (tp + tn) / (n_pos + n_neg)
    return dict(threshold=thr, tp=tp, fp=fp, tn=tn, fn=fn, tpr=tpr, fpr=fpr, acc=acc, auc=auc,
                n_pos=n_pos, n_neg=n_neg)


def roc_outputs(roc, bw, is_pos, snr, T0, out):
    """Ghi roc_curve.csv + roc_auc.png, trả về khối 'roc' cho metrics.json."""
    with open(out / "roc_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold_T0_hz", "TP", "FP", "TN", "FN", "TPR", "FPR", "accuracy_pct"])
        for i in range(roc["threshold"].size):
            w.writerow([f"{roc['threshold'][i]:.1f}", roc["tp"][i], roc["fp"][i], roc["tn"][i], roc["fn"][i],
                        f"{roc['tpr'][i]:.4f}", f"{roc['fpr'][i]:.4f}", f"{roc['acc'][i]:.1f}"])
    bw, y = np.asarray(bw, float), np.asarray(is_pos, bool)
    gap = (float(bw[~y].max()), float(bw[y].min())) if bw[y].min() > bw[~y].max() else None
    t0_point = None
    if T0 is not None:
        tp0 = int(((bw > T0) & y).sum()); fp0 = int(((bw > T0) & ~y).sum())
        t0_point = (fp0 / roc["n_neg"], tp0 / roc["n_pos"])

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    # (a) đường ROC
    ax[0].plot(roc["fpr"], roc["tpr"], ".-", color="tab:blue", lw=2,
               label=f"B làm điểm số (AUC = {roc['auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], ls=":", color="gray", label="đoán mò (AUC = 0.5)")
    if t0_point is not None:
        ax[0].plot(*t0_point, "o", ms=10, color="k", mfc="none", mew=2, label=f"T0 = {T0:.0f} Hz đang dùng")
    ax[0].set(xlabel="FPR = chim bị đoán là drone", ylabel="TPR = drone đoán đúng", xlim=(-0.02, 1.02),
              ylim=(-0.02, 1.02), title=f"ROC — {roc['n_pos']} drone, {roc['n_neg']} chim")
    ax[0].legend(loc="lower right", fontsize=8); ax[0].grid(alpha=.3); ax[0].set_aspect("equal")
    # (b) TPR, FPR, Accuracy theo từng ngưỡng T0
    hi = float(bw.max()) * 1.08 + 1.0
    grid = np.linspace(0.0, hi, 600)
    pred = bw[None, :] > grid[:, None]
    tpr_g = (pred & y).sum(axis=1) / roc["n_pos"]; fpr_g = (pred & ~y).sum(axis=1) / roc["n_neg"]
    acc_g = ((pred & y).sum(axis=1) + (~pred & ~y).sum(axis=1)) / bw.size
    ax[1].plot(grid, 100 * tpr_g, color="tab:red", lw=2, label="TPR (drone đúng)")
    ax[1].plot(grid, 100 * fpr_g, color="tab:green", lw=2, label="FPR (chim nhầm)")
    ax[1].plot(grid, 100 * acc_g, color="k", lw=1.5, ls="--", label="Accuracy")
    if gap is not None:
        ax[1].axvspan(*gap, color="gold", alpha=.25, label=f"Acc 100 %: {gap[0]:.0f}–{gap[1]:.0f} Hz")
    if T0 is not None:
        ax[1].axvline(T0, color="k", lw=1, label=f"T0 = {T0:.0f} Hz")
    ax[1].set(xlabel="Ngưỡng T0 [Hz]  (B > T0 → drone)", ylabel="[%]", ylim=(-3, 103),
              title="Kết quả theo từng ngưỡng T0")
    ax[1].legend(fontsize=8, loc="best"); ax[1].grid(alpha=.3)
    # (c) B của từng mẫu
    s = np.asarray(snr, float)
    xs = s if np.isfinite(s).all() else np.arange(bw.size)
    ax[2].scatter(xs[y], bw[y], color="tab:red", s=28, label="drone")
    ax[2].scatter(xs[~y], bw[~y], color="tab:green", s=28, label="chim")
    if T0 is not None:
        ax[2].axhline(T0, color="k", lw=1, ls="--", label=f"T0 = {T0:.0f} Hz")
    ax[2].set(xlabel="SNR [dB]" if xs is s else "mẫu", ylabel="Bandwidth B [Hz]",
              title="B từng mẫu (tập đánh giá)")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "roc_auc.png", dpi=150); plt.close(fig)

    return {
        "score": "micro_doppler_bandwidth_hz", "positive_class": "uav",
        "auc": roc["auc"], "n_pos": roc["n_pos"], "n_neg": roc["n_neg"],
        "T0_hz": T0,
        "T0_tpr": None if t0_point is None else t0_point[1],
        "T0_fpr": None if t0_point is None else t0_point[0],
        "acc_100pct_T0_range_hz": None if gap is None else list(gap),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default=str(REPO_ROOT / "artifacts" / "predictions"))
    ap.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "tests"))
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "evaluation"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows, log, mae_err, times, snrs = [], [], [], [], []
    roc_bw, roc_pos, roc_snr, T0s = [], [], [], []      # cho ROC: B + nhãn thật (chỉ uav/bird)
    for gt_path in sorted(Path(a.gt_dir).glob("STR_*_gt.json")):
        sid = gt_path.name[:-len("_gt.json")]
        sig_path = find_signal_file(a.data_dir, sid)           # tự tìm .npy hoặc .csv
        pred_path = Path(a.pred_dir) / f"{sid}.json"
        try:
            meta, _ = load_sample(sig_path, gt_path)
            if not pred_path.exists():
                raise BaselineError("mismatch_id", f"không có dự đoán cho {sid}")
            pred = load_json(pred_path)
            if pred.get("sample_id") != sid:
                raise BaselineError("mismatch_id", f"sample_id dự đoán {pred.get('sample_id')} != {sid}")
            if pred.get("predicted_class") not in CLASSES:
                raise BaselineError("out_of_range_parameter", f"predicted_class={pred.get('predicted_class')}")
        except (BaselineError, FileNotFoundError) as e:
            code = getattr(e, "code", "missing_file")
            log.append(f"{sid}\t{code}\t{e}")
            continue
        gt = load_json(gt_path)
        rows.append((sig_path.name, gt["class"], pred["predicted_class"]))
        snr = gt.get("snr_db", meta.get("snr_db"))         # SNR nằm trong nhãn thật (hoặc .json nếu có)
        snrs.append(np.nan if snr is None else snr)
        times.append(pred.get("processing_time_ms", np.nan))
        if gt["class"] in ("uav", "bird") and pred.get("micro_doppler_bandwidth_hz") is not None:
            roc_bw.append(float(pred["micro_doppler_bandwidth_hz"])); roc_pos.append(gt["class"] == "uav")
            roc_snr.append(np.nan if snr is None else snr)
            if pred.get("threshold_T0_hz") is not None:
                T0s.append(float(pred["threshold_T0_hz"]))
        if gt["class"] == "uav" and gt.get("rotor_freq") is not None \
                and pred.get("estimated_rotor_freq_hz") is not None:
            mae_err.append(pred["estimated_rotor_freq_hz"] - gt["rotor_freq"])

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label_goc", "label_du_doan"])
        w.writerows(rows)
    (out / "evaluator.log").write_text("\n".join(log) + ("\n" if log else ""), encoding="utf-8")
    if not rows:
        print("Không có mẫu hợp lệ."); return 1

    yt, yp = [r[1] for r in rows], [r[2] for r in rows]
    cm = confusion(yt, yp)
    per_class = {}
    for i, c in enumerate(CLASSES):
        p, r, f1 = prf(cm, i)
        per_class[c] = {"precision": p, "recall": r, "f1": f1, "support": int(cm[i].sum())}
    err = np.array(mae_err)
    metrics = {
        "n_valid": len(rows), "n_rejected": len(log),
        "accuracy_pct": 100.0 * np.trace(cm) / cm.sum(),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(CLASSES), "rows_true_cols_pred": cm.tolist()},
        "rotor_freq_MAE_hz": float(np.mean(np.abs(err))) if err.size else None,
        "rotor_freq_RMSE_hz": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
        "rotor_freq_n": int(err.size),
        "time_avg_ms": float(np.nanmean(times)),
        "roc": None,
    }
    roc = None
    if roc_bw and any(roc_pos) and not all(roc_pos):
        roc = roc_sweep(roc_bw, roc_pos)
        T0 = float(np.median(T0s)) if T0s else None
        metrics["roc"] = roc_outputs(roc, roc_bw, roc_pos, roc_snr, T0, out)
    else:
        for name in ("roc_curve.csv", "roc_auc.png"):          # không đủ dữ liệu → xóa kết quả cũ
            (out / name).unlink(missing_ok=True)
    save_json(metrics, out / "metrics.json")

    # --- Hình: confusion matrix -------------------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set(xlabel="Dự đoán", ylabel="Thực tế", title=f"Confusion matrix — Acc {metrics['accuracy_pct']:.1f} %")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    # --- Hình: accuracy theo SNR ---------------------------------------------
    s = np.array(snrs, dtype=float); ok = np.array([a_ == b_ for a_, b_ in zip(yt, yp)])
    cls = np.array(yt)
    has_snr = np.isfinite(s).any()
    edges = (np.arange(5 * np.floor(np.nanmin(s) / 5), 5 * np.floor(np.nanmax(s) / 5) + 10, 5)
             if has_snr else np.array([]))                      # bước 5 dB, phủ hết SNR có trong dữ liệu
    fig, ax = plt.subplots(figsize=(6, 3.8))
    if not has_snr:
        ax.text(0.5, 0.5, "Không có SNR (nhãn thật không ghi snr_db)", ha="center", va="center",
                transform=ax.transAxes)
    for c, col in (("uav", "tab:red"), ("bird", "tab:green"), ("clutter", "tab:blue"), (None, "k")):
        acc, ctr = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (s >= lo) & (s < hi) & ((cls == c) if c else True)
            if m.any():
                acc.append(100 * ok[m].mean()); ctr.append((lo + hi) / 2)
        if ctr:
            ax.plot(ctr, acc, "o-", color=col, label=c or "tổng")
    ax.set(xlabel="SNR [dB]", ylabel="Accuracy / Recall [%]", ylim=(0, 105),
           title="Độ chính xác theo SNR (tập đánh giá)")
    ax.grid(alpha=.3)
    if has_snr:
        ax.legend()
    fig.tight_layout(); fig.savefig(out / "accuracy_vs_snr.png", dpi=150); plt.close(fig)

    print(f"Accuracy = {metrics['accuracy_pct']:.1f} %  ({len(rows)} mẫu hợp lệ, {len(log)} bị loại)")
    classes_to_print = ("uav", "bird", "clutter") if per_class["clutter"]["support"] > 0 else ("uav", "bird")
    for c in classes_to_print:
        pc = per_class[c]
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"  {c:7s} P={fmt(pc['precision'])} R={fmt(pc['recall'])} F1={fmt(pc['f1'])}")
    print(f"  rotor_freq MAE={metrics['rotor_freq_MAE_hz']} Hz RMSE={metrics['rotor_freq_RMSE_hz']} Hz "
          f"(n={err.size})   Time_avg={metrics['time_avg_ms']:.1f} ms")
    print("  CM (hàng=thật, cột=dự đoán, thứ tự uav/bird/clutter):\n", cm)
    if roc is None:
        print("  ROC–AUC: bỏ qua (cần file dự đoán có micro_doppler_bandwidth_hz và có cả uav lẫn bird)")
    else:
        r = metrics["roc"]
        rng = r["acc_100pct_T0_range_hz"]
        print(f"  ROC–AUC = {r['auc']:.3f}  ({r['n_pos']} uav, {r['n_neg']} bird; điểm số = B)"
              + ("" if rng is None else f";  mọi T0 trong ({rng[0]:.0f}, {rng[1]:.0f}) Hz đều cho Acc 100 %"))
        print("  T0 [Hz]   TPR    FPR    Acc     (đủ bảng: roc_curve.csv)")
        for i in range(roc["threshold"].size):
            print(f"  {roc['threshold'][i]:7.1f}  {roc['tpr'][i]:.2f}   {roc['fpr'][i]:.2f}   {roc['acc'][i]:5.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
