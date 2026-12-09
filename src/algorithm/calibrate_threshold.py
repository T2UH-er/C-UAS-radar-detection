"""
calibrate_threshold.py — Tìm ngưỡng T0 cho bandwidth micro-Doppler (bước cuối sheet Tong_Quan).

    python src/algorithm/calibrate_threshold.py --train-dir data/train --config configs/stft_hanning_128.json

Cách làm: chạy pipeline (chưa có T0) trên tập TRAIN (seed khác tập đánh giá), lấy B của
từng mẫu. B luôn là bội của Δf = fs/nfft (= 39.06 Hz ở fs = 10 kHz), nên quét T0 tại các điểm (k+½)·Δf
(giữa 2 mức B liên tiếp), chọn T0 cho accuracy lớn nhất (nếu hòa → chọn T0 xa mẫu gần nhất, tức margin lớn nhất).
Ghi T0 (và fs của tập train, T0_fs_hz) vào config và vẽ histogram.
T0 phụ thuộc fs (độ rộng bin, sàn nhiễu) → đổi fs thì phải chạy lại script này.
Tập đánh giá data/baseline KHÔNG được dùng ở đây (tránh rò rỉ nhãn).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import REPO_ROOT, list_signal_csvs, load_json, load_sample, save_json  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402


def best_threshold(bw, y_uav, df=None):
    """Quét T0. B bị lượng tử theo bước bin Δf = fs/nfft, nên ứng viên T0 đặt ở (k+½)·Δf
    để không mẫu nào rơi đúng vào ngưỡng. Hòa accuracy → chọn T0 có margin lớn nhất."""
    if df is None:
        b = np.unique(bw)
        cands = np.concatenate([[b[0] - 1.0], (b[:-1] + b[1:]) / 2, [b[-1] + 1.0]])
    else:
        cands = (np.arange(-1, int(np.ceil(bw.max() / df)) + 1) + 0.5) * df
    best = None
    for T in cands:
        acc = np.mean((bw > T) == y_uav)
        margin = np.min(np.abs(bw - T))
        if best is None or (acc, margin) > best[0]:
            best = ((acc, margin), T)
    return float(best[1]), float(best[0][0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default=str(REPO_ROOT / "data" / "train"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_hanning_128.json"))
    ap.add_argument("--fig", default=str(REPO_ROOT / "artifacts" / "figures" / "fig_T0_calibration.png"))
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    cfg_cal = json.loads(json.dumps(cfg))
    cfg_cal["detector"]["T0_hz"] = None

    bws, ys, snrs, fss = [], [], [], []
    df = None
    for m in list_signal_csvs(a.train_dir):
        gt_path = Path(a.train_dir) / f"{m.stem}_gt.json"
        meta, x = load_sample(m, gt_path)
        gt = load_json(gt_path)
        df = meta["fs"] / cfg["stft"]["nfft"]          # bước bin Doppler (39.06 Hz ở fs = 10 kHz)
        fss.append(float(meta["fs"]))
        r = detect(x, meta["fs"], cfg_cal)
        bws.append(r["bandwidth_hz"]); ys.append(gt["class"] == "uav")
        snr = gt.get("snr_db", meta.get("snr_db"))
        snrs.append(np.nan if snr is None else snr)
    if not bws:
        print(f"[lỗi] không có mẫu .csv nào trong {a.train_dir} → chạy generate_baseline.py --split train trước",
              file=sys.stderr)
        return 1
    bw, y = np.array(bws), np.array(ys)
    if max(fss) - min(fss) > 0.01 * max(fss):
        print(f"[lỗi] tập train có nhiều fs khác nhau ({min(fss):.0f}–{max(fss):.0f} Hz) → không dò chung 1 T0",
              file=sys.stderr)
        return 1
    T0, acc = best_threshold(bw, y, df)
    cfg["detector"]["T0_hz"] = round(T0, 1)
    cfg["detector"]["T0_fs_hz"] = round(float(np.median(fss)), 1)
    save_json(cfg, a.config)
    print(f"N_train={len(bw)}  bird B: [{bw[~y].min():.0f}, {bw[~y].max():.0f}] Hz   "
          f"uav B: [{bw[y].min():.0f}, {bw[y].max():.0f}] Hz")
    print(f"T0 = {T0:.1f} Hz  (train accuracy {100*acc:.1f} %, fs = {np.median(fss):.0f} Hz)  → đã ghi vào {a.config}")

    Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, max(bw.max() * 1.05, T0 * 1.2), 40)
    ax[0].hist(bw[~y], bins, color="tab:green", alpha=.7, label="bird")
    ax[0].hist(bw[y], bins, color="tab:red", alpha=.7, label="uav")
    ax[0].axvline(T0, color="k", ls="--", label=f"T0 = {T0:.0f} Hz")
    ax[0].set(xlabel="Bandwidth micro-Doppler B [Hz]", ylabel="Số mẫu", title="Phân bố B trên tập train")
    ax[0].legend()
    s = np.array(snrs)
    ax[1].scatter(s[~y], bw[~y], c="tab:green", label="bird", s=18)
    ax[1].scatter(s[y], bw[y], c="tab:red", label="uav", s=18)
    ax[1].axhline(T0, color="k", ls="--")
    ax[1].set(xlabel="SNR [dB]", ylabel="B [Hz]", title="B theo SNR (tập train)")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(a.fig, dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main())
