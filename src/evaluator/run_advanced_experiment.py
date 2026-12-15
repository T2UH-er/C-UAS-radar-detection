"""
run_advanced_experiment.py — Chạy trọn gói 1 lệnh cho 1 mức Advanced (validate → detect → evaluate → plot).

Ví dụ chạy (từ gốc repo):
  python src/evaluator/run_advanced_experiment.py --level low    --config configs/stft_hanning_128.json
  python src/evaluator/run_advanced_experiment.py --level medium --config configs/stft_hanning_128.json
  python src/evaluator/run_advanced_experiment.py --level high   --config configs/stft_hanning_128.json
  python src/evaluator/run_advanced_experiment.py --level high   --config configs/stft_advanced.json
  python src/evaluator/run_advanced_experiment.py --level all    --config configs/stft_advanced.json

Tự động kiểm tra:
  - Nếu --level thuộc {low, medium, high, all} và thư mục data/advanced/<level>/ chưa có file .csv
    (hoặc truyền --regenerate) → tự động gọi generate_advanced.py trước.
  - Nếu --level là tên tùy biến do Người 1 tạo bằng --out-tag (vd scatter_high) → dùng nguyên dữ liệu đó.

Đầu ra: artifacts/advanced/<level>/<tag>/
  ├── predictions/   (STR_*.json + errors.log)
  ├── evaluation/    (results.csv, metrics.json, confusion_matrix.png, roc_auc.png, accuracy_vs_snr.png)
  ├── fig_examples.png          (4 bước pipeline cho UAV & Chim)
  └── fig_3class_overview.png   (so sánh STFT & phổ TB 3 lớp uav / bird / clutter nếu có lớp clutter)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import REPO_ROOT, list_signal_csvs, load_json, load_sample, to_db  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402
from algorithm import plot_examples, run_batch  # noqa: E402
from data_generator.advanced import generate_advanced  # noqa: E402
from evaluator import evaluate, validate_dataset  # noqa: E402

STANDARD_LEVELS = ("low", "medium", "high", "all")


def _pick_class_sample(cls: str, gt_dir: Path) -> str | None:
    best = None
    for g in sorted(gt_dir.glob("STR_*_gt.json")):
        gt = load_json(g)
        if gt.get("class") != cls:
            continue
        snr = gt.get("snr_db")
        snr_val = -np.inf if snr is None else float(snr)
        if best is None or snr_val > best[1]:
            best = (gt["sample_id"], snr_val)
    return None if best is None else best[0]


def plot_3class_overview(data_dir: Path, gt_dir: Path, cfg: dict, out_path: Path) -> bool:
    """Vẽ đối chiếu 3 lớp (uav / bird / clutter): STFT thô & phổ trung bình sau xử lý."""
    sids = {c: _pick_class_sample(c, gt_dir) for c in ("uav", "bird", "clutter")}
    if any(v is None for v in sids.values()):
        return False

    T0 = cfg["detector"].get("T0_hz")
    fig, ax = plt.subplots(3, 2, figsize=(13, 9.5))
    for row, cls in enumerate(("uav", "bird", "clutter")):
        sid = sids[cls]
        meta, x = load_sample(data_dir / f"{sid}.csv")
        gt = load_json(gt_dir / f"{sid}_gt.json")
        fs = float(meta["fs"])
        fh = fs / 2 / 1e3
        r = detect(x, fs, cfg, keep_maps=True)
        f, t = r["f"] / 1e3, r["t"]

        P = to_db(np.abs(r["S_raw"]) ** 2)
        vmax = P.max()
        im = ax[row, 0].pcolormesh(t, f, P, vmin=vmax - 60, vmax=vmax, shading="auto", cmap="jet")
        scr = gt.get("scr_db")
        scr_txt = "" if scr is None else f", SCR {scr:.1f} dB"
        ax[row, 0].set(
            ylim=(-fh, fh), xlabel="t [s]", ylabel="Doppler [kHz]",
            title=f"{cls.upper()} ({sid}) — SNR {gt.get('snr_db')} dB{scr_txt}, pts={gt.get('n_scatter_points')}",
        )
        fig.colorbar(im, ax=ax[row, 0], label="dB")

        ax[row, 1].plot(f, to_db(r["P_mean"]), color="k", lw=1)
        thr = r["noise_floor"] * 10 ** (cfg["detector"]["bw_threshold_db"] / 10)
        ax[row, 1].axhline(to_db(thr), color="tab:orange", ls="--", label="sàn nhiễu + k dB")
        if r["f_lo_hz"] is not None:
            ax[row, 1].axvspan(r["f_lo_hz"] / 1e3, r["f_hi_hz"] / 1e3, color="tab:blue", alpha=0.15,
                               label=f"B = {r['bandwidth_hz']:.0f} Hz")
        ax[row, 1].set(
            xlim=(-fh, fh), xlabel="f − f_body [kHz]", ylabel="P̄(f) [dB]",
            title=f"Phổ TB → dự đoán: '{r['predicted_class']}' (f_body={r['f_body_hz']:.0f} Hz, T0={T0} Hz)",
        )
        ax[row, 1].legend(fontsize=8)
        ax[row, 1].grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True,
                    help="low | medium | high | all  (hoặc tên thư mục --out-tag tùy biến trong data/advanced/)")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_hanning_128.json"),
                    help="cấu hình thuật toán (configs/stft_hanning_128.json hoặc configs/stft_advanced.json)")
    ap.add_argument("--tag", default=None,
                    help="tên thư mục kết quả trong artifacts/advanced/<level>/<tag> (mặc định theo tên file config)")
    ap.add_argument("--regenerate", action="store_true",
                    help="sinh lại dữ liệu cho mức chuẩn (low/medium/high/all) trước khi chạy")
    a = ap.parse_args(argv)

    cfg_path = Path(a.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg_tag = a.tag or cfg_path.stem

    data_dir = REPO_ROOT / "data" / "advanced" / a.level
    gt_dir = REPO_ROOT / "data" / "tests" / "advanced" / a.level
    out_base = REPO_ROOT / "artifacts" / "advanced" / a.level / cfg_tag
    pred_dir = out_base / "predictions"
    eval_dir = out_base / "evaluation"

    # Tự động sinh data nếu dùng mức chuẩn mà chưa có file CSV (hoặc truyền --regenerate)
    has_csv = data_dir.exists() and len(list_signal_csvs(data_dir)) > 0
    if a.regenerate or (not has_csv and a.level in STANDARD_LEVELS):
        print(f"=== [0/4] Sinh dữ liệu Advanced mức '{a.level}' ===")
        rc = generate_advanced.main(["--level", a.level])
        if rc != 0:
            return rc
    elif not has_csv:
        print(f"[lỗi] Không tìm thấy file .csv trong {data_dir}. Hãy chạy generate_advanced.py trước.",
              file=sys.stderr)
        return 1

    print(f"\n=== [1/4] Kiểm tra hợp lệ ({data_dir.relative_to(REPO_ROOT)}) ===")
    rc = validate_dataset.main(["--data-dir", str(data_dir), "--gt-dir", str(gt_dir)])
    if rc != 0:
        return rc

    print(f"\n=== [2/4] Chạy phát hiện ({cfg_path.name}) ===")
    rc = run_batch.main([
        "--data-dir", str(data_dir),
        "--config", str(cfg_path),
        "--out-dir", str(pred_dir),
    ])
    if rc != 0:
        return rc

    print(f"\n=== [3/4] Đánh giá kết quả → {eval_dir.relative_to(REPO_ROOT)} ===")
    rc = evaluate.main([
        "--pred-dir", str(pred_dir),
        "--gt-dir", str(gt_dir),
        "--data-dir", str(data_dir),
        "--out-dir", str(eval_dir),
    ])
    if rc != 0:
        return rc

    print(f"\n=== [4/4] Vẽ biểu đồ minh họa ===")
    fig_ex = out_base / "fig_examples.png"
    plot_examples.main([
        "--data-dir", str(data_dir),
        "--gt-dir", str(gt_dir),
        "--config", str(cfg_path),
        "--out", str(fig_ex),
    ])
    cfg = load_json(cfg_path)
    fig_3c = out_base / "fig_3class_overview.png"
    wrote_3c = plot_3class_overview(data_dir, gt_dir, cfg, fig_3c)

    print("\n" + "=" * 72)
    print(f"HOÀN TẤT THỰC NGHIỆM: level='{a.level}', config='{cfg_path.name}'")
    print(f"  • Bảng kết quả : {eval_dir / 'results.csv'}")
    print(f"  • Chỉ số tổng  : {eval_dir / 'metrics.json'}")
    print(f"  • Biểu đồ      : {eval_dir / 'confusion_matrix.png'}, roc_auc.png, accuracy_vs_snr.png")
    print(f"  • Minh họa lọc : {fig_ex}")
    if wrote_3c:
        print(f"  • So sánh 3 lớp: {fig_3c}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
