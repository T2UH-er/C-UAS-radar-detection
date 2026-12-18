"""
run_advanced_experiment.py — Chạy trọn gói 1 lệnh cho tập Advanced Nhóm 3C (f_rot ∈ [50, 150] Hz):
  tự sinh dữ liệu (nếu chưa có) → validate → detect → evaluate → plot.

Ví dụ chạy (từ gốc repo):
  # Đo mốc Trước khi sửa (thuật toán Baseline)
  python src/evaluator/run_advanced_experiment.py --config configs/stft_baseline.json

  # Đo mốc Sau khi sửa (thuật toán Advanced 50–150 Hz + phòng thủ clutter thích nghi)
  python src/evaluator/run_advanced_experiment.py --config configs/stft_advanced.json

Đầu ra: artifacts/advanced/rotor_50_150/<tag>/
  ├── predictions/   (STR_*.json + errors.log)
  ├── evaluation/    (results.csv, metrics.json, confusion_matrix.png, roc_auc.png, accuracy_vs_snr.png)
  └── fig_examples.png  (4 bước pipeline cho UAV & Chim)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import REPO_ROOT, list_signal_files, load_json  # noqa: E402
from algorithm import plot_examples, run_batch  # noqa: E402
from data_generator.advanced import generate_advanced  # noqa: E402
from evaluator import evaluate, validate_dataset  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adv-config", default=str(REPO_ROOT / "configs" / "advanced_generator.json"),
                    help="cấu hình sinh dữ liệu Advanced (mặc định configs/advanced_generator.json)")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_advanced.json"),
                    help="cấu hình thuật toán (configs/stft_baseline.json hoặc configs/stft_advanced.json)")
    ap.add_argument("--tag", default=None,
                    help="tên thư mục kết quả trong artifacts/advanced/<dataset>/<tag> (mặc định theo tên file config)")
    ap.add_argument("--regenerate", action="store_true",
                    help="sinh lại dữ liệu Advanced trước khi chạy")
    a = ap.parse_args(argv)

    adv_cfg_path = Path(a.adv_config)
    if not adv_cfg_path.is_absolute():
        adv_cfg_path = REPO_ROOT / adv_cfg_path
    adv_cfg = load_json(adv_cfg_path)
    dataset_name = str(adv_cfg.get("dataset_name", "rotor_50_150"))

    cfg_path = Path(a.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg_tag = a.tag or cfg_path.stem

    data_dir = REPO_ROOT / "data" / "advanced" / dataset_name
    gt_dir = REPO_ROOT / "data" / "tests" / "advanced" / dataset_name
    out_base = REPO_ROOT / "artifacts" / "advanced" / dataset_name / cfg_tag
    pred_dir = out_base / "predictions"
    eval_dir = out_base / "evaluation"

    has_data = data_dir.exists() and len(list_signal_files(data_dir)) > 0
    if a.regenerate or not has_data:
        print(f"=== [0/4] Sinh dữ liệu Advanced '{dataset_name}' ===")
        rc = generate_advanced.main(["--config", str(adv_cfg_path), "--split", "eval"])
        if rc != 0:
            return rc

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

    print("\n=== [4/4] Vẽ biểu đồ minh họa ===")
    fig_ex = out_base / "fig_examples.png"
    plot_examples.main([
        "--data-dir", str(data_dir),
        "--gt-dir", str(gt_dir),
        "--config", str(cfg_path),
        "--out", str(fig_ex),
    ])

    print("\n" + "=" * 72)
    print(f"HOÀN TẤT THỰC NGHIỆM: dataset='{dataset_name}', config='{cfg_path.name}'")
    print(f"  • Bảng kết quả : {eval_dir / 'results.csv'}")
    print(f"  • Chỉ số tổng  : {eval_dir / 'metrics.json'}")
    print(f"  • Biểu đồ      : {eval_dir / 'confusion_matrix.png'}, roc_auc.png, accuracy_vs_snr.png")
    print(f"  • Minh họa lọc : {fig_ex}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
