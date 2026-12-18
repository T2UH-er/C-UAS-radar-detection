"""
run_batch.py — Chạy run_detection cho mọi file tín hiệu (.npy hoặc .csv) trong 1 thư mục.

    python src/algorithm/run_batch.py --data-dir data/baseline --config configs/stft_baseline.json \
                                      --out-dir artifacts/predictions
    python src/algorithm/run_batch.py --data-dir data/3B/eval --config configs/stft_advanced.json \
                                      --out-dir artifacts/predictions_3B --summary-csv artifacts/predictions_3B/predictions.csv

Mỗi file .npy (complex64 [1, N]) hoặc .csv (3 cột t_s, I, Q) là 1 mẫu;
nếu thư mục có manifest.json hoặc <id>.json thì tự đọc fs từ đó (mặc định 10 kHz, có thể ghi đè --fs).
Mẫu lỗi (mismatch_id, invalid_tensor_shape, ...) được ghi vào <out-dir>/errors.log và bỏ qua.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import (BaselineError, REPO_ROOT, check_stft_params,  # noqa: E402
                                list_signal_files, load_json)
from algorithm.run_detection import run_one  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_baseline.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "predictions"))
    ap.add_argument("--fs", type=float, default=None,
                    help="ghi đè fs [Hz] cho file .npy trần không có manifest.json / .json")
    ap.add_argument("--summary-csv", default=None,
                    help="xuất thêm bảng CSV dự đoán (sample_id, predicted_class, ...) để gửi chấm chéo")
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    check_stft_params(cfg["stft"])
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = list_signal_files(a.data_dir)
    errs = []
    rows = []
    for m in metas:
        try:
            o = run_one(m, cfg, out_dir / f"{m.stem}.json", fs=a.fs)
            rows.append(o)
            print(f"{o['sample_id']}  {o['predicted_class']:7s}  B={o['micro_doppler_bandwidth_hz']:8.1f} Hz")
        except (BaselineError, FileNotFoundError, KeyError, ValueError) as e:
            errs.append(f"{m.name}: {e}")
            print(f"SKIP {m.name}: {e}", file=sys.stderr)
    (out_dir / "errors.log").write_text("\n".join(errs) + ("\n" if errs else ""), encoding="utf-8")
    if a.summary_csv:
        scsv = Path(a.summary_csv)
        scsv.parent.mkdir(parents=True, exist_ok=True)
        with open(scsv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "predicted_class", "confidence_score",
                        "micro_doppler_bandwidth_hz", "estimated_doppler_shift_hz",
                        "estimated_rotor_freq_hz"])
            for o in rows:
                w.writerow([
                    o["sample_id"], o["predicted_class"], o["confidence_score"],
                    o["micro_doppler_bandwidth_hz"], o["estimated_doppler_shift_hz"],
                    "" if o["estimated_rotor_freq_hz"] is None else o["estimated_rotor_freq_hz"],
                ])
    print(f"Done: {len(metas) - len(errs)} OK, {len(errs)} lỗi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
