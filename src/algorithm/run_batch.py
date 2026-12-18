"""
run_batch.py — Chạy run_detection cho mọi file tín hiệu (.npy hoặc .csv) trong 1 thư mục,
hoặc cho 1 file .npy đóng gói dạng structured array (như advanced_dataset.npy của nhóm 3A).

    python src/algorithm/run_batch.py --data-dir data/baseline --config configs/stft_baseline.json \
                                      --out-dir artifacts/predictions
    python src/algorithm/run_batch.py --data-dir data/3B/eval --config configs/stft_advanced.json \
                                      --out-dir artifacts/predictions_3B --summary-csv artifacts/predictions_3B/predictions_3B.csv
    python src/algorithm/run_batch.py --data-dir ../advanced_dataset/advanced_dataset.npy --config configs/stft_advanced.json \
                                      --out-dir artifacts/predictions_3A --summary-csv artifacts/predictions_3A/predictions.csv

Mỗi file .npy (complex64 [1, N]) hoặc .csv (3 cột t_s, I, Q) là 1 mẫu;
nếu thư mục có manifest.json hoặc <id>.json thì tự đọc fs từ đó (mặc định 10 kHz, có thể ghi đè --fs).
Nếu --data-dir trỏ tới file .npy structured chứa ('signals', 'sample_ids', 'fs_hz'), script tự duyệt toàn bộ mẫu bên trong.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import (BaselineError, REPO_ROOT, check_stft_params,  # noqa: E402
                                list_signal_files, load_json, save_json)
from algorithm.cuas_detector import detect  # noqa: E402
from algorithm.run_detection import run_one  # noqa: E402


def _run_packed_npy(npy_path: Path, cfg: dict, out_dir: Path, fs_override: float | None):
    """Chạy trên file structured .npy (signals [M, N], sample_ids [M], fs_hz) như bộ nhóm 3A."""
    data = np.load(npy_path, allow_pickle=False)
    signals = data["signals"]
    sample_ids = data["sample_ids"]
    fs = float(fs_override) if fs_override is not None else float(data["fs_hz"])
    rows, errs = [], []
    for sid_raw, x in zip(sample_ids, signals):
        sid = str(sid_raw)
        try:
            t0 = time.perf_counter()
            r = detect(x, fs, cfg)
            dt_ms = (time.perf_counter() - t0) * 1e3
            out = {
                "sample_id": sid,
                "predicted_class": r["predicted_class"],
                "confidence_score": round(r["confidence_score"], 4),
                "estimated_doppler_shift_hz": round(r["f_body_hz"], 2),
                "estimated_rotor_freq_hz": None if r["rotor_freq_hz"] is None else round(r["rotor_freq_hz"], 2),
                "processing_time_ms": round(dt_ms, 2),
                "micro_doppler_bandwidth_hz": round(r["bandwidth_hz"], 1),
                "threshold_T0_hz": cfg["detector"]["T0_hz"],
            }
            if r.get("harmonic_welch_score") is not None:
                out["harmonic_welch_score"] = round(r["harmonic_welch_score"], 2)
            if r.get("harmonic_fft_score") is not None:
                out["harmonic_fft_score"] = round(r["harmonic_fft_score"], 2)
            save_json(out, out_dir / f"{sid}.json")
            rows.append(out)
            print(f"{sid}  {out['predicted_class']:7s}  B={out['micro_doppler_bandwidth_hz']:8.1f} Hz")
        except (BaselineError, KeyError, ValueError) as e:
            errs.append(f"{sid}: {e}")
            print(f"SKIP {sid}: {e}", file=sys.stderr)
    return rows, errs, len(sample_ids)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_baseline.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "predictions"))
    ap.add_argument("--fs", type=float, default=None,
                    help="ghi đè fs [Hz] cho file .npy trần không có manifest.json / .json")
    ap.add_argument("--summary-csv", default=None,
                    help="xuất thêm bảng CSV dự đoán (2 cột đầu: sample_id, predicted_class, tương thích nộp chấm chéo)")
    ap.add_argument("--submission-only", action="store_true",
                    help="chỉ ghi đúng 2 cột sample_id,predicted_class vào --summary-csv (đúng chuẩn nộp nhóm 3A)")
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    check_stft_params(cfg["stft"])
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(a.data_dir)
    if src_path.is_file() and src_path.suffix.lower() == ".npy":
        rows, errs, total = _run_packed_npy(src_path, cfg, out_dir, a.fs)
    else:
        metas = list_signal_files(src_path)
        total = len(metas)
        errs, rows = [], []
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
            if a.submission_only:
                w.writerow(["sample_id", "predicted_class"])
                for o in rows:
                    w.writerow([o["sample_id"], o["predicted_class"]])
            else:
                w.writerow(["sample_id", "predicted_class", "confidence_score",
                            "micro_doppler_bandwidth_hz", "estimated_doppler_shift_hz",
                            "estimated_rotor_freq_hz"])
                for o in rows:
                    w.writerow([
                        o["sample_id"], o["predicted_class"], o["confidence_score"],
                        o["micro_doppler_bandwidth_hz"], o["estimated_doppler_shift_hz"],
                        "" if o["estimated_rotor_freq_hz"] is None else o["estimated_rotor_freq_hz"],
                    ])
    print(f"Done: {total - len(errs)} OK, {len(errs)} lỗi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
