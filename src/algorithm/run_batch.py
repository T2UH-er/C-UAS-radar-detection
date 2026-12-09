"""
run_batch.py — Chạy run_detection cho mọi file tín hiệu .csv trong 1 thư mục.

    python src/algorithm/run_batch.py --data-dir data/baseline --config configs/stft_hanning_128.json \
                                      --out-dir artifacts/predictions

Mỗi file .csv (3 cột t_s, I, Q) là 1 mẫu; file .json cùng tên nếu có thì dùng thêm để kiểm tra.
Muốn chạy mẫu của nhóm khác: chép các file .csv của họ vào 1 thư mục rồi --data-dir <thư mục đó>.
Mẫu lỗi (mismatch_id, invalid_tensor_shape, ...) được ghi vào <out-dir>/errors.log và bỏ qua.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import BaselineError, REPO_ROOT, check_stft_params, list_signal_csvs, load_json  # noqa: E402
from algorithm.run_detection import run_one  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_hanning_128.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "predictions"))
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    check_stft_params(cfg["stft"])
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = list_signal_csvs(a.data_dir)
    errs = []
    for m in metas:
        try:
            o = run_one(m, cfg, out_dir / f"{m.stem}.json")
            print(f"{o['sample_id']}  {o['predicted_class']:4s}  B={o['micro_doppler_bandwidth_hz']:8.1f} Hz")
        except (BaselineError, FileNotFoundError, KeyError, ValueError) as e:
            errs.append(f"{m.name}: {e}")
            print(f"SKIP {m.name}: {e}", file=sys.stderr)
    (out_dir / "errors.log").write_text("\n".join(errs) + ("\n" if errs else ""), encoding="utf-8")
    print(f"Done: {len(metas) - len(errs)} OK, {len(errs)} lỗi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
