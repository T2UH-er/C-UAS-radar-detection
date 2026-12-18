"""
validate_dataset.py — Kiểm tra 4 điều kiện hợp lệ cho cả thư mục dữ liệu (mỗi file .csv = 1 mẫu,
file .json cùng tên nếu có thì kiểm tra thêm).

    python src/evaluator/validate_dataset.py --data-dir data/baseline --gt-dir data/tests
Exit 0 nếu mọi mẫu hợp lệ, 1 nếu có mẫu lỗi.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import REPO_ROOT, BaselineError, list_signal_files, load_sample  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "tests"))
    a = ap.parse_args(argv)
    bad = 0
    metas = list_signal_files(a.data_dir)
    for m in metas:
        try:
            load_sample(m, Path(a.gt_dir) / f"{m.stem}_gt.json")
        except (BaselineError, FileNotFoundError) as e:
            bad += 1
            print(f"FAIL {m.name}: {e}")
    print(f"{len(metas) - bad}/{len(metas)} mẫu hợp lệ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
