#!/usr/bin/env bash
# Chạy toàn bộ pipeline Baseline v1.0 (fs = 10 kHz) từ đầu (≈ 25 giây).
set -euo pipefail
cd "$(dirname "$0")"
python src/data_generator/baseline/generate_baseline.py --split train   # tập dò ngưỡng
python src/data_generator/baseline/generate_baseline.py --split eval    # tập đánh giá
python src/evaluator/validate_dataset.py                                # 4 điều kiện hợp lệ
python src/algorithm/calibrate_threshold.py                             # tìm T0 → configs/
python src/algorithm/run_batch.py                                       # dự đoán → artifacts/predictions
python src/evaluator/evaluate.py                                        # metrics + results.csv
python src/algorithm/plot_examples.py                                   # hình minh họa
python src/data_generator/baseline/plot_dataset_overview.py             # hình tổng quan 20 mẫu
