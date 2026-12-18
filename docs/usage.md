# Usage instructions

## 1. Installation

```bash
python -m pip install -r requirements.txt      # numpy, scipy, matplotlib (Python ≥ 3.10)
```
Đã kiểm thử sạch trên Windows PowerShell với Python 3.13 (`numpy`, `scipy`, `matplotlib`).

## 2. Baseline v1.0 (`.csv`, 20 mẫu đánh giá)

```bash
python src/data_generator/baseline/generate_baseline.py --split eval    # data/baseline + data/tests (20 mẫu .csv)
python src/data_generator/baseline/generate_baseline.py --split train   # data/train (100 mẫu, dò T0, gitignored)
python src/evaluator/validate_dataset.py                                # kiểm tra 4 điều kiện hợp lệ
python src/algorithm/calibrate_threshold.py                             # tìm T0 → configs/stft_baseline.json
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.csv \
       --config configs/stft_baseline.json --output artifacts/predictions/STR_20261208_001.json
python src/algorithm/run_batch.py                                       # chạy cả thư mục Baseline
python src/evaluator/evaluate.py                                        # → artifacts/evaluation/
python src/algorithm/plot_examples.py                                   # hình 4 bước pipeline
python src/data_generator/baseline/plot_dataset_overview.py             # hình tổng quan 20 mẫu
```
Hoặc chạy tất cả Baseline trong 1 lệnh (Git Bash / Linux): `./run_all.sh`.

## 3. Advanced Nhóm 3C (`rotor_50_150`, 100 mẫu `.npy` + `manifest.json`)

```bash
# Sinh 100 mẫu .npy + xuất gói Challenge đầy đủ (eval/ + dap_an/)
python src/data_generator/advanced/generate_advanced.py --split eval --export-challenge artifacts/challenge_Team-3C

# Chạy trọn gói 1 lệnh so sánh Trước vs. Sau trên đủ 100 mẫu .npy
python src/evaluator/run_advanced_experiment.py --config configs/stft_baseline.json   # → stft_baseline/ (99.0%, MAE 4.69 Hz)
python src/evaluator/run_advanced_experiment.py --config configs/stft_advanced.json   # → stft_advanced/ (100.0%, MAE 0.030 Hz)
```

## 4. Chạy test chéo trên dữ liệu Challenge của các nhóm khác (3B, 3A)

```bash
# Nhóm 3B (100 mẫu .npy, tự đọc fs = 10 kHz từ manifest.json)
python src/algorithm/run_batch.py --data-dir ../3B/eval --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3B --summary-csv artifacts/predictions_3B/predictions_3B.csv

# Chấm điểm khi có thư mục đáp án gt/
python src/evaluator/evaluate.py --data-dir ../3B/eval --gt-dir ../Team-3B_hard_100pts_dap_an/gt \
       --pred-dir artifacts/predictions_3B --out-dir artifacts/evaluation_3B

# Nhóm 3A (file structured .npy đóng gói 100 mẫu, xuất chuẩn 2 cột sample_id,predicted_class)
python src/algorithm/run_batch.py --data-dir ../advanced_dataset/advanced_dataset.npy --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3A --summary-csv artifacts/predictions_3A/predictions.csv --submission-only

# Hoặc thư mục .npy lẻ không có manifest.json (truyền rõ --fs):
python src/algorithm/run_batch.py --data-dir data/3A/eval --fs 10000 --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3A --summary-csv artifacts/predictions_3A/predictions.csv
```
