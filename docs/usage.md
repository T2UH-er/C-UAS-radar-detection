# Usage instructions

## Installation

```bash
python -m pip install -r requirements.txt      # numpy, scipy, matplotlib (Python ≥ 3.10)
```

## Data generation

```bash
python src/data_generator/baseline/generate_baseline.py --split eval    # data/baseline + data/tests
python src/data_generator/baseline/generate_baseline.py --split train   # data/train (dò T0)
python src/evaluator/validate_dataset.py                                # kiểm tra 4 điều kiện hợp lệ
python src/data_generator/baseline/plot_dataset_overview.py             # hình tổng quan 20 mẫu
```
Mỗi mẫu là 1 file CSV (3 cột t_s, I, Q, 10 000 dòng ở fs = 10 kHz, ≈ 330 KB) — đưa thẳng vào thuật toán; nhãn thật + SNR ở `data/tests/<id>_gt.json`.
Mặc định không sinh file metadata `.json` (thêm `--json` nếu cần gói dữ liệu gốc của Baseline). Tập đánh giá 20 mẫu
(`data/baseline` + `data/tests`, ≈ 6.5 MB) đã commit sẵn; tập train 100 mẫu (≈ 33 MB) không commit, tạo lại
bằng lệnh trên. Cả 2 tập tái lập đúng từng byte nhờ seed (eval 2026, train 1125).

Đã chạy thử với Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11 (`./run_all.sh` ≈ 25 giây).

## Running the algorithm

```bash
python src/algorithm/calibrate_threshold.py      # tìm T0 trên data/train, ghi vào configs/stft_hanning_128.json
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.csv \
       --config configs/stft_hanning_128.json --output artifacts/predictions/STR_20261208_001.json
python src/algorithm/run_batch.py                # chạy cả thư mục
python src/algorithm/run_batch.py --data-dir <thư mục CSV nhóm khác> --out-dir artifacts/predictions_nhom_khac
python src/algorithm/plot_examples.py            # hình từng bước pipeline
```

## Evaluation

```bash
python src/evaluator/evaluate.py                 # → artifacts/evaluation/ (metrics, results.csv, ROC–AUC)
```
Hoặc chạy tất cả: `./run_all.sh`.
