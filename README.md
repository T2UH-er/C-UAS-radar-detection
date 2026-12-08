# C-UAS-radar-detection
Group 3C - DSP project

## Tổng quan
Hệ thống phát hiện và phân loại **Drone (`uav`)** vs **Chim (`bird`)** bằng tín hiệu **Radar Continuous Wave (CW) Doppler** sử dụng **thuần Xử lý Tín hiệu Số (DSP)** theo chuẩn `Agreement.xlsx`:
- Radar CW: $f_c = 5.8\text{ GHz}$, $f_s = 10\text{ kHz}$, cửa sổ $T = 1.0\text{ s}$ ($10,000$ mẫu I/Q phức `complex64`), nhiễu Gauss, không thêm clutter.
- Quy trình DSP: `STFT (Hanning, 128, 75%, hop=32, nfft=256)` $\rightarrow$ `Micro-Doppler` $\rightarrow$ `Tính Bandwidth` $\rightarrow$ `So sánh ngưỡng T0` (`< T0: bird`, `>= T0: uav`).

## Cấu trúc thư mục
- `configs/`: File cấu hình `stft_hanning_128.json`
- `docs/`: Tài liệu mô hình vật lý, chuẩn dữ liệu & hướng dẫn sử dụng
- `src/data_generator/`: Mô phỏng CW Doppler & sinh tập `baseline` / `advanced`
- `src/algorithm/`: Thuật toán đo Micro-Doppler Bandwidth, `calibrate_threshold.py` dò `T0`, CLI `run_detection.py`
- `src/evaluator/`: `validator.py` kiểm tra hợp lệ & `evaluate.py` chấm điểm + xuất CSV 3 cột
- `data/`: `baseline/` (`10 uav + 10 bird`), `advanced/` (`10 uav + 10 bird`), `tests/` (`*_gt.json`)
- `artifacts/`: Biểu đồ kết quả, `predictions_3col.csv`, `evaluation_summary.json`
- `reports/` & `logs/`: Báo cáo kỹ thuật & nhật ký công việc

## Lệnh chạy nhanh (từ thư mục gốc `C-UAS-radar-detection/`)
```powershell
python src/data_generator/generate_baseline.py
python src/data_generator/generate_advanced.py
python src/algorithm/calibrate_threshold.py
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.json --config configs/stft_hanning_128.json --output artifacts/cli_sample_pred.json --verbose
python src/evaluator/evaluate.py
```
