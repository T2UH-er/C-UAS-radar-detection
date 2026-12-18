# Advanced Data Generator & Experiment Guide (Nhóm 3C — `rotor_50_150`, 100 mẫu `.npy`)

Theo phân công giữa 3 nhóm (3A: Clutter, 3B: 100 điểm phản xạ, **3C: tốc độ quay cánh quạt UAV**), Nhóm 3C mở rộng `rotor_freq_hz` từ dải Baseline `80–130 Hz` (`4,800–7,800 RPM`) sang **`50–150 Hz`** (`3,000–9,000 RPM`, tổng Doppler cực đại `4,939.9 Hz < 5,000 Hz` bám sát trần Nyquist ở `fs = 10 kHz`, `L = 0.12 m`), không thêm clutter và xuất chuẩn **100 mẫu `.npy`** (`complex64`, shape `[1, 10000]`) + `manifest.json` đồng bộ 3 nhóm.

- Cấu hình sinh dữ liệu Advanced: [`configs/advanced_generator.json`](../../../configs/advanced_generator.json)
- Cấu hình thuật toán Advanced: [`configs/stft_advanced.json`](../../../configs/stft_advanced.json) *(tích hợp tối ưu `50–150 Hz`, lọc clutter thích nghi cho nhóm 3A, và lược vạch phổ điều hòa trừ khe trống cho dữ liệu 100 điểm của nhóm 3B)*

---

## Lệnh chạy nhanh (từ thư mục gốc repo)

### 1. Sinh dữ liệu mở rộng `50–150 Hz` (100 mẫu `.npy`)
```powershell
# Sinh tập đánh giá eval (100 mẫu .npy: 50 uav + 50 bird + manifest.json) → data/advanced/rotor_50_150/
python src/data_generator/advanced/generate_advanced.py --split eval

# (Tùy chọn) Sinh tập train riêng (100 mẫu, gitignored) để hiệu chỉnh ngưỡng T0
python src/data_generator/advanced/generate_advanced.py --split train

# (Tùy chọn) Xuất dạng CSV hoặc ghi đè dải f_rot / số mẫu / seed
python src/data_generator/advanced/generate_advanced.py --split eval --format csv
python src/data_generator/advanced/generate_advanced.py --split eval --rotor-freq-min 50 --rotor-freq-max 150 --n-per-class 50 --seed 3401
```

### 2. Chạy so sánh Trước vs. Sau trên 100 mẫu `.npy` (trọn gói 1 lệnh)
```powershell
# Trước nâng cấp (configs/stft_baseline.json → Acc 99.0%, MAE f_rot = 4.686 Hz)
python src/evaluator/run_advanced_experiment.py --config configs/stft_baseline.json

# Sau nâng cấp (configs/stft_advanced.json → Acc 100.0%, MAE f_rot = 0.030 Hz)
python src/evaluator/run_advanced_experiment.py --config configs/stft_advanced.json
```

### 3. Xuất gói Challenge Data của Nhóm 3C (gồm đủ `eval/` + `dap_an/`, đồng bộ cấu trúc 3B)
```powershell
python src/data_generator/advanced/generate_advanced.py --split eval --export-challenge artifacts/challenge_Team-3C
```
Kết quả tại `artifacts/challenge_Team-3C/`:
- `eval/`: `100` file `STR_20261215_401..500.npy` + `manifest.json` + `README.md` (**không chứa đáp án**, gửi nhóm khác chạy).
- `dap_an/`: `dap_an.csv` (`filename,label_goc`) + `thong_so_that.csv` (11 cột) + `gt/` (`100` file `*_gt.json`) + `README.md`.

### 4. Chạy test chéo trên Challenge Data của nhóm 3B & 3A
```powershell
# Nhóm 3B (100 mẫu .npy + manifest.json → đạt 97.0%, 50/50 chim đúng, MAE f_rot = 0.144 Hz)
python src/algorithm/run_batch.py --data-dir ..\3B\eval --config configs/stft_advanced.json `
       --out-dir artifacts/predictions_3B --summary-csv artifacts/predictions_3B/predictions_3B.csv

# Nhóm 3A (file structured .npy đóng gói 100 mẫu clutter AR(1) → đạt 100.0%, MAE f_rot = 0.339 Hz)
python src/algorithm/run_batch.py --data-dir ..\advanced_dataset\advanced_dataset.npy --config configs/stft_advanced.json `
       --out-dir artifacts/predictions_3A --summary-csv artifacts/predictions_3A/predictions.csv --submission-only
```
