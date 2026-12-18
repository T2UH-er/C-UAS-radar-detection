# Evaluator and validator

| File | Vai trò |
|---|---|
| `evaluate.py` | Tính metrics + `results.csv` (`filename, label_goc, label_du_doan`) + ROC–AUC (`roc_curve.csv`, `roc_auc.png`) + `confusion_matrix.png`, `accuracy_vs_snr.png` |
| `validate_dataset.py` | Kiểm tra 4 điều kiện hợp lệ cho cả thư mục dữ liệu (`.npy` hoặc `.csv`) |
| `run_advanced_experiment.py` | Chạy trọn gói 1 lệnh cho tập Advanced (`tự sinh data → validate → run_batch → evaluate → plot_examples`) |
| `../common/cuas_common.py › validate_sample() / load_sample()` | Logic kiểm tra & đọc tín hiệu dùng chung (`.npy`, `.csv`, `.json`, `manifest.json`) |

## Chỉ số đánh giá (Metrics)

| Metric | Công thức | Đơn vị |
|---|---|---|
| Accuracy | $\sum \text{đúng} / N$ | % |
| Precision $P_c$, Recall $R_c$, $F_1$ | Tính cho từng lớp `uav`, `bird`, `clutter` | 0–1 |
| Confusion matrix | Ma trận `3×3` (`uav / bird / clutter`), hàng = thật, cột = dự đoán | – |
| MAE / RMSE `rotor_freq` | Sai số trên các mẫu UAV có ước lượng `f_rot` | Hz |
| `Time_avg` | Trung bình `processing_time_ms` | ms |
| ROC–AUC | Quét ngưỡng `T0` trên `micro_doppler_bandwidth_hz` (`uav` = dương, `bird` = âm) | 0–1 |

## 4 điều kiện hợp lệ → mã lỗi Baseline

Mỗi mẫu gồm 1 file tín hiệu (`<sample_id>.npy` hoặc `<sample_id>.csv`) + nhãn thật `<sample_id>_gt.json`. Nếu cạnh file tín hiệu có `<sample_id>.json` metadata thì kiểm tra thêm toàn bộ trường khai báo; nếu thư mục `.npy` có `manifest.json` thì tự đọc `fs_hz`.

| Điều kiện | Mã lỗi |
|---|---|
| `sample_id` khớp tên file tín hiệu / `.json` / `_gt.json`; `tensor_file` khớp | `mismatch_id` |
| Đuôi `.npy` (`[1, N]`, `[N]`, `[2, N]`, `[N, 2]`, `≥ 128` mẫu) hoặc `.csv` (3 cột `t_s,I,Q`, `≥ 128` dòng); khớp shape/dtype nếu có `.json` | `invalid_tensor_shape` |
| Không chứa ô trống, chữ, `NaN`, `Inf` hoặc file hỏng | `corrupted_data_nan` |
| `fs > 0`, `t_s` tăng (với `.csv`), `snr_db ∈ [-10, 30]` dB, `STFT = Hann/128/96/256/32` | `out_of_range_parameter` |
| Thiếu file đầu vào / thiếu file tín hiệu trỏ bởi `.json` | `missing_file` (exit 2) |

## Kết quả kiểm chứng thực tế

| Bộ dữ liệu | Cấu hình | Hợp lệ | Accuracy | `uav` P/R/F1 | `bird` P/R/F1 | MAE / RMSE `f_rot` | `ROC–AUC` (theo `B`) | `Time_avg` |
|---|---|---:|---:|---|---|---|---:|---:|
| **Baseline v1.0** (`20` mẫu `.csv`) | `stft_baseline.json` | `20/20` | **100.0%** | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` | `0.034 / 0.039 Hz` | `1.000` | `~42 ms` |
| **Baseline v1.0** (`20` mẫu `.csv`) | `stft_advanced.json` | `20/20` | **100.0%** | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` | `0.028 / 0.036 Hz` | `1.000` | `~17 ms` |
| **3C `rotor_50_150`** (`100` mẫu `.npy`) | `stft_baseline.json` | `100/100` | `99.0%` | `1.00 / 0.98 / 0.99` | `0.98 / 1.00 / 0.99` | `4.686 / 32.586 Hz` | `0.990` | `~41 ms` |
| **3C `rotor_50_150`** (`100` mẫu `.npy`) | `stft_advanced.json` | `100/100` | **100.0%** | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` | **`0.031 / 0.037 Hz`** | **`1.000`** | `~49 ms` |
| **3B `hard_100pts`** (`100` mẫu `.npy`, đáp án thật 3B) | `stft_advanced.json` | `100/100` | **`97.0%`** | `1.00 / 0.94 / 0.97` | `0.94 / 1.00 / 0.97` | **`0.144 / 0.176 Hz`** (`n=47`) | `0.917` | `~21 ms` |
| **3A `advanced_dataset`** (`100` mẫu clutter AR(1), đáp án thật 3A) | `stft_advanced.json` | `100/100` | **`100.0%`** | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` | **`0.339 / 2.163 Hz`** (`n=50`) | — | `~20 ms` |

*(Ghi chú: với bộ `hard_100pts` của nhóm 3B và bộ clutter AR(1) của nhóm 3A, đặc trưng băng thông STFT `B` đơn lẻ bị co hẹp hoặc phình to do đuôi clutter; nhờ dùng đặc trưng lược vạch phổ điều hòa `harmonic_gap_comb_score()` với `harmonic_primary = true`, độ chính xác thực tế đạt **`97.0%`** trên 3B và **`100.0%`** trên 3A — tổng hợp **`317/320` (`99.1%`)** trên cả 4 bộ dữ liệu.)*
