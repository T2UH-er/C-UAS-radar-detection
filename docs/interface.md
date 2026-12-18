# Interface specification — v1.1 (Nhóm 3C, tương thích Baseline v1.0 & Challenge `.npy`)

## 1. Problem definition

Radar **CW** (`fc = 5.8 GHz`, `fs = 10 kHz`, I/Q phức, dải Doppler `±5 kHz`) quan sát mục tiêu bay trong cửa sổ `T = 1.0 s` (`10 000` mẫu). Từ tín hiệu I/Q, phân loại **UAV 4 cánh (`uav`)**, **Chim (`bird`)**, hoặc **nhiễu địa vật (`clutter`)** khi bật phòng thủ clutter trong `configs/stft_advanced.json`.

## 2. Input data (hỗ trợ song song `.npy` và `.csv`)

| Thành phần | Đường dẫn | Nội dung |
|---|---|---|
| **Measured (`.npy` — chuẩn Challenge 100 mẫu)** | `data/advanced/rotor_50_150/<sample_id>.npy`<br>`data/3B/eval/<sample_id>.npy` | Mảng NumPy `complex64`, shape `[1, 10000]` = `I + jQ` (tuyến tính). Code cũng tự nhận shape `[N]`, `[2, N]`, `[N, 2]`. Tần số lấy mẫu `fs` tự đọc từ `manifest.json` cùng thư mục (mặc định `10 kHz`, ghi đè được bằng `--fs`). |
| **Manifest công khai (tùy chọn cho `.npy`)** | `<data_dir>/manifest.json` | Ghi `dataset`, `team`, `format`, `dtype`, `shape`, `fs_hz`, `fc_hz`, `duration_s`, `n_samples`, `sample_ids` (**không chứa nhãn**), đồng bộ schema giữa nhóm 3B & 3C. |
| **Measured (`.csv` — chuẩn Baseline v1.0)** | `data/baseline/<sample_id>.csv` | 3 cột `t_s, I, Q`, `10 000` dòng (`fs` tự đo từ cột `t_s`), đọc thành `complex64 [1, N]`. |
| **Metadata từng mẫu (tùy chọn)** | `<data_dir>/<sample_id>.json` | Sinh thêm khi chạy generator với `--json`; nếu tồn tại sẽ dùng để kiểm tra đủ 4 điều kiện Baseline. |
| **Ground truth (chỉ evaluator đọc)** | `data/tests/<sample_id>_gt.json`<br>`data/tests/advanced/rotor_50_150/<sample_id>_gt.json` | `sample_id`, `class`, `num_rotors`, `rotor_freq`, `flapping_freq`, `motion_state`, `radial_velocity`, `true_body_doppler_hz`, `n_scatter_points`, `snr_db`, `range`, `azimuth`, `elevation` (chim thêm `flap_amplitude_deg`, `wing_length_m`). |

- `sample_id` có dạng `STR_YYYYMMDD_XXX`; `radial_velocity > 0` nghĩa là tiến lại gần radar (Doppler dương).
- Mã lỗi chuẩn Baseline (`BaselineError`, exit code `3`): `mismatch_id`, `invalid_tensor_shape`, `corrupted_data_nan`, `out_of_range_parameter`; thiếu tệp trả exit code `2`.

## 3. Algorithm output (`artifacts/predictions/<sample_id>.json`)

| Field | Type | Unit | Description |
|---|---|---|---|
| `sample_id` | str | – | trùng đầu vào |
| `predicted_class` | str | `uav` / `bird` / `clutter` | nhãn dự đoán |
| `confidence_score` | float | 0–1 | độ tin cậy (`0.5` = đúng ngưỡng quyết định) |
| `estimated_doppler_shift_hz` | float | Hz | Doppler thân mục tiêu |
| `estimated_rotor_freq_hz` | float / null | Hz | `f_rot` của UAV; `null` nếu `bird` hoặc `clutter` |
| `processing_time_ms` | float | ms | thời gian xử lý 1 mẫu |
| `micro_doppler_bandwidth_hz`, `threshold_T0_hz` | float | Hz | trường phụ phục vụ phân tích & ROC–AUC |
| `harmonic_welch_score`, `harmonic_fft_score` | float *(khi dùng `stft_advanced.json`)* | dB | điểm lược vạch phổ điều hòa trừ khe trống |

Đầu ra tổng hợp:
- `results.csv` (từ `evaluate.py`): 3 cột `filename, label_goc, label_du_doan`.
- `predictions_*.csv` (từ `run_batch.py --summary-csv`): bảng dự đoán tổng hợp cho tập thách đấu chưa có đáp án.

## 4. Program entry point

```bash
# Chạy 1 mẫu đơn lẻ (nhận thẳng .npy, .csv hoặc .json; thêm --fs nếu .npy không có manifest.json)
python src/algorithm/run_detection.py --input data/advanced/rotor_50_150/STR_20261215_401.npy \
       --config configs/stft_advanced.json --output artifacts/predictions/STR_20261215_401.json

# Chạy hàng loạt thư mục Challenge của nhóm khác
python src/algorithm/run_batch.py --data-dir data/3B/eval --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3B --summary-csv artifacts/predictions_3B/predictions_3B.csv
```

Exit code: `0` thành công · `2` thiếu tệp · `3` sai định dạng / tham số.

## 5. Versioning and compatibility

- **v1.1 (2026-12-18):** Mở rộng đọc/ghi song song `.npy` (`complex64 [1, 10000]` + `manifest.json`) lẫn `.csv` (`t_s, I, Q`); nâng tập Advanced 3C lên `100` mẫu `.npy`; thêm cờ `--fs` và `--summary-csv`; đổi tên cấu hình Baseline thành `configs/stft_baseline.json`; bổ sung trường chẩn đoán `harmonic_welch_score`, `harmonic_fft_score`.
- **v1.0 (2026-12-09):** Chốt `fs = 10 kHz`, `fc = 5.8 GHz`, STFT cố định (`Hanning / 128 / 96 / 32 / 256`), bổ sung ROC–AUC vào evaluator.
- **Chính sách tương thích ngược:** Khối `stft` (`Hann/128/96/32/256`) và toàn bộ trường đầu ra bắt buộc của Baseline v1.0 giữ nguyên 100%; các tính năng nâng cao chỉ kích hoạt khi dùng `configs/stft_advanced.json`.
