# Interface specification — v1.0 (Baseline chung 3 nhóm)

## 1. Problem definition

Radar **CW** (fc = 5.8 GHz, fs = 10 kHz — Baseline.xlsx ghi 100 kHz, nhóm 3C đổi ngày 2026-12-09) quan sát
1 mục tiêu bay thẳng đều. Từ tín hiệu I/Q,
phân loại **UAV 4 cánh** hay **chim** dựa trên **bandwidth micro-Doppler**:
`STFT → micro-Doppler → B → B > T0 ? uav : bird`. Lớp `clutter` có trong schema nhưng
Baseline đặt clutter = 0 nên tập dữ liệu không có mẫu clutter.

## 2. Input data (gói dữ liệu)

| Thành phần | Đường dẫn | Nội dung |
|---|---|---|
| Measured | `data/baseline/<sample_id>.csv` | **Đầu vào chính, đưa thẳng vào thuật toán.** 3 cột `t_s, I, Q`, N = fs·duration dòng (10 000 dòng = 1 s ở fs = 10 kHz). Code đọc thành tensor `complex64` shape `[1, N]` = I + jQ; sample_id = tên file, fs = đo từ cột `t_s` |
| Metadata (tùy chọn, mặc định không sinh) | `data/baseline/<sample_id>.json` | Chỉ sinh khi chạy generator với `--json` (gói dữ liệu gốc của Baseline). Có thì thuật toán dùng thêm để kiểm tra (fs, SNR, STFT, shape). sample_id, version, timestamp, fs, stft_params, tensor_file (→ file .csv), tensor_shape `[1, N]`, dtype `complex64`, tensor_format, scale (`linear`), radar_type (`CW`), range, azimuth, elevation, radial_velocity, snr_db, clutter_level (`none` vì clutter = 0), fc (GHz) |
| Ground truth | `data/tests/<sample_id>_gt.json` | class, num_rotors, rotor_freq, flapping_freq, motion_state, radial_velocity, true_body_doppler_hz, n_scatter_points, snr_db, range, azimuth, elevation; chim thêm flap_amplitude_deg, wing_length_m |

`sample_id` = `STR_YYYYMMDD_XXX`. Nhãn (class, rotor_freq, ...) chỉ nằm trong file GT để thuật
toán không đọc được nhãn. `radial_velocity` > 0 nghĩa là **tiến lại gần** radar (Doppler dương).

File CSV tín hiệu (3 dòng đầu của `STR_20261208_001.csv`):
```text
t_s,I,Q
0.000000,1.74486053,-0.56307745
0.000100,2.00453234,-0.080437623
```
- Ghi với 9 chữ số có nghĩa → đọc lại ra đúng từng bit float32.
- **Mẫu của nhóm khác:** chỉ cần file CSV 3 cột `t_s, I, Q` (fs = 10 kHz như dữ liệu nhóm 3C), không cần `.json`.
  Chép các file vào 1 thư mục rồi chạy `run_batch.py --data-dir <thư mục>`. Tiêu đề không phân biệt hoa/thường,
  chịu được BOM khi lưu từ Excel. fs khác 10 kHz (vd 100 kHz theo Baseline.xlsx) vẫn chạy nhưng in cảnh báo:
  T0 được dò ở 10 kHz (ghi ở `detector.T0_fs_hz`), đổi fs thì độ rộng bin và sàn nhiễu đổi theo.
- Nếu cạnh file CSV có `.json` cùng tên thì `tensor_file` trong đó phải trỏ đúng file CSV này (sai → `mismatch_id`).
  Khi `--input` là `.json`, file `.csv` được tìm cạnh file `.json`; không thấy thì báo thiếu tệp (exit 2),
  không dò sang thư mục khác của repo.
- Lỗi định dạng CSV → mã lỗi Baseline: không phải `.csv`/`.json`, sai dòng tiêu đề, cả file ≠ 3 cột, < 128 dòng,
  số dòng ≠ khai báo trong `.json` → `invalid_tensor_shape`; một dòng thiếu ô, ô trống, chữ, NaN, Inf
  → `corrupted_data_nan`; `t_s` không tăng, fs trong `.json` không khớp bước `t_s` (±1 %), SNR/STFT trong `.json`
  ngoài chuẩn → `out_of_range_parameter`.

## 3. Algorithm output (`artifacts/predictions/<sample_id>.json`)

| Field | Type | Unit | Description |
|---|---|---|---|
| `sample_id` | str | – | trùng đầu vào |
| `predicted_class` | str | uav/bird/clutter | nhãn dự đoán |
| `confidence_score` | float | 0–1 | `1/(1+exp(-|B−T0|/(0.1·T0)))` (heuristic, 0.5 = đúng ngưỡng) |
| `estimated_doppler_shift_hz` | float | Hz | Doppler thân |
| `estimated_rotor_freq_hz` | float/null | Hz | f_rot = khoảng cách vạch phổ micro-Doppler / N_b; null nếu dự đoán bird |
| `processing_time_ms` | float | ms | thời gian xử lý 1 mẫu |
| `micro_doppler_bandwidth_hz`, `threshold_T0_hz` | float | Hz | trường phụ để phân tích |

Đầu ra tổng hợp: `artifacts/evaluation/results.csv` — 3 cột `filename, label_goc, label_du_doan`;
`artifacts/evaluation/roc_curve.csv` + `roc_auc.png` — ROC–AUC khi quét ngưỡng T0 (điểm số = `micro_doppler_bandwidth_hz`).

## 4. Program entry point

```text
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.csv \
       --config configs/stft_hanning_128.json --output artifacts/predictions/STR_20261208_001.json
```
`--input` nhận thẳng file `.csv`; vẫn nhận file `.json` như lệnh gốc của Baseline (`--input <input_json>`).
Exit code: 0 thành công · 2 thiếu tệp · 3 sai định dạng/tham số (mã lỗi Baseline in ra stderr:
`mismatch_id`, `invalid_tensor_shape`, `corrupted_data_nan`, `out_of_range_parameter`).

## 5. Versioning and compatibility

- Interface version: v1.0
- Latest change: 2026-12-09 — fs đổi 100 kHz → 10 kHz (sinh lại dữ liệu, dò lại T0 = 2246.1 Hz, bước ước lượng
  f_rot đổi sang đo khoảng cách vạch phổ), evaluator thêm ROC–AUC.
- 2026-12-08 — `--input` nhận thẳng file CSV (t_s, I, Q), `.json` thành tùy chọn; tín hiệu đổi từ
  .npy sang CSV, bộ đánh giá 20 mẫu đưa lên git;
  code theo Baseline.xlsx v1.0 + phần bổ sung 3 nhóm chốt cùng ngày, fc = 5.8 GHz.
- Lưu ý tương thích: sheet Interface_Va_CLI của Baseline ghi Measured Data là `.npy / .npz / .h5`, còn sheet
  Baseline_Data_Model (dòng 6, `tensor_file`) cho phép cả `csv`. Nhóm 3C dùng CSV và nhận thẳng file CSV → cần
  3 nhóm thống nhất 1 dạng CSV chung (3 cột `t_s, I, Q`, cùng 1 fs: nhóm 3C dùng 10 kHz, Baseline.xlsx ghi 100 kHz)
  trước khi trao đổi dữ liệu.
  Bộ dữ liệu của nhóm 3C không kèm file metadata `.json`; nhóm nào vẫn chạy `--input <json>` thì sinh lại bằng
  `generate_baseline.py --json`.
- Backward-compatibility policy: STFT (Hann/128/96/256/32, tính theo số mẫu → ở 10 kHz cửa sổ 12.8 ms, bin 39.06 Hz)
  là cố định; mọi thay đổi phải được 3 nhóm thống nhất.
