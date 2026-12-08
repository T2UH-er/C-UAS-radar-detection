# Thông số Xử lý Tín hiệu Số (DSP Parameters)

Tài liệu tổng hợp toàn bộ **thông số DSP và thuật toán phân loại đã chốt** dùng trong `configs/stft_hanning_128.json`, `src/algorithm/micro_doppler_bw.py`, `src/algorithm/calibrate_threshold.py` và `src/evaluator/`.

---

## 1. Thông số Lấy mẫu & Tín hiệu Đầu vào

| Thông số | Ký hiệu / Biến | Giá trị chốt | Đơn vị | Ý nghĩa kỹ thuật |
| :--- | :--- | :---: | :---: | :--- |
| Tần số lấy mẫu | `fs` (`fs_hz`) | `10,000` (`10 kHz`) | Hz | Dải tần Doppler hai phía $[-5, +5]\text{ kHz}$ (không chồng phổ cho UAV ở $5.8\text{ GHz}$) |
| Thời lượng 1 mẫu | `duration_s` | `1.0` | s | Số điểm phức mỗi mẫu: $N = f_s \cdot T = 10,000$ điểm |
| Kiểu dữ liệu Tensor | `dtype` | `complex64` | — | Tín hiệu phức $s[n] = I[n] + jQ[n]$, phân biệt được $+f_d$ và $-f_d$ |
| Kích thước Tensor | `tensor_shape` | `[1, 10000]` | — | 1 kênh phức $\times$ 10,000 mẫu thời gian |

---

## 2. Thông số STFT (Chuẩn `Agreement.xlsx v1.0`)

| Thông số | Biến trong config | Giá trị chốt | Đơn vị | Công thức / Độ phân giải |
| :--- | :--- | :---: | :---: | :--- |
| Hàm cửa sổ | `window` | `Hanning` (`hann`) | — | Giảm rò rỉ phổ (cánh phụ $-31.5\text{ dB}$) |
| Chiều dài cửa sổ | `nperseg` | `128` | samples | Độ dài khung thời gian $T_w = 128 / 10000 = 12.8\text{ ms}$ |
| Tỷ lệ chồng lấp | `overlap_pct` | `75` | % | Độ chồng lấp giữa 2 khung liên tiếp |
| Số mẫu chồng lấp | `noverlap` | `96` | samples | $128 \times 0.75 = 96$ |
| Bước nhảy khung | `hop_size` | `32` | samples | $128 - 96 = 32 \Rightarrow \Delta t = 3.2\text{ ms/khung}$ ($\approx 309$ khung) |
| Số điểm FFT | `nfft` | `256` | samples | Zero-padding $2\times \Rightarrow \Delta f = 10000 / 256 = \mathbf{39.0625\text{ Hz/bin}}$ |
| Phổ hai phía & biên | `return_onesided`, `boundary` | `False` (`fftshift`), `None` | — | Đưa $0\text{ Hz}$ ra giữa, không chèn 0 gây xung giả ở biên |

---

## 3. Quy trình Thuật toán Thuần DSP (Không dùng AI)

```text
Tín hiệu I/Q [1, 10000]
   └─► STFT (Hann, 128, 75%, hop=32, nfft=256) ─► Power Spectrogram P(f, t)
         └─► Trung bình theo thời gian ─► P_avg(f)
               └─► Tách nền nhiễu Gauss + Ngưỡng dải động ─► Mặt nạ bin hoạt động
                     └─► Tính Micro-Doppler Bandwidth (B_mD)
                           ├─ B_mD <  T0  ──► "bird"
                           └─ B_mD >= T0  ──► "uav" (+ ước lượng f_rot bằng HERM comb)
```

### 3.1 Thông số Tách nền nhiễu & Đo Micro-Doppler Bandwidth
| Thông số | Biến trong config | Giá trị chốt | Ý nghĩa & Vai trò |
| :--- | :--- | :---: | :--- |
| Phân vị ước lượng nhiễu nền | *(trong code)* | Percentile `20%` của $\bar{P}(f)$ | Ước lượng mức nhiễu $\hat{\mu}_n$ bền vững ngay cả khi phổ UAV phủ rộng $>70\%$ băng tần, có hiệu chỉnh thống kê Welch |
| Hệ số ngưỡng nhiễu Gauss | `noise_sigma_multiplier` ($k_\sigma$) | `4.0` | Ngưỡng nhiễu $\tau_{noise} = \hat{\mu}_n + 4.0 \cdot \hat{\sigma}_n$ với $\hat{\sigma}_n = \hat{\mu}_n / \sqrt{M_{eff}}$ |
| Ngưỡng dải động so với đỉnh | `peak_dynamic_range_db` | `25.0` dB | $\tau_{rel} = P_{peak} \cdot 10^{-25/10}$. Lấy $\tau = \max(\tau_{noise}, \tau_{rel})$ để **chặn cánh phụ `-31.5 dB` của cửa sổ Hann** ở SNR cao (`+20 dB`) |
| Lọc gai nhiễu đơn lẻ | *(trong code)* | Cluster $\ge 2$ bin hoặc $> \hat{\mu}_n + 12\hat{\sigma}_n$ | Loại bỏ bin nhiễu đơn lẻ nằm rời rạc ở rìa phổ |
| Công thức Bandwidth | $B_{mD}$ | $(f_{\max,\text{active}} - f_{\min,\text{active}}) + \Delta f$ | Bề rộng dải tần chứa năng lượng Micro-Doppler (Hz) |

### 3.2 Thông số Ngưỡng Phân loại $T_0$ & Ước lượng Tham số
| Thông số | Biến / Phương pháp | Giá trị chốt | Ghi chú |
| :--- | :--- | :---: | :--- |
| Số lớp phân loại | `classes` | `["uav", "bird"]` | Bài toán 2 lớp |
| Luật phân loại | `B_mD < T0` / `B_mD >= T0` | `< T0: bird`, `>= T0: uav` | Thuần ngưỡng 1 chiều |
| Cách tìm $T_0$ | `calibrate_threshold.py` | Quét ngưỡng 1D trên `50` mẫu/lớp | Chọn điểm giữa khoảng phân cách tối đa hóa Accuracy (khoảng trống thực đo: `742.2 – 2929.7 Hz`) |
| Giá trị $T_0$ tham chiếu | `bandwidth_threshold_T0_hz` | `1834.06` Hz *(đánh giá)* / `1897.7` Hz *(trong config)* | Cả hai đều nằm giữa vùng an toàn `742–2930 Hz` (đạt 100% Accuracy) |
| Ước lượng Doppler thân | Nội suy parabol quanh đỉnh $\bar{P}(f)$ | Độ chính xác sub-bin | Xuất ra `estimated_doppler_shift_hz` |
| Ước lượng tần số rotor UAV | Lược điều hòa HERM trên FFT `1 Hz` | Tìm $f_{rot} \in [75, 135]\text{ Hz}$ (`step = 0.5 Hz`) | Chỉ tính khi dự đoán `uav` (khi `bird` trả về `0.0`) |

---

## 4. Điều kiện Kiểm tra Hợp lệ & Đầu ra (`Agreement.xlsx`)

| Nhóm | Quy chuẩn áp dụng |
| :--- | :--- |
| **4 kiểm tra hợp lệ (`validator.py`)** | 1. `mismatch_id` (`sample_id` khớp tên `.npy` và `_gt.json`)<br>2. `invalid_tensor_shape` (`[1, 10000]`, `complex64`)<br>3. `corrupted_data_nan` (không có `NaN`/`Inf`)<br>4. `out_of_range_parameter` (`fs > 0`, `snr_db ∈ [-10, 30] dB`, khớp 5 thông số STFT) |
| **Đầu ra CLI (`run_detection.py`)** | File JSON gồm 6 trường: `sample_id`, `predicted_class`, `confidence_score`, `estimated_doppler_shift_hz`, `estimated_rotor_freq_hz`, `processing_time_ms` |
| **Đầu ra CSV 3 cột (`evaluate.py`)** | `artifacts/predictions_3col.csv` với 3 cột: `Filename`, `label_goc`, `label_du_doan` |
| **Chỉ số đánh giá** | `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix 2×2`, `MAE / RMSE rotor_freq`, `Avg Processing Time (ms)` |
