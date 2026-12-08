# Báo cáo Kỹ thuật: Phân biệt Drone & Chim bằng Radar CW Doppler (Thuần DSP)

## 1. Cấu hình Radar & STFT
* **Radar:** Continuous Wave (CW) Doppler, $f_c = 5.8\text{ GHz}$ ($\lambda \approx 0.05172\text{ m}$), $f_s = 10\text{ kHz}$, cửa sổ quan sát $T = 1.0\text{ s}$ ($10,000$ mẫu I/Q `complex64`).
* **STFT (`configs/stft_hanning_128.json`):** `Hanning`, `nperseg = 128`, `overlap = 75%` (`noverlap = 96`), `hop_size = 32`, `nfft = 256` ($\Delta f = 39.0625\text{ Hz/bin}$, $\Delta t = 3.2\text{ ms/frame}$).
* **Kênh truyền:** Nhiễu phức Gauss (AWGN), không clutter.

## 2. Quy trình Xử lý Tín hiệu Số (Pure DSP)
1. Tính Spectrogram STFT 2 phía (`boundary=None, padded=False`) và lấy trung bình công suất theo khung thời gian $\bar{P}(f)$.
2. Ước lượng nền nhiễu Gauss từ phân vị 20% có hiệu chỉnh Welch (`noise_sigma_multiplier = 4.0`), kết hợp ngưỡng dải động `peak - 25 dB` để loại rò rỉ cánh phụ cửa sổ Hann ở SNR cao (`+20 dB`).
3. Tính **Micro-Doppler Bandwidth** $B_{mD} = (f_{\max,\text{active}} - f_{\min,\text{active}}) + \Delta f$.
4. Hiệu chỉnh ngưỡng phân loại $T_0$ bằng `src/algorithm/calibrate_threshold.py` (50 mẫu/lớp độc lập trên dải SNR $[-5, 20]\text{ dB}$):
   * Chim (`bird`): `min = 273.4 Hz`, `median = 429.7 Hz`, `max = 742.2 Hz`
   * Drone (`uav`): `min = 2929.7 Hz`, `median = 4902.3 Hz`, `max = 7226.6 Hz`
   * **Ngưỡng $T_0$ tối ưu:** **`1834.06 Hz`** (khoảng cách tách biệt $742.2\text{–}2929.7\text{ Hz}$).

## 3. Kết quả Đánh giá (`src/evaluator/evaluate.py`)

| Chỉ số | Baseline (`SNR = 15 dB`, `n = 20`) | Advanced (`SNR ∈ [-5, 20] dB`, `n = 20`) |
| :--- | :---: | :---: |
| Mẫu hợp lệ (`validator.py`) | `20 / 20` (`invalid = 0`) | `20 / 20` (`invalid = 0`) |
| **Accuracy (`uav` vs `bird`)** | **100.00%** | **100.00%** |
| Precision / Recall / F1 (mỗi lớp) | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| Confusion Matrix `[uav, bird]` | `[[10, 0], [0, 10]]` | `[[10, 0], [0, 10]]` |
| Sai số `rotor_freq` UAV (MAE / RMSE) | `0.450 Hz / 0.474 Hz` | `0.210 Hz / 0.267 Hz` |
| Thời gian xử lý trung bình | `16.689 ms / mẫu` | `11.962 ms / mẫu` |

## 4. Đầu ra Giao nộp
* File CSV 3 cột (`Filename, label_goc, label_du_doan`): `artifacts/predictions_3col.csv`
* Chi tiết & JSON chuẩn Agreement: `artifacts/evaluation_detailed.csv`, `artifacts/evaluation_summary.json`, `artifacts/predictions/`
* Biểu đồ: `artifacts/cw_stft_uav_vs_bird.png`, `artifacts/calibration_T0_distribution.png`, `artifacts/cw_bandwidth_eval_vs_T0.png`, `artifacts/cw_confusion_matrix.png`, `artifacts/cw_snr_accuracy.png`.
