# Algorithms — Baseline & Advanced DSP Pipeline (Nhóm 3C)

## 1. Sơ đồ khối (Baseline vs. Advanced tích hợp)

```text
x[n] (I/Q .npy/.csv)
  ─► [0-Adv] Trừ DC; nếu bật clutter_filter_enabled: _detect_clutter_edge_hz() phát hiện vòm clutter
             đối xứng quanh 0 Hz → suppress_clutter() lọc thích nghi; is_clutter_only() tách lớp 'clutter'
  ─► [1]     STFT Hann 128/96/256 → estimate_body_doppler() (đỉnh phổ TB + tinh chỉnh FFT dài 1 s)
  ─► [2]     extract_micro_doppler(): y[n] = HPF₅₀Hz{ x[n]·e^{-j2π f_body n/fs} }   (bỏ thân)
  ─► [3–4]   P̄(f) = mean_t |STFT(y)|² → micro_doppler_bandwidth() đo B vượt sàn nhiễu (median/p20 + k dB)
  ─► [4b-Adv] Nếu bật harmonic_comb_enabled: harmonic_gap_comb_score() kiểm tra lược vạch phổ điều hòa
             trên 2 thang (Welch 1024 + FFT 1 s), đo độ nổi hai vai và trừ mức lấp khe trống (chống chim 5 Hz)
  ─► [5]     Phân loại (harmonic_primary = true): uav nếu (w_score > 2.0) HOẶC (hr_score > 1.5); ngược lại bird
             (miễn nhiễm cả đuôi clutter AR(1) trơn làm phình B của nhóm 3A lẫn tán xạ gốc lá co hẹp B của nhóm 3B)
  ─► [6]     Ước lượng f_rot (nếu uav):
             • Băng rộng (B > T0): estimate_rotor_freq() đo khoảng cách vạch Δ = N_b·f_rot trên FFT 1 s
             • Băng hẹp (cứu bởi lược hài, vd hard_100pts của 3B): _refine_spacing_1s() tinh chỉnh Δ ±4 Hz
```

## 2. Giải thích các cơ chế DSP chính

- **Vì sao dùng khoảng cách vạch phổ FFT 1 s thay vì envelope STFT để đo `f_rot`:** Ở `fs = 10 kHz`, tốc độ khung STFT `fs/hop = 312.5 Hz < 2·N_b·f_rot` (lên tới `600 Hz` ở `f_rot = 150 Hz`) nên đo theo khung bị aliasing. Trên FFT dài 1 s (phân giải `≈ 1 Hz`), mũi lá quay tròn tạo lưới vạch Bessel cách đều $\Delta = N_b f_{\text{rot}}$; `_comb_score()` chấm điểm mức trung bình tại `±kΔ` trừ `pen_weight` lần mức giữa vạch `±(k+q)Δ` ($q \in \{\frac{1}{4}, \frac{1}{3}, \frac{1}{2}, \frac{2}{3}, \frac{3}{4}\}$), tìm thô `0.25 Hz` rồi tinh `0.01 Hz`.
- **Vì sao cần `harmonic_gap_comb_score()` làm tiêu chí phân loại chính (`harmonic_primary = true`):**
  - *Đối với nhóm 3B (`hard_100pts`):* Khi biên độ lá quạt UAV dồn về gốc lá (mũi lá yếu `1/144` ≈ `-43 dB`), năng lượng Doppler cao chìm dưới sàn nhiễu STFT khiến `B` tụt xuống dưới `T0` (thậm chí `0 Hz`), nhưng các điểm gần gốc vẫn quay đều tạo vạch hài cách đều `2·f_rot`.
  - *Đối với nhóm 3A (`advanced_dataset`, clutter AR(1) + LPF `±4.4 kHz`):* Đuôi phổ Lorentz của clutter AR(1) giảm chậm (`-20 dB/decade`) kéo phình `B` trên mẫu chim lên `1.7–6.0 kHz`, nhưng hoàn toàn **trơn (không có vạch hài)**. Kết hợp **sàn nhiễu dải thông `|f| ≤ 0.40·fs` (`_passband_ref`)** và **độ nổi hai vai trừ khe trống (`harmonic_gap_comb_score`)** đạt **`100.0%` trên 3A** (`100/100`), **`97.0%` trên 3B** (`50/50` chim đúng), **`100.0%` trên 3C** và **`100.0%` trên Baseline**.
- **Phòng thủ Clutter thích nghi cho nhóm 3A (`_detect_clutter_edge_hz`):** Clutter mặt đất/cây cối phân bố đối xứng hai phía quanh `0 Hz`, còn thân mục tiêu bay nằm lệch về một phía. Kiểm tra `min(P(+f), P(-f))` giúp chỉ bật lọc khi thực sự có clutter, không cắt nhầm mục tiêu bay sạch (0 dương tính giả `clutter` trên Baseline, 3C và 3B).

## 3. Vai trò từng file

| File | Vai trò |
|---|---|
| `cuas_detector.py` | Lõi thuật toán (`detect()`), tương thích ngược 100% giữa `stft_baseline.json` và `stft_advanced.json` |
| `run_detection.py` | CLI chuẩn (`--input`, `--config`, `--output`, `--fs`), nhận `.npy`, `.csv`, hoặc `.json` |
| `run_batch.py` | Chạy hàng loạt mọi file `.npy`/`.csv` trong 1 thư mục, hỗ trợ `--fs` và `--summary-csv` |
| `calibrate_threshold.py` | Dò ngưỡng `T0` trên tập train (`.npy` hoặc `.csv`) → ghi vào file config |
| `plot_examples.py` | Vẽ 4 bước pipeline cho 1 mẫu UAV + 1 mẫu chim |

## 4. Bảng tham số cấu hình (`stft_baseline.json` vs. `stft_advanced.json`)

| Tham số | Ý nghĩa | `stft_baseline.json` | `stft_advanced.json` |
|---|---|---:|---:|
| `stft` (`window/nperseg/noverlap/hop/nfft`) | Khối STFT chốt Baseline v1.0 | `Hann/128/96/32/256` | `Hann/128/96/32/256` *(không đổi)* |
| `body_highpass_hz` / `highpass_order` | Lọc thông cao khử thân sau dịch về `0 Hz` | `50 Hz` / bậc `4` | `50 Hz` / bậc `4` |
| `bw_method` / `bw_threshold_db` | Sàn nhiễu và ngưỡng đo Bandwidth `B` | `median` / `3.0 dB` | `percentile(20%)` / `2.2 dB` |
| `T0_hz` | Ngưỡng Bandwidth phân loại UAV/Chim | `2246.1 Hz` | `1464.8 Hz` |
| `rotor_line_fmin_hz` / `rotor_search_hz` | Dải tìm vạch hài $\Delta = 2 f_{\text{rot}}$ | `100 Hz` / `[20, 600] Hz` | `80 Hz` / `[95, 305] Hz` |
| `comb_penalty_weight` | Trọng số phạt mức giữa vạch | `1.0` | `1.15` |
| `clutter_filter_enabled` / `clutter_adaptive` | Lọc clutter đối xứng thích nghi quanh `0 Hz` | `false` | `true` / `true` |
| `clutter_class_enabled` / `target_peak_margin_db` | Tách lớp thứ 3 `clutter` (tắt để chuẩn 2 lớp `{uav, bird}`) | `false` | `false` / `8.0 dB` |
| `passband_floor_ratio` | Giới hạn dải thông `|f| ≤ ratio·fs` ước lượng sàn nhiễu | `null` | `0.40` (`±4.0 kHz`) |
| `harmonic_comb_enabled` / `harmonic_primary` | Lược vạch hài trừ khe trống (Welch + FFT 1 s) | `false` | `true` / `true` (`w > 2.0` \| `hr > 1.5`) |
