# Data model — Baseline v1.0 (nhóm 3C)

Nguồn tham số:

1. **Baseline.xlsx v1.0** (3 nhóm thống nhất, cập nhật 2026-11-25) → bảng 2a, khối `from_baseline`.
2. **Phần bổ sung 3 nhóm chốt ngày 2026-12-08** cho các tham số Baseline.xlsx chưa ghi → bảng 2b,
   khối `agreed_supplement` của [`configs/baseline_generator.json`](../configs/baseline_generator.json).
3. **Thay đổi riêng của nhóm 3C ngày 2026-12-09: fs = 10 kHz** (Baseline.xlsx ghi 100 kHz) → kiểm tra Nyquist ở §3 mục 2.

## 1. Mô hình tín hiệu baseline

```
        radar CW, fc = 5.8 GHz (λ = 5.17 cm), fs = 10 kHz, I/Q phức (dải Doppler ±5 kHz)
        ┌──────────────┐
  Tx ──►│  mục tiêu    │── echo ──► s(t) = Σ_k a_k·exp(-j4π R_k(t)/λ) + w(t)
        │  K điểm      │                         w ~ CN(0,σ²)  (Gauss)
        └──────────────┘            clutter = 0  → không có thành phần tĩnh
```

| Mục tiêu | Điểm tán xạ | Chuyển động |
|---|---|---|
| UAV 4 cánh | 9 điểm: 1 thân (a=1) + 4 rotor × 2 lá × 1 điểm ở mũi lá (a=0.25) | thân bay thẳng đều; rotor quay f_rot, rotor chéo ngược chiều |
| Chim | 1 thân (a=1) + 2 cánh × K điểm (tổng 5/7/9 điểm) | thân bay thẳng đều; cánh vỗ θ(t)=A·sin(2π·5t+φ0), A∈[15°,45°] |

Doppler tức thời của điểm k: `f_k(t) = -(2/λ)·dR_k/dt` (tiến lại → f > 0).
SNR định nghĩa trên toàn băng fs: `SNR = mean|s|² / σ²`.

## 2. Bảng tham số

### 2a. Lấy trực tiếp từ Baseline

| Biến (code) | Ý nghĩa | Đơn vị | Giá trị | Vị trí trong code |
|---|---|---|---|---|
| `radar_type` | loại radar | – | CW | `configs/baseline_generator.json › from_baseline` |
| `fc_hz` | tần số sóng mang | Hz | 5.8e9 (Baseline có cả 13 GHz; nhóm 3C chọn 5.8) | như trên; dùng ở `generate()` → `lam = C0/fc` |
| `fs_hz` | tần số lấy mẫu | Hz | **10 000** (Baseline.xlsx ghi 100 000; nhóm 3C đổi ngày 2026-12-09, xem §3 mục 2) | như trên; `t = arange(N)/fs` |
| `window` | cửa sổ STFT | – | Hanning | `configs/stft_baseline.json`, `baseline_stft()` |
| `nperseg` | độ dài cửa sổ | mẫu | 128 (12.8 ms ở 10 kHz) | như trên |
| `noverlap` / `overlap_pct` | chồng lấp | mẫu / % | 96 / 75 % | như trên |
| `hop_size` | bước dịch khung | mẫu | 32 (3.2 ms) | như trên |
| `nfft` | số điểm FFT | mẫu | 256 (bin 39.06 Hz) | như trên |
| `num_rotors` | số rotor UAV | – | 4 | `simulate_uav()` |
| `motion_state` | trạng thái bay | – | forward_flight (bay thẳng đều) | `draw_geometry()` |
| `num_wings` | số cánh chim | – | 2 | `simulate_bird()` |
| `flapping_freq_hz` | tần số vỗ cánh | Hz | 5 | `simulate_bird()` |
| `flap_amplitude_deg_range` | biên độ vỗ | độ | 15–45 | `simulate_bird()` |
| `num_scatter_points_range` | số điểm phản xạ (dòng 32, áp dụng cho cả chim và drone) | điểm | 5–9. Chim: 5/7/9 (đối xứng 2 cánh); drone: 9 (thân + 8 mũi lá) | `simulate_bird()`, kiểm tra drone ở `generate()` |
| `noise` | nhiễu | – | Gauss phức | `add_awgn()` |
| `clutter_level` | clutter | – | 0 (không có) → metadata ghi `"none"` (Baseline liệt kê low/medium/high nhưng chốt clutter = 0) | `generate()` |
| `snr_db_range` | SNR | dB | U[-5, 20] (Baseline: mỗi nhóm tự chọn trong khoảng này) | `generate()` |
| Quy tắc phân loại | B > T0 → uav, ngược lại bird | Hz | T0 dò trên tập train (hiện 2246.1 Hz, dò ở fs = 10 kHz) | `calibrate_threshold.py` → `configs/stft_baseline.json`, dùng ở `cuas_detector.detect()` |

### 2b. Bổ sung đã chốt (3 nhóm, 2026-12-08) — tham số Baseline.xlsx v1.0 chưa ghi

Tất cả nằm trong `configs/baseline_generator.json › agreed_supplement`; hình học dùng ở `draw_geometry()`,
drone ở `simulate_uav()`, chim ở `simulate_bird()`, số mẫu/seed/thời lượng ở `generate()`.

| Biến | Ý nghĩa | Đơn vị | Giá trị chốt | Ảnh hưởng |
|---|---|---|---|---|
| `duration_s` | độ dài 1 mẫu | s | 1.0 (10 000 mẫu, 309 khung STFT) | chim 5 Hz cần ≥ 0.2 s/chu kỳ |
| `n_samples_per_class_*` | số mẫu/lớp | mẫu | 10 eval (20 mẫu) + 50 train (100 mẫu, seed khác) | độ tin cậy metrics |
| `seed_eval`, `seed_train` | seed | – | 2026, 1125 | tái lập |
| `range_m` | khoảng cách | m | U[100, 400] | chỉ hình học (CW không đo cự ly) |
| `azimuth_deg` / `elevation_deg` | góc | độ | U[-60,60] / U[5,30] | hình chiếu chuyển động lên LOS |
| `speed_mps`, `aspect_angle_deg` | tốc độ bay, góc hướng bay so với LOS | m/s, độ | U[5,15], U[0,60] | Doppler thân |
| `rotor_freq_hz` | tốc độ quay rotor | vòng/s | U[80, 130] | Doppler mũi lá, chu kỳ dao động micro-Doppler |
| `n_blades_per_rotor` | số lá/rotor | lá | 2 | vạch phổ micro-Doppler cách nhau N_b·f_rot = 2·f_rot |
| `blade_length_m` | chiều dài lá | m | 0.12 | f_tip = 2·2πf_rot·L·cos(el)/λ ≈ 2.0–3.8 kHz (< fs/2 = 5 kHz) |
| `arm_length_m` | cánh tay đòn rotor | m | 0.16 | – |
| `points_per_blade` | số điểm trên 1 lá | điểm | 1, ở mũi lá (đổi từ 12 ngày 2026-12-08 để drone có 9 điểm theo dòng 32) | micro-Doppler là các đường sin liên tục ±f_tip |
| `blade_amp_rel_body` | biên độ điểm mũi lá / thân | – | 0.25 | **quyết định SNR của micro-Doppler UAV** |
| `wing_length_m` | sải 1 cánh chim | m | U[0.25, 0.40] | v_tip ≤ A·2πf·L ≈ 10 m/s → ≤ 380 Hz |
| `wing_point_amp_rel_body` | biên độ điểm cánh / thân | – | 0.3 | – |

Mô hình dữ liệu Advanced của Nhóm 3C (`rotor_50_150`, 100 mẫu `.npy`): xem §5 bên dưới và `configs/advanced_generator.json`.

## 3. Nhận xét vật lý cần 3 nhóm lưu ý

1. **fc mâu thuẫn**: dòng 21 ghi 5.8 GHz, dòng 25 ghi 13 GHz. Code dùng 5.8 GHz theo lựa chọn của nhóm 3C (2026-12-08).
2. **fs = 10 kHz (nhóm 3C đổi từ 100 kHz ngày 2026-12-09) — kiểm tra Nyquist.** Tín hiệu là I/Q phức nên dải
   Doppler quan sát được là [−fs/2, +fs/2) = ±5 kHz (không cần ×2 như tín hiệu thực). Doppler lớn nhất trong dữ liệu:

   | Thành phần | Công thức | Lớn nhất |
   |---|---|---|
   | Thân | 2·v·cos(el)/λ, v ≤ 15 m/s, el ≥ 5° | 578 Hz |
   | Mũi lá (so với thân) | 2·(2π·f_rot·L)·cos(el)/λ, f_rot ≤ 130 vòng/s, L = 0.12 m | 3 778 Hz |
   | **Tổng (drone)** | | **4 356 Hz < 5 000 Hz → không aliasing, còn dư 644 Hz** |
   | Chim | thân 578 Hz + mũi cánh 2·A·2π·f_flap·L_w/λ ≤ 382 Hz | < 1 kHz |

   ```
        −5 kHz                         0                          +5 kHz   (= ±fs/2)
          |····|████████████████████████|████████████████████████|····|
               ◄──── micro-Doppler drone ±3.8 kHz quanh thân ────►
                    (thân dịch tối đa ±0.58 kHz → mép xa nhất 4.36 kHz)
   ```
   Nếu sau này tăng tốc độ rotor (> ~150 vòng/s), chiều dài lá hoặc tốc độ bay thì phải kiểm tra lại
   f_thân + f_tip < fs/2, nếu không vạch mũi lá sẽ bị gập sang phía bên kia phổ (aliasing).
3. **STFT ở fs = 10 kHz** (Baseline cố định theo số mẫu 128/96/32/256): cửa sổ 12.8 ms, bước 3.2 ms, bin 39.06 Hz,
   độ phân giải thực (mainlobe Hann) ≈ 2·fs/nperseg ≈ 156 Hz.
   - Chim: micro-Doppler cánh (≤ ~380 Hz) nay rộng vài bin → B chim đo được 0–550 Hz là do chuyển động cánh.
     (Ở 100 kHz: bin 390.6 Hz, độ phân giải ≈ 1.56 kHz nên B chim chủ yếu là độ rộng cửa sổ + rò phổ.)
   - Drone: cửa sổ 12.8 ms dài hơn nửa vòng quay rotor (3.8–6.3 ms) → spectrogram không còn thấy từng đường sin
     của mũi lá mà thành các **vạch ngang** cách nhau N_b·f_rot (160–260 Hz). B vẫn ≈ 2·f_tip (tập train: 3.9–7.8 kHz).
   - T0 phụ thuộc fs (độ rộng bin, sàn nhiễu) → đã dò lại trên tập train ở 10 kHz: **T0 = 2246.1 Hz**
     (chim B 0–547 Hz, drone B 3945–7773 Hz → cách mỗi bên ≈ 1.7 kHz).
4. **`tensor_shape` mẫu [128, 256]** của Baseline tương ứng 128 khung × hop 32 = 4 096 mẫu ≈ 0.41 s ở 10 kHz
   (≈ 2 chu kỳ vỗ cánh). Repo này lưu I/Q thô dạng CSV (3 cột t_s, I, Q, 10 000 dòng; Baseline cho phép "I/Q hoặc
   Spectrogram" và đường dẫn .csv), spectrogram `[256 bin × 309 khung]` tính trong thuật toán.
5. **Ước lượng f_rot (bước [6] của thuật toán)**: mũi lá quay → pha echo β·sin(2π·f_rot·t) → phổ là các vạch
   tại bội của N_b·f_rot (Bessel J_n(β)). Thuật toán đo khoảng cách vạch Δ trên FFT dài 1 s của micro-Doppler
   (phân giải ≈ 1 Hz) rồi f_rot = Δ/N_b; có trừ mức "giữa các vạch" để không chọn nhầm 2Δ, 3Δ.
   Cách cũ (dao động năng lượng theo từng khung STFT) không dùng được ở 10 kHz: tốc độ khung fs/hop = 312.5 Hz
   < 2·N_b·f_rot = 320–520 Hz → aliasing. Kết quả: 60/60 drone (50 train + 10 eval) sai < 0.2 Hz; chạy trên dữ liệu
   100 kHz cũ cũng đúng 60/60 (dùng được cho CSV 100 kHz của nhóm khác).

## 4. Giới hạn mô hình

- Không có clutter, multipath, suy hao theo cự ly, RCS phụ thuộc góc (amplitude hằng).
- Mỗi lá chỉ là 1 điểm tán xạ ở mũi (không mô phỏng lá liền) → không có hiện tượng chớp (blade flash),
  không có độ xoắn (pitch).
- Rotor cùng tốc độ, không có điều khiển (thực tế 4 rotor lệch nhau vài % → vạch phổ của 4 rotor lệch nhau,
  bước ước lượng f_rot cần kiểm tra lại với dữ liệu như vậy).
- Chim chỉ có vỗ cánh dihedral đối xứng, không có xoắn cánh/nhún thân.

## 5. Mô hình mở rộng Advanced của Nhóm 3C (`rotor_50_150`, `v2.1`)

Theo phân công giữa 3 nhóm (3A: Clutter, 3B: 100 điểm phản xạ `hard_100pts`, **3C: mở rộng tốc độ quay cánh quạt UAV**), Nhóm 3C xây dựng bộ `data/advanced/rotor_50_150/` (`configs/advanced_generator.json`, `src/data_generator/advanced/generate_advanced.py`):

| Tham số | Baseline v1.0 | Advanced 3C (`rotor_50_150`) | Ý nghĩa vật lý |
|---|---|---|---|
| `rotor_freq_hz` | `[80, 130]` Hz (`4,800–7,800 RPM`) | **`[50, 150]` Hz** (`3,000–9,000 RPM`) | Mở rộng gấp đôi dải tốc độ quay (từ micro-UAV bay chậm đến racing UAV) |
| Doppler cực đại ($f_{\text{body}} + f_{\text{tip}}$) | `578 + 3 778 = 4 356 Hz` | `580 + 4 360 = 4 940 Hz` (`< 5 000 Hz`) | Bám sát trần Nyquist `152.07 Hz` ở `fs = 10 kHz`, `L = 0.12 m` mà không bị aliasing |
| Số mẫu đánh giá & định dạng | `20` mẫu `.csv` (`10/10`) | **`100` mẫu `.npy`** (`50/50`) + `manifest.json` | `complex64`, shape `[1, 10000]`, đồng bộ giao diện Challenge 3 nhóm |
| `seed` / `sample_id` | `2026` / `STR_20261208_001..020` | `3401` / `STR_20261215_401..500` | Tái lập từng byte; `train` riêng dùng seed `3501` (`501..600`) |

Thách thức đặt ra với thuật toán Baseline:
1. Ở cận dưới `50 Hz`, băng thông micro-Doppler UAV bị thu hẹp xuống gần `T0 = 2246.1 Hz` (Baseline nhầm `1/50` UAV thành chim → Acc `99.0%`), và vạch hài bậc nhất `2·f_rot = 100 Hz` tiến sát vùng cắt `50 Hz` của HPF.
2. Tỷ số biên hài mở rộng lên `3×` (`100–300 Hz`) khiến bước tìm vạch phổ Baseline dễ khóa nhầm bội/ước hài (`MAE f_rot = 4.686 Hz`, `RMSE = 32.586 Hz`). Sau khi cập nhật `configs/stft_advanced.json`, thuật toán đạt **`100.0%` (`100/100`)** và **`MAE f_rot = 0.030 Hz`** (`RMSE = 0.037 Hz`).
