# Algorithms — baseline: STFT → micro-Doppler → bandwidth → T0

```
x[n] ─► STFT Hann 128/96/256 ─► f_body (đỉnh phổ TB, tinh chỉnh FFT dài)
     ─► y[n] = HPF₅₀Hz{ x[n]·e^{-j2π f_body n/fs} }        (micro-Doppler: bỏ thân)
     ─► P̄(f) = mean_t |STFT(y)|²  ─► B = f_max − f_min {P̄ > median + 3 dB}
     ─► B > T0 → uav | bird      ─► (uav) f_rot = Δ / N_b,  Δ = khoảng cách vạch phổ của y (FFT dài 1 s)
```

fs = 10 kHz: cửa sổ STFT 128 mẫu = 12.8 ms, bin 39.06 Hz, dải Doppler ±5 kHz.

**Bước cuối (f_rot)** — mũi lá quay tròn nên phổ micro-Doppler drone là 1 "cái lược" vạch cách đều nhau:

```
 |Y(f)| dB   FFT dài 1 s của y (thân đã khử)
    ▲              ┆ ←──── đường bao ±f_tip ────→ ┆
    │      │   │   │   │   │   │   │   │   │   │   │
    │      │   │   │   │   │   │   │   │   │   │   │
    └──────┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴────► f − f_body
                       ◄─Δ─►            Δ = N_b·f_rot = 2·f_rot (160–260 Hz)
```

Thuật toán thử mọi Δ trong `rotor_search_hz`, chấm điểm = mức TB tại các vạch ±kΔ trừ mức "giữa vạch"
(±(k+q)Δ, q = ¼, ⅓, ½, ⅔, ¾) → chọn nhầm 2Δ, 3Δ thì điểm giữa rơi đúng vạch thật nên điểm thấp. Tìm thô bước
0.25 Hz rồi tinh bước 0.01 Hz. Cách cũ (dao động năng lượng theo từng khung STFT) bị aliasing ở 10 kHz vì tốc độ
khung fs/hop = 312.5 Hz < 2·N_b·f_rot = 320–520 Hz.

| File | Vai trò |
|---|---|
| `cuas_detector.py` | lõi thuật toán (`detect()`) |
| `run_detection.py` | CLI chuẩn Baseline (`--input --config --output`, exit code); `--input` nhận thẳng file `.csv` (t_s, I, Q) hoặc `.json` |
| `run_batch.py` | chạy mọi file `.csv` trong 1 thư mục → `artifacts/predictions/` (dùng được cho CSV của nhóm khác) |
| `calibrate_threshold.py` | dò T0 trên `data/train` → ghi vào `configs/stft_hanning_128.json` |
| `plot_examples.py` | hình minh họa → `artifacts/figures/fig_pipeline_examples.png` |

Tham số thuật toán (khối `detector`, do nhóm 3C tự chọn, Baseline không quy định):

| Biến | Ý nghĩa | Đơn vị | Giá trị |
|---|---|---|---|
| `body_highpass_hz` | cắt HPF khử thân sau khi dịch về 0 Hz | Hz | 50 |
| `highpass_order` | bậc Butterworth (lọc 2 chiều) | – | 4 |
| `bw_threshold_db` | mức trên sàn nhiễu để tính B | dB | 3 |
| `T0_hz` | ngưỡng bandwidth | Hz | 2246.1 (dò trên train) |
| `T0_fs_hz` | fs của tập train lúc dò T0 (khác fs này → cảnh báo) | Hz | 10 000 |
| `rotor_line_fmin_hz` | bỏ các vạch \|f\| < giá trị này (vùng HPF khử thân làm méo) | Hz | 100 |
| `rotor_search_hz` | dải tìm khoảng cách vạch Δ = N_b·f_rot | Hz | 20–600 |
| `n_blades_per_rotor` | số lá/rotor để đổi N_b·f_rot → f_rot | lá | 2 (bổ sung đã chốt, khớp generator) |
