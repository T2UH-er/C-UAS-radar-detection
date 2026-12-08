# Thông số Vật lý Hệ thống Radar & Mục tiêu (Physical Parameters)

Tài liệu tổng hợp toàn bộ **thông số vật lý đã chốt** dùng để mô phỏng tín hiệu Radar Continuous Wave (CW) Doppler trong `configs/stft_hanning_128.json` và `src/data_generator/cw_simulator.py`. Thành viên nhóm có thể tra cứu nhanh toàn bộ thông số tại đây mà không cần đọc mã nguồn.

---

## 1. Thông số Sóng mang & Radar CW

| Thông số | Ký hiệu | Giá trị chốt | Đơn vị | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Loại radar | — | `Continuous Wave (CW)` | — | Phát sóng liên tục, thu tín hiệu baseband phức $I(t)+jQ(t)$ |
| Tần số sóng mang | $f_c$ | `5.8` | GHz | Băng C (`5,800,000,000 Hz`) |
| Bước sóng | $\lambda = c/f_c$ | $\approx 0.05172$ | m | Với $c = 3 \times 10^8\text{ m/s}$ |
| Thời lượng quan sát | $T$ | `1.0` | s | Đủ bắt 5 chu kỳ vỗ cánh chim $5\text{ Hz}$ |

**Công thức dịch tần Doppler cơ bản:**
$$f_d = \frac{2 v_{radial}}{\lambda} = \frac{2 v \cos\theta}{\lambda}$$

---

## 2. Hình học Trạm Radar & Kênh Truyền

| Thông số | Ký hiệu | Giá trị / Dải giá trị | Đơn vị | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Cự ly mục tiêu | `range_m` | `U[100, 400]` | m | Phân bố đều |
| Góc phương vị | `azimuth_deg` | `U[-60, 60]` | độ | Phân bố đều |
| Góc ngẩng | `elevation_deg` | `U[5, 30]` | độ | Phân bố đều |
| Loại nhiễu | — | `Gaussian` (AWGN phức) | — | Phân bố chuẩn đối xứng vòng tròn |
| Clutter nền (`Cluster`) | — | `0` (không thêm clutter) | — | `add_clutter = false` |
| **SNR Baseline** | `baseline_snr_db` | **`15.0`** | dB | Mức cố định cho tập Baseline |
| **SNR Advanced** | `advanced_snr_range_db` | **`[-5.0, 20.0]`** | dB | Quét đều trên dải `[-5, 20] dB` |

---

## 3. Thông số Vật lý Drone (`uav`)

Mô hình **Quadcopter 4 cánh quạt** bay thẳng đều, mỗi lá cánh mô phỏng bằng thanh rời rạc gồm 12 điểm phản xạ.

| Thông số | Biến trong config | Giá trị Baseline | Giá trị Advanced | Đơn vị |
| :--- | :--- | :---: | :---: | :---: |
| Trạng thái chuyển động | `motion_state` | `forward_flight` | `forward_flight` | — |
| Tốc độ bay thẳng | `speed_mps` | `10.0` | `U[5.0, 15.0]` | m/s |
| Góc nhìn so với tia radar (LOS) | `aspect_angle_deg` | `30.0` | `U[0.0, 60.0]` | độ |
| Số lượng rotor | `num_rotors` | `4` | `4` | rotor |
| Chiều dài tay đòn (cánh tay rotor) | `arm_length_m` | `0.16` | `0.16` | m |
| Số lá cánh mỗi rotor | `n_blades_per_rotor` | `2` | `2` | lá |
| Chiều dài 1 lá cánh | `blade_length_m` | `0.12` | `0.12` | m |
| Số điểm phản xạ trên 1 lá cánh | `points_per_blade` | `12` | `12` | điểm |
| Tần số quay rotor | `rotor_freq_hz` | `120.0` | `U[80.0, 130.0]` | Hz |
| Biên độ 1 lá cánh / thân | `blade_amp_rel_body` | `0.25` | `0.25` | — |

**Đặc trưng vật lý sinh ra (ở $f_c = 5.8\text{ GHz}$):**
* Vận tốc đầu cánh: $v_{tip} = 2\pi f_{rot} L_{blade} \approx 60.3\text{–}98.0\text{ m/s}$ (Baseline ở $120\text{ Hz}$ là $\approx 90.5\text{ m/s}$).
* Độ dịch Doppler đầu cánh cực đại: $f_{tip} = \frac{2 v_{tip} \cos\theta}{\lambda} \approx 1,166\text{–}3,790\text{ Hz}$ quanh vạch thân ($\approx 3,029\text{ Hz}$ ở Baseline $30^\circ$).
* Khoảng cách các vạch phổ HERM: $\Delta f_{\text{HERM}} = N_{blades} \cdot f_{rot} = 2 \cdot f_{rot} \approx 160\text{–}260\text{ Hz}$ (`240 Hz` ở Baseline).

---

## 4. Thông số Vật lý Chim (`bird`)

Mô hình **chim 2 cánh vỗ tuần hoàn** bay thẳng đều, mỗi cánh rời rạc hóa thành 5–9 điểm phản xạ.

| Thông số | Biến trong config | Giá trị Baseline | Giá trị Advanced | Đơn vị |
| :--- | :--- | :---: | :---: | :---: |
| Trạng thái chuyển động | `motion_state` | `forward_flight` | `forward_flight` | — |
| Tốc độ bay thẳng | `speed_mps` | `5.0` | `U[5.0, 15.0]` | m/s |
| Góc nhìn so với tia radar (LOS) | `aspect_angle_deg` | `30.0` | `U[0.0, 60.0]` | độ |
| Số lượng cánh | `n_wings` | `2` | `2` | cánh |
| Sải chiều dài 1 cánh | `wing_length_m` | `0.3` | `0.3` | m |
| Tần suất vỗ cánh | `flapping_freq_hz` | `5.0` | `5.0` | Hz |
| Biên độ góc vỗ cánh | `flap_angle_deg` | `U[15.0, 45.0]` | `U[15.0, 45.0]` | độ |
| Số điểm phản xạ trên 1 cánh | `points_per_wing` | `5 – 9` (nguyên) | `5 – 9` (nguyên) | điểm |
| Biên độ điểm cánh / thân | `wing_point_amp_rel_body` | `0.3` | `0.3` | — |

**Đặc trưng vật lý sinh ra (ở $f_c = 5.8\text{ GHz}$):**
* Vận tốc đầu cánh cực đại: $v_{tip} \approx 2\pi f_{flap} \psi_{\max}(\text{rad}) L_{wing} \approx 2.47\text{–}7.40\text{ m/s}$.
* Độ dịch Doppler cánh quanh thân: $f_{wing} \le \pm 286\text{ Hz}$ $\Rightarrow$ năng lượng micro-Doppler của chim tập trung trong dải hẹp ($< 800\text{ Hz}$), nhỏ hơn nhiều so với UAV.

---

## 5. Quy mô Tập dữ liệu & Ngẫu nhiên

* **Số lượng mẫu lưu trữ:** `10` mẫu `uav` + `10` mẫu `bird` cho tập `data/baseline/` và `10` mẫu `uav` + `10` mẫu `bird` cho tập `data/advanced/` (tổng `40` mẫu).
* **Tập hiệu chỉnh ngưỡng (`calibration`):** `50` mẫu `uav` + `50` mẫu `bird` tạo độc lập khi chạy `calibrate_threshold.py`.
* **Random Seed:** Không cố định seed (`np.random.default_rng()` lấy entropy tự nhiên của hệ thống).
