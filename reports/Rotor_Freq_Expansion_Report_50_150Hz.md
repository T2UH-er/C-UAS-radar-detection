# BÁO CÁO KỸ THUẬT: MỞ RỘNG DẢI TẦN SỐ QUAY ROTOR UAV (50–150 Hz)

## 1. Khoảng mở rộng tần số quay & tốc độ quay

Từ cấu hình Baseline ban đầu của dự án ($f_c = 5.8\text{ GHz}$, $\lambda \approx 0.0517\text{ m}$, $f_s = 10\text{ kHz}$, $L_{\text{blade}} = 0.12\text{ m}$, $N_b = 2\text{ lá/rotor}$), dải tốc độ quay được mở rộng **gấp đôi độ rộng** (từ $50\text{ Hz}$ lên $100\text{ Hz}$) trên tệp cấu hình riêng biệt mà **không chỉnh sửa tệp Baseline gốc**:

| Thông số | Dải cũ (Baseline gốc) | Dải mới (Mở rộng) |
| :--- | :---: | :---: |
| **Tần số quay ($f_{\text{rot}}$)** | `80 – 130 Hz` | **`50 – 150 Hz`** |
| **Tốc độ quay (RPM)** | `4,800 – 7,800 RPM` | **`3,000 – 9,000 RPM`** |
| **Bước tần số hài ($\Delta_{\text{HERM}} = N_b f_{\text{rot}}$)** | `160 – 260 Hz` | **`100 – 300 Hz`** |
| **Vận tốc đầu cánh ($v_{\text{tip}} = 2\pi L f_{\text{rot}}$)** | `60.32 – 98.02 m/s` | **`37.70 – 113.10 m/s`** |
| **Doppler mũi cánh ($\theta_{\text{el}} = 0^\circ$)** | `2,333.9 – 3,792.6 Hz` | **`1,458.7 – 4,376.1 Hz`** |
| **Băng thông lý thuyết ($B_{mD,\max} = 2f_{\text{tip}}$, $\theta_{\text{el}} = 0^\circ$)** | `4,667.9 – 7,585.3 Hz` | **`2,917.4 – 8,752.2 Hz`** |

## 2. Tại sao lại chọn khoảng `[50, 150] Hz` (`3,000 – 9,000 RPM`)?

* **Cận trên `150 Hz` (`9,000 RPM`) — Giới hạn chống chồng phổ (*aliasing*) theo Nyquist:**
  Với tín hiệu I/Q phức ở tần số lấy mẫu $f_s = 10\text{ kHz}$, dải Doppler không chồng phổ là $[-5,000,\; +5,000]\text{ Hz}$ (tần số Nyquist $f_s/2 = 5,000\text{ Hz}$). Ở $f_{\text{rot}} = 150\text{ Hz}$ và góc ngẩng nhỏ nhất $\theta_{\text{el}} = 5^\circ$, độ dịch tần mũi cánh đạt $f_{\text{tip}}(5^\circ) = 4,359.5\text{ Hz}$. Khi UAV bay với vận tốc hướng tâm cực đại $v = 15\text{ m/s}$ ($f_{\text{body,max}} = 580.4\text{ Hz}$), tổng dịch tần lớn nhất là:
  $$f_{\max} = f_{\text{body,max}} + f_{\text{tip}}(5^\circ) = 580.4 + 4,359.5 = 4,939.9\text{ Hz} < 5,000\text{ Hz}$$
  Giới hạn vật lý để không bị chồng phổ ở điều kiện khắc nghiệt nhất là $\approx 152.07\text{ Hz}$ ($\approx 9,124\text{ RPM}$). Nếu mở rộng vượt mốc này, các vạch phổ hài bậc cao sẽ bị gập ngược sang dải tần số âm đối diện.

* **Cận dưới `50 Hz` (`3,000 RPM`) — Giới hạn tách bạch với lớp chim và bộ lọc HPF:**
  Tại $f_{\text{rot}} = 50\text{ Hz}$, bước tần số hài cơ bản là $\Delta_{\text{HERM}} = 2 \times 50 = 100\text{ Hz}$, tách biệt rõ khỏi vùng cắt của bộ lọc thông cao khử Doppler thân (HPF $50\text{ Hz}$). Nếu hạ xuống thấp hơn (ví dụ $30\text{–}40\text{ Hz}$), vạch hài bậc nhất ($\Delta = 60\text{–}80\text{ Hz}$) sẽ rơi sát vùng suy giảm của HPF. Tại góc ngẩng lớn nhất $\theta_{\text{el}} = 30^\circ$, băng thông vi-Doppler lý thuyết vẫn đạt $B_{mD}(30^\circ) = 2,526.6\text{ Hz}$ ($2,917.4\text{ Hz}$ ở $\theta_{\text{el}} = 0^\circ$), lớn hơn nhiều so với lớp chim ($\le 547\text{ Hz}$).

* **Ý nghĩa thực tế:** Khoảng `3,000 – 9,000 RPM` bao phủ sát thực tế hơn, từ trạng thái UAV cỡ trung/bay treo tải nhẹ (vòng tua thấp) đến bay cơ động tốc độ cao (vòng tua cao).

## 3. Các thách thức kỹ thuật khi mở rộng dải

1. **Co hẹp khoảng trống phân tách băng thông $B_{mD}$ ở vùng vòng tua thấp:** Khi $f_{\text{rot}}$ tiến sát $50\text{ Hz}$ đồng thời gặp nhiễu trắng mạnh ($\text{SNR} \approx -5\text{ dB}$), năng lượng các vạch phổ hài vi-Doppler suy yếu và dễ bị sàn nhiễu che lấp. Ngưỡng cũ $T_0 = 2,246.1\text{ Hz}$ quá cao, dễ làm UAV quay chậm bị phân loại nhầm thành `bird` (False Negative).
2. **Hạn chế độ phân giải tần số của STFT:** Với `nperseg = 128` ($12.8\text{ ms}$, cửa sổ Hann), độ rộng búp chính $-3\text{ dB}$ là $112.5\text{ Hz}$. Ở vùng quay chậm ($50\text{–}70\text{ Hz}$), bước hài $\Delta_{\text{HERM}} = 100\text{–}140\text{ Hz}$ nằm sát giới hạn phân giải nên các vạch phổ hài trên spectrogram bị nhòe liên tục — bắt buộc bước ước lượng $f_{\text{rot}}$ phải thực hiện trên **FFT dài toàn khung $1.0\text{ s}$**.
3. **Nguy cơ khóa nhầm bội hài ($2\Delta, 3\Delta$) hoặc ước hài ($\Delta/2$):** Dải bước hài $\Delta = 2f_{\text{rot}}$ mở rộng thành $[100,\; 300]\text{ Hz}$ có tỷ số biên trên/dưới là $3\times$. Do đó, cả bội hài bậc hai ($2\Delta$) lẫn bậc ba ($3\Delta$) của các UAV quay chậm đều nằm lọt trong chính dải tìm kiếm; nếu hàm mục tiêu lược phổ không phạt đủ mạnh các vị trí giữa vạch, thuật toán dễ nhân đôi hoặc chia đôi tần số quay.
4. **Sát biên Nyquist ở cận trên `150 Hz`:** Khi UAV bay nhanh kèm quay hết tốc lực, mép phổ trên áp sát $5,000\text{ Hz}$, làm giảm số lượng vạch phổ hài khả dụng ở biên dương nếu $f_{\text{body}}$ lớn.

## 4. Thuật toán đã thay đổi thế nào & Kết quả thực nghiệm

### 4.1. Các thay đổi trong mã nguồn và cấu hình

*(Các tệp cấu hình gốc của dự án gồm `configs/baseline_generator.json`, `configs/stft_hanning_128.json` và `configs/stft_advanced.json` được giữ nguyên hoàn toàn.)*

| Tệp | Thay đổi cụ thể | Mục đích kỹ thuật |
| :--- | :--- | :--- |
| **`configs/generator_rotor_50_150.json`** *(tạo mới)* | Sao chép từ `baseline_generator.json`, đặt `drone.rotor_freq_hz`: **`[50.0, 150.0]`** | Mở rộng dải mô phỏng riêng biệt mà không ghi đè file cấu hình Baseline gốc. |
| **`configs/stft_rotor_50_150.json`** *(tạo mới)* | • `rotor_line_fmin_hz`: `100.0` $\rightarrow$ **`80.0 Hz`**<br>• `rotor_search_hz`: `[20.0, 600.0]` $\rightarrow$ **`[95.0, 305.0] Hz`**<br>• Giữ nguyên `bw_threshold_db = 3.0 dB` | • Giữ lại vạch phổ hài bậc nhất của UAV quay $50\text{ Hz}$ ($\Delta = 100\text{ Hz}$).<br>• Khóa dải quét lược phổ khớp với $[100, 300]\text{ Hz}$, loại bỏ hoàn toàn nghiệm giả ước hài $\Delta/2$ và bội hài ngoài dải. |
| **`src/algorithm/cuas_detector.py`** | Trong `_comb_score()`: đổi `score = line - pen` $\rightarrow$ **`score = line - 1.15 * pen`** | Tăng trọng số phạt mức nền giữa các vạch phổ hài lên `1.15` để chống khóa nhầm bội hài $2\Delta$ khi tần số quay thấp. |
| **Ngưỡng `T0_hz`** | Chạy lại `calibrate_threshold.py` để cập nhật từ `2,246.1 Hz` $\rightarrow$ **`1,464.8 Hz`** | Dịch ngưỡng xuống để bao phủ vùng UAV quay chậm mà vẫn cách xa băng thông lớp chim. |

### 4.2. Kết quả chạy lại pipeline (Baseline `uav` vs. `bird`)

*(Phạm vi báo cáo chỉ đánh giá phân loại 2 lớp `uav` vs. `bird` trên tập Baseline; không bao gồm phần `clutter` / Advanced.)*

* **Tập Baseline (`train` 100 mẫu, `eval` 20 mẫu):**
  * **Kiểm tra hợp lệ (`validate_dataset.py`):** `20/20` mẫu hợp lệ (`0` lỗi).
  * **Hiệu chỉnh ngưỡng trên `train`:** `bird` $B_{mD} \in [0,\; 547]\text{ Hz}$, `uav` $B_{mD} \in [78,\; 8,633]\text{ Hz}$ $\Rightarrow$ **$T_0 = 1,464.8\text{ Hz}$**, **Train Accuracy = 99.0%** (chỉ 1 ca biên cực hạn sát $50\text{ Hz}$ + $\text{SNR} \approx -5\text{ dB}$ bị ngưỡng `3.0 dB` cắt hẹp còn $B_{mD} = 78\text{ Hz}$).
  * **Đánh giá trên `eval` ($n = 20$):** **Accuracy = 100.0%** (`20/20`; cả `uav` và `bird` đều đạt $P = R = F_1 = 1.000$), **ROC–AUC = 1.000** (mọi $T_0 \in (391,\; 3,086)\text{ Hz}$ đều cho Accuracy $100\%$).
  * **Sai số ước lượng $f_{\text{rot}}$:** **$\text{MAE} = 0.0286\text{ Hz}$, $\text{RMSE} = 0.0331\text{ Hz}$** ($n = 10$ UAV, cải thiện so với mức `0.034 Hz` trước đây); thời gian xử lý trung bình `9.1 ms/mẫu`.