# Tài liệu Mô hình Vật lý, Thuật toán & Giao diện CLI

## 1. Mô hình Tín hiệu Radar CW Doppler
Radar phát sóng liên tục $f_c = 5.8\text{ GHz}$ ($\lambda \approx 0.05172\text{ m}$), lấy mẫu tín hiệu baseband phức I/Q ở tần số $f_s = 10\text{ kHz}$ trong $T = 1.0\text{ s}$ ($N = 10,000$ điểm, `complex64`, không clutter, nhiễu Gauss AWGN).

### 1.1 Mô hình UAV (`uav`)
* **Thân UAV:** Bay thẳng đều với tốc độ $v$, góc nhìn $\theta$ so với tia radar $\Rightarrow$ vận tốc hướng tâm $v_{rad} = v \cos\theta$.
* **4 Rotor ($\text{arm\_length} = 0.16\text{ m}$):** Mỗi rotor có $2$ lá cánh dài $L_{blade} = 0.12\text{ m}$, mỗi lá mô phỏng bằng **$12$ điểm tán xạ rời rạc** dọc chiều dài cánh quay với tần số $f_{rot} \in [80, 130]\text{ Hz}$ (`120 Hz` ở baseline).
* Vận tốc đầu cánh $v_{tip} = 2\pi f_{rot} L_{blade} \approx 60\text{–}98\text{ m/s}$ tạo dải trải micro-Doppler rộng ($> 2,300\text{ Hz}$).

### 1.2 Mô hình Chim (`bird`)
* **Thân chim:** Bay thẳng đều ($5\text{ m/s}$, góc $30^\circ$ ở baseline; $5\text{–}15\text{ m/s}$, $0^\circ\text{–}60^\circ$ ở advanced).
* **2 Cánh chim ($L_{wing} = 0.3\text{ m}$):** Vỗ tuần hoàn ở $f_{flap} = 5\text{ Hz}$ với biên độ góc $\psi_{\max} \in [15^\circ, 45^\circ]$, mỗi cánh gồm **$5\text{–}9$ điểm tán xạ rời rạc**.
* Vận tốc đầu cánh nhỏ ($v_{tip} \le 7.5\text{ m/s}$) tạo dải trải micro-Doppler hẹp ($< 600\text{ Hz}$).

---

## 2. Quy trình Thuật toán Thuần DSP
1. **STFT:** Cửa sổ `Hanning`, `nperseg=128`, `overlap=75%` (`noverlap=96`), `hop_size=32`, `nfft=256` ($\Delta f = 39.0625\text{ Hz/bin}$, $\Delta t = 3.2\text{ ms/frame}$).
2. **Tách tín hiệu Micro-Doppler khỏi nền nhiễu Gauss:**
   Ước lượng mức nền nhiễu trên Spectrogram công suất $P(f, t)$ bằng **percentile 20 có hiệu chỉnh thống kê Welch** $\Rightarrow$ xác định mặt nạ các bin Doppler thực sự chứa năng lượng mục tiêu vượt ngưỡng $\hat{\mu}_n + k_\sigma \hat{\sigma}_n$.
3. **Tính Micro-Doppler Bandwidth ($B_{mD}$):**
   Đo bề rộng dải tần chứa năng lượng Micro-Doppler hoạt động trên Spectrogram (Hz).
4. **Phân loại bằng Ngưỡng $T_0$:**
   Ngưỡng $T_0$ được hiệu chỉnh tự động bằng `src/algorithm/calibrate_threshold.py` trên tập calibrate (50 mẫu/lớp, không dùng mô hình AI):
   * $B_{mD} < T_0 \Rightarrow \text{bird}$
   * $B_{mD} \ge T_0 \Rightarrow \text{uav}$

---

## 3. Giao diện CLI (`Agreement.xlsx`)
```powershell
python src/algorithm/run_detection.py --input <input_json> --config configs/stft_hanning_128.json --output <output_json>
```
* Exit code `0`: Thành công.
* Exit code `1`: Thiếu file hoặc dữ liệu không hợp lệ.

