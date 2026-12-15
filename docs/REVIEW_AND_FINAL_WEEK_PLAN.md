# Rà soát Tài liệu Lý thuyết & Kế hoạch Phân công Tuần Cuối

- **Dự án:** C-UAS Micro-Doppler Radar Detection (Nhóm 3C)
- **Ngày lập:** 2026-12-15
- **Phạm vi:** Tổng hợp các điểm cần chỉnh sửa trong `Physical_parameters_theory.docx` và `DSP_parameters_theory.docx`, kiểm kê hạng mục còn thiếu của repository và phân công công việc cho tuần cuối cùng trước khi nộp bài & bảo vệ.

---

## 0. Quyết định bắt buộc cần chốt NGAY ngày đầu tuần

Hiện tại trong nhóm đang bị **lệch phiên bản** giữa 2 file `.docx` và mã nguồn trên nhánh `main`:

- Hai file `.docx` (và `logs/work/work_log.md`) đang mô tả **bản code cũ** (commit `9c2a7c6`: định dạng `.npy`, UAV 97 điểm, thuật toán `percentile 20` + ngưỡng `-25 dB`, `T0 = 1,834.06 / 1,897.7 Hz`).
- Nhánh `main` hiện tại (commit `8c4178c`) đã merge sang **Baseline v1.0 mới**: đầu vào **CSV 3 cột (`t_s, I, Q`)**, UAV **9 điểm** (đúng quy chuẩn `5–9 điểm` trong `Agreement.xlsx`), thuật toán `cuas_detector.py` (HPF Butterworth bậc 4 tại `50 Hz` + `median + 3 dB` + `T0 = 2,246.1 Hz` + sigmoid + comb `Δ ∈ [20, 600] Hz`).

> **Khuyến nghị chốt:** Lấy nhánh **`main` hiện tại (`8c4178c`)** làm **nguồn chuẩn duy nhất (Single Source of Truth)** vì đã tuân thủ `Agreement.xlsx` (5–9 điểm tán xạ, hỗ trợ đọc CSV trực tiếp giữa các nhóm), mô phỏng đúng hình học 3D và đạt kết quả rất tốt (`Acc = 100%`, `ROC-AUC = 1.000`, `rotor_freq MAE = 0.034 Hz`). Toàn bộ tài liệu `.docx`, `work_log.md`, báo cáo và slide phải đồng bộ 100% theo `main`.

---

## 1. Tổng hợp các điểm bất hợp lý cần sửa trong 2 file `.docx`

### 1.1. Những điểm đã hợp lý (giữ nguyên)
- Thông số hệ thống cốt lõi: Radar CW, `fc = 5.8 GHz` (`λ ≈ 5.17 cm`), I/Q phức `complex64`, `fs = 10 kHz` (dải Nyquist `±5 kHz` bao trọn Doppler cực đại `≈ 4.4 kHz` không aliasing), `T = 1.0 s` (`10,000` mẫu, bắt trọn `5` chu kỳ vỗ cánh chim).
- Bộ tham số STFT chốt theo Baseline: `Hanning`, `nperseg = 128` (`12.8 ms`), `overlap = 75%` (`noverlap = 96`), `hop_size = 32` (`3.2 ms`, `309` khung), `nfft = 256` (bước bin `39.0625 Hz`).
- Nguyên lý phân biệt UAV và Chim bằng băng thông micro-Doppler `B_mD` và ước lượng tốc độ quay rotor từ khoảng cách vạch hài HERM `Δf_HERM = N_blades · f_rot`.

### 1.2. Các điểm lệch với code `main` hiện tại (cần đồng bộ lại)

| Hạng mục | Đang ghi trong 2 file `.docx` (bản cũ) | Cần sửa lại cho khớp `main` hiện tại |
|---|---|---|
| Định dạng đầu vào & validator | `.npy` + `.json`, có file `validator.py` | File **CSV 3 cột `t_s, I, Q`** (`.json` là tùy chọn); validator nằm trong `src/common/cuas_common.py` và `src/evaluator/validate_dataset.py` |
| Số điểm tán xạ (đối chiếu `Agreement.xlsx` dòng 32: `5–9 điểm`) | UAV: `12 điểm/lá` (tổng **97 điểm**); Chim: `5–9 điểm/cánh` (tổng **11–19 điểm** — vi phạm giới hạn `5–9`) | UAV: **`1 điểm/lá`** ở mũi lá (1 thân + 8 mũi lá = **9 điểm**); Chim: tổng **5 / 7 / 9 điểm** (`2–4 điểm/cánh`), `L_wing ∈ [0.25, 0.40] m` |
| Phân chia tập dữ liệu | Baseline (`20` mẫu, `SNR = 15 dB` cố định) + Advanced (`20` mẫu, `SNR ∈ [-5, 20] dB`) | Baseline hiện có tập `train` (`100` mẫu, seed `1125`) và `eval` (`20` mẫu, seed `2026`, `SNR ∈ [-5, 20] dB`, bay cả 2 chiều `±fd`); tập `advanced` sẽ xây dựng trong tuần cuối |
| Thuật toán tách micro-Doppler | Không lọc thân; `percentile 20` + `4σ`, ghép ngưỡng `-25 dB` dưới đỉnh, lọc cụm `≥ 2 bin` | Dịch Doppler thân về `0 Hz` → lọc **Butterworth high-pass bậc 4 tại `50 Hz`** (`sosfiltfilt`) → STFT → `P̄(f)` → ngưỡng **`median + 3.0 dB`** → `B = f_max - f_min` |
| Ngưỡng `T0`, `confidence`, `f_rot` | `T0 = 1,834.06 Hz` (config `1,897.7 Hz`); `confidence` dùng `tanh`; quét `f_rot ∈ [75, 135] Hz`; chim trả `0.0` | **`T0 = 2,246.1 Hz`**; `confidence = 1 / (1 + exp(-|B - T0| / (0.1·T0)))`; quét `Δ ∈ [20, 600] Hz` trừ mức giữa vạch; chim trả **`null`**; quy tắc `B > T0 → uav` |
| Ví dụ mẫu & tên cột CSV | `STR_20261208_001` là UAV (`15 dB`), `STR_20261208_011` là Bird (`15 dB`); cột CSV ghi `Filename` | Kiểm tra lại theo `data/baseline/danh_sach_mau_eval.csv` (hiện `001` là Bird `11.58 dB`, `003` là UAV `5.38 dB`, `007` là UAV `16.03 dB`); cột CSV trong `evaluate.py` là `filename` |

### 1.3. Các lỗi Vật lý & Hình học Radar (sai về mặt lý thuyết — bắt buộc sửa)

1. **Nhầm góc `aspect angle (θ)` với góc ngẩng `elevation (el)` cho rotor và cánh chim** (`Physical_parameters_theory.docx` mục 1.2, 1.3, 2.2; `DSP_parameters_theory.docx` mục 3.1):
   - **Lỗi:** Khẳng định *"Aspect angle `θ` quyết định mọi dịch tần Doppler theo hệ số `cos θ`"* rồi áp `cos(θ)` cho cả rotor quay ngang và cánh chim vỗ dọc.
   - **Cách sửa:**
     - **Doppler thân:** phụ thuộc góc giữa vector vận tốc bay và tia LOS (`f_d = 2v·cos(aspect)·cos(el)/λ` khi mục tiêu bay ngang).
     - **Rotor UAV (quay `360°` trong mặt phẳng ngang):** bất kể drone bay tiến hay bay cắt ngang (`aspect = 90°`), đầu cánh vẫn quét qua hướng hình chiếu ngang của tia radar → hệ số chiếu đúng là **`cos(elevation)`**, không phải `cos(aspect)`. Với `f_rot ∈ [80, 130] Hz`, `L = 0.12 m`, `el ∈ [5°, 30°]`, `f_tip` nằm khoảng **`±2.0 – ±3.8 kHz`** (không tụt xuống `±1.2 kHz`).
     - **Cánh chim (vỗ lên–xuống):** vận tốc cánh vuông góc với hướng bay, nên hình chiếu lên LOS phụ thuộc **`sin(el)`** và **`sin(aspect)·cos(el)`**, không phải `cos(aspect)`.
   - *Lưu ý thêm:* Mục 1.3 file Vật lý tính UAV có nhân `cos(30°)` nhưng ngay đoạn Chim bên dưới lại viết `±286 Hz` (giá trị khi `cos = 1`, quên nhân `cos(30°)`) → cần thống nhất điều kiện góc khi so sánh.

2. **Tính sai tần số lấy mẫu Nyquist cho `fc = 77 GHz`** (`Physical_parameters_theory.docx` mục 2.1):
   - **Lỗi:** Viết tăng `fc` lên `24 GHz` hoặc `77 GHz` chỉ cần tăng `fs` lên `30–40 kHz`.
   - **Cách sửa:**
     - Tại `24 GHz`: `f_tip(baseline) ≈ 12.5 kHz`, cực đại (`f_body + f_tip`) `≈ 18.1 kHz` → cần `fs > 36.2 kHz` (`~40 kHz` mới đủ).
     - Tại **`77 GHz`**: `f_tip(baseline) ≈ 40.2 kHz`, cực đại **`≈ 58.0 kHz`** → với I/Q phức cần **`fs > 116 kHz`** (tối thiểu `~85–120 kHz`).

3. **Tự mâu thuẫn về điều kiện lấy mẫu không gian `Δr < λ/4`** (`Physical_parameters_theory.docx` mục 2.3 vs 2.4):
   - **Lỗi:** Mục 2.3 khẳng định bắt buộc `Δr < λ/4 ≈ 1.29 cm` (`12 điểm/lá` cho UAV), nhưng mục 2.4 cho Chim lại dùng `5–9 điểm` trên cánh `0.30 m` (`Δr = 3.33–6.0 cm`, gấp `2.6–4.6×` ngưỡng `λ/4`) mà không giải thích.
   - **Cách sửa:** Khi đồng bộ theo `main` (`points_per_blade = 1` ở mũi lá, tổng `9` điểm theo `Agreement.xlsx`), ghi rõ đây là **mô hình điểm tán xạ mũi lá (tip-scatterer model)** để tuân thủ quy ước `5–9 điểm`: không mô phỏng hiện tượng lóe sáng thanh liền (blade flash), nhưng vẫn sinh đầy đủ các vạch phổ HERM tại bội `N_b · f_rot` theo khai triển hàm Bessel `J_n(β)`. Nếu muốn nhắc tới mô hình thanh liền `Δr < λ/4`, chỉ nên đặt ở phần *Giới hạn mô hình & Hướng mở rộng*.

4. **Mô tả chưa chuẩn tham số `blade_amp_rel_body = 0.25`** (`Physical_parameters_theory.docx` mục 2.3):
   - **Lỗi:** Gọi là *"biên độ của mỗi điểm trên cánh so với thân"*.
   - **Cách sửa:** Đây là tổng biên độ tương đối của **cả một lá cánh** so với thân (trong code `generate_baseline.py`, mỗi điểm được chia `a_pt = 0.25 / M`; với `M = 1` ở mũi lá thì biên độ điểm mũi lá bằng `0.25`).

### 1.4. Các lỗi Lý thuyết DSP & Toán học (bắt buộc sửa)

1. **Nhầm phương sai (variance) với độ lệch chuẩn (standard deviation)** (`DSP_parameters_theory.docx` mục 3.2):
   - **Lỗi:** Ghi phép trung bình `M_eff` khung làm giảm **phương sai** theo hệ số `1 / √M_eff`.
   - **Sửa:** **Phương sai** giảm theo **`1 / M_eff`** (`Var = μ_n² / M_eff`); **độ lệch chuẩn `σ_n`** mới giảm theo **`1 / √M_eff`**.

2. **Mâu thuẫn về tác dụng của `overlap = 75%` với xung lóe cánh `4.17 ms`** (`DSP_parameters_theory.docx` bảng 1.2):
   - **Lỗi:** Giải thích chọn chồng lấp `75%` (`hop = 32`, `Δt = 3.2 ms`) để *"không bỏ sót các xung lóe cánh ngắn `4.17 ms` của UAV"*.
   - **Sửa:** Cửa sổ STFT dài **`12.8 ms` (> 3 lần chu kỳ lóe `4.17 ms`)** và tốc độ khung **`fs/hop = 312.5 Hz < 2 × 240 = 480 Hz`** (bị aliasing theo trục thời gian khung) nên STFT ở `10 kHz` **không** bắt từng xung lóe thời gian rời rạc — chính vì vậy spectrogram UAV hiện thành **các đường ngang HERM liên tục**. Lý do thực sự chọn `overlap = 75%` là đảm bảo điều kiện **COLA** của cửa sổ Hann, bù suy hao biên cửa sổ, mịn hóa ảnh phổ và giảm phương sai ước lượng phổ trung bình theo phương pháp Welch.

3. **Nhầm "độ phân giải tần số thực" với "bước lưới bin sau zero-padding"** (`DSP_parameters_theory.docx` bảng 1.2; `Physical_parameters_theory.docx` mục 1.3):
   - **Lỗi:** Gọi `Δf = 39.0625 Hz/bin` là *"độ phân giải sau zero-padding 2×"*.
   - **Sửa:** Zero-padding chỉ giảm **bước lưới tần số (bin spacing / nội suy)** từ `78.125 Hz` xuống `39.0625 Hz`, **không** tăng độ phân giải tần số thực. Độ phân giải thực do `nperseg = 128` và cửa sổ Hann quyết định: độ rộng `-3 dB` khoảng **`112.5 Hz`**, nửa độ rộng búp chính (đến điểm 0 đầu tiên) là **`156.25 Hz`**. (Lưu ý khi `f_rot = 80 Hz`, khoảng cách vạch HERM `160 Hz` gần sát `156.25 Hz` nên trên STFT vạch sẽ mờ hơn so với FFT toàn khung `1.0 s`).

4. **Các điểm lỗi của thuật toán cũ (sẽ tự biến mất khi cập nhật theo `cuas_detector.py` trên `main`):**
   - *Ước lượng sàn nhiễu `percentile 20`:* Khi UAV phủ `70%` băng, phân vị 20% toàn phổ thực chất là phân vị `66.7%` của riêng bin nhiễu; chia thêm hệ số hiệu chỉnh Welch làm `μ̂_n` bị lệch tăng `~10.7%`.
   - *Hàm `confidence_score = clip(0.55 + 0.44·tanh(margin), 0.50, 0.995)`:* Với `margin ≥ 0`, giá trị luôn nằm chặt trong `[0.55, 0.99)` (2 cận `clip` thừa) và tại biên `B_mD = T0` lại cho `0.55` thay vì `0.50`. *(Trên `main`, hàm sigmoid `1/(1 + exp(-|B-T0|/(0.1·T0)))` đã cho đúng `0.50` tại `B = T0`.)*
   - *Dải quét `f_rot ∈ [75, 135] Hz`:* Khóa quá sát dữ liệu sinh `[80, 130] Hz` và chưa chống khóa bội trên `2·f_rot`. *(Trên `main`, `cuas_detector.py` đã quét `[20, 600] Hz` và trừ nền giữa vạch ở `q ∈ {1/4, 1/3, 1/2, 2/3, 3/4}`.)*

5. **Chi tiết kỹ thuật nhỏ cần viết nhất quán** (`DSP_parameters_theory.docx`):
   - `scipy.signal.stft(..., window="hann")` dùng **periodic Hann** (`cos(2πn / 128)`), không phải symmetric Hann (`/ 127`).
   - Dải tần Nyquist rời rạc khi `nfft = 256` chẵn là **`[-5,000, +4,960.9375] Hz`** (`[-fs/2, +fs/2)`), không ghi ngoặc đóng `[..., +5,000]`.
   - Làm rõ `B_mD` là **khoảng trải (span)** `f_max - f_min` giữa bin hoạt động thấp nhất và cao nhất, không đồng nhất với tổng số bin vượt ngưỡng (`active_bin_count`).

### 1.5. Mâu thuẫn nội tại giữa 2 file & lỗi trình bày

1. **Nhầm tập Calibration thành tập Baseline** (`Physical_parameters_theory.docx` mục 1.4):
   - File Vật lý ghi nhầm số liệu của tập Calibration (`Chim max 742.2 Hz`, `UAV min 2,929.7 Hz`) là của tập Baseline, rồi tự suy diễn lý do lệch `6,000 Hz vs 2,930 Hz` — trong khi file DSP cho thấy trên tập Baseline cũ UAV thực đo là `5,938–6,250 Hz` (khớp sát lý thuyết `6,060 Hz`).
   - **Sửa:** Thay toàn bộ phần đối chiếu thực nghiệm bằng kết quả thực của `main` (`train`: Chim `0–547 Hz`, UAV `3,945–7,773 Hz`, `T0 = 2,246.1 Hz`; `eval`: `Acc = 100%` trên mọi `T0 ∈ (390.6, 4,648.4) Hz`, `ROC-AUC = 1.000`, `f_rot MAE = 0.034 Hz`).
2. **Thống nhất hằng số `c` và con số tính toán:** Dùng thống nhất `c = 299,792,458 m/s` (khớp `C0` trong `cuas_common.py`, `λ = 0.051688 m`), bỏ con số lệch `3,029.3 Hz` và bỏ việc song song 2 giá trị `T0` (`1,834.06` vs `1,897.7`).
3. **Sửa lỗi hiển thị công thức thô trong Word:**
   - `Physical_parameters_theory.docx` (mục 1.4, 2.2): sửa chuỗi thô `` `$100\%$` `` → `100%`.
   - `DSP_parameters_theory.docx` (tiêu đề bảng mục 4): sửa lỗi copy-paste lặp 3 lần `` `BmDB_{mD}BmD` `` và `` `(TP,TN,FP,FNTP, TN, FP, FNTP,TN,FP,FN)` ``.

---

## 2. Kiểm kê hiện trạng Repo trước tuần cuối

| Hạng mục | Trạng thái hiện tại | Mức độ ưu tiên |
|---|---|---|
| Baseline pipeline (`generate_baseline.py`, `cuas_detector.py`, `evaluate.py`, `run_all.sh`) | **Đã hoàn thiện & chạy ổn** (`Acc 100%`, `AUC 1.000`, `MAE 0.034 Hz`) | Bảo trì & kiểm thử tái lập |
| `docs/Physical_parameters_theory.docx` & `DSP_parameters_theory.docx` | **Lệch code `main` + nhiều lỗi lý thuyết** (mục 1) | **Rất cao** |
| `src/data_generator/advanced/` & `data/advanced/` + **Challenge Data trên Drive** | **Đang trống** (bắt buộc theo `README.md`) | **Rất cao** |
| Kiểm thử chéo thuật toán trên dữ liệu Advanced & dữ liệu các nhóm khác | **Chưa có kết quả** (cần test clutter, rotor lệch tốc độ, `fs` khác) | **Rất cao** |
| `reports/` (Báo cáo kỹ thuật chính thức) | **Đang trống** | **Rất cao** |
| `slides/` (Slide thuyết trình + PDF) | **Đang trống** | **Rất cao** |
| `GROUP_INFO.md` (thông tin thành viên, MSSV, GitHub, phân công) | **Đang trống 100%** | **Cao** (dễ mất điểm oan) |
| `logs/work/work_log.md` & `logs/meetings/` | `work_log.md` đang ghi **bản code cũ**; `meetings/` **chưa có biên bản nào** | **Cao** |
| `AI_USAGE.md` & `configs/project.yaml` | Thiếu tên đại diện nhóm; `project.yaml` còn `advanced_generator_command: "TODO"` | **Trung bình – Cao** |

---

## 3. Phân công công việc Tuần cuối (chia theo 4 mảng chuẩn `GROUP_INFO.md`)

> *Nếu nhóm có **4 người**: mỗi người phụ trách chính 1 mảng. Nếu nhóm có **5 người**: tách Mảng 4 thành **4A (Sửa 2 file docs + Viết Báo cáo kỹ thuật)** và **4B (Làm Slide + Quản trị repo/logs/GROUP_INFO + Điều phối buổi thử thuyết trình)**.*

### Mảng 1 — Data Generator & Challenge Data (Advanced)
- **Mục tiêu:** Lấp đầy `src/data_generator/advanced/` và phát hành bộ **Challenge Dataset** thực tế cho các nhóm khác trên Google Drive chung (`Projects/Project-1/Team-3C/`).
- **Đầu việc cụ thể:**
  1. Thiết kế bộ sinh dữ liệu nâng cao `src/data_generator/advanced/generate_advanced.py` với **3–4 kịch bản khó nhưng thực tế** (vẫn giữ chuẩn CSV `t_s, I, Q`, `fs = 10 kHz`, `1.0 s`):
     - **Kịch bản A (Clutter địa hình):** thêm phản xạ địa vật băng hẹp quanh `0 Hz` (ví dụ dải `±5..20 Hz`, tỷ số SCR thấp/trung bình) + lớp `clutter` thuần nếu nhóm muốn test đủ ma trận 3×3 (`uav / bird / clutter`).
     - **Kịch bản B (UAV thực tế hơn):** 4 rotor có tốc độ quay lệch nhau `±2–5%` (mô phỏng cân bằng bay) và/hoặc đa điểm tán xạ dọc lá cánh, góc ngẩng cao hơn hoặc `SNR` thấp xuống `-8 dB`.
     - **Kịch bản C (Chim khó):** chim sải cánh lớn (`0.45–0.55 m`) vỗ nhanh (`6–7 Hz`) để đẩy `B_mD` chim lên cao hơn, và chim bay lượn ít vỗ cánh (`f_flap` thấp hoặc gián đoạn).
  2. Xuất tập Challenge Dataset + viết `README.md` và `manifest` giải thích rõ cấu hình, định dạng và **vì sao kịch bản thực tế** (theo yêu cầu trong `README.md`).
  3. Upload Challenge Dataset lên Google Drive chung đúng cấu trúc thư mục; cập nhật `src/data_generator/advanced/README.md` và dòng `advanced_generator_command` trong `configs/project.yaml`.
- **Tiêu chí xong (DoD):** Chạy `validate_dataset.py` trên tập Advanced đạt `0` mẫu lỗi định dạng; link Drive có đủ CSV + `README.md` + `manifest` (không lộ file `_gt.json` vào thư mục công khai nếu quy định thi đấu giấu nhãn, hoặc tách riêng theo hướng dẫn giảng viên).

### Mảng 2 — Algorithm Robustness & Cross-Team Testing
- **Mục tiêu:** Đảm bảo thuật toán chạy bền vững không chỉ trên Baseline mà cả trên **Advanced** và **dữ liệu của các nhóm khác**.
- **Đầu việc cụ thể:**
  1. Tải Challenge Dataset của các nhóm khác từ Google Drive chung, chạy thử `run_batch.py --data-dir <thư mục nhóm bạn>` và kiểm tra các ca lỗi (ví dụ `fs = 100 kHz` thay vì `10 kHz`, định dạng `.npy`/`.json`, hoặc có clutter).
  2. **Gia cố điểm yếu của `cuas_detector.py` khi gặp kịch bản nâng cao:**
     - *Clutter quanh `0 Hz`:* Hiện `estimate_body_doppler()` lấy `argmax(Pm)` (chỉ trừ DC tĩnh `mean(x)`), nên nếu gặp clutter băng hẹp quanh `0 Hz` có năng lượng lớn hơn thân mục tiêu, thuật toán có nguy cơ khóa nhầm `f_body ≈ 0 Hz`. Cần bổ sung bộ lọc triệt clutter băng hẹp (MTI / notch quanh `0 Hz`) hoặc tách trường hợp `clutter` nếu có lớp thứ 3.
     - *4 rotor lệch tốc độ nhẹ:* Kiểm tra độ chính xác của `estimate_rotor_freq()` khi vạch phổ 4 rotor hơi lệch nhau; điều chỉnh độ rộng cửa sổ `w_hz` nếu cần.
     - *Khác `fs` (nếu nhóm khác nộp `100 kHz`):* Kiểm tra khả năng tự thích ứng ngưỡng `T0` hoặc lưu ý rõ giới hạn tương thích.
  3. Chạy lại `calibrate_threshold.py`, `run_batch.py`, `plot_examples.py` để cập nhật hình minh họa mới nhất.
- **Tiêu chí xong (DoD):** Có bảng kết quả so sánh trước/sau cải tiến trên cả Baseline (`100%`), Advanced của nhóm, và ít nhất 1–2 bộ dữ liệu của nhóm khác; không làm giảm kết quả Baseline.

### Mảng 3 — Evaluator, Stress-Test & Verification
- **Mục tiêu:** Khóa toàn bộ số liệu đánh giá cuối cùng và chứng minh hệ thống tái lập sạch 100%.
- **Đầu việc cụ thể:**
  1. Chạy `evaluate.py` cho tập **Baseline** và tập **Advanced** → xuất đầy đủ `metrics.json`, `results.csv`, `roc_curve.csv`, `confusion_matrix.png`, `accuracy_vs_snr.png`, `roc_auc.png` vào `artifacts/evaluation/` (tách thư mục con `baseline/` và `advanced/` nếu cần để không ghi đè).
  2. Tạo/chạy bộ test minh chứng cho **4 mã lỗi validator** (`mismatch_id`, `invalid_tensor_shape`, `corrupted_data_nan`, `out_of_range_parameter`) và exit code (`0 / 2 / 3`), lưu bằng chứng chạy thực tế (log/ảnh chụp) đưa vào báo cáo.
  3. Kiểm thử tái lập toàn bộ từ đầu trên môi trường sạch (Windows PowerShell và/hoặc `./run_all.sh`): clone/chạy lại mọi lệnh trong `README.md` và `docs/usage.md`, đảm bảo không lỗi đường dẫn, không thiếu thư viện trong `requirements.txt`, không có file rác/file quá nặng commit nhầm.
- **Tiêu chí xong (DoD):** Toàn bộ số liệu trong `artifacts/evaluation/`, `README.md`, báo cáo và slide **khớp từng chữ số**; mọi lệnh trong `README.md` chạy thành công từ đầu đến cuối.

### Mảng 4 — Documentation, Report, Slides & Project Governance
- **Mục tiêu:** Hoàn thiện toàn bộ tài liệu nộp bài, slide thuyết trình và hồ sơ quản lý dự án.
- **Đầu việc cụ thể:**
  1. **Sửa 2 file `docs/Physical_parameters_theory.docx` và `docs/DSP_parameters_theory.docx`** theo đầy đủ checklist ở Mục 1 (đồng bộ 100% theo `main`, sửa sạch lỗi vật lý/DSP/công thức/trình bày).
  2. **Viết Báo cáo kỹ thuật hoàn chỉnh (`reports/`)** (nộp bản `.pdf` kèm file nguồn):
     - Chương 1: Tổng quan bài toán C-UAS & Thỏa thuận Baseline v1.0 (`Agreement.xlsx`).
     - Chương 2: Cơ sở vật lý & Mô hình sinh dữ liệu (Baseline + Advanced/Challenge).
     - Chương 3: Thiết kế thuật toán thuần DSP (`STFT → Body Doppler → HPF 50 Hz → Bandwidth B → T0 → HERM Comb f_rot`) & cải tiến cho kịch bản nâng cao.
     - Chương 4: Kết quả thực nghiệm (Baseline, Advanced, Cross-team, ROC–AUC, Accuracy vs SNR, Rotor MAE, kiểm thử validator) & Phân tích giới hạn.
     - Chương 5: Kết luận & Phân công đóng góp thành viên.
  3. **Làm Slide thuyết trình (`slides/`, `.pptx` + `.pdf`)** — khoảng 12–15 slide, chữ ngắn gọn, ưu tiên sơ đồ pipeline và hình thực nghiệm từ `artifacts/`.
  4. **Hoàn thiện giấy tờ bắt buộc trên repo:**
     - Điền đầy đủ `GROUP_INFO.md` (tên, MSSV, GitHub, người liên hệ, phân công).
     - Cập nhật `AI_USAGE.md` (ghi tên `Team representative` và bổ sung log tuần cuối).
     - Cập nhật `logs/work/work_log.md` (bổ sung mốc merge `8c4178c` ngày 2026-12-09 và toàn bộ công việc tuần cuối) và tạo ít nhất **2 biên bản họp** trong `logs/meetings/` (họp đầu tuần chốt kế hoạch + họp cuối tuần duyệt báo cáo/dry-run).
- **Tiêu chí xong (DoD):** Không còn file template trống hoặc ghi `TODO`; 2 file `.docx`, báo cáo và slide không còn mâu thuẫn số liệu.

---

## 4. Lộ trình thực hiện 7 ngày (Tuần cuối)

| Ngày | Mốc chính (Milestone) | Công việc trọng tâm theo mảng |
|---|---|---|
| **Ngày 1 (T2)** | **Chốt chuẩn `main` & Khởi động** | Cả nhóm họp 30 phút chốt chuẩn `main`, điền `GROUP_INFO.md`, lập biên bản họp #1. Mảng 1 chốt thiết kế kịch bản Advanced; Mảng 4 bắt đầu sửa 2 file `.docx` & dựng mục lục báo cáo. |
| **Ngày 2 (T3)** | **Hoàn thiện code Advanced** | Mảng 1 code xong `generate_advanced.py` và sinh bộ dữ liệu thử nghiệm. Mảng 2 tải dữ liệu nhóm khác (nếu có) và test điểm yếu của `cuas_detector.py`. Mảng 3 viết test cho 4 mã lỗi validator. |
| **Ngày 3 (T4)** | **Data Freeze (Khóa dữ liệu)** | Mảng 1 chốt Challenge Dataset + `README/manifest`, upload lên Google Drive chung. Mảng 2 hoàn thiện cải tiến thuật toán trên cả Baseline + Advanced + Cross-team. Mảng 4 sửa xong 2 file `.docx`. |
| **Ngày 4 (T5)** | **Code Freeze (Khóa code & số liệu)** | Mảng 2 chốt code cuối. Mảng 3 chạy full evaluation cho Baseline + Advanced + Cross-team, xuất toàn bộ bảng biểu & đồ thị cuối vào `artifacts/`, test chạy sạch mọi lệnh trong `README.md`. |
| **Ngày 5 (T6)** | **Hoàn thiện Báo cáo & Slide** | Mảng 4 ráp số liệu chốt vào Báo cáo (`reports/`) và Slide (`slides/`); cập nhật `work_log.md`, `AI_USAGE.md`, `configs/project.yaml`. |
| **Ngày 6 (T7)** | **Cross-Review & Dry-Run bảo vệ** | Cả nhóm đọc chéo báo cáo/slide, kiểm tra link Drive & repo; chạy thử thuyết trình bấm giờ + tập trả lời câu hỏi phản biện cá nhân (Mục 5); lập biên bản họp #2. |
| **Ngày 7 (CN)** | **Đóng gói & Nộp bài** | Chỉnh sửa nhỏ sau dry-run, xuất bản PDF cuối cho báo cáo & slide, chạy kiểm tra checklist nộp bài, push bản sạch lên GitHub trước hạn ít nhất 4–6 giờ. |

---

## 5. Bộ câu hỏi trọng tâm ôn tập bảo vệ cá nhân (Individual Questioning)

Theo cam kết ở `AI_USAGE.md`, mọi thành viên đều phải tự giải thích được nguyên lý và kết quả. Cả nhóm cần thống nhất câu trả lời chuẩn cho các câu dễ bị hỏi xoáy sau:

1. **Vì sao đổi `fs` từ `100 kHz` (trong `Agreement.xlsx`) xuống `10 kHz`?**
   - Với I/Q phức (`±fs/2 = ±5 kHz`), Doppler lớn nhất (thân `≤ 580 Hz` + mũi cánh `≤ 3,793 Hz` ≈ `4.37 kHz < 5 kHz`) vẫn không bị aliasing, dư `> 600 Hz`. Trong khi đó STFT cố định `nperseg = 128`: ở `100 kHz` cửa sổ chỉ dài `1.28 ms` (bước bin `390.6 Hz`, độ phân giải ~`1.56 kHz` → làm nhòe toàn bộ phổ chim `≤ 380 Hz`), còn ở `10 kHz` cửa sổ `12.8 ms` (bin `39.06 Hz`, độ phân giải ~`112–156 Hz`) tách rất rõ băng thông micro-Doppler chim và drone, lại giảm 10 lần dung lượng dữ liệu.
2. **Zero-padding `nperseg = 128 → nfft = 256` có tăng độ phân giải tần số không?**
   - **Không.** Nó chỉ làm mịn bước lưới (nội suy phổ từ `78.125 Hz` xuống `39.0625 Hz/bin`). Độ phân giải thực do độ dài cửa sổ `12.8 ms` và dạng cửa sổ Hann quyết định (`-3 dB ≈ 112.5 Hz`).
3. **Vì sao trên Spectrogram UAV ở `10 kHz` thấy các đường ngang HERM thay vì đường sin hay từng xung lóe thời gian?**
   - Vì thời lượng cửa sổ `12.8 ms` dài hơn chu kỳ lặp cánh (`1 / (2·f_rot) ≈ 3.85–6.25 ms`), nên mỗi khung STFT tích phân trọn nhiều lần quay → phân giải theo miền tần số thành các vạch hài cách đều `Δ = N_b · f_rot`.
4. **Vì sao không ước lượng `f_rot` bằng cách đo chu kỳ biến thiên theo trục thời gian của STFT?**
   - Vì tốc độ khung STFT ở `10 kHz` là `fs / hop = 312.5 Hz`, nhỏ hơn tần số Nyquist `2 · Δ = 320–520 Hz` → bị aliasing. Do đó phải đo khoảng cách vạch `Δ` trực tiếp trên phổ FFT dài `1.0 s` (bước lưới ~`1 Hz`) kết hợp trừ mức nền giữa các vạch (`q ∈ {1/4, 1/3, 1/2, 2/3, 3/4}`) để tránh chọn nhầm bội số `2Δ, 3Δ` hoặc ước số `Δ/2, Δ/3`.
5. **Khác biệt giữa `aspect angle` và `elevation angle` ảnh hưởng thế nào đến Doppler thân và micro-Doppler?**
   - `aspect angle` chi phối Doppler thân (`cos(aspect)·cos(el)`); còn rotor quay `360°` nằm ngang nên độ rộng micro-Doppler rotor chi phối bởi **`cos(elevation)`** (vẫn rõ ngay cả khi drone bay cắt ngang `aspect = 90°`). Cánh chim vỗ lên–xuống nên phụ thuộc `sin(el)` và `sin(aspect)·cos(el)`.
6. **Điều gì xảy ra nếu gặp clutter mạnh, chim bay lượn không vỗ cánh, hoặc SNR rất thấp (`-10 dB`)?**
   - Trình bày thẳng thắn giới hạn của thuật toán thuần DSP (`B_mD` thu hẹp ở SNR rất thấp khi cánh chìm dưới nhiễu; chim lượn mất micro-Doppler; clutter quanh `0 Hz` cần lọc MTI trước khi tìm `f_body`) và giải pháp nhóm đã kiểm chứng ở phần Advanced.

---

## 6. Checklist rà soát trước giờ nộp

- [ ] `GROUP_INFO.md` và `AI_USAGE.md` đã điền đầy đủ tên, MSSV, GitHub, người đại diện.
- [ ] `docs/Physical_parameters_theory.docx` và `docs/DSP_parameters_theory.docx` đã sửa hết các lỗi ở Mục 1 và khớp 100% với code `main`.
- [ ] `src/data_generator/advanced/` hoạt động và Challenge Dataset đã upload lên Google Drive kèm `README.md` / `manifest`.
- [ ] `configs/project.yaml`, `logs/work/work_log.md`, `logs/meetings/` đã cập nhật đầy đủ, không còn `TODO`.
- [ ] `reports/` có báo cáo kỹ thuật bản cuối (`.pdf`) và `slides/` có slide thuyết trình (`.pptx` + `.pdf`).
- [ ] Chạy lại toàn bộ lệnh trong `README.md` từ đầu không báo lỗi; toàn bộ số liệu giữa code, `artifacts/`, báo cáo và slide thống nhất 100%.
