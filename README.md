# C-UAS Micro-Doppler Radar Detection — Nhóm 3C (DSP Project)

Kho mã nguồn, dữ liệu, tài liệu kỹ thuật và kết quả kiểm chứng của **Nhóm 3C** cho bài toán phát hiện và phân loại mục tiêu bay tầm thấp (**UAV 4 cánh `uav`** vs. **Chim `bird`**, có phòng thủ **nhiễu địa vật `clutter`**) bằng tín hiệu **Radar Continuous Wave (CW) Doppler** sử dụng **thuần Xử lý Tín hiệu Số (DSP)**.

---

## Cấu trúc thư mục

```text
.
├── GROUP_INFO.md                 # Thông tin thành viên nhóm 3C và phân công
├── AI_USAGE.md                   # Khai báo sử dụng công cụ AI và cách kiểm chứng
├── Agreement.xlsx                # Bảng thống nhất thông số Baseline giữa 3 nhóm
├── README.md                     # Tài liệu tổng quan và danh mục lệnh chạy
├── requirements.txt              # Thư viện Python (numpy, scipy, matplotlib)
├── run_all.sh                    # Chạy trọn bộ pipeline Baseline v1.0
├── configs/
│   ├── baseline_generator.json   # Cấu hình sinh dữ liệu Baseline v1.0
│   ├── advanced_generator.json   # Cấu hình sinh dữ liệu Advanced 3C (f_rot 50–150 Hz, 100 mẫu .npy)
│   ├── stft_baseline.json        # Cấu hình thuật toán Baseline (STFT Hann 128/96/32/256, T0 = 2246.1 Hz)
│   ├── stft_advanced.json        # Cấu hình thuật toán Advanced tích hợp (50–150 Hz + Clutter 3A + Lược hài 3B)
│   └── project.yaml              # Khai báo giao diện, môi trường và lệnh chạy chuẩn
├── docs/                         # Đặc tả mô hình vật lý, giao diện, hướng dẫn sử dụng & báo cáo phân tích
├── src/
│   ├── common/                   # Thư viện dùng chung (đọc/ghi .npy & .csv, STFT, validator 4 điều kiện)
│   ├── data_generator/           # baseline/ (20 mẫu .csv) và advanced/ (100 mẫu .npy + xuất Challenge)
│   ├── algorithm/                # cuas_detector.py, run_detection.py, run_batch.py, calibrate_threshold.py, plot_examples.py
│   └── evaluator/                # evaluate.py, validate_dataset.py, run_advanced_experiment.py
├── data/
│   ├── baseline/                 # 20 mẫu Baseline (.csv)
│   ├── advanced/rotor_50_150/    # 100 mẫu Advanced nhóm 3C (.npy + manifest.json)
│   └── tests/                    # Ground truth (*_gt.json) cho Baseline và Advanced
├── reports/                      # Báo cáo kỹ thuật chính thức
├── slides/                       # Slide thuyết trình bảo vệ
├── logs/
│   ├── meetings/                 # Biên bản họp nhóm
│   └── work/                     # Nhật ký công việc theo ngày
└── artifacts/                    # Dự đoán, bảng chấm điểm, biểu đồ và gói Challenge (eval/ + dap_an/)
```

---

## Tóm tắt kỹ thuật & Kết quả thực tế đã kiểm chứng

### 1. Baseline v1.0 (3 nhóm thống nhất)
- **Radar & tín hiệu:** CW, $f_c = 5.8\text{ GHz}$ ($\lambda = 5.17\text{ cm}$), **$f_s = 10\text{ kHz}$** (I/Q phức, dải Doppler $\pm 5\text{ kHz}$), thời lượng $T = 1.0\text{ s}$ ($10\,000$ mẫu), nhiễu phức Gauss (AWGN), `SNR ∈ [-5, 20] dB`, `clutter = 0`.
- **Mục tiêu Baseline:** UAV 4 cánh bay thẳng đều (`9` điểm: `1` thân + `4×2` mũi lá, `f_rot ∈ [80, 130] Hz`, `L = 0.12 m`); Chim 2 cánh vỗ `5 Hz` (`15°–45°`, `5/7/9` điểm).
- **STFT chốt (không đổi):** cửa sổ `Hanning`, `nperseg = 128`, `noverlap = 96` (`75%`), `hop_size = 32`, `nfft = 256` ($\Delta f = 39.06\text{ Hz/bin}$).
- **Thuật toán Baseline (`configs/stft_baseline.json`):** `STFT → ước lượng f_body → lọc thông cao Butterworth bậc 4 (50 Hz) tách micro-Doppler → đo Bandwidth B (median + 3 dB) → B > T0 (2246.1 Hz) ? uav : bird → ước lượng f_rot từ khoảng cách vạch phổ FFT 1 s`.

### 2. Mở rộng Advanced của Nhóm 3C (`rotor_50_150`) & Thuật toán tích hợp (`configs/stft_advanced.json`)
Theo phân công giữa 3 nhóm (3A: Clutter, 3B: 100 điểm phản xạ `hard_100pts`, **3C: mở rộng tốc độ quay cánh quạt UAV**):
- **Dữ liệu mở rộng 3C (`data/advanced/rotor_50_150/`):** mở rộng gấp đôi dải `f_rot` sang **`[50, 150] Hz`** (`3,000–9,000 RPM`, tổng Doppler cực đại $\approx 4,940\text{ Hz} < 5,000\text{ Hz}$ bám sát trần Nyquist), xuất chuẩn **100 mẫu `.npy`** (`50 uav + 50 bird`, `complex64`, `[1, 10000]`) + `manifest.json`.
- **Thuật toán Advanced tích hợp ([cuas_detector.py](src/algorithm/cuas_detector.py) & [stft_advanced.json](configs/stft_advanced.json)):**
  1. **Tối ưu dải rộng `50–150 Hz`:** hạ `T0 = 1464.8 Hz`, ước lượng sàn nhiễu phân vị `20%` (`+2.2 dB`), mở vùng quét vạch phổ `fmin = 80 Hz`, `rotor_search_hz = [95, 305] Hz`, hệ số phạt giữa vạch `1.15`.
  2. **Phòng thủ Clutter thích nghi & Dải thông an toàn (cho nhóm 3A):** `_detect_clutter_edge_hz()` kiểm tra đối xứng hai phía quanh `0 Hz` để chỉ bật lọc chặn clutter (`suppress_clutter`) khi thực sự có clutter; `_passband_ref()` giới hạn ước lượng sàn nhiễu trong dải thông `|f| ≤ 0.40·fs` (`±4.0 kHz`) để miễn nhiễm với vùng suy giảm stopband của bộ lọc thông thấp máy thu (`±4.4 kHz`); đặt `clutter_class_enabled = false` để đầu ra luôn thuộc đúng 2 lớp `{"uav", "bird"}`.
  3. **Lược vạch phổ điều hòa trừ khe trống làm tiêu chí phân loại chính (`harmonic_primary = true`, đối phó đồng thời 3A & 3B):** `harmonic_gap_comb_score()` kết hợp Welch PSD (`nperseg = 1024`, $\Delta f = 4.88\text{ Hz}$) và FFT dài 1 s ($\Delta f \approx 0.31\text{ Hz}$), đo độ nổi hai vai & trừ mức lấp khe trống giữa các vạch hài (`w_thr = 2.0`, `hr_thr = 1.5`) — vừa miễn nhiễm hoàn toàn với đuôi phổ trơn của clutter AR(1) (3A), vừa khôi phục các UAV dồn biên độ về gốc lá làm co hẹp `B` (3B), kết hợp `_refine_spacing_1s()` để ước lượng `f_rot` băng hẹp.

### 3. Bảng tổng hợp kết quả đo thực tế (320 mẫu từ 4 bộ dữ liệu)

| Tập dữ liệu | Cấu hình | Hợp lệ | Accuracy | `uav` F1 | `bird` F1 | `rotor_freq` MAE | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline v1.0** (`20` mẫu `.csv`) | `stft_baseline.json` | `20/20` | **100.0%** | `1.000` | `1.000` | `0.034 Hz` | `ROC–AUC = 1.000` |
| **Baseline v1.0** (`20` mẫu `.csv`) | `stft_advanced.json` | `20/20` | **100.0%** | `1.000` | `1.000` | `0.028 Hz` | `20/20` (`0` lỗi) |
| **3C `rotor_50_150`** (`100` mẫu `.npy`) | `stft_baseline.json` | `100/100` | `99.0%` | `0.990` | `0.990` | `4.686 Hz` | `RMSE 32.59 Hz`, `AUC 0.990` |
| **3C `rotor_50_150`** (`100` mẫu `.npy`) | `stft_advanced.json` | `100/100` | **100.0%** | `1.000` | `1.000` | **`0.031 Hz`** | `RMSE 0.037 Hz`, `AUC 1.000` |
| **3B `hard_100pts`** (`100` mẫu `.npy`, đáp án thật) | `stft_baseline.json` | `100/100` | `58.0%` | `0.276` | `0.704` | — | Chỉ bắt `8/50` UAV do dồn gốc lá |
| **3B `hard_100pts`** (`100` mẫu `.npy`, đáp án thật) | **`stft_advanced.json`** | `100/100` | **`97.0%`** | **`0.969`** | **`0.971`** | **`0.144 Hz`** | `47/50` UAV (`P=1.000`), **`50/50` chim** |
| **3A `advanced_dataset`** (`100` mẫu clutter AR(1), đáp án thật) | `stft_baseline.json` | `100/100` | `85.0%` | `0.862` | `0.835` | `8.414 Hz` | `clutter high` tụt xuống `62.5%` |
| **3A `advanced_dataset`** (`100` mẫu clutter AR(1), đáp án thật) | **`stft_advanced.json`** | `100/100` | **`100.0%`** | **`1.000`** | **`1.000`** | **`0.339 Hz`** | **`none 24/24`, `low 26/26`, `med 26/26`, `high 24/24`** |

**Tổng hợp 4 bộ dữ liệu thực tế (`320` mẫu):** **`317/320` (`99.1%`)**, đạt **`160/160` (`100.0%`) trên lớp chim (`0` dương tính giả)**!

---

## Challenge data for other teams

Dữ liệu thách đấu được chia sẻ qua [Google Drive chung của lớp](https://drive.google.com/drive/folders/1ITuDtuFODzus5bAaQVihR5sXhCHIapS5?usp=sharing) theo thư mục `Projects/Project-1/Team-3C/`.

Gói Challenge của Nhóm 3C (`artifacts/challenge_Team-3C/`, xuất bằng cờ `--export-challenge`, không commit lên Git để tránh trùng dung lượng) gồm 2 thư mục đồng bộ cấu trúc với nhóm 3B:
- `eval/`: `100` file `STR_20261215_401.npy` … `500.npy` (`complex64`, `[1, 10000]`), `manifest.json` (`fs_hz = 10000.0`), `README.md` (**không chứa nhãn**).
- `dap_an/`: `dap_an.csv` (`filename,label_goc`), `thong_so_that.csv` (11 cột thông số thật), `gt/` (`100` file `*_gt.json`), `README.md`.

---

## Danh mục lệnh chạy đầy đủ

Tất cả các lệnh bên dưới chạy từ **thư mục gốc repo (`C-UAS-radar-detection/`)**. Hệ thống đọc/ghi song song cả **`.npy`** (`complex64 [1, 10000]` + `manifest.json`) lẫn **`.csv`** (3 cột `t_s, I, Q`).

### 1. Cài đặt môi trường
```bash
python -m pip install -r requirements.txt
```

### 2. Pipeline Baseline v1.0 (`.csv`, 20 mẫu đánh giá)
```bash
# Sinh dữ liệu baseline (eval: 20 mẫu trong data/baseline + data/tests; train: 100 mẫu trong data/train)
python src/data_generator/baseline/generate_baseline.py --split eval
python src/data_generator/baseline/generate_baseline.py --split train
# (Tùy chọn) sinh kèm file metadata <id>.json kiểu Baseline gốc:
python src/data_generator/baseline/generate_baseline.py --split eval --json

# Kiểm tra 4 điều kiện hợp lệ dữ liệu
python src/evaluator/validate_dataset.py

# Dò ngưỡng phân loại T0 trên tập train → ghi vào configs/stft_baseline.json
python src/algorithm/calibrate_threshold.py

# Chạy phát hiện 1 mẫu đơn lẻ (nhận .csv, .npy hoặc .json)
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.csv \
       --config configs/stft_baseline.json --output artifacts/predictions/STR_20261208_001.json

# Chạy phát hiện hàng loạt cả thư mục
python src/algorithm/run_batch.py --data-dir data/baseline \
       --config configs/stft_baseline.json --out-dir artifacts/predictions

# Chấm điểm → artifacts/evaluation/ (results.csv, metrics.json, confusion_matrix.png, roc_auc.png, accuracy_vs_snr.png)
python src/evaluator/evaluate.py

# Vẽ hình minh họa 4 bước pipeline & hình tổng quan 20 mẫu
python src/algorithm/plot_examples.py
python src/data_generator/baseline/plot_dataset_overview.py
```

Hoặc chạy toàn bộ pipeline Baseline trong 1 lệnh (Git Bash / Linux / macOS): `./run_all.sh` (≈ 25 giây).

### 3. Pipeline Advanced — Nhóm 3C (`rotor_50_150`, 100 mẫu `.npy` + `manifest.json`)
```bash
# Sinh tập đánh giá Advanced (100 mẫu .npy: 50 uav + 50 bird, f_rot ∈ [50, 150] Hz) → data/advanced/rotor_50_150/
python src/data_generator/advanced/generate_advanced.py --split eval

# (Tùy chọn) sinh tập train Advanced (100 mẫu, gitignored) để hiệu chỉnh lại T0 cho stft_advanced.json
python src/data_generator/advanced/generate_advanced.py --split train
python src/algorithm/calibrate_threshold.py --train-dir data/train_advanced/rotor_50_150 \
       --config configs/stft_advanced.json --fig artifacts/advanced/rotor_50_150/fig_T0_calibration.png

# (Tùy chọn) sinh bằng định dạng CSV hoặc ghi đè dải f_rot / số mẫu / seed
python src/data_generator/advanced/generate_advanced.py --split eval --format csv
python src/data_generator/advanced/generate_advanced.py --split eval --rotor-freq-min 50 --rotor-freq-max 150 --n-per-class 50 --seed 3401

# Chạy trọn gói 1 lệnh so sánh Trước vs. Sau (tự sinh data nếu chưa có → validate → detect → evaluate → plot)
#  • Trước nâng cấp (Baseline config → artifacts/advanced/rotor_50_150/stft_baseline/)
python src/evaluator/run_advanced_experiment.py --config configs/stft_baseline.json
#  • Sau nâng cấp (Advanced config → artifacts/advanced/rotor_50_150/stft_advanced/)
python src/evaluator/run_advanced_experiment.py --config configs/stft_advanced.json
#  • Ép sinh lại data mới trước khi chạy hoặc đổi tên thư mục kết quả:
python src/evaluator/run_advanced_experiment.py --config configs/stft_advanced.json --regenerate --tag my_run

# Chạy riêng từng bước trên tập Advanced (nếu muốn kiểm tra tách biệt)
python src/evaluator/validate_dataset.py --data-dir data/advanced/rotor_50_150 --gt-dir data/tests/advanced/rotor_50_150
python src/algorithm/run_batch.py --data-dir data/advanced/rotor_50_150 --config configs/stft_advanced.json \
       --out-dir artifacts/advanced/rotor_50_150/stft_advanced/predictions
python src/evaluator/evaluate.py --data-dir data/advanced/rotor_50_150 --gt-dir data/tests/advanced/rotor_50_150 \
       --pred-dir artifacts/advanced/rotor_50_150/stft_advanced/predictions \
       --out-dir artifacts/advanced/rotor_50_150/stft_advanced/evaluation
python src/algorithm/plot_examples.py --data-dir data/advanced/rotor_50_150 --gt-dir data/tests/advanced/rotor_50_150 \
       --config configs/stft_advanced.json --out artifacts/advanced/rotor_50_150/stft_advanced/fig_examples.png
python src/data_generator/baseline/plot_dataset_overview.py --data-dir data/advanced/rotor_50_150 \
       --gt-dir data/tests/advanced/rotor_50_150 --ncol 10 --out artifacts/advanced/rotor_50_150/fig_dataset_overview.png
```

### 4. Xuất gói Challenge Data của Nhóm 3C (gồm đủ `eval/` + `dap_an/`)
```bash
python src/data_generator/advanced/generate_advanced.py --split eval --export-challenge artifacts/challenge_Team-3C
```

### 5. Chạy test chéo trên Challenge Data của các nhóm khác (3B, 3A)
```bash
# Chạy 100 mẫu .npy của nhóm 3B (tự đọc fs = 10 kHz từ manifest.json)
# → xuất 100 file JSON + bảng tổng hợp predictions_3B.csv
python src/algorithm/run_batch.py --data-dir ../3B/eval --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3B --summary-csv artifacts/predictions_3B/predictions_3B.csv

# Chấm điểm khi đã có thư mục đáp án gt/ của nhóm 3B
python src/evaluator/evaluate.py --data-dir ../3B/eval --gt-dir ../Team-3B_hard_100pts_dap_an/gt \
       --pred-dir artifacts/predictions_3B --out-dir artifacts/evaluation_3B

# Chạy trên dữ liệu nhóm 3A đóng gói trong 1 file structured .npy (xuất chuẩn 2 cột predictions.csv)
python src/algorithm/run_batch.py --data-dir ../advanced_dataset/advanced_dataset.npy --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3A --summary-csv artifacts/predictions_3A/predictions.csv --submission-only

# Hoặc chạy thư mục .npy trần không có manifest.json (truyền rõ --fs):
python src/algorithm/run_batch.py --data-dir data/3A/eval --fs 10000 --config configs/stft_advanced.json \
       --out-dir artifacts/predictions_3A --summary-csv artifacts/predictions_3A/predictions.csv

# Chạy kiểm tra 1 mẫu .npy đơn lẻ
python src/algorithm/run_detection.py --input ../3B/eval/STR_20261216_101.npy \
       --config configs/stft_advanced.json --output artifacts/predictions_3B/STR_20261216_101.json
```

### 6. Interactive Web Showcase (100% Static — GitHub Pages)
Trang web tĩnh trực quan hóa toàn bộ dự án (chạy thuật toán DSP thật 1:1 với Python ngay trên trình duyệt bằng Web Worker, hỗ trợ song ngữ **Việt – Anh**, **Dark / Light Projector**, upload `.csv` / `.npy`, 4 mã lỗi Validator, Mô phỏng Radar 3D trực tiếp và Khám phá ROC–AUC):

- **Link GitHub Pages:** `https://t2uh-er.github.io/C-UAS-radar-detection/` *(kích hoạt 1 lần tại Repo Settings → Pages → Source: **GitHub Actions**)*
- **Xem trước cục bộ & cập nhật dữ liệu web:**
```bash
# Đóng gói lại dữ liệu web từ configs/, data/, artifacts/, GROUP_INFO.md
python src/web/build_static_data.py

# Kiểm chứng đối chiếu số học 1:1 giữa JS trình duyệt và Python (240 lượt)
python src/web/verify_dsp_parity.py

# Chạy HTTP server xem trước cục bộ → http://localhost:8080
python -m http.server -d web 8080
```

---

## Tài liệu liên quan
- Đặc tả mô hình tín hiệu & bảng tham số: [docs/data-model.md](docs/data-model.md)
- Đặc tả giao diện đầu vào/đầu ra & CLI: [docs/interface.md](docs/interface.md)
- Hướng dẫn chạy nhanh: [docs/usage.md](docs/usage.md)
- Chi tiết thuật toán DSP: [src/algorithm/README.md](src/algorithm/README.md)
- Chi tiết bộ sinh Advanced & Challenge: [src/data_generator/advanced/README.md](src/data_generator/advanced/README.md)
- Chi tiết trình chấm & chỉ số: [src/evaluator/README.md](src/evaluator/README.md)
