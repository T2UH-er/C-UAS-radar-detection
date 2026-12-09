# DSP Challenge — Team Repository Template

This repository stores all source code, data, documents, and evidence of the team’s work.

## Getting started

1. Rename the repository using your team/topic identifier.
2. Fill in [GROUP_INFO.md](GROUP_INFO.md).
3. Read [docs/interface.md](docs/interface.md) and complete your interface specification.
4. Update [configs/project.yaml](configs/project.yaml).
5. Put source code in src/, data in data/, reports in reports/, and slides in slides/.
6. Keep the work log up to date in logs/.

## Repository structure

```text
.
├── GROUP_INFO.md                 # Team and topic information
├── AI_USAGE.md                   # AI usage declaration
├── README.md
├── configs/                      # Run configuration and interface version
├── docs/                         # Model, interface, and usage documentation
├── src/
│   ├── data_generator/           # Baseline and advanced data generators
│   ├── algorithm/                # Baseline and advanced algorithms
│   └── evaluator/                # Metrics, evaluator, and validator
├── data/
│   ├── baseline/                 # Public baseline data
│   ├── advanced/                 # Team-generated advanced data
│   └── tests/                    # Test data and test cases
├── reports/                      # Technical report and appendices
├── slides/                       # Presentation slides
├── logs/
│   ├── meetings/                 # Meeting minutes
│   └── work/                     # Work logs
└── artifacts/                    # Run results, plots, demos, and evidence
```

## Challenge data for other teams

Challenge datasets must be uploaded to the shared [Google Drive folder](https://drive.google.com/drive/folders/1ITuDtuFODzus5bAaQVihR5sXhCHIapS5?usp=sharing).

Inside that shared folder, use the following structure:

```text
Projects/
└── Project-1/
    ├── Team-01/
    ├── Team-02/
    ├── Team-03/
    └── ...
```

Each team must:

1. Create one folder named `Team-xx` inside `Projects/Project-1/`.
2. Upload its challenge datasets into that team folder.
3. Keep the folder name consistent with the team ID in `GROUP_INFO.md`.
4. Include a short `README.md` or `manifest` describing each dataset, its configuration, its expected format, and the reason why the simulated cases are realistic.
5. Do not upload passwords, tokens, personal data, or unrelated files.

The repository should contain the generator and documentation for the challenge data; the shared Drive folder stores the data files used to challenge the other teams.

## Important rules

- Do not commit passwords, tokens, personal data, or local environment files.
- Every important simulated dataset must have a description and justification in the documentation.
- Commits do not replace work logs. Logs should record what was tried, what happened, and what decisions were made.
- Every component must include instructions for reproducing its results.
- Ask the instructor before using Git LFS or external storage for large files.

## Minimum run commands

Fill in the team’s actual commands here:

```bash
# Install the environment
python -m pip install -r requirements.txt

# Generate baseline data (eval 20 mẫu đã có sẵn trong data/baseline + data/tests; train: data/train)
python src/data_generator/baseline/generate_baseline.py --split eval
python src/data_generator/baseline/generate_baseline.py --split train

# Generate advanced data
# (chưa có — Baseline v1.0 không định nghĩa dữ liệu advanced)

# Run the algorithm
python src/algorithm/calibrate_threshold.py          # tìm ngưỡng T0
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.csv \
       --config configs/stft_hanning_128.json --output artifacts/predictions/STR_20261208_001.json
python src/algorithm/run_batch.py                    # cả thư mục (--data-dir <thư mục CSV của nhóm khác>)

# Run the evaluator
python src/evaluator/evaluate.py                     # → artifacts/evaluation/results.csv, metrics.json, ROC–AUC
```

Hoặc chạy tất cả: `./run_all.sh` (≈ 25 giây).

## Baseline v1.0 (3 nhóm thống nhất)

Radar CW, fc = 5.8 GHz, **fs = 10 kHz** (Baseline.xlsx ghi 100 kHz; nhóm 3C đổi sang 10 kHz ngày 2026-12-09 —
I/Q phức nên dải Doppler ±5 kHz, đủ chứa Doppler lớn nhất ≈ 4.4 kHz), UAV 4 cánh bay thẳng đều (9 điểm: thân + 8 mũi lá), chim 2 cánh vỗ 5 Hz (15–45°, 5–9 điểm),
nhiễu Gauss, clutter 0, STFT Hann / nperseg 128 / noverlap 96 / hop 32 / nfft 256.
Quy trình: STFT → micro-Doppler → bandwidth B → B > T0 ? drone : chim.
Đầu vào mỗi mẫu: **1 file CSV** tín hiệu (3 cột `t_s, I, Q`), đưa thẳng vào thuật toán, không cần file JSON
(nhãn thật + SNR nằm trong `data/tests/<id>_gt.json`, chỉ evaluator đọc). Bộ dữ liệu đánh giá 20 mẫu
(10 drone + 10 chim) có sẵn trong [data/baseline/](data/baseline/) (nhãn thật ở [data/tests/](data/tests/)); danh sách mẫu ở
[data/baseline/danh_sach_mau_eval.csv](data/baseline/danh_sach_mau_eval.csv), hình tổng quan ở
[artifacts/figures/fig_dataset_overview.png](artifacts/figures/fig_dataset_overview.png).
Kết quả hiện tại: đúng 20/20 mẫu (Acc 100 %), T0 = 2246.1 Hz, ROC–AUC = 1.000 (mọi T0 trong 391–4648 Hz đều đúng 100 %),
f_rot sai < 0.1 Hz cả 10 drone — chi tiết ở [src/evaluator/README.md](src/evaluator/README.md).
Các tham số Baseline.xlsx chưa ghi (thời lượng, tốc độ rotor, chiều dài lá, ...) đã được 3 nhóm chốt bổ sung ngày 2026-12-08.
Chi tiết toàn bộ tham số: [docs/data-model.md](docs/data-model.md).
