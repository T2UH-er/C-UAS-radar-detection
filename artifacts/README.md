# Artifacts

Thư mục lưu toàn bộ kết quả suy luận, chỉ số chấm điểm, biểu đồ minh họa và gói Challenge Data.

## 1. Kết quả Baseline v1.0 (`20` mẫu `.csv`)
| Đường dẫn | Sinh bởi |
|---|---|
| `predictions/<sample_id>.json` | `src/algorithm/run_batch.py` |
| `predictions/errors.log`, `evaluation/evaluator.log` | mẫu bị loại kèm mã lỗi Baseline (file trống = không có lỗi) |
| `evaluation/results.csv` | `src/evaluator/evaluate.py` — 3 cột `filename, label_goc, label_du_doan` |
| `evaluation/metrics.json`, `confusion_matrix.png`, `accuracy_vs_snr.png` | `src/evaluator/evaluate.py` |
| `evaluation/roc_curve.csv`, `roc_auc.png` | `src/evaluator/evaluate.py` — ROC–AUC khi quét ngưỡng `T0` trên `B` |
| `figures/fig_T0_calibration.png` | `src/algorithm/calibrate_threshold.py` |
| `figures/fig_pipeline_examples.png` | `src/algorithm/plot_examples.py` — 1 UAV + 1 chim × 4 bước pipeline |
| `figures/fig_dataset_overview.png` | `src/data_generator/baseline/plot_dataset_overview.py` — 20 ô spectrogram |

## 2. Kết quả Advanced Nhóm 3C (`rotor_50_150`, `100` mẫu `.npy`)
| Đường dẫn | Vai trò |
|---|---|
| `advanced/rotor_50_150/stft_baseline/` | Mốc **Trước nâng cấp** (`configs/stft_baseline.json`): `Acc = 99.0%`, `MAE f_rot = 4.686 Hz` |
| `advanced/rotor_50_150/stft_advanced/` | Mốc **Sau nâng cấp** (`configs/stft_advanced.json`): `Acc = 100.0%`, `MAE f_rot = 0.030 Hz` |

Mỗi thư mục trên gồm đủ `predictions/`, `evaluation/` (`results.csv`, `metrics.json`, `confusion_matrix.png`, `roc_auc.png`, `accuracy_vs_snr.png`) và `fig_examples.png`. Tạo lại bằng `src/evaluator/run_advanced_experiment.py`.

## 3. Kết quả test chéo & Gói Challenge
| Đường dẫn | Vai trò |
|---|---|
| `predictions_3B/` | `100` file JSON dự đoán + `predictions_3B.csv` khi chạy `stft_advanced.json` trên bộ nhóm 3B |
| `evaluation_3B/` | Kết quả chấm chéo trên đáp án chính thức của nhóm 3B (`Acc = 97.0%`, `50/50` chim đúng, `MAE f_rot = 0.144 Hz`) |
| `predictions_3A/` | `100` file JSON dự đoán + `predictions.csv` (chuẩn nộp 2 cột) khi chạy trên `advanced_dataset.npy` của nhóm 3A (**`Acc = 100.0%`**, `100/100`, `MAE f_rot = 0.339 Hz`) |
| `challenge_Team-3C/` *(gitignored)* | Gói Challenge Data của nhóm 3C gồm `eval/` (`100 .npy` + `manifest.json` + `README.md`) và `dap_an/` (`dap_an.csv`, `thong_so_that.csv`, `gt/`). Tái tạo bằng `generate_advanced.py --split eval --export-challenge artifacts/challenge_Team-3C`. |
