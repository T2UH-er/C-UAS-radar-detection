# Artifacts

| Đường dẫn | Sinh bởi |
|---|---|
| `predictions/<sample_id>.json` | `src/algorithm/run_batch.py` |
| `predictions/errors.log`, `evaluation/evaluator.log` | mẫu bị loại kèm mã lỗi Baseline (file trống = không có lỗi) |
| `evaluation/results.csv` | `src/evaluator/evaluate.py` — 3 cột filename (file .csv của mẫu), label_goc, label_du_doan |
| `evaluation/metrics.json`, `confusion_matrix.png`, `accuracy_vs_snr.png` | `src/evaluator/evaluate.py` |
| `evaluation/roc_curve.csv`, `roc_auc.png` | `src/evaluator/evaluate.py` — ROC–AUC: mỗi dòng CSV = 1 ngưỡng T0 → TP, FP, TN, FN, TPR, FPR, Accuracy; hình = đường ROC, kết quả theo từng T0, B từng mẫu |
| `figures/fig_T0_calibration.png` | `src/algorithm/calibrate_threshold.py` |
| `figures/fig_pipeline_examples.png` | `src/algorithm/plot_examples.py` — 1 drone + 1 chim × 4 bước: STFT thô, micro-Doppler, phổ TB → B, vạch phổ → f_rot (drone) / micro-Doppler cánh so với lý thuyết (chim) |
| `figures/fig_dataset_overview.png` | `src/data_generator/baseline/plot_dataset_overview.py` — 20 ô spectrogram (1 ô/mẫu), drone trên / chim dưới |

Tất cả tạo lại bằng `./run_all.sh` (seed cố định).
