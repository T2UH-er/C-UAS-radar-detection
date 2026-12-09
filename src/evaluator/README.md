# Evaluator and validator

| File | Vai trò |
|---|---|
| `evaluate.py` | metrics + `results.csv` (filename, label_goc, label_du_doan) + ROC–AUC (`roc_curve.csv`, `roc_auc.png`) + hình |
| `validate_dataset.py` | kiểm tra 4 điều kiện hợp lệ cho cả tập |
| `../common/cuas_common.py › validate_sample()` | logic kiểm tra dùng chung |

## Metric

| Metric | Công thức | Đơn vị |
|---|---|---|
| Accuracy | Σ đúng / N | % |
| Precision P_c | TP_c / (số mẫu dự đoán là c) | 0–1 |
| Recall R_c | TP_c / (số mẫu thật là c) | 0–1 |
| F1 | 2PR/(P+R) | 0–1 |
| Confusion matrix | 3×3 uav/bird/clutter, hàng = thật, cột = dự đoán | – |
| MAE / RMSE rotor_freq | trên các mẫu UAV có ước lượng | Hz |
| Time_avg | trung bình `processing_time_ms` | ms |
| ROC–AUC | quét ngưỡng T0 trên B: TPR = drone đoán đúng / tổng drone, FPR = chim bị đoán là drone / tổng chim; AUC = diện tích dưới đường ROC = xác suất 1 drone bất kỳ có B lớn hơn 1 chim bất kỳ | 0–1 |

## Điều kiện hợp lệ → mã lỗi (mẫu bị loại, ghi `artifacts/evaluation/evaluator.log`)

Mỗi mẫu = 1 file `<sample_id>.csv` + nhãn thật `data/tests/<sample_id>_gt.json` (có `snr_db` để kiểm tra dải SNR
và vẽ độ chính xác theo SNR). Nếu cạnh file CSV có file metadata `.json` cùng tên (gói Baseline gốc) thì kiểm tra
thêm fs, SNR, STFT, shape khai báo trong đó.

| Điều kiện | Mã lỗi |
|---|---|
| sample_id khớp tên .csv / .json / _gt.json; `tensor_file` trong .json trỏ đúng file .csv | `mismatch_id` |
| file tín hiệu là .csv, tiêu đề `t_s,I,Q`, cả file đúng 3 cột, ≥ 128 dòng; shape, dtype thực = khai báo | `invalid_tensor_shape` |
| không có dòng thiếu ô, ô trống, chữ, NaN, Inf | `corrupted_data_nan` |
| fs > 0, `t_s` tăng (và khớp fs trong .json nếu có, ±1 %), snr_db trong nhãn thật ∈ [-10, 30], STFT = Hann/128/96/256/32 | `out_of_range_parameter` |
| không tìm thấy file .csv (hoặc .json khi chạy kiểu Baseline) | thiếu tệp (exit 2) |

```bash
python src/evaluator/evaluate.py
```
Kết quả mẫu (tập eval 20 mẫu = 10 uav + 10 bird, fs = 10 kHz, seed 2026, drone 9 điểm, T0 = 2246.1 Hz):

| Metric | Giá trị |
|---|---|
| Accuracy | 100 % (20/20) |
| UAV: P / R / F1 | 1.00 / 1.00 / 1.00 |
| Bird: P / R / F1 | 1.00 / 1.00 / 1.00 |
| CM (hàng = thật uav/bird, cột = dự đoán uav/bird) | [[10, 0], [0, 10]] |
| MAE / RMSE f_rot (10 UAV) | 0.034 / 0.039 Hz (10/10 sai < 0.1 Hz) |
| ROC–AUC (điểm số = B) | 1.000 |
| Time_avg | ≈ 40 ms/mẫu |

Đúng 100 % trên toàn bộ 20 mẫu (SNR thực tế −4.8…17.9 dB, dải sinh −5…20 dB). Cách ước lượng f_rot: xem
docs/data-model.md §3 mục 5. Xem `artifacts/evaluation/`.

### ROC–AUC theo từng ngưỡng T0

`roc_curve.csv`: mỗi dòng = 1 ngưỡng T0 (đặt giữa 2 giá trị B liên tiếp, từ cao xuống thấp) → TP, FP, TN, FN, TPR,
FPR, Accuracy. Dòng đầu (T0 > B lớn nhất) = đoán tất cả là chim, dòng cuối (T0 < 0) = đoán tất cả là drone.
`roc_auc.png`: (a) đường ROC + điểm T0 đang dùng, (b) TPR / FPR / Accuracy theo T0, (c) B từng mẫu theo SNR.

| T0 [Hz] | TPR | FPR | Accuracy |
|---|---|---|---|
| > 7148 | 0.0 | 0.0 | 50 % |
| 4824 | 0.9 | 0.0 | 95 % |
| 391 … 4648 (gồm T0 = 2246) | 1.0 | 0.0 | **100 %** |
| 371 | 1.0 | 0.1 | 95 % |
| < 0 | 1.0 | 1.0 | 50 % |

AUC = 1.000 vì B drone (≥ 4.6 kHz ≈ 2·f_tip) và B chim (≤ 0.4 kHz) cách nhau rất xa, kể cả ở SNR −5 dB.
Với 20 mẫu, AUC chỉ là ước lượng thô: mỗi cặp drone–chim bị xếp ngược làm AUC giảm 1/100 = 0.01.
