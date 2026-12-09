# Baseline data

Bộ dữ liệu đánh giá chính thức, **đã có sẵn trên git**. Mỗi mẫu là **1 file CSV**,
sample_id STR_20261208_001…020 (20 mẫu: 10 uav + 10 bird, thứ tự trộn ngẫu nhiên):

| File | Nội dung |
|---|---|
| `<sample_id>.csv` | tín hiệu I/Q, 3 cột `t_s, I, Q`, 10 000 dòng (1 s ở fs = 10 kHz), ≈ 330 KB |

Thuật toán nhận thẳng file `.csv`: `--input data/baseline/STR_20261208_001.csv`.

Nhãn thật và thông số kịch bản (SNR, vận tốc, góc, f_rot, ...) nằm ở `data/tests/<sample_id>_gt.json` —
chỉ evaluator đọc, thuật toán không đọc.

[`danh_sach_mau_eval.csv`](danh_sach_mau_eval.csv) là bảng tóm tắt cả 20 mẫu (nhãn, SNR, vận tốc, f_rot, ...),
mở bằng Excel. Thông số chung: radar CW, fc = 5.8 GHz, fs = 10 kHz (Baseline.xlsx ghi 100 kHz; nhóm 3B đổi ngày 2026-12-09),
1 s/mẫu, seed 2026.
Hình tổng quan: [`artifacts/figures/fig_dataset_overview.png`](../../artifacts/figures/fig_dataset_overview.png).

Dung lượng ≈ 6.5 MB (≈ 330 KB/mẫu). Sinh lại (ra đúng các file này, vài giây):
`python src/data_generator/baseline/generate_baseline.py --split eval` (seed 2026).
Thêm `--json` nếu cần file metadata `.json` theo gói dữ liệu gốc của Baseline (cho nhóm chạy `--input <json>`).
