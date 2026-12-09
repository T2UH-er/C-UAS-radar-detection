# Data generator

| Thư mục | Nội dung |
|---|---|
| `baseline/generate_baseline.py` | Sinh I/Q radar CW cho UAV 4 rotor (9 điểm: thân + 8 mũi lá) và chim (5/7/9 điểm) theo Baseline v1.0 (cấu hình `configs/baseline_generator.json`) |
| `baseline/plot_dataset_overview.py` | Hình tổng quan cả bộ dữ liệu: 1 ô spectrogram / mẫu → `artifacts/figures/fig_dataset_overview.png` |
| `advanced/` | **Trống** — Baseline chưa định nghĩa mô hình advanced |

```bash
python src/data_generator/baseline/generate_baseline.py --split eval   # seed 2026, STR_..._001–020 (10 uav + 10 bird)
python src/data_generator/baseline/generate_baseline.py --split train  # seed 1125, STR_..._501–600
python src/data_generator/baseline/plot_dataset_overview.py           # hình tổng quan 20 mẫu
```
Đầu ra mỗi mẫu: `<sample_id>.csv` (3 cột t_s, I, Q — đầu vào của thuật toán) + `_gt.json` (nhãn thật + SNR, góc, ...),
thêm `<sample_id>.json` metadata kiểu Baseline nếu chạy với `--json`,
kèm bảng tóm tắt `danh_sach_mau_<split>.csv`.
Mô hình và bảng tham số (cái nào từ Baseline.xlsx v1.0, cái nào là phần bổ sung 3 nhóm chốt 2026-12-08): xem `docs/data-model.md`.
