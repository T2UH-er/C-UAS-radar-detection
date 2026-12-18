# Data generator

| Thư mục / File | Nội dung |
|---|---|
| `baseline/generate_baseline.py` | Sinh I/Q radar CW Baseline v1.0 (`20` mẫu `.csv`, `f_rot ∈ [80, 130] Hz`, 9 điểm UAV / 5–9 điểm chim, `clutter = 0`) theo `configs/baseline_generator.json` |
| `baseline/plot_dataset_overview.py` | Vẽ hình tổng quan cả bộ dữ liệu (hỗ trợ cả `.csv` lẫn `.npy`): 1 ô spectrogram / mẫu → `artifacts/figures/fig_dataset_overview.png` |
| `advanced/generate_advanced.py` | Sinh bộ dữ liệu Advanced của Nhóm 3C (`rotor_50_150`, `100` mẫu `.npy` + `manifest.json`, mở rộng `f_rot ∈ [50, 150] Hz`) theo `configs/advanced_generator.json` và xuất gói Challenge (`eval/` + `dap_an/`) |

```bash
# Baseline v1.0 (CSV)
python src/data_generator/baseline/generate_baseline.py --split eval   # seed 2026, STR_20261208_001..020
python src/data_generator/baseline/generate_baseline.py --split train  # seed 1125, STR_20261208_501..600
python src/data_generator/baseline/plot_dataset_overview.py

# Advanced Nhóm 3C (100 mẫu .npy + manifest.json + gói Challenge)
python src/data_generator/advanced/generate_advanced.py --split eval --export-challenge artifacts/challenge_Team-3C
```

Chi tiết mô hình và bảng tham số xem [docs/data-model.md](../../docs/data-model.md) và [advanced/README.md](advanced/README.md).
