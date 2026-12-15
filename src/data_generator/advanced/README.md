# Advanced Data Generator & Experiment Guide (Nhóm 3C)

Khung chuẩn Advanced mở rộng Baseline v1.0 (`fc = 5.8 GHz`, `fs = 10 kHz`, CSV 3 cột `t_s, I, Q`) theo 2 trục đã thống nhất giữa 3 nhóm:
1. **Tăng Clutter** (tĩnh `0 Hz` + động phổ Gauss quanh `0 Hz`) theo 3 mức `low / medium / high` và bổ sung **lớp thứ 3 (`clutter`-only)**.
2. **Tăng số điểm phản xạ trên thân và cánh** của UAV và Chim (lên đến `105` điểm UAV / `37` điểm chim ở mức `high`).

Cấu hình chuẩn: [`configs/advanced_generator.json`](../../../configs/advanced_generator.json)  
Cấu hình thuật toán thử nghiệm: [`configs/stft_advanced.json`](../../../configs/stft_advanced.json)

---

## 1. Lệnh chạy nhanh cho từng thành viên (chạy từ thư mục gốc repo)

### Người 1 — Mức `low` + Ảnh hưởng của số điểm phản xạ (branch `exp/low-scatter`)
```powershell
# Chạy trọn gói mức low (tự sinh data nếu chưa có → validate → detect → evaluate → plot)
python src/evaluator/run_advanced_experiment.py --level low --config configs/stft_hanning_128.json

# Cô lập ảnh hưởng của số điểm phản xạ (tắt clutter, quét từ ít điểm → nhiều điểm)
python src/data_generator/advanced/generate_advanced.py --level low --no-clutter --drone-body-points 1 --points-per-blade 1  --bird-body-points 1 --points-per-wing 3  --out-tag scatter_base
python src/data_generator/advanced/generate_advanced.py --level low --no-clutter --drone-body-points 5 --points-per-blade 5  --bird-body-points 5 --points-per-wing 9  --out-tag scatter_mid
python src/data_generator/advanced/generate_advanced.py --level low --no-clutter --drone-body-points 9 --points-per-blade 12 --bird-body-points 7 --points-per-wing 15 --out-tag scatter_high

python src/evaluator/run_advanced_experiment.py --level scatter_base --config configs/stft_hanning_128.json
python src/evaluator/run_advanced_experiment.py --level scatter_mid  --config configs/stft_hanning_128.json
python src/evaluator/run_advanced_experiment.py --level scatter_high --config configs/stft_hanning_128.json
```

### Người 2 — Mức `medium` + Cải tiến đo Bandwidth / `T0` / `f_rot` (branch `exp/med-tuning`)
```powershell
# 1. Đo Baseline trước khi sửa
python src/evaluator/run_advanced_experiment.py --level medium --config configs/stft_hanning_128.json

# 2. Chỉnh configs/stft_advanced.json & micro_doppler_bandwidth()/estimate_rotor_freq() trong cuas_detector.py
# 3. Đo lại sau khi sửa để so sánh Trước vs. Sau
python src/evaluator/run_advanced_experiment.py --level medium --config configs/stft_advanced.json
```

### Người 3 — Mức `high` + Bộ lọc khử Clutter & Lớp `clutter` (branch `exp/high-clutter`)
```powershell
# 1. Đo Baseline trước khi sửa
python src/evaluator/run_advanced_experiment.py --level high --config configs/stft_hanning_128.json

# 2. Bật & chỉnh configs/stft_advanced.json (khối advanced.clutter_*) và suppress_clutter()/is_clutter_only() trong cuas_detector.py
# 3. Đo lại sau khi sửa để so sánh Trước vs. Sau
python src/evaluator/run_advanced_experiment.py --level high --config configs/stft_advanced.json
```

### Xuất gói Challenge Data sạch gửi các nhóm khác (đủ 3 folder `low/`, `medium/`, `high/`, không chứa đáp án)
```powershell
python src/data_generator/advanced/generate_advanced.py --level all --export-challenge artifacts/challenge_Team-3C
```
Upload nguyên thư mục `artifacts/challenge_Team-3C/` lên Google Drive chung (`Projects/Project-1/Team-3C/`) trước buổi bảo vệ tối thiểu **48 giờ**.
