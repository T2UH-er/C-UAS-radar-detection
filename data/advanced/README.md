# Advanced data — Nhóm 3C (`rotor_50_150`)

Chứa bộ dữ liệu mở rộng của Nhóm 3C (tốc độ quay cánh quạt UAV `f_rot ∈ [50, 150] Hz`, `clutter = 0`, `SNR ∈ [-5, 20] dB`):
- `rotor_50_150/STR_20261215_401.npy` … `STR_20261215_500.npy`: **100 mẫu** tín hiệu I/Q phức (`50 uav + 50 bird`), `complex64`, shape `[1, 10000]`, `fs = 10 kHz`, `fc = 5.8 GHz`.
- `rotor_50_150/manifest.json`: thông số chung (không chứa nhãn), đồng bộ schema nhóm 3B.
- `rotor_50_150/danh_sach_mau_rotor_50_150.csv`: bảng tóm tắt thông số từng mẫu.

Nhãn thật (`*_gt.json`) tương ứng nằm tại `data/tests/advanced/rotor_50_150/`.
Tái lập chính xác từng byte (seed `3401`) bằng:
```bash
python src/data_generator/advanced/generate_advanced.py --split eval
```
