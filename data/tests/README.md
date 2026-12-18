# Test data (Ground Truth)

Chứa các file nhãn thật `<sample_id>_gt.json` (chỉ trình đánh giá `src/evaluator/evaluate.py` và `validate_dataset.py` đọc; thuật toán phát hiện không bao giờ đọc):

- `STR_20261208_001_gt.json` … `020_gt.json`: nhãn thật cho `20` mẫu Baseline (`data/baseline/`, seed `2026`).
- `advanced/rotor_50_150/STR_20261215_401_gt.json` … `500_gt.json`: nhãn thật cho `100` mẫu Advanced nhóm 3C (`data/advanced/rotor_50_150/`, seed `3401`).

Mỗi file gồm nhãn (`class`, `num_rotors`, `rotor_freq`, `flapping_freq`, `motion_state`) và thông số kịch bản (`snr_db`, `radial_velocity`, `true_body_doppler_hz`, `range`, `azimuth`, `elevation`, `n_scatter_points`; chim thêm `flap_amplitude_deg`, `wing_length_m`).

Các tập `data/train/` và `data/train_advanced/` (gitignored) chỉ dùng để dò ngưỡng `T0`, không dùng để chấm điểm.
