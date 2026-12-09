# Test data

Ground truth `<sample_id>_gt.json` cho tập eval (sinh cùng lúc với `data/baseline`). Evaluator đọc ở đây.
Mỗi file gồm nhãn (class, num_rotors, rotor_freq, flapping_freq, motion_state) và thông số kịch bản
(snr_db, radial_velocity, true_body_doppler_hz, range, azimuth, elevation, n_scatter_points; chim thêm
flap_amplitude_deg, wing_length_m). Evaluator dùng snr_db để vẽ độ chính xác theo SNR.
`data/train/` (seed 1125, STR_..._501–600) chỉ dùng để dò T0, không dùng chấm điểm.
