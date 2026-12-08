# Work Log — C-UAS CW Doppler Radar (Pure DSP)

## 2026-12-08
- Dọn sạch các file bản nháp cũ và tạo lại dự án theo đúng cấu trúc `folder_feature.jpg` và thông số chốt từ `Agreement.xlsx`.
- Chốt thông số hệ thống: CW Radar (`fc = 5.8 GHz`, `fs = 10 kHz`, `T = 1.0 s`), STFT (`Hanning`, `128`, `75%`, `noverlap = 96`, `hop_size = 32`, `nfft = 256`), 2 lớp (`uav` / `bird`), nhiễu Gauss, không clutter, không cố định seed.
- Viết bộ sinh dữ liệu `src/data_generator/` (`cw_simulator.py`, `generate_baseline.py`, `generate_advanced.py`) với mô hình 4 rotor × 2 lá × 12 điểm (`arm = 0.16 m`, `blade = 0.12 m`) cho `uav` và 2 cánh × 5–9 điểm (`wing = 0.3 m`, `5 Hz`, `15°–45°`) cho `bird`.
- Viết bộ thuật toán thuần DSP `src/algorithm/` (`micro_doppler_bw.py`, `calibrate_threshold.py`, `run_detection.py`), phát hiện và xử lý lỗi rò rỉ cánh phụ Hann `-31.5 dB` ở `SNR = 20 dB` bằng `boundary=None` + kết hợp ngưỡng dải động `peak - 25 dB`.
- Chạy `calibrate_threshold.py` thu được `T0 = 1834.06 Hz` (100% calibration accuracy).
- Chạy `validator.py` & `evaluate.py`: đạt `100.00%` accuracy trên cả Baseline (`20/20`) và Advanced (`20/20`), xuất `artifacts/predictions_3col.csv` và các biểu đồ kiểm chứng.
