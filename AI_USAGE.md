# AI usage declaration

Teams may use AI during development, but they must verify the results and take responsibility for the submitted work.

| Date | Tool/model | Purpose | Affected part | How the team verified it |
|---|---|---|---|---|
| 2026-12-09 | Antigravity | Chuẩn hóa cấu trúc repository theo template môn học và đồng bộ pipeline Baseline v1.0 (CSV `t_s, I, Q`, `fs = 10 kHz`) cho nhóm 3C | `src/`, `configs/`, `data/baseline/`, `docs/`, `artifacts/` | Chạy lại toàn bộ `validate_dataset.py`, `run_batch.py`, `evaluate.py`, `run_detection.py`: `20/20` mẫu hợp lệ, Accuracy `100.0%`, `ROC–AUC = 1.000`, `MAE f_rot = 0.034 Hz`. |
| 2026-12-15 – 2026-12-16 | Antigravity | Xây dựng khung sinh dữ liệu Advanced (`rotor_50_150`, mở rộng `f_rot ∈ [50, 150] Hz`), script chạy thực nghiệm 1 lệnh `run_advanced_experiment.py`, tinh chỉnh tham số dải rộng (`T0 = 1464.8 Hz`, `fmin = 80 Hz`, `search = [95, 305] Hz`, `comb_penalty_weight = 1.15`) và thêm bộ lọc clutter đối xứng thích nghi quanh `0 Hz` | `configs/advanced_generator.json`, `configs/stft_advanced.json`, `src/data_generator/advanced/generate_advanced.py`, `src/algorithm/cuas_detector.py`, `src/evaluator/run_advanced_experiment.py` | Kiểm tra chặn Nyquist bằng tính tay (`580.4 + 4359.5 = 4939.9 Hz < 5000 Hz`); chạy lại `calibrate_threshold.py`, `run_advanced_experiment.py` trên Baseline và `rotor_50_150`, ghi nhận kết quả và phân tích trường hợp biên trong `logs/work/worklog-2026-12-16.md`. |
| 2026-12-18 | Antigravity | Mở rộng lớp I/O hỗ trợ song song `.npy` (`complex64 [1, 10000]` + `manifest.json`), `.csv`, và file structured `.npy` đóng gói (`advanced_dataset.npy` của nhóm 3A); nâng tập `rotor_50_150` lên `100` mẫu `.npy` và xuất gói Challenge 2 thư mục (`eval/` + `dap_an/`); nâng cấp thuật toán thuần DSP (`_passband_ref` tránh stopband LPF `±4.4 kHz`, `harmonic_gap_comb_score` với `harmonic_primary = true`, ngưỡng `2.0 / 1.5`, `_refine_spacing_1s`) đối phó đồng thời cả tập `hard_100pts` (nhóm 3B) lẫn tập clutter AR(1) `advanced_dataset` (nhóm 3A); đổi tên đồng bộ `stft_hanning_128` → `stft_baseline` và cập nhật tài liệu | `src/common/cuas_common.py`, `src/data_generator/advanced/generate_advanced.py`, `src/algorithm/cuas_detector.py`, `src/algorithm/run_batch.py`, `src/algorithm/run_detection.py`, `src/evaluator/`, `configs/`, `README.md`, `docs/`, `logs/work/` | Kiểm thử chốt trên toàn bộ **320 mẫu thực** của 4 bộ dữ liệu: Baseline `.csv` (`20/20 = 100.0%`, `MAE 0.028 Hz`), 3C `rotor_50_150` `.npy` (`100/100 = 100.0%` vs `99.0%` Baseline, `MAE 0.031 Hz` vs `4.686 Hz`), nhóm 3B `hard_100pts` (`97/100 = 97.0%`, `50/50` chim đúng, `MAE 0.144 Hz`, tăng từ `58.0%` Baseline), và nhóm 3A `advanced_dataset` (chấm bằng đúng script SHA-256 trong `HUONG_DAN.md`: **`100/100 = 100.0%`**, `24/24` high clutter, `MAE 0.339 Hz`, tăng từ `85.0%` Baseline). |

## Team declaration

The team confirms that all submitted source code, data, results, and reasoning have been checked. All workflows, sessions are studied, rechecked and discussed, not all AI.

Team representative: Nguyễn Bảo Quân  
Last updated: 2026-12-18
