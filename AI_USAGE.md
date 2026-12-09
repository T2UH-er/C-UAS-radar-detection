# AI usage declaration

Teams may use AI during development, but they must verify the results and take responsibility for the submitted work.

| Date | Tool/model | Purpose | Affected part | How the team verified it |
|---|---|---|---|---|
| 2026-12-09 | Antigravity | Chuẩn hóa cấu trúc repository theo template môn học và đồng bộ pipeline Baseline v1.0 (CSV `t_s, I, Q`, `fs = 10 kHz`) cho nhóm 3C | `src/`, `configs/`, `data/`, `docs/`, `artifacts/` | Chạy lại `validate_dataset.py`, `run_batch.py`, `evaluate.py`, `run_detection.py` (20/20 mẫu hợp lệ, Accuracy 100%, ROC-AUC = 1.000) |

## Team declaration

The team confirms that all submitted source code, data, results, and reasoning have been checked, understood, and can be explained during the presentation and individual questioning.

Team representative:  
Last updated: 2026-12-09
