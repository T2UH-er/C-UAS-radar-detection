"""
cuas_common.py — Thư viện dùng chung cho generator / algorithm / evaluator.

Mọi quy ước ở đây bám theo Baseline v1.0 (Baseline.xlsx, 3 nhóm thống nhất):
  - STFT: Hann, nperseg=128, noverlap=96 (75 %), hop=32, nfft=256
  - Gói dữ liệu: data/baseline/<sample_id>.csv  (tín hiệu: 3 cột t_s, I, Q — đầu vào chính, đưa thẳng vào
                                                 thuật toán được, kể cả file CSV của nhóm khác)
                 data/baseline/<sample_id>.json (metadata kiểu Baseline — TÙY CHỌN, mặc định không sinh;
                                                 có thì dùng thêm để kiểm tra)
                 data/tests/<sample_id>_gt.json (nhãn thật + SNR, góc, ...; chỉ evaluator đọc)
  - Mã lỗi validator: mismatch_id, invalid_tensor_shape, corrupted_data_nan,
                      out_of_range_parameter
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import signal

C0 = 299_792_458.0  # tốc độ ánh sáng [m/s]

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---- Thông số STFT chốt trong Baseline (dùng để kiểm tra cấu hình) ----------
BASELINE_STFT = {
    "window": "Hanning",
    "nperseg": 128,
    "noverlap": 96,
    "nfft": 256,
    "hop_size": 32,
}
SCHEMA_VERSION = "v1.0"
CLASSES = ("uav", "bird", "clutter")
SAMPLE_ID_RE = re.compile(r"^STR_\d{8}_\d{3}$")

# Dải hợp lệ của evaluator (sheet Evaluator_Metrics, điều kiện 4)
SNR_VALID_RANGE_DB = (-10.0, 30.0)
# fs của dữ liệu nhóm 3C: 10 kHz (đổi ngày 2026-12-09; Baseline.xlsx v1.0 dòng 4 ghi 100 kHz).
# Chỉ dùng làm giá trị mặc định: fs thật của mỗi mẫu luôn đo từ cột t_s, fs lúc dò T0 ghi ở
# configs/stft_baseline.json › detector.T0_fs_hz.
DATA_FS_HZ = 10_000.0


class BaselineError(Exception):
    """Lỗi có mã chuẩn theo Baseline (code = mismatch_id, ...)."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"[{code}] {msg}")
        self.code = code


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def load_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def resolve_tensor_path(meta_path: Path, tensor_file) -> Path:
    """
    Tìm file tín hiệu của 1 mẫu, CHỈ quanh file metadata .json:
      1. tensor_file là đường dẫn tuyệt đối          → dùng luôn
      2. <thư mục .json>/<tensor_file>  nếu tồn tại   (đường dẫn tương đối tính từ thư mục .json)
      3. <thư mục .json>/<tên file của tensor_file>   (trường hợp bình thường: .csv nằm cạnh .json)
    Không dò sang thư mục khác của repo: thiếu file thì báo thiếu file (exit 2), tránh lặng lẽ
    đọc nhầm file trùng tên của nhóm mình khi chạy dữ liệu của nhóm khác.
    """
    tensor_file = Path(str(tensor_file))
    if tensor_file.is_absolute():
        return tensor_file
    folder = Path(meta_path).parent
    rel = folder / tensor_file
    return rel if rel.exists() else folder / tensor_file.name


# ---------------------------------------------------------------------------
# Tín hiệu dạng CSV: 3 cột t_s, I, Q  ⇄  tensor complex64 [1, N] = I + jQ
# ---------------------------------------------------------------------------
CSV_COLUMNS = ["t_s", "I", "Q"]


def save_tensor_csv(path, x, fs: float) -> None:
    """Ghi I/Q ra CSV. '%.9g' đủ để đọc lại float32 không sai 1 bit."""
    x = np.asarray(x).reshape(-1)
    t = np.arange(x.size) / fs
    np.savetxt(path, np.column_stack([t, x.real, x.imag]), delimiter=",",
               fmt=["%.6f", "%.9g", "%.9g"], header=",".join(CSV_COLUMNS), comments="")


def save_tensor_npy(path, x) -> None:
    """Ghi I/Q phức ra .npy chuẩn Baseline/Challenge: dtype=complex64, shape=[1, N]."""
    arr = np.asarray(x, dtype=np.complex64).reshape(1, -1)
    np.save(Path(path), arr)


def _fs_from_manifest(folder: Path) -> float | None:
    """Đọc fs_hz (hoặc fs) từ manifest.json nằm cùng thư mục dữ liệu (nếu có)."""
    mf = folder / "manifest.json"
    if not mf.exists():
        return None
    try:
        data = load_json(mf)
        val = data.get("fs_hz", data.get("fs"))
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    except Exception:
        return None
    return None


def read_iq_npy(path, fs: float | None = None):
    """Đọc file .npy → (x, fs_hz): tensor complex64 shape [1, N] = I + jQ.

    Hỗ trợ tự động các dạng lưu phổ biến giữa 3 nhóm:
      - complex64/complex128 shape (1, N) hoặc (N,)  (chuẩn Baseline/3B/3C)
      - float32/float64 shape (2, N) hoặc (N, 2)     (2 kênh I, Q tách riêng)
      - float32/float64 shape (N, 3)                 (3 cột t_s, I, Q)
    Nếu không truyền fs: ưu tiên đọc từ manifest.json cùng thư mục, mặc định DATA_FS_HZ (10 kHz).
    """
    path = Path(path)
    if path.suffix.lower() != ".npy":
        raise BaselineError("invalid_tensor_shape", f"chỉ nhận file .npy, nhận được '{path.name}'")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as e:
        raise BaselineError("corrupted_data_nan", f"không đọc được .npy ({e})")

    fs_inferred = None
    if np.iscomplexobj(arr):
        if arr.ndim == 1:
            x = arr[None, :]
        elif arr.ndim == 2 and arr.shape[0] == 1:
            x = arr
        elif arr.ndim == 2 and arr.shape[1] == 1:
            x = arr.T
        else:
            raise BaselineError("invalid_tensor_shape",
                                f"mảng phức .npy phải có shape [1, N] hoặc [N], nhận được {list(arr.shape)}")
    else:
        if arr.ndim == 2 and arr.shape[0] == 2:
            x = (arr[0] + 1j * arr[1])[None, :]
        elif arr.ndim == 2 and arr.shape[1] == 2:
            x = (arr[:, 0] + 1j * arr[:, 1])[None, :]
        elif arr.ndim == 2 and arr.shape[1] == 3:
            span = float(arr[-1, 0] - arr[0, 0])
            if span > 0:
                fs_inferred = (arr.shape[0] - 1) / span
            x = (arr[:, 1] + 1j * arr[:, 2])[None, :]
        else:
            raise BaselineError("invalid_tensor_shape",
                                f"mảng thực .npy phải có shape [2, N], [N, 2] hoặc [N, 3], nhận được {list(arr.shape)}")

    n_min = BASELINE_STFT["nperseg"]
    if x.shape[1] < n_min:
        raise BaselineError("invalid_tensor_shape",
                            f".npy phải có ≥ {n_min} mẫu (1 cửa sổ STFT), nhận được {list(x.shape)}")
    if not np.all(np.isfinite(x)):
        raise BaselineError("corrupted_data_nan", ".npy chứa NaN/Inf")

    x = x.astype(np.complex64)
    fs_out = fs if fs is not None else (fs_inferred or _fs_from_manifest(path.parent) or DATA_FS_HZ)
    if not fs_out > 0:
        raise BaselineError("out_of_range_parameter", f"fs={fs_out} phải > 0")
    return x, float(fs_out)


def read_iq_csv(path):
    """
    Đọc CSV (t_s, I, Q) → (x, fs_csv): tensor complex64 shape [1, N] = I + jQ và fs đo từ cột t_s.
    Lỗi định dạng được đổi sang mã lỗi Baseline:
      không phải .csv, sai dòng tiêu đề, cả file ≠ 3 cột, < 128 dòng → invalid_tensor_shape
      một dòng thiếu/thừa ô, ô trống, chữ, NaN, Inf                  → corrupted_data_nan
      t_s không tăng                                                 → out_of_range_parameter
    fs_csv = (N-1) / (t_cuối - t_đầu): tính trên cả bản ghi nên không bị ảnh hưởng bởi việc t_s
    chỉ ghi 6 chữ số thập phân (quan trọng khi fs không chia hết 1 MHz, vd 44.1 kHz).
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise BaselineError("invalid_tensor_shape",
                            f"chỉ nhận file .csv (3 cột t_s, I, Q), nhận được '{path.name}'")
    with open(path, "r", encoding="utf-8-sig") as f:          # -sig: chịu được BOM của Excel
        header = [h.strip() for h in f.readline().strip().split(",")]
    if [h.lower() for h in header] != [c.lower() for c in CSV_COLUMNS]:
        raise BaselineError("invalid_tensor_shape", f"dòng tiêu đề CSV phải là t_s,I,Q, nhận được {header}")
    try:
        d = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2, encoding="utf-8-sig")
    except ValueError as e:
        raise BaselineError("corrupted_data_nan", f"CSV có ô trống hoặc giá trị không phải số ({e})")
    n_min = BASELINE_STFT["nperseg"]
    if d.shape[1] != 3 or d.shape[0] < n_min:
        raise BaselineError("invalid_tensor_shape",
                            f"CSV phải có 3 cột và ≥ {n_min} dòng (1 cửa sổ STFT), nhận được {d.shape}")
    if not np.all(np.isfinite(d)):
        raise BaselineError("corrupted_data_nan", "CSV chứa NaN/Inf")
    span = d[-1, 0] - d[0, 0]
    if not span > 0:
        raise BaselineError("out_of_range_parameter", "cột t_s không tăng theo thời gian")
    fs_csv = (d.shape[0] - 1) / span
    x = (d[:, 1] + 1j * d[:, 2]).astype(np.complex64)[None, :]
    return x, float(fs_csv)


def load_tensor_csv(path, fs: float | None = None) -> np.ndarray:
    """Đọc CSV → tensor [1, N]; nếu cho fs (từ metadata) thì kiểm tra bước t_s khớp fs (±1 %)."""
    x, fs_csv = read_iq_csv(path)
    if fs is not None and abs(fs_csv - fs) > 0.01 * fs:
        raise BaselineError("out_of_range_parameter",
                            f"bước thời gian trong CSV ứng với fs = {fs_csv:.0f} Hz, metadata ghi {fs:.0f} Hz")
    return x


def load_tensor(path, fs: float | None = None) -> np.ndarray:
    """Đọc tensor tín hiệu [1, N] từ .npy hoặc .csv."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        x, _ = read_iq_npy(p, fs=fs)
        return x
    return load_tensor_csv(p, fs=fs)


# ---------------------------------------------------------------------------
# STFT theo Baseline
# ---------------------------------------------------------------------------
def check_stft_params(stft_cfg: dict) -> None:
    """Báo out_of_range_parameter nếu thông số STFT khác cấu hình chốt."""
    win = str(stft_cfg.get("window", "")).lower()
    if win not in ("hanning", "hann"):
        raise BaselineError("out_of_range_parameter", f"window={stft_cfg.get('window')} != Hanning")
    for k in ("nperseg", "noverlap", "nfft", "hop_size"):
        if int(stft_cfg.get(k, -1)) != BASELINE_STFT[k]:
            raise BaselineError("out_of_range_parameter", f"{k}={stft_cfg.get(k)} != {BASELINE_STFT[k]}")


def baseline_stft(x: np.ndarray, fs: float, stft_cfg: dict | None = None):
    """
    STFT hai phía (complex I/Q) theo Baseline.

    Trả về
      f   : trục Doppler [Hz], đã fftshift, dài nfft = 256, từ -fs/2 đến fs/2
      t   : tâm mỗi khung [s], bước hop/fs (= 3.2 ms ở fs = 10 kHz)
      S   : ma trận phức [freq_bins, time_steps]
    """
    cfg = dict(BASELINE_STFT)
    if stft_cfg:
        cfg.update({k: stft_cfg[k] for k in ("nperseg", "noverlap", "nfft") if k in stft_cfg})
    f, t, S = signal.stft(
        x,
        fs=fs,
        window="hann",          # Hanning (periodic Hann của scipy)
        nperseg=cfg["nperseg"],
        noverlap=cfg["noverlap"],
        nfft=cfg["nfft"],
        return_onesided=False,  # tín hiệu phức → cần cả Doppler âm và dương
        boundary=None,
        padded=False,
        detrend=False,
        scaling="spectrum",
    )
    f = np.fft.fftshift(f)
    S = np.fft.fftshift(S, axes=0)
    return f, t, S


def to_db(p, floor=1e-20):
    return 10.0 * np.log10(np.maximum(p, floor))


# ---------------------------------------------------------------------------
# Validator — 4 điều kiện hợp lệ của Evaluator_Metrics
# ---------------------------------------------------------------------------
def validate_sample(meta_path, gt_path=None, check_tensor=True):
    """
    Kiểm tra 1 mẫu. Trả về (meta, x) nếu hợp lệ, ném BaselineError nếu không.
      1. Khớp khóa định danh  → mismatch_id
      2. Khớp cấu trúc mảng   → invalid_tensor_shape
      3. Lỗi khuyết số        → corrupted_data_nan
      4. Dải tham số hợp lệ   → out_of_range_parameter
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    meta = load_json(meta_path)

    sid = meta.get("sample_id", "")
    # --- 1. sample_id ---------------------------------------------------
    if not SAMPLE_ID_RE.match(str(sid)):
        raise BaselineError("mismatch_id", f"sample_id '{sid}' sai định dạng STR_YYYYMMDD_XXX")
    if meta_path.stem != sid:
        raise BaselineError("mismatch_id", f"tên file metadata '{meta_path.stem}' != sample_id '{sid}'")
    tensor_path = resolve_tensor_path(meta_path, meta.get("tensor_file", ""))
    if tensor_path.stem != sid:
        raise BaselineError("mismatch_id", f"tensor_file '{tensor_path.name}' != sample_id '{sid}'")
    if gt_path is not None:
        _check_gt(gt_path, sid)

    # --- 4. dải tham số ---------------------------------------------------
    fs = meta.get("fs")
    if not isinstance(fs, (int, float)) or not fs > 0:
        raise BaselineError("out_of_range_parameter", f"fs={fs} phải > 0")
    snr = meta.get("snr_db")
    if snr is None or not (SNR_VALID_RANGE_DB[0] <= float(snr) <= SNR_VALID_RANGE_DB[1]):
        raise BaselineError("out_of_range_parameter", f"snr_db={snr} ngoài [-10, 30] dB")
    check_stft_params(meta.get("stft_params", {}))

    x = None
    if check_tensor:
        if not tensor_path.exists():
            raise FileNotFoundError(tensor_path)
        x = load_tensor(tensor_path, float(fs))          # nhận cả .npy lẫn .csv
        # --- 2. shape + dtype ---------------------------------------------
        if list(x.shape) != list(meta.get("tensor_shape", [])):
            raise BaselineError("invalid_tensor_shape",
                                f"shape thực {list(x.shape)} != khai báo {meta.get('tensor_shape')}")
        if str(x.dtype) != str(meta.get("dtype")):
            raise BaselineError("invalid_tensor_shape",
                                f"dtype thực {x.dtype} != khai báo {meta.get('dtype')}")
        # --- 3. NaN / Inf ---------------------------------------------------
        if not np.all(np.isfinite(x)):
            raise BaselineError("corrupted_data_nan", "tensor chứa NaN/Inf")
    return meta, x


def _check_gt(gt_path, sid):
    gt_path = Path(gt_path)
    if not gt_path.exists():
        raise BaselineError("mismatch_id", f"thiếu ground truth {gt_path}")
    gt = load_json(gt_path)
    if gt.get("sample_id") != sid or gt_path.name != f"{sid}_gt.json":
        raise BaselineError("mismatch_id", f"ground truth '{gt_path.name}' không khớp '{sid}'")
    snr = gt.get("snr_db")                     # SNR nằm trong file nhãn thật (điều kiện 4 của Baseline)
    if snr is not None and not (SNR_VALID_RANGE_DB[0] <= float(snr) <= SNR_VALID_RANGE_DB[1]):
        raise BaselineError("out_of_range_parameter", f"snr_db={snr} (nhãn thật) ngoài [-10, 30] dB")


def load_sample(input_path, gt_path=None, fs: float | None = None):
    """
    Đọc 1 mẫu cho thuật toán. Nhận 3 kiểu đầu vào:

      <id>.npy  (chuẩn Challenge 3 nhóm) : mảng phức complex64 [1, N] = I + jQ;
                                           fs lấy từ tham số fs / <id>.json / manifest.json / mặc định 10 kHz.
      <id>.csv  (chuẩn Baseline 3C)      : file tín hiệu 3 cột t_s, I, Q; fs đo từ cột t_s.
      <id>.json (metadata kiểu Baseline) : metadata trỏ tới file .npy hoặc .csv nằm cạnh.

    Trả về (meta, x): meta luôn có 'sample_id', 'fs' (Hz), 'snr_db' (None nếu không có .json).
    """
    p = Path(input_path)
    suf = p.suffix.lower()
    if suf == ".json":
        return validate_sample(p, gt_path, check_tensor=True)
    if suf not in (".csv", ".npy"):
        raise BaselineError("invalid_tensor_shape",
                            f"--input phải là file .npy, .csv hoặc .json, nhận được '{p.name}'")
    if not p.exists():
        raise FileNotFoundError(p)
    side = p.with_suffix(".json")
    if side.exists():                                   # có metadata đi kèm → kiểm tra đủ 4 điều kiện
        meta = load_json(side)
        target = resolve_tensor_path(side, meta.get("tensor_file", ""))
        if target.resolve() != p.resolve():
            raise BaselineError("mismatch_id", f"{side.name} trỏ tới '{meta.get('tensor_file')}', không phải {p.name}")
        return validate_sample(side, gt_path, check_tensor=True)
    sid = p.stem                                        # chỉ có .npy / .csv
    if gt_path is not None:
        _check_gt(gt_path, sid)
    if suf == ".npy":
        x, fs_val = read_iq_npy(p, fs=fs)
        meta = {"sample_id": sid, "fs": fs_val, "snr_db": None, "input": "npy"}
    else:
        x, fs_val = read_iq_csv(p)
        meta = {"sample_id": sid, "fs": fs_val, "snr_db": None, "input": "csv (không có .json đi kèm)"}
    return meta, x


def find_signal_file(folder, sample_id: str) -> Path:
    """Tìm file tín hiệu cho sample_id trong folder (ưu tiên .npy rồi tới .csv)."""
    folder = Path(folder)
    for ext in (".npy", ".csv"):
        cand = folder / f"{sample_id}{ext}"
        if cand.exists():
            return cand
    return folder / f"{sample_id}.npy"


def list_signal_files(folder):
    """Các file tín hiệu (.npy hoặc .csv) trong 1 thư mục (bỏ danh_sach_mau_*.csv; ưu tiên .npy nếu trùng stem)."""
    folder = Path(folder)
    by_stem: dict[str, Path] = {}
    for q in sorted(folder.glob("*.csv")):
        if not q.name.startswith("danh_sach_mau_"):
            by_stem[q.stem] = q
    for q in sorted(folder.glob("*.npy")):
        by_stem[q.stem] = q
    return [by_stem[k] for k in sorted(by_stem)]


def list_signal_csvs(folder):
    """Alias tương thích ngược cho list_signal_files (hỗ trợ cả .npy lẫn .csv)."""
    return list_signal_files(folder)

