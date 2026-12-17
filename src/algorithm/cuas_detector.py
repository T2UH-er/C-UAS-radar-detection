"""
cuas_detector.py — Thuật toán baseline: STFT → micro-Doppler → Bandwidth → ngưỡng T0.

Quy trình (đúng sheet Tong_Quan của Baseline):

  x[n] (I/Q) ─► [1] STFT Hann 128/96/256 ─► ước lượng Doppler thân f_body
             ─► [2] tách micro-Doppler: y[n] = HPF{ x[n]·e^{-j2π f_body n/fs} }
             ─► [3] STFT(y) → phổ trung bình theo thời gian P̄(f)
             ─► [4] Bandwidth B = f_max − f_min của các bin có P̄(f) > sàn nhiễu + k dB
             ─► [5] B > T0 → 'uav' ,  B ≤ T0 → 'bird'
             ─► [6] (nếu uav) f_rotor từ khoảng cách các vạch phổ micro-Doppler (FFT dài 1 s)

Bước [2] là "MicroDoppler": dịch phổ để thân về 0 Hz rồi khử thành phần thân bằng
high-pass, phần còn lại chỉ là dao động của cánh quạt/cánh chim quanh thân.

fs = 10 kHz (I/Q phức → dải Doppler ±5 kHz): cửa sổ STFT 128 mẫu = 12.8 ms, bin 39.06 Hz.
Cửa sổ này dài hơn nửa vòng quay rotor (3.8–6.3 ms) nên spectrogram drone là các VẠCH NGANG
cách nhau N_b·f_rot chứ không còn thấy từng đường sin của mũi lá → bước [6] đo khoảng cách vạch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import baseline_stft  # noqa: E402


def suppress_clutter(x, fs, adv_cfg):
    """[0-Adv | Vùng sửa của Người 3 - High] Khử clutter quanh 0 Hz trước khi tìm Doppler thân.

    Mặc định trong Baseline (clutter_filter_enabled = false) hàm này KHÔNG được gọi.
    Khi bật clutter_filter_enabled = true trong configs/stft_advanced.json:
    khung mẫu dùng lọc thông cao Butterworth cắt ở clutter_notch_hz (pha 0, 2 chiều).
    Người 3 có thể tinh chỉnh clutter_notch_hz hoặc thay bằng MTI / lọc thích nghi tại đây.
    """
    fc_notch = float(adv_cfg.get("clutter_notch_hz", 120.0))
    order = int(adv_cfg.get("clutter_notch_order", 4))
    if fc_notch <= 0.0:
        return x
    sos = signal.butter(order, fc_notch, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x.real) + 1j * signal.sosfiltfilt(sos, x.imag)


def is_clutter_only(x_clean, fs, stft_cfg, adv_cfg):
    """[0b-Adv | Vùng sửa của Người 3 - High] Kiểm tra mẫu chỉ có clutter (không có mục tiêu).

    Khung mẫu so sánh đỉnh phổ STFT trung bình sau khi lọc clutter với sàn nhiễu (median).
    Nếu đỉnh vượt sàn nhiễu nhỏ hơn target_peak_margin_db → kết luận không có mục tiêu ('clutter').
    Trả về (is_clutter: bool, confidence: float).
    """
    _, _, S = baseline_stft(x_clean, fs, stft_cfg)
    Pm = np.mean(np.abs(S) ** 2, axis=1)
    floor = float(np.median(Pm))
    peak = float(np.max(Pm))
    margin_db = 10.0 * np.log10((peak + 1e-30) / (floor + 1e-30))
    thr_db = float(adv_cfg.get("target_peak_margin_db", 8.0))
    is_clut = margin_db < thr_db
    conf = float(1.0 / (1.0 + np.exp(-abs(thr_db - margin_db) / 2.0)))
    return is_clut, conf


def estimate_body_doppler(x, fs, stft_cfg):
    """[1] Doppler thân: đỉnh phổ STFT trung bình, tinh chỉnh bằng FFT dài quanh đỉnh."""
    f, _, S = baseline_stft(x, fs, stft_cfg)
    Pm = np.mean(np.abs(S) ** 2, axis=1)
    f_coarse = f[np.argmax(Pm)]
    df = f[1] - f[0]
    # Tinh chỉnh: FFT toàn bản ghi (độ phân giải fs/N ≈ 1 Hz) trong ±1 bin STFT
    nfft = int(2 ** np.ceil(np.log2(len(x))))
    X = np.fft.fftshift(np.fft.fft(x * np.hanning(len(x)), nfft))
    fx = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    m = np.abs(fx - f_coarse) <= df
    return float(fx[m][np.argmax(np.abs(X[m]))]), float(f_coarse)


def extract_micro_doppler(x, fs, f_body, det):
    """[2] Đưa thân về 0 Hz và khử nó bằng Butterworth high-pass (lọc 2 chiều, pha 0)."""
    n = np.arange(len(x))
    xb = x * np.exp(-1j * 2 * np.pi * f_body * n / fs)
    sos = signal.butter(det["highpass_order"], det["body_highpass_hz"], btype="highpass",
                        fs=fs, output="sos")
    return signal.sosfiltfilt(sos, xb.real) + 1j * signal.sosfiltfilt(sos, xb.imag)


def micro_doppler_bandwidth(f, P_mean, k_db, adv_cfg=None):
    """[4 | Vùng sửa của Người 2 - Med] B = f_max − f_min của các bin vượt sàn nhiễu k dB.

    Mặc định Baseline dùng sàn nhiễu = median(P_mean).
    Người 2 có thể thử bw_method = 'percentile' (vd phân vị 20%) hoặc lọc ngoại lai trong configs/stft_advanced.json.
    """
    method = (adv_cfg or {}).get("bw_method", "median")
    if method == "percentile":
        q = float((adv_cfg or {}).get("bw_percentile", 20.0))
        floor = float(np.percentile(P_mean, q))
    else:
        floor = float(np.median(P_mean))
    mask = P_mean > floor * 10 ** (k_db / 10)
    if not np.any(mask):
        return 0.0, None, None, floor
    fb = f[mask]
    return float(fb.max() - fb.min()), float(fb.min()), float(fb.max()), float(floor)


# Điểm "giữa 2 vạch" dùng để phạt khi chọn nhầm bội số của khoảng cách vạch thật (xem estimate_rotor_freq)
_COMB_FRACTIONS = (1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4)


def _comb_score(Lm, f0, df, cands, fmin, fmax):
    """score(Δ) = TB mức phổ tại các vạch ±kΔ − mức 'giữa vạch' lớn nhất, với mọi Δ trong cands.

    Lm  : phổ dB (đã lấy max trong ±w Hz), lưới tần số f = f0 + i·df
    chỉ lấy các điểm fmin ≤ |f| ≤ fmax (bỏ vùng quanh thân bị high-pass làm méo, bỏ ngoài dải micro-Doppler)
    """
    kmax = int(fmax // cands.min()) + 1

    def mean_at(mult):                                   # TB của Lm(±mult·Δ) theo từng Δ
        F = cands[:, None] * mult[None, :]
        ok = (F >= fmin) & (F <= fmax)
        ip = np.clip(np.rint((F - f0) / df).astype(np.int64), 0, Lm.size - 1)
        im = np.clip(np.rint((-F - f0) / df).astype(np.int64), 0, Lm.size - 1)
        n = 2 * ok.sum(axis=1)
        return ((Lm[ip] + Lm[im]) * ok).sum(axis=1) / np.maximum(n, 1), n

    line, n_line = mean_at(np.arange(1, kmax + 1, dtype=float))
    pen = np.full(cands.size, -np.inf)
    for q in _COMB_FRACTIONS:
        m, n = mean_at(np.arange(0, kmax + 1) + q)
        pen = np.where(n > 0, np.maximum(pen, m), pen)
    score = line - 0.15 *pen
    score[(n_line < 4) | ~np.isfinite(pen)] = -np.inf   # cần ≥ 2 vạch mỗi phía
    return score


def estimate_rotor_freq(y, fs, f_edge, det):
    """[6] Tần số quay f_rot từ khoảng cách các vạch phổ micro-Doppler.

    Mũi lá quay tròn → pha echo β·sin(2π f_rot t + φ) → phổ là các vạch tại n·f_rot (biên độ Bessel J_n(β)).
    N_b lá cách đều 2π/N_b → chỉ còn vạch tại bội của N_b·f_rot; 4 rotor cùng tốc độ → cùng 1 lưới vạch.
    → tìm khoảng cách vạch Δ = N_b·f_rot trên FFT dài cả bản ghi (1 s → độ phân giải ≈ 1 Hz):

        score(Δ) = TB_k L(±kΔ) − max_q TB_k L(±(k+q)Δ),   q ∈ {1/4, 1/3, 1/2, 2/3, 3/4}

    L = phổ dB. Số hạng trừ = mức 'giữa các vạch': nếu chọn nhầm 2Δ, 3Δ, 4Δ thì điểm (k+q)Δ' rơi đúng vạch
    thật → score thấp; chọn nhầm Δ/2, Δ/3 thì một nửa / hai phần ba số điểm 'vạch' là nhiễu → score thấp.
    Tìm thô (bước 0.25 Hz) rồi tinh (bước 0.01 Hz).

    Không dùng dao động năng lượng theo khung STFT như bản 100 kHz: ở fs = 10 kHz tốc độ khung
    fs/hop = 312.5 Hz < 2·N_b·f_rot (320–520 Hz) → bị aliasing.
    """
    lo, hi = det["rotor_search_hz"]                     # dải tìm Δ = N_b·f_rot [Hz]
    fmin = det["rotor_line_fmin_hz"]
    fmax = min(float(f_edge) if f_edge else fs / 2, 0.98 * fs / 2)
    if fmax <= fmin + 2 * lo:
        return None, None
    N = y.size
    nfft = int(2 ** np.ceil(np.log2(2 * N)))
    P = np.abs(np.fft.fftshift(np.fft.fft(y * np.hanning(N), nfft))) ** 2
    L = 10 * np.log10(P + 1e-12 * P.max() + 1e-300)
    f0, df = -fs / 2, fs / nfft                         # lưới tần số sau fftshift (nfft chẵn)
    spacing = None
    for step, w_hz, span in ((0.25, 4.0, None), (0.01, 1.0, 0.3)):
        Lm = ndimage.maximum_filter1d(L, size=2 * int(round(w_hz / df)) + 1)   # vạch lệch ≤ w vẫn bắt được
        c = np.arange(lo, hi + 1e-9, step) if span is None else \
            np.arange(max(lo, spacing - span), min(hi, spacing + span) + 1e-9, step)
        sc = _comb_score(Lm, f0, df, c, fmin, fmax)
        if not np.isfinite(sc).any():
            return None, None
        spacing = float(c[int(np.argmax(sc))])
    return spacing / int(det["n_blades_per_rotor"]), spacing


def detect(x, fs, cfg, keep_maps=False):
    """Chạy toàn pipeline trên 1 vector I/Q phức. Trả về dict kết quả."""
    stft_cfg, det = cfg["stft"], cfg["detector"]
    adv_cfg = cfg.get("advanced") or {}
    x_raw = np.asarray(x).reshape(-1).astype(np.complex128)
    x = x_raw - np.mean(x_raw)                 # bỏ DC (thành phần tĩnh; clutter = 0 nên ~0)

    # [0-Adv] Khử clutter động quanh 0 Hz (chỉ chạy khi bật trong configs/stft_advanced.json)
    if adv_cfg.get("clutter_filter_enabled"):
        x = suppress_clutter(x, fs, adv_cfg)

    # [0b-Adv] Phân loại lớp thứ 3 'clutter' (chỉ chạy khi bật trong configs/stft_advanced.json)
    if adv_cfg.get("clutter_class_enabled"):
        clut_flag, clut_conf = is_clutter_only(x, fs, stft_cfg, adv_cfg)
        if clut_flag:
            f, t, Sy = baseline_stft(x, fs, stft_cfg)
            P_mean = np.mean(np.abs(Sy) ** 2, axis=1)
            out = dict(bandwidth_hz=0.0, f_lo_hz=None, f_hi_hz=None,
                       noise_floor=float(np.median(P_mean)),
                       f_body_hz=0.0, f_body_coarse_hz=0.0, predicted_class="clutter",
                       confidence_score=clut_conf, rotor_freq_hz=None, line_spacing_hz=None)
            if keep_maps:
                _, _, Sx = baseline_stft(x_raw - np.mean(x_raw), fs, stft_cfg)
                out.update(f=f, t=t, S_raw=Sx, S_md=Sy, P_mean=P_mean, y_md=x)
            return out

    f_body, f_coarse = estimate_body_doppler(x, fs, stft_cfg)
    y = extract_micro_doppler(x, fs, f_body, det)
    f, t, Sy = baseline_stft(y, fs, stft_cfg)
    P_mean = np.mean(np.abs(Sy) ** 2, axis=1)
    bw, f_lo, f_hi, floor = micro_doppler_bandwidth(f, P_mean, det["bw_threshold_db"], adv_cfg)

    T0 = det.get("T0_hz")
    if T0 is None:
        pred, conf = None, None
    else:
        pred = "uav" if bw > T0 else "bird"
        scale = det.get("confidence_scale_hz") or 0.1 * T0
        conf = float(1.0 / (1.0 + np.exp(-abs(bw - T0) / scale)))

    rotor, spacing = (None, None)
    if pred == "uav" or (pred is None):
        f_edge = max(abs(f_lo), abs(f_hi)) if f_lo is not None else None   # mép dải micro-Doppler
        rotor, spacing = estimate_rotor_freq(y, fs, f_edge, det)

    out = dict(bandwidth_hz=bw, f_lo_hz=f_lo, f_hi_hz=f_hi, noise_floor=floor,
               f_body_hz=f_body, f_body_coarse_hz=f_coarse, predicted_class=pred,
               confidence_score=conf, rotor_freq_hz=rotor if pred == "uav" else None,
               line_spacing_hz=spacing)
    if keep_maps:
        fx, tx, Sx = baseline_stft(x_raw - np.mean(x_raw), fs, stft_cfg)
        out.update(f=f, t=t, S_raw=Sx, S_md=Sy, P_mean=P_mean, y_md=y)
    return out
