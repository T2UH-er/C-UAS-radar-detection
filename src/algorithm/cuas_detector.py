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


def _passband_ref(f, arr, fs, adv_cfg):
    """Lọc dải thông |f| <= passband_floor_ratio * fs khi ước lượng sàn nhiễu (tránh stopband LPF máy thu)."""
    ratio = (adv_cfg or {}).get("passband_floor_ratio")
    if ratio is None:
        return arr
    m = np.abs(f) <= float(ratio) * fs
    return arr[m] if np.any(m) else arr


def _detect_clutter_edge_hz(x, fs, stft_cfg, adv_cfg):
    """Ước lượng tự động bề rộng 1 phía của vòm clutter đối xứng quanh 0 Hz.

    Clutter động (cây cối, mặt đất) luôn phân bố ĐỐI XỨNG hai phía quanh 0 Hz,
    còn Doppler thân mục tiêu bay (UAV/chim) nằm LỆCH VỀ MỘT PHÍA (+f_body hoặc -f_body).
    Nhờ lấy min(Pm(+f), Pm(-f)) đối xứng quanh 0 Hz, hàm nhận diện chính xác khi nào
    tín hiệu thực sự có clutter mà không bị đánh lừa bởi mục tiêu bay sạch (không clutter).
    Trả về 0.0 nếu không phát hiện clutter quanh 0 Hz.
    """
    f, _, S = baseline_stft(x, fs, stft_cfg)
    Pm = np.mean(np.abs(S) ** 2, axis=1)
    floor = float(np.percentile(_passband_ref(f, Pm, fs, adv_cfg), 20.0))
    n = len(f)
    zero_idx = int(np.argmin(np.abs(f)))
    df = float(f[1] - f[0])

    detect_db = float(adv_cfg.get("clutter_detect_db", 6.0))
    edge_db = float(adv_cfg.get("clutter_edge_db", 4.5))
    max_notch = float(adv_cfg.get("clutter_max_notch_hz", 210.0))
    max_bins = max(1, int(np.ceil(max_notch / df)))

    # Kiểm tra 2 bin đối xứng kề 0 Hz (≈ ±39 Hz và ±78 Hz)
    inner_sym = []
    for k in (1, 2):
        if zero_idx - k >= 0 and zero_idx + k < n:
            inner_sym.append(min(float(Pm[zero_idx - k]), float(Pm[zero_idx + k])))
    if not inner_sym:
        return 0.0
    inner_db = 10.0 * np.log10((max(inner_sym) + 1e-30) / (floor + 1e-30))
    if inner_db < detect_db:
        return 0.0

    # Quét ra ngoài theo cặp đối xứng để tìm đúng mép đuôi clutter (chặn cả σ_c = 60 Hz)
    edge_bin = 1
    for k in range(1, max_bins + 1):
        if zero_idx - k < 0 or zero_idx + k >= n:
            break
        sym_val = min(float(Pm[zero_idx - k]), float(Pm[zero_idx + k]))
        sym_db = 10.0 * np.log10((sym_val + 1e-30) / (floor + 1e-30))
        if sym_db >= edge_db:
            edge_bin = k
        else:
            break
    return float(edge_bin * df)


def suppress_clutter(x, fs, adv_cfg, stft_cfg=None):
    """[0-Adv] Khử clutter động quanh 0 Hz trước khi tìm Doppler thân.

    Mặc định trong Baseline (clutter_filter_enabled = false) hàm này KHÔNG được gọi.
    Khi bật clutter_filter_enabled = true trong configs/stft_advanced.json:
    - Nếu clutter_adaptive = true (mặc định mới): tự kiểm tra xem quanh 0 Hz có vòm clutter
      đối xứng thật không. Nếu tín hiệu SẠCH (không clutter, vd dữ liệu 50–150 Hz hoặc nhiều
      điểm phản xạ) → bỏ qua lọc để không cắt nhầm mục tiêu bay ngang |f_body| nhỏ.
      Nếu CÓ clutter → tự nới tần số cắt fc_notch bám theo bề rộng thực tế của đuôi clutter
      (lên tới clutter_max_notch_hz) để diệt sạch clutter mạnh mức high (σ_c = 60 Hz).
    - Nếu clutter_adaptive = false: lọc thông cao Butterworth cố định tại clutter_notch_hz.
    """
    base_notch = float(adv_cfg.get("clutter_notch_hz", 120.0))
    order = int(adv_cfg.get("clutter_notch_order", 4))
    if base_notch <= 0.0:
        return x, False

    if adv_cfg.get("clutter_adaptive", False) and stft_cfg is not None:
        edge_hz = _detect_clutter_edge_hz(x, fs, stft_cfg, adv_cfg)
        if edge_hz <= 0.0:
            return x, False
        margin_hz = float(adv_cfg.get("clutter_notch_margin_hz", 35.0))
        max_notch = float(adv_cfg.get("clutter_max_notch_hz", 210.0))
        fc_notch = min(max_notch, max(base_notch, edge_hz + margin_hz))
    else:
        fc_notch = base_notch

    sos = signal.butter(order, fc_notch, btype="highpass", fs=fs, output="sos")
    x_clean = signal.sosfiltfilt(sos, x.real) + 1j * signal.sosfiltfilt(sos, x.imag)
    return x_clean, True


def is_clutter_only(x_clean, fs, stft_cfg, adv_cfg):
    """[0b-Adv] Kiểm tra mẫu chỉ có clutter (không có mục tiêu) sau khi đã lọc clutter.

    So sánh đỉnh phổ STFT trung bình với sàn nhiễu ước lượng bằng phân vị 20% (tránh bị
    median đẩy cao khi phổ UAV rộng). Nếu đỉnh vượt sàn nhiễu nhỏ hơn target_peak_margin_db
    → kết luận không có mục tiêu ('clutter').
    Trả về (is_clutter: bool, confidence: float).
    """
    f, _, S = baseline_stft(x_clean, fs, stft_cfg)
    Pm = np.mean(np.abs(S) ** 2, axis=1)
    floor = float(np.percentile(_passband_ref(f, Pm, fs, adv_cfg), 20.0))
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


def micro_doppler_bandwidth(f, P_mean, k_db, adv_cfg=None, fs=None):
    """[4 | Vùng sửa của Người 2 - Med] B = f_max − f_min của các bin vượt sàn nhiễu k dB.

    Mặc định Baseline dùng sàn nhiễu = median(P_mean).
    Khi bật passband_floor_ratio trong configs/stft_advanced.json, sàn nhiễu chỉ tính trong dải thông
    |f| <= ratio * fs để tránh vùng stopband suy giảm của bộ lọc thông thấp máy thu (vd ±4.4 kHz).
    """
    P_ref = _passband_ref(f, P_mean, fs, adv_cfg) if fs is not None else P_mean
    method = (adv_cfg or {}).get("bw_method", "median")
    if method == "percentile":
        q = float((adv_cfg or {}).get("bw_percentile", 20.0))
        floor = float(np.percentile(P_ref, q))
    else:
        floor = float(np.median(P_ref))
    mask = P_mean > floor * 10 ** (k_db / 10)
    if (adv_cfg or {}).get("passband_floor_ratio") is not None and fs is not None:
        mask = mask & (np.abs(f) <= min(0.45, float(adv_cfg["passband_floor_ratio"]) + 0.05) * fs)
    if not np.any(mask):
        return 0.0, None, None, floor
    fb = f[mask]
    return float(fb.max() - fb.min()), float(fb.min()), float(fb.max()), float(floor)


def harmonic_gap_comb_score(y, fs, det, adv_cfg):
    """[4b-Adv] Phát hiện lược vạch phổ điều hòa rotor (thuần DSP) cho mục tiêu tán xạ dồn về gốc lá.

    Giải quyết hạn chế của độ rộng băng STFT (B > T0) khi năng lượng cánh quạt dồn về gần trục quay
    (vd bộ hard_100pts của nhóm 3B có mũi lá yếu bằng 1/144 gốc lá → băng thông STFT bị co hẹp < T0).
    Kết hợp 2 thang phân giải phổ trên tín hiệu micro-Doppler y[n]:
      1) Welch PSD phân giải trung bình (nperseg = 1024, chồng lấp 75% → df ≈ 4.88 Hz):
         đủ hẹp để tách các vạch hài cách nhau Δ = N_b·f_rot ∈ [100, 300] Hz, đủ rộng để chịu
         trượt Doppler (chirp) khi bay ngang gần radar, đồng thời giảm mạnh phương sai sàn nhiễu.
      2) FFT dài 1 s (df ≈ 0.31 Hz): bắt các vạch hài hẹp siêu yếu ở SNR âm.
    Chống dương tính giả từ chim vỗ 5 Hz (vốn có bờ dốc cánh & đỉnh đổi chiều sin ở ±f_wing):
      • Đo độ nổi trên CẢ HAI VAI ±[15..38] Hz (loại bờ dốc đơn điệu).
      • Trừ mức lấp khe trống giữa các vạch hài (k - 0.5)·Δ (tối thiểu 65 Hz).
      • Giảm điểm riêng cho ứng viên chỉ có hài bậc 1 (Δ < 160 Hz) nếu vùng khe trong [60, 100] Hz
        đang bị lấp đầy bởi năng lượng cánh chim, và phạt lân cận ±5 Hz trên FFT 1 s.
    Trả về dict: w_score, w_delta, hr_score, hr_delta.
    """
    nperseg = min(int(adv_cfg.get("harmonic_welch_nperseg", 1024)), len(y))
    noverlap = int(0.75 * nperseg)
    nfft = max(2048, int(2 ** np.ceil(np.log2(2 * nperseg))))
    fw, Pw = signal.welch(
        y, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
        nfft=nfft, return_onesided=False, detrend=False, scaling="spectrum",
    )
    fw = np.fft.fftshift(fw)
    Pw = np.fft.fftshift(Pw)
    df = float(fw[1] - fw[0])

    floor_g = float(np.percentile(_passband_ref(fw, Pw, fs, adv_cfg), 25.0))
    Lw = 10.0 * np.log10((Pw + 1e-30) / (floor_g + 1e-30))

    # Độ nổi trên cả hai vai trái/phải ±[15..38] Hz
    w_bins = max(3, int(round(22.0 / df)) | 1)
    shift_bins = max(2, int(round(26.0 / df)))
    med_s = ndimage.median_filter(Lw, size=w_bins)
    left_sh = np.roll(med_s, shift_bins)
    left_sh[:shift_bins] = med_s[:shift_bins]
    right_sh = np.roll(med_s, -shift_bins)
    right_sh[-shift_bins:] = med_s[-shift_bins:]
    base_2sh = np.maximum(0.0, np.maximum(left_sh, right_sh))

    Lw_pk = ndimage.maximum_filter1d(Lw, size=3)
    L_prom = Lw_pk - base_2sh
    val_bins = max(3, int(round(30.0 / df)) | 1)
    Lw_val = ndimage.median_filter(Lw, size=val_bins)

    lo, hi = det.get("rotor_search_hz", [95.0, 305.0])
    fmin = float(det.get("rotor_line_fmin_hz", 80.0))
    cands = np.arange(float(lo), float(hi) + 1e-9, 1.0)
    ks = np.arange(1, 7, dtype=float)
    Fp = cands[:, None] * ks[None, :]
    ok = (Fp >= fmin) & (Fp <= 0.48 * fs)
    ip = np.clip(np.rint((Fp - fw[0]) / df).astype(np.int64), 0, fw.size - 1)
    im = np.clip(np.rint((-Fp - fw[0]) / df).astype(np.int64), 0, fw.size - 1)

    # Khe trống giữa các vạch hài (k - 0.5)·Δ (chặn dưới 65 Hz để nằm ngoài bộ lọc thông cao 50 Hz)
    Fv = np.maximum(65.0, cands[:, None] * (ks[None, :] - 0.5))
    ivp = np.clip(np.rint((Fv - fw[0]) / df).astype(np.int64), 0, fw.size - 1)
    ivm = np.clip(np.rint((-Fv - fw[0]) / df).astype(np.int64), 0, fw.size - 1)
    ep = np.minimum(L_prom[ip], Lw_pk[ip] - np.maximum(0.0, Lw_val[ivp]))
    em = np.minimum(L_prom[im], Lw_pk[im] - np.maximum(0.0, Lw_val[ivm]))

    dz_w = float(adv_cfg.get("harmonic_welch_deadzone_db", 1.8))
    vp = np.maximum(0.0, ep - dz_w) * ok
    vm = np.maximum(0.0, em - dz_w) * ok
    ev_k = np.minimum(vp, vm) + 0.25 * (vp + vm)
    ev_k1 = ev_k[:, 0]
    ev_k2p = np.sum(ev_k[:, 1:], axis=1)

    # Mức lấp năng lượng cánh chim trong khe [60, 100] Hz
    m_int = (np.abs(fw) >= 60.0) & (np.abs(fw) <= 100.0)
    int_fill = float(np.mean(np.maximum(0.0, Lw[m_int] - 1.5))) if np.any(m_int) else 0.0
    bird_damp = np.where((ev_k2p < 1.5) & (cands < 160.0), 0.7 * int_fill, 0.0)
    score_w = np.maximum(0.0, ev_k1 - bird_damp) + ev_k2p
    bi_w = int(np.argmax(score_w))

    # Thang 2: FFT dài 1 s (bắt các vạch hài rất hẹp ở SNR âm, có phạt lân cận ±5 Hz của chim)
    N = y.size
    nfft_hr = int(2 ** np.ceil(np.log2(2 * N)))
    P_hr = np.abs(np.fft.fftshift(np.fft.fft(y * np.hanning(N), nfft_hr))) ** 2
    df_hr = fs / nfft_hr
    f0_hr = -fs / 2
    fy_hr = f0_hr + np.arange(nfft_hr) * df_hr
    L_hr = 10.0 * np.log10((P_hr + 1e-30) / (float(np.median(_passband_ref(fy_hr, P_hr, fs, adv_cfg))) + 1e-30))
    w_hr = max(5, int(round(20.0 / df_hr)) | 1)
    sh_hr = max(3, int(round(22.0 / df_hr)))
    med_hr = ndimage.median_filter(L_hr, size=w_hr)
    l_hr = np.roll(med_hr, sh_hr)
    l_hr[:sh_hr] = med_hr[:sh_hr]
    r_hr = np.roll(med_hr, -sh_hr)
    r_hr[-sh_hr:] = med_hr[-sh_hr:]
    L_hr_pk = ndimage.maximum_filter1d(L_hr, size=2 * int(round(1.5 / df_hr)) + 1)
    Lp_hr = L_hr_pk - np.maximum(0.0, np.maximum(l_hr, r_hr))

    c2 = np.arange(float(lo), float(hi) + 1e-9, 0.5)
    ks2 = np.arange(1, 5, dtype=float)
    Fp2 = c2[:, None] * ks2[None, :]
    ok2 = (Fp2 >= fmin) & (Fp2 <= 0.48 * fs)
    ip2 = np.clip(np.rint((Fp2 - f0_hr) / df_hr).astype(np.int64), 0, nfft_hr - 1)
    im2 = np.clip(np.rint((-Fp2 - f0_hr) / df_hr).astype(np.int64), 0, nfft_hr - 1)
    ip2_5 = np.clip(np.rint((Fp2 - 5.0 - f0_hr) / df_hr).astype(np.int64), 0, nfft_hr - 1)
    im2_5 = np.clip(np.rint((-Fp2 + 5.0 - f0_hr) / df_hr).astype(np.int64), 0, nfft_hr - 1)
    dz_hr = float(adv_cfg.get("harmonic_fft_deadzone_db", 9.5))
    vp2 = np.maximum(0.0, Lp_hr[ip2] - np.maximum(dz_hr, 0.7 * Lp_hr[ip2_5] + 4.0)) * ok2
    vm2 = np.maximum(0.0, Lp_hr[im2] - np.maximum(dz_hr, 0.7 * Lp_hr[im2_5] + 4.0)) * ok2
    ev2 = np.minimum(vp2, vm2) + 0.15 * (vp2 + vm2)
    ev2_k1 = ev2[:, 0]
    ev2_k2p = np.sum(ev2[:, 1:], axis=1)
    bird_damp2 = np.where((ev2_k2p < 1.5) & (c2 < 160.0), 1.0 * int_fill, 0.0)
    score_hr = np.maximum(0.0, ev2_k1 - bird_damp2) + ev2_k2p
    bi_hr = int(np.argmax(score_hr))

    return dict(
        w_score=float(score_w[bi_w]),
        w_delta=float(cands[bi_w]),
        hr_score=float(score_hr[bi_hr]),
        hr_delta=float(c2[bi_hr]),
    )


# Điểm "giữa 2 vạch" dùng để phạt khi chọn nhầm bội số của khoảng cách vạch thật (xem estimate_rotor_freq)
_COMB_FRACTIONS = (1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4)


def _comb_score(Lm, f0, df, cands, fmin, fmax, pen_weight=1.0):
    """score(Δ) = TB mức phổ tại các vạch ±kΔ − pen_weight · mức 'giữa vạch' lớn nhất.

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
    score = line - pen_weight * pen
    score[(n_line < 4) | ~np.isfinite(pen)] = -np.inf   # cần ≥ 2 vạch mỗi phía
    return score


def _refine_spacing_1s(y, fs, delta0, fmin, n_harm=3):
    """Tinh chỉnh khoảng cách vạch Δ quanh delta0 (±4 Hz, bước 0.01 Hz) trên FFT dài 1 s (k = 1..n_harm)."""
    N = y.size
    nfft = int(2 ** np.ceil(np.log2(2 * N)))
    P = np.abs(np.fft.fftshift(np.fft.fft(y * np.hanning(N), nfft))) ** 2
    L = 10.0 * np.log10(P + 1e-12 * P.max() + 1e-300)
    f0, df = -fs / 2, fs / nfft
    Lm = ndimage.maximum_filter1d(L, size=2 * int(round(1.0 / df)) + 1)
    cands = np.arange(max(fmin, delta0 - 4.0), min(0.48 * fs, delta0 + 4.0) + 1e-9, 0.01)
    ks = np.arange(1, n_harm + 1, dtype=float)
    F = cands[:, None] * ks[None, :]
    ok = (F >= fmin) & (F <= 0.48 * fs)
    ip = np.clip(np.rint((F - f0) / df).astype(np.int64), 0, Lm.size - 1)
    im = np.clip(np.rint((-F - f0) / df).astype(np.int64), 0, Lm.size - 1)
    # Ưu tiên hài bậc 1–2 (mạnh nhất khi năng lượng dồn về gốc lá)
    w = 1.0 / ks[None, :]
    sc = ((Lm[ip] + Lm[im]) * ok * w).sum(axis=1) / np.maximum((2.0 * ok * w).sum(axis=1), 1e-9)
    return float(cands[int(np.argmax(sc))])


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
    pen_weight = float(det.get("comb_penalty_weight", 1.0))
    spacing = None
    for step, w_hz, span in ((0.25, 4.0, None), (0.01, 1.0, 0.3)):
        Lm = ndimage.maximum_filter1d(L, size=2 * int(round(w_hz / df)) + 1)   # vạch lệch ≤ w vẫn bắt được
        c = np.arange(lo, hi + 1e-9, step) if span is None else \
            np.arange(max(lo, spacing - span), min(hi, spacing + span) + 1e-9, step)
        sc = _comb_score(Lm, f0, df, c, fmin, fmax, pen_weight=pen_weight)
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
    clutter_filtered = False
    if adv_cfg.get("clutter_filter_enabled"):
        x, clutter_filtered = suppress_clutter(x, fs, adv_cfg, stft_cfg=stft_cfg)

    # [0b-Adv] Phân loại lớp thứ 3 'clutter' (luôn kiểm tra khi bật clutter_class_enabled,
    # kể cả trường hợp clutter 100% tĩnh đã bị khử sạch ở bước trừ DC, chỉ còn nền AWGN)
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
    bw, f_lo, f_hi, floor = micro_doppler_bandwidth(f, P_mean, det["bw_threshold_db"], adv_cfg, fs=fs)

    T0 = det.get("T0_hz")
    harm = None
    if adv_cfg.get("harmonic_comb_enabled"):
        harm = harmonic_gap_comb_score(y, fs, det, adv_cfg)

    if T0 is None:
        pred, conf = None, None
    else:
        bw_uav = bw > T0
        harm_uav = False
        w_thr = float(adv_cfg.get("harmonic_welch_threshold", 2.0))
        hr_thr = float(adv_cfg.get("harmonic_fft_threshold", 1.5))
        if harm is not None:
            harm_uav = (harm["w_score"] > w_thr) or (harm["hr_score"] > hr_thr)

        # Khi bật harmonic_primary: quyết định theo đặc trưng lược vạch hài (miễn nhiễm cả đuôi clutter AR(1)
        # trơn kéo phình B của nhóm 3A lẫn tán xạ gốc lá co hẹp B của nhóm 3B).
        if harm is not None and adv_cfg.get("harmonic_primary", False):
            pred = "uav" if harm_uav else "bird"
            ratio = max(harm["w_score"] / max(w_thr, 1e-6), harm["hr_score"] / max(hr_thr, 1e-6))
            conf = float(1.0 / (1.0 + np.exp(-abs(ratio - 1.0) / 0.35)))
        else:
            pred = "uav" if (bw_uav or harm_uav) else "bird"
            scale = det.get("confidence_scale_hz") or 0.1 * T0
            if pred == "uav" and not bw_uav and harm is not None:
                ratio = max(harm["w_score"] / max(w_thr, 1e-6), harm["hr_score"] / max(hr_thr, 1e-6))
                conf = float(1.0 / (1.0 + np.exp(-(ratio - 1.0) / 0.5)))
            else:
                conf = float(1.0 / (1.0 + np.exp(-abs(bw - T0) / scale)))

    rotor, spacing = (None, None)
    if pred == "uav" or (pred is None):
        f_edge = max(abs(f_lo), abs(f_hi)) if f_lo is not None else None   # mép dải micro-Doppler
        if pred == "uav" and not bw_uav and harm is not None:
            # UAV băng hẹp (dồn biên độ về gốc lá): tinh chỉnh trực tiếp quanh Δ từ harmonic_gap_comb_score
            # để tránh bị nhiễu ở dải tần cao kéo lệch sang ước hài Δ/2
            delta0 = harm["hr_delta"] if harm["hr_score"] > hr_thr else harm["w_delta"]
            spacing = _refine_spacing_1s(y, fs, delta0, float(det["rotor_line_fmin_hz"]))
            rotor = spacing / int(det["n_blades_per_rotor"])
        else:
            rotor, spacing = estimate_rotor_freq(y, fs, f_edge, det)
            if rotor is None and harm is not None:
                delta0 = harm["hr_delta"] if harm["hr_score"] > hr_thr else harm["w_delta"]
                spacing = _refine_spacing_1s(y, fs, delta0, float(det["rotor_line_fmin_hz"]))
                rotor = spacing / int(det["n_blades_per_rotor"])

    out = dict(bandwidth_hz=bw, f_lo_hz=f_lo, f_hi_hz=f_hi, noise_floor=floor,
               f_body_hz=f_body, f_body_coarse_hz=f_coarse, predicted_class=pred,
               confidence_score=conf, rotor_freq_hz=rotor if pred == "uav" else None,
               line_spacing_hz=spacing,
               harmonic_welch_score=None if harm is None else harm["w_score"],
               harmonic_fft_score=None if harm is None else harm["hr_score"])
    if keep_maps:
        fx, tx, Sx = baseline_stft(x_raw - np.mean(x_raw), fs, stft_cfg)
        out.update(f=f, t=t, S_raw=Sx, S_md=Sy, P_mean=P_mean, y_md=y)
    return out
