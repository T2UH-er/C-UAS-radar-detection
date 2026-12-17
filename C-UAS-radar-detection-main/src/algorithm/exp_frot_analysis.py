import os
import numpy as np
from scipy.signal import stft
import matplotlib.pyplot as plt

# Tạo thư mục lưu hình trong artifacts/figures để dễ chèn vào báo cáo
OUT_DIR = os.path.join("artifacts", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Thông số Baseline v1.0 của nhóm 3C
c = 299792458.0
fc = 5.8e9
lam = c / fc          # ~0.0517 m
fs = 10000            # 10 kHz
T_dur = 1.0           # Thời lượng 1s (10000 mẫu)
L = 0.12              # Chiều dài cánh quạt (bạn sửa lại theo đúng docs/data-model.md nếu khác)
N_rotors = 4          # UAV 4 cánh
T0 = 2246.1           # Ngưỡng phân loại hiện tại (Hz)

def simulate_uav_iq(f_rot, L=0.12, beta_deg=0, snr_db=20):
    t = np.arange(0, T_dur, 1/fs)
    beta = np.deg2rad(beta_deg)
    omega = 2 * np.pi * f_rot
    
    # Thân đứng yên (v_body = 0) để tập trung vào micro-Doppler cánh quạt
    sig = np.ones_like(t, dtype=complex) * 1.0
    
    # 4 rotor x 2 mũi lá = 8 mũi lá + thân (9 điểm)
    rng = np.random.default_rng(42)
    for r in range(N_rotors):
        phi0 = rng.uniform(0, 2*np.pi)
        for b in range(2):
            phi = phi0 + b * np.pi
            R_t = L * np.cos(beta) * np.sin(omega * t + phi)
            sig += 0.25 * np.exp(-1j * 4 * np.pi * R_t / lam)
            
    # Nhiễu Gauss
    sig_power = np.mean(np.abs(sig)**2)
    noise_power = sig_power / (10**(snr_db/10))
    noise = np.sqrt(noise_power/2) * (rng.standard_normal(len(t)) + 1j*rng.standard_normal(len(t)))
    return t, sig + noise

def compute_stft_and_bandwidth(sig, fs=10000, thresh_db=-20):
    f, t_stft, Zxx = stft(sig, fs=fs, window='hann', nperseg=128, 
                          noverlap=96, nfft=256, return_onesided=False)
    f = np.fft.fftshift(f)
    S = np.fft.fftshift(np.abs(Zxx), axes=0)
    S_db = 20 * np.log10(S / (np.max(S) + 1e-12) + 1e-12)
    
    mask = np.max(S_db, axis=1) > thresh_db
    B = (f[mask].max() - f[mask].min()) if np.any(mask) else 0.0
    return f, t_stft, S_db, B

def compute_cadence_spectrum(sig, fs=10000):
    _, _, Zxx = stft(sig, fs=fs, window='hann', nperseg=128, 
                     noverlap=96, nfft=256, return_onesided=False)
    S = np.fft.fftshift(np.abs(Zxx), axes=0)
    
    hop = 128 - 96
    fs_cvd = fs / hop
    
    S_ac = S - np.mean(S, axis=1, keepdims=True)
    cvd = np.abs(np.fft.rfft(S_ac, axis=1))
    f_cadence = np.fft.rfftfreq(S.shape[1], d=1/fs_cvd)
    
    cadence_profile = np.mean(cvd, axis=0)
    cadence_profile /= np.max(cadence_profile) + 1e-12
    return f_cadence, cadence_profile

# =========================
# THÍ NGHIỆM 1: Sweep f_rot
# =========================
print("Đang chạy Thí nghiệm 1: Sweep f_rot vs Bandwidth B...")
f_rot_list = np.linspace(15, 200, 35)
B_measured, B_theory = [], []

for fr in f_rot_list:
    _, sig = simulate_uav_iq(f_rot=fr, L=L, beta_deg=0, snr_db=20)
    _, _, _, B_meas = compute_stft_and_bandwidth(sig, fs=fs, thresh_db=-20)
    B_measured.append(B_meas)
    B_th = 2 * (4 * np.pi * fr * L / lam)
    B_theory.append(min(B_th, fs))

plt.figure(figsize=(8, 5))
plt.plot(f_rot_list, B_measured, 'o-', label='Băng thông đo được (STFT)', color='navy')
plt.plot(f_rot_list, B_theory, '--', label='Lý thuyết $2 f_{d,max}$ (giới hạn bởi $f_s$)', color='orange')
plt.axhline(T0, color='red', linestyle=':', linewidth=2, label=f'Ngưỡng $T_0 = {T0}$ Hz')
plt.axhline(391, color='green', linestyle='-.', linewidth=1.5, label='Vùng an toàn dưới Baseline (391 Hz)')
plt.title('Ảnh hưởng của tốc độ quay $f_{rot}$ đến băng thông micro-Doppler $B$')
plt.xlabel('Tốc độ quay $f_{rot}$ (Hz)')
plt.ylabel('Băng thông micro-Doppler $B$ (Hz)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'exp1_frot_vs_bandwidth.png'), dpi=200)
plt.close()

# ===================================
# THÍ NGHIỆM 2: Kiểm tra Aliasing STFT
# ===================================
print("Đang chạy Thí nghiệm 2: Kiểm tra giới hạn Nyquist (Aliasing)...")
fd_targets = [3000, 4400, 6500]
titles = ['Bình thường ($f_{d,max} = 3.0$ kHz)', 
          'Sát ngưỡng ($f_{d,max} = 4.4$ kHz)', 
          'Bị Aliasing ($f_{d,max} = 6.5$ kHz)']

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
for ax, fd_t, title in zip(axes.ravel(), fd_targets, titles):
    fr = (fd_t * lam) / (4 * np.pi * L)
    _, sig = simulate_uav_iq(f_rot=fr, L=L, snr_db=20)
    f, t_stft, S_db, _ = compute_stft_and_bandwidth(sig, fs=fs)
    
    im = ax.pcolormesh(t_stft*1000, f, S_db, vmin=-35, vmax=0, shading='gouraud', cmap='jet')
    ax.set_title(f'{title}\n($f_{{rot}} = {fr:.1f}$ Hz)')
    ax.set_xlabel('Thời gian (ms)')
    if ax == axes[0, 0]:
        ax.set_ylabel('Tần số Doppler (Hz)')
    ax.axhline(5000, color='white', linestyle='--', alpha=0.5)
    ax.axhline(-5000, color='white', linestyle='--', alpha=0.5)

fig.colorbar(im, ax=axes.ravel().tolist(), label='Biên độ chuẩn hóa (dB)')
plt.suptitle('So sánh phổ STFT ở $f_s = 10$ kHz khi tăng tốc độ quay cánh quạt', y=1.02)
plt.savefig(os.path.join(OUT_DIR, 'exp2_aliasing_stft.png'), dpi=200, bbox_inches='tight')
plt.close()

# ===================================
# THÍ NGHIỆM 3: Phổ nhịp CVD
# ===================================
print("Đang chạy Thí nghiệm 3: So sánh phổ nhịp CVD...")
_, sig_drone_slow = simulate_uav_iq(f_rot=15, L=L, snr_db=20)
_, sig_drone_slow = simulate_uav_iq(f_rot=30, L=L, snr_db=20)
t = np.arange(0, T_dur, 1/fs)
sig_bird = 1.0 + 0.5 * np.exp(-1j * 4 * np.pi * (0.15 * np.sin(2*np.pi*5*t)) / lam)

fc_d, prof_d = compute_cadence_spectrum(sig_drone_slow, fs=fs)
fc_b, prof_b = compute_cadence_spectrum(sig_bird, fs=fs)

plt.figure(figsize=(8, 4.5))
plt.plot(fc_d, prof_d, label='Drone quay chậm ($f_{rot} = 20$ Hz)', color='blue', linewidth=1.8)
plt.plot(fc_b, prof_b, label='Chim vỗ cánh ($f_{flap} = 5$ Hz)', color='orange', linewidth=1.8)
plt.xlim(0, 100)
plt.title('So sánh phổ nhịp (Cadence Spectrum) giữa Drone quay chậm và Chim')
plt.xlabel('Tần số lặp lại / Cadence Frequency (Hz)')
plt.ylabel('Biên độ chuẩn hóa')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'exp3_cvd_comparison.png'), dpi=200)
plt.close()

print(f"Hoàn tất! Đã lưu 3 hình ảnh vào thư mục: {OUT_DIR}/")