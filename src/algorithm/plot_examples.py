"""
plot_examples.py — Hình minh họa từng bước pipeline cho 1 mẫu UAV và 1 mẫu chim.

    python src/algorithm/plot_examples.py            # tự chọn mẫu SNR cao nhất mỗi lớp
    python src/algorithm/plot_examples.py --uav STR_20261208_019 --bird STR_20261208_010

Kết quả: artifacts/figures/fig_pipeline_examples.png  (2 hàng: drone, chim × 4 cột)
  (a) STFT thô ±fs/2   (b) micro-Doppler sau khử thân   (c) phổ trung bình → B so với T0
  (d) drone: FFT dài 1 s của micro-Doppler, vạch cách nhau N_b·f_rot → f_rot (bước [6]);
      chim : phổ trung bình phóng to ±1 kHz, so với Doppler mũi cánh lý thuyết
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import C0, REPO_ROOT, find_signal_file, load_json, load_sample, to_db  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402


def pick(cls, data_dir, gt_dir):
    best = None
    for g in sorted(Path(gt_dir).glob("STR_*_gt.json")):
        gt = load_json(g)
        if gt["class"] != cls:
            continue
        snr = gt.get("snr_db")                                        # SNR nằm trong nhãn thật
        snr = -np.inf if snr is None else snr
        if best is None or snr > best[1]:
            best = (gt["sample_id"], snr)
    return best[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "tests"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_baseline.json"))
    ap.add_argument("--gen-config", default=str(REPO_ROOT / "configs" / "baseline_generator.json"),
                    help="chỉ để lấy fc, chiều dài lá, tần số vỗ cánh cho đường lý thuyết")
    ap.add_argument("--uav"); ap.add_argument("--bird")
    ap.add_argument("--out", default=str(REPO_ROOT / "artifacts" / "figures" / "fig_pipeline_examples.png"))
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    T0 = cfg["detector"]["T0_hz"]
    sids = {"uav": a.uav or pick("uav", a.data_dir, a.gt_dir),
            "bird": a.bird or pick("bird", a.data_dir, a.gt_dir)}

    gen = load_json(a.gen_config)
    lam = C0 / gen["from_baseline"]["fc_hz"]
    L_blade = gen["agreed_supplement"]["drone"]["blade_length_m"]
    f_flap = gen["from_baseline"]["bird"]["flapping_freq_hz"]
    nb = int(cfg["detector"]["n_blades_per_rotor"])

    fig, ax = plt.subplots(2, 4, figsize=(20, 8))
    for row, cls in enumerate(("uav", "bird")):
        sid = sids[cls]
        meta, x = load_sample(find_signal_file(a.data_dir, sid))
        gt = load_json(Path(a.gt_dir) / f"{sid}_gt.json")
        snr = gt.get("snr_db", meta.get("snr_db"))
        fs = float(meta["fs"])
        fh = fs / 2 / 1e3                                              # Nyquist [kHz]
        r = detect(x, fs, cfg, keep_maps=True)
        f, t = r["f"] / 1e3, r["t"]
        # (a) spectrogram thô
        P = to_db(np.abs(r["S_raw"]) ** 2); vmax = P.max()
        im = ax[row, 0].pcolormesh(t, f, P, vmin=vmax - 60, vmax=vmax, shading="auto", cmap="jet")
        ax[row, 0].set(ylim=(-fh, fh), xlabel="t [s]", ylabel="Doppler [kHz]",
                       title=f"{cls.upper()} {sid} — STFT thô"
                             + ("" if snr is None else f" (SNR {snr:.1f} dB)"))
        fig.colorbar(im, ax=ax[row, 0], label="dB")
        # (b) micro-Doppler (thân đã về 0 Hz và bị khử), phóng to 200 ms
        Pm = to_db(np.abs(r["S_md"]) ** 2); vmax = Pm.max()
        im = ax[row, 1].pcolormesh(t * 1e3, f, Pm, vmin=vmax - 50, vmax=vmax, shading="auto", cmap="jet")
        ax[row, 1].set(xlim=(0, 200), ylim=(-fh, fh), xlabel="t [ms]", ylabel="f − f_body [kHz]",
                       title="Micro-Doppler sau khử thân (200 ms đầu)")
        fig.colorbar(im, ax=ax[row, 1], label="dB")
        # (c) phổ trung bình + bandwidth
        ax[row, 2].plot(f, to_db(r["P_mean"]), color="k", lw=1)
        thr = r["noise_floor"] * 10 ** (cfg["detector"]["bw_threshold_db"] / 10)
        ax[row, 2].axhline(to_db(thr), color="tab:orange", ls="--", label="sàn nhiễu + 3 dB")
        if r["f_lo_hz"] is not None:
            ax[row, 2].axvspan(r["f_lo_hz"] / 1e3, r["f_hi_hz"] / 1e3, color="tab:blue", alpha=.15,
                               label=f"B = {r['bandwidth_hz']:.0f} Hz")
        ax[row, 2].set(xlim=(-fh, fh), xlabel="f − f_body [kHz]", ylabel="P̄(f) [dB]",
                       title=f"Phổ TB → B vs T0={T0:.0f} Hz → '{r['predicted_class']}'")
        ax[row, 2].legend(fontsize=8); ax[row, 2].grid(alpha=.3)
        # (d) bước [6] (drone) / micro-Doppler cánh chim so với lý thuyết
        y = r["y_md"]
        N = y.size
        nfft = int(2 ** np.ceil(np.log2(2 * N)))
        Y = to_db(np.abs(np.fft.fftshift(np.fft.fft(y * np.hanning(N), nfft))) ** 2)
        fy = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
        if cls == "uav":
            f_tip = 2 * 2 * np.pi * gt["rotor_freq"] * L_blade * np.cos(np.deg2rad(gt["elevation"])) / lam
            ax[row, 3].plot(fy / 1e3, Y - Y.max(), color="k", lw=0.6)
            sp = r["line_spacing_hz"]
            if sp:
                for k in range(1, int(f_tip // sp) + 2):
                    ax[row, 3].axvline(k * sp / 1e3, color="tab:red", lw=0.8, alpha=.5)
            ax[row, 3].axvline(f_tip / 1e3, color="tab:blue", ls="--", lw=1.5,
                               label=f"f_tip lý thuyết = {f_tip:.0f} Hz")
            ax[row, 3].set(xlim=(0, min(fh, f_tip / 1e3 * 1.15)), ylim=(-60, 3),
                           xlabel="f − f_body [kHz]", ylabel="FFT 1 s [dB]",
                           title=(f"[6] vạch cách Δ = {sp:.2f} Hz → f_rot = Δ/{nb} = {r['rotor_freq_hz']:.2f} Hz"
                                  f"\n(thật {gt['rotor_freq']:.2f} Hz)") if sp else "[6] không tìm được vạch")
            ax[row, 3].plot([], [], color="tab:red", lw=0.8, label="k·Δ (vạch ước lượng)")
        else:
            A = np.deg2rad(gt.get("flap_amplitude_deg", 45.0)); Lw = gt.get("wing_length_m", 0.4)
            f_w = 2 * A * 2 * np.pi * f_flap * Lw / lam                # chặn trên Doppler mũi cánh
            ax[row, 3].plot(f * 1e3, to_db(r["P_mean"]), color="k", lw=1, label="phổ TB (STFT)")
            ax[row, 3].axhline(to_db(thr), color="tab:orange", ls="--", label="sàn nhiễu + 3 dB")
            ax[row, 3].axvspan(-f_w, f_w, color="tab:green", alpha=.15,
                               label=f"±{f_w:.0f} Hz: Doppler mũi cánh lý thuyết (cận trên)")
            ax[row, 3].set(xlim=(-1000, 1000), xlabel="f − f_body [Hz]", ylabel="P̄(f) [dB]",
                           title=f"Chim: micro-Doppler cánh, B = {r['bandwidth_hz']:.0f} Hz\n"
                                 f"(bin {fs / cfg['stft']['nfft']:.1f} Hz)")
        ax[row, 3].legend(fontsize=8, loc="lower left" if cls == "uav" else "upper right")
        ax[row, 3].grid(alpha=.3)
        print(f"{cls}: {sid} B={r['bandwidth_hz']:.0f} Hz pred={r['predicted_class']} "
              f"f_body={r['f_body_hz']:.1f} (true {gt['true_body_doppler_hz']}) "
              f"f_rot={'—' if r['rotor_freq_hz'] is None else round(r['rotor_freq_hz'], 2)} "
              f"(true {'—' if gt['rotor_freq'] is None else round(gt['rotor_freq'], 2)})")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
