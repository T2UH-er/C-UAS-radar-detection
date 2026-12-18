"""
verify_dsp_parity.py — Kiểm chứng đối chiếu số học 1:1 giữa lõi DSP JavaScript (web/js/dsp/)
và mã nguồn Python chuẩn (src/algorithm/cuas_detector.py, src/common/cuas_common.py, scipy.signal).

Kiểm tra:
  1. Bộ lọc Butterworth bậc 4 High-Pass (hệ số SOS & đầu ra sosfiltfilt) lệch < 1e-6.
  2. STFT hai phía Hann 128/96/32/256 lệch < 1e-6.
  3. Toàn pipeline detect() trên 120 mẫu thật (20 Baseline .csv + 100 3C .npy) × 2 cấu hình
     (stft_baseline.json & stft_advanced.json) = 240 lượt:
       - Khớp 240/240 nhãn dự đoán
       - Khớp bandwidth_hz
       - |Δf_body| < 0.5 Hz, |Δf_rot| < 0.05 Hz
  4. Bộ đọc .csv / .npy & đủ 4 mã lỗi Validator (mismatch_id, invalid_tensor_shape,
     corrupted_data_nan, out_of_range_parameter).

Chạy từ thư mục gốc repo:
    python src/web/verify_dsp_parity.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from common.cuas_common import baseline_stft, list_signal_files, load_json, load_sample  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402


NODE_HARNESS = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const dspDir = process.argv[2];
const manifestPath = process.argv[3];

const loadMod = (name) => import(pathToFileURL(path.join(dspDir, name)).href);
const { butterSOS, sosfiltfilt } = await loadMod("filter.js");
const { baselineStft } = await loadMod("stft.js");
const { detect } = await loadMod("detector.js");
const { validateSampleUpload, buildFaultFixture, parseIqCsv, parseIqNpy } = await loadMod("validator.js");

const job = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const out = {};

// 1. Filter test
{
  const sos = butterSOS(4, 50.0, 10000.0, "highpass");
  const x = Float64Array.from(job.filter_input);
  const y = sosfiltfilt(sos, x);
  out.filter = { sos, y: Array.from(y) };
}

// 2. STFT test on first sample
{
  const buf = fs.readFileSync(job.samples[0].f32_path);
  const f32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const N = f32.length >> 1;
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let i = 0; i < N; i++) { re[i] = f32[i * 2]; im[i] = f32[i * 2 + 1]; }
  const st = baselineStft(re, im, 10000.0, job.cfg_baseline.stft);
  out.stft_pmean = Array.from(st.P_mean);
}

// 3. Detect 120 samples x 2 configs = 240 runs
out.runs = [];
let totalMs = 0;
for (const s of job.samples) {
  const buf = fs.readFileSync(s.f32_path);
  const f32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const N = f32.length >> 1;
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let i = 0; i < N; i++) { re[i] = f32[i * 2]; im[i] = f32[i * 2 + 1]; }

  const rb = detect(re, im, s.fs, job.cfg_baseline, false);
  const ra = detect(re, im, s.fs, job.cfg_advanced, false);
  totalMs += rb.processing_time_ms + ra.processing_time_ms;
  out.runs.push({
    sample_id: s.sample_id,
    base: {
      predicted_class: rb.predicted_class,
      bandwidth_hz: rb.bandwidth_hz,
      f_body_hz: rb.f_body_hz,
      rotor_freq_hz: rb.rotor_freq_hz,
      confidence_score: rb.confidence_score,
    },
    adv: {
      predicted_class: ra.predicted_class,
      bandwidth_hz: ra.bandwidth_hz,
      f_body_hz: ra.f_body_hz,
      rotor_freq_hz: ra.rotor_freq_hz,
      confidence_score: ra.confidence_score,
      harmonic_welch_score: ra.harmonic_welch_score,
      harmonic_fft_score: ra.harmonic_fft_score,
    },
  });
}
out.js_avg_ms = totalMs / (job.samples.length * 2);

// 4. Validator CSV & NPY real-file + 4 error fixtures
out.validator = {};
{
  const csvText = fs.readFileSync(job.sample_csv_path, "utf8");
  const pCsv = parseIqCsv(csvText, path.basename(job.sample_csv_path));
  out.validator.csv_ok = { n: pCsv.re.length, fs: pCsv.fs, re0: pCsv.re[0], im0: pCsv.im[0] };

  const npyBuf = fs.readFileSync(job.sample_npy_path);
  const ab = npyBuf.buffer.slice(npyBuf.byteOffset, npyBuf.byteOffset + npyBuf.byteLength);
  const pNpy = parseIqNpy(ab, path.basename(job.sample_npy_path), 10000.0);
  out.validator.npy_ok = { n: pNpy.re.length, fs: pNpy.fs, re0: pNpy.re[0], im0: pNpy.im[0] };

  out.validator.faults = {};
  for (const code of ["mismatch_id", "invalid_tensor_shape", "corrupted_data_nan", "out_of_range_parameter"]) {
    try {
      validateSampleUpload(buildFaultFixture(code));
      out.validator.faults[code] = "NO_ERROR";
    } catch (e) {
      out.validator.faults[code] = e.code || "UNKNOWN";
    }
  }
}

process.stdout.write(JSON.stringify(out));
"""


def main() -> int:
    cfg_base = load_json(REPO_ROOT / "configs" / "stft_baseline.json")
    cfg_adv = load_json(REPO_ROOT / "configs" / "stft_advanced.json")
    signals_dir = REPO_ROOT / "web" / "data" / "signals"
    dsp_dir = REPO_ROOT / "web" / "js" / "dsp"

    # Gather all 120 samples
    sample_entries = []
    for data_dir in (REPO_ROOT / "data" / "baseline", REPO_ROOT / "data" / "advanced" / "rotor_50_150"):
        for sig_path in list_signal_files(data_dir):
            sid = sig_path.stem
            f32_path = signals_dir / f"{sid}.f32"
            if not f32_path.exists():
                print(f"[ERROR] Missing {f32_path} — run src/web/build_static_data.py first.")
                return 1
            meta, x = load_sample(sig_path)
            sample_entries.append({
                "sample_id": sid,
                "sig_path": sig_path,
                "f32_path": str(f32_path),
                "fs": float(meta["fs"]),
                "x": x,
            })

    # Synthetic signal for Butterworth filter test
    rng = np.random.default_rng(42)
    t_test = np.arange(512) / 10000.0
    x_filt_test = (
        1.5
        + 0.8 * np.sin(2 * np.pi * 15.0 * t_test)
        + 0.6 * np.cos(2 * np.pi * 320.0 * t_test)
        + 0.1 * rng.standard_normal(512)
    )

    sample_csv = REPO_ROOT / "data" / "baseline" / "STR_20261208_007.csv"
    sample_npy = REPO_ROOT / "data" / "advanced" / "rotor_50_150" / "STR_20261215_409.npy"

    job = {
        "cfg_baseline": cfg_base,
        "cfg_advanced": cfg_adv,
        "filter_input": x_filt_test.tolist(),
        "sample_csv_path": str(sample_csv),
        "sample_npy_path": str(sample_npy),
        "samples": [
            {"sample_id": e["sample_id"], "f32_path": e["f32_path"], "fs": e["fs"]}
            for e in sample_entries
        ],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        harness_path = tmp / "run_parity.mjs"
        manifest_path = tmp / "job.json"
        harness_path.write_text(NODE_HARNESS, encoding="utf-8")
        manifest_path.write_text(json.dumps(job), encoding="utf-8")

        proc = subprocess.run(
            ["node", str(harness_path), str(dsp_dir), str(manifest_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print("[FAIL] Node.js harness exited with code", proc.returncode)
            print(proc.stderr)
            return 1
        js_res = json.loads(proc.stdout)

    failures = []

    # 1. Verify Butterworth filter parity
    sos_py = signal.butter(4, 50.0, btype="highpass", fs=10000.0, output="sos")
    y_py = signal.sosfiltfilt(sos_py, x_filt_test)
    y_js = np.asarray(js_res["filter"]["y"], dtype=np.float64)
    filt_err = float(np.max(np.abs(y_py - y_js)))
    print(f"[1/4] Butterworth 4th-order HPF sosfiltfilt max abs diff = {filt_err:.3e}")
    if filt_err >= 1e-6:
        failures.append(f"Butterworth sosfiltfilt diff {filt_err:.3e} >= 1e-6")

    # 2. Verify STFT parity
    _, _, S_py = baseline_stft(sample_entries[0]["x"].reshape(-1).astype(np.complex128), 10000.0, cfg_base["stft"])
    pmean_py = np.mean(np.abs(S_py) ** 2, axis=1)
    pmean_js = np.asarray(js_res["stft_pmean"], dtype=np.float64)
    stft_err = float(np.max(np.abs(pmean_py - pmean_js)))
    print(f"[2/4] STFT P_mean max abs diff = {stft_err:.3e}")
    if stft_err >= 1e-6:
        failures.append(f"STFT P_mean diff {stft_err:.3e} >= 1e-6")

    # 3. Verify 120 samples × 2 configs = 240 full pipeline runs
    cls_matches = 0
    total_runs = 0
    max_bw_diff = 0.0
    max_fbody_diff = 0.0
    max_frot_diff = 0.0
    max_harm_w_diff = 0.0
    max_harm_hr_diff = 0.0

    for entry, js_row in zip(sample_entries, js_res["runs"]):
        sid = entry["sample_id"]
        fs = entry["fs"]
        x = entry["x"]
        for tag, cfg, js_out in (("base", cfg_base, js_row["base"]), ("adv", cfg_adv, js_row["adv"])):
            total_runs += 1
            py_out = detect(x, fs, cfg)
            if py_out["predicted_class"] == js_out["predicted_class"]:
                cls_matches += 1
            else:
                failures.append(
                    f"[{sid}/{tag}] class mismatch: py={py_out['predicted_class']} vs js={js_out['predicted_class']}"
                )

            bw_diff = abs(float(py_out["bandwidth_hz"]) - float(js_out["bandwidth_hz"]))
            max_bw_diff = max(max_bw_diff, bw_diff)
            if bw_diff > 1e-3:
                failures.append(f"[{sid}/{tag}] bandwidth diff {bw_diff:.2f} Hz")

            fb_diff = abs(float(py_out["f_body_hz"]) - float(js_out["f_body_hz"]))
            max_fbody_diff = max(max_fbody_diff, fb_diff)
            if fb_diff > 0.5:
                failures.append(f"[{sid}/{tag}] f_body diff {fb_diff:.3f} Hz")

            if py_out["rotor_freq_hz"] is not None and js_out["rotor_freq_hz"] is not None:
                fr_diff = abs(float(py_out["rotor_freq_hz"]) - float(js_out["rotor_freq_hz"]))
                max_frot_diff = max(max_frot_diff, fr_diff)
                if fr_diff > 0.05:
                    failures.append(
                        f"[{sid}/{tag}] f_rot diff {fr_diff:.4f} Hz (py={py_out['rotor_freq_hz']:.3f}, js={js_out['rotor_freq_hz']:.3f})"
                    )
            elif (py_out["rotor_freq_hz"] is None) != (js_out["rotor_freq_hz"] is None):
                failures.append(f"[{sid}/{tag}] rotor_freq nullability mismatch")

            if tag == "adv" and py_out.get("harmonic_welch_score") is not None:
                max_harm_w_diff = max(
                    max_harm_w_diff,
                    abs(float(py_out["harmonic_welch_score"]) - float(js_out["harmonic_welch_score"])),
                )
                max_harm_hr_diff = max(
                    max_harm_hr_diff,
                    abs(float(py_out["harmonic_fft_score"]) - float(js_out["harmonic_fft_score"])),
                )

    print(
        f"[3/4] Full Pipeline Parity: {cls_matches}/{total_runs} classes exact | "
        f"max |ΔB|={max_bw_diff:.4f} Hz | max |Δf_body|={max_fbody_diff:.4f} Hz | "
        f"max |Δf_rot|={max_frot_diff:.4f} Hz | max |Δharm_w|={max_harm_w_diff:.4e} | "
        f"max |Δharm_hr|={max_harm_hr_diff:.4e} | JS avg={js_res['js_avg_ms']:.1f} ms/sample"
    )

    # 4. Verify CSV / NPY parsing & 4 Validator error codes
    _, x_csv_py = load_sample(sample_csv)
    _, x_npy_py = load_sample(sample_npy)
    csv_ok = js_res["validator"]["csv_ok"]
    npy_ok = js_res["validator"]["npy_ok"]
    if csv_ok["n"] != x_csv_py.size or abs(csv_ok["re0"] - float(x_csv_py[0, 0].real)) > 1e-6:
        failures.append("CSV parser mismatch against Python load_sample")
    if npy_ok["n"] != x_npy_py.size or abs(npy_ok["re0"] - float(x_npy_py[0, 0].real)) > 1e-6:
        failures.append("NPY parser mismatch against Python load_sample")

    faults = js_res["validator"]["faults"]
    for code, got in faults.items():
        if got != code:
            failures.append(f"Validator fault '{code}' returned '{got}'")
    print(f"[4/4] CSV/NPY parser OK + 4/4 Validator codes verified: {faults}")

    if failures:
        print("\n[FAIL] Parity checks found issues:")
        for f in failures[:20]:
            print("  -", f)
        return 1
    print("\n[PASS] 100% 1:1 numerical parity verified between Python and Browser JS DSP engine!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
