"""
generate_advanced.py — Sinh dữ liệu I/Q radar CW mức Advanced của Nhóm 3C:
  • Trục mở rộng duy nhất: Tốc độ quay cánh quạt UAV f_rot ∈ [50, 150] Hz (3,000–9,000 RPM),
    mở rộng gấp đôi dải Baseline [80, 130] Hz và bám sát trần Nyquist (152.07 Hz ở fs = 10 kHz).
  • Không sinh clutter (clutter = 0); chuẩn giao diện Challenge 3 nhóm (100 mẫu .npy + manifest.json):
      data/advanced/rotor_50_150/<sample_id>.npy        (complex64, shape [1, 10000], fs = 10 kHz)
      data/advanced/rotor_50_150/manifest.json          (thông số fs/fc/dtype/shape + danh sách sample_id, KHÔNG nhãn)
      data/tests/advanced/rotor_50_150/<sample_id>_gt.json  (nhãn thật + thông số kịch bản)
      data/advanced/rotor_50_150/danh_sach_mau_rotor_50_150.csv

Ví dụ chạy (từ gốc repo):
  python src/data_generator/advanced/generate_advanced.py --split eval
  python src/data_generator/advanced/generate_advanced.py --split train
  python src/data_generator/advanced/generate_advanced.py --split eval --export-challenge artifacts/challenge_Team-3C
  python src/data_generator/advanced/generate_advanced.py --split eval --format csv   # nếu cần xuất CSV
"""
from __future__ import annotations

import argparse
import copy
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cuas_common import (BASELINE_STFT, C0, REPO_ROOT, SCHEMA_VERSION,  # noqa: E402
                                load_json, save_json, save_tensor_csv, save_tensor_npy)
from data_generator.baseline.generate_baseline import (add_awgn, draw_geometry,  # noqa: E402
                                                     simulate_bird, simulate_uav)


def _clear_old_samples(data_dir: Path, gt_dir: Path) -> None:
    for pat in ("STR_*.npy", "STR_*.csv", "STR_*.json"):
        for p in data_dir.glob(pat):
            p.unlink(missing_ok=True)
    for p in gt_dir.glob("STR_*_gt.json"):
        p.unlink(missing_ok=True)


def _write_summary_csv(manifest: list[dict], out_path: Path) -> None:
    if not manifest:
        return
    cols = list(manifest[0].keys())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in manifest:
            f.write(",".join(
                "" if row[c] is None else str(round(row[c], 3) if isinstance(row[c], float) else row[c])
                for c in cols
            ) + "\n")


def _build_public_manifest(
    dataset_name: str,
    split: str,
    fmt: str,
    n_time: int,
    fs: float,
    fc: float,
    duration_s: float,
    sample_ids: list[str],
) -> dict:
    """File manifest.json công khai (không chứa nhãn), đồng bộ schema với nhóm 3B."""
    return {
        "dataset": dataset_name,
        "team": "3C",
        "split": split,
        "format": fmt,
        "dtype": "complex64",
        "shape": [1, n_time],
        "fs_hz": fs,
        "fc_hz": fc,
        "duration_s": duration_s,
        "n_samples": len(sample_ids),
        "sample_ids": sample_ids,
        "signal": "I + jQ, biên độ tuyến tính (chuẩn hóa), radar CW",
        "how_to_read": (
            "x = numpy.load('<sample_id>.npy')  # complex64, shape [1, N]"
            if fmt == "npy"
            else "CSV 3 cột t_s, I, Q → complex64 [1, N] = I + jQ"
        ),
        "labels": "không có trong thư mục này",
    }


def generate_rotor_dataset(
    adv_cfg: dict,
    base_cfg: dict,
    split: str,
    out_root: Path,
    fmt: str | None = None,
    rotor_range: tuple[float, float] | None = None,
    n_per_class: int | None = None,
    seed: int | None = None,
    write_json: bool = False,
) -> tuple[list[dict], Path, Path, str]:
    """Sinh tập dữ liệu mở rộng vận tốc cánh quạt (không clutter), hỗ trợ .npy (mặc định) và .csv."""
    base = base_cfg["from_baseline"]
    supp = copy.deepcopy(base_cfg["agreed_supplement"])

    fr_lo, fr_hi = rotor_range if rotor_range is not None else tuple(adv_cfg["rotor_freq_hz"])
    supp["drone"]["rotor_freq_hz"] = [float(fr_lo), float(fr_hi)]

    snr_range = adv_cfg.get("snr_db_range", base["snr_db_range"])
    sp_cfg = adv_cfg["splits"][split]
    n_per = int(n_per_class) if n_per_class is not None else int(sp_cfg["n_samples_per_class"])
    rng_seed = int(seed) if seed is not None else int(sp_cfg["seed"])
    start_index = int(sp_cfg["start_index"])
    id_date = str(adv_cfg.get("id_date", "20261215"))
    ts0 = float(adv_cfg.get("timestamp0", 1765756800.0))
    dataset_name = str(adv_cfg.get("dataset_name", "rotor_50_150"))
    out_fmt = (fmt or adv_cfg.get("format", "npy")).lower()
    if out_fmt not in ("npy", "csv"):
        raise ValueError(f"Định dạng không hỗ trợ: {out_fmt} (chỉ hỗ trợ npy hoặc csv)")

    fs, fc = float(base["fs_hz"]), float(base["fc_hz"])
    lam = C0 / fc
    N = int(round(supp["duration_s"] * fs))
    t = np.arange(N) / fs

    if split == "eval":
        data_dir = out_root / "data" / "advanced" / dataset_name
        gt_dir = out_root / "data" / "tests" / "advanced" / dataset_name
        summary_name = f"danh_sach_mau_{dataset_name}.csv"
    else:
        data_dir = out_root / "data" / "train_advanced" / dataset_name
        gt_dir = data_dir
        summary_name = f"danh_sach_mau_{dataset_name}_train.csv"

    data_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    _clear_old_samples(data_dir, gt_dir)

    rng = np.random.default_rng(rng_seed)
    labels = ["uav"] * n_per + ["bird"] * n_per
    rng.shuffle(labels)

    manifest = []
    sample_ids = []
    for i, cls in enumerate(labels):
        idx = start_index + i
        sid = f"STR_{id_date}_{idx:03d}"
        sample_ids.append(sid)
        geo = draw_geometry(rng, supp)
        if cls == "uav":
            s, tr = simulate_uav(t, geo, supp["drone"], rng, lam)
            motion = base["drone"]["motion_state"]
        else:
            s, tr = simulate_bird(t, geo, base["bird"], supp["bird"], rng, lam)
            motion = base["bird"]["motion_state"]

        snr_db = float(rng.uniform(*snr_range))
        x = add_awgn(s, snr_db, rng).astype(np.complex64)[None, :]

        sig_name = f"{sid}.{out_fmt}"
        sig_path = data_dir / sig_name
        rel = sig_path.relative_to(out_root).as_posix()
        if out_fmt == "npy":
            save_tensor_npy(sig_path, x)
            fmt_desc = "npy: complex64 [1, N] = I + jQ"
        else:
            save_tensor_csv(sig_path, x, fs)
            fmt_desc = "csv: 3 cột t_s, I, Q → đọc thành complex64 [1, N] = I + jQ"

        meta = {
            "sample_id": sid,
            "version": SCHEMA_VERSION,
            "timestamp": ts0 + idx,
            "fs": fs,
            "stft_params": dict(BASELINE_STFT),
            "tensor_file": rel,
            "tensor_shape": list(x.shape),
            "dtype": str(x.dtype),
            "tensor_format": fmt_desc,
            "scale": "linear",
            "radar_type": base["radar_type"],
            "range": round(geo["R0"], 2),
            "azimuth": round(float(np.rad2deg(geo["az"])), 2),
            "elevation": round(float(np.rad2deg(geo["el"])), 2),
            "radial_velocity": round(geo["v_rad"], 3),
            "snr_db": round(snr_db, 2),
            "clutter_level": "none",
            "fc": fc / 1e9,
        }
        gt = {
            "sample_id": sid,
            "class": cls,
            "num_rotors": tr["num_rotors"],
            "rotor_freq": tr["rotor_freq"],
            "flapping_freq": tr["flapping_freq"],
            "motion_state": motion,
            "radial_velocity": round(geo["v_rad"], 3),
            "true_body_doppler_hz": round(2.0 * geo["v_rad"] / lam, 2),
            "n_scatter_points": tr["n_scatter_points"],
            "snr_db": meta["snr_db"],
            "clutter_level": "none",
            "range": meta["range"],
            "azimuth": meta["azimuth"],
            "elevation": meta["elevation"],
        }
        for k in ("flap_amplitude_deg", "wing_length_m"):
            if k in tr:
                gt[k] = round(tr[k], 3)

        if write_json:
            save_json(meta, data_dir / f"{sid}.json")
        save_json(gt, gt_dir / f"{sid}_gt.json")

        manifest.append({
            "sample_id": sid,
            "file": sig_name,
            "class": cls,
            "snr_db": meta["snr_db"],
            "radial_velocity": gt["radial_velocity"],
            "body_doppler_hz": gt["true_body_doppler_hz"],
            "rotor_freq": gt["rotor_freq"],
            "flap_amplitude_deg": gt.get("flap_amplitude_deg"),
            "n_scatter_points": gt["n_scatter_points"],
            "range_m": meta["range"],
            "elevation_deg": meta["elevation"],
        })
        if len(labels) <= 30 or i < 5 or i >= len(labels) - 5:
            fr_txt = f"f_rot={tr['rotor_freq']:6.2f} Hz" if tr["rotor_freq"] is not None else "f_rot=     —   "
            print(f"[{dataset_name}] {sid}.{out_fmt}  {cls:4s}  SNR={snr_db:6.2f} dB  "
                  f"f_D={gt['true_body_doppler_hz']:7.1f} Hz  {fr_txt}")
        elif i == 5:
            print(f"  ... (ẩn {len(labels) - 10} mẫu ở giữa, xem đầy đủ tại {summary_name}) ...")

    pub_manifest = _build_public_manifest(
        dataset_name, split, out_fmt, N, fs, fc, float(supp["duration_s"]), sample_ids
    )
    save_json(pub_manifest, data_dir / "manifest.json")
    _write_summary_csv(manifest, data_dir / summary_name)
    return manifest, data_dir, gt_dir, out_fmt


def export_challenge_package(
    data_dir: Path, gt_dir: Path, export_dir: Path, adv_cfg: dict, base_cfg: dict, fmt: str
) -> None:
    """Xuất gói Challenge Data đầy đủ của Nhóm 3C theo cấu trúc 2 thư mục đồng bộ nhóm 3B:
      • <export_dir>/eval/    : 100 file tín hiệu (.npy) + manifest.json + README.md (KHÔNG đáp án)
      • <export_dir>/dap_an/  : dap_an.csv (2 cột) + thong_so_that.csv (11 cột) + gt/*.json + README.md
    """
    export_dir = Path(export_dir)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    eval_dir = export_dir / "eval"
    ans_dir = export_dir / "dap_an"
    ans_gt_dir = ans_dir / "gt"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ans_gt_dir.mkdir(parents=True, exist_ok=True)

    sig_files = sorted(data_dir.glob(f"STR_*.{fmt}"))
    for p in sig_files:
        shutil.copy2(p, eval_dir / p.name)
    mf_path = data_dir / "manifest.json"
    if mf_path.exists():
        shutil.copy2(mf_path, eval_dir / "manifest.json")

    dataset_name = str(adv_cfg.get("dataset_name", "rotor_50_150"))
    summary_src = data_dir / f"danh_sach_mau_{dataset_name}.csv"
    if summary_src.exists():
        shutil.copy2(summary_src, ans_dir / "thong_so_that.csv")

    gt_files = sorted(gt_dir.glob("STR_*_gt.json"))
    n_uav = 0
    n_bird = 0
    dap_an_lines = ["filename,label_goc"]
    for g in gt_files:
        shutil.copy2(g, ans_gt_dir / g.name)
        gt_obj = load_json(g)
        cls = gt_obj["class"]
        if cls == "uav":
            n_uav += 1
        elif cls == "bird":
            n_bird += 1
        dap_an_lines.append(f"{gt_obj['sample_id']}.{fmt},{cls}")
    (ans_dir / "dap_an.csv").write_text("\n".join(dap_an_lines) + "\n", encoding="utf-8")

    base = base_cfg["from_baseline"]
    fr_lo, fr_hi = adv_cfg["rotor_freq_hz"]
    snr_lo, snr_hi = adv_cfg.get("snr_db_range", base["snr_db_range"])
    first_name = sig_files[0].name if sig_files else f"STR_*.{fmt}"
    last_name = sig_files[-1].name if sig_files else f"STR_*.{fmt}"
    read_snippet = (
        """```python
import json
from pathlib import Path
import numpy as np

d = Path("eval")                                                            # thư mục đề
fs = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["fs_hz"]  # 10000.0
for f in sorted(d.glob("STR_*.npy")):
    x = np.load(f)                  # complex64, shape (1, 10000)
    sample_id = f.stem
```"""
        if fmt == "npy"
        else "Mỗi file `.csv` gồm 3 cột `t_s,I,Q` (`fs = 10 kHz`)."
    )
    eval_readme = f"""# Bộ dữ liệu thách đấu `{dataset_name}` — Nhóm 3C (đề tài C-UAS)

**Việc cần làm:** với mỗi mẫu, phân loại mục tiêu là **drone 4 cánh (`uav`)** hay **chim (`bird`)**, xuất ra
`predicted_class` theo `sample_id` chuẩn Baseline v1.0. Thư mục `eval/` này **không chứa nhãn**; vui lòng giữ nguyên
tên file (`sample_id` = tên file).

## Định dạng

| | |
|---|---|
| Số mẫu | **{len(sig_files)}** file `{first_name}` … `{last_name}`, mỗi file là 1 mẫu |
| Kiểu, shape | `complex64`, `[1, 10000]` = I + jQ (biên độ tuyến tính, đã chuẩn hóa) |
| Tần số lấy mẫu | **fs = {base['fs_hz']/1e3:.0f} kHz** (I/Q phức nên dải Doppler là ±{base['fs_hz']/2e3:.0f} kHz); cũng ghi trong `manifest.json` |
| Thời lượng | 1 s / mẫu |
| Radar | CW, fc = {base['fc_hz']/1e9:.1f} GHz (λ = 5.17 cm) |
| Nhiễu | Gauss phức, SNR ngẫu nhiên trong [{snr_lo:.0f}, {snr_hi:.0f}] dB; không có clutter |

`manifest.json` ghi `fs_hz`, `fc_hz`, `dtype`, `shape` và danh sách {len(sig_files)} `sample_id` (không có nhãn).

Đọc dữ liệu:

{read_snippet}

## Trục mở rộng vật lý của Nhóm 3C (`f_rot ∈ [{fr_lo:.0f}, {fr_hi:.0f}] Hz`)

So với Baseline v1.0 (`f_rot ∈ [80, 130] Hz`), Nhóm 3C mở rộng gấp đôi dải tốc độ quay cánh quạt của UAV sang **`f_rot ∈ [{fr_lo:.0f}, {fr_hi:.0f}] Hz`** (`{fr_lo*60:.0f} – {fr_hi*60:.0f} RPM`):
- **Cận dưới `{fr_lo:.0f} Hz`** (micro-UAV / bay lơ lửng tốc độ thấp): thu hẹp băng thông micro-Doppler tiến gần ngưỡng phân loại Baseline (`T0 = 2,246.1 Hz`) và kéo vạch hài bậc nhất (`2·f_rot = 100 Hz`) sát bộ lọc thông cao khử thân `50 Hz`.
- **Cận trên `{fr_hi:.0f} Hz`** (racing / high-speed UAV): bám sát giới hạn chống chồng phổ Nyquist (`~152.1 Hz` ở `fs = 10 kHz`, `L = 0.12 m`, `v_max = 15 m/s`), đồng thời mở rộng tỷ số biên hài lên `3×` dễ gây khóa nhầm bội/ước hài khi ước lượng `f_rot`.
"""
    (eval_dir / "README.md").write_text(eval_readme, encoding="utf-8")

    ans_readme = f"""# Đáp án bộ thách đấu `{dataset_name}` (nhóm 3C)

Đáp án cho {len(gt_files)} file trong thư mục `eval/` (`{first_name}` … `{last_name}`): {n_uav} `uav`, {n_bird} `bird`.

- `dap_an.csv`: 2 cột `filename,label_goc`. Thêm cột `label_du_doan` (dự đoán của nhóm bạn, `uav` hoặc `bird`)
  là ra file kết quả 3 cột theo chuẩn Baseline. Độ chính xác = số dòng có `label_goc` = `label_du_doan`, chia {len(gt_files)}.
- `thong_so_that.csv`: thông số thật của từng mẫu, để so độ chính xác theo SNR hoặc sai số ước lượng tần số quay:
  `snr_db` [dB], `radial_velocity` [m/s], `body_doppler_hz` [Hz], `rotor_freq` [Hz, chỉ drone],
  `flap_amplitude_deg` [độ, chỉ chim], `n_scatter_points`, `range_m` [m], `elevation_deg` [độ].
- `gt/`: {len(gt_files)} file `<sample_id>_gt.json`, cùng nội dung ở dạng JSON từng mẫu (tương thích trực tiếp với `evaluate.py`).
"""
    (ans_dir / "README.md").write_text(ans_readme, encoding="utf-8")

    root_readme = f"""# Challenge Package — Team 3C (`{dataset_name}`, {len(sig_files)} mẫu `.{fmt}`)

```text
challenge_Team-3C/
├── eval/      # Đề thách đấu: {len(sig_files)} file .{fmt} + manifest.json + README.md (KHÔNG nhãn)
└── dap_an/    # Đáp án chấm chéo: dap_an.csv + thong_so_that.csv + gt/ ({len(gt_files)} file *_gt.json) + README.md
```
"""
    (export_dir / "README.md").write_text(root_readme, encoding="utf-8")
    print(f"\n[Challenge Export] Đã xuất đủ 2 thư mục (eval/: {len(sig_files)} .{fmt} + manifest.json | "
          f"dap_an/: dap_an.csv, thong_so_that.csv, gt/ {len(gt_files)} JSON) → {export_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "advanced_generator.json"))
    ap.add_argument("--split", choices=["eval", "train"], default="eval",
                    help="eval → data/advanced/rotor_50_150 (100 mẫu); train → data/train_advanced/rotor_50_150 (100 mẫu)")
    ap.add_argument("--format", choices=["npy", "csv"], default=None,
                    help="định dạng file tín hiệu đầu ra (mặc định đọc từ config: npy)")
    ap.add_argument("--out-root", default=str(REPO_ROOT))
    ap.add_argument("--rotor-freq-min", type=float, default=None,
                    help="ghi đè cận dưới f_rot [Hz] (mặc định đọc từ config: 50.0)")
    ap.add_argument("--rotor-freq-max", type=float, default=None,
                    help="ghi đè cận trên f_rot [Hz] (mặc định đọc từ config: 150.0)")
    ap.add_argument("--n-per-class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--json", action="store_true",
                    help="ghi thêm <sample_id>.json metadata riêng cho từng mẫu")
    ap.add_argument("--export-challenge", default=None,
                    help="xuất gói Challenge Data sạch (file tín hiệu + manifest.json + README.md, không đáp án)")
    a = ap.parse_args(argv)

    adv_cfg = load_json(a.config)
    base_cfg_path = Path(adv_cfg["baseline_config"])
    if not base_cfg_path.is_absolute():
        base_cfg_path = REPO_ROOT / base_cfg_path
    base_cfg = load_json(base_cfg_path)
    out_root = Path(a.out_root)

    rotor_range = None
    if a.rotor_freq_min is not None or a.rotor_freq_max is not None:
        lo_def, hi_def = adv_cfg["rotor_freq_hz"]
        rotor_range = (
            float(lo_def) if a.rotor_freq_min is None else float(a.rotor_freq_min),
            float(hi_def) if a.rotor_freq_max is None else float(a.rotor_freq_max),
        )

    rows, data_dir, gt_dir, out_fmt = generate_rotor_dataset(
        adv_cfg, base_cfg, a.split, out_root, fmt=a.format,
        rotor_range=rotor_range, n_per_class=a.n_per_class, seed=a.seed, write_json=a.json,
    )
    print(f"Done: {len(rows)} mẫu (.{out_fmt}) → {data_dir.relative_to(out_root)}")

    if a.export_challenge:
        if a.split != "eval":
            print("[cảnh báo] --export-challenge nên dùng cùng --split eval", file=sys.stderr)
        export_challenge_package(data_dir, gt_dir, Path(a.export_challenge), adv_cfg, base_cfg, out_fmt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
