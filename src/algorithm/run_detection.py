"""
run_detection.py
================
Standard CLI entry point strictly following Agreement.xlsx:

  python src/algorithm/run_detection.py \
      --input <input_json> \
      --config <config_json> \
      --output <output_json>

Exit codes:
  0 : Success
  1 : Missing file, invalid JSON, or invalid tensor
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.algorithm.micro_doppler_bw import detect_uav_or_bird


def resolve_tensor_path(tensor_file: str, input_json_path: str) -> str:
    if os.path.isabs(tensor_file) and os.path.exists(tensor_file):
        return tensor_file
    candidates = [
        os.path.join(REPO_ROOT, tensor_file),
        os.path.abspath(tensor_file),
        os.path.join(os.path.dirname(os.path.abspath(input_json_path)), os.path.basename(tensor_file)),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Tensor file not found: {tensor_file}")


def run_single(input_json: str, config_json: str, output_json: str, verbose: bool = False) -> dict:
    if not os.path.exists(input_json):
        raise FileNotFoundError(f"Input metadata JSON not found: {input_json}")
    if not os.path.exists(config_json):
        raise FileNotFoundError(f"Config JSON not found: {config_json}")

    with open(input_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(config_json, "r", encoding="utf-8") as f:
        config = json.load(f)

    sample_id = str(meta["sample_id"])
    fs = float(meta["fs"])
    tensor_path = resolve_tensor_path(str(meta["tensor_file"]), input_json)

    iq_tensor = np.load(tensor_path)
    if np.isnan(iq_tensor).any() or np.isinf(iq_tensor).any():
        raise ValueError(f"corrupted_data_nan: Tensor contains NaN/Inf ({tensor_path})")

    result, diag = detect_uav_or_bird(iq_tensor=iq_tensor, fs=fs, config=config, sample_id=sample_id)

    out_dir = os.path.dirname(os.path.abspath(output_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if verbose:
        print(
            f"[{sample_id}] pred={result['predicted_class']:4s} | "
            f"BW={diag['bandwidth_hz']:6.1f} Hz (T0={diag['threshold_T0_hz']:.1f} Hz) | "
            f"f_body={result['estimated_doppler_shift_hz']:6.1f} Hz | "
            f"f_rot={result['estimated_rotor_freq_hz']:5.1f} Hz | "
            f"conf={result['confidence_score']:.3f} ({result['processing_time_ms']:.1f} ms)"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="C-UAS CW Doppler Bandwidth CLI (Agreement.xlsx)")
    parser.add_argument("--input", required=True, help="Path to sample metadata JSON")
    parser.add_argument("--config", required=True, help="Path to algorithm config JSON")
    parser.add_argument("--output", required=True, help="Path to output prediction JSON")
    parser.add_argument("--verbose", action="store_true", help="Print diagnostic line")
    args = parser.parse_args()

    try:
        run_single(args.input, args.config, args.output, verbose=args.verbose)
        return 0
    except Exception as exc:
        print(f"[ERROR] run_detection failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
