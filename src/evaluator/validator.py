"""
validator.py
============
Implements the 4 Data Validity Conditions from Agreement.xlsx v1.0:
  1. mismatch_id            : sample_id matches .npy filename & _gt.json
  2. invalid_tensor_shape   : actual .npy shape & dtype match metadata JSON
  3. corrupted_data_nan     : no NaN / Inf in tensor
  4. out_of_range_parameter : fs > 0, snr_db in [-10, 30] dB, STFT params match config
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np


def validate_sample(
    meta_json_path: str,
    gt_json_path: str,
    config: Dict[str, Any],
    repo_root: str,
) -> Tuple[bool, List[str], Dict[str, Any] | None, Dict[str, Any] | None, np.ndarray | None]:
    errors: List[str] = []

    if not os.path.exists(meta_json_path):
        return False, ["missing_meta_json"], None, None, None
    if not os.path.exists(gt_json_path):
        return False, ["mismatch_id: missing_gt_json"], None, None, None

    with open(meta_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    # 1. mismatch_id
    sample_id = str(meta.get("sample_id", ""))
    gt_id = str(gt.get("sample_id", ""))
    tensor_file = str(meta.get("tensor_file", ""))
    tensor_stem = os.path.splitext(os.path.basename(tensor_file))[0]
    if not sample_id or sample_id != gt_id or sample_id != tensor_stem:
        errors.append(f"mismatch_id (meta={sample_id}, gt={gt_id}, tensor={tensor_stem})")

    tensor_path = tensor_file if os.path.isabs(tensor_file) else os.path.join(repo_root, tensor_file)
    if not os.path.exists(tensor_path):
        errors.append(f"mismatch_id: tensor_not_found ({tensor_file})")
        return False, errors, meta, gt, None

    iq_tensor = np.load(tensor_path)

    # 2. invalid_tensor_shape & dtype
    expected_shape = meta.get("tensor_shape")
    expected_dtype = str(meta.get("dtype", ""))
    if list(iq_tensor.shape) != list(expected_shape) or str(iq_tensor.dtype) != expected_dtype:
        errors.append(
            f"invalid_tensor_shape (actual={list(iq_tensor.shape)}/{iq_tensor.dtype}, "
            f"meta={expected_shape}/{expected_dtype})"
        )

    # 3. corrupted_data_nan
    if iq_tensor.size == 0 or np.isnan(iq_tensor).any() or np.isinf(iq_tensor).any():
        errors.append("corrupted_data_nan")

    # 4. out_of_range_parameter
    fs = float(meta.get("fs", -1.0))
    snr_db = float(meta.get("snr_db", -999.0))
    snr_min = float(config.get("valid_ranges", {}).get("snr_db_min", -10.0))
    snr_max = float(config.get("valid_ranges", {}).get("snr_db_max", 30.0))
    if fs <= 0.0:
        errors.append(f"out_of_range_parameter: fs={fs} <= 0")
    if not (snr_min <= snr_db <= snr_max):
        errors.append(f"out_of_range_parameter: snr_db={snr_db} outside [{snr_min}, {snr_max}]")

    ref_stft = config["stft_params"]
    meta_stft = meta.get("stft_params", {})
    for key in ("window", "nperseg", "noverlap", "nfft", "hop_size"):
        if meta_stft.get(key) != ref_stft.get(key):
            errors.append(f"out_of_range_parameter: stft.{key}={meta_stft.get(key)} != {ref_stft.get(key)}")

    return len(errors) == 0, errors, meta, gt, iq_tensor
