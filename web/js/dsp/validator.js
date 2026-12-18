/**
 * validator.js — Baseline v1.0 CSV, NPY & JSON metadata parser and validator.
 * Enforces the 4 standard Baseline error codes from src/common/cuas_common.py:
 *   - mismatch_id
 *   - invalid_tensor_shape
 *   - corrupted_data_nan
 *   - out_of_range_parameter
 */

import { BASELINE_STFT } from "./stft.js";

const SAMPLE_ID_RE = /^STR_\d{8}_\d{3}$/;
const SNR_VALID_RANGE = [-10.0, 30.0];
const DATA_FS_HZ = 10_000.0;

export class BaselineError extends Error {
  constructor(code, message, detail = null) {
    super(`[${code}] ${message}`);
    this.code = code;
    this.detail = detail;
  }
}

export function checkStftParams(stftCfg) {
  if (!stftCfg || typeof stftCfg !== "object") {
    throw new BaselineError("out_of_range_parameter", "Missing stft_params object");
  }
  const win = String(stftCfg.window || "").toLowerCase();
  if (win !== "hanning" && win !== "hann") {
    throw new BaselineError("out_of_range_parameter", `window=${stftCfg.window} != Hanning`);
  }
  for (const k of ["nperseg", "noverlap", "nfft", "hop_size"]) {
    if (Number(stftCfg[k]) !== BASELINE_STFT[k]) {
      throw new BaselineError("out_of_range_parameter", `${k}=${stftCfg[k]} != ${BASELINE_STFT[k]}`);
    }
  }
}

/**
 * Parse and validate CSV text (3 columns: t_s, I, Q).
 */
export function parseIqCsv(text, filename = "upload.csv") {
  if (!filename.toLowerCase().endsWith(".csv")) {
    throw new BaselineError(
      "invalid_tensor_shape",
      `Only .csv (t_s, I, Q) or .npy supported, received '${filename}'`
    );
  }
  // Strip UTF-8 BOM if present
  const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const rawLines = clean.split(/\r?\n/);
  const lines = [];
  for (let i = 0; i < rawLines.length; i++) {
    const s = rawLines[i].trim();
    if (s.length > 0) lines.push({ lineNo: i + 1, text: s });
  }
  if (lines.length === 0) {
    throw new BaselineError("invalid_tensor_shape", "Empty CSV file");
  }

  const header = lines[0].text.split(",").map((h) => h.trim().toLowerCase());
  if (header.length !== 3 || header[0] !== "t_s" || header[1] !== "i" || header[2] !== "q") {
    throw new BaselineError(
      "invalid_tensor_shape",
      `CSV header must be t_s,I,Q — received [${header.join(", ")}]`,
      { line: lines[0].lineNo }
    );
  }

  const nRows = lines.length - 1;
  const nMin = BASELINE_STFT.nperseg;
  const tArr = new Float64Array(nRows);
  const re = new Float64Array(nRows);
  const im = new Float64Array(nRows);

  for (let r = 0; r < nRows; r++) {
    const { lineNo, text: rowText } = lines[r + 1];
    const parts = rowText.split(",");
    if (parts.length !== 3) {
      // If every single row has wrong col count (checked on first row), report invalid_tensor_shape
      if (r === 0 && nRows > 0) {
        const allSame = lines.slice(1).every((ln) => ln.text.split(",").length === parts.length);
        if (allSame) {
          throw new BaselineError(
            "invalid_tensor_shape",
            `CSV must have 3 columns and >= ${nMin} rows, received (${nRows}, ${parts.length})`,
            { line: lineNo }
          );
        }
      }
      throw new BaselineError(
        "corrupted_data_nan",
        `Row ${lineNo} has ${parts.length} columns (expected 3)`,
        { line: lineNo }
      );
    }
    const tv = parts[0].trim() === "" ? NaN : Number(parts[0]);
    const iv = parts[1].trim() === "" ? NaN : Number(parts[1]);
    const qv = parts[2].trim() === "" ? NaN : Number(parts[2]);
    if (!Number.isFinite(tv) || !Number.isFinite(iv) || !Number.isFinite(qv)) {
      throw new BaselineError(
        "corrupted_data_nan",
        `Row ${lineNo} contains NaN, Inf, empty or non-numeric value`,
        { line: lineNo }
      );
    }
    tArr[r] = tv;
    re[r] = Math.fround(iv);
    im[r] = Math.fround(qv);
  }

  if (nRows < nMin) {
    throw new BaselineError(
      "invalid_tensor_shape",
      `CSV must have >= ${nMin} rows (1 STFT window), received ${nRows}`
    );
  }

  const span = tArr[nRows - 1] - tArr[0];
  if (!(span > 0)) {
    throw new BaselineError("out_of_range_parameter", "Column t_s is not strictly increasing");
  }
  const fsCsv = (nRows - 1) / span;
  return {
    re,
    im,
    fs: fsCsv,
    shape: [1, nRows],
    dtype: "complex64",
    format: "csv",
  };
}

/**
 * Parse NumPy .npy binary buffer (v1.0 / v2.0 / v3.0) matching cuas_common.read_iq_npy().
 * Supports complex64/complex128 (1,N)/(N,)/(N,1) and float32/float64 (2,N)/(N,2)/(N,3).
 */
export function parseIqNpy(arrayBuffer, filename = "upload.npy", fsOverride = null) {
  if (!filename.toLowerCase().endsWith(".npy")) {
    throw new BaselineError("invalid_tensor_shape", `Expected .npy file, received '${filename}'`);
  }
  const bytes = new Uint8Array(arrayBuffer);
  if (
    bytes.length < 10 ||
    bytes[0] !== 0x93 ||
    bytes[1] !== 0x4e || // N
    bytes[2] !== 0x55 || // U
    bytes[3] !== 0x4d || // M
    bytes[4] !== 0x50 || // P
    bytes[5] !== 0x59    // Y
  ) {
    throw new BaselineError("corrupted_data_nan", "Invalid NumPy .npy magic header");
  }

  const major = bytes[6];
  const dv = new DataView(arrayBuffer);
  let headerLen;
  let offset;
  if (major === 1) {
    headerLen = dv.getUint16(8, true);
    offset = 10;
  } else if (major === 2 || major === 3) {
    headerLen = dv.getUint32(8, true);
    offset = 12;
  } else {
    throw new BaselineError("corrupted_data_nan", `Unsupported .npy version ${major}`);
  }

  const headerStr = new TextDecoder("latin1").decode(bytes.subarray(offset, offset + headerLen));
  const dataOffset = offset + headerLen;

  const descrMatch = headerStr.match(/'descr'\s*:\s*'([^']+)'/);
  const fortranMatch = headerStr.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerStr.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) {
    throw new BaselineError("corrupted_data_nan", "Malformed .npy header dictionary");
  }

  const descr = descrMatch[1];
  const fortranOrder = fortranMatch ? fortranMatch[1] === "True" : false;
  const shape = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => parseInt(s, 10));

  const littleEndian = descr[0] !== ">";
  const typeCode = descr.slice(1); // c8, c16, f4, f8
  const nElems = shape.reduce((a, b) => a * b, 1);

  const bytesPerElem = { c8: 8, c16: 16, f4: 4, f8: 8 }[typeCode];
  if (!bytesPerElem) {
    throw new BaselineError("invalid_tensor_shape", `Unsupported .npy dtype '${descr}'`);
  }
  if (dataOffset + nElems * bytesPerElem > arrayBuffer.byteLength) {
    throw new BaselineError("corrupted_data_nan", "Truncated .npy data payload");
  }

  const readFloat = (bytePos, is64) =>
    is64 ? dv.getFloat64(bytePos, littleEndian) : dv.getFloat32(bytePos, littleEndian);

  let re, im;
  let fsInferred = null;

  if (typeCode === "c8" || typeCode === "c16") {
    const is64 = typeCode === "c16";
    const step = is64 ? 16 : 8;
    const half = is64 ? 8 : 4;
    let N;
    if (shape.length === 1) N = shape[0];
    else if (shape.length === 2 && shape[0] === 1) N = shape[1];
    else if (shape.length === 2 && shape[1] === 1) N = shape[0];
    else {
      throw new BaselineError(
        "invalid_tensor_shape",
        `Complex .npy must have shape [1, N] or [N], got [${shape.join(", ")}]`
      );
    }
    re = new Float64Array(N);
    im = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const p = dataOffset + i * step;
      const r = readFloat(p, is64);
      const q = readFloat(p + half, is64);
      if (!Number.isFinite(r) || !Number.isFinite(q)) {
        throw new BaselineError("corrupted_data_nan", ".npy contains NaN or Inf");
      }
      re[i] = Math.fround(r);
      im[i] = Math.fround(q);
    }
  } else {
    const is64 = typeCode === "f8";
    const step = is64 ? 8 : 4;
    if (shape.length !== 2) {
      throw new BaselineError(
        "invalid_tensor_shape",
        `Real .npy must have shape [2, N], [N, 2] or [N, 3], got [${shape.join(", ")}]`
      );
    }
    const [R, C] = shape;
    const get2d = (r, c) => {
      const idx = fortranOrder ? c * R + r : r * C + c;
      return readFloat(dataOffset + idx * step, is64);
    };

    if (R === 2 && C >= BASELINE_STFT.nperseg) {
      re = new Float64Array(C);
      im = new Float64Array(C);
      for (let i = 0; i < C; i++) {
        const rv = get2d(0, i);
        const iv = get2d(1, i);
        if (!Number.isFinite(rv) || !Number.isFinite(iv)) {
          throw new BaselineError("corrupted_data_nan", ".npy contains NaN or Inf");
        }
        re[i] = Math.fround(rv);
        im[i] = Math.fround(iv);
      }
    } else if (C === 2) {
      re = new Float64Array(R);
      im = new Float64Array(R);
      for (let i = 0; i < R; i++) {
        const rv = get2d(i, 0);
        const iv = get2d(i, 1);
        if (!Number.isFinite(rv) || !Number.isFinite(iv)) {
          throw new BaselineError("corrupted_data_nan", ".npy contains NaN or Inf");
        }
        re[i] = Math.fround(rv);
        im[i] = Math.fround(iv);
      }
    } else if (C === 3) {
      re = new Float64Array(R);
      im = new Float64Array(R);
      const t0 = get2d(0, 0);
      const tEnd = get2d(R - 1, 0);
      if (Number.isFinite(t0) && Number.isFinite(tEnd) && tEnd > t0) {
        fsInferred = (R - 1) / (tEnd - t0);
      }
      for (let i = 0; i < R; i++) {
        const rv = get2d(i, 1);
        const iv = get2d(i, 2);
        if (!Number.isFinite(rv) || !Number.isFinite(iv)) {
          throw new BaselineError("corrupted_data_nan", ".npy contains NaN or Inf");
        }
        re[i] = Math.fround(rv);
        im[i] = Math.fround(iv);
      }
    } else {
      throw new BaselineError(
        "invalid_tensor_shape",
        `Real .npy must have shape [2, N], [N, 2] or [N, 3], got [${shape.join(", ")}]`
      );
    }
  }

  if (re.length < BASELINE_STFT.nperseg) {
    throw new BaselineError(
      "invalid_tensor_shape",
      `.npy must have >= ${BASELINE_STFT.nperseg} samples, got [1, ${re.length}]`
    );
  }

  const fsOut = fsOverride ?? fsInferred ?? DATA_FS_HZ;
  if (!(fsOut > 0)) {
    throw new BaselineError("out_of_range_parameter", `fs=${fsOut} must be > 0`);
  }

  return {
    re,
    im,
    fs: fsOut,
    shape: [1, re.length],
    dtype: "complex64",
    format: "npy",
  };
}

/**
 * Full sample validation supporting:
 *   - signalFile (.csv text or .npy ArrayBuffer)
 *   - optional paired metadata JSON object + filename
 */
export function validateSampleUpload({
  signalFilename,
  signalText = null,
  signalBuffer = null,
  metaFilename = null,
  metaJson = null,
  fsOverride = null,
}) {
  const stem = (name) => name.replace(/\.[^.]+$/, "");
  const sigStem = stem(signalFilename);
  const warnings = [];

  if (metaJson !== null) {
    const sid = String(metaJson.sample_id || "");
    if (!SAMPLE_ID_RE.test(sid)) {
      throw new BaselineError("mismatch_id", `sample_id '${sid}' does not match STR_YYYYMMDD_XXX`);
    }
    if (metaFilename && stem(metaFilename) !== sid) {
      throw new BaselineError(
        "mismatch_id",
        `Metadata filename '${stem(metaFilename)}' != sample_id '${sid}'`
      );
    }
    const tf = String(metaJson.tensor_file || "");
    const tfBase = tf.split(/[\\/]/).pop() || "";
    if (stem(tfBase) !== sid || tfBase.toLowerCase() !== signalFilename.toLowerCase()) {
      throw new BaselineError(
        "mismatch_id",
        `tensor_file '${tf}' does not match signal file '${signalFilename}' / sample_id '${sid}'`
      );
    }
    const fsMeta = metaJson.fs;
    if (typeof fsMeta !== "number" || !(fsMeta > 0)) {
      throw new BaselineError("out_of_range_parameter", `fs=${fsMeta} must be > 0`);
    }
    const snr = metaJson.snr_db;
    if (snr === null || snr === undefined || snr < SNR_VALID_RANGE[0] || snr > SNR_VALID_RANGE[1]) {
      throw new BaselineError("out_of_range_parameter", `snr_db=${snr} outside [-10, 30] dB`);
    }
    checkStftParams(metaJson.stft_params);
  }

  const parsed = signalFilename.toLowerCase().endsWith(".npy")
    ? parseIqNpy(signalBuffer, signalFilename, metaJson?.fs ?? fsOverride)
    : parseIqCsv(signalText, signalFilename);

  if (metaJson !== null) {
    if (parsed.format === "csv" && Math.abs(parsed.fs - metaJson.fs) > 0.01 * metaJson.fs) {
      throw new BaselineError(
        "out_of_range_parameter",
        `CSV time step implies fs=${parsed.fs.toFixed(0)} Hz, metadata states ${metaJson.fs} Hz`
      );
    }
    const declShape = metaJson.tensor_shape;
    if (
      !Array.isArray(declShape) ||
      declShape.length !== parsed.shape.length ||
      declShape[0] !== parsed.shape[0] ||
      declShape[1] !== parsed.shape[1]
    ) {
      throw new BaselineError(
        "invalid_tensor_shape",
        `Actual shape [${parsed.shape.join(", ")}] != declared [${(declShape || []).join(", ")}]`
      );
    }
    if (String(metaJson.dtype) !== parsed.dtype) {
      throw new BaselineError(
        "invalid_tensor_shape",
        `Actual dtype '${parsed.dtype}' != declared '${metaJson.dtype}'`
      );
    }
  }

  if (Math.abs(parsed.fs - DATA_FS_HZ) > 0.01 * DATA_FS_HZ) {
    warnings.push(
      `Measured fs = ${parsed.fs.toFixed(0)} Hz differs from T0 calibration fs = 10000 Hz (> 1%).`
    );
  }

  return {
    sample_id: metaJson?.sample_id || sigStem,
    fs: parsed.fs,
    n_samples: parsed.re.length,
    shape: parsed.shape,
    dtype: parsed.dtype,
    format: parsed.format,
    snr_db: metaJson?.snr_db ?? null,
    re: parsed.re,
    im: parsed.im,
    warnings,
  };
}

/**
 * Serialize (re, im, fs) to Baseline v1.0 3-column CSV (t_s,I,Q).
 */
export function serializeToCsv(re, im, fs = DATA_FS_HZ) {
  const N = re.length;
  const lines = new Array(N + 1);
  lines[0] = "t_s,I,Q";
  for (let i = 0; i < N; i++) {
    const t = (i / fs).toFixed(6);
    const iv = Number(re[i]).toPrecision(9).replace(/\.?0+(?=e|$)/, "");
    const qv = Number(im[i]).toPrecision(9).replace(/\.?0+(?=e|$)/, "");
    lines[i + 1] = `${t},${iv},${qv}`;
  }
  return lines.join("\n") + "\n";
}

/**
 * 4 built-in invalid sample fixtures demonstrating all 4 Baseline v1.0 error codes.
 */
export function buildFaultFixture(errorCode) {
  const validRows = Array.from({ length: 160 }, (_, i) => `${(i / 10000).toFixed(6)},0.5,-0.25`).join("\n");
  const validCsv = `t_s,I,Q\n${validRows}\n`;

  switch (errorCode) {
    case "mismatch_id":
      return {
        signalFilename: "STR_20261208_001.csv",
        signalText: validCsv,
        metaFilename: "STR_20261208_001.json",
        metaJson: {
          sample_id: "STR_20261208_999",
          tensor_file: "STR_20261208_999.csv",
          fs: 10000.0,
          snr_db: 10.0,
          tensor_shape: [1, 160],
          dtype: "complex64",
          stft_params: { ...BASELINE_STFT },
        },
      };
    case "invalid_tensor_shape":
      return {
        signalFilename: "STR_20261208_050.csv",
        signalText: "t_s,I,Q\n0.000000,1.0,0.2\n0.000100,0.8,0.1\n0.000200,0.4,-0.3\n",
      };
    case "corrupted_data_nan":
      return {
        signalFilename: "STR_20261208_051.csv",
        signalText: `t_s,I,Q\n${validRows}\n0.016000,NaN,0.123\n0.016100,0.4,Inf\n`,
      };
    case "out_of_range_parameter":
      return {
        signalFilename: "STR_20261208_052.csv",
        signalText: validCsv,
        metaFilename: "STR_20261208_052.json",
        metaJson: {
          sample_id: "STR_20261208_052",
          tensor_file: "STR_20261208_052.csv",
          fs: 10000.0,
          snr_db: 45.0, // outside [-10, 30] dB!
          tensor_shape: [1, 160],
          dtype: "complex64",
          stft_params: { ...BASELINE_STFT },
        },
      };
    default:
      throw new Error(`Unknown fixture code: ${errorCode}`);
  }
}
