/**
 * worker.js — Dedicated Module Web Worker executing DSP detection,
 * physical radar simulation, and CSV/NPY validation off the main UI thread.
 */

import { detect } from "./detector.js";
import { simulateScenario } from "./simulator.js";
import { validateSampleUpload } from "./validator.js";

function collectTransferables(result) {
  const list = [];
  if (result?.maps) {
    const m = result.maps;
    for (const k of ["f", "t", "rawDb", "mdDb", "pMeanDb", "waveI", "waveQ"]) {
      if (m[k]?.buffer) list.push(m[k].buffer);
    }
    if (m.fftDisp?.fPos?.buffer) list.push(m.fftDisp.fPos.buffer);
    if (m.fftDisp?.dbPos?.buffer) list.push(m.fftDisp.dbPos.buffer);
  }
  return list;
}

self.onmessage = (ev) => {
  const { id, type, payload } = ev.data;
  try {
    if (type === "detect_dual") {
      // Interleaved Float32Array [I0, Q0, I1, Q1, ...] or separate {re, im}
      let re, im;
      if (payload.interleaved) {
        const f32 = new Float32Array(payload.interleaved);
        const N = f32.length >> 1;
        re = new Float64Array(N);
        im = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          re[i] = f32[i * 2];
          im[i] = f32[i * 2 + 1];
        }
      } else {
        re = new Float64Array(payload.re);
        im = new Float64Array(payload.im);
      }
      const fs = payload.fs;
      const activeMode = payload.activeMode || "advanced";
      const resBase = detect(re, im, fs, payload.cfgBaseline, activeMode === "baseline");
      const resAdv = detect(re, im, fs, payload.cfgAdvanced, activeMode === "advanced");
      const transfers = [
        ...collectTransferables(resBase),
        ...collectTransferables(resAdv),
      ];
      self.postMessage({ id, ok: true, data: { baseline: resBase, advanced: resAdv } }, transfers);
    } else if (type === "simulate_and_detect") {
      const sim = simulateScenario(payload.simParams);
      const activeMode = payload.activeMode || "advanced";
      const resBase = detect(sim.re, sim.im, sim.fs, payload.cfgBaseline, activeMode === "baseline");
      const resAdv = detect(sim.re, sim.im, sim.fs, payload.cfgAdvanced, activeMode === "advanced");

      // Pack Float32 interleaved for optional CSV download
      const N = sim.re.length;
      const f32 = new Float32Array(N * 2);
      for (let i = 0; i < N; i++) {
        f32[i * 2] = sim.re[i];
        f32[i * 2 + 1] = sim.im[i];
      }

      const transfers = [
        f32.buffer,
        ...collectTransferables(resBase),
        ...collectTransferables(resAdv),
      ];
      self.postMessage(
        {
          id,
          ok: true,
          data: {
            fs: sim.fs,
            truth: sim.truth,
            physics: sim.physics,
            baseline: resBase,
            advanced: resAdv,
            interleaved: f32.buffer,
          },
        },
        transfers
      );
    } else if (type === "validate_and_detect") {
      const validated = validateSampleUpload(payload.upload);
      const activeMode = payload.activeMode || "advanced";
      const resBase = detect(validated.re, validated.im, validated.fs, payload.cfgBaseline, activeMode === "baseline");
      const resAdv = detect(validated.re, validated.im, validated.fs, payload.cfgAdvanced, activeMode === "advanced");

      const N = validated.re.length;
      const f32 = new Float32Array(N * 2);
      for (let i = 0; i < N; i++) {
        f32[i * 2] = validated.re[i];
        f32[i * 2 + 1] = validated.im[i];
      }

      const transfers = [
        f32.buffer,
        ...collectTransferables(resBase),
        ...collectTransferables(resAdv),
      ];
      self.postMessage(
        {
          id,
          ok: true,
          data: {
            validation: {
              sample_id: validated.sample_id,
              fs: validated.fs,
              n_samples: validated.n_samples,
              shape: validated.shape,
              dtype: validated.dtype,
              format: validated.format,
              snr_db: validated.snr_db,
              warnings: validated.warnings,
            },
            baseline: resBase,
            advanced: resAdv,
            interleaved: f32.buffer,
          },
        },
        transfers
      );
    } else {
      throw new Error(`Unknown worker message type: ${type}`);
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: {
        code: err.code || "runtime_error",
        message: err.message || String(err),
        detail: err.detail || null,
      },
    });
  }
};
