// Parity with Python (src/onset/ml/export.py writes the golden file from real EC3D clips):
// raw keypoints -> features -> int8 TCN logits must match, for both the general and the
// personal model. Also times one rep of inference.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { repFeatures } from "./features";
import { squatReader } from "./squat";
import { Tcn, withReference, type TcnFile } from "./tcn";

const golden = JSON.parse(readFileSync(join(__dirname, "__golden__/tcn_golden.json"), "utf8")) as {
  clips: { name: string; raw: number[][]; features: number[]; logits_general: number[]; ref: number[]; logits_personal: number[] }[];
};
const load = (k: string) => new Tcn(JSON.parse(readFileSync(join(__dirname, `../../../public/models/squat_tcn_${k}.json`), "utf8")) as TcnFile);
const general = load("general");
const personal = load("personal");

describe("squat TCN, TypeScript vs Python", () => {
  it("has golden clips", () => expect(golden.clips.length).toBeGreaterThanOrEqual(8));

  for (const c of golden.clips) {
    it(`${c.name}: features and logits match`, () => {
      const f = repFeatures(c.raw);
      let maxF = 0;
      for (let i = 0; i < f.length; i++) maxF = Math.max(maxF, Math.abs(f[i] - c.features[i]));
      expect(maxF).toBeLessThan(1e-3);
      const zg = general.logits(Float32Array.from(c.features));
      zg.forEach((v, i) => expect(v).toBeCloseTo(c.logits_general[i], 3));
      const zp = personal.logits(withReference(Float32Array.from(c.features), Float32Array.from(c.ref)));
      zp.forEach((v, i) => expect(v).toBeCloseTo(c.logits_personal[i], 3));
    });
  }

  it("predicts with calibrated probabilities and a cut-off", () => {
    const p = general.predict(Float32Array.from(golden.clips[0].features));
    expect(p.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(p.cut).toBeGreaterThan(0);
    expect(p.abstain).toBe(p.confidence < p.cut);
  });

  it("personal reader calibrates on the first 2 tracked reps, then reads relative to them", () => {
    const read = squatReader({ general, personal }, true);
    const frames = golden.clips[0].raw.map((r) => Float32Array.from(r));
    expect(read(frames, true)?.mode).toBe("calibrating");
    expect(read(frames, false)?.mode).toBe("calibrating"); // an unreliable rep does not count
    expect(read(frames, true)?.mode).toBe("calibrating");
    expect(read(frames, true)?.mode).toBe("personal");
  });

  // It runs once per finished rep (every ~2 s), not per frame; 50 ms leaves room for slow CI machines.
  it("reads a rep fast enough to answer right after it", () => {
    const x = Float32Array.from(golden.clips[0].features);
    for (let i = 0; i < 20; i++) general.logits(x);
    const ts: number[] = [];
    for (let i = 0; i < 200; i++) {
      const t = performance.now();
      general.logits(repFeatures(golden.clips[0].raw));
      ts.push(performance.now() - t);
    }
    ts.sort((a, b) => a - b);
    const p95 = ts[Math.floor(0.95 * ts.length)];
    console.log(`TS features + general TCN: p50 ${ts[100].toFixed(2)} ms, p95 ${p95.toFixed(2)} ms`);
    expect(p95).toBeLessThan(50);
  });
});
