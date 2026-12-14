// The TypeScript engine must reproduce the tested Python reference on identical inputs.
// Golden data: `make golden` (scripts/export_golden.py).
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { computeAngles } from "../angles";
import { butterZeroPhase, oneEuro } from "../filters";
import { segmentReps } from "../reps";

type Num = number | null;
interface Case {
  name: string;
  fps: number;
  T: number;
  xy: Num[];
  scores: Num[];
  angles: Record<string, Num[]>;
  butter6_knee: Num[];
  butter2_knee: Num[];
  one_euro_knee: Num[];
  depth_signal: Num[];
  segment: { start: number; bottom: number; end: number; ecc_s: number; pause_s: number; con_s: number; partial: boolean }[];
}

const cases: Case[] = JSON.parse(readFileSync(join(__dirname, "../__golden__/golden.json"), "utf8"));
const arr = (a: Num[]) => Float64Array.from(a, (v) => (v === null ? NaN : v));

function expectClose(got: Float64Array, want: Num[], tol: number) {
  expect(got.length).toBe(want.length);
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const w = want[i];
    if (w === null) {
      expect(Number.isNaN(got[i])).toBe(true);
      continue;
    }
    worst = Math.max(worst, Math.abs(got[i] - w));
  }
  expect(worst).toBeLessThan(tol);
}

describe.each(cases)("parity with Python: $name", (c) => {
  const xy = arr(c.xy);

  it("angles (Sports2D conventions)", () => {
    const got = computeAngles(xy, c.T, Object.keys(c.angles));
    for (const k of Object.keys(c.angles)) expectClose(got[k], c.angles[k], 1e-9);
  });

  it("zero-phase Butterworth (scipy sosfiltfilt)", () => {
    const knee = arr(c.angles["right knee"]);
    expectClose(butterZeroPhase(knee, c.fps, 6), c.butter6_knee, 1e-8);
    expectClose(butterZeroPhase(knee, c.fps, 2), c.butter2_knee, 1e-8);
  });

  it("One Euro filter", () => {
    expectClose(oneEuro(arr(c.angles["right knee"]), c.fps), c.one_euro_knee, 1e-9);
  });

  it("rep segmentation", () => {
    if (!c.segment.length) return;
    const got = segmentReps(arr(c.depth_signal), c.fps);
    expect(got.map((r) => [r.start, r.bottom, r.end, r.partial])).toEqual(
      c.segment.map((r) => [r.start, r.bottom, r.end, r.partial]),
    );
    got.forEach((r, i) => {
      expect(r.ecc_s).toBeCloseTo(c.segment[i].ecc_s, 9);
      expect(r.con_s).toBeCloseTo(c.segment[i].con_s, 9);
    });
  });
});
