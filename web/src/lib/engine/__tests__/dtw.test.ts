import { describe, expect, it } from "vitest";
import { dtw, resample } from "../dtw";

const bell = (n: number, depth: number, skew = 0.5) =>
  Float64Array.from({ length: n }, (_, i) => {
    const u = i / (n - 1);
    const x = u < skew ? u / skew : (1 - u) / (1 - skew);
    return depth * (0.5 - 0.5 * Math.cos(Math.PI * x));
  });

describe("DTW rep-shape distance", () => {
  it("is ~0 for the same movement done at a different speed", () => {
    const a = [resample(bell(60, 1))];
    const b = [resample(bell(90, 1, 0.6))];
    expect(dtw(a, b)).toBeLessThan(0.03);
  });
  it("grows when the movement changes shape (shallower rep)", () => {
    const a = [resample(bell(60, 1))];
    const b = [resample(bell(60, 0.7))];
    expect(dtw(a, b)).toBeGreaterThan(0.05);
  });
  it("tolerates NaN gaps", () => {
    const x = bell(60, 1);
    x[10] = NaN;
    x[11] = NaN;
    expect(Number.isFinite(dtw([resample(x)], [resample(bell(60, 1))]))).toBe(true);
  });
});
