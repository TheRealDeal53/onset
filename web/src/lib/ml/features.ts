// Per-rep features for the learned squat model. Port of src/onset/ml/features.py: keep in step
// (tcn.test.ts checks parity against features computed in Python).

/** MediaPipe Pose indices: nose, shoulders, hips, knees, ankles, heels, foot index (toes). */
export const JOINTS = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32] as const;
const PAIRS: [number, number][] = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]];
export const T_OUT = 48;
export const N_J = JOINTS.length;
export const N_CH = 2 * N_J;

/**
 * frames: T arrays of 26 numbers (x0,y0,x1,y1,… pixels for JOINTS) -> Float32Array(26 * 48),
 * channel-major (channel c, time t at c * 48 + t). Same normalisation as the Python version:
 * origin at the planted ankles, scaled by standing shoulder-to-ankle length, mirrored so the
 * lifter faces right, resampled to 48 steps.
 */
export function repFeatures(frames: ArrayLike<number>[]): Float32Array {
  const T = frames.length;
  const n0 = Math.min(5, T);
  const at = (t: number, j: number, d: number) => frames[t][2 * j + d];
  let ox = 0, oy = 0;
  const sizes: number[] = [];
  for (let t = 0; t < n0; t++) {
    const ax = (at(t, 7, 0) + at(t, 8, 0)) / 2, ay = (at(t, 7, 1) + at(t, 8, 1)) / 2;
    const sx = (at(t, 1, 0) + at(t, 2, 0)) / 2, sy = (at(t, 1, 1) + at(t, 2, 1)) / 2;
    ox += ax / n0;
    oy += ay / n0;
    sizes.push(Math.hypot(sx - ax, sy - ay));
  }
  sizes.sort((a, b) => a - b);
  const mid = sizes.length >> 1;
  const scale = Math.max(1e-6, sizes.length % 2 ? sizes[mid] : (sizes[mid - 1] + sizes[mid]) / 2);
  // p[t][j] = [x, y] normalised
  const p = frames.map((f) => Array.from({ length: N_J }, (_, j) => [(f[2 * j] - ox) / scale, (f[2 * j + 1] - oy) / scale]));
  let facing = 0;
  for (let t = 0; t < T; t++) facing += (p[t][11][0] + p[t][12][0]) / 2 - (p[t][9][0] + p[t][10][0]) / 2;
  if (facing / T < 0) {
    for (const row of p) {
      for (const q of row) q[0] = -q[0];
      for (const [a, b] of PAIRS) [row[a], row[b]] = [row[b], row[a]];
    }
  }
  const out = new Float32Array(N_CH * T_OUT);
  for (let k = 0; k < T_OUT; k++) {
    const tt = T_OUT > 1 ? (k * (T - 1)) / (T_OUT - 1) : 0;
    const i0 = Math.floor(tt), i1 = Math.min(i0 + 1, T - 1), w = tt - i0;
    for (let j = 0; j < N_J; j++) {
      for (let d = 0; d < 2; d++) out[(2 * j + d) * T_OUT + k] = p[i0][j][d] * (1 - w) + p[i1][j][d] * w;
    }
  }
  return out;
}
