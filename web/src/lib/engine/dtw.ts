// Phase 5: rep-shape comparison with dynamic time warping.
// Each rep becomes a short multi-channel trajectory (resampled to N points). DTW aligns two reps
// even if one was slower, so the distance reflects *how* you moved (depth, torso path), not tempo.

export type Traj = Float64Array[]; // channels, each length N

export const N_POINTS = 40;

/** Resample one channel to n points (linear), carrying NaNs over from neighbours. */
export function resample(a: ArrayLike<number>, n = N_POINTS): Float64Array {
  const out = new Float64Array(n);
  const m = a.length;
  let last = NaN;
  for (let i = 0; i < n; i++) {
    const x = (i * (m - 1)) / (n - 1);
    const lo = Math.floor(x), hi = Math.min(m - 1, lo + 1), g = x - lo;
    const v = Number.isFinite(a[lo]) && Number.isFinite(a[hi]) ? a[lo] * (1 - g) + a[hi] * g : Number.isFinite(a[lo]) ? a[lo] : a[hi];
    out[i] = Number.isFinite(v) ? v : last;
    if (Number.isFinite(v)) last = v;
  }
  return out;
}

/**
 * DTW with a Sakoe-Chiba band; cost = mean absolute difference across channels.
 * Returns the mean per-step cost along the best path (0 = identical shape).
 */
export function dtw(a: Traj, b: Traj, band = 8): number {
  const n = a[0].length, m = b[0].length;
  const C = a.length;
  const INF = 1e18;
  const D = new Float64Array((n + 1) * (m + 1)).fill(INF);
  const L = new Float64Array((n + 1) * (m + 1)); // path length
  D[0] = 0;
  const w = Math.max(band, Math.abs(n - m));
  for (let i = 1; i <= n; i++) {
    for (let j = Math.max(1, i - w); j <= Math.min(m, i + w); j++) {
      let c = 0, k = 0;
      for (let ch = 0; ch < C; ch++) {
        const d = Math.abs(a[ch][i - 1] - b[ch][j - 1]);
        if (Number.isFinite(d)) {
          c += d;
          k++;
        }
      }
      c = k ? c / k : 0;
      const idx = i * (m + 1) + j;
      const opts = [(i - 1) * (m + 1) + j - 1, (i - 1) * (m + 1) + j, i * (m + 1) + j - 1];
      let best = opts[0];
      for (const o of opts) if (D[o] < D[best]) best = o;
      D[idx] = D[best] + c;
      L[idx] = L[best] + 1;
    }
  }
  const end = n * (m + 1) + m;
  return D[end] / Math.max(1, L[end]);
}
