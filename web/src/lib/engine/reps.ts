// Port of onset/reps/segment.py plus scipy.signal.find_peaks (distance + prominence).

import { butterZeroPhase } from "./filters";
import { argmin, fin, gradient, interpFinite, nanpercentile, type F } from "./math";

export interface Rep {
  start: number;
  bottom: number;
  end: number;
  peak: number;
  ecc_s: number;
  pause_s: number;
  con_s: number;
  partial: boolean;
}

export interface SegmentConfig {
  cutoffHz: number;
  minProminence: number;
  relProminence: number;
  minRepS: number;
  returnFrac: number;
  pauseFrac: number;
  partialFrac: number;
  stillFrac: number;
}

export const SEGMENT_DEFAULTS: SegmentConfig = {
  cutoffHz: 3,
  minProminence: 20,
  relProminence: 0.35,
  minRepS: 0.8,
  returnFrac: 0.12,
  pauseFrac: 0.15,
  partialFrac: 0.6,
  stillFrac: 0.08,
};

/** scipy.signal.find_peaks(x, distance=d, prominence=p) for 1-D finite x. */
export function findPeaks(x: ArrayLike<number>, distance: number, prominence: number): number[] {
  const n = x.length;
  let peaks: number[] = [];
  let i = 1;
  while (i < n - 1) {
    if (x[i - 1] < x[i]) {
      let ia = i + 1;
      while (ia < n - 1 && x[ia] === x[i]) ia++;
      if (x[ia] < x[i]) {
        peaks.push(Math.floor((i + ia - 1) / 2));
        i = ia;
      }
    }
    i++;
  }
  // distance: keep higher peaks, drop neighbours closer than `distance`
  const d = Math.ceil(distance);
  const keep = peaks.map(() => true);
  const order = peaks.map((_, j) => j).sort((a, b) => x[peaks[a]] - x[peaks[b]]);
  for (let o = order.length - 1; o >= 0; o--) {
    const j = order[o];
    if (!keep[j]) continue;
    for (let k = j - 1; k >= 0 && peaks[j] - peaks[k] < d; k--) keep[k] = false;
    for (let k = j + 1; k < peaks.length && peaks[k] - peaks[j] < d; k++) keep[k] = false;
  }
  peaks = peaks.filter((_, j) => keep[j]);
  // prominence
  return peaks.filter((p) => {
    let lmin = x[p];
    for (let k = p; k >= 0 && x[k] <= x[p]; k--) lmin = Math.min(lmin, x[k]);
    let rmin = x[p];
    for (let k = p; k < n && x[k] <= x[p]; k++) rmin = Math.min(rmin, x[k]);
    return x[p] - Math.max(lmin, rmin) >= prominence;
  });
}

/** Confidence-weighted mean of the available knee/hip flexion angles. */
export function depthSignal(angles: Record<string, F>, conf?: Record<string, F>): F {
  const names = ["right knee", "left knee", "right hip", "left hip"].filter((n) => angles[n]);
  const T = angles[names[0]].length;
  const out = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let num = 0;
    let den = 0;
    for (const n of names) {
      const a = angles[n][t];
      const w = fin(a) ? (conf?.[n]?.[t] ?? 1) : 0;
      num += (fin(a) ? a : 0) * w;
      den += w;
    }
    out[t] = den <= 1e-6 ? NaN : num / den;
  }
  return out;
}

export function segmentReps(x: F, fs: number, cfg: SegmentConfig = SEGMENT_DEFAULTS): Rep[] {
  let nOk = 0;
  for (const v of x) if (fin(v)) nOk++;
  if (nOk < fs) return [];
  const s = butterZeroPhase(interpFinite(x), fs, cfg.cutoffHz);
  const base = nanpercentile(s, 5);
  const rng = nanpercentile(s, 98) - base;
  const prom = Math.max(cfg.minProminence, cfg.relProminence * rng);
  const peaks = findPeaks(s, Math.max(1, Math.trunc(cfg.minRepS * fs)), prom);
  const reps: Rep[] = [];
  peaks.forEach((p, i) => {
    const amp = s[p] - base;
    const thr = base + cfg.returnFrac * amp;
    const lo = i > 0 ? peaks[i - 1] : 0;
    const hi = i + 1 < peaks.length ? peaks[i + 1] : s.length - 1;
    let start = -1;
    for (let k = p - 1; k >= lo; k--) if (s[k] <= thr) { start = k; break; }
    if (start < 0) start = argmin(s, lo, p);
    let end = -1;
    for (let k = p; k <= hi; k++) if (s[k] <= thr) { end = k; break; }
    if (end < 0) end = argmin(s, p, hi + 1);
    // refine to motion onset / offset
    const v = gradient(s.subarray(lo, hi + 1)).map((g) => Math.abs(g) * fs);
    let vmax = -Infinity;
    for (let k = start - lo; k <= end - lo; k++) vmax = Math.max(vmax, v[k]);
    const still = (k: number) => v[k] < cfg.stillFrac * vmax;
    let k = start - lo;
    while (k > 0 && !still(k) && s[lo + k - 1] < s[lo + k]) k--;
    start = lo + k;
    k = end - lo;
    while (k < v.length - 1 && !still(k) && s[lo + k + 1] < s[lo + k]) k++;
    end = lo + k;
    // bottom phase
    const win = s.subarray(start, end + 1);
    const vv = gradient(win).map((g) => Math.abs(g) * fs);
    let vvmax = -Infinity;
    for (const g of vv) vvmax = Math.max(vvmax, g);
    const calm = Array.from(vv, (g, j) => g < cfg.stillFrac * vvmax && win[j] >= s[p] - cfg.pauseFrac * amp);
    let k0 = p - start;
    let k1 = p - start;
    while (k0 > 0 && calm[k0 - 1]) k0--;
    while (k1 < calm.length - 1 && calm[k1 + 1]) k1++;
    const b0 = start + k0;
    const b1 = start + k1;
    reps.push({
      start, bottom: p, end, peak: s[p],
      ecc_s: (b0 - start) / fs, pause_s: (b1 - b0) / fs, con_s: (end - b1) / fs, partial: false,
    });
  });
  if (reps.length) {
    const amps = reps.map((r) => r.peak - base);
    const med = nanpercentile(amps, 50);
    reps.forEach((r, j) => (r.partial = amps[j] < cfg.partialFrac * med));
  }
  return reps;
}

/**
 * Causal rep detector for live use (port of OnlineRepDetector): adaptive hysteresis
 * around a running standing baseline. Emits a Rep when the lifter returns to the top.
 */
export class OnlineRepDetector {
  private base = NaN;
  private amp = 0;
  private state: "up" | "down" = "up";
  private i = -1;
  private start = 0;
  private bottom = 0;
  private peak = -Infinity;
  constructor(
    public fs: number,
    public minAmp = 25,
    public enterFrac = 0.4,
    public exitFrac = 0.15,
  ) {}

  get phase() {
    return this.state;
  }
  get baseline() {
    return this.base;
  }

  step(v: number): Rep | null {
    this.i++;
    if (!fin(v)) return null;
    if (!fin(this.base)) this.base = v;
    let amp = Math.max(this.amp, this.minAmp);
    let leave = this.base + this.exitFrac * amp;
    if (this.state === "up") {
      // follow the standing level down quickly, up only slowly and only while near it,
      // so a slow descent can't drag the baseline along with it
      const a = v < this.base ? 0.2 : v <= leave ? 0.02 : 0;
      this.base += a * (v - this.base);
    }
    amp = Math.max(this.amp, this.minAmp);
    const enter = this.base + this.enterFrac * amp;
    leave = this.base + this.exitFrac * amp;
    if (this.state === "up") {
      if (v <= leave) this.start = this.i;
      if (v >= enter) {
        this.state = "down";
        this.peak = v;
        this.bottom = this.i;
      }
      return null;
    }
    if (v > this.peak) {
      this.peak = v;
      this.bottom = this.i;
    }
    if (v <= leave) {
      const depth = this.peak - this.base;
      this.state = "up";
      if (depth < this.minAmp) return null; // a fidget, not a rep
      this.amp = this.amp === 0 ? depth : 0.7 * this.amp + 0.3 * depth;
      return {
        start: this.start, bottom: this.bottom, end: this.i, peak: this.peak,
        ecc_s: (this.bottom - this.start) / this.fs, pause_s: 0,
        con_s: (this.i - this.bottom) / this.fs, partial: false,
      };
    }
    return null;
  }
}
