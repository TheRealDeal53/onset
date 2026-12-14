// Port of onset/signal/filters.py (zero-phase Butterworth, One Euro). Parity-tested.

import { runs, type F } from "./math";

/** 2nd-order Butterworth low-pass biquad, identical to scipy.signal.butter(2, fc, fs=fs). */
export function butter2(cutoff: number, fs: number) {
  const K = Math.tan((Math.PI * cutoff) / fs);
  const Q = Math.SQRT1_2;
  const norm = 1 / (1 + K / Q + K * K);
  const b0 = K * K * norm;
  return { b0, b1: 2 * b0, b2: b0, a1: 2 * (K * K - 1) * norm, a2: (1 - K / Q + K * K) * norm };
}
type Biquad = ReturnType<typeof butter2>;

function sosfilt(c: Biquad, x: ArrayLike<number>, z0: number, z1: number): F {
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    const yi = c.b0 * xi + z0;
    z0 = c.b1 * xi - c.a1 * yi + z1;
    z1 = c.b2 * xi - c.a2 * yi;
    y[i] = yi;
  }
  return y;
}

/** scipy.signal.sosfiltfilt with default odd padding, for one biquad. */
export function filtfilt(c: Biquad, x: ArrayLike<number>): F {
  const n = x.length;
  const pad = Math.min(9, n - 1);
  const ext = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) ext[i] = 2 * x[0] - x[pad - i];
  for (let i = 0; i < n; i++) ext[pad + i] = x[i];
  for (let i = 0; i < pad; i++) ext[pad + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  const G = (c.b0 + c.b1 + c.b2) / (1 + c.a1 + c.a2);
  const zi1 = c.b2 - c.a2 * G;
  const zi0 = c.b1 - c.a1 * G + zi1;
  const y1 = sosfilt(c, ext, zi0 * ext[0], zi1 * ext[0]);
  y1.reverse();
  const y2 = sosfilt(c, y1, zi0 * y1[0], zi1 * y1[0]);
  y2.reverse();
  return y2.slice(pad, pad + n);
}

/** Zero-phase 4th-order low-pass along each finite run of a 1-D signal. */
export function butterZeroPhase(x: ArrayLike<number>, fs: number, cutoff = 6): F {
  const c = butter2(cutoff, fs);
  const out = Float64Array.from(x);
  const fin = Array.from(x, (v) => Number.isFinite(v));
  for (const [a, b] of runs(fin)) {
    if (b - a >= 10) out.set(filtfilt(c, out.subarray(a, b)), a);
  }
  return out;
}

/** Apply butterZeroPhase to every channel of a T x C row-major array. */
export function butterZeroPhaseChannels(x: F, T: number, C: number, fs: number, cutoff = 6): F {
  const out = new Float64Array(x.length);
  const col = new Float64Array(T);
  for (let c = 0; c < C; c++) {
    for (let t = 0; t < T; t++) col[t] = x[t * C + c];
    const f = butterZeroPhase(col, fs, cutoff);
    for (let t = 0; t < T; t++) out[t * C + c] = f[t];
  }
  return out;
}

/** One Euro filter (Casiez et al. 2012). Element-wise over a fixed-size vector. */
export class OneEuro {
  private x: F | null = null;
  private dx: F | null = null;
  constructor(
    public fs: number,
    public minCutoff = 2.0,
    public beta = 0.1,
    public dCutoff = 1.0,
  ) {}

  private alpha(cutoff: number, fs: number) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau * fs);
  }

  /** dt in seconds; omit to use the fixed fs. Returns a new array. */
  step(x: ArrayLike<number>, dt?: number): F {
    const fs = dt && dt > 0 ? 1 / dt : this.fs;
    const n = x.length;
    if (!this.x || !this.dx) {
      this.x = Float64Array.from(x);
      this.dx = new Float64Array(n);
      return Float64Array.from(x);
    }
    const out = new Float64Array(n);
    const aD = this.alpha(this.dCutoff, fs);
    for (let i = 0; i < n; i++) {
      const xi = x[i];
      const ok = Number.isFinite(xi);
      const prev = Number.isFinite(this.x[i]) ? this.x[i] : xi;
      const d = (xi - prev) * fs;
      const dHat = ok ? aD * d + (1 - aD) * this.dx[i] : this.dx[i];
      const a = this.alpha(this.minCutoff + this.beta * Math.abs(dHat), fs);
      const xHat = ok ? a * xi + (1 - a) * prev : this.x[i];
      this.x[i] = xHat;
      this.dx[i] = dHat;
      out[i] = ok ? xHat : NaN;
    }
    return out;
  }

  reset() {
    this.x = this.dx = null;
  }
}

export function oneEuro(x: ArrayLike<number>, fs: number, minCutoff = 2.0, beta = 0.1): F {
  const f = new OneEuro(fs, minCutoff, beta);
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = f.step([x[i]])[0];
  return out;
}
