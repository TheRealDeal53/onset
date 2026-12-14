// Numeric helpers with NumPy semantics (NaN-aware), so the TS engine can match the
// Python reference to floating-point precision.

export type F = Float64Array;

export const fin = Number.isFinite;

export function finiteValues(a: ArrayLike<number>): number[] {
  const out: number[] = [];
  for (let i = 0; i < a.length; i++) if (fin(a[i])) out.push(a[i]);
  return out;
}

/** numpy.percentile(..., method="linear") on finite values. NaN if none. */
export function nanpercentile(a: ArrayLike<number>, q: number): number {
  const v = finiteValues(a).sort((x, y) => x - y);
  const n = v.length;
  if (n === 0) return NaN;
  const pos = (q / 100) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, n - 1);
  const g = pos - lo;
  // numpy's lerp: symmetric form for numerical agreement
  return g < 0.5 ? v[lo] + (v[hi] - v[lo]) * g : v[hi] - (v[hi] - v[lo]) * (1 - g);
}

export const nanmedian = (a: ArrayLike<number>) => nanpercentile(a, 50);

export function nanmax(a: ArrayLike<number>, from = 0, to = a.length): number {
  let m = -Infinity;
  let any = false;
  for (let i = from; i < to; i++) {
    if (fin(a[i])) {
      any = true;
      if (a[i] > m) m = a[i];
    }
  }
  return any ? m : NaN;
}

export function nanmin(a: ArrayLike<number>, from = 0, to = a.length): number {
  let m = Infinity;
  let any = false;
  for (let i = from; i < to; i++) {
    if (fin(a[i])) {
      any = true;
      if (a[i] < m) m = a[i];
    }
  }
  return any ? m : NaN;
}

export function nanmean(a: ArrayLike<number>): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < a.length; i++) {
    if (fin(a[i])) {
      s += a[i];
      n++;
    }
  }
  return n ? s / n : NaN;
}

export function mean(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return a.length ? s / a.length : NaN;
}

/** numpy.gradient for unit spacing. */
export function gradient(a: ArrayLike<number>): F {
  const n = a.length;
  const g = new Float64Array(n);
  if (n < 2) return g;
  g[0] = a[1] - a[0];
  g[n - 1] = a[n - 1] - a[n - 2];
  for (let i = 1; i < n - 1; i++) g[i] = (a[i + 1] - a[i - 1]) / 2;
  return g;
}

/** numpy.interp over the index grid 0..n-1, using finite samples only. */
export function interpFinite(x: ArrayLike<number>): F {
  const n = x.length;
  const out = new Float64Array(n);
  const idx: number[] = [];
  for (let i = 0; i < n; i++) if (fin(x[i])) idx.push(i);
  if (!idx.length) return out.fill(NaN);
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i <= idx[0]) out[i] = x[idx[0]];
    else if (i >= idx[idx.length - 1]) out[i] = x[idx[idx.length - 1]];
    else {
      while (idx[j + 1] < i) j++;
      const a = idx[j];
      const b = idx[j + 1];
      out[i] = x[a] + ((x[b] - x[a]) * (i - a)) / (b - a);
    }
  }
  return out;
}

/** [start, stop) runs where mask is true. */
export function runs(mask: ArrayLike<boolean>): [number, number][] {
  const out: [number, number][] = [];
  let s = -1;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] && s < 0) s = i;
    if (!mask[i] && s >= 0) {
      out.push([s, i]);
      s = -1;
    }
  }
  if (s >= 0) out.push([s, mask.length]);
  return out;
}

/** Python's round(): half to even. */
export function pyRound(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function argmin(a: ArrayLike<number>, from: number, to: number): number {
  let best = from;
  for (let i = from; i < to; i++) if (a[i] < a[best]) best = i;
  return best;
}

export const deg = (r: number) => (r * 180) / Math.PI;
