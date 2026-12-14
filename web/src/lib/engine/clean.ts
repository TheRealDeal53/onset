// Port of onset/signal/clean.py: confidence masking, gap filling, body scale.

import { KP, type KpName, type Seq } from "./schema";
import { nanmedian, pyRound, runs } from "./math";

/** Linear interpolation over interior NaN runs of length <= maxGap, per channel (T x C). */
export function fillGaps(x: Float64Array, T: number, C: number, maxGap: number): Float64Array {
  const out = Float64Array.from(x);
  for (let c = 0; c < C; c++) {
    const nan: boolean[] = new Array(T);
    for (let t = 0; t < T; t++) nan[t] = !Number.isFinite(out[t * C + c]);
    if (!nan.some(Boolean) || nan.every(Boolean)) continue;
    for (const [a, b] of runs(nan)) {
      if (a === 0 || b === T || b - a > maxGap) continue;
      const y0 = out[(a - 1) * C + c];
      const y1 = out[b * C + c];
      for (let t = a; t < b; t++) out[t * C + c] = y0 + ((y1 - y0) * (t - (a - 1))) / (b - (a - 1));
    }
  }
  return out;
}

export function maskAndFill(seq: Seq, confThr = 0.3, maxGapS = 0.25): Seq {
  const xy = Float64Array.from(seq.xy);
  for (let t = 0; t < seq.T; t++)
    for (let k = 0; k < 26; k++)
      if (seq.scores[t * 26 + k] < confThr) xy[t * 52 + 2 * k] = xy[t * 52 + 2 * k + 1] = NaN;
  const maxGap = Math.max(1, pyRound(maxGapS * seq.fps));
  return { ...seq, xy: fillGaps(xy, seq.T, 52, maxGap) };
}

function segLen(seq: Seq, a: KpName, b: KpName, thr: number): Float64Array {
  const out = new Float64Array(seq.T);
  const ia = KP[a], ib = KP[b];
  for (let t = 0; t < seq.T; t++) {
    const ok = seq.scores[t * 26 + ia] >= thr && seq.scores[t * 26 + ib] >= thr;
    const dx = seq.xy[t * 52 + 2 * ia] - seq.xy[t * 52 + 2 * ib];
    const dy = seq.xy[t * 52 + 2 * ia + 1] - seq.xy[t * 52 + 2 * ib + 1];
    out[t] = ok ? Math.hypot(dx, dy) : NaN;
  }
  return out;
}

/** Robust body size (px): median of trunk + thigh + shank over confident frames, best side. */
export function bodyScale(seq: Seq, thr = 0.5): number {
  const trunk = segLen(seq, "Neck", "Hip", thr);
  let best = NaN;
  for (const s of ["R", "L"] as const) {
    const th = segLen(seq, `${s}Hip`, `${s}Knee`, thr);
    const sh = segLen(seq, `${s}Knee`, `${s}Ankle`, thr);
    const tot = trunk.map((v, i) => v + th[i] + sh[i]);
    const v = nanmedian(tot);
    if (Number.isFinite(v)) best = Number.isFinite(best) ? Math.max(best, v) : v;
  }
  if (!Number.isFinite(best) || best <= 0)
    throw new Error(
      "hips, knees and ankles were never confidently visible together; film the whole body, side or 45-degree view",
    );
  return best;
}
