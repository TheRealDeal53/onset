// Pure-TypeScript inference for the squat-fault TCN (src/onset/ml/tcn.py). BatchNorm is folded
// into the convolutions at export and weights are stored as per-channel int8, so the whole model
// is a ~50 KB JSON file and one rep takes a few milliseconds, with no ML runtime to load.

export interface QLayer { w: string; scale: number[]; bias: number[]; shape: number[]; dil?: number }
export interface TcnFile {
  kind: "general" | "personal";
  classes: string[];
  temperature: number;
  abstain_below: number;
  in_ch: number;
  vel: boolean;
  layers: Record<string, QLayer>;
  eval?: Record<string, number>;
}
interface Conv { w: Float32Array; b: Float32Array; out: number; inp: number; k: number; dil: number }

function b64ToInt8(s: string): Int8Array {
  const bin = atob(s);
  const a = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) a[i] = (bin.charCodeAt(i) << 24) >> 24;
  return a;
}

function dequant(l: QLayer): Conv {
  const q = b64ToInt8(l.w);
  const [out, inp, k = 1] = l.shape;
  const per = inp * k;
  const w = new Float32Array(q.length);
  for (let o = 0; o < out; o++) for (let i = 0; i < per; i++) w[o * per + i] = q[o * per + i] * l.scale[o];
  return { w, b: Float32Array.from(l.bias), out, inp, k, dil: l.dil ?? 1 };
}

// erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): exact GELU, as in torch.nn.GELU()
function erf(x: number): number {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));

/** x: (inp, T) channel-major -> (out, T), "same" padding. */
function conv(c: Conv, x: Float32Array, T: number): Float32Array {
  const y = new Float32Array(c.out * T);
  const half = ((c.k - 1) / 2) * c.dil;
  for (let o = 0; o < c.out; o++) {
    for (let t = 0; t < T; t++) {
      let acc = c.b[o];
      for (let i = 0; i < c.inp; i++) {
        const wo = (o * c.inp + i) * c.k, xo = i * T;
        for (let kk = 0; kk < c.k; kk++) {
          const tt = t + kk * c.dil - half;
          if (tt >= 0 && tt < T) acc += c.w[wo + kk] * x[xo + tt];
        }
      }
      y[o * T + t] = acc;
    }
  }
  return y;
}

export interface Prediction {
  probs: number[]; // calibrated (temperature-scaled)
  label: string;
  confidence: number;
  abstain: boolean; // confidence below the cut-off chosen on held-out data
  cut: number; // that cut-off
}

export class Tcn {
  readonly file: TcnFile;
  private inp: Conv;
  private blocks: [Conv, Conv][];
  private head: Conv;

  constructor(file: TcnFile) {
    this.file = file;
    const L = file.layers;
    this.inp = dequant(L.inp);
    this.blocks = [0, 1, 2, 3].map((b) => [dequant(L[`b${b}c1`]), dequant(L[`b${b}c2`])]);
    this.head = dequant(L.head);
  }

  /** x: (in_ch, T) channel-major -> raw logits */
  logits(x: Float32Array): number[] {
    const C = this.file.in_ch, T = x.length / C;
    let h = x;
    if (this.file.vel) {
      h = new Float32Array(2 * C * T);
      h.set(x);
      for (let c = 0; c < C; c++) {
        for (let t = 0; t < T; t++) {
          const prev = t === 0 ? x[c * T + 1] - x[c * T] : x[c * T + t] - x[c * T + t - 1];
          h[(C + c) * T + t] = prev * 10;
        }
      }
    }
    h = conv(this.inp, h, T).map(gelu);
    for (const [c1, c2] of this.blocks) {
      const a = conv(c1, h, T).map(gelu);
      const b = conv(c2, a, T);
      for (let i = 0; i < b.length; i++) b[i] = gelu(h[i] + b[i]);
      h = b;
    }
    const ch = this.head.inp;
    const pooled = new Float32Array(ch);
    for (let c = 0; c < ch; c++) {
      let s = 0;
      for (let t = 0; t < T; t++) s += h[c * T + t];
      pooled[c] = s / T;
    }
    return Array.from(conv(this.head, pooled, 1));
  }

  predict(x: Float32Array): Prediction {
    const z = this.logits(x).map((v) => v / this.file.temperature);
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    const probs = e.map((v) => v / s);
    const best = probs.indexOf(Math.max(...probs));
    return { probs, label: this.file.classes[best], confidence: probs[best], abstain: probs[best] < this.file.abstain_below, cut: this.file.abstain_below };
  }
}

/** Personal-model input: the rep stacked with its difference from the lifter's baseline. */
export function withReference(x: Float32Array, ref: Float32Array): Float32Array {
  const out = new Float32Array(2 * x.length);
  out.set(x);
  for (let i = 0; i < x.length; i++) out[x.length + i] = x[i] - ref[i];
  return out;
}

export function meanOf(xs: Float32Array[]): Float32Array {
  const out = new Float32Array(xs[0].length);
  for (const x of xs) for (let i = 0; i < x.length; i++) out[i] += x[i] / xs.length;
  return out;
}
