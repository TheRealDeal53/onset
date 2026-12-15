// LiveSession: camera landmarks in, live coaching state out. Runs entirely in the browser.
//
// per frame:  landmarks -> Halpe-26 px -> One Euro filter -> tracking gate -> measures
//             -> live metrics + cues -> causal rep detector
// per rep:    buffered frames -> form checks -> score -> fatigue drift vs first reps

import { extend, STRICT_TOL, withTolerance, type Exercise, type RepData } from "./exercises";
import { dtw, resample, type Traj } from "./dtw";
import { OneEuro } from "./filters";
import { rate, statusOf, scoreChecks, topIssue, type Alert, type Check, type Cue, type LiveMetric, type MlRead, type RepResult } from "./form";
import { nanmax, nanmedian, nanmin } from "./math";
import { measure3d, type W3, hcompFromRatio, frameScale, footRise, measure, viewOf, viewRatio, type Basis, type M, type Side, type View } from "./measures";
import { pelvicTilt } from "./angles";
import { OnlineRepDetector } from "./reps";
import { KP, mediapipeToHalpe, type KpName } from "./schema";

export interface Landmark {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
}

export type Stage = "searching" | "calibrating" | "active";

export interface Snapshot {
  hint?: string;
  stage: Stage;
  instruction: string;
  tracking: { ok: boolean; reason?: string; quality: number };
  view: View;
  viewNote: string;
  side: Side;
  calib: number; // 0..1
  phase: "up" | "down";
  live: LiveMetric[];
  cues: Cue[];
  reps: RepResult[];
  setScore: number | null;
  perfect: number; // perfect reps this set
  streak: number; // current run of perfect reps
  bestStreak: number;
  strict: boolean;
  has3d: boolean;
  alerts: Alert[];
  holdS: number;
  elapsedS: number;
  fps: number;
}

export interface Overlay {
  xy: Float64Array | null;
  score: Float64Array | null;
  bad: Set<KpName>;
  good: Set<KpName>;
  ok: boolean;
  w: number;
  h: number;
  labels: { at: KpName; text: string; status: "good" | "warn" | "fault" | "na" }[];
}

interface Frame {
  i: number;
  t: number;
  ok: boolean;
  sig: number;
  m: M;
  reason?: string;
  use: Uint8Array; // per keypoint: visible enough and inside the frame
  side: Side;
  kp?: Float32Array; // raw pixel x,y of the learned model's 13 joints (null frames: undefined)
}

/** Reads a finished rep: raw keypoints per frame (13 joints × x,y) -> the model's verdict. */
export type RepReader = (frames: Float32Array[], reliable: boolean) => MlRead | undefined;
const ML_JOINTS = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];

// Real rooms are not ideal: MediaPipe often rates clearly visible feet below 0.5, people
// stand near the frame edge, and the far side is hidden in side view. So the gate is lenient
// and layered instead of all-or-nothing:
//   - only a few core points (hips/knees/shoulders) can pause feedback,
//   - a short dropout is bridged instead of interrupting the set,
//   - a check that needs hidden points (e.g. heels) is skipped for that rep, the rest still run.
const VIS = 0.3;
const MARGIN = 0.05; // fraction of the frame a point may sit outside it
const GRACE_S = 0.6; // bridge core dropouts shorter than this
const NEED_FRAC = 0.6; // a check runs if its points were usable in this share of the rep
const RELIABLE_FRAC = 0.7; // a rep is scored if the core was tracked in this share of it
const CALIB_S = 0.8;
const BUFFER_S = 30;
const HOLD_BLOCK_S = 5;
const FEEDBACK_S = 2.5;
const SETTLE_S = 0.5; // keep watching this long after a rep to see the lockout

function partShort(missing: KpName[]): string {
  const has = (re: RegExp) => missing.some((n) => re.test(n));
  if (has(/Ankle|Heel|Toe/)) return "feet";
  if (has(/Wrist|Elbow/)) return "hands";
  if (has(/Knee|Hip/)) return "legs";
  return "shoulders";
}

function partReason(missing: KpName[], outBelow: boolean): string {
  const has = (re: RegExp) => missing.some((n) => re.test(n));
  if (has(/Ankle|Heel|Toe/)) return outBelow ? "Feet are out of frame — step back or tilt the camera down" : "Feet not visible — clear the floor around your feet";
  if (has(/Knee|Hip/)) return "Legs or hips are hidden — make sure nothing blocks them";
  if (has(/Wrist|Elbow/)) return "Arms not visible — keep your hands in frame";
  return "Upper body not visible — step back so your head and shoulders fit";
}

function medfilt5(a: Float64Array): Float64Array {
  const out = new Float64Array(a.length);
  for (let i = 0; i < a.length; i++) {
    const w: number[] = [];
    for (let k = Math.max(0, i - 2); k <= Math.min(a.length - 1, i + 2); k++) if (Number.isFinite(a[k])) w.push(a[k]);
    w.sort((x, y) => x - y);
    out[i] = w.length ? w[Math.floor(w.length / 2)] : NaN;
  }
  return out;
}

/** Movement signal over the rep, resampled to 40 points and scaled 0..1 (for the rep chart). */
function trace(sig: number[]): number[] {
  const f = sig.filter(Number.isFinite);
  if (f.length < 3) return [];
  const lo = Math.min(...f), hi = Math.max(...f);
  const out: number[] = [];
  for (let i = 0; i < 40; i++) {
    const v = sig[Math.round((i * (sig.length - 1)) / 39)];
    out.push(Number.isFinite(v) && hi > lo ? (v - lo) / (hi - lo) : NaN);
  }
  return out;
}

export class LiveSession {
  readonly ex: Exercise;
  private filt = new OneEuro(30);
  private lastT = NaN;
  private t0 = NaN;
  private frameI = 0;
  private xy: Float64Array | null = null;
  private score: Float64Array | null = null;
  private w = 1;
  private h = 1;
  private sideEma = 0;
  private facingEma = 0;
  private viewEma = NaN;
  private stage: Stage = "searching";
  private calibFrames: { t: number; xy: Float64Array; score: Float64Array; m: M }[] = [];
  private basis: Basis | null = null;
  private lockedView: View = "side";
  private viewMismatchS = 0;
  private detector: OnlineRepDetector | null = null;
  private buf: Frame[] = [];
  private reps: RepResult[] = [];
  private alerts: Alert[] = [];
  private streak: Record<string, number> = {};
  private cueTimers: Record<string, number> = {};
  private feedback: { cue: Cue; until: number } | null = null;
  private tracking = { ok: false, reason: "No one in view — step into the frame" as string | undefined, quality: 0 };
  private m: M | null = null;
  private holdS = 0;
  private holdBlockStart = NaN;
  private fpsEma = 0;
  private notice = "";
  private pending: { start: number; bottom: number; end: number; due: number } | null = null;
  private use: Uint8Array | null = null;
  private kp: Float32Array | undefined;
  private reader: RepReader | null = null;
  private frameSide: Side = "L";
  private lostS = 0;
  private scaleEma = NaN;

  readonly strict: boolean;
  private shapes = new Map<number, Traj>(); // rep index -> trajectory for DTW
  private has3d = false;
  private shapeStreak = 0;

  /** Consecutive reps a change must persist before it raises an alert (evaluation knob). */
  private readonly persist: number;

  constructor(ex: Exercise, opts: { strict?: boolean; persist?: number } = {}) {
    this.ex = ex;
    this.strict = opts.strict ?? true;
    this.persist = opts.persist ?? 2;
  }

  /** Attach the learned model (called once it has loaded; reps before that get no read). */
  setReader(r: RepReader | null): void {
    this.reader = r;
  }

  /** Feed one camera frame. tMs = frame timestamp, lms = MediaPipe pose landmarks or null. */
  push(tMs: number, lms: Landmark[] | null, w: number, h: number, world?: W3[] | null): void {
    const t = tMs / 1000;
    const dt = Number.isFinite(this.lastT) ? Math.max(1e-3, t - this.lastT) : 1 / 30;
    if (Number.isFinite(this.lastT)) this.fpsEma = this.fpsEma ? 0.9 * this.fpsEma + 0.1 / dt : 1 / dt;
    this.lastT = t;
    if (!Number.isFinite(this.t0)) this.t0 = t;
    this.w = w;
    this.h = h;

    if (!lms || lms.length < 33) {
      this.kp = undefined;
      this.xy = this.score = null;
      this.filt.reset();
      this.setLost("No one in view — step into the frame");
      this.afterFrame(t, dt, null);
      return;
    }
    this.kp = Float32Array.from(ML_JOINTS.flatMap((j) => [lms[j].x * w, lms[j].y * h]));
    const raw = mediapipeToHalpe(lms, w, h);
    this.xy = this.filt.step(raw.xy, dt);
    this.score = raw.score;
    this.updateOrientation(lms, this.xy);

    const view = this.basis ? this.lockedView : viewOf(this.viewEma);
    const xy = this.xy;
    const use = new Uint8Array(26);
    for (let k = 0; k < 26; k++) {
      const x = xy[2 * k], y = xy[2 * k + 1];
      use[k] = raw.score[k] >= VIS && x > -MARGIN * w && x < (1 + MARGIN) * w && y > -MARGIN * h && y < (1 + MARGIN) * h ? 1 : 0;
    }
    this.use = use;
    // use the nearer side; if its points are hidden this frame, the other side stands in
    const missingFor = (s: Side) => this.ex.required(s, view).filter((n) => !use[KP[n]]);
    let side = this.side;
    let missing = missingFor(side);
    if (missing.length && view !== "front") {
      const other: Side = side === "L" ? "R" : "L";
      const alt = missingFor(other);
      if (alt.length < missing.length) {
        side = other;
        missing = alt;
      }
    }
    this.frameSide = side;
    const req = this.ex.required(side, view);
    const quality = req.reduce((a, n) => a + raw.score[KP[n]], 0) / req.length;
    this.lostS = missing.length ? this.lostS + dt : 0;
    if (!this.ex.views.includes(viewOf(this.viewEma)) && !this.basis) {
      this.setLost(`Turn side-on to the camera — the ${this.ex.name.toLowerCase()} is coached from the side`, quality);
    } else if (missing.length && (this.lostS > GRACE_S || !this.tracking.ok)) {
      const outBelow = missing.some((n) => xy[2 * KP[n] + 1] > h * 0.97);
      this.setLost(partReason(missing, outBelow), quality);
    } else {
      this.tracking = { ok: true, reason: undefined, quality };
    }

    const basis = this.basis ? { ...this.basis, side } : this.provisionalBasis();
    const m = basis ? extend({ ...measure(xy, basis, raw.score), ...measure3d(this.tracking.ok ? world : null) }) : null;
    if (m && Number.isFinite(m.knee3L)) this.has3d = true;
    this.m = this.tracking.ok ? m : null;
    this.afterFrame(t, dt, m);
  }

  private setLost(reason: string, quality = 0) {
    this.tracking = { ok: false, reason, quality };
  }

  get side(): Side {
    return this.sideEma >= 0 ? "L" : "R";
  }

  private updateOrientation(lms: Landmark[], xy: Float64Array) {
    // nearer side: MediaPipe z is smaller for points closer to the camera
    const z = (i: number) => lms[i].z ?? 0;
    const dz = (z(12) + z(24) + z(26) - z(11) - z(23) - z(25)) / 3; // R - L
    const dv = ((lms[11].visibility ?? 0) + (lms[23].visibility ?? 0) + (lms[25].visibility ?? 0) -
      (lms[12].visibility ?? 0) - (lms[24].visibility ?? 0) - (lms[26].visibility ?? 0)) / 3; // L - R
    const vote = Math.tanh(4 * dz) + Math.tanh(3 * dv);
    // hysteresis: only flip on a sustained, clear vote
    this.sideEma = this.basis ? 0.98 * this.sideEma + 0.02 * vote : 0.85 * this.sideEma + 0.15 * vote;
    // facing: the nose points where the lifter faces
    const nose = xy[2 * KP.Nose];
    const ears = 0.5 * (xy[2 * KP.LEar] + xy[2 * KP.REar]);
    const toes = 0.5 * (xy[2 * KP.LBigToe] + xy[2 * KP.RBigToe]) - 0.5 * (xy[2 * KP.LHeel] + xy[2 * KP.RHeel]);
    const f = (Number.isFinite(nose - ears) ? Math.sign(nose - ears) : 0) + (Number.isFinite(toes) ? Math.sign(toes) : 0);
    this.facingEma = 0.9 * this.facingEma + 0.1 * f;
    const r = viewRatio(xy);
    if (Number.isFinite(r)) this.viewEma = Number.isFinite(this.viewEma) ? 0.9 * this.viewEma + 0.1 * r : r;
  }

  private provisionalBasis(): Basis | null {
    if (!this.xy || !this.score) return null;
    // smoothed across frames: a per-frame body size jitters with keypoint noise, which
    // would make the stillness test for calibration fail on a perfectly still person
    const fs = frameScale(this.xy, this.score);
    if (Number.isFinite(fs)) this.scaleEma = Number.isFinite(this.scaleEma) ? 0.92 * this.scaleEma + 0.08 * fs : fs;
    const scale = this.scaleEma;
    if (!Number.isFinite(scale)) return null;
    return { side: this.frameSide, facing: this.facingEma >= 0 ? 1 : -1, scale, base: { footRiseL: 0, footRiseR: 0, hipY: 0, tilt: 0 } };
  }

  private afterFrame(t: number, dt: number, m: M | null) {
    if (this.stage !== "active") return this.calibrate(t, m);
    const ok = this.tracking.ok && m !== null;
    // camera moved or the lifter turned: recalibrate rather than mis-measure
    const v = viewOf(this.viewEma);
    const compatible = v === this.lockedView || (v !== "front" && this.lockedView !== "front");
    this.viewMismatchS = this.tracking.ok && !compatible ? this.viewMismatchS + dt : 0;
    if (this.viewMismatchS > 2) {
      this.notice = "Camera angle changed — recalibrating";
      this.resetCalibration();
      return;
    }
    const i = this.frameI++;
    const sig = ok ? this.ex.signal(m!, this.lockedView) : NaN;
    const frame: Frame = { i, t, ok, sig, m: m ?? {}, reason: this.tracking.reason, use: this.use ?? new Uint8Array(26), side: this.frameSide, kp: this.kp };
    this.buf.push(frame);
    while (this.buf.length && t - this.buf[0].t > BUFFER_S) this.buf.shift();

    if (this.ex.kind === "hold") return this.stepHold(t, dt, frame);
    const rep = this.detector!.step(sig);
    if (ok) this.updateCues(dt, m!, this.detector!.phase);
    else this.cueTimers = {};
    if (this.pending && (t >= this.pending.due || this.detector!.phase === "down")) {
      this.finishRep(this.pending.start, this.pending.bottom, this.pending.end, i, t);
      this.pending = null;
    }
    if (rep) this.pending = { start: rep.start, bottom: rep.bottom, end: rep.end, due: t + SETTLE_S };
  }

  private calibrate(t: number, m: M | null) {
    if (!this.tracking.ok || !m || !this.xy || !this.score) {
      this.calibFrames = [];
      this.stage = "searching";
      return;
    }
    const v = viewOf(this.viewEma);
    if (!this.ex.atStart(m, v)) {
      this.calibFrames = [];
      this.stage = "calibrating";
      return;
    }
    this.stage = "calibrating";
    this.calibFrames.push({ t, xy: Float64Array.from(this.xy), score: Float64Array.from(this.score), m });
    const sig = this.calibFrames.map((f) => this.ex.signal(f.m, v));
    if (Math.max(...sig) - Math.min(...sig) > this.ex.stillTol(v)) {
      this.calibFrames = this.calibFrames.slice(-3); // moved: restart the still window
      return;
    }
    if (t - this.calibFrames[0].t < CALIB_S) return;
    const F = this.calibFrames;
    const side = this.side;
    const scale = nanmedian(F.map((f) => frameScale(f.xy, f.score)));
    this.basis = {
      side,
      facing: this.facingEma >= 0 ? 1 : -1,
      scale,
      base: {
        footRiseL: nanmedian(F.map((f) => footRise(f.xy, "L"))) || 0,
        footRiseR: nanmedian(F.map((f) => footRise(f.xy, "R"))) || 0,
        hipY: nanmedian(F.map((f) => f.xy[2 * KP.Hip + 1])),
        tilt: nanmedian(F.map((f) => pelvicTilt(f.xy, 0))) || 0,
      },
    };
    this.lockedView = v;
    if (v === "oblique") {
      // prefer the 3D hip line (no body-shape assumption); the hip-width ratio assumes MediaPipe's
      // typical hip width and under-corrects narrower-hipped skeletons (~8° depth bias at 45°)
      const h3 = nanmedian(F.map((f) => f.m?.hcomp3 ?? NaN));
      this.basis.hcomp = Number.isFinite(h3) && h3 > 0.3 ? h3 : hcompFromRatio(this.viewEma);
    }
    this.detector = new OnlineRepDetector(30, this.ex.minAmp(v), 0.3);
    for (const f of F) this.detector.step(this.ex.signal(extend(measure(f.xy, this.basis, f.score)), v));
    this.frameI = F.length;
    this.stage = "active";
    this.notice = "";
    this.holdBlockStart = NaN;
  }

  private resetCalibration() {
    this.basis = null;
    this.detector = null;
    this.calibFrames = [];
    this.stage = "searching";
    this.buf = [];
    this.cueTimers = {};
  }

  private updateCues(dt: number, m: M, phase: "up" | "down") {
    for (const c of this.ex.cues) {
      if (!c.views.includes(this.lockedView)) continue;
      // never cue off a joint we can't actually see
      const seen = !this.use || c.joints(this.frameSide).every((j) => this.use![KP[j]] || j === "Neck" || j === "Hip");
      const on = seen && (() => {
        try {
          return c.when(m, phase);
        } catch {
          return false;
        }
      })();
      this.cueTimers[c.id] = on ? (this.cueTimers[c.id] ?? 0) + dt : 0;
    }
  }

  private repData(frames: Frame[], down_s: number, up_s: number, bottom: number, end: number): RepData {
    const keys = Object.keys(frames.find((f) => f.ok)?.m ?? {});
    const m: Record<string, Float64Array> = {};
    // 5-frame running median before any max/min: one noisy frame can't fake a deep rep
    // (inflating the score) or a sudden lean (deflating it)
    for (const k of keys) m[k] = medfilt5(Float64Array.from(frames, (f) => (f.ok ? f.m[k] : NaN)));
    const t0 = frames[0]?.t ?? 0;
    return {
      m, n: frames.length, bottom, end, down_s, up_s, view: this.lockedView,
      t: Float64Array.from(frames, (f) => f.t - t0), sig: medfilt5(Float64Array.from(frames, (f) => f.sig)),
    };
  }

  private evaluate(data: RepData, okFrac: number, frames: Frame[]): Pick<RepResult, "reliable" | "withheld" | "score" | "checks" | "drift" | "coverage" | "capped"> & { viewWeight?: number } {
    const reliable = okFrac >= RELIABLE_FRAC;
    if (!reliable) {
      const reasons = frames.filter((f) => !f.ok && f.reason).map((f) => f.reason!);
      const common = reasons.sort((a, b) => reasons.filter((r) => r === b).length - reasons.filter((r) => r === a).length)[0];
      return {
        reliable, score: null, checks: [], drift: {},
        withheld: `Not scored: tracked in only ${Math.round(okFrac * 100)}% of the rep${common ? ` (${common.toLowerCase()})` : ""}.`,
      };
    }
    const checks: Check[] = [];
    const repHas3d = data.m.knee3L?.some(Number.isFinite) ?? false;
    const active = this.ex.checks.filter((d) => !d.needs3d || repHas3d);
    for (const d of active) {
      if (!d.views.includes(this.lockedView)) {
        if (d.na) checks.push({ id: d.id, label: d.label, weight: d.weight, status: "na", display: d.na, target: "" });
        continue;
      }
      const needs = d.needs ? frames.filter((f) => f.ok) : [];
      if (d.needs && needs.length) {
        const seen = needs.filter((f) => d.needs!(f.side).every((n) => f.use[KP[n]])).length / needs.length;
        if (seen < NEED_FRAC) {
          const missing = d.needs(this.frameSide);
          checks.push({
            id: d.id, label: d.label, weight: d.weight, status: "na", target: "",
            display: `Skipped — couldn't see your ${partShort(missing)} clearly`,
          });
          continue;
        }
      }
      const e = withTolerance(this.strict ? STRICT_TOL : 1, () => d.evaluate(data));
      const measured = e.value === undefined || Number.isFinite(e.value);
      checks.push(measured
        ? { id: d.id, label: d.label, weight: d.weight, ...e }
        : { id: d.id, label: d.label, weight: d.weight, status: "na", display: "Not enough tracking to measure", target: e.target });
    }
    const viewWeight = active.filter((d) => d.views.includes(this.lockedView)).reduce((a, d) => a + d.weight, 0);
    const sc = scoreChecks(checks, viewWeight);
    const drift: Record<string, number> = {};
    for (const d of this.ex.drift) {
      if (!d.views.includes(this.lockedView)) continue;
      const c = checks.find((x) => x.id === (d.check ?? d.id));
      if (c && c.status === "na") continue; // don't track drift on something we couldn't see
      drift[d.id] = d.value(data);
    }
    const withheld = sc.score === null
      ? `Not scored: only ${Math.round(sc.coverage * 100)}% of this exercise's checks could be seen — get more of your body in frame.`
      : undefined;
    return { reliable, score: sc.score, coverage: sc.coverage, capped: sc.capped, withheld, checks, drift, viewWeight };
  }

  /** Movement shape for DTW: the rep signal plus the most telling posture channel, normalised. */
  private shapeOf(data: RepData): Traj {
    const amp = Math.max(1e-6, nanmax(data.sig) - nanmin(data.sig));
    const lo = nanmin(data.sig);
    const end = data.end + 1;
    const ch: Float64Array[] = [resample(Array.from(data.sig.subarray(0, end), (v) => (v - lo) / amp))];
    const post = this.lockedView === "front" ? data.m.kneeAnkleRatio : data.m.trunkLean ?? data.m.hipLine;
    if (post?.some(Number.isFinite)) {
      const scale = this.lockedView === "front" ? 1 : 45;
      ch.push(resample(Array.from(post.subarray(0, end), (v) => v / scale)));
    }
    return ch;
  }

  /** Strict form also means repeatable form: compare this rep's shape with your best rep so far. */
  private addConsistency(r: RepResult, data: RepData, viewWeight: number) {
    if (!r.reliable || this.ex.kind === "hold") return;
    const shape = this.shapeOf(data);
    this.shapes.set(r.index, shape);
    const prior = this.reps.filter((x) => x.reliable && x.score !== null && this.shapes.has(x.index));
    if (!prior.length) return;
    const ref = prior.reduce((b, x) => (x.score! > b.score! ? x : b));
    const d = dtw(shape, this.shapes.get(ref.index)!);
    const tol = this.strict ? STRICT_TOL : 1;
    const sub = rate(d, 0.03, 0.03 + 0.12 * tol);
    r.checks.push({
      id: "consistency", label: "Matches your best rep", weight: 10, value: d, sub, status: statusOf(sub),
      display: d < 0.03 ? `same movement as rep ${ref.index}` : `movement differs from rep ${ref.index} by ${Math.round(d * 100)}%`,
      target: "every rep moves like your best one",
      tip: `This rep moved differently from your best (rep ${ref.index}) — ${d > 0.08 ? "depth or torso path changed noticeably" : "small changes in depth or torso path"}. Repeat the rep that scored ${ref.score}.`,
    });
    const sc = scoreChecks(r.checks, viewWeight + 10);
    r.score = sc.score;
    r.coverage = sc.coverage;
    r.capped = sc.capped;
    r.drift.shape = d;
    // onset: the movement pattern itself changed, for 2 reps in a row
    this.shapeStreak = d >= 0.08 ? this.shapeStreak + 1 : 0;
    if (this.shapeStreak === this.persist && !this.alerts.some((a) => a.id === "shape")) {
      this.alerts.push({
        id: "shape", rep: r.index - this.persist + 1, title: "Movement pattern changed",
        detail: `Reps ${r.index - this.persist + 1}–${r.index} moved differently from your best rep (${ref.index}): shape distance ${Math.round(d * 100)}%.`,
      });
      r.fatigue.push("shape");
    }
  }

  /** Perfect = every measured check green, ≥ 90% of checks visible, score ≥ 93, no cap. */
  private markPerfect(r: RepResult) {
    const measured = r.checks.filter((c) => c.status !== "na" && c.weight > 0);
    r.perfect = r.reliable && r.score !== null && !r.capped && (r.coverage ?? 0) >= 0.9 &&
      measured.length > 0 && measured.every((c) => c.status === "good") && r.score >= 93;
  }

  /** Phase 4 estimate: share of the load demand at the hips vs knees at the bottom. */
  private addLoad(r: RepResult, data: RepData) {
    if (!this.ex.loadSplit || this.lockedView === "front" || !r.reliable) return;
    const h = data.m.hipShare;
    if (!h) return;
    const s = data.sig;
    const peak = nanmax(s), lo = nanmin(s);
    const vals: number[] = [];
    for (let i = 0; i < data.n; i++) if (s[i] >= lo + 0.8 * (peak - lo) && Number.isFinite(h[i])) vals.push(h[i]);
    if (vals.length) r.load = nanmedian(vals);
  }

  private finishRep(start: number, bottom: number, end: number, last: number, t: number) {
    const idx = (i: number) => this.buf.findIndex((f) => f.i === i);
    let a = idx(start), e = idx(end);
    const z = idx(last);
    if (a < 0 || e < 0) return;
    // refine the detector's threshold crossings to motion onset / offset
    const s = (k: number) => this.buf[k].sig;
    // motion onset/offset = where the signal leaves / returns to within 2% of the standing level
    const b = idx(bottom);
    let rest = s(a);
    for (let k = a; k >= 0 && this.buf[a].t - this.buf[k].t < 1; k--) if (Number.isFinite(s(k))) rest = Math.min(rest, s(k));
    const thr = rest + 0.02 * (s(b) - rest);
    while (a > 0 && this.buf[a].t - this.buf[a - 1].t < 0.2 && s(a - 1) > thr) a--;
    while (e < z && s(e) > thr) e++;
    const frames = this.buf.slice(a, z + 1); // through the settle window, for the lockout
    if (frames.length < 5) return;
    const bi = Math.max(0, idx(bottom) - a);
    const ei = e - a;
    const down_s = frames[bi].t - frames[0].t;
    const up_s = frames[ei].t - frames[bi].t;
    if (frames[ei].t - frames[0].t < 0.5) return;
    const core = frames.slice(0, ei + 1);
    const okFrac = core.filter((f) => f.ok).length / core.length;
    const data = this.repData(frames, down_s, up_s, bi, ei);
    const { viewWeight = 0, ...result } = this.evaluate(data, okFrac, core);
    const r: RepResult = {
      index: this.reps.length + 1, t0: frames[0].t - this.t0, t1: frames[ei].t - this.t0,
      down_s, up_s, fatigue: [], trace: trace(core.map((f) => f.sig)), ...result,
    };
    if (r.score !== null) this.addConsistency(r, data, viewWeight);
    this.addLoad(r, data);
    if (this.reader) r.ml = this.readRep(core, r.reliable);
    this.markPerfect(r);
    this.reps.push(r);
    this.trackDrift(r);
    this.feedbackFor(r, t);
  }

  private readRep(core: Frame[], reliable: boolean): MlRead | undefined {
    const seen = core.filter((f) => f.kp).length / core.length;
    if (seen < 0.8) return { mode: "skipped", note: "Not enough of the rep was tracked for the model" };
    // fill the odd untracked frame from its neighbour, as the training renders never drop frames
    let last: Float32Array | undefined = core.find((f) => f.kp)!.kp;
    const kp = core.map((f) => (last = f.kp ?? last)!);
    return this.reader!(kp, reliable);
  }

  private stepHold(t: number, dt: number, frame: Frame) {
    const inPos = frame.ok && this.ex.atStart(frame.m, this.lockedView);
    if (inPos) {
      this.holdS += dt;
      this.updateCues(dt, frame.m, "down");
      if (!Number.isFinite(this.holdBlockStart)) this.holdBlockStart = t;
    } else this.cueTimers = {};
    if (Number.isFinite(this.holdBlockStart) && t - this.holdBlockStart >= HOLD_BLOCK_S) {
      const frames = this.buf.filter((f) => f.t >= this.holdBlockStart && f.t <= t);
      const okFrac = frames.filter((f) => f.ok && this.ex.atStart(f.m, this.lockedView)).length / frames.length;
      this.holdBlockStart = t;
      const data = this.repData(frames, 0, 0, Math.floor(frames.length / 2), frames.length - 1);
      const { viewWeight: _vw, ...result } = this.evaluate(data, okFrac, frames);
      void _vw;
      const r: RepResult = {
        index: this.reps.length + 1, t0: frames[0].t - this.t0, t1: t - this.t0, down_s: 0, up_s: 0,
        fatigue: [], ...result,
      };
      this.markPerfect(r);
      if (okFrac < 0.3) this.holdBlockStart = NaN; // not holding: wait for the next plank
      else {
        this.reps.push(r);
        this.trackDrift(r);
        this.feedbackFor(r, t);
      }
    }
  }

  private trackDrift(r: RepResult) {
    if (!r.reliable) return;
    const good = this.reps.filter((x) => x.reliable);
    if (good.length <= 3) return;
    const first = good.slice(0, 3);
    for (const d of this.ex.drift) {
      if (!(d.id in r.drift)) continue;
      const base = nanmedian(first.map((x) => x.drift[d.id]));
      const now = r.drift[d.id];
      const w = d.worse(now, base);
      const over = Number.isFinite(w) && Number.isFinite(base) && base !== 0 ? w >= d.threshold : Number.isFinite(w) && w >= d.threshold;
      this.streak[d.id] = over ? (this.streak[d.id] ?? 0) + 1 : 0;
      if (over) r.fatigue.push(d.id);
      // onset = the first of `persist` (default 2) consecutive reps past the threshold
      if (this.streak[d.id] === this.persist && !this.alerts.some((a) => a.id === d.id)) {
        this.alerts.push({ id: d.id, rep: r.index - this.persist + 1, title: d.title, detail: d.detail(now, base) });
      }
    }
  }

  private feedbackFor(r: RepResult, t: number) {
    const label = this.ex.kind === "hold" ? `${Math.round(this.holdS)} s` : `Rep ${r.index}`;
    let cue: Cue;
    if (!r.reliable) cue = { id: "fb", text: `${label}: not scored — tracking was unclear`, severity: "tip", joints: [] };
    else {
      const issue = topIssue(r.checks);
      cue = issue
        ? { id: "fb", text: `${label} · ${r.score} — ${issue.tip}`, severity: issue.status === "fault" ? "warn" : "tip", joints: [] }
        : { id: "fb", text: `${label} · ${r.score} — great ${this.ex.kind === "hold" ? "hold" : "rep"}`, severity: "good", joints: [] };
    }
    this.feedback = { cue, until: t + FEEDBACK_S };
  }

  snapshot(): Snapshot {
    const view = this.basis ? this.lockedView : viewOf(this.viewEma);
    const v: View = Number.isFinite(this.viewEma) ? view : "side";
    const m = this.m;
    const live: LiveMetric[] = this.ex.live
      .filter((d) => d.views.includes(v))
      .map((d) => {
        const seen = !d.needs || (this.use !== null && d.needs(this.frameSide).every((n) => this.use![KP[n]]));
        const val = m && seen ? d.value(m) : NaN;
        if (this.stage !== "active") // not graded until calibrated: no red/green while you set up
          return { id: d.id, label: d.label, value: NaN, display: "after calibration", status: "na" as const, target: d.target, min: d.min, max: d.max, good: d.good };
        if (d.inRep && this.detector?.phase !== "down")
          return { id: d.id, label: d.label, value: NaN, display: "waiting for your rep", status: "na" as const, target: d.target, min: d.min, max: d.max, good: d.good };
        const fin = Number.isFinite(val);
        return {
          id: d.id, label: d.label, value: val, display: fin ? d.display(val) : m && !seen ? `${partShort(d.needs!(this.frameSide))} not in view` : "—",
          status: fin ? d.status(val) : "na", target: d.target, min: d.min, max: d.max, good: d.good,
        };
      });
    const cues: Cue[] = [];
    if (this.stage === "active" && this.tracking.ok) {
      for (const c of this.ex.cues)
        if (c.views.includes(v) && (this.cueTimers[c.id] ?? 0) > c.holdS)
          cues.push({ id: c.id, text: c.text, severity: c.severity, joints: c.joints(this.side) });
    }
    cues.sort((a, b) => (a.severity === "warn" ? -1 : 0) - (b.severity === "warn" ? -1 : 0));
    if (this.feedback && this.lastT <= this.feedback.until) cues.push(this.feedback.cue);
    const scored = this.reps.filter((r) => r.score !== null);
    const measured = this.ex.checks.filter((c) => c.views.includes(v) && c.weight > 0).map((c) => c.label.toLowerCase());
    const unmeasured = this.ex.checks.filter((c) => !c.views.includes(v) && c.na && c.weight > 0).map((c) => c.na);
    const viewName = v === "front" ? "Front view" : v === "oblique" ? "45° view" : "Side view";
    const calib = this.calibFrames.length ? Math.min(1, (this.lastT - this.calibFrames[0].t) / CALIB_S) : 0;
    // gentle hint (not a pause) when some checks can't see what they need
    let hint: string | undefined;
    if (this.tracking.ok && this.use) {
      const blind = this.ex.checks.filter((c) => c.views.includes(v) && c.weight > 0 && c.needs &&
        !c.needs(this.frameSide).every((n) => this.use![KP[n]]));
      if (blind.length) {
        const part = partShort(blind[0].needs!(this.frameSide));
        hint = `Can't see your ${part} — ${blind.map((c) => c.label.toLowerCase()).join(", ")} paused. ${part === "feet" ? "Step back or tilt the camera down to include them." : "Keep them in frame for these checks."}`;
      }
    }
    return {
      hint,
      stage: this.stage,
      instruction: this.notice || (this.stage === "active" ? (this.ex.kind === "hold" ? "Hold steady" : "Go — start your reps") : this.ex.start),
      tracking: { ...this.tracking },
      view: v,
      viewNote: `${viewName}: measuring ${measured.join(", ")}.${unmeasured.length ? " " + [...new Set(unmeasured)].join(" ") : ""}`,
      side: this.side,
      calib,
      phase: this.detector?.phase ?? "up",
      live,
      cues,
      reps: this.reps,
      setScore: scored.length ? Math.round(scored.reduce((s, r) => s + r.score!, 0) / scored.length) : null,
      ...this.streaks(),
      strict: this.strict,
      has3d: this.has3d,
      alerts: this.alerts,
      holdS: this.holdS,
      elapsedS: Number.isFinite(this.t0) ? this.lastT - this.t0 : 0,
      fps: this.fpsEma,
    };
  }

  get repCount(): number {
    return this.reps.length;
  }

  private streaks() {
    let streak = 0, best = 0, run = 0;
    for (const r of this.reps) {
      if (!r.reliable) continue; // an unseen rep doesn't break or extend a streak
      run = r.perfect ? run + 1 : 0;
      best = Math.max(best, run);
    }
    streak = run;
    return { perfect: this.reps.filter((r) => r.perfect).length, streak, bestStreak: best };
  }

  overlay(): Overlay {
    const bad = new Set<KpName>();
    const good = new Set<KpName>();
    if (this.stage === "active" && this.tracking.ok)
      for (const c of this.ex.cues)
        if (c.views.includes(this.lockedView) && (this.cueTimers[c.id] ?? 0) > c.holdS)
          for (const j of c.joints(this.side)) (c.severity === "good" ? good : bad).add(j);
    const labels: Overlay["labels"] = [];
    if (this.stage === "active" && this.tracking.ok && this.m)
      for (const d of this.ex.live) {
        if (!d.at || !d.views.includes(this.lockedView)) continue;
        if (d.inRep && this.detector?.phase !== "down") continue;
        if (d.needs && !(this.use && d.needs(this.frameSide).every((n) => this.use![KP[n]]))) continue;
        const v = d.value(this.m);
        if (!Number.isFinite(v)) continue;
        labels.push({ at: d.at(this.frameSide), text: `${d.label}: ${d.display(v)}`, status: d.target === "info" ? "na" : d.status(v) });
      }
    return { xy: this.xy, score: this.score, bad, good, ok: this.tracking.ok, w: this.w, h: this.h, labels };
  }
}
