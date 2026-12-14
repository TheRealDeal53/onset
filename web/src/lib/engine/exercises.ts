// Exercise library: what each movement measures, how it is graded, and what to say live.
// Thresholds are coaching heuristics stated in the UI next to every verdict; they are
// not injury-risk cut-offs and the app never presents them as such.

import { grade, rate, statusOf, type Check, type Status } from "./form";
import type { M, Side, View } from "./measures";
import type { KpName } from "./schema";
import { nanpercentile } from "./math";

/** The measurements of one rep (or hold block), frame by frame. */
export interface RepData {
  m: Record<string, Float64Array>;
  n: number;
  bottom: number; // frame index of the deepest point
  end: number; // frame index where the rep ends (later frames are the settle window)
  t: Float64Array; // seconds since the rep started
  sig: Float64Array; // the movement signal (grows into the working position)
  down_s: number; // time to the deepest point
  up_s: number; // time from the deepest point back to the start position
  view: View;
}

type Eval = Omit<Check, "id" | "label" | "weight">;

export interface CheckDef {
  id: string;
  label: string;
  weight: number;
  views: View[]; // where this check can be measured
  na: string; // shown when the view cannot measure it
  needs?: (s: Side) => KpName[]; // keypoints beyond the core set; skipped (not guessed) if hidden
  needs3d?: boolean; // uses MediaPipe world landmarks; left out entirely when they're unavailable
  evaluate(r: RepData): Eval;
}

export interface CueDef {
  id: string;
  text: string;
  severity: "good" | "tip" | "warn";
  joints: (s: Side) => KpName[];
  views: View[];
  /** Phase "down" = moving into / holding the working position. */
  when(m: M, phase: "up" | "down"): boolean;
  holdS: number; // must hold this long before it shows (stops flicker)
}

export interface LiveDef {
  id: string;
  label: string;
  views: View[];
  needs?: (s: Side) => KpName[];
  at?: (s: Side) => KpName; // draw this reading next to that joint on the video
  inRep?: boolean; // only meaningful mid-rep (e.g. depth); hidden while standing at the top
  value(m: M): number;
  display(v: number): string;
  status(v: number): Status;
  target: string;
  min: number;
  max: number;
  good: [number, number];
}

export interface DriftDef {
  id: string;
  check?: string; // the check whose visibility this depends on (default: same id)
  views: View[];
  value(r: RepData): number;
  /** Positive when the rep got worse by this much versus the baseline reps. */
  worse(now: number, base: number): number;
  threshold: number;
  title: string;
  detail(now: number, base: number): string;
}

export interface Exercise {
  id: string;
  name: string;
  kind: "reps" | "hold";
  blurb: string;
  views: View[]; // views the exercise can be coached from
  bestView: "side" | "front";
  setup: string[];
  start: string; // calibration instruction
  /** Core keypoints: without these nothing can be measured. Keep this minimal. */
  required(s: Side, v: View): KpName[];
  /** Grows as the lifter moves into the working position. */
  signal(m: M, v: View): number;
  minAmp(v: View): number;
  stillTol(v: View): number;
  atStart(m: M, v: View): boolean;
  checks: CheckDef[];
  cues: CueDef[];
  live: LiveDef[];
  drift: DriftDef[];
  loadSplit?: boolean; // show the hip/knee load-split estimate (side views, squat-like moves)
}

// ---------- helpers ----------
const ALL: View[] = ["side", "oblique", "front"];
const SAG: View[] = ["side", "oblique"];

const arr = (r: RepData, k: string) => r.m[k];
const max = (r: RepData, k: string) => nanpercentile(arr(r, k), 100);
const min = (r: RepData, k: string) => nanpercentile(arr(r, k), 0);
const pct = (r: RepData, k: string, q: number) => nanpercentile(arr(r, k), q);
/** Values in the bottom part of the rep: frames within `frac` of the deepest signal. */
function nearBottom(r: RepData, k: string, sig: string, frac = 0.8): Float64Array {
  const s = arr(r, sig);
  const peak = nanpercentile(s, 100);
  const lo = nanpercentile(s, 0);
  const out: number[] = [];
  for (let i = 0; i < r.n; i++) if (s[i] >= lo + frac * (peak - lo)) out.push(arr(r, k)[i]);
  return Float64Array.from(out);
}
/** Lowest value after the deepest point (the finish / lockout, incl. the settle window). */
function finish(r: RepData, k: string): number {
  return nanpercentile(arr(r, k).subarray(r.bottom), 0);
}
const d0 = (v: number) => `${Math.round(v)}°`;
const thighWords = (v: number) =>
  Math.abs(v) < 1.5 ? "thigh at parallel" : v > 0 ? `thigh ${d0(v)} below parallel` : `thigh ${d0(-v)} above parallel`;
const sideFull = (s: Side) => (s === "L" ? "L" : "R");

// ---- strict, continuous grading + specific wording ----
const rad = (d: number) => (d * Math.PI) / 180;
/** Rough real-world size of a thigh-angle shortfall (adult thigh ≈ 42 cm). Shown as "about". */
const cmThigh = (deg: number) => Math.max(1, Math.round(42 * Math.sin(rad(Math.abs(deg)))));
/** Body-scale units (trunk + thigh + shank ≈ 140 cm for an average adult) to rough cm. */
const cm = (f: number) => Math.max(1, Math.round(Math.abs(f) * 140));

/** Build a check result: continuous sub-score from ideal -> limit, status from the sub-score. */
// Tolerance: 1 = standard. Strict mode (the default) uses 0.6: the distance from "ideal" to
// "fault" shrinks by 40%, so only genuinely clean reps grade as good.
let TOL = 1;
export const STRICT_TOL = 0.6;
export function withTolerance<T>(k: number, fn: () => T): T {
  const prev = TOL;
  TOL = k;
  try {
    return fn();
  } finally {
    TOL = prev;
  }
}

function judge(v: number, ideal: number, limit: number, display: string, target: string, tip: string): Eval {
  const sub = rate(v, ideal, ideal + (limit - ideal) * TOL);
  return { value: v, sub, status: Number.isFinite(sub) ? statusOf(sub) : "na", display, target, tip };
}

/** Median value in the bottom zone of the rep (frames within 80% of the deepest signal). */
const atBottom = (r: RepData, k: string, sig: string) => nanpercentile(nearBottom(r, k, sig), 50);

/** Time spent within 5% of the deepest point (s): near zero means a bounce out of the bottom. */
function dwell(r: RepData): number {
  const b = r.bottom;
  let rest = Infinity;
  for (let i = 0; i <= b; i++) if (Number.isFinite(r.sig[i])) rest = Math.min(rest, r.sig[i]);
  const thr = rest + 0.95 * (r.sig[b] - rest);
  let a = b, e = b;
  while (a > 0 && r.sig[a - 1] >= thr) a--;
  while (e < r.end && r.sig[e + 1] >= thr) e++;
  return r.t[e] - r.t[a];
}

const control = (what: string): CheckDef => ({
  id: "control", label: "Control at the bottom", weight: 10, views: ALL, na: "",
  evaluate: (r) => {
    const v = dwell(r);
    return judge(v, 0.2, 0.05, `${v.toFixed(2)} s at the bottom`, "a controlled turnaround (≥ 0.2 s)",
      `You bounced out of the ${what} after ${v.toFixed(2)} s — own the bottom position for a split second before driving up.`);
  },
});

const knees3d = (label = "Knee tracking (3D estimate)"): CheckDef => ({
  id: "knees3d", label, weight: 10, views: ["side", "oblique"], na: "", needs3d: true,
  evaluate: (r) => {
    // median of the signed offset through the bottom half of the rep: knees cave under load
    // there, and monocular depth jitter averages out (a 90th percentile turned it into "valgus")
    const vL = nanpercentile(nearBottom(r, "valgus3L", "hipDrop", 0.5), 50);
    const vR = nanpercentile(nearBottom(r, "valgus3R", "hipDrop", 0.5), 50);
    const v = Math.max(vL, vR);
    const worse = vL > vR ? "left" : "right";
    // Cut-off from EC3D (real, labelled knees-in reps): chosen on 3 people and tested on the 4th,
    // it stays near 0.05 at every noise level tried (results/ec3d_eval*.md). Strict flags at 0.05.
    return judge(v, 0.03, 0.25, v < 0.03 ? "knees stayed in line" : `${worse} knee ~${Math.round(v * 42)} cm inside the hip–ankle line`,
      "knees track over the toes",
      `Your ${worse} knee drifted ~${Math.round(v * 42)} cm inward — push your knees out over your middle toes. (Estimated in 3D from a side view, so less exact than a front view.)`);
  },
});

const even3d: CheckDef = {
  id: "even3d", label: "Even left and right (3D estimate)", weight: 10, views: ALL, na: "", needs3d: true,
  evaluate: (r) => {
    const v = atBottom(r, "kneeSym3", "hipDrop");
    return judge(v, 5, 18, `knees ${d0(v)} apart in bend at the bottom`, "both knees bend the same",
      `One knee bent ${d0(v)} more than the other at the bottom — you're favouring one leg. Spread the load evenly.`);
  },
};


/** How much a value grew in the first half of the way up, versus at the bottom. */
function riseOnAscent(r: RepData, k: string): number {
  const a = arr(r, k);
  const b = r.bottom;
  const half = Math.max(b + 2, Math.floor(b + (r.end - b) / 2));
  const atB = nanpercentile(a.subarray(Math.max(0, b - 2), b + 3), 50);
  return nanpercentile(a.subarray(b, half + 1), 100) - atB;
}


function tempo(label: string, which: "down_s" | "up_s", ideal: number, limit: number, tip: (v: number) => string): CheckDef {
  return {
    id: "tempo", label, weight: 10, views: ALL, na: "",
    evaluate: (r) => {
      const v = r[which];
      return judge(v, ideal, limit, `${v.toFixed(1)} s`, `${ideal.toFixed(1)} s or slower`, tip(v));
    },
  };
}

const lockoutDrift = (id: string, key: string, label: string): DriftDef => ({
  id, views: ALL, value: (r) => r.up_s, threshold: 0.3,
  worse: (now, base) => (now - base) / base,
  title: "Slowing down",
  detail: (now, base) => `${label} takes ${Math.round((100 * (now - base)) / base)}% longer than your first reps (${base.toFixed(1)} → ${now.toFixed(1)} s) — a common fatigue sign.${key ? "" : ""}`,
});

// ---------- squat ----------
const squat: Exercise = {
  id: "squat",
  name: "Squat",
  loadSplit: true,
  kind: "reps",
  blurb: "Depth, torso angle, heels and knee tracking.",
  views: ALL,
  bestView: "side",
  setup: [
    "Side-on (or 45°) to check depth, torso and heels; facing the camera to check knees caving in.",
    "About 2–3 m away with the phone at hip height (a higher phone makes depth read shallow, most at 45°). Shoulders, hips and knees must be in frame; feet are optional (needed only for the heel check).",
  ],
  start: "Stand tall and still for a second",
  required: (s, v) => v === "front" ? ["LHip", "RHip", "LKnee", "RKnee"] : [`${s}Shoulder`, `${s}Hip`, `${s}Knee`],
  // reps come from how far the hips drop, which needs no feet and works from any angle
  signal: (m) => m.hipDrop,
  minAmp: () => 0.08,
  stillTol: () => 0.035,
  atStart: (m) => m.thighAngle < -55,
  checks: [
    {
      id: "depth", label: "Depth", weight: 30, views: SAG,
      na: "Film from the side to measure depth.",
      evaluate: (r) => {
        const v = max(r, "thighAngle");
        return judge(v, 0, -15, thighWords(v), "thigh at least parallel (hip crease level with the knee)",
          `You stopped ${d0(-v)} short of parallel — sit about ${cmThigh(v)} cm lower before standing up.`);
      },
    },
    {
      id: "torso", label: "Torso angle", weight: 15, views: SAG,
      na: "Film from the side to measure torso angle.",
      evaluate: (r) => {
        const v = max(r, "trunkLean");
        return judge(v, 38, 55, `torso leaned ${d0(v)} at the bottom`, "38° or less from vertical",
          `Your torso tipped to ${d0(v)} — keep it under 38°: brace hard, chest up, and let your knees travel forward so your hips sit down, not back. Extra lean shifts load toward the hips and lower back.`);
      },
    },
    {
      id: "sync", label: "Hips and chest rise together", weight: 15, views: SAG,
      na: "Film from the side to see how you stand up.",
      evaluate: (r) => {
        const v = Math.max(0, riseOnAscent(r, "trunkLean"));
        return judge(v, 3, 13, v < 2 ? "chest and hips rose together" : `torso tipped ${d0(v)} further forward coming up`,
          "torso angle holds steady out of the bottom",
          `Your hips shot up first — your torso tipped ${d0(v)} further forward as you stood. Drive your chest up as hard as your hips; think "shoulders up first".`);
      },
    },
    {
      id: "heels", label: "Heels", weight: 15, views: SAG, needs: (s) => [`${s}Ankle`, `${s}Heel`, `${s}BigToe`],
      na: "Film from the side to see heel lift.",
      evaluate: (r) => {
        // at the bottom, where heels actually come up; 3° is the foot keypoints' noise floor
        const v = Math.max(0, atBottom(r, "heelRise", "hipDrop"));
        return judge(v, 3, 11, v < 3 ? "heels stayed down" : `heel lifted ${d0(v)}`, "whole foot flat",
          `Your heels came up ${d0(v)} — keep your whole foot planted and your weight over mid-foot${v > 6 ? ". If your ankles are stiff, widen your stance a little or put small plates under your heels" : ""}.`);
      },
    },
    {
      id: "balance", label: "Balance over mid-foot", weight: 10, views: SAG, needs: (s) => [`${s}Heel`, `${s}BigToe`],
      na: "Film from the side to check balance.",
      evaluate: (r) => {
        const v = atBottom(r, "balance", "hipDrop");
        const where = v > 0 ? "ahead of" : "behind";
        return judge(Math.abs(v), 0.08, 0.18, `shoulders ~${cm(v)} cm ${where} mid-foot at the bottom`,
          "shoulders roughly over the middle of the foot",
          v > 0
            ? `At the bottom your shoulders were ~${cm(v)} cm in front of your mid-foot — your weight is drifting onto your toes. Sit down between your heels and keep your chest up.`
            : `At the bottom your shoulders were ~${cm(v)} cm behind your mid-foot — you're sitting back onto your heels. Let your knees come forward so you stay balanced.`);
      },
    },
    {
      id: "knees", label: "Knee tracking", weight: 25, views: ["front"], needs: () => ["LKnee", "RKnee", "LAnkle", "RAnkle"],
      na: "Face the camera to check knees caving in.",
      evaluate: (r) => {
        const v = nanpercentile(nearBottom(r, "kneeAnkleRatio", "hipDrop", 0.5), 10);
        const inL = pct(r, "kneeInL", 90), inR = pct(r, "kneeInR", 90);
        const worse = inL > inR ? "left" : "right";
        return judge(v, 0.92, 0.65, `knees ${Math.round(v * 100)}% of foot width apart`, "knees over the toes (≥ 92% of foot width)",
          `Your knees caved to ${Math.round(v * 100)}% of foot width${Math.abs(inL - inR) > 0.02 ? `, ${worse} knee more` : ""} — push them out over your middle toes all the way down and up.`);
      },
    },
    {
      id: "shift", label: "Weight balance", weight: 10, views: ["front"], needs: () => ["LAnkle", "RAnkle"],
      na: "Face the camera to check side-to-side shift.",
      evaluate: (r) => {
        const s = atBottom(r, "hipShift", "hipDrop");
        const dir = s > 0 ? "left" : "right";
        return judge(Math.abs(s), 0.015, 0.07, Math.abs(s) < 0.01 ? "centred" : `hips ~${cm(s)} cm toward your ${dir}`,
          "hips centred between the feet",
          `Your hips shifted ~${cm(s)} cm toward your ${dir} at the bottom — push evenly through both feet.`);
      },
    },
    {
      id: "pelvis", label: "Level hips", weight: 10, views: ["front"],
      na: "Face the camera to check hip tilt.",
      evaluate: (r) => {
        // Signed median over the bottom of the rep, where a real tilt under load shows. A high
        // percentile of the unsigned tilt mostly measures hip-keypoint jitter (~4° from 2 px).
        const v = Math.abs(atBottom(r, "pelvicTiltS", "hipDrop"));
        return judge(v, 2, 9, `hips tilted ${d0(v)}`, "hips level", `Your hips tilted ${d0(v)} — keep both sides level; one side is taking more load.`);
      },
    },
    {
      id: "lockout", label: "Full stand", weight: 10, views: SAG, needs: (s) => [`${s}Ankle`],
      na: "",
      evaluate: (r) => {
        const v = finish(r, "kneeFlex");
        return judge(v, 6, 25, `knees ${d0(v)} from straight at the top`, "knees and hips fully straight at the top",
          `You stopped ${d0(v)} short of standing tall — finish every rep with knees and hips straight and glutes squeezed.`);
      },
    },
    control("squat"),
    knees3d(),
    even3d,
    tempo("Controlled descent", "down_s", 0.9, 0.35, (v) => `You dropped in ${v.toFixed(1)} s — take about 2 s on the way down to stay in control.`),
  ],
  cues: [
    {
      id: "chest", text: "Chest up", severity: "warn", views: SAG, holdS: 0.25,
      joints: (s) => ["Neck", `${s}Shoulder`, `${s}Hip`],
      when: (m, p) => p === "down" && m.trunkLean > 46,
    },
    {
      id: "heels", text: "Heels down", severity: "warn", views: SAG, holdS: 0.3,
      joints: (s) => [`${s}Heel`, `${s}Ankle`, `${s}BigToe`],
      when: (m) => m.heelRise > 8,
    },
    {
      id: "depth", text: "Good depth", severity: "good", views: SAG, holdS: 0,
      joints: (s) => [`${s}Hip`, `${s}Knee`],
      when: (m, p) => p === "down" && m.thighAngle >= 0,
    },
    {
      id: "knees", text: "Knees out", severity: "warn", views: ["front"], holdS: 0.2,
      joints: () => ["LKnee", "RKnee"],
      when: (m) => m.hipDrop > 0.08 && m.kneeAnkleRatio < 0.75,
    },
    {
      id: "shift", text: "Stay centred", severity: "tip", views: ["front"], holdS: 0.4,
      joints: () => ["Hip", "LHip", "RHip"],
      when: (m) => m.hipDrop > 0.08 && Math.abs(m.hipShift) > 0.06,
    },
  ],
  live: [
    {
      at: (s) => `${s}Knee`, inRep: true, id: "depth", label: "Depth", views: SAG, value: (m) => m.thighAngle,
      display: (v) => thighWords(v).replace("thigh ", ""),
      status: (v) => grade(v, 0, -8, true), target: "parallel or below", min: -80, max: 30, good: [0, 30],
    },
    {
      at: () => "Neck", id: "torso", label: "Torso lean", views: SAG, value: (m) => m.trunkLean, display: d0,
      status: (v) => grade(v, 38, 48), target: "≤ 38°", min: 0, max: 80, good: [0, 38],
    },
    {
      needs: (s) => [`${s}Ankle`, `${s}Heel`, `${s}BigToe`], at: (s) => `${s}Heel`, id: "heels", label: "Heel lift", views: SAG, value: (m) => Math.max(0, m.heelRise), display: d0,
      status: (v) => grade(v, 4, 8), target: "flat", min: 0, max: 20, good: [0, 4],
    },
    {
      needs: (s) => [`${s}Ankle`], id: "knee", label: "Knee bend", views: SAG, value: (m) => m.kneeFlex, display: d0,
      status: () => "good", target: "info", min: 0, max: 150, good: [0, 150],
    },
    {
      needs: () => ["LAnkle", "RAnkle"], at: () => "LKnee", id: "knees", label: "Knee width", views: ["front"], value: (m) => 100 * m.kneeAnkleRatio,
      display: (v) => `${Math.round(v)}% of feet`, status: (v) => grade(v, 90, 75, true),
      target: "≥ 90%", min: 40, max: 140, good: [90, 140],
    },
    {
      needs: () => ["LAnkle", "RAnkle"], at: () => "Hip", id: "shift", label: "Side shift", views: ["front"], value: (m) => 100 * m.hipShift,
      display: (v) => `${Math.abs(v).toFixed(0)}% ${v > 0 ? "L" : "R"}`,
      status: (v) => grade(Math.abs(v), 3, 6), target: "centred", min: -12, max: 12, good: [-3, 3],
    },
  ],
  drift: [
    {
      id: "depth", views: SAG, value: (r) => max(r, "thighAngle"), threshold: 8,
      worse: (now, base) => base - now, title: "Depth dropping",
      detail: (now, base) => `Thigh angle at the bottom is ${d0(base - now)} higher than your first reps (${d0(base)} → ${d0(now)} vs parallel).`,
    },
    {
      id: "torso", views: SAG, value: (r) => max(r, "trunkLean"), threshold: 8,
      worse: (now, base) => now - base, title: "Load shifting toward hips and lower back",
      detail: (now, base) => `Forward lean grew ${d0(now - base)} since your first reps (${d0(base)} → ${d0(now)}).`,
    },
    {
      id: "knees", views: ["front"], value: (r) => nanpercentile(nearBottom(r, "kneeAnkleRatio", "hipDrop", 0.5), 10),
      threshold: 0.12, worse: (now, base) => base - now, title: "Knees starting to cave",
      detail: (now, base) => `Knee width at the bottom fell from ${Math.round(base * 100)}% to ${Math.round(now * 100)}% of foot width.`,
    },
    {
      id: "load", check: "balance", views: SAG, value: (r) => atBottom(r, "hipShare", "hipDrop"), threshold: 0.1,
      worse: (now, base) => now - base, title: "Load shifting toward the hips",
      detail: (now, base) => `Estimated hip share of the load rose from ${Math.round(base * 100)}% to ${Math.round(now * 100)}% (knees doing less) — usually from extra forward lean as you tire.`,
    },
    lockoutDrift("speed", "", "Standing up"),
  ],
};

// ---------- push-up ----------
const pushup: Exercise = {
  id: "pushup",
  name: "Push-up",
  kind: "reps",
  blurb: "Depth, body line and lockout.",
  views: SAG,
  bestView: "side",
  setup: ["Camera at floor level, side-on, whole body in frame from hands to feet."],
  start: "Hold the top of a push-up for a second",
  required: (s) => [`${s}Shoulder`, `${s}Elbow`, `${s}Wrist`, `${s}Hip`],
  signal: (m) => m.elbowFlex,
  minAmp: () => 30,
  stillTol: () => 12,
  atStart: (m) => m.elbowFlex < 40 && m.bodyIncline < 45,
  checks: [
    {
      id: "depth", label: "Depth", weight: 30, views: SAG, na: "",
      evaluate: (r) => {
        const v = max(r, "elbowFlex");
        return judge(v, 95, 60, `elbows bent ${d0(v)}`, "elbows to ~90° or deeper",
          `Your elbows only reached ${d0(v)} — lower until they hit about 90°, chest a fist's height from the floor.`);
      },
    },
    {
      id: "line", label: "Body line", weight: 25, views: SAG, na: "",
      evaluate: (r) => {
        const sag = pct(r, "hipLine", 90), pike = -pct(r, "hipLine", 10);
        const subS = rate(sag, 0.03, 0.1), subP = rate(pike, 0.05, 0.13);
        const sagging = subS <= subP;
        const v = sagging ? sag : pike;
        const e = judge(sagging ? sag : pike, sagging ? 0.03 : 0.05, sagging ? 0.1 : 0.13,
          v < 0.025 ? "straight" : `hips ~${cm(v)} cm ${sagging ? "below" : "above"} the shoulder–ankle line`,
          "one straight line from shoulders to ankles",
          sagging
            ? `Your hips sagged ~${cm(v)} cm below the line — squeeze your glutes and brace your abs like you're about to be punched.`
            : `Your hips piked ~${cm(v)} cm above the line — lower them until shoulders, hips and ankles line up.`);
        return e;
      },
    },
    {
      id: "sync", label: "Moves as one piece", weight: 15, views: SAG, na: "",
      evaluate: (r) => {
        const v = Math.max(0, riseOnAscent(r, "hipLine"));
        return judge(v, 0.015, 0.06, v < 0.01 ? "body rose as one piece" : `hips lagged ~${cm(v)} cm on the way up`,
          "chest and hips rise together",
          `Your hips lagged ~${cm(v)} cm behind your chest as you pushed up — lock your plank (abs + glutes) before you press.`);
      },
    },
    {
      id: "head", label: "Head position", weight: 10, views: SAG, needs: (s) => [`${s}Ear`],
      na: "",
      evaluate: (r) => {
        const v = pct(r, "headAngle", 90);
        return judge(v, 15, 40, `head ${d0(v)} out of line with the body`, "neck long, head in line with the body",
          `Your head was ${d0(v)} out of line — keep your neck long and look at the floor just ahead of your hands.`);
      },
    },
    {
      id: "lockout", label: "Lockout", weight: 10, views: SAG, na: "",
      evaluate: (r) => {
        const v = finish(r, "elbowFlex");
        return judge(v, 10, 35, `elbows ${d0(v)} from straight at the top`, "arms straight at the top",
          `You stopped ${d0(v)} short of straight arms — press all the way up every rep.`);
      },
    },
    control("push-up"),
    tempo("Controlled lowering", "down_s", 0.9, 0.35, (v) => `You dropped in ${v.toFixed(1)} s — lower under control, about 1–2 s.`),
  ],
  cues: [
    {
      id: "sag", text: "Hips up — brace", severity: "warn", views: SAG, holdS: 0.3,
      joints: (s) => [`${s}Hip`], when: (m) => m.hipLine > 0.09,
    },
    {
      id: "pike", text: "Hips down", severity: "warn", views: SAG, holdS: 0.3,
      joints: (s) => [`${s}Hip`], when: (m) => m.hipLine < -0.12,
    },
    {
      id: "depth", text: "Good depth", severity: "good", views: SAG, holdS: 0,
      joints: (s) => [`${s}Elbow`], when: (m, p) => p === "down" && m.elbowFlex >= 85,
    },
  ],
  live: [
    {
      at: (s) => `${s}Elbow`, inRep: true, id: "elbow", label: "Elbow bend", views: SAG, value: (m) => m.elbowFlex, display: d0,
      status: (v) => (v >= 85 ? "good" : "warn"), target: "≥ 90° at bottom", min: 0, max: 140, good: [85, 140],
    },
    {
      at: (s) => `${s}Hip`, id: "line", label: "Hip line", views: SAG, value: (m) => 100 * m.hipLine,
      display: (v) => (Math.abs(v) < 3 ? "straight" : `${Math.abs(v).toFixed(0)}% ${v > 0 ? "sag" : "pike"}`),
      status: (v) => (v > 0 ? grade(v, 5, 9) : grade(-v, 8, 12)), target: "straight", min: -20, max: 20, good: [-8, 5],
    },
  ],
  drift: [
    {
      id: "depth", views: SAG, value: (r) => max(r, "elbowFlex"), threshold: 12,
      worse: (now, base) => base - now, title: "Reps getting shallower",
      detail: (now, base) => `Elbow bend at the bottom fell from ${d0(base)} to ${d0(now)}.`,
    },
    {
      id: "line", views: SAG, value: (r) => pct(r, "hipLine", 90), threshold: 0.04,
      worse: (now, base) => now - base, title: "Hips starting to sag",
      detail: (now, base) => `Hip sag grew from ${Math.round(base * 100)}% to ${Math.round(now * 100)}% of body length — load shifting onto the lower back.`,
    },
    lockoutDrift("speed", "", "Pressing up"),
  ],
};

// ---------- lunge / split squat ----------
const lunge: Exercise = {
  id: "lunge",
  name: "Lunge / split squat",
  loadSplit: true,
  kind: "reps",
  blurb: "Front and back knee depth, torso and knee tracking.",
  views: ALL,
  bestView: "side",
  setup: [
    "Side-on to check depth and torso; facing the camera to check knee tracking and hip drop.",
    "Whole body in frame. Stay in one stance — reps are counted by the down-up motion.",
  ],
  start: "Get into your split stance, stand tall and hold still",
  required: (s, v) => v === "front" ? ["LHip", "RHip", "LKnee", "RKnee"] : [`${s}Shoulder`, `${s}Hip`, `${s}Knee`],
  signal: (m) => m.hipDrop,
  minAmp: () => 0.06,
  stillTol: () => 0.035,
  atStart: () => true,
  checks: [
    {
      id: "front", label: "Front knee depth", weight: 25, views: SAG, needs: () => ["LKnee", "RKnee", "LAnkle", "RAnkle"],
      na: "Film from the side to measure depth.",
      evaluate: (r) => {
        const v = max(r, "kneeMax");
        return judge(v, 90, 60, `front knee bent ${d0(v)}`, "front knee ~90°",
          `Your front knee only bent to ${d0(v)} — drop ${d0(90 - v)} more, until the front thigh is about parallel.`);
      },
    },
    {
      id: "back", label: "Back knee depth", weight: 15, views: SAG, needs: () => ["LKnee", "RKnee", "LAnkle", "RAnkle"],
      na: "Film from the side to measure depth.",
      evaluate: (r) => {
        const v = arr(r, "kneeMin")[r.bottom];
        return judge(v, 80, 40, `back knee bent ${d0(v)}`, "back knee drops close to the floor",
          `Your back knee bent only ${d0(v)} — let it drop straight down toward the floor.`);
      },
    },
    {
      id: "torso", label: "Torso upright", weight: 20, views: SAG,
      na: "Film from the side to measure torso angle.",
      evaluate: (r) => {
        const v = Math.abs(max(r, "trunkLean"));
        return judge(v, 12, 30, `torso leaned ${d0(v)}`, "12° or less",
          `Your torso leaned ${d0(v)} — stay tall with shoulders stacked over hips; the front leg should do the work.`);
      },
    },
    {
      id: "knee", label: "Knee tracking", weight: 25, views: ["front"], needs: () => ["LAnkle", "RAnkle"],
      na: "Face the camera to check knee tracking.",
      evaluate: (r) => {
        const v = Math.max(pct(r, "kneeInL", 90), pct(r, "kneeInR", 90));
        return judge(v, 0.01, 0.08, v < 0.01 ? "knee over foot" : `knee ~${cm(v)} cm inside the foot`, "knee tracks over the middle toes",
          `Your front knee collapsed ~${cm(v)} cm inward — keep it pointing over your middle toes.`);
      },
    },
    {
      id: "hips", label: "Level hips", weight: 15, views: ["front"],
      na: "Face the camera to check hip drop.",
      evaluate: (r) => {
        const v = Math.max(pct(r, "pelvicTilt", 90), pct(r, "trunkSide", 90));
        return judge(v, 3, 12, `hips/torso tilted ${d0(v)}`, "hips level, torso vertical",
          `Your hips/torso tilted ${d0(v)} — brace your core and keep your hips level.`);
      },
    },
    control("lunge"),
    knees3d("Front knee tracking (3D estimate)"),
    tempo("Controlled descent", "down_s", 1.0, 0.4, (v) => `You dropped in ${v.toFixed(1)} s — lower under control, about 2 s.`),
  ],
  cues: [
    {
      id: "torso", text: "Stay tall", severity: "warn", views: SAG, holdS: 0.3,
      joints: (s) => ["Neck", `${s}Hip`], when: (m, p) => p === "down" && Math.abs(m.trunkLean) > 30,
    },
    {
      id: "knee", text: "Knee over toes", severity: "warn", views: ["front"], holdS: 0.25,
      joints: () => ["LKnee", "RKnee"], when: (m) => m.hipDrop > 0.06 && Math.max(m.kneeInL, m.kneeInR) > 0.06,
    },
    {
      id: "depth", text: "Good depth", severity: "good", views: SAG, holdS: 0,
      joints: () => ["LKnee", "RKnee"], when: (m, p) => p === "down" && Math.max(m.kneeFlexL, m.kneeFlexR) >= 80,
    },
  ],
  live: [
    {
      needs: () => ["LAnkle", "RAnkle"], at: (s) => `${s}Knee`, inRep: true, id: "front", label: "Front knee", views: SAG, value: (m) => Math.max(m.kneeFlexL, m.kneeFlexR), display: d0,
      status: (v) => (v >= 80 ? "good" : "warn"), target: "~90° at bottom", min: 0, max: 130, good: [80, 130],
    },
    {
      at: () => "Neck", id: "torso", label: "Torso lean", views: SAG, value: (m) => Math.abs(m.trunkLean), display: d0,
      status: (v) => grade(v, 20, 30), target: "≤ 20°", min: 0, max: 60, good: [0, 20],
    },
    {
      needs: () => ["LAnkle", "RAnkle"], at: () => "LKnee", id: "knee", label: "Knee inside foot", views: ["front"], value: (m) => 100 * Math.max(0, m.kneeInL, m.kneeInR),
      display: (v) => `${v.toFixed(0)}%`, status: (v) => grade(v, 3, 6), target: "≤ 3%", min: 0, max: 15, good: [0, 3],
    },
    {
      at: () => "Hip", id: "hips", label: "Hip tilt", views: ["front"], value: (m) => m.pelvicTilt, display: d0,
      status: (v) => grade(v, 5, 10), target: "≤ 5°", min: 0, max: 20, good: [0, 5],
    },
  ],
  drift: [
    {
      id: "depth", check: "front", views: SAG, value: (r) => max(r, "kneeMax"), threshold: 12,
      worse: (now, base) => base - now, title: "Depth dropping",
      detail: (now, base) => `Front knee bend at the bottom fell from ${d0(base)} to ${d0(now)}.`,
    },
    {
      id: "torso", views: SAG, value: (r) => Math.abs(max(r, "trunkLean")), threshold: 8,
      worse: (now, base) => now - base, title: "Torso tipping forward",
      detail: (now, base) => `Forward lean grew from ${d0(base)} to ${d0(now)}.`,
    },
    lockoutDrift("speed", "", "Driving up"),
  ],
};

// ---------- hip hinge ----------
const hinge: Exercise = {
  id: "hinge",
  name: "Hip hinge / RDL",
  loadSplit: true,
  kind: "reps",
  blurb: "Hip hinge vs squatting, weight path and lockout.",
  views: SAG,
  bestView: "side",
  setup: ["Side-on, whole body in frame. Works with a bar, dumbbells or bodyweight."],
  start: "Stand tall and still for a second",
  required: (s) => [`${s}Shoulder`, `${s}Hip`, `${s}Knee`],
  signal: (m) => m.hipFlex,
  minAmp: () => 30,
  stillTol: () => 10,
  atStart: (m) => m.hipFlex < 25,
  checks: [
    {
      id: "hinge", label: "Hip hinge", weight: 25, views: SAG, na: "",
      evaluate: (r) => {
        const v = max(r, "hipFlex");
        return judge(v, 75, 35, `hips flexed ${d0(v)}`, "hips flexed 75° or more",
          `You hinged only ${d0(v)} — push your hips back further, as if closing a car door with your butt.`);
      },
    },
    {
      id: "knees", label: "Soft knees", weight: 20, views: SAG, needs: (s) => [`${s}Ankle`], na: "",
      evaluate: (r) => {
        const v = arr(r, "kneeFlex")[r.bottom];
        return judge(v, 30, 65, `knees bent ${d0(v)} at the bottom`, "a soft bend, 30° or less",
          `Your knees bent ${d0(v)} — that's turning into a squat. Keep shins near vertical and send your hips back.`);
      },
    },
    {
      id: "path", label: "Weight close", weight: 20, views: SAG, needs: (s) => [`${s}Wrist`, `${s}Ankle`], na: "",
      evaluate: (r) => {
        const v = arr(r, "wristToAnkle")[r.bottom];
        return judge(Math.abs(v), 0.05, 0.16, `hands ~${cm(v)} cm ${v > 0 ? "ahead of" : "behind"} the ankle at the bottom`,
          "hands over mid-foot, close to the legs",
          `The weight drifted ~${cm(v)} cm away from your legs — keep it brushing your thighs and shins. Further away loads your lower back.`);
      },
    },
    {
      id: "lockout", label: "Lockout", weight: 15, views: SAG, na: "",
      evaluate: (r) => {
        const v = finish(r, "hipFlex");
        const back = Math.max(0, -pct(r, "trunkLean", 0));
        if (back > 5)
          return judge(back, 5, 15, `leaning back ${d0(back)} at the top`, "stand tall, no lean back",
            `You leaned back ${d0(back)} at the top — finish by squeezing your glutes, not arching your back.`);
        return judge(v, 8, 25, `hips ${d0(v)} from straight at the top`, "hips fully extended",
          `You stopped ${d0(v)} short of full hip extension — drive your hips forward and squeeze your glutes.`);
      },
    },
    {
      id: "head", label: "Neck neutral", weight: 10, views: SAG, needs: (s) => [`${s}Ear`], na: "",
      evaluate: (r) => {
        const v = pct(r, "headAngle", 90);
        return judge(v, 20, 45, `head ${d0(v)} out of line with the torso`, "neck in line with the back",
          `Your head was ${d0(v)} out of line — tuck your chin slightly and keep your gaze a few feet in front of you.`);
      },
    },
    {
      id: "spine", label: "Back rounding", weight: 0, views: [], na: "Not measured — the camera model has no points along the spine.",
      evaluate: () => ({ status: "na", display: "", target: "" }),
    },
    { ...even3d, evaluate: (r) => {
      const v = atBottom(r, "kneeSym3", "hipFlex");
      return judge(v, 5, 18, `knees ${d0(v)} apart in bend at the bottom`, "both knees bend the same",
        `One knee bent ${d0(v)} more than the other — keep your hips square and load both legs evenly.`);
    } },
    tempo("Controlled lowering", "down_s", 1.2, 0.5, (v) => `You lowered in ${v.toFixed(1)} s — slow down to feel the hamstrings stretch, about 2 s.`),
  ],
  cues: [
    {
      id: "hips", text: "Hips back", severity: "warn", views: SAG, holdS: 0.3,
      joints: (s) => [`${s}Knee`, `${s}Hip`], when: (m, p) => p === "down" && m.kneeFlex > 60,
    },
    {
      id: "close", text: "Keep it close", severity: "warn", views: SAG, holdS: 0.3,
      joints: (s) => [`${s}Wrist`], when: (m, p) => p === "down" && Math.abs(m.wristToAnkle) > 0.14,
    },
  ],
  live: [
    {
      at: (s) => `${s}Hip`, inRep: true, id: "hip", label: "Hip hinge", views: SAG, value: (m) => m.hipFlex, display: d0,
      status: (v) => (v >= 60 ? "good" : "warn"), target: "≥ 60° at bottom", min: 0, max: 130, good: [60, 130],
    },
    {
      needs: (s) => [`${s}Ankle`], at: (s) => `${s}Knee`, id: "knee", label: "Knee bend", views: SAG, value: (m) => m.kneeFlex, display: d0,
      status: (v) => grade(v, 40, 60), target: "≤ 40°", min: 0, max: 100, good: [0, 40],
    },
    {
      needs: (s) => [`${s}Wrist`, `${s}Ankle`], at: (s) => `${s}Wrist`, id: "path", label: "Hands from mid-foot", views: SAG, value: (m) => 100 * Math.abs(m.wristToAnkle),
      display: (v) => `${v.toFixed(0)}%`, status: (v) => grade(v, 8, 14), target: "≤ 8%", min: 0, max: 30, good: [0, 8],
    },
  ],
  drift: [
    {
      id: "knees", views: SAG, value: (r) => arr(r, "kneeFlex")[r.bottom], threshold: 12,
      worse: (now, base) => now - base, title: "Hinge turning into a squat",
      detail: (now, base) => `Knee bend at the bottom grew from ${d0(base)} to ${d0(now)}.`,
    },
    {
      id: "path", views: SAG, value: (r) => Math.abs(arr(r, "wristToAnkle")[r.bottom]), threshold: 0.05,
      worse: (now, base) => now - base, title: "Weight drifting forward",
      detail: (now, base) => `Hands moved from ${Math.round(base * 100)}% to ${Math.round(now * 100)}% of body size ahead of mid-foot — load shifting toward the lower back.`,
    },
    lockoutDrift("speed", "", "Standing up"),
  ],
};

// ---------- overhead press ----------
const press: Exercise = {
  id: "press",
  name: "Overhead press",
  kind: "reps",
  blurb: "Lockout, lean-back, stacking and arm symmetry.",
  views: ALL,
  bestView: "side",
  setup: [
    "Side-on to check lean-back and stacking; facing the camera to check that both arms press evenly.",
    "Whole body in frame, including your hands at the top.",
  ],
  start: "Hold the start position at your shoulders",
  required: (s, v) => v === "front"
    ? ["LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist", "LHip", "RHip"]
    : [`${s}Shoulder`, `${s}Elbow`, `${s}Wrist`, `${s}Hip`],
  signal: (m) => m.wristRise,
  minAmp: () => 0.15,
  stillTol: () => 0.05,
  atStart: (m) => m.wristRise < 0.2,
  checks: [
    {
      id: "lockout", label: "Lockout", weight: 30, views: ALL, na: "",
      evaluate: (r) => {
        const v = arr(r, "elbowFlex")[r.bottom];
        return judge(v, 8, 35, `elbows ${d0(v)} from straight at the top`, "arms fully straight overhead",
          `You stopped ${d0(v)} short of lockout — finish with straight arms, biceps by your ears.`);
      },
    },
    {
      id: "lean", label: "No lean-back", weight: 25, views: SAG,
      na: "Film from the side to check leaning back.",
      evaluate: (r) => {
        const v = Math.max(0, -min(r, "trunkLean"));
        return judge(v, 4, 18, v < 3 ? "upright" : `leaning back ${d0(v)}`, "4° or less",
          `You leaned back ${d0(v)} to finish the press — ribs down, glutes tight. Leaning back loads the lower back.`);
      },
    },
    {
      id: "stack", label: "Stacked overhead", weight: 15, views: SAG,
      na: "Film from the side to check stacking.",
      evaluate: (r) => {
        const v = arr(r, "wristOverHip")[r.bottom];
        return judge(v, 0.04, 0.14, `hands ~${cm(v)} cm off the hip line at the top`, "weight over shoulders and hips",
          `The weight finished ~${cm(v)} cm off your body line — push your head through so it ends over your shoulders and hips.`);
      },
    },
    {
      id: "even", label: "Even arms", weight: 20, views: ["front"], needs: () => ["LWrist", "RWrist"],
      na: "Face the camera to check both arms.",
      evaluate: (r) => {
        const v = arr(r, "wristRiseDiff")[r.bottom];
        return judge(v, 0.02, 0.09, v < 0.015 ? "even" : `one hand ~${cm(v)} cm lower`, "both hands level",
          `One hand finished ~${cm(v)} cm lower — press evenly; the lagging arm needs to work harder.`);
      },
    },
    tempo("Controlled lowering", "up_s", 1.0, 0.4, (v) => `You lowered in ${v.toFixed(1)} s — bring the weight down under control, about 1–2 s.`),
  ],
  cues: [
    {
      id: "lean", text: "Ribs down", severity: "warn", views: SAG, holdS: 0.25,
      joints: (s) => ["Neck", `${s}Hip`], when: (m) => m.trunkLean < -15,
    },
    {
      id: "even", text: "Press evenly", severity: "tip", views: ["front"], holdS: 0.3,
      joints: () => ["LWrist", "RWrist"], when: (m, p) => p === "down" && m.wristRiseDiff > 0.08,
    },
  ],
  live: [
    {
      at: (s) => `${s}Elbow`, inRep: true, id: "elbow", label: "Elbow bend", views: ALL, value: (m) => m.elbowFlex, display: d0,
      status: (v) => grade(v, 15, 30), target: "≤ 15° at top", min: 0, max: 150, good: [0, 15],
    },
    {
      at: () => "Neck", id: "lean", label: "Lean back", views: SAG, value: (m) => Math.max(0, -m.trunkLean), display: d0,
      status: (v) => grade(v, 8, 15), target: "≤ 8°", min: 0, max: 30, good: [0, 8],
    },
    {
      at: () => "LWrist", id: "even", label: "Arm gap", views: ["front"], value: (m) => 100 * m.wristRiseDiff,
      display: (v) => `${v.toFixed(0)}%`, status: (v) => grade(v, 4, 8), target: "≤ 4%", min: 0, max: 20, good: [0, 4],
    },
  ],
  drift: [
    {
      id: "lean", views: SAG, value: (r) => Math.max(0, -min(r, "trunkLean")), threshold: 6,
      worse: (now, base) => now - base, title: "Arching back more",
      detail: (now, base) => `Lean-back grew from ${d0(base)} to ${d0(now)} — load shifting toward the lower back.`,
    },
    {
      id: "speed", views: ALL, value: (r) => r.down_s, threshold: 0.3,
      worse: (now, base) => (now - base) / base, title: "Slowing down",
      detail: (now, base) => `Pressing up takes ${Math.round((100 * (now - base)) / base)}% longer than your first reps — a common fatigue sign.`,
    },
  ],
};

// ---------- plank ----------
const plank: Exercise = {
  id: "plank",
  name: "Plank",
  kind: "hold",
  blurb: "Body line and shoulder stacking, scored every 5 seconds.",
  views: SAG,
  bestView: "side",
  setup: ["Camera at floor level, side-on, whole body in frame."],
  start: "Get into your plank and hold still",
  required: (s) => [`${s}Shoulder`, `${s}Elbow`, `${s}Hip`],
  signal: (m) => -m.bodyIncline,
  minAmp: () => 1e9,
  stillTol: () => 15,
  atStart: (m) => m.bodyIncline < 40,
  checks: [
    {
      id: "line", label: "Body line", weight: 60, views: SAG, na: "",
      evaluate: (r) => {
        const sag = pct(r, "hipLine", 75), pike = -pct(r, "hipLine", 25);
        const subS = rate(sag, 0.025, 0.09), subP = rate(pike, 0.05, 0.12);
        const sagging = subS <= subP;
        const v = sagging ? sag : pike;
        return judge(v, sagging ? 0.025 : 0.05, sagging ? 0.09 : 0.12,
          v < 0.02 ? "straight" : `hips ~${cm(v)} cm ${sagging ? "below" : "above"} the line`, "one straight line from shoulders to ankles",
          sagging ? `Your hips sagged ~${cm(v)} cm — tuck your pelvis and squeeze your glutes.` : `Your hips were ~${cm(v)} cm too high — lower them into one straight line.`);
      },
    },
    {
      id: "stack", label: "Shoulders over elbows", weight: 25, views: SAG, na: "",
      evaluate: (r) => {
        const v = pct(r, "shoulderOverElbow", 50);
        return judge(v, 0.04, 0.14, `shoulders ~${cm(v)} cm off the elbows`, "shoulders stacked over elbows (or hands)",
          `Your shoulders sat ~${cm(v)} cm off your elbows — stack them directly over.`);
      },
    },
    {
      id: "head", label: "Head position", weight: 15, views: SAG, needs: (s) => [`${s}Ear`], na: "",
      evaluate: (r) => {
        const v = pct(r, "headAngle", 75);
        return judge(v, 15, 40, `head ${d0(v)} out of line`, "neck long, head in line",
          `Your head was ${d0(v)} out of line — keep your neck long, eyes on the floor.`);
      },
    },
  ],
  cues: [
    {
      id: "sag", text: "Hips up", severity: "warn", views: SAG, holdS: 0.5,
      joints: (s) => [`${s}Hip`], when: (m) => m.hipLine > 0.08,
    },
    {
      id: "pike", text: "Hips down", severity: "warn", views: SAG, holdS: 0.5,
      joints: (s) => [`${s}Hip`], when: (m) => m.hipLine < -0.11,
    },
  ],
  live: [
    {
      at: (s) => `${s}Hip`, id: "line", label: "Hip line", views: SAG, value: (m) => 100 * m.hipLine,
      display: (v) => (Math.abs(v) < 3 ? "straight" : `${Math.abs(v).toFixed(0)}% ${v > 0 ? "sag" : "pike"}`),
      status: (v) => (v > 0 ? grade(v, 4, 8) : grade(-v, 7, 11)), target: "straight", min: -20, max: 20, good: [-7, 4],
    },
  ],
  drift: [
    {
      id: "sag", check: "line", views: SAG, value: (r) => pct(r, "hipLine", 75), threshold: 0.03,
      worse: (now, base) => now - base, title: "Hips starting to sag",
      detail: (now, base) => `Hip sag grew from ${Math.round(base * 100)}% to ${Math.round(now * 100)}% of body length — load shifting onto the lower back.`,
    },
  ],
};

export const EXERCISES: Exercise[] = [squat, pushup, lunge, hinge, press, plank];
export const exerciseById = (id: string) => EXERCISES.find((e) => e.id === id) ?? squat;

/** Derived per-frame values some exercises need. */
export function extend(m: M): M {
  m.kneeMax = Math.max(m.kneeFlexL, m.kneeFlexR);
  m.kneeMin = Math.min(m.kneeFlexL, m.kneeFlexR);
  return m;
}

export const sideLabel = sideFull;
