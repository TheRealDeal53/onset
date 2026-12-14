// Per-mistake evaluation on EC3D (Zhao et al., ACCV 2022): real people performing squats
// correctly and with four instructed mistakes. Each clip is one rep, rendered from the
// dataset's 3D poses through a virtual camera (see src/onset/datasets/ec3d.py).
// The engine's rules are fixed and were not tuned on this data: a check "flags" a rep when
// its status is warn or fault, exactly as the app shows it.

import { exerciseById } from "../lib/engine/exercises";
import type { W3 } from "../lib/engine/measures";
import { LiveSession, type Landmark } from "../lib/engine/session";

export type Fault = "correct" | "feet_wide" | "knees_in" | "shallow" | "front_bent";

export interface Ec3dClip {
  subject: string;
  view: "front" | "side" | "diagonal";
  fault: Fault;
  w: number;
  h: number;
  frames: { t: number; lms: number[][]; world?: number[][] }[];
  gt?: { thigh: number; lean: number }; // 3D ground truth, deg (see ec3d.py)
}

export interface Ec3dResult {
  subject: string;
  view: string;
  fault: Fault;
  engineView: string; // the view the engine detected
  reps: number;
  score: number | null; // null = rep not detected or not scored
  checks: Record<string, { status: string; sub?: number; value?: number }>;
  gt?: { thigh: number; lean: number };
}

const lm = (a: number[][]): Landmark[] => a.map(([x, y, z, v]) => ({ x, y, z, visibility: v }));
const w3 = (a?: number[][]): W3[] | null => (a ? a.map(([x, y, z]) => ({ x, y, z })) : null);

export function runEc3d(c: Ec3dClip, strict: boolean): Ec3dResult {
  const s = new LiveSession(exerciseById("squat"), { strict });
  for (const f of c.frames) s.push(f.t, lm(f.lms), c.w, c.h, w3(f.world));
  const snap = s.snapshot();
  const rep = snap.reps.find((r) => r.score !== null);
  const checks: Ec3dResult["checks"] = {};
  for (const ch of rep?.checks ?? []) checks[ch.id] = { status: ch.status, sub: ch.sub, value: ch.value };
  return { subject: c.subject, view: c.view, fault: c.fault, engineView: snap.view, reps: snap.reps.length, score: rep ? rep.score : null, checks, gt: c.gt };
}

/** Which Onset check is meant to catch each EC3D mistake, and from which camera views. */
// `low`: the mistake shows as a LOW value (shallow thigh angle, narrow knees) rather than a high one.
export const TARGETS: { fault: Fault; check: string; views: string[]; name: string; low: boolean }[] = [
  { fault: "shallow", check: "depth", views: ["side", "diagonal"], name: "Not low enough → Depth", low: true },
  { fault: "knees_in", check: "knees", views: ["front"], name: "Knees inward → Knee tracking (2D)", low: true },
  { fault: "knees_in", check: "knees3d", views: ["side", "diagonal"], name: "Knees inward → Knee tracking (3D estimate)", low: false },
];

export interface Confusion { tp: number; fp: number; fn: number; tn: number; na: number }

export const flagged = (s?: string) => s === "warn" || s === "fault";

/** Mistake reps (positives) vs correct reps (negatives) for one check, in the given views. */
export function confusion(rs: Ec3dResult[], fault: Fault, check: string, views: string[]): Confusion {
  const c: Confusion = { tp: 0, fp: 0, fn: 0, tn: 0, na: 0 };
  for (const r of rs) {
    if (!views.includes(r.view) || (r.fault !== fault && r.fault !== "correct")) continue;
    const st = r.checks[check]?.status;
    if (st === undefined || st === "na") { c.na++; continue; }
    const pos = r.fault === fault, flag = flagged(st);
    if (pos && flag) c.tp++; else if (pos) c.fn++; else if (flag) c.fp++; else c.tn++;
  }
  return c;
}

export function rates(c: Confusion) {
  const precision = c.tp / (c.tp + c.fp), recall = c.tp / (c.tp + c.fn), spec = c.tn / (c.tn + c.fp);
  return { precision, recall, spec, f1: (2 * precision * recall) / (precision + recall), n: c.tp + c.fp + c.fn + c.tn };
}

/** AUC of the check's sub-score: P(mistake rep has a lower sub-score than a correct rep). */
export function subAuc(rs: Ec3dResult[], fault: Fault, check: string, views: string[]): number {
  const v = (f: Fault) => rs.filter((r) => views.includes(r.view) && r.fault === f)
    .map((r) => r.checks[check]?.sub).filter((x): x is number => x !== undefined && Number.isFinite(x));
  const pos = v(fault), neg = v("correct");
  if (!pos.length || !neg.length) return NaN;
  let s = 0;
  for (const p of pos) for (const n of neg) s += p < n ? 1 : p === n ? 0.5 : 0;
  return s / (pos.length * neg.length);
}

/**
 * Leave-one-subject-out threshold: for each person, the cut-off on the check's measured value is
 * chosen on the OTHER people (max balanced accuracy) and applied to the held-out one. This shows
 * what the check can do with a calibrated cut-off, without grading on data it was fitted to.
 */
export function losoThreshold(rs: Ec3dResult[], fault: Fault, check: string, views: string[], low: boolean) {
  const pts = rs.filter((r) => views.includes(r.view) && (r.fault === fault || r.fault === "correct"))
    .map((r) => ({ s: r.subject, pos: r.fault === fault, v: r.checks[check]?.value }))
    .filter((p): p is { s: string; pos: boolean; v: number } => p.v !== undefined && Number.isFinite(p.v))
    .map((p) => ({ ...p, v: low ? -p.v : p.v })); // after this, larger = more of the mistake
  const subjects = [...new Set(pts.map((p) => p.s))].sort();
  const c: Confusion = { tp: 0, fp: 0, fn: 0, tn: 0, na: 0 };
  const cuts: number[] = [];
  for (const s of subjects) {
    const tr = pts.filter((p) => p.s !== s), te = pts.filter((p) => p.s === s);
    const vs = [...new Set(tr.map((p) => p.v))].sort((a, b) => a - b);
    let best = Infinity, bestBal = -1;
    for (let i = 0; i + 1 < vs.length; i++) {
      const t = (vs[i] + vs[i + 1]) / 2;
      const P = tr.filter((p) => p.pos), N = tr.filter((p) => !p.pos);
      const bal = (P.filter((p) => p.v > t).length / P.length + N.filter((p) => p.v <= t).length / N.length) / 2;
      if (bal > bestBal) { bestBal = bal; best = t; }
    }
    cuts.push(low ? -best : best);
    for (const p of te) {
      const flag = p.v > best;
      if (p.pos && flag) c.tp++; else if (p.pos) c.fn++; else if (flag) c.fp++; else c.tn++;
    }
  }
  return { c, cuts };
}

/** Onset's measured angle vs the 3D ground truth, over reps where both exist. */
export function angleError(rs: Ec3dResult[], check: string, key: "thigh" | "lean", view: string) {
  const e = rs.filter((r) => r.view === view && r.gt && Number.isFinite(r.checks[check]?.value ?? NaN))
    .map((r) => ({ m: r.checks[check].value!, g: r.gt![key] }));
  const abs = e.map((x) => Math.abs(x.m - x.g)).sort((a, b) => a - b);
  const mae = abs.reduce((a, b) => a + b, 0) / Math.max(1, abs.length);
  const bias = e.reduce((a, x) => a + x.m - x.g, 0) / Math.max(1, e.length);
  const p90 = abs[Math.min(abs.length - 1, Math.floor(0.9 * abs.length))];
  const sameSide = e.filter((x) => (x.m >= 0) === (x.g >= 0)).length / Math.max(1, e.length);
  return { n: e.length, mae, bias, p90, sameSide };
}
