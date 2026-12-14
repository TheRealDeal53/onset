// Clip-level evaluation on real labelled video (one good/bad label per clip).
// The engine's rules are fixed, so no clip is "trained on"; the only fitted value is the score
// threshold for calling a clip bad, chosen on the OTHER subjects (leave-one-subject-out).

import { exerciseById } from "../lib/engine/exercises";
import type { W3 } from "../lib/engine/measures";
import { LiveSession, type Landmark } from "../lib/engine/session";

export interface Clip {
  subject: string;
  exercise: string;
  quality: "good" | "bad";
  view: string;
  source?: string;
  w: number;
  h: number;
  frames: { t: number; lms: number[][] | null; world?: number[][] | null }[];
  infer_ms?: number[];
}

export interface ClipResult {
  subject: string;
  exercise: string;
  view: string;
  bad: boolean;
  score: number | null; // null = engine declined (no scored rep)
  reps: number;
  scored: number;
  subs: Record<string, number>; // mean sub-score per check over scored reps (features)
}

const lm = (a: number[][] | null): Landmark[] | null => (a ? a.map(([x, y, z, v]) => ({ x, y, z, visibility: v })) : null);
const w3 = (a?: number[][] | null): W3[] | null => (a ? a.map(([x, y, z]) => ({ x, y, z })) : null);

export function runClip(c: Clip, strict = true): ClipResult {
  const s = new LiveSession(exerciseById(c.exercise), { strict });
  for (const f of c.frames) s.push(f.t, lm(f.lms), c.w, c.h, w3(f.world));
  const snap = s.snapshot();
  const scored = snap.reps.filter((r) => r.score !== null);
  const subs: Record<string, number> = {};
  const n: Record<string, number> = {};
  for (const r of scored)
    for (const ch of r.checks)
      if (ch.status !== "na" && ch.sub !== undefined && Number.isFinite(ch.sub)) {
        subs[ch.id] = (subs[ch.id] ?? 0) + ch.sub;
        n[ch.id] = (n[ch.id] ?? 0) + 1;
      }
  for (const k of Object.keys(subs)) subs[k] /= n[k];
  return {
    subject: c.subject, exercise: c.exercise, view: c.view, bad: c.quality === "bad",
    score: scored.length ? snap.setScore : null, reps: snap.reps.length, scored: scored.length, subs,
  };
}

/** Probability a random bad clip scores lower than a random good clip (ties = 0.5). */
export function auc(rs: ClipResult[]): number {
  const bad = rs.filter((r) => r.bad && r.score !== null).map((r) => r.score!);
  const good = rs.filter((r) => !r.bad && r.score !== null).map((r) => r.score!);
  if (!bad.length || !good.length) return NaN;
  let s = 0;
  for (const b of bad) for (const g of good) s += b < g ? 1 : b === g ? 0.5 : 0;
  return s / (bad.length * good.length);
}

const balAcc = (rs: ClipResult[], t: number) => {
  const bad = rs.filter((r) => r.bad), good = rs.filter((r) => !r.bad);
  const sens = bad.filter((r) => r.score! < t).length / Math.max(1, bad.length);
  const spec = good.filter((r) => r.score! >= t).length / Math.max(1, good.length);
  return { bal: (sens + spec) / 2, sens, spec };
};

function bestThreshold(rs: ClipResult[]): number {
  let best = 50, bestBal = -1;
  for (let t = 1; t <= 100; t++) {
    const b = balAcc(rs, t).bal;
    if (b > bestBal) { bestBal = b; best = t; }
  }
  return best;
}

/** Leave-one-subject-out: threshold fitted on the other subjects, applied to the held-out one. */
export function loso(rs: ClipResult[]) {
  const scored = rs.filter((r) => r.score !== null);
  const subjects = [...new Set(scored.map((r) => r.subject))].sort();
  let tp = 0, tn = 0, fp = 0, fn = 0;
  const perSubject: number[] = [];
  const thresholds: number[] = [];
  for (const s of subjects) {
    const train = scored.filter((r) => r.subject !== s), test = scored.filter((r) => r.subject === s);
    const t = bestThreshold(train);
    thresholds.push(t);
    let ok = 0;
    for (const r of test) {
      const pred = r.score! < t;
      if (pred && r.bad) tp++; else if (!pred && !r.bad) tn++; else if (pred) fp++; else fn++;
      if (pred === r.bad) ok++;
    }
    if (test.length) perSubject.push(ok / test.length);
  }
  const sens = tp / Math.max(1, tp + fn), spec = tn / Math.max(1, tn + fp);
  const mean = perSubject.reduce((a, b) => a + b, 0) / Math.max(1, perSubject.length);
  const sd = Math.sqrt(perSubject.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, perSubject.length - 1));
  return { subjects: subjects.length, n: scored.length, bal: (sens + spec) / 2, sens, spec, acc: (tp + tn) / Math.max(1, scored.length), perSubjectMean: mean, perSubjectSd: sd, thresholds };
}

export function pct(a: number[], p: number): number {
  if (!a.length) return NaN;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
}
