// Phase 2: evaluate the *web engine's* form checks against labelled reps, per held-out subject.
// Input = sessions exported by `onset export-landmarks` (same MediaPipe model as the browser),
// or synthetic sessions for a sanity run. The checks are fixed rules (nothing is fit to the
// data), so every subject is unseen; results are reported per subject and pooled.

import { exerciseById } from "../lib/engine/exercises";
import type { RepResult } from "../lib/engine/form";
import type { W3 } from "../lib/engine/measures";
import { LiveSession, type Landmark } from "../lib/engine/session";

export interface LabeledSession {
  subject: string;
  exercise: string;
  w: number;
  h: number;
  frames: { t: number; lms: Landmark[] | number[][] | null; world?: W3[] | number[][] | null }[];
  labels: Record<string, string[]>; // rep index (1-based) -> check ids that are faulty
}

const toLm = (a: Landmark[] | number[][] | null | undefined): Landmark[] | null =>
  !a ? null : Array.isArray(a[0]) ? (a as number[][]).map(([x, y, z, v]) => ({ x, y, z, visibility: v })) : (a as Landmark[]);
const toW = (a: W3[] | number[][] | null | undefined): W3[] | null =>
  !a ? null : Array.isArray(a[0]) ? (a as number[][]).map(([x, y, z]) => ({ x, y, z })) : (a as W3[]);

export function runSession(s: LabeledSession, strict = true): RepResult[] {
  const live = new LiveSession(exerciseById(s.exercise), { strict });
  for (const f of s.frames) live.push(f.t, toLm(f.lms), s.w, s.h, toW(f.world));
  return live.snapshot().reps;
}

export interface Counts {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}
const f1 = (c: Counts) => (2 * c.tp) / Math.max(1, 2 * c.tp + c.fp + c.fn);
const pr = (c: Counts) => c.tp / Math.max(1, c.tp + c.fp);
const rc = (c: Counts) => c.tp / Math.max(1, c.tp + c.fn);

/** A check "flags" a rep when it isn't green. Unmeasured checks and unscored reps are skipped. */
export function evaluate(sessions: LabeledSession[], checkIds: string[], strict = true) {
  const pooled: Record<string, Counts> = {};
  const bySubject: Record<string, Record<string, Counts>> = {};
  let repsSeen = 0, missed = 0;
  for (const s of sessions) {
    const reps = runSession(s, strict);
    const labelled = Math.max(reps.length, ...Object.keys(s.labels).map(Number));
    missed += Math.max(0, labelled - reps.length);
    for (const r of reps) {
      if (r.score === null) continue;
      repsSeen++;
      const truth = new Set(s.labels[String(r.index)] ?? []);
      for (const id of checkIds) {
        const c = r.checks.find((x) => x.id === id);
        if (!c || c.status === "na") continue;
        const flag = c.status !== "good";
        const k: keyof Counts = flag ? (truth.has(id) ? "tp" : "fp") : truth.has(id) ? "fn" : "tn";
        (pooled[id] ??= { tp: 0, fp: 0, fn: 0, tn: 0 })[k]++;
        ((bySubject[s.subject] ??= {})[id] ??= { tp: 0, fp: 0, fn: 0, tn: 0 })[k]++;
      }
    }
  }
  return { pooled, bySubject, repsSeen, missed };
}

const fmt = (c?: Counts) => (!c ? "–" : c.tp + c.fp + c.fn === 0 ? "n/a" : f1(c).toFixed(2));

export function toMarkdown(res: ReturnType<typeof evaluate>, title: string, note: string): string {
  const L = [`# ${title}`, "", note, "", `Scored reps: ${res.repsSeen}. Reps missed by the detector: ${res.missed}.`, "",
    "| check | precision | recall | F1 | TP | FP | FN | TN |", "|---|---|---|---|---|---|---|---|"];
  for (const [id, c] of Object.entries(res.pooled))
    L.push(`| ${id} | ${pr(c).toFixed(2)} | ${rc(c).toFixed(2)} | ${f1(c).toFixed(2)} | ${c.tp} | ${c.fp} | ${c.fn} | ${c.tn} |`);
  L.push("", "Per held-out subject (F1):", "", `| subject | ${Object.keys(res.pooled).join(" | ")} |`, `|---|${Object.keys(res.pooled).map(() => "---").join("|")}|`);
  for (const [subj, m] of Object.entries(res.bySubject))
    L.push(`| ${subj} | ${Object.keys(res.pooled).map((id) => fmt(m[id])).join(" | ")} |`);
  L.push("", "n/a = that subject had no reps with this fault and none were flagged (F1 undefined).");
  return L.join("\n") + "\n";
}

export const metrics = { f1, pr, rc };
