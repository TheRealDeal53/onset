// Types for live form feedback, and the transparent scoring rule.

import type { KpName } from "./schema";
import type { View } from "./measures";

export type Status = "good" | "warn" | "fault";

/** One measured aspect of a rep. Every verdict carries the measurement behind it. */
export interface Check {
  id: string;
  label: string;
  status: Status | "na";
  value?: number;
  display: string; // the measurement in words: "thigh 6° below parallel"
  target: string; // what good looks like
  tip?: string; // the suggestion when not good
  weight: number;
  sub?: number; // 0..1 sub-score: 1 = ideal, 0 = at or past the fault limit
}

export interface RepResult {
  index: number; // 1-based
  t0: number;
  t1: number;
  down_s: number;
  up_s: number;
  reliable: boolean;
  withheld?: string; // why the rep was not scored
  score: number | null;
  coverage?: number; // share of this view's check weight that could actually be measured
  capped?: string; // why the score was capped
  trace?: number[]; // the movement signal over the rep (for the mini chart), 0..1
  perfect?: boolean; // every measured check near ideal, everything visible, no cap
  load?: number; // estimated hip share of the hip+knee load demand at the bottom (0..1)
  checks: Check[];
  drift: Record<string, number>;
  fatigue: string[]; // drift ids that crossed their threshold on this rep
  ml?: MlRead; // the learned model's read of this rep (squat only, when the model is loaded)
}

/** The learned fault model's verdict on one rep. An estimate, shown with its confidence. */
export interface MlRead {
  mode: "general" | "personal" | "calibrating" | "skipped";
  label?: string; // correct | feet_wide | knees_in | shallow | front_bent
  confidence?: number;
  probs?: number[];
  abstain?: boolean; // confidence below the cut-off chosen on held-out people
  cut?: number; // that cut-off
  note?: string;
}

export interface LiveMetric {
  id: string;
  label: string;
  value: number;
  display: string;
  status: Status | "na";
  target: string;
  min: number;
  max: number;
  good: [number, number];
}

export interface Cue {
  id: string;
  text: string;
  severity: "good" | "tip" | "warn";
  joints: KpName[];
}

export interface Alert {
  id: string;
  rep: number; // rep where the change started
  title: string;
  detail: string;
}

export type { View };

/** Sub-score from a measurement: 1 at `ideal` or better, falling linearly to 0 at `limit`. */
export function rate(v: number, ideal: number, limit: number): number {
  if (!Number.isFinite(v)) return NaN;
  const u = (v - limit) / (ideal - limit);
  return Math.max(0, Math.min(1, u));
}

export const statusOf = (sub: number): Status => (sub >= 0.85 ? "good" : sub >= 0.45 ? "warn" : "fault");

export const MIN_COVERAGE = 0.6;

/**
 * Rep score, strict on purpose:
 *  - each check gives a continuous sub-score (no free half-points for "close enough"),
 *  - score = weighted mean of the measured checks x 100,
 *  - one major fault (a check weighing >= 20 below 0.45) caps the rep at 69, two cap it at 49,
 *  - if under 60% of the check weight could be measured (body parts hidden), no score is given:
 *    a score is never inflated by leaving out what the camera couldn't see.
 */
export function scoreChecks(checks: Check[], viewWeight?: number): { score: number | null; coverage: number; capped?: string } {
  let w = 0;
  let acc = 0;
  let major = 0;
  for (const c of checks) {
    if (c.status === "na" || c.weight <= 0) continue;
    const sub = c.sub ?? (c.status === "good" ? 1 : c.status === "warn" ? 0.5 : 0);
    w += c.weight;
    acc += c.weight * sub;
    if (sub < 0.45 && c.weight >= 20) major++;
  }
  const total = viewWeight ?? w;
  const coverage = total > 0 ? w / total : 0;
  if (w === 0 || coverage < MIN_COVERAGE) return { score: null, coverage };
  let score = Math.round((100 * acc) / w);
  let capped: string | undefined;
  const cap = major >= 2 ? 49 : major === 1 ? 69 : 100;
  if (score > cap) {
    score = cap;
    capped = major >= 2 ? "Two major faults cap the rep at 49." : "A major fault caps the rep at 69.";
  }
  return { score, coverage, capped };
}

export function gradeLabel(score: number | null): string {
  if (score === null) return "Not scored";
  if (score >= 92) return "Excellent";
  if (score >= 80) return "Good";
  if (score >= 65) return "Fair";
  return "Needs work";
}

/** Grade v: lower is better unless `higher` is set. */
export function grade(v: number, good: number, warn: number, higher = false): Status {
  if (higher) return v >= good ? "good" : v >= warn ? "warn" : "fault";
  return v <= good ? "good" : v <= warn ? "warn" : "fault";
}

/** The check whose fix would add the most points. */
export function topIssue(checks: Check[]): Check | undefined {
  const lost = (c: Check) => (c.status === "na" ? 0 : c.weight * (1 - (c.sub ?? (c.status === "good" ? 1 : c.status === "warn" ? 0.5 : 0))));
  return checks.filter((c) => c.status !== "good" && lost(c) > 0).sort((a, b) => lost(b) - lost(a))[0];
}
