// Score history, stored only in this browser (localStorage). Nothing is uploaded.
import { useSyncExternalStore } from "react";
import type { Snapshot } from "./engine/session";

export interface SetRecord {
  id: string;
  exercise: string;
  at: number; // epoch ms
  strict: boolean;
  view: string;
  reps: number;
  scored: number;
  perfect: number;
  bestStreak: number;
  score: number | null;
  best: number | null;
  holdS?: number;
  checks: { id: string; label: string; avg: number; n: number }[]; // avg sub-score 0..1
  topFix?: string;
  alerts: string[];
  sample?: boolean; // generated for the demo account, not a real set
}

// One history per local account: the demo athlete's sample sets never mix with yours.
export const ACCOUNT_EVENT = "onset-account";
const keyFor = (a: string | null) => (a === "demo" ? "onset.history.demo" : "onset.history.v1");
const activeKey = () => keyFor(window.localStorage.getItem("onset.session"));
const EVENT = "onset-history";
const MAX = 500;
const EMPTY: SetRecord[] = [];

let cacheRaw: string | null = null;
let cacheKey = "";
let cache: SetRecord[] = EMPTY;

function read(): SetRecord[] {
  if (typeof window === "undefined") return EMPTY;
  const key = activeKey();
  const raw = window.localStorage.getItem(key);
  if (raw === cacheRaw && key === cacheKey) return cache;
  cacheRaw = raw;
  cacheKey = key;
  try {
    cache = raw ? (JSON.parse(raw) as SetRecord[]) : EMPTY;
  } catch {
    cache = EMPTY;
  }
  return cache;
}

function subscribe(cb: () => void) {
  window.addEventListener("storage", cb);
  window.addEventListener(EVENT, cb);
  window.addEventListener(ACCOUNT_EVENT, cb);
  return () => {
    window.removeEventListener("storage", cb);
    window.removeEventListener(EVENT, cb);
    window.removeEventListener(ACCOUNT_EVENT, cb);
  };
}

export const useHistory = () => useSyncExternalStore(subscribe, read, () => EMPTY);

function write(list: SetRecord[]) {
  window.localStorage.setItem(activeKey(), JSON.stringify(list.slice(-MAX)));
  window.dispatchEvent(new Event(EVENT));
}

export function clearHistory() {
  window.localStorage.removeItem(activeKey());
  window.dispatchEvent(new Event(EVENT));
}

export function readHistoryFor(account: string): SetRecord[] {
  try {
    return JSON.parse(window.localStorage.getItem(keyFor(account)) ?? "[]") as SetRecord[];
  } catch {
    return [];
  }
}

export function replaceHistory(account: string, list: SetRecord[]) {
  window.localStorage.setItem(keyFor(account), JSON.stringify(list));
  window.dispatchEvent(new Event(EVENT));
}

/** Three weeks of sample sets for the demo athlete, improving over time. Marked sample: true. */
export function demoHistory(now = Date.now()): SetRecord[] {
  const day = 86_400_000;
  const plan: [number, string, number, number, number, string | undefined][] = [
    // days ago, exercise, reps, score, perfect, what to fix
    [20, "squat", 8, 64, 0, "Depth"], [19, "pushup", 10, 71, 1, "Body line"], [17, "squat", 8, 69, 1, "Depth"],
    [15, "lunge", 8, 66, 0, "Torso angle"], [14, "squat", 10, 74, 2, "Torso angle"], [12, "plank", 0, 78, 2, undefined],
    [11, "pushup", 12, 79, 3, "Lockout"], [9, "squat", 10, 80, 3, "Torso angle"], [8, "hinge", 8, 72, 1, "Hip hinge"],
    [6, "squat", 10, 84, 5, "Heels"], [5, "pushup", 12, 85, 5, undefined], [3, "lunge", 10, 79, 3, "Front knee"],
    [2, "squat", 12, 88, 7, undefined], [1, "press", 8, 76, 2, "Lean-back"], [0, "squat", 10, 91, 8, undefined],
  ];
  return plan.map(([ago, exercise, reps, score, perfect, topFix], i) => ({
    id: `demo-${i}`, exercise, at: now - ago * day - (i % 3) * 3_600_000, strict: true, view: "side",
    reps, scored: reps, perfect, bestStreak: Math.min(perfect, 4), score, best: Math.min(100, score + 9),
    holdS: exercise === "plank" ? 60 : undefined, checks: [], topFix, alerts: [], sample: true,
  }));
}

/** Personal best set score for an exercise in a mode (strict and standard are kept apart). */
export function personalBest(list: SetRecord[], exercise: string, strict: boolean): SetRecord | undefined {
  return list
    .filter((r) => r.exercise === exercise && r.strict === strict && r.score !== null)
    .reduce<SetRecord | undefined>((b, r) => (!b || r.score! > b.score! ? r : b), undefined);
}

/** Summarise a finished set and save it. Returns the record and whether it beat the previous best. */
export function saveSet(exercise: string, snap: Snapshot): { record: SetRecord; newBest: boolean } {
  const scored = snap.reps.filter((r) => r.score !== null);
  const agg = new Map<string, { label: string; sum: number; n: number }>();
  for (const r of scored)
    for (const c of r.checks) {
      if (c.status === "na" || c.sub === undefined || c.weight <= 0) continue;
      const e = agg.get(c.id) ?? { label: c.label, sum: 0, n: 0 };
      e.sum += c.sub;
      e.n++;
      agg.set(c.id, e);
    }
  const checks = [...agg.entries()].map(([id, e]) => ({ id, label: e.label, avg: e.sum / e.n, n: e.n }));
  const worst = [...checks].sort((a, b) => a.avg - b.avg)[0];
  const list = read();
  const prev = personalBest(list, exercise, snap.strict);
  const record: SetRecord = {
    id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    exercise, at: Date.now(), strict: snap.strict, view: snap.view,
    reps: snap.reps.length, scored: scored.length, perfect: snap.perfect, bestStreak: snap.bestStreak,
    score: snap.setScore, best: scored.length ? Math.max(...scored.map((r) => r.score!)) : null,
    holdS: snap.holdS || undefined, checks,
    topFix: worst && worst.avg < 0.85 ? worst.label : undefined,
    alerts: snap.alerts.map((a) => a.title),
  };
  write([...list, record]);
  return { record, newBest: record.score !== null && (!prev || record.score > prev.score!) };
}
