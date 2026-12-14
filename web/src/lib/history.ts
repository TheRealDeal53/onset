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
}

const KEY = "onset.history.v1";
const EVENT = "onset-history";
const MAX = 500;
const EMPTY: SetRecord[] = [];

let cacheRaw: string | null = null;
let cache: SetRecord[] = EMPTY;

function read(): SetRecord[] {
  if (typeof window === "undefined") return EMPTY;
  const raw = window.localStorage.getItem(KEY);
  if (raw === cacheRaw) return cache;
  cacheRaw = raw;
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
  return () => {
    window.removeEventListener("storage", cb);
    window.removeEventListener(EVENT, cb);
  };
}

export const useHistory = () => useSyncExternalStore(subscribe, read, () => EMPTY);

function write(list: SetRecord[]) {
  window.localStorage.setItem(KEY, JSON.stringify(list.slice(-MAX)));
  window.dispatchEvent(new Event(EVENT));
}

export function clearHistory() {
  window.localStorage.removeItem(KEY);
  window.dispatchEvent(new Event(EVENT));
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
