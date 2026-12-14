"use client";

import { useState } from "react";
import { gradeLabel, type Alert, type Check, type Cue, type LiveMetric, type RepResult, type Status } from "@/lib/engine/form";

// Status colours are reserved for state and always paired with an icon + word.
const TONE: Record<Status | "na", { fg: string; icon: string; word: string }> = {
  good: { fg: "#53c556", icon: "✓", word: "Good" },
  warn: { fg: "#fbb315", icon: "!", word: "Fix" },
  fault: { fg: "#f0605f", icon: "✕", word: "Fault" },
  na: { fg: "#8a8a8a", icon: "–", word: "Not measured" },
};
const FILL: Record<Status | "na", string> = { good: "#0aac23", warn: "#fbb315", fault: "#dc3c3d", na: "#474747" };

export const scoreStatus = (s: number | null): Status | "na" => (s === null ? "na" : s >= 75 ? "good" : s >= 60 ? "warn" : "fault");

export function StatusIcon({ s, size = 18 }: { s: Status | "na"; size?: number }) {
  return (
    <span
      aria-label={TONE[s].word}
      className="inline-flex shrink-0 items-center justify-center rounded-full font-bold"
      style={{ width: size, height: size, fontSize: size * 0.6, background: FILL[s], color: s === "warn" ? "#0b0b0b" : "#fff" }}
    >
      {TONE[s].icon}
    </span>
  );
}

export function ScoreRing({ score, size = 132, label }: { score: number | null; size?: number; label?: string }) {
  const r = size / 2 - 8;
  const c = 2 * Math.PI * r;
  const s = scoreStatus(score);
  return (
    <div className="relative" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#2a2a2a" strokeWidth={8} />
        {score !== null && (
          <circle
            cx={size / 2} cy={size / 2} r={r} fill="none" stroke={FILL[s]} strokeWidth={8} strokeLinecap="round"
            strokeDasharray={`${(c * score) / 100} ${c}`} style={{ transition: "stroke-dasharray 400ms ease" }}
          />
        )}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-4xl font-semibold tabular-nums tracking-tight">{score ?? "—"}</span>
        <span className="text-xs text-neutral-400">{label ?? gradeLabel(score)}</span>
      </div>
    </div>
  );
}

/** Horizontal meter: shaded good band, a marker at the live value, the value in words. */
export function Meter({ m }: { m: LiveMetric }) {
  const pos = (v: number) => `${(100 * (Math.min(m.max, Math.max(m.min, v)) - m.min)) / (m.max - m.min)}%`;
  const has = Number.isFinite(m.value);
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2 text-sm">
        <span className="text-neutral-300">{m.label}</span>
        <span className="flex items-center gap-1.5 font-medium tabular-nums text-neutral-100">
          {has && m.status !== "na" && m.target !== "info" && <StatusIcon s={m.status} size={14} />}
          {m.display}
        </span>
      </div>
      <div className="relative h-2 rounded-full bg-[#262626]" title={`Target: ${m.target}`}>
        {m.target !== "info" && (
          <div
            className="absolute inset-y-0 rounded-full bg-[#0aac23]/25"
            style={{ left: pos(m.good[0]), width: `calc(${pos(m.good[1])} - ${pos(m.good[0])})` }}
          />
        )}
        {has && (
          <div
            className="absolute top-1/2 h-4 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-[#191919]"
            style={{ left: pos(m.value), background: m.target === "info" ? "#e5e5e5" : FILL[m.status], transition: "left 90ms linear" }}
          />
        )}
      </div>
      <div className="text-[11px] text-neutral-500">Target: {m.target}</div>
    </div>
  );
}

export function CueBanner({ cues }: { cues: Cue[] }) {
  if (!cues.length) return null;
  return (
    <div className="pointer-events-none flex flex-col items-center gap-2" aria-live="polite">
      {cues.slice(0, 3).map((c) => {
        const s: Status = c.severity === "good" ? "good" : c.severity === "warn" ? "fault" : "warn";
        return (
          <div
            key={c.id + c.text}
            className="flex max-w-[90%] items-center gap-3 rounded-2xl bg-black/70 px-5 py-3 text-center text-lg font-semibold text-white shadow-lg ring-1 backdrop-blur-md md:text-2xl"
            style={{ boxShadow: `inset 4px 0 0 ${FILL[s]}`, borderColor: FILL[s] }}
          >
            <StatusIcon s={s} size={24} />
            <span>{c.text}</span>
          </div>
        );
      })}
    </div>
  );
}

export function RepBars({ reps, alerts }: { reps: RepResult[]; alerts: Alert[] }) {
  if (!reps.length) return null;
  const onset = alerts.length ? Math.min(...alerts.map((a) => a.rep)) : null;
  const shown = reps.slice(-24);
  return (
    <div>
      <div className="mb-2 flex items-baseline justify-between text-xs text-neutral-400">
        <span>Score per {reps[0].down_s === 0 && reps[0].up_s === 0 ? "5-second block" : "rep"}</span>
        {onset !== null && <span className="text-[#fbb315]">▲ breakdown from #{onset}</span>}
      </div>
      <div className="flex h-16 items-end gap-[2px]" role="img" aria-label={`Scores: ${shown.map((r) => r.score ?? "not scored").join(", ")}`}>
        {shown.map((r) => (
          <div key={r.index} className="group relative flex h-full flex-1 flex-col justify-end" title={`#${r.index}: ${r.score ?? "not scored"}`}>
            <div
              className="w-full rounded-t-[4px]"
              style={{ height: `${r.score ?? 8}%`, background: r.score === null ? "repeating-linear-gradient(45deg,#3a3a3a 0 3px,#262626 3px 6px)" : FILL[scoreStatus(r.score)] }}
            />
            {onset === r.index && <div className="absolute -top-1 left-1/2 h-1.5 w-1.5 -translate-x-1/2 rounded-full bg-[#fbb315]" />}
          </div>
        ))}
      </div>
    </div>
  );
}

export function CheckRow({ c }: { c: Check }) {
  const pts = c.status !== "na" && c.sub !== undefined && c.weight > 0 ? Math.round(c.sub * c.weight) : null;
  return (
    <li className="flex gap-2.5 py-1.5">
      <StatusIcon s={c.status} size={16} />
      <div className="min-w-0 flex-1 text-sm">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className="font-medium text-neutral-100">{c.label}</span>
          <span className="text-neutral-400">{c.display}</span>
          {pts !== null && <span className="ml-auto text-xs tabular-nums text-neutral-500">{pts}/{c.weight}</span>}
        </div>
        {pts !== null && (
          <div className="mt-1 h-1 rounded-full bg-[#2a2a2a]" aria-hidden>
            <div className="h-1 rounded-full" style={{ width: `${Math.max(3, c.sub! * 100)}%`, background: FILL[c.status] }} />
          </div>
        )}
        {c.status !== "na" && c.target && <div className="text-xs text-neutral-500">Target: {c.target}</div>}
        {(c.status === "warn" || c.status === "fault") && c.tip && <div className="mt-0.5 text-xs text-neutral-200">→ {c.tip}</div>}
      </div>
    </li>
  );
}

export function RepCard({ r, open: initial = false, fatigueTitles }: { r: RepResult; open?: boolean; fatigueTitles: Record<string, string> }) {
  const [open, setOpen] = useState(initial);
  const s = scoreStatus(r.score);
  const issues = r.checks.filter((c) => c.status === "warn" || c.status === "fault");
  return (
    <div className="rounded-xl bg-[#202020] ring-1 ring-white/5">
      <button className="flex w-full items-center gap-3 px-3 py-2.5 text-left" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className="w-7 text-xs tabular-nums text-neutral-500">#{r.index}</span>
        <StatusIcon s={s} size={18} />
        <span className="w-8 text-lg font-semibold tabular-nums">{r.score ?? "—"}</span>
        {r.perfect && <span className="text-[#ffd24a]" title="Perfect rep: every check green">★</span>}
        <span className="min-w-0 flex-1 truncate text-sm text-neutral-300">
          {!r.reliable ? "Not scored — tracking unclear" : issues.length ? issues.map((c) => c.label).join(" · ") : "Clean rep"}
        </span>
        <span className="text-neutral-500">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        <div className="border-t border-white/5 px-3 pb-3 pt-1">
          {r.withheld && <p className="py-2 text-sm text-neutral-400">{r.withheld}</p>}
          {r.trace && r.trace.length > 0 && <RepTrace r={r} />}
          {r.capped && <p className="pt-1 text-xs text-[#f0605f]">{r.capped}</p>}
          {r.load !== undefined && <LoadSplit share={r.load} />}
          {r.coverage !== undefined && r.coverage < 0.999 && r.score !== null && (
            <p className="pt-1 text-xs text-neutral-500">Scored on {Math.round(r.coverage * 100)}% of the checks — the rest couldn&apos;t be seen.</p>
          )}
          <ul>{r.checks.map((c) => <CheckRow key={c.id} c={c} />)}</ul>
          {r.reliable && r.down_s > 0 && (
            <p className="mt-1 text-xs text-neutral-500">Down {r.down_s.toFixed(1)} s · up {r.up_s.toFixed(1)} s</p>
          )}
          {r.fatigue.length > 0 && (
            <p className="mt-1 text-xs text-[#fbb315]">Changed vs your first reps: {r.fatigue.map((f) => fatigueTitles[f] ?? f).join(", ")}</p>
          )}
        </div>
      )}
    </div>
  );
}

export function AlertCard({ a }: { a: Alert }) {
  return (
    <div className="flex gap-3 rounded-xl bg-[#fbb315]/10 p-3 ring-1 ring-[#fbb315]/30">
      <StatusIcon s="warn" size={18} />
      <div className="text-sm">
        <div className="font-medium text-neutral-100">
          {a.title} <span className="font-normal text-neutral-400">· from rep {a.rep}</span>
        </div>
        <div className="text-neutral-300">{a.detail}</div>
      </div>
    </div>
  );
}

/** The rep's movement over time (down = deeper), with descent / ascent durations. */
function RepTrace({ r }: { r: RepResult }) {
  const t = r.trace!;
  const W = 300, H = 48;
  const pts = t.map((v, i) => (Number.isFinite(v) ? `${(i / (t.length - 1)) * W},${4 + v * (H - 8)}` : null)).filter(Boolean).join(" ");
  const bi = t.reduce((b, v, i) => (v > (t[b] ?? -1) ? i : b), 0);
  const bx = (bi / (t.length - 1)) * W;
  return (
    <figure className="pt-2">
      <svg viewBox={`0 0 ${W} ${H}`} className="h-12 w-full" role="img" aria-label={`Rep movement: ${r.down_s.toFixed(1)} s down, ${r.up_s.toFixed(1)} s up`}>
        <line x1={0} x2={W} y1={4} y2={4} stroke="#303030" strokeWidth={1} />
        <line x1={bx} x2={bx} y1={0} y2={H} stroke="#474747" strokeDasharray="3 3" strokeWidth={1} />
        <polyline points={pts} fill="none" stroke="#e5e5e5" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      </svg>
      <figcaption className="flex justify-between text-[11px] text-neutral-500">
        <span>↓ down {r.down_s.toFixed(1)} s</span>
        <span>bottom</span>
        <span>up {r.up_s.toFixed(1)} s ↑</span>
      </figcaption>
    </figure>
  );
}

/** Phase 4 estimate, shown with its caveat every time. */
export function LoadSplit({ share }: { share: number }) {
  const hip = Math.round(share * 100);
  return (
    <div className="pt-2">
      <div className="flex justify-between text-[11px] text-neutral-400">
        <span>Hips {hip}%</span>
        <span className="text-neutral-500" title="Quasi-static estimate from each joint's horizontal distance to the line of force through mid-foot. A mechanical estimate — not muscle activation, and not validated against force plates or EMG.">
          load split · estimate ⓘ
        </span>
        <span>Knees {100 - hip}%</span>
      </div>
      <div className="mt-1 flex h-1.5 gap-[2px] overflow-hidden rounded-full">
        <div className="rounded-l-full bg-[#8ab4ff]" style={{ width: `${hip}%` }} />
        <div className="flex-1 rounded-r-full bg-[#4a5b80]" />
      </div>
    </div>
  );
}

/** Compact live checklist for the latest rep: the core of the form checker. */
export function Checklist({ r }: { r: RepResult }) {
  const measured = r.checks.filter((c) => c.weight > 0 && c.status !== "na");
  const unseen = r.checks.filter((c) => c.weight > 0 && c.status === "na");
  // worst first, so the thing to fix is at the top
  const order = { fault: 0, warn: 1, good: 2, na: 3 } as const;
  const items = [...measured].sort((a, b) => order[a.status] - order[b.status] || (a.sub ?? 1) - (b.sub ?? 1));
  return (
    <>
    <ul className="divide-y divide-white/5">
      {items.map((c) => (
        <li key={c.id} className="flex items-center gap-2.5 py-1.5 text-sm">
          <StatusIcon s={c.status} size={15} />
          <span className={c.status === "na" ? "text-neutral-500" : "text-neutral-200"}>{c.label}</span>
          <span className="ml-auto max-w-[55%] truncate text-right text-xs text-neutral-400" title={c.display}>{c.display}</span>
        </li>
      ))}
    </ul>
    {unseen.length > 0 && (
      <details className="mt-2 text-xs text-neutral-500">
        <summary className="cursor-pointer select-none">{unseen.length} not measured from this angle</summary>
        <ul className="mt-1 space-y-1 pl-1">
          {unseen.map((c) => <li key={c.id}>{c.label}: {c.display}</li>)}
        </ul>
      </details>
    )}
    </>
  );
}

export function Stars({ n, streak }: { n: number; streak: number }) {
  return (
    <div className="flex items-center gap-3 text-sm">
      <span className="flex items-center gap-1 font-semibold text-[#ffd24a]"><span aria-hidden>★</span>{n} perfect</span>
      {streak > 1 && <span className="rounded-full bg-[#ffd24a]/10 px-2 py-0.5 text-xs text-[#ffd24a]">{streak} in a row</span>}
    </div>
  );
}
