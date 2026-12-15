"use client";

import { useState } from "react";
import { EXERCISES } from "@/lib/engine/exercises";
import { clearHistory, personalBest, type SetRecord } from "@/lib/history";
import { scoreStatus } from "./hud";

const FILL = { good: "#d7ff3a", warn: "#ffb020", fault: "#ff5d5d", na: "#474747" } as const;
const day = (t: number) => new Date(t).toLocaleDateString(undefined, { month: "short", day: "numeric" });

/** Your recorded scores: personal bests, trend per exercise, recurring fixes. Stored locally. */
export function Progress({ history }: { history: SetRecord[] }) {
  const [strict, setStrict] = useState(true);
  const list = history.filter((r) => r.strict === strict);
  const used = EXERCISES.filter((e) => list.some((r) => r.exercise === e.id));

  if (!history.length)
    return (
      <main className="flex flex-1 items-center justify-center p-8">
        <div className="max-w-md text-center">
          <h1 className="text-5xl font-medium tracking-[-0.04em]">No sets <em className="serif italic">yet.</em></h1>
          <p className="mt-2 text-sm text-mute">Finish a set on the Train tab and your score, perfect reps and the checks to work on are saved here — on this device only.</p>
        </div>
      </main>
    );

  return (
    <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-5 py-10 md:px-10">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="eyebrow">Stored on this device only</p><h1 className="mt-2 text-[clamp(2.4rem,6vw,5rem)] font-medium leading-none tracking-[-0.045em]">Your <em className="serif italic">progress</em></h1>
          <p className="text-sm text-mute">{history.length} sets recorded on this device.</p>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex gap-1 rounded-full bg-white/5 p-1 text-xs">
            {[true, false].map((v) => (
              <button key={String(v)} onClick={() => setStrict(v)} aria-pressed={strict === v}
                className={`rounded-full px-3 py-1 ${strict === v ? "bg-bone text-ink" : "text-bone/75"}`}>{v ? "Strict" : "Standard"}</button>
            ))}
          </div>
          <button
            onClick={() => { if (window.confirm("Delete all recorded sets from this browser? This can't be undone.")) clearHistory(); }}
            className="rounded-full bg-white/5 px-3 py-1.5 text-xs text-mute hover:text-white">
            Clear history
          </button>
        </div>
      </div>

      {!used.length && <p className="text-sm text-mute">No {strict ? "strict" : "standard"} sets yet.</p>}

      <div className="grid gap-4 md:grid-cols-2">
        {used.map((e) => {
          const sets = list.filter((r) => r.exercise === e.id).sort((a, b) => a.at - b.at);
          const pb = personalBest(list, e.id, strict);
          const recent = sets.slice(-16);
          const perfect = sets.reduce((s, r) => s + r.perfect, 0);
          const fixes = new Map<string, number>();
          for (const r of sets.slice(-10)) if (r.topFix) fixes.set(r.topFix, (fixes.get(r.topFix) ?? 0) + 1);
          const topFix = [...fixes.entries()].sort((a, b) => b[1] - a[1])[0];
          const first = sets.find((r) => r.score !== null)?.score;
          const last = [...sets].reverse().find((r) => r.score !== null)?.score;
          return (
            <section key={e.id} className="rounded-3xl bg-ink-2 p-6 ring-1 ring-white/[0.06]">
              <div className="flex items-start justify-between">
                <div>
                  <h2 className="text-lg font-semibold">{e.name}</h2>
                  <p className="text-xs text-mute">{sets.length} sets · {perfect} perfect reps</p>
                </div>
                <div className="text-right">
                  <div className="text-[10px] uppercase tracking-wider text-mute">Personal best</div>
                  <div className="text-5xl font-medium tabular-nums tracking-[-0.04em] text-volt">{pb?.score ?? "—"}</div>
                  {pb && <div className="text-[11px] text-mute">{day(pb.at)}</div>}
                </div>
              </div>
              <div className="mt-4 flex h-20 items-end gap-[3px]" role="img" aria-label={`Set scores: ${recent.map((r) => r.score ?? "not scored").join(", ")}`}>
                {recent.map((r) => (
                  <div key={r.id} className="flex h-full flex-1 flex-col justify-end" title={`${day(r.at)}: ${r.score ?? "not scored"}${r.perfect ? ` · ${r.perfect}★` : ""}`}>
                    <div className="w-full rounded-t-[4px]" style={{ height: `${r.score ?? 6}%`, background: FILL[scoreStatus(r.score)] }} />
                  </div>
                ))}
              </div>
              <div className="mt-1 flex justify-between text-[10px] text-dim">
                <span>{recent[0] && day(recent[0].at)}</span>
                <span>{recent.length > 1 && day(recent[recent.length - 1].at)}</span>
              </div>
              <div className="mt-3 space-y-1 text-sm">
                {first !== undefined && last !== undefined && sets.length > 1 && (
                  <p className="text-bone/75">First set {first} → latest {last}{last! > first! ? ` (+${last! - first!})` : ""}</p>
                )}
                {topFix && <p className="text-mute">Most frequent thing to fix: <span className="text-bone/90">{topFix[0]}</span> ({topFix[1]} of last {Math.min(10, sets.length)} sets)</p>}
              </div>
            </section>
          );
        })}
      </div>

      {list.length > 0 && (
        <section className="rounded-3xl bg-ink-2 p-6 ring-1 ring-white/[0.06]">
          <h2 className="mb-3 text-[11px] font-medium uppercase tracking-wider text-mute">Recent sets</h2>
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-mute">
              <tr><th className="py-1 font-normal">Date</th><th className="font-normal">Exercise</th><th className="font-normal">Reps</th><th className="font-normal">Perfect</th><th className="font-normal">Score</th><th className="hidden font-normal md:table-cell">Work on</th></tr>
            </thead>
            <tbody>
              {[...list].sort((a, b) => b.at - a.at).slice(0, 20).map((r) => (
                <tr key={r.id} className="border-t border-white/5">
                  <td className="py-2 text-mute">{day(r.at)}</td>
                  <td>{EXERCISES.find((e) => e.id === r.exercise)?.name ?? r.exercise}</td>
                  <td className="tabular-nums">{r.holdS ? `${Math.round(r.holdS)} s` : r.reps}</td>
                  <td className="tabular-nums text-[#ffd24a]">{r.perfect ? `★${r.perfect}` : "–"}</td>
                  <td className="font-semibold tabular-nums">{r.score ?? "—"}</td>
                  <td className="hidden text-mute md:table-cell">{r.topFix ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </main>
  );
}
