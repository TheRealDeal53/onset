"use client";

import type { Exercise } from "@/lib/engine/exercises";
import type { Check, RepResult, Status } from "@/lib/engine/form";
import type { Snapshot } from "@/lib/engine/session";
import { AlertCard, RepBars, ScoreRing, StatusIcon, CheckRow } from "./hud";

const lost = (c: Check) => (c.status === "na" || c.status === "good" ? 0 : c.weight * (1 - (c.sub ?? (c.status === "warn" ? 0.5 : 0))));

/** End-of-set report: score, what to fix first, fatigue onset, first vs last rep. */
export function Summary({ ex, snap, onClose, onAgain, onProgress, newBest, saved }: { ex: Exercise; snap: Snapshot; onClose: () => void; onAgain: () => void; onProgress: () => void; newBest: boolean; saved: boolean }) {
  const scored = snap.reps.filter((r) => r.reliable);
  // per check: how often it was good / warn / fault, and total points it cost
  const byCheck = new Map<string, { label: string; n: Record<Status, number>; cost: number; tip?: string; worst?: Check }>();
  for (const r of scored)
    for (const c of r.checks) {
      if (c.status === "na") continue;
      const e = byCheck.get(c.id) ?? { label: c.label, n: { good: 0, warn: 0, fault: 0 }, cost: 0 };
      e.n[c.status]++;
      e.cost += lost(c);
      if (lost(c) > 0) e.tip = c.tip;
      byCheck.set(c.id, e);
    }
  const fixes = [...byCheck.values()].filter((e) => e.cost > 0).sort((a, b) => b.cost - a.cost).slice(0, 3);
  const first = scored[0];
  const last = scored[scored.length - 1];
  const unit = ex.kind === "hold" ? "block" : "rep";

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-black/70 p-4 backdrop-blur-sm" role="dialog" aria-modal="true" aria-label="Set summary">
      <div className="mx-auto max-w-3xl rounded-3xl bg-[#191919] p-6 ring-1 ring-white/10 md:p-8">
        <div className="flex flex-wrap items-center gap-6">
          <ScoreRing score={snap.setScore} size={148} />
          <div className="flex-1">
            <div className="text-xs uppercase tracking-wider text-neutral-500">Set complete · {ex.name}</div>
            <div className="mt-1 text-3xl font-semibold tracking-tight">
              {ex.kind === "hold" ? `${Math.round(snap.holdS)} s held` : `${snap.reps.length} reps`}
            </div>
            <div className="mt-1 text-sm text-neutral-400">
              {scored.length} scored{snap.reps.length - scored.length ? ` · ${snap.reps.length - scored.length} withheld (tracking unclear)` : ""}
              {scored.length > 1 && ` · best ${Math.max(...scored.map((r) => r.score!))} · lowest ${Math.min(...scored.map((r) => r.score!))}`}
            </div>
          </div>
        </div>

        {(newBest || snap.perfect > 0) && (
          <div className="anim-pop mt-5 flex flex-wrap gap-2">
            {newBest && <span className="rounded-full bg-[#0aac23]/20 px-3 py-1 text-sm font-semibold text-[#6fe07a]">New personal best</span>}
            {snap.strict && snap.perfect > 0 && (
              <span className="rounded-full bg-[#ffd24a]/15 px-3 py-1 text-sm font-semibold text-[#ffd24a]">
                ★ {snap.perfect} perfect {snap.perfect === 1 ? "rep" : "reps"}{snap.bestStreak > 1 ? ` · best streak ${snap.bestStreak}` : ""}
              </span>
            )}
          </div>
        )}
        <div className="mt-6"><RepBars reps={snap.reps} alerts={snap.alerts} /></div>

        <h2 className="mt-8 text-sm font-medium uppercase tracking-wider text-neutral-500">Fix first</h2>
        {fixes.length ? (
          <ol className="mt-3 space-y-2">
            {fixes.map((f, i) => (
              <li key={f.label} className="flex gap-3 rounded-xl bg-[#202020] p-3">
                <span className="text-lg font-semibold text-neutral-500">{i + 1}</span>
                <div className="text-sm">
                  <div className="font-medium">{f.label} <span className="font-normal text-neutral-400">· off on {f.n.warn + f.n.fault} of {scored.length} {unit}s</span></div>
                  <div className="text-neutral-300">{f.tip}</div>
                </div>
              </li>
            ))}
          </ol>
        ) : (
          <p className="mt-3 text-sm text-neutral-300">Nothing to fix — every measured check was in range.</p>
        )}

        {snap.alerts.length > 0 && (
          <>
            <h2 className="mt-8 text-sm font-medium uppercase tracking-wider text-neutral-500">Form breakdown with fatigue</h2>
            <p className="mt-1 text-xs text-neutral-500">Compared with your first 3 {unit}s; flagged once a change held for 2 {unit}s in a row.</p>
            <div className="mt-3 space-y-2">{snap.alerts.map((a) => <AlertCard key={a.id} a={a} />)}</div>
          </>
        )}

        <h2 className="mt-8 text-sm font-medium uppercase tracking-wider text-neutral-500">Every check</h2>
        <table className="mt-3 w-full text-sm">
          <thead className="text-left text-xs text-neutral-500">
            <tr><th className="py-1 font-normal">Check</th><th className="font-normal">Good</th><th className="font-normal">Fix</th><th className="font-normal">Fault</th></tr>
          </thead>
          <tbody>
            {[...byCheck.values()].map((e) => (
              <tr key={e.label} className="border-t border-white/5">
                <td className="py-2">{e.label}</td>
                {(["good", "warn", "fault"] as Status[]).map((s) => (
                  <td key={s} className="tabular-nums"><span className="inline-flex items-center gap-1.5">{e.n[s] > 0 && <StatusIcon s={s} size={14} />}{e.n[s]}</span></td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>

        {first && last && first !== last && (
          <>
            <h2 className="mt-8 text-sm font-medium uppercase tracking-wider text-neutral-500">First vs last {unit}</h2>
            <div className="mt-3 grid gap-3 md:grid-cols-2">
              <RepColumn title={`#${first.index} · ${first.score}`} r={first} />
              <RepColumn title={`#${last.index} · ${last.score}`} r={last} />
            </div>
          </>
        )}

        <div className="mt-8 flex flex-wrap justify-end gap-2">
          {saved && <span className="mr-auto self-center text-xs text-neutral-500">Saved to Progress on this device.</span>}
          {saved && <button onClick={onProgress} className="rounded-full bg-white/5 px-5 py-2 text-sm hover:bg-white/10">View progress</button>}
          <button onClick={onClose} className="rounded-full bg-white/5 px-5 py-2 text-sm hover:bg-white/10">Close</button>
          <button onClick={onAgain} className="rounded-full bg-[#0aac23] px-5 py-2 text-sm font-semibold text-white hover:brightness-110">Another set</button>
        </div>
        <p className="mt-4 text-xs text-neutral-500">
          Scores are coaching heuristics from 2D keypoints with the thresholds shown beside each check — not a medical or injury assessment.
        </p>
      </div>
    </div>
  );
}

function RepColumn({ title, r }: { title: string; r: RepResult }) {
  return (
    <div className="rounded-xl bg-[#202020] p-3">
      <div className="mb-1 font-semibold">{title}</div>
      <ul>{r.checks.filter((c) => c.status !== "na").map((c) => <CheckRow key={c.id} c={c} />)}</ul>
    </div>
  );
}
