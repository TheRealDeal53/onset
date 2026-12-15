"use client";

import { useState } from "react";
import { ACCOUNT_NAME, signIn, type Account } from "@/lib/account";
import { EXERCISES } from "@/lib/engine/exercises";
import { personalBest, type SetRecord } from "@/lib/history";
import { scoreStatus } from "./hud";

const DAY = 86_400_000;
const FILL = { good: "#d7ff3a", warn: "#ffb020", fault: "#ff5d5d", na: "#474747" } as const;
const greeting = (now: number) => {
  const h = new Date(now).getHours();
  return h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
};

/** Consecutive days (ending today or yesterday) with at least one set, in local time. */
function dayStreak(list: SetRecord[], now = Date.now()): number {
  const key = (t: number) => new Date(t).toDateString();
  const days = new Set(list.map((r) => key(r.at)));
  let t = days.has(key(now)) ? now : now - DAY;
  let n = 0;
  while (days.has(key(t))) { n++; t -= DAY; }
  return n;
}

/** One-click sign-in. No password: the demo athlete is a local profile with sample sets. */
export function SignIn({ onDone, onBack }: { onDone: () => void; onBack: () => void }) {
  const go = (a: Account) => { signIn(a); onDone(); };
  return (
    <main className="relative flex flex-1 items-center justify-center px-5 pb-16 pt-28">
      <div className="anim-sheet w-full max-w-md">
        <p className="eyebrow">Sign in</p>
        <h1 className="mt-4 text-[clamp(2.6rem,7vw,4rem)] font-medium leading-[0.95] tracking-[-0.045em]">
          Straight to <em className="serif italic text-volt">your dashboard.</em>
        </h1>
        <p className="mt-5 text-[15px] leading-relaxed text-bone/65">
          No password, no email. The demo account comes with three weeks of sample sets so you can see
          progress tracking right away, and you can record your own sets on top.
        </p>
        <button onClick={() => go("demo")} autoFocus
          className="btn-volt group mt-10 flex w-full items-center justify-between rounded-2xl bg-volt px-6 py-5 text-left text-ink">
          <span>
            <span className="block text-lg font-semibold">Continue as Demo athlete</span>
            <span className="text-sm text-ink/70">One click · sample data included</span>
          </span>
          <span className="flex h-10 w-10 items-center justify-center rounded-full bg-ink text-volt transition-transform duration-500 group-hover:rotate-[-45deg]" aria-hidden>→</span>
        </button>
        <button onClick={() => go("local")}
          className="mt-3 flex w-full items-center justify-between rounded-2xl px-6 py-5 text-left ring-1 ring-white/12 transition hover:ring-white/35">
          <span>
            <span className="block text-lg font-medium">Use my own profile</span>
            <span className="text-sm text-mute">Starts empty · your sets only</span>
          </span>
          <span className="text-mute" aria-hidden>→</span>
        </button>
        <p className="mt-6 text-xs leading-relaxed text-dim">
          Profiles live only in this browser (local storage). Nothing is sent to a server, and video never leaves your device.
        </p>
        <button onClick={onBack} className="mt-8 text-sm text-mute underline-offset-4 hover:text-bone hover:underline">← Back to the overview</button>
      </div>
    </main>
  );
}

export function DashboardHead({ account, history, onDemo, onProgress }: { account: Account; history: SetRecord[]; onDemo: () => void; onProgress: () => void }) {
  const [now] = useState(() => Date.now()); // read once per visit, keeps render pure
  const week = history.filter((r) => now - r.at < 7 * DAY);
  const perfect = history.reduce((s, r) => s + r.perfect, 0);
  const squat = personalBest(history, "squat", true);
  const streak = dayStreak(history, now);
  const recent = [...history].sort((a, b) => a.at - b.at).slice(-14);
  const sample = history.some((r) => r.sample);
  const fixes = new Map<string, number>();
  for (const r of history.slice(-8)) if (r.topFix) fixes.set(r.topFix, (fixes.get(r.topFix) ?? 0) + 1);
  const topFix = [...fixes.entries()].sort((a, b) => b[1] - a[1])[0]?.[0];
  const first = recent.find((r) => r.score !== null)?.score ?? null;
  const last = [...recent].reverse().find((r) => r.score !== null)?.score ?? null;

  return (
    <section className="mx-auto w-full max-w-[1400px] px-5 pb-4 pt-28 md:px-10">
      <div className="anim-fade flex flex-wrap items-end justify-between gap-6">
        <div>
          <p className="eyebrow">Dashboard{account === "demo" ? " · demo account" : ""}</p>
          <h1 className="mt-3 text-[clamp(2.4rem,6vw,4.6rem)] font-medium leading-[0.95] tracking-[-0.045em]">
            {greeting(now)}, <em className="serif italic text-volt">{account === "demo" ? "athlete" : "lifter"}.</em>
          </h1>
        </div>
        <div className="flex flex-wrap gap-3">
          <button onClick={onDemo} className="rounded-full px-5 py-3 text-sm ring-1 ring-white/15 transition hover:ring-white/40">Watch a demo set</button>
          <a href="#setup" className="btn-volt rounded-full bg-volt px-6 py-3 text-sm font-semibold text-ink">Start a set ↓</a>
        </div>
      </div>

      {sample && (
        <p className="anim-fade mt-6 inline-flex items-center gap-2 rounded-full bg-white/[0.04] px-4 py-2 text-xs text-mute ring-1 ring-white/[0.06]">
          <span className="h-1.5 w-1.5 rounded-full bg-warn" /> {ACCOUNT_NAME[account]}: the earlier sets are generated sample data. Sets you record are real and saved here too.
        </p>
      )}

      <div className="anim-fade mt-10 grid grid-cols-2 gap-px overflow-hidden rounded-3xl bg-white/[0.07] ring-1 ring-white/[0.07] lg:grid-cols-4">
        {[
          [String(week.length), "sets this week"],
          [streak ? `${streak} day${streak > 1 ? "s" : ""}` : "—", "training streak"],
          [squat?.score != null ? String(squat.score) : "—", "best strict squat"],
          [`★ ${perfect}`, "perfect reps, all time"],
        ].map(([big, small]) => (
          <div key={small} className="bg-ink-2 p-6">
            <div className="text-4xl font-medium tabular-nums tracking-[-0.04em]">{big}</div>
            <div className="mt-2 text-xs text-mute">{small}</div>
          </div>
        ))}
      </div>

      <div className="anim-fade mt-4 grid gap-4 lg:grid-cols-[1.6fr_1fr]">
        <div className="rounded-3xl bg-ink-2 p-6 ring-1 ring-white/[0.06]">
          <div className="flex items-baseline justify-between">
            <h2 className="eyebrow">Recent sets</h2>
            {first !== null && last !== null && recent.length > 1 && (
              <span className="text-sm text-bone/70">{first} → <b className="font-medium text-volt">{last}</b></span>
            )}
          </div>
          {recent.length ? (
            <div className="mt-5 flex h-28 items-end gap-[3px]" role="img" aria-label={`Recent set scores: ${recent.map((r) => r.score ?? "not scored").join(", ")}`}>
              {recent.map((r) => (
                <div key={r.id} className="flex h-full flex-1 flex-col justify-end" title={`${EXERCISES.find((e) => e.id === r.exercise)?.name ?? r.exercise}: ${r.score ?? "not scored"}`}>
                  <div className="w-full rounded-t-[5px]" style={{ height: `${r.score ?? 6}%`, background: FILL[scoreStatus(r.score)], opacity: r.sample ? 0.55 : 1 }} />
                </div>
              ))}
            </div>
          ) : (
            <p className="mt-5 text-sm text-mute">No sets yet. Start one below and it shows up here.</p>
          )}
        </div>
        <div className="flex flex-col justify-between rounded-3xl bg-ink-2 p-6 ring-1 ring-white/[0.06]">
          <div>
            <h2 className="eyebrow">Work on next</h2>
            <p className="mt-4 text-2xl font-medium tracking-[-0.02em]">{topFix ?? "Nothing flagged lately"}</p>
            <p className="mt-1 text-sm text-mute">{topFix ? "The check that came up most in your last sets." : "Your recent sets were clean."}</p>
          </div>
          <button onClick={onProgress} className="mt-6 self-start text-sm text-bone/80 underline decoration-bone/30 underline-offset-4 hover:text-bone">Full progress →</button>
        </div>
      </div>
    </section>
  );
}
