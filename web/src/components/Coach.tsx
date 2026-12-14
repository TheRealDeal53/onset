"use client";

import { useCallback, useState, useSyncExternalStore } from "react";
import { EXERCISES, exerciseById, type Exercise } from "@/lib/engine/exercises";
import type { RepResult } from "@/lib/engine/form";
import type { Snapshot } from "@/lib/engine/session";
import { personalBest, saveSet, useHistory, type SetRecord } from "@/lib/history";
import { usePref } from "@/lib/prefs";
import { useLiveCoach } from "@/lib/useLiveCoach";
import { AlertCard, Checklist, CueBanner, Meter, RepBars, RepCard, ScoreRing, Stars, StatusIcon, scoreStatus } from "./hud";
import { Progress } from "./Progress";
import { Summary } from "./Summary";

type Tab = "train" | "progress";
const noop = () => () => {};

export default function Coach() {
  // ?demo=squat etc. only adds a secondary "demo" button for testing; the camera is always the main path
  const demoParam = useSyncExternalStore(noop, () => new URLSearchParams(window.location.search).get("demo"), () => null);
  const [tab, setTab] = useState<Tab>("train");
  const [picked, setPicked] = useState("squat");
  const [strict, setStrict] = usePref("strict", true);
  const [voice, setVoice] = usePref("voice", false);
  const [mode, setMode] = useState<"camera" | "demo">("camera");
  const [done, setDone] = useState<{ snap: Snapshot; record: SetRecord | null; newBest: boolean } | null>(null);
  const history = useHistory();
  const { videoRef, canvasRef, state, status, error, notice, snap, start: startCoach, stop: stopCoach } = useLiveCoach(voice);
  const ex = exerciseById(picked);
  const live = state !== "idle";

  const start = useCallback((demo: string | null = null) => {
    setDone(null);
    setTab("train");
    setMode(demo ? "demo" : "camera");
    void startCoach(ex, strict, demo);
  }, [startCoach, ex, strict]);

  const end = useCallback(() => {
    const s = stopCoach();
    if (s && s.reps.length) {
      const saved = mode === "demo" ? { record: null, newBest: false } : saveSet(ex.id, s);
      setDone({ snap: s, ...saved });
    }
  }, [stopCoach, mode, ex.id]);

  return (
    <div className="flex min-h-dvh flex-col bg-[#0f0f10] text-neutral-100">
      <header className="sticky top-0 z-30 flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-white/5 bg-[#0f0f10]/85 px-4 py-3 backdrop-blur md:px-6">
        <span className="text-lg font-bold tracking-[0.2em]">ONSET</span>
        {!live && (
          <nav className="flex gap-1 rounded-full bg-white/5 p-1 text-sm" aria-label="Sections">
            {([["train", "Workout"], ["progress", "My progress"]] as const).map(([t, label]) => (
              <button key={t} onClick={() => setTab(t)}
                className={`rounded-full px-4 py-1.5 transition ${tab === t ? "bg-white text-black" : "text-neutral-300 hover:text-white"}`}>
                {label}
              </button>
            ))}
          </nav>
        )}
        {live && <span className="text-sm text-neutral-400">{ex.name} · {strict ? "strict" : "relaxed"} grading</span>}
        <div className="ml-auto flex items-center gap-2">
          <button onClick={() => setVoice(!voice)} aria-pressed={voice}
            title={voice ? "Voice reads one short line after each rep" : "Voice is off"}
            className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 text-sm transition ${voice ? "bg-white/15 text-white" : "bg-white/5 text-neutral-400 hover:text-white"}`}>
            <SpeakerIcon on={voice} />
            Voice {voice ? "on" : "off"}
          </button>
          {live && (
            <button onClick={end} className="rounded-full bg-[#dc3c3d] px-5 py-1.5 text-sm font-semibold text-white transition hover:brightness-110">
              End set
            </button>
          )}
        </div>
      </header>

      {tab === "progress" && !live ? (
        <Progress history={history} />
      ) : (
        <main className={`flex-1 p-4 md:p-6 ${live ? "grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_380px]" : ""}`}>
          {/* The stage stays mounted (hidden while idle) so the camera can attach straight away. */}
          <section className={`relative aspect-video max-h-[calc(100dvh-7rem)] w-full overflow-hidden rounded-3xl bg-black ring-1 ring-white/5 lg:sticky lg:top-20 ${live ? "" : "hidden"}`}>
            <div className={`absolute inset-0 ${mode === "demo" ? "" : "-scale-x-100"}`}>
              <video ref={videoRef} playsInline muted className={`absolute inset-0 h-full w-full object-contain ${live && mode === "camera" ? "" : "invisible"}`} />
              <canvas ref={canvasRef} className="absolute inset-0 h-full w-full object-contain" />
            </div>
            {state === "loading" && (
              <div className="anim-fade absolute inset-0 flex items-center justify-center bg-black/60">
                <div className="flex items-center gap-3 rounded-2xl bg-[#18181a] px-5 py-3 text-sm">
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/20 border-t-white" />
                  {status || "Starting…"}
                </div>
              </div>
            )}
            {state === "live" && snap && <StageHud ex={ex} snap={snap} notice={notice} />}
          </section>

          {live ? (
            <aside className="flex flex-col gap-3">{snap && <LivePanel ex={ex} snap={snap} />}</aside>
          ) : (
            <Setup ex={ex} picked={picked} onPick={setPicked} strict={strict} setStrict={setStrict} error={error}
              history={history} onStart={() => start()} demo={demoParam} onDemo={() => start(demoParam)} />
          )}
        </main>
      )}

      {done && (
        <Summary ex={ex} snap={done.snap} newBest={done.newBest} saved={!!done.record}
          onClose={() => setDone(null)} onAgain={() => start(mode === "demo" ? demoParam : null)}
          onProgress={() => { setDone(null); setTab("progress"); }} />
      )}
    </div>
  );
}

function SpeakerIcon({ on }: { on: boolean }) {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
      <path d="M11 5 6 9H2v6h4l5 4V5z" fill="currentColor" />
      {on ? <path d="M15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14" /> : <path d="m22 9-6 6M16 9l6 6" />}
    </svg>
  );
}

function Panel({ title, right, children }: { title?: string; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="rounded-2xl bg-[#18181a] p-4 ring-1 ring-white/5">
      {title && (
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-[11px] font-medium uppercase tracking-wider text-neutral-500">{title}</h2>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="flex gap-4">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-white/10 text-sm font-semibold">{n}</div>
      <div className="min-w-0 flex-1">
        <h2 className="mb-3 text-base font-semibold">{title}</h2>
        {children}
      </div>
    </section>
  );
}

/* ---------------- setup: three steps, one button ---------------- */

function Setup(props: {
  ex: Exercise; picked: string; onPick: (id: string) => void; strict: boolean; setStrict: (v: boolean) => void;
  error: string; history: SetRecord[]; onStart: () => void; demo: string | null; onDemo: () => void;
}) {
  const { ex, picked, onPick, strict, setStrict, error, history, onStart, demo, onDemo } = props;
  const pb = personalBest(history, ex.id, strict);
  return (
    <div className="anim-fade mx-auto w-full max-w-3xl space-y-7 rounded-3xl bg-[#18181a] p-5 ring-1 ring-white/5 md:p-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight md:text-3xl">Live form check</h1>
        <p className="mt-1 text-sm text-neutral-400">Your camera watches each rep and tells you, as you go, what to fix. Video stays on this device.</p>
      </div>

      <Step n={1} title="Pick an exercise">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {EXERCISES.map((e) => {
            const best = personalBest(history, e.id, strict);
            const on = e.id === picked;
            return (
              <button key={e.id} onClick={() => onPick(e.id)} aria-pressed={on}
                className={`rounded-xl p-3 text-left ring-1 transition ${on ? "bg-white/10 ring-white/50" : "bg-white/[0.03] ring-white/5 hover:bg-white/[0.06]"}`}>
                <div className="text-sm font-semibold">{e.name}</div>
                <div className="mt-1 text-[11px] text-neutral-500">{best ? `Your best: ${best.score}` : " "}</div>
              </button>
            );
          })}
        </div>
      </Step>

      <Step n={2} title="How strict?">
        <div className="grid gap-2 sm:grid-cols-2">
          {([[true, "Strict", "For perfect form. Only clean reps go green and earn a ★."], [false, "Relaxed", "Everyday coaching. Flags the bigger problems."]] as const).map(([v, label, text]) => (
            <button key={label} onClick={() => setStrict(v)} aria-pressed={strict === v}
              className={`rounded-xl p-3 text-left ring-1 transition ${strict === v ? "bg-white/10 ring-white/50" : "bg-white/[0.03] ring-white/5 hover:bg-white/[0.06]"}`}>
              <div className="text-sm font-semibold">{label}</div>
              <div className="mt-0.5 text-xs text-neutral-400">{text}</div>
            </button>
          ))}
        </div>
      </Step>

      <Step n={3} title="Set up your camera">
        <ul className="grid gap-2 text-sm text-neutral-300 sm:grid-cols-3">
          <Tip icon="↔">Phone at about <b>hip height</b>, <b>2–3 m</b> back, so shoulders to knees are in view.</Tip>
          <Tip icon="◐">{ex.bestView === "side" ? <>Turn <b>side-on</b> (or at 45°) to the camera.</> : <>Face the camera <b>front-on</b>.</>}</Tip>
          <Tip icon="✋">When it says so, <b>stand still for a second</b>. Then just start your reps.</Tip>
        </ul>
      </Step>

      {error && (
        <div role="alert" ref={(el) => el?.scrollIntoView({ block: "center", behavior: "smooth" })} className="rounded-2xl bg-[#dc3c3d]/15 p-4 text-sm text-[#f3b0b0] ring-1 ring-[#dc3c3d]/40">
          <div className="font-semibold text-[#ffd0d0]">The camera didn&apos;t start</div>
          <p className="mt-1">{error}</p>
          <p className="mt-2 text-xs text-[#e7a3a3]">Tip: look for a camera icon in your browser&apos;s address bar to allow access, close other apps using the camera, then press Start again.</p>
        </div>
      )}

      <div className="flex flex-col items-center gap-3">
        <button onClick={onStart} className="flex w-full items-center justify-center gap-2 rounded-2xl bg-[#0aac23] py-4 text-lg font-semibold text-white transition hover:brightness-110 sm:w-auto sm:px-16">
          <span aria-hidden>●</span> {error ? "Try again" : `Start camera · ${ex.name}`}
        </button>
        <p className="text-xs text-neutral-500">
          {pb ? <>Score to beat: <b className="text-neutral-300">{pb.score}</b>{strict && pb.perfect ? ` · ${pb.perfect}★` : ""}</> : "Your browser will ask to use the camera. Nothing is recorded or uploaded."}
        </p>
        {demo && (
          <button onClick={onDemo} className="text-xs text-neutral-500 underline-offset-2 hover:text-neutral-300 hover:underline">
            Developer: run the synthetic demo instead ({demo})
          </button>
        )}
      </div>
    </div>
  );
}

function Tip({ icon, children }: { icon: string; children: React.ReactNode }) {
  return (
    <li className="flex gap-2.5 rounded-xl bg-white/[0.03] p-3">
      <span className="text-neutral-500" aria-hidden>{icon}</span>
      <span>{children}</span>
    </li>
  );
}

/* ---------------- live ---------------- */

function StageHud({ ex, snap, notice }: { ex: Exercise; snap: Snapshot; notice: string }) {
  const last = snap.reps[snap.reps.length - 1];
  const fresh = last && snap.elapsedS - last.t1 < 3.2;
  const slow = snap.fps > 0 && snap.fps < 15;
  return (
    <>
      <div className="absolute left-3 top-3 flex max-w-[65%] flex-col gap-2">
        <div className="flex w-fit items-center gap-2 rounded-full bg-black/60 px-3 py-1.5 text-xs backdrop-blur">
          <StatusIcon s={!snap.tracking.ok ? "fault" : snap.hint ? "warn" : "good"} size={14} />
          <span>{!snap.tracking.ok ? "Can't see you" : snap.hint ? "Partly in view" : "Tracking you"}</span>
          {slow && <span className="text-[#fbd56b]">· slow device</span>}
        </div>
        {!snap.tracking.ok && snap.tracking.reason && (
          <div className="anim-fade w-fit rounded-xl bg-[#dc3c3d]/90 px-3 py-2 text-sm font-medium text-white">{snap.tracking.reason}</div>
        )}
        {snap.tracking.ok && snap.hint && (
          <div className="anim-fade w-fit max-w-md rounded-xl bg-black/70 px-3 py-2 text-xs text-[#fbd56b] ring-1 ring-[#fbb315]/40 backdrop-blur">{snap.hint}</div>
        )}
        {notice && <div className="w-fit max-w-md rounded-xl bg-black/70 px-3 py-2 text-xs text-neutral-300 backdrop-blur">{notice}</div>}
      </div>

      <div className="absolute right-3 top-3 flex items-stretch gap-2">
        {snap.strict && snap.perfect > 0 && (
          <div className="rounded-2xl bg-black/60 px-3 py-2 text-center backdrop-blur">
            <div className="text-2xl font-semibold text-[#ffd24a]">★{snap.perfect}</div>
            <div className="text-[10px] uppercase tracking-wider text-neutral-400">perfect</div>
          </div>
        )}
        <div className="rounded-2xl bg-black/60 px-4 py-2 text-right backdrop-blur">
          <div className="text-3xl font-semibold tabular-nums">{ex.kind === "hold" ? `${Math.floor(snap.holdS)}s` : snap.reps.length}</div>
          <div className="text-[10px] uppercase tracking-wider text-neutral-400">{ex.kind === "hold" ? "held" : "reps"}</div>
        </div>
      </div>

      {snap.stage !== "active" && <Positioning ex={ex} snap={snap} />}
      {fresh && <RepToast key={last.index} r={last} hold={ex.kind === "hold"} />}

      <div className="absolute inset-x-0 bottom-4">
        <CueBanner cues={snap.cues} />
      </div>
    </>
  );
}

/** Before the set: a checklist that says exactly what to fix about the setup. */
function Positioning({ ex, snap }: { ex: Exercise; snap: Snapshot }) {
  const found = snap.tracking.quality > 0.05;
  const visible = snap.tracking.ok;
  const angleOk = ex.views.includes(snap.view);
  const best = ex.bestView === "side" ? snap.view !== "front" : snap.view === "front";
  const items: [boolean | "warn", string][] = [
    [found, found ? "I can see you" : "Step into the picture"],
    [visible, visible ? "Your body is in view" : snap.tracking.reason ?? "Step back so I can see shoulders to knees"],
    [angleOk ? (best ? true : "warn") : false, angleOk
      ? best ? "Good camera angle" : `This angle works — turn ${ex.bestView}-on for more checks`
      : `Turn ${ex.bestView}-on to the camera`],
    [snap.calib >= 1, snap.stage === "calibrating" ? `Hold still… ${ex.start.toLowerCase()}` : "Then hold still for a second"],
  ];
  return (
    <div className="anim-fade absolute inset-0 flex items-center justify-center p-4">
      <div className="w-full max-w-sm rounded-3xl bg-black/75 p-5 ring-1 ring-white/10 backdrop-blur">
        <div className="text-sm font-semibold">Getting ready</div>
        <ul className="mt-3 space-y-2.5">
          {items.map(([ok, text], i) => (
            <li key={i} className="flex items-center gap-3 text-sm">
              <StatusIcon s={ok === true ? "good" : ok === "warn" ? "warn" : "na"} size={18} />
              <span className={ok === true ? "text-neutral-100" : "text-neutral-300"}>{text}</span>
            </li>
          ))}
        </ul>
        <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-white/10">
          <div className="h-full rounded-full bg-white transition-[width] duration-150" style={{ width: `${snap.calib * 100}%` }} />
        </div>
      </div>
    </div>
  );
}

function RepToast({ r, hold }: { r: RepResult; hold: boolean }) {
  const s = scoreStatus(r.score);
  const color = r.perfect ? "#ffd24a" : s === "good" ? "#53c556" : s === "warn" ? "#fbb315" : s === "fault" ? "#f0605f" : "#8a8a8a";
  return (
    <div className="anim-pop pointer-events-none absolute left-1/2 top-[14%] -translate-x-1/2 text-center">
      <div className="text-xs uppercase tracking-[0.2em] text-neutral-300">{hold ? "Block" : "Rep"} {r.index}</div>
      <div className="text-7xl font-bold tabular-nums drop-shadow-[0_2px_12px_rgba(0,0,0,0.8)]" style={{ color }}>
        {r.score ?? "—"}
      </div>
      {r.perfect && <div className="mt-1 text-sm font-semibold tracking-wider text-[#ffd24a]">★ PERFECT</div>}
    </div>
  );
}

function LivePanel({ ex, snap }: { ex: Exercise; snap: Snapshot }) {
  const last = snap.reps[snap.reps.length - 1];
  const fatigueTitles = Object.fromEntries(ex.drift.map((d) => [d.id, d.title]));
  const fb = snap.cues.find((c) => c.id === "fb");
  const tip = fb?.text.split(" — ").slice(1).join(" — ");
  return (
    <>
      <Panel>
        <div className="flex items-center gap-4">
          <ScoreRing score={snap.setScore} size={104} />
          <div className="min-w-0 flex-1 space-y-1.5">
            <div className="text-xs text-neutral-400">Set score</div>
            {snap.strict && <Stars n={snap.perfect} streak={snap.streak} />}
            {!snap.reps.length && <div className="text-xs text-neutral-400">Do your first rep — the score appears when you stand back up.</div>}
          </div>
        </div>
        {snap.reps.length > 0 && <div className="mt-4"><RepBars reps={snap.reps} alerts={snap.alerts} /></div>}
      </Panel>

      {last && (
        <Panel title={`Last ${ex.kind === "hold" ? "block" : "rep"} (${last.index})`} right={last.perfect ? <span className="text-xs font-semibold text-[#ffd24a]">★ Perfect</span> : undefined}>
          {(tip || last.withheld) && (
            <p key={last.index} className="anim-fade mb-3 rounded-xl bg-white/[0.05] px-3 py-2.5 text-[15px] leading-snug text-white">
              {last.withheld ?? tip}
            </p>
          )}
          <Checklist r={last} />
        </Panel>
      )}

      {snap.alerts.length > 0 && (
        <Panel title="Form is slipping">
          <div className="space-y-2">{snap.alerts.map((a) => <AlertCard key={a.id} a={a} />)}</div>
        </Panel>
      )}

      <Panel title="Right now">
        <div className="space-y-3">{snap.live.map((m) => <Meter key={m.id} m={m} />)}</div>
      </Panel>

      {snap.reps.length > 1 && (
        <details className="group rounded-2xl bg-[#18181a] p-4 ring-1 ring-white/5">
          <summary className="cursor-pointer select-none text-[11px] font-medium uppercase tracking-wider text-neutral-500">Earlier reps ({snap.reps.length - 1})</summary>
          <div className="mt-3 max-h-[360px] space-y-2 overflow-y-auto pr-1">
            {[...snap.reps].reverse().slice(1).map((r) => <RepCard key={r.index} r={r} fatigueTitles={fatigueTitles} />)}
          </div>
        </details>
      )}
    </>
  );
}
