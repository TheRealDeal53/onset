"use client";

import { useCallback, useRef, useState } from "react";
import { ACCOUNT_NAME, signIn, signOut, useAccount, type Account } from "@/lib/account";
import { EXERCISES, exerciseById, type Exercise } from "@/lib/engine/exercises";
import type { MlRead, RepResult } from "@/lib/engine/form";
import type { Snapshot } from "@/lib/engine/session";
import { personalBest, saveSet, useHistory, type SetRecord } from "@/lib/history";
import evidence from "@/lib/ml/evidence.json";
import { FAULT_TEXT } from "@/lib/ml/squat";
import { usePref } from "@/lib/prefs";
import { useLiveCoach } from "@/lib/useLiveCoach";
import { DashboardHead, SignIn } from "./Dashboard";
import { AlertCard, Checklist, CueBanner, Meter, RepBars, RepCard, ScoreRing, Stars, StatusIcon, scoreStatus } from "./hud";
import { Evidence, Footer, Hero, Marquee, Method, Pictogram, useReveal } from "./Landing";
import { Progress } from "./Progress";
import { Summary } from "./Summary";

type Tab = "train" | "progress";

export default function Coach() {
  const account = useAccount();
  const [signingIn, setSigningIn] = useState(false);
  const [tab, setTab] = useState<Tab>("train");
  const [picked, setPicked] = useState("squat");
  const [strict, setStrict] = usePref("strict", true);
  const [voice, setVoice] = usePref("voice", false);
  const [personal, setPersonal] = usePref("personal", true);
  const [mode, setMode] = useState<"camera" | "demo">("camera");
  const [done, setDone] = useState<{ snap: Snapshot; record: SetRecord | null; newBest: boolean } | null>(null);
  const history = useHistory();
  const { videoRef, canvasRef, state, status, error, notice, snap, start: startCoach, stop: stopCoach } = useLiveCoach(voice);
  const ex = exerciseById(picked);
  const live = state !== "idle";
  const setupRef = useRef<HTMLDivElement>(null);

  const start = useCallback((demo: string | null = null, which: Exercise = ex) => {
    setDone(null);
    setTab("train");
    setMode(demo ? "demo" : "camera");
    window.scrollTo({ top: 0 });
    void startCoach(which, strict, demo, which.id === "squat" && personal);
  }, [startCoach, ex, strict, personal]);

  const demo = useCallback(() => {
    // the synthetic lifter exists for squat and push-up; other exercises demo the squat
    const which = ex.id === "pushup" ? ex : exerciseById("squat");
    setPicked(which.id);
    start(which.id === "pushup" ? "pushup" : "squat", which);
  }, [ex, start]);

  const end = useCallback(() => {
    const s = stopCoach();
    if (s && s.reps.length) {
      const saved = mode === "demo" ? { record: null, newBest: false } : saveSet(ex.id, s);
      setDone({ snap: s, ...saved });
    }
  }, [stopCoach, mode, ex.id]);

  const enterDemo = () => { signIn("demo"); setSigningIn(false); setTab("train"); window.scrollTo({ top: 0 }); };
  const leave = () => { signOut(); setTab("train"); window.scrollTo({ top: 0 }); };
  const setupEl = (
    <div ref={setupRef} className="scroll-mt-16">
      <Setup ex={ex} picked={picked} onPick={setPicked} strict={strict} setStrict={setStrict} personal={personal} setPersonal={setPersonal}
        error={error} history={history} onStart={() => start()} onDemo={demo} compact={!!account} />
    </div>
  );

  return (
    <div className="flex min-h-dvh flex-col">
      <Nav live={live} ex={ex} strict={strict} tab={tab} setTab={setTab} voice={voice} setVoice={setVoice} onEnd={end} demo={mode === "demo"}
        account={account} signingIn={signingIn} onSignIn={() => { setSigningIn(true); window.scrollTo({ top: 0 }); }} onSignOut={leave} />

      {/* the stage stays mounted (hidden while idle) so the camera can attach straight away */}
      <main className={live ? "grid flex-1 items-start gap-4 px-3 pb-4 pt-[76px] md:px-5 lg:grid-cols-[minmax(0,1fr)_400px]" : "hidden"}>
        <section className="relative aspect-video max-h-[calc(100dvh-96px)] w-full overflow-hidden rounded-[28px] bg-black ring-1 ring-white/[0.06] lg:sticky lg:top-[76px]">
          <div className={`absolute inset-0 ${mode === "demo" ? "" : "-scale-x-100"}`}>
            <video ref={videoRef} playsInline muted className={`absolute inset-0 h-full w-full object-contain ${live && mode === "camera" ? "" : "invisible"}`} />
            <canvas ref={canvasRef} className="absolute inset-0 h-full w-full object-contain" />
          </div>
          {state === "loading" && (
            <div className="anim-fade absolute inset-0 flex items-center justify-center bg-black/70">
              <div className="flex items-center gap-3 rounded-full bg-ink-3 px-5 py-3 text-sm ring-1 ring-white/10">
                <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/20 border-t-volt" />
                {status || "Starting…"}
              </div>
            </div>
          )}
          {state === "live" && snap && <StageHud ex={ex} snap={snap} notice={notice} demo={mode === "demo"} />}
        </section>
        {live && <aside className="flex flex-col gap-3">{snap && <LivePanel ex={ex} snap={snap} />}</aside>}
      </main>

      {!live && !account && signingIn && <SignIn onDone={() => { setSigningIn(false); setTab("train"); window.scrollTo({ top: 0 }); }} onBack={() => setSigningIn(false)} />}

      {!live && account && tab === "progress" && <div className="pt-20"><Progress history={history} /></div>}

      {!live && account && tab === "train" && (
        <>
          <DashboardHead account={account} history={history} onDemo={demo} onProgress={() => { setTab("progress"); window.scrollTo({ top: 0 }); }} />
          {setupEl}
          <Footer />
        </>
      )}

      {!live && !account && !signingIn && (
        <>
          <Hero onStart={enterDemo} onDemo={demo} />
          <Marquee />
          {setupEl}
          <Method />
          <Evidence />
          <Footer />
        </>
      )}

      {done && (
        <Summary ex={ex} snap={done.snap} newBest={done.newBest} saved={!!done.record}
          onClose={() => setDone(null)} onAgain={() => (mode === "demo" ? demo() : start())}
          onProgress={() => { setDone(null); setTab("progress"); }} />
      )}
    </div>
  );
}

/* ---------------- nav ---------------- */

function Nav(p: {
  live: boolean; ex: Exercise; strict: boolean; tab: Tab; setTab: (t: Tab) => void; voice: boolean; setVoice: (v: boolean) => void;
  onEnd: () => void; demo: boolean; account: Account | null; signingIn: boolean; onSignIn: () => void; onSignOut: () => void;
}) {
  return (
    <header className="fixed inset-x-0 top-0 z-40 flex h-[64px] items-center gap-4 px-4 md:px-8">
      <div className="pointer-events-none absolute inset-0 bg-ink/70 backdrop-blur-xl [mask-image:linear-gradient(to_bottom,black_60%,transparent)]" aria-hidden />
      <button onClick={() => { p.setTab("train"); window.scrollTo({ top: 0, behavior: "smooth" }); }} disabled={p.live}
        className="relative flex items-center gap-1.5 text-xl font-semibold tracking-[-0.04em]">
        onset<span className="h-1.5 w-1.5 translate-y-1 rounded-full bg-volt" />
      </button>
      {!p.live ? (
        <nav className="relative ml-4 hidden gap-1 text-sm md:flex" aria-label="Sections">
          {p.account && ([["train", "Dashboard"], ["progress", "Progress"]] as const).map(([t, label]) => (
            <button key={t} onClick={() => p.setTab(t)} aria-current={p.tab === t ? "page" : undefined}
              className={`rounded-full px-4 py-1.5 transition ${p.tab === t ? "bg-bone/10 text-bone" : "text-mute hover:text-bone"}`}>{label}</button>
          ))}
          {!p.account && !p.signingIn && (
            <>
              <a href="#method" className="rounded-full px-4 py-1.5 text-mute transition hover:text-bone">Method</a>
              <a href="#evidence" className="rounded-full px-4 py-1.5 text-mute transition hover:text-bone">Evidence</a>
            </>
          )}
        </nav>
      ) : (
        <div className="relative flex items-center gap-2.5 font-mono text-[11px] uppercase tracking-[0.14em] text-bone/70">
          <span className="rec-dot h-1.5 w-1.5 rounded-full bg-fault" />
          {p.demo ? "Demo" : "Live"} · {p.ex.name} · {p.strict ? "strict" : "relaxed"}
        </div>
      )}
      <div className="relative ml-auto flex items-center gap-2">
        {!p.live && p.account && (
          <button onClick={() => p.setTab(p.tab === "train" ? "progress" : "train")} className="rounded-full px-3 py-1.5 text-sm text-mute md:hidden">
            {p.tab === "train" ? "Progress" : "Dashboard"}
          </button>
        )}
        <button onClick={() => p.setVoice(!p.voice)} aria-pressed={p.voice} title={p.voice ? "Voice reads one short line after each rep" : "Voice is off"}
          className={`flex items-center gap-1.5 rounded-full px-3.5 py-2 text-sm transition ${p.voice ? "bg-bone text-ink" : "text-mute ring-1 ring-white/10 hover:text-bone"}`}>
          <SpeakerIcon on={p.voice} /> <span className="hidden sm:inline">Voice {p.voice ? "on" : "off"}</span>
        </button>
        {!p.live && !p.account && !p.signingIn && (
          <button onClick={p.onSignIn} className="rounded-full bg-bone px-4 py-2 text-sm font-semibold text-ink transition hover:bg-volt">Sign in</button>
        )}
        {!p.live && p.account && (
          <div className="flex items-center gap-2">
            <span className="hidden items-center gap-2 rounded-full py-1 pl-1 pr-3 text-sm text-bone/80 ring-1 ring-white/10 sm:flex">
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-volt text-[11px] font-bold text-ink">{p.account === "demo" ? "DA" : "ME"}</span>
              {ACCOUNT_NAME[p.account]}
            </span>
            <button onClick={p.onSignOut} className="rounded-full px-3 py-2 text-sm text-mute transition hover:text-bone">Sign out</button>
          </div>
        )}
        {p.live && (
          <button onClick={p.onEnd} className="rounded-full bg-fault px-5 py-2 text-sm font-semibold text-ink transition hover:brightness-110">End set</button>
        )}
      </div>
    </header>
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

/* ---------------- setup ---------------- */

function Setup(props: {
  ex: Exercise; picked: string; onPick: (id: string) => void; strict: boolean; setStrict: (v: boolean) => void;
  personal: boolean; setPersonal: (v: boolean) => void; error: string; history: SetRecord[]; onStart: () => void; onDemo: () => void;
  compact?: boolean;
}) {
  const { ex, picked, onPick, strict, setStrict, personal, setPersonal, error, history, onStart, onDemo, compact } = props;
  const pb = personalBest(history, ex.id, strict);
  const ref = useReveal<HTMLElement>();
  const gain = evidence.personal_f1 - evidence.general_f1;
  return (
    <section ref={ref} id="setup" className={`mx-auto w-full max-w-[1400px] px-5 md:px-10 ${compact ? "py-16" : "py-28 md:py-36"}`}>
      <div className="reveal mb-14 grid gap-6 md:grid-cols-[180px_1fr]">
        <div className="eyebrow pt-3">{compact ? "Start a set" : "01 — Set up"}</div>
        <h2 className="text-[clamp(2.2rem,5vw,4.4rem)] font-medium leading-[0.98] tracking-[-0.035em]">Three choices, <em className="serif italic">then lift.</em></h2>
      </div>

      <div className="grid gap-12 md:grid-cols-[180px_1fr]">
        <div className="eyebrow reveal hidden md:block">Exercise</div>
        <div className="reveal grid grid-cols-2 gap-px overflow-hidden rounded-3xl bg-white/[0.07] ring-1 ring-white/[0.07] lg:grid-cols-3">
          {EXERCISES.map((e, i) => {
            const best = personalBest(history, e.id, strict);
            const on = e.id === picked;
            return (
              <button key={e.id} onClick={() => onPick(e.id)} aria-pressed={on}
                className={`group relative flex min-h-[188px] flex-col p-5 text-left transition-colors duration-500 md:p-6 ${on ? "bg-volt text-ink" : "bg-ink-2 hover:bg-ink-3"}`}>
                <div className="flex items-start justify-between">
                  <span className={`font-mono text-[11px] ${on ? "text-ink/60" : "text-mute"}`}>{String(i + 1).padStart(2, "0")}</span>
                  <Pictogram id={e.id} className={`h-16 w-16 transition-transform duration-700 ease-out-expo group-hover:scale-110 ${on ? "text-ink" : "text-bone/70"}`} />
                </div>
                <div className="mt-auto">
                  <div className="text-xl font-medium tracking-[-0.02em] md:text-2xl">{e.name}</div>
                  <div className={`mt-1 text-xs leading-snug ${on ? "text-ink/70" : "text-mute"}`}>{e.blurb}</div>
                  {best && <div className={`mt-2 font-mono text-[10px] tracking-[0.12em] ${on ? "text-ink/70" : "text-volt"}`}>BEST {best.score}</div>}
                </div>
              </button>
            );
          })}
        </div>

        <div className="eyebrow reveal hidden md:block">Grading</div>
        <div className="reveal grid gap-3 sm:grid-cols-2">
          {([[true, "Strict", "For perfect form. Only clean reps go green and earn a ★."], [false, "Relaxed", "Everyday coaching. Flags the bigger problems."]] as const).map(([v, label, text]) => (
            <button key={label} onClick={() => setStrict(v)} aria-pressed={strict === v}
              className={`flex items-start gap-4 rounded-2xl p-5 text-left ring-1 transition ${strict === v ? "bg-bone/[0.07] ring-bone/60" : "ring-white/[0.08] hover:ring-white/25"}`}>
              <span className={`mt-1 h-4 w-4 shrink-0 rounded-full ring-1 ${strict === v ? "bg-volt ring-volt" : "ring-white/30"}`} />
              <span><span className="block text-lg font-medium">{label}</span><span className="text-sm text-mute">{text}</span></span>
            </button>
          ))}
          {ex.id === "squat" && (
            <button onClick={() => setPersonal(!personal)} role="switch" aria-checked={personal}
              className={`flex items-start gap-4 rounded-2xl p-5 text-left ring-1 transition sm:col-span-2 ${personal ? "bg-volt/[0.06] ring-volt/50" : "ring-white/[0.08] hover:ring-white/25"}`}>
              <span className={`relative mt-1 h-5 w-9 shrink-0 rounded-full transition ${personal ? "bg-volt" : "bg-white/15"}`}>
                <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-ink transition-all duration-300 ${personal ? "left-[18px]" : "left-0.5"}`} />
              </span>
              <span>
                <span className="block text-lg font-medium">Calibrate the model to me</span>
                <span className="text-sm text-mute">
                  Do your first 2 reps with your best form; the learned model then judges every rep against <i>your</i> baseline.
                  On unseen people this lifted macro-F1 by {gain >= 0 ? "+" : ""}{gain.toFixed(2)}.
                </span>
              </span>
            </button>
          )}
        </div>

        <div className="eyebrow reveal hidden md:block">Camera</div>
        <ol className="reveal grid gap-px overflow-hidden rounded-3xl bg-white/[0.07] ring-1 ring-white/[0.07] sm:grid-cols-3">
          {[
            <>Phone at about <b className="font-medium text-bone">hip height</b>, <b className="font-medium text-bone">2–3 m</b> back, shoulders to knees in view.</>,
            ex.bestView === "side" ? <>Turn <b className="font-medium text-bone">side-on</b> to the camera, or stand at 45°.</> : <>Face the camera <b className="font-medium text-bone">front-on</b>.</>,
            <>When it asks, <b className="font-medium text-bone">stand still for a second</b>. Then just start your reps.</>,
          ].map((t, i) => (
            <li key={i} className="flex gap-4 bg-ink-2 p-6 text-[15px] leading-relaxed text-bone/70">
              <span className="font-mono text-xs text-volt">{String(i + 1).padStart(2, "0")}</span>
              <span>{t}</span>
            </li>
          ))}
        </ol>

        <div className="hidden md:block" />
        <div className="reveal">
          {error && (
            <div role="alert" ref={(el) => el?.scrollIntoView({ block: "center", behavior: "smooth" })} className="mb-6 rounded-2xl bg-fault/10 p-5 text-sm text-bone/80 ring-1 ring-fault/40">
              <div className="font-medium text-fault">The camera didn&apos;t start</div>
              <p className="mt-1">{error}</p>
              <p className="mt-2 text-xs text-mute">Look for a camera icon in the address bar to allow access, close other apps using the camera, then try again.</p>
            </div>
          )}
          <div className="flex flex-wrap items-center gap-4">
            <button onClick={onStart} className="btn-volt group flex items-center gap-4 rounded-full bg-volt py-5 pl-8 pr-5 text-lg font-semibold text-ink">
              {error ? "Try again" : `Start camera · ${ex.name}`}
              <span className="flex h-9 w-9 items-center justify-center rounded-full bg-ink text-volt transition-transform duration-500 group-hover:rotate-[-45deg]" aria-hidden>→</span>
            </button>
            <button onClick={onDemo} className="rounded-full px-6 py-5 text-[15px] text-bone/80 ring-1 ring-white/15 transition hover:ring-white/40">Demo set, no camera</button>
          </div>
          <p className="mt-4 text-sm text-mute">
            {pb ? <>Score to beat: <b className="text-bone">{pb.score}</b>{strict && pb.perfect ? ` · ${pb.perfect}★` : ""}</> : "Your browser will ask to use the camera. Nothing is recorded or uploaded."}
          </p>
        </div>
      </div>
    </section>
  );
}

/* ---------------- live ---------------- */

function StageHud({ ex, snap, notice, demo }: { ex: Exercise; snap: Snapshot; notice: string; demo: boolean }) {
  const last = snap.reps[snap.reps.length - 1];
  const fresh = last && snap.elapsedS - last.t1 < 3.2;
  const slow = snap.fps > 0 && snap.fps < 15;
  return (
    <>
      <div className="absolute left-4 top-4 flex max-w-[65%] flex-col gap-2">
        <div className="flex w-fit items-center gap-2 rounded-full bg-black/60 px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.1em] backdrop-blur">
          <StatusIcon s={!snap.tracking.ok ? "fault" : snap.hint ? "warn" : "good"} size={14} />
          <span>{!snap.tracking.ok ? "Can't see you" : snap.hint ? "Partly in view" : "Tracking"}</span>
          {slow && <span className="text-warn">· slow device</span>}
          {demo && <span className="text-mute">· synthetic lifter</span>}
        </div>
        {!snap.tracking.ok && snap.tracking.reason && (
          <div className="anim-fade w-fit rounded-2xl bg-fault/90 px-3.5 py-2 text-sm font-medium text-ink">{snap.tracking.reason}</div>
        )}
        {snap.tracking.ok && snap.hint && (
          <div className="anim-fade w-fit max-w-md rounded-2xl bg-black/70 px-3.5 py-2 text-xs text-warn ring-1 ring-warn/40 backdrop-blur">{snap.hint}</div>
        )}
        {notice && <div className="w-fit max-w-md rounded-2xl bg-black/70 px-3.5 py-2 text-xs text-bone/80 backdrop-blur">{notice}</div>}
      </div>

      <div className="absolute right-4 top-4 flex items-stretch gap-2">
        {snap.strict && snap.perfect > 0 && (
          <div className="rounded-2xl bg-black/60 px-3.5 py-2 text-center backdrop-blur">
            <div className="text-2xl font-semibold text-star">★{snap.perfect}</div>
            <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-mute">perfect</div>
          </div>
        )}
        <div className="rounded-2xl bg-black/60 px-4 py-2 text-right backdrop-blur">
          <div className="text-4xl font-semibold tabular-nums tracking-tight">{ex.kind === "hold" ? `${Math.floor(snap.holdS)}s` : snap.reps.length}</div>
          <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-mute">{ex.kind === "hold" ? "held" : "reps"}</div>
        </div>
      </div>

      {snap.stage !== "active" && <Positioning ex={ex} snap={snap} />}
      {fresh && <RepToast key={last.index} r={last} hold={ex.kind === "hold"} />}
      <div className="absolute inset-x-0 bottom-5"><CueBanner cues={snap.cues} /></div>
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
      <div className="w-full max-w-sm rounded-[28px] bg-black/75 p-6 ring-1 ring-white/10 backdrop-blur-xl">
        <div className="eyebrow">Getting ready</div>
        <ul className="mt-4 space-y-3">
          {items.map(([ok, text], i) => (
            <li key={i} className="flex items-center gap-3 text-sm">
              <StatusIcon s={ok === true ? "good" : ok === "warn" ? "warn" : "na"} size={18} />
              <span className={ok === true ? "text-bone" : "text-bone/70"}>{text}</span>
            </li>
          ))}
        </ul>
        <div className="mt-5 h-[3px] overflow-hidden rounded-full bg-white/10">
          <div className="h-full rounded-full bg-volt transition-[width] duration-150" style={{ width: `${snap.calib * 100}%` }} />
        </div>
      </div>
    </div>
  );
}

function RepToast({ r, hold }: { r: RepResult; hold: boolean }) {
  const s = scoreStatus(r.score);
  const color = r.perfect ? "var(--color-star)" : s === "good" ? "var(--color-volt)" : s === "warn" ? "var(--color-warn)" : s === "fault" ? "var(--color-fault)" : "var(--color-mute)";
  return (
    <div className="anim-pop pointer-events-none absolute left-1/2 top-[13%] -translate-x-1/2 text-center">
      <div className="font-mono text-[11px] uppercase tracking-[0.2em] text-bone/80">{hold ? "Block" : "Rep"} {String(r.index).padStart(2, "0")}</div>
      <div className="text-[96px] font-semibold leading-none tracking-[-0.05em] tabular-nums drop-shadow-[0_4px_24px_rgba(0,0,0,0.8)]" style={{ color }}>
        {r.score ?? "—"}
      </div>
      {r.perfect && <div className="mt-1 font-mono text-xs tracking-[0.2em] text-star">★ PERFECT</div>}
    </div>
  );
}

function Panel({ title, right, children }: { title?: string; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="rounded-3xl bg-ink-2 p-5 ring-1 ring-white/[0.06]">
      {title && (
        <div className="mb-4 flex items-center justify-between">
          <h2 className="eyebrow">{title}</h2>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

/** The learned model's verdict on the last rep, with its confidence, or why it is holding back. */
function ModelPanel({ ml }: { ml: MlRead }) {
  if (ml.mode === "skipped") return <Panel title="Learned model"><p className="text-sm text-mute">{ml.note}</p></Panel>;
  const text = FAULT_TEXT[ml.label ?? ""] ?? ml.label;
  const ok = ml.label === "correct";
  const pct = Math.round((ml.confidence ?? 0) * 100);
  return (
    <Panel title="Learned model" right={<span className="font-mono text-[10px] uppercase tracking-[0.12em] text-mute">{ml.mode === "personal" ? "calibrated to you" : ml.mode === "calibrating" ? ml.note : "general"}</span>}>
      {ml.abstain ? (
        <p className="text-[15px] leading-snug text-bone/80">
          <span className="text-mute">Not sure on this rep</span> — best guess “{text}” at {pct}%, below the {Math.round((ml.cut ?? 0) * 100)}% cut-off it was tested at. Trust the checks below.
        </p>
      ) : (
        <div className="flex items-center gap-3">
          <StatusIcon s={ok ? "good" : "warn"} size={22} />
          <span className="text-xl font-medium tracking-[-0.02em]">{text}</span>
          <span className="ml-auto font-mono text-sm tabular-nums text-mute">{pct}%</span>
        </div>
      )}
      <div className="mt-4 flex h-1.5 gap-[2px] overflow-hidden rounded-full" aria-hidden>
        {(ml.probs ?? []).map((p, i) => <div key={i} style={{ flex: Math.max(p, 0.004) }} className={i === 0 ? "bg-good" : "bg-warn/80"} />)}
      </div>
      <p className="mt-2 text-[11px] text-dim">An estimate from a model trained on 4 people; the rule checks are the score.</p>
    </Panel>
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
        <div className="flex items-center gap-5">
          <ScoreRing score={snap.setScore} size={112} />
          <div className="min-w-0 flex-1 space-y-1.5">
            <div className="eyebrow">Set score</div>
            {snap.strict && <Stars n={snap.perfect} streak={snap.streak} />}
            {!snap.reps.length && <div className="text-sm text-mute">Do your first rep — the score appears when you stand back up.</div>}
          </div>
        </div>
        {snap.reps.length > 0 && <div className="mt-5"><RepBars reps={snap.reps} alerts={snap.alerts} /></div>}
      </Panel>

      {last?.ml && <ModelPanel key={last.index} ml={last.ml} />}

      {last && (
        <Panel title={`Last ${ex.kind === "hold" ? "block" : "rep"} · ${String(last.index).padStart(2, "0")}`} right={last.perfect ? <span className="font-mono text-xs text-star">★ PERFECT</span> : undefined}>
          {(tip || last.withheld) && (
            <p key={last.index} className="anim-fade mb-4 text-[17px] leading-snug text-bone">{last.withheld ?? tip}</p>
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
        <div className="space-y-4">{snap.live.map((m) => <Meter key={m.id} m={m} />)}</div>
      </Panel>

      {snap.reps.length > 1 && (
        <details className="group rounded-3xl bg-ink-2 p-5 ring-1 ring-white/[0.06]">
          <summary className="eyebrow cursor-pointer select-none">Earlier reps ({snap.reps.length - 1})</summary>
          <div className="mt-4 max-h-[360px] space-y-2 overflow-y-auto pr-1">
            {[...snap.reps].reverse().slice(1).map((r) => <RepCard key={r.index} r={r} fatigueTitles={fatigueTitles} />)}
          </div>
        </details>
      )}
    </>
  );
}
