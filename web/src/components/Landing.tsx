"use client";

import { useEffect, useRef } from "react";
import evidence from "@/lib/ml/evidence.json";
import { HeroFigure } from "./HeroFigure";

const REPO = "https://github.com/TheRealDeal53/onset";

/** Adds .in to every .reveal child once it scrolls into view. */
export function useReveal<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  useEffect(() => {
    const root = ref.current;
    if (!root) return;
    const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && (e.target.classList.add("in"), io.unobserve(e.target))), { rootMargin: "0px 0px -8% 0px" });
    root.querySelectorAll(".reveal").forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
  return ref;
}

export function Hero({ onStart, onDemo }: { onStart: () => void; onDemo: () => void }) {
  return (
    <section className="relative mx-auto grid w-full max-w-[1400px] items-center gap-10 px-5 pb-16 pt-28 md:px-10 lg:min-h-[100svh] lg:grid-cols-[1.15fr_1fr] lg:gap-16 lg:pt-24">
      <div>
        <p className="eyebrow anim-fade">Real-time form analysis · runs on your device</p>
        <h1 className="mt-6 text-[clamp(3.2rem,8.4vw,8.6rem)] font-medium leading-[0.9] tracking-[-0.045em]">
          <span className="line-mask"><span>Every rep,</span></span>
          <span className="line-mask"><span style={{ animationDelay: "90ms" }}><em className="serif pr-2 italic text-volt">read</em>in</span></span>
          <span className="line-mask"><span style={{ animationDelay: "180ms" }}>real time.</span></span>
        </h1>
        <p className="anim-fade mt-8 max-w-[34rem] text-lg leading-relaxed text-bone/75" style={{ animationDelay: "400ms" }}>
          Point your phone or laptop camera at your set. Onset tracks 33 body points, grades every rep against
          {" "}<b className="font-medium text-bone">43 form checks</b>, and a learned model flags the mistake, and stays quiet when it isn&apos;t sure.
          Video never leaves your browser.
        </p>
        <div className="anim-fade mt-10 flex flex-wrap items-center gap-3" style={{ animationDelay: "520ms" }}>
          <button onClick={onStart} className="btn-volt group flex items-center gap-3 rounded-full bg-volt py-4 pl-7 pr-5 text-[15px] font-semibold text-ink">
            Try the demo <span className="font-normal text-ink/60">· one-click sign-in</span>
            <span className="flex h-7 w-7 items-center justify-center rounded-full bg-ink text-volt transition-transform duration-500 group-hover:rotate-[-45deg]" aria-hidden>→</span>
          </button>
          <button onClick={onDemo} className="rounded-full px-6 py-4 text-[15px] font-medium text-bone ring-1 ring-bone/20 transition hover:bg-bone/5 hover:ring-bone/40">
            Watch a demo set <span className="text-mute">· no camera</span>
          </button>
        </div>
      </div>
      <div className="anim-fade" style={{ animationDelay: "250ms" }}><HeroFigure /></div>
    </section>
  );
}

const WORDS = ["Squat", "Push-up", "Lunge", "Hip hinge", "Overhead press", "Plank"];
export function Marquee() {
  const row = [...WORDS, ...WORDS];
  return (
    <div className="overflow-hidden border-y border-white/[0.06] py-6" aria-hidden>
      <div className="marquee">
        {row.map((w, i) => (
          <span key={i} className="flex items-center gap-10 pr-10 text-[clamp(2rem,4.5vw,4rem)] font-medium tracking-[-0.03em] text-bone/90">
            {i % 2 ? <em className="serif italic text-bone/60">{w}</em> : w}
            <span className="text-volt">✦</span>
          </span>
        ))}
      </div>
    </div>
  );
}

function SectionHead({ n, kicker, title }: { n: string; kicker: string; title: React.ReactNode }) {
  return (
    <div className="reveal mb-14 grid gap-6 md:grid-cols-[180px_1fr]">
      <div className="eyebrow pt-3">{n} — {kicker}</div>
      <h2 className="max-w-4xl text-[clamp(2.2rem,5vw,4.4rem)] font-medium leading-[0.98] tracking-[-0.035em]">{title}</h2>
    </div>
  );
}

const STEPS = [
  ["Pose", "MediaPipe finds 33 body points in every frame, on your GPU. A One Euro filter takes out jitter (−28%) for 9 ms of lag.", "On-device"],
  ["Rules", "43 hand-tuned checks across 6 exercises, with each threshold shown on screen. Form drift is flagged only once it holds for 2 reps in a row.", "Explainable"],
  ["Learned model", "A temporal CNN reads the whole rep and names the fault. Calibrate it with 2 good reps and it judges you against your own baseline.", "Calibrated"],
  ["Honesty", "When tracking is poor or the model's confidence is below its tested cut-off, Onset says so instead of guessing. No injury claims, ever.", "Abstains"],
] as const;

export function Method() {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} id="method" className="mx-auto w-full max-w-[1400px] px-5 py-28 md:px-10 md:py-40">
      <SectionHead n="02" kicker="Method" title={<>Four layers between your camera and <em className="serif italic">the verdict.</em></>} />
      <div className="grid border-t border-white/[0.08] md:grid-cols-2 lg:grid-cols-4">
        {STEPS.map(([t, body, tag], i) => (
          <article key={t} className="reveal group border-b border-white/[0.08] py-8 md:pr-8 lg:border-b-0 lg:border-r lg:pl-8 lg:first:pl-0 lg:last:border-r-0" style={{ transitionDelay: `${i * 90}ms` }}>
            <div className="flex items-baseline justify-between">
              <span className="font-mono text-xs text-mute">0{i + 1}</span>
              <span className="rounded-full px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.14em] text-volt ring-1 ring-volt/30">{tag}</span>
            </div>
            <h3 className="mt-10 text-3xl font-medium tracking-[-0.03em] transition-transform duration-700 ease-out-expo group-hover:translate-x-1">{t}</h3>
            <p className="mt-4 text-[15px] leading-relaxed text-bone/65">{body}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function Evidence() {
  const ref = useReveal<HTMLElement>();
  const e = evidence;
  const bars = [
    ["Hand-written rules", e.rules_f1, "text-bone/40", "bg-bone/25"],
    ["Learned model", e.general_f1, "text-bone/80", "bg-bone/70"],
    ["Learned + your 2-rep calibration", e.personal_f1, "text-volt", "bg-volt"],
  ] as const;
  return (
    <section ref={ref} id="evidence" className="mx-auto w-full max-w-[1400px] px-5 py-28 md:px-10 md:py-40">
      <SectionHead n="03" kicker="Evidence" title={<>Tested on people it <em className="serif italic">never saw.</em></>} />
      <div className="grid gap-16 lg:grid-cols-[1.2fr_1fr]">
        <div className="reveal">
          <p className="max-w-xl text-[15px] leading-relaxed text-bone/65">
            {e.people} people, {e.reps} labelled squat reps (EC3D, ACCV 2022), each rendered through a virtual phone from
            the front, side and 45°. Every number is from nested leave-one-person-out testing: the person being
            scored never touched training, tuning or calibration.
          </p>
          <div className="mt-12 space-y-7">
            {bars.map(([label, v, tc, bc]) => (
              <div key={label}>
                <div className="flex items-baseline justify-between">
                  <span className="text-sm text-bone/70">{label}</span>
                  <span className={`text-4xl font-medium tabular-nums tracking-tight ${tc}`}>{v.toFixed(2)}</span>
                </div>
                <div className="mt-2 h-[3px] bg-white/[0.06]"><div className={`h-full ${bc}`} style={{ width: `${v * 100}%` }} /></div>
              </div>
            ))}
            <p className="font-mono text-[11px] tracking-[0.1em] text-mute">MACRO-F1 · 5 FAULT CLASSES · UNSEEN PEOPLE</p>
            <p className="text-sm leading-relaxed text-bone/55">
              The rules only look for 3 of the 5 faults. On just those 3 they score {e.rules_f1_3.toFixed(2)}, the learned model{" "}
              {e.general_f1_3.toFixed(2)}, and the calibrated model {e.personal_f1_3.toFixed(2)}: most of the learned model&apos;s gain is
              the two faults the rules can&apos;t see, so the app keeps the rules for scoring and shows the model alongside.
            </p>
          </div>
        </div>
        <div className="reveal grid grid-cols-2 gap-px self-start overflow-hidden rounded-3xl bg-white/[0.06] ring-1 ring-white/[0.06]">
          {[
            [pct(e.personal_acc_answering), `accuracy on the ${pct(e.personal_answered)} of reps it's confident enough to call`],
            [`${e.ece_cal.toFixed(2)}`, "calibration error (ECE): its confidence means what it says"],
            ["13 → 1", "false fatigue alerts over 12 clean sets"],
            ["2.5°", "depth error vs 3D motion capture"],
            [`${e.web_kb} KB`, "int8 model, runs in TypeScript"],
            ["0 B", "of video uploaded"],
          ].map(([big, small]) => (
            <div key={small} className="bg-ink-2 p-6">
              <div className="text-3xl font-medium tabular-nums tracking-tight">{big}</div>
              <div className="mt-2 text-xs leading-snug text-mute">{small}</div>
            </div>
          ))}
        </div>
      </div>
      <p className="reveal mt-12 max-w-3xl text-xs leading-relaxed text-dim">
        Caveat, stated plainly: the test reps are motion-capture poses rendered through a virtual camera with noise, not
        real phone video, and 4 people is a small sample. Full method and per-person tables are in the{" "}
        <a className="text-bone/70 underline decoration-bone/30 underline-offset-4 hover:text-bone" href={`${REPO}/tree/main/results`}>results folder</a>.
      </p>
    </section>
  );
}

export function Footer() {
  return (
    <footer className="mt-auto overflow-hidden border-t border-white/[0.06] px-5 pt-14 md:px-10">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-end justify-between gap-6 text-sm text-mute">
        <div className="max-w-sm">Coaching heuristics from body keypoints. Not a medical device, and never a diagnosis.</div>
        <div className="flex gap-6">
          <a className="hover:text-bone" href={REPO}>GitHub ↗</a>
          <a className="hover:text-bone" href={`${REPO}/tree/main/results`}>Results ↗</a>
          <a className="hover:text-bone" href="#method">Method</a>
        </div>
      </div>
      <div className="mx-auto max-w-[1400px] select-none pt-10 text-[22vw] font-semibold leading-[0.75] tracking-[-0.07em] text-bone/[0.06]" aria-hidden>onset</div>
    </footer>
  );
}

/** Small stick figures for the exercise tiles (48×48). */
const POSES: Record<string, string[]> = {
  squat: ["M14 42h10", "M18 42l7-10", "M25 32l-11-3", "M14 29l9-14", "M23 15l10 6", "M24 10a3 3 0 1 0 0.1 0"],
  pushup: ["M6 38l34-9", "M38 29v11", "M30 31l1 9", "M44 25a3 3 0 1 0 0.1 0"],
  lunge: ["M8 42l6-11", "M14 31l10 1", "M24 32l4 10h6", "M24 32l-1-16", "M23 16l1-3", "M23 9a3 3 0 1 0 0.1 0"],
  hinge: ["M16 42v-16", "M16 26l18-8", "M34 18l-2 14", "M39 16a3 3 0 1 0 0.1 0"],
  press: ["M20 42l2-16", "M28 42l-2-16", "M24 26v-12", "M24 16l-6-11", "M24 16l6-11", "M24 9a3 3 0 1 0 0.1 0"],
  plank: ["M6 36l32-6", "M38 30l0 8h6", "M44 27a3 3 0 1 0 0.1 0"],
};
export function Pictogram({ id, className = "" }: { id: string; className?: string }) {
  return (
    <svg viewBox="0 0 48 48" className={className} fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      {(POSES[id] ?? POSES.squat).map((d) => <path key={d} d={d} />)}
    </svg>
  );
}
