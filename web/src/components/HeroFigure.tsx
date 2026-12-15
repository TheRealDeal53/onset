"use client";

import { useEffect, useRef, useState } from "react";

/**
 * Hero visual: a procedurally animated lifter, side view, inside a camera viewfinder, measured
 * live the way the app measures you: hip path, thigh angle vs parallel, torso lean, a score per
 * rep. Each rep varies its depth, so some reps come up short and get flagged.
 * Pure canvas; pauses off-screen; a single still frame when reduced motion is on.
 */
const REP_S = 2.8;
const SHANK = 0.43, THIGH = 0.45, TORSO = 0.52;

function pose(d: number) {
  // d: 0 standing .. 1 bottom. y up, metres; ankle at origin, lifter faces +x
  const rad = Math.PI / 180;
  const a = 34 * d * rad; // shank forward tilt
  const knee = [Math.sin(a) * SHANK, Math.cos(a) * SHANK];
  const th = (4 + 100 * d) * rad; // thigh from vertical, folding back
  const hip = [knee[0] - Math.sin(th) * THIGH, knee[1] + Math.cos(th) * THIGH];
  const lean = (8 + 34 * d) * rad;
  const sh = [hip[0] + Math.sin(lean) * TORSO, hip[1] + Math.cos(lean) * TORSO];
  const head = [sh[0] + Math.sin(lean) * 0.13, sh[1] + Math.cos(lean) * 0.13];
  const arm = (18 + 72 * d) * rad;
  const hand = [sh[0] + Math.sin(arm) * 0.56, sh[1] - Math.cos(arm) * 0.56];
  return { ankle: [0, 0], toe: [0.2, 0], heel: [-0.07, 0], knee, hip, sh, head, hand, thigh: 90 - (4 + 100 * d), lean: 8 + 34 * d };
}

export function HeroFigure() {
  const ref = useRef<HTMLCanvasElement>(null);
  const [rep, setRep] = useState<{ n: number; score: number; deep: boolean } | null>(null);
  const [live, setLive] = useState({ depth: 0, lean: 0 });

  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const t0 = performance.now();
    let raf = 0, visible = true, lastRep = -1;
    const depths = [1.02, 0.97, 1.04, 0.86, 1.01, 0.99, 0.9, 1.03];
    const trail: number[][] = [];

    const resize = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = r.width * dpr;
      cv.height = r.height * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(cv);
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && !reduced) raf = requestAnimationFrame(frame); });
    io.observe(cv);

    function frame(now: number) {
      const W = cv.clientWidth, H = cv.clientHeight;
      const tS = reduced ? REP_S * 0.5 : (now - t0) / 1000;
      const k = Math.floor(tS / REP_S), ph = (tS % REP_S) / REP_S;
      const maxD = depths[k % depths.length];
      // ease down, pause, drive up
      const d = maxD * (ph < 0.45 ? 0.5 - 0.5 * Math.cos((ph / 0.45) * Math.PI) : ph < 0.55 ? 1 : 0.5 + 0.5 * Math.cos(((ph - 0.55) / 0.45) * Math.PI));
      const p = pose(Math.min(1.05, d));
      const s = Math.min(W * 0.6, H * 0.4), ox = W * 0.5, oy = H * 0.76; // fits portrait phones too
      const P = (q: number[]) => [ox + (q[0] - 0.05) * s, oy - q[1] * s];

      ctx.clearRect(0, 0, W, H);
      // floor + parallel guide at knee height
      ctx.strokeStyle = "rgba(241,237,230,0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(W * 0.12, oy + 0.5); ctx.lineTo(W * 0.88, oy + 0.5); ctx.stroke();
      const kn = P(p.knee), hp = P(p.hip);
      ctx.setLineDash([4, 6]);
      ctx.strokeStyle = "rgba(215,255,58,0.35)";
      ctx.beginPath(); ctx.moveTo(W * 0.18, kn[1]); ctx.lineTo(W * 0.82, kn[1]); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(215,255,58,0.7)";
      ctx.font = "10px var(--font-geist-mono), monospace";
      ctx.fillText("PARALLEL", W * 0.18, kn[1] - 6);

      // hip path trail
      trail.push(hp);
      if (trail.length > 70) trail.shift();
      ctx.beginPath();
      trail.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])));
      ctx.strokeStyle = "rgba(241,237,230,0.18)";
      ctx.stroke();

      // bones
      const below = p.thigh <= 0.5;
      const bones: [number[], number[], string][] = [
        [p.heel, p.toe, "#f1ede6"], [p.ankle, p.knee, "#f1ede6"], [p.knee, p.hip, below ? "#d7ff3a" : "#f1ede6"],
        [p.hip, p.sh, "#f1ede6"], [p.sh, p.hand, "rgba(241,237,230,0.55)"], [p.sh, p.head, "#f1ede6"],
      ];
      ctx.lineCap = "round";
      for (const [a, b, c] of bones) {
        const A = P(a), B = P(b);
        ctx.strokeStyle = c;
        ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke();
      }
      for (const q of [p.ankle, p.knee, p.hip, p.sh, p.hand]) {
        const Q = P(q);
        ctx.fillStyle = "#0a0a0b"; ctx.beginPath(); ctx.arc(Q[0], Q[1], 5, 0, 7); ctx.fill();
        ctx.strokeStyle = "#f1ede6"; ctx.lineWidth = 1.5; ctx.stroke();
      }
      const hd = P(p.head);
      ctx.strokeStyle = "#f1ede6"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(hd[0], hd[1], s * 0.055, 0, 7); ctx.stroke();

      // knee-angle arc
      ctx.strokeStyle = "rgba(215,255,58,0.8)";
      ctx.lineWidth = 1.5;
      const a0 = Math.atan2(hp[1] - kn[1], hp[0] - kn[0]);
      ctx.beginPath(); ctx.arc(kn[0], kn[1], 22, Math.min(a0, Math.PI), Math.PI); ctx.stroke();

      if (k !== lastRep && ph > 0.95 && !reduced) {
        lastRep = k;
        const deep = maxD >= 0.96;
        setRep({ n: k + 1, deep, score: deep ? 88 + ((k * 7) % 11) : 61 + ((k * 5) % 9) });
      }
      if (Math.floor(now / 90) % 2 === 0) setLive({ depth: -p.thigh, lean: p.lean }); // + = hip below parallel, as in the app
      if (visible && !reduced) raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); };
  }, []);

  return (
    <div className="relative aspect-[4/5] w-full overflow-hidden rounded-[28px] bg-ink-2 ring-1 ring-white/[0.06]">
      {/* viewfinder corners */}
      {["left-4 top-4 border-l border-t", "right-4 top-4 border-r border-t", "left-4 bottom-4 border-l border-b", "right-4 bottom-4 border-r border-b"].map((c) => (
        <span key={c} className={`absolute h-6 w-6 border-bone/40 ${c}`} aria-hidden />
      ))}
      <div className="absolute left-7 top-7 flex items-center gap-2 font-mono text-[11px] tracking-[0.14em] text-bone/70">
        <span className="rec-dot h-1.5 w-1.5 rounded-full bg-fault" /> LIVE · SIDE VIEW · 30 FPS
      </div>
      <div className="absolute right-7 top-7 hidden font-mono text-[11px] tracking-[0.14em] text-bone/50 sm:block">ON-DEVICE</div>
      <canvas ref={ref} className="absolute inset-0 h-full w-full" role="img"
        aria-label="An animated figure squatting, with its depth and torso angle measured live" />
      <div className="absolute bottom-7 left-7 grid grid-cols-2 gap-x-6 gap-y-1 font-mono text-[11px] tracking-[0.1em]">
        <span className="text-mute">DEPTH vs PARALLEL</span><span className="text-mute">TORSO</span>
        <span className="text-lg tabular-nums text-bone">{live.depth > 0 ? "+" : ""}{live.depth.toFixed(0)}°</span>
        <span className="text-lg tabular-nums text-bone">{live.lean.toFixed(0)}°</span>
      </div>
      {rep && (
        <div key={rep.n} className="anim-pop absolute bottom-7 right-7 text-right">
          <div className="font-mono text-[11px] tracking-[0.14em] text-mute">REP {String(rep.n).padStart(2, "0")}</div>
          <div className={`text-5xl font-semibold tabular-nums tracking-tight ${rep.deep ? "text-volt" : "text-warn"}`}>{rep.score}</div>
          <div className="text-xs text-bone/70">{rep.deep ? "Clean rep" : "Go deeper"}</div>
        </div>
      )}
    </div>
  );
}
