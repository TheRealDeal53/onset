// Synthetic MediaPipe landmark streams with known faults. Used by the tests (and the
// `?demo=` mode) to prove the live engine catches what it claims, without a camera.

import { MEDIAPIPE_TO_HALPE, type KpName } from "./schema";
import type { Landmark } from "./session";

type P = Record<string, [number, number]>;

export interface SynthRep {
  depth?: number; // peak knee flexion (squat) or elbow flexion (push-up), deg
  lean?: number; // extra torso lean at the bottom, deg
  heel?: number; // heel lift at the bottom, deg
  valgus?: number; // knees in at the bottom, m (front view, and in the 3D world landmarks)
  asym?: number; // right knee pushed forward at the bottom, m (uneven legs, 3D only)
  bounce?: boolean; // sharp turnaround at the bottom instead of a controlled one
  sag?: number; // push-up hip sag, fraction of body length
  hipsFirst?: number; // extra torso lean (deg) in the first half of the way up: hips rising first
  downS?: number;
  upS?: number;
}

export interface SynthOpts {
  exercise: "squat" | "pushup";
  view?: "side" | "front";
  reps: SynthRep[];
  fps?: number;
  w?: number;
  h?: number;
  noisePx?: number;
  seed?: number;
  restS?: number;
  leadS?: number;
  /** frames where the lower body is hidden (occlusion test) */
  hideLegs?: (t: number) => boolean;
  /** feet (ankle/heel/toe) reported with low visibility for the whole clip */
  hideFeet?: boolean;
  /** visibility of the near (left) side, to simulate it being occluded */
  nearVis?: number;
  /** random per-point visibility in [lo, hi] instead of a clean 0.9 */
  visRange?: [number, number];
  /** shift the lifter down (px), e.g. to push the feet out of the frame */
  shiftY?: number;
  /** include MediaPipe-style world landmarks (default true) */
  world?: boolean;
}

function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return ((s >>> 0) / 4294967296);
  };
}
const rad = (d: number) => (d * Math.PI) / 180;
const bell = (u: number) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, u)));

/** Squat pose (metres, y down) at knee flexion k for a lifter facing +x. */
function squatPose(k: number, rep: SynthRep, frac: number, extraLean = 0): { p: P; heelRise: number } {
  const s = rad(0.28 * k); // shin forward tilt
  const thigh = rad(k) - s; // thigh tilt back from vertical
  const lean = rad(0.27 * k + (rep.lean ?? 0) * frac + extraLean);
  const heel = rad((rep.heel ?? 0) * frac);
  const toe: [number, number] = [0.14, 0];
  const ankle: [number, number] = [toe[0] - 0.14 * Math.cos(heel), -0.08 - 0.14 * Math.sin(heel)];
  const knee: [number, number] = [ankle[0] + 0.43 * Math.sin(s), ankle[1] - 0.43 * Math.cos(s)];
  const hip: [number, number] = [knee[0] - 0.45 * Math.sin(thigh), knee[1] - 0.45 * Math.cos(thigh)];
  const neck: [number, number] = [hip[0] + 0.52 * Math.sin(lean), hip[1] - 0.52 * Math.cos(lean)];
  const up: [number, number] = [Math.sin(lean), -Math.cos(lean)];
  const head: [number, number] = [neck[0] + 0.2 * up[0], neck[1] + 0.2 * up[1]];
  const wrist: [number, number] = [neck[0] + 0.55, neck[1] + 0.08];
  const elbow: [number, number] = [neck[0] + 0.28, neck[1] + 0.06];
  const heelP: [number, number] = [ankle[0] - 0.06 * Math.cos(heel), ankle[1] + 0.07 - 0.06 * Math.sin(heel)];
  return {
    heelRise: heel,
    p: {
      Ankle: ankle, Knee: knee, Hip: hip, Shoulder: neck, Elbow: elbow, Wrist: wrist,
      BigToe: toe, Heel: heelP, Nose: [head[0] + 0.1, head[1]], Ear: [head[0] - 0.02, head[1]],
      Eye: [head[0] + 0.07, head[1] - 0.02],
    },
  };
}

/** Push-up pose (metres, y down, floor at y=0) at elbow flexion e, facing +x. */
function pushupPose(e: number, rep: SynthRep, frac: number): P {
  const Lu = 0.3, Lf = 0.28, Lb = 1.45;
  const d = Math.sqrt(Lu * Lu + Lf * Lf - 2 * Lu * Lf * Math.cos(rad(180 - e)));
  const beta = Math.asin(Math.min(0.95, (d + 0.04) / Lb));
  const toe: [number, number] = [0, 0];
  const sh: [number, number] = [Lb * Math.cos(beta), -(d + 0.04)];
  const wrist: [number, number] = [sh[0], -0.04];
  // elbow: law of cosines, pointing back toward the feet
  const a = Math.acos((Lu * Lu + d * d - Lf * Lf) / (2 * Lu * d));
  const elbow: [number, number] = [sh[0] - Lu * Math.sin(a), sh[1] + Lu * Math.cos(a)];
  const lerp = (u: number): [number, number] => [toe[0] + (sh[0] - toe[0]) * u, toe[1] + (sh[1] - toe[1]) * u];
  const sag = (rep.sag ?? 0) * Lb * frac;
  const hip = lerp(0.55);
  hip[1] += sag;
  const knee = lerp(0.3);
  knee[1] += sag * 0.5;
  const ankle = lerp(0.05);
  const dir = [Math.cos(beta), -Math.sin(beta)];
  const head: [number, number] = [sh[0] + 0.22 * dir[0], sh[1] + 0.22 * dir[1]];
  return {
    Ankle: ankle, Knee: knee, Hip: hip, Shoulder: sh, Elbow: elbow, Wrist: wrist,
    BigToe: [0.02, 0.02], Heel: [ankle[0] - 0.05, ankle[1] - 0.06], Nose: [head[0] + 0.05, head[1] + 0.04],
    Ear: [head[0] - 0.03, head[1]], Eye: [head[0] + 0.04, head[1] + 0.01],
  };
}

const HALF_W: Record<string, number> = { Ankle: 0.16, Knee: 0.15, Hip: 0.15, Shoulder: 0.2, Elbow: 0.26, Wrist: 0.25, BigToe: 0.19, Heel: 0.15, Ear: 0.08, Eye: 0.03, Nose: 0 };

/** Frames of MediaPipe-style landmarks: [{tMs, lms}] plus the frame size. */
type W = { x: number; y: number; z: number; visibility?: number };
export function synthesize(o: SynthOpts): { w: number; h: number; frames: { tMs: number; lms: Landmark[]; world?: W[] }[] } {
  const fps = o.fps ?? 30, w = o.w ?? 1280, h = o.h ?? 720;
  const rand = rng(o.seed ?? 7);
  const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
  const noise = o.noisePx ?? 1.0;
  const ppm = o.exercise === "pushup" ? 520 : 330; // pixels per metre
  const ox = o.exercise === "pushup" ? 260 : 560, oy = o.exercise === "pushup" ? 560 : 680;
  const rest = o.restS ?? 0.7, lead = o.leadS ?? 1.6;
  // timeline
  const sched: { t0: number; down: number; up: number; rep: SynthRep }[] = [];
  let t = lead;
  for (const r of o.reps) {
    const down = r.downS ?? 1.3, up = r.upS ?? 1.0;
    sched.push({ t0: t, down, up, rep: r });
    t += down + up + rest;
  }
  const T = Math.ceil((t + 0.8) * fps);
  const frames: { tMs: number; lms: Landmark[]; world?: W[] }[] = [];
  const front = o.view === "front";
  for (let i = 0; i < T; i++) {
    const ti = i / fps;
    const cur = sched.find((s) => ti >= s.t0 && ti < s.t0 + s.down + s.up);
    let frac = 0;
    let extra = 0;
    const shape = cur?.rep.bounce ? (u: number) => Math.min(1, Math.max(0, u)) : bell;
    if (cur) frac = ti < cur.t0 + cur.down ? shape((ti - cur.t0) / cur.down) : shape(1 - (ti - cur.t0 - cur.down) / cur.up);
    if (cur && ti >= cur.t0 + cur.down && cur.rep.hipsFirst) {
      const u = (ti - cur.t0 - cur.down) / cur.up; // 0..1 through the way up
      extra = cur.rep.hipsFirst * Math.sin(Math.PI * Math.min(1, u * 1.6)) * (u < 0.625 ? 1 : 0);
    }
    const rep = cur?.rep ?? {};
    const p = o.exercise === "pushup"
      ? pushupPose(5 + ((rep.depth ?? 95) - 5) * frac, rep, frac)
      : squatPose((rep.depth ?? 130) * frac, rep, frac, extra).p;
    const lms: Landmark[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.9 }));
    const world: W[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
    const hipQ = p.Hip;
    const hidden = o.hideLegs?.(ti) ?? false;
    for (const [name, mi] of Object.entries(MEDIAPIPE_TO_HALPE) as [KpName, number][]) {
      const side = name.startsWith("L") ? 1 : name.startsWith("R") ? -1 : 0;
      const part = side ? name.slice(1) : name;
      const q = p[part] ?? p.Ear;
      let x: number, z: number;
      if (front) {
        // lifter faces the camera: their left (L) appears on image-right
        let half = HALF_W[part] ?? 0;
        if (part === "Knee" && rep.valgus) half -= rep.valgus * frac;
        x = ox + side * half * ppm;
        z = -q[0] * 0.5;
      } else {
        x = ox + q[0] * ppm + side * 4;
        z = side > 0 ? -0.15 : side < 0 ? 0.15 : 0; // left side nearer the camera
      }
      const y = oy + (o.shiftY ?? 0) + q[1] * ppm;
      const legs = /Ankle|Knee|Heel|Toe/.test(part);
      const feet = /Ankle|Heel|Toe/.test(part);
      let vis = front || side >= 0 ? 0.95 : 0.75;
      if (o.visRange) vis = o.visRange[0] + rand() * (o.visRange[1] - o.visRange[0]);
      if (o.nearVis !== undefined && side > 0) vis = o.nearVis;
      if ((hidden && legs) || (o.hideFeet && feet)) vis = 0.1;
      if (y > h) vis = Math.min(vis, 0.2); // MediaPipe reports out-of-frame points with low visibility
      lms[mi] = { x: (x + gauss() * noise) / w, y: (y + gauss() * noise) / h, z, visibility: vis };
      // world landmarks (metres, origin between the hips, y down); lateral = lifter's left
      let lat = side * (HALF_W[part] ?? 0);
      if (part === "Knee" && rep.valgus) lat -= side * rep.valgus * frac;
      let fwd = q[0] - hipQ[0];
      if (part === "Knee" && side < 0 && rep.asym) fwd += rep.asym * frac;
      const wn = () => gauss() * 0.004;
      world[mi] = front
        ? { x: lat + wn(), y: q[1] - hipQ[1] + wn(), z: -fwd + wn() }
        : { x: fwd + wn(), y: q[1] - hipQ[1] + wn(), z: -lat + wn() };
    }
    frames.push({ tMs: (i * 1000) / fps, lms, world: o.world === false ? undefined : world });
  }
  return { w, h, frames };
}
