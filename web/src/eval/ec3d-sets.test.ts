// Two measurements on EC3D that need whole sets or a clean reference (run when the clips exist):
//   1. False alerts on sets of correctly performed reps, and detection of a mid-set breakdown,
//      with the 2-consecutive-rep persistence rule vs alerting on the first deviating rep.
//   2. Keypoint jitter: knee angle from raw vs One Euro-filtered noisy keypoints, against the
//      noise-free rendering of the same rep; plus the lag the filter adds.
//   cd web && ONSET_EC3D_DIR=../data/ec3d/clips_n5 ONSET_EC3D_CLEAN=../data/ec3d/clips_n0 \
//     npx vitest run src/eval/ec3d-sets            -> results/ec3d_sets.md
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { exerciseById } from "../lib/engine/exercises";
import { OneEuro } from "../lib/engine/filters";
import { LiveSession } from "../lib/engine/session";
import type { Ec3dClip } from "./ec3d";

const dir = process.env.ONSET_EC3D_DIR;
const clean = process.env.ONSET_EC3D_CLEAN;
const load = (d: string, f: string) => JSON.parse(readFileSync(join(d, f), "utf8")) as Ec3dClip & { source: string };

/** Run reps back to back as one set; returns alerts (rep index where each started) and scored reps. */
function runSet(clips: Ec3dClip[], persist: number) {
  const s = new LiveSession(exerciseById("squat"), { strict: true, persist });
  let off = 0;
  for (const c of clips) {
    for (const f of c.frames)
      s.push(off + f.t, f.lms.map(([x, y, z, v]) => ({ x, y, z, visibility: v })), c.w, c.h, f.world?.map(([x, y, z]) => ({ x, y, z })));
    off += c.frames[c.frames.length - 1].t + 1000 / 30;
  }
  const snap = s.snapshot();
  return { alerts: snap.alerts, reps: snap.reps.length };
}

function kneeAngle(l: number[][], w: number, h: number) {
  const P = (i: number) => [l[i][0] * w, l[i][1] * h];
  const [a, b, c] = [P(23), P(25), P(27)];
  const u = [a[0] - b[0], a[1] - b[1]], v = [c[0] - b[0], c[1] - b[1]];
  return (180 / Math.PI) * Math.acos((u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v)));
}
const rms = (a: number[]) => Math.sqrt(a.reduce((s, x) => s + x * x, 0) / a.length);

describe.skipIf(!dir || !clean)("EC3D sets and filtering", () => {
  it("measures persistence and jitter", { timeout: 900_000 }, () => {
    const files = readdirSync(dir!).filter((f) => f.endsWith(".json")).sort();
    const by = (subj: string, fault: string, view: string) =>
      files.filter((f) => f.startsWith(`${subj}_${fault}_`) && f.endsWith(`_${view}.json`)).map((f) => load(dir!, f));
    const subjects = [...new Set(files.map((f) => f.split("_")[0]))].sort();
    const views = ["front", "side", "diagonal"];
    const L: string[] = ["# EC3D: alerts across sets, and keypoint filtering", "",
      "Sets are built by running one person's labelled reps back to back (2.5 s standing between reps), rendered with 5 px 2D / 2.5 cm 3D noise. Strict mode.", ""];

    // ---- 1. persistence rule ----
    type R = { good: number[]; kinds: Record<string, number>; caught: number; lateBy: number[]; early: number; sets: number; byFault: Record<string, [number, number]> };
    const res: Record<number, R> = {};
    for (const persist of [1, 2]) {
      const r: R = { good: [], kinds: {}, caught: 0, lateBy: [], early: 0, sets: 0, byFault: {} };
      for (const s of subjects) for (const v of views) {
        const good = by(s, "correct", v);
        // one set per person and camera angle, in the order the reps were recorded (independent sets)
        const g = runSet(good, persist);
        r.good.push(g.alerts.length);
        for (const a of g.alerts) r.kinds[a.title] = (r.kinds[a.title] ?? 0) + 1;
        for (const fault of ["knees_in", "shallow", "front_bent", "feet_wide"]) {
          const bad = by(s, fault, v).slice(0, 5);
          if (bad.length < 4) continue;
          const set = [...good.slice(0, 5), ...bad];
          const out = runSet(set, persist);
          r.sets++;
          const after = out.alerts.filter((a) => a.rep >= 6);
          const bf = (r.byFault[fault] ??= [0, 0]);
          bf[1]++;
          if (after.length) bf[0]++;
          if (out.alerts.some((a) => a.rep < 6)) r.early++;
          if (after.length) {
            r.caught++;
            // reps of the breakdown seen before the alert fired (the alert fires on its last rep)
            r.lateBy.push(Math.min(...after.map((a) => a.rep)) - 6 + persist);
          }
        }
      }
      res[persist] = r;
    }
    const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
    const row = (p: number) => {
      const r = res[p];
      const withAny = r.good.filter((x) => x > 0).length;
      return `| ${p === 2 ? "2 consecutive reps (app)" : "first deviating rep"} | ${mean(r.good).toFixed(2)} | ${withAny}/${r.good.length} | ${r.caught}/${r.sets} (${Math.round((100 * r.caught) / r.sets)}%) | ${mean(r.lateBy).toFixed(1)} | ${r.early}/${r.sets} |`;
    };
    L.push("## Alerts: persistence rule", "",
      `Good sets: ${res[2].good.length} (each person's ~10 correct reps in recorded order, × 3 camera angles). Breakdown sets: ${res[2].sets} (5 correct reps, then up to 5 reps of one labelled mistake; 4 people × 3 angles × 4 mistakes).`, "",
      "| alert when a change lasts | false alerts per good set | good sets with any alert | breakdowns alerted | reps into breakdown when alerted | breakdown sets with an alert before the breakdown |",
      "|---|---|---|---|---|---|", row(1), row(2), "",
      "False alerts on good sets, by type:", "",
      ...[1, 2].map((p) => `- ${p === 2 ? "2 consecutive reps" : "first deviating rep"}: ${Object.entries(res[p].kinds).map(([k, v]) => `${k} ×${v}`).join(", ") || "none"}`), "",
      "Breakdowns alerted, by mistake (2-rep rule / first rep):", "",
      ...Object.keys(res[2].byFault).map((f) => `- ${f}: ${res[2].byFault[f][0]}/${res[2].byFault[f][1]} / ${res[1].byFault[f][0]}/${res[1].byFault[f][1]}`), "");

    // ---- 2. One Euro filtering ----
    const errRaw: number[] = [], errFilt: number[] = [], lagMs: number[] = [];
    let n = 0;
    for (const f of files.filter((x) => x.endsWith("_side.json"))) {
      const noisy = load(dir!, f), ref = load(clean!, f);
      const flt = new OneEuro(30); // the live session's filter and settings
      const a: number[] = [], b: number[] = [], g: number[] = [];
      for (let i = 0; i < noisy.frames.length; i++) {
        const lm = noisy.frames[i].lms;
        const flat = lm.flatMap((p) => [p[0] * noisy.w, p[1] * noisy.h]);
        const sm = flt.step(flat, 1 / 30);
        const smL = lm.map((_, j) => [sm[2 * j] / noisy.w, sm[2 * j + 1] / noisy.h]);
        a.push(kneeAngle(lm, noisy.w, noisy.h));
        b.push(kneeAngle(smL, noisy.w, noisy.h));
        g.push(kneeAngle(ref.frames[i].lms, ref.w, ref.h));
      }
      const skip = 10; // filter warm-up
      for (let i = skip; i < a.length; i++) { errRaw.push(a[i] - g[i]); errFilt.push(b[i] - g[i]); }
      // lag: shift (0..200 ms, 1 ms steps) of the clean signal that best matches the filtered one
      let best = 0, bestE = Infinity;
      for (let ms = 0; ms <= 200; ms++) {
        const sh = (ms / 1000) * 30;
        const e: number[] = [];
        for (let i = skip + 8; i < b.length; i++) {
          const x = i - sh, i0 = Math.floor(x), fr = x - i0;
          e.push(b[i] - (g[i0] * (1 - fr) + g[i0 + 1] * fr));
        }
        const r = rms(e);
        if (r < bestE) { bestE = r; best = ms; }
      }
      lagMs.push(best);
      n++;
    }
    const lr = rms(errRaw), lf = rms(errFilt);
    const lagSorted = [...lagMs].sort((x, y) => x - y);
    L.push("## Keypoint filtering (side view, knee angle)", "",
      `${n} reps. Error = knee angle from noisy keypoints minus the same angle from the noise-free rendering.`, "",
      "| | RMS error vs noise-free |", "|---|---|",
      `| raw keypoints | ${lr.toFixed(2)}° |`, `| One Euro filtered (live settings) | ${lf.toFixed(2)}° |`, "",
      `Jitter reduced ${Math.round(100 * (1 - lf / lr))}%. Added lag: median ${lagSorted[Math.floor(n / 2)]} ms (best-matching time shift per rep).`, "");
    const out = L.join("\n");
    writeFileSync(join(__dirname, "../../../results/ec3d_sets.md"), out);
    console.log(out);
    expect(n).toBeGreaterThan(0);
  });
});
