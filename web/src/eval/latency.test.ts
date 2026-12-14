// Engine cost per camera frame (pose model excluded): `ONSET_WRITE_RESULTS=1 npx vitest run src/eval/latency`
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, it } from "vitest";
import { exerciseById } from "../lib/engine/exercises";
import { LiveSession } from "../lib/engine/session";
import { synthesize } from "../lib/engine/synth";

const pct = (a: number[], p: number) => [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor((p / 100) * a.length))];

it("form engine costs well under one frame budget", () => {
  const rows: string[] = [];
  for (const id of ["squat", "pushup"]) {
    const { w, h, frames } = synthesize({ exercise: id === "pushup" ? "pushup" : "squat", reps: Array.from({ length: 12 }, () => ({})) });
    const push: number[] = [], snap: number[] = [];
    for (let run = 0; run < 3; run++) {
      const s = new LiveSession(exerciseById(id));
      for (const f of frames) {
        const a = performance.now();
        s.push(f.tMs, f.lms, w, h, f.world);
        const b = performance.now();
        if (run > 0) push.push(b - a); // run 0 = JIT warm-up
        if (f.tMs % 125 < 34) { s.snapshot(); if (run > 0) snap.push(performance.now() - b); }
      }
    }
    rows.push(`| ${id} | ${push.length} | ${pct(push, 50).toFixed(3)} | ${pct(push, 95).toFixed(3)} | ${pct(push, 99).toFixed(3)} | ${pct(snap, 95).toFixed(3)} |`);
    expect(pct(push, 95)).toBeLessThan(5);
  }
  const md = ["# Form-engine cost per frame", "", `Node ${process.version}, ${process.arch}. Synthetic 12-rep sets, 2 timed runs after warm-up. Excludes the pose model.`, "",
    "| exercise | frames | push p50 ms | push p95 ms | push p99 ms | snapshot p95 ms |", "|---|---|---|---|---|---|", ...rows, ""].join("\n");
  console.log(md);
  if (process.env.ONSET_WRITE_RESULTS) writeFileSync(join(__dirname, "../../../results/engine_latency.md"), md);
});
