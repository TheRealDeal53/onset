// `npm run bench:form` writes results/form_synthetic.md (and results/form_eval.md when
// ONSET_EVAL_DIR points at exported, labelled sessions). Plain `npm test` only asserts.
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { synthesize, type SynthRep } from "../lib/engine/synth";
import { evaluate, metrics, toMarkdown, type LabeledSession } from "./evaluate";

const CHECKS = ["depth", "torso", "heels", "control", "knees3d"];
const FAULTS: Record<string, SynthRep> = {
  depth: { depth: 100 }, torso: { lean: 22 }, heels: { heel: 12 }, control: { bounce: true }, knees3d: { valgus: 0.1 },
};
const OUT = join(__dirname, "../../../results");

function syntheticSubjects(): LabeledSession[] {
  const out: LabeledSession[] = [];
  for (let k = 0; k < 6; k++) {
    let seed = 101 + k * 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    const reps: SynthRep[] = [];
    const labels: Record<string, string[]> = {};
    for (let i = 0; i < 9; i++) {
      const pick = i < 2 || rnd() < 0.35 ? null : CHECKS[Math.floor(rnd() * CHECKS.length)];
      reps.push(pick ? { ...FAULTS[pick] } : {});
      if (pick) labels[String(i + 1)] = [pick];
    }
    const { w, h, frames } = synthesize({ exercise: "squat", reps, seed: 11 + k, noisePx: 1 + 0.5 * k, visRange: k >= 4 ? [0.4, 0.8] : undefined });
    out.push({ subject: `synthetic-${k + 1}`, exercise: "squat", w, h, frames: frames.map((f) => ({ t: f.tMs, lms: f.lms, world: f.world })), labels });
  }
  return out;
}

describe("Phase 2 evaluation harness", () => {
  it("scores each check per held-out (synthetic) subject", () => {
    const res = evaluate(syntheticSubjects(), CHECKS);
    expect(res.missed).toBe(0);
    for (const id of CHECKS) expect(metrics.f1(res.pooled[id])).toBeGreaterThanOrEqual(0.8);
    if (process.env.ONSET_WRITE_RESULTS)
      writeFileSync(join(OUT, "form_synthetic.md"), toMarkdown(res, "Form checks vs labels — SYNTHETIC subjects",
        "Sanity check only: 6 synthetic lifters (different noise and confidence levels), one injected fault per labelled rep, strict mode. Synthetic faults are cleaner than real ones, so these numbers are an upper bound, not real-world accuracy."));
  });

  const dir = process.env.ONSET_EVAL_DIR;
  it.skipIf(!dir)("scores exported real sessions (ONSET_EVAL_DIR)", () => {
    const sessions = readdirSync(dir!).filter((f) => f.endsWith(".json")).map((f) => JSON.parse(readFileSync(join(dir!, f), "utf8")) as LabeledSession);
    const ids = [...new Set(sessions.flatMap((s) => Object.values(s.labels).flat()))];
    const res = evaluate(sessions, ids);
    writeFileSync(join(OUT, "form_eval.md"), toMarkdown(res, "Form checks vs labels — exported sessions", `${sessions.length} sessions from ${new Set(sessions.map((s) => s.subject)).size} subjects.`));
  });
});
