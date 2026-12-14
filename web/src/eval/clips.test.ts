// Unit tests for the clip metrics, plus the real-video run when ONSET_CLIPS_DIR is set:
//   cd web && ONSET_CLIPS_DIR=../data/fitness7 npx vitest run src/eval/clips   -> results/fitness7_eval.md
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { auc, loso, pct, runClip, type Clip, type ClipResult } from "./clips";

const r = (subject: string, bad: boolean, score: number | null): ClipResult => ({ subject, exercise: "squat", view: "side", bad, score, reps: 5, scored: 5, subs: {} });

describe("clip metrics", () => {
  it("AUC: perfect separation = 1, reversed = 0, ties = 0.5, abstentions ignored", () => {
    expect(auc([r("a", true, 40), r("a", false, 90), r("b", true, null)])).toBe(1);
    expect(auc([r("a", true, 90), r("a", false, 40)])).toBe(0);
    expect(auc([r("a", true, 70), r("a", false, 70)])).toBe(0.5);
  });
  it("LOSO picks the threshold without looking at the held-out subject", () => {
    const rs = ["a", "b", "c", "d"].flatMap((s) => [r(s, true, 50), r(s, false, 80)]);
    const out = loso(rs);
    expect(out.bal).toBe(1);
    expect(out.subjects).toBe(4);
  });
});

const dir = process.env.ONSET_CLIPS_DIR;
describe.skipIf(!dir)("real video (ONSET_CLIPS_DIR)", () => {
  it("evaluates every exported clip", () => {
    const files = readdirSync(dir!).filter((f) => f.endsWith(".json"));
    const results: Record<"strict" | "relaxed", ClipResult[]> = { strict: [], relaxed: [] };
    const infer: number[] = [];
    for (const f of files) {
      const c = JSON.parse(readFileSync(join(dir!, f), "utf8")) as Clip;
      results.strict.push(runClip(c, true));
      results.relaxed.push(runClip(c, false));
      if (c.infer_ms) infer.push(...c.infer_ms.slice(5)); // skip model warm-up frames
    }
    const L: string[] = ["# Real-video evaluation — Fitness-7 good/bad clips", "",
      "Dataset: *A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels* (Mendeley Data, 10.17632/kgbb3yn47p.3, CC BY 4.0). Phone video, real gym, front/side/diagonal views. One good/bad label per clip.",
      "Pipeline: MediaPipe Pose (full) → the unmodified web engine. The rules are fixed; only the good/bad score threshold is fitted, on the other subjects (leave-one-subject-out).", ""];
    for (const mode of ["strict", "relaxed"] as const) {
      L.push(`## ${mode} grading`, "", "| exercise | view | clips | declined | AUC | LOSO bal. acc | sensitivity | specificity | per-subject acc (mean ± sd) | subjects |", "|---|---|---|---|---|---|---|---|---|---|");
      const rs = results[mode];
      for (const ex of [...new Set(rs.map((x) => x.exercise))].sort())
        for (const view of ["all", ...new Set(rs.filter((x) => x.exercise === ex).map((x) => x.view))].sort()) {
          const g = rs.filter((x) => x.exercise === ex && (view === "all" || x.view === view));
          const lo = loso(g);
          const declined = g.filter((x) => x.score === null).length;
          L.push(`| ${ex} | ${view} | ${g.length} | ${declined} (${((100 * declined) / g.length).toFixed(0)}%) | ${auc(g).toFixed(3)} | ${lo.bal.toFixed(3)} | ${lo.sens.toFixed(2)} | ${lo.spec.toFixed(2)} | ${lo.perSubjectMean.toFixed(2)} ± ${lo.perSubjectSd.toFixed(2)} | ${lo.subjects} |`);
        }
      L.push("");
    }
    if (infer.length) L.push(`Pose model (Python MediaPipe, CPU): ${pct(infer, 50).toFixed(1)} ms p50, ${pct(infer, 95).toFixed(1)} ms p95 per frame over ${infer.length} real frames.`, "");
    writeFileSync(join(__dirname, "../../../results/fitness7_eval.md"), L.join("\n"));
    // per-clip features for the learned model (Python, leave-one-subject-out)
    const ids = [...new Set(results.strict.flatMap((x) => Object.keys(x.subs)))].sort();
    const csv = ["subject,exercise,view,bad,score,reps,scored," + ids.join(","),
      ...results.strict.map((x) => [x.subject, x.exercise, x.view, x.bad ? 1 : 0, x.score ?? "", x.reps, x.scored, ...ids.map((k) => x.subs[k] ?? "")].join(","))];
    writeFileSync(join(dir!, "features.csv"), csv.join("\n") + "\n");
    console.log(L.join("\n"));
    expect(files.length).toBeGreaterThan(0);
  });
});
