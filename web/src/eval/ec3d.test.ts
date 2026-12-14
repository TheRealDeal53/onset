// EC3D per-mistake evaluation. Runs only when the rendered clips exist:
//   python -m onset.datasets.ec3d data/ec3d/data_3D.pickle --out data/ec3d/clips
//   cd web && ONSET_EC3D_DIR=../data/ec3d/clips npx vitest run src/eval/ec3d   -> results/ec3d_eval.md
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { auc, loso, type ClipResult } from "./clips";
import { angleError, confusion, flagged, losoThreshold, rates, runEc3d, subAuc, TARGETS, type Ec3dClip, type Ec3dResult } from "./ec3d";

describe("ec3d metrics", () => {
  const r = (fault: Ec3dResult["fault"], status: string, sub: number): Ec3dResult =>
    ({ subject: "S1", view: "side", fault, engineView: "side", reps: 1, score: 80, checks: { depth: { status, sub } } });
  it("counts mistake reps as positives and correct reps as negatives", () => {
    const rs = [r("shallow", "fault", 0.1), r("shallow", "good", 0.9), r("correct", "good", 1), r("correct", "warn", 0.5), r("front_bent", "fault", 0)];
    expect(confusion(rs, "shallow", "depth", ["side"])).toEqual({ tp: 1, fn: 1, tn: 1, fp: 1, na: 0 });
    expect(subAuc(rs, "shallow", "depth", ["side"])).toBeCloseTo(0.75); // 3 of 4 mistake–correct pairs ordered right
  });
});

const dir = process.env.ONSET_EC3D_DIR;
const pc = (x: number) => (Number.isFinite(x) ? `${(100 * x).toFixed(0)}%` : "n/a");
const f2 = (x: number) => (Number.isFinite(x) ? x.toFixed(2) : "n/a");

describe.skipIf(!dir)("EC3D (ONSET_EC3D_DIR)", () => {
  it("evaluates every rep", { timeout: 600_000 }, () => {
    const files = readdirSync(dir!).filter((f) => f.endsWith(".json")).sort();
    const res: Record<"strict" | "relaxed", Ec3dResult[]> = { strict: [], relaxed: [] };
    for (const f of files) {
      const c = JSON.parse(readFileSync(join(dir!, f), "utf8")) as Ec3dClip;
      res.strict.push(runEc3d(c, true));
      res.relaxed.push(runEc3d(c, false));
    }
    const subjects = [...new Set(res.strict.map((x) => x.subject))].sort();
    const reps = files.length / 3;
    const L: string[] = [
      "# Per-mistake evaluation on EC3D (real people, labelled squat mistakes)", "",
      `Data: EC3D (Zhao et al., *3D Pose Based Feedback for Physical Exercises*, ACCV 2022): ${subjects.length} subjects, ${reps} squat reps, each performed correctly or with one instructed mistake. 3D poses were triangulated from 4 GoPros. Each rep is rendered through a virtual phone camera from the front, side and 45° (${process.env.ONSET_EC3D_NOISE ?? "2 px"} keypoint noise), giving ${files.length} clips.`,
      "",
      "**What this measures:** whether Onset's fixed rules catch real, labelled mistakes. **What it does not:** MediaPipe tracking on phone video. The keypoints here are cleaner than a live camera's. The rules were not tuned on this data; a check flags a rep when it shows amber or red in the app.", "",
    ];
    for (const mode of ["strict", "relaxed"] as const) {
      const rs = res[mode];
      const detected = rs.filter((x) => x.score !== null).length;
      L.push(`## ${mode === "strict" ? "Strict mode (app default)" : "Relaxed mode"}`, "",
        `Reps detected and scored: ${detected}/${rs.length} (${pc(detected / rs.length)}).`, "",
        "| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |",
        "|---|---|---|---|---|---|---|---|");
      for (const t of TARGETS) {
        const c = confusion(rs, t.fault, t.check, t.views);
        const q = rates(c);
        L.push(`| ${t.name} | ${t.views.join(", ")} | ${q.n}${c.na ? ` (+${c.na} not measured)` : ""} | ${pc(q.recall)} | ${pc(q.precision)} | ${pc(q.spec)} | ${f2(q.f1)} | ${f2(subAuc(rs, t.fault, t.check, t.views))} |`);
      }
      L.push("", "Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):", "",
        "| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |", "|---|---|---|---|---|---|");
      for (const t of TARGETS) {
        const { c, cuts } = losoThreshold(rs, t.fault, t.check, t.views, t.low);
        const q = rates(c);
        L.push(`| ${t.name} | ${pc(q.recall)} | ${pc(q.precision)} | ${pc(q.spec)} | ${f2(q.f1)} | ${cuts.map((x) => x.toFixed(2)).join(", ")} |`);
      }
      // per subject recall / specificity for the main checks (is it consistent across people?)
      L.push("", "Per subject (recall / specificity):", "", `| check | ${subjects.join(" | ")} |`, `|---|${subjects.map(() => "---").join("|")}|`);
      for (const t of TARGETS) {
        const cells = subjects.map((s) => {
          const q = rates(confusion(rs.filter((x) => x.subject === s), t.fault, t.check, t.views));
          return `${pc(q.recall)} / ${pc(q.spec)}`;
        });
        L.push(`| ${t.name} | ${cells.join(" | ")} |`);
      }
      // whole-rep score: correct vs any mistake, threshold chosen leave-one-subject-out
      L.push("", "Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):", "",
        "| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |", "|---|---|---|---|---|---|");
      const checked = (x: Ec3dResult) => x.fault === "correct" || x.fault === "shallow" || x.fault === "knees_in";
      for (const [label, keep] of [["all mistakes", () => true], ["mistakes Onset checks for", checked]] as const)
      for (const view of ["front", "side", "diagonal"]) {
        const cr: ClipResult[] = rs.filter((x) => x.view === view && keep(x)).map((x) => ({
          subject: x.subject, exercise: "squat", view, bad: x.fault !== "correct", score: x.score, reps: x.reps, scored: x.score === null ? 0 : 1, subs: {},
        }));
        const lo = loso(cr);
        L.push(`| ${label} | ${view} | ${f2(auc(cr))} | ${f2(lo.bal)} | ${pc(lo.sens)} | ${pc(lo.spec)} |`);
      }
      // false alarms: any flag on correct reps, by check
      const correct = rs.filter((x) => x.fault === "correct" && x.score !== null);
      const ids = [...new Set(correct.flatMap((x) => Object.keys(x.checks)))].sort();
      const fa = ids.map((id) => {
        const m = correct.filter((x) => x.checks[id] && x.checks[id].status !== "na");
        return { id, n: m.length, k: m.filter((x) => flagged(x.checks[id].status)).length };
      }).filter((x) => x.n);
      L.push("", `Flags on correctly performed reps (${correct.length} rep-views):`, "", "| check | flagged | of |", "|---|---|---|",
        ...fa.map((x) => `| ${x.id} | ${pc(x.k / x.n)} | ${x.n} |`), "");
      if (mode === "strict") {
        L.push("Measurement accuracy against the 3D ground truth (deepest point of each rep, near-side thigh; torso = shoulders vs hips):", "",
          "| measure | view | reps | mean abs error | 90th pct error | bias | below/above parallel agrees |", "|---|---|---|---|---|---|---|");
        for (const [check, key, name] of [["depth", "thigh", "Thigh angle (depth)"], ["torso", "lean", "Torso lean"]] as const)
          for (const view of ["side", "diagonal"]) {
            const a = angleError(rs, check, key, view);
            L.push(`| ${name} | ${view} | ${a.n} | ${a.mae.toFixed(1)}° | ${a.p90.toFixed(1)}° | ${a.bias >= 0 ? "+" : ""}${a.bias.toFixed(1)}° | ${key === "thigh" ? pc(a.sameSide) : "—"} |`);
          }
        L.push("");
      }
      const viewOk = rs.filter((x) => (x.view === "diagonal" ? "oblique" : x.view) === x.engineView).length;
      L.push(`Camera view recognised correctly: ${viewOk}/${rs.length}.`, "");
    }
    L.push("Not covered:", "",
      "- **Feet too wide.** Onset has no stance-width check.",
      "- **Front bent.** Despite the name, these reps are *more upright* than the correct ones in the 3D data (median torso lean at the bottom 9° vs 29°, shins further forward). Onset's torso check looks for the opposite fault, too much forward lean, so no check targets this label.", "",
      "Reference point, not a like-for-like comparison: the EC3D authors' GCN, trained on 3 subjects and tested on the 4th, reports 90–100% per-class accuracy for these squat mistakes (57% for front bent).", "");
    const out = L.join("\n");
    writeFileSync(join(__dirname, "../../../results", process.env.ONSET_EC3D_OUT ?? "ec3d_eval.md"), out);
    console.log(out);
    expect(files.length).toBeGreaterThan(0);
  });
});
