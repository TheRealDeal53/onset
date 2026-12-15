// Exports the rule engine's per-clip verdicts so the learned model (Python) can be compared with
// the rules on exactly the same clips:
//   ONSET_EC3D_DIR=../data/ec3d/clips_n5 npx vitest run src/eval/ec3d-rule-preds  -> <dir>.rules.json
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { runEc3d, type Ec3dClip } from "./ec3d";

const dir = process.env.ONSET_EC3D_DIR;

describe.skipIf(!dir)("rule verdicts per clip", () => {
  it("writes them", { timeout: 600_000 }, () => {
    const out: Record<string, { scored: boolean; checks: Record<string, { status: string; sub?: number }> }> = {};
    for (const f of readdirSync(dir!).filter((x) => x.endsWith(".json")).sort()) {
      const r = runEc3d(JSON.parse(readFileSync(join(dir!, f), "utf8")) as Ec3dClip, true);
      const keep: Record<string, { status: string; sub?: number }> = {};
      for (const id of ["depth", "knees", "knees3d"]) if (r.checks[id]) keep[id] = { status: r.checks[id].status, sub: r.checks[id].sub };
      out[f.replace(/\.json$/, "")] = { scored: r.score !== null, checks: keep };
    }
    writeFileSync(`${dir!.replace(/\/$/, "")}.rules.json`, JSON.stringify(out));
    expect(Object.keys(out).length).toBeGreaterThan(0);
  });
});
