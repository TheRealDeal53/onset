// The learned squat model in the live app. General mode reads each rep on its own; personal mode
// takes the lifter's first 2 tracked reps as their baseline ("do 2 reps with your best form") and
// reads every later rep relative to it, the setup measured in results/tcn_eval.md.
import type { MlRead } from "@/lib/engine/form";
import type { RepReader } from "@/lib/engine/session";
import { repFeatures } from "./features";
import { meanOf, Tcn, withReference, type TcnFile } from "./tcn";

const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
let cache: Promise<{ general: Tcn; personal: Tcn }> | null = null;

export function loadSquatModels(): Promise<{ general: Tcn; personal: Tcn }> {
  cache ??= Promise.all(["general", "personal"].map(async (k) => {
    const r = await fetch(`${BASE}/models/squat_tcn_${k}.json`);
    if (!r.ok) throw new Error(`model ${k}: HTTP ${r.status}`);
    return new Tcn((await r.json()) as TcnFile);
  })).then(([general, personal]) => ({ general, personal }));
  return cache;
}

export const FAULT_TEXT: Record<string, string> = {
  correct: "Clean rep",
  feet_wide: "Feet too wide",
  knees_in: "Knees caving in",
  shallow: "Not deep enough",
  front_bent: "Chest dropping forward",
};

export function squatReader(models: { general: Tcn; personal: Tcn }, personal: boolean): RepReader {
  const baseline: Float32Array[] = [];
  return (frames, reliable): MlRead => {
    const x = repFeatures(frames);
    if (personal && baseline.length < 2) {
      if (reliable) baseline.push(x);
      const g = models.general.predict(x);
      return { mode: "calibrating", ...g, note: `Baseline rep ${baseline.length} of 2` };
    }
    const p = personal ? models.personal.predict(withReference(x, meanOf(baseline))) : models.general.predict(x);
    return { mode: personal ? "personal" : "general", ...p };
  };
}
