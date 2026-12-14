// End-to-end: synthetic camera landmarks with known faults -> LiveSession -> verdicts.
import { describe, expect, it } from "vitest";
import { exerciseById } from "../exercises";
import { LiveSession } from "../session";
import { synthesize, type SynthOpts } from "../synth";

function run(id: string, o: SynthOpts, strict = true) {
  const s = new LiveSession(exerciseById(id), { strict });
  const { w, h, frames } = synthesize(o);
  for (const f of frames) s.push(f.tMs, f.lms, w, h, f.world);
  return s.snapshot();
}
const check = (r: { checks: { id: string; status: string }[] }, id: string) => r.checks.find((c) => c.id === id)?.status;

describe("squat, side view", () => {
  const good = { depth: 128 };
  const snap = run("squat", { exercise: "squat", reps: [good, good, good, good, { depth: 100, lean: 24 }, { depth: 98, lean: 25 }, { depth: 96, lean: 26 }] });

  it("calibrates, sees a side view and finds every rep", () => {
    expect(snap.stage).toBe("active");
    expect(snap.view).toBe("side");
    expect(snap.reps.length).toBe(7);
    expect(snap.reps.every((r) => r.reliable)).toBe(true);
  });
  it("scores deep reps well and flags shallow ones", () => {
    expect(check(snap.reps[0], "depth")).toBe("good");
    expect(snap.reps.slice(0, 4).every((r) => r.score! >= 90)).toBe(true);
    expect(check(snap.reps[0], "tempo")).toBe("good");
    expect(check(snap.reps[0], "lockout")).toBe("good");
    expect(check(snap.reps[5], "depth")).toBe("fault");
    expect(snap.reps[5].score!).toBeLessThan(snap.reps[0].score!);
  });
  it("detects the onset of breakdown at the right rep", () => {
    const depth = snap.alerts.find((a) => a.id === "depth");
    expect(depth?.rep).toBe(5);
    expect(snap.alerts.find((a) => a.id === "torso")?.rep).toBe(5);
  });
  it("does not pretend to see knee valgus from the side", () => {
    expect(snap.reps[0].checks.find((c) => c.id === "knees")?.status).toBe("na");
  });
});

describe("squat heel lift", () => {
  it("flags heels coming up", () => {
    const snap = run("squat", { exercise: "squat", reps: [{ depth: 128 }, { depth: 128, heel: 14 }] });
    expect(check(snap.reps[0], "heels")).toBe("good");
    expect(check(snap.reps[1], "heels")).toBe("fault");
  });
});

describe("squat, front view", () => {
  const snap = run("squat", {
    exercise: "squat", view: "front",
    reps: [{}, {}, {}, { valgus: 0.08 }, { valgus: 0.09 }, { valgus: 0.1 }],
  });
  it("finds reps from hip drop and catches knees caving in", () => {
    expect(snap.view).toBe("front");
    expect(snap.reps.length).toBe(6);
    expect(check(snap.reps[0], "knees")).toBe("good");
    expect(check(snap.reps[4], "knees")).toBe("fault");
    expect(snap.alerts.find((a) => a.id === "knees")?.rep).toBe(4);
  });
  it("withholds depth from the front", () => {
    expect(check(snap.reps[0], "depth")).toBe("na");
  });
});

describe("push-up", () => {
  const snap = run("pushup", { exercise: "pushup", reps: [{}, {}, {}, { sag: 0.12 }, { depth: 55 }] });
  it("finds reps, flags hip sag and shallow reps", () => {
    expect(snap.reps.length).toBe(5);
    expect(check(snap.reps[0], "line")).toBe("good");
    expect(check(snap.reps[0], "depth")).toBe("good");
    expect(check(snap.reps[3], "line")).toBe("fault");
    expect(check(snap.reps[4], "depth")).toBe("fault");
  });
});

describe("tracking quality gate", () => {
  it("withholds a rep when the legs are hidden for most of it, and says why", () => {
    const snap = run("squat", {
      exercise: "squat", reps: [{}, {}, {}],
      hideLegs: (t) => t > 4.0 && t < 5.6,
    });
    const hidden = snap.reps.find((r) => !r.reliable);
    expect(hidden?.score).toBeNull();
    expect(hidden?.withheld).toMatch(/not scored/i);
  });
  it("reports why nobody is tracked", () => {
    const s = new LiveSession(exerciseById("squat"));
    s.push(0, null, 1280, 720);
    expect(s.snapshot().tracking.reason).toMatch(/no one in view/i);
  });
});

describe("no phantom reps", () => {
  it("ignores small knee bends while standing around", () => {
    const snap = run("squat", { exercise: "squat", reps: [{ depth: 15 }, { depth: 18 }, { depth: 12 }] });
    expect(snap.stage).toBe("active");
    expect(snap.reps.length).toBe(0);
  });
  it("still counts and flags a genuinely partial rep", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, {}, { depth: 70 }] });
    expect(snap.reps.length).toBe(3);
    expect(check(snap.reps[2], "depth")).toBe("fault");
  });
});

describe("real-world conditions (not a perfect setup)", () => {
  const reps = [{}, {}, {}, {}];
  const scoredChecks = (snap: ReturnType<typeof run>) => snap.reps.filter((r) => r.reliable);

  it("works with the feet hidden: counts reps, scores depth and torso, skips only the heel check", () => {
    const snap = run("squat", { exercise: "squat", reps, hideFeet: true });
    expect(snap.stage).toBe("active");
    expect(snap.tracking.ok).toBe(true);
    expect(snap.reps.length).toBe(4);
    expect(scoredChecks(snap).length).toBe(4);
    expect(check(snap.reps[0], "depth")).toBe("good");
    expect(check(snap.reps[0], "torso")).toBe("good");
    const heels = snap.reps[0].checks.find((c) => c.id === "heels")!;
    expect(heels.status).toBe("na");
    expect(heels.display).toMatch(/feet/);
    expect(snap.hint).toMatch(/feet/i);
  });

  it("works with the feet cut off by the bottom of the frame", () => {
    const snap = run("squat", { exercise: "squat", reps, shiftY: 90 });
    expect(snap.tracking.ok).toBe(true);
    expect(snap.reps.length).toBe(4);
    expect(check(snap.reps[0], "depth")).toBe("good");
  });

  it("falls back to the other side when the near side is poorly seen", () => {
    const snap = run("squat", { exercise: "squat", reps, nearVis: 0.15 });
    expect(snap.reps.length).toBe(4);
    expect(scoredChecks(snap).length).toBe(4);
  });

  it("bridges brief dropouts instead of pausing the set", () => {
    const snap = run("squat", { exercise: "squat", reps, hideLegs: (t) => (t > 2.2 && t < 2.6) || (t > 5.3 && t < 5.7) });
    expect(snap.reps.length).toBe(4);
    expect(scoredChecks(snap).length).toBe(4);
  });

  it("copes with low, jittery confidences and noisy keypoints", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, {}, {}, { depth: 95 }], visRange: [0.35, 0.7], noisePx: 4, leadS: 1.2 });
    expect(snap.reps.length).toBe(4);
    expect(check(snap.reps[0], "depth")).toBe("good");
    expect(check(snap.reps[3], "depth")).toBe("fault");
  });

  it("push-up still checks the body line when the feet are out of view", () => {
    const snap = run("pushup", { exercise: "pushup", reps: [{}, {}, { sag: 0.12 }], hideFeet: true });
    expect(snap.reps.length).toBe(3);
    expect(check(snap.reps[0], "line")).toBe("good");
    expect(check(snap.reps[2], "line")).not.toBe("good");
  });
});

describe("strict, specific scoring", () => {
  it("catches hips rising before the chest and says by how much", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { hipsFirst: 14 }] });
    expect(check(snap.reps[0], "sync")).toBe("good");
    const sync = snap.reps[1].checks.find((c) => c.id === "sync")!;
    expect(sync.status).not.toBe("good");
    expect(sync.tip).toMatch(/hips shot up first/i);
    expect(sync.tip).toMatch(/\d+°/);
  });

  it("caps a rep with a major fault, however good the rest is", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { depth: 92 }] });
    expect(check(snap.reps[1], "depth")).toBe("fault");
    expect(snap.reps[1].score!).toBeLessThanOrEqual(69);
    expect(snap.reps[1].capped).toMatch(/major fault/i);
  });

  it("gives a tip with the actual shortfall, not a canned line", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { depth: 112 }] });
    const depth = snap.reps[1].checks.find((c) => c.id === "depth")!;
    expect(depth.status).not.toBe("good");
    expect(depth.tip).toMatch(/\d+° short of parallel/);
    expect(depth.tip).toMatch(/\d+ cm lower/);
  });

  it("scores slightly-off reps clearly below clean ones (no free half points)", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { depth: 116, lean: 8 }] });
    expect(snap.reps[0].score!).toBeGreaterThanOrEqual(90);
    expect(snap.reps[0].score! - snap.reps[1].score!).toBeGreaterThanOrEqual(12);
  });
});

describe("45° camera correction", () => {
  it("un-foreshortens torso lean seen from an angle", async () => {
    const { measure, hcompFromRatio } = await import("../measures");
    const xy = new Float64Array(52).fill(0);
    const set = (k: number, x: number, y: number) => ((xy[2 * k] = x), (xy[2 * k + 1] = y));
    // Neck(18) is 30 px ahead of and 100 px above Hip(19): ~17° lean when filmed side-on
    set(18, 130, 0); set(19, 100, 100);
    const base = { side: "L" as const, facing: 1, scale: 300, base: { footRiseL: 0, footRiseR: 0, hipY: 0, tilt: 0 } };
    const side = measure(xy, base).trunkLean;
    const oblique = measure(xy, { ...base, hcomp: hcompFromRatio(0.45) }).trunkLean;
    expect(side).toBeCloseTo(16.7, 0);
    expect(oblique).toBeGreaterThan(side * 1.2);
  });
});

describe("perfect-form standard (strict mode)", () => {
  it("marks clean reps perfect and counts the streak", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, {}, {}, { depth: 112 }, {}] });
    expect(snap.reps.slice(0, 3).every((r) => r.perfect)).toBe(true);
    expect(snap.reps[3].perfect).toBe(false);
    expect(snap.perfect).toBe(4);
    expect(snap.bestStreak).toBe(3);
    expect(snap.streak).toBe(1);
  });
  it("strict mode scores a slightly-off rep lower than standard mode", () => {
    const o: SynthOpts = { exercise: "squat", reps: [{}, { depth: 116, lean: 6 }] };
    expect(run("squat", o, true).reps[1].score!).toBeLessThan(run("squat", o, false).reps[1].score!);
  });
  it("catches a bounce out of the bottom", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { bounce: true }] });
    expect(check(snap.reps[0], "control")).toBe("good");
    expect(check(snap.reps[1], "control")).toBe("fault");
  });
});

describe("Phase 3: 3D estimates from world landmarks", () => {
  it("sees knees caving in from a side view", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, {}, { valgus: 0.1 }] });
    expect(snap.has3d).toBe(true);
    expect(check(snap.reps[0], "knees3d")).toBe("good");
    expect(check(snap.reps[2], "knees3d")).not.toBe("good");
  });
  it("flags one leg doing more than the other", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { asym: 0.12 }] });
    expect(check(snap.reps[0], "even3d")).toBe("good");
    expect(check(snap.reps[1], "even3d")).not.toBe("good");
  });
  it("leaves 3D checks out entirely when world landmarks are unavailable", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, {}], world: false });
    expect(snap.reps[0].checks.find((c) => c.id === "knees3d")).toBeUndefined();
    expect(snap.reps[0].score!).toBeGreaterThanOrEqual(90);
  });
});

describe("Phase 5: rep-shape consistency (DTW) and onset", () => {
  it("rates repeat reps as matching, and flags when the pattern changes for 2+ reps", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, {}, {}, { depth: 95, lean: 26 }, { depth: 93, lean: 28 }] });
    expect(check(snap.reps[1], "consistency")).toBe("good");
    expect(check(snap.reps[3], "consistency")).not.toBe("good");
    expect(snap.alerts.find((a) => a.id === "shape")?.rep).toBe(4);
  });
});

describe("Phase 4: load-split estimate", () => {
  it("reports a hip share, and it rises when the torso leans more", () => {
    const snap = run("squat", { exercise: "squat", reps: [{}, { lean: 25 }] });
    expect(snap.reps[0].load).toBeGreaterThan(0.2);
    expect(snap.reps[0].load).toBeLessThan(0.9);
    expect(snap.reps[1].load!).toBeGreaterThan(snap.reps[0].load!);
  });
});
