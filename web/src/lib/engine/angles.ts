// Sports2D / Pose2Sim angle conventions. Port of onset/pose/angles.py; parity-tested.

import { KP, type KpName } from "./schema";
import { deg, nanmedian } from "./math";

type AngleDef = [KpName[], number, number]; // points, offset, sign

export const ANGLES: Record<string, AngleDef> = {
  "right ankle": [["RKnee", "RAnkle", "RBigToe", "RHeel"], 90, 1],
  "left ankle": [["LKnee", "LAnkle", "LBigToe", "LHeel"], 90, 1],
  "right knee": [["RAnkle", "RKnee", "RHip"], -180, 1],
  "left knee": [["LAnkle", "LKnee", "LHip"], -180, 1],
  "right hip": [["RKnee", "RHip", "Hip", "Neck"], 0, -1],
  "left hip": [["LKnee", "LHip", "Hip", "Neck"], 0, -1],
  "right shoulder": [["RElbow", "RShoulder", "Hip", "Neck"], 0, -1],
  "left shoulder": [["LElbow", "LShoulder", "Hip", "Neck"], 0, -1],
  "right elbow": [["RWrist", "RElbow", "RShoulder"], 180, -1],
  "left elbow": [["LWrist", "LElbow", "LShoulder"], 180, -1],
  "right foot": [["RBigToe", "RHeel"], 0, -1],
  "left foot": [["LBigToe", "LHeel"], 0, -1],
  "right shank": [["RAnkle", "RKnee"], 0, -1],
  "left shank": [["LAnkle", "LKnee"], 0, -1],
  "right thigh": [["RKnee", "RHip"], 0, -1],
  "left thigh": [["LKnee", "LHip"], 0, -1],
  trunk: [["Neck", "Hip"], 0, -1],
};
export type AngleName = keyof typeof ANGLES;

const wrap = (a: number) => ((((a + 180) % 360) + 360) % 360) - 180;
const ang = (dx: number, dy: number) => deg(Math.atan2(dy, dx));

/** Angle for one frame (xy = 52 numbers). x is mirrored when facing < 0. */
export function angleOf(xy: ArrayLike<number>, off: number, name: string, facing: number): number {
  const [pts, offset, sign] = ANGLES[name];
  const P = pts.map((n) => [facing < 0 ? -xy[off + 2 * KP[n]] : xy[off + 2 * KP[n]], xy[off + 2 * KP[n] + 1]]);
  let raw: number;
  if (P.length === 2) raw = ang(P[0][0] - P[1][0], P[0][1] - P[1][1]);
  else if (P.length === 3)
    raw = ang(P[0][0] - P[1][0], P[0][1] - P[1][1]) - ang(P[2][0] - P[1][0], P[2][1] - P[1][1]);
  else raw = ang(P[1][0] - P[0][0], P[1][1] - P[0][1]) - ang(P[3][0] - P[2][0], P[3][1] - P[2][1]);
  return wrap((raw + offset) * sign);
}

/** +1 facing image-right, -1 left: median heel->toe x direction over all frames, both feet. */
export function facingSign(xy: ArrayLike<number>, T: number): number {
  const dx: number[] = [];
  for (const s of ["R", "L"] as const) {
    const toe = KP[`${s}BigToe`];
    const heel = KP[`${s}Heel`];
    for (let t = 0; t < T; t++) {
      const v = xy[t * 52 + 2 * toe] - xy[t * 52 + 2 * heel];
      if (Number.isFinite(v)) dx.push(v);
    }
  }
  if (!dx.length) return 1;
  return nanmedian(dx) >= 0 ? 1 : -1;
}

export function computeAngles(
  xy: ArrayLike<number>,
  T: number,
  names: string[] = Object.keys(ANGLES),
  facing?: number,
): Record<string, Float64Array> {
  const f = facing ?? facingSign(xy, T);
  const out: Record<string, Float64Array> = {};
  for (const n of names) {
    const a = new Float64Array(T);
    for (let t = 0; t < T; t++) a[t] = angleOf(xy, t * 52, n, f);
    out[n] = a;
  }
  return out;
}

export function angleConfidence(scores: ArrayLike<number>, T: number, name: string): Float64Array {
  const pts = ANGLES[name][0].map((n) => KP[n]);
  const out = new Float64Array(T);
  for (let t = 0; t < T; t++) out[t] = Math.min(...pts.map((k) => scores[t * 26 + k]));
  return out;
}

// ---- front view ----

/** Knee x-offset inside its ankle toward the body midline (px). + = knees caving in. */
export function kneeInwardOffset(xy: ArrayLike<number>, off: number, side: "L" | "R"): number {
  const knee = xy[off + 2 * KP[`${side}Knee`]];
  const ank = xy[off + 2 * KP[`${side}Ankle`]];
  const medial = Math.sign(xy[off + 2 * KP.Hip] - ank);
  return (knee - ank) * medial;
}

/** Knee separation / ankle separation. */
export function kneeAnkleWidthRatio(xy: ArrayLike<number>, off: number): number {
  const kw = Math.abs(xy[off + 2 * KP.LKnee] - xy[off + 2 * KP.RKnee]);
  const aw = Math.abs(xy[off + 2 * KP.LAnkle] - xy[off + 2 * KP.RAnkle]);
  return kw / aw;
}

/** Frontal pelvis angle (deg); + = lifter's left hip lower. */
export function pelvicTilt(xy: ArrayLike<number>, off: number): number {
  const dx = xy[off + 2 * KP.LHip] - xy[off + 2 * KP.RHip];
  const dy = xy[off + 2 * KP.LHip + 1] - xy[off + 2 * KP.RHip + 1];
  return deg(Math.atan2(dy, Math.abs(dx)));
}
