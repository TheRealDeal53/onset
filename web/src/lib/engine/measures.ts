// Per-frame biomechanical measurements from 2D keypoints (pixels, y down).
// Every number shown to the user comes from one of these, so each has a plain definition.

import { kneeAnkleWidthRatio, kneeInwardOffset, pelvicTilt } from "./angles";
import { KP, type KpName } from "./schema";
import { deg } from "./math";

export type Side = "L" | "R";
export type View = "side" | "oblique" | "front";
export type M = Record<string, number>;

export interface Basis {
  side: Side; // the side nearer the camera
  facing: number; // +1 = lifter faces image-right
  scale: number; // body scale px: trunk + thigh + shank
  base: { footRiseL: number; footRiseR: number; hipY: number; tilt: number };
  /**
   * Horizontal foreshortening of the lifter's sagittal plane: cos(camera angle off side-on).
   * From a 45° camera, forward/back distances look ~30% shorter, which understates torso lean
   * and bar drift. Sagittal horizontal distances are divided by this. 1 = true side view.
   */
  hcomp?: number;
}

/** Estimate hcomp from the hip-width / thigh ratio (0 side-on, ~0.7 facing the camera). */
export function hcompFromRatio(r: number): number {
  const sin = Math.min(0.87, Math.max(0, r / 0.7));
  return Math.sqrt(1 - sin * sin);
}

const X = (xy: ArrayLike<number>, n: KpName) => xy[2 * KP[n]];
const Y = (xy: ArrayLike<number>, n: KpName) => xy[2 * KP[n] + 1];

/** Interior angle at b (deg, 0..180). */
export function interior(xy: ArrayLike<number>, a: KpName, b: KpName, c: KpName): number {
  const ux = X(xy, a) - X(xy, b), uy = Y(xy, a) - Y(xy, b);
  const vx = X(xy, c) - X(xy, b), vy = Y(xy, c) - Y(xy, b);
  const cos = (ux * vx + uy * vy) / (Math.hypot(ux, uy) * Math.hypot(vx, vy));
  return deg(Math.acos(Math.max(-1, Math.min(1, cos))));
}

/** Flexion = 180 - interior angle; 0 = straight. */
const flex = (xy: ArrayLike<number>, a: KpName, b: KpName, c: KpName) => 180 - interior(xy, a, b, c);

/** Foot pitch (deg): + = heel higher than the big toe. */
export function footRise(xy: ArrayLike<number>, s: Side): number {
  const dx = Math.abs(X(xy, `${s}BigToe`) - X(xy, `${s}Heel`));
  return deg(Math.atan2(Y(xy, `${s}BigToe`) - Y(xy, `${s}Heel`), dx));
}

function seg(xy: ArrayLike<number>, sc: ArrayLike<number>, a: KpName, b: KpName, thr: number) {
  if (sc[KP[a]] < thr || sc[KP[b]] < thr) return NaN;
  return Math.hypot(X(xy, a) - X(xy, b), Y(xy, a) - Y(xy, b));
}

/**
 * Body scale for one frame (px): trunk + thigh + shank on the best-visible side. When the
 * shank isn't visible (feet hidden or cut off), it is estimated from the thigh (shank ≈ 0.95
 * thigh in adults), so calibration doesn't need the feet. NaN if hips/knees aren't visible.
 */
export function frameScale(xy: ArrayLike<number>, sc: ArrayLike<number>, thr = 0.3): number {
  let best = NaN;
  for (const s of ["L", "R"] as const) {
    // per side (not the shoulder/hip midpoints), so one hidden side doesn't block it
    const trunk = seg(xy, sc, `${s}Shoulder`, `${s}Hip`, thr);
    const thigh = seg(xy, sc, `${s}Hip`, `${s}Knee`, thr);
    const shank = seg(xy, sc, `${s}Knee`, `${s}Ankle`, thr);
    const v = trunk + thigh + (Number.isFinite(shank) ? shank : 0.95 * thigh);
    if (Number.isFinite(v) && !(v <= best)) best = v;
  }
  return best;
}

/** Hip width / thigh length: ~0 when filmed from the side, ~0.8 from the front. */
export function viewRatio(xy: ArrayLike<number>): number {
  const hw = Math.abs(X(xy, "LHip") - X(xy, "RHip"));
  const th = 0.5 * (Math.hypot(X(xy, "LHip") - X(xy, "LKnee"), Y(xy, "LHip") - Y(xy, "LKnee")) +
    Math.hypot(X(xy, "RHip") - X(xy, "RKnee"), Y(xy, "RHip") - Y(xy, "RKnee")));
  // In a push-up the thigh is horizontal; shoulder width vs trunk length is steadier there.
  const sw = Math.abs(X(xy, "LShoulder") - X(xy, "RShoulder"));
  const tr = Math.hypot(X(xy, "Neck") - X(xy, "Hip"), Y(xy, "Neck") - Y(xy, "Hip"));
  return Math.min(hw / th, (0.6 * sw) / (0.5 * tr));
}

export const viewOf = (r: number): View => (r < 0.2 ? "side" : r < 0.45 ? "oblique" : "front");

/** Hip offset from the shoulder-ankle line / line length. + = hips below the line (sag). */
function hipLine(xy: ArrayLike<number>, s: Side, footOk: boolean): number {
  const sx = X(xy, `${s}Shoulder`), sy = Y(xy, `${s}Shoulder`);
  // feet often sit at the frame edge in floor exercises: fall back to the knee
  const end: KpName = footOk ? `${s}Ankle` : `${s}Knee`;
  const ax = X(xy, end), ay = Y(xy, end);
  const hx = X(xy, `${s}Hip`), hy = Y(xy, `${s}Hip`);
  if (Math.abs(ax - sx) < 1e-6) return NaN;
  const lineY = sy + ((ay - sy) * (hx - sx)) / (ax - sx);
  return (hy - lineY) / Math.hypot(ax - sx, ay - sy);
}

function headAngle(xy: ArrayLike<number>, s: Side): number {
  const tx = X(xy, `${s}Shoulder`) - X(xy, `${s}Hip`), ty = Y(xy, `${s}Shoulder`) - Y(xy, `${s}Hip`);
  const hx = X(xy, `${s}Ear`) - X(xy, `${s}Shoulder`), hy = Y(xy, `${s}Ear`) - Y(xy, `${s}Shoulder`);
  const c = (tx * hx + ty * hy) / (Math.hypot(tx, ty) * Math.hypot(hx, hy));
  return deg(Math.acos(Math.max(-1, Math.min(1, c))));
}

export function measure(xy: ArrayLike<number>, b: Basis, conf?: ArrayLike<number>): M {
  const s = b.side;
  const f = b.facing;
  const sc = b.scale;
  const hc = b.hcomp ?? 1;
  const midfoot = 0.5 * (X(xy, `${s}Heel`) + X(xy, `${s}BigToe`));
  // Balance compares the shoulders' midline with the feet. Using one foot is fine side-on, but at
  // 45° that foot's sideways offset from the body's midline leaks into the image-x distance
  // (~15 cm). The midpoint of both feet sits on the midline, so the offset cancels.
  const seen = (n: KpName) => Number.isFinite(X(xy, n)) && (!conf || conf[KP[n]] >= 0.3);
  const bothFeet = (["LHeel", "LBigToe", "RHeel", "RBigToe"] as KpName[]).every(seen);
  const midfootC = bothFeet ? 0.25 * (X(xy, "LHeel") + X(xy, "LBigToe") + X(xy, "RHeel") + X(xy, "RBigToe")) : midfoot;
  const mid = (a: number, c: number) => 0.5 * (a + c);
  const ankMidX = mid(X(xy, "LAnkle"), X(xy, "RAnkle"));
  const wristRiseL = (Y(xy, "LShoulder") - Y(xy, "LWrist")) / sc;
  const wristRiseR = (Y(xy, "RShoulder") - Y(xy, "RWrist")) / sc;
  const neckDx = X(xy, "Neck") - X(xy, "Hip");
  const neckDy = Y(xy, "Hip") - Y(xy, "Neck");
  return {
    kneeFlex: flex(xy, `${s}Hip`, `${s}Knee`, `${s}Ankle`),
    kneeFlexL: flex(xy, "LHip", "LKnee", "LAnkle"),
    kneeFlexR: flex(xy, "RHip", "RKnee", "RAnkle"),
    hipFlex: flex(xy, `${s}Knee`, `${s}Hip`, `${s}Shoulder`),
    elbowFlex: flex(xy, `${s}Shoulder`, `${s}Elbow`, `${s}Wrist`),
    elbowFlexL: flex(xy, "LShoulder", "LElbow", "LWrist"),
    elbowFlexR: flex(xy, "RShoulder", "RElbow", "RWrist"),
    // torso angle from vertical in the sagittal view; + = leaning forward, - = back
    trunkLean: deg(Math.atan2((neckDx * f) / hc, neckDy)),
    // torso angle from vertical in the frontal view (side bend), unsigned
    trunkSide: deg(Math.atan2(Math.abs(neckDx), neckDy)),
    // + = hip crease below the knee (below parallel)
    thighAngle: (() => {
      // At 45° each knee's sideways spread shows up as horizontal distance and makes the thigh
      // look ~10° flatter than it is (EC3D, results/ec3d_eval*.md). Hip and knee midpoints both
      // sit on the body's midline, so in the oblique view the spread cancels.
      const mid2 = b.hcomp !== undefined && (["LHip", "RHip", "LKnee", "RKnee"] as KpName[]).every(seen);
      const hx = mid2 ? mid(X(xy, "LHip"), X(xy, "RHip")) : X(xy, `${s}Hip`);
      const hy = mid2 ? mid(Y(xy, "LHip"), Y(xy, "RHip")) : Y(xy, `${s}Hip`);
      const kx = mid2 ? mid(X(xy, "LKnee"), X(xy, "RKnee")) : X(xy, `${s}Knee`);
      const ky = mid2 ? mid(Y(xy, "LKnee"), Y(xy, "RKnee")) : Y(xy, `${s}Knee`);
      return deg(Math.atan2(hy - ky, Math.abs(hx - kx) / hc));
    })(),
    heelRise: footRise(xy, s) - (s === "L" ? b.base.footRiseL : b.base.footRiseR),
    kneeForward: ((X(xy, `${s}Knee`) - X(xy, `${s}BigToe`)) * f) / sc / hc,
    // shoulders ahead (+) or behind (-) the middle of the foot: where the load sits
    balance: ((X(xy, "Neck") - midfootC) * f) / sc / hc,
    // head relative to the torso line (deg): 0 = ear in line with hip->shoulder
    headAngle: headAngle(xy, s),
    hipShare: (() => {
      const a = loadArms(xy, s, conf);
      return a.hip + a.knee > 0 ? a.hip / (a.hip + a.knee) : NaN;
    })(),
    hipLine: hipLine(xy, s, !conf || conf[KP[`${s}Ankle`]] >= 0.3),
    bodyIncline: deg(Math.atan2(Math.abs(Y(xy, `${s}Ankle`) - Y(xy, `${s}Shoulder`)),
      Math.abs(X(xy, `${s}Ankle`) - X(xy, `${s}Shoulder`)))),
    kneeAnkleRatio: kneeAnkleWidthRatio(xy, 0),
    kneeInL: kneeInwardOffset(xy, 0, "L") / sc,
    kneeInR: kneeInwardOffset(xy, 0, "R") / sc,
    hipShift: (X(xy, "Hip") - ankMidX) / sc, // + = toward the lifter's left (facing camera)
    hipDrop: (Y(xy, "Hip") - b.base.hipY) / sc,
    pelvicTilt: Math.abs(pelvicTilt(xy, 0) - b.base.tilt),
    pelvicTiltS: pelvicTilt(xy, 0) - b.base.tilt, // signed: keypoint jitter averages out
    wristRise: mid(wristRiseL, wristRiseR),
    wristRiseDiff: Math.abs(wristRiseL - wristRiseR),
    wristOverHip: Math.abs(X(xy, `${s}Wrist`) - X(xy, `${s}Hip`)) / sc / hc,
    wristToAnkle: ((X(xy, `${s}Wrist`) - X(xy, `${s}Ankle`)) * f) / sc / hc,
    shoulderOverElbow: Math.abs(X(xy, `${s}Shoulder`) - X(xy, `${s}Elbow`)) / sc / hc,
  };
}

// ---------------------------------------------------------------------------
// Phase 3 (in-browser): 3D measures from MediaPipe *world* landmarks (metres, origin between
// the hips, y down). These don't depend on the camera angle, so knee tracking and left/right
// symmetry can be checked from a side or 45° view too. Monocular depth is the least accurate
// axis, so the UI labels these "3D estimate" and they carry modest weight in the score.

export interface W3 {
  x: number;
  y: number;
  z: number;
}
type V3 = [number, number, number];
const v3 = (p: W3): V3 => [p.x, p.y, p.z];
const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm3 = (a: V3) => Math.hypot(a[0], a[1], a[2]);

function angle3(a: V3, b: V3, c: V3): number {
  const u = sub3(a, b), w = sub3(c, b);
  return deg(Math.acos(Math.max(-1, Math.min(1, dot3(u, w) / (norm3(u) * norm3(w))))));
}

// MediaPipe Pose indices
const MP = { LSh: 11, RSh: 12, LHip: 23, RHip: 24, LKnee: 25, RKnee: 26, LAnk: 27, RAnk: 28 };

/** 3D measures; NaN-filled when no world landmarks are available. */
export function measure3d(world: W3[] | null | undefined): M {
  const nan = { knee3L: NaN, knee3R: NaN, kneeSym3: NaN, valgus3L: NaN, valgus3R: NaN, trunk3: NaN, hcomp3: NaN };
  if (!world || world.length < 33) return nan;
  const P = (i: number) => v3(world[i]);
  const lat = sub3(P(MP.LHip), P(MP.RHip)); // points to the lifter's left
  const latN = norm3(lat);
  if (!(latN > 0)) return nan;
  const L: V3 = [lat[0] / latN, lat[1] / latN, lat[2] / latN];
  /** Knee offset toward the midline from the hip–ankle line, / thigh length. + = caving in. */
  const valgus = (hip: V3, knee: V3, ank: V3, outward: V3) => {
    const ha = sub3(ank, hip);
    const t = dot3(sub3(knee, hip), ha) / dot3(ha, ha);
    const onLine: V3 = [hip[0] + t * ha[0], hip[1] + t * ha[1], hip[2] + t * ha[2]];
    return -dot3(sub3(knee, onLine), outward) / norm3(sub3(knee, hip));
  };
  const kL = 180 - angle3(P(MP.LHip), P(MP.LKnee), P(MP.LAnk));
  const kR = 180 - angle3(P(MP.RHip), P(MP.RKnee), P(MP.RAnk));
  const shMid: V3 = sub3(P(MP.LSh), [-world[MP.RSh].x, -world[MP.RSh].y, -world[MP.RSh].z]).map((v) => v / 2) as V3;
  const hipMid: V3 = sub3(P(MP.LHip), [-world[MP.RHip].x, -world[MP.RHip].y, -world[MP.RHip].z]).map((v) => v / 2) as V3;
  const up = sub3(shMid, hipMid);
  return {
    knee3L: kL,
    knee3R: kR,
    kneeSym3: Math.abs(kL - kR),
    valgus3L: valgus(P(MP.LHip), P(MP.LKnee), P(MP.LAnk), L),
    valgus3R: valgus(P(MP.RHip), P(MP.RKnee), P(MP.RAnk), [-L[0], -L[1], -L[2]]),
    trunk3: deg(Math.acos(Math.max(-1, Math.min(1, -up[1] / norm3(up))))), // from vertical (y down)
    // how much forward distances are foreshortened in the image (1 side-on, 0 facing the camera):
    // the hip line's share along the camera's depth axis. Unlike the hip-width ratio, this does
    // not assume a body shape.
    hcomp3: Math.abs(lat[2]) / Math.hypot(lat[0], lat[2]),
  };
}

// Phase 4: quasi-static load split. The ground reaction acts near mid-foot; a joint's demand
// scales with its horizontal distance from that line. Hip share = hip arm / (hip + knee arm).
// A mechanical estimate, not muscle activation (that needs sEMG validation; see README).
export function loadArms(xy: ArrayLike<number>, s: Side, conf?: ArrayLike<number>): { hip: number; knee: number } {
  const feet = !conf || (conf[KP[`${s}Heel`]] >= 0.3 && conf[KP[`${s}BigToe`]] >= 0.3);
  const mid = feet ? 0.5 * (X(xy, `${s}Heel`) + X(xy, `${s}BigToe`)) : X(xy, `${s}Ankle`);
  return { hip: Math.abs(X(xy, `${s}Hip`) - mid), knee: Math.abs(X(xy, `${s}Knee`) - mid) };
}
