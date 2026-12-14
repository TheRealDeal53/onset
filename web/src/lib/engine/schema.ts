// Halpe-26 keypoint layout, identical to the Python reference (onset/pose/schema.py).

export const HALPE26 = [
  "Nose", "LEye", "REye", "LEar", "REar",
  "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
  "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
  "Head", "Neck", "Hip",
  "LBigToe", "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel",
] as const;

export type KpName = (typeof HALPE26)[number];
export const N_KP = 26;
export const KP = Object.fromEntries(HALPE26.map((n, i) => [n, i])) as Record<KpName, number>;

export const SKELETON: [KpName, KpName][] = [
  ["Head", "Neck"], ["Neck", "Hip"],
  ["Neck", "LShoulder"], ["LShoulder", "LElbow"], ["LElbow", "LWrist"],
  ["Neck", "RShoulder"], ["RShoulder", "RElbow"], ["RElbow", "RWrist"],
  ["Hip", "LHip"], ["LHip", "LKnee"], ["LKnee", "LAnkle"],
  ["Hip", "RHip"], ["RHip", "RKnee"], ["RKnee", "RAnkle"],
  ["LAnkle", "LHeel"], ["LHeel", "LBigToe"], ["LAnkle", "LBigToe"],
  ["RAnkle", "RHeel"], ["RHeel", "RBigToe"], ["RAnkle", "RBigToe"],
];

/** MediaPipe Pose (33) index for each Halpe-26 point it has. */
export const MEDIAPIPE_TO_HALPE: Partial<Record<KpName, number>> = {
  Nose: 0, LEye: 2, REye: 5, LEar: 7, REar: 8,
  LShoulder: 11, RShoulder: 12, LElbow: 13, RElbow: 14, LWrist: 15, RWrist: 16,
  LHip: 23, RHip: 24, LKnee: 25, RKnee: 26, LAnkle: 27, RAnkle: 28,
  LHeel: 29, RHeel: 30, LBigToe: 31, RBigToe: 32,
};

/** One frame: xy is 52 numbers (x0, y0, x1, y1, ...) in pixels, score is 26. NaN = missing. */
export interface PoseFrame {
  t: number; // seconds
  xy: Float64Array;
  score: Float64Array;
}

/** A uniformly sampled sequence of one subject. xy is T*52, scores T*26. */
export interface Seq {
  T: number;
  fps: number;
  xy: Float64Array;
  scores: Float64Array;
}

export function completeMidpoints(xy: Float64Array, sc: Float64Array): void {
  const pairs: [KpName, KpName, KpName][] = [
    ["Neck", "LShoulder", "RShoulder"],
    ["Hip", "LHip", "RHip"],
  ];
  for (const [m, a, b] of pairs) {
    const im = KP[m], ia = KP[a], ib = KP[b];
    if (!Number.isFinite(xy[2 * im]) || sc[im] <= 0) {
      xy[2 * im] = 0.5 * (xy[2 * ia] + xy[2 * ib]);
      xy[2 * im + 1] = 0.5 * (xy[2 * ia + 1] + xy[2 * ib + 1]);
      sc[im] = Math.min(sc[ia], sc[ib]);
    }
  }
}

/** MediaPipe normalized landmarks -> Halpe-26 pixels. Points MediaPipe lacks stay NaN. */
export function mediapipeToHalpe(
  lms: { x: number; y: number; visibility?: number }[],
  w: number,
  h: number,
): { xy: Float64Array; score: Float64Array } {
  const xy = new Float64Array(2 * N_KP).fill(NaN);
  const score = new Float64Array(N_KP);
  for (const [name, mi] of Object.entries(MEDIAPIPE_TO_HALPE) as [KpName, number][]) {
    const lm = lms[mi];
    if (!lm) continue;
    const k = KP[name];
    xy[2 * k] = lm.x * w;
    xy[2 * k + 1] = lm.y * h;
    score[k] = Math.min(1, Math.max(0, lm.visibility ?? 0));
  }
  completeMidpoints(xy, score);
  return { xy, score };
}

export function seqPoint(seq: Seq, name: KpName): { x: Float64Array; y: Float64Array } {
  const k = KP[name];
  const x = new Float64Array(seq.T);
  const y = new Float64Array(seq.T);
  for (let t = 0; t < seq.T; t++) {
    x[t] = seq.xy[t * 52 + 2 * k];
    y[t] = seq.xy[t * 52 + 2 * k + 1];
  }
  return { x, y };
}

export function seqScore(seq: Seq, name: KpName): Float64Array {
  const k = KP[name];
  const s = new Float64Array(seq.T);
  for (let t = 0; t < seq.T; t++) s[t] = seq.scores[t * 26 + k];
  return s;
}
