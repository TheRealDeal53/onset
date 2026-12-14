"""Synthetic squat sets with known ground truth, for tests and controlled benchmarks.

This is a planar stick-figure model, not a biomechanical simulation. It exists
so that filters and rep segmentation can be scored against an exact answer
(true joint angles, true rep boundaries). Nothing measured on it is a
real-world accuracy claim; the README labels every synthetic number as such.

Construction (sagittal plane, y up, subject facing +x):
  shank tilts forward by ``dorsi`` from vertical about the ankle,
  thigh direction = shank direction rotated back by ``knee`` flexion,
  trunk leans forward by ``lean`` from vertical.
So, by construction: knee flexion = knee, ankle dorsiflexion = dorsi,
hip flexion = lean - (dorsi - knee), and heel lift rotates the foot about the toe
(dorsiflexion measured against the foot = dorsi - heel). ``tests/test_angles.py`` uses this as an
independent check of the angle conventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from onset.pose.schema import KP, N_KP
from onset.pose.sequence import PoseSequence

Array = NDArray[np.float64]

SEG = {"shank": 0.25, "thigh": 0.25, "trunk": 0.30, "head": 0.10, "foot": 0.15,
       "uarm": 0.17, "farm": 0.15}  # fmt: skip


@dataclass(frozen=True)
class SquatSpec:
    n_reps: int = 8
    fps: float = 30.0
    depth_deg: float = 115.0  # peak knee flexion of the first rep
    ecc_s: float = 1.4
    con_s: float = 1.0
    pause_s: float = 0.2
    rest_s: float = 1.2
    lead_in_s: float = 1.5
    # fatigue drift, applied linearly from ``fatigue_from`` to the last rep
    fatigue_from: int | None = None
    depth_loss_deg: float = 0.0
    lean_gain_deg: float = 0.0
    con_slowdown: float = 0.0  # fractional increase of concentric time
    heel_lift_deg: float = 0.0  # peak heel lift on fatigued reps
    jitter_s: float = 0.15  # random variation of phase durations
    seed: int = 0


@dataclass(frozen=True)
class Truth:
    knee: Array
    hip: Array
    ankle: Array
    lean: Array
    rep_start: NDArray[np.int64]
    rep_bottom: NDArray[np.int64]
    rep_end: NDArray[np.int64]
    clean: PoseSequence


@dataclass(frozen=True)
class NoiseSpec:
    px_sigma: float = 3.0  # Gaussian pixel noise on visible points
    far_side_sigma: float = 6.0  # extra noise on the occluded (far) leg
    outlier_rate: float = 0.005  # per point per frame: a large jump
    outlier_px: float = 40.0
    dropout_rate: float = 0.01  # per frame: a short burst of low confidence on a point
    dropout_len: tuple[int, int] = (2, 8)
    seed: int = 1
    far_side_conf: tuple[float, float] = field(default=(0.25, 0.6))


def _smoothstep(u: Array) -> Array:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _profile(spec: SquatSpec, rng: np.random.Generator) -> tuple[Array, Array, Array, Array, list[tuple[int, int, int]]]:  # noqa: E501
    """Per-frame (knee, dorsi, lean, heel_lift) and true (start, bottom, end) frames."""
    fs = spec.fps
    segs: list[tuple[float, float, float, float, float]] = []  # duration, k0,k1, lean1, heel1
    reps: list[tuple[float, float, float]] = []
    t = spec.lead_in_s
    segs.append((spec.lead_in_s, 0, 0, 0, 0))
    for r in range(spec.n_reps):
        f = 0.0
        if spec.fatigue_from is not None and r >= spec.fatigue_from and spec.n_reps > spec.fatigue_from:  # noqa: E501
            f = (r - spec.fatigue_from + 1) / (spec.n_reps - spec.fatigue_from)
        def j() -> float:
            return 1.0 + spec.jitter_s * float(rng.uniform(-1, 1))

        depth = spec.depth_deg - f * spec.depth_loss_deg
        lean_r = 0.32 * depth + f * spec.lean_gain_deg
        heel_r = f * spec.heel_lift_deg
        ecc, pause = spec.ecc_s * j(), spec.pause_s * j()
        con = spec.con_s * (1 + f * spec.con_slowdown) * j()
        rest = spec.rest_s * j()
        start = t
        segs += [(ecc, 0, depth, lean_r, heel_r), (pause, depth, depth, lean_r, heel_r),
                 (con, depth, 0, 0, 0), (rest, 0, 0, 0, 0)]  # fmt: skip
        reps.append((start, start + ecc + pause / 2, start + ecc + pause + con))
        t += ecc + pause + con + rest
    n = int(np.ceil(t * fs)) + 1
    knee, lean, heel = np.zeros(n), np.zeros(n), np.zeros(n)
    t0 = 0.0
    cur_lean = cur_heel = 0.0
    for dur, k0, k1, l1, h1 in segs:
        a, b = int(round(t0 * fs)), int(round((t0 + dur) * fs))
        u = _smoothstep((np.arange(a, b) / fs - t0) / max(dur, 1e-6))
        knee[a:b] = k0 + (k1 - k0) * u
        if k1 > k0:  # descending: lean and heel grow with depth
            lean[a:b] = cur_lean + (l1 - cur_lean) * u
            heel[a:b] = cur_heel + (h1 - cur_heel) * u
            cur_lean, cur_heel = l1, h1
        elif k1 < k0:
            lean[a:b] = cur_lean * (1 - u)
            heel[a:b] = cur_heel * (1 - u)
            cur_lean = cur_heel = 0.0
        else:
            lean[a:b], heel[a:b] = cur_lean, cur_heel
        t0 += dur
    dorsi = 0.30 * knee  # shank tilt grows with depth
    frames = [(int(round(s * fs)), int(round(m * fs)), int(round(e * fs))) for s, m, e in reps]
    return knee, dorsi, lean, heel, frames


def _rot(v: Array, deg: Array | float) -> Array:
    """Rotate (T, 2) vectors by deg (T,) counter-clockwise."""
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=-1)


def _pose(knee: Array, dorsi: Array, lean: Array, heel: Array) -> Array:
    """Planar keypoints (T, 26, 2) in body units, y up, facing +x, both legs overlapping."""
    T = len(knee)
    up = np.tile([0.0, 1.0], (T, 1))
    p = np.full((T, N_KP, 2), np.nan)
    # Foot rotates about the toe when the heel lifts.
    toe = np.tile([0.11, 0.0], (T, 1))
    heel_pt = toe + _rot(np.tile([-SEG["foot"], 0.0], (T, 1)), -heel)
    ankle = toe + _rot(np.tile([-0.11, 0.07], (T, 1)), -heel)
    shank_dir = _rot(up, -dorsi)  # forward tilt = clockwise
    knee_pt = ankle + SEG["shank"] * shank_dir
    thigh_dir = _rot(shank_dir, knee)  # flexing rotates thigh backward (ccw)
    hip = knee_pt + SEG["thigh"] * thigh_dir
    trunk_dir = _rot(up, -lean)
    neck = hip + SEG["trunk"] * trunk_dir
    head = neck + SEG["head"] * trunk_dir
    sh = neck
    elbow = sh + SEG["uarm"] * _rot(trunk_dir, 160.0)  # hands on the bar behind the neck
    wrist = elbow + SEG["farm"] * _rot(trunk_dir, 20.0)
    for side in ("L", "R"):
        p[:, KP[f"{side}BigToe"]] = toe
        p[:, KP[f"{side}SmallToe"]] = toe + [-0.02, 0.0]
        p[:, KP[f"{side}Heel"]] = heel_pt
        p[:, KP[f"{side}Ankle"]] = ankle
        p[:, KP[f"{side}Knee"]] = knee_pt
        p[:, KP[f"{side}Hip"]] = hip
        p[:, KP[f"{side}Shoulder"]] = sh
        p[:, KP[f"{side}Elbow"]] = elbow
        p[:, KP[f"{side}Wrist"]] = wrist
        p[:, KP[f"{side}Ear"]] = head - 0.02 * trunk_dir
        p[:, KP[f"{side}Eye"]] = head + _rot(trunk_dir, -90) * 0.05
    p[:, KP["Hip"]] = hip
    p[:, KP["Neck"]] = neck
    p[:, KP["Head"]] = head + 0.05 * trunk_dir
    p[:, KP["Nose"]] = head + _rot(trunk_dir, -90) * 0.07
    return p


def _to_image(p: Array, height_px: float, view_deg: float, facing_left: bool) -> Array:
    """Body units (y up) -> pixels (y down). view_deg 0 = pure side view."""
    q = p.copy()
    # Separate left/right in x by a projected hip width when the camera is rotated.
    off = 0.12 * np.sin(np.radians(view_deg))
    for i, name in enumerate(("L", "R")):
        sign = -1 if i == 0 else 1
        idx = [KP[k] for k in KP if k.startswith(name) and k not in ("LEye", "REye")]
        q[:, idx, 0] += sign * off / 2
    if facing_left:
        q[..., 0] = -q[..., 0]
    img = np.empty_like(q)
    img[..., 0] = 640 + q[..., 0] * height_px
    img[..., 1] = 900 - q[..., 1] * height_px
    return img


def make_set(
    spec: SquatSpec = SquatSpec(),
    noise: NoiseSpec | None = NoiseSpec(),
    height_px: float = 700.0,
    view_deg: float = 0.0,
    facing_left: bool = False,
    near_side: str = "R",
) -> tuple[PoseSequence, Truth]:
    """Return a noisy PoseSequence and its ground truth."""
    rng = np.random.default_rng(spec.seed)
    knee, dorsi, lean, heel, reps = _profile(spec, rng)
    body = _pose(knee, dorsi, lean, heel)
    clean_xy = _to_image(body, height_px, view_deg, facing_left)
    T = clean_xy.shape[0]
    clean = PoseSequence(clean_xy, np.ones((T, N_KP)), spec.fps, {"synthetic": True})
    truth = Truth(
        knee=knee, hip=lean - (dorsi - knee), ankle=dorsi - heel, lean=lean,
        rep_start=np.array([r[0] for r in reps]), rep_bottom=np.array([r[1] for r in reps]),
        rep_end=np.array([r[2] for r in reps]), clean=clean,
    )  # fmt: skip
    if noise is None:
        return clean, truth

    nrng = np.random.default_rng(noise.seed)
    xy = clean_xy + nrng.normal(0, noise.px_sigma, clean_xy.shape)
    scores = np.clip(nrng.normal(0.85, 0.05, (T, N_KP)), 0, 1)
    far = "L" if near_side == "R" else "R"
    far_idx = [KP[k] for k in KP if k.startswith(far) and k[1:] in
               ("Hip", "Knee", "Ankle", "Heel", "BigToe", "SmallToe", "Shoulder", "Elbow", "Wrist")]  # noqa: E501
    if view_deg < 30:  # far leg hidden behind near leg in a side view
        xy[:, far_idx] += nrng.normal(0, noise.far_side_sigma, (T, len(far_idx), 2))
        scores[:, far_idx] = nrng.uniform(*noise.far_side_conf, (T, len(far_idx)))
    out = nrng.random((T, N_KP)) < noise.outlier_rate
    xy[out] += nrng.normal(0, noise.outlier_px, (int(out.sum()), 2))
    scores[out] *= 0.5
    for _ in range(int(noise.dropout_rate * T)):
        k, t0 = nrng.integers(N_KP), nrng.integers(T)
        L = nrng.integers(*noise.dropout_len)
        scores[t0 : t0 + L, k] = nrng.uniform(0.0, 0.2)
        xy[t0 : t0 + L, k] += nrng.normal(0, noise.outlier_px, 2)
    seq = PoseSequence(xy, scores, spec.fps, {"synthetic": True, "view_deg": view_deg})
    return seq, truth


# Half-widths (body units) for the front-view model. Lifter faces the camera, so their
# left side appears on image-right (+x).
_FRONT_X = {"Hip": 0.09, "Knee": 0.125, "Ankle": 0.12, "Heel": 0.12, "BigToe": 0.15,
            "SmallToe": 0.17, "Shoulder": 0.19, "Elbow": 0.27, "Wrist": 0.23,
            "Eye": 0.03, "Ear": 0.07}  # fmt: skip


def make_front_set(
    spec: SquatSpec = SquatSpec(),
    noise: NoiseSpec | None = NoiseSpec(),
    valgus_in: float = 0.0,
    valgus_reps_from: int = 0,
    hip_shift: float = 0.0,
    height_px: float = 700.0,
) -> tuple[PoseSequence, Truth]:
    """Front-view squat set. Heights come from the sagittal model; widths are fixed.

    valgus_in: inward knee displacement (body units) at full depth, on reps >= valgus_reps_from.
    hip_shift: lateral hip displacement toward the lifter's left at full depth (body units).
    """
    rng = np.random.default_rng(spec.seed)
    knee, dorsi, lean, heel, reps = _profile(spec, rng)
    sag = _pose(knee, dorsi, lean, heel)
    T = len(knee)
    depth_u = knee / max(spec.depth_deg, 1e-6)  # 0 standing .. 1 at first-rep depth
    rep_idx = np.full(T, -1)
    for i, (s, _, e) in enumerate(reps):
        rep_idx[s : e + 1] = i
    inward = np.where(rep_idx >= valgus_reps_from, valgus_in * depth_u, 0.0)
    shift = hip_shift * depth_u
    p = np.full((T, N_KP, 2), np.nan)
    p[..., 1] = sag[..., 1]
    for side, sign in (("L", 1.0), ("R", -1.0)):
        for j, w in _FRONT_X.items():
            x: Array | float = sign * w
            if j == "Knee":
                x = sign * (w - inward)
            if j in ("Hip", "Shoulder", "Elbow", "Wrist", "Eye", "Ear"):
                x = x + shift
            p[:, KP[f"{side}{j}"], 0] = x
    for j in ("Hip", "Neck", "Head", "Nose"):
        p[:, KP[j], 0] = shift
    img = np.empty_like(p)
    img[..., 0] = 640 + p[..., 0] * height_px
    img[..., 1] = 900 - p[..., 1] * height_px
    clean = PoseSequence(img, np.ones((T, N_KP)), spec.fps, {"synthetic": True, "view": "front"})
    truth = Truth(
        knee=knee, hip=lean - (dorsi - knee), ankle=dorsi - heel, lean=lean,
        rep_start=np.array([r[0] for r in reps]), rep_bottom=np.array([r[1] for r in reps]),
        rep_end=np.array([r[2] for r in reps]), clean=clean,
    )  # fmt: skip
    if noise is None:
        return clean, truth
    nrng = np.random.default_rng(noise.seed)
    xy = img + nrng.normal(0, noise.px_sigma, img.shape)
    scores = np.clip(nrng.normal(0.85, 0.05, (T, N_KP)), 0, 1)
    out = nrng.random((T, N_KP)) < noise.outlier_rate
    xy[out] += nrng.normal(0, noise.outlier_px, (int(out.sum()), 2))
    scores[out] *= 0.5
    return PoseSequence(xy, scores, spec.fps, {"synthetic": True, "view": "front"}), truth
