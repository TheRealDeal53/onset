"""Phase 1 end to end: keypoints -> clean signals -> angles -> reps -> per-rep kinematics.

Every per-rep number carries the evidence it came from, and is withheld (with
a reason) when tracking was not good enough to trust it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from onset.pose.angles import (
    angle_confidence,
    compute_angles,
    facing_sign,
    knee_ankle_width_ratio,
    knee_inward_offset,
    pelvic_tilt,
)
from onset.pose.schema import KP
from onset.pose.sequence import PoseSequence
from onset.reps.segment import Rep, SegmentConfig, depth_signal, segment_reps
from onset.signal.clean import body_scale, mask_and_fill
from onset.signal.filters import FILTERS

Array = NDArray[np.float64]
View = Literal["side", "oblique", "front", "unknown"]

LEG_CHAIN = ("Hip", "Knee", "Ankle", "Heel", "BigToe")
FRONT_MIN_DROP = 0.05  # min hip descent (body-scale units) to count as a rep in front view


@dataclass(frozen=True)
class PipelineConfig:
    conf_thr: float = 0.3
    max_gap_s: float = 0.25
    filter: str = "butter_zero_phase"
    reliable_frac: float = 0.8  # share of a rep's frames that must be truly tracked
    segment: SegmentConfig = field(default_factory=SegmentConfig)


@dataclass
class RepMetrics:
    index: int
    start_s: float
    bottom_s: float
    end_s: float
    ecc_s: float
    pause_s: float
    con_s: float
    partial: bool
    reliable: bool
    tracked_frac: float
    peak_knee_flexion_deg: float | None = None
    peak_hip_flexion_deg: float | None = None
    peak_ankle_dorsiflexion_deg: float | None = None
    thigh_angle_at_bottom_deg: float | None = None  # >= 0: hip joint at/below knee joint
    reached_parallel: bool | None = None
    max_trunk_lean_deg: float | None = None  # from vertical
    knee_past_toe: float | None = None  # max (knee x - toe x) / foot length
    heel_lift_deg: float | None = None
    knee_flexion_asymmetry_deg: float | None = None
    # front view only
    hip_drop_frac: float | None = None  # peak hip descent / body scale
    knee_ankle_ratio: float | None = None  # min knee/ankle separation near the bottom
    knee_in_left_frac: float | None = None  # max knee offset inside the ankle / body scale
    knee_in_right_frac: float | None = None
    hip_shift_frac: float | None = None  # hip centre vs. mid-ankle at the bottom / body scale
    pelvic_tilt_deg: float | None = None  # max change from standing
    withheld: dict[str, str] = field(default_factory=dict)


@dataclass
class SetReport:
    n_frames: int
    fps: float
    view: View
    hip_width_ratio: float
    facing: str
    primary_side: str
    body_scale_px: float
    n_reps: int
    reps: list[RepMetrics]
    tracking: dict[str, float]
    warnings: list[str]
    config: dict[str, Any]
    angles: dict[str, list[float | None]] = field(default_factory=dict, repr=False)

    def to_json(self, include_angles: bool = False) -> str:
        d = asdict(self)
        if not include_angles:
            d.pop("angles")
        return json.dumps(d, indent=2, allow_nan=False, default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def estimate_view(seq: PoseSequence, conf_thr: float = 0.5) -> tuple[View, float]:
    """Camera view from apparent hip width relative to thigh length.

    Side view: hips overlap (ratio ~0). Frontal: hip width ~0.5-0.7 of thigh.
    """
    ok = (seq.score("LHip") > conf_thr) & (seq.score("RHip") > conf_thr)
    hw = np.linalg.norm(seq.point("LHip") - seq.point("RHip"), axis=-1)
    th = np.nanmax(
        np.stack([np.linalg.norm(seq.point(f"{s}Hip") - seq.point(f"{s}Knee"), axis=-1)
                  for s in "LR"]), axis=0)  # fmt: skip
    if ok.sum() < 5:
        return "unknown", float("nan")
    r = float(np.nanmedian(hw[ok] / th[ok]))
    return ("side" if r < 0.2 else "oblique" if r < 0.45 else "front"), r


def _side_conf(seq: PoseSequence, side: str) -> float:
    return float(np.mean([seq.score(f"{side}{j}").mean() for j in LEG_CHAIN]))


def _robust(x: Array, fs: float) -> Array:
    from onset.signal.filters import butter_zero_phase

    return butter_zero_phase(x, fs, cutoff=2.0)


def _peak(x: Array, a: int, b: int) -> float | None:
    seg = x[a : b + 1]
    return float(np.nanmax(seg)) if np.isfinite(seg).any() else None


def analyze(seq: PoseSequence, cfg: PipelineConfig = PipelineConfig()) -> SetReport:
    warnings: list[str] = []
    fs = seq.fps
    clean, crep = mask_and_fill(seq, cfg.conf_thr, cfg.max_gap_s)
    smooth = clean.with_xy(FILTERS[cfg.filter](clean.xy, fs), filter=cfg.filter)
    scale = body_scale(seq)
    view, hw_ratio = estimate_view(seq)
    facing = facing_sign(seq.xy)
    ang = compute_angles(smooth.xy, facing=facing)

    side = "R" if _side_conf(seq, "R") >= _side_conf(seq, "L") else "L"
    other = "L" if side == "R" else "R"
    sname = "right" if side == "R" else "left"
    oname = "left" if side == "R" else "right"
    conf = {k: angle_confidence(seq.scores, k) for k in ("right knee", "left knee",
                                                          "right hip", "left hip")}  # fmt: skip
    if view == "side":
        # The far leg is hidden; it would only add noise to the depth signal.
        for k in (f"{oname} knee", f"{oname} hip"):
            conf[k] = conf[k] * 0.05
        warnings.append(
            f"Side view: {oname} leg is mostly occluded, so measurements use the {sname} leg; "
            "left/right asymmetry and knee valgus cannot be measured from this angle."
        )
    front = view == "front"
    seg_cfg = cfg.segment
    if front:
        # Knee/hip flexion are sagittal angles: a camera facing the lifter sees them
        # foreshortened. Vertical hip travel (in body-scale units) is the rep signal.
        hip_y = smooth.point("Hip")[:, 1]
        depth = (hip_y - np.nanpercentile(hip_y, 5)) / scale
        seg_cfg = replace(cfg.segment, min_prominence_deg=FRONT_MIN_DROP)
        warnings.append(
            "Front view: depth, trunk lean, heel lift and ankle angle are side-view measures "
            "and are withheld; knee valgus, hip shift and pelvic tilt are measured instead."
        )
    else:
        depth = depth_signal(ang, conf)
    reps = segment_reps(depth, fs, seg_cfg)
    if not reps:
        warnings.append("No reps found: the hip/knee flexion signal never showed a clear squat cycle.")  # noqa: E501

    # A frame is "tracked" for the primary side if every leg-chain point was seen
    # above threshold (not just interpolated).
    if front:
        need = [KP[f"{s}{j}"] for s in "LR" for j in ("Hip", "Knee", "Ankle")] + [KP["Hip"]]
    else:
        need = [KP[f"{side}{j}"] for j in LEG_CHAIN] + [KP["Neck"], KP["Hip"]]
    tracked = np.all(seq.scores[:, need] >= cfg.conf_thr, axis=1)

    x_sign = facing
    knee_x = smooth.point(f"{side}Knee")[:, 0] * x_sign
    toe_x = smooth.point(f"{side}BigToe")[:, 0] * x_sign
    foot_len = float(np.nanmedian(np.linalg.norm(
        smooth.point(f"{side}BigToe") - smooth.point(f"{side}Heel"), axis=-1)))  # fmt: skip
    # Heel lift is slow and small (a few degrees on a ~100 px foot), so a peak of the
    # 6 Hz signal mostly measures noise. Smooth harder and take a high percentile.
    foot = _robust(ang[f"{sname} foot"], fs)
    stand = np.zeros(len(foot), bool)
    for r in reps:  # standing frames = outside any rep
        stand[r.start : r.end + 1] = True
    stand = ~stand
    foot_base = float(np.nanmedian(foot[stand])) if np.isfinite(foot[stand]).any() else np.nan
    both_sides_ok = view == "oblique" and _side_conf(seq, other) > 0.5
    tilt = pelvic_tilt(smooth.xy)
    tilt_base = float(np.nanmedian(tilt[stand])) if np.isfinite(tilt[stand]).any() else 0.0

    out: list[RepMetrics] = []
    for i, r in enumerate(reps):
        a, b = r.start, r.end
        tf = float(tracked[a : b + 1].mean())
        m = RepMetrics(
            index=i + 1, start_s=a / fs, bottom_s=r.bottom / fs, end_s=b / fs,
            ecc_s=r.ecc_s, pause_s=r.pause_s, con_s=r.con_s, partial=r.partial,
            reliable=tf >= cfg.reliable_frac, tracked_frac=tf,
        )  # fmt: skip
        if not m.reliable:
            seen_frac = (seq.scores[a : b + 1] >= cfg.conf_thr).mean(0)
            worst = min(need, key=lambda k: float(seen_frac[k]))
            name = next(n for n, v in KP.items() if v == worst)
            seen = float((seq.scores[a : b + 1, worst] >= cfg.conf_thr).mean())
            m.withheld["all"] = (
                f"Tracking too weak: {name} confidently seen in {seen:.0%} of this rep's frames "
                f"(need {cfg.reliable_frac:.0%}). Likely occlusion or the joint left the frame."
            )
            out.append(m)
            continue
        m.withheld["lumbar_flexion"] = (
            "2D body keypoints have no spine points; lumbar flexion is deferred to the 3D "
            "(OpenSim) stage."
        )
        if front:
            _front_metrics(m, smooth, depth, tilt_base, scale, r)
            out.append(m)
            continue
        m.withheld["knee_valgus"] = (
            "Knee valgus is a frontal-plane motion; film from the front to measure it."
        )
        m.peak_knee_flexion_deg = _peak(ang[f"{sname} knee"], a, b)
        m.peak_hip_flexion_deg = _peak(ang[f"{sname} hip"], a, b)
        m.peak_ankle_dorsiflexion_deg = _peak(ang[f"{sname} ankle"], a, b)
        thigh = ang[f"{sname} thigh"]
        m.thigh_angle_at_bottom_deg = _peak(thigh, a, b)
        if m.thigh_angle_at_bottom_deg is not None:
            m.reached_parallel = m.thigh_angle_at_bottom_deg >= 0.0
        trunk = ang["trunk"][a : b + 1]
        if np.isfinite(trunk).any():
            m.max_trunk_lean_deg = float(90.0 - np.nanmin(trunk))
        if np.isfinite(foot_len) and foot_len > 0:
            kp = _peak(knee_x - toe_x, a, b)
            m.knee_past_toe = None if kp is None else kp / foot_len
        if np.isfinite(foot_base):
            seg = (foot_base - foot)[a : b + 1]
            if np.isfinite(seg).any():
                m.heel_lift_deg = max(float(np.nanpercentile(seg, 90)), 0.0)
        if both_sides_ok:
            kr, kl = _peak(ang["right knee"], a, b), _peak(ang["left knee"], a, b)
            if kr is not None and kl is not None:
                m.knee_flexion_asymmetry_deg = abs(kr - kl)
        else:
            m.withheld["knee_flexion_asymmetry_deg"] = (
                "Needs both legs clearly visible from a 45-degree view."
            )
        out.append(m)

    def _ser(x: Array) -> list[float | None]:
        return [None if not np.isfinite(v) else round(float(v), 2) for v in x]

    return SetReport(
        n_frames=seq.n_frames, fps=fs, view=view, hip_width_ratio=hw_ratio,
        facing="right" if facing > 0 else "left", primary_side=sname, body_scale_px=scale,
        n_reps=len(reps), reps=out,
        tracking={
            "mean_score_primary_leg": _side_conf(seq, side),
            "frames_tracked_frac": float(tracked.mean()),
            "max_missing_frac_after_fill": float(crep.missing_frac.max()),
        },
        warnings=warnings,
        config={"conf_thr": cfg.conf_thr, "max_gap_s": cfg.max_gap_s, "filter": cfg.filter},
        angles={k: _ser(v) for k, v in ang.items()} | {"depth_signal": _ser(depth)},
    )  # fmt: skip


def _front_metrics(
    m: RepMetrics, smooth: PoseSequence, depth: Array, tilt_base: float, scale: float, r: Rep
) -> None:
    a, b = r.start, r.end
    why = "Side-view measure: not measurable when the camera faces the lifter."
    for k in ("depth", "trunk_lean", "heel_lift", "ankle_dorsiflexion", "knee_past_toe",
              "knee_flexion_asymmetry_deg"):  # fmt: skip
        m.withheld[k] = why
    m.hip_drop_frac = _peak(depth, a, b)
    d = depth[a : b + 1]
    if not np.isfinite(d).any():
        return
    # "Near the bottom": frames with at least half the rep's hip drop. Knee position is
    # only meaningful under load; standing frames would dilute it.
    low = np.flatnonzero(d >= 0.5 * np.nanmax(d)) + a
    bottom = np.flatnonzero(d >= 0.8 * np.nanmax(d)) + a
    ratio = knee_ankle_width_ratio(smooth.xy)[low]
    m.knee_ankle_ratio = float(np.nanpercentile(ratio, 10)) if np.isfinite(ratio).any() else None
    for side, attr in (("L", "knee_in_left_frac"), ("R", "knee_in_right_frac")):
        off = knee_inward_offset(smooth.xy, side)[low] / scale
        setattr(m, attr, float(np.nanpercentile(off, 90)) if np.isfinite(off).any() else None)
    ankle_mid = 0.5 * (smooth.point("LAnkle")[:, 0] + smooth.point("RAnkle")[:, 0])
    shift = (smooth.point("Hip")[:, 0] - ankle_mid) / scale
    # + = toward the lifter's left, which is image-right when they face the camera
    m.hip_shift_frac = float(np.nanmedian(shift[bottom]))
    tilt = np.abs(pelvic_tilt(smooth.xy)[a : b + 1] - tilt_base)
    m.pelvic_tilt_deg = float(np.nanpercentile(tilt, 90)) if np.isfinite(tilt).any() else None


def reps_of(report: SetReport) -> list[Rep]:
    fs = report.fps
    return [Rep(int(round(m.start_s * fs)), int(round(m.bottom_s * fs)), int(round(m.end_s * fs)),
                0.0, m.ecc_s, m.pause_s, m.con_s, m.partial) for m in report.reps]  # fmt: skip
