"""Joint and segment angles following Sports2D's conventions.

Reference: Sports2D (Pagnon & Kim, JOSS 2024, BSD-3-Clause), ``angle_dict``.
Each angle is (points, kind, offset, sign); the raw angle comes from 2, 3 or 4
points, then ``(raw + offset) * sign`` is wrapped to [-180, 180).

* 2 points (segment): angle of p0 - p1 against the image horizontal.
* 3 points (joint):   angle(p0 - p1) - angle(p2 - p1).
* 4 points (joint):   angle(p1 - p0) - angle(p3 - p2).

Angles are computed in image coordinates (y down). As in Sports2D with
``flip_left_right``, the x axis is mirrored when the subject faces left, so a
flexed knee is positive whichever way the lifter faces the camera.

Resulting zero positions (standing upright, facing right):
  knee flexion 0, hip flexion 0, ankle dorsiflexion 0 (shank perpendicular to foot),
  trunk / thigh / shank segment angles +90 / -90 / -90, foot 0.
The implementation here is independent and vectorized; ``tests/test_angles.py``
checks it against analytically constructed poses.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

from onset.pose.schema import KP
from onset.pose.sequence import PoseSequence

AngleDef = tuple[tuple[str, ...], str, float, float]

ANGLES: Final[dict[str, AngleDef]] = {
    # joint angles
    "right ankle": (("RKnee", "RAnkle", "RBigToe", "RHeel"), "dorsiflexion", 90.0, 1.0),
    "left ankle": (("LKnee", "LAnkle", "LBigToe", "LHeel"), "dorsiflexion", 90.0, 1.0),
    "right knee": (("RAnkle", "RKnee", "RHip"), "flexion", -180.0, 1.0),
    "left knee": (("LAnkle", "LKnee", "LHip"), "flexion", -180.0, 1.0),
    "right hip": (("RKnee", "RHip", "Hip", "Neck"), "flexion", 0.0, -1.0),
    "left hip": (("LKnee", "LHip", "Hip", "Neck"), "flexion", 0.0, -1.0),
    "right shoulder": (("RElbow", "RShoulder", "Hip", "Neck"), "flexion", 0.0, -1.0),
    "left shoulder": (("LElbow", "LShoulder", "Hip", "Neck"), "flexion", 0.0, -1.0),
    "right elbow": (("RWrist", "RElbow", "RShoulder"), "flexion", 180.0, -1.0),
    "left elbow": (("LWrist", "LElbow", "LShoulder"), "flexion", 180.0, -1.0),
    # segment angles (to the horizontal)
    "right foot": (("RBigToe", "RHeel"), "horizontal", 0.0, -1.0),
    "left foot": (("LBigToe", "LHeel"), "horizontal", 0.0, -1.0),
    "right shank": (("RAnkle", "RKnee"), "horizontal", 0.0, -1.0),
    "left shank": (("LAnkle", "LKnee"), "horizontal", 0.0, -1.0),
    "right thigh": (("RKnee", "RHip"), "horizontal", 0.0, -1.0),
    "left thigh": (("LKnee", "LHip"), "horizontal", 0.0, -1.0),
    "trunk": (("Neck", "Hip"), "horizontal", 0.0, -1.0),
}


def _ang(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def _wrap(a: NDArray[np.float64]) -> NDArray[np.float64]:
    return (a + 180.0) % 360.0 - 180.0


def raw_angle(points: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    if len(points) == 2:
        return _ang(points[0] - points[1])
    if len(points) == 3:
        return _ang(points[0] - points[1]) - _ang(points[2] - points[1])
    if len(points) == 4:
        return _ang(points[1] - points[0]) - _ang(points[3] - points[2])
    raise ValueError("angles take 2, 3 or 4 points")


def facing_sign(xy: NDArray[np.float64]) -> float:
    """+1 if the subject faces image-right, -1 if left (from heel->toe direction).

    Uses the median over all frames and both feet: robust to single bad frames.
    """
    dx = np.concatenate(
        [
            xy[:, KP["RBigToe"], 0] - xy[:, KP["RHeel"], 0],
            xy[:, KP["LBigToe"], 0] - xy[:, KP["LHeel"], 0],
        ]
    )
    dx = dx[np.isfinite(dx)]
    if dx.size == 0:
        return 1.0
    return 1.0 if float(np.median(dx)) >= 0 else -1.0


def compute_angles(
    xy: NDArray[np.float64], names: tuple[str, ...] | None = None, facing: float | None = None
) -> dict[str, NDArray[np.float64]]:
    """Angles in degrees for (T, 26, 2) keypoints. NaN propagates from missing points."""
    if facing is None:
        facing = facing_sign(xy)
    p = xy.copy()
    if facing < 0:
        p[..., 0] = -p[..., 0]
    out: dict[str, NDArray[np.float64]] = {}
    for name in names or tuple(ANGLES):
        pts, _, offset, sign = ANGLES[name]
        a = raw_angle([p[..., KP[n], :] for n in pts])
        out[name] = _wrap((a + offset) * sign)
    return out


def sequence_angles(seq: PoseSequence) -> dict[str, NDArray[np.float64]]:
    return compute_angles(seq.xy)


def angle_confidence(scores: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """Per-frame confidence of an angle: the weakest keypoint it depends on."""
    pts = ANGLES[name][0]
    return np.min(np.stack([scores[:, KP[n]] for n in pts], axis=-1), axis=-1)


def knee_inward_offset(xy: NDArray[np.float64], side: str) -> NDArray[np.float64]:
    """Front view: how far the knee sits inside its ankle, toward the body midline (pixels).

    Positive = knee medial to the ankle ("knees caving in"). Unlike the frontal-plane
    projection angle, this stays stable at squat depth, where the thigh is foreshortened
    and a knee *angle* becomes ill-defined.
    """
    knee = xy[..., KP[f"{side}Knee"], 0]
    ank = xy[..., KP[f"{side}Ankle"], 0]
    medial = np.sign(xy[..., KP["Hip"], 0] - ank)
    return np.asarray((knee - ank) * medial)


def knee_ankle_width_ratio(xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """Front view: knee separation / ankle separation. Below 1 means knees inside the feet."""
    kw = np.abs(xy[..., KP["LKnee"], 0] - xy[..., KP["RKnee"], 0])
    aw = np.abs(xy[..., KP["LAnkle"], 0] - xy[..., KP["RAnkle"], 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(kw / aw)


def pelvic_tilt(xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """Frontal-plane pelvis angle in degrees; positive = the lifter's left hip is lower.

    Uses image y (down). Front view only.
    """
    lh, rh = xy[..., KP["LHip"], :], xy[..., KP["RHip"], :]
    d = lh - rh
    return np.asarray(np.degrees(np.arctan2(d[..., 1], np.abs(d[..., 0]))))
