"""Canonical keypoint schema.

Onset uses the Halpe-26 layout everywhere (it is what rtmlib's ``BodyWithFeet``
emits). It includes heel and toe points, which we need for ankle dorsiflexion
and heel-lift measurements. Other backends are mapped into it; points a backend
cannot provide are NaN with score 0, never invented.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

HALPE26: Final[tuple[str, ...]] = (
    "Nose", "LEye", "REye", "LEar", "REar",
    "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
    "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
    "Head", "Neck", "Hip",
    "LBigToe", "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel",
)  # fmt: skip

KP: Final[dict[str, int]] = {name: i for i, name in enumerate(HALPE26)}
N_KP: Final[int] = len(HALPE26)

SKELETON: Final[tuple[tuple[str, str], ...]] = (
    ("Head", "Neck"), ("Neck", "Hip"),
    ("Neck", "LShoulder"), ("LShoulder", "LElbow"), ("LElbow", "LWrist"),
    ("Neck", "RShoulder"), ("RShoulder", "RElbow"), ("RElbow", "RWrist"),
    ("Hip", "LHip"), ("LHip", "LKnee"), ("LKnee", "LAnkle"),
    ("Hip", "RHip"), ("RHip", "RKnee"), ("RKnee", "RAnkle"),
    ("LAnkle", "LHeel"), ("LHeel", "LBigToe"), ("LAnkle", "LBigToe"),
    ("RAnkle", "RHeel"), ("RHeel", "RBigToe"), ("RAnkle", "RBigToe"),
)  # fmt: skip

# MediaPipe Pose (33 landmarks) -> Halpe-26. Neck and Hip are midpoints and are
# filled in by ``complete_midpoints``. Head and small toes have no equivalent.
MEDIAPIPE_TO_HALPE: Final[dict[str, int]] = {
    "Nose": 0, "LEye": 2, "REye": 5, "LEar": 7, "REar": 8,
    "LShoulder": 11, "RShoulder": 12, "LElbow": 13, "RElbow": 14,
    "LWrist": 15, "RWrist": 16, "LHip": 23, "RHip": 24, "LKnee": 25, "RKnee": 26,
    "LAnkle": 27, "RAnkle": 28, "LHeel": 29, "RHeel": 30,
    "LBigToe": 31, "RBigToe": 32,
}  # fmt: skip


def complete_midpoints(
    xy: NDArray[np.float64], scores: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fill Neck / Hip as shoulder / hip midpoints where the backend gave none.

    Works on (..., 26, 2) and (..., 26). Score is the min of the two parents, so a
    midpoint is never more trusted than the points it was built from.
    """
    xy = xy.copy()
    scores = scores.copy()
    for mid, (a, b) in (("Neck", ("LShoulder", "RShoulder")), ("Hip", ("LHip", "RHip"))):
        m, ia, ib = KP[mid], KP[a], KP[b]
        missing = ~np.isfinite(xy[..., m, 0]) | (scores[..., m] <= 0)
        xy[..., m, :] = np.where(
            missing[..., None], 0.5 * (xy[..., ia, :] + xy[..., ib, :]), xy[..., m, :]
        )
        scores[..., m] = np.where(
            missing, np.minimum(scores[..., ia], scores[..., ib]), scores[..., m]
        )
    return xy, scores


def mediapipe_to_halpe(
    landmarks_xy: NDArray[np.float64], visibility: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Map (33, 2) pixel landmarks + (33,) visibility to Halpe-26."""
    xy = np.full((N_KP, 2), np.nan)
    sc = np.zeros(N_KP)
    for name, mp_idx in MEDIAPIPE_TO_HALPE.items():
        xy[KP[name]] = landmarks_xy[mp_idx]
        sc[KP[name]] = visibility[mp_idx]
    return complete_midpoints(xy, sc)
