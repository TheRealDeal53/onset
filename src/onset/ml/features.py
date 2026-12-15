"""Per-rep features shared by training (Python) and the browser (web/src/lib/ml/features.ts).

Input: one rep as MediaPipe Pose 2D landmarks in pixels. Output: (C=26, T=48) float32.
Keep both implementations in step: tests/test_ml.py and the web golden test check parity.
"""

from __future__ import annotations

import numpy as np

# MediaPipe Pose indices used: nose, shoulders, hips, knees, ankles, heels, foot index (toes)
JOINTS = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
# left/right pairs as positions in JOINTS (swapped when mirroring)
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
T_OUT = 48
N_CH = 2 * len(JOINTS)
CLASSES = ["correct", "feet_wide", "knees_in", "shallow", "front_bent"]


def resample(a: np.ndarray, n: int = T_OUT) -> np.ndarray:
    """Linear resampling along axis 0 to n samples."""
    t = np.linspace(0, len(a) - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(a) - 1)
    w = (t - i0).reshape((-1,) + (1,) * (a.ndim - 1))
    return np.asarray(a[i0] * (1 - w) + a[i1] * w)


def rep_features(xy: np.ndarray) -> np.ndarray:
    """xy (T, 13, 2) pixel coords of JOINTS for one rep -> (26, 48) normalised features.

    - origin: ankle midpoint over the first frames (the feet stay planted);
    - scale: standing shoulder-to-ankle distance, so body size and camera distance cancel;
    - mirrored (x flipped, left/right swapped) when the lifter faces image-left, so every rep
      faces the same way; a mirrored squat is the same squat;
    - time-normalised to 48 samples.
    """
    xy = np.asarray(xy, dtype=np.float64)
    n0 = min(5, len(xy))
    ank = (xy[:, 7] + xy[:, 8]) / 2
    sh = (xy[:, 1] + xy[:, 2]) / 2
    origin = ank[:n0].mean(axis=0)
    scale = float(np.median(np.linalg.norm(sh[:n0] - ank[:n0], axis=1)))
    p = (xy - origin) / max(scale, 1e-6)
    toe = (p[:, 11, 0] + p[:, 12, 0]) / 2
    heel = (p[:, 9, 0] + p[:, 10, 0]) / 2
    if float(np.mean(toe - heel)) < 0:
        p[..., 0] *= -1
        for a, b in PAIRS:
            p[:, [a, b]] = p[:, [b, a]]
    r = resample(p)  # (48, 13, 2)
    return r.reshape(T_OUT, N_CH).T.astype(np.float32)
