"""Confidence masking, gap filling and body-scale normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from onset.pose.schema import KP
from onset.pose.sequence import PoseSequence


@dataclass(frozen=True)
class CleanReport:
    masked_frac: NDArray[np.float64]  # (26,) fraction of frames below threshold
    filled_frac: NDArray[np.float64]  # (26,) fraction recovered by interpolation
    missing_frac: NDArray[np.float64]  # (26,) fraction still NaN (gap too long)


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """[start, stop) runs where mask is True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def fill_gaps(x: NDArray[np.float64], max_gap: int) -> NDArray[np.float64]:
    """Linearly interpolate interior NaN runs of length <= max_gap along axis 0.

    Edges and longer gaps stay NaN: we would rather report "not tracked" than
    invent a trajectory across an occlusion.
    """
    x = np.array(x, dtype=float, copy=True)
    flat = x.reshape(x.shape[0], -1)
    t = np.arange(x.shape[0])
    for j in range(flat.shape[1]):
        col = flat[:, j]
        nan = ~np.isfinite(col)
        if not nan.any() or nan.all():
            continue
        for a, b in _runs(nan):
            if a == 0 or b == len(col) or (b - a) > max_gap:
                continue
            col[a:b] = np.interp(t[a:b], [a - 1, b], [col[a - 1], col[b]])
    return flat.reshape(x.shape)


def mask_and_fill(
    seq: PoseSequence, conf_thr: float = 0.3, max_gap_s: float = 0.25
) -> tuple[PoseSequence, CleanReport]:
    low = seq.scores < conf_thr
    xy = seq.xy.copy()
    xy[low] = np.nan
    filled = fill_gaps(xy, max_gap=max(1, int(round(max_gap_s * seq.fps))))
    still = ~np.isfinite(filled[..., 0])
    rep = CleanReport(
        masked_frac=low.mean(0),
        filled_frac=(low & ~still).mean(0),
        missing_frac=still.mean(0),
    )
    return seq.with_xy(filled, conf_thr=conf_thr, max_gap_s=max_gap_s), rep


def body_scale(seq: PoseSequence, conf_thr: float = 0.5) -> float:
    """Robust body size in pixels: median (trunk + thigh + shank) of the best side.

    Normalizing by this makes thresholds independent of camera distance and
    resolution. Uses confident frames only.
    """
    def seg(a: str, b: str) -> NDArray[np.float64]:
        d = np.linalg.norm(seq.point(a) - seq.point(b), axis=-1)
        ok = (seq.score(a) >= conf_thr) & (seq.score(b) >= conf_thr)
        return np.where(ok, d, np.nan)

    trunk = seg("Neck", "Hip")
    best = np.nan
    for s in ("R", "L"):
        legs = seg(f"{s}Hip", f"{s}Knee") + seg(f"{s}Knee", f"{s}Ankle")
        total = trunk + legs
        if np.isfinite(total).any():
            v = float(np.nanmedian(total))
            best = v if not np.isfinite(best) else max(best, v)
    if not np.isfinite(best) or best <= 0:
        raise ValueError(
            "hips, knees and ankles were never confidently visible together; film the whole "
            "body, side or 45-degree view"
        )
    return best


def normalize(seq: PoseSequence, scale: float | None = None) -> PoseSequence:
    """Express keypoints in body-scale units, origin at the median mid-ankle."""
    s = scale if scale is not None else body_scale(seq)
    ankles = 0.5 * (seq.point("LAnkle") + seq.point("RAnkle"))
    origin = np.nanmedian(np.where(np.isfinite(ankles), ankles, seq.point("RAnkle")), axis=0)
    if not np.all(np.isfinite(origin)):
        origin = np.nanmedian(seq.xy[:, KP["Hip"]], axis=0)
    return seq.with_xy((seq.xy - origin) / s, body_scale_px=s, units="body_scale")
