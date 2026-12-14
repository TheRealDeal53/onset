"""Signal-quality metrics: error vs truth, jitter, and lag."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def rmse(x: Array, ref: Array) -> float:
    d = np.asarray(x, float) - np.asarray(ref, float)
    return float(np.sqrt(np.nanmean(d**2)))


def accel(x: Array, fs: float) -> Array:
    """Second finite difference scaled to units/s^2."""
    return np.diff(np.asarray(x, float), n=2, axis=0) * fs**2


def accel_error(x: Array, ref: Array, fs: float) -> float:
    """Mean absolute acceleration error vs. truth (SmoothNet's "Accel" metric).

    Penalizes frame-to-frame jitter even when position error is small.
    """
    return float(np.nanmean(np.abs(accel(x, fs) - accel(ref, fs))))


def jitter(x: Array, fs: float) -> float:
    """Reference-free jitter: RMS acceleration. Use on segments with no true motion."""
    return float(np.sqrt(np.nanmean(accel(x, fs) ** 2)))


def lag_ms(x: Array, ref: Array, fs: float, max_lag_s: float = 0.5) -> float:
    """Delay of x behind ref in ms, from the peak of their cross-correlation.

    1-D signals (e.g. a knee angle). Positive = x lags ref. Resolution is one
    frame, refined to sub-frame with parabolic interpolation.
    """
    a = np.asarray(x, float)
    b = np.asarray(ref, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    n = len(a)
    max_lag = min(int(max_lag_s * fs), n - 2)
    lags = np.arange(-max_lag, max_lag + 1)
    # Same fixed window of x for every shift, so no shift is favoured by having
    # more (or fewer) overlapping samples.
    idx = np.arange(max_lag, n - max_lag)
    cc = np.array([np.dot(a[idx], b[idx - k]) for k in lags])
    i = int(np.argmax(cc))
    shift = float(lags[i])
    if 0 < i < len(cc) - 1:
        y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            shift += 0.5 * (y0 - y2) / denom
    return shift / fs * 1000.0
