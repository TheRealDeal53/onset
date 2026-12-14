"""Rep segmentation from the knee/hip flexion trajectory.

Two methods, so we can measure one against the other:

* ``segment_reps`` (Onset, offline): zero-phase smoothing, adaptive peak finding
  on a depth signal, boundaries where the signal returns near the standing
  baseline, and eccentric / pause / concentric phases per rep.
* ``ThresholdCounter`` (baseline): the counter most fitness apps ship. Fixed
  "down" and "up" knee-angle thresholds with hysteresis on the raw signal.

``OnlineRepDetector`` is the causal version of Onset's method for live use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from onset.signal.filters import butter_zero_phase

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Rep:
    start: int
    bottom: int
    end: int
    peak: float  # peak depth-signal value (deg)
    ecc_s: float
    pause_s: float
    con_s: float
    partial: bool = False

    def as_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


@dataclass(frozen=True)
class SegmentConfig:
    cutoff_hz: float = 3.0
    min_prominence_deg: float = 20.0  # absolute floor
    rel_prominence: float = 0.35  # of the set's robust range
    min_rep_s: float = 0.8
    return_frac: float = 0.12  # rep starts/ends within this fraction of amplitude of baseline
    pause_frac: float = 0.15  # bottom pause: still and within this fraction of the peak
    partial_frac: float = 0.6  # rep amplitude below this x median -> partial
    still_frac: float = 0.08  # boundary = where speed drops below this x the rep's peak speed


def depth_signal(angles: dict[str, Array], conf: dict[str, Array] | None = None) -> Array:
    """Mean of left/right knee and hip flexion, weighting each side by confidence.

    Knee + hip together is more robust than either alone: hip flexion keeps the
    rep visible if the shin is occluded by a plate, and vice versa.
    """
    parts, weights = [], []
    for name in ("right knee", "left knee", "right hip", "left hip"):
        a = angles.get(name)
        if a is None:
            continue
        w = conf[name] if conf and name in conf else np.ones_like(a)
        w = np.where(np.isfinite(a), w, 0.0)
        parts.append(np.nan_to_num(a))
        weights.append(w)
    if not parts:
        raise ValueError("need at least one knee or hip angle")
    P, W = np.stack(parts), np.stack(weights)
    tot = W.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (P * W).sum(0) / tot
    out[tot <= 1e-6] = np.nan
    return out


def segment_reps(x: Array, fs: float, cfg: SegmentConfig = SegmentConfig()) -> list[Rep]:
    """Offline rep segmentation of a flexion signal (higher = deeper)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < fs:  # less than a second of data
        return []
    t = np.arange(len(x))
    xi = np.interp(t, t[ok], x[ok])  # bridge gaps for peak finding only
    s = butter_zero_phase(xi, fs, cfg.cutoff_hz)
    base = float(np.percentile(s, 5))
    rng = float(np.percentile(s, 98) - base)
    prom = max(cfg.min_prominence_deg, cfg.rel_prominence * rng)
    peaks, _ = find_peaks(s, prominence=prom, distance=max(1, int(cfg.min_rep_s * fs)))
    reps: list[Rep] = []
    for i, p in enumerate(peaks):
        amp = s[p] - base
        thr = base + cfg.return_frac * amp
        lo = peaks[i - 1] if i > 0 else 0
        hi = peaks[i + 1] if i + 1 < len(peaks) else len(s) - 1
        # Walk outward from the bottom to the last/first frame near baseline;
        # if the lifter never returns to baseline, split at the valley.
        left = np.flatnonzero(s[lo:p] <= thr)
        start = lo + int(left[-1]) if left.size else lo + int(np.argmin(s[lo:p]))
        right = np.flatnonzero(s[p : hi + 1] <= thr)
        end = p + int(right[0]) if right.size else p + int(np.argmin(s[p : hi + 1]))
        # Refine to motion onset / offset: the threshold crossing happens after the
        # lifter has already started moving. Walk outward until speed is ~still.
        v = np.abs(np.gradient(s[lo : hi + 1])) * fs
        vmax = float(v[start - lo : end - lo + 1].max())
        still = v < cfg.still_frac * vmax
        k = start - lo
        while k > 0 and not still[k] and s[lo + k - 1] < s[lo + k]:
            k -= 1
        start = lo + k
        k = end - lo
        while k < len(v) - 1 and not still[k] and s[lo + k + 1] < s[lo + k]:
            k += 1
        end = lo + k
        # Bottom phase: frames near the bottom where the lifter is ~still. Defined
        # by speed (like the boundaries) so tempo is not biased by slow turnarounds.
        vv = np.abs(np.gradient(s[start : end + 1])) * fs
        near_bottom = s[start : end + 1] >= s[p] - cfg.pause_frac * amp
        calm = (vv < cfg.still_frac * vv.max()) & near_bottom
        k0 = k1 = p - start
        while k0 > 0 and calm[k0 - 1]:
            k0 -= 1
        while k1 < len(calm) - 1 and calm[k1 + 1]:
            k1 += 1
        b0, b1 = start + k0, start + k1
        reps.append(
            Rep(
                start=int(start), bottom=int(p), end=int(end), peak=float(s[p]),
                ecc_s=(b0 - start) / fs, pause_s=(b1 - b0) / fs, con_s=(end - b1) / fs,
            )
        )  # fmt: skip
    if reps:
        amps = np.array([r.peak - base for r in reps])
        med = float(np.median(amps))
        reps = [
            Rep(**{**r.as_dict(), "partial": bool(a < cfg.partial_frac * med)})  # type: ignore[arg-type]
            for r, a in zip(reps, amps, strict=True)
        ]
    return reps


@dataclass
class ThresholdCounter:
    """Baseline: classic two-threshold state machine on the raw knee angle.

    A rep is counted on the transition back "up" after having been "down".
    Boundaries are the threshold crossings, which is how such apps time reps.
    """

    down_deg: float = 90.0
    up_deg: float = 40.0

    def run(self, x: Array, fs: float) -> list[Rep]:
        reps: list[Rep] = []
        state = "up"
        start = bottom = 0
        peak = -np.inf
        for i, v in enumerate(np.asarray(x, float)):
            if not np.isfinite(v):
                continue
            if state == "up":
                if v <= self.up_deg:
                    start = i  # last frame in the "up" zone before descending
                if v >= self.down_deg:
                    state, peak, bottom = "down", v, i
            else:
                if v > peak:
                    peak, bottom = v, i
                if v <= self.up_deg:
                    reps.append(Rep(start, bottom, i, float(peak), (bottom - start) / fs, 0.0,
                                    (i - bottom) / fs))  # fmt: skip
                    state, start = "up", i
        return reps


@dataclass
class OnlineRepDetector:
    """Causal rep detector for live feedback (one sample per frame).

    Tracks a running standing baseline and the largest depth seen, and uses
    hysteresis at fractions of that amplitude, so it adapts to shallow or deep
    squatters without fixed angle thresholds. Emits a Rep when the lifter
    returns to the top.
    """

    fs: float
    min_amp_deg: float = 25.0
    enter_frac: float = 0.5
    exit_frac: float = 0.15
    _base: float = float("nan")
    _amp: float = 0.0
    _state: str = "up"
    _i: int = -1
    _start: int = 0
    _bottom: int = 0
    _peak: float = -np.inf

    def step(self, v: float) -> Rep | None:
        self._i += 1
        if not np.isfinite(v):
            return None
        if not np.isfinite(self._base):
            self._base = v
        if self._state == "up":
            # baseline follows the signal slowly while standing, fast when lower
            a = 0.2 if v < self._base else 0.01
            self._base += a * (v - self._base)
        amp = max(self._amp, self.min_amp_deg)
        enter = self._base + self.enter_frac * amp
        leave = self._base + self.exit_frac * amp
        if self._state == "up":
            if v <= leave:
                self._start = self._i
            if v >= enter:
                self._state, self._peak, self._bottom = "down", v, self._i
            return None
        if v > self._peak:
            self._peak, self._bottom = v, self._i
        if v <= leave:
            depth = self._peak - self._base
            self._amp = depth if self._amp == 0 else 0.7 * self._amp + 0.3 * depth
            self._state = "up"
            return Rep(self._start, self._bottom, self._i, float(self._peak),
                       (self._bottom - self._start) / self.fs, 0.0,
                       (self._i - self._bottom) / self.fs)  # fmt: skip
        return None
