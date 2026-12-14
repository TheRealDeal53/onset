"""Smoothing filters for keypoint / angle signals. All operate along axis 0.

Defaults are the values tuned on held-out synthetic sets for pixel-unit keypoints
(see results/filters.md); retune for other units.

Offline (zero lag, needs the whole clip): Butterworth filtfilt, Kalman + RTS smoother.
Online (causal, usable live, has lag):   Butterworth sosfilt, One Euro, Kalman.

``benchmarks`` measure the jitter/lag trade-off of each; see scripts/bench_filters.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

from onset.signal.clean import _runs

Array = NDArray[np.float64]


def _per_finite_run(x: Array, fn, min_len: int) -> Array:  # type: ignore[no-untyped-def]
    """Apply fn to each finite run of every channel; short runs pass through."""
    x = np.asarray(x, float)
    out = x.copy()
    flat = out.reshape(x.shape[0], -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        for a, b in _runs(np.isfinite(col)):
            if b - a >= min_len:
                col[a:b] = fn(col[a:b])
    return flat.reshape(x.shape)


def butter_zero_phase(x: Array, fs: float, cutoff: float = 6.0, order: int = 4) -> Array:
    """Offline 4th-order zero-phase low-pass (Winter's default family for gait/lifting)."""
    sos = sps.butter(order // 2, cutoff, fs=fs, output="sos")  # filtfilt doubles the order
    padlen = 3 * (2 * len(sos) + 1)
    return _per_finite_run(x, lambda c: sps.sosfiltfilt(sos, c, padlen=min(padlen, len(c) - 1)),
                           min_len=padlen + 1)


def butter_causal(x: Array, fs: float, cutoff: float = 10.0, order: int = 2) -> Array:
    sos = sps.butter(order, cutoff, fs=fs, output="sos")

    def run(c: Array) -> Array:
        zi = sps.sosfilt_zi(sos) * c[0]
        y, _ = sps.sosfilt(sos, c, zi=zi)
        return np.asarray(y)

    return _per_finite_run(x, run, min_len=2)


@dataclass
class OneEuro:
    """One Euro filter (Casiez et al., CHI 2012): adaptive cutoff, low lag when fast.

    Stateful; call ``step`` once per frame with any-shape array. NaN inputs
    leave the state untouched and return NaN.
    """

    fs: float
    min_cutoff: float = 2.0
    beta: float = 0.1
    d_cutoff: float = 1.0
    _x: Array | None = field(default=None, repr=False)
    _dx: Array | None = field(default=None, repr=False)

    @staticmethod
    def _alpha(cutoff: Array | float, fs: float) -> Array:
        tau = 1.0 / (2 * np.pi * np.asarray(cutoff, float))
        return np.asarray(1.0 / (1.0 + tau * fs))

    def step(self, x: Array) -> Array:
        x = np.asarray(x, float)
        if self._x is None:
            self._x = x.copy()
            self._dx = np.zeros_like(x)
            return x.copy()
        assert self._dx is not None
        ok = np.isfinite(x)
        prev = np.where(np.isfinite(self._x), self._x, x)
        dx = (x - prev) * self.fs
        a_d = self._alpha(self.d_cutoff, self.fs)
        dx_hat = np.where(ok, a_d * dx + (1 - a_d) * self._dx, self._dx)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, self.fs)
        x_hat = np.where(ok, a * x + (1 - a) * prev, self._x)
        self._x, self._dx = x_hat, dx_hat
        return np.where(ok, x_hat, np.nan)


def one_euro(x: Array, fs: float, min_cutoff: float = 2.0, beta: float = 0.1) -> Array:
    f = OneEuro(fs=fs, min_cutoff=min_cutoff, beta=beta)
    return np.stack([f.step(xi) for xi in np.asarray(x, float)])


@dataclass
class Kalman:
    """Constant-velocity Kalman filter, one independent 2-state model per channel.

    q: white-acceleration spectral density (units^2/s^3), r: measurement variance.
    Missing (NaN) measurements skip the update and coast on the prediction.
    """

    fs: float
    q: float = 1e4
    r: float = 16.0

    def run(self, z: Array, smooth: bool = False) -> Array:
        z = np.asarray(z, float)
        shp = z.shape
        zf = z.reshape(shp[0], -1)
        T, C = zf.shape
        dt = 1.0 / self.fs
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        xs = np.zeros((T, C, 2))
        Ps = np.zeros((T, C, 2, 2))
        xp_all = np.zeros((T, C, 2))
        Pp_all = np.zeros((T, C, 2, 2))
        first = np.where(np.isfinite(zf[0]), zf[0], 0.0)
        x = np.stack([first, np.zeros(C)], axis=-1)
        P = np.broadcast_to(np.diag([self.r, 1e4]), (C, 2, 2)).copy()
        started = np.isfinite(zf[0])
        for t in range(T):
            if t > 0:
                x = x @ F.T
                P = F @ P @ F.T + Q
            xp_all[t], Pp_all[t] = x, P
            meas = zf[t]
            ok = np.isfinite(meas)
            init = ok & ~started  # first valid sample of a channel: snap to it
            x[init, 0] = meas[init]
            x[init, 1] = 0.0
            P[init] = np.diag([self.r, 1e4])
            started |= ok
            upd = ok & ~init
            S = P[:, 0, 0] + self.r
            K = P[:, :, 0] / S[:, None]
            innov = np.where(upd, meas - x[:, 0], 0.0)
            x = x + np.where(upd[:, None], K * innov[:, None], 0.0)
            KH = np.zeros((C, 2, 2))
            KH[:, :, 0] = K
            P = np.where(upd[:, None, None], (np.eye(2) - KH) @ P, P)
            xs[t], Ps[t] = x, P
        if smooth:  # Rauch-Tung-Striebel backward pass (offline)
            for t in range(T - 2, -1, -1):
                G = Ps[t] @ F.T @ np.linalg.inv(Pp_all[t + 1])
                xs[t] = xs[t] + np.einsum("cij,cj->ci", G, xs[t + 1] - xp_all[t + 1])
                Ps[t] = Ps[t] + G @ (Ps[t + 1] - Pp_all[t + 1]) @ np.transpose(G, (0, 2, 1))
        out = xs[..., 0]
        # Gaps that survived gap-filling are real tracking loss: report NaN, not a guess.
        out[~np.isfinite(zf)] = np.nan
        return out.reshape(shp)


def kalman(x: Array, fs: float, q: float = 1e4, r: float = 16.0) -> Array:
    return Kalman(fs=fs, q=q, r=r).run(x, smooth=False)


def kalman_rts(x: Array, fs: float, q: float = 1e4, r: float = 16.0) -> Array:
    return Kalman(fs=fs, q=q, r=r).run(x, smooth=True)


FILTERS = {
    "none": lambda x, fs: np.asarray(x, float).copy(),
    "butter_zero_phase": butter_zero_phase,
    "kalman_rts": kalman_rts,
    "butter_causal": butter_causal,
    "one_euro": one_euro,
    "kalman": kalman,
}
ONLINE = {"none", "butter_causal", "one_euro", "kalman"}
