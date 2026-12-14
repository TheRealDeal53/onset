"""Table: filter jitter / lag / error trade-off on synthetic squat sets with known truth.

    python -m onset.bench.filters      (or: make table-filters)

Online filter parameters are tuned on separate seeds (100-104) and evaluated on
seeds 0-9, so the table is not tuned on its own test data.
Error is measured on the right-knee flexion angle, the main Phase 1 signal.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from onset.bench.common import write_table
from onset.pose.angles import compute_angles
from onset.signal import filters as F
from onset.signal.clean import mask_and_fill
from onset.signal.metrics import accel_error, lag_ms, rmse
from onset.synth import NoiseSpec, SquatSpec, make_set
from onset.tracking import run

TUNE_SEEDS = range(100, 105)
TEST_SEEDS = range(10)

GRIDS: dict[str, list[dict[str, float]]] = {
    "butter_zero_phase": [{"cutoff": c} for c in (1.5, 2, 3, 4, 6, 8)],
    "kalman_rts": [{"q": q, "r": r}
                   for q, r in itertools.product((1e2, 1e3, 1e4, 1e5), (9, 25, 64))],
    "butter_causal": [{"cutoff": c} for c in (4, 6, 8, 10, 12, 14)],
    "one_euro": [{"min_cutoff": m, "beta": b}
                 for m, b in itertools.product((0.5, 1, 2, 4), (0.005, 0.02, 0.1, 0.3, 1.0))],
    "kalman": [{"q": q, "r": r}
               for q, r in itertools.product((1e3, 3e3, 1e4, 3e4, 1e5), (4, 9, 25))],
    "none": [{}],
}  # fmt: skip


def _case(seed: int) -> tuple[Any, np.ndarray]:
    spec = SquatSpec(n_reps=6, seed=seed, fatigue_from=3, depth_loss_deg=15)
    noise = NoiseSpec(px_sigma=2.0 + (seed % 3), seed=seed + 1000)
    seq, truth = make_set(spec, noise)
    clean, _ = mask_and_fill(seq)
    return clean, truth.knee


def _knee(xy: np.ndarray) -> np.ndarray:
    return compute_angles(xy, ("right knee",), facing=1.0)["right knee"]


def _evaluate(fn: Callable[..., np.ndarray], params: dict[str, float], seeds: range) -> dict[str, float]:  # noqa: E501
    r, a, lg, ms = [], [], [], []
    for s in seeds:
        seq, truth = _case(s)
        t0 = time.perf_counter()
        out = fn(seq.xy, seq.fps, **params)
        ms.append((time.perf_counter() - t0) * 1000 / seq.n_frames)
        k = _knee(out)
        r.append(rmse(k, truth))
        a.append(accel_error(k, truth, seq.fps))
        lg.append(lag_ms(k, truth, seq.fps))
    return {"knee_rmse_deg": float(np.mean(r)), "accel_err_deg_s2": float(np.mean(a)),
            "lag_ms": float(np.mean(lg)), "cost_ms_per_frame": float(np.mean(ms))}  # fmt: skip


def main() -> None:
    rows = []
    with run("phase1-filters", "filters-synthetic") as rr:
        rr.log_params(tune_seeds=list(TUNE_SEEDS), test_seeds=list(TEST_SEEDS),
                      data="synthetic squat sets (onset.synth)")  # fmt: skip
        for name, grid in GRIDS.items():
            fn = F.FILTERS[name]
            best = min(grid, key=lambda p: _evaluate(fn, p, TUNE_SEEDS)["knee_rmse_deg"])
            m = _evaluate(fn, best, TEST_SEEDS)
            rr.log_metrics(prefix=f"{name}.", **m)
            rr.log_params(**{f"{name}.params": best})
            rows.append({
                "filter": name, "mode": "online" if name in F.ONLINE else "offline",
                "params": " ".join(f"{k}={v:g}" for k, v in best.items()) or "-",
                **m, "run": rr.id[:8],
            })  # fmt: skip
            print(rows[-1])
    md = write_table(
        "filters", rows, "Filter benchmark (synthetic, right-knee flexion)",
        "SYNTHETIC data with a Gaussian + outlier + dropout noise model; real-video jitter is "
        "measured separately once a dataset is approved. Tuned on seeds 100-104, tested on 0-9. "
        "Lag: delay vs. truth from cross-correlation (positive = behind).",
    )
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
