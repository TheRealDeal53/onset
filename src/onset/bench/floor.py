"""Table: measurement noise floor of each per-rep metric.

    python -m onset.bench.floor      (or: make table-floor)

Sets of identical, symmetric reps (no fatigue, no heel lift, no tempo jitter) at
three keypoint-noise levels. Any per-rep value that differs from the truth here
is produced by tracking noise alone, so the 95th-percentile error is the
smallest change Onset should ever call real. Phase 5 (onset detection) uses
these floors as minimum effect sizes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from onset.bench.common import write_table
from onset.pipeline import analyze
from onset.synth import NoiseSpec, SquatSpec, make_set
from onset.tracking import run

SEEDS = range(10)
NOISE_PX = (2.0, 4.0, 8.0)


def main() -> None:
    rows: list[dict[str, Any]] = []
    with run("phase1-floor", "metric-noise-floor") as rr:
        rr.log_params(seeds=list(SEEDS), noise_px=list(NOISE_PX), data="synthetic")
        for px in NOISE_PX:
            for view in (0.0, 45.0):
                keys = ("knee_peak", "hip_peak", "trunk_lean", "heel_lift", "asymmetry", "ecc_s")
                err: dict[str, list[float]] = {k: [] for k in keys}
                for s in SEEDS:
                    spec = SquatSpec(n_reps=8, seed=s, jitter_s=0.0)
                    seq, tr = make_set(spec, NoiseSpec(px_sigma=px, seed=s + 77), view_deg=view)
                    rep = analyze(seq)
                    for m, a, b in zip(rep.reps, tr.rep_start, tr.rep_end, strict=False):
                        if not m.reliable:
                            continue
                        assert m.peak_knee_flexion_deg is not None
                        assert m.peak_hip_flexion_deg is not None
                        assert m.max_trunk_lean_deg is not None and m.heel_lift_deg is not None
                        err["knee_peak"].append(abs(m.peak_knee_flexion_deg - tr.knee[a:b].max()))
                        err["hip_peak"].append(abs(m.peak_hip_flexion_deg - tr.hip[a:b].max()))
                        err["trunk_lean"].append(abs(m.max_trunk_lean_deg - tr.lean[a:b].max()))
                        err["heel_lift"].append(abs(m.heel_lift_deg))
                        err["ecc_s"].append(abs(m.ecc_s - spec.ecc_s))
                        if m.knee_flexion_asymmetry_deg is not None:
                            err["asymmetry"].append(m.knee_flexion_asymmetry_deg)
                vname = "side" if view == 0 else "oblique 45"
                for metric, e in err.items():
                    if not e:
                        continue
                    unit = "s" if metric == "ecc_s" else "deg"
                    row: dict[str, Any] = {
                           "noise_px": px, "view": vname, "metric": metric, "unit": unit,
                           "median_err": float(np.median(e)),
                           "p95_err": float(np.percentile(e, 95)),
                           "n_reps": len(e), "run": rr.id[:8]}  # fmt: skip
                    rr.log_metrics(prefix=f"{vname.replace(' ', '')}.{px:g}px.{metric}.",
                                   p95=float(row["p95_err"]))  # fmt: skip
                    rows.append(row)
    md = write_table(
        "floor", rows, "Per-rep metric noise floor (synthetic)",
        "SYNTHETIC identical symmetric reps; error vs. truth comes from keypoint noise alone "
        "(body height ~700 px). Asymmetry and heel lift have a true value of 0.",
    )
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
