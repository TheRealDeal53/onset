"""Table: rep segmentation vs. a rule-based threshold counter, across stress conditions.

    python -m onset.bench.reps      (or: make table-reps)

Conditions are synthetic sets with known rep boundaries. 8 seeds per condition.
Methods:
  onset-offline  : segment_reps on the confidence-weighted knee+hip depth signal
  onset-online   : OnlineRepDetector (causal) on One-Euro-filtered keypoints
  threshold      : ThresholdCounter (down 90 / up 40 deg) on the raw right-knee angle
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from onset.bench.common import write_table
from onset.pipeline import analyze, reps_of
from onset.pose.angles import compute_angles
from onset.reps.evaluate import score_reps
from onset.reps.segment import OnlineRepDetector, Rep, ThresholdCounter, depth_signal
from onset.signal.clean import mask_and_fill
from onset.signal.filters import one_euro
from onset.synth import NoiseSpec, SquatSpec, make_set
from onset.tracking import run

SEEDS = range(8)
BASE = SquatSpec(n_reps=8)

CONDITIONS: dict[str, dict[str, Any]] = {
    "nominal": {},
    "heavy noise (8 px)": {"noise": NoiseSpec(px_sigma=8.0, outlier_rate=0.02)},
    "shallow (75 deg)": {"spec": {"depth_deg": 75.0}},
    "deep (135 deg)": {"spec": {"depth_deg": 135.0}},
    "fast tempo": {"spec": {"ecc_s": 0.7, "con_s": 0.5, "pause_s": 0.0, "rest_s": 0.4}},
    "fatigue drift": {"spec": {"fatigue_from": 3, "depth_loss_deg": 30.0, "lean_gain_deg": 12.0,
                               "con_slowdown": 0.8, "heel_lift_deg": 8.0}},
    "facing left": {"facing_left": True},
    "oblique 45 deg": {"view_deg": 45.0},
    "60 fps": {"spec": {"fps": 60.0}},
    "long occlusions (0.3-1 s)": {"noise": NoiseSpec(dropout_rate=0.08, dropout_len=(10, 30))},
}  # fmt: skip


def _online(seq: Any) -> list[Rep]:
    clean, _ = mask_and_fill(seq)
    xy = one_euro(clean.xy, seq.fps, min_cutoff=1.0, beta=0.005)
    ang = compute_angles(xy)
    det = OnlineRepDetector(fs=seq.fps)
    out = [det.step(float(v)) for v in depth_signal(ang)]
    return [r for r in out if r is not None]


def _threshold(seq: Any) -> list[Rep]:
    knee = compute_angles(seq.xy, ("right knee",))["right knee"]
    return ThresholdCounter().run(knee, seq.fps)


def main() -> None:
    rows = []
    with run("phase1-reps", "reps-synthetic") as rr:
        rr.log_params(seeds=list(SEEDS), data="synthetic squat sets (onset.synth)")
        for cond, kw in CONDITIONS.items():
            per: dict[str, list[Any]] = {"onset-offline": [], "onset-online": [], "threshold": []}
            for s in SEEDS:
                spec = replace(BASE, seed=s, **kw.get("spec", {}))
                noise = replace(kw.get("noise", NoiseSpec()), seed=s + 500)
                seq, tr = make_set(spec, noise, view_deg=kw.get("view_deg", 0.0),
                                   facing_left=kw.get("facing_left", False))  # fmt: skip
                preds = {
                    "onset-offline": reps_of(analyze(seq)),
                    "onset-online": _online(seq),
                    "threshold": _threshold(seq),
                }
                for k, p in preds.items():
                    per[k].append(score_reps(p, tr.rep_start, tr.rep_bottom, tr.rep_end, seq.fps))
            for method, scores in per.items():
                row: dict[str, Any] = {
                    "condition": cond, "method": method,
                    "f1": float(np.mean([x.f1 for x in scores])),
                    "count_err": float(np.mean([x.count_abs_err for x in scores])),
                    "start_mae_ms": float(np.nanmean([x.start_mae_ms for x in scores])),
                    "end_mae_ms": float(np.nanmean([x.end_mae_ms for x in scores])),
                    "run": rr.id[:8],
                }  # fmt: skip
                key = f"{cond}.{method}".replace(" ", "_").replace("(", "").replace(")", "")
                rr.log_metrics(prefix=key + ".", f1=row["f1"], count_err=row["count_err"])
                rows.append(row)
                print(row)
    md = write_table(
        "reps", rows, "Rep segmentation (synthetic, 8 sets x 8 reps per condition)",
        "SYNTHETIC data with exact ground-truth boundaries. A predicted rep matches a true rep "
        "if their bottoms are within 0.5 s. Boundary errors are over matched reps.",
    )
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
