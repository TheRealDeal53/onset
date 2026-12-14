"""Export golden inputs/outputs so the TypeScript engine (web/) can prove parity with Python.

    python scripts/export_golden.py   (or: make golden)

Inputs are rounded first, and Python runs on the rounded values, so both sides see
identical numbers.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from onset.pipeline import analyze
from onset.pose.angles import compute_angles
from onset.pose.sequence import PoseSequence
from onset.reps.segment import segment_reps
from onset.signal.filters import butter_zero_phase, one_euro
from onset.synth import NoiseSpec, SquatSpec, make_front_set, make_set

OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "lib" / "engine" / "__golden__"


def _num(x: np.ndarray) -> list:
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, float).ravel()]


def case(name: str, seq: PoseSequence) -> dict:
    xy = np.round(seq.xy, 2)
    sc = np.round(seq.scores, 3)
    seq = PoseSequence(xy, sc, seq.fps)
    ang = compute_angles(xy)
    knee = ang["right knee"]
    rep = analyze(seq)
    r = asdict(rep)
    r.pop("angles")
    return {
        "name": name, "fps": seq.fps, "T": seq.n_frames,
        "xy": _num(xy), "scores": _num(sc),
        "angles": {k: _num(v) for k, v in ang.items()},
        "butter6_knee": _num(butter_zero_phase(knee, seq.fps, 6.0)),
        "butter2_knee": _num(butter_zero_phase(knee, seq.fps, 2.0)),
        "one_euro_knee": _num(one_euro(knee, seq.fps)),
        "depth_signal": rep.angles["depth_signal"],
        "segment": [r.as_dict() for r in segment_reps(
            np.array([np.nan if v is None else v for v in rep.angles["depth_signal"]]), seq.fps)]
        if rep.view != "front" else [],
        "report": json.loads(json.dumps(r, default=float)),
    }  # fmt: skip


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [
        case("side", make_set(SquatSpec(n_reps=5, seed=7), NoiseSpec(seed=8))[0]),
        case("oblique_left_fatigue", make_set(
            SquatSpec(n_reps=5, seed=9, fatigue_from=2, depth_loss_deg=25, lean_gain_deg=12,
                      heel_lift_deg=8), NoiseSpec(seed=10), view_deg=45, facing_left=True)[0]),
        case("front_valgus", make_front_set(SquatSpec(n_reps=5, seed=3), NoiseSpec(seed=4),
                                            valgus_in=0.07, valgus_reps_from=3)[0]),
    ]  # fmt: skip
    (OUT / "golden.json").write_text(json.dumps(cases, allow_nan=False))
    print("wrote", OUT / "golden.json", sum(c["T"] for c in cases), "frames")
