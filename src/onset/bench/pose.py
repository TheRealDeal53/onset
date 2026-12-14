"""Table: RTMPose vs. MediaPipe on speed (any video) and accuracy (labeled clips).

    python -m onset.bench.pose --videos DIR [--backends rtmpose mediapipe]

DIR holds clips ``<name>.mp4``. If ``<name>.gt.npz`` sits next to a clip (Halpe-26
``xy`` (T, 26, 2) in pixels, NaN where unlabeled; see ``onset.pose.sequence``),
accuracy is scored too. Dataset adapters that write this format live in
``onset/bench/datasets/`` and are added only for datasets whose license we have
checked and whose download the project owner approved.

Speed numbers are for the machine the command runs on and say so in the table.
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from onset.bench.common import write_table
from onset.pose.angles import compute_angles
from onset.pose.backends import make_backend
from onset.pose.extract import extract_sequence
from onset.pose.schema import KP
from onset.tracking import run

SCORED = ("LShoulder", "RShoulder", "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
          "LHeel", "RHeel", "LBigToe", "RBigToe")  # fmt: skip
ANGLES = ("right knee", "left knee", "right hip", "left hip")


def accuracy(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """PCK at 5% / 10% of GT body size, and joint-angle RMSE (deg) vs. GT keypoints."""
    idx = [KP[k] for k in SCORED]
    size = np.nanmedian(
        np.linalg.norm(gt[:, KP["Neck"]] - gt[:, KP["Hip"]], axis=-1)
        + np.linalg.norm(gt[:, KP["RHip"]] - gt[:, KP["RKnee"]], axis=-1)
        + np.linalg.norm(gt[:, KP["RKnee"]] - gt[:, KP["RAnkle"]], axis=-1)
    )
    err = np.linalg.norm(pred[:, idx] - gt[:, idx], axis=-1) / size
    lab = np.isfinite(gt[:, idx, 0])
    err_l = np.where(np.isfinite(err), err, np.inf)[lab]  # missed predictions count as wrong
    pa, ga = compute_angles(pred, ANGLES), compute_angles(gt, ANGLES)
    d = np.concatenate([pa[k] - ga[k] for k in ANGLES])
    return {
        "pck@0.05": float((err_l < 0.05).mean()),
        "pck@0.10": float((err_l < 0.10).mean()),
        "angle_rmse_deg": float(np.sqrt(np.nanmean(d**2))),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--backends", nargs="+", default=["rtmpose", "mediapipe"])
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    clips = sorted(a.videos.glob("*.mp4")) + sorted(a.videos.glob("*.mov"))
    if not clips:
        raise SystemExit(f"no .mp4/.mov clips in {a.videos}")
    machine = f"{platform.machine()} {platform.processor() or platform.system()}"
    rows = []
    with run("phase1-pose", "pose-benchmark") as rr:
        rr.log_params(clips=[c.name for c in clips], machine=machine)
        for name in a.backends:
            be = make_backend(name)
            lat, accs = [], []
            for c in clips:
                res = extract_sequence(c, be, a.max_frames)
                lat.append(res.infer_ms[1:])  # first frame includes session warm-up
                gt_path = c.with_suffix(".gt.npz")
                if gt_path.exists():
                    gt = np.load(gt_path)["xy"][: res.sequence.n_frames]
                    accs.append(accuracy(res.sequence.xy[: len(gt)], gt))
            ms = np.concatenate(lat)
            row: dict[str, object] = {
                "backend": be.name, "machine": machine, "frames": int(ms.size),
                "fps": float(1000.0 / ms.mean()), "p50_ms": float(np.percentile(ms, 50)),
                "p95_ms": float(np.percentile(ms, 95)),
            }  # fmt: skip
            for k in ("pck@0.05", "pck@0.10", "angle_rmse_deg"):
                row[k] = float(np.mean([x[k] for x in accs])) if accs else "n/a (no labels)"
            row["run"] = rr.id[:8]
            rr.log_metrics(prefix=f"{name}.", **{k: v for k, v in row.items()
                                                 if isinstance(v, float)})  # fmt: skip
            rows.append(row)
            print(row)
    md = write_table("pose", rows, "Pose backends: speed and accuracy",
                     f"Clips: {len(clips)} from {a.videos.name}. Speed is pose inference only "
                     "(detector + pose model), CPU, on the machine listed.")  # fmt: skip
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
