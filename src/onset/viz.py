"""Skeleton overlay video. Rendered locally; video never leaves the machine."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from onset.pipeline import SetReport
from onset.pose.extract import iter_frames, video_fps
from onset.pose.schema import KP, SKELETON
from onset.pose.sequence import PoseSequence

GOOD = (80, 200, 120)
WEAK = (60, 60, 230)


def draw_pose(frame: np.ndarray, xy: np.ndarray, sc: np.ndarray, thr: float = 0.3) -> None:
    for a, b in SKELETON:
        pa, pb = xy[KP[a]], xy[KP[b]]
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
            continue
        ok = min(sc[KP[a]], sc[KP[b]]) >= thr
        cv2.line(frame, tuple(int(v) for v in pa), tuple(int(v) for v in pb),
                 GOOD if ok else WEAK, 3, cv2.LINE_AA)  # fmt: skip
    for k in range(len(xy)):
        if np.all(np.isfinite(xy[k])):
            cv2.circle(frame, (int(xy[k, 0]), int(xy[k, 1])), 4,
                       GOOD if sc[k] >= thr else WEAK, -1, cv2.LINE_AA)  # fmt: skip


def render_overlay(
    video: str | Path, seq: PoseSequence, report: SetReport, out: str | Path
) -> Path:
    fps = video_fps(video)
    writer: cv2.VideoWriter | None = None
    knee = report.angles.get(f"{report.primary_side} knee", [])
    for i, _, frame in iter_frames(video):
        if i >= seq.n_frames:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
        draw_pose(frame, seq.xy[i], seq.scores[i])
        done = sum(1 for r in report.reps if r.end_s * fps <= i)
        k = knee[i] if i < len(knee) else None
        txt = f"rep {done}/{report.n_reps}   knee {k:.0f} deg" if k is not None else f"rep {done}"
        cv2.putText(frame, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                    cv2.LINE_AA)  # fmt: skip
    if writer is not None:
        writer.release()
    return Path(out)
