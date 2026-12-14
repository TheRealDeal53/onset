"""Video -> PoseSequence for the lifter, with per-frame timing for FPS benchmarks."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from onset.pose.backends import Detection, Frame, PoseBackend
from onset.pose.schema import N_KP
from onset.pose.sequence import PoseSequence


def iter_frames(path: str | Path) -> Iterator[tuple[int, int, Frame]]:
    """Yield (index, timestamp_ms, BGR frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, int(round(i * 1000.0 / fps)), np.asarray(frame, dtype=np.uint8)
            i += 1
    finally:
        cap.release()


def video_fps(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return fps


def _bbox(d: Detection, thr: float = 0.3) -> tuple[NDArray[np.float64], float]:
    ok = (d.scores > thr) & np.isfinite(d.xy[:, 0])
    if ok.sum() < 3:
        return np.array([np.nan, np.nan]), 0.0
    p = d.xy[ok]
    span = p.max(0) - p.min(0)
    return p.mean(0), float(span[0] * span[1])


def select_subject(dets: list[Detection], prev_center: NDArray[np.float64] | None) -> int | None:
    """Pick the lifter: nearest to last frame's subject, else biggest confident person.

    Gym videos routinely contain spotters and passers-by; tracking by proximity
    keeps us on the same person once we have them.
    """
    if not dets:
        return None
    boxes = [_bbox(d) for d in dets]
    areas = np.array([a for _, a in boxes])
    if prev_center is not None and np.all(np.isfinite(prev_center)):
        dists = np.array([np.linalg.norm(c - prev_center) if a > 0 else np.inf for c, a in boxes])
        best = int(np.argmin(dists))
        # Reject a jump larger than ~half the subject's size: likely a different person.
        if np.isfinite(dists[best]) and dists[best] < 0.5 * np.sqrt(max(areas[best], 1.0)):
            return best
    if areas.max() <= 0:
        return None
    return int(np.argmax(areas))


@dataclass(frozen=True)
class ExtractResult:
    sequence: PoseSequence
    infer_ms: NDArray[np.float64]  # per-frame pose inference latency


def extract_sequence(
    video: str | Path, backend: PoseBackend, max_frames: int | None = None
) -> ExtractResult:
    fps = video_fps(video)
    xys: list[NDArray[np.float64]] = []
    scs: list[NDArray[np.float64]] = []
    lat: list[float] = []
    prev: NDArray[np.float64] | None = None
    size = (0, 0)
    for i, ts, frame in iter_frames(video):
        if max_frames is not None and i >= max_frames:
            break
        size = (frame.shape[1], frame.shape[0])
        t0 = time.perf_counter()
        dets = backend(frame, ts)
        lat.append((time.perf_counter() - t0) * 1000.0)
        k = select_subject(dets, prev)
        if k is None:
            xys.append(np.full((N_KP, 2), np.nan))
            scs.append(np.zeros(N_KP))
            continue
        xys.append(dets[k].xy)
        scs.append(dets[k].scores)
        c, _ = _bbox(dets[k])
        prev = c if np.all(np.isfinite(c)) else prev
    if not xys:
        raise ValueError(f"no frames read from {video}")
    seq = PoseSequence(
        xy=np.stack(xys),
        scores=np.stack(scs),
        fps=fps,
        meta={"backend": backend.name, "image_size": list(size), "source": Path(video).name},
    )
    return ExtractResult(seq, np.array(lat))
