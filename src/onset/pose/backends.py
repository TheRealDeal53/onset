"""Pose estimators behind one interface.

Primary: RTMPose (Halpe-26, via rtmlib + ONNX Runtime).
Fallback: MediaPipe Pose Landmarker (33 landmarks mapped to Halpe-26).

Both are imported lazily, so the rest of Onset (signal processing, reps,
tests) runs with neither installed.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from onset.pose.schema import N_KP, complete_midpoints, mediapipe_to_halpe

Frame = NDArray[np.uint8]  # BGR, (H, W, 3)


@dataclass(frozen=True)
class Detection:
    """One person in one frame, Halpe-26."""

    xy: NDArray[np.float64]  # (26, 2) pixels
    scores: NDArray[np.float64]  # (26,)


class PoseBackend(Protocol):
    name: str

    def __call__(self, frame: Frame, timestamp_ms: int) -> list[Detection]: ...


def cache_dir() -> Path:
    d = Path(os.environ.get("ONSET_CACHE", Path.home() / ".cache" / "onset"))
    d.mkdir(parents=True, exist_ok=True)
    return d


class RTMPoseBackend:
    """RTMPose Halpe-26 through rtmlib (Apache-2.0). Weights download on first use.

    mode: 'lightweight' | 'balanced' | 'performance' (rtmlib presets).
    det_every: run the person detector every N frames and reuse the boxes
      (derived from the last pose) in between. The detector dominates cost, so
      this is the main lever for live use; N=1 is the accuracy reference.
    """

    def __init__(self, mode: str = "balanced", device: str = "cpu", det_every: int = 1) -> None:
        try:
            from rtmlib import BodyWithFeet, PoseTracker
        except ImportError as e:  # pragma: no cover - depends on env
            raise ImportError("RTMPose backend needs `pip install onset[rtm]`") from e
        self.name = f"rtmpose-halpe26-{mode}" + (f"-det{det_every}" if det_every > 1 else "")
        self._model: Any
        if det_every > 1:
            self._model = PoseTracker(BodyWithFeet, det_frequency=det_every, tracking=False,
                                      mode=mode, backend="onnxruntime", device=device)
        else:
            self._model = BodyWithFeet(mode=mode, backend="onnxruntime", device=device)

    def __call__(self, frame: Frame, timestamp_ms: int = 0) -> list[Detection]:
        kpts, scores = self._model(frame)
        out: list[Detection] = []
        for k, s in zip(np.asarray(kpts, float), np.asarray(scores, float), strict=False):
            if k.shape != (N_KP, 2):
                continue
            xy, sc = complete_midpoints(k, np.clip(s, 0.0, 1.0))
            out.append(Detection(xy, sc))
        return out


MP_MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


class MediaPipeBackend:
    """MediaPipe Pose Landmarker (Apache-2.0), VIDEO running mode.

    Model weights (.task, Apache-2.0) are fetched once into the cache dir.
    """

    def __init__(self, variant: str = "full", num_poses: int = 2) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:  # pragma: no cover - depends on env
            raise ImportError("MediaPipe backend needs `pip install onset[mediapipe]`") from e
        path = cache_dir() / f"pose_landmarker_{variant}.task"
        if not path.exists():
            urllib.request.urlretrieve(MP_MODEL_URLS[variant], path)  # noqa: S310
        self.name = f"mediapipe-pose-{variant}"
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
        )
        self._model: Any = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def __call__(self, frame: Frame, timestamp_ms: int) -> list[Detection]:
        ts = max(timestamp_ms, self._last_ts + 1)  # MediaPipe requires strictly increasing
        self._last_ts = ts
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[..., ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._model.detect_for_video(image, ts)
        out: list[Detection] = []
        for lms in res.pose_landmarks:
            xy = np.array([[lm.x * w, lm.y * h] for lm in lms], float)
            vis = np.array([lm.visibility for lm in lms], float)
            hx, hs = mediapipe_to_halpe(xy, np.clip(vis, 0.0, 1.0))
            out.append(Detection(hx, hs))
        return out


def make_backend(name: str, **kwargs: Any) -> PoseBackend:
    """'rtmpose', 'rtmpose-lightweight', 'rtmpose-det5' ..., or 'mediapipe[-lite|-heavy]'."""
    base, *opts = name.split("-")
    if base in ("rtmpose", "rtm"):
        for o in opts:
            if o.startswith("det"):
                kwargs["det_every"] = int(o[3:])
            else:
                kwargs["mode"] = o
        return RTMPoseBackend(**kwargs)
    if base in ("mediapipe", "mp") and opts:
        return MediaPipeBackend(variant=opts[0], **kwargs)
    if name in ("mediapipe", "mp"):
        return MediaPipeBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}; use 'rtmpose' or 'mediapipe'")
