"""Export a video as the landmark stream the web app consumes (Phase 2 evaluation input).

The browser runs MediaPipe Pose Landmarker; this runs the *same model* offline so a labelled
video (e.g. from Fitness-AQA, once you have access) can be scored by the exact web engine:

    onset export-landmarks clip.mp4 --out clip.json --subject S07 --exercise squat \
        --labels "1:depth;3:depth,torso"

Output JSON: {subject, exercise, w, h, fps, labels: {rep_index: [check ids]},
frames: [{t, lms: [[x,y,z,vis]*33], world: [[x,y,z]*33]}]}. Video pixels never leave this machine.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from onset.pose.backends import MP_MODEL_URLS, cache_dir
from onset.pose.extract import iter_frames, video_fps


def parse_labels(spec: str | None) -> dict[str, list[str]]:
    """'1:depth;3:depth,torso' -> {'1': ['depth'], '3': ['depth', 'torso']}."""
    out: dict[str, list[str]] = {}
    for part in (spec or "").split(";"):
        if not part.strip():
            continue
        rep, _, ids = part.partition(":")
        out[rep.strip()] = [i.strip() for i in ids.split(",") if i.strip()]
    return out


def _r4(v: float) -> float:
    return round(float(v), 4)


def export_landmarks(video: Path, variant: str = "full") -> dict[str, Any]:
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    path = cache_dir() / f"pose_landmarker_{variant}.task"
    if not path.exists():
        urllib.request.urlretrieve(MP_MODEL_URLS[variant], path)  # noqa: S310
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    model = vision.PoseLandmarker.create_from_options(opts)
    fps = video_fps(video)
    frames: list[dict[str, Any]] = []
    infer_ms: list[float] = []
    w = h = 0
    for _i, t_ms, frame in iter_frames(video):
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[..., ::-1])
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        res = model.detect_for_video(img, t_ms)
        infer_ms.append((time.perf_counter() - t0) * 1000)
        if res.pose_landmarks:
            # 4 decimals = 1e-4 of the frame / 0.1 mm: far below pose noise
            lms = [[_r4(lm.x), _r4(lm.y), _r4(lm.z), _r4(lm.visibility)]
                   for lm in res.pose_landmarks[0]]
            wl = res.pose_world_landmarks
            world = [[_r4(p.x), _r4(p.y), _r4(p.z)] for p in wl[0]] if wl else None
        else:
            lms, world = None, None
        frames.append({"t": t_ms, "lms": lms, "world": world})
    model.close()
    ms = [round(v, 2) for v in infer_ms]
    return {"w": w, "h": h, "fps": fps, "frames": frames, "infer_ms": ms}


def write_export(
    video: Path, out: Path, subject: str, exercise: str, labels: str | None, variant: str
) -> Path:
    data = export_landmarks(video, variant)
    data.update(subject=subject, exercise=exercise, labels=parse_labels(labels), source=video.name)
    out.write_text(json.dumps(data))
    return out
