"""The one data type every stage passes around: a single subject's keypoint track."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from onset.pose.schema import HALPE26, KP, N_KP


@dataclass(frozen=True)
class PoseSequence:
    """Keypoints of one subject over time, in image pixels (x right, y down).

    xy:      (T, 26, 2) float, NaN where the point is missing.
    scores:  (T, 26) float in [0, 1]; 0 where missing.
    fps:     frame rate of the source video.
    meta:    free-form provenance (backend, model, image size). Never identity.
    """

    xy: NDArray[np.float64]
    scores: NDArray[np.float64]
    fps: float
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.xy.ndim != 3 or self.xy.shape[1:] != (N_KP, 2):
            raise ValueError(f"xy must be (T, {N_KP}, 2), got {self.xy.shape}")
        if self.scores.shape != self.xy.shape[:2]:
            raise ValueError(f"scores must be {self.xy.shape[:2]}, got {self.scores.shape}")
        if self.fps <= 0:
            raise ValueError("fps must be positive")

    @property
    def n_frames(self) -> int:
        return int(self.xy.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps

    @property
    def t(self) -> NDArray[np.float64]:
        return np.arange(self.n_frames) / self.fps

    def point(self, name: str) -> NDArray[np.float64]:
        return self.xy[:, KP[name], :]

    def score(self, name: str) -> NDArray[np.float64]:
        return self.scores[:, KP[name]]

    def with_xy(self, xy: NDArray[np.float64], **meta: Any) -> PoseSequence:
        return replace(self, xy=xy, meta={**self.meta, **meta})

    def slice(self, start: int, stop: int) -> PoseSequence:
        return replace(self, xy=self.xy[start:stop], scores=self.scores[start:stop])

    # Anonymized on-disk format: keypoints + scores + fps only, no pixels of video.
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            xy=self.xy.astype(np.float32),
            scores=self.scores.astype(np.float32),
            fps=np.float64(self.fps),
            keypoints=np.array(HALPE26),
            meta=np.array(json.dumps(self.meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> PoseSequence:
        with np.load(path, allow_pickle=False) as z:
            if tuple(z["keypoints"].tolist()) != HALPE26:
                raise ValueError("file is not in Halpe-26 layout")
            return cls(
                xy=z["xy"].astype(np.float64),
                scores=z["scores"].astype(np.float64),
                fps=float(z["fps"]),
                meta=json.loads(str(z["meta"])),
            )
