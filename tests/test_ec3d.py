"""EC3D converter: safe loading and undoing the dataset's per-frame torso alignment."""

import io
import os
import pickle

import numpy as np
import pytest

from onset.datasets import ec3d


class _Evil:
    def __reduce__(self):  # would run a shell command on a plain pickle.load
        return (os.system, ("echo pwned",))


def test_loader_refuses_anything_but_numpy_arrays():
    blob = pickle.dumps({"labels": _Evil(), "poses": np.zeros(1)})
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        ec3d._NumpyOnly(io.BytesIO(blob)).load()


def test_loader_accepts_plain_arrays():
    labels = np.array([["SQUAT", "A", "1", "1", "0"]])
    blob = pickle.dumps({"labels": labels, "poses": np.ones((1, 3, 25))})
    d = ec3d._NumpyOnly(io.BytesIO(blob)).load()
    assert d["poses"].shape == (1, 3, 25)


def _rot(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def test_kabsch_recovers_a_rotation():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(3, 8))
    pts -= pts.mean(axis=1, keepdims=True)
    r = _rot(1, 25) @ _rot(2, -40)
    assert np.allclose(ec3d._kabsch(pts, r @ pts), r, atol=1e-9)


def test_to_world_restores_torso_lean_from_planted_feet():
    """A body leaning 30° forward, then re-rotated per frame to keep the torso upright (what
    EC3D's preprocessing does), comes back leaning 30° once the feet are re-planted."""
    base = np.zeros((3, 25))
    feet = {11: (0, -0.1, 0.08), 14: (0, 0.1, 0.08), 19: (0.15, 0.1, 0), 20: (0.13, 0.15, 0),
            21: (-0.05, 0.1, 0), 22: (0.15, -0.1, 0), 23: (0.13, -0.15, 0), 24: (-0.05, -0.1, 0)}
    for j, p in feet.items():
        base[:, j] = p
    base[:, 8] = (0, 0, 0.9)  # mid-hip
    base[:, 1] = (0, 0, 1.4)  # neck
    leaning = base.copy()
    lean = _rot(1, 30)  # tilt the torso forward about the hip
    leaning[:, 1] = lean @ (base[:, 1] - base[:, 8]) + base[:, 8]
    # per-frame "uniform" alignment: rotate the whole frame so the torso is vertical again
    aligned = lean.T @ (leaning - leaning[:, [8]])
    seq = np.stack([base - base[:, [8]], aligned])
    out, err = ec3d.to_world(seq)
    t = out[1][:, 1] - out[1][:, 8]
    got = np.degrees(np.arctan2(np.hypot(t[0], t[1]), t[2]))
    assert got == pytest.approx(30, abs=0.5)
    assert err < 1e-6
