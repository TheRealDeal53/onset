"""Learned squat model: feature invariances and export fidelity (no dataset needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from onset.ml.export import layers_of, np_logits  # noqa: E402
from onset.ml.features import PAIRS, rep_features  # noqa: E402
from onset.ml.tcn import TCN  # noqa: E402
from onset.ml.train import ece, fit_temperature, macro_f1  # noqa: E402


def _rep(rng: np.random.Generator, T: int = 60) -> np.ndarray:
    """A crude side-view squat in pixels, facing +x (toes ahead of heels)."""
    t = np.linspace(0, 1, T)
    d = np.sin(np.pi * t)[:, None]
    base = np.array([[0, -170], [0, -140], [2, -140], [-10, -90], [-8, -90], [15, -45], [17, -45],
                     [0, 0], [2, 0], [-8, 2], [-6, 2], [20, 2], [22, 2]], dtype=float)
    xy = np.repeat(base[None], T, 0)
    xy[:, :5, 1] += 40 * d  # upper body drops
    xy[:, 3:5, 0] -= 30 * d  # hips back
    return xy + np.array([640, 600]) + rng.normal(0, 0.5, xy.shape)


def test_features_ignore_position_size_and_facing() -> None:
    xy = _rep(np.random.default_rng(0))
    f = rep_features(xy)
    assert f.shape == (26, 48)
    moved = rep_features(xy * 1.7 + np.array([200, -50]))
    assert np.abs(moved - f).max() < 1e-4
    mirrored = xy.copy()
    mirrored[..., 0] = 1280 - mirrored[..., 0]
    for a, b in PAIRS:
        mirrored[:, [a, b]] = mirrored[:, [b, a]]
    assert np.abs(rep_features(mirrored) - f).max() < 1e-4


@pytest.mark.parametrize("in_ch", [26, 52])
def test_folded_int8_export_matches_pytorch(in_ch: int) -> None:
    torch.manual_seed(0)
    m = TCN(in_ch=in_ch, ch=32)
    for bn in [mod for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm1d)]:
        bn.running_mean.uniform_(-0.2, 0.2)
        bn.running_var.uniform_(0.5, 2.0)
    m.eval()
    x = np.random.default_rng(1).normal(0, 0.5, (in_ch, 48)).astype(np.float32)
    with torch.no_grad():
        z = m(torch.tensor(x[None]))[0].numpy()
    zq = np_logits(layers_of(m), x.astype(np.float64), vel=True)
    assert np.abs(zq - z).max() < 0.05 * max(1.0, float(np.abs(z).max()))


def test_metrics() -> None:
    y = np.array([0, 0, 1, 1, 2])
    assert macro_f1(y, y, [0, 1, 2]) == 1.0
    z = np.eye(3)[y] * 4.0
    assert fit_temperature(z, y) < 1.0  # perfectly separated -> sharpen
    p = np.eye(3)[y] * 0.9 + 0.05
    assert ece(p, y) == pytest.approx(0.05, abs=1e-9)  # confidence 0.95, all correct
