import numpy as np
import pytest

from onset.signal.clean import body_scale, fill_gaps, mask_and_fill, normalize
from onset.signal.filters import FILTERS, ONLINE, OneEuro, butter_zero_phase, kalman, one_euro
from onset.signal.metrics import accel, accel_error, jitter, lag_ms, rmse
from onset.synth import SquatSpec, make_set

FS = 30.0


@pytest.fixture
def noisy_sine():
    t = np.arange(0, 10, 1 / FS)
    truth = 60 * np.sin(2 * np.pi * 0.4 * t)
    rng = np.random.default_rng(0)
    return truth, truth + rng.normal(0, 3, t.size)


# --- clean ----------------------------------------------------------------


def test_fill_gaps_interpolates_short_interior_gaps_only():
    x = np.arange(20, dtype=float)
    x[3:5] = np.nan  # short interior gap
    x[8:16] = np.nan  # long gap
    x[0] = np.nan  # edge
    y = fill_gaps(x, max_gap=3)
    assert np.allclose(y[3:5], [3, 4])
    assert np.isnan(y[8:16]).all() and np.isnan(y[0])


def test_mask_and_fill_reports_fractions():
    seq, _ = make_set(SquatSpec(n_reps=2))
    clean, rep = mask_and_fill(seq, conf_thr=0.3)
    assert clean.xy.shape == seq.xy.shape
    assert np.all(rep.filled_frac <= rep.masked_frac + 1e-12)
    assert np.all((rep.missing_frac >= 0) & (rep.missing_frac <= 1))


def test_body_scale_is_proportional_to_image_scale():
    seq, _ = make_set(SquatSpec(n_reps=1), noise=None, height_px=500)
    seq2, _ = make_set(SquatSpec(n_reps=1), noise=None, height_px=1000)
    assert body_scale(seq2) / body_scale(seq) == pytest.approx(2.0, rel=1e-6)
    n1, n2 = normalize(seq), normalize(seq2)
    assert np.allclose(n1.xy, n2.xy, atol=1e-9, equal_nan=True)


# --- filters --------------------------------------------------------------


@pytest.mark.parametrize("name", [k for k in FILTERS if k != "none"])
def test_every_filter_reduces_jitter(name, noisy_sine):
    truth, noisy = noisy_sine
    out = FILTERS[name](noisy, FS)
    ratio = 0.75 if name in ONLINE else 0.3
    assert accel_error(out, truth, FS) < ratio * accel_error(noisy, truth, FS)
    if name in ONLINE:
        # Causal filters trade lag for smoothness; position error may rise but stays bounded.
        assert rmse(out, truth) < 2.0 * rmse(noisy, truth)
    else:
        assert rmse(out, truth) < 0.6 * rmse(noisy, truth)


def test_zero_phase_has_no_lag_causal_filters_do(noisy_sine):
    truth, noisy = noisy_sine
    assert abs(lag_ms(butter_zero_phase(noisy, FS, 3.0), truth, FS)) < 5
    for name in ONLINE - {"none"}:
        assert lag_ms(FILTERS[name](noisy, FS), truth, FS) > 0, name


def test_filters_keep_long_gaps_missing():
    x = np.sin(np.arange(300) / 10)
    x[100:150] = np.nan
    for name, fn in FILTERS.items():
        out = fn(x, FS)
        assert np.isnan(out[110:140]).all(), name
        assert np.isfinite(out[160:290]).all(), name


def test_one_euro_stateful_matches_batch(noisy_sine):
    _, noisy = noisy_sine
    f = OneEuro(fs=FS)
    stepped = np.array([f.step(np.array(v)) for v in noisy])
    assert np.allclose(stepped, one_euro(noisy, FS))


def test_filters_work_on_keypoint_arrays():
    seq, _ = make_set(SquatSpec(n_reps=1))
    xy, _ = mask_and_fill(seq)
    for fn in FILTERS.values():
        assert fn(xy.xy, FS).shape == seq.xy.shape


def test_kalman_converges_on_constant():
    x = np.full(200, 5.0) + np.random.default_rng(1).normal(0, 1, 200)
    assert abs(kalman(x, FS, q=1.0, r=1.0)[-50:].mean() - 5.0) < 0.3


# --- metrics --------------------------------------------------------------


def test_lag_recovers_known_shift(noisy_sine):
    truth, _ = noisy_sine
    shifted = np.roll(truth, 3)  # 3 frames late
    assert lag_ms(shifted[10:], truth[10:], FS) == pytest.approx(100.0, abs=5)


def test_accel_of_line_is_zero():
    x = 2.0 * np.arange(50)
    assert np.allclose(accel(x, FS), 0)
    assert jitter(x, FS) == pytest.approx(0)
