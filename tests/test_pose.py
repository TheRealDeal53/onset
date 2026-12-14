import numpy as np
import pytest

from onset.pose.angles import ANGLES, compute_angles, facing_sign
from onset.pose.backends import Detection
from onset.pose.extract import select_subject
from onset.pose.schema import KP, N_KP, complete_midpoints, mediapipe_to_halpe
from onset.pose.sequence import PoseSequence
from onset.synth import SquatSpec, make_set


def _pose(**pts: tuple[float, float]) -> np.ndarray:
    xy = np.full((1, N_KP, 2), np.nan)
    for k, v in pts.items():
        xy[0, KP[k]] = v
    return xy


# --- schema ---------------------------------------------------------------


def test_midpoints_filled_and_score_is_min_of_parents():
    xy = np.full((N_KP, 2), np.nan)
    sc = np.zeros(N_KP)
    xy[KP["LHip"]], xy[KP["RHip"]] = (0, 0), (10, 4)
    sc[KP["LHip"]], sc[KP["RHip"]] = 0.9, 0.4
    out, s = complete_midpoints(xy, sc)
    assert np.allclose(out[KP["Hip"]], (5, 2))
    assert s[KP["Hip"]] == pytest.approx(0.4)


def test_mediapipe_mapping_leaves_unknowns_missing():
    lm = np.arange(66, dtype=float).reshape(33, 2)
    xy, sc = mediapipe_to_halpe(lm, np.ones(33))
    assert np.allclose(xy[KP["RHeel"]], lm[30])
    assert np.allclose(xy[KP["LBigToe"]], lm[31])
    assert np.isnan(xy[KP["Head"]]).all() and sc[KP["Head"]] == 0
    assert np.isnan(xy[KP["RSmallToe"]]).all()


# --- sequence -------------------------------------------------------------


def test_sequence_roundtrip(tmp_path):
    seq, _ = make_set(SquatSpec(n_reps=1))
    p = tmp_path / "s.npz"
    seq.save(p)
    back = PoseSequence.load(p)
    assert back.fps == seq.fps and back.n_frames == seq.n_frames
    assert np.allclose(back.xy, seq.xy, atol=1e-3, equal_nan=True)


def test_sequence_validates_shapes():
    with pytest.raises(ValueError):
        PoseSequence(np.zeros((5, 17, 2)), np.zeros((5, 17)), 30.0)


# --- angles (Sports2D conventions) ----------------------------------------


def test_standing_pose_zero_positions():
    # Facing right (toe +x of heel), upright, image y down.
    xy = _pose(Neck=(0, -50), Hip=(0, 0), RHip=(0, 0), RKnee=(0, 45), RAnkle=(0, 90),
               RHeel=(-5, 95), RBigToe=(15, 95))
    a = compute_angles(xy)
    assert a["right knee"][0] == pytest.approx(0, abs=1e-9)
    assert a["right hip"][0] == pytest.approx(0, abs=1e-9)
    assert a["right ankle"][0] == pytest.approx(0, abs=1e-9)
    assert a["trunk"][0] == pytest.approx(90)
    assert a["right thigh"][0] == pytest.approx(-90)
    assert a["right foot"][0] == pytest.approx(0, abs=1e-9)


def test_right_angle_knee_is_90_flexion():
    xy = _pose(RHip=(-45, 45), RKnee=(0, 45), RAnkle=(0, 90), RHeel=(-5, 95), RBigToe=(15, 95))
    assert compute_angles(xy, ("right knee",))["right knee"][0] == pytest.approx(90)


@pytest.mark.parametrize("facing_left", [False, True])
def test_angles_match_independent_synthetic_geometry(facing_left):
    """The generator builds poses from joint angles with its own geometry code;
    the angle module must recover them exactly, whichever way the lifter faces."""
    _, tr = make_set(SquatSpec(n_reps=3, heel_lift_deg=0.0), noise=None, facing_left=facing_left)
    a = compute_angles(tr.clean.xy)
    assert np.abs(a["right knee"] - tr.knee).max() < 1e-6
    assert np.abs(a["right hip"] - tr.hip).max() < 1e-6
    assert np.abs(a["right ankle"] - tr.ankle).max() < 1e-6
    assert np.abs((90 - a["trunk"]) - tr.lean).max() < 1e-6


def test_heel_lift_reduces_dorsiflexion_by_lift_angle():
    _, tr = make_set(SquatSpec(n_reps=4, fatigue_from=0, heel_lift_deg=10.0), noise=None)
    a = compute_angles(tr.clean.xy)
    assert np.abs(a["right ankle"] - tr.ankle).max() < 1e-6


def test_facing_detection_and_nan_propagation():
    _, tr = make_set(SquatSpec(n_reps=1), noise=None, facing_left=True)
    assert facing_sign(tr.clean.xy) == -1.0
    xy = tr.clean.xy.copy()
    xy[3, KP["RKnee"]] = np.nan
    a = compute_angles(xy)
    assert np.isnan(a["right knee"][3]) and np.isfinite(a["right knee"][4])


def test_all_angles_wrapped():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 500, (200, N_KP, 2))
    for name, v in compute_angles(xy).items():
        assert np.all((v >= -180) & (v < 180)), name
    assert set(ANGLES) >= {"right knee", "left hip", "trunk"}


# --- subject selection ----------------------------------------------------


def _det(cx: float, size: float) -> Detection:
    xy = np.full((N_KP, 2), np.nan)
    xy[:5] = [[cx - size, 0], [cx + size, 0], [cx, size], [cx, -size], [cx, 0]]
    sc = np.zeros(N_KP)
    sc[:5] = 0.9
    return Detection(xy, sc)


def test_select_subject_prefers_biggest_then_tracks():
    dets = [_det(0, 10), _det(300, 50)]
    assert select_subject(dets, None) == 1
    # Once tracking the small person, a bigger one elsewhere does not steal it.
    assert select_subject(dets, np.array([2.0, 0.0])) == 0
    assert select_subject([], None) is None


def test_export_label_spec_parsing():
    from onset.export import parse_labels

    assert parse_labels("1:depth;3:depth, torso") == {"1": ["depth"], "3": ["depth", "torso"]}
    assert parse_labels(None) == {}


def test_fitness7_label_parsing():
    from onset.datasets.fitness7 import parse_label

    lab = parse_label("Subject-wise/Subject 7/Squat/Bad/Side/VID_001.mp4")
    assert lab is not None
    assert (lab.subject, lab.exercise, lab.quality, lab.view) == ("S07", "squat", "bad", "side")
    lab = parse_label("Exercise-wise/Push-up/Good/Diagonal/S12_pushup.mp4")
    assert lab is not None
    assert (lab.subject, lab.exercise, lab.quality) == ("S12", "pushup", "good")
    assert lab.view == "diagonal"
    assert parse_label("Subject 3/Bicep Curl/Good/Front/a.mp4") is None  # not coached
    assert parse_label("Subject 3/Squat/Front/a.mp4") is None  # no quality label: skip, don't guess
