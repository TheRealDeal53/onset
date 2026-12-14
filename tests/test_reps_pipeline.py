import json
from pathlib import Path

import numpy as np
import pytest

from onset.cli import main
from onset.pipeline import analyze, reps_of
from onset.pose.angles import compute_angles
from onset.pose.schema import KP
from onset.pose.sequence import PoseSequence
from onset.reps.evaluate import score_reps
from onset.reps.segment import OnlineRepDetector, Rep, ThresholdCounter, depth_signal, segment_reps
from onset.synth import NoiseSpec, SquatSpec, make_set

FIX = Path(__file__).parent / "fixtures"


# --- segmentation ---------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_segment_reps_matches_truth(seed):
    seq, tr = make_set(SquatSpec(n_reps=7, seed=seed), NoiseSpec(seed=seed))
    reps = reps_of(analyze(seq))
    s = score_reps(reps, tr.rep_start, tr.rep_bottom, tr.rep_end, seq.fps)
    assert s.f1 == 1.0
    assert s.start_mae_ms < 150 and s.end_mae_ms < 150


def test_phases_are_consistent():
    seq, _ = make_set(SquatSpec(n_reps=3), noise=None)
    reps = segment_reps(compute_angles(seq.xy)["right knee"], seq.fps)
    for r in reps:
        assert r.start < r.bottom < r.end
        assert r.ecc_s > 0 and r.con_s > 0 and r.pause_s >= 0


def test_partial_rep_is_flagged():
    fs = 30.0
    t = np.arange(0, 12, 1 / fs)
    x = np.zeros_like(t)
    for c, depth in ((2, 110), (5, 110), (8, 45), (11 - 0.5, 110)):
        x += depth * np.exp(-((t - c) ** 2) / (2 * 0.35**2))
    reps = segment_reps(x, fs)
    assert len(reps) == 4
    assert [r.partial for r in reps] == [False, False, True, False]


def test_threshold_counter_misses_shallow_squats_onset_does_not():
    seq, tr = make_set(SquatSpec(n_reps=6, depth_deg=75), NoiseSpec())
    knee = compute_angles(seq.xy, ("right knee",))["right knee"]
    assert len(ThresholdCounter().run(knee, seq.fps)) < 6
    assert len(reps_of(analyze(seq))) == 6


def test_online_detector_counts_reps_causally():
    seq, _ = make_set(SquatSpec(n_reps=6), noise=None)
    d = depth_signal(compute_angles(seq.xy))
    det = OnlineRepDetector(fs=seq.fps)
    emitted = [(i, det.step(v)) for i, v in enumerate(d)]
    reps = [(i, r) for i, r in emitted if r is not None]
    assert len(reps) == 6
    assert all(r.end == i for i, r in reps)  # emitted on the frame the rep ends


def test_score_reps_handles_misses_and_extras():
    true = (np.array([0, 100]), np.array([50, 150]), np.array([90, 190]))
    pred = [Rep(0, 52, 92, 100, 1, 0, 1), Rep(300, 320, 340, 100, 1, 0, 1)]
    s = score_reps(pred, *true, fs=30.0)
    assert s.tp == 1 and s.precision == 0.5 and s.recall == 0.5
    assert s.start_mae_ms == pytest.approx(0.0)
    assert s.end_mae_ms == pytest.approx(2 / 30 * 1000)


# --- pipeline -------------------------------------------------------------


def test_fixture_side_view_report():
    rep = analyze(PoseSequence.load(FIX / "squat_side_8reps.npz"))
    assert rep.view == "side" and rep.facing == "right" and rep.n_reps == 8
    assert any("occluded" in w for w in rep.warnings)
    m = rep.reps[0]
    assert m.reliable and m.peak_knee_flexion_deg == pytest.approx(115, abs=6)
    assert "knee_valgus" in m.withheld and "lumbar_flexion" in m.withheld
    assert m.knee_flexion_asymmetry_deg is None
    json.loads(rep.to_json(include_angles=True))  # strict JSON, no NaN


def test_fixture_oblique_left_fatigue():
    rep = analyze(PoseSequence.load(FIX / "squat_oblique_left_fatigue_6reps.npz"))
    assert rep.view == "oblique" and rep.facing == "left" and rep.n_reps == 6
    first, last = rep.reps[0], rep.reps[-1]
    assert last.peak_knee_flexion_deg < first.peak_knee_flexion_deg - 15
    assert last.max_trunk_lean_deg > first.max_trunk_lean_deg
    assert last.heel_lift_deg > first.heel_lift_deg + 4
    assert first.knee_flexion_asymmetry_deg is not None


def test_low_confidence_rep_is_withheld_with_reason():
    seq, tr = make_set(SquatSpec(n_reps=4), NoiseSpec())
    scores = seq.scores.copy()
    a, b = tr.rep_start[2], tr.rep_end[2]
    scores[a : b + 1, KP["RAnkle"]] = 0.05  # occluded, e.g. by a plate
    rep = analyze(PoseSequence(seq.xy, scores, seq.fps))
    third = rep.reps[2]
    assert not third.reliable and third.peak_knee_flexion_deg is None
    assert "RAnkle" in third.withheld["all"]
    assert rep.reps[1].reliable


# --- CLI ------------------------------------------------------------------


def test_cli_synth_then_analyze(tmp_path, capsys):
    f = tmp_path / "set.npz"
    main(["synth", str(f), "--reps", "5"])
    main(["analyze", str(f), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "reps: 5" in out
    report = json.loads((tmp_path / "out" / "set.report.json").read_text())
    assert report["n_reps"] == 5 and "right knee" in report["angles"]


# --- front view -----------------------------------------------------------


def test_front_view_withholds_sagittal_and_detects_knees_in():
    from onset.synth import make_front_set

    seq, tr = make_front_set(SquatSpec(n_reps=6, seed=3), NoiseSpec(seed=4),
                             valgus_in=0.07, valgus_reps_from=3)
    rep = analyze(seq)
    assert rep.view == "front" and rep.n_reps == 6
    good, bad = rep.reps[0], rep.reps[4]
    assert good.peak_knee_flexion_deg is None and "trunk_lean" in good.withheld
    assert good.knee_ankle_ratio > 0.9 and bad.knee_ankle_ratio < 0.6
    assert bad.knee_in_left_frac > 0.05 and bad.knee_in_right_frac > 0.05
    assert abs(good.hip_shift_frac) < 0.02


def test_front_view_hip_shift_is_not_mistaken_for_valgus():
    from onset.synth import make_front_set

    seq, _ = make_front_set(SquatSpec(n_reps=4, seed=5), NoiseSpec(seed=6), hip_shift=0.05)
    rep = analyze(seq)
    m = rep.reps[1]
    assert m.hip_shift_frac == pytest.approx(0.05, abs=0.015)
    assert m.knee_ankle_ratio > 0.9
