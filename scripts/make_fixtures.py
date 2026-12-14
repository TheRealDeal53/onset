"""Regenerate the anonymized keypoint fixtures in tests/fixtures (synthetic, no video)."""

from pathlib import Path

from onset.synth import NoiseSpec, SquatSpec, make_set

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    seq, _ = make_set(SquatSpec(n_reps=8, seed=7), NoiseSpec(seed=8))
    seq.save(OUT / "squat_side_8reps.npz")
    seq, _ = make_set(SquatSpec(n_reps=6, seed=9, fatigue_from=3, depth_loss_deg=25,
                                lean_gain_deg=12, heel_lift_deg=8), NoiseSpec(seed=10),
                      view_deg=45, facing_left=True)
    seq.save(OUT / "squat_oblique_left_fatigue_6reps.npz")
    print("fixtures written to", OUT)
