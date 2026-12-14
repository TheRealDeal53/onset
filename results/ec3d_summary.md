# EC3D evaluation: summary (2026-12-13)

**Data.** EC3D (Zhao et al., *3D Pose Based Feedback for Physical Exercises*, ACCV 2022) has 4
people and 132 squat reps. Each rep was performed correctly or with one instructed mistake: feet
too wide, knees inward, not low enough, or front bent. The 3D poses were triangulated from 4
GoPros (OpenPose BODY_25).

**Method.** Each rep is rendered through a virtual phone camera from the front, side and 45°, as
MediaPipe-style 2D + 3D landmarks with added noise. That gives 396 clips per run. The clips go
through the unmodified live engine in strict mode, the app's default. A check "flags" a rep when
it would show amber or red in the app.

**What this proves.** Onset's rules catch real, labelled human mistakes and measure angles close
to 3D ground truth, across camera angles and noise levels.

**What it does not prove.** It says nothing about MediaPipe tracking on real phone video, because
the keypoints come from triangulated poses. That needs a video dataset (Fitness-7, pending).

Set-level alerts (2-rep persistence rule) and keypoint filtering: [ec3d_sets.md](ec3d_sets.md).

Full tables: [n2](ec3d_eval_n2.md) · [n5](ec3d_eval_n5.md) · [n8](ec3d_eval_n8.md) ·
[n5, phone at hip height](ec3d_eval_n5_hip.md).

## Headline: 5 px 2D jitter, 2.5 cm 3D jitter (5 cm in depth), phone at 0.9 m

| | result |
|---|---|
| Reps detected and scored | 388 / 396 (98%) |
| **Knees inward**, front view, fixed rule | recall 100%, precision 100%, every person |
| **Knees inward**, side / 45° (3D estimate), cut-off chosen on 3 people and tested on the 4th | recall 93%, precision 91%, specificity 95% |
| **Not low enough** (depth), side / 45° | recall 100%; specificity 95% for 3 of 4 people (see the caveat below) |
| **Depth angle vs 3D ground truth**, side view | 2.5° mean error; below/above-parallel call agrees on 98% of reps |
| **Torso lean vs 3D ground truth**, side view | 0.6° mean error |
| Correct vs mistake reps (mistakes Onset checks for), whole-rep score | AUC 0.83 side, 0.93 at 45°, 0.94 front |

**With the phone at hip height** (same noise):
- depth error drops to 1.2° side-on (99% parallel agreement);
- at 45° it drops to 2.9° (96%).

At 0.9 m it is 7.2° at 45°. The app now tells users to put the phone at hip height.

**Noise sweep** (2 / 5 / 8 px):
- the front-view knee check stays at 100 / 100 / 100% recall and precision;
- depth recall stays at 100%;
- side-view depth error stays at 2.5–2.8°;
- at 8 px, 12% of reps are declined as too noisy to score, by design.

## Caveats

- **Depth "false alarms" are a standards difference.** Onset requires the thigh to reach
  parallel. One subject's "correct" reps stop about 16° above parallel, and Onset flags them by
  design. For the other three people, specificity is 90–100% across noise levels.
- **Not covered:**
  - *Feet too wide:* Onset has no stance-width check.
  - *Front bent:* in the 3D data these reps are *more upright* than correct ones (torso 9° vs
    29°), so Onset's forward-lean check targets a different fault.
  - The whole-rep AUC over *all* mistakes (0.70–0.80) includes these two labels.
- **Flags on correct reps from Onset's own standards,** which EC3D doesn't label:
  - tempo (≥ 0.9 s descent): 48%;
  - pause at the bottom: 25%;
  - level hips: 59%.
  - Level hips is the one to watch. EC3D has no hip-tilt label, so this can't be validated here.
- **Reference point, not like-for-like:** the EC3D authors' trained GCN reports 90–100%
  per-class accuracy on one held-out subject, but it learned EC3D's own label definitions.

## Changes made after seeing this data

Every change, so the numbers can be judged.

**Conversion fixes** (the converter was wrong, not Onset):
1. **Torso orientation.** EC3D rotates every frame so the torso points the same way, which erased
   torso lean (5° in every rep). It is recovered by re-planting the feet each frame (Kabsch) and
   levelling the ground plane.
2. **Mirroring.** The released poses are a mirror image (toes pointed backwards in all 132
   sequences), so one axis is flipped.

**Engine fixes:** real bugs, which also affect live camera use.

3. **Balance at 45°.** The check compared the shoulders with *one* foot, so the foot's sideways
   offset leaked into the reading. It now uses the midpoint of both feet. Flags on correct reps
   went from 48% to 1%.
4. **Hip tilt.** The 90th percentile of an unsigned, noisy per-frame angle measured keypoint
   jitter, not tilt. It is now the signed median over the bottom of the rep. Flags on correct reps
   were 100%, now 59–62% at every noise level.
5. **3D knee tracking.** It changed from the 90th percentile to the signed median over the bottom
   half of the rep. Its cut-off is now 0.05, chosen with leave-one-subject-out on this data: it
   was 0.01–0.07 in every fold, at every noise level. The reported number is the held-out one.
6. **Depth at 45°.** It now uses the hip and knee midpoints, so the knees' sideways spread cancels
   (error 10.6° → 7.8°). The 45° correction factor now comes from the 3D hip line when available
   (7.8° → 7.2°). The rest is perspective from a phone above hip height, hence the new setup tip.

Unchanged on purpose: the parallel depth standard, the front-view knee rule, tempo, and all other
thresholds.
