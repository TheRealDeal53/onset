# Per-mistake evaluation on EC3D (real people, labelled squat mistakes)

Data: EC3D (Zhao et al., *3D Pose Based Feedback for Physical Exercises*, ACCV 2022): 4 subjects, 132 squat reps, each performed correctly or with one instructed mistake. 3D poses were triangulated from 4 GoPros. Each rep is rendered through a virtual phone camera from the front, side and 45° (5 px 2D, 2.5 cm 3D, phone at 0.9 m keypoint noise), giving 396 clips.

**What this measures:** whether Onset's fixed rules catch real, labelled mistakes. **What it does not:** MediaPipe tracking on phone video. The keypoints here are cleaner than a live camera's. The rules were not tuned on this data; a check flags a rep when it shows amber or red in the app.

## Strict mode (app default)

Reps detected and scored: 388/396 (98%).

| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |
|---|---|---|---|---|---|---|---|
| Not low enough → Depth | side, diagonal | 120 (+4 not measured) | 100% | 60% | 70% | 0.75 | 0.87 |
| Knees inward → Knee tracking (2D) | front | 64 | 100% | 100% | 100% | 1.00 | 1.00 |
| Knees inward → Knee tracking (3D estimate) | side, diagonal | 127 (+1 not measured) | 96% | 93% | 96% | 0.95 | 0.99 |

Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):

| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |
|---|---|---|---|---|---|
| Not low enough → Depth | 71% | 55% | 73% | 0.62 | -17.57, -14.03, -4.86, -15.76 |
| Knees inward → Knee tracking (2D) | 100% | 100% | 100% | 1.00 | 0.92, 0.91, 0.96, 0.92 |
| Knees inward → Knee tracking (3D estimate) | 93% | 91% | 95% | 0.92 | 0.03, 0.02, 0.02, 0.07 |

Per subject (recall / specificity):

| check | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Not low enough → Depth | 100% / 95% | 100% / 95% | 100% / 0% | 100% / 95% |
| Knees inward → Knee tracking (2D) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Knees inward → Knee tracking (3D estimate) | 92% / 85% | 100% / 100% | 100% / 100% | 90% / 100% |

Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):

| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |
|---|---|---|---|---|---|
| all mistakes | front | 0.78 | 0.73 | 64% | 83% |
| all mistakes | side | 0.70 | 0.63 | 73% | 54% |
| all mistakes | diagonal | 0.80 | 0.68 | 67% | 68% |
| mistakes Onset checks for | front | 0.94 | 0.88 | 90% | 85% |
| mistakes Onset checks for | side | 0.83 | 0.70 | 86% | 54% |
| mistakes Onset checks for | diagonal | 0.93 | 0.71 | 73% | 68% |

Flags on correctly performed reps (123 rep-views):

| check | flagged | of |
|---|---|---|
| balance | 1% | 82 |
| control | 23% | 123 |
| depth | 30% | 82 |
| even3d | 58% | 123 |
| heels | 1% | 82 |
| knees | 0% | 41 |
| knees3d | 4% | 82 |
| lockout | 5% | 82 |
| pelvis | 59% | 41 |
| shift | 27% | 41 |
| sync | 2% | 82 |
| tempo | 30% | 123 |
| torso | 23% | 82 |

Measurement accuracy against the 3D ground truth (deepest point of each rep, near-side thigh; torso = shoulders vs hips):

| measure | view | reps | mean abs error | 90th pct error | bias | below/above parallel agrees |
|---|---|---|---|---|---|---|
| Thigh angle (depth) | side | 129 | 2.5° | 5.5° | -2.1° | 98% |
| Thigh angle (depth) | diagonal | 128 | 7.2° | 10.4° | -7.0° | 83% |
| Torso lean | side | 129 | 0.6° | 1.2° | -0.0° | — |
| Torso lean | diagonal | 128 | 3.9° | 7.1° | +3.2° | — |

Camera view recognised correctly: 394/396.

## Relaxed mode

Reps detected and scored: 388/396 (98%).

| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |
|---|---|---|---|---|---|---|---|
| Not low enough → Depth | side, diagonal | 120 (+4 not measured) | 100% | 63% | 73% | 0.78 | 0.93 |
| Knees inward → Knee tracking (2D) | front | 64 | 100% | 100% | 100% | 1.00 | 1.00 |
| Knees inward → Knee tracking (3D estimate) | side, diagonal | 127 (+1 not measured) | 96% | 96% | 98% | 0.96 | 0.99 |

Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):

| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |
|---|---|---|---|---|---|
| Not low enough → Depth | 71% | 55% | 73% | 0.62 | -17.57, -14.03, -4.86, -15.76 |
| Knees inward → Knee tracking (2D) | 100% | 100% | 100% | 1.00 | 0.92, 0.91, 0.96, 0.92 |
| Knees inward → Knee tracking (3D estimate) | 93% | 91% | 95% | 0.92 | 0.03, 0.02, 0.02, 0.07 |

Per subject (recall / specificity):

| check | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Not low enough → Depth | 100% / 100% | 100% / 100% | 100% / 0% | 100% / 100% |
| Knees inward → Knee tracking (2D) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Knees inward → Knee tracking (3D estimate) | 92% / 90% | 100% / 100% | 100% / 100% | 90% / 100% |

Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):

| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |
|---|---|---|---|---|---|
| all mistakes | front | 0.79 | 0.77 | 69% | 85% |
| all mistakes | side | 0.69 | 0.62 | 70% | 54% |
| all mistakes | diagonal | 0.75 | 0.70 | 76% | 63% |
| mistakes Onset checks for | front | 0.95 | 0.89 | 90% | 88% |
| mistakes Onset checks for | side | 0.82 | 0.70 | 83% | 56% |
| mistakes Onset checks for | diagonal | 0.88 | 0.80 | 93% | 68% |

Flags on correctly performed reps (123 rep-views):

| check | flagged | of |
|---|---|---|
| balance | 1% | 82 |
| control | 23% | 123 |
| depth | 27% | 82 |
| even3d | 46% | 123 |
| heels | 1% | 82 |
| knees | 0% | 41 |
| knees3d | 2% | 82 |
| lockout | 4% | 82 |
| pelvis | 51% | 41 |
| shift | 22% | 41 |
| sync | 2% | 82 |
| tempo | 29% | 123 |
| torso | 17% | 82 |

Camera view recognised correctly: 394/396.

Not covered:

- **Feet too wide.** Onset has no stance-width check.
- **Front bent.** Despite the name, these reps are *more upright* than the correct ones in the 3D data (median torso lean at the bottom 9° vs 29°, shins further forward). Onset's torso check looks for the opposite fault, too much forward lean, so no check targets this label.

Reference point, not a like-for-like comparison: the EC3D authors' GCN, trained on 3 subjects and tested on the 4th, reports 90–100% per-class accuracy for these squat mistakes (57% for front bent).
