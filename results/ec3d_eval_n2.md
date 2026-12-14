# Per-mistake evaluation on EC3D (real people, labelled squat mistakes)

Data: EC3D (Zhao et al., *3D Pose Based Feedback for Physical Exercises*, ACCV 2022): 4 subjects, 132 squat reps, each performed correctly or with one instructed mistake. 3D poses were triangulated from 4 GoPros. Each rep is rendered through a virtual phone camera from the front, side and 45° (2 px 2D, 1 cm 3D, phone at 0.9 m keypoint noise), giving 396 clips.

**What this measures:** whether Onset's fixed rules catch real, labelled mistakes. **What it does not:** MediaPipe tracking on phone video. The keypoints here are cleaner than a live camera's. The rules were not tuned on this data; a check flags a rep when it shows amber or red in the app.

## Strict mode (app default)

Reps detected and scored: 390/396 (98%).

| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |
|---|---|---|---|---|---|---|---|
| Not low enough → Depth | side, diagonal | 120 (+4 not measured) | 100% | 60% | 70% | 0.75 | 0.88 |
| Knees inward → Knee tracking (2D) | front | 64 | 100% | 100% | 100% | 1.00 | 1.00 |
| Knees inward → Knee tracking (3D estimate) | side, diagonal | 128 | 100% | 100% | 100% | 1.00 | 1.00 |

Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):

| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |
|---|---|---|---|---|---|
| Not low enough → Depth | 76% | 57% | 73% | 0.65 | -16.61, -8.75, -5.52, -17.39 |
| Knees inward → Knee tracking (2D) | 100% | 100% | 100% | 1.00 | 0.94, 0.92, 0.99, 0.94 |
| Knees inward → Knee tracking (3D estimate) | 100% | 92% | 95% | 0.96 | 0.01, 0.05, 0.05, 0.05 |

Per subject (recall / specificity):

| check | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Not low enough → Depth | 100% / 100% | 100% / 95% | 100% / 0% | 100% / 90% |
| Knees inward → Knee tracking (2D) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Knees inward → Knee tracking (3D estimate) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |

Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):

| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |
|---|---|---|---|---|---|
| all mistakes | front | 0.73 | 0.63 | 49% | 76% |
| all mistakes | side | 0.69 | 0.59 | 69% | 49% |
| all mistakes | diagonal | 0.78 | 0.71 | 83% | 59% |
| mistakes Onset checks for | front | 0.88 | 0.71 | 67% | 76% |
| mistakes Onset checks for | side | 0.83 | 0.71 | 88% | 54% |
| mistakes Onset checks for | diagonal | 0.91 | 0.79 | 93% | 66% |

Flags on correctly performed reps (123 rep-views):

| check | flagged | of |
|---|---|---|
| balance | 1% | 82 |
| control | 28% | 123 |
| depth | 30% | 82 |
| even3d | 10% | 123 |
| heels | 0% | 82 |
| knees | 0% | 41 |
| knees3d | 0% | 82 |
| lockout | 6% | 82 |
| pelvis | 59% | 41 |
| shift | 24% | 41 |
| sync | 1% | 82 |
| tempo | 49% | 123 |
| torso | 18% | 82 |

Measurement accuracy against the 3D ground truth (deepest point of each rep, near-side thigh; torso = shoulders vs hips):

| measure | view | reps | mean abs error | 90th pct error | bias | below/above parallel agrees |
|---|---|---|---|---|---|---|
| Thigh angle (depth) | side | 130 | 2.8° | 5.5° | -2.6° | 98% |
| Thigh angle (depth) | diagonal | 129 | 7.3° | 10.0° | -7.2° | 84% |
| Torso lean | side | 130 | 0.4° | 0.8° | -0.3° | — |
| Torso lean | diagonal | 129 | 4.0° | 6.6° | +2.6° | — |

Camera view recognised correctly: 391/396.

## Relaxed mode

Reps detected and scored: 390/396 (98%).

| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |
|---|---|---|---|---|---|---|---|
| Not low enough → Depth | side, diagonal | 120 (+4 not measured) | 100% | 63% | 73% | 0.78 | 0.92 |
| Knees inward → Knee tracking (2D) | front | 64 | 100% | 100% | 100% | 1.00 | 1.00 |
| Knees inward → Knee tracking (3D estimate) | side, diagonal | 128 | 96% | 100% | 100% | 0.98 | 1.00 |

Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):

| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |
|---|---|---|---|---|---|
| Not low enough → Depth | 76% | 57% | 73% | 0.65 | -16.61, -8.75, -5.52, -17.39 |
| Knees inward → Knee tracking (2D) | 100% | 100% | 100% | 1.00 | 0.94, 0.92, 0.99, 0.94 |
| Knees inward → Knee tracking (3D estimate) | 100% | 92% | 95% | 0.96 | 0.01, 0.05, 0.05, 0.05 |

Per subject (recall / specificity):

| check | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Not low enough → Depth | 100% / 100% | 100% / 100% | 100% / 0% | 100% / 100% |
| Knees inward → Knee tracking (2D) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Knees inward → Knee tracking (3D estimate) | 83% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |

Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):

| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |
|---|---|---|---|---|---|
| all mistakes | front | 0.74 | 0.60 | 44% | 76% |
| all mistakes | side | 0.69 | 0.59 | 72% | 46% |
| all mistakes | diagonal | 0.75 | 0.66 | 81% | 51% |
| mistakes Onset checks for | front | 0.89 | 0.82 | 76% | 88% |
| mistakes Onset checks for | side | 0.81 | 0.70 | 88% | 51% |
| mistakes Onset checks for | diagonal | 0.87 | 0.76 | 88% | 63% |

Flags on correctly performed reps (123 rep-views):

| check | flagged | of |
|---|---|---|
| balance | 1% | 82 |
| control | 28% | 123 |
| depth | 27% | 82 |
| even3d | 3% | 123 |
| heels | 0% | 82 |
| knees | 0% | 41 |
| knees3d | 0% | 82 |
| lockout | 4% | 82 |
| pelvis | 49% | 41 |
| shift | 20% | 41 |
| sync | 0% | 82 |
| tempo | 44% | 123 |
| torso | 16% | 82 |

Camera view recognised correctly: 391/396.

Not covered:

- **Feet too wide.** Onset has no stance-width check.
- **Front bent.** Despite the name, these reps are *more upright* than the correct ones in the 3D data (median torso lean at the bottom 9° vs 29°, shins further forward). Onset's torso check looks for the opposite fault, too much forward lean, so no check targets this label.

Reference point, not a like-for-like comparison: the EC3D authors' GCN, trained on 3 subjects and tested on the 4th, reports 90–100% per-class accuracy for these squat mistakes (57% for front bent).
