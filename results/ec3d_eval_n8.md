# Per-mistake evaluation on EC3D (real people, labelled squat mistakes)

Data: EC3D (Zhao et al., *3D Pose Based Feedback for Physical Exercises*, ACCV 2022): 4 subjects, 132 squat reps, each performed correctly or with one instructed mistake. 3D poses were triangulated from 4 GoPros. Each rep is rendered through a virtual phone camera from the front, side and 45° (8 px 2D, 4 cm 3D, phone at 0.9 m keypoint noise), giving 396 clips.

**What this measures:** whether Onset's fixed rules catch real, labelled mistakes. **What it does not:** MediaPipe tracking on phone video. The keypoints here are cleaner than a live camera's. The rules were not tuned on this data; a check flags a rep when it shows amber or red in the app.

## Strict mode (app default)

Reps detected and scored: 349/396 (88%).

| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |
|---|---|---|---|---|---|---|---|
| Not low enough → Depth | side, diagonal | 110 (+14 not measured) | 100% | 62% | 72% | 0.76 | 0.89 |
| Knees inward → Knee tracking (2D) | front | 53 (+11 not measured) | 100% | 100% | 100% | 1.00 | 1.00 |
| Knees inward → Knee tracking (3D estimate) | side, diagonal | 118 (+10 not measured) | 95% | 85% | 91% | 0.90 | 0.96 |

Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):

| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |
|---|---|---|---|---|---|
| Not low enough → Depth | 74% | 56% | 74% | 0.63 | -17.20, -9.42, -3.81, -14.65 |
| Knees inward → Knee tracking (2D) | 100% | 100% | 100% | 1.00 | 0.90, 0.91, 0.93, 0.91 |
| Knees inward → Knee tracking (3D estimate) | 95% | 85% | 91% | 0.90 | 0.06, 0.06, 0.05, 0.06 |

Per subject (recall / specificity):

| check | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Not low enough → Depth | 100% / 100% | 100% / 94% | 100% / 0% | 100% / 100% |
| Knees inward → Knee tracking (2D) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Knees inward → Knee tracking (3D estimate) | 90% / 74% | 100% / 100% | 100% / 95% | 90% / 95% |

Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):

| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |
|---|---|---|---|---|---|
| all mistakes | front | 0.76 | 0.69 | 53% | 84% |
| all mistakes | side | 0.69 | 0.59 | 63% | 55% |
| all mistakes | diagonal | 0.81 | 0.62 | 60% | 64% |
| mistakes Onset checks for | front | 0.92 | 0.80 | 79% | 81% |
| mistakes Onset checks for | side | 0.85 | 0.71 | 69% | 73% |
| mistakes Onset checks for | diagonal | 0.94 | 0.75 | 76% | 75% |

Flags on correctly performed reps (113 rep-views):

| check | flagged | of |
|---|---|---|
| balance | 1% | 76 |
| control | 25% | 113 |
| depth | 28% | 76 |
| even3d | 92% | 113 |
| heels | 5% | 76 |
| knees | 0% | 37 |
| knees3d | 9% | 76 |
| lockout | 5% | 76 |
| pelvis | 62% | 37 |
| shift | 24% | 37 |
| sync | 8% | 76 |
| tempo | 26% | 113 |
| torso | 21% | 76 |

Measurement accuracy against the 3D ground truth (deepest point of each rep, near-side thigh; torso = shoulders vs hips):

| measure | view | reps | mean abs error | 90th pct error | bias | below/above parallel agrees |
|---|---|---|---|---|---|---|
| Thigh angle (depth) | side | 123 | 2.6° | 5.4° | -1.4° | 98% |
| Thigh angle (depth) | diagonal | 113 | 6.8° | 10.8° | -6.6° | 82% |
| Torso lean | side | 123 | 1.0° | 1.9° | +0.4° | — |
| Torso lean | diagonal | 113 | 4.3° | 7.5° | +3.8° | — |

Camera view recognised correctly: 395/396.

## Relaxed mode

Reps detected and scored: 349/396 (88%).

| mistake → check | views | reps | recall | precision | specificity (correct reps passed) | F1 | sub-score AUC |
|---|---|---|---|---|---|---|---|
| Not low enough → Depth | side, diagonal | 110 (+14 not measured) | 100% | 63% | 74% | 0.77 | 0.93 |
| Knees inward → Knee tracking (2D) | front | 53 (+11 not measured) | 100% | 100% | 100% | 1.00 | 1.00 |
| Knees inward → Knee tracking (3D estimate) | side, diagonal | 118 (+10 not measured) | 95% | 85% | 91% | 0.90 | 0.96 |

Same checks with the cut-off chosen on the other 3 people and tested on the 4th (leave-one-subject-out):

| mistake → check | recall | precision | specificity | F1 | cut-offs chosen (per held-out person) |
|---|---|---|---|---|---|
| Not low enough → Depth | 74% | 56% | 74% | 0.63 | -17.20, -9.42, -3.81, -14.65 |
| Knees inward → Knee tracking (2D) | 100% | 100% | 100% | 1.00 | 0.90, 0.91, 0.93, 0.91 |
| Knees inward → Knee tracking (3D estimate) | 95% | 85% | 91% | 0.90 | 0.06, 0.06, 0.05, 0.06 |

Per subject (recall / specificity):

| check | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Not low enough → Depth | 100% / 100% | 100% / 100% | 100% / 0% | 100% / 100% |
| Knees inward → Knee tracking (2D) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| Knees inward → Knee tracking (3D estimate) | 90% / 74% | 100% / 100% | 100% / 95% | 90% / 95% |

Whole-rep score, correct vs any mistake (threshold fitted on the other subjects):

| reps compared | view | AUC | LOSO balanced acc | sensitivity | specificity |
|---|---|---|---|---|---|
| all mistakes | front | 0.77 | 0.71 | 51% | 92% |
| all mistakes | side | 0.71 | 0.61 | 66% | 55% |
| all mistakes | diagonal | 0.77 | 0.67 | 71% | 64% |
| mistakes Onset checks for | front | 0.93 | 0.84 | 76% | 92% |
| mistakes Onset checks for | side | 0.84 | 0.75 | 82% | 68% |
| mistakes Onset checks for | diagonal | 0.90 | 0.79 | 92% | 67% |

Flags on correctly performed reps (113 rep-views):

| check | flagged | of |
|---|---|---|
| balance | 1% | 76 |
| control | 25% | 113 |
| depth | 26% | 76 |
| even3d | 88% | 113 |
| heels | 4% | 76 |
| knees | 0% | 37 |
| knees3d | 9% | 76 |
| lockout | 4% | 76 |
| pelvis | 51% | 37 |
| shift | 16% | 37 |
| sync | 5% | 76 |
| tempo | 24% | 113 |
| torso | 18% | 76 |

Camera view recognised correctly: 395/396.

Not covered:

- **Feet too wide.** Onset has no stance-width check.
- **Front bent.** Despite the name, these reps are *more upright* than the correct ones in the 3D data (median torso lean at the bottom 9° vs 29°, shins further forward). Onset's torso check looks for the opposite fault, too much forward lean, so no check targets this label.

Reference point, not a like-for-like comparison: the EC3D authors' GCN, trained on 3 subjects and tested on the 4th, reports 90–100% per-class accuracy for these squat mistakes (57% for front bent).
