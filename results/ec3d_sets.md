# EC3D: alerts across sets, and keypoint filtering

Sets are built by running one person's labelled reps back to back (2.5 s standing between reps), rendered with 5 px 2D / 2.5 cm 3D noise. Strict mode.

## Alerts: persistence rule

Good sets: 12 (each person's ~10 correct reps in recorded order, × 3 camera angles). Breakdown sets: 48 (5 correct reps, then up to 5 reps of one labelled mistake; 4 people × 3 angles × 4 mistakes).

| alert when a change lasts | false alerts per good set | good sets with any alert | breakdowns alerted | reps into breakdown when alerted | breakdown sets with an alert before the breakdown |
|---|---|---|---|---|---|
| first deviating rep | 1.08 | 8/12 | 45/48 (94%) | 1.3 | 8/48 |
| 2 consecutive reps (app) | 0.08 | 1/12 | 41/48 (85%) | 2.3 | 4/48 |

False alerts on good sets, by type:

- first deviating rep: Slowing down ×4, Load shifting toward the hips ×3, Depth dropping ×2, Movement pattern changed ×2, Load shifting toward hips and lower back ×2
- 2 consecutive reps: Load shifting toward the hips ×1

Breakdowns alerted, by mistake (2-rep rule / first rep):

- knees_in: 12/12 / 12/12
- shallow: 12/12 / 12/12
- front_bent: 9/12 / 11/12
- feet_wide: 8/12 / 10/12

## Keypoint filtering (side view, knee angle)

132 reps. Error = knee angle from noisy keypoints minus the same angle from the noise-free rendering.

| | RMS error vs noise-free |
|---|---|
| raw keypoints | 4.19° |
| One Euro filtered (live settings) | 3.03° |

Jitter reduced 28%. Added lag: median 9 ms (best-matching time shift per rep).
