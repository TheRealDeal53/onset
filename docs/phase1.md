# Phase 1: 2D pipeline. Plan, risks, success criteria

## Plan
1. One keypoint schema, Halpe-26, because it has heel and toe points (needed for ankle angle
   and heel lift). MediaPipe's 33 landmarks map into it, and points it lacks stay missing,
   never guessed.
2. Lifter tracking: start with the largest confident person, then stay with whoever is
   nearest the last frame's lifter, so spotters and passers-by are ignored.
3. Clean signals:
   - drop keypoints below 0.3 confidence
   - fill gaps up to 0.25 s and leave longer gaps missing
   - normalize by body size
   - smooth: zero-phase filtering offline, causal filtering live
4. Angles with Sports2D's definitions, checked against an independent geometry generator.
5. Rep segmentation:
   - smooth a depth signal (knee + hip flexion, weighted by keypoint confidence)
   - find its peaks with prominence that adapts to the lifter's depth
   - set rep start and end where movement stops (speed falls near zero)
   - compare against a fixed-threshold counter and a causal online detector
6. Per-rep kinematics, each one withheld with its reason when tracking or camera view cannot
   support it.

## Risks and mitigations
| Risk | Mitigation | Measured? |
|---|---|---|
| Far leg hidden in side view | Use the better-tracked leg; withhold asymmetry and valgus | yes (pipeline tests) |
| Pose jitter makes fake "changes" | Smoothing + per-metric noise floor (results/floor.md) | yes, synthetic |
| Live filters lag | Lag measured per filter; live tempo not reported | yes (filters.md, reps.md) |
| Synthetic noise is gentler than real tracking (no plate occlusion of the knee, no partial L/R swaps) | Real-video table (`make table-pose`) once a dataset is approved | **not yet** |
| Camera tilt changes the absolute segment angles | Heel lift measured against the lifter's own standing frames | partly |
| Pose model weights' training-data licenses | Listed in THIRD_PARTY.md | yes |

## Success criteria
- [x] Angles match independent geometry to < 1e-6°, whichever way the lifter faces.
- [x] Rep F1 ≥ 0.99 and boundary error < 100 ms (offline) in every synthetic stress condition.
- [x] Every per-rep metric either has a value or a stated reason why not.
- [x] Both pose backends run end to end on a real image (`pytest -m slow`).
- [ ] Knee/hip angle RMSE vs. marker mocap on real squats, held-out subjects (needs OpenCap data).
- [ ] RTMPose vs. MediaPipe accuracy and FPS table on real squat clips (`make table-pose`).
