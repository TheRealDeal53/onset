# Learned model vs rules: squat faults on people never seen in training (EC3D)

4 people, 132 reps, 5 classes (correct, feet_wide, knees_in, shallow, front_bent). **Nested leave-one-subject-out:** each person is held out in turn; the model's setting, its calibration temperature and its abstention cut-off are all chosen by an inner leave-one-out over the other 3 people only. Training renders each rep 40× through a random virtual phone camera (angle −90°…90°, height 0.4–1.3 m, distance 2.2–4 m, 1–8 px noise, tracking glitches); testing uses the held-out person's fixed front / side / 45° clips, the same clips the rule engine was scored on. Seeds [0, 1, 2] (± is the spread across seeds; the ensemble averages them). Run time 25 min on an Apple M4 GPU (MPS).

- **Rules:** the hand-written engine in the app (fixed thresholds). It only knows 3 of the 5 classes.
- **TCN, general:** temporal convolutional network over the rep's 2D keypoint sequence.
- **TCN, personal:** the same network, also given the mean of 2 of the lifter's own good reps from the same camera (the app's 2-rep calibration step). The reference reps are never the rep being scored.

The 3-class column compares like with like: reps that are correct, knees-in or shallow.

| test clips | model | macro-F1, 5 classes | macro-F1, 3 rule classes | accuracy |
|---|---|---|---|---|
| 5 px / phone at 0.9 m | rules | 0.33 | 0.67 | 0.44 |
| 5 px / phone at 0.9 m | TCN general, one seed | 0.66 ± 0.01 | 0.65 | 0.65 |
| 5 px / phone at 0.9 m | **TCN general, 3-seed ensemble** | **0.67** | 0.66 | 0.66 |
| 5 px / phone at 0.9 m | TCN personal, one seed | 0.80 ± 0.01 | 0.75 | 0.80 |
| 5 px / phone at 0.9 m | **TCN personal, 3-seed ensemble** | **0.81** | 0.74 | 0.80 |
| 8 px / phone at 0.9 m | rules | 0.29 | 0.61 | 0.41 |
| 8 px / phone at 0.9 m | TCN general, one seed | 0.66 ± 0.01 | 0.64 | 0.65 |
| 8 px / phone at 0.9 m | **TCN general, 3-seed ensemble** | **0.67** | 0.65 | 0.66 |
| 8 px / phone at 0.9 m | TCN personal, one seed | 0.81 ± 0.01 | 0.75 | 0.80 |
| 8 px / phone at 0.9 m | **TCN personal, 3-seed ensemble** | **0.81** | 0.75 | 0.81 |
| 5 px / phone at hip height | rules | 0.34 | 0.69 | 0.46 |
| 5 px / phone at hip height | TCN general, one seed | 0.66 ± 0.01 | 0.64 | 0.64 |
| 5 px / phone at hip height | **TCN general, 3-seed ensemble** | **0.67** | 0.65 | 0.66 |
| 5 px / phone at hip height | TCN personal, one seed | 0.80 ± 0.01 | 0.75 | 0.79 |
| 5 px / phone at hip height | **TCN personal, 3-seed ensemble** | **0.79** | 0.74 | 0.79 |

**Headline (5 px noise, phone at 0.9 m):** macro-F1 over 5 classes on unseen people: rules 0.33 → general TCN 0.67 → personal TCN 0.81.

## TCN general (ensemble, 5 px)

Setting chosen per held-out person: {"epochs": 30, "ch": 64}, {"epochs": 30, "ch": 32}, {"epochs": 15, "ch": 32}, {"epochs": 15, "ch": 32}.

| class | F1 |
|---|---|
| correct | 0.51 |
| feet_wide | 0.81 |
| knees_in | 0.74 |
| shallow | 0.69 |
| front_bent | 0.63 |

| held-out person | macro-F1 |
|---|---|
| S1 | 0.75 |
| S2 | 0.73 |
| S3 | 0.54 |
| S4 | 0.51 |

| camera angle | macro-F1 | accuracy |
|---|---|---|
| front | 0.73 | 0.70 |
| side | 0.53 | 0.54 |
| diagonal | 0.76 | 0.73 |

Confusion (rows = true, columns = predicted):

| | correct | feet_wide | knees_in | shallow | front_bent |
|---|---|---|---|---|---|
| correct | 51 | 16 | 6 | 23 | 27 |
| feet_wide | 1 | 60 | 0 | 0 | 8 |
| knees_in | 9 | 0 | 47 | 4 | 9 |
| shallow | 3 | 3 | 3 | 47 | 7 |
| front_bent | 13 | 1 | 2 | 0 | 56 |

- Calibration error (ECE): 0.084 before temperature scaling → 0.111 after (temperatures 1.29–2.58, each fitted on inner out-of-fold data).
- Abstention: answer only when calibrated confidence ≥ 0.72 (cut-off set on inner out-of-fold data for ≥ 90% accuracy). On held-out people it answers 20% of reps at 97% accuracy, vs 66% when it must answer every rep.

## TCN personal (ensemble, 5 px)

Setting chosen per held-out person: {"epochs": 15, "ch": 32}, {"epochs": 15, "ch": 32}, {"epochs": 15, "ch": 32}, {"epochs": 15, "ch": 32}.

| class | F1 |
|---|---|
| correct | 0.77 |
| feet_wide | 0.97 |
| knees_in | 0.77 |
| shallow | 0.64 |
| front_bent | 0.88 |

| held-out person | macro-F1 |
|---|---|
| S1 | 0.89 |
| S2 | 0.87 |
| S3 | 0.66 |
| S4 | 0.76 |

| camera angle | macro-F1 | accuracy |
|---|---|---|
| front | 0.84 | 0.83 |
| side | 0.72 | 0.74 |
| diagonal | 0.84 | 0.83 |

Confusion (rows = true, columns = predicted):

| | correct | feet_wide | knees_in | shallow | front_bent |
|---|---|---|---|---|---|
| correct | 85 | 0 | 0 | 32 | 6 |
| feet_wide | 0 | 69 | 0 | 0 | 0 |
| knees_in | 4 | 4 | 52 | 8 | 1 |
| shallow | 6 | 0 | 8 | 49 | 0 |
| front_bent | 4 | 0 | 6 | 0 | 62 |

- Calibration error (ECE): 0.064 before temperature scaling → 0.062 after (temperatures 0.73–1.23, each fitted on inner out-of-fold data).
- Abstention: answer only when calibrated confidence ≥ 0.77 (cut-off set on inner out-of-fold data for ≥ 90% accuracy). On held-out people it answers 56% of reps at 89% accuracy, vs 80% when it must answer every rep.

## Caveats

- 4 people is small: per-person scores swing a lot, and the ± across seeds does not capture that.
- Test clips are EC3D motion-capture poses rendered through a virtual camera with noise, not real phone video.
- EC3D's people performed each fault their own way (one person's "correct" reps stop above parallel), which caps what any general model can learn from 3 people; personal calibration addresses exactly this.
