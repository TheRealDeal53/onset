# Onset

**The question:** from one phone video of a squat set, can we measure how a lifter's
movement changes rep by rep, and find the first rep where it starts to break down,
without claiming more than the measurements support?

**▶ Live app: [therealdeal53.github.io/onset](https://therealdeal53.github.io/onset/)**. Pick an
exercise, allow the camera, and it grades each rep as you go. Pose estimation runs in your browser,
so no video leaves your device. Works best in Chrome or Edge on a laptop, or on a phone propped at
hip height.

**Status:** the flagship is a live, on-device form checker in the browser (`web/`), with a learned
squat-fault model running beside the rule engine. What each phase delivers today, and what is still
blocked on data:

| Phase | Delivered | Validated against | Still missing |
|---|---|---|---|
| 1 · 2D pipeline | Python reference + TS port (parity-tested), live in the browser | synthetic ground truth | real labelled video |
| 2 · Form errors | 40+ rule-based checks across 6 exercises; per-subject evaluation harness (`npm run bench:form`, `onset export-landmarks`) | **squats: EC3D, 4 real people, labelled mistakes** ([summary](results/ec3d_summary.md)); other exercises synthetic only ([results](results/form_synthetic.md)) | real phone video (Fitness-7, pending download) |
| 3 · 3D biomechanics | MediaPipe world-landmark 3D knee tracking and left/right symmetry checks, labelled *3D estimate* | 3D knee check on EC3D, leave-one-subject-out ([summary](results/ec3d_summary.md)) | OpenCap comparison (needs your SimTK login) |
| 4 · Load / muscles | hip-vs-knee load split, a mechanical **estimate**, shown with that caveat | synthetic (direction only) | **muscle activation is withheld**: no sEMG data, so no heatmap |
| 5 · Onset | DTW rep-shape matching vs your best rep; breakdown flagged only after 2+ consecutive reps | synthetic | real fatigue sets |
| 6 · App | web app, on-device, lite-model fallback on slow devices; installable (PWA, works offline once loaded) | manual browser checks | FastAPI backend deliberately skipped: video never leaves the device |
| 7 · Learned model | temporal CNN over each squat rep, 5 fault classes, optional 2-rep personal calibration, abstains below a tested confidence; int8 in the browser, ONNX and Core ML exports | **EC3D, nested leave-one-person-out** ([tcn_eval](results/tcn_eval.md), [exports](results/tcn_export.md)) | real phone video; more than 4 people |

## Learned squat model (Phase 7)

The rules catch what they were written for. A **temporal convolutional network** (4 dilated residual
blocks, 27k parameters) reads a whole rep's 2D keypoint sequence and names one of 5 EC3D classes:
correct, feet too wide, knees in, not deep enough, chest dropping forward.

- **Data without a video dataset:** each EC3D motion-capture rep is rendered 40× through a random
  virtual phone camera (angle −90°…90°, height 0.4–1.3 m, distance 2.2–4 m, 1–8 px noise, tracking
  glitches), with mixup and label smoothing.
- **Personal calibration:** EC3D's people performed each fault their own way, so a second model also
  sees the mean of 2 of the lifter's own good reps from the same camera. In the app: "do 2 reps with
  your best form" first.
- **Evaluation:** nested leave-one-person-out. The setting, the temperature (calibration) and the
  abstention cut-off are all chosen on the other 3 people; 3 seeds, ensembled. Tested on the same
  396 front / side / 45° clips as the rule engine.

| macro-F1 on unseen people (5 px) | all 5 faults | the 3 faults the rules cover |
|---|---|---|
| rules | 0.33 | **0.67** |
| TCN, general | 0.67 | 0.66 |
| TCN, calibrated to the lifter (2 reps) | **0.81** | **0.74** |

Read honestly: the general model's gain is the two faults the rules can't see; on the rules' own
faults it ties them. Personal calibration is the real improvement (+0.14 on all 5, +0.08 on the
rules' 3). With abstention, the calibrated model answers 56% of reps at 89% accuracy (80% if forced
to answer all). Temperature scaling did *not* help here: calibration error went 0.064 → 0.062 for
the calibrated model and got worse for the general one (0.084 → 0.111); the report says so. So the
app keeps the rule engine for scoring and shows the model's read beside it, with its confidence.

**Deployment:** BatchNorm folded into the convolutions, per-channel int8 weights, 49 KB of JSON and a
pure-TypeScript forward pass (no ML runtime download): ~5 ms per rep, top class identical to PyTorch on
99.2% / 100% of the 396 clips (general / personal). ONNX and Core ML (iOS 16+) exports agree on 100%.
All of it is checked by tests in both languages.

```bash
dvc repro            # clips -> rule verdicts -> nested training (~25 min, Apple GPU) -> exports
make mlflow          # every fold, setting and temperature
```

## The live web app (`web/`)

Pick an exercise, choose **Strict** or **Standard** grading, press **Start camera**. A positioning
checklist guides setup, the coach calibrates, then every rep is graded live.

```bash
cd web && npm install && npm run dev   # then open http://localhost:3000 in Chrome, Edge, Safari or Firefox
```

- **Exercises:** squat, push-up, lunge / split squat, hip hinge (RDL), overhead press, plank (hold).
- **Learned model (squat):** after each rep, a panel shows the model's read ("Knees caving in · 84%"),
  or says it isn't sure when confidence is below its tested cut-off. "Calibrate the model to me" uses
  your first 2 reps as your baseline.
- **Demo sign-in:** one click ("Try the demo") opens a dashboard for a sample athlete with three weeks
  of clearly labelled sample sets: weekly sets, streak, best scores, what to work on next. There are no
  passwords and no server; profiles live in this browser, and your own profile's history is kept apart.
- **Demo set:** no camera needed; a synthetic lifter does 8 reps with planted faults.
- **Install:** add to home screen; the app, pose model and fault model are cached for offline use.
- **A form checker first:** after each rep you get a checklist, worst first, where each line shows its
  measurement ("torso leaned 50° at the bottom") and its target. The coach also gives the single most
  useful fix in plain numbers ("You stopped 20° short of parallel — sit about 14 cm lower").
- **Strict mode (default):** every tolerance is 40% tighter. A **perfect rep (★)** needs every measured
  check green, at least 90% of checks visible, and a score of 93 or more. Perfect reps and streaks are
  counted.
- **Scoring:** each check scores continuously between its ideal and its limit; the rep score is the
  weighted mean. One major fault caps the rep at 69, and two cap it at 49, so a deep squat with
  caving knees can't score 85. A rep where under 60% of the checks could be measured is not scored.
- **Record your score:** every finished set is saved in this browser: set score, perfect reps and
  what to fix. The **Progress** tab shows your personal best, score trend and most frequent fix for
  each exercise. Nothing is uploaded.
- **Extra checks:** 3D knee tracking and left/right symmetry from MediaPipe world landmarks (Phase 3).
  A hip-vs-knee load split shows where the work went, labelled as an estimate (Phase 4). "Matches
  your best rep" compares each rep's shape to your best-scored rep with DTW (Phase 5).
- **Breakdown:** each rep is compared with your first three, and a change counts only once it holds
  for 2 reps in a row ("Depth dropping · from rep 5").
- **Smooth:** detection runs on each camera frame, while the skeleton is eased and redrawn on each
  display frame. If tracking falls under 14 fps, the app switches to the lite pose model and says so.
- **Works in normal rooms:** only shoulders, hips and knees are required. A check that needs a
  hidden point is skipped with a reason, and short dropouts are bridged. A 45° camera angle is
  corrected using the measured hip width.
- **Honesty:** feedback pauses and says why when tracking drops. Checks the camera angle can't see
  are listed as *not measured*, never guessed. Language describes the movement, never injury risk.

Tests (`cd web && npm test`): 51, plus 3 that run only when evaluation data is on disk (exported sessions, Fitness-7, EC3D).
- 12 check the TypeScript engine against the Python reference (angles to 1e-9, scipy `sosfiltfilt`
  to 1e-8, One Euro, rep segmentation).
- 3 test DTW.
- 31 run synthetic camera streams with known faults through the live engine. They cover:
  - form faults: shallow reps, heel lift, caving knees, hip sag;
  - imperfect setups: feet hidden, a poorly seen near side, dropouts, jittery confidences;
  - strict-scoring caps, the perfect-rep standard, the 45° correction, 3D checks, DTW onset and the
    load split.
- 1 is the Phase 2 harness on 6 synthetic subjects (F1 ≥ 0.8 for each check).
- The rest test the evaluation metrics (AUC, leave-one-subject-out, per-mistake confusion).

**Real-people evaluation (squats, EC3D).** EC3D has 4 people and 132 labelled squat reps. Each rep
is rendered from the front, side and 45° with keypoint noise, then run through the live engine.
The results, at 5 px jitter:
- knees caving in caught with 100% recall and precision from the front;
- the same mistake caught at 93% recall and 91% precision from the side or 45°, using the 3D
  estimate with a cut-off chosen on the other subjects;
- every shallow rep flagged;
- depth within 2.5° of 3D ground truth side-on (1.2° with the phone at hip height);
- torso lean within 0.6°.

This tests the rules, not MediaPipe tracking. Every change made after seeing the data is listed in
[results/ec3d_summary.md](results/ec3d_summary.md).

```bash
python -m onset.datasets.ec3d data/ec3d/data_3D.pickle --out data/ec3d/clips_n5 --noise 5 --world-noise 0.025
cd web && ONSET_EC3D_DIR=../data/ec3d/clips_n5 ONSET_EC3D_OUT=ec3d_eval_n5.md npx vitest run src/eval/ec3d
```

`?demo=squat`, `?demo=squat-front` or `?demo=pushup` plays a synthetic lifter through the same engine,
for checking the app without a camera. Real webcam use has been tried by the owner. **The thresholds
have not yet been validated against labelled real video.** Run that with:

```bash
onset export-landmarks clip.mp4 --out sessions/s07_clip1.json --subject S07 --labels "2:depth;5:depth,torso"
cd web && ONSET_EVAL_DIR=../sessions npm run bench:form    # writes results/form_eval.md, per held-out subject
```

## Three measured results (Phase 1)

All three come from **synthetic** squat sets with exact ground truth (`onset.synth`). They
show that the pipeline behaves correctly against a known answer. They are **not** accuracy on
real people yet. Every row links to an MLflow run, and each table is one command.

| # | Result | Table | Reproduce |
|---|---|---|---|
| 1 | **Rep segmentation:** F1 = 1.00 in all 10 stress conditions, with rep start/end within **44 / 28 ms** of truth. The fixed-threshold counter most fitness apps use gets **F1 = 0.13** on 75° squats, and its boundaries are off by **543 / 388 ms** even when it counts correctly. | [results/reps.md](results/reps.md) | `make table-reps` |
| 2 | **Signal cleaning:** on the knee-flexion angle, offline Kalman + RTS smoothing cuts RMSE from **3.13° to 1.07°** and acceleration error **66×** (4,428 → 67 °/s²) with no lag. The best live (causal) filter, a constant-velocity Kalman, gets **2.08°** at **3.5 ms** lag. Parameters were tuned on separate seeds. | [results/filters.md](results/filters.md) | `make table-filters` |
| 3 | **Noise floor per metric:** on perfectly symmetric reps with 4 px keypoint noise, left/right knee asymmetry still reads up to **6.5°** (p95, 45° view). In side view, peak knee flexion is within **3.8°** and eccentric time within **0.13 s**. Phase 5 will treat these as the smallest changes it can call real. | [results/floor.md](results/floor.md) | `make table-floor` |

## One failure case

**Live rep timing starts late.** The causal `OnlineRepDetector` counts every rep correctly
(F1 ≥ 0.99), but it puts the start of each rep **~370 ms** after the real start, against
44 ms offline ([reps table](results/reps.md), `onset-online` rows). It only learns a rep has
begun once the descent crosses an adaptive threshold, and the One Euro filter adds ~9 ms of
lag on top. Live **eccentric tempo is therefore biased short**, so Onset reports tempo from the
offline pass only. The fix is to look back through a short buffer, using past frames only,
once a rep is confirmed. It is not built yet.

Found and fixed while building (the tests caught all three):
- The lag metric was biased toward 0 because cross-correlation is uneven at different shifts.
  It now measures a known 100 ms shift as 99.4 ms.
- Eccentric time was biased **0.17 s short**: a "near the bottom" band was too wide on slow
  turnarounds. It now uses speed, and the error is 1-2 frames.
- The default Kalman process noise was mis-tuned. With q = 50, the smoother did *worse* than
  raw input.

## What this does not claim

- **No injury prediction or diagnosis.** Onset never outputs an injury probability. Later
  phases will say things like "high-stress pattern detected" and link each flag to the
  measurement behind it.
- **No real-video accuracy number yet.** The squat rules are validated on real people's 3D motion
  (EC3D), but pose-model tracking on real phone video waits on a video dataset (Fitness-7). The
  Phase 1 numbers below are synthetic.
- **No lumbar flexion from 2D.** Body keypoints have no spine points. Every rep says this in
  `withheld.lumbar_flexion` instead of showing a proxy number.
- **No knee valgus from a side view.** Valgus is frontal-plane motion. Side-view reports say
  it was withheld and why.
- **No left/right asymmetry from a side view in 2D.** The far leg is hidden. Even at 45°,
  values under about 7° are within the noise floor. The web app's *3D estimate* symmetry check
  uses MediaPipe's inferred world landmarks. Treat it as a coaching hint, not a measurement; it has
  not been compared with OpenCap yet.
- **"Reached parallel" is approximate.** It compares the hip *joint centre* to the knee,
  which is not the powerlifting rule (hip crease below the top of the knee).
- **No muscle activation.** Muscle activation will be an estimate, and it must be validated
  against real sEMG on held-out subjects before it ships. No sEMG data has been downloaded, so
  nothing in this repo outputs muscle data. The hip/knee **load split** is a different thing: a
  quasi-static estimate from each joint's horizontal distance to mid-foot, labelled as such, and not
  validated against force plates.

## What Phase 1 does

```
video ─► pose (RTMPose Halpe-26 | MediaPipe) ─► lifter tracking ─► confidence mask + gap fill
      ─► smoothing (zero-phase Butterworth / Kalman-RTS offline; Kalman / One Euro live)
      ─► Sports2D-convention angles ─► rep segmentation ─► per-rep kinematics + quality gate
```

For each rep it reports: eccentric / pause / concentric time, peak knee, hip and ankle
angles, thigh angle at the bottom (parallel or not), maximum trunk lean, knee travel past the
toes, heel lift, and L/R knee asymmetry when the camera view allows it. **A rep is withheld,
with the reason,** if its leg keypoints were tracked with confidence in fewer than 80% of its
frames. For example: *"RAnkle confidently seen in 0% of this rep's frames (need 80%). Likely
occlusion."* The report also works out the camera view (side, oblique or front) and which way
the lifter faces, and picks the better-tracked leg.

Angle definitions match Sports2D / Pose2Sim's `angle_dict` exactly: the same points,
offsets, signs and wrapping, and the x axis is mirrored when the lifter faces left. I checked
this against the Sports2D 0.8.35 source. `tests/test_pose.py` checks the angles against a
generator that builds poses from joint angles with its own geometry code, and they match to
1e-6°.

## Quickstart

```bash
make setup                      # Python 3.12 venv + all extras
make test                       # 48 fast tests: synthetic keypoint fixtures, no video
make test-all                   # + real RTMPose and MediaPipe inference (downloads weights once)
make lint                       # ruff + mypy --strict

onset synth demo.npz --fatigue-from 4         # synthetic keypoints, nothing downloaded
onset analyze demo.npz                        # per-rep table + out/demo.report.json
onset analyze my_squat.mp4 --overlay          # real video (stays on this machine)
onset analyze my_squat.mp4 --backend mediapipe
onset live --backend rtmpose-lightweight-det5 # webcam, causal pipeline, prints each rep
make tables && make mlflow                    # rebuild every table, browse the runs
```

`onset analyze` saves only keypoints (`*.keypoints.npz`) and the JSON report. The video is
never copied or uploaded.

## Repository layout

```
src/onset/
  pose/      schema (Halpe-26), backends (rtmlib, MediaPipe), extraction + lifter tracking, angles
  signal/    masking, gap filling, body-scale normalization, filters, jitter / lag metrics
  reps/      offline segmentation, threshold-counter baseline, causal online detector, scoring
  pipeline.py  end to end + per-rep kinematics + quality gate
  synth.py     synthetic sets with ground truth (tests and controlled benchmarks only)
  bench/       one module per results table; tracking.py logs every run to MLflow
  form/ biomech/ muscle/ onset/ api/ app/   Phase specs; Phases 2-6 are implemented in web/src/lib/engine
  export.py    video -> landmark JSON for evaluating the web engine on labelled clips
tests/         pytest; fixtures are anonymized keypoint arrays, never video
results/       generated tables (.md + .csv)
docs/phase1.md plan, risks and success criteria
```

## Data

Before each download: check its license, then ask for approval. Data lives in `data/` (git-ignored)
and is never redistributed.

| Dataset | Used for | Status |
|---|---|---|
| OpenCap LabValidation (Uhlrich et al. 2023) | Phase 1 angle accuracy vs. marker mocap (it includes squats); Phase 3 | proposed, awaiting approval |
| EC3D (Zhao et al., ACCV 2022) | Phase 2/3 squat mistakes on real people (3D poses, 4 subjects) | **downloaded** with approval (`data_3D.pickle`, 21 MB; no license stated, so it is used for evaluation only); loaded with a NumPy-only unpickler |
| Fitness-7 (Mendeley, CC BY 4.0) | real phone video, good/bad form, 26 subjects | approved; waiting on a browser download (bot check) |
| Fitness-AQA (BackSquat) | Phase 2 form errors | requires a request to the authors; terms TBD |
| Muscles in Time | Phase 4 pretraining (synthetic activations) | not requested |
| Muscles in Action, FLEX | Phase 4 sEMG validation | not requested |

## Licenses

Onset is MIT-licensed. [THIRD_PARTY.md](THIRD_PARTY.md) lists every library and model weight
with its license as published in the package metadata or model card, plus the restrictions
on the data the pose models were trained on, which matter for commercial use.
