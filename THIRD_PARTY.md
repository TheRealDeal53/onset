# Third-party licenses

The library licenses below come from installed package metadata (checked 2026-12-11). Each
model weight is listed with the license its publisher gives. "Training data" notes matter if
Onset is ever used commercially.

## Libraries

| Package | Version | License | Use |
|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause (+ bundled 0BSD/MIT/Zlib/CC0) | core |
| scipy | 1.18.1 | BSD-3-Clause | filters, peak finding |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 | video I/O, overlay |
| rtmlib | 0.0.16 | Apache-2.0 | RTMPose inference (primary backend) |
| onnxruntime | 1.32.0 | MIT | runtime for RTMPose |
| mediapipe | 1.4.0 | Apache-2.0 | fallback backend |
| mlflow-skinny | 3.18.1 | Apache-2.0 | experiment tracking |
| pytest / ruff / mypy | dev | MIT | tests, lint, types |
| matplotlib (test only) | 3.11.2 | PSF-based (matplotlib license) | its public-domain sample photo is used in the slow backend test |
| Sports2D | 0.8.35 | BSD-3-Clause | **reference only**: angle conventions re-implemented, no code vendored |
| Pose2Sim | 0.10.51 | BSD-3-Clause | **reference only**: `angle_dict` definitions |

## Model weights (downloaded on first use, cached outside the repo)

| Weights | Published license | Training data notes |
|---|---|---|
| RTMPose-m Halpe-26 (`rtmpose-m_simcc-body7_pt-body7-halpe26`) | Apache-2.0 (OpenMMLab / MMPose) | Trained on Body7 + Halpe. Some of these datasets (e.g. Halpe, AI Challenger) carry non-commercial or research-only terms. Fine for a research/portfolio project; **check before commercial use.** |
| YOLOX-m person detector (`yolox_m_8xb8-300e_humanart`) | Apache-2.0 (OpenMMLab) | Trained with Human-Art + COCO. Human-Art's terms are research-oriented; **check before commercial use.** |
| MediaPipe Pose Landmarker (lite/full/heavy `.task`) | Apache-2.0 (per Google's model card) | Google-internal training data; see the model card. |

## Web app

| Component | License | Notes |
|---|---|---|
| Next.js 16, React 19 | MIT | |
| @mediapipe/tasks-vision 1.4 | Apache-2.0 | wasm runtime copied to `web/public/mediapipe/` by `postinstall` |
| MediaPipe Pose Landmarker (full + lite) models | Apache-2.0 | served from `web/public/models/`; lite is the fallback on slow devices |
| Tailwind CSS 4 | MIT | |

## Datasets

- OpenCap LabValidation (Uhlrich, Falisse, Kidziński et al., 2022): "Apache 2.0 Use Agreement", © 2022 Stanford University. Download needs a SimTK login. Not included.

None downloaded. See README → Data. Each needs a license check and the owner's approval first.
