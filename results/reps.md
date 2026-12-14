## Rep segmentation (synthetic, 8 sets x 8 reps per condition)

SYNTHETIC data with exact ground-truth boundaries. A predicted rep matches a true rep if their bottoms are within 0.5 s. Boundary errors are over matched reps.

| condition | method | f1 | count_err | start_mae_ms | end_mae_ms | run |
|---|---|---|---|---|---|---|
| nominal | onset-offline | 1 | 0 | 43.8 | 28.1 | 245df4e7 |
| nominal | onset-online | 1 | 0 | 367 | 185 | 245df4e7 |
| nominal | threshold | 1 | 0 | 543 | 388 | 245df4e7 |
| heavy noise (8 px) | onset-offline | 1 | 0 | 76 | 51.6 | 245df4e7 |
| heavy noise (8 px) | onset-online | 0.992 | 0.125 | 422 | 211 | 245df4e7 |
| heavy noise (8 px) | threshold | 1 | 0 | 557 | 398 | 245df4e7 |
| shallow (75 deg) | onset-offline | 1 | 0 | 59.4 | 41.7 | 245df4e7 |
| shallow (75 deg) | onset-online | 1 | 0 | 379 | 178 | 245df4e7 |
| shallow (75 deg) | threshold | 0.133 | 7.38 | 733 | 546 | 245df4e7 |
| deep (135 deg) | onset-offline | 1 | 0 | 39.6 | 24 | 245df4e7 |
| deep (135 deg) | onset-online | 1 | 0 | 364 | 186 | 245df4e7 |
| deep (135 deg) | threshold | 1 | 0 | 487 | 352 | 245df4e7 |
| fast tempo | onset-offline | 1 | 0 | 20.3 | 45.3 | 245df4e7 |
| fast tempo | onset-online | 1 | 0 | 201 | 64.6 | 245df4e7 |
| fast tempo | threshold | 1 | 0 | 268 | 188 | 245df4e7 |
| fatigue drift | onset-offline | 1 | 0 | 47.4 | 41.1 | 245df4e7 |
| fatigue drift | onset-online | 1 | 0 | 378 | 278 | 245df4e7 |
| fatigue drift | threshold | 0.967 | 0.5 | 588 | 536 | 245df4e7 |
| facing left | onset-offline | 1 | 0 | 32.8 | 24 | 245df4e7 |
| facing left | onset-online | 1 | 0 | 365 | 182 | 245df4e7 |
| facing left | threshold | 1 | 0 | 541 | 386 | 245df4e7 |
| oblique 45 deg | onset-offline | 1 | 0 | 29.2 | 17.7 | 245df4e7 |
| oblique 45 deg | onset-online | 1 | 0 | 380 | 195 | 245df4e7 |
| oblique 45 deg | threshold | 0.993 | 0.125 | 543 | 395 | 245df4e7 |
| 60 fps | onset-offline | 1 | 0 | 38.5 | 17.7 | 245df4e7 |
| 60 fps | onset-online | 1 | 0 | 367 | 230 | 245df4e7 |
| 60 fps | threshold | 0.993 | 0.125 | 563 | 411 | 245df4e7 |
| long occlusions (0.3-1 s) | onset-offline | 1 | 0 | 46.9 | 42.7 | 245df4e7 |
| long occlusions (0.3-1 s) | onset-online | 1 | 0 | 368 | 186 | 245df4e7 |
| long occlusions (0.3-1 s) | threshold | 1 | 0 | 541 | 373 | 245df4e7 |
