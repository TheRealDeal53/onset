## Filter benchmark (synthetic, right-knee flexion)

SYNTHETIC data with a Gaussian + outlier + dropout noise model; real-video jitter is measured separately once a dataset is approved. Tuned on seeds 100-104, tested on 0-9. Lag: delay vs. truth from cross-correlation (positive = behind).

| filter | mode | params | knee_rmse_deg | accel_err_deg_s2 | lag_ms | cost_ms_per_frame | run |
|---|---|---|---|---|---|---|---|
| butter_zero_phase | offline | cutoff=2 | 1.07 | 79.8 | -0.0023 | 0.00633 | 4c3678e0 |
| kalman_rts | offline | q=10000 r=25 | 1.07 | 67.4 | 0.0128 | 0.0391 | 4c3678e0 |
| butter_causal | online | cutoff=10 | 2.73 | 2,370 | 13.6 | 0.0036 | 4c3678e0 |
| one_euro | online | min_cutoff=2 beta=0.1 | 2.69 | 2,216 | 9.27 | 0.00923 | 4c3678e0 |
| kalman | online | q=10000 r=9 | 2.08 | 1,382 | 3.45 | 0.0195 | 4c3678e0 |
| none | online | - | 3.13 | 4,428 | 0.0209 | 6.88e-06 | 4c3678e0 |
