# Form checks vs labels — SYNTHETIC subjects

Sanity check only: 6 synthetic lifters (different noise and confidence levels), one injected fault per labelled rep, strict mode. Synthetic faults are cleaner than real ones, so these numbers are an upper bound, not real-world accuracy.

Scored reps: 54. Reps missed by the detector: 0.

| check | precision | recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|
| depth | 1.00 | 1.00 | 1.00 | 5 | 0 | 0 | 49 |
| torso | 1.00 | 1.00 | 1.00 | 7 | 0 | 0 | 47 |
| heels | 1.00 | 1.00 | 1.00 | 7 | 0 | 0 | 47 |
| control | 1.00 | 1.00 | 1.00 | 3 | 0 | 0 | 51 |
| knees3d | 1.00 | 1.00 | 1.00 | 8 | 0 | 0 | 46 |

Per held-out subject (F1):

| subject | depth | torso | heels | control | knees3d |
|---|---|---|---|---|---|
| synthetic-1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| synthetic-2 | n/a | 1.00 | 1.00 | 1.00 | 1.00 |
| synthetic-3 | 1.00 | n/a | 1.00 | n/a | n/a |
| synthetic-4 | 1.00 | 1.00 | 1.00 | n/a | n/a |
| synthetic-5 | n/a | 1.00 | n/a | 1.00 | 1.00 |
| synthetic-6 | n/a | n/a | 1.00 | n/a | 1.00 |

n/a = that subject had no reps with this fault and none were flagged (F1 undefined).
