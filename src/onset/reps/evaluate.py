"""Score predicted reps against ground-truth reps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from onset.reps.segment import Rep


@dataclass(frozen=True)
class RepScore:
    n_true: int
    n_pred: int
    tp: int
    precision: float
    recall: float
    f1: float
    count_abs_err: int
    start_mae_ms: float  # over matched reps
    end_mae_ms: float


def score_reps(
    pred: list[Rep],
    true_start: NDArray[np.int64],
    true_bottom: NDArray[np.int64],
    true_end: NDArray[np.int64],
    fs: float,
    tol_s: float = 0.5,
) -> RepScore:
    """A prediction matches a true rep if their bottoms are within ``tol_s``.

    Greedy one-to-one matching by bottom-time distance.
    """
    tol = tol_s * fs
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for pi in np.argsort([r.bottom for r in pred]):
        r = pred[int(pi)]
        d = np.abs(true_bottom - r.bottom).astype(float)
        d[list(used)] = np.inf
        j = int(np.argmin(d)) if len(d) else -1
        if j >= 0 and d[j] <= tol:
            used.add(j)
            pairs.append((int(pi), j))
    tp = len(pairs)
    n_t, n_p = len(true_bottom), len(pred)
    prec = tp / n_p if n_p else 0.0
    rec = tp / n_t if n_t else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ms = 1000.0 / fs
    s_err = [abs(pred[p].start - true_start[t]) * ms for p, t in pairs]
    e_err = [abs(pred[p].end - true_end[t]) * ms for p, t in pairs]
    return RepScore(
        n_true=n_t, n_pred=n_p, tp=tp, precision=prec, recall=rec, f1=f1,
        count_abs_err=abs(n_p - n_t),
        start_mae_ms=float(np.mean(s_err)) if s_err else float("nan"),
        end_mae_ms=float(np.mean(e_err)) if e_err else float("nan"),
    )  # fmt: skip
