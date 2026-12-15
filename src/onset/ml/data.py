"""Training and test sets from EC3D.

Train: each rep rendered many times through a random virtual phone camera (domain randomisation:
angle, height, distance, keypoint noise, standing padding, tracking glitches). Test: the fixed
front / side / 45° clips the rule engine was evaluated on (data/ec3d/clips_n*), so the learned
model and the rules are scored on exactly the same inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from onset.datasets import ec3d
from onset.ml.features import CLASSES, JOINTS, rep_features

B25 = [ec3d._MP_FROM_B25[j] for j in JOINTS]  # BODY_25 index for each feature joint
LEAD, TAIL = 45, 30  # standing frames the clip renderer adds around each rep


@dataclass
class Rep:
    subject: str
    label: int
    body: np.ndarray  # (T, 3, 25) metres, lifter frame


def load_reps(pickle: Path) -> list[Rep]:
    labels, poses = ec3d.load(pickle)
    groups: dict[tuple[str, str, str], list[int]] = {}
    for i, r in enumerate(labels):
        if r[0] == "SQUAT" and int(r[2]) in ec3d.SQUAT_LABELS:
            groups.setdefault((str(r[1]), str(r[2]), str(r[3])), []).append(i)
    names = sorted({k[0] for k in groups})
    sid = {n: f"S{i + 1}" for i, n in enumerate(names)}  # same anonymised ids as the clips
    reps = []
    for (subj, lab, _rep), idx in sorted(groups.items()):
        fault = ec3d.SQUAT_LABELS[int(lab)]
        reps.append(Rep(sid[subj], CLASSES.index(fault), ec3d.metric_body(poses[idx])))
    return reps


def random_camera(rng: np.random.Generator) -> dict[str, float]:
    return {"az_deg": float(rng.uniform(-90, 90)), "cam_h": float(rng.uniform(0.4, 1.3)),
            "dist": float(rng.uniform(2.2, 4.0)), "noise_px": float(rng.uniform(1, 8))}


def augment(rep: Rep, rng: np.random.Generator, cam: dict[str, float] | None = None) -> np.ndarray:
    """One rep through a random (or given) virtual phone camera -> (26, 48) features."""
    cam = cam or random_camera(rng)
    body = rep.body
    a, b = rng.integers(0, 16, 2)  # standing frames before/after, as a live rep detector leaves
    body = np.concatenate([np.repeat(body[:1], a, 0), body, np.repeat(body[-1:], b, 0)])
    xy = ec3d.project(body, rng=rng, **cam)[:, B25]
    glitch = rng.random(xy.shape[:2]) < 0.02  # occasional tracking jumps
    xy[glitch] += rng.normal(0, 20, (int(glitch.sum()), 2))
    return rep_features(xy)


def with_reference(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Personal-calibration input: the rep and its difference from the lifter's own good reps."""
    return np.concatenate([x, x - ref], axis=0).astype(np.float32)


def train_set(reps: list[Rep], subjects: set[str], k: int, seed: int,
              personal: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """k camera-randomised renders per rep. personal=True pairs each with the mean of 2 of the same
    person's correct reps, seen through the same camera (what the app's calibration step records)."""
    rng = np.random.default_rng(seed)
    good = {s: [r for r in reps if r.subject == s and r.label == 0] for s in subjects}
    X, y = [], []
    for r in reps:
        if r.subject not in subjects:
            continue
        for _ in range(k):
            cam = random_camera(rng)
            x = augment(r, rng, cam)
            if personal:
                pool = [g for g in good[r.subject] if g is not r]
                pick = rng.choice(len(pool), 2, replace=False)
                ref = np.mean([augment(pool[i], rng, cam) for i in pick], axis=0)
                x = with_reference(x, ref)
            X.append(x)
            y.append(r.label)
    return np.stack(X), np.array(y)


def personal_test(clips: list[TestClip], draws: int = 3, seed: int = 0) -> list[list[np.ndarray]]:
    """For each clip, `draws` inputs, each referenced to 2 OTHER correct clips of the same person
    and camera angle (never the clip being scored)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in clips:
        pool = [g for g in clips if g.subject == c.subject and g.view == c.view and g.label == 0 and g is not c]
        xs = []
        for _ in range(draws):
            i, j = rng.choice(len(pool), 2, replace=False)
            xs.append(with_reference(c.x, (pool[i].x + pool[j].x) / 2))
        out.append(xs)
    return out


@dataclass
class TestClip:
    name: str
    subject: str
    view: str
    label: int
    x: np.ndarray


def clip_features(path: Path) -> np.ndarray:
    c = json.loads(path.read_text())
    w, h = c["w"], c["h"]
    frames = c["frames"][LEAD: len(c["frames"]) - TAIL]
    xy = np.array([[[f["lms"][j][0] * w, f["lms"][j][1] * h] for j in JOINTS] for f in frames])
    return rep_features(xy)


def test_set(clips_dir: Path) -> list[TestClip]:
    out = []
    for p in sorted(clips_dir.glob("*.json")):
        subj, rest = p.stem.split("_", 1)
        view = p.stem.rsplit("_", 1)[1]
        fault = next(f for f in CLASSES if rest.startswith(f + "_"))
        out.append(TestClip(p.stem, subj, view, CLASSES.index(fault), clip_features(p)))
    return out
