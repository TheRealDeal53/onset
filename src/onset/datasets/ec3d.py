"""EC3D (Zhao et al., ACCV 2022) -> Onset clip JSON, rendered through virtual phone cameras.

EC3D gives triangulated 3D poses (OpenPose BODY_25, 4 GoPros) for squats performed correctly
and with four instructed mistakes, by 4 subjects. Each sequence is one rep.

What this tests: whether Onset's fixed form rules catch labelled mistakes on real human
movement. What it does NOT test: MediaPipe tracking on phone video. The 3D poses are
projected into a virtual pinhole camera (front, side, 45 deg) with optional pixel noise, so
the 2D keypoints are cleaner than a live camera's.

    python -m onset.datasets.ec3d data/ec3d/data_3D.pickle --out data/ec3d/clips

The pickle is loaded with an unpickler that only allows numpy array reconstruction (pickle
files can otherwise run code on load).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

# EC3D squat instruction labels (paper Table 1). Label 10 appears for one subject only, is not
# in the paper's tables, and is excluded.
SQUAT_LABELS = {1: "correct", 2: "feet_wide", 3: "knees_in", 4: "shallow", 5: "front_bent"}

# MediaPipe 33 index -> BODY_25 index
_MP_FROM_B25 = {
    0: 0, 1: 16, 2: 16, 3: 16, 4: 15, 5: 15, 6: 15, 7: 18, 8: 17, 9: 0, 10: 0,
    11: 5, 12: 2, 13: 6, 14: 3, 15: 7, 16: 4, 17: 7, 18: 4, 19: 7, 20: 4, 21: 7, 22: 4,
    23: 12, 24: 9, 25: 13, 26: 10, 27: 14, 28: 11, 29: 21, 30: 24, 31: 19, 32: 22,
}

VIEWS = {"front": 0.0, "diagonal": 45.0, "side": 90.0}  # camera azimuth from the lifter's front
FPS = 30.0
W, H, F = 1280, 720, 900.0  # landscape phone frame, focal length in px
CAM_DIST, CAM_H = 3.0, 0.9  # metres from the feet, camera height


class _NumpyOnly(pickle.Unpickler):
    # numpy.core was renamed numpy._core in NumPy 2; pickles may name either
    _OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._OK:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        if module.endswith("multiarray"):
            from numpy._core import multiarray

            return getattr(multiarray, name)
        return getattr(np, name)


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as fh:
        d = _NumpyOnly(fh).load()
    poses = np.array(d["poses"], dtype=float)
    # The released poses are a mirror image (with labels kept, the toes point backwards in every
    # sequence). Flip one axis so the skeleton is a right-handed body again.
    poses[:, 0, :] *= -1
    return d["labels"], poses


_FEET = [11, 14, 19, 20, 21, 22, 23, 24]  # ankles, toes, heels (BODY_25)
_SOLE = [19, 20, 21, 22, 23, 24]


def _kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rotation R minimising |R @ src - dst| for centred (3, k) point sets."""
    u, _s, vt = np.linalg.svd(src @ dst.T)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def to_world(seq: np.ndarray) -> tuple[np.ndarray, float]:
    """Undo EC3D's per-frame torso alignment.

    EC3D's released poses are rotated every frame so the shoulders and spine point the same way
    (data/skeleton_uniform.py in the authors' repo), which erases torso lean. In a squat the feet
    stay planted, so each frame is rotated to put its feet back where they were in the first
    (standing) frame, then the ground plane through the soles is levelled. Returns the poses and
    the median foot-alignment error relative to foot length (how rigid the feet really were).
    """
    ref = seq[0][:, _FEET]
    refc = ref.mean(axis=1, keepdims=True)
    out = np.empty_like(seq)
    err = []
    for t, frame in enumerate(seq):
        f = frame[:, _FEET]
        c = f.mean(axis=1, keepdims=True)
        r = _kabsch(f - c, ref - refc)
        out[t] = r @ (frame - c) + refc
        err.append(np.linalg.norm(out[t][:, _FEET] - ref, axis=0).mean())
    sole = out[: max(3, len(out) // 10)].mean(axis=0)
    pts = sole[:, _SOLE] - sole[:, _SOLE].mean(axis=1, keepdims=True)
    n = np.linalg.svd(pts)[0][:, 2]  # normal of the best-fit ground plane
    if np.dot(n, sole[:, 1] - sole[:, _SOLE].mean(axis=1)) < 0:
        n = -n  # point up, toward the neck
    z = np.array([0.0, 0.0, 1.0])
    v, cth = np.cross(n, z), float(np.dot(n, z))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    lev = np.eye(3) + vx + vx @ vx / (1 + cth)  # Rodrigues: rotate n onto +z
    out = np.einsum("ij,tjk->tik", lev, out)
    foot_len = np.linalg.norm(ref[:, 2] - ref[:, 4])  # LBigToe - LHeel
    return out, float(np.median(err) / foot_len)


def _body_frame(seq: np.ndarray) -> np.ndarray:
    """Rotation whose rows are (forward, left, up) of the lifter, from the standing frames."""
    p = seq[: max(3, len(seq) // 10)].mean(axis=0)  # (3, 25), z is up in EC3D
    up = np.array([0.0, 0.0, 1.0])
    left = p[:, 12] - p[:, 9]  # LHip - RHip
    left[2] = 0
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    toe = (p[:, 19] + p[:, 22]) / 2 - (p[:, 21] + p[:, 24]) / 2
    if np.dot(fwd, toe) < 0:  # make sure "forward" is the way the toes point
        fwd = -fwd
        left = -left
    return np.stack([fwd, left, up])


def metric_body(seq: np.ndarray) -> np.ndarray:
    """EC3D poses -> (T, 3, 25) metres in the lifter's frame (forward, left, up), feet at 0."""
    seq, _err = to_world(seq)
    R = _body_frame(seq)
    body = np.einsum("ij,tjk->tik", R, seq)  # (T, 3[fwd,left,up], 25)
    # EC3D removes global translation (hips at the origin). Feet stay planted in a squat, so
    # re-anchor on the ankles to restore the hips' real vertical travel.
    feet = (body[:, :, 11] + body[:, :, 14]) / 2
    body = body - feet[:, :, None]
    # units -> metres: scale the median shank (knee-ankle) to 0.43 m
    shank = np.median(np.linalg.norm(body[:, :, 10] - body[:, :, 11], axis=1))
    return np.asarray(body * (0.43 / shank))


def project(body: np.ndarray, az_deg: float, cam_h: float, dist: float, noise_px: float,
            rng: np.random.Generator) -> np.ndarray:
    """Vectorised pinhole projection, same camera model as render(): (T, 25, 2) pixels."""
    az = np.radians(az_deg)
    away = -np.array([np.cos(az), np.sin(az), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right_img = np.cross(away, up)
    x_c = np.einsum("j,tjk->tk", right_img, body)
    y_c = -body[:, 2, :] + cam_h
    z_c = np.einsum("j,tjk->tk", away, body) + dist
    u = W / 2 + F * x_c / z_c + rng.normal(0, noise_px, x_c.shape)
    v = H / 2 + F * y_c / z_c + rng.normal(0, noise_px, y_c.shape)
    return np.stack([u, v], axis=-1)


def render(seq: np.ndarray, view: str, noise_px: float, rng: np.random.Generator,
           lead_s: float = 1.5, tail_s: float = 1.0, world_noise: float = 0.0,
           cam_h: float = CAM_H) -> dict[str, Any]:
    """seq (T, 3, 25) hip-centred EC3D poses -> clip dict with MediaPipe-style landmarks."""
    body = metric_body(seq)
    # ground truth from the 3D poses, in the sagittal plane (what "parallel" means), near (left)
    # side, max over the rep: + thigh = hip crease below the knee; + lean = torso forward
    d = body[:, :, 13] - body[:, :, 12]  # LKnee - LHip
    gt_thigh = float(np.degrees(np.arctan2(d[:, 2], np.abs(d[:, 0]))).max())
    sh, hp = (body[:, :, 2] + body[:, :, 5]) / 2, (body[:, :, 9] + body[:, :, 12]) / 2
    gt_lean = float(np.degrees(np.arctan2(sh[:, 0] - hp[:, 0], sh[:, 2] - hp[:, 2])).max())
    # stand still before and after the rep, like a real set (the engine calibrates on stillness)
    n_lead, n_tail = int(lead_s * FPS), int(tail_s * FPS)
    body = np.concatenate([np.repeat(body[:1], n_lead, 0), body, np.repeat(body[-1:], n_tail, 0)])

    az = np.radians(VIEWS[view])
    # camera at azimuth az from the lifter's front, turning toward their left; level, CAM_H high
    away = -np.array([np.cos(az), np.sin(az), 0.0])  # camera viewing direction
    up = np.array([0.0, 0.0, 1.0])
    right_img = np.cross(away, up)  # physically consistent (unmirrored) image-right
    down = -up

    frames = []
    for i, P in enumerate(body):  # P (3, 25) metres, body coords, feet at origin
        x_c = right_img @ P
        y_c = down @ P + cam_h  # camera at cam_h, looking level
        z_c = away @ P + CAM_DIST  # depth from camera
        u = W / 2 + F * x_c / z_c + rng.normal(0, noise_px, 25)
        v = H / 2 + F * y_c / z_c + rng.normal(0, noise_px, 25)
        hip = (P[:, 9] + P[:, 12]) / 2
        hz = away @ hip + CAM_DIST
        lms, world = [], []
        for mi in range(33):
            b = _MP_FROM_B25[mi]
            dz = (z_c[b] - hz)
            vis = 0.8 if view != "front" and dz > 0.05 else 0.95  # far side: partly hidden
            yo = 0.03 * F / z_c[b] if mi in (9, 10) else 0.0  # mouth a little below the nose
            lms.append([round(float(u[b] / W), 5), round(float((v[b] + yo) / H), 5),
                        round(float(dz * F / (CAM_DIST * W)), 5), vis])
            rel = P[:, b] - hip
            # monocular 3D is least sure about depth: depth noise is twice the in-plane noise
            wn = rng.normal(0, world_noise, 3) * np.array([1.0, 1.0, 2.0])
            axes = (right_img, down, away)
            world.append([round(float(ax @ rel + n), 4) for ax, n in zip(axes, wn, strict=True)])
        frames.append({"t": round(i * 1000.0 / FPS, 2), "lms": lms, "world": world})
    return {"w": W, "h": H, "fps": FPS, "frames": frames,
            "gt": {"thigh": round(gt_thigh, 2), "lean": round(gt_lean, 2)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pickle", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--noise", type=float, default=2.0, help="2D keypoint noise, px (sd)")
    ap.add_argument("--world-noise", type=float, default=0.01,
                    help="3D landmark noise, m (sd; doubled along the camera's depth axis)")
    ap.add_argument("--cam-height", type=float, default=CAM_H, help="phone height, m")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    labels, poses = load(a.pickle)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    keys = [tuple(r[:4]) for r in labels]
    order: dict[tuple[str, ...], list[int]] = {}
    for i, k in enumerate(keys):
        order.setdefault(k, []).append(i)
    subjects = sorted({k[1] for k in order})
    sid = {s: f"S{n + 1}" for n, s in enumerate(subjects)}  # anonymise names
    n = 0
    for (act, subj, lab, rep), idx in sorted(order.items()):
        if act != "SQUAT" or int(lab) not in SQUAT_LABELS:
            continue
        seq = poses[idx]
        fault = SQUAT_LABELS[int(lab)]
        for view in VIEWS:
            clip = render(seq, view, a.noise, rng, world_noise=a.world_noise, cam_h=a.cam_height)
            clip.update(subject=sid[subj], exercise="squat", view=view, fault=fault,
                        quality="good" if fault == "correct" else "bad", source=f"ec3d:{lab}:{rep}")
            (a.out / f"{sid[subj]}_{fault}_{int(rep):02d}_{view}.json").write_text(json.dumps(clip))
            n += 1
    print(f"wrote {n} clips ({len(subjects)} subjects, {len(VIEWS)} views) to {a.out}")


if __name__ == "__main__":
    main()
