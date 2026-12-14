"""Command line: ``onset analyze``, ``onset synth``, ``onset live``, ``onset bench``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from onset.pipeline import PipelineConfig, SetReport, analyze


def _print_summary(rep: SetReport) -> None:
    print(f"view: {rep.view} (hip-width ratio {rep.hip_width_ratio:.2f}), "
          f"facing {rep.facing}, measuring the {rep.primary_side} leg")  # fmt: skip
    print(f"reps: {rep.n_reps}")
    for w in rep.warnings:
        print(f"  note: {w}")
    hdr = f"{'rep':>3} {'ecc s':>6} {'con s':>6} {'knee°':>6} {'hip°':>6} {'lean°':>6} " \
          f"{'heel°':>6} {'parallel':>8}"  # fmt: skip
    print(hdr)

    def f(v: float | None) -> str:
        return f"{v:6.1f}" if v is not None else "     -"

    for m in rep.reps:
        if not m.reliable:
            print(f"{m.index:>3}  withheld: {m.withheld['all']}")
            continue
        par = "-" if m.reached_parallel is None else ("yes" if m.reached_parallel else "no")
        print(f"{m.index:>3} {m.ecc_s:6.2f} {m.con_s:6.2f} {f(m.peak_knee_flexion_deg)} "
              f"{f(m.peak_hip_flexion_deg)} {f(m.max_trunk_lean_deg)} {f(m.heel_lift_deg)} "
              f"{par:>8}{'  (partial)' if m.partial else ''}")  # fmt: skip


def cmd_analyze(a: argparse.Namespace) -> None:
    from onset.pose.sequence import PoseSequence

    src = Path(a.input)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".npz":
        seq = PoseSequence.load(src)
    else:
        from onset.pose.backends import make_backend
        from onset.pose.extract import extract_sequence

        res = extract_sequence(src, make_backend(a.backend), a.max_frames)
        seq = res.sequence
        seq.save(out / f"{src.stem}.keypoints.npz")
        print(f"pose: {res.infer_ms.mean():.1f} ms/frame ({1000 / res.infer_ms.mean():.1f} FPS)")
    rep = analyze(seq, PipelineConfig(filter=a.filter))
    (out / f"{src.stem}.report.json").write_text(rep.to_json(include_angles=True))
    _print_summary(rep)
    if a.overlay and src.suffix != ".npz":
        from onset.viz import render_overlay

        p = render_overlay(src, seq, rep, out / f"{src.stem}.overlay.mp4")
        print(f"overlay: {p}")
    print(f"report: {out / f'{src.stem}.report.json'}")


def cmd_synth(a: argparse.Namespace) -> None:
    from onset.synth import NoiseSpec, SquatSpec, make_set

    spec = SquatSpec(n_reps=a.reps, seed=a.seed, fatigue_from=a.fatigue_from,
                     depth_loss_deg=20.0 if a.fatigue_from is not None else 0.0,
                     lean_gain_deg=10.0 if a.fatigue_from is not None else 0.0)  # fmt: skip
    seq, _ = make_set(spec, NoiseSpec(seed=a.seed + 1))
    seq.save(a.out)
    print(f"wrote {a.out} ({seq.n_frames} frames, synthetic)")


def cmd_live(a: argparse.Namespace) -> None:
    """Webcam: causal filtering + online rep detection; prints each rep as it finishes."""
    import time

    import cv2
    import numpy as np

    from onset.pose.angles import compute_angles
    from onset.pose.backends import make_backend
    from onset.pose.extract import select_subject
    from onset.reps.segment import OnlineRepDetector, depth_signal
    from onset.signal.filters import OneEuro

    be = make_backend(a.backend)
    cap = cv2.VideoCapture(a.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    filt = OneEuro(fs=fps, min_cutoff=2.0, beta=0.1)
    det = OnlineRepDetector(fs=fps)
    facing: float | None = None
    prev = None
    n = 0
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = int((time.perf_counter() - t0) * 1000)
            dets = be(np.asarray(frame, dtype=np.uint8), ts)
            k = select_subject(dets, prev)
            if k is None:
                continue
            d = dets[k]
            prev = np.nanmean(d.xy, axis=0)
            xy = filt.step(np.where(d.scores[:, None] >= 0.3, d.xy, np.nan))[None]
            if facing is None:
                from onset.pose.angles import facing_sign
                facing = facing_sign(xy)
            ang = compute_angles(xy, ("right knee", "left knee", "right hip", "left hip"), facing)
            rep = det.step(float(depth_signal(ang)[0]))
            if rep is not None:
                n += 1
                print(f"rep {n}: depth {rep.peak:.0f} deg, down {rep.ecc_s:.2f} s, "
                      f"up {rep.con_s:.2f} s", flush=True)  # fmt: skip
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="onset", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="analyze a squat video or a keypoint .npz")
    p.add_argument("input")
    p.add_argument("--backend", default="rtmpose",
                   help="rtmpose | rtmpose-lightweight | rtmpose-det5 | mediapipe | mediapipe-lite")
    p.add_argument("--filter", default="butter_zero_phase")
    p.add_argument("--out", default="out")
    p.add_argument("--overlay", action="store_true", help="also render a skeleton overlay video")
    p.add_argument("--max-frames", type=int, default=None)
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("synth", help="write a synthetic keypoint set (for demos/tests)")
    p.add_argument("out")
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fatigue-from", type=int, default=None)
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("live", help="webcam rep detection (causal pipeline)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--backend", default="rtmpose-lightweight-det5")
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("export-landmarks", help="video -> landmark JSON (web-engine eval)")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subject", required=True, help="subject id (evaluation holds subjects out)")
    p.add_argument("--exercise", default="squat")
    p.add_argument("--labels", help='faulty checks per rep, e.g. "1:depth;3:depth,torso"')
    p.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    p.set_defaults(fn=lambda a: print(__import__("onset.export", fromlist=["x"]).write_export(
        a.video, a.out, a.subject, a.exercise, a.labels, a.variant)))

    p = sub.add_parser("bench", help="reproduce a results table: filters | reps | pose")
    p.add_argument("table", choices=["filters", "reps", "floor", "pose"])
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: __import__(f"onset.bench.{a.table}", fromlist=["main"]).main(
        *([a.rest] if a.table == "pose" else [])))

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, FileNotFoundError) as e:
        # User-facing failures (no legs in frame, unreadable video) get a reason, not a trace.
        print(f"onset: {e}", file=sys.stderr)
        raise SystemExit(2) from e


if __name__ == "__main__":
    main()
    sys.exit(0)
