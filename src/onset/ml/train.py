"""Nested leave-one-subject-out evaluation of the squat-fault TCN (general and personal).

For each held-out person (outer fold), using only the other 3 people:
  1. inner leave-one-out picks the setting from GRID and gives out-of-fold logits, used to fit a
     temperature (calibration) and an abstention cut-off;
  2. train on all 3 with several seeds, predict the held-out person's fixed front / side / 45°
     clips, average the calibrated probabilities (seed ensemble).
Two models: "general" sees one rep; "personal" also sees the mean of 2 of the lifter's own good
reps from the same camera (the app's calibration step). The rule engine's verdicts on the very
same clips are the baseline. Every fit is tracked in MLflow.

    python -m onset.ml.train --pickle data/ec3d/data_3D.pickle --clips data/ec3d \\
        --out results/tcn_eval.md --models out/ml
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from onset.ml.data import Rep, TestClip, load_reps, personal_test, test_set, train_set
from onset.ml.features import CLASSES
from onset.ml.tcn import TCN

VARIANTS = {"n5": "5 px / phone at 0.9 m", "n8": "8 px / phone at 0.9 m", "n5_hip": "5 px / phone at hip height"}
RULE_CLASSES = [0, 2, 3]  # the rules can only say correct, knees_in or shallow


# ---------------------------------------------------------------- training
DEFAULT_CFG: dict[str, Any] = {"ch": 32, "dropout": 0.2, "epochs": 30, "lr": 3e-3, "k": 40, "vel": True,
                               "wd": 1e-2, "mixup": 0.4}
GRID: list[dict[str, Any]] = [{"epochs": 15}, {"epochs": 30}, {"epochs": 30, "ch": 64}]
KINDS = ("general", "personal")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def fit(X: np.ndarray, y: np.ndarray, seed: int, cfg: dict[str, Any]) -> TCN:
    torch.manual_seed(seed)
    model = TCN(in_ch=cfg.get("in_ch", 26), ch=cfg["ch"], dropout=cfg["dropout"], vel=cfg["vel"]).to(DEVICE)
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    weight = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    xt, yt = torch.tensor(X, device=DEVICE), torch.tensor(y, device=DEVICE)
    bs = 128
    steps = cfg["epochs"] * ((len(X) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(len(X), generator=gen).to(DEVICE)
        for i in range(0, len(X), bs):
            idx = perm[i: i + bs]
            opt.zero_grad()
            xb, yb = xt[idx], yt[idx]
            if cfg["mixup"] > 0:  # mixup: blend pairs of reps and their labels
                lam = float(rng.beta(cfg["mixup"], cfg["mixup"]))
                j = torch.randperm(len(idx), generator=gen).to(DEVICE)
                out = model(lam * xb + (1 - lam) * xb[j])
                loss = lam * loss_fn(out, yb) + (1 - lam) * loss_fn(out, yb[j])
            else:
                loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model.cpu()


def logits_of(model: TCN, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return np.asarray(model(torch.tensor(X)).numpy(), dtype=np.float64)


# ---------------------------------------------------------------- metrics
def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return np.asarray(e / e.sum(axis=1, keepdims=True))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising negative log-likelihood (grid search, log scale)."""
    best_t, best = 1.0, np.inf
    for t in np.exp(np.linspace(np.log(0.3), np.log(8), 120)):
        p = softmax(z / t)
        nll = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def f1s(y: np.ndarray, pred: np.ndarray, classes: list[int]) -> dict[int, float]:
    out = {}
    for c in classes:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        out[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return out


def macro_f1(y: np.ndarray, pred: np.ndarray, classes: list[int]) -> float:
    return float(np.nanmean(list(f1s(y, pred, classes).values())))


def abstain_threshold(p: np.ndarray, y: np.ndarray, target: float = 0.9) -> float:
    """Lowest confidence cut-off whose accepted predictions reach `target` accuracy."""
    conf, ok = p.max(axis=1), p.argmax(axis=1) == y
    for t in np.linspace(0.2, 0.99, 80):
        m = conf >= t
        if m.sum() >= 5 and ok[m].mean() >= target:
            return float(t)
    return 0.99


def rule_pred(entry: dict[str, Any]) -> int:
    """Rule verdict -> class: the worst flagged check decides; nothing flagged = correct."""
    flagged = [(v.get("sub", 1.0), k) for k, v in entry["checks"].items() if v["status"] in ("warn", "fault")]
    if not entry["scored"] or not flagged:
        return 0
    worst = min(flagged)[1]
    return 3 if worst == "depth" else 2  # depth -> shallow; knees / knees3d -> knees_in


# ---------------------------------------------------------------- experiment
def inputs(kind: str, clips: list[TestClip], seed: int) -> list[np.ndarray]:
    """Per clip, a stack of model inputs (1 for general; 3 reference draws for personal)."""
    if kind == "general":
        return [c.x[None] for c in clips]
    return [np.stack(xs) for xs in personal_test(clips, seed=seed)]


def predict(model: TCN, xs: list[np.ndarray]) -> np.ndarray:
    """Mean logits over each clip's inputs -> (n, 5)."""
    flat = np.concatenate(xs)
    z = logits_of(model, flat)
    out, i = [], 0
    for x in xs:
        out.append(z[i: i + len(x)].mean(0))
        i += len(x)
    return np.stack(out)


def train_kind(reps: list[Rep], subjects: set[str], kind: str, cfg: dict[str, Any], seed: int) -> TCN:
    X, y = train_set(reps, subjects, cfg["k"], seed, personal=kind == "personal")
    return fit(X, y, seed, {**cfg, "in_ch": X.shape[1]})


def run(args: argparse.Namespace) -> None:
    import mlflow

    t0 = time.time()
    reps: list[Rep] = load_reps(args.pickle)
    subjects = sorted({r.subject for r in reps})
    tests: dict[str, list[TestClip]] = {k: test_set(args.clips / f"clips_{k}") for k in VARIANTS}
    rules = {k: json.loads((args.clips / f"clips_{k}.rules.json").read_text()) for k in VARIANTS}
    args.models.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # same local store as onset.tracking
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", args.mlruns.resolve().as_uri()))
    mlflow.set_experiment("onset-squat-tcn")

    # probs[kind][variant][seed] -> (n_clips, 5) calibrated; raw = uncalibrated
    probs = {kd: {k: {sd: np.zeros((len(tests[k]), 5)) for sd in args.seeds} for k in VARIANTS} for kd in KINDS}
    raw = {kd: {k: {sd: np.zeros((len(tests[k]), 5)) for sd in args.seeds} for k in VARIANTS} for kd in KINDS}
    chosen: dict[str, list[str]] = {kd: [] for kd in KINDS}
    temps: dict[str, list[float]] = {kd: [] for kd in KINDS}
    oof: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {kd: [] for kd in KINDS}
    for s in subjects:
        train_subj = set(subjects) - {s}
        for kind in KINDS:
            with mlflow.start_run(run_name=f"{kind}-heldout-{s}"):
                # 1. inner leave-one-out on the training people only: pick a setting, keep its logits
                best: tuple[float, dict[str, Any], np.ndarray, np.ndarray] = (-1.0, {}, np.zeros(0), np.zeros(0))
                for g in GRID:
                    cfg = {**DEFAULT_CFG, **g}
                    zs, ys = [], []
                    for i in sorted(train_subj):
                        m = train_kind(reps, train_subj - {i}, kind, cfg, args.seeds[0])
                        held = [c for c in tests["n5"] if c.subject == i]
                        zs.append(predict(m, inputs(kind, held, args.seeds[0])))
                        ys.append(np.array([c.label for c in held]))
                    z_in, y_in = np.concatenate(zs), np.concatenate(ys)
                    score = macro_f1(y_in, z_in.argmax(1), list(range(5)))
                    mlflow.log_metric(f"inner_f1_{'_'.join(f'{a}{b}' for a, b in g.items())}", score)
                    if score > best[0]:
                        best = (score, cfg, z_in, y_in)
                _, cfg, z_in, y_in = best
                temp = fit_temperature(z_in, y_in)
                temps[kind].append(temp)
                chosen[kind].append(json.dumps({a: cfg[a] for a in GRID[-1]}))
                oof[kind].append((softmax(z_in / temp), y_in))
                mlflow.log_params({**cfg, "kind": kind, "heldout": s, "temperature": round(temp, 3),
                                   "split": "nested leave-one-subject-out", "seeds": str(args.seeds)})
                # 2. train on all 3 training people, predict the held-out person
                for seed in args.seeds:
                    model = train_kind(reps, train_subj, kind, cfg, seed)
                    for k in VARIANTS:
                        idx = [j for j, c in enumerate(tests[k]) if c.subject == s]
                        z = predict(model, inputs(kind, [tests[k][j] for j in idx], seed))
                        raw[kind][k][seed][idx] = softmax(z)
                        probs[kind][k][seed][idx] = softmax(z / temp)
                y_s = np.array([c.label for c in tests["n5"] if c.subject == s])
                idx5 = [j for j, c in enumerate(tests["n5"]) if c.subject == s]
                ens = np.mean([probs[kind]["n5"][sd][idx5] for sd in args.seeds], axis=0)
                mlflow.log_metric("heldout_macro_f1_n5", macro_f1(y_s, ens.argmax(1), list(range(5))))
            print(f"{s} {kind} done ({cfg['epochs']} ep, {cfg['ch']} ch), {time.time() - t0:.0f} s", flush=True)

    # deployable models: all 4 people, the setting chosen most often, calibration from out-of-fold data
    meta: dict[str, Any] = {"classes": CLASSES, "features": "onset.ml.features.rep_features (26 x 48)",
                            "trained_on": "EC3D, 4 people, 132 reps"}
    for kind in KINDS:
        g = json.loads(max(set(chosen[kind]), key=chosen[kind].count))
        cfg = {**DEFAULT_CFG, **g}
        model = train_kind(reps, set(subjects), kind, cfg, args.seeds[0])
        torch.save({"state": model.state_dict(), "cfg": {**cfg, "in_ch": 52 if kind == "personal" else 26}},
                   args.models / f"{kind}.pt")
        cal = np.concatenate([p for p, _ in oof[kind]])
        ycal = np.concatenate([y for _, y in oof[kind]])
        meta[kind] = {"temperature": float(np.median(temps[kind])), "abstain_below": abstain_threshold(cal, ycal),
                      "cfg": cfg, "in_ch": 52 if kind == "personal" else 26}
    (args.models / "meta.json").write_text(json.dumps(meta, indent=1))

    report, metrics = make_report(tests, probs, raw, rules, args, subjects, meta, temps, chosen, time.time() - t0)
    args.out.write_text(report)
    (args.models / "eval.json").write_text(json.dumps(metrics, indent=1))
    with mlflow.start_run(run_name="summary"):
        mlflow.log_artifact(str(args.out))
        mlflow.log_dict(meta, "meta.json")
    print(report)


def ens_of(p: dict[int, np.ndarray]) -> np.ndarray:
    return np.asarray(np.mean(list(p.values()), axis=0))


def make_report(tests: dict[str, list[TestClip]], probs: dict[str, Any], raw: dict[str, Any],
                rules: dict[str, dict[str, Any]], args: argparse.Namespace, subjects: list[str],
                meta: dict[str, Any], temps: dict[str, list[float]], chosen: dict[str, list[str]],
                secs: float) -> tuple[str, dict[str, dict[str, float]]]:
    all5 = list(range(5))
    metrics: dict[str, dict[str, float]] = {}
    L = ["# Learned model vs rules: squat faults on people never seen in training (EC3D)", "",
         f"4 people, 132 reps, 5 classes ({', '.join(CLASSES)}). **Nested leave-one-subject-out:** each person is "
         "held out in turn; the model's setting, its calibration temperature and its abstention cut-off are all chosen "
         "by an inner leave-one-out over the other 3 people only. Training renders each rep "
         f"{DEFAULT_CFG['k']}× through a random virtual phone camera (angle −90°…90°, height 0.4–1.3 m, distance 2.2–4 m, "
         "1–8 px noise, tracking glitches); testing uses the held-out person's fixed front / side / 45° clips, "
         "the same clips the rule engine was scored on. "
         f"Seeds {args.seeds} (± is the spread across seeds; the ensemble averages them). "
         f"Run time {secs / 60:.0f} min on an Apple M4 GPU (MPS).", "",
         "- **Rules:** the hand-written engine in the app (fixed thresholds). It only knows 3 of the 5 classes.",
         "- **TCN, general:** temporal convolutional network over the rep's 2D keypoint sequence.",
         "- **TCN, personal:** the same network, also given the mean of 2 of the lifter's own good reps from the same "
         "camera (the app's 2-rep calibration step). The reference reps are never the rep being scored.", "",
         "The 3-class column compares like with like: reps that are correct, knees-in or shallow.", "",
         "| test clips | model | macro-F1, 5 classes | macro-F1, 3 rule classes | accuracy |", "|---|---|---|---|---|"]
    head: dict[str, float] = {}
    for k, name in VARIANTS.items():
        y = np.array([c.label for c in tests[k]])
        three = np.isin(y, RULE_CLASSES)
        rp = np.array([rule_pred(rules[k][c.name]) for c in tests[k]])
        L.append(f"| {name} | rules | {macro_f1(y, rp, all5):.2f} | {macro_f1(y[three], rp[three], RULE_CLASSES):.2f} | {(rp == y).mean():.2f} |")
        if k == "n5":
            head["rules5"] = macro_f1(y, rp, all5)
            metrics["rules"] = {"macro_f1_5": head["rules5"], "macro_f1_3": macro_f1(y[three], rp[three], RULE_CLASSES),
                                "accuracy": float((rp == y).mean())}
        for kind in KINDS:
            p5 = [macro_f1(y, probs[kind][k][sd].argmax(1), all5) for sd in args.seeds]
            e = ens_of(probs[kind][k]).argmax(1)
            L.append(f"| {name} | TCN {kind}, one seed | {np.mean(p5):.2f} ± {np.std(p5):.2f} | "
                     f"{np.mean([macro_f1(y[three], probs[kind][k][sd].argmax(1)[three], RULE_CLASSES) for sd in args.seeds]):.2f} | "
                     f"{np.mean([(probs[kind][k][sd].argmax(1) == y).mean() for sd in args.seeds]):.2f} |")
            L.append(f"| {name} | **TCN {kind}, {len(args.seeds)}-seed ensemble** | **{macro_f1(y, e, all5):.2f}** | "
                     f"{macro_f1(y[three], e[three], RULE_CLASSES):.2f} | {(e == y).mean():.2f} |")
            if k == "n5":
                head[kind] = macro_f1(y, e, all5)
                metrics[kind] = {"macro_f1_5": head[kind], "macro_f1_5_seed_sd": float(np.std(p5)),
                                 "macro_f1_3": macro_f1(y[three], e[three], RULE_CLASSES), "accuracy": float((e == y).mean())}
    L += ["", f"**Headline (5 px noise, phone at 0.9 m):** macro-F1 over 5 classes on unseen people: rules "
          f"{head['rules5']:.2f} → general TCN {head['general']:.2f} → personal TCN {head['personal']:.2f}.", ""]
    k = "n5"
    y = np.array([c.label for c in tests[k]])
    for kind in KINDS:
        pe, pr = ens_of(probs[kind][k]), ens_of(raw[kind][k])
        e = pe.argmax(1)
        L += [f"## TCN {kind} (ensemble, 5 px)", "",
              f"Setting chosen per held-out person: {', '.join(chosen[kind])}.", "",
              "| class | F1 |", "|---|---|"]
        L += [f"| {CLASSES[c]} | {v:.2f} |" for c, v in f1s(y, e, all5).items()]
        L += ["", "| held-out person | macro-F1 |", "|---|---|"]
        for s in subjects:
            m = np.array([c.subject == s for c in tests[k]])
            L.append(f"| {s} | {macro_f1(y[m], e[m], all5):.2f} |")
        L += ["", "| camera angle | macro-F1 | accuracy |", "|---|---|---|"]
        for v in ["front", "side", "diagonal"]:
            m = np.array([c.view == v for c in tests[k]])
            L.append(f"| {v} | {macro_f1(y[m], e[m], all5):.2f} | {(e[m] == y[m]).mean():.2f} |")
        cm = np.zeros((5, 5), dtype=int)
        for a, b in zip(y, e, strict=True):
            cm[a, b] += 1
        L += ["", "Confusion (rows = true, columns = predicted):", "",
              "| | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 5]
        L += [f"| {CLASSES[i]} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(5)]
        tau = meta[kind]["abstain_below"]
        keep = pe.max(1) >= tau
        metrics[kind].update({"ece_raw": ece(pr, y), "ece_calibrated": ece(pe, y), "answered": float(keep.mean()),
                              "accuracy_when_answering": float((e[keep] == y[keep]).mean())})
        L += ["", f"- Calibration error (ECE): {ece(pr, y):.3f} before temperature scaling → {ece(pe, y):.3f} after "
              f"(temperatures {min(temps[kind]):.2f}–{max(temps[kind]):.2f}, each fitted on inner out-of-fold data).",
              f"- Abstention: answer only when calibrated confidence ≥ {tau:.2f} (cut-off set on inner out-of-fold data "
              f"for ≥ 90% accuracy). On held-out people it answers {keep.mean():.0%} of reps at "
              f"{(e[keep] == y[keep]).mean():.0%} accuracy, vs {(e == y).mean():.0%} when it must answer every rep.", ""]
    L += ["## Caveats", "",
          "- 4 people is small: per-person scores swing a lot, and the ± across seeds does not capture that.",
          "- Test clips are EC3D motion-capture poses rendered through a virtual camera with noise, not real phone video.",
          "- EC3D's people performed each fault their own way (one person's \"correct\" reps stop above parallel), "
          "which caps what any general model can learn from 3 people; personal calibration addresses exactly this.", ""]
    return "\n".join(L), metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pickle", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True, help="folder holding clips_n5/, clips_n8/, clips_n5_hip/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--mlruns", type=Path, default=Path("mlruns"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    a.mlruns.mkdir(parents=True, exist_ok=True)
    run(a)


if __name__ == "__main__":
    main()
