"""Export the trained squat TCNs for deployment, and check every export against PyTorch.

- web: BatchNorm folded into the convolutions, per-channel int8 weights, JSON (pure-TS inference)
- ONNX (fp32) for servers / other runtimes, checked with ONNX Runtime, with CPU latency
- Core ML (.mlpackage) for iOS, checked with coremltools' predictor on macOS
- golden file so the TypeScript features and inference are tested against Python

    python -m onset.ml.export --models out/ml --clips data/ec3d --web web/public/models \\
        --golden web/src/lib/ml/__golden__/tcn_golden.json --out results/tcn_export.md
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import erf

from onset.ml.data import LEAD, TAIL, personal_test, test_set
from onset.ml.features import CLASSES, JOINTS, rep_features
from onset.ml.tcn import TCN

KINDS = ("general", "personal")


def load(models: Path, kind: str) -> tuple[TCN, dict[str, Any]]:
    ck = torch.load(models / f"{kind}.pt", weights_only=True)
    cfg = ck["cfg"]
    m = TCN(in_ch=cfg["in_ch"], ch=cfg["ch"], dropout=cfg["dropout"], vel=cfg["vel"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, cfg


def fold(conv: Any, bn: Any) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().numpy().astype(np.float64)
    b = conv.bias.detach().numpy().astype(np.float64)
    if bn is not None:
        s = bn.weight.detach().numpy() / np.sqrt(bn.running_var.detach().numpy() + bn.eps)
        w = w * s.reshape((-1,) + (1,) * (w.ndim - 1))
        b = (b - bn.running_mean.detach().numpy()) * s + bn.bias.detach().numpy()
    return w, b


def quantize(w: np.ndarray, b: np.ndarray, dil: int = 1) -> dict[str, Any]:
    """Symmetric per-output-channel int8."""
    w3 = w.reshape(w.shape[0], w.shape[1], -1)
    scale = np.maximum(np.abs(w3).reshape(w3.shape[0], -1).max(axis=1), 1e-12) / 127.0
    q = np.clip(np.round(w3 / scale[:, None, None]), -127, 127).astype(np.int8)
    return {"w": base64.b64encode(q.tobytes()).decode(), "scale": [float(v) for v in scale],
            "bias": [float(v) for v in b], "shape": list(w3.shape), "dil": dil}


def layers_of(m: Any) -> dict[str, dict[str, Any]]:
    L = {"inp": quantize(*fold(m.inp[0], m.inp[1]))}
    for i, blk in enumerate(m.blocks):
        d = blk.net[0].dilation[0]
        L[f"b{i}c1"] = quantize(*fold(blk.net[0], blk.net[1]), dil=d)
        L[f"b{i}c2"] = quantize(*fold(blk.net[4], blk.net[5]), dil=d)
    L["head"] = quantize(*fold(m.head, None))
    return L


# ------------------------------------------------- numpy reference of the web inference
def _deq(layer: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    q = np.frombuffer(base64.b64decode(layer["w"]), dtype=np.int8).reshape(layer["shape"])
    return q * np.array(layer["scale"])[:, None, None], np.array(layer["bias"]), layer["dil"]


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, dil: int) -> np.ndarray:
    out_c, _, k = w.shape
    T = x.shape[1]
    half = (k - 1) // 2 * dil
    xp = np.pad(x, ((0, 0), (half, half)))
    y = np.tile(b[:, None], (1, T)).astype(np.float64)
    for kk in range(k):
        y += w[:, :, kk] @ xp[:, kk * dil: kk * dil + T]
    return y


def _gelu(x: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * x * (1 + erf(x / np.sqrt(2))))


def np_logits(layers: dict[str, dict[str, Any]], x: np.ndarray, vel: bool) -> np.ndarray:
    if vel:
        v = np.concatenate([x[:, 1:2] - x[:, 0:1], x[:, 1:] - x[:, :-1]], axis=1) * 10
        x = np.concatenate([x, v])
    h = _gelu(_conv(x, *_deq(layers["inp"])))
    for i in range(4):
        a = _gelu(_conv(h, *_deq(layers[f"b{i}c1"])))
        h = _gelu(h + _conv(a, *_deq(layers[f"b{i}c2"])))
    w, b, _ = _deq(layers["head"])
    return np.asarray(w[:, :, 0] @ h.mean(axis=1) + b)


# ------------------------------------------------- export + checks
def run(a: argparse.Namespace) -> None:
    import coremltools as ct
    import onnxruntime as ort

    meta = json.loads((a.models / "meta.json").read_text())
    evals = json.loads((a.models / "eval.json").read_text()) if (a.models / "eval.json").exists() else {}
    tests = {k: test_set(a.clips / f"clips_{k}") for k in ("n5", "n8", "n5_hip")}
    a.web.mkdir(parents=True, exist_ok=True)
    rep_lines = ["# Squat TCN: deployment exports", "",
                 "Every export is checked against the PyTorch model on all 396 EC3D test clips "
                 "(5 px, 8 px, hip-height sets). Latency: one rep, batch 1, Apple M4 CPU.", "",
                 "| model | format | size | agrees with PyTorch (top class) | max prob. difference | latency p50 / p95 |",
                 "|---|---|---|---|---|---|"]
    golden: dict[str, Any] = {"clips": []}
    for kind in KINDS:
        m, cfg = load(a.models, kind)
        T = meta[kind]["temperature"]
        inputs = []
        for clips in tests.values():
            if kind == "general":
                inputs += [c.x for c in clips]
            else:
                inputs += [xs[0] for xs in personal_test(clips, draws=1)]
        X = np.stack(inputs).astype(np.float32)
        with torch.no_grad():
            z_t = m(torch.tensor(X)).numpy().astype(np.float64)

        def probs(z: np.ndarray, temp: float = T) -> np.ndarray:
            e = np.exp((z - z.max(1, keepdims=True)) / temp)
            return np.asarray(e / e.sum(1, keepdims=True))

        p_t = probs(z_t)
        n_params = sum(p.numel() for p in m.parameters())
        rep_lines.append(f"| {kind} | PyTorch fp32 | {n_params * 4 / 1024:.0f} KB ({n_params:,} params) | — | — | "
                         f"{lat(lambda x: m(torch.tensor(x)), X[:1])} |")  # noqa: B023

        # web: folded + int8
        layers = layers_of(m)
        web = {"kind": kind, "classes": CLASSES, "temperature": T, "abstain_below": meta[kind]["abstain_below"],
               "in_ch": cfg["in_ch"], "vel": cfg["vel"], "layers": layers, "eval": evals.get(kind, {})}
        path = a.web / f"squat_tcn_{kind}.json"
        path.write_text(json.dumps(web, separators=(",", ":")))
        z_q = np.stack([np_logits(layers, x.astype(np.float64), cfg["vel"]) for x in X])
        p_q = probs(z_q)
        int8_bytes = sum(len(base64.b64decode(v["w"])) for v in layers.values())
        rep_lines.append(f"| {kind} | web: BN folded, int8 per-channel, JSON | {path.stat().st_size / 1024:.0f} KB "
                         f"({int8_bytes / 1024:.0f} KB of int8 weights) | {(p_q.argmax(1) == p_t.argmax(1)).mean():.1%} | "
                         f"{np.abs(p_q - p_t).max():.3f} | see TypeScript test |")

        # ONNX
        onnx_path = a.models / f"squat_tcn_{kind}.onnx"
        torch.onnx.export(m, (torch.tensor(X[:1]),), str(onnx_path), input_names=["x"], output_names=["logits"],
                          dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        z_o = sess.run(None, {"x": X})[0].astype(np.float64)
        p_o = probs(z_o)
        rep_lines.append(f"| {kind} | ONNX fp32 (ONNX Runtime) | {onnx_path.stat().st_size / 1024:.0f} KB | "
                         f"{(p_o.argmax(1) == p_t.argmax(1)).mean():.1%} | {np.abs(p_o - p_t).max():.1e} | "
                         f"{lat(lambda x: sess.run(None, {'x': x}), X[:1])} |")  # noqa: B023

        # Core ML
        try:
            traced = torch.jit.trace(m, torch.tensor(X[:1]))  # type: ignore[no-untyped-call]
            ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=X[:1].shape)],
                            convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                            minimum_deployment_target=ct.target.iOS16)
            ml_path = a.models / f"squat_tcn_{kind}.mlpackage"
            ml.save(str(ml_path))
            out_name = ml.get_spec().description.output[0].name
            z_c = np.stack([ml.predict({"x": X[i: i + 1]})[out_name][0] for i in range(len(X))]).astype(np.float64)
            p_c = probs(z_c)
            size = sum(f.stat().st_size for f in ml_path.rglob("*") if f.is_file())
            rep_lines.append(f"| {kind} | Core ML fp32 (.mlpackage, iOS 16+) | {size / 1024:.0f} KB | "
                             f"{(p_c.argmax(1) == p_t.argmax(1)).mean():.1%} | {np.abs(p_c - p_t).max():.1e} | "
                             f"{lat(lambda x: ml.predict({'x': x}), X[:1])} |")  # noqa: B023
        except Exception as e:  # report, don't hide: coremltools may lag the installed torch
            rep_lines.append(f"| {kind} | Core ML | failed: {type(e).__name__}: {str(e)[:120]} | | | |")

        # golden for the TypeScript tests: raw keypoints -> features -> int8 logits
        if kind == "general":
            for c in tests["n5"][::40]:
                raw = clip_xy(a.clips / "clips_n5" / f"{c.name}.json")
                f = rep_features(raw)
                golden["clips"].append({"name": c.name, "raw": np.round(raw.reshape(len(raw), -1), 3).tolist(),
                                        "features": np.round(f, 6).ravel().tolist(),
                                        "logits_general": np.round(np_logits(layers, f.astype(np.float64), True), 5).tolist()})
        else:
            for g in golden["clips"]:
                x = np.array(g["features"], dtype=np.float64).reshape(26, 48)
                ref = np.roll(x, 3, axis=1)  # any reference works for a parity test
                g["ref"] = np.round(ref, 6).ravel().tolist()
                g["logits_personal"] = np.round(np_logits(layers, np.concatenate([x, x - ref]), True), 5).tolist()
    ev = {"people": 4, "reps": 132,
          "rules_f1": round(evals["rules"]["macro_f1_5"], 3), "general_f1": round(evals["general"]["macro_f1_5"], 3),
          "personal_f1": round(evals["personal"]["macro_f1_5"], 3),
          "rules_f1_3": round(evals["rules"]["macro_f1_3"], 3), "general_f1_3": round(evals["general"]["macro_f1_3"], 3),
          "personal_f1_3": round(evals["personal"]["macro_f1_3"], 3),
          "personal_answered": round(evals["personal"]["answered"], 3),
          "personal_acc_answering": round(evals["personal"]["accuracy_when_answering"], 3),
          "ece_raw": round(evals["personal"]["ece_raw"], 3), "ece_cal": round(evals["personal"]["ece_calibrated"], 3),
          "web_kb": round(max((a.web / f"squat_tcn_{k}.json").stat().st_size for k in KINDS) / 1024),
          "source": "results/tcn_eval.md, results/tcn_export.md"}
    a.evidence.write_text(json.dumps(ev, indent=1))
    a.golden.parent.mkdir(parents=True, exist_ok=True)
    a.golden.write_text(json.dumps(golden, separators=(",", ":")))
    rep_lines += ["", "The web model is what the app runs: int8 weights are dequantized once at load, then a "
                  "pure-TypeScript forward pass (no ML runtime download). TypeScript parity and latency are "
                  "checked in web/src/lib/ml/tcn.test.ts.", ""]
    a.out.write_text("\n".join(rep_lines))
    print("\n".join(rep_lines))


def clip_xy(path: Path) -> np.ndarray:
    c = json.loads(path.read_text())
    frames = c["frames"][LEAD: len(c["frames"]) - TAIL]
    return np.array([[[f["lms"][j][0] * c["w"], f["lms"][j][1] * c["h"]] for j in JOINTS] for f in frames])


def lat(fn: Any, x: np.ndarray, n: int = 300) -> str:
    for _ in range(20):
        fn(x)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t) * 1000)
    return f"{np.percentile(ts, 50):.2f} / {np.percentile(ts, 95):.2f} ms"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--web", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, default=Path("web/src/lib/ml/evidence.json"))
    run(ap.parse_args())


if __name__ == "__main__":
    main()
