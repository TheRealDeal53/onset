# Squat TCN: deployment exports

Every export is checked against the PyTorch model on all 396 EC3D test clips (5 px, 8 px, hip-height sets). Latency: one rep, batch 1, Apple M4 CPU.

| model | format | size | agrees with PyTorch (top class) | max prob. difference | latency p50 / p95 |
|---|---|---|---|---|---|
| general | PyTorch fp32 | 107 KB (27,269 params) | — | — | 4.40 / 12.98 ms |
| general | web: BN folded, int8 per-channel, JSON | 47 KB (26 KB of int8 weights) | 99.2% | 0.055 | see TypeScript test |
| general | ONNX fp32 (ONNX Runtime) | 111 KB | 100.0% | 1.6e-06 | 0.23 / 1.17 ms |
| general | Core ML fp32 (.mlpackage, iOS 16+) | 123 KB | 100.0% | 1.5e-06 | 0.48 / 0.76 ms |
| personal | PyTorch fp32 | 113 KB (28,933 params) | — | — | 2.66 / 3.88 ms |
| personal | web: BN folded, int8 per-channel, JSON | 49 KB (27 KB of int8 weights) | 100.0% | 0.069 | see TypeScript test |
| personal | ONNX fp32 (ONNX Runtime) | 118 KB | 100.0% | 2.8e-06 | 0.15 / 0.77 ms |
| personal | Core ML fp32 (.mlpackage, iOS 16+) | 130 KB | 100.0% | 2.5e-06 | 0.26 / 0.55 ms |

The web model is what the app runs: int8 weights are dequantized once at load, then a pure-TypeScript forward pass (no ML runtime download). TypeScript parity and latency are checked in web/src/lib/ml/tcn.test.ts.
