"""Experiment tracking: MLflow when installed, a JSON run log otherwise.

Every results table row carries the run id that produced it, so any headline
number can be traced back to its parameters, code version and raw metrics.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def git_rev() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()  # fmt: skip
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class Run:
    def __init__(self, run_id: str, backend: Any) -> None:
        self.id = run_id
        self._mlflow = backend
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, float] = {}

    def log_params(self, **p: Any) -> None:
        self.params.update(p)
        if self._mlflow:
            self._mlflow.log_params({k: str(v)[:500] for k, v in p.items()})

    def log_metrics(self, prefix: str = "", **m: float) -> None:
        clean = {f"{prefix}{k}".replace("@", "_at_"): float(v) for k, v in m.items()}
        self.metrics.update(clean)
        if self._mlflow:
            self._mlflow.log_metrics(clean)

    def log_artifact(self, path: str | Path) -> None:
        if self._mlflow:
            self._mlflow.log_artifact(str(path))


@contextmanager
def run(experiment: str, name: str) -> Iterator[Run]:
    try:
        import mlflow as _mlflow
    except ImportError:
        _mlflow = None  # type: ignore[assignment]
    mlflow: Any = _mlflow
    if mlflow is not None:
        # mlflow-skinny has no SQL store; a local file store needs no server and is
        # enough for a single-author repo. Point MLFLOW_TRACKING_URI at a server to share.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri()))
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=name) as active:
            r = Run(active.info.run_id, mlflow)
            r.log_params(git_rev=git_rev())
            yield r
        return
    r = Run(uuid.uuid4().hex, None)
    r.log_params(git_rev=git_rev())
    yield r
    log = ROOT / "results" / "runs"
    log.mkdir(parents=True, exist_ok=True)
    (log / f"{r.id}.json").write_text(json.dumps(
        {"experiment": experiment, "name": name, "time": time.time(),
         "params": r.params, "metrics": r.metrics}, indent=2, default=str))  # fmt: skip
