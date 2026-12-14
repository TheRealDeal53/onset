"""Shared helpers for result tables."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from onset.tracking import ROOT

RESULTS = ROOT / "results"


def write_table(name: str, rows: Sequence[dict[str, Any]], title: str, note: str) -> Path:
    """Write results/<name>.csv and results/<name>.md (markdown table)."""
    RESULTS.mkdir(exist_ok=True)
    cols = list(rows[0].keys())
    with (RESULTS / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"
        return str(v)

    lines = [f"## {title}", "", note, "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]  # fmt: skip
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    md = RESULTS / f"{name}.md"
    md.write_text("\n".join(lines) + "\n")
    return md
