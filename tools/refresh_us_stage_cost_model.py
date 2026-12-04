"""Refresh the US per-stage cost model from builds' telemetry (tracker task
2.6 · 1).

Interface only; nothing is read or written yet.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

DEFAULT_MODEL = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "stage_cost_model.json"
)


def main(argv: Sequence[str] | None = None) -> int:
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
