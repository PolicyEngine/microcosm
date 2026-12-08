"""Runs inside the throwaway environment of ``release_simulation`` (outline).

Tracker 7b · 7. This outline names the script's interface so that its tests
fail on their assertions; the next commit implements it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_sample(
    source: Path, target: Path, *, households: int, seed: int
) -> dict[str, Any]:
    return {}


def stored_year(source: Path) -> int:
    return 0
