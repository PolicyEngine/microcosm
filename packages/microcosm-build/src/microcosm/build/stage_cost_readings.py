"""Readings of each stage's costs from a collector run document (tracker task
2.6 · 1).

Interface only; nothing is read yet.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from microcosm.build.stage_cost_model import KeyedReading


@dataclass(frozen=True)
class RunReadings:
    run_id: str | None
    started_at: str | None
    readings: tuple[KeyedReading, ...]
    skipped: str | None


def readings_from_run(document: Mapping[str, object]) -> RunReadings:
    return RunReadings(run_id=None, started_at=None, readings=(), skipped=None)
