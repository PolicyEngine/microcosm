"""The resource plan a US build command runs under (tracker task 1.8 · 4).

The interface only: every function records nothing yet.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from microcosm.build import host_resources

__all__ = [
    "INVOCATION_PLANS_SCHEMA_VERSION",
    "RESOURCE_PLAN_SCHEMA_VERSION",
    "THREAD_SETTING",
    "THREAD_VARIABLES",
    "BatchSize",
    "invocation_plans",
    "merged_invocations",
    "read_invocation_plans",
    "record_invocation_plan",
    "resource_plan",
]

RESOURCE_PLAN_SCHEMA_VERSION: Final = 1
INVOCATION_PLANS_SCHEMA_VERSION: Final = 1
THREAD_SETTING: Final = ""
THREAD_VARIABLES: Final = ()


@dataclass(frozen=True)
class BatchSize:
    option: str
    value: int | None

    def record(self) -> dict[str, object]:
        return {}


def resource_plan(
    budget: host_resources.ResourceBudget,
    *,
    options: object | None = None,
    environment: Mapping[str, str] | None = None,
    batch_size: BatchSize | None = None,
    post_export_workers: Mapping[str, object] | None = None,
) -> dict[str, object]:
    return {}


def merged_invocations(
    earlier: Sequence[Mapping[str, Any]], latest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [dict(entry) for entry in earlier]


def read_invocation_plans(path: Path | str) -> list[dict[str, Any]]:
    return []


def invocation_plans(entries: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    return {}


def record_invocation_plan(
    path: Path | str,
    plan: Mapping[str, object],
    *,
    stages: Sequence[str],
    telemetry_run_id: str | None = None,
    started_at: str | None = None,
) -> list[dict[str, Any]]:
    return []
