"""The entries of one part of ``uk/checks.json``, for tests."""

from __future__ import annotations

from functools import cache

from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import part_manifest


@cache
def uk_part_ids(part: str) -> tuple[str, ...]:
    """The ids of ``part``'s entries (``spine``, ``calibration``,
    ``national``, ``local`` or ``local_diagnostic``), in file order."""

    return tuple(
        entry.id for entry in part_manifest(load_country_spec("uk").gates, part).gates
    )


def every_condition_holds(gates) -> dict[str, bool] | None:
    """The run conditions of ``gates`` with each condition true, as a build
    whose entries all apply states them, or None when no entry uses one."""

    return {
        entry.applies_when.condition: True
        for entry in gates.gates
        if entry.applies_when is not None
    } or None


def evaluate_uk_end_stages(gates, context, *, registry):
    """Evaluate every ``.end`` stage of a UK manifest with one context, with
    every condition true.

    Returns one report holding their outcomes in declared order: the
    entries of ``calibration.end``, ``national.end``, ``local.end`` and
    ``local_diagnostic.end``, which one ``terminal`` phase held before
    1.1 · 4.
    """
    from microcosm.build.gate_battery import GatePhaseReport, evaluate_phase

    conditions = every_condition_holds(gates)
    outcomes = []
    for stage in gates.phases:
        if stage.endswith(".end"):
            outcomes.extend(
                evaluate_phase(
                    gates, stage, context, registry=registry, conditions=conditions
                ).outcomes
            )
    return GatePhaseReport("end", tuple(outcomes))


__all__ = [name for name in globals() if not name.startswith("__")]
