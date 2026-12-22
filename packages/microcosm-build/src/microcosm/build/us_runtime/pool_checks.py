"""The names the multispine pool's records give its check verdicts.

``tools/build_us_multispine_pool.py`` opens the ``pool`` part of
``us/checks.json`` around its build (microcosm#1585 item 11) and runs each
stage through :func:`~microcosm.build.check_run.run_stage` where it holds the
stage's evidence. The places in :mod:`~microcosm.build.us_runtime.multispine_pool`
take the tool's check as an argument rather than calling the runner: that
module is in the source digest of the shared checks' bindings, and the check
runner would add every module its registry imports to it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from functools import cache

from microcosm.build.check_run import StageBlockedError, StageResult
from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.battery_bindings import (
    US_CHECK_SPECS,
    us_part_manifest,
)

__all__ = [
    "US_POOL_PART",
    "pool_check_verdicts",
    "pool_end_verdicts",
    "raise_sealed_end_check_errors",
]

US_POOL_PART = "pool"
"""The pool's part of ``us/checks.json``."""

#: The end entries whose results the pool's manifest accepts only as their
#: checks seal them (``GateReport.to_manifest``).
_SEALED_END_ENTRIES = ("us_pool_stacked_completeness", "us_pool_by_origin_battery")


@cache
def _pool_record_names() -> Mapping[str, str]:
    """Each pool entry's gate name as the pool's records give it: the name
    its gate gives its result, which the binding replaces with the check's."""

    return {
        entry.id: US_CHECK_SPECS[entry.gate].legacy_name
        for entry in us_part_manifest(US_POOL_PART).gates
    }


def pool_check_verdicts(result: StageResult) -> dict[str, GateResult]:
    """Each entry's verdict in a pool stage's result, under the name the
    pool's receipts, manifests and Logbook rows give it.

    The runner names a verdict after its check (``us_<check>``); the pool's
    records keep the name its gate gives its result, so they read as they
    did before the checks ran as entries. A verdict whose check has its
    gate's name is the gate's own result object, so the seal the stacked end
    checks put on their results reaches the pool's manifest.
    """

    names = _pool_record_names()
    return {
        entry_id: (
            dataclasses.replace(verdict, name=names[entry_id])
            if verdict.name == result.outcomes[entry_id].entry.gate
            and verdict.name != names[entry_id]
            else verdict
        )
        for entry_id, verdict in result.verdicts.items()
    }


def pool_end_verdicts(
    end: StageResult | StageBlockedError,
) -> dict[str, GateResult]:
    """Every verdict the pool's end stage and the stages it decides hold,
    under the pool's record names (:func:`pool_check_verdicts`).

    ``end`` is what ``run_stage("pool.end", ...)`` returned or raised. A
    failure there marks the pool not ready rather than stopping it: the build
    still writes its diagnostics and a non-ready manifest. So when the stage
    blocks, the run has closed and written its results, and the verdicts come
    from the stages the call decided.
    """

    decided = (
        end.results if isinstance(end, StageBlockedError) else (end, *end.also_decided)
    )
    verdicts: dict[str, GateResult] = {}
    for decided_stage in decided:
        verdicts.update(pool_check_verdicts(decided_stage))
    return verdicts


def raise_sealed_end_check_errors(verdicts: Mapping[str, GateResult]) -> None:
    """End the build with the error of a stacked end check that raised.

    The runner fails the entry of a check that raises with a result of its
    own, which carries no stacked authority receipt or seal, and the pool's
    manifest refuses such a completeness or by-origin result. So the build
    ends with the check's error, as it did before the checks ran as entries;
    the part's results file records the failed entry.

    Raises:
        RuntimeError: A sealed end check raised; the message names its entry
            and its error.
    """

    for entry_id in _SEALED_END_ENTRIES:
        verdict = verdicts.get(entry_id)
        error = None if verdict is None else verdict.details.get("evaluation_error")
        if isinstance(error, Mapping):
            raise RuntimeError(
                f"Pool end check {entry_id!r} raised {error.get('type')}: "
                f"{error.get('message')}"
            )
