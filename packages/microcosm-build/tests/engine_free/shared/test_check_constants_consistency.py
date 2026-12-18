"""The runner's check values are the ones microcosm-diagnostics defines.

``microcosm.diagnostics.check_constants`` holds the one definition of the
outcome and stage statuses, the criticalities, the size-dependence classes and
the detail keys the runner writes when a check could not measure. The runner,
the check file parser and the release contract read them from there. The
runner's ``GateStatus`` enumeration names its members, so this test holds its
values equal to the shared tuple, and the runner's reduced-build forms valid
under the check results models.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from microcosm.build.country_spec import GateSelectionSpec
from microcosm.build.gate_battery import GateOutcome, GateStatus
from microcosm.build.gates import GateResult
from microcosm.diagnostics import (
    CHECK_CRITICALITY_SET,
    CHECK_FAIL_CLOSED_DETAIL_KEY_SET,
    CHECK_OUTCOME_STATUS_SET,
    CHECK_OUTCOME_STATUSES,
    CHECK_STAGE_STATUS_SET,
    SIZE_DEPENDENCE_CLASSIFICATION_SET,
    SIZE_DEPENDENCE_CLASSIFICATIONS,
    ReducedBuildRecordV1,
    ReducedBuildV1,
    check_constants,
)
from test_support.paths import REPOSITORY_ROOT


def test_gate_status_values_are_the_shared_outcome_statuses_in_order() -> None:
    assert tuple(status.value for status in GateStatus) == CHECK_OUTCOME_STATUSES


#: Each shared set of values, by what it holds.
_SHARED_VALUE_SETS = {
    "outcome statuses": CHECK_OUTCOME_STATUS_SET,
    "stage statuses": CHECK_STAGE_STATUS_SET,
    "criticalities": CHECK_CRITICALITY_SET,
    "size-dependence classes": SIZE_DEPENDENCE_CLASSIFICATION_SET,
    "fail-closed detail keys": CHECK_FAIL_CLOSED_DETAIL_KEY_SET,
}


def _spelled_value_sets(source: str) -> Iterator[tuple[int, str]]:
    """The line and name of each shared set that ``source`` spells out as a
    tuple, list or set of strings."""

    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            continue
        values = [
            element.value if isinstance(element, ast.Constant) else None
            for element in node.elts
        ]
        for label, shared in _SHARED_VALUE_SETS.items():
            if frozenset(values) == shared:
                yield node.lineno, label


def test_only_the_shared_module_spells_out_a_check_value_set() -> None:
    definition = Path(check_constants.__file__).resolve()
    sources = [
        *REPOSITORY_ROOT.glob("packages/*/src/**/*.py"),
        *REPOSITORY_ROOT.glob("tools/**/*.py"),
    ]
    assert definition in sources

    copies = []
    for source_path in sources:
        source = source_path.read_text(encoding="utf-8")
        # Parse only a file that quotes every value of some set.
        if source_path == definition or not any(
            all(f'"{value}"' in source for value in shared)
            for shared in _SHARED_VALUE_SETS.values()
        ):
            continue
        copies.extend(
            f"{source_path.relative_to(REPOSITORY_ROOT)}:{line} spells out the {label}"
            for line, label in _spelled_value_sets(source)
        )

    assert copies == []


@pytest.mark.parametrize(
    "reduction",
    [
        pytest.param({"sample_fraction": 0.05}, id="sample-fraction"),
        pytest.param({"sample_fraction": 1}, id="whole-sample-fraction"),
        pytest.param({"household_cap": 20_000}, id="household-cap"),
        pytest.param({"sample_fraction": 0.5, "household_cap": 1}, id="both"),
    ],
)
def test_reduced_build_payload_is_a_valid_check_results_reduction(
    reduction: dict[str, float | int],
) -> None:
    # Needs ReducedBuild, which tracker task 1.1 · 1 adds to the runner.
    from microcosm.build.gate_battery import ReducedBuild

    payload = ReducedBuild(**reduction).to_payload()

    assert ReducedBuildV1.model_validate(payload).model_dump() == payload


@pytest.mark.parametrize("classification", SIZE_DEPENDENCE_CLASSIFICATIONS)
def test_reduced_build_record_is_a_valid_check_results_record(
    classification: str,
) -> None:
    # Needs SizeDependence, ReducedBuild and reduced_build_record, which tracker
    # task 1.1 · 1 adds to the parser and the runner.
    from microcosm.build.country_spec import SizeDependence
    from microcosm.build.gate_battery import ReducedBuild, reduced_build_record

    entry = GateSelectionSpec(
        id="rare_value_share",
        gate="stage_health",
        phase="terminal",
        criticality="release_blocking",
        size_dependent=SizeDependence(
            classification=classification,
            reason="The value is rare, so a sample may hold none of it.",
        ),
    )
    outcome = GateOutcome(
        entry=entry,
        status=GateStatus.FAILED,
        result=GateResult(
            name="stage_health",
            passed=False,
            failures=("The value is positive on no record.",),
            details={"positive_records": 0},
        ),
    )

    record = reduced_build_record(
        outcome, reduced_build=ReducedBuild(sample_fraction=0.05)
    )

    assert record is not None
    assert ReducedBuildRecordV1.model_validate(record).model_dump() == record


def test_size_dependence_accepts_exactly_the_shared_classifications() -> None:
    # Needs SizeDependence, which tracker task 1.1 · 1 adds to the parser.
    from microcosm.build.country_spec import SizeDependence

    for classification in SIZE_DEPENDENCE_CLASSIFICATIONS:
        SizeDependence(classification=classification, reason="Depends on size.")
    with pytest.raises((TypeError, ValueError)):
        SizeDependence(classification="size_independent", reason="Never.")
