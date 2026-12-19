"""Where the US national tool runs each stage of the ``national`` part, and its
check run opened around a test that runs one.

``tools/build_us_fiscal_refresh_release.py`` runs a stage of ``us/checks.json``
at each place where it has made what the stage's checks read, through the check
run ``_main`` opens (microcosm#1585 item 11, microcosm#2172). A place run with no
check run open refuses, so a test that calls a place, or a function that holds
one, outside ``_main`` opens the run here first: as a full build without flags
opens it, unless the test gives other arguments. The tests drive the tool's
helpers with these places and stand-in check functions; they build no release.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from microcosm.build.check_run import CheckRun
from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.us_runtime.battery_bindings import us_gate_specs, us_part_manifest
from test_support.microcosm_build.us_gate_shadow import stand_in_gates

#: The part of us/checks.json the national release runs.
NATIONAL_PART = "national"
#: The part's last stage, whose call decides every stage that waited for it.
NATIONAL_END_STAGE = "national.end"
#: The stage the release checks' four entries share.
NATIONAL_RELEASE_CHECKS_STAGE = "national.release_checks"
#: The last stage a dry run runs; the others come after the solve.
NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE = "national.ecps_parity"
#: The release ID the test runs write their results under.
NATIONAL_TEST_RELEASE_ID = "microcosm-us-test"
#: The stage before the solve that always waits for the end of the build.
_ALWAYS_WAITS = "national.retirement_distributions"
#: The stages before the solve that wait for the end of the build on a dry run
#: or once an earlier failure is on record.
_WAITS_AFTER_A_FAILURE = ("national.degenerate_input", "national.ecps_parity")

#: The arguments the check run reads, as a full build without flags parses
#: them.
_FULL_BUILD_ARGUMENTS: dict[str, Any] = {
    "dry_run_gates_report": None,
    "sample": None,
    "sample_receipt": None,
    "allow_input_mass_drift": False,
    "allow_ecps_parity_gaps": False,
    "allow_input_coverage_gaps": False,
    "allow_esi_premium_gaps": False,
    "allow_unpinned_feed": False,
    "allow_qrf_tail_concentration": False,
    "selection_source_h5": None,
    "selection_source_manifest": None,
    "exact_k": None,
    "cps_educational_attainment": False,
    "scf_education_debt": False,
}


def national_run_arguments(out: Path, **overrides: Any) -> SimpleNamespace:
    """The run arguments the check run reads, with ``overrides`` applied."""

    return SimpleNamespace(**{"out": out, **_FULL_BUILD_ARGUMENTS, **overrides})


def us_national_entries() -> dict:
    """The national part's entries, by id, in file order."""

    return {entry.id: entry for entry in us_part_manifest(NATIONAL_PART).gates}


def us_national_part_stages() -> tuple[str, ...]:
    """The national part's stages, in file order, which is the order the build
    reaches them."""

    return tuple(us_part_manifest(NATIONAL_PART).phases)


def stage_entries(stage: str) -> tuple[str, ...]:
    return tuple(
        entry_id
        for entry_id, entry in us_national_entries().items()
        if entry.phase == stage
    )


def applying_stages(conditions: Mapping[str, bool]) -> tuple[str, ...]:
    """The stages a run with ``conditions`` reaches: those holding an entry
    that applies."""

    entries = us_national_entries().values()
    applying = {
        entry.phase
        for entry in entries
        if entry.applies_when is None or conditions[entry.applies_when.condition]
    }
    return tuple(stage for stage in us_national_part_stages() if stage in applying)


def stage_evidence(stage: str) -> EvidenceContext:
    """Evidence of the right shape for every entry of ``stage``; the stand-in
    check functions ignore its values."""

    specs = {spec.check: spec for spec in us_gate_specs(NATIONAL_PART)}
    needs_frame = False
    artifacts: dict[str, object] = {}
    for entry in us_national_entries().values():
        if entry.phase == stage:
            spec = specs[entry.parameters["check"]]
            needs_frame = needs_frame or spec.needs_frame
            artifacts.update({key: object() for key in spec.artifact_keys})
    return EvidenceContext(frame=object() if needs_frame else None, artifacts=artifacts)


def waits_for_the_end(stage: str, *, after_a_failure: bool, dry_run: bool) -> bool:
    """Whether the build runs ``stage`` without deciding it there."""

    stages = us_national_part_stages()
    before_the_solve = stages.index(stage) <= stages.index(
        NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE
    )
    if stage in _WAITS_AFTER_A_FAILURE:
        return after_a_failure or dry_run
    return not before_the_solve or stage == _ALWAYS_WAITS


def pass_national_stages_before(
    release: ModuleType,
    stage: str,
    arguments: SimpleNamespace,
    *,
    skip: Collection[str] = (),
) -> tuple[str, ...]:
    """Run, with stand-in checks that pass, every stage the build reaches
    before ``stage``, as it runs them.

    A build stops at the first stage that blocks, and on a release candidate a
    stage it never ran blocks for its absent evidence, so a test that drives
    one stage's stop runs the stages before it first. ``skip`` names stages
    the test runs itself, or leaves out. Returns the stages run.
    """

    reached: list[str] = []
    order = us_national_part_stages()
    dry_run = arguments.dry_run_gates_report is not None
    with pytest.MonkeyPatch.context() as monkeypatch:
        stand_in_gates(monkeypatch, NATIONAL_PART, release)
        for earlier in applying_stages(release._national_gate_conditions(arguments)):
            if order.index(earlier) >= order.index(stage):
                break
            if earlier in skip:
                continue
            waits = waits_for_the_end(earlier, after_a_failure=False, dry_run=dry_run)
            release._national_stage(
                earlier,
                stage_evidence(earlier),
                decide_at=NATIONAL_END_STAGE if waits else None,
            )
            reached.append(earlier)
    return tuple(reached)


@contextlib.contextmanager
def open_national_check_run(
    release: ModuleType,
    out: Path,
    *,
    at_stage: str | None = None,
    **overrides: Any,
) -> Iterator[CheckRun]:
    """Open ``release``'s check run for the block, and close it after.

    ``out`` is the run's ``--out``; the run writes its results under it.
    ``at_stage`` is the stage the test drives: the stages before it are run
    first (:func:`pass_national_stages_before`).
    """

    arguments = national_run_arguments(out, **overrides)
    check_run = release._open_national_check_run(
        arguments, release_id=NATIONAL_TEST_RELEASE_ID
    )
    try:
        if at_stage is not None:
            pass_national_stages_before(release, at_stage, arguments)
        yield check_run
    finally:
        release._close_national_check_run()
