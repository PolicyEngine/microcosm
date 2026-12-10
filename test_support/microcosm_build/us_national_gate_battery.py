"""Arm the national release's gate battery around a test that calls a site.

``tools/build_us_fiscal_refresh_release.py`` evaluates its gates through the
gate battery ``_main`` arms (microcosm#1585 item 11), and a gate site called
with nothing armed refuses. A test that calls a site, or a function that
holds one, outside ``_main`` arms the battery here first: as a full build
without flags arms it, unless the test gives other arguments.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.us_runtime.battery_bindings import us_gate_specs
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
from test_support.microcosm_build.us_gate_shadow import stand_in_gates

#: The scope the national release's battery decides.
NATIONAL_SCOPE = "us_national"
#: The release ID the test batteries report under.
NATIONAL_TEST_RELEASE_ID = "microcosm-us-test"

#: The arguments the battery reads, as a full build without flags parses
#: them. A threshold flag left out measures at the declared threshold.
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


def national_gate_battery_args(out: Path, **overrides: Any) -> SimpleNamespace:
    """The run arguments the battery reads, with ``overrides`` applied."""

    return SimpleNamespace(**{"out": out, **_FULL_BUILD_ARGUMENTS, **overrides})


def pass_national_phases_before(
    release: ModuleType, phase: str, args: SimpleNamespace
) -> list[str]:
    """Evaluate, through stand-in gates that pass, every entry the run
    applies in the phases before ``phase``, as a build reaches ``phase``.

    A stage whose gate fails blocks at its own phase only once the phases
    before it are on record: an entry a release candidate has not evaluated
    there is absent evidence, which blocks first. Returns the entries
    evaluated.
    """

    manifest = us_scoped_gate_manifest(NATIONAL_SCOPE)
    earlier = manifest.phases[: manifest.phases.index(phase)]
    specs = {spec.check: spec for spec in us_gate_specs(NATIONAL_SCOPE)}
    conditions = release._national_gate_conditions(args)
    evaluated: list[str] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        stand_in_gates(monkeypatch, NATIONAL_SCOPE, release)
        for name in earlier:
            for entry in manifest.gates:
                if entry.phase != name or (
                    entry.applies_when is not None
                    and not conditions[entry.applies_when.condition]
                ):
                    continue
                spec = specs[entry.parameters["check"]]
                release._national_gate(
                    entry.id,
                    EvidenceContext(
                        frame=object() if spec.needs_frame else None,
                        artifacts={key: object() for key in spec.artifact_keys},
                    ),
                    sample_checks=None,
                )
                evaluated.append(entry.id)
    return evaluated


@contextlib.contextmanager
def armed_national_gate_battery(
    release: ModuleType,
    out: Path,
    *,
    at_phase: str | None = None,
    **overrides: Any,
) -> Iterator[Any]:
    """Arm ``release``'s gate battery for the block, and disarm it after.

    ``out`` is the run's ``--out``; the battery writes its report under it.
    ``at_phase`` is the phase of the stage the test drives: the phases
    before it are evaluated first (:func:`pass_national_phases_before`).
    """

    args = national_gate_battery_args(out, **overrides)
    battery = release._arm_national_gate_battery(
        args, release_id=NATIONAL_TEST_RELEASE_ID
    )
    try:
        if at_phase is not None:
            pass_national_phases_before(release, at_phase, args)
        yield battery
    finally:
        release._disarm_national_gate_battery()
