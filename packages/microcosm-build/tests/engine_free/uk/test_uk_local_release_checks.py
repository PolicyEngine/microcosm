"""The UK local-area release candidate's data checks are entries.

``tools/preflight_uk_local_release_candidate.py`` used to check a finished
build's candidate manifest in code. Those checks are now the entries of the
``local_release`` part of ``uk/checks.json``, decided by the check runner, and
each failure the preflight wrote is a failed entry with the same message.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from microcosm.build.check_registry import check_bindings
from microcosm.build.check_run import open_check_run
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import part_manifest
from microcosm.build.uk_runtime.local_release_checks import candidate_evidence
from test_support.microcosm_build.uk_full_build_cli import patch_support_register
from test_support.microcosm_build.uk_local_candidate import good_candidate_manifest

_STAGE = "local_release.final"
#: The day the checks run on: inside the fixture's measure exclusion.
_EVALUATED_ON = date(2026, 9, 10)
#: The local-area release's data checks, each the entry of one check the
#: preflight made in code.
_ENTRIES = (
    "uk_local_doctrine",
    "uk_local_size_doctrine",
    "uk_local_measure_resolution",
    "uk_local_holdout_record",
    "uk_local_census_uprating",
    "uk_local_measure_exclusions_in_force",
    "uk_local_household_base_geography",
)
#: The lead of the household base geography check's refusal of a local-area
#: release candidate's spine (2.1 · 1's check, at the doctrine's K = 5).
_LOCAL_GEOGRAPHY_LEAD = (
    "a local-area release builds only on a spine of K = 5 geographic clones "
    "whose geography binding is a release's (microcosm#931); "
)
_REFIT_L2 = {"lambda": 0.0215748772773509, "anchor": "uniform", "basis": "chi_square"}


@pytest.fixture(autouse=True)
def _registered_supports(monkeypatch) -> None:
    """The candidate binds the stand-in spine's support pins; register them."""
    patch_support_register(monkeypatch)


def _candidate() -> dict:
    return good_candidate_manifest(dataset_path="candidate.h5", dataset_sha256="0" * 64)


def _decide(tmp_path: Path, manifest: dict, *, evaluated_on: date = _EVALUATED_ON):
    """Run the ``local_release`` part's stage on ``manifest``, without
    enforcing, and return each entry's outcome by entry id."""

    gates = load_country_spec("uk").gates
    assert _STAGE in gates.phases, f"uk/checks.json declares no stage {_STAGE!r}."
    with open_check_run(
        part_manifest(gates, "local_release"),
        "local_release",
        release_id="microcosm-uk-2024-25-dense",
        results_path=tmp_path / "local_release.check_results.json",
        release_candidate=True,
        registry=check_bindings("uk"),
        enforcing=False,
    ) as run:
        result = run.run_stage(
            _STAGE, artifacts=candidate_evidence(manifest, evaluated_on=evaluated_on)
        )
    return result.outcomes


def _setting(dotted: str, value: object) -> Callable[[dict], None]:
    """An edit that sets the manifest field ``dotted`` (``a.b.c``) to ``value``."""

    *parents, leaf = dotted.split(".")

    def edit(manifest: dict) -> None:
        holder = manifest
        for key in parents:
            holder = holder.setdefault(key, {})
        holder[leaf] = copy.deepcopy(value)

    return edit


def _sized(manifest: dict) -> None:
    """Make ``manifest`` a sized run that carries the size doctrine."""

    manifest["parameters"].update(
        dataset_households=150_000,
        selection_pi_hi=0.5,
        baseline_pi_floor=0.5,
        refit_l2=dict(_REFIT_L2),
    )
    manifest["solve"]["dataset_size"] = {
        "requested_households": 150_000,
        "realized_households": 150_000,
        "selection_search_bracket": {"lower": 1e-10, "upper": 10.0},
    }
    manifest["release_posture"] = {"size_doctrine": True}


def _sized_then(*edits: Callable[[dict], None]) -> Callable[[dict], None]:
    def edit(manifest: dict) -> None:
        _sized(manifest)
        for each in edits:
            each(manifest)

    return edit


def _without_exclusion_reason(manifest: dict) -> None:
    """Drop the reason from the manifest's measure exclusion."""

    del manifest["measure_exclusions"]["obr.housing_benefit"]["reason"]


#: One case for each check: the entry, an edit that makes the candidate fail
#: it, and the message the preflight wrote for that failure.
_FAILURES = {
    "doctrine_value": (
        "uk_local_doctrine",
        _setting("parameters.doctrine.max_weight_ratio", 9.0),
        "doctrine.max_weight_ratio = 9.0, expected 10.0.",
    ),
    "doctrine_frs_years": (
        "uk_local_doctrine",
        _setting("parameters.doctrine.frs_vintages", ["2024_25"]),
        "doctrine.frs_vintages = ['2024_25'], expected "
        "['2022_23', '2023_24', '2024_25'].",
    ),
    "run_parameters": (
        "uk_local_doctrine",
        _setting("parameters.epochs", 1000),
        "run parameters epochs=1000 n_clones=5 are not the doctrine's 2000 / 5.",
    ),
    "selection_l2": (
        "uk_local_doctrine",
        _setting("parameters.selection_l2", 0.1),
        "a selection L2 penalty was applied (candidate-only).",
    ),
    "refit_l2_without_size": (
        "uk_local_size_doctrine",
        _setting("parameters.refit_l2", _REFIT_L2),
        "a refit L2 penalty was applied without a size request.",
    ),
    "size_setting": (
        "uk_local_size_doctrine",
        _sized_then(_setting("parameters.selection_pi_hi", 0.4)),
        "parameters.selection_pi_hi = 0.4, expected the size doctrine's 0.5.",
    ),
    "size_refit_l2": (
        "uk_local_size_doctrine",
        _sized_then(_setting("parameters.refit_l2.lambda", 0.5)),
        "parameters.refit_l2 = {'lambda': 0.5, 'anchor': 'uniform', 'basis': "
        "'chi_square'}, expected the size doctrine's {'lambda': "
        "0.0215748772773509, 'anchor': 'uniform', 'basis': 'chi_square'}.",
    ),
    "size_bracket": (
        "uk_local_size_doctrine",
        _sized_then(_setting("solve.dataset_size.selection_search_bracket.upper", 1.0)),
        "solve.dataset_size.selection_search_bracket = {'lower': 1e-10, "
        "'upper': 1.0}, expected the size doctrine's {'lower': 1e-10, "
        "'upper': 10.0}.",
    ),
    "measure_blocks": (
        "uk_local_measure_resolution",
        _setting("solve.measure_resolution.blocks", 3),
        "engine resolved in 3 blocks without an exact pool representation; "
        "release posture is one block, or one block per clone recorded exact.",
    ),
    "target_weight_rule_override": (
        "uk_local_measure_resolution",
        _setting("solve.target_weight_rule_override", {"rule": "uniform"}),
        "a target-weight-rule override was applied.",
    ),
    "holdout_folds": (
        "uk_local_holdout_record",
        _setting("fit.rotated_holdout.n_folds", 4),
        "rotated holdout is not measured with 5 folds and a finite mean.",
    ),
    "holdout_skip_mismatch": (
        "uk_local_holdout_record",
        _setting("parameters.skip_holdout", True),
        "the rotated holdout was not requested but the run recorded a "
        "measured holdout.",
    ),
    "uprating_not_applied": (
        "uk_local_census_uprating",
        _setting("census_household_uprating.applied", False),
        "A15 census household uprating not applied.",
    ),
    "uprating_factor": (
        "uk_local_census_uprating",
        _setting("census_household_uprating.grains.local_authority.factor", 0),
        "A15 census household uprating grains.local_authority.factor is not "
        "positive and finite.",
    ),
    "tenure_cells": (
        "uk_local_census_uprating",
        _setting("census_household_uprating.tenure_cells.total_cells", 2),
        "A17 tenure-cell total_cells does not close over its holds.",
    ),
    "geography_assignment": (
        "uk_local_household_base_geography",
        _setting("geography.assignment.assignment", "legacy"),
        _LOCAL_GEOGRAPHY_LEAD
        + "the spine sidecar's binding fails: assignment is not 'atomic'.",
    ),
    "geography_clone_count": (
        "uk_local_household_base_geography",
        _setting("geography.assignment.geographic_clone_count", 7),
        _LOCAL_GEOGRAPHY_LEAD
        + "the spine sidecar's binding fails: geographic_clone_count is not K = 5.",
    ),
    "exclusion_provenance": (
        "uk_local_measure_exclusions_in_force",
        _without_exclusion_reason,
        "measure exclusion 'obr.housing_benefit' requires reason provenance.",
    ),
}


def test_a_good_candidate_passes_every_check(tmp_path: Path) -> None:
    outcomes = _decide(tmp_path, _candidate())
    assert {entry_id: outcomes[entry_id].status.value for entry_id in _ENTRIES} == {
        entry_id: "passed" for entry_id in _ENTRIES
    }


@pytest.mark.parametrize(
    ("entry_id", "edit", "message"), list(_FAILURES.values()), ids=list(_FAILURES)
)
def test_each_candidate_check_is_a_failed_entry(
    tmp_path: Path, entry_id: str, edit: Callable[[dict], None], message: str
) -> None:
    manifest = _candidate()
    edit(manifest)
    outcomes = _decide(tmp_path, manifest)
    failed = outcomes[entry_id]
    assert failed.status.value == "failed"
    assert failed.entry.criticality == "release_blocking"
    assert message in failed.result.failures
    others = {
        other: outcomes[other].status.value for other in _ENTRIES if other != entry_id
    }
    assert set(others.values()) == {"passed"}, others


def test_an_exclusion_out_of_force_on_the_day_fails(tmp_path: Path) -> None:
    outcomes = _decide(tmp_path, _candidate(), evaluated_on=date(2026, 10, 4))
    failed = outcomes["uk_local_measure_exclusions_in_force"]
    assert failed.status.value == "failed"
    assert failed.result.failures == (
        "measure exclusion 'obr.housing_benefit' expired 2026-10-03.",
    )


def test_the_checks_hold_the_doctrines_clone_count() -> None:
    """The two ``local_release`` entries that name the local-area release's
    clone count, the doctrine's and the household base's geography
    (2.1 · 2), name the build's own, so a change to the doctrine's K moves
    both."""
    from microcosm.build.uk_runtime.local_doctrine import UK_LOCAL_CLONE_COUNT

    entries = {
        entry.id: entry
        for entry in part_manifest(load_country_spec("uk").gates, "local_release").gates
    }
    for entry_id in ("uk_local_doctrine", "uk_local_household_base_geography"):
        assert entries[entry_id].parameters["clone_count"] == UK_LOCAL_CLONE_COUNT
