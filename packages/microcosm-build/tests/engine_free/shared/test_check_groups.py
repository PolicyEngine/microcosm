"""Every check file gives each check a group, and a verification report
records each check's result from the check reports (tracker task 7b · 10)."""

from __future__ import annotations

import copy
import hashlib
import json
from importlib import resources

import pytest

from microcosm.build.country_spec import (
    ALLOWED_GATE_GROUPS,
    GatesManifest,
    load_gates_manifest,
)
from microcosm.build.gate_battery import gates_manifest_sha256, gates_policy_sha256
from microcosm.build.verification import check_file_reference, check_results
from microcosm.data import contract as data_contract
from microcosm.data.verification_report import CHECK_GROUPS

#: Every country package with a check file.
_COUNTRIES = ("am", "be", "ca", "nz", "uk", "us")
_ENFORCED = {"build": "enforce", "promotion": "enforce"}


def _committed(country: str) -> dict:
    return json.loads(
        resources.files(f"microcosm.build.{country}")
        .joinpath("checks.json")
        .read_text(encoding="utf-8")
    )


def _payload(committed: dict) -> dict:
    """The committed file's entries as a graph node or check report carries
    them: under ``gates``, each naming its ``gate``."""
    payload = {key: value for key, value in committed.items() if key != "checks"}
    payload["gates"] = [
        {("gate" if key == "check" else key): value for key, value in entry.items()}
        for entry in committed["checks"]
    ]
    return payload


def test_the_check_file_groups_are_the_verification_report_s() -> None:
    assert ALLOWED_GATE_GROUPS == frozenset(CHECK_GROUPS)


@pytest.mark.parametrize("country", _COUNTRIES)
def test_every_committed_check_file_names_each_check_s_group(country: str) -> None:
    """Every check is a build check until promotion checks are written."""
    entries = _committed(country)["checks"]
    assert [entry.get("group") for entry in entries] == ["build"] * len(entries)
    assert {entry.group for entry in load_gates_manifest(country).gates} == {"build"}


def test_a_committed_check_file_entry_without_a_group_is_refused() -> None:
    raw = _committed("uk")
    first = raw["checks"][0]["id"]
    del raw["checks"][0]["group"]

    with pytest.raises(ValueError, match=f"gate '{first}': group must be declared"):
        GatesManifest.from_check_file(raw, country="uk")
    # A manifest payload, as a graph node carries it, leaves the default
    # group out and reads back in it.
    payload = _payload(raw)
    assert GatesManifest.from_mapping(payload, country="uk").gates[0].group == "build"


def test_a_check_in_an_unknown_group_is_refused() -> None:
    raw = _committed("uk")
    raw["checks"][0]["group"] = "release"
    with pytest.raises(ValueError, match="group must be one of"):
        GatesManifest.from_check_file(raw, country="uk")


def test_only_a_check_outside_the_build_group_changes_the_digests() -> None:
    """The build group stays out of the entries' digests, so adding it moved
    no check report's pin; a promotion check is part of what the digests
    cover."""
    committed = load_gates_manifest("uk")
    raw = _committed("uk")
    for entry in raw["checks"]:
        del entry["group"]
    without_groups = GatesManifest.from_mapping(_payload(raw), country="uk")
    promoted_raw = _committed("uk")
    promoted_raw["checks"][0]["group"] = "promotion"
    promoted = GatesManifest.from_check_file(promoted_raw, country="uk")

    assert gates_manifest_sha256(committed) == gates_manifest_sha256(without_groups)
    assert gates_policy_sha256(committed) == gates_policy_sha256(without_groups)
    assert gates_manifest_sha256(promoted) != gates_manifest_sha256(committed)


def test_the_check_file_is_named_by_its_bytes_and_its_entries_digests() -> None:
    gates = load_gates_manifest("uk")
    raw = resources.files("microcosm.build.uk").joinpath("checks.json").read_bytes()

    assert check_file_reference("uk", gates) == {
        "filename": "checks.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "gates_manifest_sha256": data_contract._UK_GATE_BATTERY_GATES_MANIFEST_SHA256,
        "policy_sha256": data_contract._UK_GATE_BATTERY_POLICY_SHA256,
    }


def _passing_report(gates: GatesManifest, *, leave_out: frozenset[str] = frozenset()):
    return {
        "gates": {
            entry.id: {"status": "passed"}
            for entry in gates.gates
            if entry.id not in leave_out
        }
    }


def test_each_check_s_result_comes_from_the_reports_that_ran_it() -> None:
    gates = load_gates_manifest("uk")
    first, second = gates.gates[0], gates.gates[1]
    reports = {
        "whole": _passing_report(gates),
        "again": {
            "gates": {
                first.id: {"status": "failed"},
                second.id: {"status": "not_applicable"},
            }
        },
    }

    results = check_results(gates, modes=_ENFORCED, reports=reports)

    assert list(results) == [entry.id for entry in gates.gates]
    assert results[first.id] == {
        "group": "build",
        "phase": first.phase,
        "criticality": first.criticality,
        "status": "failed",
        "statuses": {"whole": "passed", "again": "failed"},
    }
    assert results[second.id]["status"] == "not_applicable"
    assert results[gates.gates[2].id]["statuses"] == {"whole": "passed"}


def test_a_skipped_group_s_checks_are_skipped_and_read_from_no_report() -> None:
    gates = load_gates_manifest("uk")

    results = check_results(
        gates, modes={"build": "skip", "promotion": "enforce"}, reports={}
    )

    assert {result["status"] for result in results.values()} == {"skipped"}
    assert {json.dumps(result["statuses"]) for result in results.values()} == {"{}"}


def test_a_check_left_out_gets_no_result_and_one_in_no_report_is_refused() -> None:
    gates = load_gates_manifest("uk")
    local = frozenset({gates.gates[-1].id})

    results = check_results(
        gates,
        modes=_ENFORCED,
        reports={"whole": _passing_report(gates, leave_out=local)},
        excluded=local,
    )
    assert set(results) == {entry.id for entry in gates.gates} - local

    with pytest.raises(ValueError, match="in no check report"):
        check_results(
            gates,
            modes=_ENFORCED,
            reports={"whole": _passing_report(gates, leave_out=local)},
        )


def test_a_report_of_a_check_the_file_does_not_declare_is_refused() -> None:
    gates = load_gates_manifest("uk")
    report = copy.deepcopy(_passing_report(gates))
    report["gates"]["uk_undeclared_check"] = {"status": "passed"}
    with pytest.raises(ValueError, match="does not declare"):
        check_results(gates, modes=_ENFORCED, reports={"whole": report})
