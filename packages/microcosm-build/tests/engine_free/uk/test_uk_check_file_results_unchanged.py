"""The UK check file in the format that gives each check a group, with every
result unchanged (tracker task 7b · 10).

``fixtures/uk_gates_before_check_groups.json`` is the UK check file as it was
before checks had groups, at commit 6264eb4b6, when it was ``uk/gates.json``
and listed its checks under ``gates``, each naming its ``gate``. Every check must run as it
did: the same entries, the same digests, which every check report and the
release contract pin, and the same verdict on any report.
"""

from __future__ import annotations

import json
from importlib import resources

import pytest

from microcosm.build.country_spec import GatesManifest, load_gates_manifest
from microcosm.build.gate_battery import gates_manifest_sha256, gates_policy_sha256
from microcosm.build.uk_runtime.release_certification import (
    UK_CERTIFICATION_EXCLUDED_GATE_IDS,
)
from microcosm.build.verification import check_results
from microcosm.data import contract as data_contract
from microcosm.data.verification_report import group_verdict
from test_support.paths import paths_for

_BEFORE = (
    paths_for("microcosm-build").tests
    / "fixtures"
    / "uk_gates_before_check_groups.json"
)
_ENFORCED = {"build": "enforce", "promotion": "enforce"}


def _before_raw() -> dict:
    return json.loads(_BEFORE.read_text(encoding="utf-8"))


def _before() -> GatesManifest:
    return GatesManifest.from_mapping(_before_raw(), country="uk")


def test_the_uk_check_file_differs_only_by_each_check_s_group() -> None:
    """Besides the group, only the keys changed: ``checks`` for ``gates`` and
    ``check`` for ``gate``."""
    after = json.loads(
        resources.files("microcosm.build.uk")
        .joinpath("checks.json")
        .read_text(encoding="utf-8")
    )
    entries = after.pop("checks")
    for entry in entries:
        assert entry.pop("group") == "build"
        entry["gate"] = entry.pop("check")
    after["gates"] = entries
    assert after == _before_raw()


def test_every_uk_check_is_declared_as_before() -> None:
    before, after = _before(), load_gates_manifest("uk")

    assert after.gates == before.gates
    assert after.phases == before.phases
    assert gates_manifest_sha256(after) == gates_manifest_sha256(before)
    assert gates_policy_sha256(after) == gates_policy_sha256(before)
    # The release contract's pins, which every UK check report carries.
    assert gates_manifest_sha256(after) == (
        data_contract._UK_GATE_BATTERY_GATES_MANIFEST_SHA256
    )
    assert gates_policy_sha256(after) == data_contract._UK_GATE_BATTERY_POLICY_SHA256


def _old_certification_refuses(statuses: dict[str, str], gates: GatesManifest) -> bool:
    """The rule of the certification this report replaces: a release-blocking
    check whose status is not ``passed`` refuses the build."""

    blocking = {
        entry.id for entry in gates.gates if entry.criticality == "release_blocking"
    }
    return any(
        status != "passed"
        for check_id, status in statuses.items()
        if check_id in blocking
    )


@pytest.mark.parametrize("status", ["failed", "unreached", "evidence_absent"])
def test_each_check_that_did_not_pass_gives_the_verdict_the_certification_gave(
    status: str,
) -> None:
    """For every national check, a report in which that check alone did not
    pass fails the build group exactly when the certification refused the
    build: when the check is release-blocking."""
    gates = load_gates_manifest("uk")
    national = [
        entry.id
        for entry in gates.gates
        if entry.id not in UK_CERTIFICATION_EXCLUDED_GATE_IDS
    ]
    for check_id in national:
        statuses = {
            other: (status if other == check_id else "passed") for other in national
        }
        results = check_results(
            gates,
            modes=_ENFORCED,
            reports={
                "report": {
                    "gates": {
                        other: {"status": recorded}
                        for other, recorded in statuses.items()
                    }
                }
            },
            excluded=UK_CERTIFICATION_EXCLUDED_GATE_IDS,
        )
        verdict = group_verdict("enforce", results.values())
        assert (verdict == "failed") == _old_certification_refuses(statuses, gates), (
            check_id
        )


def test_no_uk_check_is_declared_not_applicable() -> None:
    """The shared verdict lets a blocking check that does not apply pass, which
    the certification did not; the two agree for the UK because the runner
    gives ``not_applicable`` only to a check its file declares not
    applicable, and no UK check is."""
    assert [
        entry.id
        for entry in load_gates_manifest("uk").gates
        if entry.not_applicable is not None
    ] == []
