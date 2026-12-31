"""The source-enrichment checks as entries of ``us/checks.json`` (tracker 3.1 · 10).

The release contract's checks of a source-enrichment candidate
(``microcosm.data.source_enrichment``) are eight functions, each the entry of
one check in part ``source_enrichment``: six run on the pending candidate
(``source_enrichment.candidate``), and the compatibility and producer-identity
checks on the certified folder (``source_enrichment.certified``). These
tests replace each function on its module, which the bindings look up each
time a check is evaluated, so they run no H5 comparison and no loader.
"""

from __future__ import annotations

import json
from importlib import metadata

import pytest

from microcosm.build.check_run import open_check_run
from microcosm.build.gate_battery import GateStatus
from microcosm.build.us_runtime.battery_bindings import (
    US_CHECK_SPECS,
    us_part_manifest,
)
from microcosm.build.us_runtime.source_enrichment_publication import (
    source_enrichment_conditions,
)
from microcosm.data import source_enrichment
from test_support.microcosm_build.emitter import FakeEmitterClient
from test_support.microcosm_build.multi_repository_hub import MultiRepositoryHub
from test_support.microcosm_build.us_receipt_enrichment_release import (
    _WHEELS,
    _build,
    _release,
    lineage,  # noqa: F401  (a fixture)
)

PART = "source_enrichment"
CANDIDATE_STAGE = "source_enrichment.candidate"
CERTIFIED_STAGE = "source_enrichment.certified"
#: Each entry and the function of ``microcosm.data.source_enrichment`` its
#: check calls, in the check file's order.
ENTRY_FUNCTIONS = {
    "us_source_enrichment_release_layout": "check_release_layout",
    "us_source_enrichment_parent_pins": "check_parent_pins",
    "us_source_enrichment_added_columns": "check_added_columns",
    "us_source_enrichment_preservation": "check_preservation",
    "us_source_enrichment_receipt_qualification": "check_receipt_qualification",
    "us_source_enrichment_spm_role_evidence": "check_spm_role_evidence",
    "us_source_enrichment_compatibility": "check_compatibility_status",
    "us_source_enrichment_producer_identity": "check_producer_identity",
}
CERTIFIED_ENTRIES = (
    "us_source_enrichment_compatibility",
    "us_source_enrichment_producer_identity",
)
#: The entries one operation runs, and the condition each applies under.
RECEIPT_ENTRY = "us_source_enrichment_receipt_qualification"
SPM_ROLE_ENTRY = "us_source_enrichment_spm_role_evidence"
SPM_ROLE_CONDITIONS = {"receipt_operation": False, "spm_role_operation": True}
RECEIPT_CONDITIONS = {"receipt_operation": True, "spm_role_operation": False}


class _Context:
    """Stands in for a ``SourceEnrichmentContext``: the replaced functions
    record which folder they were given."""

    def __init__(self, name: str) -> None:
        self.name = name


@pytest.fixture
def calls(monkeypatch) -> list[tuple[str, str]]:
    """Replace the eight functions with ones that pass and record each call."""

    made: list[tuple[str, str]] = []
    for function in ENTRY_FUNCTIONS.values():

        def passing(context, function=function):
            made.append((function, context.name))
            return []

        monkeypatch.setattr(source_enrichment, function, passing)
    return made


def _run(tmp_path, conditions, *, failing: str | None = None, monkeypatch=None):
    """Run both stages, the candidate's and then the certified folder's, in
    ``report`` mode, so a failure stops nothing; return the run."""

    if failing is not None:
        monkeypatch.setattr(
            source_enrichment,
            failing,
            lambda context: [f"{failing} failed on {context.name}"],
        )
    run = open_check_run(
        us_part_manifest(PART),
        PART,
        release_id="populace-us-2024-test-enrichment",
        results_path=tmp_path / "check_results.json",
        release_candidate=True,
        conditions=conditions,
        mode="report",
    )
    with run:
        run.run_stage(
            CANDIDATE_STAGE,
            None,
            artifacts={"source_enrichment": _Context("candidate")},
        )
        run.run_stage(
            CERTIFIED_STAGE,
            None,
            artifacts={"source_enrichment": _Context("certified")},
        )
        run.finish()
    return run


def test_each_check_is_one_entry() -> None:
    part = us_part_manifest(PART)

    assert part.phases == (CANDIDATE_STAGE, CERTIFIED_STAGE)
    assert part.promotion_phases == ()
    assert [entry.id for entry in part.gates] == list(ENTRY_FUNCTIONS)
    for entry in part.gates:
        assert entry.criticality == "release_blocking", entry.id
        assert entry.phase == (
            CERTIFIED_STAGE if entry.id in CERTIFIED_ENTRIES else CANDIDATE_STAGE
        ), entry.id
        spec = US_CHECK_SPECS[entry.gate]
        assert spec.gate == (
            f"microcosm.data.source_enrichment:{ENTRY_FUNCTIONS[entry.id]}"
        )
        assert spec.positional == ("source_enrichment",)
        assert spec.returns == "failures"
        assert not spec.parameters and not spec.pinned
    conditions = {
        entry.id: entry.applies_when.condition
        for entry in part.gates
        if entry.applies_when is not None
    }
    assert conditions == {
        RECEIPT_ENTRY: "receipt_operation",
        SPM_ROLE_ENTRY: "spm_role_operation",
    }


def test_each_entry_calls_its_function_on_its_stages_folder(tmp_path, calls) -> None:
    run = _run(tmp_path, SPM_ROLE_CONDITIONS)

    assert calls == [
        ("check_release_layout", "candidate"),
        ("check_parent_pins", "candidate"),
        ("check_added_columns", "candidate"),
        ("check_preservation", "candidate"),
        ("check_spm_role_evidence", "candidate"),
        ("check_compatibility_status", "certified"),
        ("check_producer_identity", "certified"),
    ]
    assert run.outcome(SPM_ROLE_ENTRY).status is GateStatus.PASSED


@pytest.mark.parametrize("entry_id", list(ENTRY_FUNCTIONS))
def test_a_failed_check_fails_its_entry_only(
    tmp_path, calls, monkeypatch, entry_id
) -> None:
    conditions = (
        RECEIPT_CONDITIONS if entry_id == RECEIPT_ENTRY else SPM_ROLE_CONDITIONS
    )
    function = ENTRY_FUNCTIONS[entry_id]
    folder = "certified" if entry_id in CERTIFIED_ENTRIES else "candidate"

    run = _run(tmp_path, conditions, failing=function, monkeypatch=monkeypatch)

    failed = run.outcome(entry_id)
    assert failed.status is GateStatus.FAILED
    assert list(failed.result.failures) == [f"{function} failed on {folder}"]
    exempt = SPM_ROLE_ENTRY if conditions is RECEIPT_CONDITIONS else RECEIPT_ENTRY
    for other in ENTRY_FUNCTIONS:
        if other in (entry_id, exempt):
            continue
        assert run.outcome(other).status is GateStatus.PASSED, other
    assert run.outcome(exempt).status is GateStatus.NOT_APPLICABLE


@pytest.mark.parametrize(
    ("conditions", "runs", "exempt"),
    [
        (SPM_ROLE_CONDITIONS, SPM_ROLE_ENTRY, RECEIPT_ENTRY),
        (RECEIPT_CONDITIONS, RECEIPT_ENTRY, SPM_ROLE_ENTRY),
    ],
)
def test_the_operation_selects_its_entries(
    tmp_path, calls, conditions, runs, exempt
) -> None:
    run = _run(tmp_path, conditions)

    assert run.outcome(runs).status is GateStatus.PASSED
    assert run.outcome(exempt).status is GateStatus.NOT_APPLICABLE
    assert ENTRY_FUNCTIONS[exempt] not in {function for function, _ in calls}


@pytest.mark.parametrize(
    ("operation", "conditions"),
    [
        (source_enrichment.SPM_ROLE_OPERATION, SPM_ROLE_CONDITIONS),
        (source_enrichment.RECEIPT_OPERATION, RECEIPT_CONDITIONS),
        # The contract judges an unknown operation as the role lane, and
        # refuses it there.
        ("an unknown operation", SPM_ROLE_CONDITIONS),
        (None, SPM_ROLE_CONDITIONS),
    ],
)
def test_the_run_conditions_come_from_the_operation(operation, conditions) -> None:
    assert source_enrichment_conditions({"operation": operation}) == conditions


@pytest.mark.report_rules
def test_a_certified_enrichment_passes_the_real_verification_and_upload_contract(
    lineage,  # noqa: F811
    tmp_path,
    monkeypatch,
) -> None:
    """``finish_enrichment`` records its part's digest in the build manifest
    after certification, so the certified folder still has to pass the real
    verification command and the contract the upload command checks it by.

    Only the calls that leave the machine are faked: the native loader's
    probe and producer check (which need wheels and a published checkout),
    the repository's files, and the emitter that takes the build.
    """

    from microcosm.build import release_publication
    from microcosm.build.us_runtime.source_enrichment_publication import (
        finish_enrichment,
    )
    from microcosm.data.h5_enrichment import file_sha256

    def probe(path, **_options):
        return {
            "status": "passed",
            "dataset_sha256": file_sha256(path),
            "packages": {
                "policyengine-us": {"version": "2.2.1"},
                "policyengine-core": {"version": "3.32.5"},
                "policyengine": {"version": "5.99.0"},
                "spm-calculator": {"version": "1.0.0"},
            },
        }

    monkeypatch.setattr(source_enrichment, "run_native_loader_compatibility", probe)
    monkeypatch.setattr(
        source_enrichment, "_check_producer_source_identity", lambda code, **_: None
    )
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    emitter = FakeEmitterClient()
    hub = MultiRepositoryHub(tmp_path / "hub")
    monkeypatch.setattr(release_publication, "_hub_api", lambda: hub)
    monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: emitter)
    _build(lineage)

    finished = finish_enrichment(
        _release(lineage), parent_h5=lineage.parent, wheels=_WHEELS, staging=False
    )

    assert (finished.failure, finished.not_done) == (None, ())
    assert (finished.uploaded, finished.made_current) == (True, False)
    (request,) = emitter.release_requests
    assert request.make_current is False
    uploaded = {item.name: item for item in request.files}
    folder = lineage.output / "certified" / "releases" / _release(lineage).name
    (part,) = json.loads((folder / "check_results.json").read_text())["parts"][:1]
    assert part["part"] == "source_enrichment"
    build_manifest = json.loads((folder / "build_manifest.json").read_text())
    assert build_manifest["code"]["check_parts"] == {
        "source_enrichment": part["run"]["policy_sha256"]
    }
    report = json.loads((folder / "verification_report.json").read_text())
    assert report["groups"]["build"]["verdict"] == "passed"
    assert report["groups"]["promotion"]["mode"] == "skip"
    for name in ("build_manifest.json", "check_results.json"):
        assert uploaded[name].sha256 == file_sha256(folder / name)
    assert "verification_report.json" in uploaded
