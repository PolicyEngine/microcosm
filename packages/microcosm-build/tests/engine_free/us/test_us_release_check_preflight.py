"""Route A's release-check preflight runs its checks as entries (microcosm#1585 item 11).

``tools/preflight_us_release_gates.py`` grades the base pool before a release
solve. Its seven checks are the entries of the ``release_check_preflight``
part of ``us/checks.json``, and the pool's legacy two-spine agreement check is
an entry of the ``pool`` part. The preflight writes its part's results beside
its JSON report, as ``<json-out stem>.check_results.json``, and exits 0, 2 or
1 on the same inputs as before its checks became entries: 1 when a
``release_blocking`` entry fails, 2 when only a ``diagnostic`` entry fails.

Every fixture is a tiny synthetic US frame; no policyengine-us and no H5.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.release_gate_preflight as preflight_module
from microcosm.build.country_spec import load_gates_manifest
from microcosm.build.us_runtime.battery_bindings import (
    US_CHECK_SPECS,
    us_part_manifest,
)
from microcosm.build.us_runtime.input_mass_reference import (
    us_input_mass_reference_payload,
)
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS,
    PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION,
    PUF_CAPITAL_GAINS_TAIL_VERSION_COLUMN,
)
from microcosm.build.us_runtime.release_input_coverage import ReformCoverageProbe
from microcosm.build.us_runtime.unit_placement import TAX_UNIT_ROLE_COLUMN
from microcosm.build.us_runtime.warm_start_selection import (
    DEFAULT_SELECTION_JOIN_KEY,
    SelectionSource,
)
from microcosm.calibrate.registry import TargetSpec
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_PART = "release_check_preflight"

#: Each preflight entry: its criticality and the condition it applies under.
_PREFLIGHT_ENTRIES = {
    "us_preflight_selection_carryover": (
        "release_blocking",
        "selection_source_supplied",
    ),
    "us_preflight_capital_gains_tail": ("release_blocking", None),
    "us_preflight_zero_support": ("release_blocking", None),
    "us_preflight_export_mass_parity_risk": ("diagnostic", None),
    "us_preflight_smoke_probe_support": ("release_blocking", None),
    "us_preflight_smoke_probe_thin_support": ("diagnostic", None),
    "us_preflight_spm_composition": ("release_blocking", None),
}


def test_each_check_is_an_entry() -> None:
    gates = load_gates_manifest("us")
    assert _PART in gates.parts
    part = us_part_manifest(_PART)
    assert part.phases == (f"{_PART}.inputs",)
    assert {
        entry.id: (
            entry.criticality,
            None if entry.applies_when is None else entry.applies_when.condition,
        )
        for entry in part.gates
    } == _PREFLIGHT_ENTRIES
    assert all(entry.gate in US_CHECK_SPECS for entry in part.gates)

    pool = {entry.id: entry for entry in us_part_manifest("pool").gates}
    agreement = pool["us_pool_legacy_spine_agreement"]
    assert agreement.phase == "pool.end"
    assert agreement.criticality == "release_blocking"
    assert agreement.applies_when.condition == "legacy_two_spine"
    assert US_CHECK_SPECS[agreement.gate].gate == (
        "microcosm.build.us_runtime.spine_agreement:spine_agreement_gate"
    )


# ---------------------------------------------------------------------------
# The command line, on synthetic inputs
# ---------------------------------------------------------------------------


def _load_preflight_cli():
    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "preflight_us_release_gates.py"
    )
    spec = importlib.util.spec_from_file_location("preflight_us_release_gates", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


#: One person per household: (household id, source year, source household id,
#: support channel, clone index, keogh_distributions, state returns, PUF
#: capital-gains tail donor or None).
_POOL = (
    (1, 2024, 11, "asec", 0, 500.0, 1.0, None),
    (2, 2024, 22, "asec", 0, 0.0, 0.0, None),
    (3, 2023, 11, "puf_tax_detail", 2, 700.0, 1.0, 9001),
    (4, 2023, 44, "asec", 0, 0.0, 0.0, None),
)


def _frame(
    *,
    with_capital_gains_tail: bool = True,
    version: int = PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION,
) -> Frame:
    """A four-household pool with an adult in every SPM unit."""

    households = range(len(_POOL))
    ids = np.asarray([row[0] for row in _POOL], dtype=np.int64)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            "source_year": [row[1] for row in _POOL],
            "source_household_id": [row[2] for row in _POOL],
            "source_person_id": [f"{row[1]}{row[2]:04d}{row[0]:02d}" for row in _POOL],
            "person_support_channel": [row[3] for row in _POOL],
            "person_support_clone_index": [row[4] for row in _POOL],
            "keogh_distributions": [row[5] for row in _POOL],
            "age": np.full(len(_POOL), 40.0),
            TAX_UNIT_ROLE_COLUMN: "HEAD",
            **dict.fromkeys(PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS, 0.0),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": ids,
            "household_support_channel": [row[3] for row in _POOL],
            "household_support_clone_index": [row[4] for row in _POOL],
            "state_return_count": [row[6] for row in _POOL],
        }
    )
    tax_unit = pd.DataFrame(
        {"tax_unit_id": ids, "tax_unit_support_clone_index": [row[4] for row in _POOL]}
    )
    if with_capital_gains_tail:
        tax_unit["puf_capital_gains_tail_transfer_applied"] = [
            _POOL[index][7] is not None for index in households
        ]
        tax_unit["puf_capital_gains_tail_donor_source_id"] = [
            -1 if _POOL[index][7] is None else _POOL[index][7] for index in households
        ]
        tax_unit[PUF_CAPITAL_GAINS_TAIL_VERSION_COLUMN] = np.where(
            tax_unit["puf_capital_gains_tail_transfer_applied"], version, 0
        )
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": tax_unit,
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        US_SCHEMA,
        {"household": Weights(np.full(len(_POOL), 100.0), WeightKind.CALIBRATED)},
    )


def test_tail_versions_mark_only_clone_two():
    frame = _frame()
    versions = frame.table("tax_unit")[PUF_CAPITAL_GAINS_TAIL_VERSION_COLUMN]
    assert versions.tolist() == [
        0,
        0,
        PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION,
        0,
    ]
    assert frame.table("household")["household_support_clone_index"].tolist() == [
        0,
        0,
        2,
        0,
    ]


def _keogh_probe() -> ReformCoverageProbe:
    """A probe whose leaf two households carry: thin support, an AT-RISK."""

    return ReformCoverageProbe(
        id="keogh",
        name="keogh",
        parameter_changes={},
        neutralized_variable="keogh_distributions",
        budget_measure="income_tax",
        binding_inputs=("keogh_distributions",),
        min_abs_effect=1e6,
        reason="synthetic",
        issue="PolicyEngine/microcosm#test",
        expected_sign="positive",
    )


#: Each case: the pool, the probes, the selection's identities (None for a new
#: lineage), the exit code, and each entry's status in the part's results.
_CASES = {
    "clean": (
        _frame,
        (),
        None,
        0,
        {
            "us_preflight_selection_carryover": "not_applicable",
            "us_preflight_capital_gains_tail": "passed",
            "us_preflight_zero_support": "passed",
            "us_preflight_export_mass_parity_risk": "passed",
            "us_preflight_smoke_probe_support": "passed",
            "us_preflight_smoke_probe_thin_support": "passed",
            "us_preflight_spm_composition": "passed",
        },
    ),
    "thin_probe_support": (
        _frame,
        (_keogh_probe,),
        None,
        2,
        {
            "us_preflight_selection_carryover": "not_applicable",
            "us_preflight_capital_gains_tail": "passed",
            "us_preflight_zero_support": "passed",
            "us_preflight_export_mass_parity_risk": "passed",
            "us_preflight_smoke_probe_support": "passed",
            "us_preflight_smoke_probe_thin_support": "failed",
            "us_preflight_spm_composition": "passed",
        },
    ),
    "no_capital_gains_tail": (
        lambda: _frame(with_capital_gains_tail=False),
        (),
        None,
        1,
        {
            "us_preflight_selection_carryover": "not_applicable",
            "us_preflight_capital_gains_tail": "failed",
            "us_preflight_zero_support": "passed",
            "us_preflight_export_mass_parity_risk": "passed",
            "us_preflight_smoke_probe_support": "passed",
            "us_preflight_smoke_probe_thin_support": "passed",
            "us_preflight_spm_composition": "passed",
        },
    ),
    "unmapped_selection": (
        _frame,
        (_keogh_probe,),
        ((2024, 11, "asec", 0), (2024, 99, "asec", 0)),
        1,
        {
            "us_preflight_selection_carryover": "failed",
            "us_preflight_capital_gains_tail": "passed",
            # The selection did not map: these had nothing to grade.
            "us_preflight_zero_support": "evidence_absent",
            "us_preflight_export_mass_parity_risk": "passed",
            "us_preflight_smoke_probe_support": "evidence_absent",
            "us_preflight_smoke_probe_thin_support": "evidence_absent",
            "us_preflight_spm_composition": "passed",
        },
    ),
}


def _run_cli(monkeypatch, tmp_path: Path, case: str) -> tuple[int, dict]:
    """The preflight's command line on the case's synthetic base, with every
    optional input given; returns its exit code and its JSON report."""

    make_frame, probes, identities, _exit_code, _statuses = _CASES[case]
    frame = make_frame()
    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda path, *, checks_mode: (frame, None, None),
    )
    spec = TargetSpec(
        name="state_returns_total",
        entity="household",
        value=100.0,
        measure="state_return_count",
        source="synthetic",
    )
    monkeypatch.setattr(
        preflight_module,
        "_load_ledger_target_specs",
        lambda path, *, target_period, ledger_facts_sha256, **kwargs: (spec,),
    )
    monkeypatch.setattr(
        preflight_module,
        "us_release_reform_coverage_probes",
        lambda: tuple(make_probe() for make_probe in probes),
    )
    monkeypatch.setattr(
        preflight_module,
        "_release_tool_module",
        lambda: SimpleNamespace(
            _engine_input_variables=lambda: ("keogh_distributions",)
        ),
    )
    monkeypatch.setattr(
        preflight_module, "us_input_mass_reviewed_exclusions", lambda label: {}
    )
    reference = tmp_path / "reference.json"
    reference.write_text(
        json.dumps(
            us_input_mass_reference_payload(
                frame,
                columns=("keogh_distributions",),
                build="populace-us-2024-current",
                filename="microcosm_us_2024.h5",
                sha256="a" * 64,
                vintage="2024",
            )
        )
    )
    argv = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--export-input-mass-reference-record",
        str(reference),
        "--ledger-facts",
        str(tmp_path / "consumer_facts.jsonl"),
        "--json-out",
        str(tmp_path / "preflight-base.json"),
    ]
    if identities is None:
        argv.append("--new-lineage")
    else:
        monkeypatch.setattr(
            preflight_module,
            "load_selection_source_from_manifest",
            lambda path: SelectionSource(
                join_key=DEFAULT_SELECTION_JOIN_KEY,
                identities=[list(identity) for identity in identities],
                provenance={"kind": "test"},
            ),
        )
        argv.extend(["--selection-source-manifest", str(tmp_path / "selection.json")])
    exit_code = _load_preflight_cli().main(argv)
    report = json.loads((tmp_path / "preflight-base.json").read_text())
    return exit_code, report


_CASES["obsolete_tail"] = (
    lambda: _frame(version=3),
    *_CASES["no_capital_gains_tail"][1:],
)


@pytest.mark.parametrize("case", sorted(_CASES))
def test_preflight_exit_codes_are_unchanged(monkeypatch, tmp_path, case) -> None:
    exit_code, report = _run_cli(monkeypatch, tmp_path, case)

    assert exit_code == report["exit_code"] == _CASES[case][3]


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_preflight_writes_its_part_beside_its_report(
    monkeypatch, tmp_path, case
) -> None:
    exit_code, report = _run_cli(monkeypatch, tmp_path, case)

    results = tmp_path / "preflight-base.check_results.json"
    assert results.is_file()
    document = json.loads(results.read_text())
    (part,) = document["parts"]
    assert part["part"] == _PART
    assert part["finished"] is True
    # The preflight's default --checks enforce grades every check, then stops
    # its one stage when a release_blocking entry fails; the report lists
    # every check either way.
    assert part["run"]["mode"] == "enforce"
    assert part["stopped_at"] == (f"{_PART}.inputs" if exit_code == 1 else None)
    assert part["run"]["release_candidate"] is False
    assert part["run"]["conditions"] == {
        "selection_source_supplied": _CASES[case][2] is not None
    }
    (stage,) = part["stages"]
    assert stage["stage"] == f"{_PART}.inputs"
    statuses = {outcome["entry"]: outcome["status"] for outcome in stage["outcomes"]}
    assert statuses == _CASES[case][4]
    blocking = {
        outcome["entry"] for outcome in stage["outcomes"] if outcome["blocking"]
    }
    assert bool(blocking) == (exit_code == 1)
    # A check the report lists as SKIPPED is an entry without evidence.
    skipped = {
        check["name"] for check in report["checks"] if check["status"] == "SKIPPED"
    }
    absent = {
        entry for entry, status in statuses.items() if status == "evidence_absent"
    }
    assert len(absent) == (
        len(skipped - {"selection_carryover"}) + ("smoke_probe_support" in skipped)
    )


def test_the_smoke_probe_audit_is_graded_once(monkeypatch, tmp_path) -> None:
    # Its support and thin-support entries grade the same audit, which the
    # report lists once, so a preflight runs the audit once.
    audits: list[tuple[object, ...]] = []
    real_audit = preflight_module.check_smoke_probe_support

    def counted_audit(*args, **kwargs):
        audits.append(args)
        return real_audit(*args, **kwargs)

    monkeypatch.setattr(preflight_module, "check_smoke_probe_support", counted_audit)

    _run_cli(monkeypatch, tmp_path, "clean")

    assert len(audits) == 1
