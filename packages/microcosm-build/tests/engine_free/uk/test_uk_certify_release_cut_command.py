"""The release-cut certifier command's Logbook pins (microcosm#823 E1).

The certifier had never run end to end on a real candidate: its Logbook pin
roles carried a digest without the byte size the pin digest requires, so
every certification refused up front. The command is exercised here with
its battery stubbed, on the pins alone, and on the inputs it binds before
any gate reads them: the spine the calibration recorded as the candidate's
parent, that spine's build sidecar, the one the build record's digest names,
the sidecar's geography binding, and its recorded package pins and area
definition, recomputed from the conditioned supports (microcosm#931); and on
the candidate it loads, which must carry no geographic clone index.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from microcosm.build.logbook_adoption import role_pins_digest
from microcosm.build.uk_runtime import spine_build
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from test_support.microcosm_build.uk_full_build_cli import (
    geography_first_sidecar_fields,
    release_spine_supports,
)
from test_support.microcosm_build.uk_reform_validation import (
    complete_uk_reform_validation,
)
from tools import certify_uk_release_cut as certify


def test_certifier_pins_carry_the_byte_sizes_the_logbook_digest_requires(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    candidate.write_bytes(b"candidate bytes")
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text('{"fact": 1}\n' * 3)
    candidate_sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
    # The parser refuses aliased paths, so every evidence file is its own.
    placeholders = {}
    for name in (
        "spine.h5",
        "calibration_diagnostics.json",
        "build_record.json",
        "terminal_gates.json",
        "input_mass_reference.json",
        "reference_surface.json",
        "score_vs_reference.json",
        "reference.json",
        "reform_validation.json",
    ):
        placeholders[name] = tmp_path / name
        placeholders[name].write_text("{}")
    facts_sha = "1" * 64
    captured: dict[str, object] = {}

    def fake_run(args, state):
        captured["state"] = state
        return {"shippable": True}

    monkeypatch.setattr(certify, "_run", fake_run)
    monkeypatch.setattr(certify, "resolve_predecessor", lambda digest: None)
    monkeypatch.setattr(certify, "record_terminal_attempt", lambda **kwargs: None)

    assert (
        certify.main(
            [
                "--candidate-h5",
                str(candidate),
                "--candidate-sha256",
                candidate_sha,
                "--candidate-name",
                "microcosm_uk_2024_25",
                "--spine-h5",
                str(placeholders["spine.h5"]),
                "--spine-sha256",
                hashlib.sha256(placeholders["spine.h5"].read_bytes()).hexdigest(),
                "--diagnostics-json",
                str(placeholders["calibration_diagnostics.json"]),
                "--build-record-json",
                str(placeholders["build_record.json"]),
                "--seam-gate-report",
                str(placeholders["terminal_gates.json"]),
                "--ledger-facts",
                str(ledger),
                "--ledger-facts-sha256",
                facts_sha,
                "--ledger-manifest-sha256",
                "2" * 64,
                "--input-mass-reference",
                str(placeholders["input_mass_reference.json"]),
                "--reference-surface",
                str(placeholders["reference_surface.json"]),
                "--score-receipt",
                str(placeholders["score_vs_reference.json"]),
                "--reform-validation-json",
                str(placeholders["reform_validation.json"]),
                "--reference-record",
                str(placeholders["reference.json"]),
                "--release-id",
                "microcosm-uk-2024-25-national",
                "--release-cut-gate-json",
                str(tmp_path / "release_cut_gates.json"),
                "--certification-json",
                str(tmp_path / "release_certification.json"),
            ]
        )
        == 0
    )

    state = captured["state"]
    assert state.input_pins_digest == role_pins_digest(
        {
            "candidate_h5": {
                "sha256": candidate_sha,
                "size_bytes": len(b"candidate bytes"),
            },
            "ledger_facts": {
                "sha256": facts_sha,
                "size_bytes": (ledger / "consumer_facts.jsonl").stat().st_size,
            },
            "spine_h5": {
                "sha256": hashlib.sha256(
                    placeholders["spine.h5"].read_bytes()
                ).hexdigest(),
                "size_bytes": placeholders["spine.h5"].stat().st_size,
            },
        }
    )
    assert state.build_id.startswith("uk-frs-release-certification-attempt-")
    assert '"shippable": true' in capsys.readouterr().out


def test_certifier_refuses_a_spine_that_is_not_the_candidates_recorded_parent(
    monkeypatch, tmp_path: Path
) -> None:
    """Review C1: the supplied spine pins fine on its own hash but is not the
    parent the build record and the certified diagnostics name; the certifier
    refuses before any gate reads its receipts."""
    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    candidate.write_bytes(b"candidate bytes")
    spine = tmp_path / "spine.h5"
    spine.write_bytes(b"spine B bytes")
    (tmp_path / "spine.build.json").write_text('{"stages": ["frs_spine"]}')
    parent_a = "3" * 64
    diagnostics = tmp_path / "calibration_diagnostics.json"
    diagnostics.write_text(
        json.dumps({"build": {"input_posture": {"sha256": parent_a}}, "targets": []})
    )
    build_record = tmp_path / "build_record.json"
    build_record.write_text(
        json.dumps(
            {
                "artifacts": {
                    "diagnostics_json": {
                        "sha256": hashlib.sha256(diagnostics.read_bytes()).hexdigest()
                    }
                },
                "input_posture": {"sha256": parent_a},
                "source_pins": {"input_h5": {"sha256": parent_a}},
            }
        )
    )
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text('{"fact": 1}\n')
    for name in (
        "terminal_gates.json",
        "input_mass_reference.json",
        "reference_surface.json",
        "score.json",
        "reference.json",
    ):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(certify, "resolve_predecessor", lambda digest: None)
    monkeypatch.setattr(certify, "record_terminal_attempt", lambda **kwargs: None)

    with pytest.raises(SystemExit, match="not the candidate's recorded parent"):
        certify.main(
            [
                "--candidate-h5",
                str(candidate),
                "--candidate-sha256",
                hashlib.sha256(candidate.read_bytes()).hexdigest(),
                "--candidate-name",
                "microcosm_uk_2024_25",
                "--spine-h5",
                str(spine),
                "--spine-sha256",
                hashlib.sha256(spine.read_bytes()).hexdigest(),
                "--diagnostics-json",
                str(diagnostics),
                "--build-record-json",
                str(build_record),
                "--seam-gate-report",
                str(tmp_path / "terminal_gates.json"),
                "--ledger-facts",
                str(ledger),
                "--ledger-facts-sha256",
                "1" * 64,
                "--ledger-manifest-sha256",
                "2" * 64,
                "--input-mass-reference",
                str(tmp_path / "input_mass_reference.json"),
                "--reference-surface",
                str(tmp_path / "reference_surface.json"),
                "--score-receipt",
                str(tmp_path / "score.json"),
                "--reform-validation-json",
                str(tmp_path / "reform_validation.json"),
                "--reference-record",
                str(tmp_path / "reference.json"),
                "--release-id",
                "microcosm-uk-2024-25-national",
                "--release-cut-gate-json",
                str(tmp_path / "release_cut_gates.json"),
                "--certification-json",
                str(tmp_path / "release_certification.json"),
            ]
        )


def test_certifier_refuses_a_reference_surface_of_another_build(tmp_path: Path):
    """The export-surface and coverage gates compare with the build the score
    and the input-mass gate compare with (microcosm#1095)."""

    import argparse

    record = tmp_path / "reference.json"
    record.write_text(
        json.dumps(
            {
                "release": "microcosm-uk-2024-25-national",
                "build": "build-a",
                "sha256": "1" * 64,
            }
        )
    )
    surface = tmp_path / "reference_surface.json"

    def write_surface(build: str, sha256: str) -> None:
        surface.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "kind": "uk_reference_surface",
                    "label": f"microcosm-uk-2024-25-national@{build}",
                    "sha256": sha256,
                    "minimum_nondefault_mass_share": 1e-6,
                    "export_columns": ["person.age"],
                    "populated_inputs": ["age"],
                    "thin_inputs": [],
                }
            )
        )

    args = argparse.Namespace(reference_record=record, reference_surface=surface)
    write_surface("build-b", "2" * 64)
    with pytest.raises(SystemExit, match="not the cut's reference"):
        certify._reference_surface(args)
    write_surface("build-a", "2" * 64)
    with pytest.raises(SystemExit, match="not the cut's reference"):
        certify._reference_surface(args)
    write_surface("build-a", "1" * 64)
    assert certify._reference_surface(args).label == (
        "microcosm-uk-2024-25-national@build-a"
    )


def test_certifier_refuses_a_reference_record_of_the_dense_line(tmp_path: Path):
    """The certifier compares a national cut with the national line's current
    build (the review of microcosm#1574)."""

    import argparse

    record = tmp_path / "reference.json"
    record.write_text(
        json.dumps(
            {
                "release": "microcosm-uk-2024-25-dense",
                "build": "uk-local-candidate-x",
                "sha256": "1" * 64,
            }
        )
    )
    args = argparse.Namespace(
        reference_record=record,
        reference_surface=tmp_path / "reference_surface.json",
        input_mass_reference=tmp_path / "input_mass_reference.json",
    )
    with pytest.raises(SystemExit, match="national line's current build"):
        certify._reference_surface(args)
    with pytest.raises(SystemExit, match="national line's current build"):
        certify._input_mass_reference(args)


class _PastTheBoundInputsError(Exception):
    """Raised by the first step after the certifier binds its inputs."""


def _certify_bound_inputs(
    tmp_path: Path,
    monkeypatch,
    *,
    recorded_sidecar,
    sidecar_fields=None,
    edit=None,
    supports=None,
    ledger_read=None,
    reform_validation=None,
) -> None:
    """Run the certifier on stand-in inputs whose spine is the candidate's
    recorded parent, its build record recording ``recorded_sidecar`` as the
    spine sidecar's digest (``None`` records none); a run past the inputs is
    stopped at the Ledger read by :class:`_PastTheBoundInputsError`, unless
    ``ledger_read`` stands in for that read.

    The sidecar is a release spine of this package (microcosm#931): one
    clone, the geography-first roster's stages, the geography block the toy
    conditioned supports compose, which stand as sources.yaml's
    (``release_spine_supports``), and the package's pins for its stages. The
    certifier is handed those supports, or the flags ``supports`` gives.
    ``sidecar_fields`` replaces any of the sidecar's fields, and ``edit``
    changes the sidecar in place before it is written. The reform
    validation scores every configured reform on the candidate, unless
    ``reform_validation`` changes it in place before it is written.
    """
    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    candidate.write_bytes(b"candidate bytes")
    spine = tmp_path / "spine.h5"
    spine.write_bytes(b"spine bytes")
    sidecar = tmp_path / "spine.build.json"
    flags, block = release_spine_supports(monkeypatch, tmp_path / "supports")
    stages = geography_first_sidecar_fields("frs_spine")["stages"]
    written = {
        "stages": stages,
        "geographic_clone_count": 1,
        "geography": block,
        **spine_build.uk_spine_package_pins(stages),
        **(sidecar_fields or {}),
    }
    if edit is not None:
        edit(written)
    sidecar.write_text(json.dumps(written))
    parent = hashlib.sha256(spine.read_bytes()).hexdigest()
    diagnostics = tmp_path / "calibration_diagnostics.json"
    diagnostics.write_text(
        json.dumps({"build": {"input_posture": {"sha256": parent}}, "targets": []})
    )
    record = {
        "artifacts": {
            "diagnostics_json": {
                "sha256": hashlib.sha256(diagnostics.read_bytes()).hexdigest()
            }
        },
        "input_posture": {"sha256": parent},
        "source_pins": {"input_h5": {"sha256": parent}},
    }
    if recorded_sidecar is not None:
        record["spine_provenance"] = {
            "sidecar": {"sha256": recorded_sidecar(sidecar.read_bytes())}
        }
    build_record = tmp_path / "build_record.json"
    build_record.write_text(json.dumps(record))
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text('{"fact": 1}\n')
    for name in (
        "terminal_gates.json",
        "input_mass_reference.json",
        "reference_surface.json",
        "score.json",
        "reference.json",
    ):
        (tmp_path / name).write_text("{}")
    validation = complete_uk_reform_validation(
        dataset_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest()
    )
    if reform_validation is not None:
        reform_validation(validation)
    (tmp_path / "reform_validation.json").write_text(json.dumps(validation))
    monkeypatch.setattr(certify, "resolve_predecessor", lambda digest: None)
    monkeypatch.setattr(certify, "record_terminal_attempt", lambda **kwargs: None)

    def past_the_inputs(*args, **kwargs):
        raise _PastTheBoundInputsError

    monkeypatch.setattr(
        certify,
        "load_ledger_consumer_artifact",
        past_the_inputs if ledger_read is None else ledger_read,
    )
    certify.main(
        [
            "--candidate-h5",
            str(candidate),
            "--candidate-sha256",
            hashlib.sha256(candidate.read_bytes()).hexdigest(),
            "--candidate-name",
            "microcosm_uk_2024_25",
            "--spine-h5",
            str(spine),
            "--spine-sha256",
            parent,
            "--diagnostics-json",
            str(diagnostics),
            "--build-record-json",
            str(build_record),
            "--seam-gate-report",
            str(tmp_path / "terminal_gates.json"),
            "--ledger-facts",
            str(ledger),
            "--ledger-facts-sha256",
            "1" * 64,
            "--ledger-manifest-sha256",
            "2" * 64,
            "--input-mass-reference",
            str(tmp_path / "input_mass_reference.json"),
            "--reference-surface",
            str(tmp_path / "reference_surface.json"),
            "--score-receipt",
            str(tmp_path / "score.json"),
            "--reform-validation-json",
            str(tmp_path / "reform_validation.json"),
            "--reference-record",
            str(tmp_path / "reference.json"),
            "--release-id",
            "microcosm-uk-2024-25-national",
            "--release-cut-gate-json",
            str(tmp_path / "release_cut_gates.json"),
            "--certification-json",
            str(tmp_path / "release_certification.json"),
            *(flags if supports is None else supports),
        ]
    )


@pytest.mark.parametrize(
    "recorded_sidecar",
    [
        pytest.param(
            lambda written: hashlib.sha256(written + b"\n").hexdigest(),
            id="rewritten-since",
        ),
        pytest.param(None, id="unrecorded"),
    ],
)
def test_certifier_refuses_a_spine_sidecar_the_calibration_did_not_record(
    monkeypatch, tmp_path: Path, recorded_sidecar
) -> None:
    """The spine's build sidecar is evidence: its stage names and fit-weight
    records feed the release-cut battery, and the certification holds its
    geography binding to a release's (microcosm#931). The certifier refuses a
    sidecar whose bytes are not the ones the build record's
    spine_provenance.sidecar.sha256 names, or one the record names none for,
    before any gate reads it, naming the field and no digest."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(tmp_path, monkeypatch, recorded_sidecar=recorded_sidecar)
    message = str(refused.value)
    assert message == (
        "error: the spine build sidecar beside --spine-h5 is not the one the "
        "calibration recorded (build_record.spine_provenance.sidecar.sha256); "
        "its stage names, fit-weight records and geography binding must be the "
        "ones this candidate was calibrated on."
    )


def test_certifier_binds_the_spine_sidecar_the_calibration_recorded(
    monkeypatch, tmp_path: Path
) -> None:
    """A sidecar whose digest the build record carries passes the check, and
    the certifier goes on to read the Ledger (microcosm#931)."""
    with pytest.raises(_PastTheBoundInputsError):
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
        )


def _drop_the_vat_reform(payload: dict) -> None:
    payload["reforms"] = [
        row
        for row in payload["reforms"]
        if row["id"] != "uk_vat_standard_rate_plus_1pp"
    ]


def _another_candidate(payload: dict) -> None:
    payload["dataset"]["sha256"] = "0" * 64


def _another_release(payload: dict) -> None:
    payload["release_id"] = "another-release"


@pytest.mark.parametrize(
    ("reform_validation", "named"),
    [
        (_drop_the_vat_reform, "uk_vat_standard_rate_plus_1pp"),
        (_another_candidate, "0" * 64),
        (_another_release, "another-release"),
    ],
)
def test_certifier_refuses_an_incomplete_reform_validation_before_any_gate(
    monkeypatch, tmp_path: Path, reform_validation, named
) -> None:
    """A reform validation that is missing a configured reform, was scored
    on another file or names another release is refused with the inputs,
    before the Ledger read: no release check runs and no check report is
    written."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            reform_validation=reform_validation,
        )
    assert "reform validation" in str(refused.value)
    assert named in str(refused.value)
    assert not (tmp_path / "release_cut_gates.json").exists()


def test_certifier_refuses_an_empty_reform_validation_before_any_gate(
    monkeypatch, tmp_path: Path
) -> None:
    def remove(payload: dict) -> None:
        payload.clear()

    with pytest.raises(SystemExit, match="reform validation"):
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            reform_validation=remove,
        )
    assert not (tmp_path / "release_cut_gates.json").exists()


_GEOGRAPHY_LEAD = (
    "error: a national release certifies only a spine of one geographic clone "
    "whose geography binding is a release's (microcosm#931); "
)


@pytest.mark.parametrize(
    ("sidecar_fields", "refusal"),
    [
        pytest.param(
            {"geographic_clone_count": 3},
            "the spine sidecar's binding fails: geographic_clone_count is not K = 1.",
            id="three-clones",
        ),
        pytest.param(
            {"geography": None},
            "the spine sidecar records no geography binding (a spine that runs "
            "no area draw writes none).",
            id="no-binding",
        ),
    ],
)
def test_certifier_refuses_a_spine_binding_before_any_gate(
    monkeypatch, tmp_path: Path, sidecar_fields, refusal
) -> None:
    """The certifier holds the recorded sidecar's geography binding to a
    release's before any gate runs (microcosm#931): a spine of three clones,
    or one that records no binding, is refused before the Ledger read, so no
    release-cut battery runs and no signed report is written for it; the
    refusal is the composer's, naming fields and K only."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            sidecar_fields=sidecar_fields,
        )
    assert str(refused.value) == _GEOGRAPHY_LEAD + refusal
    assert not (tmp_path / "release_cut_gates.json").exists()


_PACKAGE_LEAD = (
    "error: a release certifies only a spine built from the package it is "
    "certified with (microcosm#931); the spine sidecar fails it: "
)


def _zero_digest(sidecar: dict) -> None:
    sidecar["geography"]["definition_sha256"] = "0" * 64


def _old_knots(sidecar: dict) -> None:
    """The knots' pin of another commit: a spine built before they moved."""
    sidecar["resource_pins"]["high_value_home_value_knots.json"] = "0" * 64


def _old_adult_table(sidecar: dict) -> None:
    sidecar["stage_artifact_pins"]["frs_spine"]["adult"]["sha256"] = "0" * 64


def _unpinned_knots(sidecar: dict) -> None:
    del sidecar["resource_pins"]["high_value_home_value_knots.json"]


@pytest.mark.parametrize(
    ("edit", "failures"),
    [
        pytest.param(
            _zero_digest,
            [
                "its geography binding's definition_sha256 does not name the "
                "definition the registered conditioned supports compose at the "
                "declared seed"
            ],
            id="zero-digest",
        ),
        pytest.param(
            _old_knots,
            [
                "its resource_pins.high_value_home_value_knots.json is not the "
                "package's pin"
            ],
            id="resource",
        ),
        pytest.param(
            _unpinned_knots,
            [
                "its resource_pins.high_value_home_value_knots.json is missing, "
                "though the package declares it for the stages it ran"
            ],
            id="resource-missing",
        ),
        pytest.param(
            _old_adult_table,
            ["its stage_artifact_pins.frs_spine.adult is not the package's pin"],
            id="artifact",
        ),
    ],
)
def test_certifier_refuses_a_spine_built_from_another_package(
    monkeypatch, tmp_path: Path, edit, failures
) -> None:
    """The spine may have been built at another commit than the certifier's
    (microcosm#931): a sidecar whose area definition digest is not the one
    the conditioned supports compose (a zero digest), or whose recorded
    resource or stage artifact pins are not the package's, is refused before
    the Ledger read, naming the field, the resource or the artifact and no
    digest, and no release-cut battery runs."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            edit=edit,
        )
    assert str(refused.value) == _PACKAGE_LEAD + "; ".join(failures) + "."
    assert "0" * 16 not in str(refused.value)
    assert not (tmp_path / "release_cut_gates.json").exists()


def test_certifier_requires_the_registered_conditioned_supports(
    monkeypatch, tmp_path: Path
) -> None:
    """The certifier recomputes the spine's area definition from the three
    conditioned supports (microcosm#931), so it refuses to go on without
    them, or with one sources.yaml's register does not hold, naming the
    flags, before the Ledger read."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            supports=[],
        )
    assert str(refused.value) == (
        "error: the certifier requires --spine-support-ew, "
        "--spine-support-scotland, --spine-support-ni: the conditioned "
        "atomic-area supports the spine's areas were drawn on, from which it "
        "recomputes the spine's area definition (microcosm#931)."
    )
    # The harness writes the registered toys under its own directory's
    # supports; the Northern Ireland flag names another file.
    other = tmp_path / "other.npz"
    other.write_bytes(b"not the registered support")
    run = tmp_path / "off-register"
    run.mkdir()
    flags = [
        argument
        for system, flag in spine_build.SPINE_SUPPORT_FLAGS.items()
        for argument in (
            flag,
            str(
                other
                if flag == "--spine-support-ni"
                else run / "supports" / f"{system}.npz"
            ),
        )
    ]
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            run,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            supports=flags,
        )
    assert str(refused.value) == (
        "error: --spine-support-ni is not the conditioned support sources.yaml "
        "registers for uk_ni_data_zone_2021: its SHA-256 or size is not the "
        "register's (microcosm#931)."
    )


def _candidate_with(*indexed: str) -> SimpleNamespace:
    """A stand-in candidate frame whose ``indexed`` entities carry their
    geographic clone index, at zero."""
    tables = {}
    for entity in ("person", "benunit", "household"):
        table = pd.DataFrame({f"{entity}_id": [1, 2]})
        if entity in indexed:
            table[ladder_clone_index_column(entity)] = 0
        tables[entity] = table
    return SimpleNamespace(table=tables.__getitem__)


@pytest.mark.parametrize("entity", ["person", "benunit", "household"])
def test_certifier_refuses_a_candidate_that_carries_a_clone_index(entity) -> None:
    """The national release boundary drops each entity's geographic clone
    index, constant at one clone, and the release cut's degenerate gate skips
    what the national line drops, so the certifier refuses a candidate that
    kept one itself, naming the column and no value (microcosm#931)."""
    with pytest.raises(SystemExit) as refused:
        certify._refuse_clone_indexed_candidate(_candidate_with(entity))
    assert str(refused.value) == (
        "error: a national release carries no geographic clone index "
        f"(microcosm#931); the candidate carries {ladder_clone_index_column(entity)}."
    )


def test_certifier_takes_a_candidate_without_a_clone_index() -> None:
    """A national candidate as the national line writes it carries no clone
    index, and passes (microcosm#931)."""
    assert certify._refuse_clone_indexed_candidate(_candidate_with()) is None


class _PastTheFrameLoadError(Exception):
    """Raised by the first step after the certifier loads the candidate."""


def _past_the_ledger(monkeypatch, candidate) -> object:
    """Stand in for every step from the Ledger read to the candidate's load,
    the load returning ``candidate`` and the next step raising
    :class:`_PastTheFrameLoadError`; return the Ledger read's stand-in."""

    registry = SimpleNamespace(registry="registry", unsupported=())
    for name, stand_in in (
        ("require_uk_chronicle_feed_row_contracts", lambda *a, **k: None),
        ("uk_derived_fact_rows", lambda: ()),
        ("compile_uk_target_registry", lambda *a, **k: registry),
        ("compile_uk_local_target_registry", lambda *a, **k: registry),
        ("load_uk_local_area_crosswalk", lambda: None),
        ("load_uk_frs_release", lambda: SimpleNamespace(calibration_year=2025)),
        ("uk_registry_on_calibration_line", lambda reg, **k: (reg, None)),
        # An invented evaluation date: the test reads no clock.
        ("exclusion_evaluation_date", lambda value: date(2026, 1, 1)),
        ("load_uk_calibration_measure_exclusions", lambda: {}),
        ("apply_uk_calibration_measure_exclusions", lambda reg, *a, **k: (reg, None)),
        ("load_uk_support_floor_declaration", lambda: None),
        ("narrow_uk_registry_by_support_floor", lambda reg, *a, **k: reg),
        ("load_uk_national_frame", lambda path: (candidate, {})),
    ):
        monkeypatch.setattr(certify, name, stand_in)

    def past_the_frame_load(*args, **kwargs):
        raise _PastTheFrameLoadError

    monkeypatch.setattr(certify, "uk_solve_year_frame", past_the_frame_load)
    return lambda *args, **kwargs: SimpleNamespace(
        fact_schema_versions={}, facts_sha256="1" * 64, facts=()
    )


@pytest.mark.parametrize("entity", ["person", "benunit", "household"])
def test_certifier_refuses_a_clone_indexed_candidate_where_it_loads_it(
    monkeypatch, tmp_path: Path, entity
) -> None:
    """The certifier's run reaches the candidate's load past every input
    check and the Ledger read, and refuses there a candidate that carries a
    geographic clone index, before anything reads the frame (microcosm#931):
    without the refusal in the run this test fails, since the run goes on to
    the next step. A candidate without the index goes on to it."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            ledger_read=_past_the_ledger(monkeypatch, _candidate_with(entity)),
        )
    assert str(refused.value) == (
        "error: a national release carries no geographic clone index "
        f"(microcosm#931); the candidate carries {ladder_clone_index_column(entity)}."
    )
    run = tmp_path / "without"
    run.mkdir()
    with pytest.raises(_PastTheFrameLoadError):
        _certify_bound_inputs(
            run,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            ledger_read=_past_the_ledger(monkeypatch, _candidate_with()),
        )
