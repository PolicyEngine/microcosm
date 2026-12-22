"""The UK release-cut certifier (microcosm#823 E1, tracker task 7b · 6).

``microcosm.build.uk_runtime.release_cut_certifier`` certifies a calibrated
UK national candidate from the inputs ``tools/certify_build.py`` derives from
a UK build folder. The certifier had never run end to end on a real
candidate: its Logbook pin roles carried a digest without the byte size the
pin digest requires, so every certification refused up front. It is
exercised here with its battery stubbed, on the pins alone and on the
Logbook row each attempt writes; on the inputs it binds before any gate
reads them: the spine the calibration recorded as the candidate's parent,
that spine's build sidecar, the one the build record's digest names, the
sidecar's geography binding, and its recorded package pins and area
definition, recomputed from the conditioned supports (microcosm#931); on the
commits the record names, from a clean checkout; on the candidate it loads,
which must carry no geographic clone index; and on what it hands the
record's composer.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from microcosm.build.check_run import StageBlockedError
from microcosm.build.gate_battery import GateStatus
from microcosm.build.logbook_adoption import role_pins_digest
from microcosm.build.uk_runtime import release_certification, spine_build
from microcosm.build.uk_runtime import release_cut_certifier as certifier
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.release_cut_certifier import (
    UKReleaseCutCertificationInputs,
    certify_uk_release_cut,
)
from test_support.microcosm_build.uk_full_build_cli import (
    geography_first_sidecar_fields,
    release_spine_supports,
)
from test_support.microcosm_build.uk_reform_validation import (
    complete_uk_reform_validation,
)
from test_support.paths import paths_for


def _load_fixture_module():
    path = paths_for("microcosm-build").tests / "uk_certification_fixtures.py"
    spec = importlib.util.spec_from_file_location("uk_certification_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_FIXTURES = _load_fixture_module()

#: The pipeline every certification attempt records its Logbook row under.
_CERTIFICATION_PIPELINE = "uk-frs-release-certification"
#: The paths the stand-in checkout's certifying commit changes.
_CHANGED_SINCE_BUILD = ["README.md", "docs/notes.md"]
_GIT_SETTINGS = (
    "-c",
    "user.name=Certifier Test",
    "-c",
    "user.email=certifier-test@example.invalid",
    "-c",
    "commit.gpgsign=false",
    "-c",
    "core.hooksPath=/dev/null",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(checkout: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", *_GIT_SETTINGS, "-C", str(checkout), *argv],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@dataclass(frozen=True)
class _Checkout:
    path: Path
    build_commit: str
    certifying_commit: str


def _checkout(directory: Path) -> _Checkout:
    """A clean checkout of two commits: the build's, then the certifying
    commit, which changes ``README.md`` and adds ``docs/notes.md``."""

    directory.mkdir(parents=True)
    _git(directory, "init", "-q")
    (directory / "README.md").write_text("built\n")
    _git(directory, "add", "README.md")
    _git(directory, "commit", "-q", "-m", "Build")
    build_commit = _git(directory, "rev-parse", "HEAD")
    (directory / "README.md").write_text("certified\n")
    (directory / "docs").mkdir()
    (directory / "docs" / "notes.md").write_text("notes\n")
    _git(directory, "add", "README.md", "docs/notes.md")
    _git(directory, "commit", "-q", "-m", "Certify")
    return _Checkout(
        path=directory,
        build_commit=build_commit,
        certifying_commit=_git(directory, "rev-parse", "HEAD"),
    )


#: Each evidence input's stand-in file; the certifier refuses two inputs
#: that are one file, so every one is its own.
_STAND_IN_FILES = {
    "spine_h5": "spine.h5",
    "diagnostics_json": "calibration_diagnostics.json",
    "build_record_json": "build_record.json",
    "seam_gate_report": "terminal_gates.json",
    "input_mass_reference": "input_mass_reference.json",
    "reference_surface": "reference_surface.json",
    "score_receipt": "score_vs_reference.json",
    "reference_record": "reference.json",
    "reform_validation": "reform_validation.json",
}


def _stand_in_inputs(
    tmp_path: Path, checkout: _Checkout, **fields
) -> UKReleaseCutCertificationInputs:
    """Inputs over stand-in files, each ``{}``, certified from ``checkout``;
    certification writes into ``tmp_path / "build"``, as in a build folder.
    ``fields`` replaces any input."""

    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    candidate.write_bytes(b"candidate bytes")
    files = {}
    for field, name in _STAND_IN_FILES.items():
        files[field] = tmp_path / name
        files[field].write_text("{}")
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text('{"fact": 1}\n' * 3)
    build_files = tmp_path / "build"
    inputs = UKReleaseCutCertificationInputs(
        candidate_h5=candidate,
        candidate_sha256=_sha(candidate),
        candidate_name="microcosm_uk_2024_25",
        spine_sha256=_sha(files["spine_h5"]),
        ledger_facts=ledger,
        ledger_facts_sha256="1" * 64,
        ledger_manifest_sha256="2" * 64,
        release_id="microcosm-uk-2024-25-national",
        release_cut_gate_json=build_files / "release_cut_gates.json",
        certification_json=build_files / "release_certification.json",
        national_check_results=(
            build_files / "microcosm_uk_2024_25.national.check_results.json"
        ),
        national_release_check_results=(
            build_files / "microcosm_uk_2024_25.national_release.check_results.json"
        ),
        spine_supports={},
        repository=checkout.path,
        **files,
    )
    return replace(inputs, **fields)


def _record_rows(monkeypatch) -> list[dict]:
    """Stand in for the Logbook: each attempt's row arguments, in order."""

    rows: list[dict] = []
    monkeypatch.setattr(certifier, "resolve_predecessor", lambda digest: digest)
    monkeypatch.setattr(
        certifier, "record_terminal_attempt", lambda **row: rows.append(row)
    )
    return rows


def test_certifier_pins_carry_the_byte_sizes_the_logbook_digest_requires(
    monkeypatch, tmp_path: Path
) -> None:
    checkout = _checkout(tmp_path / "checkout")
    inputs = _stand_in_inputs(tmp_path, checkout)
    captured: dict[str, object] = {}

    def fake_run(inputs, state, *, certifying_commit):
        captured["state"] = state
        captured["certifying_commit"] = certifying_commit
        return {"certified": True}

    monkeypatch.setattr(certifier, "_run", fake_run)
    _record_rows(monkeypatch)

    assert certify_uk_release_cut(inputs) == {"certified": True}

    state = captured["state"]
    assert state.input_pins_digest == role_pins_digest(
        {
            "candidate_h5": {
                "sha256": inputs.candidate_sha256,
                "size_bytes": len(b"candidate bytes"),
            },
            "ledger_facts": {
                "sha256": "1" * 64,
                "size_bytes": (inputs.ledger_facts / "consumer_facts.jsonl")
                .stat()
                .st_size,
            },
            "spine_h5": {
                "sha256": inputs.spine_sha256,
                "size_bytes": inputs.spine_h5.stat().st_size,
            },
        }
    )
    assert state.build_id.startswith("uk-frs-release-certification-attempt-")
    # The commit the record names as certifying is the checkout's.
    assert captured["certifying_commit"] == checkout.certifying_commit


def test_a_certified_attempt_records_its_logbook_row_beside_the_record(
    monkeypatch, tmp_path: Path
) -> None:
    """A certified attempt's row follows the build's own row, in the
    ``logbook-spool/`` folder beside the record, as ``certified``."""
    checkout = _checkout(tmp_path / "checkout")
    inputs = _stand_in_inputs(tmp_path, checkout, logbook_prev_row_digest="3" * 64)
    monkeypatch.setattr(
        certifier, "_run", lambda inputs, state, *, certifying_commit: {}
    )
    rows = _record_rows(monkeypatch)

    certify_uk_release_cut(inputs)

    (row,) = rows
    assert row["pipeline"] == _CERTIFICATION_PIPELINE
    assert row["disposition"] == "certified"
    assert row["spool_dir"] == tmp_path / "build" / "logbook-spool"
    assert row["predecessor"] == "3" * 64
    assert row["code_pin"] == checkout.certifying_commit
    assert row["state"].artifact_location.endswith("release_certification.json")


def test_a_refused_attempt_records_a_failed_row_and_an_error_report(
    monkeypatch, tmp_path: Path
) -> None:
    """A refused attempt still records its row, as ``failed``, with an
    error report under ``logbook-receipts/`` beside the record, and the
    refusal reaches the caller."""
    checkout = _checkout(tmp_path / "checkout")
    inputs = _stand_in_inputs(tmp_path, checkout)

    def refused(inputs, state, *, certifying_commit):
        raise SystemExit("error: refused for the test")

    monkeypatch.setattr(certifier, "_run", refused)
    rows = _record_rows(monkeypatch)

    with pytest.raises(SystemExit, match="refused for the test"):
        certify_uk_release_cut(inputs)

    (row,) = rows
    assert row["pipeline"] == _CERTIFICATION_PIPELINE
    assert row["disposition"] == "failed"
    assert row["spool_dir"] == tmp_path / "build" / "logbook-spool"
    (report,) = (tmp_path / "build" / "logbook-receipts").rglob("error.json")
    assert json.loads(report.read_text())["message"] == "error: refused for the test"
    assert not inputs.certification_json.exists()


def test_certifier_refuses_two_inputs_that_are_one_file(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path / "checkout")
    inputs = _stand_in_inputs(tmp_path, checkout)
    aliased = replace(inputs, reference_surface=inputs.reference_record)
    with pytest.raises(
        SystemExit, match="reference_surface is the same file as reference_record"
    ):
        certify_uk_release_cut(aliased)


def test_certifier_refuses_a_spine_that_is_not_the_candidates_recorded_parent(
    monkeypatch, tmp_path: Path
) -> None:
    """Review C1: the supplied spine pins fine on its own hash but is not the
    parent the build record and the certified diagnostics name; the certifier
    refuses before any gate reads its receipts."""
    checkout = _checkout(tmp_path / "checkout")
    inputs = _stand_in_inputs(tmp_path, checkout)
    inputs.spine_h5.write_bytes(b"spine B bytes")
    inputs.spine_h5.with_suffix(".build.json").write_text('{"stages": ["frs_spine"]}')
    parent_a = "3" * 64
    inputs.diagnostics_json.write_text(
        json.dumps({"build": {"input_posture": {"sha256": parent_a}}, "targets": []})
    )
    inputs.build_record_json.write_text(
        json.dumps(
            {
                "artifacts": {
                    "diagnostics_json": {"sha256": _sha(inputs.diagnostics_json)}
                },
                "input_posture": {"sha256": parent_a},
                "source_pins": {"input_h5": {"sha256": parent_a}},
            }
        )
    )
    _record_rows(monkeypatch)

    with pytest.raises(SystemExit, match="not the candidate's recorded parent"):
        certify_uk_release_cut(replace(inputs, spine_sha256=_sha(inputs.spine_h5)))


def test_certifier_refuses_a_reference_surface_of_another_build(tmp_path: Path):
    """The export-surface and coverage gates compare with the build the score
    and the input-mass gate compare with (microcosm#1095)."""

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

    inputs = SimpleNamespace(reference_record=record, reference_surface=surface)
    write_surface("build-b", "2" * 64)
    with pytest.raises(SystemExit, match="not the cut's reference"):
        certifier._reference_surface(inputs)
    write_surface("build-a", "2" * 64)
    with pytest.raises(SystemExit, match="not the cut's reference"):
        certifier._reference_surface(inputs)
    write_surface("build-a", "1" * 64)
    assert certifier._reference_surface(inputs).label == (
        "microcosm-uk-2024-25-national@build-a"
    )


def test_certifier_refuses_a_reference_record_of_the_dense_line(tmp_path: Path):
    """The certifier compares a national cut with the national line's current
    build (the review of microcosm#1574)."""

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
    inputs = SimpleNamespace(
        reference_record=record,
        reference_surface=tmp_path / "reference_surface.json",
        input_mass_reference=tmp_path / "input_mass_reference.json",
    )
    with pytest.raises(SystemExit, match="national line's current build"):
        certifier._reference_surface(inputs)
    with pytest.raises(SystemExit, match="national line's current build"):
        certifier._input_mass_reference(inputs)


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
    build_commit="checkout",
    dirty=False,
    overrides=None,
    reform_validation=None,
    score_receipt=None,
    candidate=None,
) -> dict[str, object]:
    """Run the certifier on stand-in inputs whose spine is the candidate's
    recorded parent, its build record recording ``recorded_sidecar`` as the
    spine sidecar's digest (``None`` records none); a run past the inputs is
    stopped at the Ledger read by :class:`_PastTheBoundInputsError`, unless
    ``ledger_read`` stands in for that read.

    The sidecar is a release spine of this package (microcosm#931): one
    clone, the geography-first roster's stages, the geography block the toy
    conditioned supports compose, which stand as sources.yaml's
    (``release_spine_supports``), and the package's pins for its stages. The
    certifier is handed those supports, or the ones ``supports`` gives, by
    system. ``sidecar_fields`` replaces any of the sidecar's fields, and
    ``edit`` changes the sidecar in place before it is written. The reform
    validation scores every configured reform on the candidate, unless
    ``reform_validation`` changes it in place before it is written. The score
    receipt measured the candidate against the cut's reference, unless
    ``score_receipt`` changes it in place before it is written. The candidate
    loads as ``candidate``, by default a frame without a clone index.

    The certifier runs from a clean stand-in checkout of two commits
    (``dirty`` changes a tracked file); the diagnostics name its first as
    the commit that built the build, or ``build_commit`` when it is not
    ``"checkout"`` (``None`` names none). ``overrides``, when given, are the
    overrides of the build checks the certification was given.
    """
    checkout = _checkout(tmp_path / "checkout")
    inputs = _stand_in_inputs(tmp_path, checkout)
    inputs.spine_h5.write_bytes(b"spine bytes")
    sidecar = inputs.spine_h5.with_suffix(".build.json")
    flags, block = release_spine_supports(monkeypatch, tmp_path / "supports")
    registered = {
        system: Path(flags[flags.index(flag) + 1])
        for system, flag in spine_build.SPINE_SUPPORT_FLAGS.items()
    }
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
    parent = _sha(inputs.spine_h5)
    build = {"input_posture": {"sha256": parent}}
    built_at = checkout.build_commit if build_commit == "checkout" else build_commit
    if built_at is not None:
        build["code_pin"] = built_at
    inputs.diagnostics_json.write_text(json.dumps({"build": build, "targets": []}))
    record = {
        "artifacts": {"diagnostics_json": {"sha256": _sha(inputs.diagnostics_json)}},
        "input_posture": {"sha256": parent},
        "source_pins": {"input_h5": {"sha256": parent}},
    }
    if recorded_sidecar is not None:
        record["spine_provenance"] = {
            "sidecar": {"sha256": recorded_sidecar(sidecar.read_bytes())}
        }
    inputs.build_record_json.write_text(json.dumps(record))
    validation = complete_uk_reform_validation(dataset_sha256=inputs.candidate_sha256)
    if reform_validation is not None:
        reform_validation(validation)
    inputs.reform_validation.write_text(json.dumps(validation))
    receipt = _FIXTURES.green_score_receipt(inputs.candidate_sha256)
    if score_receipt is not None:
        score_receipt(receipt)
    inputs.score_receipt.write_text(json.dumps(receipt))
    inputs.reference_record.write_text(json.dumps(_FIXTURES.GREEN_REFERENCE_RECORD))
    loaded = _candidate_with() if candidate is None else candidate
    monkeypatch.setattr(certifier, "load_uk_national_frame", lambda path: (loaded, {}))
    if dirty:
        (checkout.path / "README.md").write_text("edited after the commit\n")
    _record_rows(monkeypatch)

    def past_the_inputs(*args, **kwargs):
        raise _PastTheBoundInputsError

    monkeypatch.setattr(
        certifier,
        "load_ledger_consumer_artifact",
        past_the_inputs if ledger_read is None else ledger_read,
    )
    return certify_uk_release_cut(
        replace(
            inputs,
            spine_sha256=parent,
            spine_supports=registered if supports is None else supports,
            **({} if overrides is None else {"overrides": overrides}),
        )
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
    before the Ledger read: its entry of the certifier's own checks fails
    and no release check of the ``national`` part runs."""
    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            reform_validation=reform_validation,
        )
    (failure,) = _release_check_failures(
        refused.value, "uk_national_reform_validation_complete"
    )
    assert "reform validation" in failure
    assert named in failure
    assert not (tmp_path / "build" / "release_cut_gates.json").exists()


def test_certifier_refuses_an_empty_reform_validation_before_any_gate(
    monkeypatch, tmp_path: Path
) -> None:
    def remove(payload: dict) -> None:
        payload.clear()

    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            reform_validation=remove,
        )
    (failure,) = _release_check_failures(
        refused.value, "uk_national_reform_validation_complete"
    )
    assert "reform validation" in failure
    assert not (tmp_path / "build" / "release_cut_gates.json").exists()


def test_certifier_refuses_a_dirty_checkout_before_any_gate(
    monkeypatch, tmp_path: Path
) -> None:
    """The record names the commit that certified the build, so a checkout
    with uncommitted changes to tracked files is refused before the Ledger
    read, naming the changed file."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            dirty=True,
        )
    message = str(refused.value)
    assert message.startswith(
        "error: refusing to certify a build from a dirty checkout"
    )
    assert "README.md" in message
    assert not (tmp_path / "build" / "release_cut_gates.json").exists()


@pytest.mark.parametrize("build_commit", [None, "not-a-commit"])
def test_certifier_refuses_a_build_that_records_no_commit(
    monkeypatch, tmp_path: Path, build_commit
) -> None:
    """The record names the commit that built the build, the diagnostics'
    ``build.code_pin``; a build that records none is refused before the
    Ledger read."""
    with pytest.raises(SystemExit) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            build_commit=build_commit,
        )
    assert str(refused.value).startswith(
        "error: the build records no commit (diagnostics.build.code_pin is "
    )


def test_the_paths_changed_since_the_build_come_from_the_checkout(
    tmp_path: Path,
) -> None:
    """The record lists the paths changed between the build's commit and the
    certifying one, none when they are one commit, and the certifier refuses
    a build commit the checkout does not have."""
    checkout = _checkout(tmp_path / "checkout")
    assert (
        certifier._changed_since_build(
            checkout.path,
            build_commit=checkout.build_commit,
            certifying_commit=checkout.certifying_commit,
        )
        == _CHANGED_SINCE_BUILD
    )
    assert (
        certifier._changed_since_build(
            checkout.path,
            build_commit=checkout.certifying_commit,
            certifying_commit=checkout.certifying_commit,
        )
        == []
    )
    with pytest.raises(SystemExit, match="which this checkout does not have"):
        certifier._changed_since_build(
            checkout.path,
            build_commit="f" * 40,
            certifying_commit=checkout.certifying_commit,
        )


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
    failure of its entry names fields and K only."""
    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            sidecar_fields=sidecar_fields,
        )
    assert _release_check_failures(
        refused.value, "uk_national_household_base_geography"
    ) == (_GEOGRAPHY_LEAD.removeprefix("error: ") + refusal,)
    assert not (tmp_path / "build" / "release_cut_gates.json").exists()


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


def _pooled_years(sidecar: dict) -> None:
    """A spine that pooled the three FRS years, with the package's pins for
    them: the local recipe's, not the national line's (microcosm#1765)."""
    from microcosm.build.uk_runtime import spine_build

    sidecar["frs_vintages"] = ["2022_23", "2023_24", "2024_25"]
    sidecar.update(
        spine_build.uk_spine_package_pins(
            sidecar["stages"], frs_vintages=sidecar["frs_vintages"]
        )
    )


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
        pytest.param(
            _pooled_years,
            [
                "its FRS years ['2022_23', '2023_24', '2024_25'] are not the "
                "national recipe's ['2024_25']"
            ],
            id="pooled-years",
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
    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            edit=edit,
        )
    (failure,) = _release_check_failures(
        refused.value, "uk_national_household_base_package"
    )
    assert failure == _PACKAGE_LEAD.removeprefix("error: ") + "; ".join(failures) + "."
    assert "0" * 16 not in failure
    assert not (tmp_path / "build" / "release_cut_gates.json").exists()


def test_certifier_requires_the_registered_conditioned_supports(
    monkeypatch, tmp_path: Path
) -> None:
    """The certifier recomputes the spine's area definition from the three
    conditioned supports (microcosm#931), so it refuses to go on without
    them, or with one sources.yaml's register does not hold, naming the
    flags, before the Ledger read."""
    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            supports={},
        )
    assert _release_check_failures(
        refused.value, "uk_national_household_base_package"
    ) == (
        "the certifier requires --spine-support-ew, "
        "--spine-support-scotland, --spine-support-ni: the conditioned "
        "atomic-area supports the spine's areas were drawn on, from which it "
        "recomputes the spine's area definition (microcosm#931).",
    )
    # The harness writes the registered toys under its own directory's
    # supports; the Northern Ireland support is another file.
    other = tmp_path / "other.npz"
    other.write_bytes(b"not the registered support")
    run = tmp_path / "off-register"
    run.mkdir()
    supports = {
        system: (
            other
            if flag == "--spine-support-ni"
            else run / "supports" / f"{system}.npz"
        )
        for system, flag in spine_build.SPINE_SUPPORT_FLAGS.items()
    }
    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            run,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            supports=supports,
        )
    assert _release_check_failures(
        refused.value, "uk_national_household_base_package"
    ) == (
        "--spine-support-ni is not the conditioned support sources.yaml "
        "registers for uk_ni_data_zone_2021: its SHA-256 or size is not the "
        "register's (microcosm#931).",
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
    from microcosm.build.uk_runtime.household_base_checks import no_clone_index

    assert no_clone_index(_candidate_with(entity)) == (
        "a national release carries no geographic clone index "
        f"(microcosm#931); the candidate carries {ladder_clone_index_column(entity)}.",
    )


def test_certifier_takes_a_candidate_without_a_clone_index() -> None:
    """A national candidate as the national line writes it carries no clone
    index, and passes (microcosm#931)."""
    from microcosm.build.uk_runtime.household_base_checks import no_clone_index

    assert no_clone_index(_candidate_with()) == ()


class _PastTheFrameLoadError(Exception):
    """Raised by the first step after the certifier loads the candidate."""


def _past_the_ledger(monkeypatch) -> object:
    """Stand in for every step from the Ledger read to the first that reads
    the candidate's frame, which raises :class:`_PastTheFrameLoadError`;
    return the Ledger read's stand-in."""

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
    ):
        monkeypatch.setattr(certifier, name, stand_in)

    def past_the_frame_load(*args, **kwargs):
        raise _PastTheFrameLoadError

    monkeypatch.setattr(certifier, "uk_solve_year_frame", past_the_frame_load)
    return lambda *args, **kwargs: SimpleNamespace(
        fact_schema_versions={}, facts_sha256="1" * 64, facts=()
    )


@pytest.mark.parametrize("entity", ["person", "benunit", "household"])
def test_certifier_refuses_a_clone_indexed_candidate_before_the_ledger(
    monkeypatch, tmp_path: Path, entity
) -> None:
    """The certifier loads the candidate with its own checks, past every
    input check and before the Ledger read, and its clone-index entry fails
    on a candidate that carries a geographic clone index (microcosm#931). A
    candidate without the index goes on past the Ledger read to the next
    step that reads the frame."""
    with pytest.raises(StageBlockedError) as refused:
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            candidate=_candidate_with(entity),
        )
    assert _release_check_failures(refused.value, "uk_national_no_clone_index") == (
        "a national release carries no geographic clone index "
        f"(microcosm#931); the candidate carries {ladder_clone_index_column(entity)}.",
    )
    run = tmp_path / "without"
    run.mkdir()
    with pytest.raises(_PastTheFrameLoadError):
        _certify_bound_inputs(
            run,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            ledger_read=_past_the_ledger(monkeypatch),
        )


def test_certifier_reads_only_the_facts_its_compiles_select(
    monkeypatch, tmp_path: Path
) -> None:
    """The certifier compiles national and local-area registries, so the
    Ledger read keeps the facts either list of selectors selects, and checks
    the same hashes as before (3.2 · 3)."""
    read = _past_the_ledger(monkeypatch)
    reads: list[dict[str, object]] = []

    def ledger_read(path, **kwargs):
        reads.append(kwargs)
        return read(path, **kwargs)

    monkeypatch.setattr(
        certifier,
        "uk_fact_filter",
        lambda *, national, local: ("keep", national, local),
    )
    with pytest.raises(_PastTheFrameLoadError):
        _certify_bound_inputs(
            tmp_path,
            monkeypatch,
            recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
            ledger_read=ledger_read,
        )
    assert len(reads) == 1
    assert reads[0]["keep_fact"] == ("keep", True, True)
    assert set(reads[0]) == {
        "expected_facts_sha256",
        "expected_manifest_sha256",
        "keep_fact",
    }


def test_certifier_hands_the_composer_the_commits_and_the_build_record_digest(
    monkeypatch, tmp_path: Path
) -> None:
    """Past the battery, the certifier hands the record's composer the
    certifying commit from a clean checkout, the commit the diagnostics say
    built the build, the paths changed between the two, the build record
    file's digest and the overrides of the build checks it was given, then
    returns a summary of the record it wrote."""
    assert "overrides" in {
        field.name for field in dataclass_fields(UKReleaseCutCertificationInputs)
    }
    ledger_read = _past_the_ledger(monkeypatch)
    for name, stand_in in (
        ("uk_solve_year_frame", lambda frame, **k: frame),
        ("PolicyEngineUKCoverageEngine", lambda: object()),
        ("_reference_surface", lambda inputs: object()),
        ("_input_mass_reference", lambda inputs: {}),
        ("uk_release_parity_evidence", lambda *a, **k: object()),
        ("rehydrate_uk_fit_weight_records", lambda sidecar: None),
        (
            "run_uk_national_part",
            lambda *a, **k: {"gates": {"uk_target_fit": {"status": "passed"}}},
        ),
    ):
        monkeypatch.setattr(certifier, name, stand_in)
    composed: dict[str, object] = {}

    def compose(**arguments):
        composed.update(arguments)
        arguments["certification_path"].parent.mkdir(parents=True, exist_ok=True)
        arguments["certification_path"].write_text('{"composed": true}\n')
        return {
            "release": arguments["release_id"],
            "build": "uk-frs-calibration-attempt-20261201T090000Z-0a1b2c3d",
            "certified": True,
            "uk": {"parts": {"spine": {"statuses": {"passed": 3}}}},
        }

    monkeypatch.setattr(certifier, "compose_uk_release_certification", compose)

    summary = _certify_bound_inputs(
        tmp_path,
        monkeypatch,
        recorded_sidecar=lambda written: hashlib.sha256(written).hexdigest(),
        ledger_read=ledger_read,
        overrides=("--allow-missing-staging",),
    )

    checkout = tmp_path / "checkout"
    build_commit = _git(checkout, "rev-parse", "HEAD~1")
    assert composed["code"] == {
        "repository": "PolicyEngine/microcosm",
        "git_commit": _git(checkout, "rev-parse", "HEAD"),
        "git_dirty": False,
    }
    assert composed["build_commit"] == build_commit
    assert composed["changed_since_build"] == _CHANGED_SINCE_BUILD
    assert composed["build_record_sha256"] == _sha(tmp_path / "build_record.json")
    assert composed["overrides"] == ("--allow-missing-staging",)
    certification = tmp_path / "build" / "release_certification.json"
    assert summary == {
        "certification_json": str(certification),
        "certification_sha256": _sha(certification),
        "release_cut_gate_json": str(tmp_path / "build" / "release_cut_gates.json"),
        "release": "microcosm-uk-2024-25-national",
        "build": "uk-frs-calibration-attempt-20261201T090000Z-0a1b2c3d",
        "certified": True,
        "parts": {"spine": {"passed": 3}},
    }


def _release_check_failures(stopped: StageBlockedError, entry_id: str) -> tuple:
    """The failures ``entry_id`` of the certifier's own checks recorded in
    the stop ``stopped``, which it blocked."""

    (result,) = stopped.results
    assert result.stage == "national_release.final"
    assert entry_id in result.blocking
    return tuple(result.verdicts[entry_id].failures)


#: The stage the certifier's own checks are entries of, and its part file.
_RELEASE_STAGE = "national_release.final"
_RELEASE_PART_FILE = "microcosm_uk_2024_25.national_release.check_results.json"


def _recorded(written: bytes) -> str:
    return hashlib.sha256(written).hexdigest()


def _receipt_of_another_candidate(receipt: dict) -> None:
    receipt["artifacts"]["candidate"]["sha256"] = "0" * 64


def _today_score_receipt_refusal(tmp_path: Path) -> str:
    """Today's refusal of the receipt the harness wrote, from the check the
    composer called."""

    from microcosm.build.uk_runtime.cut_reference import UKCutReference

    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    with pytest.raises(release_certification.UKReleaseCertificationError) as refused:
        release_certification._verify_score_receipt(
            json.loads((tmp_path / "score_vs_reference.json").read_text()),
            candidate_sha256=_sha(candidate),
            reference=UKCutReference.from_record(_FIXTURES.GREEN_REFERENCE_RECORD),
            evaluated_on=date.today(),
        )
    return str(refused.value)


def _today_reform_validation_refusal(tmp_path: Path) -> str:
    """Today's refusal of the reform validation the harness wrote."""

    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    with pytest.raises(release_certification.UKReleaseCertificationError) as refused:
        release_certification.uk_reform_validation_record(
            tmp_path / "reform_validation.json",
            candidate_sha256=_sha(candidate),
            release_id="microcosm-uk-2024-25-national",
        )
    return str(refused.value)


#: Today's refusals, as the check's failure: today's message, without the
#: "error: " a command's refusal starts with.
_RELEASE_CHECK_CASES = [
    pytest.param(
        "uk_national_household_base_geography",
        {"sidecar_fields": {"geographic_clone_count": 3}},
        _GEOGRAPHY_LEAD.removeprefix("error: ")
        + "the spine sidecar's binding fails: geographic_clone_count is not K = 1.",
        id="geography-three-clones",
    ),
    pytest.param(
        "uk_national_household_base_geography",
        {"sidecar_fields": {"geography": None}},
        _GEOGRAPHY_LEAD.removeprefix("error: ")
        + "the spine sidecar records no geography binding (a spine that runs "
        "no area draw writes none).",
        id="geography-no-binding",
    ),
    pytest.param(
        "uk_national_household_base_package",
        {"edit": _old_knots},
        _PACKAGE_LEAD.removeprefix("error: ")
        + "its resource_pins.high_value_home_value_knots.json is not the "
        "package's pin.",
        id="package",
    ),
    pytest.param(
        "uk_national_household_base_package",
        {"supports": {}},
        "the certifier requires --spine-support-ew, --spine-support-scotland, "
        "--spine-support-ni: the conditioned atomic-area supports the spine's "
        "areas were drawn on, from which it recomputes the spine's area "
        "definition (microcosm#931).",
        id="package-supports",
    ),
    pytest.param(
        "uk_national_reform_validation_complete",
        {"reform_validation": _drop_the_vat_reform},
        _today_reform_validation_refusal,
        id="reform-validation",
    ),
    pytest.param(
        "uk_national_no_clone_index",
        {"candidate": _candidate_with("household")},
        "a national release carries no geographic clone index (microcosm#931); "
        f"the candidate carries {ladder_clone_index_column('household')}.",
        id="clone-index",
    ),
    pytest.param(
        "uk_national_score_receipt",
        {"score_receipt": _receipt_of_another_candidate},
        _today_score_receipt_refusal,
        id="score-receipt",
    ),
]


@pytest.mark.parametrize(("entry_id", "settings", "message"), _RELEASE_CHECK_CASES)
def test_each_release_check_is_a_failed_entry(
    monkeypatch, tmp_path: Path, entry_id, settings, message
) -> None:
    """Each of the certifier's own refusals is a failed entry of stage
    ``national_release.final``: a candidate it refuses today gives a failed
    outcome with today's message and a stop, before the commits are checked
    and before the Ledger read, and the ``national_release`` part file is
    written stopped at the stage; no ``release_cut_gates.json`` is written."""
    with pytest.raises(StageBlockedError) as stopped:
        _certify_bound_inputs(
            tmp_path, monkeypatch, recorded_sidecar=_recorded, **settings
        )
    if callable(message):
        message = message(tmp_path)
    assert stopped.value.stopped_at == _RELEASE_STAGE
    (result,) = stopped.value.results
    assert entry_id in result.blocking
    assert result.outcomes[entry_id].status is GateStatus.FAILED
    assert result.verdicts[entry_id].failures == (message,)
    assert f"[{entry_id}] {message}" in str(stopped.value)
    written = json.loads((tmp_path / "build" / _RELEASE_PART_FILE).read_text())
    (part,) = written["parts"]
    assert (part["part"], part["finished"], part["stopped_at"]) == (
        "national_release",
        True,
        _RELEASE_STAGE,
    )
    assert part["run"]["release_candidate"] is True
    assert not (tmp_path / "build" / "release_cut_gates.json").exists()


def test_a_candidate_the_release_checks_pass_goes_on_to_the_ledger(
    monkeypatch, tmp_path: Path
) -> None:
    """A candidate every release check passes has its ``national_release``
    part file written finished, and the certifier goes on to read the
    Ledger."""
    with pytest.raises(_PastTheBoundInputsError):
        _certify_bound_inputs(tmp_path, monkeypatch, recorded_sidecar=_recorded)
    written = json.loads((tmp_path / "build" / _RELEASE_PART_FILE).read_text())
    (part,) = written["parts"]
    assert (part["finished"], part["stopped_at"]) == (True, None)
    assert [stage["status"] for stage in part["stages"]] == ["passed"]
