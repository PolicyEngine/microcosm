"""The one post-build verification command, ``tools/verify_build.py``.

It reads ``build_record.json`` at the top of the folder it is given and
certifies a US build through the US certification with its options
unchanged, and verifies a UK build from the inputs it takes from the folder
that ``tools/run_uk_cut.py`` builds in, under each check group's
``--checks`` mode, before it assembles the UK release folder and prints the
assembly's summary last (tracker tasks 7b · 6 and 7b · 10).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.staging_v2 import disabled_staging_delivery
from test_support.paths import REPOSITORY_ROOT
from tools import run_uk_cut as cut
from tools import verify_build

_US_RECORD = {"kind": "microcosm_us_national_build_record", "schema_version": 1}
_UK_RECORD = {"schema_version": 1, "pipeline": "uk-frs-calibration"}
#: The build's own Logbook row, and a certification attempt's beside it.
_BUILD_ROW = "b" * 64
_CERTIFICATION_ROW = "c" * 64


@pytest.fixture(autouse=True)
def _keep_the_import_path(monkeypatch):
    """The command puts ``tools/`` on the import path; a test leaves the
    path as it found it."""
    monkeypatch.setattr(sys, "path", list(sys.path))


def _folder_with(folder: Path, record: object) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "build_record.json").write_text(json.dumps(record))
    return folder


def test_a_us_build_goes_to_the_us_certification_with_its_options_unchanged(
    tmp_path: Path, monkeypatch
) -> None:
    folder = _folder_with(tmp_path / "us-build", _US_RECORD)
    passed: list[list[str]] = []
    monkeypatch.setitem(
        sys.modules,
        "build_us_fiscal_refresh_release",
        SimpleNamespace(certify_main=passed.append),
    )
    monkeypatch.setattr(
        verify_build,
        "verify_uk_build",
        lambda folder: pytest.fail("a US build went to the UK certification"),
    )
    argv = [
        str(folder),
        "--evidence-release",
        "--evidence-failure-owners",
        "owners.json",
        "--staging-run-id",
        "run-1",
    ]

    assert verify_build.main(argv) == 0

    assert passed == [argv]


def test_the_us_overrides_reach_the_us_certification_unchanged(
    tmp_path: Path, monkeypatch
) -> None:
    """The overrides of the US certification's checks, which its record and
    the build manifest's build_checks record list, go to certify_main as
    given."""
    folder = _folder_with(tmp_path / "us-build", _US_RECORD)
    passed: list[list[str]] = []
    monkeypatch.setitem(
        sys.modules,
        "build_us_fiscal_refresh_release",
        SimpleNamespace(certify_main=passed.append),
    )
    argv = [
        str(folder),
        "--allow-incomplete-reform-validation",
        "--allow-missing-staging",
    ]
    assert verify_build._parser().parse_known_args(argv)[1] == []

    assert verify_build.main(argv) == 0

    assert passed == [argv]


@pytest.mark.parametrize(
    ("option", "allow_missing_staging"),
    [
        pytest.param([], False, id="no-override"),
        pytest.param(["--allow-missing-staging"], True, id="allow-missing-staging"),
    ],
)
def test_a_uk_build_goes_to_the_uk_verification(
    tmp_path: Path, monkeypatch, option, allow_missing_staging
) -> None:
    folder = _folder_with(tmp_path / "uk-build", _UK_RECORD)
    certified: list[tuple[Path, dict]] = []
    monkeypatch.setattr(
        verify_build,
        "verify_uk_build",
        lambda folder, **options: certified.append((folder, options)),
    )
    monkeypatch.setattr(
        verify_build,
        "certify_us_build",
        lambda argv: pytest.fail("a UK build went to the US certification"),
    )
    assert verify_build._parser().parse_known_args([str(folder), *option])[1] == []

    assert verify_build.main([str(folder), *option]) == 0

    assert certified == [
        (
            folder,
            {
                "allow_missing_staging": allow_missing_staging,
                "modes": {"build": "enforce", "promotion": "enforce"},
            },
        )
    ]


@pytest.mark.parametrize(
    ("option", "modes"),
    [
        pytest.param(
            ["--checks", "report"],
            {"build": "report", "promotion": "report"},
            id="both-groups",
        ),
        pytest.param(
            ["--checks", "build=skip"],
            {"build": "skip", "promotion": "enforce"},
            id="one-group",
        ),
        pytest.param(
            ["--checks", "promotion=skip", "--checks", "build=report"],
            {"build": "report", "promotion": "skip"},
            id="each-group",
        ),
    ],
)
def test_a_uk_build_takes_each_check_group_s_mode(
    tmp_path: Path, monkeypatch, option, modes
) -> None:
    """--checks sets both groups' mode, and GROUP=MODE one group's."""
    folder = _folder_with(tmp_path / "uk-build", _UK_RECORD)
    verified: list[dict] = []
    monkeypatch.setattr(
        verify_build,
        "verify_uk_build",
        lambda folder, **options: verified.append(options),
    )

    assert verify_build.main([str(folder), *option]) == 0

    assert verified == [{"allow_missing_staging": False, "modes": modes}]


@pytest.mark.parametrize(
    ("option", "refusal"),
    [
        pytest.param(
            ["--checks", "build=report", "--checks", "build=skip"],
            "build",
            id="a-group-twice",
        ),
        pytest.param(
            ["--checks", "report", "--checks", "promotion=skip"],
            "promotion",
            id="both-then-one",
        ),
        pytest.param(["--checks", "lenient"], "lenient", id="unknown-mode"),
        pytest.param(["--checks", "release=report"], "release", id="unknown-group"),
    ],
)
def test_a_checks_option_that_names_no_one_mode_per_group_is_refused(
    tmp_path: Path, monkeypatch, option, refusal
) -> None:
    folder = _folder_with(tmp_path / "uk-build", _UK_RECORD)
    monkeypatch.setattr(
        verify_build,
        "verify_uk_build",
        lambda folder, **options: pytest.fail("verified under a refused --checks"),
    )
    with pytest.raises(SystemExit) as refused:
        verify_build.main([str(folder), *option])
    assert str(refused.value).startswith("error: ")
    assert refusal in str(refused.value)


def test_the_checks_option_is_refused_for_a_us_build(
    tmp_path: Path, monkeypatch
) -> None:
    """A US build's checks run as its certification runs them until US
    builds write the verification report (tracker task 7b · 11)."""
    folder = _folder_with(tmp_path / "us-build", _US_RECORD)
    monkeypatch.setitem(
        sys.modules,
        "build_us_fiscal_refresh_release",
        SimpleNamespace(
            certify_main=lambda argv: pytest.fail("certified under --checks")
        ),
    )
    with pytest.raises(SystemExit, match="--checks applies to a UK build only"):
        verify_build.main([str(folder), "--checks", "report"])


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(
            {"schema_version": 1, "pipeline": "uk-local-candidate"}, id="dense"
        ),
        pytest.param({**_UK_RECORD, "kind": "uk_build_record"}, id="kind-and-pipeline"),
        pytest.param({"kind": "microcosm_us_local_area_build"}, id="other-kind"),
        pytest.param({}, id="empty"),
        pytest.param([], id="not-an-object"),
    ],
)
def test_a_record_of_no_national_build_is_refused(
    tmp_path: Path, monkeypatch, record
) -> None:
    folder = _folder_with(tmp_path / "build", record)
    monkeypatch.setattr(verify_build, "verify_uk_build", lambda folder: None)
    monkeypatch.setattr(verify_build, "certify_us_build", lambda argv: None)
    with pytest.raises(SystemExit) as refused:
        verify_build.main([str(folder)])
    assert "is not the record of a US or a UK national build" in str(refused.value)


def test_a_folder_without_a_build_record_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="holds no build_record.json"):
        verify_build.main([str(tmp_path)])


@pytest.mark.parametrize(
    "option",
    [
        ["--evidence-release"],
        ["--evidence-failure-owners", "owners.json"],
        ["--no-staging"],
        ["--staging-run-id", "run-1"],
        ["--staging-dir", "staging"],
        ["--allow-incomplete-reform-validation"],
        # The comparison with a build of the US national release (microcosm#1889).
        ["--ledger-facts", "facts.jsonl"],
        ["--reference-build", "a-listed-build"],
    ],
)
def test_the_us_options_are_refused_for_a_uk_build(
    tmp_path: Path, monkeypatch, option
) -> None:
    folder = _folder_with(tmp_path / "uk-build", _UK_RECORD)
    monkeypatch.setattr(
        verify_build,
        "verify_uk_build",
        lambda folder, **options: pytest.fail("a refused UK build was verified"),
    )
    with pytest.raises(SystemExit) as refused:
        verify_build.main([str(folder), *option])
    assert str(refused.value) == (
        f"error: {option[0]} apply to a US build only; {folder} holds a UK build."
    )


def _certify_parser_options() -> set[str]:
    """The option strings ``_certify_parser`` declares, read from the US
    tool's source, which this test does not import. It names its overrides by
    the constants it imports from ``microcosm.data.build_checks``."""
    from microcosm.data import build_checks

    source = (REPOSITORY_ROOT / "tools/build_us_fiscal_refresh_release.py").read_text()
    (function,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_certify_parser"
    ]
    declared = [
        argument.value
        if isinstance(argument, ast.Constant)
        else getattr(build_checks, argument.id, None)
        if isinstance(argument, ast.Name)
        else None
        for call in ast.walk(function)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "add_argument"
        for argument in call.args
    ]
    return {
        option
        for option in declared
        if isinstance(option, str) and option.startswith("--")
    }


def test_the_us_options_are_the_us_certification_s() -> None:
    """The command declares the US certification's options, so its help
    names them; a UK build refuses each but the staging override, which a UK
    build takes too, and a US build refuses ``--checks``. The lists move
    together."""
    declared = {
        option
        for action in verify_build._parser()._actions
        for option in action.option_strings
        if option not in {"-h", "--help"}
    }
    assert declared - {verify_build.CHECKS_OPTION} == _certify_parser_options()
    assert declared == {
        *verify_build.US_OPTIONS.values(),
        *verify_build.BOTH_COUNTRIES_OPTIONS.values(),
        verify_build.CHECKS_OPTION,
    }
    assert verify_build.BOTH_COUNTRIES_OPTIONS == {
        "allow_missing_staging": "--allow-missing-staging"
    }


def test_the_record_kinds_are_the_builders() -> None:
    from microcosm.build.uk_runtime.calibration_run import UK_CALIBRATION_PIPELINE

    source = (REPOSITORY_ROOT / "tools/build_us_fiscal_refresh_release.py").read_text()
    assert f'US_BUILD_RECORD_KIND = "{verify_build.US_BUILD_RECORD_KIND}"' in source
    assert verify_build.UK_NATIONAL_PIPELINE == UK_CALIBRATION_PIPELINE


def test_the_command_imports_only_the_standard_library_before_the_country() -> None:
    """The US tool sets the numerical libraries' thread counts when it is
    imported, before they load, so this command loads none of them first."""
    tree = ast.parse((REPOSITORY_ROOT / "tools/verify_build.py").read_text())
    imported = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert imported - {"__future__"} <= sys.stdlib_module_names


def test_the_help_names_both_countries_and_the_us_options(capsys) -> None:
    with pytest.raises(SystemExit) as finished:
        verify_build.main(["--help"])
    assert finished.value.code == 0
    text = capsys.readouterr().out
    assert "US or UK national build" in text
    assert "US builds only" in text
    for option in [
        *verify_build.US_OPTIONS.values(),
        "--allow-incomplete-reform-validation",
        "--allow-missing-staging",
    ]:
        assert option in text


# --------------------------------------------------------------------------- #
# A UK build folder                                                             #
# --------------------------------------------------------------------------- #


def _uk_cut(tmp_path: Path) -> cut.CutPaths:
    """A UK build folder as ``tools/run_uk_cut.py`` leaves it before
    certification: the build record, of a build that did not stage, the
    spine's digest, the build's Logbook row and an earlier certification
    attempt's row."""

    work = tmp_path / "work"
    work.mkdir()
    paths = cut.CutPaths(work.resolve(), "sat24", "0123456789abcdef" * 2 + "01234567")
    _folder_with(
        paths.cut,
        {
            **_UK_RECORD,
            "artifacts": {"staging_h5": {"sha256": "a" * 64}},
            "staging_delivery": disabled_staging_delivery("the build did not stage"),
        },
    )
    paths.spine_dir.mkdir()
    paths.spine_h5.with_name(paths.spine_h5.name + ".sha256").write_text(
        f"{'e' * 64}  {paths.spine_h5.name}\n"
    )
    spool = paths.build_files / "logbook-spool"
    spool.mkdir(parents=True)
    (spool / f"{_BUILD_ROW}.json").write_text(
        json.dumps({"pipeline": "uk-frs-calibration"})
    )
    (spool / f"{_CERTIFICATION_ROW}.json").write_text(
        json.dumps({"pipeline": "uk-frs-release-certification"})
    )
    return paths


def test_a_uk_build_derives_every_verification_input_from_its_folder(
    tmp_path: Path,
) -> None:
    """Every input of the verification comes from the build folder and the
    work dir's inputs, as tools/run_uk_cut.py lays them out; its Logbook row
    follows the build's own, past the rows of earlier verification attempts."""
    paths = _uk_cut(tmp_path)
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    inputs = verify_build.uk_verification_inputs(verify_build.uk_cut_paths(paths.cut))

    chronicle = {
        pin.name: pin.sha256
        for source in cut.load_input_sources()
        if source.key == "chronicle_uk"
        for pin in source.files
    }
    build = paths.cut / "build"
    assert vars(inputs) == {
        "candidate_h5": paths.cut / "artifacts" / "microcosm_uk_2024_25.h5",
        "candidate_sha256": "a" * 64,
        "candidate_name": "microcosm_uk_2024_25",
        "spine_h5": paths.cut / "spine" / "uk_frs_spine_2024_25.h5",
        "spine_sha256": "e" * 64,
        "diagnostics_json": build / "calibration_diagnostics.json",
        "build_record_json": paths.cut / "build_record.json",
        "seam_gate_report": build / "microcosm_uk_2024_25.terminal_gates.json",
        "ledger_facts": paths.work_dir / "inputs" / "chronicle_uk",
        "ledger_facts_sha256": chronicle["consumer_facts.jsonl"],
        "ledger_manifest_sha256": chronicle["manifest.json"],
        "input_mass_reference": paths.reference_input_mass,
        "reference_surface": paths.reference_surface,
        "score_receipt": build / "score_vs_reference.json",
        "reform_validation": build / "reform_validation.json",
        "reference_record": paths.reference_record,
        "release_id": "microcosm-uk-2024-25-national",
        "release_cut_gate_json": build / "microcosm_uk_2024_25.release_cut_gates.json",
        "verification_report_json": build
        / "microcosm_uk_2024_25.verification_report.json",
        "spine_supports": {
            system: paths.work_dir
            / "inputs"
            / "atomic_area_supports"
            / cut.conditioned_support_file(system)
            for system in SPINE_SUPPORT_FLAGS
        },
        "logbook_prev_row_digest": _BUILD_ROW,
        "repository": inputs.repository,
        "overrides": (),
        "modes": {"build": "enforce", "promotion": "enforce"},
    }


def test_a_uk_build_whose_folder_holds_no_build_row_is_refused(
    tmp_path: Path,
) -> None:
    paths = _uk_cut(tmp_path)
    (paths.build_files / "logbook-spool" / f"{_BUILD_ROW}.json").unlink()
    with pytest.raises(SystemExit, match="holds 0 Logbook rows of the build"):
        verify_build.uk_verification_inputs(verify_build.uk_cut_paths(paths.cut))


@pytest.mark.parametrize("name", ["sat24", "sat24-0123456789", "sat24-012345678x"])
def test_a_folder_outside_a_cut_s_layout_is_refused(tmp_path: Path, name) -> None:
    folder = tmp_path / "cuts" / name
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="is not a UK build folder"):
        verify_build.uk_cut_paths(folder)
    other = tmp_path / "builds" / "sat24-012345678"
    other.mkdir(parents=True)
    with pytest.raises(SystemExit, match="is not a UK build folder"):
        verify_build.uk_cut_paths(other)


def test_a_uk_build_is_verified_then_assembled_with_the_summary_printed_last(
    tmp_path: Path,
) -> None:
    """Verification runs on the derived inputs and prints its summary; the
    assembly then builds ``releases/<release>/`` from the verified files and
    prints its own summary, the last JSON object, which tools/run_uk_cut.py
    reads."""
    paths = _uk_cut(tmp_path)
    certified: list[object] = []
    assembled: list[list[str]] = []

    def certify(inputs):
        certified.append(inputs)
        return {"verified_for_release": True, "build": "uk-frs-calibration-attempt-x"}

    def assemble(argv):
        assert paths.release_dir.parent.is_dir()
        assembled.append(argv)
        print(json.dumps({"release": cut.RELEASE_ID, "build": "assembled"}))
        return 0

    out = io.StringIO()
    with redirect_stdout(out):
        verify_build.verify_uk_build(paths.cut, verify=certify, assemble=assemble)

    (inputs,) = certified
    assert inputs.verification_report_json == paths.verification_report
    assert inputs.modes == {"build": "enforce", "promotion": "enforce"}
    assert cut._last_json_object(out.getvalue()) == {
        "release": cut.RELEASE_ID,
        "build": "assembled",
    }
    assert out.getvalue().index('"verified_for_release"') < out.getvalue().index(
        '"assembled"'
    )
    (argv,) = assembled
    assembly = importlib.import_module("tools.assemble_uk_release_dir")._parse_args(
        argv
    )
    assert assembly.out_dir == paths.cut / "releases"
    assert assembly.candidate_h5 == paths.candidate_h5
    assert assembly.spine_h5 == paths.spine_h5
    assert assembly.verification_report_json == paths.verification_report
    assert assembly.build_record_json == paths.build_record
    assert assembly.diagnostics_json == (
        paths.build_files / "calibration_diagnostics.json"
    )
    assert assembly.seam_gate_report == (
        paths.build_files / "microcosm_uk_2024_25.terminal_gates.json"
    )
    assert assembly.release_cut_gate_json == paths.release_cut_gates
    assert assembly.score_receipt == paths.score_receipt
    assert assembly.reform_validation_json == paths.reform_validation


def test_a_uk_build_given_the_staging_override_passes_it_to_both_steps(
    tmp_path: Path,
) -> None:
    """--allow-missing-staging goes to the verification, whose report lists
    it, and to the assembly, whose build checks then record it in the build
    manifest: one option, so the two records agree."""
    paths = _uk_cut(tmp_path)
    certified: list[object] = []
    assembled: list[list[str]] = []

    def assemble(argv):
        assembled.append(argv)
        return 0

    assert "allow_missing_staging" in (
        inspect.signature(verify_build.verify_uk_build).parameters
    )
    with redirect_stdout(io.StringIO()):
        verify_build.verify_uk_build(
            paths.cut,
            allow_missing_staging=True,
            verify=lambda inputs: (
                certified.append(inputs) or {"verified_for_release": True}
            ),
            assemble=assemble,
        )

    (inputs,) = certified
    assert inputs.overrides == ("--allow-missing-staging",)
    (argv,) = assembled
    assembly = importlib.import_module("tools.assemble_uk_release_dir")._parse_args(
        argv
    )
    assert assembly.allow_missing_staging is True


def test_a_uk_build_whose_progress_uploads_never_arrived_is_refused_before_verification(
    tmp_path: Path,
) -> None:
    """The assembly's build checks refuse a build whose progress uploads never
    reached the staging repository unless given --allow-missing-staging, so
    the command refuses it before verification runs, and says so."""
    paths = _uk_cut(tmp_path)
    record = json.loads(paths.build_record.read_text())
    record["staging_delivery"] = {
        "contract_version": 2,
        "enabled": True,
        "mode": "local_and_remote",
        "run_id": "uk-calibration-run",
        "configured_repository": "example/staging",
        "upload_attempts": 3,
        "upload_successes": 0,
        "read_back": "not_requested",
        "last_error_code": "UPLOAD_FAILED",
        "opt_out_reason": None,
    }
    paths.build_record.write_text(json.dumps(record))

    with pytest.raises(SystemExit) as refused:
        verify_build.verify_uk_build(
            paths.cut,
            verify=lambda inputs: pytest.fail("verified a build assembly refuses"),
            assemble=lambda argv: pytest.fail("assembled a refused build"),
        )

    assert "staging" in str(refused.value)
    assert "--allow-missing-staging" in str(refused.value)
    assert not paths.release_dir.parent.exists()


def test_an_existing_release_folder_is_refused_before_verification(
    tmp_path: Path,
) -> None:
    paths = _uk_cut(tmp_path)
    paths.release_dir.mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        verify_build.verify_uk_build(
            paths.cut,
            verify=lambda inputs: pytest.fail("verified over a release folder"),
            assemble=lambda argv: pytest.fail("assembled over a release folder"),
        )


@pytest.mark.parametrize("leftover", ["file", "link to nothing"])
def test_leftover_calibration_weights_are_refused_before_verification(
    tmp_path: Path, leftover: str
) -> None:
    """The assembly writes the calibration weights into ``artifacts/``
    beside the dataset and refuses a file or link already there, so the
    command refuses one before verification runs, naming what to move
    aside."""
    paths = _uk_cut(tmp_path)
    weights = paths.artifacts / "microcosm_uk_2024_25_calibration.npz"
    weights.parent.mkdir(parents=True, exist_ok=True)
    if leftover == "file":
        weights.write_bytes(b"an earlier assembly's weights")
    else:
        weights.symlink_to(tmp_path / "moved-away.npz")

    with pytest.raises(SystemExit) as refused:
        verify_build.verify_uk_build(
            paths.cut,
            verify=lambda inputs: pytest.fail("verified a build assembly refuses"),
            assemble=lambda argv: pytest.fail("assembled over earlier weights"),
        )

    message = str(refused.value)
    assert str(weights) in message
    assert "move it aside" in message
    assert "assemble_summary.json" in message
    assert not paths.release_dir.parent.exists()


def test_a_build_not_verified_for_release_gets_no_release_folder(
    tmp_path: Path,
) -> None:
    """A verification in enforce mode whose summary does not say the build is
    verified for release stops the command before the assembly. (The UK
    verification fails on a failed enforced check after writing its report.)"""
    paths = _uk_cut(tmp_path)

    out = io.StringIO()
    with (
        redirect_stdout(out),
        pytest.raises(SystemExit, match="is not verified for release"),
    ):
        verify_build.verify_uk_build(
            paths.cut,
            verify=lambda inputs: {
                "verified_for_release": False,
                "groups": {"build": {"mode": "enforce", "verdict": "failed"}},
            },
            assemble=lambda argv: pytest.fail("assembled an unverified build"),
        )

    assert json.loads(out.getvalue())["verified_for_release"] is False
    assert not paths.release_dir.parent.exists()


@pytest.mark.parametrize("mode", ["report", "skip"])
def test_a_build_verified_in_report_or_skip_mode_is_not_assembled(
    tmp_path: Path, capsys, mode: str
) -> None:
    """A report or skip run writes the verification report, prints its
    summary and succeeds, naming the report; it assembles nothing."""
    paths = _uk_cut(tmp_path)
    modes = {"build": mode, "promotion": "enforce"}
    verified: list[object] = []

    def verify(inputs):
        verified.append(inputs)
        return {
            "verified_for_release": False,
            "groups": {"build": {"mode": mode, "verdict": "failed"}},
        }

    verify_build.verify_uk_build(
        paths.cut,
        modes=modes,
        verify=verify,
        assemble=lambda argv: pytest.fail(f"assembled a {mode} run"),
    )

    (inputs,) = verified
    assert inputs.modes == modes
    captured = capsys.readouterr()
    assert json.loads(captured.out)["verified_for_release"] is False
    assert f"in {mode} mode" in captured.err
    assert str(paths.verification_report) in captured.err
    assert not paths.release_dir.parent.exists()


def test_a_failed_assembly_fails_the_command(tmp_path: Path) -> None:
    paths = _uk_cut(tmp_path)

    with redirect_stdout(io.StringIO()), pytest.raises(SystemExit) as stopped:
        verify_build.verify_uk_build(
            paths.cut,
            verify=lambda inputs: {"verified_for_release": True},
            assemble=lambda argv: 1,
        )

    assert stopped.value.code == 1
