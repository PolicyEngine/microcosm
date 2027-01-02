"""The one post-build certification command, ``tools/certify_build.py``.

It reads ``build_record.json`` at the top of the folder it is given and
certifies a US build through the US certification with its options
unchanged, and a UK build from the inputs it takes from the folder that
``tools/run_uk_cut.py`` builds in, before it assembles the UK release folder
and prints the assembly's summary last (tracker task 7b · 6).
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
from tools import certify_build
from tools import run_uk_cut as cut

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
        certify_build,
        "certify_uk_build",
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

    assert certify_build.main(argv) == 0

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
    assert certify_build._parser().parse_known_args(argv)[1] == []

    assert certify_build.main(argv) == 0

    assert passed == [argv]


@pytest.mark.parametrize(
    ("option", "allow_missing_staging"),
    [
        pytest.param([], False, id="no-override"),
        pytest.param(["--allow-missing-staging"], True, id="allow-missing-staging"),
    ],
)
def test_a_uk_build_goes_to_the_uk_certification(
    tmp_path: Path, monkeypatch, option, allow_missing_staging
) -> None:
    folder = _folder_with(tmp_path / "uk-build", _UK_RECORD)
    certified: list[tuple[Path, dict]] = []
    monkeypatch.setattr(
        certify_build,
        "certify_uk_build",
        lambda folder, **options: certified.append((folder, options)),
    )
    monkeypatch.setattr(
        certify_build,
        "certify_us_build",
        lambda argv: pytest.fail("a UK build went to the US certification"),
    )
    assert certify_build._parser().parse_known_args([str(folder), *option])[1] == []

    assert certify_build.main([str(folder), *option]) == 0

    assert certified == [(folder, {"allow_missing_staging": allow_missing_staging})]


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
    monkeypatch.setattr(certify_build, "certify_uk_build", lambda folder: None)
    monkeypatch.setattr(certify_build, "certify_us_build", lambda argv: None)
    with pytest.raises(SystemExit) as refused:
        certify_build.main([str(folder)])
    assert "is not the record of a US or a UK national build" in str(refused.value)


def test_a_folder_without_a_build_record_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="holds no build_record.json"):
        certify_build.main([str(tmp_path)])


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
        certify_build,
        "certify_uk_build",
        lambda folder, **options: pytest.fail("a refused UK build was certified"),
    )
    with pytest.raises(SystemExit) as refused:
        certify_build.main([str(folder), *option])
    assert str(refused.value) == (
        f"error: {option[0]} apply to a US build only; {folder} holds a UK build."
    )


@pytest.mark.parametrize("mode", ["enforce", "report"])
def test_the_checks_mode_reaches_the_us_certification_unchanged(
    tmp_path: Path, monkeypatch, mode
) -> None:
    """``--checks report`` certifies a failed US build into the national
    release, so Route A verifies it and stages it with its failed report
    (tracker task 3.1 · 6); the US certification takes it as given."""
    folder = _folder_with(tmp_path / "us-build", _US_RECORD)
    passed: list[list[str]] = []
    monkeypatch.setitem(
        sys.modules,
        "build_us_fiscal_refresh_release",
        SimpleNamespace(certify_main=passed.append),
    )
    argv = [str(folder), "--checks", mode]

    assert certify_build.main(argv) == 0

    assert passed == [argv]


def test_a_uk_build_takes_only_the_enforcing_checks_mode(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """UK builds always enforce their checks, so a UK build refuses
    ``--checks report``, and ``skip`` is no mode certification takes."""
    folder = _folder_with(tmp_path / "uk-build", _UK_RECORD)
    certified: list[Path] = []
    monkeypatch.setattr(
        certify_build,
        "certify_uk_build",
        lambda folder, **options: certified.append(folder),
    )
    with pytest.raises(SystemExit) as refused:
        certify_build.main([str(folder), "--checks", "report"])
    assert "enforce" in str(refused.value)
    assert certified == []
    with pytest.raises(SystemExit):
        certify_build.main([str(folder), "--checks", "skip"])
    assert "invalid choice" in capsys.readouterr().err

    assert certify_build.main([str(folder), "--checks", "enforce"]) == 0
    assert certified == [folder]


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
    build takes too. The lists move together."""
    declared = {
        option
        for action in certify_build._parser()._actions
        for option in action.option_strings
        if option not in {"-h", "--help"}
    }
    assert declared == _certify_parser_options()
    assert declared == {
        *certify_build.US_OPTIONS.values(),
        *certify_build.BOTH_COUNTRIES_OPTIONS.values(),
    }
    assert certify_build.BOTH_COUNTRIES_OPTIONS == {
        "allow_missing_staging": "--allow-missing-staging",
        "checks": "--checks",
    }


def test_the_record_kinds_are_the_builders() -> None:
    from microcosm.build.uk_runtime.calibration_run import UK_CALIBRATION_PIPELINE

    source = (REPOSITORY_ROOT / "tools/build_us_fiscal_refresh_release.py").read_text()
    assert f'US_BUILD_RECORD_KIND = "{certify_build.US_BUILD_RECORD_KIND}"' in source
    assert certify_build.UK_NATIONAL_PIPELINE == UK_CALIBRATION_PIPELINE


def test_the_command_imports_only_the_standard_library_before_the_country() -> None:
    """The US tool sets the numerical libraries' thread counts when it is
    imported, before they load, so this command loads none of them first."""
    tree = ast.parse((REPOSITORY_ROOT / "tools/certify_build.py").read_text())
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
        certify_build.main(["--help"])
    assert finished.value.code == 0
    text = capsys.readouterr().out
    assert "US or UK national build" in text
    assert "US builds only" in text
    for option in [
        *certify_build.US_OPTIONS.values(),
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


def test_a_uk_build_derives_every_certification_input_from_its_folder(
    tmp_path: Path,
) -> None:
    """Every input of the certification comes from the build folder and the
    work dir's inputs, as tools/run_uk_cut.py lays them out; its Logbook row
    follows the build's own, past the rows of earlier certification attempts."""
    paths = _uk_cut(tmp_path)
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    inputs = certify_build.uk_certification_inputs(
        certify_build.uk_cut_paths(paths.cut)
    )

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
        "certification_json": build / "microcosm_uk_2024_25.release_certification.json",
        # The certifier's two part files (2.1 · 1).
        "national_release_check_results": build
        / "microcosm_uk_2024_25.national_release.check_results.json",
        "national_check_results": build
        / "microcosm_uk_2024_25.national.check_results.json",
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
    }


def test_the_uk_assembly_reads_each_part_file_the_build_wrote(
    tmp_path: Path,
) -> None:
    """Tracker task 2.1 · 6: the assembler is given each of the UK national
    release's part files that the build and certification wrote, in the
    check file's order, so the build manifest records each part's own
    digest; a part file an older build never wrote is left out."""
    paths = _uk_cut(tmp_path)
    build = paths.build_files
    written = ("calibration", "national", "national_release")
    for part in written:
        (build / f"microcosm_uk_2024_25.{part}.check_results.json").write_text("{}")

    argv = certify_build.uk_assembly_argv(paths)

    given = [
        argv[index + 1] for index, flag in enumerate(argv) if flag == "--check-results"
    ]
    assert given == [
        str(build / f"microcosm_uk_2024_25.{part}.check_results.json")
        for part in written
    ]
    (build / "microcosm_uk_2024_25.national_feed.check_results.json").write_text("{}")
    given = [
        argv[index + 1]
        for argv in [certify_build.uk_assembly_argv(paths)]
        for index, flag in enumerate(argv)
        if flag == "--check-results"
    ]
    assert [Path(name).name.split(".")[1] for name in given] == [
        "calibration",
        "national_feed",
        "national",
        "national_release",
    ]


def test_the_uk_assembly_reads_the_build_s_candidate_manifest(
    tmp_path: Path,
) -> None:
    """Tracker task 3.1 · 6: the assembler is given the build's own manifest,
    which registers the build's Orrery inputs beside it, so the release
    manifest lists them."""
    paths = _uk_cut(tmp_path)

    argv = certify_build.uk_assembly_argv(paths)

    assert argv[argv.index("--candidate-manifest-json") + 1] == str(
        paths.build_files / "rowwise_candidate_manifest.json"
    )


def test_a_uk_build_whose_folder_holds_no_build_row_is_refused(
    tmp_path: Path,
) -> None:
    paths = _uk_cut(tmp_path)
    (paths.build_files / "logbook-spool" / f"{_BUILD_ROW}.json").unlink()
    with pytest.raises(SystemExit, match="holds 0 Logbook rows of the build"):
        certify_build.uk_certification_inputs(certify_build.uk_cut_paths(paths.cut))


@pytest.mark.parametrize("name", ["sat24", "sat24-0123456789", "sat24-012345678x"])
def test_a_folder_outside_a_cut_s_layout_is_refused(tmp_path: Path, name) -> None:
    folder = tmp_path / "cuts" / name
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="is not a UK build folder"):
        certify_build.uk_cut_paths(folder)
    other = tmp_path / "builds" / "sat24-012345678"
    other.mkdir(parents=True)
    with pytest.raises(SystemExit, match="is not a UK build folder"):
        certify_build.uk_cut_paths(other)


def test_a_uk_build_is_certified_then_assembled_with_the_summary_printed_last(
    tmp_path: Path,
) -> None:
    """Certification runs on the derived inputs and prints its summary; the
    assembly then builds ``releases/<release>/`` from the certified files and
    prints its own summary, the last JSON object, which tools/run_uk_cut.py
    reads."""
    paths = _uk_cut(tmp_path)
    certified: list[object] = []
    assembled: list[list[str]] = []

    def certify(inputs):
        certified.append(inputs)
        return {"certified": True, "build": "uk-frs-calibration-attempt-x"}

    def assemble(argv):
        assert paths.release_dir.parent.is_dir()
        assembled.append(argv)
        print(json.dumps({"release": cut.RELEASE_ID, "build": "assembled"}))
        return 0

    out = io.StringIO()
    with redirect_stdout(out):
        certify_build.certify_uk_build(paths.cut, certify=certify, assemble=assemble)

    (inputs,) = certified
    assert inputs.certification_json == paths.certification
    assert cut._last_json_object(out.getvalue()) == {
        "release": cut.RELEASE_ID,
        "build": "assembled",
    }
    assert out.getvalue().index('"certified"') < out.getvalue().index('"assembled"')
    (argv,) = assembled
    assembly = importlib.import_module("tools.assemble_uk_release_dir")._parse_args(
        argv
    )
    assert assembly.out_dir == paths.cut / "releases"
    assert assembly.candidate_h5 == paths.candidate_h5
    assert assembly.spine_h5 == paths.spine_h5
    assert assembly.certification_json == paths.certification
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
    """--allow-missing-staging goes to the certification, whose record lists
    it, and to the assembly, whose build checks then record it in the build
    manifest: one option, so the two records agree."""
    paths = _uk_cut(tmp_path)
    certified: list[object] = []
    assembled: list[list[str]] = []

    def assemble(argv):
        assembled.append(argv)
        return 0

    assert "allow_missing_staging" in (
        inspect.signature(certify_build.certify_uk_build).parameters
    )
    with redirect_stdout(io.StringIO()):
        certify_build.certify_uk_build(
            paths.cut,
            allow_missing_staging=True,
            certify=lambda inputs: certified.append(inputs) or {"certified": True},
            assemble=assemble,
        )

    (inputs,) = certified
    assert inputs.overrides == ("--allow-missing-staging",)
    (argv,) = assembled
    assembly = importlib.import_module("tools.assemble_uk_release_dir")._parse_args(
        argv
    )
    assert assembly.allow_missing_staging is True


def test_a_uk_build_whose_progress_uploads_never_arrived_is_refused_before_certification(
    tmp_path: Path,
) -> None:
    """The assembly's build checks refuse a build whose progress uploads never
    reached the staging repository unless given --allow-missing-staging, so
    the command refuses it before certification runs, and says so."""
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
        certify_build.certify_uk_build(
            paths.cut,
            certify=lambda inputs: pytest.fail("certified a build assembly refuses"),
            assemble=lambda argv: pytest.fail("assembled a refused build"),
        )

    assert "staging" in str(refused.value)
    assert "--allow-missing-staging" in str(refused.value)
    assert not paths.release_dir.parent.exists()


def test_a_certification_stopped_by_a_check_stage_exits_naming_the_entry(tmp_path):
    """The UK certifier stops with ``StageBlockedError`` when an entry of
    its own checks or of the national checks blocks (2.1 · 1); the command
    exits with that stop's message, as it did with the certifier's
    ``SystemExit``, not with a traceback, and assembles nothing."""
    from microcosm.build.check_run import StageBlockedError

    paths = _uk_cut(tmp_path)
    stopped = StageBlockedError(
        "national_release.final",
        ["[uk_national_score_receipt] the score receipt is missing"],
        paths.build_files / "national_release.check_results.json",
    )

    def certify(inputs):
        raise stopped

    with pytest.raises(SystemExit) as refused:
        certify_build.certify_uk_build(
            paths.cut,
            certify=certify,
            assemble=lambda argv: pytest.fail("assembled a refused build"),
        )

    message = str(refused.value.code)
    assert message.startswith("error: Checks stopped the build at stage ")
    assert "national_release.final" in message
    assert "[uk_national_score_receipt] the score receipt is missing" in message
    assert refused.value.__cause__ is stopped
    assert not paths.release_dir.parent.exists()


def test_an_existing_release_folder_is_refused_before_certification(
    tmp_path: Path,
) -> None:
    paths = _uk_cut(tmp_path)
    paths.release_dir.mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        certify_build.certify_uk_build(
            paths.cut,
            certify=lambda inputs: pytest.fail("certified over a release folder"),
            assemble=lambda argv: pytest.fail("assembled over a release folder"),
        )


@pytest.mark.parametrize("leftover", ["file", "link to nothing"])
def test_leftover_calibration_weights_are_refused_before_certification(
    tmp_path: Path, leftover: str
) -> None:
    """The assembly writes the calibration weights into ``artifacts/``
    beside the dataset and refuses a file or link already there, so the
    command refuses one before certification runs, naming what to move
    aside."""
    paths = _uk_cut(tmp_path)
    weights = paths.artifacts / "microcosm_uk_2024_25_calibration.npz"
    weights.parent.mkdir(parents=True, exist_ok=True)
    if leftover == "file":
        weights.write_bytes(b"an earlier assembly's weights")
    else:
        weights.symlink_to(tmp_path / "moved-away.npz")

    with pytest.raises(SystemExit) as refused:
        certify_build.certify_uk_build(
            paths.cut,
            certify=lambda inputs: pytest.fail("certified a build assembly refuses"),
            assemble=lambda argv: pytest.fail("assembled over earlier weights"),
        )

    message = str(refused.value)
    assert str(weights) in message
    assert "move it aside" in message
    assert "assemble_summary.json" in message
    assert not paths.release_dir.parent.exists()


def test_an_uncertified_build_gets_no_release_folder(tmp_path: Path) -> None:
    """A certification whose summary does not say certified stops the
    command before the assembly. (The UK certification refuses a build whose
    checks did not all pass, and writes no record for it.)"""
    paths = _uk_cut(tmp_path)

    out = io.StringIO()
    with redirect_stdout(out), pytest.raises(SystemExit, match="is not certified"):
        certify_build.certify_uk_build(
            paths.cut,
            certify=lambda inputs: {
                "certified": False,
                "parts": {"release_cut": {"passed": 40, "failed": 1}},
            },
            assemble=lambda argv: pytest.fail("assembled an uncertified build"),
        )

    assert json.loads(out.getvalue())["certified"] is False
    assert not paths.release_dir.parent.exists()


def test_a_failed_assembly_fails_the_command(tmp_path: Path) -> None:
    paths = _uk_cut(tmp_path)

    with redirect_stdout(io.StringIO()), pytest.raises(SystemExit) as stopped:
        certify_build.certify_uk_build(
            paths.cut,
            certify=lambda inputs: {"certified": True},
            assemble=lambda argv: 1,
        )

    assert stopped.value.code == 1
