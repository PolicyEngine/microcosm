#!/usr/bin/env python3
"""Verify a finished US or UK national build so it can be published.

A national build stops once it has written its dataset, its diagnostics and
``build_record.json``; nothing it writes is publishable until it is
verified. This command verifies the build in the folder it is given, which
holds ``build_record.json`` at its top, and reads from that record which
country built it:

- A US build is the ``--out`` folder of
  ``tools/build_us_fiscal_refresh_release.py``; its record's ``kind`` is
  ``microcosm_us_national_build_record``. The command runs the US
  certification (``certify_main`` in that tool) with the folder and the
  options given here, unchanged: the release's post-export checks on the
  written dataset, then a comparison with a build of the national release
  (its current build, or the listed build ``--reference-build`` names)
  scored on the targets compiled from the build's feed (``--ledger-facts``,
  else the path the build recorded), then the release folder of the tier it
  chooses, the certified tier by default or the evidence tier with
  ``--evidence-release``. It writes ``release_certification.json``, the
  record of kind ``microcosm_release_certification`` (tracker task 7b · 6),
  until US builds write the verification report too (tracker task 7b · 11);
  ``--checks`` is refused for a US build until then.
- A UK build is the folder ``tools/run_uk_cut.py`` builds a national build
  in, ``<work dir>/cuts/<label>-<commit>/``; its record has no ``kind`` and
  names the UK national pipeline, ``uk-frs-calibration``. The command takes
  every input from that folder and from ``<work dir>/inputs/``: the dataset,
  the spine it was built from, the build's check reports, the reference
  build it was compared with and the pinned Chronicle facts. It runs the
  UK release-time checks and writes the verification report,
  ``verification_report.json`` of kind ``microcosm_verification_report``,
  into the folder's ``build/``. Once the report shows every check group run
  in ``enforce`` mode with none failed, it assembles the release folder,
  ``releases/microcosm-uk-2024-25-national/``, and prints the assembly's JSON
  summary last. The US options are refused for a UK build.

``--checks`` sets how each group of the check file's checks runs (``group``
in ``checks.json``: ``build`` or ``promotion``):

- ``enforce`` (the default) runs the checks, and a failed blocking check
  stops the command after the verification report recording it is written.
- ``report`` runs the checks and records every result without stopping;
  the command exits 0 and assembles nothing.
- ``skip`` runs none of the group's checks and records each ``skipped``;
  the command exits 0 and assembles nothing.

``--checks report`` sets both groups; ``--checks build=report`` sets one,
and the option may be given once per group. A group set twice is refused.

Two options let verification go on where the build's checks would refuse
the build; the record lists each one it was given, in ``overrides``, as the
build manifest's ``build_checks`` record does:

- ``--allow-missing-staging``, for either country: a build whose progress
  uploads never reached the staging repository. A UK build's assembly is
  given it too; without it, such a UK build is refused before verification
  runs, since the assembly's checks would refuse it.
- ``--allow-incomplete-reform-validation``, for a US build only: a reform
  validation that skipped its out-of-sample reforms, or none.

The release folder holds the record, which names the release, the build,
the dataset, the commit that verified it, the commit that built it, each
check report by file name and SHA-256, and the build it was compared with
and the comparison's report, and the release manifest lists it.
``microcosm-publish-release-build`` then publishes the release folder::

    uv run --no-sync python tools/verify_build.py <build folder>
    uv run --no-sync python tools/verify_build.py <UK build folder> \\
        --checks build=report
    uv run --no-sync python tools/verify_build.py <US build folder> \\
        --evidence-release --evidence-failure-owners owners.json
    uv run --no-sync python tools/verify_build.py <US build folder> \\
        --ledger-facts <feed> --reference-build <listed build>

This file imports only the standard library before it knows the country: the
US tool sets the numerical libraries' thread counts when it is imported, so
it is imported before anything else that loads them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
BUILD_RECORD_FILENAME = "build_record.json"
#: The ``kind`` of a US national build record
#: (``US_BUILD_RECORD_KIND`` in ``build_us_fiscal_refresh_release.py``).
US_BUILD_RECORD_KIND = "microcosm_us_national_build_record"
#: The pipeline a UK national build record names
#: (``UK_CALIBRATION_PIPELINE`` in ``microcosm.build.uk_runtime.calibration_run``).
UK_NATIONAL_PIPELINE = "uk-frs-calibration"
#: The US certification's options (``_certify_parser`` in
#: ``build_us_fiscal_refresh_release.py``) that a UK build refuses: ``dest``
#: and option string.
US_OPTIONS = {
    "evidence_release": "--evidence-release",
    "evidence_failure_owners": "--evidence-failure-owners",
    "no_staging": "--no-staging",
    "staging_run_id": "--staging-run-id",
    "staging_dir": "--staging-dir",
    "allow_incomplete_reform_validation": "--allow-incomplete-reform-validation",
    "ledger_facts": "--ledger-facts",
    "reference_build": "--reference-build",
}
#: The US certification's options a UK build takes too (``ALLOW_MISSING_STAGING``
#: in ``microcosm.data.build_checks``).
BOTH_COUNTRIES_OPTIONS = {"allow_missing_staging": "--allow-missing-staging"}
ALLOW_MISSING_STAGING = BOTH_COUNTRIES_OPTIONS["allow_missing_staging"]
#: The option that sets each check group's mode (``parse_checks_modes`` in
#: ``microcosm.data.verification_report``).
CHECKS_OPTION = "--checks"
#: A UK build folder: ``<work dir>/cuts/<label>-<first 9 characters of the
#: commit>``.
_UK_BUILD_FOLDER = re.compile(r"(?P<label>.+)-(?P<commit>[0-9a-f]{9})")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_build.py",
        description=__doc__.split("\n\n")[0],
        epilog=(
            "The build record says which country built the build. A US build "
            "goes to the US certification with these options unchanged and "
            "refuses --checks; a UK build takes its inputs from its folder, "
            "refuses the US options, and is assembled into "
            "releases/microcosm-uk-2024-25-national/ once every check group "
            "passed in enforce mode, with --allow-missing-staging if given."
        ),
    )
    parser.add_argument(
        "build_folder",
        type=Path,
        help=f"The build's folder, holding {BUILD_RECORD_FILENAME} at its top.",
    )
    parser.add_argument(
        ALLOW_MISSING_STAGING,
        action="store_true",
        help=(
            "Verify a build whose progress uploads never reached the staging "
            "repository, which is otherwise refused; the record and the build "
            "manifest list the override."
        ),
    )
    parser.add_argument(
        CHECKS_OPTION,
        action="append",
        metavar="MODE|GROUP=MODE",
        help=(
            "How the check file's checks run: enforce (the default), report "
            "or skip, for both groups, or GROUP=MODE for the build or the "
            "promotion group alone; once per group. UK builds only, until US "
            "builds write the verification report."
        ),
    )
    us = parser.add_argument_group(
        "US builds only",
        "See tools/build_us_fiscal_refresh_release.py's certification for each.",
    )
    us.add_argument(
        "--evidence-release",
        action="store_true",
        help=(
            "Certify into the US evidence release, once every failure has an "
            "owner, instead of the national release."
        ),
    )
    us.add_argument(
        "--evidence-failure-owners",
        type=Path,
        help="With --evidence-release: a JSON file of failure owners, read first.",
    )
    us.add_argument(
        "--no-staging",
        action="store_true",
        help="Certify without a staging run, even where the build staged.",
    )
    us.add_argument(
        "--staging-run-id",
        help="The certification's staging run ID (default: the build's, plus -certify).",
    )
    us.add_argument(
        "--staging-dir",
        type=Path,
        help="Local root for the certification's staging run files.",
    )
    us.add_argument(
        "--allow-incomplete-reform-validation",
        action="store_true",
        help=(
            "Certify a build whose reform validation skipped its out-of-sample "
            "reforms, or that has none, which is otherwise refused; the "
            "certification record and the build manifest list the override."
        ),
    )
    us.add_argument(
        "--ledger-facts",
        type=Path,
        help=(
            "The feed the build was calibrated with, for the comparison's "
            "targets (default: the path the build recorded)."
        ),
    )
    us.add_argument(
        "--reference-build",
        help=(
            "The listed build of the national release to compare with "
            "(default: the release's current build)."
        ),
    )
    return parser


def build_country(record: object, *, folder: Path) -> str:
    """``"us"`` or ``"uk"``: the country whose national build ``record`` is.

    Raises:
        SystemExit: The record is neither a US national build's nor a UK
            national build's.
    """

    if isinstance(record, Mapping):
        if record.get("kind") == US_BUILD_RECORD_KIND:
            return "us"
        if "kind" not in record and record.get("pipeline") == UK_NATIONAL_PIPELINE:
            return "uk"
        named = record.get("kind", record.get("pipeline"))
    else:
        named = None
    raise SystemExit(
        f"error: {folder / BUILD_RECORD_FILENAME} is not the record of a US or a "
        f"UK national build (it names {named!r}); a US record's kind is "
        f"{US_BUILD_RECORD_KIND!r}, and a UK record has no kind and names the "
        f"pipeline {UK_NATIONAL_PIPELINE!r}."
    )


def _read_build_record(folder: Path) -> object:
    path = folder / BUILD_RECORD_FILENAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(
            f"error: {folder} holds no {BUILD_RECORD_FILENAME}; give the folder "
            "a national build wrote."
        ) from None
    except json.JSONDecodeError as error:
        raise SystemExit(f"error: {path} is not JSON: {error}") from None


def _put_tools_on_path() -> None:
    if str(_TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(_TOOLS_DIR))


def certify_us_build(argv: Sequence[str]) -> None:
    """Run the US certification with this command's arguments unchanged."""

    _put_tools_on_path()
    import build_us_fiscal_refresh_release as us_builder

    us_builder.certify_main(list(argv))


def _cut_tool():
    _put_tools_on_path()
    import run_uk_cut

    return run_uk_cut


def uk_cut_paths(folder: Path):
    """The ``run_uk_cut.CutPaths`` of the UK build in ``folder``.

    Raises:
        SystemExit: ``folder`` is not ``<work dir>/cuts/<label>-<commit>/``.
    """

    cut = _cut_tool()
    folder = folder.resolve()
    named = _UK_BUILD_FOLDER.fullmatch(folder.name)
    if folder.parent.name != "cuts" or named is None:
        raise SystemExit(
            f"error: {folder} is not a UK build folder: tools/run_uk_cut.py "
            "builds one in <work dir>/cuts/<label>-<commit>/, beside its inputs "
            "in <work dir>/inputs/."
        )
    # The folder names only the commit's first nine characters, all the
    # paths are derived from.
    return cut.CutPaths(
        work_dir=folder.parent.parent, label=named["label"], commit=named["commit"]
    )


def uk_verification_inputs(
    paths,
    *,
    overrides: Sequence[str] = (),
    modes: Mapping[str, str] | None = None,
):
    """Everything the UK verification reads, from the build folder ``paths``
    describes and the work dir's inputs, as ``tools/run_uk_cut.py`` lays them
    out, the overrides of the build checks it is given, ``overrides``, and
    each check group's mode, ``modes`` (``enforce`` for both by default).

    Raises:
        SystemExit: The build folder lacks a file verification derives an
            input from, or holds other than the build's one Logbook row.
    """

    from microcosm.build.uk_runtime.release_cut_certifier import (
        UKReleaseCutCertificationInputs,
    )
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    cut = _cut_tool()
    try:
        sources = {source.key: source for source in cut.load_input_sources()}
        logbook_row = cut.national_logbook_row(paths)
    except cut.CutError as refused:
        raise SystemExit(f"error: {refused}") from refused
    chronicle = {pin.name: pin.sha256 for pin in sources["chronicle_uk"].files}
    try:
        candidate_sha256 = cut.candidate_sha256(paths)
    except (KeyError, TypeError) as missing:
        raise SystemExit(
            f"error: {paths.build_record} records no dataset digest "
            f"(artifacts.staging_h5.sha256): {missing!r}"
        ) from missing
    spine_sha256 = cut.spine_sha256(paths)
    if spine_sha256 is None:
        raise SystemExit(
            f"error: the build's spine has no digest beside it "
            f"({paths.spine_h5.name}.sha256 in {paths.spine_dir})."
        )
    return UKReleaseCutCertificationInputs(
        candidate_h5=paths.candidate_h5,
        candidate_sha256=candidate_sha256,
        candidate_name=cut.CANDIDATE_NAME,
        spine_h5=paths.spine_h5,
        spine_sha256=spine_sha256,
        diagnostics_json=paths.build_files / "calibration_diagnostics.json",
        build_record_json=paths.build_record,
        seam_gate_report=paths.build_files
        / f"{cut.CANDIDATE_NAME}.terminal_gates.json",
        ledger_facts=paths.inputs / "chronicle_uk",
        ledger_facts_sha256=chronicle["consumer_facts.jsonl"],
        ledger_manifest_sha256=chronicle["manifest.json"],
        input_mass_reference=paths.reference_input_mass,
        reference_surface=paths.reference_surface,
        score_receipt=paths.score_receipt,
        reform_validation=paths.reform_validation,
        reference_record=paths.reference_record,
        release_id=cut.RELEASE_ID,
        release_cut_gate_json=paths.release_cut_gates,
        verification_report_json=paths.verification_report,
        # The conditioned supports the spine read, from which verification
        # recomputes the spine's area definition (microcosm#931).
        spine_supports={
            system: paths.input_file(
                cut.CONDITIONED_SUPPORTS_DIRECTORY,
                cut.conditioned_support_file(system),
            )
            for system in SPINE_SUPPORT_FLAGS
        },
        # The verification's Logbook row follows the build's own.
        logbook_prev_row_digest=logbook_row,
        overrides=tuple(overrides),
        **({} if modes is None else {"modes": dict(modes)}),
    )


def uk_assembly_argv(paths, *, allow_missing_staging: bool = False) -> list[str]:
    """``tools/assemble_uk_release_dir.py``'s arguments: the verified build,
    assembled into ``<build folder>/releases/<release>/``, with
    ``--allow-missing-staging`` if ``allow_missing_staging``."""

    cut = _cut_tool()
    overrides = [ALLOW_MISSING_STAGING] if allow_missing_staging else []
    return [
        "--candidate-h5", str(paths.candidate_h5),
        "--spine-h5", str(paths.spine_h5),
        "--verification-report-json", str(paths.verification_report),
        "--build-record-json", str(paths.build_record),
        "--diagnostics-json", str(paths.build_files / "calibration_diagnostics.json"),
        "--seam-gate-report",
        str(paths.build_files / f"{cut.CANDIDATE_NAME}.terminal_gates.json"),
        "--release-cut-gate-json", str(paths.release_cut_gates),
        "--score-receipt", str(paths.score_receipt),
        "--reform-validation-json", str(paths.reform_validation),
        "--out-dir", str(paths.release_dir.parent),
        *overrides,
    ]  # fmt: skip


def _verify_uk_release_cut(inputs) -> dict[str, Any]:
    from microcosm.build.uk_runtime.release_cut_certifier import (
        certify_uk_release_cut,
    )

    return certify_uk_release_cut(inputs)


def _assemble_uk_release(argv: list[str]) -> int:
    _put_tools_on_path()
    import assemble_uk_release_dir

    return assemble_uk_release_dir.main(argv)


def _refuse_undelivered_staging(paths) -> None:
    """Refuse a UK build whose record shows its progress uploads never
    reached the staging repository: the assembly's build checks refuse it
    without ``--allow-missing-staging``, so verification would be wasted."""

    from microcosm.data.build_checks import staging_block_undelivered

    record = _read_build_record(paths.cut)
    staging = record.get("staging_delivery") if isinstance(record, Mapping) else None
    if staging_block_undelivered(staging):
        raise SystemExit(
            f"error: {paths.build_record} records no delivered staging telemetry "
            "(staging_delivery): the build's progress uploads never reached the "
            "staging repository, so it was never on the staging dashboard and "
            "the assembly's build checks refuse it. Build it again with staging "
            "reaching its repository, or verify it with "
            f"{ALLOW_MISSING_STAGING}, which the verification report and the "
            "build manifest list."
        )


def verify_uk_build(
    folder: Path,
    *,
    allow_missing_staging: bool = False,
    modes: Mapping[str, str] | None = None,
    verify: Callable[[Any], Mapping[str, Any]] = _verify_uk_release_cut,
    assemble: Callable[[list[str]], int] = _assemble_uk_release,
) -> None:
    """Verify the UK build in ``folder``, then, if every check group ran in
    ``enforce`` mode and none failed, assemble its release folder.

    ``modes`` gives each check group its ``--checks`` mode, ``enforce`` for
    both by default. ``allow_missing_staging`` goes to both steps: the
    verification report lists it and the assembly's build checks take it,
    so the build manifest's ``build_checks`` record lists it too. The
    verification's summary is printed first and the assembly's last;
    ``tools/run_uk_cut.py`` reads the last.

    Raises:
        SystemExit: Naming what refused the build. An existing release
            folder, calibration weights left in ``artifacts/`` by an earlier
            assembly, and without ``allow_missing_staging`` a build whose
            progress uploads never arrived, are refused before verification
            runs, since assembly refuses them. A build whose enforced checks
            failed is not assembled, and the command fails; so it does if the
            assembly refuses the build. A build verified in ``report`` or
            ``skip`` mode is not assembled, and the command succeeds.
    """

    from microcosm.data.verification_report import CHECK_GROUPS

    modes = dict(modes or dict.fromkeys(CHECK_GROUPS, "enforce"))
    paths = uk_cut_paths(folder)
    if paths.release_dir.exists() or paths.release_dir.is_symlink():
        raise SystemExit(
            f"error: {paths.release_dir} already exists; verification assembles "
            "the release folder and refuses to write over one."
        )
    # tools/assemble_uk_release_dir.py writes the weights beside the dataset
    # as <dataset key>_calibration.npz and refuses a file or link there.
    weights = paths.candidate_h5.with_name(
        f"{_cut_tool().CANDIDATE_NAME}_calibration.npz"
    )
    if weights.exists() or weights.is_symlink():
        raise SystemExit(
            f"error: {weights} already exists; the assembly writes the "
            "calibration weights there and refuses to write over one, so move "
            "it aside, with assemble_summary.json and any earlier release "
            "folder, to verify the build again."
        )
    if not allow_missing_staging:
        _refuse_undelivered_staging(paths)
    inputs = uk_verification_inputs(
        paths,
        overrides=[ALLOW_MISSING_STAGING] if allow_missing_staging else [],
        modes=modes,
    )
    verified = verify(inputs)
    print(json.dumps(verified, indent=2, sort_keys=True), flush=True)
    # The UK verification fails on a failed enforced check after writing its
    # report; a report run, a skipped group, or a summary that does not say
    # the build is verified for release leaves the build unassembled.
    if verified.get("verified_for_release") is not True:
        unenforced = sorted(group for group, mode in modes.items() if mode != "enforce")
        if unenforced:
            print(
                f"The {', '.join(unenforced)} checks ran in "
                f"{', '.join(sorted({modes[group] for group in unenforced}))} "
                f"mode; the verification report is {paths.verification_report}, "
                "and no release folder is assembled.",
                file=sys.stderr,
            )
            return
        raise SystemExit(
            f"error: the build is not verified for release (each check group: "
            f"{json.dumps(verified.get('groups'), sort_keys=True)}), so no "
            "release folder is assembled."
        )
    paths.release_dir.parent.mkdir(parents=True, exist_ok=True)
    exit_code = assemble(
        uk_assembly_argv(paths, allow_missing_staging=allow_missing_staging)
    )
    if exit_code:
        raise SystemExit(exit_code)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    options = _parser().parse_args(arguments)
    folder = options.build_folder
    if build_country(_read_build_record(folder), folder=folder) == "us":
        if options.checks:
            raise SystemExit(
                f"error: {CHECKS_OPTION} applies to a UK build only, until US "
                "builds write the verification report; a US build's checks run "
                "as its certification runs them."
            )
        certify_us_build(arguments)
        return 0
    given = [
        flag
        for dest, flag in US_OPTIONS.items()
        if getattr(options, dest) not in (None, False)
    ]
    if given:
        raise SystemExit(
            f"error: {', '.join(given)} apply to a US build only; {folder} holds "
            "a UK build."
        )
    from microcosm.data.verification_report import (
        VerificationReportError,
        parse_checks_modes,
    )

    try:
        modes = parse_checks_modes(options.checks or [])
    except VerificationReportError as refused:
        raise SystemExit("error: " + " ".join(refused.failures)) from refused
    verify_uk_build(
        folder, allow_missing_staging=options.allow_missing_staging, modes=modes
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
