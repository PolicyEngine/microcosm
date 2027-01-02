"""The end both US source-enrichment tools share (tracker task 3.1 · 10).

``tools/build_us_spm_role_enrichment.py`` and
``tools/build_us_receipt_enrichment_release.py`` build a pending
candidate in ``<output-dir>/releases/<release>/``, with its H5 in
``<output-dir>/artifacts/``. Given the compatibility wheels, each then calls
:func:`finish_enrichment`, which:

1. runs the release contract's checks of the candidate as part
   ``source_enrichment`` of ``us/checks.json``: stage
   ``source_enrichment.candidate`` on the candidate;
2. certifies it (``certify_source_enrichment``) into
   ``<output-dir>/certified/releases/<release>/``, running the native loader
   qualification with the wheels;
3. runs stage ``source_enrichment.certified`` (the compatibility and
   producer-identity checks, which certification requires) on the certified
   folder, and writes the part's results file,
   ``<output-dir>/check_results.json``;
4. records the part's policy digest in the certified build manifest
   (``code.check_parts``);
5. verifies, stages and uploads the certified folder
   (:func:`~microcosm.build.verified_build_finish.finish_verified_build`),
   with its promotion group skipped: a source enrichment runs no promotion
   part, so its upload never makes it current. A person promotes it, as
   before, with ``microcosm-promote-release-build --forced-reason`` or
   ``microcosm-publish-release-build --promote``.

A check that blocks in ``enforce`` mode, or a certification that refuses the
candidate (a ``ValueError``) or fails (any other error), stops the tool after
the part's results file is written.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from microcosm.build.check_run import (
    StageBlockedError,
    open_check_run,
    recorded_part_policy,
)
from microcosm.build.us_runtime.battery_bindings import us_part_manifest
from microcosm.build.verified_build_finish import FinishedBuild, finish_verified_build
from microcosm.data import source_enrichment
from microcosm.data.release import build_folder_identity
from microcosm.diagnostics import CHECK_GROUP_MODES, CheckGroupMode

__all__ = [
    "CANDIDATE_STAGE",
    "CERTIFIED_STAGE",
    "SOURCE_ENRICHMENT_PART",
    "EnrichmentChecksError",
    "add_finish_options",
    "enrichment_build_mode",
    "enrichment_write_access_problems",
    "finish_enrichment",
    "source_enrichment_conditions",
    "tool_main",
]

#: The part of ``us/checks.json`` both tools run, and its two stages.
SOURCE_ENRICHMENT_PART = "source_enrichment"
CANDIDATE_STAGE = "source_enrichment.candidate"
CERTIFIED_STAGE = "source_enrichment.certified"
#: The artifact key the part's checks read the folder under.
_FOLDER_ARTIFACT = "source_enrichment"
#: Where the certified folder and the part's results file go, under the
#: tool's output folder.
_CERTIFIED_FOLDER = "certified"
_RELEASES_FOLDER = "releases"
_PART_RESULTS_FILE = "check_results.json"


class EnrichmentChecksError(ValueError):
    """The tool's ``--checks`` names a promotion mode other than ``skip``, or
    a form ``--checks`` does not take."""


def source_enrichment_conditions(report: Mapping) -> dict[str, bool]:
    """The run's conditions, from ``source_enrichment.json``'s operation.

    ``receipt_operation`` is true for a reported-receipt enrichment; every
    other operation is judged as the native SPM role lane, as the release
    contract judges it, so ``spm_role_operation`` is its opposite.
    """

    receipts = report.get("operation") == source_enrichment.RECEIPT_OPERATION
    return {"receipt_operation": receipts, "spm_role_operation": not receipts}


def enrichment_build_mode(checks: Sequence[str]) -> CheckGroupMode:
    """The mode the part runs in, from the tool's ``--checks`` values.

    A plain mode (``enforce``, ``report`` or ``skip``) or ``build=<mode>``
    sets it; ``enforce`` by default. ``promotion=skip`` may be given, and is
    what verification is always given: a source enrichment runs no promotion
    part.

    Raises:
        EnrichmentChecksError: ``promotion=`` names another mode, or a value
            is not one of these forms.
    """

    mode: CheckGroupMode = "enforce"
    for value in checks:
        group, separator, named = value.partition("=")
        if not separator:
            group, named = "build", value
        if named not in CHECK_GROUP_MODES:
            raise EnrichmentChecksError(
                f"--checks {value!r}: a mode is one of {list(CHECK_GROUP_MODES)}."
            )
        if group == "build":
            mode = named  # type: ignore[assignment]
        elif group == "promotion":
            if named != "skip":
                raise EnrichmentChecksError(
                    f"--checks {value!r}: a source enrichment runs no promotion "
                    "part, so it is verified with promotion=skip only; it is "
                    "promoted with microcosm-promote-release-build --forced-reason."
                )
        else:
            raise EnrichmentChecksError(
                f"--checks {value!r}: the groups are build and promotion."
            )
    return mode


def enrichment_write_access_problems(release: str, *, staging: bool) -> list[str]:
    """The start check's failures for a source-enrichment run of ``release``:
    whether the builder's token writes the US release repository and, unless
    staging is switched off, the staging repository, each named with what it
    found (``release_write_access_checks``)."""

    from microcosm.build import release_publication

    return [
        f"{check.name}: {check.detail}"
        for check in release_publication.release_write_access_checks(
            (release,), staging=staging, upload=True
        )
        if not check.ok
    ]


def _us_release_repository() -> str:
    """The repository both kinds of source enrichment upload to: the US
    national release's."""

    from microcosm.data.registry import spec_for_release

    return spec_for_release(source_enrichment.SPM_ROLE_RELEASE_ID).hf_repo


def _blocking_entries(part_file: Path) -> list[str]:
    try:
        document = json.loads(part_file.read_text())
    except (OSError, ValueError):
        return []
    return [
        outcome["entry"]
        for part in document.get("parts") or ()
        for stage in part.get("stages") or ()
        for outcome in stage.get("outcomes") or ()
        if outcome.get("blocking")
    ]


def _stopped(failure: str) -> FinishedBuild:
    return FinishedBuild(
        verdict=None,
        staged_run_id=None,
        uploaded=False,
        made_current=False,
        failure=failure,
    )


def _record_check_parts(release_dir: Path, part_file: Path) -> None:
    """Record the part's policy digest in the build manifest's
    ``code.check_parts``, as every build records its parts' digests."""

    _, digest = recorded_part_policy(part_file, part=SOURCE_ENRICHMENT_PART)
    path = release_dir / "build_manifest.json"
    manifest = json.loads(path.read_text())
    code = dict(manifest.get("code") or {})
    code["check_parts"] = {SOURCE_ENRICHMENT_PART: digest}
    manifest["code"] = code
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def finish_enrichment(
    candidate_dir: Path | str,
    *,
    parent_h5: Path | str,
    wheels: Sequence[Path | str],
    build_mode: CheckGroupMode = "enforce",
    staging: bool = True,
) -> FinishedBuild:
    """Check, certify, verify, stage and upload a pending candidate; see the
    module docstring.

    Args:
        candidate_dir: The candidate's release folder,
            ``<output-dir>/releases/<release>/``.
        parent_h5: The parent build's H5.
        wheels: The compatibility wheels certification qualifies the
            candidate with, which the upload's contract replays.
        build_mode: The mode the part runs in (:func:`enrichment_build_mode`).
        staging: Whether to stage the certified build.

    Returns:
        What was done. ``failure`` names what stopped the tool before
        verification, if anything did.
    """

    candidate_dir = Path(candidate_dir)
    release = candidate_dir.name
    output_dir = candidate_dir.parent.parent
    artifact_root = output_dir / "artifacts"
    part_file = output_dir / _PART_RESULTS_FILE
    certified_dir = output_dir / _CERTIFIED_FOLDER / _RELEASES_FOLDER / release
    wheel_paths = tuple(Path(wheel) for wheel in wheels)
    candidate = source_enrichment.SourceEnrichmentContext.read(
        candidate_dir, parent_h5=parent_h5, artifact_root=artifact_root
    )
    _, _, build = build_folder_identity(candidate_dir)
    run = open_check_run(
        us_part_manifest(SOURCE_ENRICHMENT_PART),
        SOURCE_ENRICHMENT_PART,
        release_id=build,
        results_path=part_file,
        release_candidate=True,
        conditions=source_enrichment_conditions(candidate.report),
        mode=build_mode,
    )
    stopped_by: str | None = None
    with run:
        try:
            run.run_stage(
                CANDIDATE_STAGE, None, artifacts={_FOLDER_ARTIFACT: candidate}
            )
            certified_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                source_enrichment.certify_source_enrichment(
                    candidate_dir,
                    certified_dir,
                    parent_h5=parent_h5,
                    artifact_root=artifact_root,
                    compatibility_wheels=wheel_paths,
                )
            except ValueError as error:
                stopped_by = f"certification refused the candidate: {error}"
            except Exception as error:
                # The native loader qualification runs in this process: a
                # missing tested package, a damaged wheel or an error in the
                # loaders is a failure, not a refusal; its traceback helps.
                traceback.print_exception(error, file=sys.stderr)
                stopped_by = f"certification failed: {type(error).__name__}: {error}"
            else:
                certified = source_enrichment.SourceEnrichmentContext.read(
                    certified_dir,
                    parent_h5=parent_h5,
                    artifact_root=artifact_root,
                    require_compatibility=True,
                    compatibility_wheels=wheel_paths,
                )
                run.run_stage(
                    CERTIFIED_STAGE, None, artifacts={_FOLDER_ARTIFACT: certified}
                )
            run.finish()
        except StageBlockedError:
            # An enforcing run wrote its finished file before it stopped.
            blocking = _blocking_entries(part_file)
            stopped_by = stopped_by or (
                f"part {SOURCE_ENRICHMENT_PART} blocks the build in "
                f"{build_mode} mode: {', '.join(blocking) or 'see ' + str(part_file)}"
            )
    if stopped_by is not None:
        return _stopped(f"{stopped_by} (the part's results: {part_file})")

    _record_check_parts(certified_dir, part_file)
    upload_arguments = ["--parent-h5", str(parent_h5)]
    for wheel in wheel_paths:
        upload_arguments += ["--compatibility-wheel", str(wheel)]
    return finish_verified_build(
        certified_dir,
        artifact_root=artifact_root,
        part_results=(part_file,),
        checks=(f"build={build_mode}", "promotion=skip"),
        staging=staging,
        repository=_us_release_repository(),
        upload_arguments=upload_arguments,
    )


def add_finish_options(parser: argparse.ArgumentParser) -> None:
    """The options both tools take for their end."""

    parser.add_argument(
        "--compatibility-wheel",
        type=Path,
        action="append",
        default=[],
        help=(
            "A candidate wheel the native loader qualification installs; give "
            "each wheel certification requires. With them the tool certifies, "
            "verifies, stages and uploads the candidate; without them it stops "
            "at the pending candidate."
        ),
    )
    parser.add_argument(
        "--checks",
        nargs="+",
        action="extend",
        default=[],
        metavar="MODE",
        help=(
            "The mode part source_enrichment runs in: enforce (the default), "
            "report or skip, or build=<mode>. promotion=skip only: a source "
            "enrichment runs no promotion part."
        ),
    )
    parser.add_argument(
        "--no-staging",
        action="store_true",
        help="Verify and upload the build without staging it.",
    )


def tool_main(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
    *,
    release: str,
    refusal: str,
    build: Callable[[], Mapping],
) -> int:
    """A tool's ``main`` once its options are parsed: the start check, the
    candidate (``build``, the tool's own), then :func:`finish_enrichment`.

    Prints the candidate's release, build, dataset and compatibility, with
    ``finished`` (:meth:`FinishedBuild.as_record`) when the tool went on.
    Exits 0 when the candidate is left pending or the build was uploaded, 1
    when the verification report kept it from upload, and 2 (``refusal``
    leads the message) when the start check, the candidate or a later step
    refused or failed, whatever it raised. The commands' own output goes to
    standard error, so standard output holds the record alone.
    """

    try:
        build_mode = enrichment_build_mode(arguments.checks)
    except EnrichmentChecksError as exc:
        parser.exit(2, f"{refusal}: {exc}\n")
    wheels = tuple(arguments.compatibility_wheel)
    staging = not arguments.no_staging
    if wheels:
        problems = enrichment_write_access_problems(release, staging=staging)
        if problems:
            parser.exit(
                2,
                f"{refusal} before it was built: the builder's token must write "
                f"every repository the run uses: {'; '.join(problems)}\n",
            )
    try:
        report = build()
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{refusal}: {exc}\n")
    except Exception as exc:
        # The producer record runs git, for one; its traceback helps.
        traceback.print_exception(exc, file=sys.stderr)
        parser.exit(2, f"{refusal}: {type(exc).__name__}: {exc}\n")
    record: dict[str, object] = {
        "release": release,
        "build": arguments.release_id,
        "dataset": report["dataset"],
        "compatibility": report["compatibility"],
    }
    if not wheels:
        print(json.dumps(record, indent=2))
        print(
            "The candidate's compatibility is pending. Give --compatibility-wheel "
            "for each wheel certification requires to certify, verify, stage and "
            "upload it.",
            file=sys.stderr,
        )
        return 0
    try:
        # The commands print their own records; the tool's is the one
        # document on standard output.
        with contextlib.redirect_stdout(sys.stderr):
            finished = finish_enrichment(
                arguments.output_dir / _RELEASES_FOLDER / release,
                parent_h5=arguments.parent_h5,
                wheels=wheels,
                build_mode=build_mode,
                staging=staging,
            )
    except Exception as exc:
        traceback.print_exception(exc, file=sys.stderr)
        print(json.dumps(record, indent=2))
        print(f"{refusal}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    record["finished"] = finished.as_record()
    print(json.dumps(record, indent=2))
    if finished.failure is not None:
        print(f"{refusal}: {finished.failure}", file=sys.stderr)
        for command in finished.not_done:
            print(f"  not done: {command}", file=sys.stderr)
        return 2
    return 0 if finished.uploaded else 1
