"""The verification, staging and upload sequence a build tool ends in (3.1 · 10).

:func:`finish_verified_build` runs three commands, in this process and in
order, on one build folder, each through its ``main``:

1. ``microcosm-verify-release-build`` writes the folder's
   ``check_results.json`` and ``verification_report.json``. Its exit codes
   0 (the report passed) and 1 (the report failed; both files written) go
   on, and only when the folder's report afterwards is not the one it held
   before the call, so an earlier report left in the folder is never staged
   or uploaded in place of a new one. Any other exit code stops the
   sequence.
2. ``microcosm-stage-release-build`` hands the folder to the emitter as a
   staged bundle, whatever the report says, unless staging is switched off.
   The step is done when the command exits 0 and the staging repository's
   ``staged/<run ID>/`` then holds this build with the folder's report.
3. ``microcosm-publish-release-build`` uploads the folder, only when the
   report's build group passed and the report names a release candidate.
   Whether the build became current is read from ``releases.json``
   afterwards.

Each command uses the builder's own ``HF_TOKEN``. A step that fails stops
the rest; the result names the failure and, for each step not done, the
command that does it, with its arguments. A command's ``main`` that raises,
or a read of the staging repository or of ``releases.json`` that does, is a
failed step: its traceback goes to standard error, and a ``SystemExit``
counts as the exit code it carries. A failed read of ``releases.json`` after
the upload leaves the build uploaded, with the failure named.

The commands' modules are looked up when each step runs, so a test replaces
a command's ``main`` on its module.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from microcosm.data.release import build_folder_identity

__all__ = ["FinishedBuild", "finish_verified_build"]

_VERIFY = "microcosm-verify-release-build"
_STAGE = "microcosm-stage-release-build"
_UPLOAD = "microcosm-publish-release-build"
_REPORT = "verification_report.json"


@dataclass(frozen=True)
class FinishedBuild:
    """What :func:`finish_verified_build` did.

    Attributes:
        verdict: The new report's verdict, or ``None`` when verification
            wrote no new report.
        staged_run_id: The run ID the build was staged under, or ``None``
            when it was not staged.
        uploaded: Whether the upload command ran and exited 0.
        made_current: Whether ``releases.json`` names the build as its
            release's current build after the upload.
        failure: What stopped the sequence, or ``None``.
        not_done: The command, with its arguments, for each step a failure
            left undone, in order.
    """

    verdict: str | None
    staged_run_id: str | None
    uploaded: bool
    made_current: bool
    failure: str | None = None
    not_done: tuple[str, ...] = field(default_factory=tuple)

    def as_record(self) -> dict[str, object]:
        """The result as a JSON object, as the tools print it."""

        return {
            "verdict": self.verdict,
            "staged_run_id": self.staged_run_id,
            "uploaded": self.uploaded,
            "made_current": self.made_current,
            "failure": self.failure,
            "not_done": list(self.not_done),
        }


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _read_report(path: Path) -> dict | None:
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def _command(name: str, argv: Sequence[str]) -> str:
    return shlex.join([name, *argv])


def _raised(doing: str, error: Exception) -> str:
    """Print ``error``'s traceback to standard error and name it."""

    traceback.print_exception(error, file=sys.stderr)
    return f"{doing} raised {type(error).__name__}: {error}"


def _run(name: str, main: Callable[[list[str]], int], argv: list[str]) -> int | str:
    """``main(argv)``'s exit code, or the code a ``SystemExit`` it raised
    carries (0 for none, 1 for a message, as Python exits), or, when it
    raised any other error, that error named (:func:`_raised`)."""

    try:
        return main(argv)
    except SystemExit as stop:
        if stop.code is None:
            return 0
        return stop.code if isinstance(stop.code, int) else 1
    except Exception as error:
        return _raised(name, error)


def _failed(name: str, code: int | str) -> str:
    return code if isinstance(code, str) else f"{name} exited {code}"


def finish_verified_build(
    release_folder: Path | str,
    *,
    artifact_root: Path | str,
    part_results: Sequence[Path | str],
    checks: Sequence[str],
    staging: bool,
    repository: str,
    upload_arguments: Sequence[str] = (),
) -> FinishedBuild:
    """Verify, stage and upload one build folder; see the module docstring.

    Args:
        release_folder: The build's release folder, named after its release.
        artifact_root: Where the artifacts the folder doesn't hold are.
        part_results: The build's part results files.
        checks: ``--checks``' values for verification.
        staging: Whether to stage the build.
        repository: The release repository the build uploads to.
        upload_arguments: Further arguments of the upload command, such as a
            source enrichment's ``--parent-h5`` and ``--compatibility-wheel``.
    """

    from microcosm.build import (
        build_folder_staging,
        build_verification,
        release_publication,
    )

    folder = Path(release_folder)
    root = Path(artifact_root)
    verify_argv = [
        str(folder),
        "--artifact-root",
        str(root),
        *(
            argument
            for path in part_results
            for argument in ("--part-results", str(path))
        ),
        "--checks",
        *checks,
    ]
    stage_argv = [str(folder), "--artifact-root", str(root)]
    upload_argv = [
        str(folder),
        "--repo-id",
        repository,
        "--artifact-root",
        str(root),
        *upload_arguments,
    ]
    stage_command = _command(_STAGE, stage_argv) if staging else None
    upload_command = _command(_UPLOAD, upload_argv)

    def stopped(
        failure: str,
        *,
        verdict: str | None = None,
        staged_run_id: str | None = None,
        not_done: Sequence[str | None],
    ) -> FinishedBuild:
        return FinishedBuild(
            verdict=verdict,
            staged_run_id=staged_run_id,
            uploaded=False,
            made_current=False,
            failure=failure,
            not_done=tuple(command for command in not_done if command is not None),
        )

    report_path = folder / _REPORT
    before = _sha256(report_path)
    code = _run(_VERIFY, build_verification.main, verify_argv)
    after = _sha256(report_path)
    if code not in (0, 1):
        return stopped(
            _failed(_VERIFY, code),
            not_done=(_command(_VERIFY, verify_argv), stage_command, upload_command),
        )
    report = _read_report(report_path)
    if after is None or after == before or report is None:
        return stopped(
            f"{_VERIFY} exited {code} but wrote no new verification report in "
            f"{folder}; an earlier report is never staged or uploaded",
            not_done=(_command(_VERIFY, verify_argv), stage_command, upload_command),
        )
    verdict = report.get("verdict")
    groups = report.get("groups")
    build_group = groups.get("build") if isinstance(groups, dict) else None
    uploads = (
        isinstance(build_group, dict)
        and build_group.get("verdict") == "passed"
        and report.get("release_candidate") is True
    )

    staged_run_id: str | None = None
    if staging:
        code = _run(_STAGE, build_folder_staging.main, stage_argv)
        if code != 0:
            return stopped(
                _failed(_STAGE, code),
                verdict=verdict,
                not_done=(stage_command, upload_command if uploads else None),
            )
        try:
            run_id = build_folder_staging.default_staged_run_id(
                folder, artifact_root=root
            )
            state = build_folder_staging.staged_report_state(folder, run_id=run_id)
        except Exception as error:
            return stopped(
                _raised("reading the staged bundle", error),
                verdict=verdict,
                not_done=(stage_command, upload_command if uploads else None),
            )
        if state != "same_report":
            return stopped(
                f"{_STAGE} exited 0, but staged/{run_id}/ in the staging "
                f"repository holds {state}, not this build with its report",
                verdict=verdict,
                not_done=(stage_command, upload_command if uploads else None),
            )
        staged_run_id = run_id

    if not uploads:
        return FinishedBuild(
            verdict=verdict,
            staged_run_id=staged_run_id,
            uploaded=False,
            made_current=False,
        )
    code = _run(_UPLOAD, release_publication.main, upload_argv)
    if code != 0:
        return stopped(
            _failed(_UPLOAD, code),
            verdict=verdict,
            staged_run_id=staged_run_id,
            not_done=(upload_command,),
        )
    _, release, build = build_folder_identity(folder)
    try:
        made_current = release_publication._current_build(repository, release) == build
    except Exception as error:
        return FinishedBuild(
            verdict=verdict,
            staged_run_id=staged_run_id,
            uploaded=True,
            made_current=False,
            failure="the build was uploaded, but "
            + _raised("reading the release's current build", error),
        )
    return FinishedBuild(
        verdict=verdict,
        staged_run_id=staged_run_id,
        uploaded=True,
        made_current=made_current,
    )
