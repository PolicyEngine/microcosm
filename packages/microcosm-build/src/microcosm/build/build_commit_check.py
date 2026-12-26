"""The promotion parts' provenance checks (3.1 · 1).

Each release's promotion part runs the stage ``<part>.provenance`` before it
compares the build with the release's current build. Its entries ask where
the build came from:

- :func:`build_commit_on_main`: the commit the build was made at is in the
  history of ``origin/main``. Builds start only from ``main`` today (each
  build driver refuses another branch), and this entry records that check in
  the build's verification report.
- :func:`reference_is_current_build`: the build's certification compared it
  with the release's current build, not with a build named by
  ``--reference-build``. Such a build is never promoted.

Both raise :class:`~microcosm.build.gate_battery.EvidenceAbsent` when they
can't read what they check, which every provenance entry declares blocking.
This module imports nothing beyond the runner's own modules, so the UK
bindings' module reach (``UK_GATE_REGISTRY_MODULES``) gains only this one.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Final

from microcosm.build.gate_battery import EvidenceAbsent
from microcosm.build.gates import GateResult

__all__ = [
    "BUILD_COMMIT_ON_MAIN",
    "REFERENCE_IS_CURRENT_BUILD",
    "RELEASE_CERTIFICATION_FILE",
    "build_commit_on_main",
    "reference_is_current_build",
]

#: The result names the checks mint; each country's binding re-mints them
#: under its own check names.
BUILD_COMMIT_ON_MAIN: Final = "build_commit_on_main"
REFERENCE_IS_CURRENT_BUILD: Final = "reference_is_current_build"

#: The certification record a national build's folder holds.
RELEASE_CERTIFICATION_FILE: Final = "release_certification.json"

#: How long the fetch of ``origin/main`` may take before the evidence counts
#: as absent.
FETCH_TIMEOUT_SECONDS: Final = 120

_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
_SELECTION_PASSES: Final = "current"
_SELECTION_FAILS: Final = "pinned"


def _git(
    checkout: str, *arguments: str, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run git in ``checkout`` without ever asking for credentials."""

    return subprocess.run(
        ["git", "-C", checkout, *arguments],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        check=False,
    )


def _not_on_branch(build_commit: str, tracked: str) -> GateResult:
    return GateResult(
        name=BUILD_COMMIT_ON_MAIN,
        passed=False,
        failures=(f"commit {build_commit} is not in {tracked}'s history",),
        details={"build_commit": build_commit, "branch": tracked},
    )


def build_commit_on_main(
    evidence: Mapping[str, Any], *, remote: str = "origin", branch: str = "main"
) -> GateResult:
    """Whether the build's commit is in the history of ``<remote>/<branch>``.

    Fetches ``branch`` from ``remote`` into its remote-tracking reference
    (``refs/remotes/<remote>/<branch>``) in the verifying checkout first, so a
    commit merged after the checkout was last fetched counts, and asks git
    whether the build's commit is an ancestor of that reference. It never
    reads ``FETCH_HEAD``, which another fetch in the same checkout may
    rewrite while the check runs.

    Args:
        evidence: ``build_commit``, the full commit ``build_manifest.json``
            records (``code.git_commit``), and ``checkout``, the verifying
            checkout's directory.
        remote: The remote whose branch the commit must be on.
        branch: The branch.

    Returns:
        The verdict, named :data:`BUILD_COMMIT_ON_MAIN`: failed when the
        commit is not a full 40-character commit, the checkout does not hold
        it after the fetch, or it is not an ancestor of the fetched branch.

    Raises:
        EvidenceAbsent: git can't run, or the fetch fails or takes longer
            than :data:`FETCH_TIMEOUT_SECONDS`.
    """

    build_commit = str(evidence["build_commit"])
    checkout = os.fspath(evidence["checkout"])
    tracked = f"{remote}/{branch}"
    tracking_reference = f"refs/remotes/{remote}/{branch}"
    if not _FULL_COMMIT.fullmatch(build_commit):
        return GateResult(
            name=BUILD_COMMIT_ON_MAIN,
            passed=False,
            failures=(
                f"the build's commit {build_commit!r} is not a full commit "
                "(40 lowercase hexadecimal characters)",
            ),
            details={"build_commit": build_commit, "branch": tracked},
        )
    try:
        fetched = _git(
            checkout,
            "fetch",
            "--quiet",
            "--no-tags",
            remote,
            f"+refs/heads/{branch}:{tracking_reference}",
            timeout=FETCH_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise EvidenceAbsent(
            f"git could not fetch {tracked} in {checkout}: "
            f"{type(error).__name__}: {error}"
        ) from error
    if fetched.returncode != 0:
        raise EvidenceAbsent(
            f"git could not fetch {tracked} in {checkout} "
            f"(exit {fetched.returncode}): {fetched.stderr.strip()}"
        )
    try:
        held = _git(checkout, "cat-file", "-e", f"{build_commit}^{{commit}}")
        if held.returncode != 0:
            return _not_on_branch(build_commit, tracked)
        ancestor = _git(
            checkout, "merge-base", "--is-ancestor", build_commit, tracking_reference
        )
    except OSError as error:
        raise EvidenceAbsent(
            f"git could not read {checkout}: {type(error).__name__}: {error}"
        ) from error
    if ancestor.returncode == 1:
        return _not_on_branch(build_commit, tracked)
    if ancestor.returncode != 0:
        raise EvidenceAbsent(
            f"git could not tell whether {build_commit} is in {tracked}'s history "
            f"(exit {ancestor.returncode}): {ancestor.stderr.strip()}"
        )
    return GateResult(
        name=BUILD_COMMIT_ON_MAIN,
        passed=True,
        details={"build_commit": build_commit, "branch": tracked},
    )


def reference_is_current_build(build_folder: str | PathLike[str]) -> GateResult:
    """Whether the build's certification compared it with the current build.

    Reads ``release_certification.json`` in the build's folder: its
    ``comparison.reference.selection`` is ``current`` when certification
    compared the build with the release's current build, and ``pinned`` when
    ``--reference-build`` named another build.

    Returns:
        The verdict, named :data:`REFERENCE_IS_CURRENT_BUILD`: passed for
        ``current``, failed for ``pinned`` or any other selection.

    Raises:
        EvidenceAbsent: The folder holds no certification record, the record
            is not a JSON object, or it records no comparison selection.
    """

    path = Path(build_folder) / RELEASE_CERTIFICATION_FILE
    try:
        record = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise EvidenceAbsent(
            f"the build's folder holds no {RELEASE_CERTIFICATION_FILE}"
        ) from error
    except (OSError, ValueError) as error:
        raise EvidenceAbsent(
            f"{RELEASE_CERTIFICATION_FILE} could not be read: "
            f"{type(error).__name__}: {error}"
        ) from error
    comparison = record.get("comparison") if isinstance(record, Mapping) else None
    reference = comparison.get("reference") if isinstance(comparison, Mapping) else None
    selection = reference.get("selection") if isinstance(reference, Mapping) else None
    if not isinstance(selection, str):
        raise EvidenceAbsent(
            f"{RELEASE_CERTIFICATION_FILE} records no comparison selection "
            "(comparison.reference.selection)"
        )
    details = {
        "selection": selection,
        "reference_build": reference.get("build"),
    }
    if selection == _SELECTION_PASSES:
        return GateResult(name=REFERENCE_IS_CURRENT_BUILD, passed=True, details=details)
    if selection == _SELECTION_FAILS:
        failure = (
            f"certification compared the build with {reference.get('build')!r}, "
            "a build named by --reference-build, not with the release's current "
            "build; a build compared with a pinned build is never promoted"
        )
    else:
        failure = (
            f"{RELEASE_CERTIFICATION_FILE} records the comparison selection "
            f"{selection!r}, not {_SELECTION_PASSES!r}"
        )
    return GateResult(
        name=REFERENCE_IS_CURRENT_BUILD,
        passed=False,
        failures=(failure,),
        details=details,
    )
