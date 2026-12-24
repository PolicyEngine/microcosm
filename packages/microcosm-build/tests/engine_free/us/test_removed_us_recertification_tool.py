"""Microcosm no longer makes US compatibility recertifications.

A compatibility recertification republished a published US national build's
files byte for byte, with evidence measured under a newer policyengine-us and
a wider ``compatible_model_packages`` claim. policyengine.py's
``scripts/bundle.py check-compatibility`` now checks a published build
against a newer model version and records a pass for its certification, so
the tool that built and scored recertifications is gone, and so is the code
that certified them. ``changelog.d/`` and ``experiments/`` are history and may
still name the tool.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from microcosm.data import compatibility_recertification
from test_support.paths import paths_for

#: The removed tool's module name, as an import, a ``python`` command or a
#: path would spell it.
REMOVED_TOOL_NAME = "build_us_compatibility_recertification"
#: Tracked folders that keep history and may still name the tool.
HISTORY_FOLDERS = ("changelog.d/", "experiments/")
#: The names the removed certification code offered.
REMOVED_NAMES = (
    "validate_recertification_candidate",
    "certify_recertification",
    "require_parent_publication",
    "main",
)


def _tracked_files(repository: Path) -> list[str]:
    """Every file git tracks in ``repository``, relative to it."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repository,
        check=True,
        capture_output=True,
    ).stdout
    return [name for name in listing.decode().split("\0") if name]


def _names_the_tool(path: Path) -> bool:
    """Whether a text file names the tool; a binary file (one with a NUL
    byte) and a file a sparse checkout left out are not read."""
    if not path.is_file():
        return False
    content = path.read_bytes()
    if b"\0" in content:
        return False
    return REMOVED_TOOL_NAME.encode() in content


def test_recertification_tool_and_scoring_are_gone() -> None:
    repository = paths_for("microcosm-build").repository
    this_file = Path(__file__).resolve().relative_to(repository).as_posix()

    assert not (repository / "tools" / f"{REMOVED_TOOL_NAME}.py").exists()
    assert [
        name for name in REMOVED_NAMES if hasattr(compatibility_recertification, name)
    ] == []
    tracked = _tracked_files(repository)
    assert "pyproject.toml" in tracked, "git listed no tracked files"
    naming_files = sorted(
        name
        for name in tracked
        if name != this_file
        and not name.startswith(HISTORY_FOLDERS)
        and _names_the_tool(repository / name)
    )
    assert naming_files == []
