"""The UK-only policyengine.py certification tool is gone.

``tools/certify_uk_cut_in_policyengine_py.py`` prepared a policyengine.py
branch that certified a published UK national build, and its local-area
build, into policyengine.py's bundle. policyengine.py's own
``scripts/bundle.py certify-build`` now certifies US and UK builds, and
policyengine.py's scheduled workflow runs it twice a week, so Microcosm no
longer has the tool, and no source, test, document or setting names it.
``changelog.d/`` is history and may still name it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from test_support.paths import REPOSITORY_ROOT

#: The removed tool, by its path from the repository root.
REMOVED_TOOL = "tools/certify_uk_cut_in_policyengine_py.py"
#: The tool's module name, as an import, a command or a path would spell it.
REMOVED_TOOL_NAME = b"certify_uk_cut_in_policyengine_py"
#: The changelog fragments record what was added and fixed, so they keep it.
HISTORY_DIRECTORY = "changelog.d/"
#: How many leading bytes are read to tell a binary file, as git does.
BINARY_SNIFF_BYTES = 8000


def _tracked_files() -> list[str]:
    """Every file git tracks in this checkout, by its path from the root."""

    listing = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    ).stdout
    return [os.fsdecode(name) for name in listing.split(b"\0") if name]


def _names_the_removed_tool(content: bytes) -> bool:
    """Whether a text file's bytes name the tool; a binary file never does."""

    if b"\0" in content[:BINARY_SNIFF_BYTES]:
        return False
    return REMOVED_TOOL_NAME in content


def test_removed_uk_py_certification_tool_is_gone() -> None:
    tracked_files = _tracked_files()
    this_file = Path(__file__).resolve()
    # A wrong root would list nothing and let the search below pass.
    assert "pyproject.toml" in tracked_files

    naming_files = sorted(
        relative_path
        for relative_path in tracked_files
        if not relative_path.startswith(HISTORY_DIRECTORY)
        and (REPOSITORY_ROOT / relative_path).is_file()
        and (REPOSITORY_ROOT / relative_path).resolve() != this_file
        and _names_the_removed_tool((REPOSITORY_ROOT / relative_path).read_bytes())
    )

    assert naming_files == []
    assert not (REPOSITORY_ROOT / REMOVED_TOOL).exists()
