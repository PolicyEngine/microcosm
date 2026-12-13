"""The layout of a UK national build folder: the national step's ``--out``.

The folder has the US national builder's layout
(``tools/build_us_fiscal_refresh_release.py``): the build record at the top,
the dataset in ``artifacts/`` and every other file the build writes in
``build/``. Certification adds its outputs to ``build/``, and the release
assembler writes the release folder to ``releases/<release>/`` and the
calibration weights beside the dataset, in ``artifacts/``, which is the
publication's artifact root.

This module imports nothing heavy, so ``tools/run_uk_cut.py`` reads the
layout from here without loading the build.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "BUILD_RECORD_FILENAME",
    "NATIONAL_ARTIFACTS_DIRECTORY",
    "NATIONAL_BUILD_FILES_DIRECTORY",
    "UK_RELEASE_CUT_CERTIFICATION_PIPELINE",
    "national_artifacts_directory",
    "national_build_files_directory",
    "national_build_record_path",
]

#: The build record certification reads, at the top of the build folder.
BUILD_RECORD_FILENAME = "build_record.json"
#: The folder that holds the dataset (and, once assembled, its weights).
NATIONAL_ARTIFACTS_DIRECTORY = "artifacts"
#: The folder that holds every other file the build and certification write.
NATIONAL_BUILD_FILES_DIRECTORY = "build"
#: The pipeline certification records its Logbook rows under, in the same
#: ``build/logbook-spool/`` folder as the national build's own row, which a
#: certification's row follows.
UK_RELEASE_CUT_CERTIFICATION_PIPELINE = "uk-frs-release-certification"


def national_artifacts_directory(build_folder: Path) -> Path:
    """The folder of a national build that holds its dataset."""

    return Path(build_folder) / NATIONAL_ARTIFACTS_DIRECTORY


def national_build_files_directory(build_folder: Path) -> Path:
    """The folder of a national build that holds every file but its dataset
    and its build record."""

    return Path(build_folder) / NATIONAL_BUILD_FILES_DIRECTORY


def national_build_record_path(build_folder: Path) -> Path:
    """The build record of a national build, at the top of its folder."""

    return Path(build_folder) / BUILD_RECORD_FILENAME
