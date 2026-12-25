"""The release contract and a build's two new check files (tracker task 2.1 · 6).

A build that ships ``check_results.json`` and ``verification_report.json``
lists both in its release manifest, and the contract checks the report
against the build in place of the older check reports the two files replace.
A release folder without them is checked against the older files as today.

The folders are the contract tests' own fixtures, built by the builders of
``test_contract.py``, ``test_local_area_contract.py`` and
``uk/test_uk_dense_release_contract.py``, which this module loads by path.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from microcosm.data import ReleaseContractError, validate_release_dir
from microcosm.data.contract import US_LOCAL_RELEASE_ID
from test_support.microcosm_data.release_certification import (
    write_us_release_certification,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-data")


def _load_contract_test_module(relative_path: str) -> ModuleType:
    """One of this package's contract test modules, for its folder builders.

    The suite runs with ``--import-mode=importlib``, where one test module
    cannot import another, so the module is loaded by its path under a name
    of its own; the tests it holds are not collected again from here.
    """

    module_name = "_check_results_builders_" + Path(relative_path).stem
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(
        module_name, _TEST_PATHS.tests / relative_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_NATIONAL_CONTRACT_TESTS = _load_contract_test_module(
    "engine_free/shared/test_contract.py"
)
_LOCAL_AREA_CONTRACT_TESTS = _load_contract_test_module(
    "engine_free/shared/test_local_area_contract.py"
)
_UK_LOCAL_AREA_CONTRACT_TESTS = _load_contract_test_module(
    "engine_free/uk/test_uk_dense_release_contract.py"
)


def _us_national_folder(root: Path) -> Path:
    """A certified US national build, with its certification record."""

    folder = _NATIONAL_CONTRACT_TESTS._as_us_build_folder_release(
        _NATIONAL_CONTRACT_TESTS._write_release_dir(root)
    )
    write_us_release_certification(folder)
    return folder


def _us_local_folder(root: Path) -> Path:
    """A US local-area build in its build folder, with ``gate_summary.json``."""

    return _LOCAL_AREA_CONTRACT_TESTS._write_local_bundle(
        root, release_id=US_LOCAL_RELEASE_ID
    )


def _uk_national_folder(root: Path) -> Path:
    """A certified UK national build, with the shared certification record and
    the three part reports it names."""

    folder = _NATIONAL_CONTRACT_TESTS._write_uk_national_release_dir(root)
    _NATIONAL_CONTRACT_TESTS._write_uk_shared_record(folder)
    return folder


def _uk_local_folder(root: Path) -> Path:
    """A UK local-area build, with ``gate_summary.json`` and
    ``uk_local_gates.json``."""

    return _UK_LOCAL_AREA_CONTRACT_TESTS.write_dense_bundle(root)


def _set_the_uk_local_area_tests_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate on the day the UK local-area fixture was written for, with its
    incumbent target inventories, as that module's autouse fixture does: the
    fixture's measure exclusion expires on 2026-10-03."""

    tests = _UK_LOCAL_AREA_CONTRACT_TESTS
    contract = tests.dc

    class FixtureDay(date):
        @classmethod
        def today(cls) -> FixtureDay:
            return cls(2026, 9, 7)

    monkeypatch.setattr(contract, "date", FixtureDay)
    rows = tests._surface_rows()
    monkeypatch.setattr(
        contract,
        "_UK_DENSE_SURFACE_INVENTORIES",
        {
            grain: {
                "rows": len(rows[key]),
                "sha256": contract._canonical_sha256(
                    [
                        contract._uk_incumbent_row_identity(row, grain)
                        for row in rows[key]
                    ]
                ),
            }
            for grain, key in (("national", "national_rows"), ("local", "local_rows"))
        },
    )


#: Each of the four releases' folder builder, by a short name.
FOLDER_BUILDERS: dict[str, Callable[[Path], Path]] = {
    "us_national": _us_national_folder,
    "us_local": _us_local_folder,
    "uk_national": _uk_national_folder,
    "uk_local": _uk_local_folder,
}

#: The older check files each release's folder ships today.
OLDER_CHECK_FILES = {
    "us_national": ("release_certification.json",),
    "us_local": ("gate_summary.json",),
    "uk_national": (
        "release_certification.json",
        "spine_gates.json",
        "terminal_gates.json",
        "release_cut_gates.json",
    ),
    "uk_local": ("gate_summary.json", "uk_local_gates.json"),
}


@pytest.fixture
def build_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], Path]:
    """Build one release's folder, by its short name, in the test's directory."""

    def build(release: str) -> Path:
        if release == "uk_local":
            _set_the_uk_local_area_tests_day(monkeypatch)
        return FOLDER_BUILDERS[release](tmp_path)

    return build


def _contract_failures(folder: Path) -> list[str]:
    """The failure lines ``validate_release_dir`` reports; empty if valid."""

    try:
        validate_release_dir(folder)
    except ReleaseContractError as error:
        return list(error.failures)
    return []


@pytest.mark.parametrize("release", list(FOLDER_BUILDERS))
def test_older_files_are_still_accepted(
    build_folder: Callable[[str], Path], release: str
) -> None:
    """A folder with only the older check files validates, as today."""

    folder = build_folder(release)

    assert all((folder / name).is_file() for name in OLDER_CHECK_FILES[release])
    assert not (folder / "check_results.json").exists()
    assert not (folder / "verification_report.json").exists()
    assert _contract_failures(folder) == []
