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

import hashlib
import importlib.util
import json
import shutil
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from microcosm.data import ReleaseContractError, validate_release_dir
from microcosm.data.contract import US_LOCAL_RELEASE_ID
from test_support.microcosm_data.annual_projections import (  # noqa: F401
    annual_build_folder_of,
    artifact_root,
    national_build,
    release_dir,
)
from test_support.microcosm_data.local_annual import (
    local_annual_build_folder_of,
    local_build_folder,
)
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


def _uk_national_folder(
    root: Path, change_record: Callable[[dict], None] | None = None
) -> Path:
    """A certified UK national build, with the shared certification record,
    changed by ``change_record``, and the three part reports it names."""

    folder = _NATIONAL_CONTRACT_TESTS._write_uk_national_release_dir(root)
    _NATIONAL_CONTRACT_TESTS._write_uk_shared_record(folder, change_record)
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
FOLDER_BUILDERS: dict[str, Callable[..., Path]] = {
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
) -> Callable[..., Path]:
    """Build one release's folder, by its short name, under ``where`` in the
    test's directory, so one test can build several; ``options`` go to its
    builder."""

    def build(release: str, where: str = "first", **options: object) -> Path:
        if release == "uk_local":
            _set_the_uk_local_area_tests_day(monkeypatch)
        return FOLDER_BUILDERS[release](tmp_path / where, **options)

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
    build_folder: Callable[..., Path], release: str
) -> None:
    """A folder with only the older check files validates, as today."""

    folder = build_folder(release)

    assert all((folder / name).is_file() for name in OLDER_CHECK_FILES[release])
    assert not (folder / "check_results.json").exists()
    assert not (folder / "verification_report.json").exists()
    assert _contract_failures(folder) == []


# --- A folder that ships the two new files ---------------------------------

#: Each release's id, by its short name.
RELEASES = {
    "us_national": "microcosm-us-2024-national",
    "us_local": "microcosm-us-2024-local",
    "uk_national": "microcosm-uk-2024-25-national",
    "uk_local": "microcosm-uk-2024-25-dense",
}
COUNTRIES = {
    "us_national": "us",
    "us_local": "us",
    "uk_national": "uk",
    "uk_local": "uk",
}
#: The parts each release's build manifest names in ``code.check_parts``, in
#: the check file's order.
MANIFEST_PARTS = {
    "us_national": ("national", "national_release"),
    "us_local": ("local",),
    "uk_national": ("calibration", "national_feed", "national", "national_release"),
    "uk_local": (
        "calibration",
        "national",
        "local",
        "local_diagnostic",
        "local_release",
    ),
}
#: The parts of each release's check results that ran in another run: the
#: US base, pool and Route A preflight, and the UK household base.
OTHER_RUN_PARTS = {
    "us_national": ("base", "pool", "release_check_preflight"),
    "us_local": (),
    "uk_national": ("spine",),
    "uk_local": (),
}
#: The older files a folder that ships the new files no longer needs. A US
#: national folder keeps its one older file, the certification record, whose
#: list of check reports the new files replace.
REPLACED_FILES = {
    "us_national": (),
    "us_local": ("gate_summary.json",),
    "uk_national": (
        "spine_gates.json",
        "terminal_gates.json",
        "release_cut_gates.json",
    ),
    "uk_local": ("gate_summary.json",),
}
#: What the contract reports, without the new files, of what each folder
#: then leaves out.
REPLACED_FAILURES = {
    "us_national": "checks must name 'us_source_coverage'",
    "us_local": "'gate_summary.json'",
    "uk_national": "'spine_gates.json'",
    "uk_local": "'gate_summary.json'",
}
#: The older files it still needs, until 3.1 · 21.
KEPT_FILES = {
    "us_national": ("release_certification.json",),
    "us_local": (),
    "uk_national": ("release_certification.json",),
    "uk_local": ("uk_local_gates.json",),
}
CHECKS_FILE_PATH = "packages/microcosm-build/src/microcosm/build/{country}/checks.json"
#: The commit the US local-area fixture's build was made at: its build
#: manifest records none before a build ships the new files.
US_LOCAL_BUILD_COMMIT = "abc1234" + "5" * 33
VERIFICATION_COMMIT = "0123456789abcdef0123456789abcdef01234567"
EARLIER = "an earlier commit's"
LATER = "a later commit's"


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _part(
    country: str,
    name: str,
    *,
    mode: str = "enforce",
    release_candidate: bool = True,
    commit: str = "the build's",
    checks_file_path: str | None = None,
) -> dict:
    """A finished part of ``country``'s check file, as the runner writes it.

    Its one stage passed, unless its mode is ``skip``, where it ran none. The
    check file's and the part's policy digests are those of the check file
    at ``commit``.
    """

    stages = (
        []
        if mode == "skip"
        else [
            {
                "stage": f"{name}.end",
                "status": "passed",
                "decided_at": None,
                "outcomes": [
                    {
                        "entry": f"{country}_{name}_entry",
                        "check": f"{country}_{name}_check",
                        "criticality": "release_blocking",
                        "status": "passed",
                        "blocking": False,
                        "waived": False,
                        "reduced_build_record": None,
                        "reason": None,
                        "failures": [],
                        "details": {},
                        "evidence_sha256": None,
                    }
                ],
            }
        ]
    )
    return {
        "part": name,
        "checks_file": {
            "path": checks_file_path or CHECKS_FILE_PATH.format(country=country),
            "sha256": _digest(f"{commit} {country}/checks.json"),
            "version": 1,
        },
        "run": {
            "release_candidate": release_candidate,
            "reduced_build": None,
            "synthetic_smoke": False,
            "mode": mode,
            "conditions": {},
            "waivers": {},
            "policy_sha256": _digest(f"{commit} {country} {name} policy"),
        },
        "finished": True,
        "stopped_at": None,
        "stages": stages,
    }


def _check_results(
    release: str,
    *,
    parts: tuple[str, ...] | None = None,
    options: dict[str, dict] | None = None,
) -> dict:
    """The build's check results: the parts from other runs and the release's
    own, each with its ``options`` for :func:`_part`."""

    country = COUNTRIES[release]
    names = (
        parts
        if parts is not None
        else OTHER_RUN_PARTS[release] + MANIFEST_PARTS[release]
    )
    options = options or {}
    return {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": country,
        "parts": [_part(country, name, **options.get(name, {})) for name in names],
    }


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=1))


def _report(
    folder: Path,
    *,
    check_results: dict,
    check_results_sha256: str,
    build_commit: str,
    build_mode: str,
) -> dict:
    """The verification report of the build in ``folder``: its build group
    passed in ``build_mode`` (failed, as a skipped group does, in ``skip``),
    over every entry of every part but the promotion parts."""

    release_manifest = _read_json(folder / "release_manifest.json")
    build = release_manifest.get("build")
    entries = sum(
        len(stage["outcomes"])
        for part in check_results["parts"]
        if part["part"] not in ("national_promotion", "local_promotion")
        for stage in part["stages"]
    )
    build_verdict = "failed" if build_mode == "skip" else "passed"
    return {
        "schema_version": 1,
        "kind": "microcosm_verification_report",
        "country": check_results["country"],
        "release": folder.name,
        "build": build if isinstance(build, str) else folder.name,
        "build_commit": build_commit,
        "verification_commit": VERIFICATION_COMMIT,
        "verified_at": "2026-12-26T12:00:00Z",
        "verdict": build_verdict,
        "release_candidate": True,
        "reduced_parts": {},
        "groups": {
            "build": {
                "mode": build_mode,
                "verdict": build_verdict,
                "entries": entries,
                "blocking": [],
                "waived": [],
            },
            "promotion": {
                "mode": "enforce",
                "verdict": "passed",
                "entries": 0,
                "blocking": [],
                "waived": [],
            },
        },
        "check_results": {
            "path": "check_results.json",
            "sha256": check_results_sha256,
        },
        "data_files": [
            {"path": entry["path"], "sha256": entry["sha256"]}
            for entry in release_manifest["artifacts"].values()
            if entry.get("kind") == "microdata"
            or entry.get("path") == "calibration_diagnostics.json"
        ],
    }


def _refresh_ledger(folder: Path) -> None:
    """Rewrite ``sha256sums.txt``, where the folder has one, for its files as
    they are now: the H5, which sits outside the folder, keeps its line."""

    ledger_path = folder / "sha256sums.txt"
    if not ledger_path.is_file():
        return
    ledger = {}
    for line in ledger_path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if (folder / name).is_file():
            ledger[name] = _file_digest(folder / name)
        elif name.endswith(".h5"):
            ledger[name] = digest
    for name in ("check_results.json", "verification_report.json"):
        if (folder / name).is_file():
            ledger[name] = _file_digest(folder / name)
    ledger_path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(ledger.items()))
    )


def _list_artifact(folder: Path, key: str, path_name: str) -> None:
    """List ``path_name`` under ``key`` in the release manifest, as the
    build's other diagnostics files are listed."""

    manifest_path = folder / "release_manifest.json"
    manifest = _read_json(manifest_path)
    dataset = next(
        entry
        for entry in manifest["artifacts"].values()
        if entry.get("kind") == "microdata"
    )
    entry = {
        "kind": "diagnostics",
        "path": path_name,
        "repo_id": dataset["repo_id"],
        "sha256": _file_digest(folder / path_name),
    }
    if "role" in dataset:
        entry["role"] = key
    if "revision" in dataset:
        entry["revision"] = dataset["revision"]
    manifest["artifacts"][key] = entry
    _write_json(manifest_path, manifest)


def _drop_file(folder: Path, name: str) -> None:
    """Remove ``name`` from the folder, its release manifest and its ledger."""

    (folder / name).unlink()
    manifest_path = folder / "release_manifest.json"
    manifest = _read_json(manifest_path)
    manifest["artifacts"] = {
        key: entry
        for key, entry in manifest["artifacts"].items()
        if entry.get("path") != name
    }
    _write_json(manifest_path, manifest)
    _refresh_ledger(folder)


def _leave_out_what_the_new_files_replace(folder: Path, release: str) -> None:
    """Remove the older check files the new ones replace, and empty a US
    national certification record's list of check reports."""

    if release == "us_national":
        write_us_release_certification(folder, lambda record: record.update(checks={}))
    for name in REPLACED_FILES[release]:
        _drop_file(folder, name)


@pytest.fixture
def new_files_folder(build_folder: Callable[..., Path]) -> Callable[..., Path]:
    """Build one release's folder without what the new files replace, ready
    for :func:`_ship_new_files`."""

    def build(release: str, where: str = "first", **options: object) -> Path:
        folder = build_folder(release, where, **options)
        _leave_out_what_the_new_files_replace(folder, release)
        return folder

    return build


def _ship_new_files(
    folder: Path,
    release: str,
    *,
    check_results: dict | None = None,
    build_mode: str = "enforce",
    check_parts: dict[str, str] | None = None,
    edit_build_manifest: Callable[[dict], None] | None = None,
    edit_report: Callable[[dict], None] | None = None,
    listed: tuple[str, ...] = ("check_results", "verification_report"),
) -> None:
    """Write the build's ``check_results.json`` and ``verification_report.json``
    into ``folder``, list them in its release manifest and its ledger, and
    record the build's commit and ``code.check_parts`` in its build manifest:
    each of the release's parts with the digest its part records, unless
    ``check_parts`` says otherwise."""

    check_results = check_results or _check_results(release)
    build_path = folder / "build_manifest.json"
    build_manifest = _read_json(build_path)
    code = dict(build_manifest.get("code") or {})
    code.setdefault("git_commit", US_LOCAL_BUILD_COMMIT)
    build_commit = code["git_commit"]
    code["check_parts"] = (
        check_parts
        if check_parts is not None
        else {
            part["part"]: part["run"]["policy_sha256"]
            for part in check_results["parts"]
            if part["part"] in MANIFEST_PARTS[release]
        }
    )
    build_manifest["code"] = code
    if edit_build_manifest is not None:
        edit_build_manifest(build_manifest)
    _write_json(build_path, build_manifest)
    results_bytes = json.dumps(check_results, indent=1).encode()
    (folder / "check_results.json").write_bytes(results_bytes)
    report = _report(
        folder,
        check_results=check_results,
        check_results_sha256=hashlib.sha256(results_bytes).hexdigest(),
        build_commit=build_commit,
        build_mode=build_mode,
    )
    if edit_report is not None:
        edit_report(report)
    _write_json(folder / "verification_report.json", report)
    for key in listed:
        _list_artifact(folder, key, f"{key}.json")
    _refresh_ledger(folder)


@pytest.mark.parametrize("release", list(FOLDER_BUILDERS))
def test_new_files_replace_the_older_files(
    new_files_folder: Callable[..., Path], tmp_path: Path, release: str
) -> None:
    """With the two new files, the folder needs none of the older check files
    they replace; the certification record of both national releases and the
    UK local-area gate report stay required until 3.1 · 21."""

    folder = new_files_folder(release)
    _ship_new_files(folder, release)

    assert _contract_failures(folder) == []
    for name in KEPT_FILES[release]:
        without = tmp_path / f"without-{name}" / folder.name
        shutil.copytree(folder, without)
        _drop_file(without, name)
        try:
            failures = _contract_failures(without)
        except FileNotFoundError as error:
            # The UK local-area surface check reads uk_local_gates.json
            # without checking that it exists, as it did before this task.
            failures = [str(error)]
        assert any(name in failure for failure in failures), (name, failures)
    # Without the new files, what they replace is required again.
    older = tmp_path / "without-the-new-files" / folder.name
    shutil.copytree(folder, older)
    for name in ("check_results.json", "verification_report.json"):
        _drop_file(older, name)
    failures = _contract_failures(older)
    assert any(REPLACED_FAILURES[release] in failure for failure in failures), failures


def _set(*path: str, value: object) -> Callable[[dict], None]:
    """An edit that sets one field, ``path`` deep."""

    def edit(document: dict) -> None:
        target = document
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


def _drop_data_file(path_name: str) -> Callable[[dict], None]:
    def edit(report: dict) -> None:
        report["data_files"] = [
            entry for entry in report["data_files"] if entry["path"] != path_name
        ]

    return edit


def _add_data_file(report: dict) -> None:
    report["data_files"].append({"path": "other.h5", "sha256": _digest("other.h5")})


def _change_first_data_file_digest(report: dict) -> None:
    report["data_files"][0]["sha256"] = _digest("other bytes")


def _fail_the_build_group(report: dict) -> None:
    report["verdict"] = "failed"
    report["groups"]["build"]["verdict"] = "failed"
    report["groups"]["build"]["blocking"] = ["us_national_entry"]


def _drop_the_commit(build_manifest: dict) -> None:
    del build_manifest["code"]["git_commit"]


_US_NATIONAL_DIGESTS = {
    "national": _digest("the build's us national policy"),
    "national_release": _digest("the build's us national_release policy"),
}


@pytest.mark.parametrize(
    ("release", "ship", "after", "expected"),
    [
        pytest.param(
            "us_national",
            {"edit_report": _set("release", value="microcosm-us-2024-evidence")},
            None,
            "verification_report.json release 'microcosm-us-2024-evidence' is not "
            "the release under validation",
            id="release_differs",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _set("build", value="another-build")},
            None,
            "verification_report.json build 'another-build' is not the build",
            id="build_differs",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _set("country", value="uk")},
            None,
            "verification_report.json country 'uk' is not the release's country ('us')",
            id="country_differs",
        ),
        pytest.param(
            "us_national",
            {"check_results": {**_check_results("us_national"), "country": "uk"}},
            None,
            "check_results.json country 'uk' is not the release's country ('us')",
            id="check_results_country_differs",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _set("build_commit", value="f" * 40)},
            None,
            f"verification_report.json build_commit {'f' * 40!r} is not "
            "build_manifest.json code.git_commit",
            id="build_commit_differs",
        ),
        pytest.param(
            "us_local",
            {"edit_build_manifest": _drop_the_commit},
            None,
            "build_manifest.json code.git_commit must be the build's 40-character "
            "commit",
            id="build_manifest_names_no_commit",
        ),
        pytest.param(
            "uk_local",
            {
                "edit_build_manifest": lambda build_manifest: build_manifest[
                    "code"
                ].update(git_commit="abc1234")
            },
            None,
            "build_manifest.json code.git_commit must be the build's 40-character "
            "commit",
            id="uk_local_build_manifest_names_a_short_commit",
        ),
        pytest.param(
            "us_national",
            {
                "check_results": _check_results(
                    "us_national",
                    options={
                        "pool": {
                            "checks_file_path": CHECKS_FILE_PATH.format(country="uk")
                        }
                    },
                )
            },
            None,
            "check_results.json part 'pool' checks_file.path",
            id="checks_file_path_differs",
        ),
        pytest.param(
            "us_national",
            {
                "check_parts": {
                    **_US_NATIONAL_DIGESTS,
                    "base": _digest("the build's us base policy"),
                }
            },
            None,
            "build_manifest.json code.check_parts must name exactly",
            id="manifest_names_another_part",
        ),
        pytest.param(
            "us_national",
            {"check_parts": {"national": _US_NATIONAL_DIGESTS["national"]}},
            None,
            "build_manifest.json code.check_parts must name exactly",
            id="manifest_leaves_out_a_part",
        ),
        pytest.param(
            "us_national",
            {
                "check_results": _check_results(
                    "us_national",
                    parts=("base", "pool", "release_check_preflight", "national"),
                ),
                "check_parts": dict(_US_NATIONAL_DIGESTS),
            },
            None,
            "check_results.json has no 'national_release' part",
            id="listed_part_missing",
        ),
        pytest.param(
            "us_national",
            {"check_parts": {**_US_NATIONAL_DIGESTS, "national": _digest(EARLIER)}},
            None,
            "build_manifest.json code.check_parts.national is not the "
            "run.policy_sha256 check_results.json records for part 'national'",
            id="part_digest_differs_from_its_file",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _set("check_results", "sha256", value=_digest("other"))},
            None,
            "verification_report.json check_results.sha256 is not the SHA-256 of "
            "check_results.json",
            id="check_results_digest_differs",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _set("check_results", "path", value="results.json")},
            None,
            "verification_report.json check_results.path must be 'check_results.json'",
            id="check_results_path_differs",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _change_first_data_file_digest},
            None,
            "verification_report.json data_files entry 'microcosm_us_2024.h5' "
            "sha256 is not the one release_manifest.json lists",
            id="data_file_digest_differs",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _add_data_file},
            None,
            "verification_report.json data_files entry 'other.h5' is not a file "
            "release_manifest.json lists",
            id="data_file_not_in_the_release",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _drop_data_file("microcosm_us_2024.h5")},
            None,
            "verification_report.json data_files must name 'microcosm_us_2024.h5'",
            id="dataset_left_out_of_data_files",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _drop_data_file("calibration_diagnostics.json")},
            None,
            "verification_report.json data_files must name "
            "'calibration_diagnostics.json'",
            id="diagnostics_left_out_of_data_files",
        ),
        pytest.param(
            "us_national",
            {"edit_report": _fail_the_build_group},
            None,
            "verification_report.json groups.build.verdict is 'failed'",
            id="build_verdict_failed",
        ),
        pytest.param(
            "us_national",
            {},
            lambda folder: (folder / "check_results.json").unlink(),
            "check_results.json is listed in release_manifest.json but is not in "
            "the release directory",
            id="check_results_file_missing",
        ),
        pytest.param(
            "us_national",
            {"edit_report": lambda report: report.pop("groups")},
            None,
            "verification_report.json is not a verification report",
            id="report_not_a_report",
        ),
        pytest.param(
            "us_national",
            {},
            lambda folder: _rename_artifact(folder, "check_results", "checks"),
            "release_manifest.json must list 'check_results.json' under "
            "'check_results'",
            id="listed_under_another_key",
        ),
    ],
)
def test_report_must_match_its_build(
    new_files_folder: Callable[..., Path],
    release: str,
    ship: dict,
    after: Callable[[Path], None] | None,
    expected: str,
) -> None:
    folder = new_files_folder(release)
    _ship_new_files(folder, release, **ship)
    if after is not None:
        after(folder)

    failures = _contract_failures(folder)
    assert any(expected in failure for failure in failures), failures


@pytest.mark.parametrize("release", ["us_national", "uk_national"])
def test_a_national_build_without_its_commit_is_refused_once(
    new_files_folder: Callable[..., Path], release: str
) -> None:
    """A national build manifest's commit is already required by the
    national contract (``_check_build_manifest``); the new files' check
    reports no second failure for the same missing commit."""

    folder = new_files_folder(release)
    _ship_new_files(folder, release, edit_build_manifest=_drop_the_commit)

    failures = _contract_failures(folder)
    commit_failures = [failure for failure in failures if "code.git_commit" in failure]
    assert len(commit_failures) == 1, failures


def test_a_national_annual_build_carries_its_base_build_s_new_files(
    national_build: Path,  # noqa: F811
    artifact_root: Path,  # noqa: F811
) -> None:
    """An annual build carries its base build's files unchanged, the two new
    files among them, which name the base build; the contract checks the
    copied report against the base build, not against the annual one."""

    _ship_new_files(national_build, "us_national")
    annual = annual_build_folder_of(national_build, artifact_root)
    assert (annual / "verification_report.json").is_file()

    assert validate_release_dir(annual, artifact_root=artifact_root) == []


def test_a_local_annual_build_carries_its_base_build_s_new_files(
    tmp_path: Path,
) -> None:
    """The local-annual release, likewise, for a local-area base build that
    ships the new files in place of ``gate_summary.json``."""

    local = local_build_folder(tmp_path)
    _leave_out_what_the_new_files_replace(local, "us_local")
    _ship_new_files(local, "us_local")
    assert not (local / "gate_summary.json").exists()
    annual = local_annual_build_folder_of(local, tmp_path)
    assert (annual / "verification_report.json").is_file()

    assert validate_release_dir(annual, artifact_root=tmp_path) == []


def _blocked(check_results: dict, name: str) -> dict:
    """``check_results`` with part ``name``'s one entry failed and blocking,
    so its enforcing run stopped at the part's stage."""

    (part,) = [part for part in check_results["parts"] if part["part"] == name]
    (stage,) = part["stages"]
    stage["status"] = "failed"
    (outcome,) = stage["outcomes"]
    outcome.update(status="failed", blocking=True, failures=["the entry failed"])
    part["stopped_at"] = stage["stage"]
    return check_results


def _unfinished(check_results: dict, name: str) -> dict:
    """``check_results`` with part ``name`` not finished."""

    (part,) = [part for part in check_results["parts"] if part["part"] == name]
    part["finished"] = False
    return check_results


#: The part of each release's own build that the report's verdict rests on.
_MAIN_PART = {
    "us_national": "national",
    "us_local": "local",
    "uk_national": "national",
    "uk_local": "national",
}


@pytest.mark.parametrize("release", list(FOLDER_BUILDERS))
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(
            _blocked,
            "verification_report.json groups.build.blocking",
            id="an_entry_blocks",
        ),
        pytest.param(
            _unfinished,
            "is not finished",
            id="a_part_is_unfinished",
        ),
    ],
)
def test_the_report_must_agree_with_the_check_results(
    new_files_folder: Callable[..., Path],
    release: str,
    change: Callable[[dict, str], dict],
    expected: str,
) -> None:
    """A report that says the build passed is refused when the check results
    beside it record a blocking entry, or a part that did not finish, outside
    the promotion parts."""

    folder = new_files_folder(release)
    check_results = change(_check_results(release), _MAIN_PART[release])
    _ship_new_files(folder, release, check_results=check_results)

    failures = _contract_failures(folder)
    assert any(expected in failure for failure in failures), failures


def _with_a_changed_record(
    new_files_folder: Callable[..., Path],
    release: str,
    change: Callable[[dict], None],
) -> Path:
    """A national folder ready for :func:`_ship_new_files`, whose
    certification record is changed by ``change``."""

    if release == "uk_national":
        return new_files_folder(release, change_record=change)
    folder = new_files_folder(release)

    def emptied_and_changed(record: dict) -> None:
        record.update(checks={})
        change(record)

    write_us_release_certification(folder, emptied_and_changed)
    return folder


@pytest.mark.parametrize(
    ("release", "change", "expected"),
    [
        pytest.param(
            "us_national",
            _set("dataset", "sha256", value="0" * 64),
            "dataset.sha256 must equal the release manifest's national dataset",
            id="us_national_dataset_digest",
        ),
        pytest.param(
            "us_national",
            _set("dataset", "filename", value="another.h5"),
            "dataset.filename must name",
            id="us_national_dataset_file_name",
        ),
        pytest.param(
            "uk_national",
            _set("dataset", "sha256", value="0" * 64),
            "dataset.sha256 must equal the release manifest's national dataset",
            id="uk_national_dataset_digest",
        ),
        pytest.param(
            "uk_national",
            _set("dataset", "filename", value="another.h5"),
            "dataset.filename must name",
            id="uk_national_dataset_file_name",
        ),
        pytest.param(
            "uk_national",
            _set("uk", "diagnostics_sha256", value="0" * 64),
            "uk.diagnostics_sha256 does not match the release's "
            "calibration_diagnostics.json bytes",
            id="uk_national_diagnostics_digest",
        ),
    ],
)
def test_the_record_must_still_describe_the_shipped_files(
    new_files_folder: Callable[..., Path],
    release: str,
    change: Callable[[dict], None],
    expected: str,
) -> None:
    """With the new files, the certification record still supplies the tier,
    the overrides and the comparison, so its dataset digest and file name,
    and the UK diagnostics digest, must still describe the files the folder
    ships (Vahid's review of PolicyEngine/microcosm#2394)."""

    folder = _with_a_changed_record(new_files_folder, release, change)
    _ship_new_files(folder, release)

    failures = _contract_failures(folder)
    assert any(expected in failure for failure in failures), failures


def _change_the_copied_check_results(annual: Path) -> None:
    """Give the annual folder's ``check_results.json`` other bytes, listed with
    their own SHA-256, so it is no longer the file the copied report covers."""

    path = annual / "check_results.json"
    path.write_bytes(path.read_bytes() + b"\n")
    manifest_path = annual / "release_manifest.json"
    manifest = _read_json(manifest_path)
    manifest["artifacts"]["check_results"]["sha256"] = _file_digest(path)
    _write_json(manifest_path, manifest)
    _refresh_ledger(annual)


@pytest.mark.parametrize(
    ("ship", "after", "expected"),
    [
        pytest.param(
            {"edit_report": _fail_the_build_group},
            None,
            "verification_report.json groups.build.verdict is 'failed'",
            id="base_build_failed",
        ),
        pytest.param(
            {"edit_report": _set("build", value="another-build")},
            None,
            "verification_report.json build 'another-build' is not the base build",
            id="another_base_build",
        ),
        pytest.param(
            {"edit_report": _set("release", value=US_LOCAL_RELEASE_ID)},
            None,
            f"verification_report.json release {US_LOCAL_RELEASE_ID!r} is not "
            "'microcosm-us-2024-national'",
            id="another_base_release",
        ),
        pytest.param(
            {},
            _change_the_copied_check_results,
            "verification_report.json check_results.sha256 is not the SHA-256",
            id="check_results_changed",
        ),
        pytest.param(
            {"listed": ("check_results",)},
            None,
            "lists 'check_results.json' without 'verification_report.json'",
            id="report_not_listed",
        ),
        pytest.param(
            {"check_results": _blocked(_check_results("us_national"), "national")},
            None,
            "verification_report.json groups.build.blocking",
            id="an_entry_of_the_base_blocks",
        ),
    ],
)
def test_an_annual_build_s_copied_report_must_show_its_base_build_passed(
    national_build: Path,  # noqa: F811
    artifact_root: Path,  # noqa: F811
    ship: dict,
    after: Callable[[Path], None] | None,
    expected: str,
) -> None:
    """An annual build may be assembled from a base folder that was never
    uploaded, so its copy of the base's report must still name the base
    build, cover the check results beside it, and record that the base's
    build group passed."""

    _ship_new_files(national_build, "us_national", **ship)
    annual = annual_build_folder_of(national_build, artifact_root)
    if after is not None:
        after(annual)

    with pytest.raises(ReleaseContractError) as refusal:
        validate_release_dir(annual, artifact_root=artifact_root)
    assert any(expected in failure for failure in refusal.value.failures), (
        refusal.value.failures
    )


def test_a_local_annual_build_of_a_failed_base_build_is_refused(
    tmp_path: Path,
) -> None:
    """The local-annual release, likewise: a base whose report failed, and
    which ships no ``gate_summary.json``, gives no passing annual build."""

    local = local_build_folder(tmp_path)
    _leave_out_what_the_new_files_replace(local, "us_local")
    _ship_new_files(local, "us_local", edit_report=_fail_the_build_group)
    annual = local_annual_build_folder_of(local, tmp_path)

    with pytest.raises(ReleaseContractError) as refusal:
        validate_release_dir(annual, artifact_root=tmp_path)
    assert any(
        "verification_report.json groups.build.verdict is 'failed'" in failure
        for failure in refusal.value.failures
    ), refusal.value.failures


def _rename_artifact(folder: Path, key: str, new_key: str) -> None:
    manifest_path = folder / "release_manifest.json"
    manifest = _read_json(manifest_path)
    manifest["artifacts"][new_key] = manifest["artifacts"].pop(key)
    if "role" in manifest["artifacts"][new_key]:
        manifest["artifacts"][new_key]["role"] = new_key
    _write_json(manifest_path, manifest)


def test_a_release_the_contract_names_no_parts_for_refuses_the_new_files(
    tmp_path: Path,
) -> None:
    """A release outside the contract's list of each release's parts can't
    ship the new files: the contract doesn't know which parts its build
    manifest names."""

    exact_k = _NATIONAL_CONTRACT_TESTS.UK_EXACT_K_RELEASE_ID
    folder = _NATIONAL_CONTRACT_TESTS._write_uk_release_dir(
        tmp_path, exact_k, tier="frs"
    )
    assert _contract_failures(folder) == []
    _ship_new_files(folder, "uk_national")

    failures = _contract_failures(folder)
    assert any(
        f"the contract names no check parts for {exact_k!r}" in failure
        for failure in failures
    ), failures


@pytest.mark.parametrize(
    ("release", "options"),
    [
        pytest.param("us_national", {"base": {"commit": EARLIER}}, id="us_base"),
        pytest.param("us_national", {"pool": {"commit": EARLIER}}, id="us_pool"),
        pytest.param(
            "uk_local",
            {
                part: {"commit": EARLIER}
                for part in ("calibration", "national", "local", "local_diagnostic")
            },
            id="uk_local_build_parts",
        ),
    ],
)
def test_a_part_from_an_earlier_commit(
    new_files_folder: Callable[..., Path], release: str, options: dict
) -> None:
    """A part another run made at an earlier commit, or a UK local-area build
    part that ran before a later assembler, is accepted: only the build
    manifest's copy of a part's digest is compared with the part."""

    folder = new_files_folder(release)
    check_results = _check_results(release, options=options)
    _ship_new_files(folder, release, check_results=check_results)

    digests = {part["checks_file"]["sha256"] for part in check_results["parts"]}
    assert len(digests) == 2
    assert _contract_failures(folder) == []


def _move_the_calibration_part(record: dict) -> None:
    record["uk"]["parts"]["calibration_seam"]["policy_sha256"] = _digest(LATER)


@pytest.mark.parametrize(
    ("change_record", "expected"),
    [
        pytest.param(None, None, id="only_other_parts_changed"),
        pytest.param(
            _move_the_calibration_part,
            "uk.parts.calibration_seam.policy_sha256 does not match the committed "
            "spec's scoped manifest digest",
            id="calibration_part_changed",
        ),
    ],
)
def test_uk_national_certified_at_a_later_commit(
    new_files_folder: Callable[..., Path],
    change_record: Callable[[dict], None] | None,
    expected: str | None,
) -> None:
    """The certifier ran at a later commit than the build. The build is
    accepted when the UK check file changed only outside its household base
    and calibration parts, and refused when the calibration part's entries
    changed, by the record's part digests the contract pins, as today."""

    folder = new_files_folder("uk_national", change_record=change_record)
    check_results = _check_results(
        "uk_national", options={"national_release": {"commit": LATER}}
    )
    _ship_new_files(folder, "uk_national", check_results=check_results)

    failures = _contract_failures(folder)
    if expected is None:
        assert failures == []
    else:
        assert any(expected in failure for failure in failures), failures


def _uk_record_tier_evidence(record: dict) -> None:
    record["tier"] = "evidence"


_UK_NATIONAL_PARTS_NOT_CANDIDATES = {
    "calibration": {"release_candidate": False},
    "national_feed": {"release_candidate": False},
}


@pytest.mark.parametrize(
    ("release", "options", "change_record", "edit_report", "expected"),
    [
        pytest.param(
            "uk_national",
            _UK_NATIONAL_PARTS_NOT_CANDIDATES,
            None,
            None,
            None,
            id="uk_national_calibration_part_not_a_candidate",
        ),
        pytest.param(
            "uk_national",
            _UK_NATIONAL_PARTS_NOT_CANDIDATES,
            _uk_record_tier_evidence,
            None,
            "tier",
            id="uk_national_record_tier_evidence",
        ),
        pytest.param(
            "us_national",
            {"pool": {"release_candidate": False}},
            None,
            None,
            None,
            id="us_national_pool_part_not_a_candidate",
        ),
        pytest.param(
            "uk_national",
            {},
            None,
            _set("release_candidate", value=False),
            None,
            id="report_flag_false",
        ),
    ],
)
def test_release_candidacy_is_required_as_today(
    new_files_folder: Callable[..., Path],
    release: str,
    options: dict,
    change_record: Callable[[dict], None] | None,
    edit_report: Callable[[dict], None] | None,
    expected: str | None,
) -> None:
    """The certification record's tier requires release candidacy, as today;
    a part that never runs as a release candidate, and the report's
    ``release_candidate``, refuse nothing."""

    folder = (
        new_files_folder(release)
        if change_record is None
        else new_files_folder(release, change_record=change_record)
    )
    _ship_new_files(
        folder,
        release,
        check_results=_check_results(release, options=options),
        edit_report=edit_report,
    )

    failures = _contract_failures(folder)
    if expected is None:
        assert failures == []
    else:
        assert any(expected in failure for failure in failures), failures


#: A failure naming the build group's mode.
MODE_FAILURE = "verification_report.json groups.build.mode"


@pytest.mark.parametrize(
    ("release", "part_modes", "reports"),
    [
        pytest.param("us_national", {}, [("enforce", "accepted")], id="enforce"),
        pytest.param(
            "us_national", {"pool": "report"}, [("report", "accepted")], id="report"
        ),
        pytest.param(
            "us_national",
            {"pool": "report", "release_check_preflight": "skip"},
            [("skip", "refused_for_its_verdict"), ("report", "refused_for_its_mode")],
            id="skip",
        ),
        pytest.param(
            "us_national",
            {"pool": "report"},
            [("enforce", "refused_for_its_mode")],
            id="stricter_than_a_part",
        ),
        pytest.param(
            "uk_national",
            {"national_feed": "report"},
            [("report", "accepted"), ("enforce", "refused_for_its_mode")],
            id="uk_national_feed_in_report",
        ),
    ],
)
def test_build_group_mode_is_the_least_strict_part_mode(
    new_files_folder: Callable[..., Path],
    release: str,
    part_modes: dict[str, str],
    reports: list[tuple[str, str]],
) -> None:
    """The report's build group runs in the least strict mode of the parts,
    whether they ran in the release's own runs or in others."""

    options = {part: {"mode": mode} for part, mode in part_modes.items()}
    for build_mode, outcome in reports:
        folder = new_files_folder(release, where=build_mode)
        _ship_new_files(
            folder,
            release,
            check_results=_check_results(release, options=options),
            build_mode=build_mode,
        )

        failures = _contract_failures(folder)
        mode_failures = [failure for failure in failures if MODE_FAILURE in failure]
        if outcome == "accepted":
            assert failures == [], build_mode
        elif outcome == "refused_for_its_mode":
            assert mode_failures, (build_mode, failures)
        else:
            assert not mode_failures, (build_mode, failures)
            assert any(
                "verification_report.json groups.build.verdict" in failure
                for failure in failures
            ), (build_mode, failures)


def test_build_group_mode_leaves_out_promotion_parts(
    new_files_folder: Callable[..., Path],
) -> None:
    """A promotion part, which runs in its own mode when a build is promoted,
    doesn't count toward the build group's mode; a file of promotion parts
    alone is a named failure."""

    folder = new_files_folder("us_national")
    names = OTHER_RUN_PARTS["us_national"] + MANIFEST_PARTS["us_national"]
    _ship_new_files(
        folder,
        "us_national",
        check_results=_check_results(
            "us_national",
            parts=(*names, "national_promotion"),
            options={"national_promotion": {"mode": "report"}},
        ),
        build_mode="enforce",
    )
    assert _contract_failures(folder) == []

    promotion_only = new_files_folder("us_national", where="promotion-only")
    _ship_new_files(
        promotion_only,
        "us_national",
        check_results=_check_results("us_national", parts=("national_promotion",)),
        build_mode="enforce",
    )
    failures = _contract_failures(promotion_only)
    assert any(
        MODE_FAILURE in failure and "only promotion parts" in failure
        for failure in failures
    ), failures


@pytest.mark.parametrize(
    ("listed", "missing"),
    [
        pytest.param(("check_results",), "verification_report.json", id="report"),
        pytest.param(("verification_report",), "check_results.json", id="results"),
    ],
)
def test_check_results_and_report_are_listed_together(
    new_files_folder: Callable[..., Path], listed: tuple[str, ...], missing: str
) -> None:
    folder = new_files_folder("us_national")
    _ship_new_files(folder, "us_national", listed=listed)

    failures = _contract_failures(folder)
    assert any(f"without {missing!r}" in failure for failure in failures), failures
