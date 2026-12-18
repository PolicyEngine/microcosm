"""The narrow gates loader and the per-country resource helper (#1585 item 11).

A build tool that needs only its gate policy reads ``<cc>/checks.json`` through
``load_gates_manifest``, without the full country-spec load; bindings read the
registers their declared parameters name through ``country_resource``.
"""

from __future__ import annotations

import json
import shutil
from importlib.resources import files
from pathlib import Path

import pytest

from microcosm.build.country_spec import (
    GatesManifest,
    country_resource,
    load_country_spec,
    load_gates_manifest,
)


def _package_copy(tmp_path: Path, country: str) -> Path:
    root = tmp_path / country
    shutil.copytree(Path(str(files("microcosm.build").joinpath(country))), root)
    return root


@pytest.mark.parametrize("country", ["uk", "be", "am", "ca", "nz"])
def test_the_narrow_loader_returns_the_full_loaders_manifest(country) -> None:
    assert load_gates_manifest(country) == load_country_spec(country).gates


def test_the_narrow_loader_reads_no_other_resource(tmp_path) -> None:
    root = _package_copy(tmp_path, "be")
    (root / "undeclared.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not declared"):
        load_country_spec(root)
    assert load_gates_manifest(root) == load_country_spec("be").gates


def test_the_narrow_loader_refuses_what_the_full_loader_refuses(tmp_path) -> None:
    # A package that declares no checks.json row; the loader never falls back.
    undeclared = _package_copy(tmp_path / "undeclared", "be")
    package = json.loads(
        (undeclared / "country_package.json").read_text(encoding="utf-8")
    )
    package["resources"] = [
        row for row in package["resources"] if row["path"] != "checks.json"
    ]
    (undeclared / "country_package.json").write_text(
        json.dumps(package), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no legacy_json checks.json"):
        load_gates_manifest(undeclared)
    root = _package_copy(tmp_path, "be")
    gates = json.loads((root / "checks.json").read_text(encoding="utf-8"))
    gates["stages"] = [{"name": "exported"}]
    (root / "checks.json").write_text(json.dumps(gates), encoding="utf-8")
    with pytest.raises(ValueError, match="stage name 'exported' must be part.step"):
        load_gates_manifest(root)
    (root / "checks.json").unlink()
    with pytest.raises(FileNotFoundError, match="checks.json"):
        load_gates_manifest(root)


def test_country_resource_is_the_packaged_file() -> None:
    assert (
        country_resource("uk", "checks.json").read_text()
        == files("microcosm.build.uk").joinpath("checks.json").read_text()
    )
    for country in ("UK", "u.k", "", "uk/x"):
        with pytest.raises(ValueError, match="country code"):
            country_resource(country, "checks.json")


def test_the_narrow_loader_keeps_each_resource_check(tmp_path) -> None:
    # Review of #1609: one case for each check the full loader also runs.
    misplaced = tmp_path / "misplaced" / "xx"
    shutil.copytree(Path(str(files("microcosm.build").joinpath("be"))), misplaced)
    with pytest.raises(
        ValueError, match="declares country 'be' but lives in directory 'xx'"
    ):
        load_gates_manifest(misplaced)

    retyped = _package_copy(tmp_path / "retyped", "be")
    package = json.loads((retyped / "country_package.json").read_text(encoding="utf-8"))
    (row,) = [row for row in package["resources"] if row["path"] == "checks.json"]
    row.update(kind="battery", schema_id="battery.schema.json")
    (retyped / "country_package.json").write_text(json.dumps(package), encoding="utf-8")
    with pytest.raises(ValueError, match="no legacy_json checks.json"):
        load_gates_manifest(retyped)

    outside = _package_copy(tmp_path / "outside", "be")
    elsewhere = tmp_path / "gates_elsewhere.json"
    shutil.move(outside / "checks.json", elsewhere)
    (outside / "checks.json").symlink_to(elsewhere)
    with pytest.raises(ValueError, match="resolves outside the country package"):
        load_gates_manifest(outside)

    directory = _package_copy(tmp_path / "directory", "be")
    (directory / "checks.json").unlink()
    (directory / "checks.json").mkdir()
    with pytest.raises(ValueError, match="is not a file"):
        load_gates_manifest(directory)


# ---------------------------------------------------------------------------
# One check file per country (1.1 · 4): ``checks.json``, its stages and parts
# ---------------------------------------------------------------------------

_COUNTRIES = ("us", "uk", "nz", "be", "am", "ca")


def _check_file() -> dict:
    """A small check file in the form ``checks.json`` declares."""

    return {
        "version": 1,
        "country": "xx",
        "policy": "Fixture check policy.",
        "stages": [
            {"name": "build.assembled"},
            {"name": "build.end"},
            {"name": "release.end"},
        ],
        "checks": [
            {
                "id": "xx_build_support",
                "check": "support",
                "stage": "build.assembled",
                "criticality": "release_blocking",
            },
            {
                "id": "xx_release_target_fit",
                "check": "target_fit",
                "stage": "release.end",
                "criticality": "release_blocking",
            },
            {
                "id": "xx_build_weight_ratio",
                "check": "weight_ratio",
                "stage": "build.end",
                "criticality": "diagnostic",
            },
        ],
    }


@pytest.mark.parametrize("country", _COUNTRIES)
def test_each_country_declares_one_checks_json_and_no_gates_json(country) -> None:
    root = Path(str(files("microcosm.build").joinpath(country)))
    package = json.loads((root / "country_package.json").read_text(encoding="utf-8"))
    declared = [row["path"] for row in package["resources"]]
    assert (root / "checks.json").is_file()
    assert not (root / "gates.json").exists()
    assert "checks.json" in declared and "gates.json" not in declared


def test_the_parser_reads_stages_checks_and_parts() -> None:
    gates = GatesManifest.from_mapping(_check_file(), country="xx")
    assert gates.phases == ("build.assembled", "build.end", "release.end")
    assert gates.parts == ("build", "release")
    assert [(entry.id, entry.gate, entry.phase) for entry in gates.gates] == [
        ("xx_build_support", "support", "build.assembled"),
        ("xx_release_target_fit", "target_fit", "release.end"),
        ("xx_build_weight_ratio", "weight_ratio", "build.end"),
    ]


def test_the_parser_accepts_a_stage_without_checks() -> None:
    raw = _check_file()
    raw["stages"].append({"name": "release.finalize"})
    assert GatesManifest.from_mapping(raw).phases[-1] == "release.finalize"


def _old_header_phases(raw: dict) -> None:
    raw["phases"] = [stage["name"] for stage in raw.pop("stages")]


def _old_header_gates(raw: dict) -> None:
    raw["gates"] = raw.pop("checks")


def _old_entry_phase(raw: dict) -> None:
    raw["checks"][0]["phase"] = raw["checks"][0].pop("stage")


def _old_entry_gate(raw: dict) -> None:
    raw["checks"][0]["gate"] = raw["checks"][0].pop("check")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_old_header_phases, "stages must be a non-empty list"),
        (_old_header_gates, "checks must be a non-empty list"),
        (_old_entry_phase, r"unknown keys \['phase'\]"),
        (_old_entry_gate, r"unknown keys \['gate'\]"),
    ],
    ids=["phases", "gates", "phase", "gate"],
)
def test_the_parser_refuses_the_old_keys(change, message) -> None:
    raw = _check_file()
    change(raw)
    with pytest.raises(ValueError, match=message):
        GatesManifest.from_mapping(raw)


@pytest.mark.parametrize(
    "name",
    [
        "end",
        "build.end.again",
        "Build.end",
        "build.End",
        "1build.end",
        "build.1end",
        "build.",
        ".end",
        "build-x.end",
        " build.end",
        "build.end ",
        "",
    ],
)
def test_the_parser_refuses_a_malformed_stage_name(name) -> None:
    raw = _check_file()
    raw["stages"].append({"name": name})
    with pytest.raises(ValueError, match="part.step"):
        GatesManifest.from_mapping(raw)


@pytest.mark.parametrize(
    "stage",
    ["build.later", {"name": "build.later", "decided_by": "tool"}, {}, ["build.later"]],
    ids=["string", "extra_key", "no_name", "list"],
)
def test_the_parser_refuses_a_stage_that_is_not_one_name(stage) -> None:
    raw = _check_file()
    raw["stages"].append(stage)
    with pytest.raises(ValueError, match="stages entry"):
        GatesManifest.from_mapping(raw)


def test_the_parser_refuses_a_repeated_stage() -> None:
    raw = _check_file()
    raw["stages"].append({"name": "build.end"})
    with pytest.raises(ValueError, match=r"duplicate stage\(s\) \['build.end'\]"):
        GatesManifest.from_mapping(raw)


def test_the_parser_refuses_a_check_naming_an_undeclared_stage() -> None:
    raw = _check_file()
    raw["checks"][1]["stage"] = "release.preflight"
    with pytest.raises(ValueError, match="not in the declared stages"):
        GatesManifest.from_mapping(raw)


@pytest.mark.parametrize("old_key", ["phases", "gates"])
def test_the_parser_refuses_an_old_header_key_beside_the_new_ones(old_key) -> None:
    # Review round 1: a leftover old key would otherwise load and be ignored.
    raw = _check_file()
    raw[old_key] = []
    with pytest.raises(ValueError, match=rf"unknown keys \['{old_key}'\]"):
        GatesManifest.from_mapping(raw)


def test_both_loaders_refuse_a_package_declaring_the_old_check_file(
    tmp_path,
) -> None:
    # Review round 1: a package naming gates.json must fail, not load with no
    # checks while its checks.json row is missing.
    root = _package_copy(tmp_path, "be")
    (root / "checks.json").rename(root / "gates.json")
    package_path = root / "country_package.json"
    package = json.loads(package_path.read_text(encoding="utf-8"))
    for row in package["resources"]:
        if row["path"] == "checks.json":
            row["path"] = "gates.json"
    package_path.write_text(json.dumps(package), encoding="utf-8")
    for loader in (load_country_spec, load_gates_manifest):
        with pytest.raises(ValueError, match="gates.json.*renamed checks.json"):
            loader(root)


def test_no_packaged_check_file_declares_size_dependent_entries() -> None:
    # Tracker task 1.1 · 1 adds the key and declares no entry with it, so no
    # build's result changes; the national release tool's entries declare it
    # in their own change.
    declaring = {
        country: [
            entry.id
            for entry in load_gates_manifest(country).gates
            if entry.size_dependent is not None
        ]
        for country in _COUNTRIES
    }
    assert declaring == {country: [] for country in _COUNTRIES}
