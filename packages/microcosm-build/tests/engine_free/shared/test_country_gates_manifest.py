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
    gates["phases"] = ["exported"]
    (root / "checks.json").write_text(json.dumps(gates), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown phase"):
        load_gates_manifest(root)
    (root / "checks.json").unlink()
    with pytest.raises(FileNotFoundError, match="checks.json"):
        load_gates_manifest(root)


def test_a_package_that_still_declares_gates_json_is_refused(tmp_path) -> None:
    """Tracker task 7b · 10 renamed the check file checks.json. A package
    still declaring gates.json is refused by both loaders, with the new name,
    rather than loaded as a package with no checks."""
    root = _package_copy(tmp_path, "be")
    package = json.loads((root / "country_package.json").read_text(encoding="utf-8"))
    (row,) = [row for row in package["resources"] if row["path"] == "checks.json"]
    row["path"] = "gates.json"
    (root / "checks.json").rename(root / "gates.json")
    (root / "country_package.json").write_text(json.dumps(package), encoding="utf-8")
    for loader in (load_gates_manifest, load_country_spec):
        with pytest.raises(
            ValueError, match="declares gates.json; the check file is checks.json"
        ):
            loader(root)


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
