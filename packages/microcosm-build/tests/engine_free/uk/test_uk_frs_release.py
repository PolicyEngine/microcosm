from __future__ import annotations

import copy
import json
from importlib.resources import files

import pytest

from microcosm.build.source_manifest import SourceManifest, SourceStageSpec
from microcosm.build.uk_runtime import frs_spine
from microcosm.build.uk_runtime.frs_release import (
    load_uk_frs_release,
    load_uk_frs_releases,
    resolve_uk_year_rule,
    uk_frs_anchor_vintage,
    uk_frs_vintage_for_survey_year,
)
from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract

_ANCHOR = 2  # the anchor's position in the registry's list, oldest first


def _source_manifest() -> SourceManifest:
    raw = json.loads(
        files("microcosm.build.uk").joinpath("source_stages.json").read_text()
    )
    return SourceManifest.from_mapping(raw)


def _registry() -> dict:
    return json.loads(
        files("microcosm.build.uk").joinpath("frs_release.json").read_text()
    )


@pytest.fixture
def reload_with(monkeypatch):
    def _reload(mutated: dict) -> None:
        load_uk_frs_release.cache_clear()
        payload = json.dumps(mutated)

        class _FakePath:
            def read_text(self, *args, **kwargs):
                return payload

        monkeypatch.setattr(
            "microcosm.build.uk_runtime.frs_release._release_path",
            lambda: _FakePath(),
        )

    yield _reload
    monkeypatch.undo()
    load_uk_frs_release.cache_clear()


def test_uk_frs_release_loads_and_controls_runtime_period() -> None:
    release = load_uk_frs_release()

    assert release.country == "uk"
    assert release.name == "frs_2024_25"
    assert release.survey_year == 2024
    assert release.base_year == 2024
    assert release.calibration_year == 2025
    assert frs_spine.TIME_PERIOD == release.time_period == str(release.base_year)
    assert release.vintage == "2024_25"
    assert release.ukds_study_number == 9563
    assert release.doi == "10.5255/UKDA-SN-9563-1"


def test_the_registry_pins_three_vintages_and_names_the_anchor() -> None:
    releases = load_uk_frs_releases()

    assert list(releases) == ["2022_23", "2023_24", "2024_25"]
    assert uk_frs_anchor_vintage() == "2024_25"
    assert load_uk_frs_release() is releases["2024_25"]
    assert [release.survey_year for release in releases.values()] == [
        2022,
        2023,
        2024,
    ]
    assert {
        vintage: (release.ukds_study_number, release.doi)
        for vintage, release in releases.items()
    } == {
        "2022_23": (9252, "10.5255/UKDA-SN-9252-3"),
        "2023_24": (9367, "10.5255/UKDA-SN-9367-2"),
        "2024_25": (9563, "10.5255/UKDA-SN-9563-1"),
    }
    # The build's years belong to the build, so every vintage carries them.
    assert {
        (release.base_year, release.calibration_year, release.time_period)
        for release in releases.values()
    } == {(2024, 2025, "2024")}
    assert uk_frs_vintage_for_survey_year(2023) == "2023_24"
    with pytest.raises(ValueError, match="survey year 2021"):
        uk_frs_vintage_for_survey_year(2021)
    with pytest.raises(ValueError, match="No pinned UK FRS vintage '2021_22'"):
        load_uk_frs_release("2021_22")


def test_each_older_vintage_is_the_unchanged_ukds_download() -> None:
    for release in load_uk_frs_releases().values():
        # The UKDS file name carries the zip's own sha256.
        assert (
            release.ukds_tab_zip["sha256"].upper() in release.ukds_tab_zip["filename"]
        )
        assert release.acquisition["zip_sha256"] == release.ukds_tab_zip["sha256"]


def test_uk_year_rules_resolve_from_release() -> None:
    assert resolve_uk_year_rule("survey_year") == 2024
    assert resolve_uk_year_rule("calibration_year") == 2025
    assert (
        resolve_uk_year_rule("survey_year", release=load_uk_frs_release("2022_23"))
        == 2022
    )
    with pytest.raises(ValueError, match="Unknown UK year_rule"):
        resolve_uk_year_rule("base_year")


def test_release_lockstep_with_source_manifest_and_take_up_contract() -> None:
    releases = load_uk_frs_releases()
    manifest = _source_manifest()

    for stage in manifest.stages:
        for artifact in stage.artifacts:
            if artifact.get("role") != "frs_table":
                continue
            release = releases[artifact["vintage"]]
            assert artifact["ukds_study_number"] == release.ukds_study_number
            assert artifact["doi"] == release.doi
            assert artifact["tax_year_start"] == release.survey_year
    assert load_uk_take_up_contract().build_year == load_uk_frs_release().base_year
    assert "SN 9563" in manifest.stage_map()["frs_spine"].source


def test_every_frs_stage_declares_each_table_once_per_vintage() -> None:
    manifest = _source_manifest()
    readers = {
        stage.stage: stage
        for stage in manifest.stages
        if any(artifact.get("role") == "frs_table" for artifact in stage.artifacts)
    }

    assert len(readers) == 8
    for stage in readers.values():
        tables = {
            artifact["table"]
            for artifact in stage.artifacts
            if artifact.get("role") == "frs_table"
        }
        for vintage in load_uk_frs_releases():
            by_table = frs_spine.frs_tab_artifacts(
                stage, tables=tables, vintage=vintage
            )
            assert set(by_table) == tables
            # An older vintage's tabs are its administrative-data tables.
            suffix = ".tab" if vintage == uk_frs_anchor_vintage() else "_v2.tab"
            assert {artifact["locator"] for artifact in by_table.values()} == {
                f"{table}{suffix}" for table in tables
            }
        with pytest.raises(ValueError, match="name the vintage to read"):
            frs_spine.frs_tab_artifacts(stage, tables=tables)


def _stage(artifacts: list[dict]) -> SourceStageSpec:
    return SourceStageSpec.from_mapping(
        {
            "stage": "frs_example",
            "survey": "Family Resources Survey",
            "source": "test",
            "grain": "person",
            "artifacts": artifacts,
            "operations": [],
            "outputs": [],
        }
    )


def _tab(table: str, vintage: str) -> dict:
    return {
        "role": "frs_table",
        "table": table,
        "kind": "licensed_microdata",
        "format": "tab",
        "vintage": vintage,
        "locator": f"{table}.tab",
        "sha256": "0" * 64,
        "size_bytes": 1,
        "runtime_sha256_required": True,
    }


def test_the_tab_selector_refuses_ambiguity_gaps_and_strays() -> None:
    one = _stage([_tab("adult", "synthetic"), _tab("child", "synthetic")])
    assert set(frs_spine.frs_tab_artifacts(one, tables=("adult", "child"))) == {
        "adult",
        "child",
    }
    with pytest.raises(
        ValueError, match=r"declares no synthetic FRS tab for \['job'\]"
    ):
        frs_spine.frs_tab_artifacts(one, tables=("adult", "child", "job"))
    with pytest.raises(ValueError, match=r"unknown synthetic FRS tab\(s\) \['child'\]"):
        frs_spine.frs_tab_artifacts(one, tables=("adult",))
    twice = _stage([_tab("adult", "2024_25"), _tab("adult", "2024_25")])
    with pytest.raises(ValueError, match="twice"):
        frs_spine.frs_tab_artifacts(twice, tables=("adult",), vintage="2024_25")


def test_release_validation_refuses_bad_years_and_hashes(reload_with) -> None:
    raw = _registry()

    mutated = copy.deepcopy(raw)
    mutated["build"]["time_period"] = "2023"
    reload_with(mutated)
    with pytest.raises(ValueError, match="time_period"):
        load_uk_frs_release()

    mutated = copy.deepcopy(raw)
    mutated["releases"][_ANCHOR]["ukds_tab_zip"]["sha256"] = "ABC"
    reload_with(mutated)
    with pytest.raises(ValueError, match="lowercase hex"):
        load_uk_frs_release()

    mutated = copy.deepcopy(raw)
    mutated["releases"][_ANCHOR]["vintage"] = "2023_24"
    reload_with(mutated)
    with pytest.raises(ValueError, match="survey_year"):
        load_uk_frs_release()

    mutated = copy.deepcopy(raw)
    mutated["build"]["anchor_vintage"] = "2025_26"
    reload_with(mutated)
    with pytest.raises(ValueError, match="not a pinned vintage"):
        load_uk_frs_release()

    mutated = copy.deepcopy(raw)
    mutated["releases"] = list(reversed(mutated["releases"]))
    reload_with(mutated)
    with pytest.raises(ValueError, match="oldest first"):
        load_uk_frs_release()

    mutated = copy.deepcopy(raw)
    mutated["version"] = 1
    reload_with(mutated)
    with pytest.raises(ValueError, match="version 2"):
        load_uk_frs_release()
