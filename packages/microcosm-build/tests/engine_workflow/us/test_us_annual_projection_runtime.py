"""Annual acceptance supplies actual earlier H5 inputs to each batch engine."""

from __future__ import annotations

from dataclasses import replace
from importlib import metadata

import numpy as np
import pytest

from test_support.microcosm_build.us_annual_local import (
    default_households,
    local_frame,
    write_local_base,
)
from tools import us_annual_projection_runtime as runtime
from tools import us_household_measures as measures
from tools.us_annual_projection_acceptance import native_year


def _installed_versions():
    return {
        name: metadata.version(name)
        for name in ("policyengine-us", "policyengine-core")
    }


def test_annual_inputs_reach_every_household_batch(tmp_path, monkeypatch):
    import policyengine_us

    paths = {}
    households = default_households()[:3]
    for year in (2024, 2026, 2027):
        annual = [
            replace(household, weight=household.weight + year)
            for household in households
        ]
        frame = local_frame(annual).with_columns(
            "person", employment_income_before_lsr=np.arange(4, dtype=float) + year * 10
        )
        paths[year] = write_local_base(tmp_path / f"{year}.h5", frame, period=year)

        assert native_year(paths[year]) == year

    simulate = policyengine_us.Microsimulation
    observed = []

    def check_inputs(*, dataset, **kwargs):
        assert dataset.years == [2024, 2025, 2026, 2027]
        simulation = simulate(dataset=dataset, **kwargs)
        ids = np.asarray(simulation.calculate("household_id", 2027)).astype(int)
        people = np.asarray(simulation.calculate("person_id", 2027)).astype(int)
        observed.extend(ids)
        for year in paths:
            np.testing.assert_array_equal(
                np.asarray(simulation.calculate("employment_income_before_lsr", year)),
                people - 1 + year * 10,
            )
            np.testing.assert_array_equal(
                np.asarray(simulation.calculate("household_weight", year)),
                [households[i - 1].weight + year for i in ids],
            )
        return simulation

    monkeypatch.setattr(policyengine_us, "Microsimulation", check_inputs)
    evidence = {}
    runtime.check_runtime(
        paths, 2027, _installed_versions(), evidence, batch_households=2
    )
    assert observed == [1, 2, 3]
    assert evidence["input_years"] == [2024, 2026, 2027]
    assert evidence["engine_extended_years"] == [2025]
    assert evidence["household_measures"]["status"] == "not_run"
    assert len(evidence["batch_seconds"]) == evidence["batches"] == 2
    assert evidence["finite_households"] == {
        name: 3
        for name in (
            *measures.EARNINGS_VARIABLES,
            *measures.COMPONENT_VARIABLES,
            "household_net_income",
        )
    }


def test_misaligned_base_cannot_supply_the_2025_extension(tmp_path):
    paths = {
        year: write_local_base(
            tmp_path / f"{year}.h5", local_frame(default_households()[:n]), period=year
        )
        for year, n in [(2024, 2), (2026, 3)]
    }
    with pytest.raises(ValueError, match="2024 person inputs are not aligned"):
        runtime.check_runtime(paths, 2026, _installed_versions(), {})


def test_runner_scores_base_and_projections_on_installed_engine(tmp_path, monkeypatch):
    from test_support.microcosm_build.annual_acceptance import (
        acceptance_inputs,
        signed_uprating,
    )
    from test_support.microcosm_data.local_annual import read_json, write_json
    from tools import us_annual_projection_acceptance as runner

    # The installed model scales pay, never an age or a survey vintage.
    pay = {"employment_income_before_lsr", "self_employment_income_before_lsr"}
    columns = {"person": [*sorted(pay), "age", "source_year", "person_id"]}
    model = runner._model_uprating(columns, 2024, 2026)
    assert set(model["column_series"]) == pay
    # Both follow national totals, so neither may be grown as an index.
    assert set(model["column_series"].values()) == set(model["totals"])
    assert not model["indices"]

    # The synthetic builder uses its own uprating map and placeholder versions.
    # Give the runner that map, and the local release and its candidate the
    # versions being exercised here. No runtime mocks.
    monkeypatch.setattr(runner.aging, "uprating_series", signed_uprating)
    files = acceptance_inputs(tmp_path, monkeypatch)
    release_path = files["base"] / "release_manifest.json"
    manifest_path = files["candidate"] / "annual_manifest.json"
    release = read_json(release_path)
    manifest = read_json(manifest_path)
    for field in ("built_with_model_package", "built_with_core_package"):
        package = release[field]
        version = metadata.version(package["name"])
        package["version"] = version
        manifest["runtime"]["versions"][package["name"]] = version
    manifest["model"]["version"] = release["built_with_model_package"]["version"]
    write_json(release_path, release)
    write_json(manifest_path, manifest)

    output = tmp_path / "measures"
    for artifact in manifest["artifacts"].values():
        year = artifact["year"]
        directory = files["root"] if year == 2024 else files["candidate"]
        h5 = directory / artifact["path"]
        measures.run_compute(h5, output_dir=output, expect_year=year)
        sidecar, receipt = measures.sidecar_paths(h5, output)
        files["argv"].extend(
            ["--household-measures", str(year), str(sidecar), str(receipt)]
        )

    assert runner.main(files["argv"]) == 0
    evidence = read_json(files["evidence"])
    report = read_json(files["report"])
    assert report["status"] == "passed"
    assert report["household_measures"] == {"required": False, "status": "passed"}
    for year, earlier in [(2024, []), (2026, [2024]), (2027, [2024, 2026])]:
        result = evidence["years"][str(year)]["checks"]["runtime"]
        assert result["input_years"] == [*earlier, year]
        assert result["finite_households"]["household_net_income"] == 5
        comparison = result["household_measures"]
        assert comparison["status"] == "recorded"
        assert comparison["differences_gated"] is False
        assert set(comparison["measures"]) == {
            *measures.MEASURES,
            *measures.COMPONENT_VARIABLES,
        }
        for record in comparison["measures"].values():
            for field in ("max_absolute_difference", "max_relative_difference"):
                assert set(record[field]) == {"value"}
                # Only the base has the same input history in both runs.
                if year == 2024:
                    assert record[field]["value"] == 0


def test_social_security_household_results_match_native_inputs(tmp_path, monkeypatch):
    import policyengine_us
    from policyengine_us.data import USMultiYearDataset, USSingleYearDataset

    from tools.us_annual_projection_aggregates import SOCIAL_SECURITY_COLUMNS

    years = (2024, 2025)
    paths = {}
    frame = local_frame(default_households()[:3])
    # Use distinct, nonzero inputs for each component, row and year.
    for reported in (False, True):
        names = (
            SOCIAL_SECURITY_COLUMNS.values() if reported else SOCIAL_SECURITY_COLUMNS
        )
        paths[reported] = {}
        for year in years:
            columns = {
                name: (frame.person.person_id + year) * i
                for i, name in enumerate(names, 1)
            }
            paths[reported][year] = write_local_base(
                tmp_path / f"{year}-{reported}.h5",
                frame.with_columns("person", **columns),
                period=year,
            )

    simulate = policyengine_us.Microsimulation
    variables = (
        *measures.EARNINGS_VARIABLES,
        *measures.COMPONENT_VARIABLES,
        measures.NET_INCOME_VARIABLE,
    )

    def results(simulation):
        return {
            (year, name): np.asarray(
                simulation.calculate(name, year, map_to="household")
            )
            for year in years
            for name in (*SOCIAL_SECURITY_COLUMNS, *variables)
        }

    def native(reported):
        dataset = USMultiYearDataset(
            datasets=[
                USSingleYearDataset(file_path=str(paths[reported][year]))
                for year in years
            ]
        )
        return results(
            simulate(dataset=dataset, spm=dict(measures.US_RELEASE_SPM_SELECTION))
        )

    expected = native(False)
    assert all(
        expected[year, name].any() for year in years for name in SOCIAL_SECURITY_COLUMNS
    )
    observed = [native(True)]

    def capture(*, dataset, **kwargs):
        for table in dataset.datasets.values():
            assert set(SOCIAL_SECURITY_COLUMNS.values()) <= set(table.person)
            assert not set(SOCIAL_SECURITY_COLUMNS).intersection(table.person)
        simulation = simulate(dataset=dataset, **kwargs)
        observed.append(results(simulation))
        return simulation

    monkeypatch.setattr(policyengine_us, "Microsimulation", capture)
    for base, projected in ((False, False), (False, True), (True, True)):
        family = {2024: paths[base][2024], 2025: paths[projected][2025]}
        runtime.check_runtime(family, 2025, _installed_versions(), {})
    assert len(observed) == 4
    for actual in observed:
        for key, values in expected.items():
            np.testing.assert_array_equal(actual[key], values)
