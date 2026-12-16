"""Annual acceptance supplies actual earlier H5 inputs to each batch engine."""

from __future__ import annotations

from dataclasses import replace
from importlib import metadata

import numpy as np

from test_support.microcosm_build.us_annual_local import (
    default_households,
    local_frame,
    write_local_base,
)
from tools import us_annual_projection_runtime as runtime
from tools.us_annual_projection_acceptance import native_year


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
    versions = {
        name: metadata.version(name)
        for name in ("policyengine-us", "policyengine-core")
    }
    evidence = {}
    runtime.check_runtime(paths, 2027, versions, evidence, batch_households=2)
    assert observed == [1, 2, 3]
    assert evidence["input_years"] == [2024, 2026, 2027]
    assert evidence["engine_extended_years"] == [2025]
    assert len(evidence["batch_seconds"]) == evidence["batches"] == 2
    assert evidence["finite_households"] == {
        name: 3
        for name in (
            *runtime.measures.EARNINGS_VARIABLES,
            *runtime.measures.COMPONENT_VARIABLES,
            "household_net_income",
        )
    }


def test_runner_scores_base_and_projections_on_installed_engine(tmp_path, monkeypatch):
    from test_support.microcosm_build.annual_acceptance import acceptance_inputs
    from test_support.microcosm_data.local_annual import read_json, write_json
    from tools import us_annual_projection_acceptance as runner

    # The synthetic builder uses placeholder versions. Give the local release
    # and its candidate the versions being exercised here. No runtime mocks.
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

    assert runner.main(files["argv"]) == 0
    evidence = read_json(files["evidence"])
    assert read_json(files["report"])["status"] == "passed"
    for year, earlier in [(2024, []), (2026, [2024]), (2027, [2024, 2026])]:
        result = evidence["years"][str(year)]["checks"]["runtime"]
        assert result["input_years"] == [*earlier, year]
        assert result["finite_households"]["household_net_income"] == 5
