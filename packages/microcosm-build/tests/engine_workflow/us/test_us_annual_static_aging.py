"""Small-fixture checks for annual candidate serialization and evidence safety."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build import us_annual_static_aging as annual
from microcosm.frame import US_SCHEMA, SignedScale, WeightKind, Weights
from microcosm.frame.materialize import put_frame_table, read_frame_table
from test_support.git_repositories import NO_BACKGROUND_MAINTENANCE


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    tables = {
        entity: pd.DataFrame({US_SCHEMA.entity_id_column(entity): [1, 2, 3]})
        for entity in US_SCHEMA.entities
    }
    for group in US_SCHEMA.group_entities:
        tables["person"][US_SCHEMA.membership_column(group)] = [1, 2, 3]
    tables["person"]["age"] = [40, 40, 40]
    tables["person"]["is_female"] = [False, True, False]
    tables["person"]["employment_income_before_lsr"] = [100.0, 200.0, 300.0]
    tables["person"]["miscellaneous_income"] = [10.0, -5.0, 0.0]
    tables["person"]["input_flag"] = pd.Series([True, False, True], dtype="boolean")
    tables["household"]["household_weight"] = [1.0, 2.0, 3.0]
    tables["household"]["state_fips"] = [6, 6, 6]
    base = tmp_path / "base.h5"
    with pd.HDFStore(base, "w") as store:
        for entity, table in tables.items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([2024]), format="table")
    ssa = tmp_path / "ssa.csv"
    # The file's top age holds everyone that age and over, so it must reach
    # the builder's age_top (85). Nobody in the frame or the file is that old.
    pd.DataFrame(
        {
            "Year": [2024, 2025, 2026] * 2,
            "Age": [40] * 3 + [85] * 3,
            "M Tot": [4, 5, 6] + [0] * 3,
            "F Tot": [2, 3, 4] + [0] * 3,
        }
    ).to_csv(ssa, index=False)
    monkeypatch.setattr(
        annual,
        "_model_provenance",
        lambda **kwargs: {"version": "test", "commit": "a" * 40},
    )
    return dict(
        base_h5=base,
        base_sha256=annual._sha256(base),
        parent_release="pinned-parent",
        ssa_csv=ssa,
        ssa_sha256=annual._sha256(ssa),
        model_source=tmp_path,
        model_commit="a" * 40,
        model_version="test",
        output_dir=tmp_path / "candidate",
        base_year=2024,
        end_year=2026,
        epochs=2,
    )


def test_annual_files_preserve_base_shape_values_and_year(inputs, monkeypatch):
    calls = []

    def project(frame, **kwargs):
        (year,) = kwargs["years"]
        calls.append(year)
        projection = SimpleNamespace(
            weights=Weights(np.array([2.0, 3.0, 4.0]), WeightKind.CALIBRATED),
            factors={
                "employment_income_before_lsr": 2.0,
                "miscellaneous_income": SignedScale(3.0, 4.0),
            },
            demographic_fit=pd.DataFrame(
                {"base": [1.0], "target": [1.0], "achieved": [1.0]}
            ),
            nested_fit=(),
            fraction_within_10pct=1.0,
            bounds=None,
            person_distance=None,
            skipped_cells=None,
            zero_source_cells=None,
        )
        return SimpleNamespace(year=lambda requested: projection)

    monkeypatch.setattr(annual, "static_aging", project)
    manifest = annual.build_annual_static_aging(**inputs)
    assert calls == [2025, 2026]  # Every projection starts from the original frame.
    output = inputs["output_dir"]
    assert (output / "microcosm_us_2024.h5").read_bytes() == inputs[
        "base_h5"
    ].read_bytes()
    assert manifest["metadata"]["dataset_years"] == {
        "microcosm_us_2024": {str(y): f"microcosm_us_{y}" for y in (2024, 2025, 2026)}
    }
    for year in (2025, 2026):
        path = output / f"microcosm_us_{year}.h5"
        import h5py

        with (
            h5py.File(inputs["base_h5"], "r") as base,
            h5py.File(path, "r") as projected,
        ):
            for entity in US_SCHEMA.entities:
                assert (
                    projected[f"{entity}/table"].dtype.names
                    == base[f"{entity}/table"].dtype.names
                )
        with pd.HDFStore(path, "r") as store:
            assert store["_time_period"].iloc[0] == year
            person = read_frame_table(store, "person")
            assert person["employment_income_before_lsr"].tolist() == [200, 400, 600]
            assert person["miscellaneous_income"].tolist() == [30, -20, 0]
            assert person["person_id"].tolist() == [1, 2, 3]
            assert person["age"].tolist() == [40, 40, 40]
        artifact = manifest["artifacts"][f"microcosm_us_{year}"]
        assert artifact["sha256"] == annual._sha256(path)
        assert artifact["rows"] == {entity: 3 for entity in US_SCHEMA.entities}
        assert artifact["round_trip"]["time_period"] == year
        from policyengine_us.data import USSingleYearDataset
        from policyengine_us.data.economic_assumptions import extend_single_year_dataset

        reloaded = USSingleYearDataset(file_path=str(path))
        extended = extend_single_year_dataset(reloaded)
        # Native model loading may extend other years, but the selected annual
        # inputs are already projected and must not receive a second factor.
        assert extended.datasets[year].person[
            "employment_income_before_lsr"
        ].tolist() == [200, 400, 600]
        assert extended.datasets[year].household["household_weight"].tolist() == [
            2,
            3,
            4,
        ]


def test_the_base_year_keeps_the_base_build_s_dataset_key(inputs, monkeypatch):
    """The family and the base year take the base build's key, here a build
    the switch moved; projected years keep their microcosm_ names."""
    projection = SimpleNamespace(
        weights=Weights(np.array([2.0, 3.0, 4.0]), WeightKind.CALIBRATED),
        factors={},
        demographic_fit=pd.DataFrame(
            {"base": [1.0], "target": [1.0], "achieved": [1.0]}
        ),
        nested_fit=(),
        fraction_within_10pct=1.0,
        bounds=None,
        person_distance=None,
        skipped_cells=None,
        zero_source_cells=None,
    )
    monkeypatch.setattr(
        annual,
        "static_aging",
        lambda frame, **kwargs: SimpleNamespace(year=lambda requested: projection),
    )
    manifest = annual.build_annual_static_aging(
        **inputs, base_dataset="populace_us_2024"
    )
    output = inputs["output_dir"]
    assert manifest["base"]["dataset"] == "populace_us_2024"
    assert manifest["metadata"]["dataset_years"] == {
        "populace_us_2024": {
            "2024": "populace_us_2024",
            "2025": "microcosm_us_2025",
            "2026": "microcosm_us_2026",
        }
    }
    assert (output / "populace_us_2024.h5").read_bytes() == inputs[
        "base_h5"
    ].read_bytes()
    assert sorted(manifest["artifacts"]) == [
        "microcosm_us_2025",
        "microcosm_us_2026",
        "populace_us_2024",
    ]


def test_small_actual_calibration_exports_independent_years(inputs):
    manifest = annual.build_annual_static_aging(**inputs)
    assert manifest["status"] == "complete"
    receipt = json.loads((inputs["output_dir"] / "projection_2025.json").read_text())
    assert receipt["demographic_fit"]
    assert receipt["column_series"]["employment_income_before_lsr"] in receipt["totals"]
    # The national line reports state share drift too; every household is in
    # California, so the share stays 1.
    states = receipt["geography_shares"]["state_fips"]
    assert states["value_count"] == 1
    assert states["max_abs_share_change"] == pytest.approx(0.0, abs=1e-12)
    assert set(receipt["composition"]) == {"base", "projected"}
    assert receipt["person_distance"]["kl_distance"] >= 0.0


def test_receipts_name_both_population_paths_from_parameter_metadata(inputs):
    """The weights' SSA population and the population PolicyEngine-US grows
    its weights by, with the uprating chain and cited sources of every total,
    as the installed parameters state them."""
    from policyengine_core.parameters.operations.get_parameter import get_parameter
    from policyengine_core.parameters.operations.uprate_parameters import (
        get_uprating_dependency_name,
    )
    from policyengine_us import CountryTaxBenefitSystem

    def link(path):
        """The next parameter, by policyengine-core's own uprating reader."""
        parameter = get_parameter(parameters, path)
        if parameter.metadata.get("uprating") is not None:
            return get_uprating_dependency_name(parameter)
        return parameter.metadata.get("derived_from")

    annual.build_annual_static_aging(**inputs)
    receipt = json.loads((inputs["output_dir"] / "projection_2025.json").read_text())
    vintages = receipt["vintages"]
    demographic = vintages["demographic"]
    assert demographic == {
        "path": str(inputs["ssa_csv"].absolute()),
        "sha256": inputs["ssa_sha256"],
        "source": demographic["source"],
        "population": 8.0,  # 5 men and 3 women in the 2025 row
        "growth": 8.0 / 6.0,  # 4 men and 2 women in 2024
    }
    assert demographic["source"].startswith("SSA")
    # The frame holds 4 men and 2 women by weight, growing 1.25 and 1.5.
    fit = pd.DataFrame(receipt["demographic_fit"])
    target_growth = fit["target"].sum() / fit["base"].sum()
    assert target_growth == pytest.approx((4 * 1.25 + 2 * 1.5) / 6)
    assert vintages["weights"]["target_growth"] == pytest.approx(target_growth)
    # The default SSA build has no January 2026 CBO file to compare with.
    assert vintages["factor_demographics"]["compared"] is False
    assert vintages["factor_demographics"]["reason"].startswith(
        "no vintage_cbo_csv was given"
    )
    assert vintages["growth_ratio"] is None
    aggregate = vintages["aggregate"]
    parameters = CountryTaxBenefitSystem().parameters
    population = get_parameter(parameters, aggregate["population_series"])
    assert aggregate["population"] == float(population("2025-01-01"))
    assert aggregate["growth"] == pytest.approx(
        aggregate["population"] / float(population("2024-01-01")), rel=1e-12
    )
    assert vintages["population_ratio"] == pytest.approx(8.0 / aggregate["population"])
    assert vintages["policyengine_us_growth_ratio"] == pytest.approx(
        target_growth / aggregate["growth"], rel=1e-12
    )
    assert set(aggregate["series"]) == set(receipt["totals"])
    for series, chain in aggregate["series"].items():
        assert chain[0] == series
        for earlier, later in zip(chain[:-1], chain[1:], strict=True):
            assert link(earlier) == later
        assert link(chain[-1]) is None
    met = {path for chain in aggregate["series"].values() for path in chain}
    assert set(aggregate["references"]) == met | {aggregate["population_series"]}
    for path, references in aggregate["references"].items():
        cited = get_parameter(parameters, path).metadata.get("reference") or []
        if isinstance(cited, (str, dict)):
            cited = [cited]
        # Each title and link as the parameter's metadata block gives it.
        assert references == [
            {key: str(source[key]) for key in ("title", "href") if source.get(key)}
            if isinstance(source, dict)
            else str(source)
            for source in cited
        ]
    assert aggregate["references"][aggregate["population_series"]]


def test_base_h5_symlink_to_extensionless_cache_blob(inputs):
    base = inputs["base_h5"]
    blob = base.with_name("cached-blob-without-extension")
    base.rename(blob)
    base.symlink_to(blob)
    manifest = annual.build_annual_static_aging(**inputs)
    assert manifest["base"]["path"] == str(base)
    assert (
        inputs["output_dir"] / "microcosm_us_2024.h5"
    ).read_bytes() == blob.read_bytes()


def test_existing_output_is_rejected_before_work(inputs, monkeypatch):
    output = inputs["output_dir"]
    output.mkdir()
    evidence = output / "prior.json"
    evidence.write_text("untouched")
    monkeypatch.setattr(
        annual, "_model_provenance", lambda **kwargs: pytest.fail("must reject first")
    )
    with pytest.raises(FileExistsError):
        annual.build_annual_static_aging(**inputs)
    assert evidence.read_text() == "untouched"


@pytest.mark.parametrize("corruption", ["hash", "year", "missing_year", "shape"])
def test_invalid_base_is_rejected_without_completed_manifest(inputs, corruption):
    if corruption == "hash":
        inputs["base_sha256"] = "0" * 64
    else:
        with pd.HDFStore(inputs["base_h5"], "a") as store:
            if corruption == "year":
                store.put("_time_period", pd.Series([2023]))
            elif corruption == "missing_year":
                del store["_time_period"]
            else:
                del store["family"]
        inputs["base_sha256"] = annual._sha256(inputs["base_h5"])
    with pytest.raises((ValueError, KeyError)):
        annual.build_annual_static_aging(**inputs)
    assert not (inputs["output_dir"] / "annual_manifest.json").exists()


def test_failed_projection_retains_evidence_and_cannot_be_retried_in_place(
    inputs, monkeypatch
):
    def fail(*args, **kwargs):
        raise RuntimeError("fixture projection failure")

    monkeypatch.setattr(annual, "static_aging", fail)
    with pytest.raises(RuntimeError, match="fixture projection failure"):
        annual.build_annual_static_aging(**inputs)
    output = inputs["output_dir"]
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert json.loads(before["build_status.json"])["status"] == "failed"
    assert "annual_manifest.json" not in before
    with pytest.raises(FileExistsError):
        annual.build_annual_static_aging(**inputs)
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}


def test_source_drift_prevents_completion(inputs, monkeypatch):
    snapshots = iter([{"sha": "before"}, {"sha": "after"}])
    monkeypatch.setattr(annual, "_runtime_provenance", lambda: next(snapshots))
    with pytest.raises(ValueError, match="source changed"):
        annual.build_annual_static_aging(**inputs)
    output = inputs["output_dir"]
    assert not (output / "annual_manifest.json").exists()
    assert json.loads((output / "build_status.json").read_text())["status"] == "failed"


def test_fixed_storage_base_requires_a_separate_layout_contract(inputs):
    with pd.HDFStore(inputs["base_h5"], "a") as store:
        person = read_frame_table(store, "person")
        del store["person"]
        person["input_flag"] = pd.Series([True, None, False], dtype="boolean")
        put_frame_table(
            store, "person", person, preferred_format="table", data_columns=True
        )
    inputs["base_sha256"] = annual._sha256(inputs["base_h5"])
    with pytest.raises(ValueError, match="table-format storage"):
        annual.build_annual_static_aging(**inputs)
    assert not inputs["output_dir"].exists()


@pytest.mark.parametrize("packed", ["person", "_time_period"])
def test_non_native_table_storage_rejected_before_build(inputs, packed):
    with pd.HDFStore(inputs["base_h5"], "a") as store:
        value = store[packed]
        del store[packed]
        store.put(
            packed, value, format="fixed" if packed == "_time_period" else "table"
        )
    inputs["base_sha256"] = annual._sha256(inputs["base_h5"])
    with pytest.raises(ValueError, match="direct HDF fields|table-format _time_period"):
        annual.build_annual_static_aging(**inputs)
    assert not inputs["output_dir"].exists()


def test_round_trip_rejects_changed_values_and_wrong_year(inputs):
    with pd.HDFStore(inputs["base_h5"], "r") as store:
        tables = {
            entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities
        }
    tables["person"].loc[0, "employment_income_before_lsr"] += 1
    with pytest.raises(AssertionError):
        annual._verify(inputs["base_h5"], tables, 2024)
    with pytest.raises(ValueError, match="year|time_period"):
        annual._verify(inputs["base_h5"], tables, 2025)


def test_model_provenance_requires_imported_clean_pinned_source(tmp_path, monkeypatch):
    package = tmp_path / "policyengine_us"
    package.mkdir()
    source_file = package / "__init__.py"
    source_file.write_text("# fixture model\n")

    def git(*args):
        return subprocess.check_output(
            ["git", *NO_BACKGROUND_MAINTENANCE, "-C", str(tmp_path), *args],
            text=True,
        ).strip()

    git("init", "-q")
    git("add", "policyengine_us")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "-qm",
        "fixture",
    )
    commit = git("rev-parse", "HEAD")
    monkeypatch.setitem(
        sys.modules, "policyengine_us", SimpleNamespace(__file__=str(source_file))
    )
    monkeypatch.setattr(annual.importlib.metadata, "version", lambda name: "test")
    kwargs = dict(source=tmp_path, commit=commit, version="test")
    receipt = annual._model_provenance(**kwargs)
    assert receipt["commit"] == commit
    assert receipt["source_files"] == {
        "policyengine_us/__init__.py": annual._sha256(source_file)
    }
    with pytest.raises(ValueError, match="commit mismatch"):
        annual._model_provenance(**{**kwargs, "commit": "0" * 40})
    with pytest.raises(ValueError, match="version mismatch"):
        annual._model_provenance(**{**kwargs, "version": "other"})
    source_file.write_text("# edited\n")
    with pytest.raises(ValueError, match="clean, committed"):
        annual._model_provenance(**kwargs)


def test_a_national_raking_build_with_the_marital_margin(inputs):
    """The national line ages the full frame. Raking meets the age and sex
    cells and the marital split within them exactly; the marital columns reach
    static aging but never the written files."""
    base = inputs["base_h5"]
    with pd.HDFStore(base, "r") as store:
        tables = {
            entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities
        }
    tables["person"]["A_MARITL"] = [1, 1, 7]  # married, married, never married
    with pd.HDFStore(base, "w") as store:
        for entity, table in tables.items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([2024]), format="table")
    ssa = pd.read_csv(inputs["ssa_csv"])
    # Married men aged 40 grow from 2 to 4 while never-married men stay at 2;
    # every woman is married. The fixture's age-85 rows stay zero.
    at_40 = ssa["Age"] == 40
    for column, values in (("M Mar", [2, 3, 4]), ("M Sin", [2, 2, 2])):
        ssa[column] = 0
        ssa.loc[at_40, column] = values
    ssa["F Mar"] = ssa["F Tot"]
    ssa["F Sin"] = 0
    for column in ("M Wid", "M Div", "F Wid", "F Div"):
        ssa[column] = 0
    ssa.to_csv(inputs["ssa_csv"], index=False)
    options = {key: value for key, value in inputs.items() if key != "epochs"}
    options["base_sha256"] = annual._sha256(base)
    options["ssa_sha256"] = annual._sha256(inputs["ssa_csv"])

    manifest = annual.build_annual_static_aging(
        **options, aging_method="raking", raking_bounds="fixed", marital_margin=True
    )

    assert manifest["settings"]["aging_method"] == "raking"
    assert "marital_margin" in manifest["settings"]
    output = inputs["output_dir"]
    # Each sex's target is its base count times SSA's growth; within men, the
    # base split (1 married, 3 never married) times each status's growth is
    # rescaled to the men's target. Each person is a household of their own.
    expected = {
        2025: [5 * 1.5 / 4.5, 3.0, 5 * 3 / 4.5],
        2026: [6 * 2 / 5, 4.0, 6 * 3 / 5],
    }
    for year, weights in expected.items():
        with pd.HDFStore(output / f"microcosm_us_{year}.h5", "r") as store:
            household = read_frame_table(store, "household")
            person = read_frame_table(store, "person")
        np.testing.assert_allclose(household["household_weight"], weights, rtol=1e-9)
        assert person["A_MARITL"].tolist() == [1, 1, 7]
        assert not any(column.startswith("_ssa_") for column in person.columns)
        receipt = json.loads((output / f"projection_{year}.json").read_text())
        assert receipt["raking"]["max_relative_error"] <= 1e-9
        assert receipt["weight_shift"]["max_margin_error"] <= 1e-9
        fit = pd.DataFrame(receipt["marital_fit"])
        positive = fit["target"] > 0
        np.testing.assert_allclose(
            fit.loc[positive, "achieved"], fit.loc[positive, "target"], rtol=1e-9
        )


@pytest.mark.parametrize("suffix", ["", "_reported"])
def test_national_social_security_mix(inputs, suffix):
    base = inputs["base_h5"]
    with pd.HDFStore(base, "r") as store:
        tables = {
            entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities
        }
    names = [
        f"social_security_{kind}"
        for kind in ("retirement", "disability", "survivors", "dependents")
    ]
    benefits = np.array([[100, 0, 20, 0], [0, 80, 0, 10], [0, 0, 0, 30]])
    for name, amounts in zip(names, benefits.T, strict=True):
        tables["person"][name + suffix] = amounts.astype(float)
    tables["person"]["social_security"] = benefits.sum(axis=1).astype(float)
    with pd.HDFStore(base, "w") as store:
        for entity, table in tables.items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([2024]), format="table")
    inputs["base_sha256"] = annual._sha256(base)
    inputs.pop("epochs")
    annual.build_annual_static_aging(
        **inputs, aging_method="raking", raking_bounds="fixed"
    )
    output = inputs["output_dir"]
    for year in (2025, 2026):
        receipt = json.loads((output / f"projection_{year}.json").read_text())
        series = receipt["totals"]["calibration.gov.irs.soi.social_security"]
        assert receipt["pooled_social_security"] == names
        with pd.HDFStore(output / f"microcosm_us_{year}.h5", "r") as store:
            person = read_frame_table(store, "person")
            weights = read_frame_table(store, "household")["household_weight"]
        total = benefits.sum(axis=1)
        target = ([1, 2, 3] @ total) * series[str(year)] / series["2024"]
        factor = target / (weights @ total)
        for name in [*names, "social_security"]:
            assert receipt["factors"][name] == pytest.approx(factor)
        actual = person[[name + "_reported" for name in names]].to_numpy()
        np.testing.assert_allclose(actual, benefits * factor)
        np.testing.assert_array_equal(person["social_security"], actual.sum(axis=1))
        assert weights @ actual.sum(axis=1) == pytest.approx(target)


def test_part_series_in_engine():
    pairs = annual.PART_TO_WHOLE
    assert len(pairs) == 9
    _, _, mapping = annual.uprating_series([*pairs, *pairs.values()], (2024, 2025))
    for part, whole in pairs.items():
        assert mapping[part] == mapping[whole]


def test_part_absent():
    person = pd.DataFrame({"disability_benefits": [100.0]})
    mapping = {"disability_benefits": "benefits"}
    assert annual._part_columns(person, mapping, np.ones(1)) == {}


def test_part_series_mismatch():
    mapping = {"tip_income": "tips_path", "employment_income_before_lsr": "wage_path"}
    with pytest.raises(ValueError) as error:
        annual._part_columns(pd.DataFrame(1.0, [0], [*mapping]), mapping, np.ones(1))
    for name in [*mapping, *mapping.values()]:
        assert name in str(error.value)


@pytest.fixture(params=["national", "local"])
def part_projection(inputs, tmp_path, request, monkeypatch):
    from test_support.microcosm_build.us_annual_local import (
        Household,
        local_build_kwargs,
        read_tables,
    )

    # Only the older group doubles in weight. Independent scaling therefore
    # gives the younger worker's overtime a larger factor than wages.
    columns = {
        "fsla_overtime_premium": np.array([100, 0, 0], dtype=np.float32),
        "long_term_capital_gains_before_response": [100.0, -50.0, -100.0],
        "long_term_capital_gains_on_collectibles": [50.0, -25.0, -100.0],
        "tax_exempt_disability_benefits": [0.0, 50.0, 0.0],
    }
    local = request.param == "local"
    if local:
        households = [
            Household(6, 1, i, ((age, False, True, 7860, 2310, i * 100.0, 0.0),))
            for i, age in enumerate([35, 60, 60], 1)
        ]
        inputs = local_build_kwargs(tmp_path, households, person_columns=columns)
    else:
        base = inputs["base_h5"]
        person = read_tables(base)["person"].assign(
            age=[35, 60, 60], is_female=False, **columns
        )
        with pd.HDFStore(base, "a") as store:
            put_frame_table(
                store, "person", person, preferred_format="table", data_columns=True
            )
        inputs["base_sha256"] = annual._sha256(base)
    ssa = inputs["ssa_csv"]
    pd.DataFrame(
        {
            "Year": [2024, 2025] * 3,
            "Age": [35, 35, 60, 60, 85, 85],
            "M Tot": [1, 1, 5, 10, 0, 0],
            "F Tot": [0] * 6,
        }
    ).to_csv(ssa, index=False)
    inputs.pop("epochs")
    inputs.update(
        ssa_sha256=annual._sha256(ssa),
        end_year=2025,
        aging_method="raking",
        raking_bounds="fixed",
    )
    solve = annual.static_aging
    previous = {}

    def compare(frame, *, column_series, **kwargs):
        mapping = dict(column_series)
        for part, whole in annual.PART_TO_WHOLE.items():
            if part in frame.person and whole in frame.person:
                mapping[part] = mapping[whole]
        previous.update(
            solve(frame, column_series=mapping, **kwargs).year(2025).factors
        )
        assert "fsla_overtime_premium" not in column_series
        return solve(frame, column_series=column_series, **kwargs)

    monkeypatch.setattr(annual, "static_aging", compare)
    annual.build_annual_static_aging(**inputs)
    output = inputs["output_dir"]
    receipt = json.loads((output / "projection_2025.json").read_text())
    path = next(output.glob("microcosm_us_2025*.h5"))
    return read_tables(path)["person"], receipt, previous


def test_part_follows_whole(part_projection):
    person, receipt, previous = part_projection
    part = "fsla_overtime_premium"
    whole = "employment_income_before_lsr"
    assert previous[part] > previous[whole]
    overtime = person[part]
    wages = person[whole].astype(overtime.dtype)
    assert (overtime <= wages).all()
    assert overtime.iloc[0] == wages.iloc[0]
    for name, factor in annual._factor_record(previous).items():
        if name not in annual.PART_TO_WHOLE:
            assert receipt["factors"][name] == factor


def test_part_signed_scale(part_projection):
    person, receipt, _ = part_projection
    part = "long_term_capital_gains_on_collectibles"
    whole = "long_term_capital_gains_before_response"
    scale = receipt["factors"][whole]
    assert scale["negative"] != scale["positive"]
    assert receipt["factors"][part] == scale
    np.testing.assert_array_equal(person[part], person[whole] * [0.5, 0.5, 1.0])


def test_part_without_whole(part_projection):
    _, receipt, previous = part_projection
    part = "tax_exempt_disability_benefits"
    assert previous[part] != 1.0
    assert receipt["factors"][part] == previous[part]


def test_part_receipt(part_projection):
    _, receipt, _ = part_projection
    assert receipt["part_to_whole"] == {
        "fsla_overtime_premium": "employment_income_before_lsr",
        "long_term_capital_gains_on_collectibles": "long_term_capital_gains_before_response",
    }
    assert receipt["base_rows_part_outside_whole"] == {
        "fsla_overtime_premium": 0,
        "long_term_capital_gains_on_collectibles": 0,
    }


def test_rows_outside_their_whole():
    """Only the last four count. A net loss without a part doesn't."""
    part = pd.Series(
        [0.0, 0.0, 50.0, -25.0, 120.0, -60.0, 30.0, 30.0], dtype=np.float32
    )
    whole = pd.Series([-5000.0, 10.0, 100.0, -50.0, 100.0, -50.0, -10.0, -100.0])
    assert [annual._outside_whole(part[[i]], whole[[i]]) for i in range(len(part))] == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
    ]
    assert annual._outside_whole(part, whole) == 4


@pytest.mark.parametrize("wages", [[0.0, 0.0], [0.0, 100.0]])
def test_part_without_weighted_whole(wages):
    whole = "employment_income_before_lsr"
    person = pd.DataFrame({"tip_income": [10.0, 0.0], whole: wages})
    mapping = dict.fromkeys(person, "wages")
    assert annual._part_columns(person, mapping, np.array([1.0, 0.0])) == {}


@pytest.mark.parametrize(
    ("base_weights", "wages"),
    [([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]), ([4.0, 2.0, 0.0], [0.0, 0.0, 99.0])],
    ids=["no wages", "wages without weight"],
)
def test_zero_wages_leave_tips_on_their_own_series(inputs, base_weights, wages):
    base = inputs["base_h5"]
    with pd.HDFStore(base, "a") as store:
        person = read_frame_table(store, "person")
        person["employment_income_before_lsr"] = wages
        person["tip_income"] = [10.0, 0.0, 0.0]
        household = read_frame_table(store, "household")
        household["household_weight"] = base_weights
        for name, table in (("person", person), ("household", household)):
            put_frame_table(
                store, name, table, preferred_format="table", data_columns=True
            )
    inputs["base_sha256"] = annual._sha256(base)
    inputs.pop("epochs")
    annual.build_annual_static_aging(
        **inputs, aging_method="raking", raking_bounds="fixed"
    )
    output = inputs["output_dir"]
    for year in (2025, 2026):
        receipt = json.loads((output / f"projection_{year}.json").read_text())
        assert "tip_income" not in receipt["part_to_whole"]
        series = receipt["totals"][receipt["column_series"]["tip_income"]]
        with pd.HDFStore(output / f"microcosm_us_{year}.h5", "r") as store:
            tips = read_frame_table(store, "person")["tip_income"]
            weights = read_frame_table(store, "household")["household_weight"]
        assert weights @ tips == pytest.approx(
            10.0000 * base_weights[0] * series[str(year)] / series["2024"]
        )


def test_outside_whole_uses_part_precision():
    part = pd.Series([0.1, -0.1, 0.11], dtype=np.float32)
    whole = pd.Series([0.1, -0.1, 0.1], dtype=np.float64)
    assert annual._outside_whole(part, whole) == 1


def test_pair_without_series_is_left_out():
    person = pd.DataFrame(
        {"tip_income": [10.0], "employment_income_before_lsr": [50.0]}
    )
    weights = np.array([1.0])
    assert annual._part_columns(person, {}, weights) == {}
    for name in person:
        with pytest.raises(ValueError, match="must follow the same series"):
            annual._part_columns(person, {name: "wages"}, weights)
        # An empty whole counts as a missing one.
        assert annual._part_columns(person, {name: "wages"}, 0 * weights) == {}


@pytest.mark.parametrize("line", ["local", "national", "national_weightless"])
@pytest.mark.parametrize("sign", [1, -1])
def test_projected_part_sources(inputs, tmp_path, monkeypatch, line, sign):
    from microcosm.calibrate.static_aging import _factors
    from microcosm.frame import MassChange
    from test_support.microcosm_build.us_annual_local import (
        Household,
        install_engine_stand_ins,
        local_build_kwargs,
        read_tables,
        scaling_static_aging,
    )

    def exact_weights(frame, *, base_year, years, series, column_series, **kwargs):
        # Supply the example's weights exactly. Raking only estimates them.
        result = scaling_static_aging(1)(frame, base_year=base_year, years=years)
        projection = result.year(years[0])
        projection.weights = Weights(
            np.array([2.0, *weights[1:]]), WeightKind.CALIBRATED
        )
        aged = frame.with_weights(
            "household",
            projection.weights,
            mass=MassChange(factor=None, reason="first household doubles"),
        )
        projection.factors = _factors(
            aged, frame, base_year, years[0], series, column_series
        )
        return result

    install_engine_stand_ins(monkeypatch, static_aging=exact_weights)
    monkeypatch.setattr(annual, "_verify", lambda path, tables, year: {})
    whole = "employment_income_before_lsr"
    part = "tip_income"
    mapping = dict.fromkeys((whole, part, "fsla_overtime_premium"), "wages")
    monkeypatch.setattr(
        annual,
        "uprating_series",
        lambda *args, **kwargs: ({"wages": {2024: 100, 2025: 120}}, {}, mapping),
    )
    weightless = line == "national_weightless"
    wages = [-100.0 * sign, 0.0, 15.0 * sign if weightless else 0.0]
    weights = [1.0, 1.0, 0.0 if weightless else 1.0]
    columns = {
        part: [0.0, 10.0 * sign, 0.0],
        "fsla_overtime_premium": [-5.0 * sign, 10.0 * sign, -5.0 * sign],
    }
    if line == "local":
        households = [
            Household(6, 1, 1, ((40, i != 0, True, 7860, 2310, w, 0),))
            for i, w in enumerate(wages)
        ]
        inputs = local_build_kwargs(tmp_path, households, person_columns=columns)
    else:
        base = inputs["base_h5"]
        with pd.HDFStore(base, "a") as store:
            person = read_frame_table(store, "person").assign(
                is_female=[False, True, True], **{whole: wages}, **columns
            )
            household = read_frame_table(store, "household")
            household["household_weight"] = weights
            for name, table in (("person", person), ("household", household)):
                put_frame_table(
                    store, name, table, preferred_format="table", data_columns=True
                )
        inputs["base_sha256"] = annual._sha256(base)
    inputs["end_year"] = 2025
    annual.build_annual_static_aging(**inputs)
    output = inputs["output_dir"]
    person = read_tables(next(output.glob("microcosm_us_2025*.h5")))["person"]
    # The first weight doubles, so only its sign uses 1.2 / 2.
    np.testing.assert_array_equal(person[part], sign * np.array([0, 12.0000, 0]))
    np.testing.assert_array_equal(
        person["fsla_overtime_premium"], sign * np.array([-3.0000, 12.0000, -3.0000])
    )
    receipt = json.loads((output / "projection_2025.json").read_text())
    sources = receipt["part_factor_sources"]
    assert sources.keys() == annual.PART_TO_WHOLE.keys()
    assert sources[part] == {
        "whole": whole,
        "positive": "part" if sign > 0 else "whole",
        "negative": "part" if sign < 0 else "whole",
    }
    assert sources["fsla_overtime_premium"] == sources[part]
    assert sources["tax_exempt_disability_benefits"]["reason"] == "missing_column"
