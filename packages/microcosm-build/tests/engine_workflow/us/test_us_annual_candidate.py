"""Tiny synthetic annual artifacts read by the real US native loader."""

from __future__ import annotations

import json
from importlib.metadata import version
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest

from microcosm.build.pinned_inputs import sha256_of_file as sha256
from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.us_annual_candidate import (
    _same_values,
    load_uncertified_us_annual_candidate,
)
from microcosm.data.contract import US_LOCAL_RELEASE_ID
from microcosm.frame import US_SCHEMA
from microcosm.frame.materialize import put_frame_table

LOCAL_DATASET = "microcosm_us_2024_acs_local"
LOCAL_LAYOUT = "fixed_nullable"


def _write_manifest(directory, manifest):
    path = directory / "annual_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _artifact(path, year, tables):
    return {
        "path": path.name,
        "sha256": sha256(path),
        "year": year,
        "rows": {entity: len(table) for entity, table in tables.items()},
        "columns": {entity: list(table) for entity, table in tables.items()},
    }


def _manifest(artifacts, *, base_path, local=False):
    names = {str(artifact["year"]): key for key, artifact in artifacts.items()}
    base_key = names["2024"]
    manifest = {
        "schema_version": 1,
        "kind": "us_annual_static_aging_candidate",
        "status": "complete",
        "base": {
            "dataset": base_key,
            "year": 2024,
            "parent_release": "synthetic-parent",
            "path": str(base_path),
            "sha256": artifacts[base_key]["sha256"],
        },
        "model": {"version": "0.0.1", "commit": "a" * 40},
        "runtime": {
            "versions": {"microcosm-build": "0.0.2", "policyengine-us": "0.0.1"}
        },
        "settings": {
            "base_year": 2024,
            "end_year": max(map(int, names)),
            "years": sorted(int(year) for year in names if year != "2024"),
        },
        "metadata": {"dataset_years": {base_key: names}},
        "artifacts": artifacts,
    }
    if local:
        manifest["layout"] = LOCAL_LAYOUT
        manifest["base"]["release"] = US_LOCAL_RELEASE_ID
        artifacts[base_key]["source"] = "base_build"
    return manifest


def _entity_tables():
    tables = {
        entity: pd.DataFrame({US_SCHEMA.entity_id_column(entity): [11, 22]})
        for entity in US_SCHEMA.entities
    }
    for group in US_SCHEMA.group_entities:
        tables["person"][US_SCHEMA.membership_column(group)] = [22, 11]
    return tables


def _write_year(path, year, tables, *, local=False):
    with pd.HDFStore(path, "w") as store:
        for entity, table in tables.items():
            put_frame_table(
                store,
                entity,
                table,
                preferred_format="fixed" if local else "table",
                data_columns=True,
            )
        store.put("_time_period", pd.Series([year]), format="table")
        if local:
            metadata = {
                "artifact_kind": "calibrated_local_area_artifact",
                "entity_hdf_format": LOCAL_LAYOUT,
                "household_weight_kind": "calibrated",
            }
            store.put(
                "_populace_staging_metadata",
                pd.Series([json.dumps(metadata, sort_keys=True)]),
                format="table",
            )


@pytest.fixture(scope="module")
def national_candidate_files(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic-national")
    key = "populace_us_2024"
    tables = _entity_tables()
    artifacts = {}
    for year, name, wages, signed, weights in (
        (2024, key, [101.0, 202.0], [3.0, -5.0], [1.0, 2.0]),
        (2025, "microcosm_us_2025", [404.0, 505.0], [6.0, -10.0], [3.0, 4.0]),
        (2027, "microcosm_us_2027", [707.0, 808.0], [9.0, -15.0], [5.0, 6.0]),
    ):
        tables["person"]["employment_income_before_lsr"] = wages
        tables["person"]["self_employment_income_before_lsr"] = signed
        tables["household"]["household_weight"] = weights
        path = directory / f"{name}.h5"
        _write_year(path, year, tables)
        artifacts[name] = _artifact(path, year, tables)
    manifest = _manifest(artifacts, base_path="/old-builder/national.h5")
    _write_manifest(directory, manifest)
    return directory


@pytest.fixture
def national_candidate(tmp_path, national_candidate_files):
    for source in national_candidate_files.iterdir():
        copyfile(source, tmp_path / source.name)
    manifest = json.loads((tmp_path / "annual_manifest.json").read_text())
    return tmp_path, manifest


@pytest.fixture
def local_candidate(tmp_path):
    directory = tmp_path / "candidate"
    directory.mkdir()
    tables = _entity_tables()
    tables["person"]["synthetic_nullable"] = pd.array([True, None], dtype="boolean")
    tables["person"]["self_employment_income_before_lsr"] = [70.0, -15.0]
    tables["household"]["county_fips"] = ["06001", "06003"]
    tables["household"]["household_weight"] = [1.5, 7.0]
    base = tmp_path / "original-local-base"
    _write_year(base, 2024, tables, local=True)
    artifacts = {LOCAL_DATASET: _artifact(base, 2024, tables)}
    tables["person"]["self_employment_income_before_lsr"] *= 2
    tables["household"]["household_weight"] *= 1.5
    name = "microcosm_us_2027_acs_local"
    path = directory / f"{name}.h5"
    _write_year(path, 2027, tables, local=True)
    artifacts[name] = _artifact(path, 2027, tables)
    manifest = _manifest(artifacts, base_path="/old-builder/local.h5", local=True)
    _write_manifest(directory, manifest)
    return directory, base, manifest, tables


def test_load_exact_native_years(national_candidate, monkeypatch):
    from policyengine_us import data
    from policyengine_us.data import (
        USMultiYearDataset,
        USSingleYearDataset,
        economic_assumptions,
    )

    def refuse_extension(*args, **kwargs):
        pytest.fail("Candidate H5 inputs have already been projected")

    monkeypatch.setattr(data, "extend_single_year_dataset", refuse_extension)
    monkeypatch.setattr(
        economic_assumptions, "extend_single_year_dataset", refuse_extension
    )
    directory, manifest = national_candidate
    (directory / "microcosm_us_2025.h5").unlink()

    candidate = load_uncertified_us_annual_candidate(directory, years=[2027, 2024])

    assert isinstance(candidate.dataset, USMultiYearDataset)
    assert candidate.years == (2024, 2027)
    assert set(candidate.dataset.datasets) == {2024, 2027}
    assert set(candidate.artifacts) == {2024, 2027}
    assert candidate.base_dataset == "populace_us_2024"
    assert candidate.parent_release == "synthetic-parent"
    assert candidate.manifest_path == directory / "annual_manifest.json"
    assert candidate.manifest_sha256 == sha256(candidate.manifest_path)
    assert candidate.builder_version == "0.0.2"
    assert candidate.builder_engine_version == "0.0.1"
    assert candidate.installed_engine_version == version("policyengine-us")
    for year, key, wages, signed, weights in (
        (2024, "populace_us_2024", [101.0, 202.0], [3.0, -5.0], [1.0, 2.0]),
        (2027, "microcosm_us_2027", [707.0, 808.0], [9.0, -15.0], [5.0, 6.0]),
    ):
        source = candidate.artifacts[year]
        assert source.key == key
        assert source.path == directory / f"{key}.h5"
        assert source.sha256 == manifest["artifacts"][key]["sha256"]
        native = candidate.dataset.datasets[year]
        assert isinstance(native, USSingleYearDataset)
        assert int(str(native.time_period)) == year
        assert native.person["employment_income_before_lsr"].tolist() == wages
        assert native.person["self_employment_income_before_lsr"].tolist() == signed
        assert native.household["household_weight"].tolist() == weights
        for entity in US_SCHEMA.entities:
            ids = getattr(native, entity)[US_SCHEMA.entity_id_column(entity)]
            assert ids.tolist() == [11, 22]
        for group in US_SCHEMA.group_entities:
            assert native.person[US_SCHEMA.membership_column(group)].tolist() == [
                22,
                11,
            ]


def test_engine_reads_selected_years_and_fills_the_rest(national_candidate):
    from policyengine_core.parameters import get_parameter
    from policyengine_us import Microsimulation

    from microcosm.build.us_runtime.engine_lifecycle import release_engine_simulation

    directory, _ = national_candidate
    candidate = load_uncertified_us_annual_candidate(directory, years=(2024, 2027))
    simulation = Microsimulation(dataset=candidate.dataset)
    try:
        for year, wages, signed, weights in (
            (2024, [101.0, 202.0], [3.0, -5.0], [1.0, 2.0]),
            (2027, [707.0, 808.0], [9.0, -15.0], [5.0, 6.0]),
        ):
            for column, expected in (
                ("employment_income_before_lsr", wages),
                ("self_employment_income_before_lsr", signed),
                ("household_weight", weights),
            ):
                np.testing.assert_allclose(
                    np.asarray(simulation.calculate(column, year)), expected
                )
        # The guide's example: 2025 is in the candidate but not selected, so
        # the engine uprates the 2024 weights and never sees the 2025 file.
        population = get_parameter(
            simulation.tax_benefit_system.parameters,
            "calibration.gov.census.populations.total",
        )
        growth = population("2025-01-01") / population("2024-01-01")
        assert growth > 1
        np.testing.assert_allclose(
            np.asarray(simulation.calculate("household_weight", 2025)),
            np.array([1.0, 2.0]) * growth,
            rtol=1e-6,
        )
    finally:
        release_engine_simulation(simulation)


def test_engine_gives_every_household_weight_one_before_the_first_selected_year(
    national_candidate,
):
    from policyengine_us import Microsimulation

    from microcosm.build.us_runtime.engine_lifecycle import release_engine_simulation

    directory, _ = national_candidate
    candidate = load_uncertified_us_annual_candidate(directory, years=(2027,))
    simulation = Microsimulation(dataset=candidate.dataset)
    try:
        weights = np.asarray(simulation.calculate("household_weight", 2026))
        np.testing.assert_array_equal(weights, [1.0, 1.0])
    finally:
        release_engine_simulation(simulation)


@pytest.mark.parametrize("years", [[], [2024, 2024], [True], [2024.0], ["2024"]])
def test_year_selection_must_be_nonempty_distinct_integers(national_candidate, years):
    directory, _ = national_candidate
    with pytest.raises(ValueError, match="distinct integer years"):
        load_uncertified_us_annual_candidate(directory, years=years)


@pytest.mark.parametrize("year", [2026, 2028])
def test_unavailable_year_is_refused(national_candidate, year):
    directory, _ = national_candidate
    with pytest.raises(ValueError, match=f"unavailable.*{year}"):
        load_uncertified_us_annual_candidate(directory, years=[year])


def test_failed_build_has_no_completion_manifest(tmp_path):
    (tmp_path / "build_status.json").write_text('{"status": "failed"}')
    with pytest.raises(ValueError, match="annual_manifest.json"):
        load_uncertified_us_annual_candidate(tmp_path, years=[2024])


@pytest.mark.parametrize(
    ("problem", "match"),
    [
        ("failed_status", "complete"),
        ("schema", "schema"),
        ("duplicate_json_year", "duplicate.*2024"),
        ("alternate_year_spelling", "year key"),
        ("wrong_artifact_year", "artifact.*year"),
        ("reused_artifact_key", "artifact"),
        ("missing_artifact", "artifact"),
        ("row_count_type", "artifact.*rows"),
        ("invalid_json", "cannot read.*annual_manifest.json"),
        ("wrong_base_key", "base"),
        ("wrong_base_digest", "base"),
        ("wrong_kind", "complete US annual candidate"),
        ("years_setting", "settings.years"),
        ("engine_version", "engine version"),
        ("local_layout", "layout and base release"),
        ("base_source", "base source"),
        ("digest_syntax", "invalid SHA256"),
        ("reused_path", "more than one year"),
        ("base_rows_and_columns", "all six US entities"),
    ],
)
def test_invalid_manifest_is_refused_before_loading(national_candidate, problem, match):
    directory, manifest = national_candidate
    key = manifest["base"]["dataset"]
    years = manifest["metadata"]["dataset_years"][key]
    if problem == "failed_status":
        manifest["status"] = "failed"
    elif problem == "schema":
        manifest["schema_version"] = True
    elif problem == "alternate_year_spelling":
        years["02024"] = years["2024"]
    elif problem == "wrong_artifact_year":
        manifest["artifacts"]["microcosm_us_2027"]["year"] = 2025
    elif problem == "reused_artifact_key":
        years["2027"] = years["2025"]
    elif problem == "missing_artifact":
        del manifest["artifacts"]["microcosm_us_2027"]
    elif problem == "row_count_type":
        manifest["artifacts"]["microcosm_us_2027"]["rows"]["person"] = 2.0
    elif problem == "wrong_base_key":
        manifest["base"]["dataset"] = "microcosm_us_2024"
    elif problem == "wrong_base_digest":
        manifest["base"]["sha256"] = "f" * 64
    elif problem == "wrong_kind":
        manifest["kind"] = "us_release"
    elif problem == "years_setting":
        manifest["settings"]["years"] = [2025]
    elif problem == "engine_version":
        manifest["model"]["version"] = "0.0.3"
    elif problem == "local_layout":
        manifest["layout"] = LOCAL_LAYOUT
    elif problem == "base_source":
        manifest["artifacts"][key]["source"] = "base_build"
    elif problem == "digest_syntax":
        manifest["artifacts"]["microcosm_us_2027"]["sha256"] = "F" * 64
    elif problem == "reused_path":
        manifest["artifacts"]["microcosm_us_2027"]["path"] = "microcosm_us_2025.h5"
    elif problem == "base_rows_and_columns":
        del manifest["artifacts"][key]["rows"]["family"]
    path = _write_manifest(directory, manifest)
    if problem == "duplicate_json_year":
        text = path.read_text()
        path.write_text(text.replace('"2024":', '"2024": "ignored", "2024":'))
    elif problem == "invalid_json":
        path.write_text("{")
    # The selected file is absent, so the manifest error must win.
    (directory / f"{key}.h5").unlink()
    with pytest.raises(ValueError, match=match):
        load_uncertified_us_annual_candidate(directory, years=[2024])


def test_file_digest_mismatch(national_candidate):
    directory, manifest = national_candidate
    manifest["artifacts"]["microcosm_us_2027"]["sha256"] = "f" * 64
    _write_manifest(directory, manifest)
    with pytest.raises(ValueError, match="SHA256.*2027"):
        load_uncertified_us_annual_candidate(directory, years=[2027])


@pytest.mark.parametrize(
    ("year", "period"), [(2024, None), (2027, 2024), (2027, 2027.0)]
)
def test_bad_native_period_is_refused(national_candidate, year, period):
    directory, manifest = national_candidate
    key = manifest["metadata"]["dataset_years"]["populace_us_2024"][str(year)]
    path = directory / f"{key}.h5"
    with pd.HDFStore(path, "a") as store:
        del store["_time_period"]
        if period is not None:
            store.put("_time_period", pd.Series([period]), format="table")
    digest = sha256(path)
    manifest["artifacts"][key]["sha256"] = digest
    if year == 2024:
        manifest["base"]["sha256"] = digest
    _write_manifest(directory, manifest)
    with pytest.raises(ValueError, match="_time_period"):
        load_uncertified_us_annual_candidate(directory, years=[year])


@pytest.mark.parametrize("problem", ["columns", "rows"])
def test_selected_file_must_have_the_manifest_shape(national_candidate, problem):
    directory, manifest = national_candidate
    if problem == "rows":
        # Every artifact declares three people, so only the file disagrees.
        for artifact in manifest["artifacts"].values():
            artifact["rows"]["person"] = 3
    else:
        _rewrite_table(
            directory, manifest, "person", lambda table: table.assign(undeclared=1.0)
        )
    _write_manifest(directory, manifest)
    with pytest.raises(ValueError, match="unexpected person rows or columns"):
        load_uncertified_us_annual_candidate(directory, years=[2027])


def _rewrite_table(directory, manifest, entity, change, key="microcosm_us_2027"):
    """Change one stored table and give the manifest the new file's digest."""
    path = directory / f"{key}.h5"
    with pd.HDFStore(path, "a") as store:
        put_frame_table(
            store,
            entity,
            change(store[entity]),
            preferred_format="table",
            data_columns=True,
        )
    manifest["artifacts"][key]["sha256"] = sha256(path)
    _write_manifest(directory, manifest)


@pytest.mark.parametrize(
    ("entity", "column", "values"),
    [
        ("household", "household_id", [22, 11]),
        ("person", "person_spm_unit_id", [11, 22]),
    ],
)
def test_misaligned_identity_is_refused(national_candidate, entity, column, values):
    directory, manifest = national_candidate
    _rewrite_table(
        directory, manifest, entity, lambda table: table.assign(**{column: values})
    )
    with pytest.raises(ValueError, match=f"alignment.*{column}"):
        load_uncertified_us_annual_candidate(directory, years=[2025, 2027])


@pytest.mark.parametrize("first_id", [False, np.bool_(False)])
def test_boolean_ids_do_not_match_numeric_ones(first_id):
    numeric = pd.Series([0, 1])
    assert _same_values(pd.Series([0, 1], dtype=object), numeric)
    assert not _same_values(pd.Series([False, True]), numeric)
    # A local-area file can keep an object column that mixes the two.
    assert not _same_values(pd.Series([first_id, 1], dtype=object), numeric)


def test_boolean_ids_in_a_later_year_are_refused(national_candidate):
    directory, manifest = national_candidate
    for key, values in (
        ("microcosm_us_2025", [0, 1]),
        ("microcosm_us_2027", [False, True]),
    ):
        _rewrite_table(
            directory,
            manifest,
            "person",
            lambda table, values=values: table.assign(person_id=values),
            key=key,
        )
    with pytest.raises(ValueError, match="alignment.*person_id"):
        load_uncertified_us_annual_candidate(directory, years=[2025, 2027])


@pytest.mark.parametrize(
    ("entity", "column", "values", "match"),
    [
        ("household", "household_id", [22, 11], "ascending"),
        ("household", "household_id", [11, 11], "duplicate"),
        ("person", "person_household_id", [11, 11], "referenced by no person"),
        ("person", "person_household_id", [11, 33], "absent from the table"),
    ],
)
def test_first_selected_year_must_meet_the_builder_id_rules(
    national_candidate, entity, column, values, match
):
    directory, manifest = national_candidate
    _rewrite_table(
        directory, manifest, entity, lambda table: table.assign(**{column: values})
    )
    with pytest.raises(ValueError, match=match):
        load_uncertified_us_annual_candidate(directory, years=[2027])


@pytest.mark.parametrize(
    ("ids", "members", "match"),
    [
        # Stored category order is no guide: the builder sorts the values.
        (
            pd.Categorical(["11", "22"], categories=["22", "11"], ordered=True),
            ["22", "11"],
            None,
        ),
        (
            pd.Categorical(["22", "11"], categories=["22", "11"], ordered=True),
            ["22", "11"],
            "sorted ascending",
        ),
        # As a float, 2**53 + 1 rounds to 2**53, which would hide the second id.
        ([2**53, 2**53 + 1], [float(2**53)] * 2, "exactly the distinct values"),
    ],
)
def test_first_selected_year_compares_exact_id_values(
    national_candidate, ids, members, match
):
    directory, manifest = national_candidate
    for entity, column, values in (
        ("household", "household_id", ids),
        ("person", "person_household_id", members),
    ):
        _rewrite_table(
            directory,
            manifest,
            entity,
            lambda table, column=column, values=values: table.assign(
                **{column: values}
            ),
        )
    if match is not None:
        with pytest.raises(ValueError, match=match):
            load_uncertified_us_annual_candidate(directory, years=[2027])
        return
    candidate = load_uncertified_us_annual_candidate(directory, years=[2027])
    household = candidate.dataset.datasets[2027].household
    assert household["household_id"].tolist() == ["11", "22"]


@pytest.mark.parametrize(
    ("path_form", "match"),
    [
        ("absolute", "bare filename"),
        ("parent", "bare filename"),
        ("windows_drive", "bare filename"),
        ("symlink", r"2027\.h5 must be a regular file"),
        ("symlinked_manifest", r"annual_manifest\.json must be a regular file"),
    ],
)
def test_candidate_cannot_point_outside_its_directory(
    national_candidate, tmp_path, path_form, match
):
    original, manifest = national_candidate
    directory = tmp_path / "candidate"
    directory.mkdir()
    key = "microcosm_us_2027"
    outside = original / f"{key}.h5"
    if path_form == "symlinked_manifest":
        # The yearly file is in place, so only the manifest can be refused.
        copyfile(outside, directory / outside.name)
        (directory / "annual_manifest.json").symlink_to(
            original / "annual_manifest.json"
        )
    else:
        if path_form == "symlink":
            (directory / outside.name).symlink_to(outside)
        else:
            manifest["artifacts"][key]["path"] = {
                "absolute": str(outside),
                "parent": f"../{outside.name}",
                "windows_drive": f"D:{outside.name}",
            }[path_form]
        _write_manifest(directory, manifest)
    with pytest.raises(ValueError, match=match):
        load_uncertified_us_annual_candidate(directory, years=[2027])


def test_local_projection_without_base(local_candidate):
    directory, base, _, tables = local_candidate
    base.unlink()
    candidate = load_uncertified_us_annual_candidate(directory, years=[2027])

    assert set(candidate.dataset.datasets) == {2027}
    native = candidate.dataset.datasets[2027]
    assert str(native.time_period) == "2027"
    for entity, expected in tables.items():
        actual = getattr(native, entity)
        assert list(actual) == list(expected)
        for column in actual:
            pd.testing.assert_series_equal(
                actual[column], expected[column], check_dtype=False, check_exact=True
            )
    assert native.person["synthetic_nullable"].isna().tolist() == [False, True]


def test_local_base_must_be_explicit_and_match_digest(local_candidate):
    directory, base, manifest, _ = local_candidate
    with pytest.raises(ValueError, match="base_h5"):
        load_uncertified_us_annual_candidate(directory, years=[2024])
    wrong = directory / "microcosm_us_2027_acs_local.h5"
    with pytest.raises(ValueError, match="SHA256"):
        load_uncertified_us_annual_candidate(directory, years=[2024], base_h5=wrong)

    # The builder accepts a base under any name, and the caller may move it.
    moved = base.with_name("moved.h5")
    copyfile(base, moved)
    for path in (base, moved):
        candidate = load_uncertified_us_annual_candidate(
            directory, years=[2024, 2027], base_h5=path
        )
        assert candidate.years == (2024, 2027)
        assert set(candidate.dataset.datasets) == {2024, 2027}
        source = candidate.artifacts[2024]
        assert source.key == LOCAL_DATASET
        assert source.path == path
        assert source.sha256 == manifest["base"]["sha256"]
        native = candidate.dataset.datasets[2024]
        assert str(native.time_period) == "2024"
        assert native.household["household_weight"].tolist() == [1.5, 7.0]


@pytest.mark.parametrize("reorder", [False, True])
def test_text_ids_align_by_value_across_string_dtypes(tmp_path, reorder):
    directory = tmp_path / "candidate"
    directory.mkdir()

    def tables(dtype, ids):
        result = {
            entity: pd.DataFrame(
                {US_SCHEMA.entity_id_column(entity): pd.array(ids, dtype=dtype)}
            )
            for entity in US_SCHEMA.entities
        }
        for group in US_SCHEMA.group_entities:
            result["person"][US_SCHEMA.membership_column(group)] = pd.array(
                ["22", "11"], dtype=dtype
            )
        result["household"]["household_weight"] = [1.5, 7.0]
        return result

    # The builder rewrites text ids in its canonical dtype and leaves the base.
    base_tables = tables("string", ["11", "22"])
    base = tmp_path / "base.h5"
    _write_year(base, 2024, base_tables, local=True)
    name = "microcosm_us_2027_acs_local"
    path = directory / f"{name}.h5"
    projected = tables(
        CANONICAL_STRING_DTYPE, ["22", "11"] if reorder else ["11", "22"]
    )
    _write_year(path, 2027, projected, local=True)
    artifacts = {
        LOCAL_DATASET: _artifact(base, 2024, base_tables),
        name: _artifact(path, 2027, projected),
    }
    _write_manifest(
        directory, _manifest(artifacts, base_path="/old-builder/local.h5", local=True)
    )
    with pd.HDFStore(base, "r") as first, pd.HDFStore(path, "r") as second:
        assert first["person"]["person_id"].dtype != second["person"]["person_id"].dtype

    if reorder:
        with pytest.raises(ValueError, match="alignment.*person_id"):
            load_uncertified_us_annual_candidate(
                directory, years=[2024, 2027], base_h5=base
            )
        return
    candidate = load_uncertified_us_annual_candidate(
        directory, years=[2024, 2027], base_h5=base
    )
    for year in (2024, 2027):
        native = candidate.dataset.datasets[year]
        assert native.person["person_id"].tolist() == ["11", "22"]
