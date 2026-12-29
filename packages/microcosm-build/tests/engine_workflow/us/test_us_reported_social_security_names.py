"""The four Social Security amounts under their stored names and build names.

Microcosm's build code names the amounts ``social_security_retirement``,
``social_security_disability``, ``social_security_survivors`` and
``social_security_dependents``. Every dataset Microcosm builds for
policyengine-us from tables, and every US release file it writes, names them
``<name>_reported``; every function that reads a US release file returns them
under the build names, whichever names the file stores
(:mod:`microcosm.data.us_stored_names`).
"""

from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from microcosm.frame.materialize import put_frame_table
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_BUILD_NAMES = tuple(REPORTED_SOCIAL_SECURITY_NAMES)
_STORED_NAMES = tuple(REPORTED_SOCIAL_SECURITY_NAMES.values())
#: Each person's four amounts, by build name.
_AMOUNTS = {
    "social_security_retirement": [21_000.0, 9_000.0, 0.0, 0.0],
    "social_security_disability": [0.0, 0.0, 0.0, 16_800.0],
    "social_security_survivors": [0.0, 0.0, 19_200.0, 0.0],
    "social_security_dependents": [0.0, 0.0, 0.0, 0.0],
}
_PERIOD = 2024


@functools.cache
def _load_tool(name: str):
    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _frame() -> Frame:
    """Three households of four people, with the four amounts under the build
    names and the columns the release readers ask for."""

    person = pd.DataFrame(
        {
            "person_id": np.array([1, 2, 3, 4], dtype=np.int64),
            "person_household_id": np.array([1, 1, 2, 3], dtype=np.int64),
            "person_tax_unit_id": np.array([1, 1, 2, 3], dtype=np.int64),
            "person_spm_unit_id": np.array([1, 1, 2, 3], dtype=np.int64),
            "person_family_id": np.array([1, 1, 2, 3], dtype=np.int64),
            "person_marital_unit_id": np.array([1, 1, 2, 3], dtype=np.int64),
            "age": np.array([68, 66, 74, 48], dtype=np.int64),
            "is_female": np.array([False, True, True, False]),
            "SS_VAL": np.array([30_000.0, 0.0, 19_200.0, 16_800.0]),
            **{name: np.asarray(values) for name, values in _AMOUNTS.items()},
        }
    )
    ids = np.array([1, 2, 3], dtype=np.int64)
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": ids, "state_fips": [6, 36, 48]}),
        "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
        "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
        "family": pd.DataFrame({"family_id": ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.array([1_200.0, 800.0, 400.0]), WeightKind.CALIBRATED
            )
        },
    )


def _tables(names: str) -> dict[str, pd.DataFrame]:
    """The frame's tables with ``household_weight``, the four amounts under the
    ``"build"`` names or the ``"stored"`` names."""

    from microcosm.frame.materialize import engine_tables

    tables = engine_tables(_frame(), weighted_entities=("household",))
    if names == "stored":
        tables["person"] = tables["person"].rename(
            columns=dict(REPORTED_SOCIAL_SECURITY_NAMES)
        )
    return tables


def _write_table_layout(path: Path, names: str) -> Path:
    """A release H5 in the table layout ``write_dataset`` writes."""

    with pd.HDFStore(path, mode="w") as store:
        for entity, table in _tables(names).items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([_PERIOD]), format="table")
    return path


def _write_fixed_layout(path: Path, names: str) -> Path:
    """A release H5 in the fixed nullable layout the local-area release writes."""

    from microcosm.build.us_runtime.h5_io import write_nullable_us_h5

    tables = _tables(names)
    weights = tables["household"].pop("household_weight").to_numpy()
    frame = Frame(
        tables, US_SCHEMA, {"household": Weights(weights, WeightKind.CALIBRATED)}
    )
    write_nullable_us_h5(
        frame, path, period=_PERIOD, artifact_kind="calibrated_local_area_artifact"
    )
    return path


def _assert_build_names(person: pd.DataFrame) -> None:
    for build_name, stored_name in REPORTED_SOCIAL_SECURITY_NAMES.items():
        assert stored_name not in person.columns
        np.testing.assert_array_equal(
            person[build_name].to_numpy(dtype=np.float64),
            np.asarray(_AMOUNTS[build_name]),
        )


# --- Datasets handed to policyengine-us ---------------------------------------


class _DatasetHandedError(Exception):
    """Raised by a stand-in ``Microsimulation`` once it has the dataset."""

    def __init__(self, dataset) -> None:
        super().__init__("dataset handed to policyengine-us")
        self.dataset = dataset


def _refuse_simulation(dataset=None, **_options):
    raise _DatasetHandedError(dataset)


def _handed_by_build_microsimulation(tmp_path, monkeypatch):
    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    engine = PolicyEngineUSEngine()
    built = []
    build_dataset = engine._build_dataset

    def recorded(tables, period):
        dataset = build_dataset(tables, period)
        built.append(dataset)
        return dataset

    monkeypatch.setattr(engine, "_build_dataset", recorded)
    import policyengine_us

    monkeypatch.setattr(policyengine_us, "Microsimulation", _refuse_simulation)
    with pytest.raises(_DatasetHandedError):
        engine.build_microsimulation(_frame(), _PERIOD)
    (dataset,) = built
    return dataset.person


def _handed_by_dataset_from_frame(tmp_path, monkeypatch):
    builder = _load_tool("build_us_fiscal_refresh_release")
    dataset = builder._dataset_from_frame(
        _frame(), assert_no_formula_owned_columns=False
    )
    return dataset.person


def _handed_by_source_enrichment(tmp_path, monkeypatch):
    from microcosm.data import source_enrichment

    tables = _tables("build")
    country = SimpleNamespace(**tables)
    import policyengine_us

    monkeypatch.setattr(policyengine_us, "Microsimulation", _refuse_simulation)
    with pytest.raises(_DatasetHandedError) as handed:
        source_enrichment._check_native_input_precedence(
            country, {"is_female": "person"}
        )
    return handed.value.dataset.person


def _handed_by_annual_candidate(tmp_path, monkeypatch):
    from microcosm.build import us_annual_candidate

    path = _write_table_layout(tmp_path / "base.h5", "build")
    return us_annual_candidate._read_year(path, _PERIOD).person


@pytest.mark.parametrize(
    "handed_person_table",
    [
        _handed_by_build_microsimulation,
        _handed_by_dataset_from_frame,
        _handed_by_source_enrichment,
        _handed_by_annual_candidate,
    ],
    ids=[
        "build_microsimulation",
        "dataset_from_frame",
        "source_enrichment_native_check",
        "annual_candidate_dataset",
    ],
)
def test_engine_inputs_use_the_reported_social_security_names(
    handed_person_table, tmp_path, monkeypatch
):
    person = handed_person_table(tmp_path, monkeypatch)

    rows = person["person_id"].to_numpy() - 1
    for build_name, stored_name in REPORTED_SOCIAL_SECURITY_NAMES.items():
        assert build_name not in person.columns
        np.testing.assert_array_equal(
            person[stored_name].to_numpy(dtype=np.float64),
            np.asarray(_AMOUNTS[build_name])[rows],
        )


# --- Functions that read a US release file ------------------------------------


@pytest.mark.parametrize("names", ["build", "stored"])
def test_release_readers_keep_draw_rules_and_amounts(tmp_path, names):
    from microcosm.build.us_runtime import h5_io

    builder = _load_tool("build_us_fiscal_refresh_release")
    path = _write_table_layout(tmp_path / "release.h5", names)
    rules = {
        h5_io.SCF_EDUCATION_DEBT_RULE_ATTR: "debt rule",
        h5_io.SIPP_VEHICLE_RULE_ATTR: "vehicle rule",
    }
    builder._write_release_reference_person_rules(path, rules)
    for read in (builder._load_frame, h5_io.load_legacy_calibrated_us_h5):
        loaded = read(path)
        _assert_build_names(loaded.table("person"))
        assert h5_io.reference_person_rule_attributes(loaded) == rules


def _read_national_load_frame(path: Path) -> pd.DataFrame:
    builder = _load_tool("build_us_fiscal_refresh_release")
    return builder._load_frame(path).table("person")


def _read_puf_support_load_frame(path: Path) -> pd.DataFrame:
    tool = _load_tool("build_us_puf_support_base")
    return tool._load_frame(path).table("person")


def _read_load_us_frame(path: Path) -> pd.DataFrame:
    from microcosm.build.us_runtime.l0_refit_export import load_us_frame

    return load_us_frame(path).table("person")


def _read_legacy_calibrated(path: Path) -> pd.DataFrame:
    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5

    return load_legacy_calibrated_us_h5(path).table("person")


def _read_legacy_calibrated_columns(path: Path) -> pd.DataFrame:
    from microcosm.build.us_runtime.h5_io import (
        LegacyCalibratedUSH5Households,
        load_legacy_calibrated_us_h5_columns,
    )

    fixed = path.with_name(f"{path.stem}_fixed.h5")
    names = "stored" if "stored" in path.name else "build"
    for source in (path, _write_fixed_layout(fixed, names)):
        partial = load_legacy_calibrated_us_h5_columns(
            source, {"person": [*_BUILD_NAMES, "age"]}
        ).table("person")
        _assert_build_names(partial)
        with pytest.raises(KeyError):
            partial["is_female"]
        with LegacyCalibratedUSH5Households(source) as households:
            assert set(_BUILD_NAMES) <= set(households.columns("person"))
            assert not set(_STORED_NAMES) & set(households.columns("person"))
            selected = households.select(np.arange(households.n_households))
            _assert_build_names(selected.table("person"))
    return partial


def _read_us_base_frame(path: Path) -> pd.DataFrame:
    from microcosm.build.us_runtime.static_aging_backcast import read_us_base_frame

    return read_us_base_frame(path, _PERIOD).table("person")


def _read_selection_source(path: Path) -> pd.DataFrame:
    from microcosm.build.us_runtime.warm_start_selection import (
        _load_us_frame_from_h5,
    )

    return _load_us_frame_from_h5(path).table("person")


def _read_population_structure_holdout(path: Path) -> pd.DataFrame:
    from microcosm.build.us_runtime import population_structure_holdout

    recorded = {}

    def payload(**arguments):
        recorded.update(arguments)
        return {}

    original = population_structure_holdout.population_structure_holdout_payload
    population_structure_holdout.population_structure_holdout_payload = payload
    try:
        population_structure_holdout.population_structure_holdout_from_h5(
            path, period=_PERIOD
        )
    finally:
        population_structure_holdout.population_structure_holdout_payload = original
    return pd.DataFrame(recorded["components"])


def _read_donor_social_security_check(path: Path) -> pd.DataFrame:
    tool = _load_tool("check_us_donor_social_security")
    descriptor = os.open(path, os.O_RDONLY)
    try:
        person, _weights, _sha256 = tool._load_release_h5(descriptor, path)
    finally:
        os.close(descriptor)
    return person


def _read_acs_staging_base(path: Path) -> pd.DataFrame:
    """The local-area staging builder's ``--base-h5`` reader, which the
    preserved builder calls itself (not the wrapper's)."""

    staging = _load_tool("build_us_acs_multispine_base")
    return staging._legacy._load_base_frame(path).table("person")


def _read_post_export_probe_columns(path: Path) -> pd.DataFrame:
    """The post-export probe's reader of a release's QRF output columns."""

    probe = _load_tool("probe_us_post_export")
    frame = probe.source_columns_frame(
        path, _BUILD_NAMES, sampler=probe.load_sampler(), chunk_bytes=1 << 20
    )
    return frame.table("person")


@pytest.mark.parametrize(
    "read_person_table",
    [
        _read_national_load_frame,
        _read_puf_support_load_frame,
        _read_load_us_frame,
        _read_legacy_calibrated,
        _read_legacy_calibrated_columns,
        _read_us_base_frame,
        _read_selection_source,
        _read_population_structure_holdout,
        _read_donor_social_security_check,
        _read_acs_staging_base,
        _read_post_export_probe_columns,
    ],
    ids=[
        "national_load_frame",
        "puf_support_load_frame",
        "load_us_frame",
        "load_legacy_calibrated_us_h5",
        "load_legacy_calibrated_us_h5_columns",
        "read_us_base_frame",
        "selection_source_h5",
        "population_structure_holdout_from_h5",
        "donor_social_security_check",
        "acs_staging_base_h5",
        "post_export_probe_columns",
    ],
)
def test_release_readers_return_the_build_names(read_person_table, tmp_path):
    for names in ("build", "stored"):
        path = _write_table_layout(tmp_path / f"release_{names}.h5", names)
        _assert_build_names(read_person_table(path))


# --- Projected years ------------------------------------------------------------


def _local_year_over_a_base(tmp_path: Path, names: str) -> tuple[Path, Path, dict]:
    """A local-area base storing the four amounts under the ``names`` names,
    and its 2026 year written by ``write_local_year``; with the row counts."""

    from microcosm.build import us_annual_static_aging as annual
    from microcosm.frame.materialize import engine_tables
    from test_support.microcosm_build.us_annual_local import (
        default_households,
        local_frame,
        write_local_base,
    )

    base_frame = local_frame(default_households())
    rows = len(base_frame.table("person"))
    person = base_frame.table("person").assign(
        **{
            REPORTED_SOCIAL_SECURITY_NAMES[name] if names == "stored" else name: (
                np.linspace(0.0, 9_000.0, rows)
            )
            for name in _BUILD_NAMES
        }
    )
    base_path = write_local_base(
        tmp_path / f"local_base_{names}.h5",
        base_frame.replace_tables(person=person),
    )
    base = annual.read_local_base(base_path, 2024)
    _assert_build_names_present(base.frame.table("person"))
    projected = annual.projected_local_frame(
        engine_tables(base.frame, weighted_entities=("household",)), base.frame
    )
    path = tmp_path / f"microcosm_us_2026_acs_local_{names}.h5"
    annual.write_local_year(
        projected,
        path,
        2026,
        root_attributes=base.root_attributes,
        columns=base.columns,
    )
    counts = {entity: len(base.frame.table(entity)) for entity in US_SCHEMA.entities}
    return base_path, path, counts


def test_projected_years_store_the_reported_social_security_names(tmp_path):
    """The national projection's ``_write_year`` and the local-area line's
    ``write_local_year`` store the ``_reported`` names, on a base that stored
    either set of names."""

    from microcosm.build import us_annual_static_aging as annual
    from microcosm.data.stored_inputs import h5_stored_tables

    tables = _tables("build")
    national = tmp_path / "microcosm_us_2026.h5"
    receipt = annual._write_year(national, tables, 2026)
    assert receipt["native_loader"] is True
    stored = list(h5_stored_tables(national)["person"])
    assert [name for name in stored if "social_security" in name] == list(_STORED_NAMES)

    for names in ("build", "stored"):
        _base, path, _rows = _local_year_over_a_base(tmp_path, names)
        stored = list(h5_stored_tables(path)["person"])
        assert [name for name in stored if "social_security" in name] == list(
            _STORED_NAMES
        )


@pytest.mark.parametrize("names", ["build", "stored"])
def test_the_annual_checks_take_a_projected_year_over_a_base_of_either_names(
    tmp_path, names
):
    """``microcosm.data.annual_projections`` checks that each projected year
    keeps its base's columns. A base written before the ``_reported`` names
    stores the build names, and its projected years store the ``_reported``
    ones: the national and local-area checks accept that, and a projected year
    that keeps its base's own names, and still refuse another column."""

    from microcosm.build import us_annual_static_aging as annual
    from microcosm.data import annual_projections

    base = _write_table_layout(tmp_path / f"microcosm_us_2024_{names}.h5", names)
    national = tmp_path / f"microcosm_us_2026_{names}.h5"
    annual._write_year(national, _tables(names), 2026)
    counts = {entity: len(table) for entity, table in _tables(names).items()}
    annual_projections._check_native_identity(base, national, 2026, {"rows": counts})
    kept = tmp_path / f"microcosm_us_2026_{names}_kept_names.h5"
    with pd.HDFStore(kept, mode="w") as store:
        for entity, table in _tables(names).items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([2026]), format="table")
    annual_projections._check_native_identity(base, kept, 2026, {"rows": counts})
    other = _tables(names)
    other["person"] = other["person"].rename(columns={"age": "age_in_years"})
    other_path = tmp_path / "other.h5"
    annual._write_year(other_path, other, 2026)
    with pytest.raises(ValueError, match="native columns differ"):
        annual_projections._check_native_identity(
            base, other_path, 2026, {"rows": counts}
        )

    local_base, local_year, rows = _local_year_over_a_base(tmp_path, names)
    annual_projections._check_fixed_native_identity(
        local_base, local_year, 2026, 2024, {"rows": rows}
    )


def test_the_annual_candidate_reads_a_projected_year_over_a_base_of_the_build_names(
    tmp_path,
):
    """An annual candidate whose base year stores the build names, and whose
    projected year stores the ``_reported`` names, with each year's columns
    record naming the file's own columns, loads; every year reaches
    policyengine-us under the ``_reported`` names."""

    import json

    from microcosm.build.pinned_inputs import sha256_of_file
    from microcosm.build.us_annual_candidate import (
        load_uncertified_us_annual_candidate,
    )

    base_key, projected_key = "populace_us_2024", "microcosm_us_2025"
    artifacts = {}
    for key, year, names in (
        (base_key, 2024, "build"),
        (projected_key, 2025, "stored"),
    ):
        tables = _tables(names)
        path = tmp_path / f"{key}.h5"
        with pd.HDFStore(path, mode="w") as store:
            for entity, table in tables.items():
                put_frame_table(
                    store, entity, table, preferred_format="table", data_columns=True
                )
            store.put("_time_period", pd.Series([year]), format="table")
        artifacts[key] = {
            "path": path.name,
            "sha256": sha256_of_file(path),
            "year": year,
            "rows": {entity: len(table) for entity, table in tables.items()},
            "columns": {
                entity: list(table.columns) for entity, table in tables.items()
            },
        }
    manifest = {
        "schema_version": 1,
        "kind": "us_annual_static_aging_candidate",
        "status": "complete",
        "base": {
            "dataset": base_key,
            "year": 2024,
            "parent_release": "synthetic-parent",
            "path": "/earlier-builder/national.h5",
            "sha256": artifacts[base_key]["sha256"],
        },
        "model": {"version": "0.0.1", "commit": "a" * 40},
        "runtime": {
            "versions": {"microcosm-build": "0.0.2", "policyengine-us": "0.0.1"}
        },
        "settings": {"base_year": 2024, "end_year": 2025, "years": [2025]},
        "metadata": {
            "dataset_years": {base_key: {"2024": base_key, "2025": projected_key}}
        },
        "artifacts": artifacts,
    }
    (tmp_path / "annual_manifest.json").write_text(json.dumps(manifest))

    candidate = load_uncertified_us_annual_candidate(tmp_path, years=[2024, 2025])

    for year in (2024, 2025):
        person = candidate.dataset.datasets[year].person
        assert not set(_BUILD_NAMES) & set(person.columns)
        for build_name, stored_name in REPORTED_SOCIAL_SECURITY_NAMES.items():
            np.testing.assert_array_equal(
                person[stored_name].to_numpy(dtype=np.float64),
                np.asarray(_AMOUNTS[build_name]),
            )


def _assert_build_names_present(person: pd.DataFrame) -> None:
    assert set(_BUILD_NAMES) <= set(person.columns)
    assert not set(_STORED_NAMES) & set(person.columns)
