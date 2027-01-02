from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.acs_transfer as acs_transfer_runtime
import microcosm.build.us_runtime.h5_io as h5_io
import microcosm.build.us_runtime.immigration as immigration_runtime
import microcosm.build.us_runtime.post_transfer_calibration as post_transfer_calibration_runtime
import microcosm.build.us_runtime.puf_support as puf_support_runtime
import microcosm.build.us_runtime.stacked_spine as stacked_spine_module
import microcosm.build.us_runtime.us_late_producer_registry as late_producer_registry_module
import microcosm.build.us_runtime.worker_identity as worker_identity_module
from microcosm.build.frame_checkpoint import (
    load_frame_checkpoint,
    write_frame_checkpoint,
)
from microcosm.build.serialization_dtypes import (
    CANONICAL_STRING_DTYPE,
    canonicalize_frame_string_dtypes,
    canonicalize_table_string_dtypes,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR,
    CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR,
    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
)
from microcosm.build.us_runtime.education_inputs import (
    US_LLC_ELIGIBILITY_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.education_tuition import EDUCATION_FACTS
from microcosm.build.us_runtime.h5_io import (
    LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND,
    US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
    US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION,
    US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
    US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION,
    US_STACKED_POOL_OPERATOR_ORDER,
    AuthenticatedPoolH5,
    AuthenticatedPoolH5MismatchError,
    identify_us_multispine_pool_manifest,
    load_authenticated_us_multispine_pool_for_release,
    load_authenticated_us_multispine_pool_for_scoring,
    load_simulation_ready_us_multispine_pool,
    require_authenticated_us_multispine_pool_h5,
    us_multispine_pool_release_receipt,
    write_nullable_us_h5,
)
from microcosm.build.us_runtime.immigration import (
    US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN,
)
from microcosm.build.us_runtime.late_producer_dag import (
    ProducerContract,
    ProducerInput,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    spine_assembly_manifest,
    spine_provenance_counts,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    SharedColumnChangedError,
    WeightKind,
    Weights,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


@pytest.fixture(autouse=True)
def _reuse_real_worker_identity_for_manifest_checks(
    prime_primary_qrf_worker_identity: None,
) -> None:
    """Prime the real session identity unless a test requests live computation."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pool_frame() -> Frame:
    ids = np.asarray([10, 20, 30], dtype=np.int64)
    person = pd.DataFrame(
        {
            "person_id": ids,
            **{
                US_SCHEMA.membership_column(entity): ids
                for entity in US_SCHEMA.group_entities
            },
            "nullable_input": np.asarray([True, None, False], dtype=object),
        }
    )
    tables = {
        "person": person,
        **{
            entity: pd.DataFrame({US_SCHEMA.id_column(entity): ids})
            for entity in US_SCHEMA.group_entities
        },
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([2.0, 3.0, 5.0]),
                WeightKind.IMPORTANCE,
            )
        },
    )


def _pool_frame_with_object_strings_on_every_entity() -> Frame:
    """Match the assembled pool's object-backed source-string shape."""

    frame = _pool_frame()
    tables = {}
    for entity in frame.entities:
        table = frame.table(entity).copy()
        column = "PERIDNUM" if entity == "person" else f"{entity}_source_label"
        table.insert(
            0,
            column,
            pd.Series(
                [f"{entity}-0", None, f"{entity}-2"],
                index=table.index,
                dtype=object,
            ),
        )
        tables[entity] = table
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _stacked_pool_frame_with_live_immigration(
    *,
    include_zero_weight_clone: bool = False,
) -> tuple[Frame, dict[str, object]]:
    """Build a persisted-shape final stack and its real immigration receipt."""

    controls = immigration_runtime.us_immigration_controls()
    positive_draws = tuple(draw for draw in controls.humanitarian if draw.target > 0)
    acs_evidence = {
        "paroled_one_year:afghanistan": (200, 2021, "NONE", "UNDOCUMENTED"),
        "paroled_one_year:ukraine": (164, 2022, "NONE", "UNDOCUMENTED"),
        "paroled_one_year:nicaragua": (315, 2023, "NONE", "UNDOCUMENTED"),
        "paroled_one_year:venezuela": (373, 2022, "NONE", "UNDOCUMENTED"),
        "refugee": (
            412,
            2022,
            "OTHER_NON_CITIZEN",
            "LEGAL_PERMANENT_RESIDENT",
        ),
        "asylee": (
            207,
            2020,
            "OTHER_NON_CITIZEN",
            "LEGAL_PERMANENT_RESIDENT",
        ),
        "tps:venezuela": (373, 2015, "NONE", "UNDOCUMENTED"),
        "tps:el_salvador": (312, 2001, "NONE", "UNDOCUMENTED"),
        "tps:honduras": (314, 1998, "NONE", "UNDOCUMENTED"),
        "tps:nicaragua": (315, 1998, "NONE", "UNDOCUMENTED"),
        "tps:nepal": (229, 2015, "NONE", "UNDOCUMENTED"),
        "tps:other_designated": (248, 2020, "NONE", "UNDOCUMENTED"),
    }
    expected_labels = {draw.label for draw in positive_draws}
    if set(acs_evidence) != expected_labels:
        raise AssertionError(
            "Stacked H5 immigration evidence must exactly cover the positive "
            "canonical humanitarian draws."
        )

    row_count = 1 + len(positive_draws) + int(include_zero_weight_clone)
    ids = np.arange(1, row_count + 1, dtype=np.int64)
    channels = np.asarray(
        [BASE_ASEC_SUPPORT_CHANNEL]
        + [stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL] * len(positive_draws)
        + ([BASE_ASEC_SUPPORT_CHANNEL] if include_zero_weight_clone else []),
        dtype=object,
    )
    clone_indices = np.zeros(row_count, dtype=np.int64)
    source_ids = ids.copy()
    if include_zero_weight_clone:
        clone_indices[-1] = 1
        source_ids[-1] = ids[0]

    person_rows: list[dict[str, object]] = [
        {
            "PRCITSHP": 1,
            "PENATVTY": 57,
            "PEINUSYR": 0,
            "CIT": np.nan,
            "POBP": np.nan,
            "YOEP": np.nan,
            "A_AGE": 50,
            "age": 50,
            "ssn_card_type": "CITIZEN",
            "immigration_status_str": "CITIZEN",
            US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN: 50,
        }
    ]
    for draw in positive_draws:
        birth_country, arrival_year, ssn_card_type, immigration_status = acs_evidence[
            draw.label
        ]
        person_rows.append(
            {
                "PRCITSHP": np.nan,
                "PENATVTY": np.nan,
                "PEINUSYR": np.nan,
                "CIT": 5,
                "POBP": birth_country,
                "YOEP": arrival_year,
                "A_AGE": np.nan,
                "age": 50,
                "ssn_card_type": ssn_card_type,
                "immigration_status_str": immigration_status,
                US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN: 2024 - arrival_year,
            }
        )
    if include_zero_weight_clone:
        person_rows.append(dict(person_rows[0]))

    person = pd.DataFrame(person_rows)
    person.insert(0, "PERIDNUM", pd.Series([f"person-{value}" for value in ids]))
    person.insert(1, "person_id", ids)
    for entity in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(entity)] = ids
    person["nullable_input"] = np.resize(
        np.asarray([True, None, False], dtype=object),
        row_count,
    )
    person["is_incapable_of_self_care"] = True
    person["tax_unit_role_input"] = "DEPENDENT"
    person[support_channel_column("person")] = channels
    person[support_source_id_column("person")] = source_ids
    person[support_clone_index_column("person")] = clone_indices

    household_weights = np.asarray(
        [1.0]
        + [float(draw.target) for draw in positive_draws]
        + ([0.0] if include_zero_weight_clone else []),
        dtype=np.float64,
    )
    mutable = channels == stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL
    reconciled_person, reconciliation = (
        immigration_runtime.reconcile_us_immigration_humanitarian_transfer(
            person,
            weights=household_weights,
            mutable_rows=mutable,
            seed=0,
            time_period=2024,
            controls=controls,
        )
    )

    tables = {"person": reconciled_person}
    for entity in US_SCHEMA.group_entities:
        table = pd.DataFrame({US_SCHEMA.id_column(entity): ids})
        table.insert(
            0,
            f"{entity}_source_label",
            pd.Series([f"{entity}-{value}" for value in ids], dtype=object),
        )
        table[support_channel_column(entity)] = channels
        table[support_source_id_column(entity)] = source_ids
        table[support_clone_index_column(entity)] = clone_indices
        tables[entity] = table

    household = tables["household"]
    household["puma"] = "0600101"
    household["congressional_district_geoid"] = np.full(
        row_count,
        601,
        dtype=np.int64,
    )
    household["county_fips"] = "06001"

    for index, spec in enumerate(
        post_transfer_calibration_runtime.POST_TRANSFER_CALIBRATION_SPECS.values()
    ):
        tables[spec.entity][spec.target] = (
            10.0 + index + np.arange(row_count, dtype=np.float64)
        )

    assembly_tables = {
        entity: table.loc[table[support_clone_index_column(entity)].eq(0)]
        for entity, table in tables.items()
    }
    metadata = spine_assembly_manifest(
        assembly_tables,
        channels=(
            BASE_ASEC_SUPPORT_CHANNEL,
            stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL,
        ),
    )
    frame = Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                household_weights,
                WeightKind.IMPORTANCE,
            )
        },
        metadata=metadata,
    )
    return frame, reconciliation


def _semantic_string_columns(table: pd.DataFrame) -> tuple[str, ...]:
    return tuple(
        column
        for column in table.columns
        if isinstance(table[column].dtype, pd.StringDtype)
        or (
            pd.api.types.is_object_dtype(table[column].dtype)
            and pd.api.types.infer_dtype(table[column], skipna=True) == "string"
        )
    )


def test_string_canonicalization_reuses_unchanged_numeric_storage() -> None:
    source = pd.DataFrame(
        {
            "PERIDNUM": pd.Series(["1", None, "3"], dtype=object),
            "employment_income": np.asarray([10.0, 20.0, 30.0]),
        }
    )

    canonical = canonicalize_table_string_dtypes(
        source,
        boundary="fixture checkpoint load",
        table_name="person",
    )

    assert canonical is not source
    assert source["PERIDNUM"].dtype == np.dtype(object)
    assert canonical["PERIDNUM"].dtype == CANONICAL_STRING_DTYPE
    assert np.shares_memory(
        canonical["employment_income"].to_numpy(),
        source["employment_income"].to_numpy(),
    )


def test_in_place_frame_canonicalization_reuses_all_numeric_storage() -> None:
    frame = _pool_frame_with_object_strings_on_every_entity()
    numeric_storage = {
        entity: frame.table(entity)[US_SCHEMA.entity_id_column(entity)].to_numpy()
        for entity in US_SCHEMA.entities
    }

    canonical = canonicalize_frame_string_dtypes(
        frame,
        boundary="fixture checkpoint load",
        in_place=True,
    )

    assert frame.table("person")["PERIDNUM"].dtype == np.dtype(object)
    for entity in US_SCHEMA.entities:
        table = canonical.table(entity)
        assert np.shares_memory(
            table[US_SCHEMA.entity_id_column(entity)].to_numpy(),
            numeric_storage[entity],
        )
        assert all(
            table[column].dtype == CANONICAL_STRING_DTYPE
            for column in _semantic_string_columns(table)
        )


def test_in_place_frame_canonicalization_is_atomic_on_ambiguity() -> None:
    frame = _pool_frame_with_object_strings_on_every_entity()
    frame = frame.with_columns(
        "household",
        household_source_label=pd.Series(["household-0", 2, None], dtype=object),
    )

    with pytest.raises(TypeError, match="household.household_source_label"):
        canonicalize_frame_string_dtypes(
            frame,
            boundary="fixture checkpoint load",
            in_place=True,
        )

    assert frame.table("person")["PERIDNUM"].dtype == np.dtype(object)


def test_object_string_simulated_checkpoint_resume_exports_canonical_strings(
    tmp_path: Path,
) -> None:
    """Regress the exact production shape while proving loader symmetry."""

    pytest.importorskip("h5py")
    pytest.importorskip("tables")
    fresh = _pool_frame_with_object_strings_on_every_entity()
    assert fresh.table("person").columns[0] == "PERIDNUM"
    checkpoint_path = tmp_path / "simulated.checkpoint.h5"
    write_frame_checkpoint(
        checkpoint_path,
        fresh,
        metadata={"stage": "simulated"},
    )
    resumed = load_frame_checkpoint(checkpoint_path).frame

    for entity in US_SCHEMA.entities:
        string_columns = _semantic_string_columns(fresh.table(entity))
        assert string_columns
        for column in string_columns:
            assert fresh.table(entity)[column].dtype == np.dtype(object)
            assert resumed.table(entity)[column].dtype == np.dtype(object)

    for label, frame in (("fresh", fresh), ("resumed", resumed)):
        output = tmp_path / f"{label}.pool.h5"
        write_nullable_us_h5(
            frame,
            output,
            period=2024,
            artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
            publication_run_id=f"{label}-fixture-publication",
        )
        # Fixed-format HDF persists the logical ``str`` dtype but not the
        # pandas storage backend; a raw read resolves storage from the
        # environment (python without pyarrow installed, pyarrow with).  Pin
        # the persisted logical dtype, then prove the load boundary restores
        # the exact canonical dtype in either environment.
        with pd.HDFStore(output, mode="r") as store:
            for entity in US_SCHEMA.entities:
                stored = store[entity]
                string_columns = _semantic_string_columns(stored)
                assert string_columns
                for column in string_columns:
                    dtype = stored[column].dtype
                    assert isinstance(dtype, pd.StringDtype)
                    assert dtype.na_value is np.nan
                canonical = canonicalize_table_string_dtypes(
                    stored,
                    boundary="raw pool store load",
                    table_name=entity,
                )
                assert all(
                    canonical[column].dtype == CANONICAL_STRING_DTYPE
                    for column in string_columns
                )
        with pd.option_context("mode.string_storage", "python"):
            with pd.HDFStore(output, mode="r") as store:
                for entity in US_SCHEMA.entities:
                    stored = store[entity]
                    assert all(
                        stored[column].dtype == CANONICAL_STRING_DTYPE
                        for column in _semantic_string_columns(stored)
                    )
        for entity in US_SCHEMA.entities:
            string_columns = _semantic_string_columns(frame.table(entity))
            assert all(
                frame.table(entity)[column].dtype == np.dtype(object)
                for column in string_columns
            )


def test_pool_export_rejects_ambiguous_object_strings_before_replacement(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    frame = _pool_frame_with_object_strings_on_every_entity()
    frame = frame.with_columns(
        "person",
        PERIDNUM=pd.Series(
            ["person-0", 2, None],
            dtype=object,
        ),
    )
    output = tmp_path / "existing.pool.h5"
    output.write_bytes(b"previous-good-pool")

    with pytest.raises(
        TypeError,
        match=(
            "nullable US H5 export.*person.PERIDNUM.*"
            "offending value types.*builtins.int"
        ),
    ):
        write_nullable_us_h5(
            frame,
            output,
            period=2024,
            artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
        )

    assert output.read_bytes() == b"previous-good-pool"


@pytest.mark.parametrize("materializer_version", (True, 0, -1, 1.5, "2"))
def test_pool_export_rejects_invalid_materializer_versions_before_replacement(
    tmp_path: Path,
    materializer_version: object,
) -> None:
    output = tmp_path / "existing.pool.h5"
    output.write_bytes(b"previous-good-pool")

    with pytest.raises(ValueError, match="positive integer"):
        write_nullable_us_h5(
            _pool_frame(),
            output,
            period=2024,
            artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
            materializer_version=materializer_version,  # type: ignore[arg-type]
        )

    assert output.read_bytes() == b"previous-good-pool"


def test_pool_export_rejects_untyped_all_missing_objects_before_replacement(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    frame = _pool_frame_with_object_strings_on_every_entity()
    frame = frame.with_columns(
        "household",
        household_source_label=pd.Series(
            [None] * len(frame.table("household")),
            dtype=object,
        ),
    )
    output = tmp_path / "existing.pool.h5"
    output.write_bytes(b"previous-good-pool")

    with pytest.raises(
        TypeError,
        match=(
            "nullable US H5 export.*household.household_source_label.*"
            "no observed values.*declare an explicit dtype"
        ),
    ):
        write_nullable_us_h5(
            frame,
            output,
            period=2024,
            artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
        )

    assert output.read_bytes() == b"previous-good-pool"


def test_pool_export_canonicalizes_explicit_all_missing_strings(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    frame = _pool_frame_with_object_strings_on_every_entity()
    frame = frame.with_columns(
        "household",
        household_source_label=pd.Series(
            pd.NA,
            index=frame.table("household").index,
            dtype=pd.StringDtype(storage="python", na_value=pd.NA),
        ),
    )
    output = tmp_path / "typed-all-missing.pool.h5"

    write_nullable_us_h5(
        frame,
        output,
        period=2024,
        artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
    )

    with pd.HDFStore(output, mode="r") as store:
        stored = store["household"]["household_source_label"]
    assert isinstance(stored.dtype, pd.StringDtype)
    assert stored.dtype.na_value is np.nan
    assert stored.isna().all()
    with pd.option_context("mode.string_storage", "python"):
        with pd.HDFStore(output, mode="r") as store:
            repinned = store["household"]["household_source_label"]
    assert repinned.dtype == CANONICAL_STRING_DTYPE
    assert repinned.isna().all()


def test_pool_h5_load_boundary_canonicalizes_under_pyarrow_default(
    tmp_path: Path,
) -> None:
    """Raw read-back storage is environment-resolved; the load boundary owns
    the exact canonical dtype even under a pyarrow string-storage default."""

    pytest.importorskip("tables")
    pytest.importorskip("pyarrow")
    frame = _pool_frame_with_object_strings_on_every_entity()
    output = tmp_path / "pyarrow-default.pool.h5"
    write_nullable_us_h5(
        frame,
        output,
        period=2024,
        artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
    )
    with pd.option_context("mode.string_storage", "pyarrow"):
        with pd.HDFStore(output, mode="r") as store:
            stored = store["person"]
        assert stored["PERIDNUM"].dtype != CANONICAL_STRING_DTYPE
        canonical = canonicalize_table_string_dtypes(
            stored,
            boundary="pyarrow-default pool load",
            table_name="person",
        )
    assert canonical["PERIDNUM"].dtype == CANONICAL_STRING_DTYPE
    assert canonical["PERIDNUM"].iloc[0] == "person-0"
    assert pd.isna(canonical["PERIDNUM"].iloc[1])


def _fixture_geography_declaration() -> dict[str, object]:
    return {
        "anchor": "puma",
        "order": "before_gap_fill",
        "kernels": {
            "assign": "kernel:assign_us_puma_ladder",
            "validate": "kernel:us_puma_ladder_gate",
        },
        "draw": {
            "asec": {
                "universe": "puma_within_state",
                "weight": "puma_population_2020",
            },
            "congressional_district": {
                "universe": "congressional_district_within_puma",
                "weight": "block_population_overlap",
            },
            "county": {
                "universe": "county_within_puma",
                "weight": "block_population_overlap",
            },
        },
        "derive": ["puma", "congressional_district_geoid", "county_fips"],
        "assertions": [
            "observed_acs_puma_preserved",
            "geography_state_prefix_consistent",
        ],
        "ladder_source": "source:us_puma_ladder_2020",
        "congressional_district_vintage_crosswalk": {
            "source_ref": (
                "source:us_congressional_district_vintage_crosswalk_117_to_119"
            ),
            "source_vintage": "vintage:cd_117",
            "target_vintage": "vintage:cd_119",
        },
        "seed": "stream:geography_legacy",
        "default_seed": 0,
        "assign_tract": False,
        "layer_vintages": {
            "congressional_district": "vintage:cd_119",
            "county": "vintage:census_2020",
            "puma": "vintage:puma_2020",
            "tract": "vintage:census_2020",
        },
        "validation": ["puma_ladder_gate", "vintage_refusal"],
    }


def _fixture_geography_assignment(
    household: pd.DataFrame,
) -> dict[str, object]:
    clone_column = support_clone_index_column("household")
    native = household.loc[household[clone_column].eq(0)]
    household_ids = native["household_id"].to_numpy(dtype="<i8", copy=False)
    order_digest = hashlib.sha256()
    order_digest.update(b"populace-ordered-household-id-int64-le-v1\0")
    order_digest.update(
        len(household_ids).to_bytes(8, byteorder="little", signed=False)
    )
    order_digest.update(household_ids.tobytes(order="C"))

    geography_arrays = (
        household_ids,
        native["puma"].astype(np.int64).to_numpy(dtype="<i8", copy=False),
        native["congressional_district_geoid"].to_numpy(
            dtype="<i8",
            copy=False,
        ),
        native["county_fips"]
        .astype(np.int64)
        .to_numpy(
            dtype="<i8",
            copy=False,
        ),
    )
    geography_digest = hashlib.sha256()
    geography_digest.update(
        b"populace-ordered-household-geography-column-major-int64-le-v1\0"
    )
    geography_digest.update(len(native).to_bytes(8, byteorder="little", signed=False))
    for values in geography_arrays:
        geography_digest.update(values.tobytes(order="C"))

    return {
        "artifact_kind": "populace_us_stacked_household_geography_assignment",
        "schema_version": 1,
        "contract": {
            "declaration": _fixture_geography_declaration(),
            "algorithm": {
                "id": "assign_us_puma_ladder.population_weighted_overlap.v1",
                "kernel": "assign_us_puma_ladder",
                "operator": "assign_us_puma_ladder",
                "order": "before_gap_fill",
                "assign_tract": False,
            },
            "authorities": {
                "puma_ladder": {
                    "input_role": "puma_ladder",
                    "source_ref": "source:us_puma_ladder_2020",
                    "sha256": (
                        "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8"
                    ),
                },
                "congressional_district_vintage_crosswalk": {
                    "input_role": "congressional_district_vintage_crosswalk",
                    "source_ref": (
                        "source:us_congressional_district_vintage_crosswalk_117_to_119"
                    ),
                    "sha256": (
                        "a347303fff3fea145f758488c43cb94355df5a8cb5e512552b2ee3791d2aa233"
                    ),
                    "source_vintage_ref": "vintage:cd_117",
                    "source_vintage": "117th_congress",
                    "target_vintage_ref": "vintage:cd_119",
                    "target_vintage": "119th_congress",
                },
            },
            "seed": {
                "site": "legacy_puma_ladder",
                "stream": "geography_legacy",
                "value_source": "run_request.build_model_seed",
                "value": 0,
            },
        },
        "pre_assignment_household_order": {
            "column": "household_id",
            "codec": "int64_little_endian.v1",
            "row_count": len(native),
            "sha256": order_digest.hexdigest(),
        },
        "assigned_household_geography": {
            "columns": [
                "household_id",
                "puma",
                "congressional_district_geoid",
                "county_fips",
            ],
            "codec": "column_major_int64_little_endian.v1",
            "row_count": len(native),
            "sha256": geography_digest.hexdigest(),
        },
        "target_universe": {
            "district_count": 1,
            "geoids_sha256": "d" * 64,
        },
        "output": {
            "household_rows": len(native),
            "positive_congressional_district_rows": len(native),
            "unique_congressional_district_values": int(
                native["congressional_district_geoid"].nunique()
            ),
        },
        "summary": {"applied": True, "household_rows": len(native)},
        "gate": {
            "passed": True,
            "gates": {"us_puma_ladder": {"passed": True}},
        },
    }


def _fixture_stacked_sampling(
    sample_fraction: float,
) -> tuple[dict[str, object], dict[str, object]]:
    fraction_token = {
        0.01: "f001",
        0.04: "f004",
        0.10: "f010",
        0.25: "f025",
        1.00: "f100",
    }[sample_fraction]
    realized = {"asec": 2, "acs": 1}
    stack_manifest: dict[str, object] = {
        "version": 4,
        "sample_fraction": sample_fraction,
        "sample_seed": 578,
        "survey_samples": {
            channel: {
                "fraction": sample_fraction,
                "seed": 578,
                "realized_household_count": count,
            }
            for channel, count in realized.items()
        },
    }
    sampling = {
        "sample_fraction": sample_fraction,
        "fraction_token": fraction_token,
        "sample_seed": 578,
        "realized_households": realized,
        "stack_manifest_sha256": _json_sha256(stack_manifest),
    }
    return sampling, stack_manifest


def _write_ready_pool(
    tmp_path: Path,
    *,
    stacked: bool = False,
    include_zero_weight_clone: bool = False,
    sample_fraction: float = 1.0,
) -> Path:
    run_id = "fixture-publication"
    pool_path = tmp_path / "pool.h5"
    diagnostics_path = tmp_path / "pool.agreement.json"
    manifest_path = tmp_path / "pool.manifest.json"
    gate_names = (
        (
            "us_stacked_completeness",
            "us_by_origin_battery",
            "immigration_composition",
        )
        if stacked
        else ("us_spine_agreement",)
    )
    agreement_gate = {
        "passed": True,
        "gates": {
            name: {
                "passed": True,
                "failures": [],
                "details": {"fixture": True},
            }
            for name in gate_names
        },
    }
    if include_zero_weight_clone and not stacked:
        raise ValueError("Only the stacked H5 fixture may include a clone row.")
    schema_version = US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION if stacked else 4
    if stacked:
        pool_frame, immigration_reconciliation = (
            _stacked_pool_frame_with_live_immigration(
                include_zero_weight_clone=include_zero_weight_clone,
            )
        )
        dag, pool_frame = _canonical_stacked_late_dag_receipt(
            pool_frame,
            immigration_reconciliation=immigration_reconciliation,
        )
        provenance_counts = spine_provenance_counts(
            pool_frame,
            boundary="stacked H5 fixture provenance counts",
        )
    else:
        pool_frame = _pool_frame_with_object_strings_on_every_entity()
        dag = None
        provenance_counts = {"household": {"rows": pool_frame.n("household")}}
    geography_assignment = (
        _fixture_geography_assignment(pool_frame.table("household"))
        if stacked
        else None
    )
    write_nullable_us_h5(
        pool_frame,
        pool_path,
        period=2024,
        artifact_kind=US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
        publication_run_id=run_id,
        materializer_version=(
            US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION if stacked else None
        ),
        root_attributes=(
            {
                CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: (
                    geography_assignment["contract"]["authorities"][
                        "congressional_district_vintage_crosswalk"
                    ]["sha256"]
                ),
                CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: (
                    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
                ),
            }
            if geography_assignment is not None
            else None
        ),
    )
    diagnostics = {
        "artifact_kind": (US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND),
        "schema_version": schema_version,
        "simulation_ready": True,
        "publication_run_id": run_id,
        "agreement_gate": agreement_gate,
    }
    if stacked:
        diagnostics.update(
            {
                "pipeline": "us-stacked-pool",
                "semantic_kind": "stacked_terminal_gates",
                "terminal_gates": agreement_gate,
            }
        )
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest = {
        "artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
        "schema_version": schema_version,
        "status": "simulation_ready",
        "simulation_ready": True,
        "publication_run_id": run_id,
        "period": 2024,
        "operator_order": [
            "assemble",
            "clone",
            "impute",
            "derive",
            "seed",
            "simulate",
            "agreement",
        ],
        "stage_receipts": {
            stage: {"operator": stage}
            for stage in ("impute", "derive", "seed", "simulate")
        },
        "stage_checkpoints": {
            "artifact_kind": "populace_us_multispine_pool_checkpoint_provenance",
            "schema_version": 1,
            "materializer_version": 3 if not stacked else 5,
            "enabled": False,
            "agreement": {
                "source": "always_fresh",
                "cached": False,
                "terminal_verdict_persisted": False,
            },
        },
        "agreement_gate": agreement_gate,
        "provenance_counts": provenance_counts,
        "pool_h5": {
            "path": str(pool_path.resolve()),
            "sha256": _sha256(pool_path),
            "size_bytes": pool_path.stat().st_size,
            "artifact_kind": US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
            "publication_run_id": run_id,
        },
        "agreement_diagnostics": {
            "path": str(diagnostics_path.resolve()),
            "sha256": _sha256(diagnostics_path),
            "publication_run_id": run_id,
        },
    }
    if stacked:
        assert dag is not None
        assert geography_assignment is not None
        sampling, stack_manifest = _fixture_stacked_sampling(sample_fraction)
        transition_authority = (
            stacked_spine_module._late_producer_transition_authority_receipt(dag)
        )
        primary = next(
            row
            for row in dag["execution"]
            if row["producer"] == stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
        )
        config = primary["available_input_receipts"][
            "tax_unit.@primary_puf_execution_config"
        ]["binding"]
        worker_execution_authentication = (
            worker_identity_module.current_worker_execution_authentication_receipt(
                config["qrf"]["worker_execution"],
                manifest_schema_version=schema_version,
                execution_config_schema_version=config["schema_version"],
                boundary="stacked pool fixture worker",
            )
        )
        manifest.update(
            {
                "pipeline": "us-stacked-pool",
                "random_seed": 0,
                "sampling": sampling,
                "stack_manifest": stack_manifest,
                "geography_assignment": geography_assignment,
                "provenance_pins": {
                    role: {
                        "path": f"/fixture/{role}",
                        "expected_sha256": authority["sha256"],
                        "actual_sha256": authority["sha256"],
                        "size_bytes": 1,
                    }
                    for role, authority in geography_assignment["contract"][
                        "authorities"
                    ].items()
                },
                "late_producer_transition_authority_sha256": (
                    transition_authority["sha256"]
                ),
                "terminal_gates": agreement_gate,
                "operator_order": list(US_STACKED_POOL_OPERATOR_ORDER),
                "stage_receipts": {
                    "geography_assignment": geography_assignment,
                    "impute": {
                        "source_operator_chain": {
                            "late_dag_completion": dag["source_completion"],
                        },
                        "stacked_late_producer_dag": dag,
                        "stacked_post_puf_transfer": dag["post_puf_transfer"],
                    },
                },
                "worker_execution_authentication": (worker_execution_authentication),
            }
        )
        diagnostics["worker_execution_authentication"] = worker_execution_authentication
        diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
        manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
        manifest["pool_h5"]["materializer_version"] = (
            US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION
        )
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return manifest_path


def _write_gate_failed_pool(tmp_path: Path) -> Path:
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    # The scoring loader authenticates the canonical terminal gate set, so the
    # failed fixture must carry the real gates with one of them flipped.
    failed_gate = json.loads(json.dumps(manifest["terminal_gates"]))
    failed_gate["passed"] = False
    failed_gate["gates"]["us_stacked_completeness"] = {
        "passed": False,
        "failures": ["fixture terminal failure"],
        "details": {"fixture": False},
    }
    manifest.update(
        {
            "status": "gate_failed",
            "simulation_ready": False,
            "agreement_gate": failed_gate,
            "terminal_gates": failed_gate,
        }
    )
    diagnostics.update(
        {
            "simulation_ready": False,
            "agreement_gate": failed_gate,
            "terminal_gates": failed_gate,
        }
    )
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _canonical_late_calibration_owner_receipt(
    frame: Frame,
    spec: post_transfer_calibration_runtime.PostTransferCalibrationSpec,
) -> tuple[dict[str, object], Frame]:
    """The owner receipt of ``spec``'s calibration, and ``frame`` with the
    calibrated target set."""

    table = frame.table(spec.entity)
    channel = table[support_channel_column(spec.entity)].astype(str)
    clone_index = pd.to_numeric(
        table[support_clone_index_column(spec.entity)],
        errors="raise",
    )
    reference = (channel.eq(BASE_ASEC_SUPPORT_CHANNEL) & clone_index.eq(0)).to_numpy(
        dtype=bool
    )
    recipient = (
        channel.eq(stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL) & clone_index.eq(0)
    ).to_numpy(dtype=bool)
    weights = np.asarray(
        frame.resolve_weights(spec.entity).values,
        dtype=np.float64,
    )
    entity_ids = table[frame.schema.entity_id_column(spec.entity)].to_numpy(copy=False)
    # A transfer clears these incomes under 15 (microcosm#2105), so their
    # calibration is bounded by age. Every fixture person is an adult.
    asked_from_15 = (
        spec.entity == "person"
        and spec.target in acs_transfer_runtime.ACS_INCOME_UNIVERSE_INPUTS
    )
    constrained = spec.special_constraint != "none" or asked_from_15
    application = post_transfer_calibration_runtime.apply_post_transfer_calibration(
        frame,
        entity=spec.entity,
        family=spec.family,
        target=spec.target,
        reference_rows=reference,
        recipient_rows=recipient,
        mutable_rows=recipient,
        allowed_carrier_rows=recipient if constrained else None,
        addition_candidate_rows=recipient if constrained else None,
    )
    result_values = application.frame.table(spec.entity)[spec.target].to_numpy(
        dtype=np.float64,
        copy=True,
    )
    frame = frame.with_columns(spec.entity, **{spec.target: result_values})
    calibration = application.receipt
    scope = calibration["scope"]
    constraint: dict[str, object] = {"constraint": spec.special_constraint}
    if spec.special_constraint == "adult_care_qualifying_one_per_tax_unit":
        constraint.update(
            {
                "qualifying_mutable_rows": scope["allowed_carrier_rows"],
                "one_per_empty_tax_unit_addition_candidates": scope[
                    "addition_candidate_rows"
                ],
            }
        )
    elif spec.special_constraint == "weeks_requires_positive_unemployment_compensation":
        constraint["positive_unemployment_mutable_rows"] = scope["allowed_carrier_rows"]
    elif asked_from_15:
        constraint.update(
            {
                "income_universe_minimum_age": 15,
                "income_universe_mutable_rows": scope["allowed_carrier_rows"],
            }
        )
    owner: dict[str, object] = {
        "stage": "late_transfer",
        "reference_selection": "asec_origin_clone_0",
        "recipient_selection": "acs_origin_clone_0",
        "mutable_selection": "recipient_null_before_nonnull_after",
        "reference_rows": scope["reference_rows"],
        "recipient_rows": scope["recipient_rows"],
        "mutable_rows": scope["mutable_rows"],
        "constraint": constraint,
        "context_binding": {
            "scope": dict(scope),
            "weights_sha256": calibration["weights"]["sha256"],
            "live_output": {
                "reference_rows": int(reference.sum()),
                "recipient_rows": int(recipient.sum()),
                "reference_entity_ids_sha256": (
                    stacked_spine_module._post_transfer_entity_ids_sha256(
                        entity_ids[reference]
                    )
                ),
                "recipient_entity_ids_sha256": (
                    stacked_spine_module._post_transfer_entity_ids_sha256(
                        entity_ids[recipient]
                    )
                ),
                "reference_output_values_sha256": (
                    stacked_spine_module._post_transfer_float64_sha256(
                        result_values[reference],
                        boundary="synthetic reference calibration output",
                    )
                ),
                "recipient_output_values_sha256": (
                    stacked_spine_module._post_transfer_float64_sha256(
                        result_values[recipient],
                        boundary="synthetic recipient calibration output",
                    )
                ),
                "reference_weights_sha256": (
                    stacked_spine_module._post_transfer_float64_sha256(
                        weights[reference],
                        boundary="synthetic reference calibration weights",
                    )
                ),
                "recipient_weights_sha256": (
                    stacked_spine_module._post_transfer_float64_sha256(
                        weights[recipient],
                        boundary="synthetic recipient calibration weights",
                    )
                ),
            },
        },
        "calibration": calibration,
    }
    if spec.special_constraint == "adult_care_qualifying_one_per_tax_unit":
        owner["post_reconciliation"] = {"status": "verified_no_op"}
    return owner, frame


def _canonical_pregnancy_structural_receipt() -> dict[str, object]:
    policy = acs_transfer_runtime.acs_transfer_execution_contract_identity(
        targets=("is_pregnant",),
        derive_schedule_d=False,
    )["structural_target_policies"]["is_pregnant"]
    return {
        "policy_sha256": policy["sha256"],
        "source_person_key": "person_source_id",
        "source_persons_checked": 1,
        "physical_rows_checked": 1,
        "clone_rows_checked": 0,
        "donor_rows_checked": 1,
        "qrf_draw_source_persons": 0,
        "qrf_draw_rows": 0,
        "qrf_fanout_rows": 0,
        "preexisting_value_fanout_rows": 0,
        "ineligible_rows_assigned_false": 0,
        "donor_preexisting_domain_violation_rows": 0,
        "recipient_preexisting_domain_violation_rows": 0,
        "preexisting_clone_disagreement_source_persons": 0,
        "inconsistent_eligibility_source_persons": 0,
        "maximum_clones_per_source_person": 1,
        "final_incomplete_rows": 0,
        "final_domain_violation_rows": 0,
        "final_clone_disagreement_source_persons": 0,
        "status": "verified",
    }


def _fixture_declared_input(
    requirement: ProducerInput, available: Mapping[str, object]
) -> dict[str, object]:
    """Evidence that one declared input is filled, with synthetic content."""

    alternatives = []
    for alternative in requirement.alternatives:
        physical_evidence = []
        for column in alternative:
            is_virtual = (
                column.column.startswith("@")
                and column.column != "@resolved_weight"
                and column.entity != "frame"
            )
            key = f"{column.entity}.{column.column}"
            resource_receipt = available.get(key) if is_virtual else None
            present = not is_virtual or resource_receipt is not None
            physical_evidence.append(
                {
                    "entity": column.entity,
                    "column": column.column,
                    "value_kind": column.value_kind,
                    "required_scope": requirement.required_scope,
                    "scope_rows": 1,
                    "missing_rows": 0 if present else 1,
                    "invalid_rows": 0,
                    "status": "present" if present else "absent",
                    "content_sha256": (
                        stacked_spine_module._canonical_sha256(resource_receipt)
                        if resource_receipt is not None
                        else "2" * 64
                    ),
                    **(
                        {"weight_kind": "household_weight"}
                        if column.column == "@resolved_weight"
                        else {}
                    ),
                }
            )
        alternatives.append(physical_evidence)
    evidence = {"alternatives": alternatives}
    evidence["sha256"] = stacked_spine_module._canonical_sha256(evidence)
    return {
        "entity": requirement.entity,
        "column": requirement.column,
        "required_scope": requirement.required_scope,
        "producing_stage": requirement.producing_stage,
        "unfilled_rows": 0,
        "invalid_rows": 0,
        "evidence": evidence,
    }


def _canonical_stacked_late_dag_receipt(
    frame: Frame,
    *,
    immigration_reconciliation: dict[str, object],
) -> tuple[dict[str, object], Frame]:
    """Build a signed fixture receipt over the live canonical contracts, and
    the frame with every calibrated target set."""

    schedule = stacked_spine_module.CANONICAL_US_LATE_PRODUCER_SCHEDULE
    schedule_receipt = stacked_spine_module._json_ready(
        stacked_spine_module.us_late_producer_schedule_receipt()
    )
    source_order = [
        producer.removeprefix("source:")
        for producer in schedule.order
        if producer.startswith("source:")
    ]
    source_receipts = {
        operator: {
            "phase": "post_clone",
            "operator_order": [operator],
            "cps_source_evidence": None,
            "suboperators": [{"operator": operator}],
        }
        for operator in source_order
    }
    source_completion = {
        "phase": "post_clone",
        "operator_order": source_order,
        "cps_source_evidence": None,
        "suboperators": [
            {"operator": operator, "order_index": index}
            for index, operator in enumerate(source_order)
        ],
        "deferred_transfer_inputs": {
            "inputs": {
                column: {}
                for column in (
                    "bank_account_assets",
                    "bond_assets",
                    "stock_assets",
                )
            }
        },
    }
    late_specs = {
        spec.key: spec
        for spec in post_transfer_calibration_runtime.POST_TRANSFER_CALIBRATION_SPECS.values()
        if spec.stage == "late_transfer"
    }
    policy_sha256 = (
        post_transfer_calibration_runtime.post_transfer_calibration_policy_identity()[
            "sha256"
        ]
    )
    immigration_reconciliation = stacked_spine_module._json_ready(
        immigration_reconciliation
    )
    immigration_recipient_rows = int(immigration_reconciliation["mutable_rows"])
    immigration_producer_rows = int(immigration_reconciliation["immutable_rows"])
    group_receipts: dict[str, object] = {}
    for group in stacked_spine_module.CANONICAL_US_LATE_TRANSFER_GROUPS:
        is_immigration_group = (
            group.entity == "person" and group.family == "source_operator_immigration"
        )
        group_targets = {
            f"{group.entity}/{group.family}/{target}": {
                **(
                    {
                        "producer_roles": ["asec_source"],
                        "producer_rows": immigration_producer_rows,
                    }
                    if is_immigration_group
                    else {}
                ),
                "authorized_null_rows": (
                    immigration_recipient_rows if is_immigration_group else 0
                ),
                "imputed_rows": (
                    immigration_recipient_rows if is_immigration_group else 0
                ),
                "unmodeled_rows": 0,
                "residual_null_rows": 0,
            }
            for target in group.targets
        }
        if is_immigration_group:
            required_predictors, _optional_predictors = (
                stacked_spine_module._acs_pattern_predictor_authority(
                    entity=group.entity,
                    family_targets=group.targets,
                )
            )
            status_targets = stacked_spine_module._IMMIGRATION_TRANSFER_TARGETS
            model_targets = acs_transfer_runtime._selected_model_target_names(
                group.targets, status_targets
            )
            pattern = acs_transfer_runtime.AcsTransferPattern(
                name=acs_transfer_runtime._pattern_name(0, ()),
                observed_optional_predictors=(),
                predictors=required_predictors,
                seed=0,
                weight_kind="design",
                donor_rows=immigration_producer_rows,
                recipient_rows=immigration_recipient_rows,
                target_regimes=tuple(
                    (model_target, "positive_only") for model_target in model_targets
                ),
            )
            for target in status_targets:
                key = f"{group.entity}/{group.family}/{target}"
                record = acs_transfer_runtime.AcsImputedInput(
                    column=target,
                    entity=group.entity,
                    family=group.family,
                    donor_spine="synthetic_stacked_h5_fixture",
                    donor_channel="asec",
                    predictors=pattern.predictors,
                    seed=pattern.seed,
                    weight_kind=pattern.weight_kind,
                    patterns=(pattern,),
                    imputed_recipient_rows=immigration_recipient_rows,
                    reconciliation=immigration_reconciliation,
                )
                group_targets[key]["qrf_pattern_evidence"] = (
                    stacked_spine_module._acs_imputed_pattern_evidence(record)
                )
                group_targets[key]["post_transfer_reconciliation"] = dict(
                    immigration_reconciliation
                )
        pregnancy_key = f"{group.entity}/{group.family}/is_pregnant"
        if pregnancy_key in group_targets:
            group_targets[pregnancy_key]["structural_policy"] = (
                _canonical_pregnancy_structural_receipt()
            )
        calibrated_keys = sorted(set(group_targets) & set(late_specs))
        for key in calibrated_keys:
            group_targets[key]["post_transfer_calibration"], frame = (
                _canonical_late_calibration_owner_receipt(frame, late_specs[key])
            )
        group_receipts[group.name] = {
            "producer": group.name,
            "entity": group.entity,
            "family": group.family,
            "ordered_targets": list(group.targets),
            "targets": group_targets,
            "post_transfer_calibration": {
                "policy_sha256": policy_sha256,
                "target_count": len(calibrated_keys),
                "targets": calibrated_keys,
            },
        }
    group_by_name = {
        group.name: group
        for group in stacked_spine_module.CANONICAL_US_LATE_TRANSFER_GROUPS
    }
    canonical_family = {
        (entity, target): family
        for entity, families in (
            stacked_spine_module.CANONICAL_STACKED_POST_PUF_TRANSFER_SURFACE.items()
        )
        for family, targets in families.items()
        for target in targets
    }
    aggregate_targets = {
        f"{group.entity}/{canonical_family[(group.entity, target)]}/{target}": (
            group_receipts[group.name]["targets"][
                f"{group.entity}/{group.family}/{target}"
            ]
        )
        for group in stacked_spine_module.CANONICAL_US_LATE_TRANSFER_GROUPS
        for target in group.targets
    }
    transfer = {
        "authority": dict(stacked_spine_module.stacked_spine_authority_receipt()),
        "producer_schedule": schedule_receipt,
        "producer_execution_order": [
            producer
            for producer in schedule.order
            if producer != stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
        ],
        "acs_retirement_removals": {
            "people": 0,
            "weighted_dollars": 0.0,
            "roth_ira_returns": 0,
            "roth_ira_weighted_dollars": 0.0,
        },
        "groups": group_receipts,
        "targets": aggregate_targets,
        "completion": {
            "status": "complete",
            "group_count": 19,
            "target_count": 74,
            "residual_null_rows": 0,
        },
    }
    input_frame_sha256 = "1" * 64
    previous_sha256 = stacked_spine_module._late_execution_genesis_sha256(
        producer_schedule_sha256=schedule_receipt["payload_sha256"],
        input_frame_sha256=input_frame_sha256,
    )
    execution = []
    for index, producer_name in enumerate(schedule.order):
        contract = stacked_spine_module.CANONICAL_US_LATE_PRODUCER_REGISTRY[
            producer_name
        ]
        if contract.kind == "acs_earnings_universe":
            available = (
                stacked_spine_module._late_acs_earnings_universe_resource_receipts()
            )
        elif contract.kind == "primary_puf":
            available = stacked_spine_module.stacked_late_primary_resource_receipts(
                pd.DataFrame({"fixture_donor": [1.0]}),
                primary_qrf_checkpoint_identity_sha256="5" * 64,
                clone_attachment_fraction=1.0,
                clone_attachment_seed=578,
                seed=0,
                n_estimators=100,
                fit_records_enabled=True,
                tail_bound_diagnostics_enabled=True,
            )
        elif contract.kind == "post_clone_source":
            available = stacked_spine_module._late_source_resource_receipts(
                producer_name=producer_name,
            )
        elif contract.kind == "source_finalizer":
            available = {
                f"person.@source_receipt:{operator}": (
                    stacked_spine_module._late_available_input_receipt(
                        producer=producer_name,
                        entity="person",
                        column=f"@source_receipt:{operator}",
                        rows=1,
                        binding={
                            "resource_kind": "source_operator_receipt",
                            "schema_version": 1,
                            "source_operator": operator,
                            "source_receipt_sha256": (
                                stacked_spine_module._canonical_sha256(source_receipt)
                            ),
                        },
                    )
                )
                for operator, source_receipt in source_receipts.items()
            }
            available.update(
                stacked_spine_module._late_source_finalizer_resource_receipts()
            )
        elif contract.kind == "late_transfer":
            group = group_by_name[producer_name]
            available = stacked_spine_module._late_transfer_resource_receipts(
                group_name=group.name,
                entity=group.entity,
                family=group.family,
                targets=group.targets,
                seed=0,
                n_estimators=100,
                max_targets_per_fit=(
                    stacked_spine_module.DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT
                ),
                target_bank=None,
            )
        else:
            available = {}
        declared_inputs = [
            _fixture_declared_input(requirement, available)
            for requirement in contract.inputs
        ]
        output_surface = [
            {
                "entity": output.entity,
                "column": output.column,
                "coverage_scope": output.coverage_scope,
                "status": "present",
                "content_sha256": "3" * 64,
                **({} if output.entity == "frame" else {"scope_rows": 1}),
                **(
                    {"weight_kind": "household_weight"}
                    if output.column == "@resolved_weight"
                    else {}
                ),
            }
            for output in contract.outputs
        ]
        if contract.kind == "acs_earnings_universe":
            producer_receipt = {"fixture": "acs_earnings_universe"}
        elif contract.kind == "primary_puf":
            producer_receipt = {
                "primary_resource_receipts_sha256": (
                    stacked_spine_module._canonical_sha256(available)
                )
            }
        elif contract.kind == "post_clone_source":
            producer_receipt = source_receipts[producer_name.removeprefix("source:")]
        elif contract.kind == "source_finalizer":
            producer_receipt = source_completion
        elif contract.kind == "late_transfer":
            producer_receipt = group_receipts[group_by_name[producer_name].name]
        else:
            producer_receipt = {}
        for output in output_surface:
            if output["column"].startswith("@source_receipt:"):
                output["content_sha256"] = stacked_spine_module._canonical_sha256(
                    producer_receipt
                )
        row = {
            "execution_index": index,
            "producer": producer_name,
            "kind": contract.kind,
            "declared_inputs": declared_inputs,
            "declared_absence_receipts": {},
            "available_input_receipts": available,
            "input_surface_sha256": stacked_spine_module._canonical_sha256(
                declared_inputs
            ),
            "output_surface": output_surface,
            "output_surface_sha256": stacked_spine_module._canonical_sha256(
                output_surface
            ),
            "producer_receipt": producer_receipt,
            "producer_receipt_sha256": stacked_spine_module._canonical_sha256(
                producer_receipt
            ),
            "previous_execution_sha256": previous_sha256,
            "status": "complete",
        }
        row["sha256"] = stacked_spine_module._canonical_sha256(row)
        previous_sha256 = row["sha256"]
        execution.append(row)
    receipt = {
        "version": stacked_spine_module.US_LATE_PRODUCER_RECEIPT_SCHEMA_VERSION,
        "producer_schedule": schedule_receipt,
        "input_frame_sha256": input_frame_sha256,
        "output_frame_sha256": "4" * 64,
        "execution_chain_sha256": previous_sha256,
        "execution": execution,
        "source_completion": source_completion,
        "post_puf_transfer": transfer,
    }
    receipt["sha256"] = stacked_spine_module._canonical_sha256(receipt)
    stacked_spine_module.validate_stacked_late_producer_receipt(
        receipt,
        boundary="canonical stacked H5 fixture",
    )
    return receipt, frame


def _strip_immigration_transfer_evidence(transfer: dict[str, object]) -> None:
    """Restore the pre-schema-10 shape of the immigration transfer targets."""

    branch_only = (
        "qrf_pattern_evidence",
        "post_transfer_reconciliation",
        "producer_roles",
        "producer_rows",
    )

    def historical(target_key: str, receipt: dict[str, object]) -> None:
        entity, family, target = target_key.split("/", 2)
        if not stacked_spine_module._is_immigration_transfer_target(
            entity=entity, family=family, target=target
        ):
            return
        for key in branch_only:
            receipt.pop(key, None)
        receipt["authorized_null_rows"] = 0
        receipt["imputed_rows"] = 0

    for group in transfer["groups"].values():
        for target_key, receipt in group["targets"].items():
            historical(target_key, receipt)
    for target_key, receipt in transfer["targets"].items():
        historical(target_key, receipt)


def _strip_income_calibration_age_evidence(transfer: dict[str, object]) -> None:
    """Restore the calibration receipts of a pool older than the under-15 rule."""

    surfaces = [group["targets"] for group in transfer["groups"].values()]
    for targets in (*surfaces, transfer["targets"]):
        for receipt in targets.values():
            constraint = receipt.get("post_transfer_calibration", {}).get("constraint")
            if constraint is not None:
                constraint.pop("income_universe_minimum_age", None)
                constraint.pop("income_universe_mutable_rows", None)


_IMMIGRATION_SOURCE_PRODUCER = "source:with_us_immigration_inputs"
_IMMIGRATION_TRANSFER_PRODUCER = "transfer:person/source_operator_immigration"
_IMMIGRATION_PRODUCERS = (_IMMIGRATION_SOURCE_PRODUCER, _IMMIGRATION_TRANSFER_PRODUCER)

#: One wage-earning CPS ASEC person record: the raw fields the immigration
#: source producer reads that the persisted fixture stack does not carry.
#: WSAL_VAL and SEMP_VAL are the schema-16 requirement #767 replaced with
#: A_LFSR, which only today's contract reads; both contracts read the rest.
_ASEC_PERSON_RECORD = {
    "WSAL_VAL": 52_000.0,
    "SEMP_VAL": 0.0,
    "A_LFSR": 1.0,
    "A_HSCOL": 0.0,
    "A_MARITL": 7.0,
    "A_MJOCC": 2.0,
    "A_SPOUSE": 0.0,
    "CAID": 2.0,
    "CHAMPVA": 2.0,
    "IHSFLG": 2.0,
    "MCARE": 2.0,
    "MIL": 2.0,
    "PEAFEVER": 2.0,
    "PEIO1COW": 4.0,
    "PEN_SC1": 0.0,
    "PEN_SC2": 0.0,
    "RESNSS1": 0.0,
    "RESNSS2": 0.0,
    "SPM_CAPHOUSESUB": 0.0,
    "SSI_YN": 2.0,
    "SS_YN": 2.0,
}


def _late_dag_input_frame(manifest: Mapping[str, object]) -> Frame:
    """The fixture stack plus what the immigration producers' contracts read.

    This is the frame ``_write_ready_pool(stacked=True)`` hands the fixture
    DAG builder, plus exactly the inputs the immigration source and transfer
    contracts (schema-16 and current) declare that the fixture stack does not
    carry: the raw ASEC person record on the ASEC-origin rows (the ACS spine
    has no CPS fields, so its rows stay null), ``is_female``, the person and
    household spine source ids, ``state_fips``, ACS ``TYPEHUGQ``, and the
    stack and PUF-attachment manifests in frame metadata. The transfer's
    optional predictors stay absent, so its row seals their tolerated
    absences exactly as the builder does. One frame serves every sealed row,
    so a row's input and output evidence are computed on the same frame.
    """

    frame, _reconciliation = _stacked_pool_frame_with_live_immigration()
    assert (
        spine_provenance_counts(frame, boundary="late DAG input fixture")
        == manifest["provenance_counts"]
    ), "the rebuilt fixture stack is not the one this pool persisted"
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    person = tables["person"]
    asec_person = (
        person[support_channel_column("person")]
        .astype(str)
        .eq(BASE_ASEC_SUPPORT_CHANNEL)
        .to_numpy()
    )
    for column, value in _ASEC_PERSON_RECORD.items():
        person[column] = np.where(asec_person, value, np.nan)
    person["is_female"] = (np.arange(len(person)) % 2).astype(np.float64)
    person["person_spine_source_id"] = person[
        support_source_id_column("person")
    ].to_numpy(dtype=np.float64)
    household = tables["household"]
    acs_household = (
        household[support_channel_column("household")]
        .astype(str)
        .eq(stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL)
        .to_numpy()
    )
    # Every fixture household is in PUMA 0600101 / county 06001.
    household["state_fips"] = 6.0
    household["household_spine_source_id"] = household[
        support_source_id_column("household")
    ].to_numpy(dtype=np.float64)
    household["TYPEHUGQ"] = np.where(acs_household, 1.0, np.nan)
    weights = {entity: frame.weights_for(entity) for entity in frame.weighted_entities}
    _sampling, stack_manifest = _fixture_stacked_sampling(1.0)
    # The attachment step records its manifest under the controls the
    # fixture's primary-PUF resource receipts declare (fraction 1, seed 578).
    attached = puf_support_runtime._attach_clone_arm_to_seeded_sample(
        frame,
        fraction=1.0,
        seed=578,
    )
    return Frame(
        tables,
        frame.schema,
        weights,
        frame.strata,
        mass_log=frame.mass_log,
        metadata={
            **frame.metadata,
            stacked_spine_module.STACKED_SPINE_MANIFEST_KEY: stack_manifest,
            puf_support_runtime.PUF_CLONE_ATTACHMENT_MANIFEST_KEY: attached.metadata[
                puf_support_runtime.PUF_CLONE_ATTACHMENT_MANIFEST_KEY
            ],
        },
    )


def _seal_execution_rows(
    dag: dict[str, object],
    contracts: Mapping[str, ProducerContract],
    frame: Frame,
) -> None:
    """Seal the named rows' surfaces exactly as ``run_stacked_late_producer_dag``.

    Readiness counts, tolerated-absence receipts, content-bound declared-input
    evidence, and output evidence all come from the production builders,
    computed on ``frame`` against the given contract and the row's own sealed
    available-input receipts and callback receipt. Callers re-chain digests.
    """

    for row in dag["execution"]:
        contract = contracts.get(row["producer"])
        if contract is None:
            continue
        available = row["available_input_receipts"]
        unfilled_rows, invalid_rows = stacked_spine_module._late_input_readiness_rows(
            frame,
            contract,
            available_input_receipts=available,
        )
        row["declared_inputs"] = stacked_spine_module._late_declared_input_evidence(
            frame,
            contract,
            available_input_receipts=available,
            unfilled_rows=unfilled_rows,
            invalid_rows=invalid_rows,
        )
        row["declared_absence_receipts"] = {
            receipt_id: dict(receipt)
            for receipt_id, receipt in (
                stacked_spine_module._late_declared_absence_receipts(
                    contract,
                    unfilled_rows,
                    invalid_rows=invalid_rows,
                ).items()
            )
        }
        row["output_surface"] = [
            stacked_spine_module._late_output_column_evidence(
                frame,
                output=output,
                producer_receipt=row["producer_receipt"],
            )
            for output in contract.outputs
        ]


def _rechain_late_dag(dag: dict[str, object]) -> None:
    """Re-derive every row's surface digests, the chain, and the receipt digest.

    The chain starts from the genesis digest of the receipt's own version, so
    this serves both a current receipt and a version-3 (schema-9) one.
    """

    previous_sha256 = stacked_spine_module._late_execution_genesis_sha256(
        producer_schedule_sha256=dag["producer_schedule"]["payload_sha256"],
        input_frame_sha256=dag["input_frame_sha256"],
        receipt_schema_version=dag["version"],
    )
    for row in dag["execution"]:
        row["input_surface_sha256"] = _json_sha256(row["declared_inputs"])
        row["output_surface_sha256"] = _json_sha256(row["output_surface"])
        row["producer_receipt_sha256"] = _json_sha256(row["producer_receipt"])
        row["previous_execution_sha256"] = previous_sha256
        row.pop("sha256", None)
        row["sha256"] = stacked_spine_module._canonical_sha256(row)
        previous_sha256 = row["sha256"]
    dag["execution_chain_sha256"] = previous_sha256
    dag.pop("sha256", None)
    dag["sha256"] = stacked_spine_module._canonical_sha256(dag)


def _reseal_current_pool_rows(
    manifest_path: Path,
    contracts: Mapping[str, ProducerContract],
) -> None:
    """Re-seal a current pool's named rows and re-chain its late DAG."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dag = manifest["stage_receipts"]["impute"]["stacked_late_producer_dag"]
    _seal_execution_rows(dag, contracts, _late_dag_input_frame(manifest))
    _rechain_late_dag(dag)
    manifest["late_producer_transition_authority_sha256"] = (
        stacked_spine_module._late_producer_transition_authority_receipt(dag)["sha256"]
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _immigration_row_contracts(
    *, historical: Collection[str]
) -> dict[str, ProducerContract]:
    """Use a historical contract only for the named immigration producers."""

    legacy = late_producer_registry_module.legacy_us_late_producer_contracts()
    live = stacked_spine_module.CANONICAL_US_LATE_PRODUCER_REGISTRY
    changed = _IMMIGRATION_PRODUCERS
    unknown = set(historical) - set(changed)
    if unknown:
        raise ValueError(f"{sorted(unknown)} have no distinct historical contract.")
    return {
        name: legacy.registry[name] if name in historical else live[name]
        for name in changed
    }


def _late_row(manifest_path: Path, producer: str) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dag = manifest["stage_receipts"]["impute"]["stacked_late_producer_dag"]
    return next(row for row in dag["execution"] if row["producer"] == producer)


def _evidence_columns(declared_input: Mapping[str, object]) -> set[str]:
    return {
        column["column"]
        for alternative in declared_input["evidence"]["alternatives"]
        for column in alternative
    }


def _declared_input_columns(row: Mapping[str, object]) -> set[str]:
    return set().union(*map(_evidence_columns, row["declared_inputs"]))


def _restore_declared_inputs(
    row: dict[str, object],
    contract: ProducerContract,
    *,
    added: Collection[str] = (),
    dropped: Collection[str] = (),
) -> None:
    """Give a row the historical contract's inputs, in that contract's order.

    An input both contracts read keeps its evidence. ``added`` names the ones
    only history read, and ``dropped`` the ones only today's contract reads.
    """

    carried = {
        tuple(
            declared_input[key]
            for key in ("entity", "column", "required_scope", "producing_stage")
        ): declared_input
        for declared_input in row["declared_inputs"]
    }
    row["declared_inputs"] = []
    for item in contract.inputs:
        declared_input = carried.pop(
            (item.entity, item.column, item.required_scope, item.producing_stage),
            None,
        )
        if declared_input is None:
            assert item.column in added, (row["producer"], item)
            declared_input = _fixture_declared_input(
                item, row["available_input_receipts"]
            )
        row["declared_inputs"].append(declared_input)
    unexpected = {column for _entity, column, *_ in carried} - set(dropped)
    assert not unexpected, (row["producer"], unexpected)


def _schema9_source_declarations() -> dict[str, dict[str, object]]:
    """Return what the code at 118fc86d13 said each late source step declares.

    That code printed the file itself, so nothing here follows today's steps.
    """

    path = Path(__file__).parents[2] / (
        "fixtures/us_schema_9_late_source_declarations.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _check_source_declaration(
    producer: str, declaration: dict[str, object], *, legacy: bool
) -> None:
    column = stacked_spine_module.US_LATE_SOURCE_EXECUTION_CONFIG_INPUT
    stacked_spine_module._validate_late_resource_binding(
        declaration,
        producer=producer,
        entity="person",
        column=column,
        boundary="test boundary",
        # The branch asks only whether an attested old worker came with it.
        legacy_worker_authentication=object() if legacy else None,
    )


def test_old_pools_state_the_source_declarations_of_their_own_time() -> None:
    old = _schema9_source_declarations()
    assert set(old) == {
        f"source:{operator}"
        for operator in stacked_spine_module.POOL_POST_CLONE_SOURCE_OPERATOR_ORDER
    }
    changed = set()
    for producer, declaration in old.items():
        _check_source_declaration(producer, declaration, legacy=True)
        today = stacked_spine_module._json_ready(
            stacked_spine_module._late_source_execution_config_binding(
                producer, live_runtime=False
            )
        )
        _check_source_declaration(producer, today, legacy=False)
        stage, now = declaration["source_stage_spec"], today["source_stage_spec"]
        if stage is None:
            continue
        assert stage["asset_sha256"] == (
            "1dc53ec16a9647012b2108030e5ae6576a6039ae90855484ca1b18995258fca8"
        )
        # Today's declaration under the old file's hash is a forgery.
        now["asset_sha256"] = stage["asset_sha256"]
        if today != declaration:
            changed.add(producer)
            with pytest.raises(ValueError, match="not the one sealed"):
                _check_source_declaration(producer, today, legacy=True)
    # Child support, disability benefits, energy subsidies, prior-year income and
    # workers' compensation now train on every survey person (microcosm#417).
    assert changed == {
        "source:with_us_child_support_inputs",
        "source:with_us_disability_benefits",
        "source:with_us_education_inputs",
        "source:with_us_energy_subsidy_input",
        "source:with_us_immigration_inputs",
        "source:with_us_medicare_take_up_input",
        "source:with_us_prior_year_income_inputs",
        "source:with_us_retirement_contribution_inputs",
        "source:with_us_workers_compensation",
    }


def _restore_schema9_producer_bindings(dag: dict[str, object]) -> None:
    """Restore the historical input, output, source and transfer contracts."""

    # Schema 9/16 transferred only the two immigration labels, and one set of
    # education facts. The fixture serializes each group separately in the
    # execution and aggregate receipts.
    clock = US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN
    new_targets = {
        f"person/source_operator_immigration/{clock}": clock,
        **{
            f"person/source_operator_education_inputs/{column}": column
            for column in US_LLC_ELIGIBILITY_OUTPUT_COLUMNS
        },
    }
    transfer = dag["post_puf_transfer"]
    for label in new_targets:
        del transfer["targets"][label]
    transfer["completion"]["target_count"] = len(transfer["targets"])

    # A schema-9/16 pool predates the public-pension leaves on late transfer
    # retirement-predictor inputs and carries the historical 3-component
    # transfer execution contract.
    legacy_excluded_transfer_cols = {
        ("person", "tax_exempt_disability_benefits"),
        ("person", "taxable_public_pension_income"),
        ("person", "tax_exempt_public_pension_income"),
        ("person", clock),
    }
    # Schema 9/16 read the model input rental_income, itself a primary-PUF
    # output, where today's donor predictor reads the survey's RNT_VAL.
    survey_columns = set(acs_transfer_runtime.ACS_TRANSFER_SURVEY_COMPONENT_INPUTS)
    legacy = late_producer_registry_module.legacy_us_late_producer_contracts()
    transfer_model_config_col = stacked_spine_module.US_LATE_TRANSFER_MODEL_CONFIG_INPUT
    rewritten_transfer_rows = 0
    for row in dag["execution"]:
        # The primary fit wrote person tuition alone. The survey step made
        # every education fact.
        new_outputs = (
            EDUCATION_FACTS
            if row["producer"] == stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
            else (*new_targets.values(), "tax_exempt_disability_benefits")
        )
        row["output_surface"] = [
            output
            for output in row["output_surface"]
            if output["entity"] != "person" or output["column"] not in new_outputs
        ]
        if not str(row.get("producer", "")).startswith("transfer:"):
            continue
        for label in new_targets.keys() & row["producer_receipt"]["targets"].keys():
            for group in (row["producer_receipt"], transfer["groups"][row["producer"]]):
                group["ordered_targets"].remove(new_targets[label])
                del group["targets"][label]
        model_config_shas: dict[tuple[str, str], str] = {}
        for receipt_key, receipt_val in row["available_input_receipts"].items():
            if not receipt_key.endswith(f".{transfer_model_config_col}"):
                continue
            if not isinstance(receipt_val, dict):
                continue
            entity = receipt_key.split(".", 1)[0]
            model_binding = receipt_val["binding"]
            model_binding["ordered_targets"] = [
                target
                for target in model_binding["ordered_targets"]
                if target not in new_targets.values()
            ]
            model_binding["transfer_execution_contract"] = (
                stacked_spine_module._legacy_late_transfer_execution_contract_identity(
                    targets=model_binding["ordered_targets"]
                )
            )
            receipt_val["binding_sha256"] = stacked_spine_module._canonical_sha256(
                model_binding
            )
            model_config_shas[(entity, transfer_model_config_col)] = (
                stacked_spine_module._canonical_sha256(receipt_val)
            )
        row["declared_inputs"] = [
            declared_input
            for declared_input in row["declared_inputs"]
            if (declared_input["entity"], declared_input["column"])
            not in legacy_excluded_transfer_cols
            and not survey_columns & _evidence_columns(declared_input)
        ]
        for declared_input in row["declared_inputs"]:
            evidence = declared_input["evidence"]
            changed = False
            new_alternatives = []
            for alternative in evidence["alternatives"]:
                filtered_alt = []
                for column in alternative:
                    col_key = (column["entity"], column["column"])
                    if col_key in legacy_excluded_transfer_cols:
                        changed = True
                        continue
                    if col_key in model_config_shas:
                        column["content_sha256"] = model_config_shas[col_key]
                        changed = True
                    filtered_alt.append(column)
                if filtered_alt:
                    new_alternatives.append(filtered_alt)
            if changed:
                evidence["alternatives"] = new_alternatives
                evidence["sha256"] = _json_sha256({"alternatives": new_alternatives})
        _restore_declared_inputs(
            row,
            legacy.registry[row["producer"]],
            added=("rental_income", "@effective:optional_investment_income"),
            dropped=EDUCATION_FACTS,
        )
        rewritten_transfer_rows += 1
    assert rewritten_transfer_rows > 0

    # Every late source step states what it declared then.
    declarations = _schema9_source_declarations()
    source_config_column = stacked_spine_module.US_LATE_SOURCE_EXECUTION_CONFIG_INPUT
    source_config_key = f"person.{source_config_column}"
    # What each step reads today and didn't then. A contract can name a column
    # twice: as an input, and as an output of the primary fit.
    new_inputs = {
        "source:impute_us_housing_assistance_to_puf_support": {
            "@effective:spm_unit_tenure_type"
        },
        "source:with_us_retirement_contribution_inputs": {
            *(
                f"{prefix}{column}"
                for column in (
                    late_producer_registry_module.US_LATE_RETIREMENT_PUF_TARGETS
                )
                for prefix in ("", "@effective:")
            ),
            "sstb_self_employment_income_before_lsr",
            "@effective:sstb_earned_income",
        },
        "source:with_us_education_inputs": {
            f"{prefix}{column}"
            for column in (*EDUCATION_FACTS, "education_student")
            for prefix in ("", "@effective:")
        },
    }
    rewritten_source_rows = 0
    for row in dag["execution"]:
        if row.get("kind") != "post_clone_source":
            continue
        if row["producer"] in new_inputs:
            _restore_declared_inputs(
                row,
                legacy.registry[row["producer"]],
                dropped=new_inputs[row["producer"]],
            )
        source_config_receipt = row["available_input_receipts"][source_config_key]
        source_config_receipt["binding"] = declarations.pop(row["producer"])
        source_config_receipt["binding_sha256"] = (
            stacked_spine_module._canonical_sha256(source_config_receipt["binding"])
        )
        source_config_receipt_sha256 = stacked_spine_module._canonical_sha256(
            source_config_receipt
        )
        for declared_input in row["declared_inputs"]:
            evidence = declared_input["evidence"]
            changed = False
            for alternative in evidence["alternatives"]:
                for column in alternative:
                    if (
                        column["entity"] == "person"
                        and column["column"] == source_config_column
                    ):
                        column["content_sha256"] = source_config_receipt_sha256
                        changed = True
            if changed:
                evidence["sha256"] = _json_sha256(
                    {"alternatives": evidence["alternatives"]}
                )
        rewritten_source_rows += 1
    assert rewritten_source_rows == 16 and not declarations

    # The primary fit read the student flag only where tuition had no other
    # holder.
    (primary,) = (
        row
        for row in dag["execution"]
        if row["producer"] == stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
    )
    _restore_declared_inputs(
        primary,
        legacy.registry[primary["producer"]],
        added=("@effective:qualified_tuition_allocation_fallback",),
        dropped=("@effective:education_student",),
    )


def _restore_schema9_execution_order(dag: dict[str, object]) -> None:
    """Put the late rows, and every record of their order, in the sealed order.

    Today's schedule runs some producers at other positions than schema 16 did.
    """

    order = dag["producer_schedule"]["order"]
    rows = {row["producer"]: row for row in dag["execution"]}
    assert len(rows) == len(dag["execution"]) == len(order)
    dag["execution"] = [rows[producer] for producer in order]
    for index, row in enumerate(dag["execution"]):
        row["execution_index"] = index

    completion = dag["source_completion"]
    operators = [
        producer.removeprefix("source:")
        for producer in order
        if producer.startswith("source:")
    ]
    suboperators = {row["operator"]: row for row in completion["suboperators"]}
    assert set(suboperators) == set(operators)
    completion["operator_order"] = operators
    completion["suboperators"] = [
        {**suboperators[operator], "order_index": index}
        for index, operator in enumerate(operators)
    ]
    rows[stacked_spine_module.US_LATE_SOURCE_FINALIZER_STAGE]["producer_receipt"] = (
        deepcopy(completion)
    )

    dag["post_puf_transfer"]["producer_execution_order"] = [
        producer
        for producer in order
        if producer != stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
    ]


def _rewrite_as_legacy_relocated_worker_pool(
    manifest_path: Path,
    *,
    historical_contract: bool = True,
    current_surface_producers: Collection[str] = (),
) -> tuple[dict[str, object], dict[str, object]]:
    """Re-sign the tiny fixture with the frozen schema-9 worker binding.

    With ``historical_contract`` (the default), restore the historical
    pension, tenure and clock surfaces and seal the immigration execution
    rows with the production row builder against their schema-16 contracts.
    ``current_surface_producers`` seals the named
    ones against today's contract instead: the stale surface the loader must
    refuse.

    ``historical_contract=False`` keeps today's schedule, operator order, and
    immigration evidence and only lowers the version numbers: the forgery a
    real schema-9 pool can never be, which the loader must refuse.
    """

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dag = manifest["stage_receipts"]["impute"]["stacked_late_producer_dag"]
    primary = next(
        row
        for row in dag["execution"]
        if row["producer"] == stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
    )
    available = primary["available_input_receipts"]
    config_receipt = available["tax_unit.@primary_puf_execution_config"]
    config = config_receipt["binding"]
    recorded_executable = (
        "/Users/maxghenis/PolicyEngine/_worktrees/microcosm-c26-build/.venv/bin/python"
    )
    try:
        from microcosm.build.us_runtime import worker_identity
    except ImportError:
        live_legacy_worker = (
            stacked_spine_module._late_primary_qrf_worker_execution_binding()
        )
        semantic_identity = {
            "worker_module": {"name": live_legacy_worker["module"]},
            "argv_template": [
                "{python_interpreter}",
                *live_legacy_worker["argv_template"][1:],
            ],
            "environment": live_legacy_worker["environment"],
            "transitive_environment_code_sha256": "0" * 64,
        }
    else:
        semantic_identity = deepcopy(
            worker_identity.primary_qrf_worker_semantic_identity(
                uv_lock_sha256=(
                    "27f47e385cfa35e2644a37410d1804b361ad9aee123577551c8421547bda65ee"
                )
            )
        )
    legacy_environment = (
        worker_identity_module.legacy_primary_qrf_worker_execution_binding(
            semantic_identity=semantic_identity
        )["environment"]
    )
    recorded_worker = {
        "module": semantic_identity["worker_module"]["name"],
        "argv_template": [
            recorded_executable,
            *semantic_identity["argv_template"][1:],
        ],
        "interpreter": {
            "executable": recorded_executable,
            "resolved_executable": str(Path(sys.executable).resolve()),
            "implementation": sys.implementation.name,
            "cache_tag": sys.implementation.cache_tag,
            "version": list(sys.version_info[:3]),
        },
        "environment": legacy_environment,
    }
    config["schema_version"] = 4
    config["qrf"]["worker_execution"] = recorded_worker
    # A schema-4 pool predates the recipient-share bound and records none.
    config["qrf"].pop("recipient_share_bound")
    # It predates the donor-level pin too (microcosm#1248) and records none.
    config["qrf"].pop("donor_level_pin")
    # And the owner property tax carry (microcosm#2242).
    config["qrf"].pop("owner_property_tax_carry")
    # The attested pool used the percentile alone to select tail donors.
    # Its controls are written out here, so a key added to today's controls
    # can't slip into the old pool as well.
    tail = config["capital_gains_tail"]
    tail["concentration_gate"] = {
        "schema_version": 2,
        "selection_quantile": 0.995,
        "selection_comparison": "strictly_greater_than",
        "reference_quantile": 0.999,
        "recipient_capital_gains_topcode": 1_999_998.0,
        "positive_mass_five_x_target": 1_270_900_000_000.0,
        "worsening_share_tolerance": 1e-9,
        "ordered_recipient_agi_proxy_columns": [
            "employment_income_before_lsr",
            "self_employment_income_before_lsr",
            "taxable_interest_income",
            "qualified_dividend_income",
            "non_qualified_dividend_income",
            "short_term_capital_gains",
            "long_term_capital_gains_before_response",
        ],
        "ordered_joint_vector_columns": [
            "short_term_capital_gains",
            "long_term_capital_gains_before_response",
            "long_term_capital_gains_on_collectibles",
            "non_sch_d_capital_gains",
            "unrecaptured_section_1250_gain",
        ],
        "recipient_owned_candidate_overlap": [
            "domestic_production_ald",
            "first_home_mortgage_balance",
            "first_home_mortgage_origination_year",
            "health_savings_account_ald",
            "second_home_mortgage_balance",
            "second_home_mortgage_origination_year",
        ],
        "top_k": 100,
        "max_top_share": 0.75,
        "min_nonzero_records": 500,
        "reviewed_exclusions": {},
    }
    tail["support_contract"]["required_minimum"] = (
        "selected_q99_5_tail_donor_count_in_filing_status"
    )
    # A schema-9/16 pool predates the public-pension split (microcosm#1068) and
    # the two education totals: it drew person tuition.
    config["qrf"]["person_outputs"] = list(
        stacked_spine_module._LEGACY_SCHEMA_9_PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS
    )
    config_receipt["binding_sha256"] = _json_sha256(config)
    config_receipt_sha256 = _json_sha256(config_receipt)

    checkpoint_receipt = available.get("tax_unit.@primary_qrf_checkpoint")
    checkpoint_receipt_sha256: str | None = None
    if isinstance(checkpoint_receipt, dict):
        checkpoint_binding = checkpoint_receipt["binding"]
        checkpoint_binding["checkpoint_schema_version"] = 6
        checkpoint_binding["target_order"] = list(
            stacked_spine_module._LEGACY_SCHEMA_9_PRIMARY_QRF_TARGET_ORDER
        )
        checkpoint_binding["target_order_sha256"] = (
            stacked_spine_module._LEGACY_SCHEMA_9_PRIMARY_QRF_TARGET_ORDER_SHA256
        )
        checkpoint_receipt["binding_sha256"] = _json_sha256(checkpoint_binding)
        checkpoint_receipt_sha256 = _json_sha256(checkpoint_receipt)

    # A schema-9/16 pool predates housing-tenure conditioning inputs and
    # public-pension allocation on the primary-PUF stage and sealed the
    # historical 118-input readiness surface and 57-output person surface.
    primary["declared_inputs"] = [
        declared_input
        for declared_input in primary["declared_inputs"]
        if (declared_input["entity"], declared_input["column"])
        not in {
            ("household", "@effective:housing_tenure_household"),
            ("spm_unit", "@effective:housing_tenure_spm_unit"),
            (
                "person",
                "@effective:person_output_allocation_basis:taxable_public_pension_income",
            ),
            (
                "person",
                "@effective:person_output_allocation_basis:taxable_federal_pension_income",
            ),
        }
    ]
    primary["output_surface"] = [
        output
        for output in primary["output_surface"]
        if (output["entity"], output["column"])
        not in {
            ("person", "taxable_public_pension_income"),
            ("person", "taxable_federal_pension_income"),
        }
    ]
    for declared_input in primary["declared_inputs"]:
        evidence = declared_input["evidence"]
        changed = False
        for alternative in evidence["alternatives"]:
            for column in alternative:
                if (
                    column["entity"] == "tax_unit"
                    and column["column"] == "@primary_puf_execution_config"
                ):
                    column["content_sha256"] = config_receipt_sha256
                    changed = True
                elif (
                    checkpoint_receipt_sha256 is not None
                    and column["entity"] == "tax_unit"
                    and column["column"] == "@primary_qrf_checkpoint"
                ):
                    column["content_sha256"] = checkpoint_receipt_sha256
                    changed = True
        if changed:
            evidence["sha256"] = _json_sha256(
                {"alternatives": evidence["alternatives"]}
            )
    primary["producer_receipt"]["primary_resource_receipts_sha256"] = _json_sha256(
        available
    )

    # A schema-9 pool sealed the historical schedule, not a version-downgraded
    # copy of today's: install the frozen content real pools carry, and give
    # the immigration targets the ordinary transfer receipts they had before
    # the paired reconciliation and QRF evidence existed.
    if historical_contract:
        schedule = json.loads(
            json.dumps(
                dict(
                    late_producer_registry_module.legacy_us_late_producer_schedule_receipt()
                )
            )
        )
        dag["producer_schedule"] = schedule
        _restore_schema9_execution_order(dag)
        _strip_immigration_transfer_evidence(dag["post_puf_transfer"])
        _strip_income_calibration_age_evidence(dag["post_puf_transfer"])
        for row in dag["execution"]:
            group_receipt = dag["post_puf_transfer"]["groups"].get(row["producer"])
            if group_receipt is not None:
                row["producer_receipt"] = json.loads(json.dumps(group_receipt))
        # The readiness builder validates resources against live bindings.
        # Seal the historical input lists while those bindings still validate,
        # then replace the bindings and their hashes in the sealed evidence.
        _seal_execution_rows(
            dag,
            _immigration_row_contracts(
                historical=set(_IMMIGRATION_PRODUCERS) - set(current_surface_producers)
            ),
            _late_dag_input_frame(manifest),
        )
        _restore_schema9_producer_bindings(dag)
        manifest["operator_order"] = list(h5_io._SCHEMA9_STACKED_POOL_OPERATOR_ORDER)
    else:
        schedule = dag["producer_schedule"]
        schedule["schema_version"] = 16
        schedule["execution_receipt_contract"]["version"] = 3
        schedule["execution_receipt_contract"]["transition_authority"]["version"] = 1
        schedule["payload_sha256"] = _json_sha256(
            {
                key: value
                for key, value in schedule.items()
                if key
                not in {
                    "payload_sha256",
                    "producer_count",
                    "source_producer_count",
                    "transfer_group_count",
                    "transfer_target_count",
                    "status",
                }
            }
        )
    dag["post_puf_transfer"]["producer_schedule"] = json.loads(json.dumps(schedule))
    dag["post_puf_transfer"]["authority"] = (
        stacked_spine_module._legacy_stacked_authority_receipt()
    )
    dag["version"] = 3
    previous_sha256 = _json_sha256(
        {
            "receipt_schema_version": 3,
            "producer_schedule_sha256": dag["producer_schedule"]["payload_sha256"],
            "input_frame_sha256": dag["input_frame_sha256"],
        }
    )
    for row in dag["execution"]:
        row["input_surface_sha256"] = _json_sha256(row["declared_inputs"])
        row["output_surface_sha256"] = _json_sha256(row["output_surface"])
        row["producer_receipt_sha256"] = _json_sha256(row["producer_receipt"])
        row["previous_execution_sha256"] = previous_sha256
        row.pop("sha256", None)
        row["sha256"] = stacked_spine_module._canonical_sha256(row)
        previous_sha256 = row["sha256"]
    dag["execution_chain_sha256"] = previous_sha256
    dag.pop("sha256", None)
    dag["sha256"] = stacked_spine_module._canonical_sha256(dag)
    manifest["stage_receipts"]["impute"]["stacked_post_puf_transfer"] = json.loads(
        json.dumps(dag["post_puf_transfer"])
    )
    manifest["stage_receipts"]["impute"]["source_operator_chain"][
        "late_dag_completion"
    ] = json.loads(json.dumps(dag["source_completion"]))
    transition_authority = {
        "authority_id": stacked_spine_module.US_LATE_PRODUCER_TRANSITION_AUTHORITY_ID,
        "version": 1,
        "receipt_sha256": dag["sha256"],
        "producer_schedule_sha256": dag["producer_schedule"]["payload_sha256"],
        "input_frame_sha256": dag["input_frame_sha256"],
        "output_frame_sha256": dag["output_frame_sha256"],
        "execution_chain_sha256": dag["execution_chain_sha256"],
    }
    transition_authority["sha256"] = _json_sha256(transition_authority)
    manifest["late_producer_transition_authority_sha256"] = transition_authority[
        "sha256"
    ]
    manifest["schema_version"] = 9
    manifest.pop("worker_execution_authentication", None)

    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    diagnostics["schema_version"] = 9
    diagnostics.pop("worker_execution_authentication", None)
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return recorded_worker, semantic_identity


def _write_legacy_worker_attestation(
    manifest_path: Path,
    *,
    recorded_worker: dict[str, object],
    semantic_identity: dict[str, object],
    sealed_pool_h5_sha256: str | None = None,
) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    attestation = {
        "artifact_kind": "populace_us_worker_identity_compatibility_attestation",
        "schema_version": 1,
        "plan_signature": {
            "gate": "owner-authorization:c27-root-cause:2026-09-03",
            "plan_sha256": (
                "0a3409cfe1560d56a78ecc9acf012abaeb32621af278d745b674ebf1bee32cf6"
            ),
            "prompt_sha256": (
                "9c1e4508f24d0915c1f3a2942723d3c219c990679227c7d0a315295d5e76efa2"
            ),
            "checklist_sha256": (
                "5ee1f5fb40387cb690c2e85b32b6bd5abed78200f367c253e517a3917c417238"
            ),
            "evidence_sha256": (
                "85345eae623d0081354d746a118c9dc5ddaa89a641238e546d8c8e9f7aabbb44"
            ),
        },
        "purpose": "scoring_only",
        "sealed_manifest_sha256": _sha256(manifest_path),
        "sealed_pool_h5_sha256": (
            sealed_pool_h5_sha256 or manifest["pool_h5"]["sha256"]
        ),
        "campaign_tree_sha": "b8819b3f",
        "uv_lock_sha256": (
            "27f47e385cfa35e2644a37410d1804b361ad9aee123577551c8421547bda65ee"
        ),
        "installed_transitive_environment_code_sha256": semantic_identity[
            "transitive_environment_code_sha256"
        ],
        "recorded_worker_execution": recorded_worker,
        "semantic_identity": semantic_identity,
        "semantic_identity_sha256": _json_sha256(semantic_identity),
        "permitted_mismatches": [
            "argv_template[0]",
            "interpreter.executable",
        ],
    }
    attestation_path = manifest_path.with_name("worker-identity-attestation.json")
    attestation_path.write_text(json.dumps(attestation), encoding="utf-8")
    return attestation_path


def _resign_worker_manifest(
    manifest_path: Path,
    mutate_worker: Callable[[dict[str, object]], None],
    *,
    current_worker_receipt: bool,
) -> dict[str, object]:
    """Re-hash the tiny fixture after a deliberate worker-binding mutation."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    impute = manifest["stage_receipts"]["impute"]
    dag = impute["stacked_late_producer_dag"]
    primary = next(
        row
        for row in dag["execution"]
        if row["producer"] == stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
    )
    available = primary["available_input_receipts"]
    config_receipt = available["tax_unit.@primary_puf_execution_config"]
    config = config_receipt["binding"]
    worker = config["qrf"]["worker_execution"]
    mutate_worker(worker)
    config_receipt["binding_sha256"] = _json_sha256(config)
    config_receipt_sha256 = _json_sha256(config_receipt)
    for declared_input in primary["declared_inputs"]:
        evidence = declared_input["evidence"]
        changed = False
        for alternative in evidence["alternatives"]:
            for column in alternative:
                if (
                    column["entity"] == "tax_unit"
                    and column["column"] == "@primary_puf_execution_config"
                ):
                    column["content_sha256"] = config_receipt_sha256
                    changed = True
        if changed:
            evidence["sha256"] = _json_sha256(
                {"alternatives": evidence["alternatives"]}
            )
    primary["producer_receipt"]["primary_resource_receipts_sha256"] = _json_sha256(
        available
    )
    previous_sha256 = stacked_spine_module._late_execution_genesis_sha256(
        producer_schedule_sha256=dag["producer_schedule"]["payload_sha256"],
        input_frame_sha256=dag["input_frame_sha256"],
        receipt_schema_version=dag["version"],
    )
    for row in dag["execution"]:
        row["input_surface_sha256"] = _json_sha256(row["declared_inputs"])
        row["output_surface_sha256"] = _json_sha256(row["output_surface"])
        row["producer_receipt_sha256"] = _json_sha256(row["producer_receipt"])
        row["previous_execution_sha256"] = previous_sha256
        row.pop("sha256", None)
        row["sha256"] = stacked_spine_module._canonical_sha256(row)
        previous_sha256 = row["sha256"]
    dag["execution_chain_sha256"] = previous_sha256
    dag.pop("sha256", None)
    dag["sha256"] = stacked_spine_module._canonical_sha256(dag)
    transition_authority = (
        stacked_spine_module._late_producer_transition_authority_receipt(dag)
    )
    manifest["late_producer_transition_authority_sha256"] = transition_authority[
        "sha256"
    ]
    if current_worker_receipt:
        authentication = (
            worker_identity_module.current_worker_execution_authentication_receipt(
                worker,
                manifest_schema_version=manifest["schema_version"],
                execution_config_schema_version=config["schema_version"],
                boundary="mutated stacked fixture worker",
            )
        )
        manifest["worker_execution_authentication"] = authentication
        diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        diagnostics["worker_execution_authentication"] = authentication
        diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
        manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return worker


def test_ready_pool_loader_preserves_importance_weights_and_nullable_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    expected_manifest_sha256 = _sha256(manifest_path)
    original_read_bytes = Path.read_bytes
    manifest_reads = 0

    def replace_after_pinned_read(path: Path) -> bytes:
        nonlocal manifest_reads
        raw = original_read_bytes(path)
        if path == manifest_path:
            manifest_reads += 1
            replacement = json.loads(raw)
            replacement["publication_run_id"] = "replacement-publication"
            path.write_text(json.dumps(replacement), encoding="utf-8")
        return raw

    monkeypatch.setattr(Path, "read_bytes", replace_after_pinned_read)

    frame, manifest, authenticated_pool_h5 = load_simulation_ready_us_multispine_pool(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    weights = frame.weights_for("household")
    assert weights.kind is WeightKind.IMPORTANCE
    np.testing.assert_array_equal(weights.values, [2.0, 3.0, 5.0])
    assert frame.table("person")["nullable_input"].tolist() == [True, None, False]
    assert frame.n("household") == 3
    for entity in US_SCHEMA.entities:
        string_columns = _semantic_string_columns(frame.table(entity))
        assert string_columns
        assert all(
            frame.table(entity)[column].dtype == CANONICAL_STRING_DTYPE
            for column in string_columns
        )
    assert manifest["publication_run_id"] == "fixture-publication"
    assert authenticated_pool_h5.path == Path(manifest["pool_h5"]["path"])
    assert authenticated_pool_h5.sha256 == manifest["pool_h5"]["sha256"]
    assert authenticated_pool_h5.size_bytes == manifest["pool_h5"]["size_bytes"]
    assert authenticated_pool_h5.publication_run_id == "fixture-publication"
    assert authenticated_pool_h5.manifest_sha256 == expected_manifest_sha256
    assert "terminal_gates" not in manifest
    assert manifest_reads == 1
    assert json.loads(manifest_path.read_text())["publication_run_id"] == (
        "replacement-publication"
    )


def test_ready_legacy_pool_loader_accepts_pre_653_schema_four_envelope(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    written_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(written_manifest["agreement_diagnostics"]["path"])
    written_diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))

    frame, loaded_manifest, _authenticated_h5 = (
        load_simulation_ready_us_multispine_pool(manifest_path)
    )

    assert written_manifest["schema_version"] == 4
    assert written_diagnostics["schema_version"] == 4
    assert loaded_manifest["schema_version"] == 4
    assert "materializer_version" not in written_manifest["pool_h5"]
    assert "materializer_version" not in h5_io.read_nullable_us_h5_metadata(
        written_manifest["pool_h5"]["path"]
    )
    assert frame.n("household") == 3


@pytest.mark.parametrize(
    "materializer_version",
    (
        pytest.param(2, id="older-version"),
        pytest.param(
            h5_io.US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION + 1,
            id="unknown-version",
        ),
        pytest.param("3", id="string-version"),
        pytest.param(True, id="boolean-version"),
        pytest.param(3.0, id="float-version"),
        pytest.param(None, id="missing-version"),
        pytest.param([3], id="list-version"),
        pytest.param({"version": 3}, id="mapping-version"),
    ),
)
def test_ready_legacy_pool_manifest_reader_rejects_unsupported_checkpoint_version(
    tmp_path: Path,
    materializer_version: object,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stage_checkpoints"]["materializer_version"] = materializer_version
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=r"stage_checkpoints\.identity"):
        h5_io.load_simulation_ready_us_multispine_pool_manifest(manifest_path)


@pytest.mark.parametrize(
    ("envelope_version", "stage_version"),
    (
        pytest.param(3, 4, id="v3-envelope-v4-stage"),
        pytest.param(4, 3, id="v4-envelope-v3-stage"),
        pytest.param(3, 3.0, id="v3-envelope-float-stage"),
        pytest.param(4, 4.0, id="v4-envelope-float-stage"),
    ),
)
def test_ready_legacy_pool_manifest_reader_rejects_mismatched_checkpoint_stages(
    tmp_path: Path,
    envelope_version: int,
    stage_version: object,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoints = manifest["stage_checkpoints"]
    checkpoints["materializer_version"] = envelope_version
    checkpoints["stages"] = {
        "transferred": {"materializer_version": envelope_version},
        "simulated": {"materializer_version": stage_version},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=r"stage_checkpoints\.stages"):
        h5_io.load_simulation_ready_us_multispine_pool_manifest(manifest_path)


def test_ready_legacy_pool_loader_rejects_current_stacked_envelope(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION
    diagnostics["schema_version"] = US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="ambiguous stacked envelope"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_pool_loader_rejects_a_false_h5_size_receipt(tmp_path: Path) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["pool_h5"]["size_bytes"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="pool_h5 size_bytes .* does not match"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_authenticated_pool_h5_copy_rejects_a_raced_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    _, _, authenticated_pool_h5 = load_simulation_ready_us_multispine_pool(
        manifest_path
    )
    replacement = bytearray(authenticated_pool_h5.path.read_bytes())
    replacement[0] ^= 1
    original_copy = h5_io._copy_file_bytes

    def replace_then_copy(source: Path, destination: Path) -> None:
        source.write_bytes(replacement)
        original_copy(source, destination)

    monkeypatch.setattr(h5_io, "_copy_file_bytes", replace_then_copy)
    destination = tmp_path / "audit" / "base_pool.h5"

    with pytest.raises(
        AuthenticatedPoolH5MismatchError,
        match="builder final local-audit copy.*copied bytes",
    ):
        authenticated_pool_h5.copy_verified_to(
            destination,
            consumer="builder final local-audit copy",
        )

    assert not destination.exists()
    assert not list(destination.parent.glob(".*.tmp"))


def test_ready_pool_loader_reconciles_manifest_and_h5_household_counts(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["provenance_counts"]["household"]["rows"] = 4
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="household row count 4.*H5 count 3"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_pool_loader_requires_explicitly_green_agreement_receipt(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["agreement_gate"]["passed"] = False
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    diagnostics["agreement_gate"]["passed"] = False
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="no passing agreement-gate verdict"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_pool_loader_binds_diagnostics_agreement_verdict(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    diagnostics["agreement_gate"]["gates"]["us_spine_agreement"]["details"] = {
        "fixture": False
    }
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="verdict does not match"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_binds_terminal_gate_aliases(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)

    frame, manifest, _ = load_simulation_ready_us_multispine_pool(manifest_path)

    positive_draws = tuple(
        draw
        for draw in immigration_runtime.us_immigration_controls().humanitarian
        if draw.target > 0
    )
    expected_rows = 1 + len(positive_draws)
    expected_weights = np.asarray(
        [1.0, *(float(draw.target) for draw in positive_draws)],
        dtype=np.float64,
    )
    assert all(frame.n(entity) == expected_rows for entity in US_SCHEMA.entities)
    np.testing.assert_array_equal(
        frame.weights_for("household").values,
        expected_weights,
    )
    person = frame.table("person")
    assert person.loc[0, "PRCITSHP"] == 1
    assert pd.isna(person.loc[0, "CIT"])
    assert person.loc[0, "immigration_status_str"] == "CITIZEN"
    assert person.loc[1:, "CIT"].eq(5).all()
    assert person.loc[1:, ["POBP", "YOEP"]].notna().all().all()
    for entity in US_SCHEMA.group_entities:
        np.testing.assert_array_equal(
            person[US_SCHEMA.membership_column(entity)],
            frame.table(entity)[US_SCHEMA.id_column(entity)],
        )
    for draw in positive_draws:
        emitted = immigration_runtime.us_immigration_humanitarian_draw_mask(
            frame,
            draw,
        )
        assert int(emitted.sum()) == 1
        assert float(frame.resolve_weights("person").values[emitted].sum()) == float(
            draw.target
        )
    for entity in US_SCHEMA.entities:
        assert manifest["provenance_counts"][entity] == {
            "rows": expected_rows,
            "by_source_channel": {
                BASE_ASEC_SUPPORT_CHANNEL: 1,
                stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL: len(positive_draws),
            },
            "by_clone_index": {"0": expected_rows},
            "by_source_channel_and_clone_index": {
                BASE_ASEC_SUPPORT_CHANNEL: {"0": 1},
                stacked_spine_module.ACS_STACKED_SUPPORT_CHANNEL: {
                    "0": len(positive_draws)
                },
            },
        }
    assert manifest["terminal_gates"] == manifest["agreement_gate"]
    assert manifest["schema_version"] == US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION
    assert (
        manifest["pool_h5"]["materializer_version"]
        == US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION
    )
    assert (
        h5_io.read_nullable_us_h5_metadata(manifest["pool_h5"]["path"])[
            "materializer_version"
        ]
        == US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION
    )
    transition_authority = frame.metadata[
        stacked_spine_module.US_LATE_PRODUCER_TRANSITION_AUTHORITY_KEY
    ]
    assert (
        transition_authority["sha256"]
        == manifest["late_producer_transition_authority_sha256"]
    )
    assert (
        stacked_spine_module._json_ready(
            frame.metadata[stacked_spine_module.STACKED_SPINE_MANIFEST_KEY]
        )
        == (manifest["stack_manifest"])
    )


def _load_pool_for_release(manifest_path: Path):
    return load_authenticated_us_multispine_pool_for_release(
        manifest_path,
        checks_mode="enforce",
    )


@pytest.mark.parametrize(
    "load_pool",
    (
        pytest.param(load_simulation_ready_us_multispine_pool, id="ready"),
        pytest.param(_load_pool_for_release, id="release"),
        pytest.param(load_authenticated_us_multispine_pool_for_scoring, id="scoring"),
    ),
)
def test_stacked_pool_loads_under_other_qrf_thread_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_pool: Callable[[Path], tuple[Frame, dict[str, object], object]],
) -> None:
    pytest.importorskip("tables")
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "2")
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "3")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    primary_producer = next(
        row
        for row in manifest["stage_receipts"]["impute"]["stacked_late_producer_dag"][
            "execution"
        ]
        if row["producer"] == stacked_spine_module.US_LATE_PRIMARY_PUF_STAGE
    )
    recorded_controls = primary_producer["available_input_receipts"][
        "tax_unit.@primary_puf_execution_config"
    ]["binding"]["qrf"]["worker_execution"]["audit_thread_controls"]
    assert recorded_controls["POPULACE_FIT_N_JOBS"]["resolved"] == 2
    assert recorded_controls["POPULACE_FIT_PREDICT_WORKERS"]["resolved"] == 3

    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "5")
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "9")
    frame, _loaded_manifest, _authenticated_h5 = load_pool(manifest_path)

    assert frame.n("household") == 1 + sum(
        draw.target > 0
        for draw in immigration_runtime.us_immigration_controls().humanitarian
    )


def test_ready_stacked_pool_loader_restores_sampled_rung_manifest(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(
        tmp_path,
        stacked=True,
        sample_fraction=0.25,
    )

    frame, manifest, _ = load_simulation_ready_us_multispine_pool(manifest_path)

    stack_manifest = frame.metadata[stacked_spine_module.STACKED_SPINE_MANIFEST_KEY]
    assert (
        stacked_spine_module._json_ready(stack_manifest) == manifest["stack_manifest"]
    )
    assert stack_manifest["version"] == 4
    assert stack_manifest["sample_fraction"] == 0.25


def test_ready_stacked_pool_loader_rejects_inconsistent_sampling_factor(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(
        tmp_path,
        stacked=True,
        sample_fraction=0.25,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sampling"]["sample_fraction"] = 0.10
    manifest["sampling"]["fraction_token"] = "f010"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="sample_fraction differs"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_rejects_inconsistent_arm_sampling(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(
        tmp_path,
        stacked=True,
        sample_fraction=0.25,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stack_manifest"]["survey_samples"]["asec"]["fraction"] = 0.10
    manifest["sampling"]["stack_manifest_sha256"] = _json_sha256(
        manifest["stack_manifest"]
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="asec survey-sample fraction differs"):
        load_simulation_ready_us_multispine_pool(manifest_path)


@pytest.mark.parametrize("sample_fraction", [True, 0, 0.25])
def test_ready_stacked_pool_loader_rejects_malformed_sampling_receipt(
    tmp_path: Path,
    sample_fraction: object,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sample_fraction == 0.25:
        del manifest["stack_manifest"]["sample_fraction"]
        manifest["sampling"]["stack_manifest_sha256"] = _json_sha256(
            manifest["stack_manifest"]
        )
    else:
        manifest["sampling"]["sample_fraction"] = sample_fraction
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="sample_fraction.*finite float"):
        load_simulation_ready_us_multispine_pool(manifest_path)


@pytest.mark.parametrize(
    ("mutation", "error_match"),
    (
        ("stack_seed_bool", "same non-negative integer"),
        ("arm_fraction_bool", "survey-sample fraction differs"),
        ("arm_seed_bool", "survey-sample seed differs"),
        ("top_realized_bool", "realized-household count is malformed"),
    ),
)
def test_ready_stacked_pool_loader_rejects_boolean_sampling_aliases(
    tmp_path: Path,
    mutation: str,
    error_match: str,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stack = manifest["stack_manifest"]
    samples = stack["survey_samples"]
    if mutation == "stack_seed_bool":
        manifest["sampling"]["sample_seed"] = 1
        stack["sample_seed"] = True
        for sample in samples.values():
            sample["seed"] = 1
    elif mutation == "arm_fraction_bool":
        samples["asec"]["fraction"] = True
    elif mutation == "arm_seed_bool":
        manifest["sampling"]["sample_seed"] = 1
        stack["sample_seed"] = 1
        samples["asec"]["seed"] = True
        samples["acs"]["seed"] = 1
    else:
        samples["asec"]["realized_household_count"] = 1
        manifest["sampling"]["realized_households"]["asec"] = True
    manifest["sampling"]["stack_manifest_sha256"] = _json_sha256(stack)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=error_match):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_replays_immigration_status_against_h5(
    tmp_path: Path,
) -> None:
    """An ordinary H5 re-hash cannot forge the sealed live immigration proof."""

    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        person = h5_io.read_frame_table(store, "person")
        parole_rows = person["immigration_status_str"].eq("PAROLED_ONE_YEAR")
        assert parole_rows.any()
        person.loc[parole_rows.idxmax(), "immigration_status_str"] = (
            "LEGAL_PERMANENT_RESIDENT"
        )
        h5_io.put_frame_table(
            store,
            "person",
            person,
            preferred_format="fixed",
        )

    # Re-sign only the ordinary byte-level artifact envelope. The immutable
    # late-transition receipt still describes the untampered live population.
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="differs from the live ASEC/ACS weighted population",
    ):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_requires_immigration_terminal_gate(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    for payload in (manifest, diagnostics):
        payload["terminal_gates"]["gates"].pop("immigration_composition")
        payload["agreement_gate"]["gates"].pop("immigration_composition")
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical terminal gate set"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_binds_h5_cd_vintage_attrs(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        store.get_node("/")._v_attrs[CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR] = (
            "117th_congress"
        )
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="root attributes do not match"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_binds_h5_household_geography_digest(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        household = h5_io.read_frame_table(store, "household")
        household.loc[household.index[0], "congressional_district_geoid"] = 602
        store.put("household", household, format="fixed")
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="household geography differs"):
        load_simulation_ready_us_multispine_pool(manifest_path)


@pytest.mark.parametrize(
    "column",
    (
        support_source_id_column("household"),
        support_clone_index_column("household"),
    ),
)
def test_ready_stacked_pool_loader_requires_h5_clone_lineage(
    tmp_path: Path,
    column: str,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        household = h5_io.read_frame_table(store, "household").drop(columns=column)
        store.put("household", household, format="fixed")
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="missing household clone-lineage"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_rejects_divergent_clone_geography(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(
        tmp_path,
        stacked=True,
        include_zero_weight_clone=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    clone_column = support_clone_index_column("household")
    with pd.HDFStore(pool_path, mode="a") as store:
        household = h5_io.read_frame_table(store, "household")
        clone_row = household[clone_column].eq(1)
        assert int(clone_row.sum()) == 1
        household.loc[clone_row, "puma"] = "0600103"
        store.put("household", household, format="fixed")
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="cloned household rows disagree.*puma"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_scoring_pool_loader_authenticates_failed_stacked_terminal_receipt(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)

    with pytest.raises(ValueError, match="not simulation-ready"):
        load_simulation_ready_us_multispine_pool(manifest_path)
    with pytest.raises(ValueError, match="not simulation-ready"):
        load_authenticated_us_multispine_pool_for_release(
            manifest_path,
            checks_mode="enforce",
        )

    frame, loaded_manifest, authenticated_h5 = (
        load_authenticated_us_multispine_pool_for_scoring(manifest_path)
    )
    release_frame, release_manifest, release_h5 = (
        load_authenticated_us_multispine_pool_for_release(
            manifest_path,
            checks_mode="report",
        )
    )

    expected_rows = 1 + sum(
        draw.target > 0
        for draw in immigration_runtime.us_immigration_controls().humanitarian
    )
    assert frame.n("household") == expected_rows
    assert loaded_manifest["status"] == "gate_failed"
    assert loaded_manifest["simulation_ready"] is False
    assert loaded_manifest["terminal_gates"]["passed"] is False
    assert authenticated_h5.sha256 == loaded_manifest["pool_h5"]["sha256"]
    assert release_frame.n("household") == frame.n("household")
    assert release_manifest == loaded_manifest
    assert release_h5 == authenticated_h5

    receipt = us_multispine_pool_release_receipt(
        loaded_manifest,
        authenticated_h5,
        checks_mode="report",
    )
    assert (
        receipt["content_identity_sha256"] == authenticated_h5.content_identity_sha256
    )
    assert receipt["status"] == "gate_failed"
    assert receipt["simulation_ready"] is False
    # The receipt no longer records an opt-in (2.1 · 4): the build's own
    # record names the run's --checks mode.
    assert not any(key.startswith("allow_") for key in receipt)
    assert (
        receipt["worker_execution_authentication"]
        == loaded_manifest["worker_execution_authentication"]
    )
    assert receipt["agreement_gate_reference"] == {
        "battery_status": "red",
        "passed": False,
        "gates_json_sha256": loaded_manifest["agreement_diagnostics"]["sha256"],
        "failure_count": 1,
        "failures": [
            {
                "gate": "us_stacked_completeness",
                "message": "fixture terminal failure",
            }
        ],
        "verdict": loaded_manifest["agreement_gate"],
    }


_FAILED_PUMA_LADDER = {
    "passed": False,
    "failures": ["fixture ladder failure"],
    "details": {},
}


def _record_a_failed_location_stage(manifest_path: Path, *, in_receipt: bool) -> None:
    """Record a failed PUMA-ladder verdict beside the pool's end checks in its
    ``agreement_gate`` and, with ``in_receipt``, in its location receipt, as
    a ``--checks report`` pool that went on past its location stage records
    it (2.1 · 4). The diagnostics are re-signed."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    if in_receipt:
        for receipt in (
            manifest["geography_assignment"],
            manifest["stage_receipts"]["geography_assignment"],
        ):
            receipt["gate"]["passed"] = False
            receipt["gate"]["gates"]["us_puma_ladder"] = dict(_FAILED_PUMA_LADDER)
    verdict = json.loads(json.dumps(manifest["agreement_gate"]))
    verdict["gates"]["us_puma_ladder"] = dict(_FAILED_PUMA_LADDER)
    for payload in (manifest, diagnostics):
        payload["agreement_gate"] = verdict
        payload["terminal_gates"] = verdict
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_a_gate_failed_pool_may_carry_its_earlier_stages_failed_verdicts(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    _record_a_failed_location_stage(manifest_path, in_receipt=True)

    _frame, manifest, authenticated_h5 = (
        load_authenticated_us_multispine_pool_for_release(
            manifest_path,
            checks_mode="report",
        )
    )

    receipt = us_multispine_pool_release_receipt(
        manifest,
        authenticated_h5,
        checks_mode="report",
    )
    assert {
        failure["gate"] for failure in receipt["agreement_gate_reference"]["failures"]
    } == {
        "us_stacked_completeness",
        "us_puma_ladder",
    }


def test_a_gate_failed_pool_carries_only_failed_verdicts_beside_its_end_checks(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    verdict = json.loads(json.dumps(manifest["agreement_gate"]))
    verdict["gates"]["us_puma_ladder"] = dict(_FAILED_PUMA_LADDER, passed=True)
    for payload in (manifest, diagnostics):
        payload["agreement_gate"] = verdict
        payload["terminal_gates"] = verdict
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical terminal gate set"):
        load_authenticated_us_multispine_pool_for_release(
            manifest_path,
            checks_mode="report",
        )


@pytest.mark.parametrize(
    ("in_receipt", "message"),
    [
        (False, "canonical terminal gate set"),
        (True, "passed PUMA-ladder gate"),
    ],
)
def test_a_pool_not_marked_gate_failed_carries_no_failed_location_verdict(
    tmp_path: Path, in_receipt: bool, message: str
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    _record_a_failed_location_stage(manifest_path, in_receipt=in_receipt)

    with pytest.raises(ValueError, match=message):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_only_a_gate_failed_legacy_pool_carries_more_than_its_spine_agreement(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    h5_io._validate_canonical_legacy_envelope(manifest, manifest_path=manifest_path)
    manifest["agreement_gate"]["gates"]["us_puma_ladder"] = dict(_FAILED_PUMA_LADDER)

    with pytest.raises(ValueError, match="canonical legacy envelope"):
        h5_io._validate_canonical_legacy_envelope(manifest, manifest_path=manifest_path)
    gate_failed = dict(manifest, status="gate_failed", simulation_ready=False)
    h5_io._validate_canonical_legacy_envelope(gate_failed, manifest_path=manifest_path)


def test_current_worker_authentication_ignores_audit_alias_relocation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_sha256 = original["pool_h5"]["sha256"]
    relocated = "/relocated/worktree/.venv/bin/python"

    worker = _resign_worker_manifest(
        manifest_path,
        lambda value: value.__setitem__(
            "audit_aliases",
            {
                "sys_executable": relocated,
                "sys_prefix": "/relocated/worktree/.venv",
                "argv_template_0": relocated,
            },
        ),
        current_worker_receipt=True,
    )
    frame, manifest, authenticated = load_simulation_ready_us_multispine_pool(
        manifest_path
    )

    positive_draws = [
        draw
        for draw in immigration_runtime.us_immigration_controls().humanitarian
        if draw.target > 0
    ]
    assert frame.n("household") == 1 + len(positive_draws)
    assert authenticated.sha256 == pool_sha256
    assert (
        manifest["worker_execution_authentication"]["audit_aliases"]
        == worker["audit_aliases"]
    )


def test_scoring_loader_rejects_semantic_worker_change(tmp_path: Path) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)

    def mutate(worker: dict[str, object]) -> None:
        semantic = worker["semantic_identity"]
        semantic["interpreter"]["bytes_sha256"] = "0" * 64
        worker["semantic_identity_sha256"] = _json_sha256(semantic)

    _resign_worker_manifest(
        manifest_path,
        mutate,
        current_worker_receipt=True,
    )

    with pytest.raises(ValueError, match="semantic worker identity changed"):
        load_authenticated_us_multispine_pool_for_scoring(manifest_path)


def test_scoring_loader_accepts_legacy_worker_alias_relocation_only(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    # The sealed rows are the schema-16 ones, not today's: the immigration
    # source still reads WSAL_VAL/SEMP_VAL (#767 replaced them with A_LFSR),
    # and the immigration transfer lacks the seven requirements #767 added.
    legacy = late_producer_registry_module.legacy_us_late_producer_contracts()
    live = stacked_spine_module.CANONICAL_US_LATE_PRODUCER_REGISTRY
    source_row = _late_row(manifest_path, _IMMIGRATION_SOURCE_PRODUCER)
    transfer_row = _late_row(manifest_path, _IMMIGRATION_TRANSFER_PRODUCER)
    assert (
        len(source_row["declared_inputs"])
        == 57
        == len(legacy.registry[_IMMIGRATION_SOURCE_PRODUCER].inputs)
    )
    assert (
        len(transfer_row["declared_inputs"])
        == 93
        == len(legacy.registry[_IMMIGRATION_TRANSFER_PRODUCER].inputs)
    )
    assert len(live[_IMMIGRATION_SOURCE_PRODUCER].inputs) == 56
    # Seven immigration requirements, the entry clock and the primary
    # public pension dependency augment the historical transfer contract. It
    # drops the primary rental_income: the transfer now reads RNT_VAL.
    assert len(live[_IMMIGRATION_TRANSFER_PRODUCER].inputs) == 93 + 7 + 1 + 1 - 1
    assert {"WSAL_VAL", "SEMP_VAL"} <= _declared_input_columns(source_row)
    assert "A_LFSR" not in _declared_input_columns(source_row)
    assert "rental_income" in _declared_input_columns(transfer_row)
    assert "RNT_VAL" not in _declared_input_columns(transfer_row)
    for row, resource in (
        (source_row, stacked_spine_module.US_LATE_SOURCE_EXECUTION_CONFIG_INPUT),
        (transfer_row, stacked_spine_module.US_LATE_TRANSFER_MODEL_CONFIG_INPUT),
    ):
        binding = next(
            column
            for declared in row["declared_inputs"]
            for alternative in declared["evidence"]["alternatives"]
            for column in alternative
            if column["column"] == resource
        )
        assert binding["status"] == "present"
        assert binding["missing_rows"] == 0
    manifest_sha256 = _sha256(manifest_path)
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="requires.*compatibility attestation"):
        load_authenticated_us_multispine_pool_for_scoring(manifest_path)

    frame, manifest, authenticated = load_authenticated_us_multispine_pool_for_scoring(
        manifest_path,
        expected_manifest_sha256=manifest_sha256,
        worker_identity_attestation=attestation_path,
    )

    expected_authentication = {
        "manifest_schema_version": 9,
        "execution_config_schema_version": 4,
        "worker_execution_schema_version": 0,
        "semantic_identity_sha256": _json_sha256(semantic_identity),
        "audit_aliases": {
            "sys_executable": recorded_worker["interpreter"]["executable"],
            "argv_template_0": recorded_worker["argv_template"][0],
        },
        "compatibility_attestation_sha256": _sha256(attestation_path),
        "purpose": "scoring_only",
    }
    positive_draws = [
        draw
        for draw in immigration_runtime.us_immigration_controls().humanitarian
        if draw.target > 0
    ]
    assert frame.n("household") == 1 + len(positive_draws)
    assert manifest["status"] == "gate_failed"
    assert manifest["simulation_ready"] is False
    assert authenticated.sha256 == manifest["pool_h5"]["sha256"]
    assert authenticated.manifest_sha256 == manifest_sha256
    assert manifest["worker_execution_authentication"] == expected_authentication
    assert authenticated.worker_execution_authentication == expected_authentication
    assert _sha256(manifest_path) == manifest_sha256
    assert (
        stacked_spine_module._json_ready(
            frame.metadata[stacked_spine_module.STACKED_SPINE_MANIFEST_KEY]
        )
        == manifest["stack_manifest"]
    )
    assert (
        frame.metadata[stacked_spine_module.US_LATE_PRODUCER_TRANSITION_AUTHORITY_KEY][
            "sha256"
        ]
        == manifest["late_producer_transition_authority_sha256"]
    )
    with pytest.raises(ValueError, match="Scoring-only.*release receipt"):
        us_multispine_pool_release_receipt(
            manifest,
            authenticated,
            checks_mode="report",
        )


def test_scoring_loader_refuses_legacy_rows_sealed_with_todays_surfaces(
    tmp_path: Path,
) -> None:
    """An attested schema-9 pool must carry the rows schema 16 sealed."""

    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path,
        current_surface_producers=(_IMMIGRATION_SOURCE_PRODUCER,),
    )
    source_row = _late_row(manifest_path, _IMMIGRATION_SOURCE_PRODUCER)
    assert len(source_row["declared_inputs"]) == 56
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="exact 57-input readiness surface"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            expected_manifest_sha256=_sha256(manifest_path),
            worker_identity_attestation=attestation_path,
        )


def test_current_loader_refuses_rows_sealed_with_historical_surfaces(
    tmp_path: Path,
) -> None:
    """History authenticates only under an attestation, never on the current path."""

    pytest.importorskip("tables")
    (tmp_path / "control").mkdir()
    control_path = _write_gate_failed_pool(tmp_path / "control")
    # Control: re-sealing with today's contracts reproduces a loadable pool,
    # so the refusal below comes from the historical surfaces, not the helper.
    _reseal_current_pool_rows(control_path, _immigration_row_contracts(historical=()))
    load_authenticated_us_multispine_pool_for_scoring(control_path)

    (tmp_path / "historical").mkdir()
    manifest_path = _write_gate_failed_pool(tmp_path / "historical")
    _reseal_current_pool_rows(
        manifest_path,
        _immigration_row_contracts(historical=_IMMIGRATION_PRODUCERS),
    )
    source_row = _late_row(manifest_path, _IMMIGRATION_SOURCE_PRODUCER)
    assert len(source_row["declared_inputs"]) == 57

    with pytest.raises(ValueError, match="exact 56-input readiness surface"):
        load_authenticated_us_multispine_pool_for_scoring(manifest_path)


def test_scoring_loader_refuses_version_downgraded_current_contract(
    tmp_path: Path,
) -> None:
    """Lowered version numbers do not make today's contract a schema-9 pool."""

    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path,
        historical_contract=False,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dag = manifest["stage_receipts"]["impute"]["stacked_late_producer_dag"]
    assert dag["producer_schedule"]["payload_sha256"] != (
        late_producer_registry_module.LEGACY_SCHEMA16_LATE_PRODUCER_SCHEDULE_PAYLOAD_SHA256
    )
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="canonical late-DAG operator order"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            expected_manifest_sha256=_sha256(manifest_path),
            worker_identity_attestation=attestation_path,
        )

    # Borrowing the historical operator order does not rescue it: the sealed
    # schedule is still today's content under yesterday's version numbers.
    manifest["operator_order"] = list(h5_io._SCHEMA9_STACKED_POOL_OPERATOR_ORDER)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )
    with pytest.raises(ValueError, match="DAG schedule is not canonical"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            expected_manifest_sha256=_sha256(manifest_path),
            worker_identity_attestation=attestation_path,
        )


@pytest.mark.usefixtures("live_worker_identity")
def test_scoring_loader_requires_complete_schema_nine_stacked_envelope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    complete_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    authentication_calls: list[Path] = []

    def authenticate_without_recomputing_identity(
        attestation_path: str | Path,
        **_kwargs: object,
    ) -> worker_identity_module.LegacyWorkerIdentityAuthentication:
        path = Path(attestation_path)
        authentication_calls.append(path)
        return worker_identity_module.LegacyWorkerIdentityAuthentication(
            attestation_sha256=_sha256(path),
            campaign_tree_sha="b8819b3f",
            recorded_worker_execution=recorded_worker,
            semantic_identity=semantic_identity,
            semantic_identity_sha256=_json_sha256(semantic_identity),
        )

    monkeypatch.setattr(
        worker_identity_module,
        "authenticate_legacy_worker_identity_attestation",
        authenticate_without_recomputing_identity,
    )
    cases = (
        ("missing_pipeline", "pipeline"),
        ("wrong_pipeline", None),
        ("missing_operator_order", "operator_order"),
        ("missing_sampling", "sampling"),
        ("missing_stack_manifest", "stack_manifest"),
        ("missing_geography_assignment", "geography_assignment"),
        ("missing_stage_receipts", "stage_receipts"),
    )
    mismatches: list[str] = []
    for case, missing_field in cases:
        manifest = json.loads(json.dumps(complete_manifest))
        if missing_field is None:
            manifest["pipeline"] = "changed-stacked-pipeline"
            expected_missing: list[str] = []
        else:
            manifest.pop(missing_field)
            expected_missing = [missing_field]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        attestation_path = _write_legacy_worker_attestation(
            manifest_path,
            recorded_worker=recorded_worker,
            semantic_identity=semantic_identity,
        )

        try:
            load_authenticated_us_multispine_pool_for_scoring(
                manifest_path,
                worker_identity_attestation=attestation_path,
            )
        except ValueError as exc:
            message = str(exc)
            expected_fragments = (
                "ambiguous stacked envelope",
                f"missing={expected_missing!r}",
            )
            if any(fragment not in message for fragment in expected_fragments):
                mismatches.append(f"{case}: ValueError: {message}")
        else:
            mismatches.append(f"{case}: accepted")

    assert mismatches == [], "\n".join(mismatches)
    assert authentication_calls == []


def test_scoring_loader_rejects_mismatched_legacy_worker_attestation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
        sealed_pool_h5_sha256="f" * 64,
    )

    with pytest.raises(ValueError, match="attestation.*H5|H5.*attestation"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            worker_identity_attestation=attestation_path,
        )


def test_legacy_manifest_cannot_supply_its_own_worker_authentication(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["worker_execution_authentication"] = {"forged": True}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="unauthenticated worker receipt"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            worker_identity_attestation=attestation_path,
        )


def test_legacy_worker_authentication_cannot_be_stripped_for_release(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )
    _, manifest, authenticated = load_authenticated_us_multispine_pool_for_scoring(
        manifest_path,
        worker_identity_attestation=attestation_path,
    )
    stripped_manifest = json.loads(json.dumps(manifest))
    stripped_manifest.pop("worker_execution_authentication")
    stripped_manifest["schema_version"] = 4
    stripped_authenticated = replace(
        authenticated,
        worker_execution_authentication=None,
        _legacy_worker_authentication=None,
    )

    with pytest.raises(ValueError, match="manifest payload changed"):
        us_multispine_pool_release_receipt(
            stripped_manifest,
            stripped_authenticated,
            checks_mode="report",
        )


@pytest.mark.parametrize(
    "changed_field",
    (
        "manifest",
        "purpose",
        "plan_signature",
        "campaign_tree",
        "lock",
        "transitive_environment_code",
        "recorded_worker",
        "semantic_digest",
        "permitted_mismatches",
    ),
)
def test_scoring_loader_rejects_changed_legacy_attestation_field(
    tmp_path: Path,
    changed_field: str,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )
    attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
    if changed_field == "manifest":
        attestation["sealed_manifest_sha256"] = "0" * 64
    elif changed_field == "purpose":
        attestation["purpose"] = "release"
    elif changed_field == "plan_signature":
        attestation["plan_signature"]["gate"] = "unapproved"
    elif changed_field == "campaign_tree":
        attestation["campaign_tree_sha"] = "b8819b3f" + "1" * 32
    elif changed_field == "lock":
        attestation["uv_lock_sha256"] = "0" * 64
    elif changed_field == "transitive_environment_code":
        attestation["installed_transitive_environment_code_sha256"] = "0" * 64
    elif changed_field == "recorded_worker":
        attestation["recorded_worker_execution"]["module"] = "changed.worker"
    elif changed_field == "semantic_digest":
        attestation["semantic_identity_sha256"] = "0" * 64
    else:
        attestation["permitted_mismatches"] = ["interpreter.executable"]
    attestation_path.write_text(json.dumps(attestation), encoding="utf-8")

    with pytest.raises(ValueError, match="attest|mismatch|campaign"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            worker_identity_attestation=attestation_path,
        )


@pytest.mark.parametrize("mismatch_count", (1, 3))
def test_scoring_loader_requires_exact_legacy_alias_mismatch_set(
    tmp_path: Path,
    mismatch_count: int,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    _recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )

    def mutate(worker: dict[str, object]) -> None:
        if mismatch_count == 1:
            worker["argv_template"][0] = str(Path(sys.executable))
        else:
            worker["interpreter"]["resolved_executable"] = "/changed/python"

    recorded_worker = _resign_worker_manifest(
        manifest_path,
        mutate,
        current_worker_receipt=False,
    )
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="mismatch set changed"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            worker_identity_attestation=attestation_path,
        )


def test_release_loader_ignores_legacy_worker_attestation_and_refuses(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="unsupported artifact binding"):
        load_authenticated_us_multispine_pool_for_release(
            manifest_path,
            checks_mode="report",
        )


def test_scoring_loader_refuses_ready_legacy_worker_even_with_attestation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    recorded_worker, semantic_identity = _rewrite_as_legacy_relocated_worker_pool(
        manifest_path
    )
    attestation_path = _write_legacy_worker_attestation(
        manifest_path,
        recorded_worker=recorded_worker,
        semantic_identity=semantic_identity,
    )

    with pytest.raises(ValueError, match="unsupported artifact binding"):
        load_authenticated_us_multispine_pool_for_scoring(
            manifest_path,
            worker_identity_attestation=attestation_path,
        )


def test_denied_gate_failed_pool_is_available_only_for_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = manifest["publication_run_id"]
    reason = "fixture pool is excluded from the certifiable line"
    reference = "microcosm#856; fixture-plan-gate"
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            run_id: h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256="1" * 64,
                content_identity_sha256="2" * 64,
                release_id="fixture-release",
                reason=reason,
                reference=reference,
            )
        },
        raising=False,
    )

    frame, loaded_manifest, _ = load_authenticated_us_multispine_pool_for_scoring(
        manifest_path
    )
    # The stacked fixture carries one base row plus one row per positive
    # canonical humanitarian draw (see _stacked_pool_frame_with_live_immigration).
    positive_draws = [
        draw
        for draw in immigration_runtime.us_immigration_controls().humanitarian
        if draw.target > 0
    ]
    assert frame.n("household") == 1 + len(positive_draws)
    assert loaded_manifest["status"] == "gate_failed"

    refused_loaders = (
        (
            "manifest-only",
            lambda: h5_io.load_simulation_ready_us_multispine_pool_manifest(
                manifest_path
            ),
        ),
        (
            "simulation-ready",
            lambda: load_simulation_ready_us_multispine_pool(manifest_path),
        ),
        (
            "release-strict",
            lambda: load_authenticated_us_multispine_pool_for_release(
                manifest_path,
                checks_mode="enforce",
            ),
        ),
        (
            "release-opt-in",
            lambda: load_authenticated_us_multispine_pool_for_release(
                manifest_path,
                checks_mode="report",
            ),
        ),
    )
    for loader_name, loader in refused_loaders:
        with pytest.raises(ValueError) as error:
            loader()
        message = str(error.value)
        assert run_id in message, loader_name
        assert reason in message, loader_name
        assert reference in message, loader_name


def test_pool_deny_list_matches_manifest_sha256_without_matching_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "sha-only.manifest.json"
    observed_run_id = "different-observed-publication"
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
                "publication_run_id": observed_run_id,
            }
        ),
        encoding="utf-8",
    )
    denied_run_id = "sha-matched-denied-publication"
    reason = "fixture manifest digest is excluded"
    reference = "microcosm#856; sha-fixture-plan-gate"
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            denied_run_id: h5_io.DeniedPoolPublication(
                manifest_sha256=_sha256(manifest_path),
                pool_h5_sha256="1" * 64,
                content_identity_sha256="2" * 64,
                release_id="fixture-sha-release",
                reason=reason,
                reference=reference,
            )
        },
        raising=False,
    )
    assert observed_run_id != denied_run_id

    with pytest.raises(ValueError) as error:
        h5_io.load_simulation_ready_us_multispine_pool_manifest(manifest_path)

    message = str(error.value)
    assert observed_run_id in message
    assert denied_run_id in message
    assert reason in message
    assert reference in message


def test_pool_deny_list_contains_candidate_26_identity() -> None:
    denied = h5_io.DENIED_POOL_PUBLICATIONS["2ab3f5a136bf4033be876bf150a6fbb4"]
    assert denied.manifest_sha256 == (
        "2a06fc2b1b73b006bb1bae7d13daeef813a4645c989374408eceaed0ef321cbd"
    )
    assert denied.release_id == (
        "populace-us-2024-stacked-f025-s578-asec42213-acs382903-"
        "20260831T162338Z-e14b24e8"
    )
    assert denied.pool_h5_sha256 == (
        "45f401735d7c5dc75da78be01bec4db7bf49ef074f69cecf39a1d5b1d77d7b9b"
    )
    assert denied.content_identity_sha256 == (
        "f5a5023bb9a74003d433abf04c796c96da0a34c6a7caff78b70fee421c4a7b2c"
    )
    assert "\n" not in denied.reason
    assert denied.reference == (
        "microcosm#856; plan gate 20260902-220844-plan-532dab66"
    )


def test_pool_deny_list_matches_pool_h5_sha256_without_other_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repackaged manifest around the same H5 bytes is still refused."""
    manifest_path = tmp_path / "h5-only.manifest.json"
    denied_h5 = "a" * 64
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
                "publication_run_id": "repackaged-publication",
                "pool_h5": {"sha256": denied_h5},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            "h5-matched-denied-publication": h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256=denied_h5,
                content_identity_sha256="2" * 64,
                release_id="fixture-h5-release",
                reason="fixture H5 bytes are excluded",
                reference="microcosm#856; h5-fixture-plan-gate",
            )
        },
        raising=False,
    )
    with pytest.raises(ValueError, match="pool H5 SHA-256"):
        h5_io.load_simulation_ready_us_multispine_pool_manifest(manifest_path)


def test_denied_pool_h5_digest_is_refused_on_generic_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stripping the sidecar and metadata row must not reopen a generic path."""
    denied_h5 = "b" * 64
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            "stripped-denied-publication": h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256=denied_h5,
                content_identity_sha256="2" * 64,
                release_id="fixture-stripped-release",
                reason="fixture bytes are excluded",
                reference="microcosm#856; stripped-fixture-plan-gate",
            )
        },
        raising=False,
    )
    h5_io.refuse_denied_pool_h5_digest("c" * 64, consumer="fixture consumer")
    with pytest.raises(ValueError) as error:
        h5_io.refuse_denied_pool_h5_digest(denied_h5, consumer="fixture consumer")
    message = str(error.value)
    assert "fixture consumer" in message
    assert "stripped-denied-publication" in message
    assert "even without pool identity metadata" in message


def test_scoring_evidence_of_a_denied_pool_cannot_become_a_release_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scoring exception must not launder a denied pool into release evidence."""
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = manifest["publication_run_id"]
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            run_id: h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256="1" * 64,
                content_identity_sha256="2" * 64,
                release_id="fixture-release",
                reason="fixture pool is excluded from the certifiable line",
                reference="microcosm#856; fixture-plan-gate",
            )
        },
        raising=False,
    )
    _frame, loaded_manifest, authenticated_h5 = (
        load_authenticated_us_multispine_pool_for_scoring(manifest_path)
    )
    with pytest.raises(ValueError, match="cannot become a release receipt"):
        us_multispine_pool_release_receipt(
            loaded_manifest,
            authenticated_h5,
            checks_mode="report",
        )


def test_denied_pool_bytes_are_refused_by_every_generic_ingress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stripped of sidecar and metadata, a denied pool must fail at each ingress."""
    from microcosm.build.us_runtime import l0_refit_export

    stripped = tmp_path / "stripped.h5"
    stripped.write_bytes(b"denied pool bytes with no identity metadata")
    denied_h5 = hashlib.sha256(stripped.read_bytes()).hexdigest()
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            "stripped-denied-publication": h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256=denied_h5,
                content_identity_sha256="2" * 64,
                release_id="fixture-stripped-release",
                reason="fixture bytes are excluded",
                reference="microcosm#856; stripped-fixture-plan-gate",
            )
        },
        raising=False,
    )
    with pytest.raises(ValueError, match="even without pool identity metadata"):
        l0_refit_export.load_us_frame(stripped)
    with pytest.raises(ValueError, match="even without pool identity metadata"):
        h5_io.load_legacy_calibrated_us_h5(stripped)
    # The L0/refit export reads the base through load_us_frame first, so the
    # refusal precedes any use of the weights file, which need not exist.
    with pytest.raises(ValueError, match="even without pool identity metadata"):
        l0_refit_export.export_us_l0_refit_h5(
            base_h5=stripped,
            weights_npz=tmp_path / "absent.npz",
            output_h5=tmp_path / "out.h5",
        )


def test_h5_read_is_refused_when_the_file_changes_under_it(tmp_path: Path) -> None:
    """The refusal check and the read are bound by a post-read digest."""
    path = tmp_path / "base.h5"
    path.write_bytes(b"benign bytes")
    sha256 = h5_io.refuse_denied_pool_h5(path, consumer="fixture consumer")
    h5_io.assert_h5_unchanged(path, sha256, consumer="fixture consumer")
    path.write_bytes(b"replaced bytes")
    with pytest.raises(ValueError, match="changed while being read"):
        h5_io.assert_h5_unchanged(path, sha256, consumer="fixture consumer")


def _tool_module(relative: str, name: str):
    import importlib.util

    root = _TEST_PATHS.repository
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_a_repackaged_denied_pool_is_refused_by_every_generic_ingress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the metadata table and re-serializing changes the byte digest
    and removes every pool marker; the content identity survives and every
    generic ingress still refuses the file."""
    pytest.importorskip("tables")
    from microcosm.build.us_runtime import l0_refit_export

    manifest_path = _write_gate_failed_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_h5 = Path(manifest["pool_h5"]["path"])
    repackaged_dir = tmp_path / "repackaged"
    repackaged_dir.mkdir()
    repackaged = repackaged_dir / "plain.h5"  # no sidecar manifest beside it
    with pd.HDFStore(original_h5, mode="r") as source:
        with pd.HDFStore(repackaged, mode="w") as target:
            for key in source.keys():
                if key.lstrip("/") == "_populace_staging_metadata":
                    continue
                table = source.get(key)
                if key.lstrip("/") == "household" and isinstance(table, pd.DataFrame):
                    # Launder harder: drop optional provenance columns and
                    # relabel the household ids consistently.
                    table = table.drop(
                        columns=[
                            c
                            for c in (
                                "household_support_channel",
                                "household_support_clone_index",
                            )
                            if c in table.columns
                        ]
                    )
                    table = table.assign(household_id=table["household_id"] + 1000)
                target.put(key.lstrip("/"), table)

    assert h5_io.identify_us_multispine_pool_manifest(repackaged) is None
    assert _sha256(repackaged) != _sha256(original_h5)
    identity = h5_io.pool_h5_content_identity(repackaged)
    assert identity == h5_io.pool_h5_content_identity(original_h5)

    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            manifest["publication_run_id"]: h5_io.DeniedPoolPublication(
                manifest_sha256=_sha256(manifest_path),
                pool_h5_sha256=_sha256(original_h5),
                content_identity_sha256=identity,
                release_id="fixture-release",
                reason="fixture pool is excluded from the certifiable line",
                reference="microcosm#856; fixture-plan-gate",
            )
        },
        raising=False,
    )
    fiscal = _tool_module("tools/build_us_fiscal_refresh_release.py", "fiscal_tool")
    puf_base = _tool_module("tools/build_us_puf_support_base.py", "puf_base_tool")
    acs_base = _tool_module(
        "tools/_legacy/build_us_acs_multispine_base.py", "acs_base_tool"
    )
    ingresses = (
        ("load_us_frame", lambda: l0_refit_export.load_us_frame(repackaged)),
        ("legacy loader", lambda: h5_io.load_legacy_calibrated_us_h5(repackaged)),
        ("fiscal builder", lambda: fiscal._load_frame(repackaged)),
        ("puf support base", lambda: puf_base._load_frame(repackaged)),
        ("legacy acs base", lambda: acs_base._load_base_frame(repackaged)),
    )
    for label, ingress in ingresses:
        with pytest.raises(ValueError, match="repackaging") as error:
            ingress()
        assert manifest["publication_run_id"] in str(error.value), label


def test_content_identity_ignores_ids_columns_and_order() -> None:
    """Version 2 hashes the sorted weight multiset with the count, nothing else."""
    weights = np.asarray([3.0, 1.5, 2.25], dtype=np.float64)
    identity = h5_io.content_identity_of_household_weights(weights)
    assert identity == h5_io.content_identity_of_household_weights(weights[::-1])
    assert identity != h5_io.content_identity_of_household_weights(weights[:2])
    assert identity != h5_io.content_identity_of_household_weights(weights + 1e-9)


def test_loaded_frame_of_a_denied_pool_is_refused_even_if_the_disk_file_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ABA: benign bytes on disk for both hashes, denied tables actually read."""
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    denied_h5 = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(denied_h5, mode="r") as store:
        denied_tables = {
            key.lstrip("/"): store.get(key)
            for key in store.keys()
            if key.lstrip("/") != "_populace_staging_metadata"
        }
    identity = h5_io.content_identity_of_household_weights(
        denied_tables["household"]["household_weight"].to_numpy(dtype=np.float64)
    )
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            manifest["publication_run_id"]: h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256="1" * 64,
                content_identity_sha256=identity,
                release_id="fixture-release",
                reason="fixture pool is excluded from the certifiable line",
                reference="microcosm#856; fixture-plan-gate",
            )
        },
        raising=False,
    )
    benign = tmp_path / "benign.h5"
    with pd.HDFStore(benign, mode="w") as store:
        for key, table in denied_tables.items():
            if key == "household":
                table = table.assign(household_weight=table["household_weight"] * 0.5)
            store.put(key, table)
    # Both on-disk checks see the benign file; the read is swapped to the
    # denied tables, as a pathname replacement between check and read would do.
    monkeypatch.setattr(
        h5_io, "read_frame_table", lambda store, entity: denied_tables[entity].copy()
    )
    with pytest.raises(ValueError, match="loaded frame"):
        h5_io.load_legacy_calibrated_us_h5(benign)


def test_selection_manifest_provenance_is_required_for_v2_and_denied_for_any(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from microcosm.build.us_runtime import warm_start_selection as wss

    def write(version: int, source: dict) -> Path:
        path = tmp_path / f"selection-v{version}-{len(list(tmp_path.iterdir()))}.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": version,
                    "join_key": list(wss.DEFAULT_SELECTION_JOIN_KEY),
                    "source": source,
                    "n_selected": 0,
                    "identities_sha256": wss._identities_digest(
                        tuple(wss.DEFAULT_SELECTION_JOIN_KEY), []
                    ),
                    "identities": [],
                }
            ),
            encoding="utf-8",
        )
        return path

    # A legacy v1 manifest with loose provenance still loads.
    assert (
        wss.load_selection_source_from_manifest(write(1, {"kind": "h5"})).n_identities
        == 0
    )
    # A v2 manifest must carry canonical byte and content provenance.
    with pytest.raises(ValueError, match="must record source.sha256"):
        wss.load_selection_source_from_manifest(write(2, {"kind": "h5"}))
    with pytest.raises(ValueError, match="must record source.sha256"):
        wss.load_selection_source_from_manifest(
            write(
                2,
                {"kind": "h5", "sha256": "A" * 64, "content_identity_sha256": "b" * 64},
            )
        )
    # The public writer cannot emit an unloadable v2 manifest.
    with pytest.raises(ValueError, match="must record source.sha256"):
        wss.write_selection_source_manifest(
            wss.SelectionSource(
                join_key=tuple(wss.DEFAULT_SELECTION_JOIN_KEY),
                identities=[],
                provenance={"kind": "h5"},
            ),
            tmp_path / "unwritable.json",
        )

    denied_h5 = "d" * 64
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            "denied-selection-publication": h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256=denied_h5,
                content_identity_sha256="2" * 64,
                release_id="fixture-release",
                reason="fixture pool is excluded",
                reference="microcosm#856; fixture-plan-gate",
            )
        },
        raising=False,
    )
    # Denied provenance is refused on either schema, byte or content, any case.
    with pytest.raises(ValueError, match="denied publication"):
        wss.load_selection_source_from_manifest(
            write(1, {"kind": "h5", "sha256": denied_h5.upper()})
        )
    with pytest.raises(ValueError, match="content identity"):
        wss.load_selection_source_from_manifest(
            write(
                2,
                {"kind": "h5", "sha256": "e" * 64, "content_identity_sha256": "2" * 64},
            )
        )


def test_fiscal_builder_binds_its_late_base_load_to_the_recorded_digest(
    tmp_path: Path,
) -> None:
    fiscal = _tool_module(
        "tools/build_us_fiscal_refresh_release.py", "fiscal_tool_bind"
    )
    base = tmp_path / "base.h5"
    base.write_bytes(b"benign base bytes")
    with pytest.raises(ValueError, match="not the base dataset whose identity"):
        fiscal._load_frame(base, expected_sha256="f" * 64)


def test_scoring_only_loader_is_not_reachable_from_release_paths() -> None:
    """The deny-list's only exception must stay a scoring-only ingress.

    Every non-test source file that names the scoring loader is listed here;
    a release builder, preflight, or pool tool that started calling it would
    reopen the release ingress the deny-list closes.
    """
    root = _TEST_PATHS.repository
    name = "load_authenticated_us_multispine_pool_for_scoring"
    allowed = {
        "packages/microcosm-build/src/microcosm/build/us_runtime/h5_io.py",
        "tools/score_us_release_head_to_head.py",
    }
    found = set()
    for folder in ("tools", "packages/microcosm-build/src"):
        for path in sorted((root / folder).rglob("*.py")):
            if name in path.read_text(encoding="utf-8"):
                found.add(path.relative_to(root).as_posix())
    assert found == allowed


def test_a_ready_pool_gives_the_same_receipt_in_each_mode(tmp_path: Path) -> None:
    """A simulation-ready pool is release evidence whatever the reading run's
    --checks mode; before 2.1 · 4 the opt-in for a gate-failed pool was
    refused on a ready one, and no opt-in is left to refuse."""
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    receipts = []
    for mode in ("enforce", "report", "skip"):
        _frame, manifest, authenticated_h5 = (
            load_authenticated_us_multispine_pool_for_release(
                manifest_path, checks_mode=mode
            )
        )
        receipts.append(
            us_multispine_pool_release_receipt(
                manifest, authenticated_h5, checks_mode=mode
            )
        )

    assert receipts[0]["status"] == "simulation_ready"
    assert receipts[1] == receipts[0]
    assert receipts[2] == receipts[0]


def test_a_gate_failed_pool_needs_a_run_that_does_not_enforce(
    tmp_path: Path,
) -> None:
    """A pool whose own checks failed is release evidence only for a run that
    does not enforce its checks: an enforcing run neither loads it nor takes
    a receipt from it, and an unknown mode is refused."""
    pytest.importorskip("tables")
    manifest_path = _write_gate_failed_pool(tmp_path)

    with pytest.raises(ValueError, match="not simulation-ready"):
        load_authenticated_us_multispine_pool_for_release(
            manifest_path, checks_mode="enforce"
        )
    with pytest.raises(ValueError, match="checks_mode must be one of"):
        load_authenticated_us_multispine_pool_for_release(
            manifest_path, checks_mode="waive"
        )
    for mode in ("report", "skip"):
        _frame, manifest, authenticated_h5 = (
            load_authenticated_us_multispine_pool_for_release(
                manifest_path, checks_mode=mode
            )
        )
        receipt = us_multispine_pool_release_receipt(
            manifest, authenticated_h5, checks_mode=mode
        )
        assert receipt["status"] == "gate_failed"
        assert receipt["agreement_gate_reference"]["battery_status"] == "red"
    with pytest.raises(ValueError, match="doesn't enforce its checks"):
        us_multispine_pool_release_receipt(
            manifest, authenticated_h5, checks_mode="enforce"
        )


@pytest.mark.parametrize(
    ("nested_passed", "failures"),
    ((False, []), (True, ["contradictory failure"])),
)
def test_release_receipt_rejects_incoherent_nested_gate_verdict(
    tmp_path: Path,
    nested_passed: bool,
    failures: list[str],
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    _frame, manifest, authenticated_h5 = (
        load_authenticated_us_multispine_pool_for_release(
            manifest_path,
            checks_mode="enforce",
        )
    )
    first_gate = next(iter(manifest["agreement_gate"]["gates"].values()))
    first_gate["passed"] = nested_passed
    first_gate["failures"] = failures
    authenticated_h5 = replace(
        authenticated_h5,
        manifest_payload_sha256=_json_sha256(manifest),
    )

    with pytest.raises(ValueError, match="incoherent passed verdict"):
        us_multispine_pool_release_receipt(
            manifest,
            authenticated_h5,
            checks_mode="enforce",
        )


def test_pool_h5_identity_requires_its_missing_manifest_sidecar(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    pool_path = tmp_path / "pool.h5"
    manifest_path.unlink()

    assert identify_us_multispine_pool_manifest(pool_path) == manifest_path


def test_pool_sidecar_identity_requires_authentication_even_without_h5_stamp(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    pool_path = tmp_path / "pool.h5"
    write_nullable_us_h5(
        _pool_frame(),
        pool_path,
        period=2024,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )
    manifest_path = pool_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps({"artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND}),
        encoding="utf-8",
    )

    assert identify_us_multispine_pool_manifest(pool_path) == manifest_path


def test_non_pool_h5_has_no_required_pool_manifest(tmp_path: Path) -> None:
    pytest.importorskip("tables")
    h5_path = tmp_path / "staging.h5"
    write_nullable_us_h5(
        _pool_frame(),
        h5_path,
        period=2024,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )

    assert identify_us_multispine_pool_manifest(h5_path) is None


def test_pool_sidecar_must_authenticate_the_requested_h5(tmp_path: Path) -> None:
    requested = tmp_path / "requested.h5"
    authenticated = tmp_path / "authenticated.h5"
    identity = AuthenticatedPoolH5(
        path=authenticated,
        sha256="a" * 64,
        size_bytes=1,
        publication_run_id="fixture-publication",
        manifest_sha256="b" * 64,
    )

    with pytest.raises(ValueError, match="authenticates a different H5"):
        require_authenticated_us_multispine_pool_h5(
            requested,
            identity,
            consumer="fixture consumer",
        )


@pytest.mark.parametrize(
    ("status", "simulation_ready"),
    (("simulation_ready", False), ("gate_failed", True), ("unknown", False)),
)
def test_scoring_pool_loader_rejects_incoherent_publication_status(
    tmp_path: Path,
    status: str,
    simulation_ready: bool,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = status
    manifest["simulation_ready"] = simulation_ready
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="not simulation-ready"):
        load_authenticated_us_multispine_pool_for_scoring(manifest_path)


@pytest.mark.parametrize("location", ("manifest", "h5"))
@pytest.mark.parametrize("value", (None, 1, True))
def test_ready_stacked_pool_loader_requires_exact_h5_materializer_binding(
    tmp_path: Path,
    location: str,
    value: object,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if location == "manifest":
        if value is None:
            del manifest["pool_h5"]["materializer_version"]
        else:
            manifest["pool_h5"]["materializer_version"] = value
    else:
        pool_path = Path(manifest["pool_h5"]["path"])
        with pd.HDFStore(pool_path, mode="a") as store:
            metadata = json.loads(str(store["_populace_staging_metadata"].iloc[0]))
            if value is None:
                del metadata["materializer_version"]
            else:
                metadata["materializer_version"] = value
            store.put(
                "_populace_staging_metadata",
                pd.Series([json.dumps(metadata, sort_keys=True)]),
                format="table",
            )
        manifest["pool_h5"]["sha256"] = _sha256(pool_path)
        manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="current H5 materializer version"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_requires_current_late_dag_proof(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["stage_receipts"]["impute"]["stacked_late_producer_dag"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="has no late-producer DAG receipt"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_rejects_schema_four_envelope(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 4
    diagnostics["schema_version"] = 4
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="legacy envelope carries stacked-only"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_cannot_be_downgraded_to_legacy(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 4
    manifest.pop("pipeline")
    manifest.pop("terminal_gates")
    diagnostics["schema_version"] = 4
    diagnostics.pop("pipeline")
    diagnostics.pop("semantic_kind")
    diagnostics.pop("terminal_gates")
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="legacy envelope carries stacked-only"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_cannot_be_stripped_into_legacy_shape(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 4
    for field in (
        "pipeline",
        "release_id",
        "sampling",
        "clone_attachment",
        "geography_assignment",
        "input_pins_digest",
        "late_producer_transition_authority_sha256",
        "stack_manifest",
        "terminal_gates",
        "operator_order",
        "stage_receipts",
        "worker_execution_authentication",
    ):
        manifest.pop(field, None)
    diagnostics["schema_version"] = 4
    for field in ("pipeline", "semantic_kind", "release_id", "terminal_gates"):
        diagnostics.pop(field, None)
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # A lazy strip that misses the pool_h5 receipt's materializer_version is
    # caught earliest, by the stacked-only-marker refusal.
    with pytest.raises(ValueError, match="stacked-only field"):
        load_simulation_ready_us_multispine_pool(manifest_path)

    # Even a complete strip must still refuse at the canonical-envelope check.
    manifest["pool_h5"].pop("materializer_version", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical legacy envelope"):
        load_simulation_ready_us_multispine_pool(manifest_path)


@pytest.mark.parametrize("authority", [None, "0" * 64])
def test_ready_stacked_pool_loader_rejects_late_authority_mismatch(
    tmp_path: Path,
    authority: str | None,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if authority is None:
        del manifest["late_producer_transition_authority_sha256"]
    else:
        manifest["late_producer_transition_authority_sha256"] = authority
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="independently carried late-producer transition authority",
    ):
        load_simulation_ready_us_multispine_pool(manifest_path)


@pytest.mark.parametrize("document", ["manifest", "diagnostics"])
def test_ready_stacked_pool_loader_rejects_divergent_terminal_gate_alias(
    tmp_path: Path,
    document: str,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if document == "manifest":
        manifest["terminal_gates"]["passed"] = False
    else:
        diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        diagnostics["terminal_gates"]["passed"] = False
        diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
        manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="terminal_gates do not match agreement_gate"):
        load_simulation_ready_us_multispine_pool(manifest_path)


@pytest.mark.parametrize("document", ["manifest", "diagnostics"])
def test_ready_stacked_pool_loader_requires_both_terminal_gate_aliases(
    tmp_path: Path,
    document: str,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if document == "manifest":
        del manifest["terminal_gates"]
    else:
        diagnostics_path = Path(manifest["agreement_diagnostics"]["path"])
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        del diagnostics["terminal_gates"]
        diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
        manifest["agreement_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="terminal_gates must be an object"):
        load_simulation_ready_us_multispine_pool(manifest_path)


# --------------------------------------------------------------------------
# --location-rule block_v1 (microcosm#696): the full ready-pool loader path
# --------------------------------------------------------------------------

_BLOCK_FIXTURE_LADDER_SHA256 = "e" * 64
_BLOCK_FIXTURE_LAYER_VINTAGES = {
    "block": "2020_census_block",
    "congressional_district": "119th_congress",
}
_BLOCK_FIXTURE_CPS_SHA256 = {2023: "a" * 64}
# The first native household and its PUF-support clone, when the fixture has
# one, sit in the first block; every other native household sits in the
# second. Every derived column is a prefix or ladder lookup of the one
# located block.
_BLOCK_FIXTURE_BLOCKS = ("060014001001000", "060014002002001")
_BLOCK_FIXTURE_LADDER_LOOKUPS = {
    "060014001001000": {"place_fips": "", "sldu": "06009", "sldl": "06018"},
    "060014002002001": {"place_fips": "53000", "sldu": "06010", "sldl": "06020"},
}


def _block_fixture_blocks(household: pd.DataFrame) -> pd.Series:
    """Each household row's fixture block: a clone carries its source's."""

    native = household.loc[
        household[support_clone_index_column("household")].eq(0), "household_id"
    ]
    block_by_source = {
        int(household_id): _BLOCK_FIXTURE_BLOCKS[min(position, 1)]
        for position, household_id in enumerate(native)
    }
    return pd.Series(
        [
            block_by_source[int(source_id)]
            for source_id in household[support_source_id_column("household")]
        ],
        index=household.index,
        dtype=object,
    )


def _block_location_root_attributes(seed: int) -> dict[str, str]:
    return {
        h5_io.POPULACE_LOCATION_RULE_ATTR: "block_v1",
        h5_io.POPULACE_LOCATION_SEED_ATTR: str(seed),
        h5_io.POPULACE_LOCATION_CLONES_ATTR: "1",
        h5_io.POPULACE_BLOCK_LADDER_SHA256_ATTR: _BLOCK_FIXTURE_LADDER_SHA256,
        h5_io.POPULACE_BLOCK_LADDER_VINTAGES_ATTR: json.dumps(
            _BLOCK_FIXTURE_LAYER_VINTAGES, sort_keys=True
        ),
    }


def _rewrite_as_block_location_pool(
    manifest_path: Path,
    *,
    seed: int = 5,
) -> dict[str, object]:
    """Turn the ready stacked fixture into a block_v1 pool and manifest."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        household = h5_io.read_frame_table(store, "household")
        blocks = _block_fixture_blocks(household)
        household["block_geoid"] = blocks
        household["tract_geoid"] = blocks.str[:11]
        household["county_fips"] = blocks.str[:5]
        # Alameda keeps its county as its 2023 county-equivalent.
        household["county_fips_2023"] = blocks.str[:5]
        for column in ("place_fips", "sldu", "sldl"):
            household[column] = pd.Series(
                [_BLOCK_FIXTURE_LADDER_LOOKUPS[block][column] for block in blocks],
                index=household.index,
                dtype=object,
            )
        household["cbsa_code"] = pd.Series(
            ["41860"] * len(household), index=household.index, dtype=object
        )
        store.put("household", household, format="fixed")
        attributes = store.get_node("/")._v_attrs
        for key, value in _block_location_root_attributes(seed).items():
            attributes[key] = value

    clone_column = support_clone_index_column("household")
    native = household.loc[household[clone_column].eq(0)]
    legacy = manifest["geography_assignment"]
    contract = h5_io.expected_us_stacked_block_location_contract(
        seed=seed,
        clones=1,
        block_ladder_sha256=_BLOCK_FIXTURE_LADDER_SHA256,
        crosswalk_sha256=(
            legacy["contract"]["authorities"][
                "congressional_district_vintage_crosswalk"
            ]["sha256"]
        ),
        cps_asec_sha256=_BLOCK_FIXTURE_CPS_SHA256,
    )
    location = {
        "rule": h5_io.US_STACKED_BLOCK_LOCATION_ALGORITHM_ID,
        "location_rule": "block_v1",
        "seed": seed,
        "clones": 1,
        "block_ladder": {
            "sha256": _BLOCK_FIXTURE_LADDER_SHA256,
            "layer_vintages": dict(_BLOCK_FIXTURE_LAYER_VINTAGES),
        },
        "households": len(native),
        "rows": len(native),
    }
    assignment = {
        **legacy,
        "contract": contract,
        "assigned_household_geography": (
            h5_io.ordered_household_block_location_receipt(
                native, boundary="block_v1 fixture"
            )
        ),
        "household_location": location,
        "gate": {
            "passed": True,
            "gates": {
                "us_block_location": {"passed": True},
                "us_puma_ladder": {"passed": True},
            },
        },
    }
    manifest["geography_assignment"] = assignment
    manifest["stage_receipts"]["geography_assignment"] = deepcopy(assignment)
    manifest["household_location"] = deepcopy(location)
    manifest["operator_order"] = list(
        h5_io.US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER
    )
    manifest["provenance_pins"] = {
        role: {
            "path": f"/fixture/{role}",
            "expected_sha256": authority["sha256"],
            "actual_sha256": authority["sha256"],
            "size_bytes": 1,
        }
        for role, authority in contract["authorities"].items()
    }
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_ready_stacked_pool_loader_accepts_a_block_location_pool(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(
        tmp_path,
        stacked=True,
        include_zero_weight_clone=True,
    )
    _rewrite_as_block_location_pool(manifest_path, seed=5)

    frame, manifest, _ = load_simulation_ready_us_multispine_pool(manifest_path)

    household = frame.table("household")
    blocks = household["block_geoid"].astype(str).tolist()
    clone = household[support_clone_index_column("household")].eq(1).tolist()
    # The first household, its clone (the last row) and the rest between.
    assert clone == [False] * (len(blocks) - 1) + [True]
    assert blocks[0] == blocks[-1] == _BLOCK_FIXTURE_BLOCKS[0]
    assert set(blocks[1:-1]) == {_BLOCK_FIXTURE_BLOCKS[1]}
    assert manifest["operator_order"] == list(
        h5_io.US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER
    )
    assert manifest["household_location"]["seed"] == 5
    assert h5_io.us_stacked_pool_operator_order(manifest) == (
        h5_io.US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda manifest: manifest.update(
                {"operator_order": list(US_STACKED_POOL_OPERATOR_ORDER)}
            ),
            "canonical late-DAG operator order",
        ),
        (
            lambda manifest: manifest["household_location"].update({"seed": 6}),
            "household_location record does not match",
        ),
        (
            lambda manifest: manifest["provenance_pins"].pop("block_ladder"),
            "geography authority 'block_ladder' differs",
        ),
    ],
)
def test_ready_stacked_pool_loader_refuses_a_changed_block_manifest(
    tmp_path: Path,
    mutate: Callable[[dict[str, object]], object],
    message: str,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = _rewrite_as_block_location_pool(manifest_path)
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_binds_block_location_root_attrs(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = _rewrite_as_block_location_pool(manifest_path, seed=5)
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        store.get_node("/")._v_attrs[h5_io.POPULACE_LOCATION_SEED_ATTR] = "6"
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="location root attributes"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_ready_stacked_pool_loader_refuses_block_drift_across_clones(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(
        tmp_path,
        stacked=True,
        include_zero_weight_clone=True,
    )
    manifest = _rewrite_as_block_location_pool(manifest_path)
    pool_path = Path(manifest["pool_h5"]["path"])
    clone_column = support_clone_index_column("household")
    with pd.HDFStore(pool_path, mode="a") as store:
        household = h5_io.read_frame_table(store, "household")
        clone_row = household[clone_column].eq(1)
        assert int(clone_row.sum()) == 1
        household.loc[clone_row, "sldl"] = "06099"
        store.put("household", household, format="fixed")
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="cloned household rows disagree.*sldl"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_legacy_stacked_manifest_refuses_h5_location_rule_attrs(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")
    manifest_path = _write_ready_pool(tmp_path, stacked=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_path = Path(manifest["pool_h5"]["path"])
    with pd.HDFStore(pool_path, mode="a") as store:
        store.get_node("/")._v_attrs[h5_io.POPULACE_LOCATION_RULE_ATTR] = "block_v1"
    manifest["pool_h5"]["sha256"] = _sha256(pool_path)
    manifest["pool_h5"]["size_bytes"] = pool_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="legacy-rule manifest"):
        load_simulation_ready_us_multispine_pool(manifest_path)


def test_nullable_h5_writer_refuses_a_frame_whose_shared_column_changed(
    tmp_path: Path,
) -> None:
    # The writer converts object strings to new arrays before writing them, so
    # only a check of the frame itself can see this column.
    source = _pool_frame_with_object_strings_on_every_entity()
    shared = source.replace_tables()
    np.asarray(source._tables["person"]["PERIDNUM"].array)[0] = "changed"

    with pytest.raises(SharedColumnChangedError) as raised:
        write_nullable_us_h5(
            shared,
            tmp_path / "pool.h5",
            period=2024,
            artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        )

    assert raised.value.changed_columns == (("person", "PERIDNUM"),)
    assert list(tmp_path.iterdir()) == []


def test_the_release_records_the_debt_and_vehicle_draw_rules(tmp_path: Path) -> None:
    fiscal = _tool_module("tools/build_us_fiscal_refresh_release.py", "fiscal_rules")
    path = tmp_path / "release.h5"
    tables = {
        "person": pd.DataFrame({"person_id": [1]}),
        "household": pd.DataFrame({"household_id": [1]}),
    }
    with pd.HDFStore(path, mode="w") as store:
        for name, table in tables.items():
            store.put(name, table)
    rules = {
        h5_io.SCF_EDUCATION_DEBT_RULE_ATTR: "debt rule",
        h5_io.SIPP_VEHICLE_RULE_ATTR: "vehicle rule",
    }

    fiscal._write_release_reference_person_rules(path, {})
    with pd.HDFStore(path, mode="r") as store:
        h5_io.restore_reference_person_rules(store, tables)
    assert not any(table.attrs for table in tables.values())

    fiscal._write_release_reference_person_rules(path, rules)
    with pd.HDFStore(path, mode="r") as store:
        h5_io.restore_reference_person_rules(store, tables)
    assert tables["person"].attrs == {h5_io.SCF_EDUCATION_DEBT_RULE_ATTR: "debt rule"}
    assert tables["household"].attrs == {h5_io.SIPP_VEHICLE_RULE_ATTR: "vehicle rule"}
