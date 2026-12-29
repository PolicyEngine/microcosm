"""The calibrated H5 written without holding the staging person table whole.

microcosm 1.7 · 3: ``_write_calibrated_artifact`` loads the staging tables
other than the person table whole, and only the listed person columns; it
copies every other person column to the calibrated H5 in row ranges. These
tests compare its output with a reference written the way the stage wrote it
before: the whole staging frame loaded, the same steps applied, and
``write_nullable_us_h5``. Both use the same stand-ins for the policyengine-us
engine, so the tests run without it.
"""

from __future__ import annotations

import enum
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_support.microcosm_build.frame_contents import (
    frame_columns_in_other_memory,
    frame_constructor_calls,
    frame_contents_sha256,
    h5_datasets_sha256,
    platform_independent_floats,
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.traced_memory import traced_peak_bytes
from test_support.microcosm_build.us_acs_local_release_tool import (
    open_local_check_run,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None, reason="requires pytables"
)


def _load_tool_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location("build_us_acs_local_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _MaritalStatus(enum.Enum):
    SINGLE = "single"
    MARRIED = "married"


#: The engine inputs the stand-in engine declares: (default, value type).
_INPUTS = {
    "age": (0, int),
    "employment_income": (0.0, float),
    "taxable_public_pension_income": (0.0, float),
    "taxable_federal_pension_income": (0.0, float),
    "rental_income": (0.0, float),
    "own_children_in_household": (0, int),
    "has_marketplace_health_coverage": (False, bool),
    "marital_status_input": (_MaritalStatus.SINGLE, _MaritalStatus),
    "is_disabled": (False, bool),
    "takes_up_medicare_if_eligible": (True, bool),
    "takes_up_wic_if_eligible": (True, bool),
    "employer_sponsored_insurance_premiums": (0.0, float),
    "state_fips": (0, int),
    "household_vehicles_owned": (0, int),
    "takes_up_snap_if_eligible": (True, bool),
    "spm_unit_capped_housing_subsidy_reported": (0.0, float),
    "tax_unit_childcare_expenses": (0.0, float),
}
#: Columns the stand-in classifier calls formula-owned.
_FORMULA_OWNED = {"adjusted_gross_income", "household_net_income"}
#: The registered nulls; one count differs from the data, so the manifest
#: records a count-drift warning.
_REGISTERED = (
    ("person", "rental_income"),
    ("person", "own_children_in_household"),
    ("person", "has_marketplace_health_coverage"),
    ("person", "marital_status_input"),
    ("household", "household_vehicles_owned"),
    ("spm_unit", "spm_unit_capped_housing_subsidy_reported"),
    ("tax_unit", "tax_unit_childcare_expenses"),
)

_STRINGS = pd.StringDtype(storage="python", na_value=np.nan)


def _staging_frame(
    households: int = 60, *, extra_float_columns: int = 0, seed: int = 3
):
    """A staging frame with one column of each kind the calibrated write handles."""

    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    generator = np.random.default_rng(seed)
    household_ids = np.arange(1, households + 1)
    members = generator.integers(1, 4, households)
    person_household = np.repeat(household_ids, members)
    persons = len(person_household)
    acs_household = household_ids % 3 != 0
    acs_person = np.repeat(acs_household, members)
    spine = np.where(acs_person, "acs_2024_1yr", "asec_puf")
    # The first person in household 2 survives the development sample.
    pensioner = np.arange(persons) == members[0]

    def with_nulls(values, rate):
        values = np.asarray(values, dtype=np.float64).copy()
        values[acs_person & (generator.random(persons) < rate)] = np.nan
        return values

    def nullable_flags(rate):
        flags = generator.random(persons) < 0.5
        return pd.array(
            np.where(acs_person & (generator.random(persons) < rate), None, flags),
            dtype="boolean",
        )

    person = {
        "person_id": np.arange(1, persons + 1),
        "person_household_id": person_household,
        "person_tax_unit_id": person_household,
        "person_spm_unit_id": person_household,
        "person_family_id": person_household,
        "person_marital_unit_id": np.arange(1, persons + 1),
        "person_spine": pd.array(spine, dtype=_STRINGS),
        "age": generator.integers(0, 90, persons),
        "employment_income": generator.normal(30_000, 9_000, persons),
        "taxable_public_pension_income": np.where(pensioner, 800.0, 0.0),
        "taxable_federal_pension_income": np.where(pensioner, 200.0, 0.0),
        "rental_income": with_nulls(generator.normal(500, 100, persons), 0.4),
        "own_children_in_household": with_nulls(generator.integers(0, 3, persons), 0.3),
        "has_marketplace_health_coverage": nullable_flags(0.5),
        "marital_status_input": pd.array(
            np.where(
                acs_person & (generator.random(persons) < 0.3),
                None,
                np.where(generator.random(persons) < 0.5, "SINGLE", "MARRIED"),
            ),
            dtype=_STRINGS,
        ),
        "is_disabled": generator.random(persons) < 0.1,
        "takes_up_medicare_if_eligible": nullable_flags(0.6),
        "takes_up_head_start_if_eligible": generator.random(persons) < 0.5,
        "would_claim_wic": nullable_flags(1.0),
        "medicare_part_b_premiums": generator.uniform(0, 2_000, persons),
        "employer_sponsored_insurance_premiums": generator.uniform(0, 5_000, persons),
        "adjusted_gross_income": generator.normal(40_000, 9_000, persons),
        "ACS_RAW_INCOME": with_nulls(generator.normal(100, 9, persons), 0.5),
        "raw_flag": nullable_flags(0.5),
        "occupation_code": pd.array(
            np.where(generator.random(persons) < 0.2, None, "4720"), dtype=_STRINGS
        ),
        "weeks_in_school": generator.integers(0, 52, persons).astype(np.int32),
        "hourly_wage": generator.uniform(10, 60, persons).astype(np.float32),
    }
    for index in range(extra_float_columns):
        person[f"input_float_{index}"] = generator.normal(0, 1, persons)
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_spine": pd.array(
                np.where(acs_household, "acs_2024_1yr", "asec_puf"), dtype=_STRINGS
            ),
            "state_fips": generator.integers(1, 57, households),
            "county_fips": pd.array(
                [
                    f"{value:05d}"
                    for value in generator.integers(1000, 56000, households)
                ],
                dtype=_STRINGS,
            ),
            "household_vehicles_owned": np.where(
                acs_household & (generator.random(households) < 0.5),
                np.nan,
                generator.integers(0, 3, households).astype(float),
            ),
            "household_net_income": generator.normal(60_000, 9_000, households),
            "owns_home": generator.random(households) < 0.6,
        }
    )
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": household_ids,
            "spm_unit_spine": household["household_spine"].array,
            "takes_up_snap_if_eligible": generator.random(households) < 0.7,
            "spm_unit_capped_housing_subsidy_reported": np.where(
                acs_household, np.nan, generator.uniform(0, 900, households)
            ),
        }
    )
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": household_ids,
            "tax_unit_childcare_expenses": np.where(
                acs_household & (household_ids % 2 == 0),
                np.nan,
                generator.uniform(0, 3_000, households),
            ),
        }
    )
    tables = {
        "person": pd.DataFrame(person),
        "household": household,
        "tax_unit": tax_unit,
        "spm_unit": spm_unit,
        "family": pd.DataFrame({"family_id": household_ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": np.arange(1, persons + 1)}),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                generator.uniform(50, 400, households), WeightKind.IMPORTANCE
            )
        },
    )


def _register(frame, registered=_REGISTERED) -> list[dict]:
    entries = []
    for entity, column in registered:
        missing = int(frame.table(entity)[column].isna().sum())
        if (entity, column) == ("tax_unit", "tax_unit_childcare_expenses"):
            missing += 1
        entries.append({"entity": entity, "column": column, "missing_rows": missing})
    return entries


def _sample_households(frame):
    keep = frame.table("person")["person_household_id"].to_numpy() % 4 != 1
    return frame.select(keep)


def _stand_in_take_up(frame, *, seed):
    """Fill one loaded person column, and make a household column nullable
    Booleans with missing values, as a step changes loaded columns in place."""

    from microcosm.frame import Frame

    tables = {entity: frame.table(entity) for entity in frame.entities}
    person = tables["person"].copy()
    person["takes_up_medicare_if_eligible"] = (
        person["takes_up_medicare_if_eligible"].fillna(True).astype(bool)
    )
    tables["person"] = person
    household = tables["household"].copy()
    flags = household["owns_home"].to_numpy(dtype=bool)
    household["owns_home"] = pd.array(
        np.where(household["household_spine"].eq("acs_2024_1yr"), None, flags),
        dtype="boolean",
    )
    tables["household"] = household
    return (
        Frame(
            tables,
            frame.schema,
            {"household": frame.weights_for("household")},
            frame.strata,
            mass_log=frame.mass_log,
        ),
        {"assigned_sha256": "", "seed": seed},
    )


def _install_stand_ins(
    module,
    monkeypatch,
    *,
    sampled: bool = False,
    take_up=None,
    inputs=None,
    formula_owned=None,
):
    from microcosm.build.gates import GateResult
    from microcosm.data import stored_inputs

    inputs = _INPUTS if inputs is None else inputs
    formula_owned = _FORMULA_OWNED if formula_owned is None else formula_owned
    variables = {
        name: SimpleNamespace(default_value=default, value_type=value_type)
        for name, (default, value_type) in inputs.items()
    }
    monkeypatch.setattr(
        module,
        "_default_reviewed_null_engine",
        lambda: SimpleNamespace(variables=lambda: list(inputs)),
    )
    monkeypatch.setattr(
        module,
        "_default_reviewed_null_system",
        lambda: SimpleNamespace(variables=variables),
    )
    monkeypatch.setattr(
        module,
        "_formula_owned_column_names",
        lambda columns_by_entity: (
            formula_owned
            & {column for columns in columns_by_entity.values() for column in columns}
        ),
    )
    monkeypatch.setattr(
        stored_inputs,
        "installed_us_engine",
        lambda: SimpleNamespace(variables=set(inputs)),
    )
    for name in (
        "_require_local_immigration",
        "_require_local_work_disability",
        "_require_local_income_transfer",
        "_require_local_dependent_income",
        "_require_local_ssi_disability",
        "_require_local_receipt_anchors",
        "_require_local_spm_units",
        "_require_local_hours",
    ):
        monkeypatch.setattr(module, name, lambda *a, **k: None)
    # The check's binding reads the passing gate the check returns.
    monkeypatch.setattr(
        module,
        "_require_acs_self_employment_identity",
        lambda *a, **k: GateResult(name="acs_self_employment_identity", passed=True),
    )
    # The calibrate step opens the check run its write's checks go through
    # (microcosm#2172); each write here opens its own, as each calibrate run
    # does.
    write = module._write_calibrated_artifact

    def write_in_a_check_run(args, *positional, **keywords):
        with open_local_check_run(module, args.checkpoint_dir):
            return write(args, *positional, **keywords)

    monkeypatch.setattr(module, "_write_calibrated_artifact", write_in_a_check_run)
    monkeypatch.setattr(
        module, "_recorded_take_up", lambda identity: {"seed": 7, "assigned_sha256": ""}
    )
    monkeypatch.setattr(module, "_with_local_take_up", take_up or _stand_in_take_up)
    monkeypatch.setattr(
        module,
        "_recorded_ssi_medicaid_take_up",
        lambda *a, **k: ({"assigned_sha256": "", "assignment_file": ""}, None),
    )
    monkeypatch.setattr(
        module, "_with_recorded_ssi_medicaid_take_up", lambda frame, *a: frame
    )
    # microcosm#1720: the recorded ACS ACA take-up runs on the same rung.
    monkeypatch.setattr(
        module,
        "_recorded_aca_take_up",
        lambda *a, **k: ({"assigned_sha256": "", "assignment_file": ""}, None),
    )
    monkeypatch.setattr(module, "_with_recorded_aca_take_up", lambda frame, *a: frame)
    # microcosm#1712 part B: and the recorded ACS SNAP take-up.
    monkeypatch.setattr(
        module,
        "_recorded_snap_take_up",
        lambda *a, **k: ({"assigned_sha256": "", "assignment_file": ""}, None),
    )
    monkeypatch.setattr(module, "_with_recorded_snap_take_up", lambda frame, *a: frame)
    monkeypatch.setattr(
        module,
        "_resample_like_materialize",
        (lambda frame, identity: _sample_households(frame))
        if sampled
        else (lambda frame, identity: frame),
    )


def _run_inputs(
    module, tmp_path: Path, frame, *, sampled: bool = False, registered=_REGISTERED
):
    """Write the staging H5, its summary and the lean checkpoint; return the
    stage's arguments and calibrated weights for its households."""

    from microcosm.build.us_runtime.h5_io import (
        LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        write_nullable_us_h5,
    )

    staging = tmp_path / "staging.h5"
    write_nullable_us_h5(
        frame,
        staging,
        period=module.PERIOD,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )
    pensions = ["taxable_public_pension_income", "taxable_federal_pension_income"]
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "output": {"sha256": module._sha256(staging)},
                "engine_versions": {
                    "policyengine_us": module._installed_engine_version()
                },
                "reviewed_limitations": [],
                "reviewed_engine_input_nulls": _register(frame, registered),
                "transfer_coverage": {"registered_inputs": pensions},
                "orchestration": {
                    "max_households": None,
                    "provenance": {
                        "imputed_inputs": [
                            {
                                "entity": "person",
                                "column": column,
                                "unmodeled_recipient_rows": 0,
                            }
                            for column in pensions
                        ]
                    },
                },
            }
        )
    )
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    kept = _sample_households(frame) if sampled else frame
    household_ids = kept.table("household")["household_id"].to_numpy()
    with pd.HDFStore(checkpoint / "target_frame_lean.h5", mode="w") as store:
        store.put("household", pd.DataFrame({"household_id": household_ids}))
    args = module._parse_args(
        [
            "--stage",
            "calibrate",
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(checkpoint),
            "--out-h5",
            str(tmp_path / "out.h5"),
        ]
    )
    weights = np.random.default_rng(11).uniform(20, 900, len(household_ids))
    return args, weights


def _run_identity(module, args) -> dict:
    """The run identity as materialize would record it for the staging H5
    now at ``args.staging_h5``: its SHA-256, which the write compares the
    file with when it opens it. The steps that read the rest of the run
    identity are stand-ins."""

    return {"staging_sha256": module._sha256(args.staging_h5)}


def _whole_frame_reference(module, args, weights, out_path: Path, manifest: Path):
    """The calibrated H5 as the stage wrote it before 1.7 · 3: the whole
    staging frame loaded, the same steps, then ``write_nullable_us_h5``."""

    from microcosm.build.us_runtime.h5_io import (
        load_legacy_calibrated_us_h5,
        write_nullable_us_h5,
    )
    from microcosm.frame import Frame, WeightKind, Weights

    identity: dict = {}
    frame = load_legacy_calibrated_us_h5(args.staging_h5)
    frame, take_up = module._with_local_take_up(frame, seed=7)
    frame = module._resample_like_materialize(frame, identity)
    frame = module._with_recorded_ssi_medicaid_take_up(frame, None, None)
    frame = module._with_recorded_aca_take_up(frame, None, None)
    frame = module._with_recorded_snap_take_up(frame, None, None)
    frame = module.county_surface.apply_recorded_support(
        frame, identity, args.checkpoint_dir
    )
    projected, dropped = module.project_input_only(frame, period=module.PERIOD)
    projected, fills, _ = module.fill_reviewed_nulls(
        projected,
        module._staging_summary_path(args),
        manifest_path=manifest,
        period=module.PERIOD,
    )
    live = module._with_live_stored_inputs(projected)
    projected = live.frame
    calibrated = Frame(
        {entity: projected.table(entity) for entity in projected.entities},
        projected.schema,
        {"household": Weights(weights, WeightKind.CALIBRATED)},
        projected.strata,
        mass_log=projected.mass_log,
    )
    write_nullable_us_h5(
        calibrated,
        out_path,
        period=module.PERIOD,
        artifact_kind="calibrated_local_area_artifact",
    )
    return {
        "dropped": dropped,
        "fills": fills,
        "take_up": take_up,
        "live": live.provenance,
    }


def _hdf_nodes(path: Path) -> dict[str, tuple[str, dict[str, str], bytes | None]]:
    import tables

    nodes = {}
    with tables.open_file(path, mode="r") as handle:
        for node in handle.walk_nodes("/"):
            attributes = {
                name: repr(node._v_attrs[name])
                for name in node._v_attrs._f_list("user")
            }
            data = pickle.dumps(node.read()) if isinstance(node, tables.Leaf) else None
            nodes[node._v_pathname] = (type(node).__name__, attributes, data)
    return nodes


def _write_both(module, monkeypatch, tmp_path, *, sampled=False, range_bytes=None):
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch, sampled=sampled)
    args, weights = _run_inputs(module, tmp_path, frame, sampled=sampled)
    reference = _whole_frame_reference(
        module,
        args,
        weights,
        tmp_path / "reference.h5",
        tmp_path / "reference_fills.json",
    )
    if range_bytes is not None:
        monkeypatch.setattr(module, "_CALIBRATED_EXPORT_RANGE_BYTES", range_bytes)
    code = module._repo_code_identity(allow_dirty=True)
    module._write_calibrated_artifact(
        args, weights, _run_identity(module, args), {}, code=code
    )
    return args, weights, reference, code


@pytest.mark.parametrize("sampled", [False, True], ids=["full", "development-rung"])
@pytest.mark.parametrize(
    "range_bytes", [64, 1 << 30], ids=["small-ranges", "one-range"]
)
def test_streamed_calibrated_h5_decodes_as_the_whole_frame_write(
    tmp_path, monkeypatch, sampled, range_bytes
) -> None:
    from microcosm.build.us_runtime.h5_io import read_nullable_us_h5_metadata
    from microcosm.frame.materialize import read_frame_table

    module = _load_tool_module()
    args, _, _, _ = _write_both(
        module, monkeypatch, tmp_path, sampled=sampled, range_bytes=range_bytes
    )
    with (
        pd.HDFStore(args.out_h5, mode="r") as streamed,
        pd.HDFStore(tmp_path / "reference.h5", mode="r") as reference,
    ):
        assert sorted(streamed.keys()) == sorted(reference.keys())
        person = read_frame_table(streamed, "person")
        pensioner = person.loc[person["person_household_id"] == 2].iloc[0]
        assert pensioner["taxable_public_pension_income"] == 800.0
        assert pensioner["taxable_federal_pension_income"] == 200.0
        for entity in (
            "person",
            "household",
            "tax_unit",
            "spm_unit",
            "family",
            "marital_unit",
        ):
            pd.testing.assert_frame_equal(
                read_frame_table(streamed, entity),
                read_frame_table(reference, entity),
                check_exact=True,
            )
        assert streamed.get_node("/")._v_attrs._f_list("user") == reference.get_node(
            "/"
        )._v_attrs._f_list("user")
    assert read_nullable_us_h5_metadata(args.out_h5) == read_nullable_us_h5_metadata(
        tmp_path / "reference.h5"
    )


@pytest.mark.parametrize("sampled", [False, True], ids=["full", "development-rung"])
def test_streamed_calibrated_h5_stores_each_column_as_the_whole_frame_write(
    tmp_path, monkeypatch, sampled
) -> None:
    """Each column is stored the same way: the same storage kind and NumPy
    dtype, the same nullable-Boolean codec. Only the order of a table's
    arrays may differ: pandas keeps an unmerged table's arrays in the order
    its edits left them, which the streamed write does not reproduce."""

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    module = _load_tool_module()
    args, _, _, _ = _write_both(
        module, monkeypatch, tmp_path, sampled=sampled, range_bytes=256
    )
    with (
        pd.HDFStore(args.out_h5, mode="r") as streamed,
        pd.HDFStore(tmp_path / "reference.h5", mode="r") as reference,
    ):
        for entity in (
            "person",
            "household",
            "tax_unit",
            "spm_unit",
            "family",
            "marital_unit",
        ):
            written = FixedFrameTableReader(streamed, entity)
            expected = FixedFrameTableReader(reference, entity)
            assert written.columns == expected.columns
            assert written.nrows == expected.nrows
            assert written.nullable_boolean_columns == expected.nullable_boolean_columns
            for column in expected.columns:
                assert written.is_row_readable(column) == expected.is_row_readable(
                    column
                )
                assert written.dtype(column) == expected.dtype(column)
            assert sorted(written.whole_column_groups()) == sorted(
                expected.whole_column_groups()
            )


@pytest.mark.parametrize("sampled", [False, True], ids=["full", "development-rung"])
def test_streamed_calibrated_write_records_what_the_whole_frame_write_records(
    tmp_path, monkeypatch, sampled
) -> None:
    module = _load_tool_module()
    args, weights, reference, code = _write_both(
        module, monkeypatch, tmp_path, sampled=sampled, range_bytes=4096
    )
    assert json.loads(
        (args.checkpoint_dir / "consumer_reviewed_null_fills.json").read_text()
    ) == json.loads((tmp_path / "reference_fills.json").read_text())
    export = json.loads((args.checkpoint_dir / "consumer_export.json").read_text())
    assert export["out_h5_sha256"] == module._sha256(args.out_h5)
    assert export["code"] == code
    assert export["held_back_formula_owned"] == reference["dropped"]
    assert export["held_back_total"] == sum(
        len(v) for v in reference["dropped"].values()
    )
    assert export["filled_columns"] == len(reference["fills"])
    assert export["total_values_filled"] == sum(
        fill["filled_rows"] for fill in reference["fills"]
    )
    assert export["acs_local_take_up"] == reference["take_up"]
    assert export["live_stored_inputs"] == reference["live"]
    assert export["weights_sha256"] == module._weights_digest(weights)
    # The fixture exercises every kind of fill and the count-drift warning.
    fills = json.loads((tmp_path / "reference_fills.json").read_text())
    assert {(fill["entity"], fill["column"]) for fill in fills["fills"]} == set(
        _REGISTERED
    )
    assert fills["count_mismatch_warnings"]


def test_streamed_calibrated_h5_holds_every_kind_of_column(
    tmp_path, monkeypatch
) -> None:
    """The fixture reaches each path of the streamed write: filled staged
    number, Boolean and string columns, an unfilled object column, a
    nullable Boolean column with its codec attribute, dropped formula-owned
    and retired columns, and the moved WIC decision."""

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    module = _load_tool_module()
    args, _, _, _ = _write_both(module, monkeypatch, tmp_path, range_bytes=256)
    with pd.HDFStore(args.out_h5, mode="r") as store:
        person = FixedFrameTableReader(store, "person")
        assert person.dtype("own_children_in_household") == np.dtype(np.int64)
        assert person.dtype("has_marketplace_health_coverage") == np.dtype(bool)
        assert not person.is_row_readable("raw_flag")
        assert FixedFrameTableReader(store, "household").nullable_boolean_columns == (
            frozenset({"owns_home"})
        )
        assert person.columns[-1] == "takes_up_wic_if_eligible"
        for absent in (
            "would_claim_wic",
            "medicare_part_b_premiums",
            "adjusted_gross_income",
        ):
            assert absent not in person.columns
        decoded = person.read_columns(["marital_status_input", "rental_income"])
        assert decoded["marital_status_input"].notna().all()
        assert decoded["rental_income"].notna().all()
        assert (
            "household_net_income"
            not in FixedFrameTableReader(store, "household").columns
        )


def test_calibrated_write_never_loads_the_staging_frame_whole(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    import microcosm.build.us_runtime.h5_io as h5_io

    def refuse(*args, **kwargs):
        raise AssertionError("the calibrated write loaded the staging frame whole")

    monkeypatch.setattr(module, "_load_staging_frame", refuse)
    monkeypatch.setattr(h5_io, "load_legacy_calibrated_us_h5", refuse)
    loaded_person_columns = []
    real_frame = module._staging_frame_for_calibrated_write

    def recorded(staging):
        loaded = real_frame(staging)
        loaded_person_columns.extend(loaded.table("person").columns)
        return loaded

    monkeypatch.setattr(module, "_staging_frame_for_calibrated_write", recorded)
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )
    assert Path(args.out_h5).exists()
    assert set(loaded_person_columns) <= set(module.CALIBRATED_EXPORT_PERSON_COLUMNS)
    assert "employment_income" not in loaded_person_columns


def _person_table_bytes(frame) -> int:
    return int(frame.table("person").memory_usage(deep=True).sum())


def _traced_peaks(module, monkeypatch, tmp_path: Path, *, extra_float_columns: int):
    """Traced peaks of the streamed and the whole-frame write of one staging
    file, and the staging person table's size in memory."""

    frame = _staging_frame(households=4_000, extra_float_columns=extra_float_columns)
    person_bytes = _person_table_bytes(frame)
    tmp_path.mkdir()
    args, weights = _run_inputs(module, tmp_path, frame)
    del frame
    code = module._repo_code_identity(allow_dirty=True)
    # One untraced run imports everything the write imports.
    module._write_calibrated_artifact(
        args, weights, _run_identity(module, args), {}, code=code
    )
    streamed_peak, _ = traced_peak_bytes(
        lambda: module._write_calibrated_artifact(
            args, weights, _run_identity(module, args), {}, code=code
        )
    )
    whole_frame_peak, _ = traced_peak_bytes(
        _whole_frame_reference,
        module,
        args,
        weights,
        tmp_path / "reference.h5",
        tmp_path / "fills.json",
    )
    return streamed_peak, whole_frame_peak, person_bytes


def test_calibrated_write_peak_memory_does_not_grow_with_the_person_table(
    tmp_path, monkeypatch
) -> None:
    """Widening the staging person table raises the whole-frame write's traced
    peak by several times the added bytes, and the streamed write's by a small
    share of them: it holds row ranges, the listed person columns and the
    other tables, not the person table."""

    module = _load_tool_module()
    _install_stand_ins(module, monkeypatch)
    monkeypatch.setattr(module, "_CALIBRATED_EXPORT_RANGE_BYTES", 256 * 1024)
    narrow = _traced_peaks(
        module, monkeypatch, tmp_path / "narrow", extra_float_columns=50
    )
    wide = _traced_peaks(
        module, monkeypatch, tmp_path / "wide", extra_float_columns=650
    )
    added_bytes = wide[2] - narrow[2]
    assert wide[1] - narrow[1] > 2 * added_bytes
    assert wide[0] - narrow[0] < 0.1 * added_bytes, (narrow, wide)


def test_a_step_reading_an_unloaded_person_column_is_refused(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()

    def reads_more(frame, *, seed):
        if "employment_income" in frame.table("person"):
            pytest.fail("an unloaded column read as present")
        return frame, {"assigned_sha256": ""}

    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch, take_up=reads_more)
    args, weights = _run_inputs(module, tmp_path, frame)
    # The shared unloaded-column table from microcosm.build.fixed_frame_tables.
    with pytest.raises(KeyError, match="were not loaded"):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not Path(args.out_h5).exists()


def test_a_step_adding_a_person_column_is_refused(tmp_path, monkeypatch) -> None:
    from microcosm.frame import Frame

    module = _load_tool_module()

    def adds_a_column(frame, *, seed):
        tables = {entity: frame.table(entity) for entity in frame.entities}
        tables["person"] = tables["person"].assign(new_flag=True)
        return (
            Frame(tables, frame.schema, {"household": frame.weights_for("household")}),
            {"assigned_sha256": ""},
        )

    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch, take_up=adds_a_column)
    args, weights = _run_inputs(module, tmp_path, frame)
    with pytest.raises(SystemExit, match="added, removed or reordered person"):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not Path(args.out_h5).exists()


def test_a_staging_file_that_changes_during_the_write_is_refused(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    real_frame = module._staging_frame_for_calibrated_write

    def then_change(staging):
        loaded = real_frame(staging)
        with open(args.staging_h5, "ab") as handle:
            handle.write(b"appended")
        return loaded

    monkeypatch.setattr(module, "_staging_frame_for_calibrated_write", then_change)
    (Path(args.out_h5)).write_bytes(b"previous artifact")
    with pytest.raises(ValueError, match="changed while being read"):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert Path(args.out_h5).read_bytes() == b"previous artifact"
    assert not (args.checkpoint_dir / "consumer_export.json").exists()
    assert not list(Path(args.out_h5).parent.glob(".out.h5.*.tmp"))


def test_an_unregistered_null_in_a_streamed_column_is_refused_before_the_h5(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    summary_path = module._staging_summary_path(args)
    summary = json.loads(summary_path.read_text())
    summary["reviewed_engine_input_nulls"] = [
        entry
        for entry in summary["reviewed_engine_input_nulls"]
        if entry["column"] != "rental_income"
    ]
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(module.UnregisteredNullError, match=r"person\.rental_income"):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not Path(args.out_h5).exists()
    manifest = json.loads(
        (args.checkpoint_dir / "consumer_reviewed_null_fills.json").read_text()
    )
    assert [
        violation["column"] for violation in manifest["unregistered_violations"]
    ] == ["rental_income"]


@pytest.mark.parametrize(
    "tags",
    [
        pd.Series(["acs", None, "acs", "asec"], dtype="string"),
        pd.Series(["acs", None, "acs", "asec"], dtype=object),
        pd.Series(["acs", np.nan, "acs", "asec"], dtype=_STRINGS),
        pd.Series(["acs", "acs", "acs", "asec"], dtype="category"),
    ],
    ids=["string-with-NA", "object", "canonical-string", "category"],
)
def test_null_rows_by_origin_tag_match_the_three_valued_count(tags) -> None:
    """The per-tag null counts in the fill manifest skip rows whose tag is
    missing, as pandas' three-valued ``&`` of two Series did."""

    module = _load_tool_module()
    missing = np.array([True, True, False, True])
    expected = {
        str(spine): int((pd.Series(missing) & tags.eq(spine)).sum())
        for spine in sorted(map(str, tags.dropna().unique()))
        if int((pd.Series(missing) & tags.eq(spine)).sum())
    }
    assert module._missing_rows_by_spine(missing, tags) == expected


def _with_person_table(frame, person):
    from microcosm.frame import Frame

    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = person
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


def _assert_tables_match_the_reference(args, reference_path: Path) -> None:
    from microcosm.frame.materialize import read_frame_table

    with (
        pd.HDFStore(args.out_h5, mode="r") as streamed,
        pd.HDFStore(reference_path, mode="r") as reference,
    ):
        for entity in (
            "person",
            "household",
            "tax_unit",
            "spm_unit",
            "family",
            "marital_unit",
        ):
            pd.testing.assert_frame_equal(
                read_frame_table(streamed, entity),
                read_frame_table(reference, entity),
                check_exact=True,
            )


def test_an_object_column_missing_on_the_first_rows_is_written(
    tmp_path, monkeypatch
) -> None:
    """pandas reads a row range of an object column with only missing values
    as its string dtype; the write must still accept a correct file whose
    object column is missing on the first thousand rows (review round 1)."""

    module = _load_tool_module()
    frame = _staging_frame(households=800)
    person = frame.table("person").copy()
    flags = person["raw_flag"].copy()
    flags.iloc[:1_000] = pd.NA
    person["raw_flag"] = flags
    assert person["raw_flag"].iloc[1_000:].notna().any()
    frame = _with_person_table(frame, person)
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    _whole_frame_reference(
        module, args, weights, tmp_path / "reference.h5", tmp_path / "fills.json"
    )
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )
    _assert_tables_match_the_reference(args, tmp_path / "reference.h5")


@pytest.mark.parametrize("sampled", [False, True], ids=["full", "development-rung"])
def test_a_copied_number_column_filled_with_a_text_default_is_written(
    tmp_path, monkeypatch, sampled
) -> None:
    """A copied float column missing on every row, filled with an Enum
    default, is stored as the strings the whole-frame write stores (review
    round 1)."""

    module = _load_tool_module()
    frame = _staging_frame()
    person = frame.table("person").assign(cps_race_input=np.nan)
    frame = _with_person_table(frame, person)
    inputs = {**_INPUTS, "cps_race_input": (_MaritalStatus.MARRIED, _MaritalStatus)}
    registered = (*_REGISTERED, ("person", "cps_race_input"))
    _install_stand_ins(module, monkeypatch, sampled=sampled, inputs=inputs)
    args, weights = _run_inputs(
        module, tmp_path, frame, sampled=sampled, registered=registered
    )
    _whole_frame_reference(
        module, args, weights, tmp_path / "reference.h5", tmp_path / "fills.json"
    )
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )
    _assert_tables_match_the_reference(args, tmp_path / "reference.h5")


def _record_staging(staging: Path) -> None:
    """Name the staging H5 as it now stands in its summary, as the writer that
    left it so would have; the stage refuses a summary of another file."""

    path = staging.with_suffix(".summary.json")
    summary = json.loads(path.read_text())
    summary["output"]["sha256"] = hashlib.sha256(staging.read_bytes()).hexdigest()
    path.write_text(json.dumps(summary))


def _restore_person_column(staging: Path, column: str, values) -> None:
    """Store a person column ``write_nullable_us_h5`` would refuse, as an older
    or foreign writer could have."""

    from microcosm.frame.materialize import put_frame_table, read_frame_table

    with pd.HDFStore(staging, mode="a") as store:
        person = read_frame_table(store, "person")
        person[column] = values
        store.remove("person")
        put_frame_table(store, "person", person, preferred_format="fixed")
    _record_staging(staging)


def test_a_mixed_object_column_is_refused_at_load_even_when_it_is_dropped(
    tmp_path, monkeypatch
) -> None:
    """The whole-frame load refused an object column mixing strings and other
    values before any step, even one the projection then drops; so does the
    narrow load (review round 1)."""

    module = _load_tool_module()
    frame = _staging_frame()

    def must_not_run(frame, *, seed):
        raise AssertionError("a step ran after a refused load")

    _install_stand_ins(
        module,
        monkeypatch,
        take_up=must_not_run,
        formula_owned=_FORMULA_OWNED | {"mixed_formula"},
    )
    args, weights = _run_inputs(module, tmp_path, frame)
    persons = len(frame.table("person"))
    _restore_person_column(
        args.staging_h5,
        "mixed_formula",
        pd.Series(["a" if row % 2 else 1.5 for row in range(persons)], dtype=object),
    )
    with pytest.raises(
        TypeError, match=r"ambiguous object column person\.mixed_formula"
    ):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not Path(args.out_h5).exists()


def test_a_staging_change_is_refused_before_the_fill_manifest_is_written(
    tmp_path, monkeypatch
) -> None:
    """The whole-frame load refused a staging file that changed while it was
    read before any record was written (review round 1)."""

    module = _load_tool_module()
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    real_frame = module._staging_frame_for_calibrated_write

    def then_change(staging):
        loaded = real_frame(staging)
        with open(args.staging_h5, "ab") as handle:
            handle.write(b"appended")
        return loaded

    monkeypatch.setattr(module, "_staging_frame_for_calibrated_write", then_change)
    with pytest.raises(ValueError, match="changed while being read"):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not (args.checkpoint_dir / "consumer_reviewed_null_fills.json").exists()
    assert not Path(args.out_h5).exists()


def test_a_staging_file_replaced_since_materialize_hashed_it_is_refused(
    tmp_path, monkeypatch
) -> None:
    """Calibrate's staging read compares the file with the staging digest
    run_identity.json records, before any table is read for the write.

    The replacement is a valid staging H5 with the same households and other
    values, so it is consistent with itself while it is read: only a read
    that compares the file with the run identity's digest can refuse it.
    """

    from microcosm.build.us_runtime.h5_io import (
        LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        write_nullable_us_h5,
    )

    module = _load_tool_module()
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    identity = _run_identity(module, args)
    person = frame.table("person").copy()
    person["employment_income"] = person["employment_income"] + 1.0
    write_nullable_us_h5(
        _with_person_table(frame, person),
        args.staging_h5,
        period=module.PERIOD,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )
    assert module._sha256(args.staging_h5) != identity["staging_sha256"]
    tables_read: list[object] = []
    real_frame = module._staging_frame_for_calibrated_write

    def recorded(staging):
        tables_read.append(staging)
        return real_frame(staging)

    monkeypatch.setattr(module, "_staging_frame_for_calibrated_write", recorded)
    with pytest.raises(ValueError, match="is not the file the caller hashed"):
        module._write_calibrated_artifact(
            args,
            weights,
            identity,
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert tables_read == []
    assert not (args.checkpoint_dir / "consumer_reviewed_null_fills.json").exists()
    assert not (args.checkpoint_dir / "consumer_export.json").exists()
    assert not Path(args.out_h5).exists()


def test_the_calibrated_artifact_stores_the_reported_social_security_names(
    tmp_path, monkeypatch
) -> None:
    """The staging H5 names the four Social Security amounts as the build
    does; the calibrated H5 stores them under their ``_reported`` names, at the
    end of the person table, with the staging values."""

    from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES
    from microcosm.frame import Frame
    from microcosm.frame.materialize import read_frame_table

    module = _load_tool_module()
    staged = _staging_frame()
    person = staged.table("person")
    generator = np.random.default_rng(5)
    amounts = {
        name: np.round(generator.uniform(0, 20_000, len(person)), 2)
        for name in REPORTED_SOCIAL_SECURITY_NAMES
    }
    frame = Frame(
        {
            **{entity: staged.table(entity) for entity in staged.entities},
            "person": person.assign(**amounts),
        },
        staged.schema,
        {"household": staged.weights_for("household")},
    )
    inputs = {**_INPUTS, **dict.fromkeys(REPORTED_SOCIAL_SECURITY_NAMES, (0.0, float))}
    _install_stand_ins(module, monkeypatch, inputs=inputs)
    args, weights = _run_inputs(module, tmp_path, frame)

    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )

    with pd.HDFStore(args.out_h5, mode="r") as store:
        written = read_frame_table(store, "person")
    stored_names = list(REPORTED_SOCIAL_SECURITY_NAMES.values())
    assert list(written.columns)[-4:] == stored_names
    assert not set(REPORTED_SOCIAL_SECURITY_NAMES) & set(written.columns)
    rows = written["person_id"].to_numpy() - 1
    for build_name, stored_name in REPORTED_SOCIAL_SECURITY_NAMES.items():
        np.testing.assert_array_equal(
            written[stored_name].to_numpy(dtype=np.float64), amounts[build_name][rows]
        )


def test_the_listed_person_columns_hold_every_column_the_steps_check_by_name() -> None:
    """Steps that check a person column's presence through ``table.columns``
    are not caught by the narrow table's guard, so their columns must be
    listed (review round 1)."""

    from microcosm.build.us_runtime.acs_local_take_up import (
        _AGE_COLUMN,
        _MEDICARE_COVERAGE,
    )
    from microcosm.build.us_runtime.esi_premiums import US_ESI_PREMIUMS_OUTPUT_COLUMNS
    from microcosm.build.us_runtime.retired_stored_inputs import (
        LIVE_WIC_INPUT,
        RETIRED_PART_B_INPUT,
        RETIRED_WIC_INPUT,
    )
    from microcosm.build.us_runtime.take_up import _SOURCE_IDENTITY_COLUMNS
    from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES

    module = _load_tool_module()
    listed = set(module.CALIBRATED_EXPORT_PERSON_COLUMNS)
    assert {
        RETIRED_WIC_INPUT,
        LIVE_WIC_INPUT,
        RETIRED_PART_B_INPUT,
        # The rename to the stored names, after the retired-input step.
        *REPORTED_SOCIAL_SECURITY_NAMES,
        *US_ESI_PREMIUMS_OUTPUT_COLUMNS,
        *_SOURCE_IDENTITY_COLUMNS,
        _AGE_COLUMN,
        _MEDICARE_COVERAGE,
        "SPORDER",
    } <= listed


def test_the_real_take_up_step_gives_the_same_result_on_the_narrow_load(
    tmp_path,
) -> None:
    """``with_acs_local_take_up_inputs`` reads the most person columns of the
    steps before the write. On the take-up tests' fixture, plus person
    columns it does not read, it gives the same receipt (its digest
    included) and the same filled columns on the narrow load as on the
    whole-frame load."""

    from microcosm.build.us_runtime.acs_local_take_up import (
        with_acs_local_take_up_inputs as take_up_step,
    )
    from microcosm.build.us_runtime.h5_io import (
        LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        load_legacy_calibrated_us_h5,
        write_nullable_us_h5,
    )
    from test_support.microcosm_build.us_local_gate_thresholds import (
        with_declared_thresholds,
    )

    with_acs_local_take_up_inputs = with_declared_thresholds(
        take_up_step, "us_local_take_up"
    )
    module = _load_tool_module()
    spec = importlib.util.spec_from_file_location(
        "acs_local_take_up_fixtures",
        Path(__file__).with_name("test_us_acs_local_take_up.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    frame = fixtures._frame(n_asec=120, n_acs=900)
    persons = len(frame.table("person"))
    generator = np.random.default_rng(5)
    person = frame.table("person").assign(
        employment_income=generator.normal(30_000, 5_000, persons),
        is_disabled=generator.random(persons) < 0.1,
        occupation_code=pd.array(["4720"] * persons, dtype=_STRINGS),
    )
    frame = _with_person_table(frame, person)
    staging = tmp_path / "staging.h5"
    write_nullable_us_h5(
        frame,
        staging,
        period=module.PERIOD,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )

    whole, whole_receipt = with_acs_local_take_up_inputs(
        load_legacy_calibrated_us_h5(staging), seed=3
    )
    read = module._open_staging_for_calibrated_write(
        staging, expected_sha256=module._sha256(staging)
    )
    try:
        narrow_frame = module._staging_frame_for_calibrated_write(read)
        assert "employment_income" not in set(narrow_frame.table("person").columns)
        narrow, narrow_receipt = with_acs_local_take_up_inputs(narrow_frame, seed=3)
    finally:
        read.close()
    assert narrow_receipt == whole_receipt
    for entity in ("spm_unit", "household"):
        pd.testing.assert_frame_equal(
            narrow.table(entity), whole.table(entity), check_exact=True
        )
    loaded = list(narrow.table("person").columns)
    pd.testing.assert_frame_equal(
        pd.DataFrame(narrow.table("person")),
        whole.table("person")[loaded],
        check_exact=True,
    )


def test_a_fill_that_fails_on_a_copied_column_fails_before_the_manifest(
    tmp_path, monkeypatch
) -> None:
    """``fill_reviewed_nulls`` filled each column as it went, so a fill that
    raised left no manifest; the streamed write applies a copied column's fill
    later, and must still raise before the manifest (review round 2)."""

    module = _load_tool_module()
    frame = _staging_frame()
    persons = len(frame.table("person"))
    values = np.where(np.arange(persons) % 5 == 0, np.nan, 2.0)
    values[3] = np.inf
    person = frame.table("person").assign(child_count_input=values)
    frame = _with_person_table(frame, person)
    inputs = {**_INPUTS, "child_count_input": (0, int)}
    registered = (*_REGISTERED, ("person", "child_count_input"))
    _install_stand_ins(module, monkeypatch, inputs=inputs)
    args, weights = _run_inputs(module, tmp_path, frame, registered=registered)
    with pytest.raises(pd.errors.IntCastingNaNError):
        _whole_frame_reference(
            module, args, weights, tmp_path / "reference.h5", tmp_path / "fills.json"
        )
    assert not (tmp_path / "fills.json").exists()
    with pytest.raises(pd.errors.IntCastingNaNError):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not (args.checkpoint_dir / "consumer_reviewed_null_fills.json").exists()
    assert not Path(args.out_h5).exists()


#: Inputs on which the base commit's export refused or wrote unlike the
#: whole-frame fill: the copied column's values (null on the first person
#: only), its variable's default and type, the later registered column's
#: variable (``None`` for none) and register entry, and what both refuse with.
_EXPORT_REFUSALS_AS_THE_WHOLE_FILL = {
    "infinity-in-a-range-without-nulls": (
        np.inf,
        False,
        int,
        None,
        None,
        OverflowError,
    ),
    "beyond-the-integer-range-in-a-range-without-nulls": (
        1e19,
        False,
        int,
        None,
        None,
        OverflowError,
    ),
    "a-failing-fill-before-a-column-without-a-variable": (
        np.inf,
        0,
        int,
        "no variable",
        {"missing_rows": 1},
        pd.errors.IntCastingNaNError,
    ),
    "a-failing-fill-before-a-register-entry-without-a-count": (
        np.inf,
        0,
        int,
        (0.0, float),
        {},
        pd.errors.IntCastingNaNError,
    ),
}


@pytest.mark.parametrize("case", sorted(_EXPORT_REFUSALS_AS_THE_WHOLE_FILL))
def test_the_export_refuses_as_the_whole_frame_fill_does(
    case, tmp_path, monkeypatch
) -> None:
    """The base commit's export converted a copied float row range without
    nulls directly, and raised a later column's register or variable error
    before an earlier column's failing fill. The export now decides with the
    whole-frame fill's functions, so it refuses with the same error, before
    the manifest and the H5."""

    module = _load_tool_module()
    stored, default, value_type, later_variable, later_entry, refusal = (
        _EXPORT_REFUSALS_AS_THE_WHOLE_FILL[case]
    )
    frame = _staging_frame()
    persons = len(frame.table("person"))
    values = np.full(persons, 2.0)
    values[0] = np.nan
    values[-1] = stored
    person = frame.table("person").assign(child_count_input=values)
    inputs = {**_INPUTS, "child_count_input": (default, value_type)}
    registered = (*_REGISTERED, ("person", "child_count_input"))
    if later_entry is not None:
        later = np.full(persons, 1.0)
        later[1] = np.nan
        person = person.assign(zz_count_input=later)
        inputs["zz_count_input"] = (
            (0.0, float) if later_variable == "no variable" else later_variable
        )
        registered = (*registered, ("person", "zz_count_input"))
    frame = _with_person_table(frame, person)
    _install_stand_ins(module, monkeypatch, inputs=inputs)
    if later_variable == "no variable":
        # The engine lists the input; its tax-benefit system has no variable.
        variables = {
            name: SimpleNamespace(default_value=default, value_type=value_type)
            for name, (default, value_type) in inputs.items()
            if name != "zz_count_input"
        }
        monkeypatch.setattr(
            module,
            "_default_reviewed_null_system",
            lambda: SimpleNamespace(variables=variables),
        )
    args, weights = _run_inputs(module, tmp_path, frame, registered=registered)
    if later_entry is not None:
        summary_path = module._staging_summary_path(args)
        summary = json.loads(summary_path.read_text())
        for entry in summary["reviewed_engine_input_nulls"]:
            if entry["column"] == "zz_count_input":
                del entry["missing_rows"]
                entry.update(later_entry)
        summary_path.write_text(json.dumps(summary))
    # One person per row range, so the last person's range holds no null.
    monkeypatch.setattr(module, "_CALIBRATED_EXPORT_RANGE_BYTES", 1)

    with pytest.raises(refusal) as whole:
        _whole_frame_reference(
            module, args, weights, tmp_path / "reference.h5", tmp_path / "fills.json"
        )
    with pytest.raises(refusal) as streamed:
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )

    assert str(streamed.value) == str(whole.value)
    assert not (args.checkpoint_dir / "consumer_reviewed_null_fills.json").exists()
    assert not Path(args.out_h5).exists()


def _list_in_person_codec(staging: Path, columns: list[str]) -> None:
    """Name number or Boolean array columns in the person table's nullable
    Boolean codec, as a foreign writer could; ``read_frame_table`` restores
    every column the codec names."""

    from microcosm.frame.materialize import frame_table_codec_text

    with pd.HDFStore(staging, mode="a") as store:
        store.get_storer(
            "person"
        ).attrs._microcosm_frame_table_codec = frame_table_codec_text(columns)
    _record_staging(staging)


def test_a_codec_listed_boolean_array_column_is_written_as_the_whole_load_reads_it(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    frame = _staging_frame()
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    _list_in_person_codec(args.staging_h5, ["is_disabled"])
    _whole_frame_reference(
        module, args, weights, tmp_path / "reference.h5", tmp_path / "fills.json"
    )
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )
    _assert_tables_match_the_reference(args, tmp_path / "reference.h5")


def test_a_codec_listed_number_column_is_refused_at_load(tmp_path, monkeypatch) -> None:
    module = _load_tool_module()
    frame = _staging_frame()

    def must_not_run(frame, *, seed):
        raise AssertionError("a step ran after a refused load")

    _install_stand_ins(module, monkeypatch, take_up=must_not_run)
    args, weights = _run_inputs(module, tmp_path, frame)
    _list_in_person_codec(args.staging_h5, ["employment_income"])
    with pytest.raises(ValueError, match="employment_income.*non-boolean"):
        module._write_calibrated_artifact(
            args,
            weights,
            _run_identity(module, args),
            {},
            code=module._repo_code_identity(allow_dirty=True),
        )
    assert not Path(args.out_h5).exists()


def test_the_column_labels_name_is_kept(tmp_path, monkeypatch) -> None:
    """The whole-frame load and write kept a table's column-label name; so
    does the streamed write (review round 3)."""

    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _staging_frame()
    tables = {}
    for entity in frame.entities:
        table = frame.table(entity).copy()
        table.columns.name = "variable"
        tables[entity] = table
    frame = Frame(tables, frame.schema, {"household": frame.weights_for("household")})
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    _whole_frame_reference(
        module, args, weights, tmp_path / "reference.h5", tmp_path / "fills.json"
    )
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )
    with pd.HDFStore(tmp_path / "reference.h5", mode="r") as reference:
        assert reference["person"].columns.name == "variable"
    _assert_tables_match_the_reference(args, tmp_path / "reference.h5")


# ---------------------------------------------------------------------------
# Frames are built without copying every table (2.2 · 5).

#: Digests of the fixture's frames and files: ``frame_contents_sha256`` of
#: the projection that drops the formula-owned columns, of the lean
#: checkpoint load and of the staging frame the calibrated write loads, and
#: ``h5_datasets_sha256`` of the calibrated H5 it writes. They were first
#: measured before the release tool stopped copying every table, then
#: re-measured on the current tool when microcosm#2173 added the two pension
#: columns to the fixture, so they now pin the current output. The fixture's
#: floats and calibrated weights are rounded with
#: ``platform_independent_floats``, so the digests hold on macOS and Linux.
_PROJECTED_SHA256 = "395950376457a9b9ad7b0a89330cbd3a4355e0c8aa5aca3d9ad240b868e58c02"
_LEAN_FRAME_SHA256 = "9c6eba948d5ea2a1ae4876d7bc793b99b939df30e82327300404be71c61ee96a"
_CALIBRATED_WRITE_FRAME_SHA256 = (
    "8260b2d9f1d967d67cef41f00052c39ab1222c62ebc83702809881cbf79d8ac1"
)
_CALIBRATED_H5_DATASETS_SHA256 = (
    "b812ddf5e9c9eec44b09a4a0b86e702e32350dbd582f1fac2ae77b55c2a3ca5d"
)


def _write_lean_checkpoint_of(frame, path: Path) -> Path:
    """``frame``'s tables as ``write_lean_checkpoint`` stores them."""

    from microcosm.frame import put_frame_table

    with pd.HDFStore(path, mode="w") as store:
        for entity in frame.entities:
            table = frame.table(entity)
            if entity == "household":
                table = table.assign(
                    household_weight=frame.weights_for("household").values
                )
            put_frame_table(store, entity, table, preferred_format="fixed")
    return path


def _staging_frame_of_the_calibrated_write(module, args):
    read = module._open_staging_for_calibrated_write(
        args.staging_h5, expected_sha256=module._sha256(args.staging_h5)
    )
    try:
        return module._staging_frame_for_calibrated_write(read)
    finally:
        read.close()


def test_dropping_formula_owned_columns_shares_the_other_columns() -> None:
    module = _load_tool_module()
    frame = with_receipts(_staging_frame())

    projected, dropped = module._without_columns(frame, _FORMULA_OWNED)

    assert dropped == {
        "household": ["household_net_income"],
        "person": ["adjusted_gross_income"],
    }
    assert frame_columns_in_other_memory(projected, frame) == {}
    assert projected.mass_log == frame.mass_log
    assert dict(projected.metadata) == {}


def test_the_release_tool_builds_no_frame_by_copying_every_table(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    frame = _staging_frame()
    lean = _write_lean_checkpoint_of(frame, tmp_path / "lean.h5")
    _install_stand_ins(module, monkeypatch)
    args, weights = _run_inputs(module, tmp_path, frame)
    projection_input = with_receipts(frame)
    calls = frame_constructor_calls(monkeypatch)

    module._without_columns(projection_input, _FORMULA_OWNED)
    module.load_lean_frame(lean)
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )

    # Only this module's stand-in for the take-up step calls the constructor.
    assert calls == ["_stand_in_take_up"]


def test_the_release_tool_frames_and_calibrated_h5_are_unchanged(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    frame = with_platform_independent_floats(_staging_frame())
    lean_frame, _ = module.load_lean_frame(
        _write_lean_checkpoint_of(frame, tmp_path / "lean.h5")
    )
    _install_stand_ins(module, monkeypatch)
    args, drawn_weights = _run_inputs(module, tmp_path, frame)
    weights = platform_independent_floats(drawn_weights)
    projected, _ = module._without_columns(with_receipts(frame), _FORMULA_OWNED)
    loaded = _staging_frame_of_the_calibrated_write(module, args)
    module._write_calibrated_artifact(
        args,
        weights,
        _run_identity(module, args),
        {},
        code=module._repo_code_identity(allow_dirty=True),
    )

    assert {
        "projected": frame_contents_sha256(projected),
        "lean frame": frame_contents_sha256(lean_frame),
        "calibrated write frame": frame_contents_sha256(loaded),
        "calibrated h5": h5_datasets_sha256(args.out_h5),
    } == {
        "projected": _PROJECTED_SHA256,
        "lean frame": _LEAN_FRAME_SHA256,
        "calibrated write frame": _CALIBRATED_WRITE_FRAME_SHA256,
        "calibrated h5": _CALIBRATED_H5_DATASETS_SHA256,
    }
