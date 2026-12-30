"""A reduced-size ``materialize`` loads only the sampled households.

``tools/build_us_acs_local_release.py --stage materialize --sample-fraction``
draws a 1%, 4%, 10% or 25% household sample of the staging H5. These tests
write a staging H5 fixture and hold a reduced-size materialize to the
whole-file load it replaces: the frame it hands to the steps after the draw,
the take-up and sampling receipts, and the files it writes are the ones the
whole load gives (with run metadata excluded), at every fraction and at full
size. They also check that it never loads the whole staging frame, at full
size either, and that its refusals still cover every row of the file.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.us_runtime import snap_fill_asset_propensity as snap_fill
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.h5_io import (
    LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    write_nullable_us_h5,
)
from microcosm.calibrate import TargetRegistry, TargetSpec
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
    load_tool_module,
)
from test_support.microcosm_build.us_pool_stand_ins import (
    materialize_stand_in,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="PyTables is required for HDF5 frame tables",
)

#: The state of each district stratum; every source population has one
#: stratum per district.
#: The setting the materialize stage's pools read (``workers_setting`` of
#: ``pool_planner.LOCAL_AREA_STAGES``, tracker task 3.1 · 2).
LOCAL_MATERIALIZE_WORKERS = "MICROCOSM_LOCAL_MATERIALIZE_WORKERS"
_DISTRICT_OF_STATE = {6: 601, 36: 3601}
_FRACTIONS = (0.01, 0.04, 0.10, 0.25, 1.0)
#: Households in each (source population, district) stratum of the small
#: fixture: enough for the 1% sample to draw one household in each.
_SMALL_STRATUM = 100


def _strings(values) -> pd.arrays.StringArray:
    return pd.array(values, dtype=CANONICAL_STRING_DTYPE)


def _flags(values: np.ndarray, missing: np.ndarray) -> pd.arrays.BooleanArray:
    """Nullable flags, missing where ``missing`` is set."""

    flags = pd.array(values.astype(bool), dtype="boolean")
    flags[missing] = pd.NA
    return flags


def _staging_frame(
    *, households_per_stratum: int, extra_person_columns: int = 3
) -> Frame:
    """An invented staging frame that passes materialize's checks before the draw.

    Two source populations (donor and ACS) times two districts, with
    ``households_per_stratum`` households in each stratum and one to three
    persons per household. Persons are stored out of household order, so a
    household's persons are scattered rows. Every column the hours and
    self-employment refusals, ACS take-up and the draw read is stored, the
    optional source-identity columns included, alongside unrelated columns of
    every stored kind: floats, integers, Booleans, strings with missing
    values, and nullable Booleans with missing values. Some ACS persons carry
    a complete source identity and some ACS SPM units a source id, so ACS
    take-up's draws for them are keyed on those columns: a column list that
    left them out would give other flags.
    """

    generator = np.random.default_rng(20261201)
    strata = [
        (spine, state)
        for spine in (ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE)
        for state in _DISTRICT_OF_STATE
    ]
    household_spine = np.repeat([spine for spine, _ in strata], households_per_stratum)
    household_state = np.repeat([state for _, state in strata], households_per_stratum)
    household_count = len(household_spine)
    household_ids = np.arange(1, household_count + 1, dtype=np.int64)
    acs_household = household_spine == ACS_2024_1YR_SPINE
    group_quarters = acs_household & (household_ids % 10 == 3)

    sizes = 1 + household_ids % 3
    person_household = np.repeat(household_ids, sizes)
    person_count = len(person_household)
    person_ids = np.arange(1, person_count + 1, dtype=np.int64)
    order_in_household = np.concatenate([np.arange(1, size + 1) for size in sizes])
    acs_person = np.repeat(acs_household, sizes)
    donor_person = ~acs_person
    person_spine = np.repeat(household_spine, sizes)
    has_source_identity = donor_person | (person_household % 4 == 0)

    age = generator.integers(18, 85, person_count).astype(np.float64)
    child = order_in_household == 3
    age[child] = 3 + person_household[child] % 3
    head_start_child = child & (person_household % 10 == 2)

    reports_semp = acs_person & (age >= 15) & (generator.random(person_count) < 0.2)
    semp = np.where(
        reports_semp, generator.integers(1, 50, person_count) * 1_000.0, np.nan
    )
    zeros = np.zeros(person_count)
    roles = np.asarray(["HEAD", "SPOUSE", "DEPENDENT"])[order_in_household - 1]

    person = pd.DataFrame(
        {
            "person_id": person_ids,
            "person_household_id": person_household,
            "person_tax_unit_id": person_household,
            "person_spm_unit_id": person_household,
            "person_family_id": person_household,
            "person_marital_unit_id": person_ids,
            "person_spine": _strings(person_spine),
            "age": age,
            "weekly_hours_worked_before_lsr": generator.integers(
                0, 60, person_count
            ).astype(np.float64),
            "hours_worked_last_week": generator.integers(0, 60, person_count).astype(
                np.float64
            ),
            "SEMP": semp,
            "ADJINC": np.full(person_count, 1_000_000.0),
            "self_employment_income_before_lsr": np.where(reports_semp, semp, 0.0),
            "taxable_public_pension_income": zeros,
            "taxable_federal_pension_income": zeros,
            "farm_operations_income": zeros,
            "partnership_self_employment_net_earnings": zeros,
            "sstb_self_employment_income_before_lsr": zeros,
            "partnership_income": zeros,
            "s_corp_income": zeros,
            "passive_partnership_s_corp_income": zeros,
            "tax_unit_role_input": _strings(roles),
            "is_snap_abawd_discretionary_exempt": _flags(
                (age >= 18) & (age <= 64) & (person_ids % 10 == 0), acs_person
            ),
            "takes_up_medicare_if_eligible": _flags(
                (age >= 65) & (person_ids % 5 != 0), acs_person
            ),
            "takes_up_head_start_if_eligible": _flags(head_start_child, acs_person),
            "takes_up_wic_if_eligible": person_ids % 3 != 0,
            "HINS3": np.where(acs_person, np.where(age >= 65, 1.0, 2.0), np.nan),
            "SPORDER": np.where(acs_person, order_in_household, np.nan),
            "source_year": np.where(has_source_identity, 2024.0, np.nan),
            "source_household_id": np.where(
                has_source_identity, person_household + 10_000, np.nan
            ),
            "source_person_id": np.where(
                has_source_identity, person_ids + 20_000, np.nan
            ),
            "immigration_status_str": _strings(
                [None if row % 7 == 0 else "CITIZEN" for row in range(person_count)]
            ),
            "extra_count": generator.integers(0, 9, person_count),
            "extra_flag": generator.random(person_count) < 0.5,
            "extra_nullable": _flags(
                generator.random(person_count) < 0.5,
                generator.random(person_count) < 0.2,
            ),
            **{
                f"extra_value_{number}": generator.normal(size=person_count)
                for number in range(extra_person_columns)
            },
        }
    )
    # Persons of one household are scattered through the stored person rows.
    person = person.iloc[generator.permutation(person_count)].reset_index(drop=True)

    serials = [f"2024HU{household:07d}" for household in household_ids]
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_spine": _strings(household_spine),
            "state_fips": household_state.astype(np.int64),
            "congressional_district_geoid": np.asarray(
                [_DISTRICT_OF_STATE[state] for state in household_state],
                dtype=np.int64,
            ),
            "SERIALNO": _strings(
                [
                    serial if is_acs else None
                    for serial, is_acs in zip(serials, acs_household, strict=True)
                ]
            ),
            "TYPEHUGQ": np.where(
                acs_household, np.where(group_quarters, 2.0, 1.0), np.nan
            ),
            "VEH": np.where(
                acs_household & ~group_quarters,
                generator.integers(0, 7, household_count),
                np.nan,
            ),
            "household_vehicles_owned": np.where(
                acs_household, 0.0, generator.integers(0, 4, household_count)
            ),
            "household_source_id": household_ids + 40_000,
            "county_label": _strings(
                [
                    None if household % 9 == 0 else f"county {household % 5}"
                    for household in household_ids
                ]
            ),
            "household_extra_value": generator.normal(size=household_count),
        }
    )
    housing_take_up = generator.random(household_count) < 0.1
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": household_ids,
            "spm_unit_spine": _strings(household_spine),
            "takes_up_snap_if_eligible": _flags(
                generator.random(household_count) < 0.85, acs_household
            ),
            "takes_up_tanf_if_eligible": _flags(
                generator.random(household_count) < 0.25, acs_household
            ),
            "receives_snap": generator.random(household_count) < 0.15,
            "receives_tanf": generator.random(household_count) < 0.05,
            "receives_housing_assistance": _flags(housing_take_up, acs_household),
            "takes_up_housing_assistance_if_eligible": housing_take_up,
            "spm_unit_source_id": np.where(
                acs_household & (household_ids % 4 != 1),
                np.nan,
                household_ids + 30_000.0,
            ),
            "spm_unit_extra_value": generator.normal(size=household_count),
        }
    )
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": household_ids,
            "tax_unit_spine": _strings(household_spine),
            "takes_up_eitc": _flags(
                generator.random(household_count) < 0.8, acs_household
            ),
            "tax_unit_source_id": np.where(
                acs_household & (household_ids % 4 != 1),
                np.nan,
                household_ids + 50_000.0,
            ),
            "filing_status_input": _strings(["SINGLE"] * household_count),
            "tax_unit_extra_value": generator.normal(size=household_count),
        }
    )
    family = pd.DataFrame(
        {
            "family_id": household_ids,
            "family_extra_value": generator.normal(size=household_count),
        }
    )
    marital_unit = pd.DataFrame({"marital_unit_id": person_ids})
    return Frame(
        {
            "person": person,
            "household": household,
            "spm_unit": spm_unit,
            "tax_unit": tax_unit,
            "family": family,
            "marital_unit": marital_unit,
        },
        US_SCHEMA,
        {
            "household": Weights(
                generator.uniform(50.0, 150.0, household_count),
                WeightKind.CALIBRATED,
            )
        },
    )


def _write_staging(directory: Path, frame: Frame) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "staging.h5"
    write_nullable_us_h5(
        frame, path, period=2024, artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND
    )
    pensions = ["taxable_public_pension_income", "taxable_federal_pension_income"]
    path.with_suffix(".summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [],
                "output": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                "transfer_coverage": {"registered_inputs": pensions},
                "orchestration": {
                    "provenance": {
                        "imputed_inputs": [
                            {
                                "entity": "person",
                                "column": column,
                                "unmodeled_recipient_rows": 0,
                            }
                            for column in pensions
                        ]
                    }
                },
            }
        )
    )
    for name in ("facts.jsonl", "ladder.npz"):
        (directory / name).write_bytes(f"invented {name}".encode())
    return path


@pytest.fixture(scope="module")
def small_staging(tmp_path_factory, module) -> Path:
    frame = _staging_frame(households_per_stratum=_SMALL_STRATUM)
    # Put both amounts on an ACS person the 1% draw will retain.
    drawn, _ = module.cd_surface.sample_staging_frame(
        frame, fraction=0.01, seed=module.cd_surface.DEFAULT_SAMPLE_SEED
    )
    person = drawn.table("person")
    acs_ids = person.loc[person["person_spine"] == ACS_2024_1YR_SPINE, "person_id"]
    pensioner = frame.table("person")["person_id"] == acs_ids.min()
    frame = frame.with_columns(
        "person",
        taxable_public_pension_income=np.where(pensioner, 800.0, 0.0),
        taxable_federal_pension_income=np.where(pensioner, 200.0, 0.0),
    )
    return _write_staging(tmp_path_factory.mktemp("small_staging"), frame)


@pytest.fixture(scope="module")
def module():
    return load_tool_module()


def _state_spec(name: str, state: str, value: float) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        period=2024,
        source="invented state targets",
        family="usda_snap",
        metadata={"state_fips": state, "ledger_geography_level": "state"},
    )


_SPECS = (
    _state_spec("persons_06", "06", 2_000.0),
    _state_spec("medicare_36", "36", 300.0),
)


def _frame_digest(frame: Frame) -> str:
    """A digest of every table's values, dtypes and row labels, and the weights."""

    digest = hashlib.sha256()
    for entity in US_SCHEMA.entities:
        table = frame.table(entity)
        digest.update(json.dumps([str(column) for column in table.columns]).encode())
        digest.update(json.dumps([str(dtype) for dtype in table.dtypes]).encode())
        digest.update(
            pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes()
        )
    digest.update(np.asarray(frame.weights_for("household").values).tobytes())
    return digest.hexdigest()


def _household_sums(frame: Frame, values: np.ndarray) -> np.ndarray:
    households = frame.table("household")["household_id"].to_numpy()
    positions = np.searchsorted(
        households, frame.table("person")["person_household_id"].to_numpy()
    )
    return np.bincount(positions, weights=values, minlength=len(households))


class _StoppedAfterDrawError(Exception):
    """Raised by the stand-in SSI and Medicaid step to stop after the draw."""


def _run_materialize(
    module,
    monkeypatch,
    staging: Path,
    checkpoint_dir: Path,
    fraction: float,
    *,
    seen: list | None = None,
    replacement: Frame | None = None,
    stop_after_draw=None,
    workers: str | None = "serial",
    materialize_calls: list | None = None,
    take_up_calls: dict | None = None,
    report_pool=None,
):
    """Run ``do_materialize`` on the staging fixture with invented targets.

    The target surface, ladder populations, staging receipt checks other
    than pensions and the engine passes are stand-ins. Everything before the draw
    (the loads, the hours and self-employment refusals, ACS take-up and the
    draw) and the population targets, checkpoint and run identity are the
    real code. ``seen`` collects the frame materialize hands to the SSI and
    Medicaid step; ``replacement`` replaces that frame for every later step;
    ``stop_after_draw`` is called with that frame and then stops the run.
    The step saves its check results in the checkpoint's
    ``check_results`` folder when it completes. ``workers`` is the step's
    ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, if not
    ``None``; ``materialize_calls`` collects the options the stage hands
    the engine pass, and ``take_up_calls`` those it hands the SSI and
    Medicaid step, the ACA step and the SNAP step, by step. ``report_pool``
    is handed to ``do_materialize``.
    """

    directory = staging.parent
    args = module._parse_args(
        [
            "--stage",
            "materialize",
            "--staging-h5",
            str(staging),
            "--feed",
            str(directory / "facts.jsonl"),
            "--ladder",
            str(directory / "ladder.npz"),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--geographies",
            "state,cd",
            "--sample-fraction",
            str(fraction),
        ]
    )
    # The compile makes the population rows from the ladder (microcosm#1760,
    # decision 4); the stand-in surface holds them.
    populations = {
        "state": {6: 3_000.0, 36: 3_000.0},
        "cd": {601: 3_000.0, 3601: 3_000.0},
    }
    population_specs = module.population_target_specs(
        ["pop_state_06", "pop_state_36", "pop_cd_0601", "pop_cd_3601"],
        [3_000.0] * 4,
    )
    surface = module.AdminSurface(
        TargetRegistry(list(_SPECS), country="us"),
        [],
        {},
        compiled_registry=TargetRegistry(list(_SPECS), country="us"),
        population_specs=population_specs,
        populations=populations,
    )
    monkeypatch.setattr(module, "state_admin_surface", lambda *_a, **_k: surface)
    monkeypatch.setattr(module, "population_ladder_input", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *_a: None)
    # Only the pension transfer uses the staging summary's real receipt check.
    for check in (
        "_require_local_immigration",
        "_require_local_work_disability",
        "_require_local_income_transfer",
        "_require_local_dependent_income",
        "_require_local_ssi_disability",
        "_require_local_receipt_anchors",
        "_require_local_spm_units",
        "_require_staging_engine",
    ):
        monkeypatch.setattr(module, check, lambda *_a, **_k: None)
    # microcosm#1720: materialize compiles the feed once for both take-up
    # stages, and the invented feed is not a ledger feed.
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda *_a, **_k: (SimpleNamespace(specs=[]), []),
    )
    monkeypatch.setattr(
        module, "acs_local_ssi_medicaid_take_up_targets", lambda *_a, **_k: {}
    )

    def ssi_medicaid_step(frame, *, seed, **options):
        if take_up_calls is not None:
            take_up_calls["ssi_medicaid"] = options
        if seen is not None:
            seen.append(frame)
        if stop_after_draw is not None:
            stop_after_draw(frame)
            raise _StoppedAfterDrawError
        handed_on = replacement if replacement is not None else frame
        return handed_on, {"seed": seed, "assigned_sha256": _frame_digest(handed_on)}

    def write_ssi_medicaid_assignment(frame, path):
        Path(path).write_text(_frame_digest(frame))
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    monkeypatch.setattr(module, "_with_local_ssi_medicaid_take_up", ssi_medicaid_step)
    monkeypatch.setattr(
        module, "_write_ssi_medicaid_take_up", write_ssi_medicaid_assignment
    )
    # microcosm#1720: likewise the ACA take-up stage, which follows the SSI
    # and Medicaid step and hands its frame on unchanged here.
    monkeypatch.setattr(module, "acs_local_aca_take_up_targets", lambda *_a, **_k: {})

    def aca_step(frame, *, seed, **options):
        if take_up_calls is not None:
            take_up_calls["aca"] = options
        return frame, {"seed": seed, "assigned_sha256": _frame_digest(frame)}

    monkeypatch.setattr(module, "_with_local_aca_take_up", aca_step)
    monkeypatch.setattr(module, "_write_aca_take_up", write_ssi_medicaid_assignment)
    # microcosm#1712 part B: likewise the SNAP take-up stage, which follows
    # the ACA stage and hands its frame on unchanged here.
    monkeypatch.setattr(module, "acs_local_snap_take_up_targets", lambda *_a, **_k: {})

    def snap_step(frame, *, seed, **options):
        if take_up_calls is not None:
            take_up_calls["snap"] = options
        return frame, {"seed": seed, "assigned_sha256": _frame_digest(frame)}

    monkeypatch.setattr(module, "_with_local_snap_take_up", snap_step)
    monkeypatch.setattr(module, "_write_snap_take_up", write_ssi_medicaid_assignment)

    def materialize_chunked(frame, specs, **_kwargs):
        # The frame holds only the columns materialize loads, so the stand-in
        # reads two of them (tracker task 3.1 · 8).
        person = frame.table("person")
        medicare = (
            person["takes_up_medicare_if_eligible"]
            .astype("boolean")
            .fillna(False)
            .to_numpy(dtype=np.float64)
        )
        rows = [
            _household_sums(frame, np.ones(len(person))),
            _household_sums(frame, medicare + person["age"].to_numpy()),
        ]
        return SimpleNamespace(
            compiled_specs=list(specs),
            matrix=sparse.csr_array(np.asarray(rows, dtype=np.float32)),
            chunk_stats=[],
            district_split_check={},
        )

    monkeypatch.setattr(
        module,
        "prepare_materialize_chunks",
        materialize_stand_in(module, materialize_chunked, calls=materialize_calls),
    )
    if workers is not None:
        monkeypatch.setenv(LOCAL_MATERIALIZE_WORKERS, workers)
    options = {} if report_pool is None else {"report_pool": report_pool}
    if stop_after_draw is not None:
        with pytest.raises(_StoppedAfterDrawError):
            module.do_materialize(args, **options)
    else:
        module.do_materialize(args, **options)
    return args


def _whole_load_rung(module, staging: Path, fraction: float, *, seed: int, sample_seed):
    """Materialize's steps before the draw as they ran on origin/main 9fb126fd8.

    The whole staging frame is loaded, the hours and self-employment refusals
    and ACS take-up run on it, and then the sample is drawn.
    """

    summary = json.loads(staging.with_suffix(".summary.json").read_text())
    frame = module._load_staging_frame(staging)
    module._require_local_hours(frame, summary)
    module._require_acs_self_employment_identity(frame)
    frame, take_up = module._with_local_take_up(frame, seed=seed)
    sampled, sampling = module.cd_surface.sample_staging_frame(
        frame, fraction=fraction, seed=sample_seed
    )
    return sampled, take_up, sampling


def _assert_same_frame(
    actual: Frame, expected: Frame, *, actual_table_type: type | None = None
) -> None:
    """``actual`` and ``expected`` hold the same tables, weights, strata,
    mass log and metadata. Each of ``actual``'s tables is of
    ``actual_table_type``, by default of the type of ``expected``'s."""

    for entity in US_SCHEMA.entities:
        actual_table = actual.table(entity)
        expected_table = expected.table(entity)
        assert type(actual_table) is (
            type(expected_table) if actual_table_type is None else actual_table_type
        ), entity
        pd.testing.assert_frame_equal(
            actual_table, expected_table, check_exact=True, check_index_type=True
        )
    actual_weights = actual.weights_for("household")
    expected_weights = expected.weights_for("household")
    assert actual_weights.kind == expected_weights.kind
    assert np.asarray(actual_weights.values).tobytes() == (
        np.asarray(expected_weights.values).tobytes()
    )
    assert actual.weighted_entities == expected.weighted_entities
    pd.testing.assert_series_equal(actual.strata, expected.strata, check_exact=True)
    assert actual.mass_log == expected.mass_log
    assert dict(actual.metadata) == dict(expected.metadata)


def _json_ready(value):
    return json.loads(json.dumps(value))


def _lean_tables(checkpoint_dir: Path) -> dict[str, pd.DataFrame | pd.Series]:
    with pd.HDFStore(checkpoint_dir / "target_frame_lean.h5", mode="r") as store:
        return {key: store[key] for key in store.keys()}


def _without_run_metadata(identity: dict) -> dict:
    """``run_identity.json`` without the lean checkpoint's file digest.

    The lean checkpoint is an HDF5 file written through PyTables, which
    records each object's modification time to the second, so its bytes
    differ between two runs with the same data; its decoded tables are
    compared instead.
    """

    return {key: value for key, value in identity.items() if key != "lean_h5_sha256"}


def _with_columns_of(frame: Frame, other: Frame) -> Frame:
    """``frame`` with only the columns of each of ``other``'s tables, in
    ``other``'s column order."""

    return Frame.adopt(
        {
            entity: frame.table(entity)[list(other.table(entity).columns)]
            for entity in frame.entities
        },
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


@pytest.mark.parametrize("fraction", _FRACTIONS)
def test_sampled_materialize_hands_on_the_whole_load_frame_and_receipts(
    module, monkeypatch, tmp_path, small_staging, fraction
) -> None:
    """The frame after the draw and both receipts are the whole load's.

    The take-up steps are handed only the columns the steps before them and
    the steps themselves read, at every size (tracker task 3.1 · 7): their
    engine runs read every other stored column from the staging file. Those
    columns are the whole load's, rows, labels, weights and all; a column no
    step reads (``extra_value_1``) is not among them. Each table is the
    column load's ``TableWithUnloadedColumns``, which raises ``KeyError``
    when a step asks for a stored column that was not loaded.
    """

    from microcosm.build.fixed_frame_tables import TableWithUnloadedColumns

    seen: list[Frame] = []
    args = _run_materialize(
        module, monkeypatch, small_staging, tmp_path / "checkpoint", fraction, seen=seen
    )
    expected_frame, expected_take_up, expected_sampling = _whole_load_rung(
        module,
        small_staging,
        fraction,
        seed=args.seed,
        sample_seed=args.sample_seed,
    )
    (handed_on,) = seen
    for entity in expected_frame.entities:
        assert set(handed_on.table(entity).columns) <= set(
            expected_frame.table(entity).columns
        ), entity
    assert "extra_value_1" not in handed_on.table("person").columns
    _assert_same_frame(
        handed_on,
        _with_columns_of(expected_frame, handed_on),
        actual_table_type=TableWithUnloadedColumns,
    )
    if fraction in (0.01, 1.0):
        person = handed_on.table("person")
        pensioners = person.loc[person["taxable_public_pension_income"] > 0]
        assert pensioners["taxable_public_pension_income"].tolist() == [800.0]
        assert pensioners["taxable_federal_pension_income"].tolist() == [200.0]
    identity = json.loads((tmp_path / "checkpoint" / "run_identity.json").read_text())
    assert identity["acs_local_take_up"] == _json_ready(expected_take_up)
    assert identity["sampling"] == _json_ready(expected_sampling)
    assert identity["households"] == expected_frame.n("household")
    if fraction < 1.0:
        assert expected_frame.n("household") < 4 * _SMALL_STRATUM
        # Calibrate re-draws the same households from the whole frame ...
        whole = module._load_staging_frame(small_staging)
        whole, _take_up = module._with_local_take_up(whole, seed=args.seed)
        redrawn = module._resample_like_materialize(whole, identity)
        np.testing.assert_array_equal(
            redrawn.table("household")["household_id"].to_numpy(),
            handed_on.table("household")["household_id"].to_numpy(),
        )
        # ... and package refuses the reduced-size run.
        with pytest.raises(SystemExit, match="development rung"):
            module._require_full_rung(identity)


@pytest.mark.parametrize("fraction", _FRACTIONS)
def test_sampled_materialize_writes_the_whole_load_checkpoint(
    module, monkeypatch, tmp_path, small_staging, fraction
) -> None:
    """Every file materialize writes is the one the whole load's frame gives.

    A second run hands the whole load's frame to the steps after the draw,
    with the columns the take-up steps are handed (tracker task 3.1 · 7:
    they get only the columns they read, and the stand-in steps here record
    a digest of every column they get); materialize then reads every other
    column from the staging file in both runs. The two checkpoints must be
    the same, apart from the lean checkpoint's file digest (see
    :func:`_without_run_metadata`).
    """

    seen: list[Frame] = []
    args = _run_materialize(
        module, monkeypatch, small_staging, tmp_path / "sampled", fraction, seen=seen
    )
    expected_frame, _take_up, _sampling = _whole_load_rung(
        module,
        small_staging,
        fraction,
        seed=args.seed,
        sample_seed=args.sample_seed,
    )
    (handed_on,) = seen
    _run_materialize(
        module,
        monkeypatch,
        small_staging,
        tmp_path / "whole",
        fraction,
        replacement=_with_columns_of(expected_frame, handed_on),
    )
    sampled, whole = tmp_path / "sampled", tmp_path / "whole"
    assert _without_run_metadata(
        json.loads((sampled / "run_identity.json").read_text())
    ) == _without_run_metadata(json.loads((whole / "run_identity.json").read_text()))
    sampled_rss = json.loads((sampled / "materialize_rss.json").read_text())
    whole_rss = json.loads((whole / "materialize_rss.json").read_text())
    for receipt in (sampled_rss, whole_rss):
        receipt.pop("materialize_peak_rss_gb")
        # The chunks' plan is made from this process's footprint when the
        # chunks start (tracker task 3.1 · 2), run metadata that differs
        # between two runs; the stage and its units are compared.
        plan = receipt.pop("materialize_workers")
        receipt["materialize_workers"] = {
            key: plan[key] for key in ("stage", "units", "maximum_batch_size")
        }
    assert sampled_rss == whole_rss
    for name in (
        module.TARGET_MATRIX_FILENAME,
        module.TARGET_ROLES_FILENAME,
        "target_registry.json",
        module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME,
    ):
        assert (sampled / name).read_bytes() == (whole / name).read_bytes(), name
    sampled_lean, whole_lean = _lean_tables(sampled), _lean_tables(whole)
    assert sampled_lean.keys() == whole_lean.keys()
    for key, stored in sampled_lean.items():
        if isinstance(stored, pd.Series):
            # ``_time_period`` is stored as a series.
            pd.testing.assert_series_equal(stored, whole_lean[key], check_exact=True)
        else:
            pd.testing.assert_frame_equal(stored, whole_lean[key], check_exact=True)


def test_materialize_loads_every_person_column_the_snap_fill_can_read(module) -> None:
    """The SNAP fill picks its income columns by the names the person table
    has, and counts an optional group with no column there as zero. So a
    column the file stores but the run doesn't load would lower a unit's
    income without the ``KeyError`` that reading an unloaded column raises
    (tracker task 3.1 · 7)."""

    components = set(snap_fill.SOCIAL_SECURITY_COMPONENTS)
    reported_components = {f"{name}_reported" for name in components}
    optional = {
        column for group in snap_fill._SNAP_FILL_OLDER_BASE_GROUPS for column in group
    }
    stored = {*snap_fill.SNAP_FILL_PERSON_INPUT_COLUMNS, *optional, *components}
    income = {
        *snap_fill.us_snap_fill_income_columns(stored),
        *snap_fill.us_snap_fill_income_columns(stored | reported_components),
    }
    # Both names of each component, and every optional group, are in the check.
    assert optional | components | reported_components <= income

    can_read = {
        *income,
        *snap_fill.SNAP_FILL_PERSON_INPUT_COLUMNS,
        *snap_fill.SNAP_FILL_LIQUID_ASSET_COLUMNS,
    }
    assert can_read - set(module._materialize_columns()["person"]) == set()


#: The entries of materialize's two checks on the staging frame.
_STAGING_CHECKS = (
    "us_local_hours_materialize",
    "us_local_self_employment_identity_materialize",
)


def test_sampled_materialize_grades_its_staging_checks_as_full_size_does(
    module, monkeypatch, tmp_path, small_staging
) -> None:
    """The hours and self-employment checks are stages of the step's check
    run (microcosm#2172), graded on the frame before the draw. On the column
    subset a run loads at every size (tracker task 3.1 · 7), at 10% and at
    full size, the run records the outcomes it records on the whole frame,
    which a third, full-size run loads in place of the subset, and none
    fails closed."""

    def outcomes_of(run: str, fraction: float) -> dict:
        checkpoint_dir = tmp_path / f"checkpoint_{run}"
        _run_materialize(module, monkeypatch, small_staging, checkpoint_dir, fraction)
        (part,) = json.loads(
            (checkpoint_dir / "check_results" / "materialize.json").read_text()
        )["parts"]
        return {
            outcome["entry"]: outcome
            for stage in part["stages"]
            for outcome in stage["outcomes"]
            if outcome["entry"] in _STAGING_CHECKS
        }

    saved = {"subset_10": outcomes_of("subset_10", 0.10)}
    saved["subset_100"] = outcomes_of("subset_100", 1.0)
    whole_load = module._load_staging_frame

    def load_whole(path, _columns, *, column_prefixes=None, **options):
        # The whole load holds every column, so it needs no prefixes of the
        # columns to load (tracker task 3.1 · 8).
        del column_prefixes
        return whole_load(path, **options)

    with monkeypatch.context() as whole:
        whole.setattr(module, "_load_staging_columns", load_whole)
        saved["whole"] = outcomes_of("whole", 1.0)
    assert set(saved["subset_10"]) == set(_STAGING_CHECKS)
    assert {row["status"] for row in saved["subset_10"].values()} == {"passed"}
    assert saved["subset_10"] == saved["subset_100"] == saved["whole"]


def _write_variant(
    directory: Path, *, households_per_stratum: int = _SMALL_STRATUM, edit
) -> Path:
    frame = _staging_frame(households_per_stratum=households_per_stratum)
    tables = {entity: frame.table(entity).copy() for entity in US_SCHEMA.entities}
    edit(tables)
    return _write_staging(
        directory,
        Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")}),
    )


def _undrawn_person_row(module, staging: Path, fraction: float, *, acs: bool) -> int:
    """A stored person row of a household the ``fraction`` sample does not draw."""

    whole = module._load_staging_frame(staging)
    sampled, _receipt = module.cd_surface.sample_staging_frame(
        whole, fraction=fraction, seed=module.cd_surface.DEFAULT_SAMPLE_SEED
    )
    drawn = set(sampled.table("household")["household_id"].tolist())
    person = whole.table("person")
    candidates = np.flatnonzero(
        ~person["person_household_id"].isin(drawn).to_numpy()
        & (person["person_spine"].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool) == acs)
        & (person["age"].to_numpy() >= 18)
    )
    return int(candidates[0])


@pytest.mark.parametrize(
    ("column", "value", "acs", "message"),
    [
        ("weekly_hours_worked_before_lsr", 150.0, False, "Local hours coverage failed"),
        ("hours_worked_last_week", np.nan, True, "Local hours coverage failed"),
        (
            "self_employment_income_before_lsr",
            5_000.0,
            True,
            "ACS self-employment identity failed",
        ),
    ],
)
def test_sampled_materialize_refuses_a_bad_row_outside_the_sample(
    module, monkeypatch, tmp_path, small_staging, column, value, acs, message
) -> None:
    """The hours and self-employment refusals still read every row."""

    row = _undrawn_person_row(module, small_staging, 0.01, acs=acs)

    def edit(tables):
        person = tables["person"]
        if column == "self_employment_income_before_lsr":
            # Self-employment income on a row that reports no SEMP.
            person.loc[row, "SEMP"] = np.nan
        person.loc[row, column] = value

    staging = _write_variant(tmp_path / "staging", edit=edit)
    with pytest.raises(SystemExit, match=message):
        _run_materialize(module, monkeypatch, staging, tmp_path / "checkpoint", 0.01)


def _replacement_staging(module, tmp_path: Path) -> tuple[Path, Path]:
    """A staging file and a replacement whose values differ, so reading the
    two in one run would mix them in one frame."""

    staging = _write_staging(
        tmp_path / "staging", _staging_frame(households_per_stratum=_SMALL_STRATUM)
    )

    def shift_a_column(tables):
        person = tables["person"]
        person["extra_value_0"] = person["extra_value_0"] + 1.0

    replacement = _write_variant(tmp_path / "replacement", edit=shift_a_column)
    original_values = module._load_staging_frame(staging).table("person")
    replaced_values = module._load_staging_frame(replacement).table("person")
    np.testing.assert_array_equal(
        replaced_values["extra_value_0"].to_numpy(),
        original_values["extra_value_0"].to_numpy() + 1.0,
    )
    return staging, replacement


#: How a loader refuses a file whose bytes are not the ones materialize hashed
#: for the run identity.
_NOT_THE_HASHED_FILE = "is not the file the caller hashed"


def test_sampled_materialize_refuses_a_file_replaced_between_its_reads(
    module, monkeypatch, tmp_path
) -> None:
    """A staging file replaced after the draw is refused by the second read."""

    staging, replacement = _replacement_staging(module, tmp_path)
    draw = module.cd_surface.sample_staging_frame

    def draw_then_replace(frame, **kwargs):
        drawn = draw(frame, **kwargs)
        staging.write_bytes(replacement.read_bytes())
        return drawn

    monkeypatch.setattr(module.cd_surface, "sample_staging_frame", draw_then_replace)
    with pytest.raises(ValueError, match=_NOT_THE_HASHED_FILE):
        _run_materialize(module, monkeypatch, staging, tmp_path / "checkpoint", 0.10)


def test_sampled_materialize_refuses_a_file_swapped_and_restored_between_its_reads(
    module, monkeypatch, tmp_path
) -> None:
    """A staging file replaced after materialize hashed it, and restored after
    the draw, is refused by the first read.

    Each read is consistent with itself and the restored file has the hashed
    bytes again, so only a read that compares the file with the run identity's
    digest when it opens it can refuse it.
    """

    staging, replacement = _replacement_staging(module, tmp_path)
    original_bytes = staging.read_bytes()
    load_columns = module._load_staging_columns

    def replace_then_load(path, columns, **kwargs):
        staging.write_bytes(replacement.read_bytes())
        return load_columns(path, columns, **kwargs)

    draw = module.cd_surface.sample_staging_frame

    def draw_then_restore(frame, **kwargs):
        drawn = draw(frame, **kwargs)
        staging.write_bytes(original_bytes)
        return drawn

    monkeypatch.setattr(module, "_load_staging_columns", replace_then_load)
    monkeypatch.setattr(module.cd_surface, "sample_staging_frame", draw_then_restore)
    with pytest.raises(ValueError, match=_NOT_THE_HASHED_FILE):
        _run_materialize(module, monkeypatch, staging, tmp_path / "checkpoint", 0.10)


@pytest.mark.parametrize("swapped", ["column load", "other columns"])
def test_full_size_materialize_refuses_a_file_swapped_before_any_of_its_reads(
    module, monkeypatch, tmp_path, swapped
) -> None:
    """A full-size run refuses a staging file replaced after materialize
    hashed it for the run identity, at the read of the columns its steps
    read and at the read of the other columns (tracker task 3.1 · 7).

    - ``column load``: the file is replaced just before the column load and
      put back as soon as it returns, so the load is consistent with itself
      and the run identity would name the bytes now on disk; no step reads
      the frame.
    - ``other columns``: the file is replaced once the column load returns.
      This run's take-up steps are stand-ins that write no batch file, so
      the next read is that of the other columns of the households the run
      keeps, which refuses it. (The take-up runs' own read of the file is
      tested in ``test_take_up_batch_files_refuse_a_staging_file_replaced_after_it_was_hashed``.)

    Only a read that compares the file with that digest when it opens it can
    refuse it. No run identity is written.
    """

    staging, replacement = _replacement_staging(module, tmp_path)
    original_bytes = staging.read_bytes()
    load_columns = module._load_staging_columns

    def swapped_column_load(path, columns, **kwargs):
        if swapped == "column load":
            staging.write_bytes(replacement.read_bytes())
            try:
                return load_columns(path, columns, **kwargs)
            finally:
                staging.write_bytes(original_bytes)
        loaded = load_columns(path, columns, **kwargs)
        staging.write_bytes(replacement.read_bytes())
        return loaded

    take_up_inputs: list[Frame] = []
    take_up = module._with_local_take_up

    def recorded_take_up(frame, **kwargs):
        take_up_inputs.append(frame)
        return take_up(frame, **kwargs)

    monkeypatch.setattr(module, "_load_staging_columns", swapped_column_load)
    monkeypatch.setattr(module, "_with_local_take_up", recorded_take_up)
    checkpoint = tmp_path / "checkpoint"
    with pytest.raises(ValueError, match=_NOT_THE_HASHED_FILE):
        _run_materialize(module, monkeypatch, staging, checkpoint, 1.0)
    assert len(take_up_inputs) == (0 if swapped == "column load" else 1)
    assert not (checkpoint / "run_identity.json").exists()


@pytest.mark.parametrize(
    ("fraction", "households_per_stratum", "error", "message"),
    [
        (0.3, _SMALL_STRATUM, ValueError, "is not a rung"),
        (0.01, 50, ValueError, "floors to zero"),
    ],
)
def test_sampled_materialize_keeps_the_sampling_refusals(
    module,
    monkeypatch,
    tmp_path,
    fraction,
    households_per_stratum,
    error,
    message,
) -> None:
    staging = _write_staging(
        tmp_path / "staging",
        _staging_frame(households_per_stratum=households_per_stratum),
    )
    monkeypatch.setattr(
        module, "_parse_args", _parse_args_without_rung_check(module._parse_args)
    )
    with pytest.raises(error, match=message):
        _run_materialize(
            module, monkeypatch, staging, tmp_path / "checkpoint", fraction
        )


def test_sampled_materialize_refuses_a_source_population_that_draws_no_weight(
    module, monkeypatch, tmp_path
) -> None:
    """The donor population's strata are too small to draw at 1%."""

    frame = _staging_frame(households_per_stratum=_SMALL_STRATUM)
    households = frame.table("household")
    donor = households["household_spine"].eq(ASEC_PUF_DONOR_SPINE).to_numpy(dtype=bool)
    # Households are stored stratum by stratum: keep the first 50 donor
    # households of each district, so each donor stratum floors to zero.
    position_in_stratum = (households["household_id"].to_numpy() - 1) % _SMALL_STRATUM
    dropped = households["household_id"].to_numpy()[donor & (position_in_stratum >= 50)]
    kept = frame.select(
        ~frame.table("person")["person_household_id"].isin(dropped).to_numpy()
    )
    staging = _write_staging(tmp_path / "staging", kept)
    with pytest.raises(ValueError, match="drew no weight on spine 'asec_puf'"):
        _run_materialize(module, monkeypatch, staging, tmp_path / "checkpoint", 0.01)


def _parse_args_without_rung_check(parse_args):
    """``_parse_args`` that lets any fraction through, so the stage's own
    refusal is what a test sees."""

    def parse(argv):
        argv = list(argv)
        position = argv.index("--sample-fraction")
        fraction = argv[position + 1]
        argv[position + 1] = "1.0"
        args = parse_args(argv)
        args.sample_fraction = float(fraction)
        return args

    return parse


def test_materialize_plans_its_pools_when_they_start_and_records_the_plan(
    module, monkeypatch, tmp_path, small_staging
) -> None:
    """Tracker task 3.1 · 2: the engine pass is handed the materialize
    stage's request to plan each of its pools when it starts, with the
    shared planner, ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS`` and the run's
    sample fraction, and a chunk folder in the checkpoint folder;
    ``materialize_rss.json`` records the chunks' plan."""

    calls: list = []
    checkpoint = tmp_path / "checkpoint"
    _run_materialize(
        module,
        monkeypatch,
        small_staging,
        checkpoint,
        0.10,
        workers="3",
        materialize_calls=calls,
    )

    [options] = calls
    planning = options["workers"]
    assert isinstance(planning, module._LocalPoolPlanning)
    assert planning.sample_fraction == 0.10
    assert planning.environment.get(LOCAL_MATERIALIZE_WORKERS) == "3"
    # The chunk files go in a directory of their own in the checkpoint folder
    # (tracker task 3.1 · 4a).
    assert options["batch_parent"] == checkpoint
    receipt = json.loads((checkpoint / "materialize_rss.json").read_text())
    record = receipt.get("materialize_workers")
    assert record["stage"] == "materialize_chunks"
    assert record["chosen_by"] == f"{LOCAL_MATERIALIZE_WORKERS}=3"
    assert record["figures"]["sample_fraction"] == 0.10


def test_the_take_up_steps_get_one_context_with_the_planning_request(
    module, monkeypatch, tmp_path, small_staging
) -> None:
    """Tracker tasks 3.1 · 2 and 3.1 · 5: the SSI and Medicaid step, the ACA
    step and the SNAP step (microcosm#1712 part B) are handed one context for
    their engine runs, which holds the materialize stage's one request to
    plan its pools, the stage's ``report_pool``, its staging summary and its
    ``--hh-chunk``, so every local-area pool is planned by the shared planner
    and reports under ``pool_records``."""

    take_up_calls: dict = {}

    def report_pool(stage_name: str, record: dict) -> None:
        raise AssertionError("the stand-in steps run no pool")

    args = _run_materialize(
        module,
        monkeypatch,
        small_staging,
        tmp_path / "checkpoint",
        0.10,
        workers="3",
        take_up_calls=take_up_calls,
        report_pool=report_pool,
    )

    assert list(take_up_calls) == ["ssi_medicaid", "aca", "snap"]
    engine = take_up_calls["ssi_medicaid"]["engine"]
    for step, options in take_up_calls.items():
        assert options["engine"] is engine, step
        assert set(options) == {"targets", "engine"}, step
    assert isinstance(engine.workers, module._LocalPoolPlanning)
    assert engine.report_pool is report_pool
    assert engine.hh_chunk == args.hh_chunk
    assert engine.summary_path == small_staging.with_suffix(".summary.json")


def test_materialize_removes_the_batch_directories_a_killed_run_left(
    module, monkeypatch, tmp_path, small_staging, capsys
) -> None:
    """The take-up steps' runs and the engine pass each write their batch
    files in a new directory in the checkpoint folder and remove it when they
    return or raise; a run killed before that leaves it. Before its first
    step writes any, ``do_materialize`` removes every directory in the
    checkpoint folder whose name starts as theirs do, and prints each,
    including the fixed directories that runs before tracker task 3.1 · 4a
    wrote and the take-up directories of runs before tracker task 3.1 · 5,
    the SSI and Medicaid step's and the SNAP step's. Files of those names and
    other directories stay."""

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    left = [
        checkpoint / "take_up_batchesq1w2e3r4",
        checkpoint / "ssi_medicaid_take_up_batches",
        checkpoint / "ssi_medicaid_take_up_batches4kq2z_0d",
        checkpoint / "snap_take_up_batches",
        checkpoint / "snap_take_up_batches7hd0w_qe",
        checkpoint / "materialize_chunks",
        checkpoint / "materialize_chunksx81mfa3u",
    ]
    for directory in left:
        directory.mkdir()
        (directory / "batch-00000.pickle").write_bytes(b"a killed run's batch")
    kept_directory = checkpoint / "other_batches"
    kept_directory.mkdir()
    kept_file = checkpoint / "materialize_chunks.json"
    kept_file.write_text("{}")
    take_up_calls: dict = {}
    materialize_calls: list = []
    _run_materialize(
        module,
        monkeypatch,
        small_staging,
        checkpoint,
        0.10,
        workers="3",
        take_up_calls=take_up_calls,
        materialize_calls=materialize_calls,
    )
    for directory in left:
        assert not directory.exists(), directory
    assert kept_directory.is_dir()
    assert kept_file.read_text() == "{}"
    printed = capsys.readouterr().out
    for directory in left:
        assert f"removed the batch directory {directory} an earlier run left" in (
            printed
        ), directory
    # The three take-up steps are handed one context (tracker task 3.1 · 5),
    # which writes in the checkpoint folder, as the engine pass does.
    assert list(take_up_calls) == ["ssi_medicaid", "aca", "snap"]
    engine = take_up_calls["ssi_medicaid"]["engine"]
    assert isinstance(engine, module._TakeUpEngineRuns)
    for step, options in take_up_calls.items():
        assert options["engine"] is engine, step
    assert engine.batch_parent == checkpoint
    [materialize_options] = materialize_calls
    assert materialize_options["batch_parent"] == checkpoint
    assert engine.workers is materialize_options["workers"]


def test_materialize_refuses_a_worker_setting_before_it_hashes_the_staging_inputs(
    module, monkeypatch, tmp_path, small_staging
) -> None:
    def hashed(path):
        raise AssertionError(f"{path} was hashed before the worker setting was read")

    monkeypatch.setattr(module, "_sha256", hashed)
    seen: list = []
    with pytest.raises(
        SystemExit,
        match=(
            f"{LOCAL_MATERIALIZE_WORKERS} must be auto, serial or a "
            "positive whole number of materialize workers, got 'two'"
        ),
    ):
        _run_materialize(
            module,
            monkeypatch,
            small_staging,
            tmp_path / "checkpoint",
            0.10,
            workers="two",
            seen=seen,
        )
    assert seen == []


def test_materialize_tanf_between_aca_and_snap_and_replay(
    module, monkeypatch, tmp_path
):
    frame = _staging_frame(households_per_stratum=100)
    people = frame.table("person")
    frame = frame.replace_tables(
        person=people.assign(AGEP=people.age, PAP=0, employment_income_before_lsr=0.0)
    )
    staging = _write_staging(tmp_path, frame)
    parse = module._parse_args
    calls = {}
    seen = []
    checkpoint = tmp_path / "checkpoint"
    targets = pd.DataFrame({"state_fips": [6, 36], "target": [0, 0]})

    def share(self, run):
        assert run == module.TANF_ELIGIBILITY_RUN
        assert "aca" in calls and "snap" not in calls
        units = self._frame.table("person").person_spm_unit_id

        def paid(mask, columns):
            return pd.Series(1.0, index=units[mask].unique())

        return paid

    monkeypatch.setattr(
        module, "_parse_args", lambda args: parse([*args, "--families", "tanf"])
    )
    monkeypatch.setattr(module, "acs_local_tanf_take_up_targets", lambda _: targets)
    monkeypatch.setattr(module, "_snap_fill_reviewed_income_nulls", lambda *a, **k: ())
    monkeypatch.setattr(module._TakeUpFrameRuns, "values", share)
    _run_materialize(
        module, monkeypatch, staging, checkpoint, 1.0, seen=seen, take_up_calls=calls
    )
    identity = json.loads((checkpoint / "run_identity.json").read_text())
    receipt, path = module._recorded_tanf_take_up(identity, checkpoint)
    assert receipt["gate"]["passed"]
    assert calls["snap"]["targets"]["tanf_receipt"] == receipt
    exported = module._with_recorded_tanf_take_up(seen[0], receipt, path)
    assert (
        _frame_digest(exported) == identity["acs_local_snap_take_up"]["assigned_sha256"]
    )
    assert _frame_digest(exported) != _frame_digest(seen[0])
    with pytest.raises(SystemExit, match="TANF assignment"):
        module._recorded_tanf_take_up({}, checkpoint)
    path.write_bytes(b"changed assignment")
    with pytest.raises(SystemExit, match="TANF assignment"):
        module._recorded_tanf_take_up(identity, checkpoint)


def test_default_materialization_matches_before_tanf(module, monkeypatch, tmp_path):
    """Digests from 2c8afd2 on the existing fixed-seed 400-household fixture."""
    frame = _staging_frame(households_per_stratum=100)
    staging = _write_staging(tmp_path, frame)
    seen = []
    checkpoint = tmp_path / "checkpoint"
    _run_materialize(module, monkeypatch, staging, checkpoint, 1.0, seen=seen)
    assert _frame_digest(seen[0]) == (
        "e5658905161d424a4a044ff0edda58ae85acd510a08cddee8fde7377391c1a03"
    )
    identity = json.loads((checkpoint / "run_identity.json").read_text())
    # Exclude run-specific paths, engine installation and timestamped HDF files.
    for key in (
        "staging_h5",
        "feed",
        "lean_h5_sha256",
        "staging_sha256",
        "engine_versions",
    ):
        identity.pop(key)
    assert hashlib.sha256(json.dumps(identity, indent=2).encode()).hexdigest() == (
        "fac5909b214051a7a0b2b9abc7a3a3cf46bca3933f56516bf3023f5d2b608f4d"
    )
    assert not (checkpoint / module.ACS_TANF_TAKE_UP_FILENAME).exists()
