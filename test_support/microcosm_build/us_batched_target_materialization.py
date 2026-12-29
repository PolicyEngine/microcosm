"""Household-batched base target materialization.

Fake-engine tests cover household partitions, column placement, engine
release and group nesting. Real-engine tests compare household-local targets
across batch sizes and demonstrate why Medicaid-cost targets require one
whole-pool batch. Multi-batch passes refuse known population aggregates.
"""

# ruff: noqa: F401

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate import TargetSpec
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


# Static ACA take-up with the engine's inactive price-response draw.
ACA_INPUTS = {
    "takes_up_aca_if_eligible": True,
    "aca_take_up_draw": -1.0,
    "aca_take_up_reference_probability": 1.0,
    "aca_take_up_reference_net_premium_share": 0.0,
    "aca_take_up_reference_coshare": 0.0,
}


def _load_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Fake engine: every value is a function of one record's own id
# ---------------------------------------------------------------------------

_VARIABLE_ENTITIES = {
    "income_tax": "tax_unit",
    "taxable_income": "tax_unit",
    "adjusted_gross_income": "tax_unit",
    "filing_status": "tax_unit",
    "files_return_for_aca_ptc": "tax_unit",
    "state_income_tax": "tax_unit",
    "eitc": "tax_unit",
    "eitc_child_count": "tax_unit",
    "tax_unit_itemizes": "tax_unit",
    "itemized_taxable_income_deductions": "tax_unit",
    "ctc": "tax_unit",
    "ctc_limiting_tax_liability": "tax_unit",
    "tax_unit_size": "tax_unit",
    "mock_credit": "tax_unit",
    "age": "person",
    "ssi": "person",
    "employment_income": "person",
    "rental_income": "person",
    "farm_rent_income": "person",
    "snap": "spm_unit",
    "tanf": "spm_unit",
    "spm_unit_net_income": "spm_unit",
    "household_benefits": "household",
    "family_mock_income": "family",
    "marital_unit_mock_income": "marital_unit",
    # A per-record value whose formula also reads a population aggregate
    # when a test asks it to (``aggregate_reads``).
    "aggregate_probe": "person",
}
_FILING_STATUSES = ("SINGLE", "JOINT", "HEAD_OF_HOUSEHOLD", "SEPARATE")


def _record_value(variable: str, record_id: int):
    """One record's value; it reads nothing but the record's own id."""

    if variable == "filing_status":
        return _FILING_STATUSES[(record_id + record_id // 10) % len(_FILING_STATUSES)]
    if variable == "files_return_for_aca_ptc":
        return True
    if variable == "tax_unit_itemizes":
        return record_id % 3 == 0
    if variable == "eitc_child_count":
        return float(record_id % 4)
    if variable == "age":
        return float((record_id * 13) % 90)
    salt = sum(ord(character) for character in variable)
    # Signed, with zeros, so positive-part, loss-part and indicator slices
    # all see non-trivial rows.
    value = float(((record_id * 7919 + salt * 104729) % 2_000) - 500)
    return 0.0 if (record_id * 31 + salt) % 6 == 0 else value


class _FakeEngineLedger:
    """Records every engine the materializer builds, in order, and each
    behavioral-response parameter comparison it makes."""

    def __init__(self) -> None:
        self.simulations: list[object] = []
        self.constructions: list[dict[str, object]] = []
        self.reform_systems: list[object] = []
        # The fake engine's shared baseline system, which a JCT reform system's
        # behavioral-response parameters are compared with.
        self.shared_baseline_system = SimpleNamespace(name="shared baseline system")
        self.behavioral_response_checks: list[tuple[object, object, int]] = []


def _rebinding_copy(original):
    """A shallow copy as policyengine-core 3.36's ``clone`` makes it: a bound
    method of the original kept on the instance is bound to the copy (3.32's
    ``clone`` copies it as is, as ``copy.copy`` does)."""

    duplicate = copy.copy(original)
    for key, value in list(vars(duplicate).items()):
        if isinstance(value, MethodType) and value.__self__ is original:
            setattr(duplicate, key, MethodType(value.__func__, duplicate))
    return duplicate


class _FakeHolders:
    """policyengine-core's holder view: the periods each variable is known for.

    ``clone_branches``: False makes each branch a fresh holder view; True
    copies the parent as core 3.32's ``clone`` does; ``"rebind"`` copies it as
    core 3.36's does (:func:`_rebinding_copy`)."""

    def __init__(self, known: dict[str, tuple[str, ...]] | None = None) -> None:
        self.known = {name: list(periods) for name, periods in (known or {}).items()}
        self.branches: dict[str, _FakeHolders] = {}
        self.clone_branches: bool | str = False

    def get_branch(self, name: str):
        if name not in self.branches:
            if self.clone_branches == "rebind":
                branch = _rebinding_copy(self)
            elif self.clone_branches:
                branch = copy.copy(self)
            else:
                branch = _FakeHolders()
            branch.branches = {}
            branch.known = {}
            self.branches[name] = branch
        return self.branches[name]

    def get_holder(self, variable: str):
        periods = tuple(self.known.get(variable, ()))
        return SimpleNamespace(get_known_periods=lambda: list(periods))

    def record(self, variable: str, period) -> None:
        self.known.setdefault(variable, []).append(str(period))


def _install_fake_engine(
    builder,
    monkeypatch,
    *,
    reform_specs,
    aggregate_reads: dict[str, tuple[str, ...]] | None = None,
    aggregate_branch: str | None = None,
    aggregate_delete_branch: bool = False,
    aggregate_household: int | None = None,
    aggregate_reform_only: bool = False,
    clone_branches: bool | str = False,
    stored_inputs: dict[str, tuple[str, ...]] | None = None,
    moved_behavioral_response_parameters: tuple[str, ...] = (),
):
    """``aggregate_reads`` maps a variable to the watched formulas (population
    aggregates or baseline-branch readers) its formula computes, in the
    slash-delimited ``aggregate_branch`` if given; ``stored_inputs`` are known
    from construction, as dataset inputs are. Every reform system reports
    ``moved_behavioral_response_parameters`` as set off baseline.

    As in policyengine-us, an engine computes under the reform it is given
    with ``reform=`` or else the one its supplied system was built with, and
    only an engine given ``reform=`` carries a ``baseline`` branch."""

    ledger = _FakeEngineLedger()
    aggregate_reads = dict(aggregate_reads or {})

    class FakeVariable:
        def __init__(self, entity: str) -> None:
            self.entity = SimpleNamespace(key=entity)

    class FakeSystem:
        variables = {
            name: FakeVariable(entity) for name, entity in _VARIABLE_ENTITIES.items()
        }

        def __init__(self, reform=None) -> None:
            self.reform = reform
            ledger.reform_systems.append(self)

    class FakeMicrosimulation(_FakeHolders):
        default_tax_benefit_system = FakeSystem
        default_tax_benefit_system_instance = ledger.shared_baseline_system

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            super().__init__(stored_inputs)
            alive = [
                simulation
                for simulation in ledger.simulations
                if simulation.dataset is not None
            ]
            frame = dataset["frame"]
            policy_reform = (
                reform
                if reform is not None
                else getattr(tax_benefit_system, "reform", None)
            )
            ledger.constructions.append(
                {
                    "reform": policy_reform,
                    "reform_argument": reform,
                    "tax_benefit_system": tax_benefit_system,
                    "households": tuple(
                        int(value) for value in frame.table("household")["household_id"]
                    ),
                    "alive_before": len(alive),
                }
            )
            self.dataset = dataset
            self.reform = policy_reform
            self.tax_benefit_system = tax_benefit_system
            self.branches: dict[str, _FakeHolders] = {}
            self.clone_branches = clone_branches
            self.baseline = _FakeHolders() if reform is not None else None
            if self.baseline is not None:
                self.baseline.clone_branches = clone_branches
            # Recorded now: releasing an engine clears its ``baseline``.
            ledger.constructions[-1]["baseline_branch"] = self.baseline is not None
            ledger.simulations.append(self)

        def _ids(self, entity: str) -> np.ndarray:
            return self.dataset["frame"].table(entity)[f"{entity}_id"].to_numpy()

        def _values(self, variable: str) -> np.ndarray:
            entity = _VARIABLE_ENTITIES[variable]
            ids = self._ids(entity)
            if self.reform is not None:
                assert variable == "income_tax"
                return np.asarray(
                    [
                        _record_value(variable, int(id_)) + 10.0 * (id_ % 7)
                        for id_ in ids
                    ]
                )
            return np.asarray([_record_value(variable, int(id_)) for id_ in ids])

        def calculate(self, variable, *, period, map_to=None):
            assert self.dataset is not None, "calculate on a released engine"
            self.record(variable, period)
            for aggregate in aggregate_reads.get(variable, ()):
                if aggregate_reform_only and self.reform is None:
                    continue
                if (
                    aggregate_household is not None
                    and aggregate_household not in self._ids("household")
                ):
                    continue
                holders = self
                branch_parent = holders
                if aggregate_branch is not None:
                    for branch_name in aggregate_branch.split("/"):
                        holders = holders.get_branch(branch_name)
                holders.record(aggregate, period)
                if aggregate_delete_branch:
                    del branch_parent.branches[aggregate_branch.split("/")[0]]
            values = self._values(variable)
            entity = _VARIABLE_ENTITIES[variable]
            if map_to is None or map_to == entity:
                return values
            # Project the record values onto persons, then sum persons into
            # the requested entity: still within-household by construction.
            frame = self.dataset["frame"]
            person = frame.table("person")
            if entity == "person":
                person_values = values.astype(np.float64)
            else:
                positions = pd.Series(
                    np.arange(len(values)), index=self._ids(entity)
                ).reindex(person[f"person_{entity}_id"].to_numpy())
                person_values = values.astype(np.float64)[positions.to_numpy()]
            if map_to == "person":
                return person_values
            target_ids = self._ids(map_to)
            target_positions = pd.Series(
                np.arange(len(target_ids)), index=target_ids
            ).reindex(person[f"person_{map_to}_id"].to_numpy())
            out = np.zeros(len(target_ids), dtype=np.float64)
            np.add.at(out, target_positions.to_numpy(), person_values)
            return out

    def fake_dataset_from_frame(
        frame_arg,
        *,
        zero_variables=(),
        system=None,
        assert_no_formula_owned_columns=True,
        period_only=False,
    ):
        return {"frame": frame_arg, "zero_variables": tuple(zero_variables)}

    def fake_moved_behavioral_response_parameters(
        reform_system, baseline_system, period
    ):
        ledger.behavioral_response_checks.append(
            (reform_system, baseline_system, period)
        )
        return list(moved_behavioral_response_parameters)

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(builder, "_assert_no_formula_owned_columns", lambda frame: None)
    monkeypatch.setattr(builder, "_dataset_from_frame", fake_dataset_from_frame)
    monkeypatch.setattr(
        builder,
        "_moved_behavioral_response_parameters",
        fake_moved_behavioral_response_parameters,
    )
    monkeypatch.setattr(
        builder,
        "_make_zero_variable_reform",
        lambda system, variable_name: variable_name,
    )
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", reform_specs)
    monkeypatch.setattr(
        builder,
        "SOI_VARIABLE_MAP",
        {
            "adjusted_gross_income": "adjusted_gross_income",
            "eitc": "eitc",
            "ctc": "ctc",
            "employment_income": "employment_income",
            "itemized_taxable_income_deductions": (
                "itemized_taxable_income_deductions"
            ),
            "rent_and_royalty_net_income": "rent_and_royalty_net_income",
            "rent_and_royalty_net_losses": "rent_and_royalty_net_income",
            "tax_filer_individual_count": "tax_unit_size",
        },
    )
    return ledger


# ---------------------------------------------------------------------------
# A small nested frame: five households, multi-member units, three states
# ---------------------------------------------------------------------------

# (household_id, state_fips, congressional_district_geoid) and, per person:
# (person_id, household, tax_unit, spm_unit, family, marital_unit).
_HOUSEHOLDS = (
    (1, 6, "0601"),
    (2, 36, "3601"),
    (3, 6, "0602"),
    (4, 24, "2401"),
    (5, 36, "3602"),
)
_PERSONS = (
    (1, 1, 10, 100, 1000, 10000),
    (2, 1, 10, 100, 1000, 10000),
    (3, 1, 11, 100, 1000, 10001),
    (4, 2, 20, 200, 2000, 20000),
    (5, 3, 30, 300, 3000, 30000),
    (6, 3, 30, 300, 3000, 30001),
    (7, 4, 40, 400, 4000, 40000),
    (8, 4, 40, 400, 4000, 40000),
    (9, 4, 41, 400, 4000, 40001),
    (10, 4, 42, 401, 4001, 40002),
    (11, 5, 50, 500, 5000, 50000),
)


def _nested_frame(persons=_PERSONS) -> Frame:
    person = pd.DataFrame(
        persons,
        columns=[
            "person_id",
            "person_household_id",
            "person_tax_unit_id",
            "person_spm_unit_id",
            "person_family_id",
            "person_marital_unit_id",
        ],
    ).astype("int64")
    tables = {"person": person}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(person[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    tables["tax_unit"] = tables["tax_unit"].assign(**ACA_INPUTS)
    tables["tax_unit"]["would_file_taxes_voluntarily"] = False
    tables["household"] = pd.DataFrame(
        {
            "household_id": np.asarray([row[0] for row in _HOUSEHOLDS], "int64"),
            "state_fips": np.asarray([row[1] for row in _HOUSEHOLDS], "int64"),
            "congressional_district_geoid": np.asarray(
                [row[2] for row in _HOUSEHOLDS], dtype=object
            ),
            "household_input": np.asarray([3.0, 1.0, 4.0, 1.0, 5.0]),
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]), WeightKind.DESIGN
            )
        },
    )


def _spec(name, family, metadata=None, *, measure=None, signed=True):
    return TargetSpec(
        name=name,
        entity="household",
        measure=measure or name,
        value=1.0,
        source="fixture",
        family=family,
        signed=signed,
        metadata=dict(metadata or {}),
    )


def _soi(name, variable, **metadata):
    return _spec(
        name,
        "irs_soi",
        {
            "variable": variable,
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "filing_status": "All",
            "source_measure_id": name,
            **metadata,
        },
    )


def _variable(name, **metadata):
    return _spec(name, "fixture", {"materializer": "policyengine_variable", **metadata})


def _population_age(name, lower, upper, **metadata):
    return _spec(
        name,
        "census_population",
        {
            "materializer": "population_age",
            "measure_mode": "indicator_sum",
            "age_lower_bound": str(lower),
            "age_upper_bound": str(upper),
            **metadata,
        },
    )


# One target per branch of the base simulation, plus one JCT reform.
_TARGETS = (
    _soi("agi_amount", "adjusted_gross_income"),
    _soi(
        "agi_single_ca_bracket_count",
        "count",
        agi_lower_bound="-100",
        agi_upper_bound="900",
        filing_status="Single",
        state_fips="06",
    ),
    _soi(
        "agi_joint_count",
        "count",
        filing_status="Married Filing Jointly/Surviving Spouse",
    ),
    _soi("taxable_returns", "count", taxable_only="true"),
    _soi("eitc_two_children_amount", "eitc"),
    _soi(
        "eitc_returns_with_credit",
        "count",
        ledger_domain="individual_income_tax_returns_with_earned_income_credit",
    ),
    _soi("itemized_amount", "itemized_taxable_income_deductions", itemized_only="true"),
    _soi("ctc_amount", "ctc"),
    _soi("ctc_claims", "ctc", measure_mode="indicator_sum"),
    _soi("rent_royalty_net", "rent_and_royalty_net_income"),
    _soi("rent_royalty_losses", "rent_and_royalty_net_losses"),
    _soi(
        "cd_0601_wages",
        "employment_income",
        congressional_district_geoid="0601",
    ),
    _soi("filer_individuals", "tax_filer_individual_count"),
    _population_age("pop_under_18", 0, 18),
    _population_age("ca_pop_18_to_65", 18, 65, state_fips="06"),
    _population_age("cd_0601_pop", 0, "inf", congressional_district_geoid="0601"),
    _variable("ny_snap", base_variable="snap", state_fips="36"),
    _variable("ssi_recipients", base_variable="ssi", measure_mode="indicator_sum"),
    _variable(
        "low_net_income_snap_units",
        base_variable="spm_unit_net_income",
        measure_mode="less_than_indicator_sum",
        indicator_less_than="100",
        indicator_filter_variable="snap",
    ),
    _variable("rent_combined", base_variables="rental_income,farm_rent_income"),
    _variable(
        "ssi_household_indicator",
        base_variable="ssi",
        measure_mode="indicator_sum",
        indicator_map_to="household",
    ),
    _variable(
        "child_ssi_recipients",
        base_variable="ssi",
        measure_mode="indicator_sum",
        age_lower_bound="0",
        age_upper_bound="18",
    ),
    _variable(
        "cd_3601_household_benefits",
        base_variable="household_benefits",
        congressional_district_geoid="3601",
    ),
    _variable("family_income", base_variable="family_mock_income"),
    _variable("marital_income", base_variable="marital_unit_mock_income"),
    _spec("tanf", "hhs_tanf"),
    _spec("household_input", "fixture"),
    _spec("ca_state_income_tax", "state_income_tax", {"state_fips": "06"}),
    _spec("ny_state_income_tax", "state_income_tax", {"state_fips": "36"}),
    _spec("jct_mock_credit", "jct"),
)
_REFORMS = (
    SimpleNamespace(measure="jct_mock_credit", neutralized_variable="mock_credit"),
)


def _materialize(builder, monkeypatch, frame, batch_size):
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    target_frame, target_rows, registry, compilation = (
        builder._materialize_target_frame_and_rows(
            frame,
            _TARGETS,
            maximum_microsim_batch_size=batch_size,
        )
    )
    return target_frame, target_rows, registry, compilation, ledger


def _household_with_target_rows(target_frame, target_rows) -> pd.DataFrame:
    """The target frame's household table with each target row as a column.

    Each row is laid out over the households, 0.0 where it stores nothing, and
    replaces any column of its name. Tests read households' computed values
    from this table; it uses only the rows' own positions and values.
    """

    household = target_frame.table("household").copy()
    for name in target_rows.row_names:
        positions, values = target_rows.row(name)
        column = np.zeros(len(household), dtype=np.float64)
        column[positions] = values
        household[name] = column
    return household


class _ComputedColumns:
    """The household columns target compilation computes, as it computes them.

    Target compilation used to write each value it computes into the target
    frame as a full-length household column, then stored them as target rows
    only. This records what the base simulation returns for each household
    batch and what each JCT reform's household income tax is, and puts those
    columns back together as target compilation built them, so a test can
    compare the target rows, and what each reader computes from them, with the
    columns.
    """

    def __init__(self) -> None:
        self.batches: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
        self.reform_income_tax: dict[str, np.ndarray] = {}

    def columns(self, household_ids) -> dict[str, np.ndarray]:
        """Each computed column over ``household_ids``, float64, in write order.

        The base simulation's columns come first, each batch's values at its
        households' positions; then each JCT reform's column, its household
        income tax less the base simulation's ``income_tax``.
        """

        household_ids = np.asarray(household_ids)
        position_of = {
            household_id: position
            for position, household_id in enumerate(household_ids.tolist())
        }
        columns: dict[str, np.ndarray] = {}
        for batch_household_ids, batch_columns in self.batches:
            positions = np.asarray(
                [position_of[household_id] for household_id in batch_household_ids]
            )
            for name, values in batch_columns.items():
                column = columns.setdefault(
                    name, np.zeros(len(household_ids), dtype=np.float64)
                )
                column[positions] = np.asarray(values, dtype=np.float64)
        for measure, reform_income_tax in self.reform_income_tax.items():
            columns[measure] = reform_income_tax - columns["income_tax"]
        return columns

    def column_target_frame(self, target_frame) -> Frame:
        """``target_frame`` with the computed columns written into its households.

        This is the target frame target compilation returned when it wrote
        columns: each column replaces one of its name and the others follow
        the household inputs in write order.
        """

        household = target_frame.table("household").copy()
        for name, values in self.columns(household["household_id"]).items():
            household[name] = values
        return Frame(
            {
                entity: (
                    household if entity == "household" else target_frame.table(entity)
                )
                for entity in target_frame.entities
            },
            target_frame.schema,
            {
                entity: target_frame.weights_for(entity)
                for entity in target_frame.weighted_entities
            },
            target_frame.strata,
        )


# Values that policyengine-us could return for one household: (column,
# household ID, value). Household 4 is in the second batch at batch size 3.
_NON_FINITE_VALUES = (
    ("agi_amount", 1, np.nan),
    ("ny_snap", 2, np.inf),
    ("ctc_amount", 4, -np.inf),
    ("tanf", 5, -0.0),
)


def _with_non_finite_values(real):
    def household_columns(frame, target_specs, **kwargs):
        columns = real(frame, target_specs, **kwargs)
        household_ids = frame.table("household")["household_id"].to_numpy()
        for name, household_id, value in _NON_FINITE_VALUES:
            columns[name] = np.where(
                household_ids == household_id, value, columns[name]
            )
        return columns

    return household_columns


def _record_computed_columns(builder, monkeypatch) -> _ComputedColumns:
    """Record every column target compilation computes from here on."""

    recorded = _ComputedColumns()
    base_columns = builder._base_simulation_household_columns
    reform_household_income_tax = builder._reform_household_income_tax

    def recording_base_columns(frame, target_specs, **kwargs):
        columns = base_columns(frame, target_specs, **kwargs)
        recorded.batches.append(
            (
                frame.table("household")["household_id"].to_numpy().tolist(),
                {name: np.array(values, copy=True) for name, values in columns.items()},
            )
        )
        return columns

    def recording_reform_income_tax(*, reform_spec, **kwargs):
        values = reform_household_income_tax(reform_spec=reform_spec, **kwargs)
        recorded.reform_income_tax[reform_spec.measure] = np.array(
            values, dtype=np.float64, copy=True
        )
        return values

    monkeypatch.setattr(
        builder, "_base_simulation_household_columns", recording_base_columns
    )
    monkeypatch.setattr(
        builder, "_reform_household_income_tax", recording_reform_income_tax
    )
    return recorded


_AGGREGATE_PROBE_TARGETS = (
    _variable("aggregate_probe_total", base_variable="aggregate_probe"),
)


def _second_batch_drops_a_column(real):
    calls = [0]

    def columns(*args, **kwargs):
        calls[0] += 1
        result = real(*args, **kwargs)
        if calls[0] == 2:
            result.pop("income_tax")
        return result

    return columns


def _one_value_short(real):
    def columns(*args, **kwargs):
        result = real(*args, **kwargs)
        result["income_tax"] = result["income_tax"][:-1]
        return result

    return columns


# ---------------------------------------------------------------------------
# Real engine (requires the [us] extra)
# ---------------------------------------------------------------------------


def _real_engine_frame() -> Frame:
    """Four households over three states; two share a household across tax
    units, and every group nests in its household."""

    persons = pd.DataFrame(
        {
            "person_id": np.arange(1, 8, dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2, 3, 3, 3, 4], "int64"),
            "person_tax_unit_id": np.asarray([10, 11, 20, 30, 31, 32, 40], "int64"),
            "person_spm_unit_id": np.asarray(
                [100, 100, 200, 300, 300, 301, 400], "int64"
            ),
            "person_family_id": np.asarray(
                [1000, 1000, 2000, 3000, 3000, 3001, 4000], "int64"
            ),
            "person_marital_unit_id": np.asarray(
                [10000, 10001, 20000, 30000, 30001, 30002, 40000], "int64"
            ),
            "age": np.asarray([34.0, 71.0, 45.0, 29.0, 67.0, 19.0, 52.0]),
            "employment_income_before_lsr": np.asarray(
                [48_000.0, 0.0, 180_000.0, 9_000.0, 0.0, 14_000.0, 72_000.0]
            ),
        }
    )
    tables = {"person": persons}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(persons[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    tables["tax_unit"] = tables["tax_unit"].assign(**ACA_INPUTS)
    tables["tax_unit"]["would_file_taxes_voluntarily"] = tables["tax_unit"][
        "tax_unit_id"
    ].eq(11)
    tables["household"] = pd.DataFrame(
        {
            "household_id": np.asarray([1, 2, 3, 4], "int64"),
            "state_fips": np.asarray([6, 36, 24, 6], "int64"),
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(4, dtype=np.float64), WeightKind.DESIGN)},
    )


def _medicaid_frame() -> Frame:
    """Four California parents with children; the first parent's earnings
    exceed the other three parents' earnings. Ages differ within each Medicaid
    cost cell, so the age-rated SLCSP index differs within a cell and
    policyengine-us 2.180.7's relative cost index (each enrollee's index over
    the cell's enrollment-weighted mean) depends on who else is in the engine."""

    n_households = 4
    household_ids = np.arange(1, n_households + 1, dtype="int64")
    persons = pd.DataFrame(
        {
            "person_id": np.arange(1, 2 * n_households + 1, dtype="int64"),
            "person_household_id": np.repeat(household_ids, 2),
            "person_tax_unit_id": np.repeat(household_ids * 10, 2),
            "person_spm_unit_id": np.repeat(household_ids * 100, 2),
            "person_family_id": np.repeat(household_ids * 1000, 2),
            "person_marital_unit_id": np.arange(1, 2 * n_households + 1, dtype="int64")
            * 10_000,
            "age": np.asarray([30.0, 5.0, 25.0, 15.0, 45.0, 16.0, 60.0, 17.0]),
            "employment_income_before_lsr": np.asarray(
                [400_000.0, 0.0, 12_000.0, 0.0, 15_000.0, 0.0, 5_000.0, 0.0]
            ),
        }
    )
    tables = {"person": persons}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(persons[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    tables["household"] = pd.DataFrame(
        {
            "household_id": household_ids,
            "state_fips": np.full(n_households, 6, dtype="int64"),
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.asarray([1.0, 2.0, 3.0, 4.0]), WeightKind.DESIGN)},
    )


_POPULATION_AGGREGATE_MARKER = re.compile(
    r"\bsum_by_state\(|\bMicroSeries\(|\.decile_rank\(|\bquantile\(|\bpercentile\("
    r"|\bnp\.(?:sum|mean|median|average|nansum|nanmean|nanmedian|sort|argsort"
    r"|cumsum|isin|in1d|unique|bincount|searchsorted)\((?![^\n]*\baxis\s*=)"
    r"|\.(?:sum|mean|max|min|median)\(\s*\)"
)
_WEIGHT_READ = re.compile(r"[\"'](\w+_weight)[\"']")


def _is_variable_class(node: ast.AST) -> bool:
    return isinstance(node, ast.ClassDef) and any(
        getattr(base, "id", None) == "Variable" for base in node.bases
    )


def _engine_population_aggregate_sources(
    root: Path | None = None,
    *,
    source_digests: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Scan package Variable classes and module helpers for aggregation markers.

    Pattern matches identify formulas to inspect; they do not prove household
    locality or recognize every possible cross-record computation.
    """
    if root is None:
        spec = importlib.util.find_spec("policyengine_us")
        root = Path(next(iter(spec.submodule_search_locations)))
    modules = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if "tests" in relative.parts or path.name.startswith("test_"):
            continue
        source = path.read_text()
        modules.append((source, ast.parse(source)))

    helpers: dict[str, list[str]] = {}
    for source, tree in modules:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                helpers.setdefault(node.name, []).append(
                    ast.get_source_segment(source, node)
                )
    reaching = {
        name
        for name, bodies in helpers.items()
        if any(_POPULATION_AGGREGATE_MARKER.search(body) for body in bodies)
    }
    grew = True
    while grew:
        grew = False
        for name, bodies in helpers.items():
            if name not in reaching and any(
                re.search(rf"\b{other}\(", body)
                for body in bodies
                for other in reaching
            ):
                reaching.add(name)
                grew = True

    found: dict[str, list[str]] = {}
    for source, tree in modules:
        for node in ast.walk(tree):
            if not _is_variable_class(node):
                continue
            body = ast.get_source_segment(source, node)
            evidence = [
                match.group(0) for match in _POPULATION_AGGREGATE_MARKER.finditer(body)
            ]
            evidence += [
                f"{helper}()"
                for helper in sorted(reaching)
                if re.search(rf"\b{helper}\(", body)
            ]
            if not node.name.endswith("_weight"):
                evidence += _WEIGHT_READ.findall(body)
            if evidence:
                found[node.name] = evidence
                if source_digests is not None:
                    sources = [body]
                    pending = [
                        helper
                        for helper in reaching
                        if re.search(rf"\b{helper}\(", body)
                    ]
                    seen = set()
                    while pending:
                        helper = pending.pop()
                        if helper in seen:
                            continue
                        seen.add(helper)
                        sources.extend(helpers[helper])
                        pending.extend(
                            other
                            for helper_body in helpers[helper]
                            for other in reaching - seen
                            if re.search(rf"\b{other}\(", helper_body)
                        )
                    source_digests[node.name] = hashlib.sha256(
                        "\n".join(sorted(sources)).encode()
                    ).hexdigest()
    return found


# A period offset whose amount is not negative (a later month or year), and a
# holder lookup, which can read any stored period.
_FORWARD_PERIOD_READ = re.compile(r"\.offset\(\s*(?!-)[\w.]+")
_HOLDER_LOOKUP = re.compile(
    r"\b(?:get_known_periods|get_holder|get_array)\(|\b_holders\b"
)


def _engine_forward_read_sources(
    root: Path | None = None,
    *,
    source_digests: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Scan package Variable classes and module helpers for later-period reads.

    A forward offset or a holder lookup marks a formula to inspect: it may read
    a year after the one asked, which a dataset cut at that year does not hold.
    A match proves nothing either way, and a formula can build a later period
    in other ways.
    """
    if root is None:
        spec = importlib.util.find_spec("policyengine_us")
        root = Path(next(iter(spec.submodule_search_locations)))
    modules = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if "tests" in relative.parts or path.name.startswith("test_"):
            continue
        source = path.read_text()
        modules.append((source, ast.parse(source)))

    def markers(body: str) -> list[str]:
        return [
            match.group(0)
            for pattern in (_FORWARD_PERIOD_READ, _HOLDER_LOOKUP)
            for match in pattern.finditer(body)
        ]

    helpers: dict[str, list[str]] = {}
    for source, tree in modules:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                helpers.setdefault(node.name, []).append(
                    ast.get_source_segment(source, node)
                )
    reaching = {name for name, bodies in helpers.items() if any(map(markers, bodies))}
    grew = True
    while grew:
        grew = False
        for name, bodies in helpers.items():
            if name not in reaching and any(
                re.search(rf"\b{other}\(", body)
                for body in bodies
                for other in reaching
            ):
                reaching.add(name)
                grew = True

    found: dict[str, list[str]] = {}
    for source, tree in modules:
        for node in ast.walk(tree):
            if not _is_variable_class(node):
                continue
            body = ast.get_source_segment(source, node)
            called = sorted(
                helper for helper in reaching if re.search(rf"\b{helper}\(", body)
            )
            evidence = markers(body) + [f"{helper}()" for helper in called]
            if not evidence:
                continue
            found[node.name] = evidence
            if source_digests is not None:
                sources = [body] + [
                    text for helper in called for text in helpers[helper]
                ]
                source_digests[node.name] = hashlib.sha256(
                    "\n".join(sorted(sources)).encode()
                ).hexdigest()
    return found


# These inspected formulas (read on policyengine-us 2.2.1 and again on 2.145.3;
# on 2.180.7 the ones it added or changed were read again, microcosm#1985, and
# on 2.239.23 the ones it added and every new marked line; on 2.247.2 the ones
# it added and every changed line)
# compare a record's status or geography with parameter lists, literal lists or
# enum members, rather than another record.
_CONSTANT_MEMBERSHIP_FORMULAS = {
    "additional_senior_deduction_eligible_person",
    "ak_ccap_rate_region",
    "ak_permanent_fund_dividend_eligible",
    "al_ccsp_region",
    "american_worker_tax_rebate_eligible",
    "ar_sra_zone",
    "ca_ala_general_assistance_immigration_status_eligible",
    "ca_calworks_child_care_immigration_status_eligible_person",
    "ca_cc_general_assistance_immigration_status_eligible",
    "ca_liheap_covered_liquid_heating",
    "ca_liheap_liquid_heating_covered",
    "ca_liheap_madera_plan_applies",
    "ca_liheap_utility_eligible",
    "ca_liheap_utility_heating",
    "ca_marin_general_relief_immigration_status_eligible_person",
    "ca_oc_general_relief_immigration_status_eligible",
    "ca_riv_general_relief_immigration_status_eligible",
    "ca_sbd_general_relief_immigration_status_eligible",
    "ca_scc_general_assistance_immigration_status_eligible",
    "ca_sf_caap_immigration_status_eligible",
    "ca_smc_general_assistance_immigration_status_eligible_person",
    "ca_snap_immigration_status_eligible",
    "ca_tanf_immigration_status_eligible_person",
    "ca_tanf_region1",
    "co_ccap_fpg_eligible",
    "co_medicaid_ltss_income_trust_invalid",
    "ct_c4k_provider_region",
    "ct_c4k_region",
    "dc_ccsp_immigration_status_eligible_person",
    "dc_ccsp_is_full_time",
    "dc_tanf_immigration_status_eligible_person",
    "ga_caps_zone",
    "ga_tanf_immigration_status_eligible_person",
    "hi_ccap",
    "id_iccp_county_cluster",
    "id_liheap",
    "id_liheap_estimated_heating_cost",
    "id_liheap_heating_area",
    "il_aabd_area",
    "il_aabd_immigration_status_eligible_person",
    "il_ccap_county_group",
    "il_dhs_csfp_county_eligible",
    "il_hfs_immigration_status_eligible",
    "il_tanf_county_group",
    "il_tanf_immigration_status_eligible_person",
    "in_county_tax_adjacent_state_income_exclusion",
    "in_eap",
    "in_lake_county_residential_income_tax_credit_eligible",
    "in_ny_mctd_zone_2",
    "in_nyc",
    "is_aca_ptc_immigration_status_eligible",
    "is_basic_health_program_eligible",
    "is_basic_health_program_immigration_status_eligible",
    "is_ca_medicaid_immigration_status_eligible",
    "is_ccdf_immigration_eligible_child",
    "is_citizen_or_legal_immigrant",
    "is_federal_chip_immigration_status_eligible",
    "is_federal_medicaid_immigration_status_eligible",
    "is_medicaid_lawfully_residing_option_eligible",
    "is_medicare_eligible",
    "is_ny_medicaid_immigration_status_eligible",
    "is_snap_gross_test_full_income_count_alien",
    "is_snap_immigration_status_eligible",
    "is_snap_prorated_income_member",
    "is_snap_state_discretion_ineligible_alien",
    "is_ssi_qualified_noncitizen",
    "ks_ccap_rate_group",
    "ks_dcf_csfp_county_eligible",
    "ks_tanf_county_group",
    "ky_ccap_rate_region",
    "local_sales_tax",
    "ma_ccfa_immigration_status_eligible",
    "ma_ccfa_region",
    "ma_dese_csfp_county_eligible",
    "md_ccs_region",
    "md_meap",
    "me_ccap_region",
    "me_heap_points",
    "meets_ctc_child_identification_requirements",
    "meets_ctc_identification_requirements",
    "meets_snap_qualified_alien_waiting_period",
    "mn_ui_max_weeks",
    "mo_ccs_msa",
    "mo_ccs_region",
    "mo_ssp_immigration_status_eligible",
    "ms_ccpp_facility_location",
    "mt_tanf_immigration_status_eligible_person",
    "nc_scca_market_rate",
    "ne_child_care_subsidy_location",
    "nh_ccap_immigration_status_eligible_person",
    "nh_fap_heating_cost",
    "nh_ssp_eligible",
    "nj_liheap_region",
    "nm_puente_health_member_eligible",
    "nv_liheap_immigration_eligible",
    "ny_ccap_county_group",
    "ny_ssp",
    "oh_ccap_county_rate_category",
    "or_healthier_oregon_immigration_status_eligible",
    "or_liheap_region",
    "overtime_income_deduction_eligible_person",
    "pa_ccw_region",
    "pa_ccw_stepparent_county_group",
    "pa_liheap_matrix_amount",
    "pa_tanf_county_group",
    "ri_works_five_year_bar_exempt",
    "ri_works_immigration_status_eligible",
    "sc_ccap_geography",
    "sc_liheap",
    "sd_cca_hourly_rate",
    "sd_cca_region",
    "sd_liheap_region",
    "snap_federal_allotment_before_eligibility",
    "snap_meets_state_allotment_requirement",
    "state_group",
    "state_itemized_deductions",
    "state_standard_deduction",
    "tanf_non_cash_fpg",
    "taxsim_state_agi",
    "tip_income_deduction_eligible_person",
    "tn_ccap_county_tier",
    "trump_dividend_eligible",
    "tx_ccs_workforce_board_region",
    "ut_heat",
    "ut_heat_eligible_person",
    "va_ag_maximum_care_rate",
    "va_ccsp_income_eligible",
    "va_ccsp_locality_group",
    "va_ccsp_ready_region",
    "va_eap_climate_zone",
    "va_eap_eligible",
    "va_medicaid_lifc_locality_group",
    "va_tanf",
    "va_tanf_grant_standard",
    "va_tanf_need_standard",
    "va_tanf_up_grant_standard",
    "wa_pte_income_eligible",
    "wa_pte_tier",
    "wa_rca_immigration_status_eligible",
    "wa_tanf_immigration_status_eligible",
    "wa_wccc_center_region",
    "wa_wccc_region",
    "wi_cts_area_i",
    "wi_cts_child_eligible",
}

# policyengine-us 2.145.3 (US engine refresh, 17 Nov 2026). Each class below
# was read in the installed sources; none reads another household's records.
# On policyengine-us 2.180.7 (microcosm#1985) the formulas it added, and those
# whose class or helper source changed, were read again; the rest carry over
# with their source unchanged. On policyengine-us 2.239.23 (22 Dec 2026) every
# new line that matches a marker was read; a formula whose source changed but
# whose evidence did not was not read again in full. On policyengine-us 2.247.2
# (23 Dec 2026) every formula it added was read in full, and every changed line
# of the others and of the helpers they call.

#: The fpg() guideline helper checks each record's state group against the
#: guideline table's areas (np.isin on parameter keys).
_FPG_GUIDELINE_FORMULAS = frozenset(
    {
        "ak_hap_income_factor",
        "al_chip_premium",
        "ar_liheap_income_limit",
        "az_liheap_income_limit",
        "ca_liheap_income_eligible",
        "ca_liheap_income_group",
        "ca_riv_liheap_eligible",
        "chip_income_level",
        "co_ccap_fpg",
        "co_leap_eligible",
        "co_leap_income_contribution_rate",
        "co_leap_income_limit",
        "ct_ceap_benefit_level",
        "ct_ceap_income_eligible",
        "dc_liheap_eligible",
        "de_liheap_income_eligible",
        "fl_liheap",
        "fl_liheap_eligible",
        "fl_liheap_income_limit",
        "fl_medicaid_parent_income_limit",
        "ga_caps_family_fee",
        "ga_caps_priority_group_eligible",
        "ga_liheap_income_eligible",
        "ga_power_iqd_income_eligible",
        "hi_liheap_income_limit",
        "ia_liheap_fpg",
        "id_liheap_income_limit",
        "il_fpp_income_level",
        "il_ihwap_income_eligible",
        "il_liheap_income_bracket",
        "il_liheap_income_eligible",
        "in_eap_eligible",
        "ks_liheap_income_limit",
        "ks_tanf_gross_income_eligible",
        "ky_liheap_fpg",
        "la_liheap_income_eligible",
        "ma_liheap_fpg",
        "md_meap_fpg",
        "md_poverty_line_credit_income_level",
        "me_heap_income_limit",
        "me_heap_income_multiplier",
        "medicaid_income_level",
        "medicaid_optional_senior_or_disabled_income_limit",
        "mn_eap_income_limit",
        "mo_chip_premium",
        "mo_liheap_eligible",
        "mo_mhf_parent_income_limit",
        "ms_liheap_eligible",
        "ms_medicaid_parent_income_limit",
        "nc_lieap_income_limit",
        "nc_medicaid_parent_income_limit",
        "nd_liheap_share",
        "ne_liheap_fpg",
        "ne_liheap_payment_fpg_ratio",
        "nh_fap",
        "nh_fap_eligible",
        "nj_liheap_income_eligible",
        "nm_liheap",
        "nm_liheap_income_limit",
        "nv_liheap",
        "nv_liheap_income_limit",
        "ny_heap_fpg",
        "oh_liheap_eligible",
        "oh_liheap_income_limit",
        "ok_liheap_income_limit",
        "or_erdc_income_eligible",
        "or_liheap_eligible",
        "or_liheap_income_limit",
        "pa_liheap_income_limit",
        "ri_liheap_eligible",
        "ri_liheap_income_band",
        "sc_ccap_copay",
        "sc_liheap_income_eligible",
        "sd_liheap_income_limit",
        "sd_liheap_income_threshold",
        "sd_medicaid_parent_income_limit",
        "spm_unit_fpg",
        "tax_unit_fpg",
        "tax_unit_medicaid_income_level",
        "tn_liheap",
        "tn_liheap_eligible",
        "tn_liheap_income_limit",
        "tn_medicaid_parent_income_limit",
        "tx_medicaid_parent_income_limit",
        "tx_medicaid_two_parent_income_limit",
        "ut_heat_fpg",
        "ut_medicaid_parent_income_limit",
        "va_medicaid_lifc_income_limit",
        "vt_liheap_fpg",
        "vt_liheap_income_limit",
        "wa_liheap_income_limit",
        "wi_wheap",
        "wi_wheap_eligible",
        "wic_fpg",
        "wv_lieap_income_limit",
        "wy_lieap_fpg",
        "wy_medicaid_parent_income_limit",
    }
)

#: Formulas that reach fpg() or a constant list through a program helper
#: (Medicaid income levels, LIHEAP and SNAP income standards, the SNAP waiver
#: areas, Alaska HAP places), with their evidence.
_GUIDELINE_HELPER_FORMULAS: dict[str, frozenset[str]] = {
    "aca_fpg": frozenset({"fpg()", "np.isin("}),
    "ak_hap": frozenset({"ak_hap_award()"}),
    "ak_hap_base_benefit": frozenset({"ak_hap_award()"}),
    "al_liheap_cooling_income_limit": frozenset({"al_liheap_income_limit_for_lag()"}),
    "al_liheap_income_limit": frozenset({"al_liheap_income_limit_for_lag()"}),
    "ca_cchip_eligible": frozenset({"medicaid_income_eligible()", "np.isin("}),
    "hi_liheap_points": frozenset({"fpg()", "np.isin("}),
    "is_adult_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "is_chip_eligible_child": frozenset({"medicaid_income_eligible()"}),
    "is_chip_eligible_standard_pregnant_person": frozenset(
        {"medicaid_income_eligible()"}
    ),
    "is_chip_fcep_eligible_person": frozenset(
        {"medicaid_income_eligible()", "np.isin("}
    ),
    "is_in_snap_abawd_waived_area": frozenset({"in_listed_abawd_waiver_area()"}),
    "is_infant_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "is_older_child_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "is_or_child_for_medicaid_expansion_chip": frozenset(
        {"fpg()", "medicaid_income_eligible()"}
    ),
    "is_parent_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "is_pregnant_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "is_young_adult_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "is_young_child_for_medicaid_fc": frozenset({"medicaid_income_eligible()"}),
    "ky_liheap_cooling_eligible": frozenset({"ky_liheap_meets_income_limit()"}),
    "ky_liheap_income_eligible": frozenset({"ky_liheap_meets_income_limit()"}),
    "medicaid_medically_needy_income_limit": frozenset({"fpg()", "np.isin("}),
    "meets_snap_gross_income_test": frozenset({"snap_monthly_income_standard()"}),
    "meets_snap_net_income_test": frozenset({"snap_monthly_income_standard()"}),
    "meets_tanf_non_cash_net_income_test": frozenset(
        {"snap_monthly_income_standard()"}
    ),
    "oh_liheap": frozenset({"fpg()", "np.isin("}),
    "oh_owf_fpg": frozenset({"fpg()", "np.isin("}),
    "part_d_lis_deemed_eligible": frozenset({"lis_residence_eligible()"}),
    "part_d_lis_deemed_in_second_half": frozenset({"lis_residence_eligible()"}),
    "part_d_lis_eligible": frozenset({"lis_residence_eligible()"}),
    "part_d_lis_income_eligible": frozenset({"fpg()", "lis_residence_eligible()"}),
    "ri_medicaid_state_funded_postpartum_eligible": frozenset(
        {"medicaid_income_eligible()"}
    ),
    "school_meal_fpg": frozenset({"fpg()", "np.isin("}),
    "snap_fpg": frozenset(
        {"_snap_fpg_context()", "fpg()", "np.isin(", "snap_monthly_fpg_amounts()"}
    ),
    "tanf_non_cash_gross_income_limit": frozenset({"snap_monthly_income_standard()"}),
    "va_eap_cooling_income_limit": frozenset({"va_eap_annual_income_limit()"}),
    "va_eap_income_limit": frozenset({"va_eap_annual_income_limit()"}),
    "wic_income_limit": frozenset({"fpg()", "np.isin("}),
}

#: Social Security helpers (policyengine_us.tools.social_security*): each
#: record's own arithmetic. np.unique groups records by eligibility year, and
#: a COLA override is checked against the constants -1, 0 and 1. A worker link
#: needs a *_worker_id input, which no Microcosm frame stores; an id outside
#: the batch raises rather than reading another household. The retirement
#: projection's sums count bad rows for its error messages only.
_SOCIAL_SECURITY_HELPER_FORMULAS: dict[str, frozenset[str]] = {
    "social_security_dependents_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_dependents_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_dependents_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_disability_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_disability_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_base": frozenset(
        {"check_data_year_only_projected()", "check_switch_off_inputs()"}
    ),
    "social_security_retirement_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_retirement_data_year_pia": frozenset(
        {"project_reported_retirement()"}
    ),
    "social_security_retirement_grown": frozenset({"grow_from_data_year()"}),
    "social_security_retirement_grown_from_data_year": frozenset(
        {"projection_basis()"}
    ),
    "social_security_retirement_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_retirement_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_projected": frozenset(
        {"project_reported_retirement()"}
    ),
    "social_security_retirement_projected_from_data_year": frozenset(
        {"projection_basis()"}
    ),
    "social_security_survivors_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_survivors_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_survivors_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "ss_calculated_aime_lower": frozenset({"calculator_output()"}),
    "ss_calculated_aime_upper": frozenset({"calculator_output()"}),
    "ss_calculated_annual_entitlement": frozenset({"calculator_output()"}),
    "ss_calculated_annual_payment": frozenset({"calculator_output()"}),
    "ss_calculated_benefit": frozenset({"calculator_output()"}),
    "ss_calculated_deferred_earnings_test_payment": frozenset({"calculator_output()"}),
    "ss_calculated_earnings_test_reduction": frozenset({"calculator_output()"}),
    "ss_calculated_eligibility_pia": frozenset({"calculator_output()"}),
    "ss_calculated_history_aime": frozenset({"calculator_output()"}),
    "ss_calculated_history_aime_plus": frozenset({"calculator_output()"}),
    "ss_calculated_history_conventional_pia": frozenset({"calculator_output()"}),
    "ss_calculated_history_ledger": frozenset({"calculator_output()"}),
    "ss_calculated_history_mini_pia": frozenset({"calculator_output()"}),
    "ss_calculated_payment": frozenset({"calculator_output()"}),
    "ss_calculated_pia_lower": frozenset({"calculator_output()"}),
    "ss_calculated_pia_upper": frozenset({"calculator_output()"}),
    "ss_calculated_retirement": frozenset({"calculator_output()"}),
    "ss_calculated_survivors": frozenset({"calculator_output()"}),
}

#: Parent links (policyengine-us _parent_links.py) resolve parent_1_id and
#: parent_2_id among the person's household (or tax unit) members only, so
#: np.bincount counts co-residents; SSI deeming pools and Wisconsin CTS units
#: are keyed by co-resident rows.
_PARENT_LINK_FORMULAS: dict[str, frozenset[str]] = {
    "ak_atap_assistance_unit_size": frozenset(
        {"linked_child_count()", "unlinked_parent()"}
    ),
    "ca_capi_countable_income": frozenset({"ssi_parental_deemed_income()"}),
    "chip_household_size": frozenset({"expected_children_from_other_members()"}),
    "co_state_supplement_deemed_income": frozenset({"unlinked_parent()"}),
    "ga_caps_is_parent": frozenset({"is_parent_of_any()"}),
    "ga_tanf_income_eligible": frozenset({"ga_tanf_allocation()"}),
    "ga_tanf_ineligible_member_allocation": frozenset({"ga_tanf_allocation()"}),
    "ga_tanf_is_deprivation_excluded": frozenset({"is_parent_of()"}),
    "ga_tanf_is_deprived_child": frozenset({"child_parents()"}),
    "ga_tanf_lives_with_both_parents": frozenset({"child_parents()"}),
    "ga_tanf_responsibility_budget_balance": frozenset({"is_parent_of()"}),
    "ia_ssa_income_deemed_from_parents": frozenset(
        {"_ssi_parental_resource_pool()", "np.bincount("}
    ),
    "ia_ssa_resources_deemed_from_parents": frozenset(
        {"_ssi_parental_resource_pool()", "np.bincount("}
    ),
    "income_driven_repayment_dependent_family_size": frozenset(
        {"linked_child_count()"}
    ),
    "is_medically_needy_for_medicaid": frozenset({"_va_parental_resources()"}),
    "is_optional_senior_or_disabled_asset_eligible": frozenset(
        {"_ssi_parental_resource_pool()", "np.isin(", "unlinked_parent()"}
    ),
    "is_parent": frozenset({"linked_child_count()"}),
    "is_ssi_ineligible_parent": frozenset({"_ssi_ineligible_parent()"}),
    "ma_ui_dependent_allowance": frozenset({"np.bincount("}),
    "medicaid_ltss_financial_pathway": frozenset({"linked_child_count()", "np.isin("}),
    "medicaid_medically_needy_ssi_countable_income_monthly": frozenset(
        {"ssi_parental_deemed_income()"}
    ),
    "medicaid_optional_senior_or_disabled_unearned_income_deemed_from_ineligible_parent_monthly": frozenset(
        {
            "medicaid_parental_deeming_parents()",
            "ssi_parental_child_allocation_total()",
            "va_deeming_child_count()",
            "va_deeming_parent_rows()",
        }
    ),
    "medicaid_parental_medical_expense_share": frozenset(
        {
            "medicaid_parental_deeming_parents()",
            "np.bincount(",
            "va_deeming_parent_rows()",
        }
    ),
    "medicaid_tax_dependent_exception_living_with_both_parents": frozenset(
        {"unlinked_parent()"}
    ),
    "meets_medicaid_adult_group_child_coverage_requirement": frozenset(
        {"linked_child_count()"}
    ),
    "mo_tanf_is_parent_of_dependent_child": frozenset({"np.bincount("}),
    "mt_liheap_categorical_eligibility": frozenset(
        {"_parents()", "application_months()"}
    ),
    "nh_ssp_resources_deemed_from_parents": frozenset(
        {"_ssi_parental_resource_pool()"}
    ),
    "nh_ssp_unearned_income_deemed_from_ineligible_parent": frozenset(
        {"ssi_parental_deemed_income()"}
    ),
    "ok_ssp_unearned_income_deemed_from_ineligible_parent": frozenset(
        {"ssi_parental_deemed_income()"}
    ),
    "shares_childcare_bill": frozenset({"linked_child_count()"}),
    "ssi_resources_deemed_from_ineligible_parent": frozenset(
        {"_ssi_parental_resource_pool()", "np.bincount("}
    ),
    "ssi_spousal_deeming_child_allocations": frozenset({"unlinked_parent()"}),
    "ssi_unearned_income_deemed_from_ineligible_parent_monthly": frozenset(
        {"ssi_parental_deemed_income()"}
    ),
    "tx_ccs_countable_income": frozenset({"ccs_teen_family_parents()"}),
    "tx_ccs_family_member": frozenset({"ccs_teen_family_parents()", "np.bincount("}),
    "tx_ccs_teen_parent_applicant": frozenset({"np.bincount("}),
    "tx_ccs_work_requirement_eligible": frozenset({"ccs_teen_family_parents()"}),
    "va_medicaid_parent_eligible": frozenset({"is_parent_of_any()"}),
    "wi_cts": frozenset({"cts_filing_unit()", "cts_financial_test()"}),
    "wi_cts_buening_member": frozenset({"cts_filing_unit()"}),
    "wi_cts_caretaker_children": frozenset({"np.bincount("}),
    "wi_cts_sfu_member": frozenset({"cts_filing_unit()"}),
    "wi_works_custodial_parent": frozenset({"np.bincount("}),
}

#: Formulas policyengine-us 2.239.23 added or rewrote that answer each record
#: from its own dates, wages and amounts: they loop over the distinct dates or
#: months among the records and fill each record from its own, count a wage
#: record's bad rows for an error message, or test an income against the unit's
#: own standard. None combines different households.
_OWN_RECORD_FORMULAS: dict[str, frozenset[str]] = {
    "ak_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "az_ui_max_weeks": frozenset({"np.unique("}),
    "co_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "de_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "fl_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "hi_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "il_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "is_medicaid_ltss_income_eligible": frozenset({"np.unique("}),
    "ks_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "la_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "ma_ui_weekly_benefit_amount": frozenset({"ma_ui_claim_dates()"}),
    "mn_ui_monetarily_eligible": frozenset(
        {"benefit_account_amounts()", "ui_wage_record_fits()"}
    ),
    "mn_ui_weekly_benefit_amount": frozenset({"benefit_account_amounts()"}),
    "mt_liheap_benefit_income": frozenset({"application_months()"}),
    "mt_liheap_eligible": frozenset({"application_months()"}),
    "mt_liheap_income_limit": frozenset({"application_months()", "fpg()"}),
    "mt_liheap_multiplier": frozenset({"application_months()", "fpg()", "np.isin("}),
    "mt_liheap_receives_ssi": frozenset({"application_months()"}),
    "ri_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "tx_ui_monetarily_eligible": frozenset({"ui_wage_record_fits()"}),
    "va_ui_max_weeks": frozenset({"np.unique("}),
    "va_ui_weekly_benefit_amount": frozenset({"np.unique("}),
    "wa_birth_to_three_eceap_income_eligible": frozenset({"eceap_income_and_basis()"}),
    "wa_eceap_income_eligible": frozenset({"eceap_income_and_basis()"}),
    "wa_eceap_risk_factor_eligible": frozenset({"eceap_income_and_basis()"}),
    "wy_ui_monetarily_eligible": frozenset(
        {"read_at_benefit_year_start()", "ui_wage_record_fits()"}
    ),
    "wy_ui_weekly_benefit_amount": frozenset({"read_at_benefit_year_start()"}),
}

#: Sales-tax rates by locality: group sums over the packaged rate schedule, not
#: over records, and the lookup of each household's own place in it.
_PACKAGE_DATA_FORMULAS: dict[str, frozenset[str]] = {
    "combined_sales_tax_rate": frozenset(
        {"locality_sales_tax_rates()", "sales_tax_location()"}
    ),
    "local_sales_tax_rate": frozenset({"state_general_sales_tax_rates()"}),
    "local_sales_tax_table": frozenset({"np.isin(", "sales_tax_location()"}),
}

#: Same-period reads: whether the period asked holds a supplied input
#: (has_input_for_period; annual_input for the year holding the month asked),
#: branch bookkeeping that drops calculated arrays and sets overrides at the
#: period asked, and reads of supplied inputs at that period. The LTSS income
#: helpers added on policyengine-us 2.180.7 (microcosm#1985) check inputs at
#: the month asked or the year holding it, and read them there. The entries
#: added on policyengine-us 2.239.23 do the same. Those added on 2.247.2 ask
#: whether the year holding the month asked has an entered child care charge,
#: read a student's earnings in the month asked, or clear a finished branch.
#: On 2.239.23 the new holder
#: lookups inside long-term care were not each read; no formula outside
#: long-term care reads these.
_SAME_PERIOD_READ_FORMULAS: dict[str, frozenset[str]] = {
    "aca_ptc_slcsp": frozenset(
        {"benchmark_premium()", "coverage_family_tier_enrollees()"}
    ),
    "aca_ptc_slcsp_family_tier_category": frozenset({"coverage_family_tier_members()"}),
    "aca_ptc_slcsp_family_tier_multiplier": frozenset(
        {"coverage_family_tier_members()"}
    ),
    "al_federal_income_tax_deduction": frozenset(
        {"drop_recomputed_values()", "get_branch_for_period()"}
    ),
    "ca_capi_countable_for_snap": frozenset({"has_input_for_period()"}),
    "ca_capi_countable_income": frozenset(
        {"annual_input()", "ssi_parental_deemed_income()"}
    ),
    "ca_wdp_income_eligible": frozenset({"ca_wdp_annual_spousal_deeming_applies()"}),
    "ca_wdp_ssi_ssp_income_eligible": frozenset(
        {"ca_wdp_annual_spousal_deeming_applies()"}
    ),
    "capital_gains_behavioral_response": frozenset(
        {"get_behavioral_response_measurements()"}
    ),
    "charitable_deduction_for_non_itemizers": frozenset(
        {"non_itemizer_charitable_deduction()"}
    ),
    "childcare_expenses": frozenset({"get_childcare_bill()"}),
    "co_adult_financial_medicaid_enrolled": frozenset({"temporary_override_branch()"}),
    "co_charitable_contribution_subtraction_eligible": frozenset({"get_holder("}),
    "combined_sales_tax_rate": frozenset({"sales_tax_location()"}),
    "de_income_tax_if_claiming_non_refundable_eitc": frozenset(
        {"get_override_branch()"}
    ),
    "de_income_tax_if_claiming_refundable_eitc": frozenset({"get_override_branch()"}),
    "dependent_traditional_ira_deduction": frozenset(
        {"traditional_ira_contributions_without_spousal_rule()"}
    ),
    "early_head_start": frozenset(
        {"has_input_or_carry_over()", "head_start_share_of_year()"}
    ),
    "employer_medicare_tax_income_tax_revenue": frozenset({"released()"}),
    "employer_ss_tax_income_tax_revenue": frozenset({"released()"}),
    "federal_marginal_tax_rate": frozenset({"compute_component_mtr()"}),
    "fica_marginal_tax_rate": frozenset({"compute_component_mtr()"}),
    "free_school_meals": frozenset({"school_meal_annual_daily_rate()"}),
    "ga_caps_child_payment": frozenset({"has_input_for_period()"}),
    "ga_caps_family_fee": frozenset({"annual_countable_income_cents()"}),
    "ga_tanf_gross_earned_income": frozenset({"has_input_for_period()"}),
    "ga_tanf_immigration_status_eligible_person": frozenset({"has_input_for_period()"}),
    "ga_tanf_is_deprived_child": frozenset({"_recent_earnings()"}),
    "head_start": frozenset({"head_start_share_of_year()"}),
    "head_start_qualifying_months": frozenset({"has_input_for_period()"}),
    "hi_ccap": frozenset({"has_input_for_period()"}),
    "hi_deductions": frozenset({"non_itemizer_charitable_deduction()"}),
    "hi_income_tax_if_claiming_claim_of_right_credit": frozenset(
        {"get_override_branch()"}
    ),
    "hi_income_tax_if_claiming_claim_of_right_deduction": frozenset(
        {"get_override_branch()"}
    ),
    "hi_itemizes": frozenset({"non_itemizer_charitable_deduction()"}),
    "household_child_care_subsidies": frozenset({"get_childcare_bill()"}),
    "ia_medicaid_ltss_mait_invalid": frozenset(
        {
            "annualized_ltss_unearned_source()",
            "get_holder(",
            "sources_added_to_entered_ssi_unearned_income()",
        }
    ),
    "id_deductions": frozenset({"id_non_itemizer_charitable_deduction()"}),
    "id_health_insurance_premiums_medical_deduction": frozenset(
        {"has_input_for_period()"}
    ),
    "id_income_tax_if_receiving_aged_or_disabled_credit": frozenset(
        {"get_override_branch()"}
    ),
    "id_income_tax_if_receiving_aged_or_disabled_deduction": frozenset(
        {"get_override_branch()"}
    ),
    "id_itemized_deductions": frozenset({"has_input_for_period()"}),
    "id_itemizes": frozenset({"id_non_itemizer_charitable_deduction()"}),
    "il_aabd_countable_for_snap": frozenset({"has_input_for_period()"}),
    "il_aabd_utility_allowance": frozenset({"has_input_for_period()"}),
    "il_smib_categorical_eligible": frozenset({"full_benefit_medicaid_enrolled()"}),
    "il_smib_eligible": frozenset({"_smib_msp_eligible()"}),
    "income_elasticity_lsr": frozenset({"calculate_income_lsr_effect()"}),
    "income_tax_if_claiming_claim_of_right_credit": frozenset(
        {"get_override_branch()"}
    ),
    "income_tax_if_claiming_claim_of_right_deduction": frozenset(
        {"get_override_branch()"}
    ),
    "income_tax_with_pre_1993_social_security": frozenset(
        {"income_tax_with_social_security_override()"}
    ),
    "income_tax_without_social_security": frozenset(
        {"income_tax_with_social_security_override()"}
    ),
    "ira_contribution_limit": frozenset({"supplied_ira_contributions()"}),
    "ira_contribution_scale": frozenset({"supplied_ira_contributions()"}),
    "is_aca_filer": frozenset({"has_input_for_period()"}),
    "is_aca_marketplace_enrollee": frozenset({"has_input_for_period()"}),
    "is_medically_needy_for_medicaid": frozenset(
        {"_va_parental_resources()", "annual_input()", "monthly_input()"}
    ),
    "is_ssi_ineligible_parent": frozenset({"_ssi_ineligible_parent()"}),
    "is_ssi_spousal_deeming_applies_monthly": frozenset({"annual_input()"}),
    "is_tax_unit_head": frozenset({"head_or_spouse_candidates()"}),
    "is_tax_unit_spouse": frozenset({"head_or_spouse_candidates()"}),
    "itemized_deduction_value_cap_tax": frozenset({"get_override_branch()"}),
    "itemized_medical_expenses_applied_exclusion": frozenset(
        {"has_input_for_period()"}
    ),
    "itemized_medical_expenses_long_term_care_premiums": frozenset(
        {"has_input_for_period()"}
    ),
    "labor_supply_behavioral_response": frozenset(
        {
            "calculate_income_lsr_effect()",
            "calculate_substitution_lsr_effect()",
            "get_behavioral_response_measurements()",
        }
    ),
    "lcbp_family_tier_category": frozenset({"marketplace_family_tier_members()"}),
    "lcbp_family_tier_multiplier": frozenset({"marketplace_family_tier_members()"}),
    "local_sales_tax_table": frozenset({"sales_tax_location()"}),
    "ma_eaedc_dependent_care_deduction_person": frozenset(
        {"get_minors_childcare_charge()"}
    ),
    "ma_tafdc_dependent_care_deduction_person": frozenset(
        {"get_minors_childcare_charge()"}
    ),
    "marginal_tax_rate": frozenset({"marginal_earnings_change()"}),
    "marginal_tax_rate_including_health_benefits": frozenset(
        {"marginal_earnings_change()"}
    ),
    "marginal_tax_rate_on_capital_gains": frozenset(
        {"has_input()", "perturbed_branch()"}
    ),
    "md_ccs": frozenset(
        {"annual_copay_limit()", "has_input_for_period()", "reported_amount()"}
    ),
    "md_ccs_countable_income": frozenset({"annual_countable_income()"}),
    "md_ccs_income_eligible": frozenset(
        {"annual_assessment()", "has_input_for_period()", "reported_amount()"}
    ),
    "md_ccs_weekly_copay": frozenset({"annual_copay_limit()"}),
    "medicaid_cost_group": frozenset(
        {"_receives_disability_benefits()", "_reports_ssi()", "_supplied_bool_input()"}
    ),
    "medicaid_enrolled_for_ssi_state_supplement": frozenset(
        {"get_array(", "get_holder(", "temporary_override_branch()"}
    ),
    "medicaid_ltss_assistance_unit_size": frozenset(
        {"_compute_ltss_assistance_unit_size()"}
    ),
    "medicaid_ltss_couple_countable_income": frozenset(
        {
            "annualized_ltss_unearned_source()",
            "get_array(",
            "get_holder(",
            "ltss_is_hospital_inpatient_at()",
            "sources_added_to_entered_ssi_unearned_income()",
        }
    ),
    "medicaid_ltss_dividend_income": frozenset(
        {
            "entered_ssi_unearned_income_mask()",
            "get_holder(",
            "ltss_reported_unearned_income()",
            "sources_added_to_entered_ssi_unearned_income()",
        }
    ),
    "medicaid_ltss_gross_earned_income": frozenset({"get_array(", "get_holder("}),
    "medicaid_ltss_interest_income": frozenset(
        {
            "entered_ssi_unearned_income_mask()",
            "get_holder(",
            "ltss_reported_unearned_income()",
            "sources_added_to_entered_ssi_unearned_income()",
        }
    ),
    "medicaid_ltss_qit_adjusted_earned_income": frozenset(
        {"get_holder(", "ltss_is_hospital_inpatient_at()"}
    ),
    "medicaid_ltss_qit_adjusted_needs_based_income": frozenset(
        {"get_holder(", "ltss_is_hospital_inpatient_at()"}
    ),
    "medicaid_ltss_qit_adjusted_unearned_income": frozenset(
        {"get_holder(", "ltss_is_hospital_inpatient_at()"}
    ),
    "medicaid_medically_needy_ssi_countable_income_monthly": frozenset(
        {
            "annual_input()",
            "medicaid_senior_or_disabled_marital_unearned_income()",
            "monthly_input()",
            "ssi_parental_deemed_income()",
        }
    ),
    "medicaid_medically_needy_uses_couple_standard": frozenset(
        {"uses_couple_standard()"}
    ),
    "medicaid_optional_senior_or_disabled_countable_income_monthly": frozenset(
        {"annual_input()", "medicaid_senior_or_disabled_marital_unearned_income()"}
    ),
    "medicaid_optional_senior_or_disabled_income_deemed_from_ineligible_spouse_monthly": frozenset(
        {"annual_input()"}
    ),
    "medicaid_optional_senior_or_disabled_unearned_income_deemed_from_ineligible_parent_monthly": frozenset(
        {
            "annual_input()",
            "medicaid_parental_deeming_parents()",
            "ssi_child_allocation()",
            "ssi_earned_in_month()",
            "ssi_student_exclusion()",
        }
    ),
    "medicaid_optional_senior_or_disabled_uses_couple_standard": frozenset(
        {"uses_couple_standard()"}
    ),
    "medicaid_parental_medical_expense_share": frozenset(
        {"medicaid_parental_deeming_parents()"}
    ),
    "meets_medicaid_adult_group_child_coverage_requirement": frozenset(
        {"temporary_override_branch()"}
    ),
    "mo_ccs": frozenset({"get_holder("}),
    "mo_tanf_if_non_parent_caretaker_excluded": frozenset(
        {"temporary_override_branch()"}
    ),
    "mo_tanf_if_non_parent_caretaker_included": frozenset(
        {"temporary_override_branch()"}
    ),
    "ms_ccpp_countable_income": frozenset({"sum_monthly_income()"}),
    "mt_agi_indiv": frozenset({"mt_subtractions_for_separate_return()"}),
    "mt_medical_expense_deduction_joint": frozenset({"has_input_for_period()"}),
    "mt_tanf_immigration_status_eligible_person": frozenset({"_reported_duration()"}),
    "mt_taxable_social_security": frozenset({"mt_subtractions_for_separate_return()"}),
    "mt_taxable_social_security_joint": frozenset({"has_input_for_period()"}),
    "mt_us_govt_interest_subtraction": frozenset({"has_input_for_period()"}),
    "nd_renters_refund_income": frozenset({"has_input_for_period()"}),
    "ne_child_care_subsidy": frozenset({"has_input_for_period()"}),
    "nh_ssp_unearned_income_deemed_from_ineligible_parent": frozenset(
        {"annual_input()", "ssi_child_allocation()", "ssi_parental_deemed_income()"}
    ),
    "nj_medical_expense_deduction": frozenset({"has_input_for_period()"}),
    "nm_medical_expense_exemption": frozenset({"has_input_for_period()"}),
    "nm_puente_health_benchmark_premium": frozenset({"benchmark_premium()"}),
    "ny_ctc_pre_2024": frozenset(
        {
            "drop_recomputed_values()",
            "get_branch_for_period()",
            "get_ny_recomputed_branch()",
        }
    ),
    "ny_ctc_pre_2024_eligible": frozenset(
        {"drop_recomputed_values()", "get_branch_for_period()"}
    ),
    "ny_eitc": frozenset({"get_ny_recomputed_branch()", "ny_pre_arpa_federal_eitc()"}),
    "ny_itemizes": frozenset({"ny_itemization_branch()"}),
    "nyc_eitc": frozenset({"get_ny_recomputed_branch()", "ny_pre_arpa_federal_eitc()"}),
    "oh_employer_subsidized_health_plan_eligible": frozenset(
        {"has_input_for_period()"}
    ),
    "ok_medicaid_ltss_income_trust_invalid": frozenset(
        {
            "annualized_ltss_unearned_source()",
            "entered_ssi_unearned_income_mask()",
            "get_array(",
            "get_holder(",
            "sources_added_to_entered_ssi_unearned_income()",
        }
    ),
    "ok_ssp_spouse_child_allocation": frozenset(
        {"ok_ssp_receives_public_assistance()"}
    ),
    "ok_ssp_unearned_income_deemed_from_ineligible_parent": frozenset(
        {
            "annual_input()",
            "monthly_input()",
            "ok_ssp_receives_public_assistance()",
            "ssi_child_allocation()",
            "ssi_parental_deemed_income()",
        }
    ),
    "ok_tanf_dependent_care_deduction": frozenset({"get_minors_childcare_charge()"}),
    "or_itemized_deductions": frozenset(
        {"charitable_deduction_eligible_members()", "get_holder("}
    ),
    "owners_draw_active_income": frozenset({"_draw()"}),
    "owners_draw_credited_earnings": frozenset({"_draw()"}),
    "owners_draw_gross": frozenset({"_draw()"}),
    "owners_draw_hi_tax": frozenset({"_draw()"}),
    "owners_draw_net_earnings": frozenset({"_draw()"}),
    "owners_draw_net_earnings_factor": frozenset({"_draw()"}),
    "owners_draw_niit_exclusion": frozenset({"_draw()"}),
    "owners_draw_oasdi_base": frozenset({"_draw()"}),
    "owners_draw_oasdi_room": frozenset({"_draw()"}),
    "owners_draw_oasdi_tax": frozenset({"_draw()"}),
    "owners_draw_planned_gross": frozenset({"_draw()"}),
    "pa_529_plan_deduction": frozenset({"has_input_for_period()"}),
    "pa_529_plan_deduction_person": frozenset({"has_input_for_period()"}),
    "pa_separate_incomes_available": frozenset({"has_input_for_period()"}),
    "pa_tax_forgiveness_eligible_share": frozenset({"has_input_for_period()"}),
    "part_d_lis_automatic_enrollment": frozenset(
        {"full_benefit_medicaid_enrolled()", "reported_msp_participation()"}
    ),
    "part_d_lis_deemed_eligible": frozenset({"monthly_input()"}),
    "receives_tanf": frozenset({"receives_tanf()"}),
    "reduced_price_school_meals": frozenset({"has_input_for_period()"}),
    "relative_capital_gains_mtr_change": frozenset(
        {"get_behavioral_response_measurements()"}
    ),
    "relative_income_change": frozenset({"get_behavioral_response_measurements()"}),
    "relative_wage_change": frozenset({"get_behavioral_response_measurements()"}),
    "ri_retirement_income_subtraction": frozenset({"retirement_birth_year()"}),
    "ri_retirement_income_subtraction_eligible": frozenset({"retirement_birth_year()"}),
    "sc_tanf_other_real_estate_equity": frozenset(
        {"_sc_tanf_other_real_estate_equity_f64()"}
    ),
    "sc_tanf_other_real_estate_equity_override": frozenset(
        {"_validate_override_input_periods()"}
    ),
    "sc_tanf_resources_eligible": frozenset({"_sc_tanf_resources_eligible()"}),
    "school_meal_categorical_eligibility_months": frozenset({"has_input_for_period()"}),
    "school_meal_daily_subsidy": frozenset({"school_meal_annual_daily_rate()"}),
    "self_employed_health_insurance_employer_plan_eligible": frozenset(
        {"has_input_for_period()"}
    ),
    "slcsp_age_0": frozenset({"county_benchmark()"}),
    "slcsp_age_curve_amount_person_uncapped": frozenset({"has_input_for_period()"}),
    "slcsp_family_tier_category": frozenset({"marketplace_family_tier_members()"}),
    "slcsp_family_tier_multiplier": frozenset({"marketplace_family_tier_members()"}),
    "snap_dependent_care_deduction": frozenset({"get_minors_childcare_charge()"}),
    "snap_reported_unit_cash_assistance": frozenset({"has_input_for_period()"}),
    "ssi_blind_or_disabled_working_student_exclusion_monthly": frozenset(
        {"annual_input()", "ssi_earned_in_month()", "ssi_student_exclusion()"}
    ),
    "ssi_countable_income_monthly": frozenset({"annual_input()"}),
    "ssi_earned_income_deemed_from_ineligible_spouse_monthly": frozenset(
        {"annual_input()", "ssi_student_exclusion()"}
    ),
    "ssi_in_kind_support_and_maintenance_monthly": frozenset({"annual_input()"}),
    "ssi_income_deemed_from_ineligible_spouse_monthly": frozenset({"annual_input()"}),
    "ssi_ineligible_child_allocation_monthly": frozenset({"ssi_child_allocation()"}),
    "ssi_ineligible_parent_allocation": frozenset(
        {"_ssi_ineligible_parent_allocation()"}
    ),
    "ssi_pmv_amount_monthly": frozenset({"annual_input()"}),
    "ssi_student_earned_income": frozenset({"ssi_earned_in_month()"}),
    "ssi_unearned_income_deemed_from_ineligible_parent_monthly": frozenset(
        {"annual_input()", "ssi_parental_deemed_income()"}
    ),
    "ssi_unearned_income_deemed_from_ineligible_spouse_monthly": frozenset(
        {"annual_input()"}
    ),
    "state_marginal_tax_rate": frozenset({"compute_component_mtr()"}),
    "substitution_elasticity_lsr": frozenset({"calculate_substitution_lsr_effect()"}),
    "tax_liability_if_itemizing": frozenset({"get_itemization_branch()"}),
    "tax_liability_if_not_itemizing": frozenset({"get_itemization_branch()"}),
    "tax_unit_itemizes": frozenset({"get_itemization_branch()"}),
    "tx_ccs": frozenset({"_annual_charges()", "_blended_prices()"}),
    "tx_ccs_countable_income": frozenset({"is_household_child()"}),
    "tx_ccs_family_member": frozenset({"ccs_head_or_spouse()"}),
    "tx_ccs_work_requirement_eligible": frozenset(
        {"ccs_head_or_spouse()", "has_input_for_period()"}
    ),
    "tx_fpp_dependent_care_deduction": frozenset({"get_minors_childcare_charge()"}),
    "va_claims_eitc_or_low_income_credit": frozenset({"temporary_override_branch()"}),
    "va_income_tax_if_claiming_non_refundable_eitc": frozenset(
        {"get_override_branch()"}
    ),
    "va_income_tax_if_claiming_refundable_eitc": frozenset({"get_override_branch()"}),
    "va_medicaid_parent_eligible": frozenset(
        {"annual_input()", "temporary_override_branch()"}
    ),
    "vt_ccfap_child_bill": frozenset(
        {"itemizes_childcare_charges()", "reports_childcare_charge()"}
    ),
    "vt_ccfap_child_rate": frozenset({"reports_childcare_charge()"}),
    "vt_ccfap_has_care_schedule": frozenset({"has_input_for_period()"}),
    "vt_ccfap_payment_above_bill": frozenset(
        {"itemizes_childcare_charges()", "reports_childcare_charge()"}
    ),
    "wa_sfa_eligible": frozenset(
        {"_wa_cash_income_eligible()", "has_input_for_period()"}
    ),
    "wa_tanf_income_eligible": frozenset({"_wa_cash_income_eligible()"}),
    "wa_tanf_student_earnings_exempt": frozenset({"has_input_for_period()"}),
    "wi_cts_dependent_care_deduction": frozenset({"get_minors_childcare_charge()"}),
    "wi_itemized_deduction_credit_excess_mortgage_interest": frozenset({"get_holder("}),
    "wi_itemized_deduction_credit_medical_expense_deduction": frozenset(
        {"has_input_for_period()"}
    ),
    "wy_power_resources_eligible": frozenset(
        {"countable_real_estate_equity()", "has_input_for_period()"}
    ),
}

#: Social Security reported and calculator helpers: same-period input checks.
#: The calculator may also check a supplied ss_calculator_* record for the
#: next payment year; no Microcosm frame stores one. The retirement projection
#: reads the year asked and the data years before it.
_SOCIAL_SECURITY_PERIOD_FORMULAS: dict[str, frozenset[str]] = {
    "social_security_dependents_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_dependents_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_dependents_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_dependents_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_disability_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_disability_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_disability_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_base": frozenset(
        {"check_switch_off_inputs()", "stores_data_year_input()"}
    ),
    "social_security_retirement_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_retirement_data_year_pia": frozenset(
        {"project_reported_retirement()"}
    ),
    "social_security_retirement_grown": frozenset({"grow_from_data_year()"}),
    "social_security_retirement_grown_from_data_year": frozenset(
        {"projection_basis()"}
    ),
    "social_security_retirement_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_retirement_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_retirement_projected": frozenset(
        {"project_reported_retirement()"}
    ),
    "social_security_retirement_projected_from_data_year": frozenset(
        {"projection_basis()"}
    ),
    "social_security_survivors_cola_means_test_withheld": frozenset(
        {"component_withholding()"}
    ),
    "social_security_survivors_inferred_aime": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_inferred_aime_lower_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_inferred_aime_upper_bound": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_joint_cola_factor": frozenset(
        {"reported_joint_cola_factor()"}
    ),
    "social_security_survivors_pia_ratio_claiming_adjustment": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_eligibility_year": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_factor": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_measurement_uncertainty": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_missing_claim_age": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_own_record_retired_worker": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_pre_1983": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_proxy": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "social_security_survivors_pia_ratio_unmodeled": frozenset(
        {"reported_pia_ratio_output()"}
    ),
    "ss_calculated_aime_lower": frozenset({"calculator_output()"}),
    "ss_calculated_aime_upper": frozenset({"calculator_output()"}),
    "ss_calculated_annual_entitlement": frozenset({"calculator_output()"}),
    "ss_calculated_annual_payment": frozenset({"calculator_output()"}),
    "ss_calculated_benefit": frozenset({"calculator_output()"}),
    "ss_calculated_deferred_earnings_test_payment": frozenset({"calculator_output()"}),
    "ss_calculated_earnings_test_reduction": frozenset({"calculator_output()"}),
    "ss_calculated_eligibility_pia": frozenset({"calculator_output()"}),
    "ss_calculated_history_aime": frozenset({"calculator_output()"}),
    "ss_calculated_history_aime_plus": frozenset({"calculator_output()"}),
    "ss_calculated_history_conventional_pia": frozenset({"calculator_output()"}),
    "ss_calculated_history_ledger": frozenset({"calculator_output()"}),
    "ss_calculated_history_mini_pia": frozenset({"calculator_output()"}),
    "ss_calculated_payment": frozenset({"calculator_output()"}),
    "ss_calculated_pia_lower": frozenset({"calculator_output()"}),
    "ss_calculated_pia_upper": frozenset({"calculator_output()"}),
    "ss_calculated_retirement": frozenset({"calculator_output()"}),
    "ss_calculated_survivors": frozenset({"calculator_output()"}),
}

__all__ = [name for name in globals() if not name.startswith("__")]
