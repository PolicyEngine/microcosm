"""The UK national register on the graph's national problem route.

The in-process calibration stage retired with the national release role's
move onto the graph; these tests exercise the same route as a library:
``encode_uk_national_problem`` (materialise, compile, bind the doctrine),
the shared solve under the bindings, and ``national_calibration_manifest``
(the seam's evidence block).
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from importlib import resources as importlib_resources
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from microcosm.build.ledger_targets import LedgerTargetReference
from microcosm.build.uk_runtime import (
    UK_LOSS_FAMILIES,
    UK_LOSS_FAMILY_SIZE_POWER,
    UK_NATIONAL_L0_LAMBDA,
    UK_NATIONAL_LEARNING_RATE,
    UK_NATIONAL_MASS_RULE,
    UK_NATIONAL_MAX_WEIGHT_RATIO,
    UK_NATIONAL_SEED,
    UK_NATIONAL_SOLVE_DOCTRINE,
    UK_NATIONAL_SOLVE_EPOCHS,
    UK_NATIONAL_TARGET_LOSS_CAP,
    UK_NATIONAL_TARGET_WEIGHT_RULE,
    UKNationalSolveDoctrine,
    uk_doctrine_with_overrides,
    uk_loss_families,
    uk_national_target_loss_weights,
)
from microcosm.build.uk_runtime.graph_national import (
    encode_uk_national_problem,
    materialize_uk_national_rows,
    national_calibration_manifest,
)
from microcosm.build.uk_runtime.ledger_targets import (
    _uk_contract_targets,
)
from microcosm.build.uk_runtime.national_calibration import (
    national_calibration_mass_reason,
)
from microcosm.build.uk_runtime.national_frame import (
    validate_uk_national_frame,
    write_uk_national_frame,
)
from microcosm.calibrate import TargetRegistry, TargetSpec, calibrate
from microcosm.calibrate.artifacts import decode_problem
from microcosm.frame import EntitySchema, Frame, MassChange, WeightKind, Weights


def _uc_reference(**overrides) -> LedgerTargetReference:
    values = {
        "name": "dwp.uc.households",
        "ledger_selector": {
            "source_name": "dwp",
            "source_concept": "dwp.uc_benefit_units",
            "geography_level": "country",
        },
        "entity": "benunit",
        "measure": "dwp/uc/households",
        "family": "dwp_uc",
        "period": 2025,
        "metadata": {"contract_target_id": "dwp.uc.households"},
    }
    values.update(overrides)
    return LedgerTargetReference(**values)


def _fact(
    *,
    concept: str = "dwp.uc_benefit_units",
    source_name: str = "dwp",
    value: float = 30.0,
) -> dict:
    return {
        "label": "Test Universal Credit fact",
        "aggregate_fact_key": "ledger.aggregate_fact.v2:uc-fixture",
        "aggregation": {"method": "sum"},
        "assertion": "observation",
        "entity": {"name": "person"},
        "geography": {
            "level": "country",
            "id": "K02000001",
            "name": "United Kingdom",
        },
        "observed_measure": {
            "source_name": source_name,
            "source_concept": concept,
            "source_measure_id": "total_units",
            "unit": "count",
        },
        "period": {"type": "month", "value": "2025-12"},
        "value": value,
    }


def _registry(*, value: float = 30.0) -> TargetRegistry:
    return TargetRegistry(
        [
            TargetSpec(
                name="dwp.uc.households",
                entity="benunit",
                measure="dwp/uc/households",
                value=value,
                source="test",
                family="dwp_universal_credit",
                metadata={"contract_target_id": "dwp.uc.households"},
            )
        ],
        country="uk",
    )


def _frame() -> Frame:
    ids = np.arange(4, dtype="int64")
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": ids,
                    "person_benunit_id": ids,
                    "person_household_id": ids,
                }
            ),
            "benunit": pd.DataFrame(
                {"benunit_id": ids, "universal_credit": [1.0, 1.0, 0.0, 0.0]}
            ),
            "household": pd.DataFrame({"household_id": ids, "region": "LONDON"}),
        },
        EntitySchema(group_entities=("benunit", "household")),
        {"household": Weights(np.full(4, 10.0), WeightKind.DESIGN)},
        metadata={"time_period": "2023"},
    )


def _frame_without_uc_column() -> Frame:
    frame = _frame()
    return Frame(
        {
            "person": frame.table("person"),
            "benunit": frame.table("benunit").drop(columns=["universal_credit"]),
            "household": frame.table("household"),
        },
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


class StubMeasureResolver:
    contract_targets = {
        "dwp.uc.households": {
            "bindings": {
                "policyengine": {
                    "from_entity": "benunit",
                    "value_variable": "universal_credit",
                }
            }
        }
    }

    def __init__(self):
        self.calls = []

    def knows(self, entity, variable):
        return (entity, variable) == ("benunit", "universal_credit")

    def compute(self, entity, variable):
        self.calls.append((entity, variable))
        return np.array([1.0, 1.0, 0.0, 0.0]), "stub_uc"

    def receipt(self):
        return {"provider": "stub_uc"}


class StubCrosstabResolver:
    """Supply separate prepared benefit-unit flags and affected-child counts.

    The national stage must inject both measurements temporarily, materialize
    the target count, then remove the scratch inputs from the returned frame.
    """

    contract_targets = None
    measures = {
        "uc_tcl_affected_benunit_proxy": np.array([True, False, True]),
        "uc_tcl_affected_child_count_proxy": np.array([2.0, 0.0, 3.0]),
    }

    def knows(self, entity, variable):
        return (entity, variable) == ("person", "cgt_2024_gains") or (
            entity == "benunit" and variable in self.measures
        )

    def compute(self, entity, variable):
        if (entity, variable) == ("person", "cgt_2024_gains"):
            return np.array([0.0, 7000.0, 12000.0, 500.0, 0.0, 0.0]), "stub_engine_year"
        assert self.knows(entity, variable)
        return self.measures[variable].copy(), "stub_benunit_tcl_measure"

    def receipt(self):
        return {"provider": "stub_crosstab_flag"}


def _nested_frame() -> Frame:
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(6, dtype="int64"),
                    "person_benunit_id": [0, 0, 1, 2, 3, 3],
                    "person_household_id": [0, 0, 0, 1, 2, 2],
                }
            ),
            "benunit": pd.DataFrame(
                {
                    "benunit_id": np.arange(4, dtype="int64"),
                    "universal_credit": [1.0, 0.0, 1.0, 1.0],
                }
            ),
            "household": pd.DataFrame(
                {"household_id": np.arange(3, dtype="int64"), "region": "LONDON"}
            ),
        },
        EntitySchema(group_entities=("benunit", "household")),
        {"household": Weights(np.array([10.0, 20.0, 30.0]), WeightKind.DESIGN)},
        metadata={"time_period": "2023"},
    )


def _reference_by_name(name: str) -> LedgerTargetReference:
    from microcosm.build.country_spec import load_country_spec

    return next(
        reference
        for reference in load_country_spec("uk").target_references
        if reference.name == name
    )


def _fact_for_reference(
    reference: LedgerTargetReference,
    value: float,
) -> dict:
    selector = dict(reference.ledger_selector)
    dimensions = dict(selector.get("dimension_values", {}))
    layout = {
        key: selector[key]
        for key in (
            "groupby_dimension",
            "groupby_value_id",
            "record_set_spec_id",
        )
        if key in selector
    }
    groupby_dimension = str(layout.get("groupby_dimension") or "")
    groupby_value_id = str(layout.get("groupby_value_id") or "")
    hierarchy_dimensions = dict(dimensions)
    if groupby_dimension:
        hierarchy_dimensions.setdefault(groupby_dimension, groupby_value_id)
    dimension_labels = {
        dimension_id: f"Test dimension {dimension_id}"
        for dimension_id in hierarchy_dimensions
    }
    dimension_value_labels = {
        dimension_id: {
            str(dimension_value): f"Test value {dimension_id}={dimension_value}"
        }
        for dimension_id, dimension_value in hierarchy_dimensions.items()
    }
    if groupby_dimension:
        layout["groupby_dimension_label"] = dimension_labels[groupby_dimension]
        if groupby_value_id:
            layout["groupby_value_label"] = dimension_value_labels[groupby_dimension][
                groupby_value_id
            ]
    return {
        "label": f"Test label for {reference.name}",
        "aggregate_fact_key": selector.get(
            "aggregate_fact_key", f"ledger.aggregate_fact.v2:{reference.name}"
        ),
        "aggregation": {"method": "sum"},
        "assertion": "observation",
        "entity": {"name": selector.get("entity_name", reference.entity)},
        "dimensions": dimensions,
        "dimension_labels": dimension_labels,
        "dimension_value_labels": dimension_value_labels,
        "geography": {
            "level": selector.get("geography_level", "country"),
            "id": selector.get("geography_id", "K02000001"),
            "name": "United Kingdom",
        },
        "layout": layout,
        "observed_measure": {
            "source_name": selector["source_name"],
            "source_concept": selector["source_concept"],
            "source_measure_id": selector.get("source_measure_id", "value"),
            "unit": "gbp",
        },
        "period": {"type": "tax_year", "value": 2024}
        if reference.name.startswith("hmrc.cgt.")
        else {"type": "month", "value": f"{reference.period}-12"},
        "value": value,
    }


def _facts_for_reference(reference: LedgerTargetReference, value: float) -> list[dict]:
    """Expand the paid headline into its declared synthetic month/cell grid."""
    if reference.value_operation == "calendar_year_window":
        # A windowed row composes the fiscal years opening in Y-1 and Y from
        # one series; two equal annual facts resolve to the headline value.
        # An OBR row takes each year from the EFO edition its map names.
        tables = reference.ledger_selector.get("source_table_by_opening_year", {})
        facts = []
        for year in (reference.period - 1, reference.period):
            fact = _fact_for_reference(reference, value)
            fact["aggregate_fact_key"] += f":fy{year}"
            fact["period"] = {"type": "fiscal_year", "value": year}
            if str(year) in tables:
                fact["observed_measure"]["source_table"] = tables[str(year)]
            facts.append(fact)
        return facts
    if reference.name != "dwp.uc.households":
        return [_fact_for_reference(reference, value)]

    facts = []
    for month in reference.ledger_selector["period_value"]:
        for cell, operand in enumerate(reference.value_operands):
            fact = _fact_for_reference(reference, value / len(reference.value_operands))
            fact["aggregate_fact_key"] += f":{month}:{cell}"
            fact["dimensions"] = dict(operand["dimension_values"])
            fact["dimension_labels"] = {
                dimension_id: f"Test dimension {dimension_id}"
                for dimension_id in fact["dimensions"]
            }
            fact["dimension_value_labels"] = {
                dimension_id: {
                    str(dimension_value): (
                        f"Test value {dimension_id}={dimension_value}"
                    )
                }
                for dimension_id, dimension_value in fact["dimensions"].items()
            }
            fact["period"] = {"type": "month", "value": month}
            fact["source_release_key"] = "ledger.source_release.v2:uc-paid-fixture"
            fact["source"] = {"source_sha256": "a" * 64}
            fact["observed_measure"]["unit"] = "count"
            facts.append(fact)
    return facts


def _materialization_binding_frame(
    *,
    include_counterfactual_delta: bool = True,
) -> Frame:
    household = pd.DataFrame(
        {
            "household_id": np.arange(3, dtype="int64"),
            "region": "LONDON",
            "esa_income": [10.0, 20.0, 0.0],
            "esa_contrib": [1.0, 2.0, 0.0],
            # OBR's incapacity line also carries Incapacity Benefit and SDA
            # (table 4.9 footnote 2; microcosm#1095, uk-data#582).
            "incapacity_benefit": [0.0, 0.0, 0.5],
            "sda": [0.0, 3.0, 4.0],
        }
    )
    salary_sacrifice_metric = "hmrc/salary_sacrifice_it_relief_basic_rate"
    person_columns = {
        "person_id": np.arange(6, dtype="int64"),
        "person_benunit_id": [0, 0, 1, 2, 2, 2],
        "person_household_id": [0, 0, 1, 2, 2, 2],
        "capital_gains": [0.0, 7_000.0, 12_000.0, 500.0, 0.0, 0.0],
        # Two flagged children in household 0, none in 1, three in 2.
        "uc_is_child_limit_affected": [True, True, False, True, True, True],
    }
    if include_counterfactual_delta:
        person_columns[salary_sacrifice_metric] = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    return Frame(
        {
            "person": pd.DataFrame(person_columns),
            "benunit": pd.DataFrame(
                {
                    "benunit_id": np.arange(3, dtype="int64"),
                    "universal_credit": [1.0, 0.0, 1.0],
                }
            ),
            "household": household,
        },
        EntitySchema(group_entities=("benunit", "household")),
        {"household": Weights(np.full(3, 10.0), WeightKind.DESIGN)},
        metadata={"time_period": "2025"},
    )


def _solve(frame, registry, doctrine, *, resolver_factory=None, band_edge=None):
    """The graph's national route as a library call: the problem the node
    encodes, the solve the shared dense node runs on its bindings, the
    calibrated population and the seam's evidence block."""
    payload = encode_uk_national_problem(
        frame,
        national_registry=registry,
        band_edge_registry=registry if band_edge is None else band_edge,
        period=2025,
        doctrine={
            "target_weight_rule": doctrine.target_weight_rule,
            "target_loss_cap": doctrine.target_loss_cap,
            "max_weight_ratio": doctrine.max_weight_ratio,
            "l0_lambda": doctrine.l0_lambda,
            "mass_rule": doctrine.mass_rule,
            "scale_rule": doctrine.scale_rule,
        },
        resolver_factory=resolver_factory,
        scratch_dir=None if resolver_factory is None else Path(tempfile.mkdtemp()),
    )
    problem = decode_problem(payload)
    binding = problem.bindings
    result = calibrate(
        frame,
        problem.to_target_set(),
        weight_entity="household",
        epochs=doctrine.epochs,
        learning_rate=doctrine.learning_rate,
        seed=doctrine.seed,
        mass="free",
        mass_reason=binding["mass_reason"],
        max_weight_ratio=binding["max_weight_ratio"],
        target_loss_weights=np.asarray(
            binding["target_loss_weights"], dtype=np.float64
        ),
        target_loss_cap=binding["target_loss_cap"],
    )
    calibrated = frame.with_weights(
        "household",
        Weights(result.weights, WeightKind.CALIBRATED),
        mass=MassChange(
            factor=float(result.weights.sum())
            / float(frame.weights_for("household").total),
            reason=binding["mass_reason"],
        ),
    )
    manifest = national_calibration_manifest(
        result,
        calibrated,
        problem=problem,
        doctrine={
            **binding,
            "epochs": doctrine.epochs,
            "learning_rate": doctrine.learning_rate,
            "seed": doctrine.seed,
        },
    )
    return SimpleNamespace(
        result=result,
        frame=calibrated,
        problem=problem,
        manifest=manifest,
        diagnostics=[
            {
                "name": row.name,
                "estimate": row.final_estimate,
                "target": row.target,
                "relative_error": row.relative_error,
            }
            for row in result.diagnostics
        ],
    )


def test_uc_calibration_compiles_and_moves_weighted_count_towards_fact() -> None:
    frame = _frame()
    solved = _solve(
        frame, _registry(), UKNationalSolveDoctrine(epochs=200, learning_rate=0.05)
    )

    before = 20.0
    after = float(solved.frame.weights_for("household").values[:2].sum())
    assert abs(after - 30.0) < abs(before - 30.0)
    manifest = solved.manifest
    assert manifest["activated_reference_count"] == 1
    assert manifest["resolved_reference_count"] == 1
    assert manifest["matrix_target_count"] == 1
    assert solved.diagnostics[0]["target"] == 30.0
    assert solved.frame.weights_for("household").kind is WeightKind.CALIBRATED
    assert len(solved.frame.mass_log) == 1
    mass_change = manifest["weights"]["calibration_mass_change"]
    assert mass_change["entity"] == "household"
    assert "National doctrine calibration" in mass_change["reason"]
    assert manifest["weights"]["household_weight_kind_chain"] == [
        {"stage": "staging", "kind": "design"},
        {"stage": "national_calibration", "kind": "calibrated"},
    ]
    assert manifest["weights"]["mass_log_records_before_calibration"] == 0
    assert manifest["weights"]["mass_log_records"] == 1
    assert manifest["solve"]["n_targets"] == 1
    assert manifest["solve"]["n_households"] == 4
    assert (
        manifest["parameters"]["doctrine"]["target_weight_rule"] == "loss_family_sized"
    )


def test_uc_calibration_accepts_benunit_grain_reference_on_nested_frame() -> None:
    frame = _nested_frame()
    solved = _solve(frame, _registry(value=60.0), UKNationalSolveDoctrine(epochs=5))

    assert solved.manifest["activated_reference_count"] == 1
    assert solved.manifest["resolved_reference_count"] == 1
    assert solved.manifest["matrix_target_count"] == 1
    assert solved.diagnostics[0]["target"] == 60.0
    assert solved.diagnostics[0]["estimate"] == pytest.approx(60.0)
    validate_uk_national_frame(solved.frame)


def test_measure_resolver_injects_columns_then_restores_pristine_output() -> None:
    frame = _frame_without_uc_column()
    resolver = StubMeasureResolver()
    original_columns = {
        entity: set(frame.table(entity).columns) for entity in frame.entities
    }
    solved = _solve(
        frame,
        _registry(),
        UKNationalSolveDoctrine(epochs=5),
        resolver_factory=lambda **kwargs: resolver,
    )

    assert resolver.calls == [("benunit", "universal_credit")]
    # The seam manifest's block: which measure came from which provider, the
    # rounds and the provider's receipt; the materialisation report is its
    # own field.
    resolution = solved.manifest["measure_resolution"]
    assert resolution["provider"] == {"provider": "stub_uc"}
    assert resolution["attached"] == {"benunit.universal_credit": "stub_uc"}
    assert solved.manifest["target_materialization"]["prepared_count"] == 1
    for entity in frame.entities:
        assert set(solved.frame.table(entity).columns) == original_columns[entity]
    assert "universal_credit" not in solved.frame.table("benunit")
    validate_uk_national_frame(solved.frame)


def test_manifest_omits_measure_resolution_without_resolver() -> None:
    solved = _solve(_frame(), _registry(), UKNationalSolveDoctrine(epochs=5))

    assert "measure_resolution" not in solved.manifest
    assert solved.problem.bindings["measure_resolution"]["mode"] == "frame_only"


def test_materialization_threads_band_edge_registry(monkeypatch) -> None:
    from microcosm.build.uk_runtime import ledger_targets

    captured = []
    real_materialize = ledger_targets.materialize_uk_ledger_targets

    def capture_materialize(*args, **kwargs):
        captured.append(kwargs)
        return real_materialize(*args, **kwargs)

    monkeypatch.setattr(
        ledger_targets, "materialize_uk_ledger_targets", capture_materialize
    )
    sentinel = TargetRegistry([], country="uk")
    materialize_uk_national_rows(
        _frame(),
        _registry(),
        period=2025,
        band_edge_registry=sentinel,
        resolver_factory=None,
    )

    assert captured[-1]["band_edge_registry"] is sentinel

    # The parameter is required, never defaulted: the route cannot tell a
    # pruned registry from a full one (#803 review finding 1).
    with pytest.raises(TypeError, match="band_edge_registry"):
        materialize_uk_national_rows(
            _frame(), _registry(), period=2025, resolver_factory=None
        )


def test_chronicle_184_uc_and_obr_references_compile_fail_closed() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.ledger_targets import compile_ledger_target_references

    spec = load_country_spec("uk")
    reference_names = {reference.name for reference in spec.target_references}
    assert "obr.universal_credit" in reference_names
    assert "dwp.uc.households" in reference_names

    membership = json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath("target_reference_membership.json")
        .read_text()
    )
    assert membership["targets"]["dwp.uc.households"]["status"] == "active"
    uc_reference = next(
        reference
        for reference in spec.target_references
        if reference.name == "dwp.uc.households"
    )
    assert uc_reference.value_operation == "monthly_window_sum_average"
    assert uc_reference.period_match_policy == "source_window"
    assert uc_reference.ledger_selector["period_value"] == [
        f"2025-{month:02d}" for month in range(1, 13)
    ]
    assert len(uc_reference.value_operands) == 10
    assert {
        tuple(
            operand["dimension_values"][key]
            for key in ("family_type", "payment_indicator", "child_entitlement")
        )
        for operand in uc_reference.value_operands
    } == {
        (family, "Yes", entitled)
        for family in (
            "Single, no children",
            "Single, with children",
            "Couple, no children",
            "Couple, with children",
            "Unknown or missing family type",
        )
        for entitled in ("No", "Yes")
    }

    references = tuple(
        reference
        for reference in spec.target_references
        if reference.name == "obr.universal_credit"
    )
    registry = compile_ledger_target_references(
        [
            # The OBR total binds the two welfare-cap cells at the calendar-2025
            # window, so each cell's series needs the fiscal years opening in
            # 2024 and 2025, from the March and October 2026 EFOs.
            {
                **_fact(concept=concept, source_name="obr", value=value),
                "aggregate_fact_key": (
                    f"ledger.aggregate_fact.v2:obr-fixture-{concept}-fy{year}"
                ),
                "observed_measure": {
                    **_fact(concept=concept, source_name="obr")["observed_measure"],
                    "source_table": (
                        f"EFO {edition} 2026 detailed forecast tables: expenditure"
                    ),
                },
                "period": {"type": "fiscal_year", "value": year},
                # Chronicle stamps OBR table 4.9's DWP lines with the
                # geography DWP counts them over (microcosm#1300).
                "geography": {
                    "level": "country",
                    "id": "K03000001",
                    "name": "Great Britain",
                },
            }
            for concept, value in (
                ("obr.universal_credit_in_cap", 40_000_000_000),
                ("obr.universal_credit_outside_cap", 10_000_000_000),
            )
            for year, edition in ((2024, "March"), (2025, "October"))
        ],
        references,
        country="uk",
    )

    assert {spec.name for spec in registry.specs} == {"obr.universal_credit"}


def test_packaged_binding_classes_materialize_through_the_national_route() -> None:
    selected_names = (
        "dwp.uc.households",
        "obr.esa",
        "hmrc.cgt.taxpayers_total",
        "dwp.uc.two_child_limit.children_affected",
        "hmrc.salary_sacrifice.it_relief_basic_rate",
    )
    references = tuple(_reference_by_name(name) for name in selected_names)
    facts = [
        fact
        for reference, value in zip(
            references,
            (20.0, 33.0, 2.0, 5.0, 3.0),
            strict=True,
        )
        for fact in _facts_for_reference(reference, value)
    ]
    from microcosm.build.ledger_targets import compile_ledger_target_references
    from microcosm.build.uk_runtime.ledger_targets import (
        UKFrameTargetAdapter,
        materialize_uk_ledger_targets,
    )

    registry = compile_ledger_target_references(facts, references, country="uk")
    headline = next(spec for spec in registry.specs if spec.name == "dwp.uc.households")
    assert headline.value == 20.0
    assert headline.metadata["ledger_member_fact_count"] == "120"
    resolver = StubCrosstabResolver()
    resolver.contract_targets = _uk_contract_targets()
    input_frame = _materialization_binding_frame()
    original_columns = {
        entity: set(input_frame.table(entity).columns)
        for entity in input_frame.entities
    }

    solved = _solve(
        input_frame,
        registry,
        UKNationalSolveDoctrine(epochs=1, learning_rate=0.01),
        resolver_factory=lambda **kwargs: resolver,
    )
    result = solved.frame

    assert solved.manifest["activated_reference_count"] == len(selected_names)
    assert solved.manifest["resolved_reference_count"] == len(selected_names)
    assert solved.manifest["matrix_target_count"] == len(selected_names)
    # The staged frame stays writer-clean: no prepared scratch column survives
    # onto the returned tables (adjudicated lifecycle; slash-named scratch
    # crashes the HDFStore staging writer). Original input columns — including
    # the fixture's precomputed counterfactual delta — are exactly preserved.
    for entity in input_frame.entities:
        assert set(result.table(entity).columns) == original_columns[entity]
    # The binding classes produce the right prepared values on the adapter…
    adapter = UKFrameTargetAdapter(_materialization_binding_frame())
    # The same table-scoped injection the resolution loop performs.
    for variable, values in resolver.measures.items():
        adapter.tables["benunit"][variable] = values.copy()
    adapter.tables["person"]["cgt_2024_gains"] = np.array(
        [0.0, 7000.0, 12000.0, 500.0, 0.0, 0.0]
    )
    materialize_uk_ledger_targets(adapter, registry, period=2025)
    materialized = {
        ("benunit", "dwp/uc/households"): [1.0, 0.0, 1.0],
        ("household", "obr/esa"): [11.0, 25.0, 4.5],
        ("person", "hmrc/cgt_taxpayers"): [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        # The prepared affected-child counts stay distinct from the claim
        # indicator [1.0, 0.0, 1.0] and legacy person-native entitlement flags.
        ("benunit", "dwp/uc/two_child_limit/children_affected"): [2.0, 0.0, 3.0],
        ("person", "hmrc/salary_sacrifice_it_relief_basic_rate"): [
            1.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    }
    for (entity, measure), expected in materialized.items():
        assert adapter.tables[entity][measure].tolist() == expected


def test_packaged_materialization_skip_aborts_the_national_route() -> None:
    from microcosm.build.ledger_targets import compile_ledger_target_references

    reference = _reference_by_name("hmrc.salary_sacrifice.it_relief_basic_rate")
    registry = compile_ledger_target_references(
        [_fact_for_reference(reference, 3.0)],
        [reference],
        country="uk",
    )
    with pytest.raises(RuntimeError, match="could not materialize every"):
        materialize_uk_national_rows(
            _materialization_binding_frame(include_counterfactual_delta=False),
            registry,
            period=2025,
            band_edge_registry=registry,
            resolver_factory=None,
        )


def test_calibration_preserves_entity_ids_and_national_integrity() -> None:
    frame = _frame()
    solved = _solve(frame, _registry(), UKNationalSolveDoctrine(epochs=5))
    result = solved.frame

    for entity in frame.entities:
        id_column = f"{entity}_id"
        assert result.table(entity)[id_column].equals(frame.table(entity)[id_column])
    validate_uk_national_frame(result)


def test_prepared_slash_columns_are_not_returned_to_the_writer(tmp_path) -> None:
    pytest.importorskip("tables")
    solved = _solve(_frame(), _registry(), UKNationalSolveDoctrine(epochs=5))

    assert "dwp/uc/households" not in solved.frame.table("benunit")
    write_uk_national_frame(solved.frame, tmp_path / "staging.h5")


def test_national_calibration_mass_reason_is_canonical() -> None:
    assert national_calibration_mass_reason(
        ["dwp_universal_credit", "hmrc", "dwp_universal_credit"]
    ) == (
        "National doctrine calibration to bound target family(ies) "
        "dwp_universal_credit, hmrc; total household mass moved with the targets."
    )
    with pytest.raises(ValueError, match="bound_families"):
        national_calibration_mass_reason([])


def test_evidence_block_requires_calibrated_kind_and_the_calibration_record() -> None:
    solved = _solve(_frame(), _registry(), UKNationalSolveDoctrine(epochs=5))
    before = _frame()
    doctrine = solved.manifest["parameters"]["doctrine"]
    uncalibrated = Frame(
        {entity: before.table(entity) for entity in before.entities},
        before.schema,
        {"household": Weights(np.full(4, 10.0), WeightKind.DESIGN)},
        before.strata,
        mass_log=before.mass_log,
        metadata=before.metadata,
    )
    with pytest.raises(RuntimeError, match="not 'calibrated'"):
        national_calibration_manifest(
            solved.result, uncalibrated, problem=solved.problem, doctrine=doctrine
        )

    calibrated_without_record = Frame(
        {entity: before.table(entity) for entity in before.entities},
        before.schema,
        {"household": Weights(solved.result.weights, WeightKind.CALIBRATED)},
        before.strata,
        mass_log=before.mass_log,
        metadata=before.metadata,
    )
    with pytest.raises(RuntimeError, match="append one mass record"):
        national_calibration_manifest(
            solved.result,
            calibrated_without_record,
            problem=solved.problem,
            doctrine=doctrine,
        )

    foreign_record = calibrated_without_record.with_weights(
        "household",
        Weights(solved.result.weights, WeightKind.CALIBRATED),
        mass=MassChange(factor=1.0, reason="a resample"),
    )
    with pytest.raises(RuntimeError, match="not the calibration record"):
        national_calibration_manifest(
            solved.result, foreign_record, problem=solved.problem, doctrine=doctrine
        )


def test_national_doctrine_constants_are_the_declared_contract() -> None:
    # María's ruling (2026-09-20, microcosm#965): the certified-cut posture every
    # campaign national run overrode to — 1,500 epochs, family_equal — is
    # the doctrine, so a certified national cut records no overrides. Her
    # ruling of 2026-11-25 (microcosm#1710) moves the rule to loss_family_equal,
    # which splits DWP's Universal Credit family into three loss families, and
    # loss_family_sized sizes each loss family's share by its row count.
    assert UK_NATIONAL_SOLVE_EPOCHS == 1500
    assert UK_NATIONAL_LEARNING_RATE == 0.02
    assert UK_NATIONAL_MAX_WEIGHT_RATIO == 10.0
    assert UK_NATIONAL_SEED == 0
    assert UK_NATIONAL_TARGET_LOSS_CAP == 10.0
    assert UK_NATIONAL_L0_LAMBDA == 0.0
    assert UK_NATIONAL_MASS_RULE == "free"
    # "uniform" (the 2026-08-24 default) stays vocabulary: an explicit,
    # receipted per-run override, never silently reachable.
    assert UK_NATIONAL_TARGET_WEIGHT_RULE == "loss_family_sized"
    assert UK_NATIONAL_SOLVE_DOCTRINE == UKNationalSolveDoctrine()
    assert UK_NATIONAL_SOLVE_DOCTRINE.scale_rule == "default_target_loss_scales"
    assert UK_NATIONAL_SOLVE_DOCTRINE.target_weight_rule == "loss_family_sized"
    assert UKNationalSolveDoctrine(target_weight_rule="uniform")
    assert UKNationalSolveDoctrine(target_weight_rule="family_equal")


def test_uk_doctrine_with_overrides_receipts_effective_diffs_only() -> None:
    doctrine, receipt = uk_doctrine_with_overrides()
    assert doctrine == UK_NATIONAL_SOLVE_DOCTRINE
    assert receipt == {}

    doctrine, receipt = uk_doctrine_with_overrides(
        epochs=UK_NATIONAL_SOLVE_EPOCHS,
        target_weight_rule=UK_NATIONAL_TARGET_WEIGHT_RULE,
    )
    assert doctrine == UK_NATIONAL_SOLVE_DOCTRINE
    assert receipt == {}

    doctrine, receipt = uk_doctrine_with_overrides(
        epochs=128,
        learning_rate=0.01,
        target_weight_rule="uniform",
        target_loss_cap=5.0,
    )
    assert doctrine.epochs == 128
    assert doctrine.learning_rate == 0.01
    assert doctrine.target_weight_rule == "uniform"
    assert doctrine.target_loss_cap == 5.0
    assert receipt == {
        "epochs": {"default": 1500, "effective": 128},
        "learning_rate": {"default": 0.02, "effective": 0.01},
        "target_loss_cap": {"default": 10.0, "effective": 5.0},
        "target_weight_rule": {"default": "loss_family_sized", "effective": "uniform"},
    }


def test_uk_doctrine_with_overrides_refuses_invalid_or_frozen_fields() -> None:
    with pytest.raises(ValueError, match="target_weight_rule"):
        uk_doctrine_with_overrides(target_weight_rule="per_target")
    with pytest.raises(ValueError, match="epochs"):
        uk_doctrine_with_overrides(epochs=0)
    with pytest.raises(ValueError, match="reviewed constants"):
        uk_doctrine_with_overrides(seed=1)
    with pytest.raises(ValueError, match="unknown"):
        uk_doctrine_with_overrides(not_a_field=1)


def test_family_equal_gives_each_family_one_equal_share() -> None:
    weights = uk_national_target_loss_weights(
        ["hmrc"] * 3 + ["obr"], rule="family_equal"
    )
    assert weights is not None
    assert weights.sum() == pytest.approx(1.0)
    # Three hmrc rows share half the objective; the single obr row holds the
    # other half, so an over-supplied family cannot outvote by count.
    assert weights[:3].sum() == pytest.approx(0.5)
    assert weights[3] == pytest.approx(0.5)


def test_uniform_rule_defers_to_the_kernel_default() -> None:
    assert uk_national_target_loss_weights(["hmrc", "obr"], rule="uniform") is None


def test_family_equal_refuses_an_undeclared_family() -> None:
    with pytest.raises(ValueError, match="must declare a family"):
        uk_national_target_loss_weights(["hmrc", ""], rule="family_equal")


_UC = "dwp_universal_credit"


def test_loss_family_equal_splits_universal_credit_into_three_families() -> None:
    # María's ruling (2026-11-25, microcosm#1710): DWP's UC family takes three
    # loss families by contract target; every other family keeps its own.
    families = [_UC] * 6 + ["hmrc", "obr"]
    targets = [
        "dwp.uc.payment_distribution_single",
        "dwp.uc.payment_distribution_lone_parent",
        "dwp.uc.households",
        "dwp.uc.households_children_1",
        "dwp.uc.households_housing_element_social_rented",
        "dwp.uc.households_lcwra_element",
        "hmrc.not_split",
        None,
    ]
    assert uk_loss_families(families, targets) == [
        "dwp_universal_credit_award_bands",
        "dwp_universal_credit_award_bands",
        "dwp_universal_credit_composition",
        "dwp_universal_credit_composition",
        "dwp_universal_credit_housing_and_single_tables",
        "dwp_universal_credit_housing_and_single_tables",
        "hmrc",
        "obr",
    ]
    weights = uk_national_target_loss_weights(
        families, rule="loss_family_equal", contract_target_ids=targets
    )
    assert weights is not None
    # Five loss families of one fifth each, split evenly inside.
    assert weights.tolist() == pytest.approx([0.1] * 6 + [0.2, 0.2])
    # family_equal keeps UC whole: its six rows share one third.
    assert uk_national_target_loss_weights(families, rule="family_equal").tolist() == (
        pytest.approx([1 / 18] * 6 + [1 / 3, 1 / 3])
    )


def test_loss_family_equal_gives_each_spi_income_source_one_loss_family() -> None:
    # HMRC's SPI family takes one loss family per income source, by contract
    # target; Scotland's property rows join the property source.
    families = ["hmrc_spi"] * 4 + ["hmrc_spi_scotland_property"] * 2 + ["obr"]
    targets = [
        "hmrc.spi.employment_income.amount_by_total_income_band",
        "hmrc.spi.employment_income.count_by_self_employment_income_band",
        "hmrc.spi.property_income.count_by_total_income_band",
        "hmrc.spi.dividend_income.amount_by_total_income_band",
        "hmrc.spi_scotland_property.taxpayers",
        "hmrc.spi_scotland_property.amount",
        None,
    ]
    assert uk_loss_families(families, targets) == [
        "hmrc_spi_employment_income",
        "hmrc_spi_employment_income",
        "hmrc_spi_property_income",
        "hmrc_spi_dividend_income",
        "hmrc_spi_property_income",
        "hmrc_spi_property_income",
        "obr",
    ]
    weights = uk_national_target_loss_weights(
        families, rule="loss_family_equal", contract_target_ids=targets
    )
    assert weights is not None
    # Four loss families of one quarter each, split evenly inside.
    assert weights.tolist() == pytest.approx(
        [1 / 8, 1 / 8, 1 / 12, 1 / 4, 1 / 12, 1 / 12, 1 / 4]
    )


#: Each declared row as (register family, contract target), and rows of
#: families the declaration leaves whole.
_DECLARED_ROWS = tuple(
    (family, target)
    for family, split in UK_LOSS_FAMILIES.items()
    for targets in split.values()
    for target in targets
)
_WHOLE_ROWS = (("obr", None), ("ons_population", None), ("hmrc", "hmrc.not_split"))


@given(st.lists(st.sampled_from(_DECLARED_ROWS + _WHOLE_ROWS), min_size=1))
@example(
    [
        ("hmrc_spi", "hmrc.spi.employment_income.amount_by_total_income_band"),
        ("hmrc_spi", "hmrc.spi.employment_income.count_by_total_income_band"),
        ("hmrc_spi", "hmrc.spi.property_income.count_by_total_income_band"),
        ("hmrc_spi_scotland_property", "hmrc.spi_scotland_property.amount"),
        ("obr", None),
    ]
)
def test_loss_family_sized_sizes_each_loss_family_by_its_rows(rows) -> None:
    # The loss families of loss_family_equal; each takes a share in proportion
    # to its row count to the declared power, split evenly inside.
    families = [family for family, _ in rows]
    targets = [target for _, target in rows]
    labels = uk_loss_families(families, targets)
    counts = Counter(labels)
    total = sum(n**UK_LOSS_FAMILY_SIZE_POWER for n in counts.values())
    sized = uk_national_target_loss_weights(
        families, rule="loss_family_sized", contract_target_ids=targets
    )
    assert sized is not None
    assert sized.tolist() == pytest.approx(
        [
            counts[label] ** UK_LOSS_FAMILY_SIZE_POWER / total / counts[label]
            for label in labels
        ]
    )
    assert float(sized.sum()) == pytest.approx(1.0)


def test_loss_family_equal_refuses_an_unlisted_universal_credit_target() -> None:
    # The any-tenure housing element is in the contract but unbound: bound, it
    # would take a loss family only after review.
    with pytest.raises(ValueError, match="does not list"):
        uk_national_target_loss_weights(
            [_UC, "obr"],
            rule="loss_family_equal",
            contract_target_ids=["dwp.uc.households_housing_element", None],
        )
    for rule in ("loss_family_equal", "loss_family_sized"):
        with pytest.raises(ValueError, match=f"{rule} needs each row's contract"):
            uk_national_target_loss_weights([_UC], rule=rule)
    with pytest.raises(ValueError, match="align row for row"):
        uk_loss_families([_UC, "obr"], ["dwp.uc.households"])


def test_national_doctrine_rejects_tampered_bounds() -> None:
    with pytest.raises(ValueError, match="epochs"):
        UKNationalSolveDoctrine(epochs=0)
    with pytest.raises(ValueError, match="learning_rate"):
        UKNationalSolveDoctrine(learning_rate=0.0)
    with pytest.raises(ValueError, match="max_weight_ratio"):
        UKNationalSolveDoctrine(max_weight_ratio=1.0)
    with pytest.raises(ValueError, match="seed"):
        UKNationalSolveDoctrine(seed=-1)
    with pytest.raises(ValueError, match="target_loss_cap"):
        UKNationalSolveDoctrine(target_loss_cap=float("nan"))
    with pytest.raises(ValueError, match="scale_rule"):
        UKNationalSolveDoctrine(scale_rule="bespoke")
    with pytest.raises(ValueError, match="target_weight_rule"):
        UKNationalSolveDoctrine(target_weight_rule="per_target")
    with pytest.raises(ValueError, match="mass_rule"):
        UKNationalSolveDoctrine(mass_rule="conserve")
    with pytest.raises(ValueError, match="l0_lambda"):
        UKNationalSolveDoctrine(l0_lambda=-0.1)


@pytest.mark.parametrize(
    ("rule", "expected"),
    [("uniform", None), ("family_equal", [1.0])],
)
def test_doctrine_target_weight_rule_reaches_the_solver(rule, expected) -> None:
    """The declared rule must reach calibrate(), not just the manifest echo.

    First-armed-run finding (2026-08-23): the doctrine declared a
    target_weight_rule the stage never passed to the kernel, so the solve
    silently ran uniform whatever the doctrine said. On the graph the
    doctrine vector is bound into the ordered problem, which the shared
    dense node hands to calibrate(); "uniform" is bound as the explicit
    all-ones vector (the kernel's own equal weighting written out).
    """

    payload = encode_uk_national_problem(
        _frame(),
        national_registry=_registry(),
        band_edge_registry=_registry(),
        period=2025,
        doctrine={
            "target_weight_rule": rule,
            "target_loss_cap": 10.0,
            "max_weight_ratio": 10.0,
            "l0_lambda": 0.0,
            "mass_rule": "free",
            "scale_rule": "default_target_loss_scales",
        },
        resolver_factory=None,
    )
    bindings = decode_problem(payload).bindings
    assert bindings["target_weight_rule"] == rule
    assert bindings["target_loss_weights"] == ([1.0] if expected is None else expected)


def test_measure_resolution_never_touches_the_source_frame() -> None:
    """Injection lands on adapter table copies, not on the caller's frame.

    A test that inspects the frame after ``restore`` would pass either way,
    so this one holds the property where it actually lives: the source frame
    gains no column while the resolution loop probes round after round.
    """

    from microcosm.build.target_materialization import resolve_target_measures
    from microcosm.build.uk_runtime.ledger_targets import UKFrameTargetAdapter

    frame = _materialization_binding_frame()
    before = {entity: list(frame.table(entity).columns) for entity in frame.entities}

    class ProbeResolver:
        contract_targets = {
            "probe.target": {
                "bindings": {
                    "policyengine": {
                        "from_entity": "household",
                        "value_variable": "probe_measure",
                    }
                }
            }
        }

        def knows(self, entity, variable):
            return (entity, variable) == ("household", "probe_measure")

        def compute(self, entity, variable):
            return np.array([1.0, 2.0, 3.0]), "probe"

        def receipt(self):
            return {"provider": "probe"}

    registry = TargetRegistry(
        [
            TargetSpec(
                name="probe.target",
                entity="household",
                measure="probe/measure",
                value=6.0,
                source="test",
                metadata={"contract_target_id": "probe.target"},
            )
        ],
        country="uk",
    )

    resolution = resolve_target_measures(
        lambda: UKFrameTargetAdapter(frame),
        registry,
        ProbeResolver(),
        period=2025,
    )

    assert ("household", "probe_measure") in resolution.measure_inputs
    for entity in frame.entities:
        assert list(frame.table(entity).columns) == before[entity]


def test_published_child_reduction_translates_to_the_age_predicate():
    """A published fact keeps its publisher's semantics; binding it is our job.

    DWP names a dependent-child concept in `any_child_under`. The model carries
    no `is_child` column because it has no need of one — dependency is derived
    from age where it is wanted — so "any child under N" is exactly "any person
    aged under N" here. The translation is declared, not aliased at the call
    site, and refusing the fact instead would drop a real target.
    """

    from microcosm.build.uk_runtime.ledger_targets import (
        UK_TRANSLATED_HOUSEHOLD_REDUCTIONS,
        UKFrameTargetAdapter,
    )

    assert UK_TRANSLATED_HOUSEHOLD_REDUCTIONS["any_child_under"] == "any"

    frame = _materialization_binding_frame()
    adapter = UKFrameTargetAdapter(frame)
    # Households 0 and 2 each carry an infant; household 1 does not.
    adapter.tables["person"]["age"] = [0.0, 40.0, 35.0, 0.0, 38.0, 41.0]
    condition = {
        "variable": "age",
        "entity": "person",
        "reduce": "any_child_under",
        "operator": "<",
        "value": 1,
    }

    translated = adapter.household_condition(condition)

    assert list(translated) == [True, False, True]
    assert list(translated) == list(
        adapter.household_condition({**condition, "reduce": "any"})
    )


def test_unmapped_household_reduction_names_the_published_reducer():
    from microcosm.build.uk_runtime.ledger_targets import UKFrameTargetAdapter

    adapter = UKFrameTargetAdapter(_materialization_binding_frame())

    with pytest.raises(ValueError, match="any_grandchild_under"):
        adapter.household_condition(
            {
                "variable": "capital_gains",
                "entity": "person",
                "reduce": "any_grandchild_under",
                "operator": "<",
                "value": 1,
            }
        )


@pytest.mark.parametrize("defect", ["missing", "duplicate"])
def test_packaged_uc_headline_refuses_incomplete_month_cell_fixture(defect) -> None:
    from microcosm.build.ledger_targets import compile_ledger_target_references

    reference = _reference_by_name("dwp.uc.households")
    facts = _facts_for_reference(reference, 20.0)
    if defect == "missing":
        # Keep every month represented but omit one paid/entitlement cell.
        facts.pop(0)
    else:
        # Keep the expected total size and unique IDs; repeat a cell instead.
        facts[0]["dimensions"] = dict(facts[1]["dimensions"])

    with pytest.raises(ValueError, match="monthly window"):
        compile_ledger_target_references(facts, [reference], country="uk")


# ---------------------------------------------------------------------------
# What the calibration adapter holds while it measures the targets.

#: Float columns in each table of the frame the memory tests measure, beside
#: its identifiers, so that the values, not pandas' objects, hold its bytes.
_MEASURED_FRAME_COLUMNS = 24


def _wide_frame(households: int) -> Frame:
    """An invented UK-shaped frame: two people and one benefit unit per
    household, each table with :data:`_MEASURED_FRAME_COLUMNS` float columns."""

    generator = np.random.default_rng(20261222)

    def numbers(entity: str, count: int) -> dict[str, np.ndarray]:
        return {
            f"{entity}_amount_{position}": generator.normal(size=count)
            for position in range(_MEASURED_FRAME_COLUMNS)
        }

    household_ids = np.arange(households, dtype="int64")
    person_households = np.repeat(household_ids, 2)
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(2 * households, dtype="int64"),
                    "person_benunit_id": person_households,
                    "person_household_id": person_households,
                    **numbers("person", 2 * households),
                }
            ),
            "benunit": pd.DataFrame(
                {"benunit_id": household_ids, **numbers("benunit", households)}
            ),
            "household": pd.DataFrame(
                {"household_id": household_ids, **numbers("household", households)}
            ),
        },
        EntitySchema(group_entities=("benunit", "household")),
        {"household": Weights(np.full(households, 10.0), WeightKind.DESIGN)},
        metadata={"time_period": "2025"},
    )


def _table_bytes(frame: Frame) -> int:
    return int(
        sum(
            frame.table(entity).memory_usage(index=True, deep=True).sum()
            for entity in frame.entities
        )
    )


def _calibrated(prepared: Frame) -> Frame:
    weights = prepared.weights_for("household")
    return prepared.with_weights(
        "household",
        Weights(np.asarray(weights.values) * 1.5, WeightKind.CALIBRATED),
        mass=MassChange(factor=1.5, reason="calibrated in a test"),
    )


def test_the_adapter_and_its_prepared_frame_hold_one_copy_of_the_tables() -> None:
    """The adapter's working tables share the frame's columns, and only the
    prepared frame copies them, once; restoring copies none. Before, the
    adapter held its working tables and the originals as two copies, and the
    prepared frame a third."""

    import gc
    import tracemalloc

    from microcosm.build.uk_runtime.national_calibration import (
        CalibrationFrameAdapter,
    )

    frame = _wide_frame(20_000)
    table_bytes = _table_bytes(frame)
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        adapter = CalibrationFrameAdapter(frame)
        prepared = adapter.prepared_frame()
        gc.collect()
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()

    assert held / table_bytes <= 1.1, held / table_bytes
    for entity in frame.entities:
        pd.testing.assert_frame_equal(prepared.table(entity), frame.table(entity))
    assert adapter.restore(prepared) is not None


def test_restoring_shares_the_source_frames_columns_under_calibrated_weights() -> None:
    from microcosm.build.uk_runtime.national_calibration import (
        CalibrationFrameAdapter,
    )
    from test_support.microcosm_build.frame_contents import (
        numpy_columns,
        unchanged_columns_in_other_memory,
    )

    frame = _materialization_binding_frame()
    adapter = CalibrationFrameAdapter(frame)
    adapter.set_column("household", "probe/measure", np.array([1.0, 2.0, 3.0]))
    calibrated = _calibrated(adapter.prepared_frame()).replace_tables(
        metadata={**frame.metadata, "calibration": "calibrated"}
    )

    restored = adapter.restore(calibrated)

    for entity in frame.entities:
        source = frame.table(entity)
        pd.testing.assert_frame_equal(restored.table(entity), source)
        assert numpy_columns(source)
        assert unchanged_columns_in_other_memory(restored.table(entity), source) == []
    weights = restored.weights_for("household")
    assert weights.kind is WeightKind.CALIBRATED
    np.testing.assert_array_equal(weights.values, np.full(3, 15.0))
    assert restored.mass_log == calibrated.mass_log
    assert restored.metadata == calibrated.metadata
    assert restored.metadata != frame.metadata
    assert restored.schema == frame.schema
    pd.testing.assert_series_equal(restored.strata, frame.strata)


def test_restoring_refuses_a_raw_write_into_a_column_it_shares() -> None:
    """A raw write into the memory the adapter shares with its frame reaches
    the frame too, so ``restore`` compares the shared columns first."""

    from microcosm.build.uk_runtime.national_calibration import (
        CalibrationFrameAdapter,
    )
    from microcosm.frame import SharedColumnChangedError

    # replace_tables records the digests of the columns it starts sharing.
    frame = _materialization_binding_frame().replace_tables()
    adapter = CalibrationFrameAdapter(frame)
    prepared = adapter.prepared_frame()
    np.add.at(adapter.tables["household"]["sda"].to_numpy(), 0, 1.0)

    with pytest.raises(SharedColumnChangedError, match="sda"):
        adapter.restore(_calibrated(prepared))


def test_the_prepared_frame_refuses_a_raw_write_made_before_it() -> None:
    """The adapter records the digests of the columns it shares when it is
    built, so ``prepared_frame()``, which compares each column it replaces
    with a copy, refuses a raw write made before it, on a frame whose columns
    nothing shared before. A write made after it is ``restore``'s to refuse
    (``test_restoring_refuses_a_raw_write_into_a_column_it_shares``)."""

    from microcosm.build.uk_runtime.national_calibration import (
        CalibrationFrameAdapter,
    )
    from microcosm.frame import SharedColumnChangedError

    adapter = CalibrationFrameAdapter(_materialization_binding_frame())
    np.add.at(adapter.tables["household"]["sda"].to_numpy(), 0, 1.0)

    with pytest.raises(SharedColumnChangedError, match="sda"):
        adapter.prepared_frame()


def test_the_target_adapter_records_the_columns_it_shares_when_built() -> None:
    """A raw write through a working table of the target adapter reaches the
    frame the adapter was built on, which then refuses it."""

    from microcosm.build.uk_runtime.ledger_targets import UKFrameTargetAdapter
    from microcosm.frame import SharedColumnChangedError

    frame = _materialization_binding_frame()
    adapter = UKFrameTargetAdapter(frame)
    np.add.at(adapter.tables["household"]["sda"].to_numpy(), 0, 1.0)

    with pytest.raises(SharedColumnChangedError, match="sda"):
        frame.check_shared_columns()


def test_the_target_adapters_frame_shares_the_columns_it_did_not_set() -> None:
    from microcosm.build.uk_runtime.ledger_targets import UKFrameTargetAdapter
    from test_support.microcosm_build.frame_contents import (
        numpy_columns,
        unchanged_columns_in_other_memory,
    )

    frame = _materialization_binding_frame()
    adapter = UKFrameTargetAdapter(frame)
    adapter.set_column("household", "probe/measure", np.array([1.0, 2.0, 3.0]))

    rebuilt = adapter.to_frame()

    for entity in frame.entities:
        source = frame.table(entity)
        assert numpy_columns(source)
        assert unchanged_columns_in_other_memory(rebuilt.table(entity), source) == []
    np.testing.assert_array_equal(
        rebuilt.table("household")["probe/measure"], [1.0, 2.0, 3.0]
    )
    assert "probe/measure" not in frame.table("household")


def _fragmented_frame(households: int) -> Frame:
    """:func:`_wide_frame` with each household column in a pandas block of its
    own, and more than 100 of them, as a table assembled column by column
    holds its columns."""

    from microcosm.frame import fragmentation_warnings_silenced

    frame = _wide_frame(households)
    household = frame.table("household")
    fragmented = household[["household_id"]].copy()
    with fragmentation_warnings_silenced():
        for column in household.columns.drop("household_id"):
            fragmented[column] = household[column].to_numpy()
        for position in range(110):
            fragmented[f"household_padding_{position}"] = np.zeros(households)
    return frame.replace_tables(household=fragmented)


def test_the_target_adapter_inserts_columns_into_a_fragmented_frame_quietly() -> None:
    """The working tables keep the frame's blocks, so inserting a column into
    a table of more than 100 blocks raises pandas' "highly fragmented"
    warning unless the adapter silences it; the deep copies the adapter held
    before had their blocks merged and never raised it."""

    import warnings

    from microcosm.build.target_materialization import inject_measure_inputs
    from microcosm.build.uk_runtime.ledger_targets import UKFrameTargetAdapter
    from test_support.microcosm_frame.table_layouts import block_layout

    adapter = UKFrameTargetAdapter(_fragmented_frame(20))
    assert len(block_layout(adapter.tables["household"])) > 100

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        adapter.set_column("household", "probe/measure", np.arange(20, dtype=float))
        inject_measure_inputs(adapter, {("household", "probe_input"): np.ones(20)})

    assert list(adapter.tables["household"].columns[-2:]) == [
        "probe/measure",
        "probe_input",
    ]


def test_the_prepared_frame_keeps_the_block_layout_of_a_deep_copy() -> None:
    """The matrix's sums of products read the measured columns in the layout
    a deep copy of the adapter's tables gives, as the ``Frame`` constructor's
    copy gave them, so the calibrated weights keep their last digit. Only the
    order of pandas' list of blocks may differ, which nothing reads
    (``microcosm.frame.table_copies``)."""

    from microcosm.build.uk_runtime.national_calibration import (
        CalibrationFrameAdapter,
    )
    from test_support.microcosm_frame.table_layouts import block_layout

    adapter = CalibrationFrameAdapter(_wide_frame(50))
    adapter.set_column("household", "probe/measure", np.arange(50, dtype=float))
    expected = {
        entity: sorted(block_layout(table.copy(deep=True)), key=repr)
        for entity, table in adapter.tables.items()
    }

    prepared = adapter.prepared_frame()

    for entity, layout in expected.items():
        assert sorted(block_layout(prepared.table(entity)), key=repr) == layout
