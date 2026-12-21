import json
import weakref

import numpy as np
import pandas as pd
import pytest

from microcosm.build.target_materialization import (
    BandEdgeCoverageError,
    MeasureResolutionError,
    assert_calibration_input_finite,
    counterfactual_column,
    evaluate_named_term,
    expression_names,
    materialize_target_bindings,
    named_term_leaves,
    resolve_target_measures,
)
from microcosm.calibrate import TargetRegistry, TargetSpec


class StubAdapter:
    def __init__(self):
        self.tables = {
            "person": {
                "income": np.array([10.0, 20.0, 30.0]),
                "age": np.array([16.0, 30.0, 40.0]),
                "capital_gains": np.array([0.0, 5_000.0, 20_000.0]),
                "baseline_tax": np.array([1.0, 2.0, 3.0]),
            },
            "household": {
                "affected": np.array([1.0, 0.0, 1.0]),
                "children": np.array([3.0, 2.0, 4.0]),
            },
        }

    def column(self, entity, variable):
        # Counts are adapter concerns (the UK adapter's convention): a
        # *_count variable is the all-ones indicator over the entity.
        if variable in {"person_count", "household_count", f"{entity}_count"}:
            first = next(iter(self.tables[entity].values()))
            return np.ones(len(first), dtype=float)
        return self.tables[entity][variable]

    def set_column(self, entity, variable, values):
        self.tables.setdefault(entity, {})[variable] = np.asarray(values)

    def parameter(self, name, period):
        assert name == "cgt.aea"
        assert period == 2025
        return 6_000.0

    def counterfactual_delta(self, binding, period):
        assert binding["zeroed_input"] == "salary_sacrifice"
        assert period == 2025
        return np.array([0.0, -1.0, -2.0])


class ResolutionAdapter:
    def __init__(self, source):
        self.source = source
        self.tables = {entity: table.copy() for entity, table in source.items()}

    def column(self, entity, variable):
        if variable not in self.tables[entity]:
            raise KeyError(f"{entity}.{variable}")
        return np.asarray(self.tables[entity][variable])

    def set_column(self, entity, variable, values):
        self.tables[entity][variable] = np.asarray(values)


class StubMeasureProvider:
    contract_targets = {
        "needs_input_a": {"bindings": {"policyengine": {"value_variable": "input_a"}}},
        "needs_input_a_and_b": {
            "bindings": {"policyengine": {"value_expression": "input_a + input_b"}}
        },
        "needs_input_a_again": {
            "bindings": {"policyengine": {"value_variable": "input_a"}}
        },
    }

    def __init__(self):
        self.calls = []

    def knows(self, entity, variable):
        return (entity, variable) in {
            ("person", "input_a"),
            ("person", "input_b"),
        }

    def compute(self, entity, variable):
        self.calls.append((entity, variable))
        values = {
            ("person", "input_a"): np.array([1.0, 2.0, 3.0]),
            ("person", "input_b"): np.array([10.0, 20.0, 30.0]),
        }[(entity, variable)]
        return values, f"stub:{entity}.{variable}"

    def receipt(self):
        return {"provider": "stub"}


def _resolution_source():
    return {
        "person": pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "base": [5.0, 6.0, 7.0],
            }
        )
    }


def _resolution_registry(*names):
    specs = []
    for name in names:
        specs.append(
            TargetSpec(
                name=name,
                entity="person",
                measure=f"{name}_measure",
                value=1.0,
                source="test",
                metadata={"contract_target_id": name},
            )
        )
    return TargetRegistry(specs, country="uk")


def test_prepared_column_path_materializes_filtered_values():
    registry = TargetRegistry(
        [
            TargetSpec(
                name="adult_income",
                entity="person",
                measure="adult_income_measure",
                value=50.0,
                source="test",
                metadata={"contract_target_id": "adult_income"},
            )
        ],
        country="uk",
    )
    contract = {
        "adult_income": {
            "bindings": {
                "policyengine": {
                    "value_variable": "income",
                    "filters": [{"variable": "age", "operator": ">=", "value": 18}],
                }
            }
        }
    }
    adapter = StubAdapter()

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    assert adapter.tables["person"]["adult_income_measure"].tolist() == [
        0.0,
        20.0,
        30.0,
    ]


@pytest.mark.parametrize("fact_period", [2024, 2025])
@pytest.mark.parametrize("require_matching_fact_period", [None, False, True])
def test_existing_measure_respects_fact_guard_at_default_measurement_period(
    fact_period, require_matching_fact_period
):
    class ExistingMeasureAdapter(StubAdapter):
        def has_column(self, entity, variable):
            return variable in self.tables[entity]

    adapter = ExistingMeasureAdapter()
    adapter.set_column("person", "income_measure", [999.0, 999.0, 999.0])
    registry = TargetRegistry(
        [
            TargetSpec(
                name="income",
                entity="person",
                measure="income_measure",
                value=60.0,
                source="test",
                metadata={
                    "contract_target_id": "income",
                    "ledger_fact_period": str(fact_period),
                },
            )
        ],
        country="uk",
    )
    binding = {"value_variable": "income"}
    if require_matching_fact_period is not None:
        binding["require_matching_fact_period"] = require_matching_fact_period
    contract = {"income": {"bindings": {"policyengine": binding}}}

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    if require_matching_fact_period and fact_period != 2025:
        assert len(result.skipped) == 1
        assert "observation period '2024'" in result.skipped[0].reason
        assert "measurement period 2025" in result.skipped[0].reason
    else:
        assert not result.skipped
    expected = (
        [10.0, 20.0, 30.0]
        if require_matching_fact_period and fact_period == 2025
        else [999.0, 999.0, 999.0]
    )
    assert adapter.tables["person"]["income_measure"].tolist() == expected


def test_generic_provider_kinds_materialize_expected_columns():
    registry = TargetRegistry(
        [
            TargetSpec(
                name="cgt_taxpayers",
                entity="person",
                measure="cgt_taxpayer_measure",
                value=1.0,
                source="test",
                metadata={"contract_target_id": "cgt_taxpayers"},
            ),
            TargetSpec(
                name="affected_children",
                entity="household",
                measure="affected_children_measure",
                value=7.0,
                source="test",
                metadata={"contract_target_id": "affected_children"},
            ),
            TargetSpec(
                name="salary_sacrifice",
                entity="person",
                measure="salary_sacrifice_delta",
                value=-3.0,
                source="test",
                signed=True,
                metadata={"contract_target_id": "salary_sacrifice"},
            ),
        ],
        country="uk",
    )
    contract = {
        "cgt_taxpayers": {
            "bindings": {
                "policyengine": {
                    "kind": "parameter_gated_threshold",
                    "gate_parameter": "cgt.aea",
                    "gate_comparison": ">",
                    "gated_variable": "capital_gains",
                    "value_variable": "person_count",
                }
            }
        },
        "affected_children": {
            "bindings": {
                "policyengine": {
                    "kind": "baseline_flag_crosstab",
                    "from_entity": "household",
                    "affected_flag_variable": "affected",
                    "count_of": "children",
                }
            }
        },
        "salary_sacrifice": {
            "bindings": {
                "policyengine": {
                    "kind": "input_substitution_counterfactual",
                    "zeroed_input": "salary_sacrifice",
                    "folded_into": "employment_income",
                    "output_variable": "income_tax",
                    "output_delta": "baseline_minus_reform",
                }
            }
        },
    }
    adapter = StubAdapter()

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    assert adapter.tables["person"]["cgt_taxpayer_measure"].tolist() == [0.0, 0.0, 1.0]
    assert adapter.tables["household"]["affected_children_measure"].tolist() == [
        3.0,
        0.0,
        4.0,
    ]
    assert adapter.tables["person"]["salary_sacrifice_delta"].tolist() == [
        0.0,
        -1.0,
        -2.0,
    ]


def test_missing_materialization_inputs_are_reported_as_skips():
    registry = TargetRegistry(
        [
            TargetSpec(
                name="missing",
                entity="person",
                measure="missing_measure",
                value=1.0,
                source="test",
                metadata={"contract_target_id": "missing"},
            )
        ],
        country="uk",
    )
    contract = {
        "missing": {"bindings": {"policyengine": {"value_variable": "not_present"}}}
    }

    result = materialize_target_bindings(StubAdapter(), registry, contract, period=2025)

    assert len(result.skipped) == 1
    assert result.skipped[0].name == "missing"
    assert result.report()["skipped_count"] == 1


def test_resolve_target_measures_converges_over_multiple_rounds_without_frame_mutation():
    source = _resolution_source()
    before = {entity: table.copy(deep=True) for entity, table in source.items()}
    provider = StubMeasureProvider()

    resolution = resolve_target_measures(
        lambda: ResolutionAdapter(source),
        _resolution_registry("needs_input_a_and_b"),
        provider,
        period=2025,
    )

    assert set(resolution.measure_inputs) == {
        ("person", "input_a"),
        ("person", "input_b"),
    }
    assert len(resolution.receipt["rounds"]) == 3
    assert resolution.receipt["attached"] == {
        "person.input_a": "stub:person.input_a",
        "person.input_b": "stub:person.input_b",
    }
    for entity, table in source.items():
        pd.testing.assert_frame_equal(table, before[entity])


def test_resolve_target_measures_frees_each_rounds_probe_before_computing():
    """A probe adapter holds a copy of every entity table. Once a round's
    missing measures are known, its probe is freed, so the provider computes
    the next measures without it."""

    source = _resolution_source()
    probes: list[weakref.ref] = []

    def adapter_factory():
        adapter = ResolutionAdapter(source)
        probes.append(weakref.ref(adapter))
        return adapter

    class CountingProvider(StubMeasureProvider):
        def __init__(self):
            super().__init__()
            self.probes_alive_when_computing = []

        def compute(self, entity, variable):
            self.probes_alive_when_computing.append(
                sum(probe() is not None for probe in probes)
            )
            return super().compute(entity, variable)

    provider = CountingProvider()
    resolve_target_measures(
        adapter_factory,
        _resolution_registry("needs_input_a_and_b"),
        provider,
        period=2025,
    )

    assert provider.calls == [("person", "input_a"), ("person", "input_b")]
    assert provider.probes_alive_when_computing == [0, 0]


def test_resolve_target_measures_computes_shared_missing_key_once_per_round():
    source = _resolution_source()
    provider = StubMeasureProvider()

    resolve_target_measures(
        lambda: ResolutionAdapter(source),
        _resolution_registry("needs_input_a", "needs_input_a_again"),
        provider,
        period=2025,
    )

    assert provider.calls == [("person", "input_a")]


def test_resolve_target_measures_raises_when_provided_key_still_fails():
    class IgnoringAdapter(ResolutionAdapter):
        def column(self, entity, variable):
            if variable == "input_a":
                raise KeyError(f"{entity}.{variable}")
            return super().column(entity, variable)

    provider = StubMeasureProvider()

    with pytest.raises(
        MeasureResolutionError, match="remained unmaterializable"
    ) as error:
        resolve_target_measures(
            lambda: IgnoringAdapter(_resolution_source()),
            _resolution_registry("needs_input_a"),
            provider,
            period=2025,
        )

    assert error.value.receipt["attached"] == {"person.input_a": "stub:person.input_a"}
    assert error.value.receipt["skips"][-1]["name"] == "needs_input_a"


def test_resolve_target_measures_raises_on_no_progress_and_max_rounds():
    provider = StubMeasureProvider()

    with pytest.raises(MeasureResolutionError, match="does not know"):
        resolve_target_measures(
            lambda: ResolutionAdapter(_resolution_source()),
            TargetRegistry(
                [
                    TargetSpec(
                        name="unknown",
                        entity="person",
                        measure="unknown_measure",
                        value=1.0,
                        source="test",
                        metadata={"contract_target_id": "unknown"},
                    )
                ],
                country="uk",
            ),
            provider,
            period=2025,
            contract_targets={
                "unknown": {
                    "bindings": {
                        "policyengine": {"value_variable": "not_provider_known"}
                    }
                }
            },
        )

    with pytest.raises(MeasureResolutionError, match="did not converge"):
        resolve_target_measures(
            lambda: ResolutionAdapter(_resolution_source()),
            _resolution_registry("needs_input_a"),
            provider,
            period=2025,
            max_rounds=0,
        )


def test_assert_calibration_input_finite_reports_every_nan_float_column():
    class FrameLike:
        entities = ("person", "household")

        def __init__(self):
            self._tables = {
                "person": pd.DataFrame(
                    {
                        "ok": [1.0, 2.0],
                        "bad": [np.nan, 3.0],
                        "also_bad": [np.nan, np.nan],
                        "label": ["x", None],
                    }
                ),
                "household": pd.DataFrame({"bad": [np.nan]}),
            }

        def table(self, entity):
            return self._tables[entity]

    with pytest.raises(ValueError) as error:
        assert_calibration_input_finite(FrameLike())

    message = str(error.value)
    assert "person.bad: 1" in message
    assert "person.also_bad: 2" in message
    assert "household.bad: 1" in message
    assert "person.label" not in message


def test_assert_calibration_input_finite_noops_on_clean_frame():
    class CleanFrame:
        entities = ("person",)

        def table(self, entity):
            assert entity == "person"
            return pd.DataFrame({"value": [1.0], "label": ["x"]})

    assert_calibration_input_finite(CleanFrame())


def test_count_aliases_and_in_predicates_materialize_prepared_columns():
    registry = TargetRegistry(
        [
            TargetSpec(
                name="affected_households",
                entity="household",
                measure="affected_households_measure",
                value=2.0,
                source="test",
                metadata={"contract_target_id": "affected_households"},
            )
        ],
        country="uk",
    )
    contract = {
        "affected_households": {
            "bindings": {
                "policyengine": {
                    "value_variable": "household_count",
                    "filters": [
                        {
                            "variable": "children",
                            "operator": "in",
                            "value": [3.0, 4.0],
                        }
                    ],
                }
            }
        }
    }
    adapter = StubAdapter()

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    assert adapter.tables["household"]["affected_households_measure"].tolist() == [
        1.0,
        0.0,
        1.0,
    ]


def _single_spec_registry(entity: str = "person") -> TargetRegistry:
    return TargetRegistry(
        [
            TargetSpec(
                name="row",
                entity=entity,
                measure="row_measure",
                value=1.0,
                source="test",
                metadata={"contract_target_id": "row"},
            )
        ],
        country="uk",
    )


def _materialized(binding, entity="person"):
    adapter = StubAdapter()
    result = materialize_target_bindings(
        adapter,
        _single_spec_registry(entity),
        {"row": {"bindings": {"policyengine": binding}}},
        period=2025,
    )
    assert result.skipped == ()
    return adapter.tables[entity]["row_measure"].tolist()


def test_a_range_predicate_takes_the_lower_bound_and_leaves_the_upper():
    # The local age bands: [lower, upper).
    binding = {
        "value_variable": "person_count",
        "filters": [{"variable": "age", "lower": 16, "upper": 40}],
    }
    assert _materialized(binding) == [1.0, 1.0, 0.0]
    open_top = {
        "value_variable": "person_count",
        "filters": [{"variable": "age", "lower": 30}],
    }
    assert _materialized(open_top) == [0.0, 1.0, 1.0]


def test_an_in_list_predicate_matches_any_of_its_values():
    binding = {
        "value_variable": "household_count",
        "filters": [{"variable": "children", "in": [2.0, 4.0]}],
    }
    assert _materialized(binding, "household") == [0.0, 1.0, 1.0]


def test_a_value_expression_subtracts_as_well_as_adds():
    binding = {"value_expression": "income - baseline_tax + income"}
    assert _materialized(binding) == [19.0, 38.0, 57.0]
    adapter = StubAdapter()
    result = materialize_target_bindings(
        adapter,
        _single_spec_registry(),
        {"row": {"bindings": {"policyengine": {"value_expression": "income * 2"}}}},
        period=2025,
    )
    assert "unsupported value_expression" in result.skipped[0].reason


def test_a_value_expression_scales_a_name_by_a_positive_constant():
    # A rate applied to the base it taxes (microcosm#1418).
    binding = {"value_expression": "0.45 * income + 2 * baseline_tax"}
    assert _materialized(binding) == pytest.approx([6.5, 13.0, 19.5])
    assert expression_names("0.45 * income - age") == ("income", "age")
    for unsupported in (
        "income * 2",
        "0 * income",
        "0.0 * income",
        "2 *",
        "2 * 3",
        "2 * max(income, 0)",
        "2 * income * 3",
        "-2 * income",
    ):
        adapter = StubAdapter()
        result = materialize_target_bindings(
            adapter,
            _single_spec_registry(),
            {"row": {"bindings": {"policyengine": {"value_expression": unsupported}}}},
            period=2025,
        )
        assert "unsupported value_expression" in result.skipped[0].reason, unsupported


def test_a_value_expression_floors_a_sum_at_zero():
    # The one function the grammar admits (microcosm#1095).
    binding = {"value_expression": "max(baseline_tax - income + 15, 0)"}
    adapter = StubAdapter()
    result = materialize_target_bindings(
        adapter,
        _single_spec_registry(),
        {"row": {"bindings": {"policyengine": binding}}},
        period=2025,
    )
    assert "unsupported value_expression" in result.skipped[0].reason
    floored = {"value_expression": "income + max(baseline_tax - income, 0)"}
    assert _materialized(floored) == [10.0, 20.0, 30.0]
    assert _materialized({"value_expression": "max(income - age, 0)"}) == [
        0.0,
        0.0,
        0.0,
    ]
    for unsupported in (
        "max(income, 1)",
        "max(income - age)",
        "max + income",
        "-income",
        "income -",
        "min(income, 0)",
    ):
        adapter = StubAdapter()
        result = materialize_target_bindings(
            adapter,
            _single_spec_registry(),
            {"row": {"bindings": {"policyengine": {"value_expression": unsupported}}}},
            period=2025,
        )
        assert "unsupported value_expression" in result.skipped[0].reason, unsupported
    assert expression_names("income - max(age - income, 0) + income") == (
        "income",
        "age",
    )


def test_a_named_term_reads_its_leaves_and_its_nested_terms():
    terms = {
        "profit_after": "max(profit - relief, 0)",
        "total_after": "total - profit + profit_after",
    }
    columns = {
        "profit": np.array([10_700.37, 2_140.11, 0.0]),
        "relief": np.array([3_000.29, 5_000.0, 0.0]),
        "total": np.array([31_235.39, 9_247.12, 400.0]),
    }
    after = evaluate_named_term("profit_after", terms, columns.__getitem__)
    total = evaluate_named_term("total_after", terms, columns.__getitem__)

    # The same floats as the sums written out.
    former = np.maximum(columns["profit"] - columns["relief"], 0.0)
    assert np.array_equal(after, former)
    assert np.array_equal(total, columns["total"] - columns["profit"] + former)
    assert named_term_leaves("total_after", terms) == ("total", "profit", "relief")
    with pytest.raises(ValueError, match="refers to itself"):
        named_term_leaves("loop", {"loop": "income + loop"})


def test_a_predicate_with_a_period_or_price_basis_it_cannot_honour_refuses():
    binding = {
        "value_variable": "person_count",
        "filters": [
            {
                "variable": "income",
                "operator": ">",
                "value": 15,
                "input_period": "dataset",
            }
        ],
    }
    adapter = StubAdapter()
    result = materialize_target_bindings(
        adapter,
        _single_spec_registry(),
        {"row": {"bindings": {"policyengine": binding}}},
        period=2025,
    )
    assert [skip.name for skip in result.skipped] == ["row"]
    assert "does not honour" in result.skipped[0].reason


def _banded_registry(*, count_measure: bool = True) -> TargetRegistry:
    """Three adjacent income bands over one contract target."""

    specs = []
    for lower, label in ((0, "0"), (20, "20"), (40, "40")):
        specs.append(
            TargetSpec(
                name=f"band_{label}",
                entity="person",
                measure=f"income_band_{label}",
                value=1.0,
                source="test",
                family="hmrc_spi",
                metadata={
                    "contract_target_id": "spi.income_by_band",
                    "ledger_filter_total_income_lower_bound": str(lower),
                },
            )
        )
    return TargetRegistry(specs, country="uk")


_BANDED_CONTRACT = {
    "spi.income_by_band": {
        "bindings": {
            "policyengine": {
                "value_variable": "person_count",
                "groupby_variable": "income",
                "from_entity": "person",
            }
        }
    }
}


def test_bands_slice_the_population_and_partition_it():
    adapter = StubAdapter()
    registry = _banded_registry()

    result = materialize_target_bindings(
        adapter, registry, _BANDED_CONTRACT, period=2025
    )

    assert result.skipped == ()
    # income is [10, 20, 30]; bands are [0,20), [20,40), [40,inf).
    assert list(adapter.tables["person"]["income_band_0"]) == [1.0, 0.0, 0.0]
    assert list(adapter.tables["person"]["income_band_20"]) == [0.0, 1.0, 1.0]
    assert list(adapter.tables["person"]["income_band_40"]) == [0.0, 0.0, 0.0]
    # Every record lands in exactly one band: the bands partition the surface.
    total = sum(
        adapter.tables["person"][f"income_band_{label}"] for label in ("0", "20", "40")
    )
    assert list(total) == [1.0, 1.0, 1.0]


def test_band_measures_leave_the_full_relief_group_out():
    """A declarer-only band row filters on the trading allowance carrier
    (microcosm#1439): a fully relieved trader counts in no band, and the bands
    still partition everyone else."""

    adapter = StubAdapter()
    adapter.tables["person"]["trading_allowance_full_relief"] = np.array(
        [False, True, False]
    )
    binding = _BANDED_CONTRACT["spi.income_by_band"]["bindings"]["policyengine"]
    contract = {
        "spi.income_by_band": {
            "bindings": {
                "policyengine": {
                    **binding,
                    "filters": [
                        {"variable": "trading_allowance_full_relief", "equals": False}
                    ],
                }
            }
        }
    }

    result = materialize_target_bindings(
        adapter, _banded_registry(), contract, period=2025
    )

    assert result.skipped == ()
    # income is [10, 20, 30]; the second person is fully relieved.
    assert list(adapter.tables["person"]["income_band_0"]) == [1.0, 0.0, 0.0]
    assert list(adapter.tables["person"]["income_band_20"]) == [0.0, 0.0, 1.0]
    assert list(adapter.tables["person"]["income_band_40"]) == [0.0, 0.0, 0.0]


def test_band_measures_are_roster_invariant_under_sibling_exclusion():
    registry = _banded_registry()
    full_adapter = StubAdapter()

    result = materialize_target_bindings(
        full_adapter, registry, _BANDED_CONTRACT, period=2025
    )

    assert result.skipped == ()
    snapshots = {
        label: full_adapter.tables["person"][f"income_band_{label}"].copy()
        for label in ("0", "20", "40")
    }

    middle_pruned = TargetRegistry(
        [spec for spec in registry.specs if spec.name != "band_20"],
        country="uk",
    )
    middle_adapter = StubAdapter()

    result = materialize_target_bindings(
        middle_adapter,
        middle_pruned,
        _BANDED_CONTRACT,
        period=2025,
        band_edge_registry=registry,
    )

    assert result.skipped == ()
    for label in ("0", "40"):
        assert np.array_equal(
            middle_adapter.tables["person"][f"income_band_{label}"],
            snapshots[label],
        )

    top_pruned = TargetRegistry(
        [spec for spec in registry.specs if spec.name != "band_40"],
        country="uk",
    )
    top_adapter = StubAdapter()

    result = materialize_target_bindings(
        top_adapter,
        top_pruned,
        _BANDED_CONTRACT,
        period=2025,
        band_edge_registry=registry,
    )

    assert result.skipped == ()
    for label in ("0", "20"):
        assert np.array_equal(
            top_adapter.tables["person"][f"income_band_{label}"],
            snapshots[label],
        )


def test_adjacent_bands_are_not_identical():
    # The regression that would have caught the unsliced-measure defect:
    # before banding was implemented every band returned the same unsliced
    # column, so two adjacent bands compared equal.
    adapter = StubAdapter()
    materialize_target_bindings(
        adapter, _banded_registry(), _BANDED_CONTRACT, period=2025
    )

    assert not np.array_equal(
        adapter.tables["person"]["income_band_0"],
        adapter.tables["person"]["income_band_20"],
    )


def test_published_range_labels_band_in_model_units():
    adapter = StubAdapter()
    # Monthly published bands, annual model values: "£1.01 to £2.00" x12
    # covers [12.12, 24.12) and the sibling opens at 24.12.
    registry = TargetRegistry(
        [
            TargetSpec(
                name="award_low",
                entity="person",
                measure="award_low",
                value=1.0,
                source="test",
                family="dwp_universal_credit",
                metadata={
                    "contract_target_id": "uc.award_bands",
                    "ledger_filter_family_type": "Single, no children",
                    "ledger_filter_monthly_award_bands": "£1.01 to £2.00",
                },
            ),
            TargetSpec(
                name="award_high",
                entity="person",
                measure="award_high",
                value=1.0,
                source="test",
                family="dwp_universal_credit",
                metadata={
                    "contract_target_id": "uc.award_bands",
                    "ledger_filter_monthly_award_bands": "£2.01 to £3.00",
                },
            ),
        ],
        country="uk",
    )
    contract = {
        "uc.award_bands": {
            "bindings": {
                "policyengine": {
                    "value_variable": "person_count",
                    "groupby_variable": "income",
                    "from_entity": "person",
                    "band_period_factor": 12,
                }
            }
        }
    }

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    # income is [10, 20, 30]: only 20 falls inside [12.12, 24.12).
    assert list(adapter.tables["person"]["award_low"]) == [0.0, 1.0, 0.0]
    assert list(adapter.tables["person"]["award_high"]) == [0.0, 0.0, 1.0]


def test_published_range_label_edges_survive_sibling_exclusion():
    registry = TargetRegistry(
        [
            TargetSpec(
                name="award_low",
                entity="person",
                measure="award_low",
                value=1.0,
                source="test",
                family="dwp_universal_credit",
                metadata={
                    "contract_target_id": "uc.award_bands",
                    "ledger_filter_family_type": "Single, no children",
                    "ledger_filter_monthly_award_bands": "£1.01 to £2.00",
                },
            ),
            TargetSpec(
                name="award_high",
                entity="person",
                measure="award_high",
                value=1.0,
                source="test",
                family="dwp_universal_credit",
                metadata={
                    "contract_target_id": "uc.award_bands",
                    "ledger_filter_monthly_award_bands": "£2.01 to £3.00",
                },
            ),
        ],
        country="uk",
    )
    contract = {
        "uc.award_bands": {
            "bindings": {
                "policyengine": {
                    "value_variable": "person_count",
                    "groupby_variable": "income",
                    "from_entity": "person",
                    "band_period_factor": 12,
                }
            }
        }
    }
    pruned = TargetRegistry(
        [spec for spec in registry.specs if spec.name != "award_high"],
        country="uk",
    )
    adapter = StubAdapter()

    result = materialize_target_bindings(
        adapter,
        pruned,
        contract,
        period=2025,
        band_edge_registry=registry,
    )

    assert result.skipped == ()
    assert list(adapter.tables["person"]["award_low"]) == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("inclusive", [True, False])
def test_declared_finite_band_ceiling_does_not_absorb_unbound_source_tail(inclusive):
    """DWP's finite £2400.01–2500 row excludes its separate £2500.01+ row."""
    adapter = StubAdapter()
    adapter.tables["person"]["income"] = np.array(
        [np.nextafter(30_000.0, -np.inf), 30_000.0, np.nextafter(30_000.0, np.inf)]
    )
    spec = TargetSpec(
        name="finite_top",
        entity="person",
        measure="finite_top",
        value=1.0,
        source="DWP Monthly Award Amount (payment bands)",
        metadata={
            "contract_target_id": "uc.finite_bands",
            "ledger_filter_monthly_award_bands": "£2400.01 to £2500.00",
        },
    )
    registry = TargetRegistry([spec], country="uk")
    contract = {
        "uc.finite_bands": {
            "bindings": {
                "policyengine": {
                    "value_variable": "person_count",
                    "groupby_variable": "income",
                    "from_entity": "person",
                    "band_period_factor": 12,
                    "band_upper_bound": 2500,
                    "band_upper_bound_inclusive": inclusive,
                }
            }
        }
    }
    result = materialize_target_bindings(adapter, registry, contract, period=2025)
    assert not result.skipped
    assert adapter.tables["person"]["finite_top"].tolist() == [1, int(inclusive), 0]


@pytest.mark.parametrize(
    "bound_fields",
    [
        {"band_upper_bound": 2500},
        {"band_upper_bound_inclusive": True},
        {"band_upper_bound": np.inf, "band_upper_bound_inclusive": True},
        {"band_upper_bound": 0, "band_upper_bound_inclusive": True},
        {"band_upper_bound": 2500, "band_upper_bound_inclusive": "yes"},
        {
            "band_upper_bound": 2500,
            "band_upper_bound_inclusive": True,
            "band_period_factor": 0,
        },
    ],
)
def test_invalid_declared_band_ceiling_refuses_materialization(bound_fields):
    from copy import deepcopy

    contract = deepcopy(_BANDED_CONTRACT)
    target_id = _banded_registry().specs[0].metadata["contract_target_id"]
    contract[target_id]["bindings"]["policyengine"].update(bound_fields)
    result = materialize_target_bindings(
        StubAdapter(), _banded_registry(), contract, period=2025
    )
    assert result.skipped
    assert all("band_upper_bound" in skip.reason for skip in result.skipped)


def test_band_bounds_refuse_a_spec_absent_from_the_band_edge_register():
    # A register that cannot bound a spec is a wrong-register problem for the
    # whole run: it must propagate as a refusal, never degrade into a skipped
    # target that quietly drops out of the solve (#803 review finding 2).
    registry = TargetRegistry([_banded_registry().specs[0]], country="uk")
    adapter = StubAdapter()

    with pytest.raises(
        BandEdgeCoverageError,
        match="absent from its contract target's band-edge set",
    ):
        materialize_target_bindings(
            adapter,
            registry,
            _BANDED_CONTRACT,
            period=2025,
            band_edge_registry=TargetRegistry([], country="uk"),
        )

    assert "income_band_0" not in adapter.tables["person"]


def test_resolve_target_measures_threads_the_band_edge_registry():
    class BandedInputProvider(StubMeasureProvider):
        def compute(self, entity, variable):
            assert (entity, variable) == ("person", "input_a")
            return np.array([1.0, 2.0, 3.0]), "stub:person.input_a"

    source = {
        "person": pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "income": [10.0, 20.0, 30.0],
            }
        )
    }
    registry = _banded_registry()
    pruned = TargetRegistry(
        [spec for spec in registry.specs if spec.name != "band_20"],
        country="uk",
    )
    probes = []

    def adapter_factory():
        adapter = ResolutionAdapter(source)
        probes.append(adapter)
        return adapter

    resolution = resolve_target_measures(
        adapter_factory,
        pruned,
        BandedInputProvider(),
        period=2025,
        contract_targets={
            "spi.income_by_band": {
                "bindings": {
                    "policyengine": {
                        "value_variable": "input_a",
                        "groupby_variable": "income",
                        "from_entity": "person",
                    }
                }
            }
        },
        band_edge_registry=registry,
    )

    assert resolution.receipt["attached"] == {"person.input_a": "stub:person.input_a"}
    assert list(probes[-1].tables["person"]["income_band_0"]) == [1.0, 0.0, 0.0]
    assert list(probes[-1].tables["person"]["income_band_40"]) == [0.0, 0.0, 0.0]


def test_unreadable_band_is_skipped_not_silently_unsliced():
    adapter = StubAdapter()
    registry = TargetRegistry(
        [
            TargetSpec(
                name="mystery_band",
                entity="person",
                measure="mystery_band",
                value=1.0,
                source="test",
                family="hmrc_spi",
                metadata={
                    "contract_target_id": "spi.income_by_band",
                    "ledger_filter_total_income_band": "not a range",
                },
            )
        ],
        country="uk",
    )

    result = materialize_target_bindings(
        adapter, registry, _BANDED_CONTRACT, period=2025
    )

    assert [skip.name for skip in result.skipped] == ["mystery_band"]
    assert "no readable band edge" in result.skipped[0].reason
    assert "mystery_band" not in adapter.tables["person"]


def test_entity_count_binding_yields_the_unit_indicator():
    # An entity-count value_variable with no count_of column counts records:
    # the shape every two-child-limit household reference needs. Those
    # references previously put a prose label in count_of, which the provider
    # then looked up as a column and failed on.
    adapter = StubAdapter()
    registry = TargetRegistry(
        [
            TargetSpec(
                name="affected",
                entity="household",
                measure="affected_households",
                value=1.0,
                source="test",
                family="dwp_two_child_limit",
                metadata={"contract_target_id": "tcl.households"},
            )
        ],
        country="uk",
    )
    contract = {
        "tcl.households": {
            "bindings": {
                "policyengine": {
                    "kind": "baseline_flag_crosstab",
                    "affected_flag_variable": "affected",
                    "value_variable": "household_count",
                    "from_entity": "household",
                }
            }
        }
    }

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    assert list(adapter.tables["household"]["affected_households"]) == [1.0, 0.0, 1.0]


def test_crosstab_counts_a_real_value_variable_per_record():
    adapter = StubAdapter()
    registry = TargetRegistry(
        [
            TargetSpec(
                name="children",
                entity="household",
                measure="affected_children",
                value=1.0,
                source="test",
                family="dwp_two_child_limit",
                metadata={"contract_target_id": "tcl.children"},
            )
        ],
        country="uk",
    )
    contract = {
        "tcl.children": {
            "bindings": {
                "policyengine": {
                    "kind": "baseline_flag_crosstab",
                    "affected_flag_variable": "affected",
                    "count_of": "affected_children",
                    "value_variable": "children",
                    "from_entity": "household",
                }
            }
        }
    }

    materialize_target_bindings(adapter, registry, contract, period=2025)

    # children is [3, 2, 4], masked by affected [1, 0, 1].
    assert list(adapter.tables["household"]["affected_children"]) == [3.0, 0.0, 4.0]


def _two_filter_registry(*, matching: bool) -> TargetRegistry:
    """Bands whose specs carry a second, competing band-like filter.

    ``matching`` decides whether the income filter's key relates to the
    binding's ``groupby_variable``; when it does not, neither candidate can be
    attributed and the edge must refuse rather than be guessed.
    """

    income_key = (
        "ledger_filter_income_lower_bound"
        if matching
        else "ledger_filter_total_income_lower_bound"
    )
    specs = []
    for lower, age_lower, label in ((0, 16, "0"), (20, 30, "20")):
        specs.append(
            TargetSpec(
                name=f"band_{label}",
                entity="person",
                measure=f"income_band_{label}",
                value=1.0,
                source="test",
                family="hmrc_spi",
                metadata={
                    "contract_target_id": "spi.income_by_band",
                    income_key: str(lower),
                    "ledger_filter_age_lower_bound": str(age_lower),
                },
            )
        )
    return TargetRegistry(specs, country="uk")


def test_band_edges_follow_the_groupby_variable_not_alphabetical_order():
    # "age" sorts before "income", so the alphabetically-first key would have
    # sliced the income measure on age edges: distinct, plausible, and wrong.
    adapter = StubAdapter()

    result = materialize_target_bindings(
        adapter, _two_filter_registry(matching=True), _BANDED_CONTRACT, period=2025
    )

    assert result.skipped == ()
    # income is [10, 20, 30]; income bands are [0,20) and [20,inf).
    assert list(adapter.tables["person"]["income_band_0"]) == [1.0, 0.0, 0.0]
    assert list(adapter.tables["person"]["income_band_20"]) == [0.0, 1.0, 1.0]


def test_unattributable_band_filters_refuse_rather_than_guess():
    adapter = StubAdapter()

    with pytest.raises(ValueError) as error:
        materialize_target_bindings(
            adapter,
            _two_filter_registry(matching=False),
            _BANDED_CONTRACT,
            period=2025,
        )

    message = str(error.value)
    assert "band-like Ledger filters" in message
    assert "ledger_filter_age_lower_bound" in message
    assert "band_filter_dimension" in message


def test_declared_band_filter_dimension_breaks_the_tie():
    adapter = StubAdapter()
    contract = {
        "spi.income_by_band": {
            "bindings": {
                "policyengine": {
                    **_BANDED_CONTRACT["spi.income_by_band"]["bindings"][
                        "policyengine"
                    ],
                    "band_filter_dimension": "total_income",
                }
            }
        }
    }

    result = materialize_target_bindings(
        adapter, _two_filter_registry(matching=False), contract, period=2025
    )

    assert result.skipped == ()
    assert list(adapter.tables["person"]["income_band_0"]) == [1.0, 0.0, 0.0]
    assert list(adapter.tables["person"]["income_band_20"]) == [0.0, 1.0, 1.0]


def _geography_predicate_registry(predicate: str | None) -> TargetRegistry:
    metadata = {"contract_target_id": "adult_income"}
    if predicate is not None:
        metadata["geography_predicate"] = predicate
    return TargetRegistry(
        [
            TargetSpec(
                name="adult_income@LONDON",
                entity="person",
                measure="adult_income@LONDON",
                value=50.0,
                source="test",
                metadata=metadata,
            )
        ],
        country="uk",
    )


_ADULT_INCOME_CONTRACT = {
    "adult_income": {
        "bindings": {
            "policyengine": {
                "value_variable": "income",
                "filters": [{"variable": "age", "operator": ">=", "value": 18}],
            }
        }
    }
}


def test_geography_predicate_scopes_a_shared_binding_to_one_reference():
    adapter = StubAdapter()
    adapter.tables["person"]["region"] = np.array(["LONDON", "LONDON", "WALES"])
    registry = _geography_predicate_registry(
        json.dumps({"variable": "region", "operator": "==", "value": "LONDON"})
    )
    result = materialize_target_bindings(
        adapter, registry, _ADULT_INCOME_CONTRACT, period=2025
    )
    assert result.skipped == ()
    # The contract's age filter still applies; the predicate removes the
    # Welsh adult, and nothing in the contract itself changed.
    assert adapter.tables["person"]["adult_income@LONDON"].tolist() == [
        0.0,
        20.0,
        0.0,
    ]
    assert _ADULT_INCOME_CONTRACT["adult_income"]["bindings"]["policyengine"][
        "filters"
    ] == [{"variable": "age", "operator": ">=", "value": 18}]


def test_reference_without_geography_predicate_is_untouched():
    adapter = StubAdapter()
    registry = _geography_predicate_registry(None)
    result = materialize_target_bindings(
        adapter, registry, _ADULT_INCOME_CONTRACT, period=2025
    )
    assert result.skipped == ()
    assert adapter.tables["person"]["adult_income@LONDON"].tolist() == [
        0.0,
        20.0,
        30.0,
    ]


@pytest.mark.parametrize(
    "predicate, message",
    [
        ("{not json", "not valid JSON"),
        (json.dumps(["region"]), "must be a predicate object"),
        (json.dumps({"operator": "==", "value": "LONDON"}), "naming a variable"),
    ],
)
def test_malformed_geography_predicate_refuses_materialization(predicate, message):
    adapter = StubAdapter()
    registry = _geography_predicate_registry(predicate)
    with pytest.raises(ValueError, match=message):
        materialize_target_bindings(
            adapter, registry, _ADULT_INCOME_CONTRACT, period=2025
        )


def test_geography_predicate_refuses_provider_bindings():
    adapter = StubAdapter()
    registry = _geography_predicate_registry(
        json.dumps({"variable": "region", "operator": "==", "value": "LONDON"})
    )
    contract = {
        "adult_income": {
            "bindings": {
                "policyengine": {
                    "kind": "input_substitution_counterfactual",
                    "zeroed_input": "salary_sacrifice",
                    "output_variable": "baseline_tax",
                }
            }
        }
    }
    with pytest.raises(ValueError, match="cannot scope a provider binding"):
        materialize_target_bindings(adapter, registry, contract, period=2025)


def test_geography_predicate_must_project_to_the_reference_entity():
    adapter = StubAdapter()
    adapter.tables["person"]["region"] = np.array(["LONDON", "LONDON", "WALES"])
    registry = _geography_predicate_registry(
        json.dumps(
            {
                "entity": "household",
                "variable": "region",
                "operator": "==",
                "value": "LONDON",
                "reduce": "any",
                "map_to": "household",
            }
        )
    )
    # The reference measures persons; a predicate projected to households
    # would produce a mask of the wrong length, so it refuses up front.
    with pytest.raises(ValueError, match="projects to 'household'"):
        materialize_target_bindings(
            adapter, registry, _ADULT_INCOME_CONTRACT, period=2025
        )


def _gated_band_registry(*, predicate: str | None) -> TargetRegistry:
    """Two size-band rows of one gated contract target, optionally area-scoped."""

    specs = []
    for lower in (6_000, 15_000):
        metadata = {
            "contract_target_id": "cgt_gains_band",
            "ledger_filter_capital_gains_lower_bound": str(lower),
        }
        if predicate is not None:
            metadata["geography_predicate"] = predicate
        specs.append(
            TargetSpec(
                name=f"cgt_gains_band_{lower}",
                entity="person",
                measure=f"cgt_gains_band_{lower}",
                value=1.0,
                source="test",
                metadata=metadata,
            )
        )
    return TargetRegistry(specs, country="uk")


_GATED_BAND_CONTRACT = {
    "cgt_gains_band": {
        "bindings": {
            "policyengine": {
                "kind": "parameter_gated_threshold",
                "gate_parameter": "cgt.aea",
                "gate_comparison": ">",
                "gated_variable": "capital_gains",
                "value_variable": "capital_gains",
                "groupby_variable": "capital_gains",
                "filters": [{"variable": "age", "operator": ">=", "value": 18}],
            }
        }
    }
}


def test_filter_aware_provider_applies_filters_band_and_geography_predicate():
    # A gated provider used to publish its whole gated population no matter
    # what the binding's filters said; a size-band or region row bound to it
    # would then carry the national value. The mask now composes: gate, then
    # filters, then band, then the fan-out predicate.
    adapter = StubAdapter()
    adapter.tables["person"]["capital_gains"] = np.array([0.0, 8_000.0, 20_000.0])
    adapter.tables["person"]["region"] = np.array(["LONDON", "LONDON", "WALES"])

    unscoped = materialize_target_bindings(
        adapter, _gated_band_registry(predicate=None), _GATED_BAND_CONTRACT, period=2025
    )
    assert unscoped.skipped == ()
    # Person 1 is below the gate (0 < 6,000) and under 18; person 2 sits in
    # [6,000, 15,000); person 3 in [15,000, inf).
    np.testing.assert_array_equal(
        adapter.tables["person"]["cgt_gains_band_6000"], [0.0, 8_000.0, 0.0]
    )
    np.testing.assert_array_equal(
        adapter.tables["person"]["cgt_gains_band_15000"], [0.0, 0.0, 20_000.0]
    )

    scoped = materialize_target_bindings(
        adapter,
        _gated_band_registry(
            predicate=json.dumps(
                {"variable": "region", "operator": "==", "value": "LONDON"}
            )
        ),
        _GATED_BAND_CONTRACT,
        period=2025,
    )
    assert scoped.skipped == ()
    np.testing.assert_array_equal(
        adapter.tables["person"]["cgt_gains_band_6000"], [0.0, 8_000.0, 0.0]
    )
    # The only person in the top band lives in Wales, so London's row is empty
    # rather than the national value.
    np.testing.assert_array_equal(
        adapter.tables["person"]["cgt_gains_band_15000"], [0.0, 0.0, 0.0]
    )


def test_filter_aware_provider_without_filters_is_unchanged():
    adapter = StubAdapter()
    registry = TargetRegistry(
        [
            TargetSpec(
                name="cgt_taxpayers",
                entity="person",
                measure="cgt_taxpayer_measure",
                value=1.0,
                source="test",
                metadata={"contract_target_id": "cgt_taxpayers"},
            )
        ],
        country="uk",
    )
    contract = {
        "cgt_taxpayers": {
            "bindings": {
                "policyengine": {
                    "kind": "parameter_gated_threshold",
                    "gate_parameter": "cgt.aea",
                    "gate_comparison": ">",
                    "gated_variable": "capital_gains",
                    "value_variable": "person_count",
                }
            }
        }
    }
    result = materialize_target_bindings(adapter, registry, contract, period=2025)
    assert result.skipped == ()
    np.testing.assert_array_equal(
        adapter.tables["person"]["cgt_taxpayer_measure"], [0.0, 0.0, 1.0]
    )


# microcosm#1069 c11: counterfactual measures resolve through the provider.
class CounterfactualAdapter(ResolutionAdapter):
    def counterfactual_delta(self, binding, period):
        column = counterfactual_column(binding)
        if column in self.tables["person"]:
            return np.asarray(self.tables["person"][column])
        raise ValueError(
            "frame does not carry precomputed counterfactual delta "
            f"{binding['metric_name']!r}"
        )


_RELIEF_BINDING = {
    "metric_name": "hmrc/relief",
    "kind": "input_substitution_counterfactual",
    "zeroed_input": "salary_sacrifice",
    "folded_into": "pay",
    "output_variable": "tax",
    "output_delta": "counterfactual_minus_baseline",
    "from_entity": "person",
}


class CounterfactualProvider:
    contract_targets = {"relief": {"bindings": {"policyengine": _RELIEF_BINDING}}}

    def __init__(self):
        self.calls = []

    def knows(self, entity, variable):
        return False

    def compute(self, entity, variable):
        raise AssertionError("a counterfactual measure is not a column compute")

    def counterfactual_delta(self, binding, period):
        self.calls.append((binding["metric_name"], period))
        return np.array([0.0, 30.0, 60.0]), "stub counterfactual"


def test_counterfactual_column_is_slash_free():
    assert (
        counterfactual_column(
            {"metric_name": "hmrc/salary_sacrifice_employer_nics_relief"}
        )
        == "counterfactual_delta__hmrc_salary_sacrifice_employer_nics_relief"
    )


def test_resolve_target_measures_routes_counterfactual_deltas_through_the_provider():
    provider = CounterfactualProvider()

    resolution = resolve_target_measures(
        lambda: CounterfactualAdapter(_resolution_source()),
        _resolution_registry("relief"),
        provider,
        period=2025,
    )

    key = ("person", "counterfactual_delta__hmrc_relief")
    assert set(resolution.measure_inputs) == {key}
    np.testing.assert_array_equal(resolution.measure_inputs[key], [0.0, 30.0, 60.0])
    assert provider.calls == [("hmrc/relief", 2025)]
    assert resolution.receipt["attached"] == {
        "person.counterfactual_delta__hmrc_relief": "stub counterfactual"
    }


def test_counterfactual_skips_refuse_without_a_provider_route():
    class NoRouteProvider(StubMeasureProvider):
        contract_targets = CounterfactualProvider.contract_targets

    with pytest.raises(MeasureResolutionError, match="counterfactual target measure"):
        resolve_target_measures(
            lambda: CounterfactualAdapter(_resolution_source()),
            _resolution_registry("relief"),
            NoRouteProvider(),
            period=2025,
        )


def _whole_pence_award_bands(binding_extra=None, *, top_band=True):
    labels = {
        "award_low": "£0.01 to £100.00",
        "award_mid": "£100.01 to £200.00",
    }
    if top_band:
        labels["award_top"] = "£200.01 or over"
    registry = TargetRegistry(
        [
            TargetSpec(
                name=name,
                entity="person",
                measure=name,
                value=1.0,
                source="test",
                family="dwp_universal_credit",
                metadata={
                    "contract_target_id": "uc.award_bands",
                    "ledger_filter_monthly_award_amount_bands": label,
                },
            )
            for name, label in labels.items()
        ],
        country="uk",
    )
    contract = {
        "uc.award_bands": {
            "bindings": {
                "policyengine": {
                    "value_variable": "person_count",
                    "groupby_variable": "income",
                    "from_entity": "person",
                    "band_period_factor": 12,
                    **(binding_extra or {}),
                }
            }
        }
    }
    adapter = StubAdapter()
    # Annual awards: none; a penny a month, exact and with float noise;
    # GBP 100.00 a month; a sub-penny GBP 100.005 a month; GBP 100.01;
    # GBP 200.00; GBP 200.01; a large award.
    adapter.tables["person"] = {
        "income": np.array(
            [
                0.0,
                0.12,
                0.12 - 1e-9,
                1_200.0,
                1_200.06,
                1_200.12,
                2_400.0,
                2_400.12,
                1e6,
            ]
        )
    }
    return adapter, registry, contract


def test_whole_pence_bands_close_at_the_next_band_less_a_penny():
    """microcosm#1095: DWP's award bands read as (lower - £0.01, next lower -
    £0.01] in whole pence, so a penny a month lands in the bottom band."""

    adapter, registry, contract = _whole_pence_award_bands(
        {"band_semantics": "whole_pence_upper_closed"}
    )

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    person = adapter.tables["person"]
    assert list(person["award_low"]) == [0, 1, 1, 1, 0, 0, 0, 0, 0]
    assert list(person["award_mid"]) == [0, 0, 0, 0, 1, 1, 1, 0, 0]
    assert list(person["award_top"]) == [0, 0, 0, 0, 0, 0, 0, 1, 1]


def test_undeclared_bands_keep_their_half_open_reading():
    """Without band_semantics the same bands stay half-open [lower, upper),
    the reading every other banded binding keeps. It is float-fragile on
    pence edges: the penny-a-month award with float noise falls below the
    bottom band, and GBP 100.01 a month (1,200.12 a year) stays in the bottom
    band because 100.01 x 12 rounds just above 1,200.12."""

    adapter, registry, contract = _whole_pence_award_bands()

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    person = adapter.tables["person"]
    assert list(person["award_low"]) == [0, 1, 0, 1, 1, 1, 0, 0, 0]
    assert list(person["award_mid"]) == [0, 0, 0, 0, 0, 0, 1, 0, 0]
    assert list(person["award_top"]) == [0, 0, 0, 0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"band_semantics": "whole_pounds"}, "unknown band_semantics"),
        (
            {
                "band_semantics": "whole_pence_upper_closed",
                "band_upper_bound": 200,
                "band_upper_bound_inclusive": True,
            },
            "declare no band_upper_bound_inclusive",
        ),
    ],
)
def test_whole_pence_bands_refuse_undeclared_readings(extra, message):
    adapter, registry, contract = _whole_pence_award_bands(extra)

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert len(result.skipped) == 3
    assert all(message in skip.reason for skip in result.skipped)


def test_whole_pence_bands_close_the_last_bound_band_at_its_declared_top():
    """Where the top-coded category is not bound, band_upper_bound closes the
    last bound band, so it does not absorb the awards above it."""

    semantics = {"band_semantics": "whole_pence_upper_closed"}
    adapter, registry, contract = _whole_pence_award_bands(
        {**semantics, "band_upper_bound": 200}, top_band=False
    )

    result = materialize_target_bindings(adapter, registry, contract, period=2025)

    assert result.skipped == ()
    person = adapter.tables["person"]
    assert list(person["award_low"]) == [0, 1, 1, 1, 0, 0, 0, 0, 0]
    # GBP 200.00 a month is the last award in the band.
    assert list(person["award_mid"]) == [0, 0, 0, 0, 1, 1, 1, 0, 0]

    # Without the bound, the last band runs on and takes the top awards.
    adapter, registry, contract = _whole_pence_award_bands(semantics, top_band=False)
    materialize_target_bindings(adapter, registry, contract, period=2025)
    assert list(adapter.tables["person"]["award_mid"]) == [0, 0, 0, 0, 1, 1, 1, 1, 1]

    # A bound at or below a band's lower edge is refused.
    adapter, registry, contract = _whole_pence_award_bands(
        {**semantics, "band_upper_bound": 100}, top_band=False
    )
    result = materialize_target_bindings(adapter, registry, contract, period=2025)
    assert [skip.reason for skip in result.skipped if "band_upper_bound" in skip.reason]
