"""The release tool and the recertification scorer share three rules; check them.

``microcosm.data.compatibility_recertification`` holds the signed-component
rule that scores SOI rows, the population-aggregate formulas a batch engine
refuses, and the walker that reads which of them an engine computed. The data
shard cannot import the tool, so the tool reads all three from it
(microcosm#1585). These tests hold the tool's names to the shared rules, and
the walker to each tool's former behaviour.

Two SOI rules run the other way: the scorer keeps its own copies of the
tool's no-op ledger filter rule and of the EITC masks the tool's SOI slice
applies (microcosm#880), so these tests also hold each copy to the tool's
function over generated rows.
"""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.data import compatibility_recertification as recert
from test_support.microcosm_build.us_post_export_scoring import _load_builder_module


@pytest.fixture(scope="module")
def release_tool():
    return _load_builder_module()


@pytest.fixture(scope="module")
def recertification_tool():
    import tools.build_us_compatibility_recertification as tool

    return tool


def test_population_aggregate_variables_are_the_release_tools(release_tool):
    assert recert.POPULATION_AGGREGATE_VARIABLES == (
        release_tool.US_POPULATION_AGGREGATE_VARIABLES
    )
    assert set(recert.STATE_AGGREGATE_VARIABLES) <= set(
        release_tool.US_POPULATION_AGGREGATE_VARIABLES
    )


def test_the_release_tool_reads_the_shared_rules(release_tool):
    assert (
        release_tool.US_POPULATION_AGGREGATE_VARIABLES
        is recert.POPULATION_AGGREGATE_VARIABLES
    )
    assert release_tool._signed_component is recert.signed_component
    assert release_tool._engine_known_periods is recert.engine_known_periods


def test_each_tool_walks_in_its_own_mode(release_tool, recertification_tool):
    """The release tool walks every engine it reaches and raises on a variable
    an engine does not define; the recertification tool reads the root alone
    and skips such a variable, as their copies did at 90e4d94e7."""

    aggregates = ("household_income_decile", "medicaid_slcsp_state_denominator")

    def engine(known, **links):
        def get_holder(name):
            if name not in aggregates:
                raise KeyError(name)
            return SimpleNamespace(get_known_periods=lambda: known.get(name, []))

        return SimpleNamespace(
            get_holder=get_holder,
            tax_benefit_system=SimpleNamespace(variables=set(aggregates)),
            **links,
        )

    branch = engine({"household_income_decile": [2025]})
    root = engine({"medicaid_slcsp_state_denominator": [2024]}, branches={"b": branch})
    assert release_tool._engine_known_periods(root, aggregates) == {
        ("household_income_decile", "2025"),
        ("medicaid_slcsp_state_denominator", "2024"),
    }
    with pytest.raises(KeyError):
        release_tool._engine_known_periods(root, (*aggregates, "undefined"))
    assert recertification_tool._engine_known_periods(
        root, (*aggregates, "undefined")
    ) == {("medicaid_slcsp_state_denominator", "2024")}


_SOURCES = sorted(
    {
        "adjusted_gross_income",
        "rent_and_royalty_net_income",
        "capital_gains_losses",
        "business_net_losses",
        "estate_losses",
        "partnership_and_s_corp_losses",
        "rent_and_royalty_net_losses",
        "miscellaneous_losses",
        "income_tax",
        "eitc",
        "ctc",
        "employment_income",
        "taxable_social_security",
    }
)


@settings(max_examples=300, deadline=None)
@given(
    values=st.lists(
        st.floats(-1e12, 1e12, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=16,
    ),
    source=st.sampled_from(_SOURCES),
)
def test_signed_component_is_the_release_tools(release_tool, values, source):
    np.testing.assert_array_equal(
        recert.signed_component(values, source),
        release_tool._signed_component(np.asarray(values), source),
    )


_FILTER_VALUES = (
    "",
    " ",
    "all",
    "All",
    " ALL ",
    "_all",
    "all_",
    "all statuses",
    "all_returns",
    "none",
    "0",
    "3plus",
)


@settings(max_examples=300, deadline=None)
@given(value=st.one_of(st.sampled_from(_FILTER_VALUES), st.text(max_size=12)))
def test_noop_ledger_filter_rule_is_the_release_tools(release_tool, value):
    assert recert._is_noop_ledger_filter_value(value) == (
        release_tool._is_noop_ledger_filter_value(value)
    )


def _eitc_literals(function, method):
    """The string literals ``function`` passes to ``str.<method>``."""

    tree = ast.parse(inspect.getsource(function))
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }


def test_eitc_child_count_patterns_are_the_release_tools(release_tool):
    """A record set or measure the tool learns to read as a child count must
    reach the scorer's copy, or the scorer would score that row unmasked."""

    tool = release_tool._soi_eitc_child_count_filter
    assert _eitc_literals(tool, "endswith") == set(recert._EITC_CHILD_COUNT_RECORD_SETS)
    assert _eitc_literals(tool, "startswith") == set(recert._EITC_CHILD_COUNT_MEASURES)


_RECORD_SETS = (
    "",
    "irs_soi.table_2_5",
    "irs_soi.table_2_5.eitc_by_agi",
    "eitc_by_agi_children.one_qualifying_child",
    "irs_soi.eitc_by_agi_children.two_qualifying_children.amount",
    *(f"irs_soi.table_2_5{suffix}" for suffix in recert._EITC_CHILD_COUNT_RECORD_SETS),
)
_MEASURES = (
    "",
    "eitc_total",
    "eitc_no_children",
    "returns_eitc_one_child_",
    "itemized_deductions_amount",
    *(f"{prefix}amount" for prefix in recert._EITC_CHILD_COUNT_MEASURES),
)
_DOMAINS = (
    recert._POSITIVE_EITC_DOMAIN,
    "individual_income_tax_returns",
    f"{recert._POSITIVE_EITC_DOMAIN}_by_state",
)


def _optional(values):
    return st.one_of(st.none(), st.sampled_from(values), st.text(max_size=8))


@settings(max_examples=500, deadline=None)
@given(
    domain=_optional(_DOMAINS),
    child_count=_optional(_FILTER_VALUES),
    record_set=_optional(_RECORD_SETS),
    measure=_optional(_MEASURES),
)
def test_eitc_mask_is_the_release_tools(
    release_tool, domain, child_count, record_set, measure
):
    """The scorer refuses a row exactly when the tool's SOI slice would narrow
    it to positive-EITC returns or to one EITC child count."""

    fields = {
        "ledger_domain": domain,
        "ledger_filter_eitc_child_count": child_count,
        "ledger_layout_record_set_id": record_set,
        "source_measure_id": measure,
    }
    metadata = {key: value for key, value in fields.items() if value is not None}
    assert recert._soi_eitc_masked(metadata) == (
        release_tool._soi_eitc_child_count_filter(metadata) is not None
        or release_tool._soi_requires_positive_eitc_filter(metadata)
    )


def test_batch_scorer_scores_cms_aca_outlays_and_recipients_matching_release_tool(
    release_tool, recertification_tool
):
    """CMS 2024 OEP national critical targets project tax_unit aca_ptc both up
    to household (outlays sum) and down to person masked by is_aca_ptc_eligible
    (APTC recipients count) identically to the release tool."""

    import pandas as pd

    from microcosm.frame import Frame, WeightKind, Weights

    # Household 1 (weight 10) has two tax units:
    # - TU 101 (aca_ptc=4000): person 1 (eligible=1), person 2 (eligible=0)
    # - TU 102 (aca_ptc=2500): person 3 (eligible=1)
    # Household 2 (weight 25) has one tax unit:
    # - TU 201 (aca_ptc=0): person 4 (eligible=1)
    # Expected outlays = 10 * (4000 + 2500) + 25 * 0 = 65_000.0
    # Expected APTC recipients = 10 * (1 + 0 + 1) + 25 * 0 = 20.0
    tables = {
        "household": pd.DataFrame(
            {
                "household_id": np.asarray([1, 2], dtype="int64"),
                "household_weight": np.asarray([10.0, 25.0], dtype="float64"),
            }
        ),
        "tax_unit": pd.DataFrame(
            {"tax_unit_id": np.asarray([101, 102, 201], dtype="int64")}
        ),
        "spm_unit": pd.DataFrame(
            {"spm_unit_id": np.asarray([1001, 2001], dtype="int64")}
        ),
        "family": pd.DataFrame(
            {"family_id": np.asarray([10001, 20001], dtype="int64")}
        ),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.asarray([100001, 100002, 200001], dtype="int64")}
        ),
        "person": pd.DataFrame(
            {
                "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
                "person_household_id": np.asarray([1, 1, 1, 2], dtype="int64"),
                "person_tax_unit_id": np.asarray([101, 101, 102, 201], dtype="int64"),
                "person_spm_unit_id": np.asarray(
                    [1001, 1001, 1001, 2001], dtype="int64"
                ),
                "person_family_id": np.asarray(
                    [10001, 10001, 10001, 20001], dtype="int64"
                ),
                "person_marital_unit_id": np.asarray(
                    [100001, 100001, 100002, 200001], dtype="int64"
                ),
            }
        ),
    }
    sim_arrays = {
        "household_id": tables["household"]["household_id"].to_numpy(),
        "tax_unit_id": tables["tax_unit"]["tax_unit_id"].to_numpy(),
        "spm_unit_id": tables["spm_unit"]["spm_unit_id"].to_numpy(),
        "family_id": tables["family"]["family_id"].to_numpy(),
        "marital_unit_id": tables["marital_unit"]["marital_unit_id"].to_numpy(),
        "person_id": tables["person"]["person_id"].to_numpy(),
        "aca_ptc": np.asarray([4000.0, 2500.0, 0.0], dtype="float64"),
        "is_aca_ptc_eligible": np.asarray([1.0, 0.0, 1.0, 1.0], dtype="float64"),
    }
    variables = {
        "aca_ptc": SimpleNamespace(entity=SimpleNamespace(key="tax_unit")),
        "is_aca_ptc_eligible": SimpleNamespace(entity=SimpleNamespace(key="person")),
    }
    tu_pos = np.asarray([0, 0, 1, 2], dtype="int64")

    class FakeSimulation:
        tax_benefit_system = SimpleNamespace(variables=variables)

        def calculate(self, name, period=None, map_to=None):
            arr = sim_arrays[name]
            if map_to == "person" and name == "aca_ptc":
                return arr[tu_pos]
            return arr

    sim = FakeSimulation()
    outlays_name = "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays@2024"
    recips_name = "cms_aca.oep2024.state_marketplace.us.aptc_recipients@2024"
    diagnostics = {
        "targets": [
            {
                "name": outlays_name,
                "metadata": {
                    "materializer": "policyengine_variable",
                    "base_variable": "aca_ptc",
                    "measure_mode": "sum",
                    "target_role": "aca_spending",
                },
            },
            {
                "name": recips_name,
                "metadata": {
                    "materializer": "policyengine_variable",
                    "base_variable": "aca_ptc",
                    "measure_mode": "indicator_sum",
                    "indicator_map_to": "person",
                    "indicator_filter_variable": "is_aca_ptc_eligible",
                    "target_role": "aca_ptc_recipients",
                },
            },
        ]
    }
    definitions = recert.drift_metric_definitions(diagnostics)
    assert definitions["unscored_critical_rows"] == []
    metrics = {
        m["target_name"]: m for m in definitions["metrics"] if m.get("target_name")
    }

    scorer = recertification_tool._BatchScorer(sim, tables)
    outlays = scorer.total(metrics[outlays_name])
    recipients = scorer.total(metrics[recips_name])

    frame = Frame(
        tables,
        release_tool.US_SCHEMA,
        {
            "household": Weights(
                values=tables["household"]["household_weight"].to_numpy(),
                kind=WeightKind.DESIGN,
            )
        },
    )
    tax_unit_positions = np.asarray([0, 0, 1], dtype="int64")
    hh_weights = tables["household"]["household_weight"].to_numpy()
    release_outlays = float(
        np.dot(
            hh_weights,
            release_tool._combined_household_values(
                frame=frame,
                simulation=sim,
                system=sim.tax_benefit_system,
                variables=("aca_ptc",),
                tax_unit_positions=tax_unit_positions,
                positive_indicator=False,
            ),
        )
    )
    release_recipients = float(
        np.dot(
            hh_weights,
            release_tool._combined_household_values(
                frame=frame,
                simulation=sim,
                system=sim.tax_benefit_system,
                variables=("aca_ptc",),
                tax_unit_positions=tax_unit_positions,
                positive_indicator=True,
                map_to="person",
                filter_variable="is_aca_ptc_eligible",
            ),
        )
    )
    assert outlays == pytest.approx(65_000.0)
    assert recipients == pytest.approx(20.0)
    assert outlays == pytest.approx(release_outlays)
    assert recipients == pytest.approx(release_recipients)


@pytest.mark.parametrize(
    "missing", [None, "files_return_for_aca_ptc", "would_file_taxes_voluntarily"]
)
def test_drift_masks_only_soi_rows_to_filers(recertification_tool, missing):
    from dataclasses import asdict

    from test_support.microcosm_build.us_batched_target_materialization import (
        _nested_frame,
        _soi,
    )

    frame = _nested_frame()
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["household"] = tables["household"].assign(
        household_weight=frame.weights_for("household").values
    )
    units = tables["tax_unit"]
    if missing == "would_file_taxes_voluntarily":
        tables["tax_unit"] = units.drop(columns=missing)
    ids = units.tax_unit_id.to_numpy()
    arrays = {
        **{
            f"{entity}_id": table[f"{entity}_id"].to_numpy()
            for entity, table in tables.items()
        },
        "adjusted_gross_income": ids,
        "files_return_for_aca_ptc": np.isin(ids, [11, 20]),
        "tax_unit_itemizes": np.isin(ids, [10, 11]),
    }
    variables = {
        name: SimpleNamespace(entity=SimpleNamespace(key="tax_unit"))
        for name in arrays
        if name != missing
    }
    simulation = SimpleNamespace(
        tax_benefit_system=SimpleNamespace(variables=variables),
        calculate=lambda name, period: arrays[name],
    )
    scorer = recertification_tool._BatchScorer(simulation, tables)
    headline = next(
        m
        for m in recert.HEADLINE_METRICS
        if m.metric_id == "adjusted_gross_income_total"
    )
    assert (
        scorer.total(asdict(headline))
        == 10 + 11 + 2 * 20 + 3 * 30 + 4 * (40 + 41 + 42) + 5 * 50
    )

    def score(*, filers_only=True, **filters):
        spec = _soi(
            "agi",
            "adjusted_gross_income",
            materializer="irs_soi_slice",
            base_variable="adjusted_gross_income",
            **filters,
        )
        metric = recert._soi_row_metric(
            {"name": spec.name, "metadata": spec.metadata},
            None,
            filers_only=filers_only,
        )
        return scorer.total(asdict(metric))

    assert score(filers_only=False) == scorer.total(asdict(headline))
    if missing:
        with pytest.raises(RuntimeError, match=rf"{missing}.*#1644"):
            score()
    else:
        # Nonfiler 10 shares a household and itemizes alongside filer 11.
        assert score() == 11 + 2 * 20
        assert score(measure_mode="indicator_sum") == 1 + 2
        assert score(itemized_only="true") == 11


def test_filer_mask_refuses_a_non_tax_unit_metric():
    with pytest.raises(ValueError, match="tax_unit"):
        recert.mask_soi_metric(
            {"filers_only": True, "entity": "person"}, np.ones(1), None, {}
        )
