"""National itemized amounts and counts use the income shares of filing units."""

import ast
import inspect
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array

from microcosm.build.country_spec import load_country_spec
from microcosm.build.spec_engine.schemas import load_schema_registry
from microcosm.build.us_runtime import fiscal_targets as fiscal
from microcosm.build.us_runtime import target_nesting
from microcosm.build.us_runtime.ledger_filter_rules import soi_materializer_semantics
from microcosm.build.us_runtime.reform_validation import (
    load_default_reform_specs,
    reform_validation_payload,
)
from microcosm.build.us_runtime.target_loss_weights import (
    US_FISCAL_TARGET_LOSS_WEIGHTING,
    fiscal_target_loss_weights,
    target_row_name,
)
from microcosm.calibrate import TargetRegistry
from microcosm.calibrate.diagnostics import _target_row
from test_support.microcosm_build.us_fiscal_refresh_builder import load_builder_module
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    _dynamic_ledger_fact,
    _soi_congressional_district_fact,
    packaged_reference_facts,
)
from tools.us_bundle_generation.contracts import _calibration_loss_weighting

_HT2 = "irs_soi.ty2023.historic_table_2.us"
_TABLE_12 = "irs_soi.ty2023.table_1_2.all_returns"
_TABLE_21 = "irs_soi.ty2023.table_2_1.itemized_all_returns"
_CLASSES = "irs_soi.ty2023.table_2_1.itemized_charitable_by_agi"
_PAIRS = (
    ("charitable_amount", "charitable_returns"),
    ("medical_dental_expense_amount", "medical_dental_expense_returns"),
    ("real_estate_taxes_amount", "real_estate_taxes_claims"),
    ("limited_state_local_taxes_amount", "limited_state_local_taxes_returns"),
    ("itemized_deductions_amount", "itemized_deductions_returns"),
)
# The first two bands lie below the state floor.
_BANDS = (("low", None, 25000), ("middle", 25000, 50000), ("high", 50000, None))
_MEDICAL = (
    ("under_500k", None, 500000),
    ("500k_to_1m", 500000, 1000000),
    ("1m_plus", 1000000, None),
)


def _fact(measure, value, *, table=_HT2, band=("all", None, None), state=False):
    label, lower, upper = band
    variable = "us:statutes/26/62#adjusted_gross_income"
    pair = next(
        (
            p
            for p in fiscal.us_national_soi_nesting().pairs
            if measure in (p.lower_measure, p.control_measure)
        ),
        None,
    )
    fact = _dynamic_ledger_fact(
        source_record_id=f"{table}.{label}.{measure}",
        source_name="irs_soi",
        source_concept=pair.source_concept if pair else measure,
        measure_id=measure,
        value=value,
        period_value=2023,
        layout_record_set_id=table,
        geography_level="state" if state else "country",
        geography_id="0400000US15" if state else "0100000US",
        dimensions={"income_range": label, "filing_status": "all"},
        groupby_dimension=variable,
        groupby_value_id=label,
        universe_constraints=[
            {"variable": variable, "operator": operator, "value": edge}
            for operator, edge in ((">=", lower), ("<", upper))
            if edge is not None
        ],
    )
    if table == _CLASSES:
        # These dimensions repeat the constraint edges in Table 2.1.
        for key, edge in (("agi_lower_usd", lower), ("agi_upper_usd", upper)):
            if edge is not None:
                fact["dimensions"][key] = edge
                fact["dimension_labels"][key] = key
                fact["dimension_value_labels"][key] = {str(edge): str(edge)}
    if not measure.endswith("_amount"):
        fact["observed_measure"]["unit"] = "count"
    return fact


def _facts(
    pair=_PAIRS[0],
    *,
    amounts=(2000, 3000, 5000),
    counts=(50, 10, 40),
    bands=_BANDS,
):
    amount, count = pair
    facts = [_fact(amount, 10000), _fact(count, 100)]
    if pair == _PAIRS[4]:
        facts.extend(
            [
                _fact("total_itemized_deductions_amount", 20000, table=_TABLE_12),
                _fact("itemized_return_count", 200, table=_TABLE_21),
            ]
        )
    elif pair != _PAIRS[1]:
        facts.extend(
            [
                _fact(amount, 20000, table=_TABLE_21),
                _fact(count, 200, table=_TABLE_21),
            ]
        )
    for band, dollars, returns in zip(bands, amounts, counts, strict=True):
        facts.extend(
            [
                _fact(amount, dollars, band=band),
                _fact(count, returns, band=band),
            ]
        )
    return facts


def _compile(facts, *, crosswalk=None, full_receipt=False):
    with target_nesting.nesting_record() as receipts:
        registry = fiscal.compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _cbo_income_source_projection_fact(
                    2023, "adjusted_gross_income", value=100
                ),
                _cbo_income_source_projection_fact(
                    2024, "adjusted_gross_income", value=125
                ),
                *facts,
            ],
            congressional_district_vintage_crosswalk=crosswalk,
            age_targets=True,
        )
        receipt = target_nesting.last_pass_receipt(receipts, fiscal.ITEMIZED_AGI_BANDS)
    if full_receipt:
        return registry, receipt
    return registry, {
        row["source_record_id"]: row for row in (receipt or {}).get("bands", [])
    }


def _bands(registry):
    return {s.name: s for s in registry if "itemized_agi_parent" in s.metadata}


@pytest.mark.parametrize("pair", _PAIRS)
def test_each_distribution_uses_its_binding_total_and_budget(pair):
    facts = _facts(pair)
    # Give each basis a second measure to compete for its share.
    other = _facts(_PAIRS[0] if pair != _PAIRS[0] else _PAIRS[2])[:-6]
    before, _ = _compile([*other, *facts[:-6]])
    after, receipt = _compile([*other, *facts])
    bands = _bands(after)
    # Only return counts bind by income band for total itemized deductions.
    bound = pair[1:] if pair == _PAIRS[4] else pair
    if pair == _PAIRS[4]:
        assert f"{_TABLE_12}.all.total_itemized_deductions_amount" in {
            s.name for s in after
        }
    assert len(receipt) == 6
    assert len(bands) == 3 * len(bound)
    for name, row in receipt.items():
        assert row["status"] == ("bound" if name.endswith(bound) else "skipped")
        assert row["target"] > 0
        if row["status"] == "skipped":
            assert "gambling" in row["reason"]
    assert all(s.metadata["itemized_only"] == "true" for s in bands.values())
    assert all(not soi_materializer_semantics(s)[-1] for s in bands.values())
    weights_before = fiscal_target_loss_weights(before)
    weights_after = fiscal_target_loss_weights(after)
    for measure in bound:
        children = [
            s for s in bands.values() if s.metadata["source_measure_id"] == measure
        ]
        assert len(children) == 3
        parents = {s.metadata["itemized_agi_parent"] for s in children}
        (parent,) = parents
        total = next(s for s in before if s.name == parent)
        assert sum(s.value for s in children) == pytest.approx(total.value)
        if measure == "itemized_deductions_returns":
            assert parent == f"{_TABLE_21}.all.itemized_return_count"
        # The solver divides the weighted sum by the sum of all weights.
        # Compare each group's share with the parent alone at the same scale.
        indices = [
            i
            for i, s in enumerate(after)
            if s.name == parent or s.metadata.get("itemized_agi_parent") == parent
        ]
        assert len(indices) == 4
        assert (weights_after[indices] > 0).all()
        assert weights_after[indices].sum() / weights_after.sum() == pytest.approx(
            weights_before[before.specs.index(total)] / weights_before.sum()
        )


def test_shares_use_all_published_bands_and_only_the_total_ages():
    registry, receipt = _compile(_facts(amounts=(199, 200, 9601), counts=(90, 1, 9)))
    bands = _bands(registry)
    low = f"{_HT2}.low.charitable_amount"
    assert low not in bands
    assert receipt[low]["share"] == pytest.approx(0.0199)
    assert "less than 2%" in receipt[low]["reason"]
    # Even a 90% share of returns cannot rescue a thin amount.
    low_count = f"{_HT2}.low.charitable_returns"
    assert low_count not in bands
    assert "amount" in receipt[low_count]["reason"]
    # 200 / 10,000 times the Table 2.1 control of 20,000 aged by 1.25.
    amount = bands[f"{_HT2}.middle.charitable_amount"]
    assert amount.value == pytest.approx(500)
    assert amount.metadata["agi_lower_bound"] == "25000.0"
    assert amount.metadata["agi_upper_bound"] == "50000.0"
    assert "aging_factor" not in amount.metadata
    assert bands[f"{_HT2}.middle.charitable_returns"].value == pytest.approx(2)


def test_reviewed_medical_bands_stay_excluded_even_above_two_percent():
    registry, receipt = _compile(_facts(_PAIRS[1], bands=_MEDICAL))
    assert len(_bands(registry)) == 2
    for label, _, _ in _MEDICAL[1:]:
        for measure in _PAIRS[1]:
            name = f"{_HT2}.{label}.{measure}"
            assert name not in _bands(registry)
            assert receipt[name]["status"] == "skipped"
            assert (
                receipt[name]["reason"]
                == fiscal.US_FISCAL_TARGET_SUPPORT_EXCLUSIONS[name]
            )
    assert (
        _bands(registry)[f"{_HT2}.under_500k.medical_dental_expense_amount"].value
        == 2500
    )


@pytest.mark.parametrize("error", [-51, 51])
def test_no_bands_outside_half_percent_and_no_orphan_counts(error):
    registry, receipt = _compile(_facts(amounts=(2000, 3000, 5000 + error)))
    assert not _bands(registry)
    assert "0.5%" in receipt[f"{_HT2}.low.charitable_amount"]["reason"]
    assert len(receipt) == 6
    assert all(row["status"] == "skipped" and row["reason"] for row in receipt.values())


def test_rounded_band_sums_are_normalized_and_counts_checked_separately():
    registry, receipt = _compile(
        _facts(amounts=(2000, 3000, 5050), counts=(50, 10, 41))
    )
    assert len(_bands(registry)) == 3
    assert sum(s.value for s in _bands(registry).values()) == pytest.approx(25000)
    assert "0.5%" in receipt[f"{_HT2}.low.charitable_returns"]["reason"]


def test_missing_national_control_drops_bands_even_with_complete_partition():
    facts = _facts()
    # Keep every published fact. Exclude the national dollar control from
    # the binding rows, as a reviewed exclusion would.
    totals, _ = _compile(facts[:4])
    remaining = TargetRegistry(
        [s for s in totals if s.name != f"{_TABLE_21}.all.charitable_amount"],
        country="us",
    )
    with target_nesting.nesting_record() as receipts:
        registry = fiscal._with_itemized_agi_bands(
            remaining, tuple(facts), target_period=2024
        )
        receipt = target_nesting.last_pass_receipt(receipts, fiscal.ITEMIZED_AGI_BANDS)
    assert not _bands(registry)
    assert len(receipt["bands"]) == 6
    assert all(
        "national target" in row["reason"]
        for row in receipt["bands"]
        if row["source_record_id"].endswith("charitable_amount")
    )


def test_binding_historic_total_can_anchor_a_partial_feed():
    facts = _facts()
    del facts[2]  # Only the HT2 dollar total binds in this feed.
    registry, _ = _compile(facts)
    low = _bands(registry)[f"{_HT2}.low.charitable_amount"]
    assert low.metadata["itemized_agi_parent"] == f"{_HT2}.all.charitable_amount"
    assert low.value == pytest.approx(2500)


def test_missing_historic_total_or_gap_cannot_be_scaled():
    facts = _facts()
    registry, receipt = _compile(facts[1:])
    assert not _bands(registry)
    assert "Historic Table 2" in receipt[f"{_HT2}.low.charitable_amount"]["reason"]
    # A missing zero band leaves a gap even though the sum still agrees.
    facts = _facts(amounts=(0, 4000, 6000))
    del facts[4:6]
    registry, receipt = _compile(facts)
    assert not _bands(registry)
    reason = receipt[f"{_HT2}.middle.charitable_amount"]["reason"]
    assert "National Historic Table 2" in reason and "whole income range" in reason


def test_only_national_all_status_itemizers_gain_rows():
    crosswalk = [
        {
            "source_geography_id": f"5001700US150{i}",
            "target_geography_id": f"5001900US150{i}",
            "weight": 1.0,
        }
        for i in (1, 2)
    ]
    state = _fact(
        "charitable_amount",
        100,
        table="irs_soi.ty2023.historic_table_2.state_broad.hi",
        state=True,
    )
    districts = [
        _soi_congressional_district_fact(
            "charitable_amount",
            value,
            groupby_value_id=f"hi_0{i}",
            geography_id=f"5001700US150{i}",
        )
        for i, value in ((1, 30), (2, 70))
    ]
    for district in districts:
        district["observed_measure"]["source_concept"] = state["observed_measure"][
            "source_concept"
        ]
    single = _fact("charitable_amount", 500, band=("single", None, 25000))
    single["dimensions"]["filing_status"] = "single"
    other = _fact("adjusted_gross_income", 700, band=_BANDS[0])
    common = [state, *districts]
    before, _ = _compile([*common, *_facts()[:4]], crosswalk=crosswalk)
    after, _ = _compile([*common, *_facts(), single, other], crosswalk=crosswalk)
    assert len(_bands(after)) == 6
    assert [s for s in after if s.name not in _bands(after)] == list(before)
    assert sum("state_fips" in s.metadata for s in after) == 3


def test_scored_only_jct_rows_keep_estimates_and_reasons_outside_loss():
    registry = fiscal.compile_us_fiscal_target_registry(packaged_reference_facts())
    builder = load_builder_module()
    comparisons = {
        "self_employed_pension_contribution_ald": "growth",
        "traditional_ira_deduction": "growth",
        "health_savings_account_ald": "health savings account deduction",
        "cdcc": "employer child care exclusion",
    }
    weights = fiscal_target_loss_weights(registry)
    expected = [s.metadata["neutralized_variable"] in comparisons for s in registry]
    assert sum(expected) == 4
    np.testing.assert_array_equal(weights == 0, expected)
    trained = TargetRegistry(
        [s for s in registry if s.metadata["neutralized_variable"] not in comparisons],
        country="us",
    )
    np.testing.assert_array_equal(
        weights[weights > 0], fiscal_target_loss_weights(trained)
    )
    builder._fiscal_target_loss_basis(registry, weights)
    with pytest.raises(ValueError, match="positive"):
        builder._fiscal_target_loss_basis(registry, np.ones(len(registry)))
    with pytest.raises(ValueError, match="positive"):
        builder._fiscal_target_loss_basis(registry, np.zeros(len(registry)))
    specs = [
        s
        for s in load_default_reform_specs(period=2024)
        if s.id in {r.name for r in registry}
    ]
    assert len(specs) == len(registry) == 11
    targets = {s.name: s.value for s in registry}
    estimates = {name: value * 2 for name, value in targets.items()}
    payload = reform_validation_payload(
        specs, period=2024, in_sample_estimates=estimates, in_sample_targets=targets
    )
    rows = {row["id"]: row for row in payload["reforms"]}
    for spec in registry:
        variable = spec.metadata["neutralized_variable"]
        row = rows[spec.name]
        assert row["in_sample"] == (variable not in comparisons)
        assert row["scored_only"] == (variable in comparisons)
        assert row["jct"]["score"] == spec.value
        assert row["microcosm"]["budget_effect"] == estimates[spec.name]
        if variable not in comparisons:
            continue
        diagnostic = _target_row(
            SimpleNamespace(
                name=spec.name,
                target=spec.value,
                initial_estimate=0,
                final_estimate=estimates[spec.name],
                relative_error=1,
                within_tolerance=False,
            ),
            spec.to_target(),
            compiled_target=spec.value,
            spec=spec,
        )
        assert diagnostic["target"] == spec.value
        assert diagnostic["final_estimate"] == estimates[spec.name]
        assert diagnostic["metadata"]["role"] == "scored_only"
        assert comparisons[variable] in diagnostic["metadata"]["concept_note"]
        assert row["description"] == diagnostic["metadata"]["concept_note"]


def test_scored_only_notes_describe_the_reform_and_keep_the_references():
    specs = load_default_reform_specs(period=2024)
    notes = {s.neutralized_variable: s.description for s in specs if s.scored_only}
    savings = notes.pop("health_savings_account_ald")
    assert "JCT's figure for fiscal 2024 is $12.2 billion" in savings
    assert "$6.3 billion" in savings
    assert "SOI Table 1.4" in savings and "employer" not in savings
    assert "JCX-48-24 footnote 11" in notes["cdcc"]
    assert all("ledger#118" in note for note in notes.values())


def test_overlapping_national_bands_name_the_table():
    bands = (_BANDS[0], ("middle", 24000, 50000), _BANDS[2])
    with pytest.raises(ValueError, match="National Historic Table 2"):
        _compile(_facts(bands=bands))


@pytest.mark.parametrize(
    "period, year, reason",
    [(2025, 2023, "Build period 2025"), (2024, 2022, "tax year 2023")],
)
def test_receipt_explains_why_the_period_has_no_bands(period, year, reason):
    totals, _ = _compile(_facts()[:4])
    facts = _facts()
    for fact in facts:
        fact["period"]["value"] = year
        fact["layout"]["record_set_id"] = fact["layout"]["record_set_id"].replace(
            "ty2023", f"ty{year}"
        )
    with target_nesting.nesting_record() as receipts:
        result = fiscal._with_itemized_agi_bands(totals, facts, target_period=period)
        receipt = target_nesting.last_pass_receipt(receipts, fiscal.ITEMIZED_AGI_BANDS)
    assert result is totals
    assert receipt["status"] == "skipped" and receipt["bands"] == []
    assert reason in receipt["reason"]


@pytest.mark.parametrize("same_cell", [True, False])
def test_duplicate_column_keeps_the_total_named_by_the_bands(monkeypatch, same_cell):
    add_bands = fiscal._with_itemized_agi_bands
    name = f"{_TABLE_21}.all.charitable_amount"

    def with_duplicate(*args, **kwargs):
        registry = add_bands(*args, **kwargs)
        parent = next(s for s in registry if s.name == name)
        # This record sorts first. It can describe the same cell or a
        # different concept that binds the same column.
        metadata = {**parent.metadata, "ledger_source_record_id": "a"}
        if not same_cell:
            metadata["ledger_measure_concept"] = "other"
        duplicate = replace(parent, name="a", metadata=metadata, hierarchy=None)
        return TargetRegistry([duplicate, *registry], country="us")

    monkeypatch.setattr(fiscal, "_with_itemized_agi_bands", with_duplicate)
    registry, _ = _compile(_facts())
    names = {s.name for s in registry}
    assert name in names and "a" not in names
    assert name in {
        s.metadata["itemized_agi_parent"] for s in _bands(registry).values()
    }


def test_a_total_multiplier_scales_all_its_bands_together():
    registry, _ = _compile(_facts())
    name = f"{_TABLE_21}.all.charitable_amount"
    total = next(s for s in registry if s.name == name)
    base = fiscal_target_loss_weights(registry)
    scaled = fiscal_target_loss_weights(
        registry, target_multipliers={target_row_name(total): 3}
    )
    expected = base.copy()
    for index, spec in enumerate(registry):
        if spec.name == name or spec.metadata.get("itemized_agi_parent") == name:
            expected[index] *= 3
    np.testing.assert_allclose(scaled / scaled.sum(), expected / expected.sum())


def test_a_scored_only_multiplier_explains_the_zero_weight():
    registry = fiscal.compile_us_fiscal_target_registry(packaged_reference_facts())
    row = next(s for s in registry if s.metadata.get("role") == "scored_only")
    with pytest.raises(ValueError, match="measured but carries no weight") as exc:
        fiscal_target_loss_weights(
            registry, target_multipliers={target_row_name(row): 2}
        )
    assert target_row_name(row) in str(exc.value)


@pytest.mark.parametrize("role", ["scored_only", "itemized_agi_parent"])
def test_zero_support_still_signals_a_missing_input(role):
    registry, _ = _compile(_facts())
    weights = fiscal_target_loss_weights(registry)
    index, row = next(
        (i, s)
        for i, s in enumerate(registry)
        if role in s.metadata or s.metadata.get("role") == role
    )
    name = target_row_name(row)
    result = SimpleNamespace(
        diagnostics=[
            SimpleNamespace(name=name, target=1, initial_estimate=0, final_estimate=0)
        ],
        target_loss_weights=weights[[index]],
        problem=SimpleNamespace(targets=[row]),
    )
    assert (weights[index] == 0) == (role == "scored_only")
    failures = load_builder_module()._release_zero_support_target_failures(result, {})
    assert len(failures) == 1 and name in failures[0]


def test_declared_weighting_matches_the_release():
    resolved = load_country_spec("us").resolved_spec
    assert resolved is not None
    loss = resolved.domain("calibration").to_wire()["solver"]["loss"]
    rule = loss["params"]["weighting"]
    assert rule == _calibration_loss_weighting(load_builder_module())
    assert loss["formula_id"] == rule["id"] == US_FISCAL_TARGET_LOSS_WEIGHTING
    assert "budget_v2" in rule["id"]
    assert rule["scored_only"] == {
        "families": ["jct", "irs_soi"],
        "role": "scored_only",
        "weight": 0,
        "exclude_before_normalization": True,
    }
    assert rule["concept_budget"]["itemized_agi_parent"] == (
        "share_budget_and_total_multiplier_with_named_total"
    )


# The expected groups give slices of the 22 classes in income order.
_GROUPS = {
    "under_10k": (0, 2),
    "10k_to_25k": (2, 5),
    "25k_to_50k": (5, 10),
    "50k_to_75k": (10, 13),
    "75k_to_100k": (13, 14),
    "100k_to_200k": (14, 15),
    "200k_to_500k": (15, 16),
    "500k_to_1m": (16, 17),
    "1m_to_10m": (17, 21),
    "10m_plus": (21, 22),
}
_EDGES = (
    None,
    *range(5_000, 65_000, 5_000),
    75_000,
    100_000,
    200_000,
    500_000,
    1_000_000,
    1_500_000,
    2_000_000,
    5_000_000,
    10_000_000,
    None,
)
# The first two groups fall just below and exactly on the dollar floor.
_AMOUNTS = (199, 200, 100, 100, 200, *([800] * 16), 6401)
_COUNTS = (50, 54, *([5] * 19), 1)


def _class_band(index):
    label = next(
        (label for label, pair in _GROUPS.items() if pair == (index, index + 1)),
        f"class_{index}",
    )
    return label, _EDGES[index], _EDGES[index + 1]


def _charity_classes():
    return [
        _fact(measure, value, table=_CLASSES, band=_class_band(index))
        for measure, values in zip(_PAIRS[0], (_AMOUNTS, _COUNTS), strict=True)
        for index, value in enumerate(values)
    ]


def test_table_21_groups_each_class_once_and_only_uses_its_own_totals():
    classes = _charity_classes()
    registry, receipt = _compile([*_facts(), *reversed(classes)])
    bands = _bands(registry)
    assert len(receipt) == 20
    assert len(bands) == 18
    assert all(name.startswith(_CLASSES) for name in (*receipt, *bands))
    for measure, values, growth in zip(
        _PAIRS[0], (_AMOUNTS, _COUNTS), (1.25, 1), strict=True
    ):
        ids = [
            fact["lineage"]["source_record_id"]
            for fact in classes
            if fact["layout"]["measure_id"] == measure
        ]
        seen = []
        for label, (first, stop) in _GROUPS.items():
            name = f"{_CLASSES}.{label}.{measure}"
            row = receipt[name]
            assert row["members"] == ids[first:stop]
            seen.extend(row["members"])
            assert row["share"] == pytest.approx(sum(values[first:stop]) / sum(values))
            assert row["target"] == pytest.approx(sum(values[first:stop]) * growth)
            if label == "under_10k":
                assert name not in bands
                assert row["status"] == "skipped"
                assert ("2%" if measure == "charitable_amount" else "amount") in row[
                    "reason"
                ]
                continue
            assert row["status"] == "bound" and not row["reason"]
            band = bands[name]
            assert band.value == pytest.approx(row["target"])
            metadata = band.metadata
            assert metadata["itemized_agi_parent"] == f"{_TABLE_21}.all.{measure}"
            assert metadata["itemized_only"] == "true"
            assert metadata["soi_return_universe"] == "itemized_returns"
            assert float(metadata["agi_lower_bound"]) == _EDGES[first]
            assert float(metadata["agi_upper_bound"]) == (_EDGES[stop] or np.inf)
            assert not soi_materializer_semantics(band)[-1]
            if stop - first > 1:
                assert metadata["ledger_value_operation"] == "sum"
                assert int(metadata["ledger_member_fact_count"]) == stop - first
        assert seen == ids and len(set(seen)) == 22
        assert sum(
            row["share"] for key, row in receipt.items() if key.endswith(measure)
        ) == pytest.approx(1)
    load_builder_module()._assert_supported_ledger_filter_metadata(bands.values())


def test_historic_rows_change_neither_table_21_distribution():
    classes = _charity_classes()
    # Keep only the two controls. Adding the historic rows must have no effect.
    expected, rows = _compile([*_facts()[2:4], *classes])
    actual, receipt = _compile([*_facts(), *classes])
    assert _bands(actual) == _bands(expected)
    assert receipt == rows
    assert len(receipt) == 20


def test_top_band_uses_the_aged_parent_and_normalizes_rounding():
    classes = _charity_classes()
    classes[21]["value"] += 100
    classes[-1]["value"] += 1
    registry, receipt = _compile([*_facts(), *classes])
    bands = _bands(registry)
    for measure, top, denominator, parent in (
        ("charitable_amount", 6501, 20100, 25000),
        ("charitable_returns", 2, 201, 200),
    ):
        name = f"{_CLASSES}.10m_plus.{measure}"
        assert receipt[name]["share"] == pytest.approx(top / denominator)
        assert bands[name].value == pytest.approx(parent * top / denominator)
        assert "aging_factor" not in bands[name].metadata
        assert f"{_CLASSES}.10k_to_25k.{measure}" in bands
        assert sum(
            row["target"] for key, row in receipt.items() if key.endswith(measure)
        ) == pytest.approx(parent)


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("missing", "gap"),
        ("overlap", "overlap"),
        ("alias", "conflicting"),
        ("repeated", "overlap"),
        ("duplicate", "duplicate"),
        ("dollars", "0.5%"),
        ("counts", "0.5%"),
        ("control", "national total"),
        ("no_counts", "gap"),
    ],
)
def test_broken_table_21_refuses_both_measures_without_fallback(fault, reason):
    facts = _facts()
    classes = _charity_classes()
    if fault == "missing":
        # Keep the class sum fixed. The hole lies inside a merged band.
        classes[6]["value"] += classes.pop(7)["value"]
    elif fault == "overlap":
        classes[6]["universe_constraints"]["constraints"][0]["value"] = 29_000
        classes[6]["dimensions"]["agi_lower_usd"] = 29_000
    elif fault == "alias":
        classes[6]["dimensions"]["agi_upper_usd"] = 36_000
    elif fault == "repeated":
        # Two different facts with the same edges can't be compared.
        classes.append({**classes[6], "value": 0})
    elif fault == "duplicate":
        classes[6]["lineage"] = classes[5]["lineage"]
    elif fault == "dollars":
        classes[21]["value"] -= 101
    elif fault == "counts":
        classes[-1]["value"] += 2
    elif fault == "control":
        del facts[2]
    else:
        del classes[22:]
    registry, receipt = _compile([*facts, *classes])
    assert not _bands(registry)
    assert len(receipt) == 20
    assert all(name.startswith(_CLASSES) for name in receipt)
    assert all(
        row["status"] == "skipped" and reason in row["reason"]
        for row in receipt.values()
    )


def test_table_21_cannot_borrow_a_missing_count_target_from_historic():
    totals, _ = _compile(_facts()[:4])
    remaining = TargetRegistry(
        [s for s in totals if s.name != f"{_TABLE_21}.all.charitable_returns"],
        country="us",
    )
    with target_nesting.nesting_record() as receipts:
        registry = fiscal._with_itemized_agi_bands(
            remaining, (*_facts(), *_charity_classes()), target_period=2024
        )
        receipt = target_nesting.last_pass_receipt(receipts, fiscal.ITEMIZED_AGI_BANDS)
    assert not _bands(registry)
    assert receipt["charity_source"] == _CLASSES
    assert "national target" in receipt["charity_reason"]


def test_only_absent_classes_use_the_historic_distribution():
    registry, receipt = _compile(_facts(), full_receipt=True)
    assert receipt["charity_source"] == _HT2
    assert "No Table 2.1" in receipt["charity_reason"]
    assert "Historic Table 2" in receipt["charity_reason"]
    assert {
        name: spec.value for name, spec in _bands(registry).items()
    } == pytest.approx(
        {
            f"{_HT2}.{label}.{measure}": value
            for measure, values in zip(
                _PAIRS[0], ((5000, 7500, 12500), (100, 20, 80)), strict=True
            )
            for (label, _, _), value in zip(_BANDS, values, strict=True)
        }
    )


def test_table_21_leaves_other_bands_and_each_total_budget_unchanged():
    facts = [fact for pair in _PAIRS for fact in _facts(pair)]
    before, old = _compile(facts)
    after, new = _compile([*facts, *_charity_classes()])

    def unchanged(spec):
        return not (
            "itemized_agi_parent" in spec.metadata and spec.name.endswith(_PAIRS[0])
        )

    assert [s for s in before if unchanged(s)] == [s for s in after if unchanged(s)]
    assert {k: v for k, v in old.items() if not k.endswith(_PAIRS[0])} == {
        k: v for k, v in new.items() if not k.endswith(_PAIRS[0])
    }

    def share(registry, parent):
        weights = fiscal_target_loss_weights(registry)
        return (
            sum(
                weight
                for spec, weight in zip(registry, weights, strict=True)
                if spec.name == parent
                or spec.metadata.get("itemized_agi_parent") == parent
            )
            / weights.sum()
        )

    for measure in _PAIRS[0]:
        name = f"{_TABLE_21}.all.{measure}"
        assert share(after, name) == pytest.approx(share(before, name))


_GIFT_VALUES = {
    "charitable_cash_amount": (11000, 3000),
    "charitable_noncash_amount": (13000, 6000),
    "charitable_cash_returns": (160, 14),
    "charitable_noncash_returns": (90, 6),
}


def _gift_facts():
    return [
        fact
        for measure, (total, top) in _GIFT_VALUES.items()
        for fact in (
            _fact(measure, total, table=_TABLE_21),
            _fact(measure, top, table=_CLASSES, band=_class_band(21)),
            _fact(measure, 99, table=_CLASSES, band=_class_band(20)),
            _fact(measure, 77),
        )
    ]


def test_comparison_classes_alone_do_not_permit_historic_fallback():
    registry, receipt = _compile([*_facts(), *_gift_facts()], full_receipt=True)
    assert not _bands(registry)
    assert receipt["charity_source"] == _CLASSES
    assert "gap" in receipt["charity_reason"]


def test_gift_comparisons_are_separate_and_leave_training_weights_unchanged():
    facts = [*_facts(), *_charity_classes()]
    before, old = _compile(facts)
    after, new = _compile([*facts, *_gift_facts()])
    assert old == new
    weights = fiscal_target_loss_weights(after)
    comparisons = {
        spec.name: spec
        for spec in after
        if spec.metadata.get("source_measure_id") in _GIFT_VALUES
    }
    assert len(comparisons) == 8
    assert [s for s in after if s.name not in comparisons] == list(before)
    mask = np.array([s.name in comparisons for s in after])
    assert (weights[mask] == 0).all()
    np.testing.assert_array_equal(weights[~mask], fiscal_target_loss_weights(before))
    builder = load_builder_module()
    builder._fiscal_target_loss_basis(after, weights)
    builder._assert_supported_ledger_filter_metadata(comparisons.values())
    name = target_row_name(next(iter(comparisons.values())))
    with pytest.raises(ValueError, match="carries no weight"):
        fiscal_target_loss_weights(after, target_multipliers={name: 2})
    for measure, (total, top) in _GIFT_VALUES.items():
        for prefix, value in (
            (_TABLE_21 + ".all", total),
            (_CLASSES + ".10m_plus", top),
        ):
            row = comparisons[f"{prefix}.{measure}"]
            assert row.value == value * (1.25 if measure.endswith("_amount") else 1)
            assert row.metadata["role"] == "scored_only"
            assert row.metadata["itemized_only"] == "true"
            note = row.metadata["concept_note"]
            assert "before percentage limits" in note and "before carryovers" in note
            assert "30%" in note and "Do not add" in note
            assert "itemized_agi_parent" not in row.metadata


def _gift_pass(facts, period=2024):
    totals, _ = _compile(_facts()[:4])
    with target_nesting.nesting_record() as receipts:
        registry = fiscal._with_gift_comparisons(totals, tuple(facts), period)
        receipt = target_nesting.last_pass_receipt(receipts, fiscal.GIFT_COMPARISONS)
    assert list(registry)[: len(totals.specs)] == list(totals)
    added = {spec.name for spec in list(registry)[len(totals.specs) :]}
    return added, receipt["left_out"]


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("missing", "no such national row"),
        ("state", "no such national row"),
        ("repeated", "more than once"),
        ("excluded", "reviewed exclusion"),
        ("excluded_every_year", "reviewed exclusion"),
        ("alias", "conflicting"),
        ("no_edge", "isn't the top class"),
        ("measure", "doesn't match its id"),
        ("table", "doesn't match its id"),
        ("value", "no usable value"),
        ("negative", "no usable value"),
    ],
)
def test_a_faulty_gift_row_is_left_out_with_a_reason(monkeypatch, fault, reason):
    facts = _gift_facts()
    name = f"{_CLASSES}.10m_plus.charitable_cash_amount"
    index = next(i for i, f in enumerate(facts) if fiscal._source_record_id(f) == name)
    row = facts[index]
    if fault == "missing":
        del facts[index]
    elif fault == "state":
        row["geography"]["level"] = "state"
    elif fault == "repeated":
        facts.append(row)
    elif fault == "excluded":
        monkeypatch.setitem(fiscal.US_FISCAL_TARGET_SUPPORT_EXCLUSIONS, name, "Why.")
    elif fault == "excluded_every_year":
        monkeypatch.setattr(
            fiscal, "_is_all_vintage_support_exclusion", lambda other: other == name
        )
    elif fault == "alias":
        row["dimensions"]["agi_lower_usd"] = 5_000_000
    elif fault == "no_edge":
        row["universe_constraints"]["constraints"].clear()
        del row["dimensions"]["agi_lower_usd"]
    elif fault == "measure":
        row["observed_measure"]["source_measure_id"] = "charitable_noncash_amount"
    elif fault == "table":
        row["layout"]["record_set_id"] = _TABLE_21
    else:
        row["value"] = "x" if fault == "value" else -1
    added, left_out = _gift_pass(facts)
    assert set(left_out) == {name}
    assert reason in left_out[name]
    assert len(added) == 7 and name not in added


@pytest.mark.parametrize("edge, reason", [(1, "has an income range"), ("x", "invalid")])
def test_a_national_gift_row_with_an_income_range_is_left_out(edge, reason):
    facts = _gift_facts()
    name = f"{_TABLE_21}.all.charitable_noncash_returns"
    row = next(f for f in facts if fiscal._source_record_id(f) == name)
    row["universe_constraints"]["constraints"].append(
        {
            "variable": "us:statutes/26/62#adjusted_gross_income",
            "operator": ">=",
            "value": edge,
        }
    )
    added, left_out = _gift_pass(facts)
    assert set(left_out) == {name} and reason in left_out[name]
    assert len(added) == 7


def test_a_feed_without_gift_rows_lists_all_eight():
    added, left_out = _gift_pass([])
    assert not added
    assert set(left_out) == {
        f"{prefix}.{measure}"
        for prefix in (f"{_TABLE_21}.all", f"{_CLASSES}.10m_plus")
        for measure in _GIFT_VALUES
    }


def test_the_whole_compile_survives_a_repeated_and_a_malformed_gift_row():
    facts = _gift_facts()
    facts.append(facts[0])
    facts[1]["dimensions"]["agi_lower_usd"] = 5_000_000
    registry, _ = _compile([*_facts(), *_charity_classes(), *facts])
    gifts = [s for s in registry if s.metadata.get("source_measure_id") in _GIFT_VALUES]
    assert len(gifts) == 6
    assert len(_bands(registry)) == 18


def test_gift_columns_use_person_inputs_for_filing_itemizers(monkeypatch):
    registry, _ = _compile(_gift_facts())
    specs = tuple(s for s in registry if s.family == "irs_soi")
    builder = load_builder_module()
    tables = {
        "household": pd.DataFrame({"state_fips": [1] * 4}),
        "tax_unit": pd.DataFrame({"tax_unit_id": [1, 2, 3, 4]}),
        "person": pd.DataFrame({"person_tax_unit_id": [1, 1, 2, 3, 4]}),
    }
    frame = SimpleNamespace(table=tables.get, n=lambda key: len(tables[key]))
    monkeypatch.setattr(
        builder, "_tax_unit_to_household_positions", lambda frame: np.arange(4)
    )
    monkeypatch.setattr(
        builder,
        "_soi_population_mask",
        lambda *args: np.array([True, True, True, False]),
    )
    data = {
        "rental_income": [0] * 5,
        "farm_rent_income": [0] * 5,
        "income_tax": [0] * 4,
        "state_income_tax": [0] * 4,
        "taxable_income": [0] * 4,
        "filing_status": ["SINGLE"] * 4,
        "adjusted_gross_income": [10_000_000, 9_999_999, 11_000_000, 12_000_000],
        "tax_unit_itemizes": [1, 1, 0, 1],
        "charitable_cash_donations": [3, 4, 5, 6, 7],
        "charitable_non_cash_donations": [2, 0, 0, 9, 10],
    }
    system = SimpleNamespace(
        variables={
            key: SimpleNamespace(
                entity=SimpleNamespace(key="person" if len(values) == 5 else "tax_unit")
            )
            for key, values in data.items()
        }
    )
    columns = builder._base_simulation_household_columns(
        frame,
        specs,
        simulation=SimpleNamespace(calculate=lambda key, **kwargs: data[key]),
        system=system,
    )
    for measure, all_values, top_values in (
        ("charitable_cash_amount", [7, 5, 0, 0], [7, 0, 0, 0]),
        ("charitable_cash_returns", [1, 1, 0, 0], [1, 0, 0, 0]),
        ("charitable_noncash_amount", [2, 0, 0, 0], [2, 0, 0, 0]),
        ("charitable_noncash_returns", [1, 0, 0, 0], [1, 0, 0, 0]),
    ):
        np.testing.assert_array_equal(columns[f"{_TABLE_21}.all.{measure}"], all_values)
        np.testing.assert_array_equal(
            columns[f"{_CLASSES}.10m_plus.{measure}"], top_values
        )


@pytest.mark.parametrize(
    "weights, size", [([2, 2, 2], 3), ([100, 1, 1], 102**2 / 10002)]
)
def test_top_band_support_uses_positive_final_weights_only(weights, size):
    name = f"{_CLASSES}.10m_plus.charitable_amount"
    problem = SimpleNamespace(
        targets=[SimpleNamespace(name="total"), SimpleNamespace(name=name)],
        matrix=csr_array([[1, 1, 1, 1, 1], [100, 0, 3, 4, 1]]),
    )
    result = SimpleNamespace(
        problem=problem, weights=[weights[0], 500, 0, *weights[1:]]
    )
    receipt = {}
    load_builder_module()._record_top_charity_support(receipt, result)
    assert receipt["top_charity_support"] == {
        "source_record_id": name,
        "positive_weight_records": 3,
        "effective_sample_size": pytest.approx(size),
    }


def test_top_band_support_is_null_when_the_band_is_no_target():
    problem = SimpleNamespace(
        targets=[SimpleNamespace(name="total")], matrix=csr_array([[1, 1]])
    )
    receipt = {}
    load_builder_module()._record_top_charity_support(
        receipt, SimpleNamespace(problem=problem, weights=[1, 1])
    )
    assert receipt == {"top_charity_support": None}


def test_release_records_top_support_after_every_solver_and_before_dropping_it():
    source = textwrap.dedent(inspect.getsource(load_builder_module()._main))
    (function,) = ast.parse(source).body

    def steps(call):
        # Only statements at the top level of the function count as positions.
        return [
            index
            for index, statement in enumerate(function.body)
            for node in ast.walk(statement)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == call
        ]

    solvers = [*steps("calibrate"), *steps("calibrate_l0_refit")]
    (support,) = steps("_record_top_charity_support")
    (drop,) = steps("without_constraint_matrix")
    assert len(solvers) >= 2
    assert max(solvers) < support < drop
    (record,) = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "_record_top_charity_support"
    ]
    assert [ast.unparse(argument) for argument in record.args] == [
        "itemized_bands",
        "result",
    ]


def test_comparison_schema_matches_the_live_rule():
    rule = _calibration_loss_weighting(load_builder_module())["scored_only"]
    schema = load_schema_registry().schema(
        "calibration.schema.json#/$defs/loss_weighting/properties/scored_only"
    )
    assert set(rule) == set(schema["properties"]) == set(schema["required"])
    assert {k: prop["const"] for k, prop in schema["properties"].items()} == rule
