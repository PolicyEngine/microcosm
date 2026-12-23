"""The PUF donor's declared aging to the build year (microcosm#1248).

``us/puf_donor_aging.json`` declares how every donor output reaches the build
year (rulings R1 to R17 of 16 December 2026). These tests check the rules
that keep that true as columns are added:

1. Coverage: the declaration names every default donor output exactly once,
   and a donor output it does not name refuses the donor (R5).
2. One series per concept: a group's anchor line and the related lines that
   bind the same column take one projection series (R6).
3. The tax copies keep both retirement deductions. Each has its own
   source check and moves by AGI per return.
4. Anchors and index: after aging, each anchored leg's weighted level per
   carrier equals its published level times the targets' factor, and each
   index leg moves by AGI per return growth over the factor the column
   carries (R1, R2, R4).
5. Gate: a column whose regular records do not carry the declared level
   refuses the donor before any value moves.
6. Rebuild: partnership self-employment earnings is rebuilt from the TY2015
   row, then ages with partnership income (R7).

A synthetic donor runs everywhere. The pinned feed and the restricted PUF
files run the same checks on the real inputs where they are present.
"""

from __future__ import annotations

import copy
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.donor_aging import (
    DONOR_AGING_ATTR,
    LEG_SIGNED,
    DonorAgingError,
    DonorAgingPlan,
    age_donor,
    record_leg_masks,
    weighted_leg_level,
)
from microcosm.build.us_runtime import puf_donor_aging as puf_donor_aging_module
from microcosm.build.us_runtime.puf_donor_aging import (
    US_PUF_DONOR_AGING_SUMMARY_KEY,
    load_us_puf_donor_aging_declaration,
    prepare_us_puf_donor_aging,
    resolve_us_puf_donor_aging_plan,
    us_puf_donor_aging_declaration_path,
)
from microcosm.build.us_runtime.puf_source_schedule_e import (
    PUF_SCHEDULE_E_INCOME_LEGS,
    PUF_SCHEDULE_E_LINE_32,
    PUF_SCHEDULE_E_LOSS_LEGS,
    PUF_SCHEDULE_E_PART_II_LEGS,
    schedule_e_partnership_s_corp_columns,
    source_year_puf_partnership_s_corp_income,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_SE_HEALTH_DEDUCTION,
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS,
    puf_tax_unit_donor_from_arrays,
)
from microcosm.build.us_runtime.target_aging import (
    TargetProjectionFactors,
    soi_measure_income_source,
)
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    pinned_feed_facts,  # noqa: F401 (fixture)
)

_DEFAULT_OUTPUTS = (
    *PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    *PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS,
)
_BUILD_YEAR = 2024
# Published TY2015 AGI per return (Table 1.1), as the declaration states it.
_AGI_2015 = 10_210_310_102_000.0
_RETURNS_2015 = 150_493_263.0


def _declaration():
    return load_us_puf_donor_aging_declaration()


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


def test_declaration_names_every_default_donor_output_once() -> None:
    declared = _declaration().declared_columns()

    assert len(declared) == len(set(declared))
    assert set(declared) == set(_DEFAULT_OUTPUTS)


def test_donor_reads_one_health_deduction_per_return_under_the_build_name() -> None:
    arrays = {
        "tax_unit_id": [1, 2],
        "person_tax_unit_id": [1, 1, 2],
        "household_weight": [2.0, 1.0],
        "filing_status": ["JOINT", "SINGLE"],
        "self_employed_health_insurance_ald": [700.0, 0.0],
    }
    donor = puf_tax_unit_donor_from_arrays(
        arrays, person_outputs=(), tax_unit_outputs=(PUF_SE_HEALTH_DEDUCTION,)
    )
    assert "self_employed_health_insurance_ald" not in donor
    assert donor[PUF_SE_HEALTH_DEDUCTION].tolist() == [700.0, 0.0]
    arrays["self_employed_health_insurance_ald"] = [700.0, 700.0, 0.0]
    with pytest.raises(ValueError, match=PUF_SE_HEALTH_DEDUCTION):
        puf_tax_unit_donor_from_arrays(
            arrays, person_outputs=(), tax_unit_outputs=(PUF_SE_HEALTH_DEDUCTION,)
        )


def test_health_anchor_checks_processed_growth_then_ages_per_carrier(synthetic) -> None:
    declaration, source, _, table, aging = synthetic
    group = _group(declaration.payload, "self_employed_health_insurance")
    assert group["members"] == [PUF_SE_HEALTH_DEDUCTION]
    assert group["legs"] == [
        {
            "leg": "pos",
            "basis": "anchor",
            "record_set": "table_1_4",
            "amount": "self_employed_health_insurance_ald",
            "returns": "self_employed_health_insurance_ald_returns",
            "carried": "agi_per_return",
            "gate": [{"columns": [PUF_SE_HEALTH_DEDUCTION], "field": "E03270"}],
        }
    ]
    assert declaration.record_set_id("table_1_4") == "irs_soi.ty2023.table_1_4"
    before = table[PUF_SE_HEALTH_DEDUCTION]
    raw = source["E03270"].iloc[:_REGULAR]
    np.testing.assert_allclose(before.iloc[:_REGULAR], raw * 1.3559989182295513)
    weights = table.loc[before > 0, "weight"]
    mean = (before.loc[weights.index] * weights).sum() / weights.sum()
    # The synthetic all-returns row has 10,000 carriers. The AGI projection
    # rises from 100 to 108. The processed level enters the denominator once.
    factor = (
        (_anchor_value("self_employed_health_insurance_ald") / 10_000)
        * (108 / 100)
        / mean
    )
    aged = aging.apply(table, columns=_DEFAULT_OUTPUTS)
    np.testing.assert_allclose(aged[PUF_SE_HEALTH_DEDUCTION], before * factor)

    table.loc[raw.idxmax(), PUF_SE_HEALTH_DEDUCTION] = raw.max()
    with pytest.raises(ValueError, match="E03270"):
        aging.apply(table, columns=_DEFAULT_OUTPUTS)


@pytest.mark.parametrize(
    "measure",
    [
        "self_employed_health_insurance_ald",
        "self_employed_health_insurance_ald_returns",
    ],
)
def test_health_anchor_refuses_a_subgroup_in_place_of_all_returns(
    synthetic, measure
) -> None:
    declaration, _, facts, _, _ = synthetic
    for fact in facts:
        if fact.get("layout", {}).get("measure_id") == measure:
            fact["layout"]["groupby_value_id"] = "joint"
    with pytest.raises(ValueError, match=measure):
        resolve_us_puf_donor_aging_plan(declaration, facts, build_year=_BUILD_YEAR)


@pytest.mark.parametrize(
    ("group_name", "column", "field"),
    [
        ("traditional_ira", "traditional_ira_contributions_desired", "E03150"),
        (
            "self_employed_pension",
            "self_employed_pension_contributions_desired",
            "E03300",
        ),
    ],
)
def test_retirement_deduction_ages_from_its_own_source(
    synthetic, group_name, column, field
) -> None:
    declaration, source, _, table, aging = synthetic
    group = _group(declaration.payload, group_name)
    assert group["members"] == [column]
    (leg,) = group["legs"]
    assert (leg["leg"], leg["basis"], leg["carried"]) == (
        "signed",
        "index",
        "agi_per_return",
    )
    assert leg["gate"] == [{"columns": [column], "field": field}]
    assert column not in declaration.unaged

    aged = aging.apply(table, columns=_DEFAULT_OUTPUTS)
    growth = (15e12 / 155e6 * 108 / 100) / (_AGI_2015 / _RETURNS_2015)
    factor = growth / 1.3559989182295513
    np.testing.assert_allclose(aged[column], table[column] * factor, rtol=1e-12)
    np.testing.assert_allclose(
        aged[column].iloc[:_REGULAR], source[field].iloc[:_REGULAR] * growth, rtol=1e-12
    )
    table.loc[0, column] += 100
    with pytest.raises(ValueError, match=column):
        aging.apply(table, columns=_DEFAULT_OUTPUTS)


def test_related_measures_take_the_anchor_series() -> None:
    declaration = _declaration()
    checked = 0
    for group in declaration.groups:
        anchors = {
            leg["amount"]
            for leg in group["legs"]
            if leg["basis"] in ("anchor", "residual")
        }
        for _, measure in group.get("related_measures", []):
            for anchor in anchors:
                assert soi_measure_income_source(measure) == (
                    soi_measure_income_source(anchor)
                ), (group["name"], anchor, measure)
                checked += 1
    assert checked


def test_every_index_leg_reads_a_source_field() -> None:
    declaration = _declaration()
    fields = set(declaration.source_fields())
    for _, leg in declaration.index_legs():
        assert leg["gate"]
        assert {check["field"] for check in leg["gate"]} <= fields


def _mutated(mutate) -> dict:
    payload = copy.deepcopy(
        json.loads(us_puf_donor_aging_declaration_path().read_text())
    )
    mutate(payload)
    return payload


def _group(payload: dict, name: str) -> dict:
    return next(group for group in payload["groups"] if group["name"] == name)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda p: p.update(schema_version=2), "schema_version must be 1"),
        (
            lambda p: p["groups"].remove(_group(p, "self_employed_health_insurance")),
            PUF_SE_HEALTH_DEDUCTION,
        ),
        (
            lambda p: _group(p, "self_employed_health_insurance")["legs"][0].pop(
                "gate"
            ),
            "no gate check",
        ),
        (
            lambda p: _group(p, "student_loan_interest")["legs"][0].update(gate=[]),
            "no gate check",
        ),
        (
            lambda p: _group(p, "student_loan_interest")["legs"][0].update(
                carried="cpi"
            ),
            "unknown carried factor",
        ),
        (
            lambda p: p["unaged"].update(
                other={"kind": "replaced", "reason": "A later step replaces it."}
            ),
            "must name its stage",
        ),
        (
            lambda p: _group(p, "wages")["members"].append("taxable_interest_income"),
            "more than once",
        ),
        (lambda p: p["helpers"].update(other="?"), "unknown helper"),
        (
            lambda p: _group(p, "wages")["legs"][0].update(record_set="table_9"),
            "unknown record set",
        ),
        (
            lambda p: p["follows"][0].update(rule="scale"),
            "has rule 'scale'",
        ),
    ],
)
def test_loader_refuses_an_invalid_declaration(
    tmp_path: Path, mutate, match: str
) -> None:
    path = tmp_path / "puf_donor_aging.json"
    path.write_text(json.dumps(_mutated(mutate)))

    with pytest.raises(ValueError, match=match):
        load_us_puf_donor_aging_declaration(path)


# ---------------------------------------------------------------------------
# A synthetic donor
# ---------------------------------------------------------------------------

_REGULAR = 30
_AGGREGATE_RECIDS = (999_996, 999_997, 999_998, 999_999)
_AGGREGATE_S006 = (14_000.0, 23_000.0, 39_000.0, 10_000.0)
# The archived bucket counts for those populations: 20, 23, 39 and a tail.
_BUCKET_WEIGHTS = (
    np.full(20, 7.0),
    np.full(23, 10.0),
    np.full(39, 10.0),
    np.full(20, 5.0),
)
_AGGREGATE_LEGS = (
    {"E25960": 3_000_000.0, "E25920": 600_000.0, "E25940": 100_000.0},
    {"E26180": 400_000.0, "E26160": 50_000.0, "E26190": 100_000.0},
    {"E25980": 4_000_000.0, "E25940": 3_500_000.0, "E26110": 20_000.0},
    {"E26190": 25_000_000.0, "E26170": 2_000_000.0, "E26180": 500_000.0},
)
# Gate fields that hold amounts of one sign on the PUF.
_SIGNED_FIELDS = {"P22250", "P23250", "E02100", "E01200", "E27200"}


def _schedule_e_row(rng: np.random.Generator) -> dict[str, float]:
    row = {
        field: float(rng.choice([0.0, rng.integers(1, 500_000)]))
        for field in PUF_SCHEDULE_E_PART_II_LEGS
    }
    return row


def _line_32(row: dict[str, float]) -> float:
    return sum(row[field] for field in PUF_SCHEDULE_E_INCOME_LEGS) - sum(
        row[field] for field in PUF_SCHEDULE_E_LOSS_LEGS
    )


def _synthetic_source(declaration, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for index in range(_REGULAR + len(_AGGREGATE_RECIDS)):
        if index < _REGULAR:
            row = _schedule_e_row(rng)
        else:
            row = {field: 0.0 for field in PUF_SCHEDULE_E_PART_II_LEGS}
            row.update(_AGGREGATE_LEGS[index - _REGULAR])
        row[PUF_SCHEDULE_E_LINE_32] = _line_32(row)
        # Keep the other synthetic source draws independent of these fields.
        row.update(E87521=2_300.0, E87530=3_000.0)
        for field in declaration.source_fields():
            if field in row:
                continue
            magnitude = float(rng.integers(1_000, 90_000))
            if field in _SIGNED_FIELDS:
                magnitude *= float(rng.choice([-1.0, 1.0]))
            # Every gate field is nonzero on most records and zero on some.
            row[field] = 0.0 if rng.random() < 0.15 else magnitude
        rows.append(row)
    source = pd.DataFrame(rows)
    source.insert(0, "RECID", [*range(1, _REGULAR + 1), *_AGGREGATE_RECIDS])
    source.insert(1, "MARS", [1.0] * _REGULAR + [0.0] * len(_AGGREGATE_RECIDS))
    source.insert(2, "S006", [100.0] * _REGULAR + list(_AGGREGATE_S006))
    return source


def _synthetic_arrays(source: pd.DataFrame, rng: np.random.Generator) -> dict:
    nonpassive = schedule_e_partnership_s_corp_columns(source)["archived_nonpassive"]
    buckets = []
    for index, weights in enumerate(_BUCKET_WEIGHTS):
        population = float(source["S006"].iloc[_REGULAR + index]) / 100.0
        target = population * nonpassive[_REGULAR + index]
        base = rng.uniform(0.2, 1.8, size=len(weights))
        buckets.append(base * target / float(weights @ base))
    synthetic = sum(len(weights) for weights in _BUCKET_WEIGHTS)
    ids = np.concatenate(
        (np.arange(1, _REGULAR + 1), np.arange(1_000_000, 1_000_000 + synthetic))
    )
    return {
        "tax_unit_id": ids,
        "household_weight": np.concatenate((np.ones(_REGULAR), *_BUCKET_WEIGHTS)),
        "person_tax_unit_id": ids.copy(),
        "partnership_s_corp_income": np.concatenate((nonpassive[:_REGULAR], *buckets)),
    }


def _anchor_value(measure: str) -> float:
    """A distinct, positive published amount per line, in dollars."""

    if measure == "ordinary_dividends_amount":
        # Ordinary dividends include the qualified ones.
        return 4.0 * _anchor_value("qualified_dividends_amount")
    return 1e9 * (1.0 + (sum(map(ord, measure)) % 97) / 10.0)


def _synthetic_facts(declaration) -> list[dict]:
    facts: list[dict] = [
        _cbo_income_source_projection_fact(2023, "adjusted_gross_income", value=100.0),
        _cbo_income_source_projection_fact(2024, "adjusted_gross_income", value=108.0),
        _cbo_income_source_projection_fact(2023, "net_business_income", value=50.0),
        _cbo_income_source_projection_fact(2024, "net_business_income", value=56.0),
    ]
    wanted: set[tuple[str, str]] = set()
    for _, leg in declaration.anchored_legs():
        record_set = declaration.record_set_id(leg["record_set"])
        wanted.update({(record_set, leg["amount"]), (record_set, leg["returns"])})
    index = declaration.payload["index"]["agi_per_return"]["anchor"]
    agi_record_set = declaration.record_set_id(index["record_set"])
    values = {
        (agi_record_set, index["amount"]): 15e12,
        (agi_record_set, index["returns"]): 155e6,
    }
    for key in sorted(wanted):
        record_set, measure = key
        values[key] = 1e4 if measure.endswith("_returns") else _anchor_value(measure)
    for (record_set, measure), value in values.items():
        facts.append(
            {
                "value": value,
                "period": {"type": "tax_year", "value": 2023},
                "geography": {"level": "country", "id": "0100000US"},
                "observed_measure": {
                    "source_name": "irs_soi",
                    "source_measure_id": measure,
                },
                "layout": {
                    "record_set_id": record_set,
                    "measure_id": measure,
                    "groupby_value_id": "all",
                },
                "lineage": {"source_record_id": f"{record_set}.all.{measure}"},
            }
        )
    return facts


def _synthetic_table(
    declaration,
    source: pd.DataFrame,
    arrays: dict,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """A donor table whose regular records carry every declared level."""

    count = len(arrays["tax_unit_id"])
    regular = source.iloc[:_REGULAR]
    table = pd.DataFrame(
        {"tax_unit_id": arrays["tax_unit_id"], "weight": arrays["household_weight"]}
    )
    for group in declaration.groups:
        legs = {leg["leg"] for leg in group["legs"]}
        # A signed anchor or residual needs a positive net, as its line has.
        net_positive = any(
            leg["leg"] == LEG_SIGNED and leg["basis"] != "index"
            for leg in group["legs"]
        )
        for member in group["members"]:
            values = rng.uniform(100.0, 50_000.0, size=count)
            if net_positive:
                values *= rng.choice([-1.0, 1.0], size=count, p=[0.15, 0.85])
            elif legs != {"pos"}:
                values *= rng.choice([-1.0, 1.0], size=count)
            values[rng.random(count) < 0.1] = 0.0
            table[member] = values
    for rule in declaration.follows:
        table[rule["column"]] = rng.uniform(0.0, 20_000.0, size=count)
    for column in declaration.unaged:
        table[column] = rng.integers(0, 2, size=count).astype(np.float64)
    aligned = source_year_puf_partnership_s_corp_income(
        source,
        processed_tax_unit_ids=arrays["tax_unit_id"],
        processed_tax_unit_weights=arrays["household_weight"],
        processed_nonpassive_partnership_s_corp_income=arrays[
            "partnership_s_corp_income"
        ],
    )
    for column, values in aligned.items():
        table[column] = values
    for _, leg in declaration.gated_legs():
        carried = declaration.carried_factor(leg["carried"])
        for check in leg["gate"]:
            expected = regular[check["field"]].to_numpy(dtype=np.float64) * carried
            shares = rng.dirichlet(np.ones(len(check["columns"])), size=_REGULAR)
            for position, column in enumerate(check["columns"]):
                table.loc[: _REGULAR - 1, column] = expected * shares[:, position]
    gross_se = (regular["E30400"] + regular["E30500"]).to_numpy() / 0.9235
    activity = (
        regular["E25940"] + regular["E25980"] - regular["E25920"] - regular["E25960"]
    ).to_numpy() != 0
    processed_schedule_c = (
        table["self_employment_income_before_lsr"]
        + table["sstb_self_employment_income_before_lsr"]
    ).to_numpy()[:_REGULAR]
    farm = table["farm_operations_income"].to_numpy()[:_REGULAR]
    table.loc[: _REGULAR - 1, "partnership_self_employment_net_earnings"] = np.where(
        activity, gross_se - (processed_schedule_c + farm), 0.0
    )
    return table


@pytest.fixture
def synthetic():
    declaration = _declaration()
    rng = np.random.default_rng(1248)
    source = _synthetic_source(declaration, rng)
    arrays = _synthetic_arrays(source, rng)
    facts = _synthetic_facts(declaration)
    table = _synthetic_table(declaration, source, arrays, rng)
    aging = prepare_us_puf_donor_aging(
        facts=facts,
        build_year=_BUILD_YEAR,
        arrays=arrays,
        source_year_puf_csv=source,
        declaration=declaration,
    )
    return declaration, source, facts, table, aging


def _member_sum(frame: pd.DataFrame, members) -> np.ndarray:
    return np.sum([frame[m].to_numpy(dtype=np.float64) for m in members], axis=0)


def test_aging_reaches_each_anchor_and_moves_each_index_leg(synthetic) -> None:
    declaration, _, facts, table, aging = synthetic
    summary: dict[str, object] = {}

    aged = aging.apply(table, columns=_DEFAULT_OUTPUTS, donor_build_summary=summary)

    assert aged.attrs[DONOR_AGING_ATTR] == declaration.plan_id
    assert list(aged.columns) == list(table.columns)
    weights = table["weight"].to_numpy(dtype=np.float64)
    projections = TargetProjectionFactors(facts)
    growth = (15e12 / 155e6 * 1.08) / (_AGI_2015 / _RETURNS_2015)
    for group in declaration.groups:
        raw = _member_sum(table, group["members"])
        after = _member_sum(aged, group["members"])
        for leg in group["legs"]:
            mask = record_leg_masks(raw)[leg["leg"]]
            if group["name"] == "puf_llc_tuition_total":
                expected = np.zeros(len(table))
                expected[:_REGULAR] = (
                    aging.source_year_fields["E87530"]
                    + aging.source_year_fields["E03230"]
                ) * growth
                np.testing.assert_allclose(after, expected)
                continue
            if leg["basis"] == "index":
                factor = growth / declaration.carried_factor(leg["carried"])
                for member in group["members"]:
                    np.testing.assert_allclose(
                        aged[member].to_numpy()[mask],
                        table[member].to_numpy()[mask] * factor,
                        rtol=1e-12,
                    )
                continue
            projection = projections.for_soi_measure(
                leg["amount"], source_period=2023, build_period=_BUILD_YEAR
            )
            level = _anchor_value(leg["amount"]) / 1e4 * projection.factor
            if leg["basis"] == "residual":
                parent_raw = _member_sum(table, leg["parent_members"])
                parent_after = _member_sum(aged, leg["parent_members"])
                mask = record_leg_masks(parent_raw)[leg["parent_leg"]]
                reached = float(weights[mask] @ parent_after[mask]) / float(
                    weights[mask].sum()
                )
                assert reached == pytest.approx(level, rel=1e-12), group["name"]
                continue
            reached, _, _ = weighted_leg_level(after[mask], weights[mask], leg["leg"])
            assert reached == pytest.approx(level, rel=1e-12), group["name"]
    receipt = summary[US_PUF_DONOR_AGING_SUMMARY_KEY]
    assert receipt["plan"] == declaration.plan_id
    assert receipt["to_period"] == _BUILD_YEAR
    assert receipt["index"]["growth_from_source_year"] == pytest.approx(growth)
    assert receipt["gate"] and all(check["passed"] for check in receipt["gate"])
    assert receipt["rebuild"]["passed"]


@pytest.mark.parametrize("field", ["E87521", "E87530", "E03230"])
def test_education_source_requires_each_field(synthetic, field) -> None:
    declaration, source, facts, _, _ = synthetic
    arrays = _synthetic_arrays(source, np.random.default_rng(1248))
    with pytest.raises(ValueError, match=field):
        prepare_us_puf_donor_aging(
            facts=facts,
            build_year=_BUILD_YEAR,
            arrays=arrays,
            source_year_puf_csv=source.drop(columns=field),
            declaration=declaration,
        )


def test_education_uses_unscaled_credit_and_checks_only_the_deduction(
    synthetic,
) -> None:
    _, source, _, table, aging = synthetic
    table["puf_aotc_credit_total"] = 3_390.0
    summary: dict[str, object] = {}
    aged = aging.apply(table, columns=_DEFAULT_OUTPUTS, donor_build_summary=summary)
    # Placement drops some tuition and premiums later, so their levels stay out
    # of the receipt.
    receipt = summary[US_PUF_DONOR_AGING_SUMMARY_KEY]
    assert receipt["withheld_columns"] == [
        "puf_aotc_credit_total",
        "puf_llc_tuition_total",
        PUF_SE_HEALTH_DEDUCTION,
    ]
    legs = {group["group"]: group["legs"][0] for group in receipt["groups"]}
    for column, group in (
        ("puf_llc_tuition_total", "puf_llc_tuition_total"),
        (PUF_SE_HEALTH_DEDUCTION, "self_employed_health_insurance"),
    ):
        hidden = legs[group]
        assert (aged[column][:_REGULAR] > 0).sum() >= 10
        for name in ("weighted_carriers", "donor_level_before", "donor_level_after"):
            assert hidden[name] is None
            assert legs["charitable_cash"][name] > 0
        assert all(
            level[name] is None
            for level in hidden.get("gross", {}).values()
            for name in ("weighted_carriers", "level_before", "level_after")
        )
    assert legs["puf_llc_tuition_total"]["gross"]
    assert legs["puf_llc_tuition_total"]["factor"] > 0
    # An anchored factor is the published level over the donors' own.
    assert legs["self_employed_health_insurance"]["factor"] is None
    np.testing.assert_array_equal(
        aged["puf_aotc_credit_total"][:_REGULAR],
        source["E87521"][:_REGULAR],
    )
    assert not aged["puf_aotc_credit_total"][_REGULAR:].any()
    table["puf_llc_tuition_total"] *= 2
    with pytest.raises(ValueError, match="puf_llc_tuition_total"):
        aging.apply(table, columns=_DEFAULT_OUTPUTS)


@pytest.mark.parametrize("deduction", ["E03230", "qualified_tuition_expenses"])
def test_join_ignores_the_processed_credit(synthetic, deduction) -> None:
    declaration, source, facts, table, _ = synthetic
    credit = "puf_aotc_credit_total"
    tuition = "puf_llc_tuition_total"
    arrays = _synthetic_arrays(source, np.random.default_rng(2))
    count = len(arrays["tax_unit_id"])
    arrays["filing_status"] = np.repeat("SINGLE", count)
    arrays[deduction] = table[tuition].to_numpy()
    arrays["E87521"] = arrays["american_opportunity_credit"] = np.full(count, 3_390.0)
    arrays["E87530"] = np.zeros(count)
    # Isolate the actual education leg and its source join.
    plan = puf_donor_aging_module.UsPufDonorAgingDeclaration(
        {
            **declaration.payload,
            "groups": [
                group for group in declaration.groups if group["name"] == tuition
            ],
            "unaged": {credit: declaration.unaged[credit]},
            "follows": [],
            "helpers": {},
            "term_sets": {},
        }
    )
    aging = prepare_us_puf_donor_aging(
        facts=facts,
        build_year=_BUILD_YEAR,
        arrays=arrays,
        source_year_puf_csv=source,
        declaration=plan,
    )
    donor = puf_tax_unit_donor_from_arrays(
        arrays,
        person_outputs=(credit, tuition),
        tax_unit_outputs=(),
        donor_aging=aging,
    )
    assert donor[credit].iloc[0] == 2_300
    growth = (15e12 / 155e6 * 1.08) / (_AGI_2015 / _RETURNS_2015)
    assert donor[tuition].iloc[0] == pytest.approx(
        (3_000 + source["E03230"].iloc[0]) * growth
    )
    assert not donor[[credit, tuition]].iloc[_REGULAR:].any().any()


def test_schedule_c_ages_both_columns_by_the_sign_of_the_return() -> None:
    declaration = _declaration()
    facts = _synthetic_facts(declaration)
    levels = {
        "business_net_income_amount": 600,
        "business_net_income_returns": 3,
        "business_net_loss_amount": 800,
        "business_net_loss_returns": 2,
    }
    for fact in facts:
        measure = fact["layout"].get("measure_id")
        if measure in levels:
            assert fact["layout"]["record_set_id"] == "irs_soi.ty2023.table_1_4"
            fact["value"] = levels[measure]
    plan, _ = resolve_us_puf_donor_aging_plan(declaration, facts, build_year=2024)
    group = next(group for group in plan.groups if group.name == "schedule_c")
    main = "self_employment_income_before_lsr"
    service = "sstb_self_employment_income_before_lsr"
    table = pd.DataFrame({main: [150.0, 50.0, -25.0], service: [-50.0, -100.0, 25.0]})
    aged, _ = age_donor(
        table,
        weights=[1, 2, 3],
        plan=DonorAgingPlan(plan.plan_id, 2024, (group,)),
        columns=(main, service),
    )
    # Profit grows from 100 to 600 / 3 * 1.12. Loss grows from 50 to
    # 800 / 2 * 1.12. Opposite amounts still cancel on the last return.
    np.testing.assert_allclose(aged[main], [336, 448, -56])
    np.testing.assert_allclose(aged[service], [-112, -896, 56])


def test_business_legs_take_net_business_income(synthetic) -> None:
    declaration, _, _, table, aging = synthetic
    summary: dict[str, object] = {}
    aging.apply(table, columns=_DEFAULT_OUTPUTS, donor_build_summary=summary)

    sources = {
        (group["group"], leg["leg"]): leg["lineage"]["projection"]["income_source"]
        for group in summary[US_PUF_DONOR_AGING_SUMMARY_KEY]["groups"]
        for leg in group["legs"]
        if leg["basis"] == "anchor"
    }
    for name in ("schedule_c", "partnership", "s_corporation"):
        assert sources[(name, "pos")] == "net_business_income"
        assert sources[(name, "neg")] == "net_business_income"


def test_only_regular_records_count_toward_the_receipt_floor(
    synthetic, monkeypatch
) -> None:
    # The synthetic records that replace the PUF's aggregate rows age with the
    # regular ones, but a receipt cell of them alone must not show a level.
    _, _, _, table, aging = synthetic
    seen = {}
    real_age_donor = puf_donor_aging_module.age_donor

    def recording_age_donor(*args, **kwargs):
        seen["disclosure_records"] = kwargs["disclosure_records"]
        return real_age_donor(*args, **kwargs)

    monkeypatch.setattr(puf_donor_aging_module, "age_donor", recording_age_donor)
    aging.apply(table, columns=_DEFAULT_OUTPUTS)

    regular = table["tax_unit_id"].to_numpy() < 1_000_000
    assert 0 < int((~regular).sum()) < len(table)
    np.testing.assert_array_equal(seen["disclosure_records"], regular)


def test_rebuild_ages_the_source_year_value_with_partnership_income(
    synthetic,
) -> None:
    _, source, _, table, aging = synthetic
    summary: dict[str, object] = {}

    aged = aging.apply(table, columns=_DEFAULT_OUTPUTS, donor_build_summary=summary)

    regular = source.iloc[:_REGULAR]
    rebuilt = np.where(
        (
            regular["E25940"]
            + regular["E25980"]
            - regular["E25920"]
            - regular["E25960"]
        ).to_numpy()
        != 0,
        (regular["E30400"] + regular["E30500"]).to_numpy() / 0.9235
        - (regular["E00900"] + regular["E02100"]).to_numpy(),
        0.0,
    )
    legs = {
        leg["leg"]: leg["factor"]
        for group in summary[US_PUF_DONOR_AGING_SUMMARY_KEY]["groups"]
        if group["group"] == "partnership"
        for leg in group["legs"]
    }
    partnership = table["partnership_income"].to_numpy()[:_REGULAR]
    sign = np.where(partnership != 0, np.sign(partnership), np.sign(rebuilt))
    factor = np.where(sign > 0, legs["pos"], legs["neg"])
    np.testing.assert_allclose(
        aged["partnership_self_employment_net_earnings"].to_numpy()[:_REGULAR],
        rebuilt * factor,
        rtol=1e-12,
    )
    assert summary[US_PUF_DONOR_AGING_SUMMARY_KEY]["rebuild"]["synthetic_records"]


def test_gate_refuses_a_column_at_another_level(synthetic) -> None:
    declaration, source, _, table, aging = synthetic
    record = int(np.flatnonzero(source["E19800"].to_numpy()[:_REGULAR] != 0)[0])
    table.loc[record, "charitable_cash_donations"] *= declaration.carried_factor(
        "agi_per_return"
    ) / declaration.carried_factor("itemized_two_percent")

    with pytest.raises(ValueError, match="charitable_cash_donations"):
        aging.apply(table, columns=_DEFAULT_OUTPUTS)


def test_rebuild_refuses_a_column_that_is_not_the_archived_rule(synthetic) -> None:
    _, _, _, table, aging = synthetic
    column = "partnership_self_employment_net_earnings"
    record = int(np.flatnonzero(table[column].to_numpy()[:_REGULAR] != 0)[0])
    table.loc[record, column] += 1_000.0

    with pytest.raises(ValueError, match=column):
        aging.apply(table, columns=_DEFAULT_OUTPUTS)


def test_aging_refuses_an_undeclared_output(synthetic) -> None:
    _, _, _, table, aging = synthetic
    table["new_dollar_column"] = 1.0

    with pytest.raises(DonorAgingError, match="undeclared \\['new_dollar_column'\\]"):
        aging.apply(table, columns=[*_DEFAULT_OUTPUTS, "new_dollar_column"])


def test_aging_refuses_a_table_out_of_processed_order(synthetic) -> None:
    _, _, _, table, aging = synthetic

    with pytest.raises(ValueError, match="processed tax-unit order"):
        aging.apply(table.iloc[::-1].reset_index(drop=True), columns=_DEFAULT_OUTPUTS)


@pytest.mark.parametrize(
    "missing",
    [
        "partnership_net_loss_amount",
        "business_net_income_amount",
        "business_net_income_returns",
        "business_net_loss_amount",
        "business_net_loss_returns",
    ],
)
def test_resolution_refuses_a_feed_without_an_anchor_line(synthetic, missing) -> None:
    declaration, _, facts, _, _ = synthetic
    kept = [
        fact for fact in facts if fact.get("layout", {}).get("measure_id") != missing
    ]

    with pytest.raises(ValueError, match=missing):
        resolve_us_puf_donor_aging_plan(declaration, kept, build_year=_BUILD_YEAR)


# ---------------------------------------------------------------------------
# The pinned feed
# ---------------------------------------------------------------------------


def test_anchors_resolve_from_the_pinned_feed(pinned_feed_facts) -> None:  # noqa: F811
    declaration = _declaration()
    plan, index = resolve_us_puf_donor_aging_plan(
        declaration, pinned_feed_facts, build_year=_BUILD_YEAR
    )

    # Table 1.1 TY2023 AGI per return times the targets' AGI factor, over the
    # TY2015 level (microcosm#1248 step 0).
    assert index["growth_from_source_year"] == pytest.approx(
        1.5252325332618875, rel=1e-12
    )
    assert index["factors"]["agi_per_return"] == pytest.approx(
        1.5252325332618875 / 1.3559989182295513, rel=1e-12
    )
    for group in plan.groups:
        for leg in group.legs:
            lineage = dict(leg.lineage)
            if lineage.get("basis") == "agi_per_return":
                continue
            assert lineage["amount_source_record_id"], group.name
            assert lineage["returns_source_record_id"], group.name
    projections = TargetProjectionFactors(pinned_feed_facts)
    for group in declaration.groups:
        anchors = [
            leg["amount"]
            for leg in group["legs"]
            if leg["basis"] in ("anchor", "residual")
        ]
        for _, measure in group.get("related_measures", []):
            for anchor in anchors:
                expected = projections.for_soi_measure(
                    anchor, source_period=2023, build_period=_BUILD_YEAR
                )
                related = projections.for_soi_measure(
                    measure, source_period=2023, build_period=_BUILD_YEAR
                )
                assert related.factor == expected.factor, (group["name"], measure)


# ---------------------------------------------------------------------------
# The restricted PUF files
# ---------------------------------------------------------------------------

# As for the Schedule E alignment test: MICROCOSM_RESTRICTED_PUF_DIR points at
# a local copy of the pinned files.
_REAL_PUF_STORAGE = Path(
    os.environ.get(
        "MICROCOSM_RESTRICTED_PUF_DIR",
        Path.home()
        / "PolicyEngine"
        / ("policyengine" + "-us-data")
        / ("policyengine" + "_us_data")
        / "storage",
    )
)
_REAL_PROCESSED_PUF = _REAL_PUF_STORAGE / "puf_2024.h5"
_REAL_SOURCE_PUF = _REAL_PUF_STORAGE / "puf_2015.csv"
_REAL_PROCESSED_PUF_SHA256 = (
    "7669f5b5281f20080e77204f9bd4aabfad0aa101fa283e22caf9ba8d61d4d6df"
)
_REAL_SOURCE_PUF_SHA256 = (
    "0a7fd643edb1acc55c507db795914b41d232922be78c149b58d111f4672499df"
)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_real_donor_carries_its_declared_levels(pinned_feed_facts) -> None:  # noqa: F811
    if not _REAL_PROCESSED_PUF.exists() or not _REAL_SOURCE_PUF.exists():
        pytest.skip("Pinned restricted PUF artifacts are not available.")
    assert _file_sha256(_REAL_PROCESSED_PUF) == _REAL_PROCESSED_PUF_SHA256
    assert _file_sha256(_REAL_SOURCE_PUF) == _REAL_SOURCE_PUF_SHA256
    from microcosm.build.us_runtime.puf_donor_io import load_puf_tax_unit_donor

    summary: dict[str, object] = {}
    load_puf_tax_unit_donor(
        _REAL_PROCESSED_PUF,
        _REAL_SOURCE_PUF,
        donor_build_summary=summary,
        facts=pinned_feed_facts,
        build_year=_BUILD_YEAR,
    )

    receipt = summary[US_PUF_DONOR_AGING_SUMMARY_KEY]
    shares = {
        (check["group"], check["field"]): check["match_share"]
        for check in receipt["gate"]
    }
    # Every single-field index column carries its archived factor on every
    # nonzero record; the E19200 split on 76% (the archived mortgage
    # conversion; microcosm#1248 step 0).
    assert shares.pop(("interest_paid", "E19200")) == pytest.approx(0.761, abs=1e-3)
    assert set(shares.values()) == {1.0}
    assert receipt["rebuild"]["match_share"] == 1.0
    factors = {
        (group["group"], leg["leg"]): leg["factor"]
        for group in receipt["groups"]
        for leg in group["legs"]
    }
    # microcosm#2118: the partnership loss leg at TY2015 levels, now on net
    # business income (step 0 measured x1.991 on the AGI series).
    assert factors[("partnership", "neg")] == pytest.approx(2.062, abs=1e-3)


def test_mixed_capital_terms_age_by_the_sign_of_the_net() -> None:
    declaration = _declaration()
    rng = np.random.default_rng(1248)
    source = _synthetic_source(declaration, rng)
    source[["P22250", "P23250"]] = [2_000.0, -10_000.0]
    source.loc[0, ["P22250", "P23250"]] = [-2_000.0, 6_000.0]
    source.loc[2, ["P22250", "P23250"]] = [2_000.0, -2_000.0]
    arrays = _synthetic_arrays(source, rng)
    table = _synthetic_table(declaration, source, arrays, rng)
    short, long = "short_term_capital_gains", "long_term_capital_gains_before_response"
    # The table's random shares are 1 only up to rounding. Cancel exactly.
    table.loc[2, long] = -table.loc[2, short]
    # Give every synthetic record the same net loss as the regular loss rows.
    table.loc[_REGULAR:, [short, long]] = table.loc[1, [short, long]].to_numpy()
    facts = _synthetic_facts(declaration)
    facts.extend(
        [
            _cbo_income_source_projection_fact(2023, "net_capital_gain", value=100.0),
            _cbo_income_source_projection_fact(2024, "net_capital_gain", value=120.0),
        ]
    )
    aging = prepare_us_puf_donor_aging(
        facts=facts,
        build_year=_BUILD_YEAR,
        arrays=arrays,
        source_year_puf_csv=source,
        declaration=declaration,
    )
    aged = aging.apply(table, columns=_DEFAULT_OUTPUTS)
    # Only one gain return. Its two terms are -1/2 and 3/2 of the net.
    gain = _anchor_value("net_capital_gains_amount") / 10_000 * 1.2
    index = (15e12 / 155e6 * 1.08) / (_AGI_2015 / _RETURNS_2015)
    np.testing.assert_allclose(aged.loc[0, [short, long]], [-gain / 2, 1.5 * gain])
    np.testing.assert_allclose(
        aged.loc[1, [short, long]], [2_000 * index, -10_000 * index]
    )
    # Equal and opposite amounts take the gain factor and still cancel.
    np.testing.assert_allclose(aged.loc[2, [short, long]], [gain / 2, -gain / 2])
    assert aged.loc[2, short] + aged.loc[2, long] == 0
    for part in (
        "long_term_capital_gains_on_collectibles",
        "unrecaptured_section_1250_gain",
    ):
        for row in (0, 1, 2):
            factor = aged.loc[row, long] / table.loc[row, long]
            assert aged.loc[row, part] == pytest.approx(table.loc[row, part] * factor)
