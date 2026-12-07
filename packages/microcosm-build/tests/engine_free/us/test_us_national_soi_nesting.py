"""State rows take the level of the newer national control (microcosm#1243).

Fourteen SOI quantities bound two national rows of different tax years: the
Historic Table 2 US row, which is the total of the state rows' own file, and
a newer Publication 1304 row. Decision 2 of microcosm#1760: the newer row is
the national control, each state row keeps its share of its own file's US
total, and the Historic Table 2 US row stops binding. The pass runs in the
compile (``_nest_soi_state_rows_in_newer_national_controls``), on the shared
cross-grain operator with a derived control of the kind ``scaled``.

The first tests run the pass on small registries. The last one runs the
compile on the pinned feed, when ``MICROCOSM_US_CHRONICLE_FACTS`` names it.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from microcosm.build.cross_grain import (
    CONTROL_KEY,
    FACTOR_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
)
from microcosm.build.us_runtime import fiscal_targets, target_nesting
from microcosm.build.us_runtime.cross_grain_declarations import (
    NATIONAL_SOI,
    us_national_soi_nesting,
)
from microcosm.calibrate import TargetRegistry, TargetSpec

MEASURE = "taxable_pension_income_amount"
CONCEPT = "irs_soi.taxable_pension_income"
STATES = "irs_soi.ty2022.historic_table_2.state_broad"
OWN_US = "irs_soi.ty2022.historic_table_2.us"
CONTROL = "irs_soi.ty2023.table_1_4"
DISTRICTS = "irs_soi.ty2022.congressional_district_2022.all_returns"
#: The state rows are 90 of an own total of 100; the newer table says 120.
STATE_VALUES = {"01": 30.0, "06": 50.0, "36": 10.0}
FACTOR = 1.2


def _spec(
    name: str,
    value: float,
    *,
    record_set: str,
    level: str,
    measure: str = MEASURE,
    period: int = 2022,
    **metadata: str,
) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="tax_unit",
        value=value,
        measure=name,
        period=2024,
        source="fixture",
        family="irs_soi",
        metadata={
            "ledger_geography_level": level,
            "ledger_layout_record_set_id": record_set,
            "ledger_source_record_id": name,
            "ledger_source_concept": CONCEPT,
            "source_measure_id": measure,
            "source_period": str(period),
            "variable": "taxable_pension_income",
            "measure_mode": "sum",
            "filing_status": "All",
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "ledger_filter_income_range": "all",
            "ledger_filter_filing_status": "all",
            **metadata,
        },
    )


def _without(spec: TargetSpec, key: str) -> TargetSpec:
    metadata = {name: value for name, value in spec.metadata.items() if name != key}
    return TargetSpec(**{**spec.__dict__, "metadata": metadata})


def _state(code: str, value: float, **changes) -> TargetSpec:
    options = {"record_set": STATES, "level": "state", "state_fips": code, **changes}
    return _spec(f"state_{code}", value, **options)


def _district(name: str = "district_0101", **changes) -> TargetSpec:
    options = {
        "record_set": DISTRICTS,
        "level": "congressional_district",
        "state_fips": "01",
        "congressional_district_geoid": "0101",
        **changes,
    }
    return _spec(name, 4.0, **options)


def _registry(*extra: TargetSpec, drop: tuple[str, ...] = (), **changes) -> list:
    """The three sides of one pair, with ``changes`` to a named row."""

    rows = {
        "control": _spec(
            "control", 120.0, record_set=CONTROL, level="country", period=2023
        ),
        "own": _spec("own", 100.0, record_set=OWN_US, level="country"),
        **{
            f"state_{code}": _state(code, value) for code, value in STATE_VALUES.items()
        },
    }
    for name, replacement in changes.items():
        rows[name] = replacement
    return [spec for name, spec in rows.items() if name not in drop] + list(extra)


def _nest(specs: list) -> dict[str, TargetSpec]:
    registry = fiscal_targets._nest_soi_state_rows_in_newer_national_controls(
        TargetRegistry(specs, country="us")
    )
    return {spec.name: spec for spec in registry.specs}


def test_each_state_row_takes_one_factor_and_the_own_total_stops_binding() -> None:
    other = _spec("other", 7.0, record_set=CONTROL, level="country", measure="alimony")
    nested = _nest(_registry(other))

    # The total of the state rows' own file is gone; the control stays as it
    # was, and so does a row of another measure.
    assert set(nested) == {
        "control",
        "other",
        *(f"state_{code}" for code in STATE_VALUES),
    }
    assert nested["control"].value == 120.0 and nested["other"].value == 7.0
    assert PARENT_KEY not in nested["control"].metadata
    for code, value in STATE_VALUES.items():
        row = nested[f"state_{code}"]
        assert row.value == pytest.approx(value * FACTOR)
        metadata = row.metadata
        assert metadata[PARENT_KEY] == "control"
        assert metadata[CONTROL_KEY] == f"{NATIONAL_SOI}:{MEASURE}"
        assert float(metadata[FACTOR_KEY]) == pytest.approx(FACTOR)
        assert float(metadata[VALUE_BEFORE_KEY]) == value
        # The value lands at the control's period, and aging starts there.
        assert metadata["uprating_from_period"] == "2022"
        assert metadata["uprating_to_period"] == "2023"
        assert float(metadata["uprating_factor"]) == pytest.approx(FACTOR)
        assert metadata["uprating_index_source_record_id"] == "control"
        assert metadata["soi_share_total_source_record_id"] == "own"
    # The state rows keep their shares of their own file's total: they sum to
    # 90% of the control, not to the control.
    total = math.fsum(nested[f"state_{code}"].value for code in STATE_VALUES)
    assert total == pytest.approx(0.9 * 120.0)


def test_a_district_file_row_takes_the_factor_and_names_no_parent() -> None:
    districts = [
        _spec(
            f"district_{code}",
            value,
            record_set=DISTRICTS,
            level="congressional_district",
            state_fips=code[:2],
            congressional_district_geoid=code,
        )
        for code, value in (("0101", 4.0), ("0612", 9.0))
    ]
    nested = _nest(_registry(*districts))
    for row, value in zip(districts, (4.0, 9.0), strict=True):
        after = nested[row.name]
        assert after.value == pytest.approx(value * FACTOR)
        # Its parent is its state row, which the state-to-district bridge
        # gives it. It names none here.
        assert PARENT_KEY not in after.metadata and CONTROL_KEY not in after.metadata
        assert after.metadata["uprating_to_period"] == "2023"
        assert float(after.metadata["uprating_factor"]) == pytest.approx(FACTOR)


def test_a_filtered_row_of_the_same_measure_is_no_total() -> None:
    """A row with one more filter is not the total of its file: the count of
    the returns with three or more EITC children has the measure id of the
    return count in its record set."""

    filtered = {
        name: _spec(
            name,
            3.0,
            record_set=record_set,
            level="country",
            **{"ledger_filter_eitc_child_count": "three_or_more_qualifying_children"},
        )
        for name, record_set in (
            ("own_filtered", OWN_US),
            ("control_filtered", CONTROL),
        )
    }
    banded = _state("06", 2.0, agi_lower_bound="100000", agi_upper_bound="200000")
    banded = TargetSpec(**{**banded.__dict__, "name": "state_06_band"})
    joint = _state("36", 2.0, filing_status="Married Filing Jointly/Surviving Spouse")
    joint = TargetSpec(**{**joint.__dict__, "name": "state_36_joint"})
    nested = _nest(_registry(*filtered.values(), banded, joint))
    for name in (*filtered, "state_06_band", "state_36_joint"):
        assert nested[name].value in (2.0, 3.0)
        assert "uprating_factor" not in nested[name].metadata
    assert nested["state_06"].value == pytest.approx(50.0 * FACTOR)


def test_the_second_copy_of_the_own_total_stops_binding_too() -> None:
    """The return count has its Historic Table 2 US total in a second record
    set, and the declaration retires it with the first."""

    (pair,) = [pair for pair in us_national_soi_nesting().pairs if pair.retire_also]
    assert (pair.lower_measure, pair.retire_also) == ("return_count", ("state_2022",))
    count = {
        "measure": "return_count",
        "variable": "count",
        "measure_mode": "indicator_sum",
        "ledger_source_concept": pair.source_concept,
    }
    specs = [
        _spec(
            "control",
            120.0,
            record_set="irs_soi.ty2023.table_1_1",
            level="country",
            period=2023,
            **count,
        ),
        _spec("own", 100.0, record_set=OWN_US, level="country", **count),
        _spec(
            "copy",
            100.0,
            record_set="irs_soi.ty2022.state_2022.us.return_count",
            level="country",
            **count,
        ),
        *(_state(code, value, **count) for code, value in STATE_VALUES.items()),
    ]
    nested = _nest(specs)
    assert "own" not in nested and "copy" not in nested
    assert nested["state_01"].value == pytest.approx(30.0 * FACTOR)


@pytest.mark.parametrize(
    "specs",
    [
        _registry(drop=("control",)),
        # The control is older than the state rows.
        _registry(
            control=_spec(
                "control", 120.0, record_set=CONTROL, level="country", period=2021
            )
        ),
        # The registry holds no row of the state rows' own file.
        _registry(drop=("own", *(f"state_{code}" for code in STATE_VALUES))),
    ],
    ids=["no-control", "older-control", "no-row-of-the-own-file"],
)
def test_a_pair_with_no_newer_control_or_no_own_file_stays_as_it_is(specs) -> None:
    nested = _nest(specs)
    assert {name: spec.value for name, spec in nested.items()} == {
        spec.name: spec.value for spec in specs
    }
    assert all("uprating_factor" not in spec.metadata for spec in nested.values())


def test_the_own_total_stops_binding_beside_the_control_with_no_state_row() -> None:
    """Two national rows of one quantity cannot both be met, with or without
    state rows under them."""

    nested = _nest(_registry(drop=tuple(f"state_{code}" for code in STATE_VALUES)))
    assert set(nested) == {"control"}
    assert nested["control"].value == 120.0


#: The names of the state rows of ``_registry``.
STATE_NAMES = tuple(f"state_{code}" for code in STATE_VALUES)


def test_district_file_rows_take_the_factor_when_the_pair_has_no_state_row() -> None:
    """Every row below a scaled control takes the pair's factor, with or
    without state rows beside it. With no state row the factor is the control
    over the own total, the ratio that the operator gives state rows, so the
    district-file rows do not keep their own year's level under the newer
    row on a surface that binds them as they are (the national tool's
    ``full`` mode). Review of microcosm#1791: this branch once retired the own
    total and left the district rows."""

    districts = [
        _district("district_0101"),
        _district(
            "district_0612", state_fips="06", congressional_district_geoid="0612"
        ),
    ]
    receipts = target_nesting.start_nesting_receipts()
    try:
        nested = _nest(_registry(*districts, drop=STATE_NAMES))
    finally:
        target_nesting.stop_nesting_receipts()

    assert set(nested) == {"control", "district_0101", "district_0612"}
    for name in ("district_0101", "district_0612"):
        row = nested[name]
        assert row.value == pytest.approx(4.0 * FACTOR)
        assert float(row.metadata["uprating_factor"]) == pytest.approx(FACTOR)
        assert row.metadata["uprating_to_period"] == "2023"
        assert row.metadata["soi_share_total_source_record_id"] == "own"
        assert PARENT_KEY not in row.metadata
    # No operator pass ran (no state row): the pass's own receipt only.
    (entry,) = receipts
    (block,) = entry["pass_receipt"]["blocks"]
    assert (block["lower_rows"], block["follower_rows"]) == (0, 2)
    assert block["factor"] == pytest.approx(FACTOR)
    assert entry["pass_receipt"]["retired"] == ["own"]


def test_rows_below_a_control_with_no_us_total_of_their_file_are_refused() -> None:
    """District-file rows of a paired measure under the newer control, with no
    US total of their own file to take a share of, would keep their own
    year's level: the pass refuses, as it does for state rows."""

    with pytest.raises(ValueError, match="holds no US total of their file"):
        _nest(_registry(_district(), drop=("own", *STATE_NAMES)))


def _plan(specs: list) -> object:
    """The plan of the pair of ``MEASURE`` for a small registry."""

    nesting = us_national_soi_nesting()
    totals: dict = {}
    for index, spec in enumerate(specs):
        key = fiscal_targets._soi_all_returns_total_key(spec)
        if key is not None:
            totals.setdefault(key, []).append(index)
    (pair,) = [pair for pair in nesting.pairs if pair.lower_measure == MEASURE]
    return fiscal_targets._plan_national_soi_pair(pair, nesting, specs, totals)


@pytest.mark.parametrize(
    ("specs", "shape", "states", "followers"),
    [
        (_registry(drop=("control", "own", *STATE_NAMES)), "ABSENT", 0, 0),
        (_registry(drop=("control",)), "NO_CONTROL", 0, 0),
        (
            _registry(_district(), drop=("control", "own", *STATE_NAMES)),
            "NO_CONTROL",
            0,
            0,
        ),
        (_registry(drop=("own", *STATE_NAMES)), "CONTROL_ONLY", 0, 0),
        (
            _registry(
                control=_spec(
                    "control", 120.0, record_set=CONTROL, level="country", period=2021
                )
            ),
            "OLDER_CONTROL",
            0,
            0,
        ),
        (_registry(), "SCALE", 3, 0),
        (_registry(_district()), "SCALE", 3, 1),
        (_registry(_district(), drop=STATE_NAMES), "SCALE", 0, 1),
        (_registry(drop=STATE_NAMES), "SCALE", 0, 0),
    ],
    ids=[
        "absent",
        "no-control",
        "no-control-district-rows",
        "control-only",
        "older-control",
        "states",
        "states-and-districts",
        "districts-only",
        "own-total-only",
    ],
)
def test_each_layout_of_a_pair_has_one_shape(specs, shape, states, followers) -> None:
    """The pass plans each pair into one shape, then applies the plans. A
    plan that scales names the state rows and the district-file rows
    together, so no shape can scale one and skip the other."""

    plan = _plan(specs)
    assert plan.shape.name == shape
    assert (len(plan.states), len(plan.followers)) == (states, followers)
    if shape == "SCALE":
        assert [specs[index].name for index in plan.retired] == ["own"]
    else:
        assert plan.retired == ()


def test_every_row_below_a_scaled_control_takes_the_pair_factor() -> None:
    """Property over the layouts of one pair: the control absent, of an older
    tax year or of a newer one; the own total absent, of the state rows' tax
    year or of an older one; zero to three state rows and zero to three
    district-file rows. Each layout refuses, or leaves every row as it was,
    or stops the own total from binding and gives every row below the control
    the one factor control / own total. The expected outcome follows the
    documented rule, not the code's branches."""

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    rows_year = 2022
    values = st.integers(min_value=1, max_value=10_000_000)

    def expected(control_year, own_year, states, districts):
        below = states + districts
        if control_year is None or not (own_year or below):
            return "unchanged"
        lower = rows_year if states else (own_year or rows_year)
        if control_year < lower:
            return "unchanged"
        if below and own_year != rows_year:
            return "refuse"
        return "scale"

    @settings(max_examples=300, deadline=None)
    @given(
        control_year=st.sampled_from([None, 2021, 2023]),
        own_year=st.sampled_from([None, 2020, rows_year]),
        state_values=st.lists(values, max_size=3),
        district_values=st.lists(values, max_size=3),
        control_value=values,
        own_value=values,
    )
    def check(
        control_year, own_year, state_values, district_values, control_value, own_value
    ):
        codes = ("01", "06", "36")
        specs = [
            *(
                [
                    _spec(
                        "control",
                        float(control_value),
                        record_set=CONTROL,
                        level="country",
                        period=control_year,
                    )
                ]
                if control_year is not None
                else []
            ),
            *(
                [
                    _spec(
                        "own",
                        float(own_value),
                        record_set=OWN_US,
                        level="country",
                        period=own_year,
                    )
                ]
                if own_year is not None
                else []
            ),
            *(
                _state(code, float(value))
                for code, value in zip(codes, state_values, strict=False)
            ),
            *(
                _district(
                    f"district_{code}01",
                    state_fips=code,
                    congressional_district_geoid=f"{code}01",
                )
                for code in codes[: len(district_values)]
            ),
        ]
        specs = [
            TargetSpec(**{**spec.__dict__, "value": float(value)})
            if spec.name.startswith("district_")
            else spec
            for spec, value in zip(
                specs,
                [None] * (len(specs) - len(district_values)) + list(district_values),
                strict=True,
            )
        ]
        outcome = expected(
            control_year, own_year, len(state_values), len(district_values)
        )
        if outcome == "refuse":
            with pytest.raises(ValueError):
                _nest(specs)
            return
        nested = _nest(specs)
        before = {spec.name: spec for spec in specs}
        if outcome == "unchanged":
            assert {name: spec.value for name, spec in nested.items()} == {
                name: spec.value for name, spec in before.items()
            }
            assert all("uprating_factor" not in s.metadata for s in nested.values())
            return
        # Scaled: the own total stops binding, the control stays, and every
        # row below the control takes the one factor.
        assert "own" not in nested and nested["control"].value == control_value
        below = [name for name in before if name.startswith(("state_", "district_"))]
        assert set(nested) == {"control", *below}
        factor = control_value / own_value
        for name in below:
            assert nested[name].value == pytest.approx(
                before[name].value * factor, rel=1e-12
            )
            assert float(nested[name].metadata["uprating_factor"]) == pytest.approx(
                factor, rel=1e-12
            )

    check()


def _second_pair(states: dict[str, float]) -> list[TargetSpec]:
    """The three sides of a second declared pair, wages and salaries."""

    wages = {
        "measure": "wages_salaries_amount",
        "variable": "employment_income",
        "ledger_source_concept": "irs_soi.total_wages",
    }
    return [
        _spec(
            "wages_control",
            300.0,
            record_set=CONTROL,
            level="country",
            period=2023,
            **wages,
        ),
        _spec("wages_own", 200.0, record_set=OWN_US, level="country", **wages),
        *(
            TargetSpec(**{**_state(code, value, **wages).__dict__, "name": name})
            for code, value in states.items()
            for name in (f"wages_state_{code}",)
        ),
    ]


def test_a_control_counts_through_the_mask_its_universe_implies() -> None:
    """Property of the universe rule (microcosm#1760): a table's return
    universe counts only through the mask it implies on the SOI slice.

    A Table 2.1 row over itemized returns carries the itemizer mask, and so
    does a Historic Table 2 row of a Schedule A item, which only itemizers
    claim: one quantity, so the pair scales. A control without the mask its
    universe implies, or over returns excluding dependents (a mask the slice
    cannot apply), is no total, so nothing changes. A control that is a total
    beside rows of another mask binds another quantity, and the compile
    refuses. The expected outcome follows this rule, not the code's
    branches."""

    pytest.importorskip("hypothesis")
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    measure, concept = "real_estate_taxes_amount", "irs_soi.real_estate_taxes"
    control_set = "irs_soi.ty2023.table_2_1.itemized_all_returns"

    def row(name, value, *, itemized, **options):
        mask = {"itemized_only": "true"} if itemized else {}
        return _spec(
            name,
            value,
            measure=measure,
            ledger_source_concept=concept,
            variable="real_estate_taxes",
            **mask,
            **options,
        )

    def expected(universe, control_itemized, own_itemized, state_itemized):
        total = universe == "all_returns" or (
            universe == "itemized_returns" and control_itemized
        )
        if not total:
            return "unchanged"
        if not control_itemized == own_itemized == state_itemized:
            return "refuse"
        return "scale"

    @settings(max_examples=100, deadline=None)
    @given(
        universe=st.sampled_from(
            ["all_returns", "itemized_returns", "returns_excluding_dependents"]
        ),
        control_itemized=st.booleans(),
        own_itemized=st.booleans(),
        state_itemized=st.booleans(),
    )
    # The six Schedule A pairs: Table 2.1 and Historic Table 2 both carry the mask.
    @example(
        universe="itemized_returns",
        control_itemized=True,
        own_itemized=True,
        state_itemized=True,
    )
    # Taxable interest is not a Schedule A item: Table 2.1's itemized rows
    # measure another population, so such a pair is refused.
    @example(
        universe="itemized_returns",
        control_itemized=True,
        own_itemized=False,
        state_itemized=False,
    )
    # Table 4.3, over returns excluding dependents, is no total.
    @example(
        universe="returns_excluding_dependents",
        control_itemized=False,
        own_itemized=False,
        state_itemized=False,
    )
    def check(universe, control_itemized, own_itemized, state_itemized):
        specs = [
            row(
                "control",
                120.0,
                itemized=control_itemized,
                record_set=control_set,
                level="country",
                period=2023,
                soi_return_universe=universe,
            ),
            row(
                "own", 100.0, itemized=own_itemized, record_set=OWN_US, level="country"
            ),
            *(
                row(
                    f"state_{code}",
                    value,
                    itemized=state_itemized,
                    record_set=STATES,
                    level="state",
                    state_fips=code,
                )
                for code, value in STATE_VALUES.items()
            ),
        ]
        outcome = expected(universe, control_itemized, own_itemized, state_itemized)
        if outcome == "refuse":
            with pytest.raises(ValueError, match="quantity"):
                _nest(specs)
            return
        nested = _nest(specs)
        factor = 1.2 if outcome == "scale" else 1.0
        for code, value in STATE_VALUES.items():
            assert nested[f"state_{code}"].value == pytest.approx(value * factor)
        assert ("own" in nested) == (outcome == "unchanged")

    check()


def test_a_state_with_no_row_of_one_pair_takes_no_share_there() -> None:
    """Each pair is a pass of its own: a state that one pair lacks does not
    stop the other pair, and the states of the first pair keep their shares."""

    nested = _nest([*_registry(), *_second_pair({"01": 60.0, "06": 100.0})])
    assert "own" not in nested and "wages_own" not in nested
    assert "wages_state_36" not in nested
    for code, value in STATE_VALUES.items():
        assert nested[f"state_{code}"].value == pytest.approx(value * FACTOR)
    for code, value in (("01", 60.0), ("06", 100.0)):
        row = nested[f"wages_state_{code}"]
        assert row.value == pytest.approx(value * 1.5)
        assert row.metadata[PARENT_KEY] == "wages_control"


def test_the_pass_records_what_it_did_where_a_stage_keeps_the_receipts() -> None:
    district = _spec(
        "district_0101",
        4.0,
        record_set=DISTRICTS,
        level="congressional_district",
        state_fips="01",
        congressional_district_geoid="0101",
    )
    older = _second_pair({"01": 60.0})
    older[0] = TargetSpec(
        **{
            **older[0].__dict__,
            "metadata": {**older[0].metadata, "source_period": "2021"},
        }
    )
    receipts = target_nesting.start_nesting_receipts()
    try:
        _nest([*_registry(district), *older])
    finally:
        target_nesting.stop_nesting_receipts()
    assert [entry["pass"] for entry in receipts] == [NATIONAL_SOI, NATIONAL_SOI]
    # The operator's receipt of the one pair that ran, then the pass's own.
    assert "operator_receipt" in receipts[0]
    own = receipts[1]["pass_receipt"]
    assert own["retired"] == ["own"]
    (block,) = own["blocks"]
    assert (block["concept"], block["control"], block["own_total"]) == (
        MEASURE,
        "control",
        "own",
    )
    assert block["factor"] == pytest.approx(FACTOR)
    assert (block["lower_rows"], block["follower_rows"]) == (3, 1)
    (left,) = own["left_as_they_are"]
    assert left["measure"] == "wages_salaries_amount"
    assert "older than the state rows' own file" in left["reason"]
    # With no record started, the pass records nothing and runs the same.
    assert _nest(_registry())["state_01"].value == pytest.approx(30.0 * FACTOR)


def test_a_derivation_that_cannot_run_names_its_quantity() -> None:
    leg = target_nesting.ShareLeg(
        concept=MEASURE,
        control_name="control",
        control_value=120.0,
        total_name="own",
        total_value=0.0,
        lower=(("01", 30.0),),
    )
    with pytest.raises(ValueError, match=f"{MEASURE}.*control over own.*zero"):
        target_nesting.national_share_surface(NATIONAL_SOI, [leg])


@pytest.mark.parametrize(
    ("specs", "refusal"),
    [
        (
            _registry(
                _spec(
                    "control_2", 121.0, record_set=CONTROL, level="country", period=2023
                )
            ),
            "has 1 US total.s. of its own file and 2 national control.s.",
        ),
        (
            _registry(_spec("own_2", 101.0, record_set=OWN_US, level="country")),
            "has 2 US total.s. of its own file and 1 national control.s.",
        ),
        (
            _registry(state_06=_state("06", 50.0, period=2021)),
            "are of 2 periods",
        ),
        (
            _registry(state_06=_state("06", 50.0, uprating_factor="2.0")),
            "already rebased by another rule",
        ),
        (
            _registry(state_06=_state("06", 50.0, variable="pension_contributions")),
            "bind 2 quantities",
        ),
        (
            _registry(
                control=_spec(
                    "control",
                    120.0,
                    record_set=CONTROL,
                    level="country",
                    period=2023,
                    ledger_source_concept="irs_soi.pensions_and_annuities",
                )
            ),
            "the concept match of the pair must be checked again",
        ),
        (
            _registry(state_06=_without(_state("06", 50.0), "ledger_source_concept")),
            "'irs_soi.taxable_pension_income', 'no concept'",
        ),
        # The control binds beside state rows, and the US total of their own
        # file and tax year is not there: the state rows cannot take a share.
        (
            _registry(drop=("own",)),
            "holds no US total of their file",
        ),
        (
            _registry(
                own=_spec("own", 100.0, record_set=OWN_US, level="country", period=2021)
            ),
            "holds the US total of their file for 2021",
        ),
        (
            _registry(
                control=_spec(
                    "control", 0.0, record_set=CONTROL, level="country", period=2023
                )
            ),
            "must be of one sign and not zero",
        ),
        (
            _registry(
                control=TargetSpec(
                    **{
                        **_spec(
                            "control",
                            120.0,
                            record_set=CONTROL,
                            level="country",
                            period=2023,
                        ).__dict__,
                        "value": -120.0,
                        "signed": True,
                    }
                )
            ),
            "must be of one sign and not zero",
        ),
        # A follower is matched by its measure id, so it must be of the state
        # rows' tax year and bind their quantity.
        (
            _registry(
                _district(
                    record_set="irs_soi.ty2023.congressional_district_2023.all_returns",
                    period=2023,
                )
            ),
            "only when the two files are of one tax year",
        ),
        (
            _registry(_district(variable="pension_contributions")),
            "a follower takes the factor of its own quantity only",
        ),
    ],
    ids=[
        "two-controls",
        "two-own-totals",
        "two-periods",
        "already-rebased",
        "another-quantity",
        "another-concept",
        "no-concept",
        "no-own-total",
        "own-total-of-another-year",
        "control-of-zero",
        "control-of-the-other-sign",
        "follower-of-another-year",
        "follower-of-another-quantity",
    ],
)
def test_a_pair_that_is_not_one_quantity_from_one_file_is_refused(
    specs, refusal
) -> None:
    with pytest.raises(ValueError, match=refusal):
        _nest(specs)


def test_the_band_rule_reads_the_period_that_a_state_total_is_at() -> None:
    """A state AGI band is a share of the state total that binds, and it
    lands at that total's period. A total that took the level of a newer
    control is at the control's period."""

    count = {
        "measure": "return_count",
        "variable": "count",
        "measure_mode": "indicator_sum",
    }
    state = _state("08", 10.0, record_set=STATES + ".co.all", **count)
    plain = fiscal_targets._soi_state_agi_band_controls(
        TargetRegistry([state], country="us")
    )
    assert plain[("08", "return_count")].source_period == "2022"
    rebased = TargetSpec(
        **{
            **state.__dict__,
            "metadata": {
                **state.metadata,
                "uprating_factor": "1.2",
                "uprating_to_period": "2023",
            },
        }
    )
    moved = fiscal_targets._soi_state_agi_band_controls(
        TargetRegistry([rebased], country="us")
    )
    assert moved[("08", "return_count")].source_period == "2023"


#: Each pair on the pinned feed: the factor of its state rows (the newer
#: national value over the Historic Table 2 US total, both as published), and
#: the sum of its state rows over the control after the pass.
PINNED_PAIRS = {
    "adjusted_gross_income": (1.034062, 0.9928),
    "return_count": (1.005955, 0.9941),
    "wages_salaries_amount": (1.051009, 0.9921),
    "wages_salaries_returns": (1.006934, 0.9947),
    "taxable_ira_distributions_amount": (1.007976, 0.9967),
    "taxable_ira_distributions_returns": (1.016079, 0.9973),
    "taxable_pension_income_amount": (1.037289, 0.9950),
    "taxable_pension_income_returns": (0.986314, 0.9956),
    "taxable_social_security_amount": (1.156103, 0.9977),
    "taxable_social_security_returns": (1.050732, 0.9968),
    "unemployment_compensation_amount": (1.033383, 0.9966),
    "unemployment_compensation_returns": (1.010681, 0.9979),
    "itemized_deductions_amount": (1.061997, 0.9967),
    "taxable_income_amount": (1.022693, 0.9919),
    # The three Schedule A items under Table 2.1 (re-pin to Chronicle
    # e24e290e, microcosm#1760).
    "charitable_amount": (0.959231, 0.9950),
    "charitable_returns": (0.971228, 0.9987),
    "limited_state_local_taxes_amount": (0.987186, 0.9990),
    "limited_state_local_taxes_returns": (0.997299, 0.9988),
    "real_estate_taxes_amount": (1.022698, 0.9988),
    "real_estate_taxes_claims": (0.992795, 0.9991),
}
#: The thirteen paired measures that the district file binds: eleven of the
#: fourteen of microcosm#1243 (wages and taxable income are deferred there)
#: and the charitable deduction (SALT and real estate taxes are deferred).
PINNED_FOLLOWER_MEASURES = 13


def test_the_pinned_feed_nests_the_twenty_pairs() -> None:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned e24e290 feed")
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    facts = load_ledger_consumer_artifact(
        Path(feed),
        expected_facts_sha256=load_us_chronicle_feed().facts_sha256,
        expected_manifest_sha256=None,
    ).facts
    registry = fiscal_targets.compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        congressional_district_vintage_crosswalk=(
            load_congressional_district_vintage_crosswalk(
                default_congressional_district_vintage_crosswalk_path()
            )
        ),
        age_targets=True,
    )
    by_name = {spec.name: spec for spec in registry.specs}
    nesting = us_national_soi_nesting()
    assert {pair.lower_measure for pair in nesting.pairs} == set(PINNED_PAIRS)
    followers = 0
    for pair in nesting.pairs:
        rows = [
            spec
            for spec in registry.specs
            if spec.metadata.get(CONTROL_KEY) == f"{NATIONAL_SOI}:{pair.lower_measure}"
        ]
        assert len(rows) == 51, pair.lower_measure
        assert {spec.metadata["ledger_geography_level"] for spec in rows} == {"state"}
        (parent_name,) = {spec.metadata[PARENT_KEY] for spec in rows}
        parent = by_name[parent_name]
        assert parent.metadata["source_measure_id"] == pair.control_measure
        # Every row of the pair carries the declared concept.
        assert {spec.metadata["ledger_source_concept"] for spec in (*rows, parent)} == {
            pair.source_concept
        }
        (factor,) = {spec.metadata[FACTOR_KEY] for spec in rows}
        pinned_factor, pinned_share = PINNED_PAIRS[pair.lower_measure]
        assert float(factor) == pytest.approx(pinned_factor, abs=5e-7)
        # A state row and its control age from one period by one factor, so
        # the state rows are the same share of the control after aging.
        assert {spec.metadata["aging_factor"] for spec in rows} == {
            parent.metadata["aging_factor"]
        }
        share = math.fsum(spec.value for spec in rows) / parent.value
        assert share == pytest.approx(pinned_share, abs=5e-5)
        # The total of the state rows' own file does not bind.
        (own_id,) = {spec.metadata["soi_share_total_source_record_id"] for spec in rows}
        assert not [
            spec
            for spec in registry.specs
            if spec.metadata.get("ledger_source_record_id") == own_id
        ]
        district_rows = [
            spec
            for spec in registry.specs
            if spec.metadata.get("congressional_district_geoid")
            and spec.metadata.get("source_measure_id") == pair.lower_measure
            and spec.metadata.get("uprating_index")
            == f"national_control_{pair.control_measure}"
        ]
        if district_rows:
            followers += 1
            assert len(district_rows) == 436
            assert {spec.metadata["uprating_factor"] for spec in district_rows} == {
                rows[0].metadata["uprating_factor"]
            }
            assert all(PARENT_KEY not in spec.metadata for spec in district_rows)
    assert followers == PINNED_FOLLOWER_MEASURES
    # No Historic Table 2 US total of a paired measure is left, nor its copy.
    assert not [
        spec.name
        for spec in registry.specs
        if spec.metadata.get("ledger_geography_level") == "country"
        and fiscal_targets._soi_all_returns_total_key(spec) is not None
        and fiscal_targets._soi_all_returns_total_key(spec)[1]
        in ("historic_table_2", "state_2022")
        and spec.metadata.get("source_measure_id") in PINNED_PAIRS
    ]
    # A state AGI band follows its state total onto the control's period.
    bands = [
        spec for spec in registry.specs if spec.metadata.get("state_agi_band_share")
    ]
    assert len(bands) == 408
    assert {spec.metadata["uprating_to_period"] for spec in bands} == {"2023"}
