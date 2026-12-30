"""State rows take the level of the newer national control (microcosm#1243),
and district rows the level of their state row, in one call (microcosm#1760).

Fourteen SOI quantities bound two national rows of different tax years: the
Historic Table 2 US row, which is the total of the state rows' own file, and
a newer Publication 1304 row. Decision 2 of microcosm#1760: the newer row is
the national control, each state row keeps its share of its own file's US
total, and the Historic Table 2 US row stops binding. A row of the district
file keeps its share of its Historic Table 2 state row and takes the state
row's level, after the state row took its control. The compile runs both
tiers in one call of the shared cross-grain operator
(``fiscal_targets._nest_soi_levels``, ``target_nesting.nest_soi_levels``),
with a derived control of the kind ``scaled`` for the national tier.

A run that selects county rows passes the county facts too, and the call
adds the county tier: a child tier, which moves no row that the call makes
without it (ruling 5 of microcosm#1760).

The first tests run the call on small registries. The last one runs the
compile on the pinned feed, when ``MICROCOSM_US_CHRONICLE_FACTS`` names it.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from microcosm.build.cross_grain import (
    CONTROL_KEY,
    FACTOR_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
)
from microcosm.build.target_adjustments import Rescale, adjust
from microcosm.build.us_runtime import fiscal_targets, target_nesting
from microcosm.build.us_runtime.cross_grain_declarations import (
    DISTRICT_SOI,
    NATIONAL_SOI,
    STATE_AGI_BANDS,
    us_national_soi_nesting,
)
from microcosm.calibrate import TargetRegistry, TargetSpec
from test_support.microcosm_build import us_county_tier, us_population_tier
from test_support.microcosm_build.us_fiscal_targets import (
    soi_record_set_spec_id,
    table_4_3_universe_bridge,  # noqa: F401 - the fixture of the bridge tests
)

MEASURE = "taxable_pension_income_amount"
CONCEPT = "irs_soi.taxable_pension_income"
STATES = "irs_soi.ty2022.historic_table_2.state_broad"
OWN_US = "irs_soi.ty2022.historic_table_2.us"
CONTROL = "irs_soi.ty2023.table_1_4"
DISTRICTS = "irs_soi.ty2022.congressional_district_2022.all_returns"
#: The state rows are 90 of an own total of 100; the newer table says 120.
STATE_VALUES = {"01": 30.0, "06": 50.0, "36": 10.0}
FACTOR = 1.2
#: The names of the state rows of ``_registry``.
STATE_NAMES = tuple(f"state_{code}" for code in STATE_VALUES)
#: Two districts in each state of ``STATE_VALUES``, on the source plan and on
#: the current one: no state is at-large on the source plan, and a state's
#: district rows are complete with its two rows.
DISTRICT_CODES = ("0101", "0102", "0611", "0612", "3601", "3602")
CROSSWALK = pd.DataFrame(
    {
        "source_geography_id": [f"5001700US{code}" for code in DISTRICT_CODES],
        "target_geography_id": [f"5001900US{code}" for code in DISTRICT_CODES],
    }
)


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
            # The contract of its record set, as each SOI row of the feed
            # names it: it places a row on the SOI surface.
            "ledger_layout_record_set_spec_id": soi_record_set_spec_id(record_set),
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


def _district(code: str = "0101", value: float = 4.0, **changes) -> TargetSpec:
    options = {
        "record_set": DISTRICTS,
        "level": "congressional_district",
        "state_fips": code[:2],
        "congressional_district_geoid": code,
        **changes,
    }
    return _spec(f"district_{code}", value, **options)


def _block(state: str, *values: float, **changes) -> list[TargetSpec]:
    """The district rows of ``state``: one for each of its two districts."""

    codes = [code for code in DISTRICT_CODES if code[:2] == state]
    return [
        _district(code, value, **changes)
        for code, value in zip(codes, values, strict=True)
    ]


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


def _nest(
    specs: list, *, crosswalk: pd.DataFrame | None = CROSSWALK
) -> dict[str, TargetSpec]:
    registry = fiscal_targets._nest_soi_levels(
        TargetRegistry(specs, country="us"), (), crosswalk=crosswalk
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


def test_a_district_row_takes_its_state_rows_level_and_period() -> None:
    """A district row keeps its share of its Historic Table 2 state row and
    takes the state row's level, after the state row took its national
    control, in the same call. It sits at the state row's period, so target
    aging gives the two one factor."""

    nested = _nest(_registry(*_block("01", 10.0, 15.0)))
    state = nested["state_01"]
    assert state.value == pytest.approx(30.0 * FACTOR)
    # The district rows sum to 25 and their state row is now 36: each takes
    # 36 / 25, not the national factor.
    factor = state.value / 25.0
    for code, value in (("0101", 10.0), ("0102", 15.0)):
        row = nested[f"district_{code}"]
        metadata = row.metadata
        assert row.value == pytest.approx(value * factor, rel=1e-12)
        assert metadata[PARENT_KEY] == "state_01"
        assert metadata[CONTROL_KEY].startswith(f"{DISTRICT_SOI}:")
        assert float(metadata[FACTOR_KEY]) == pytest.approx(factor, rel=1e-12)
        assert float(metadata[VALUE_BEFORE_KEY]) == value
        # The state row's period keys, and its own factor from its source value.
        for key in (
            "uprating_index",
            "uprating_to_period",
            "uprating_index_source_period",
            "uprating_index_source_record_id",
        ):
            assert metadata[key] == state.metadata[key]
        assert metadata["uprating_to_period"] == "2023"
        assert metadata["uprating_from_period"] == "2022"
        assert metadata["uprating_factor"] == metadata[FACTOR_KEY]
    total = math.fsum(nested[f"district_{code}"].value for code in ("0101", "0102"))
    assert total == pytest.approx(state.value, rel=1e-12)
    # The states with no district row keep their national level.
    assert nested["state_06"].value == pytest.approx(50.0 * FACTOR)


@pytest.mark.parametrize(
    ("specs", "crosswalk", "refusal"),
    [
        (
            _registry(*_block("01", 10.0, 15.0), drop=STATE_NAMES),
            CROSSWALK,
            "has no state parent in either vintage",
        ),
        (
            _registry(*_block("01", 10.0, 15.0)),
            None,
            "no congressional-district crosswalk",
        ),
        (
            _registry(_district(record_set=STATES)),
            CROSSWALK,
            "are not of the congressional-district file",
        ),
        (
            _registry(*_block("01", 10.0, 15.0, variable="pension_contributions")),
            CROSSWALK,
            "materializes differently",
        ),
        (
            _registry(*_block("01", 10.0, 15.0, period=2023)),
            CROSSWALK,
            "a child holds a share of its parent's period",
        ),
        (
            _registry(_district("0101", 10.0)),
            CROSSWALK,
            "does not hold the declared",
        ),
    ],
    ids=[
        "no-state-row",
        "no-crosswalk",
        "not-of-the-district-file",
        "another-quantity",
        "another-period",
        "a-district-missing",
    ],
)
def test_a_district_row_that_cannot_nest_is_refused(specs, crosswalk, refusal) -> None:
    """A district row nests in its state row or the compile refuses: with no
    state row of its concept, with no crosswalk to name its state's
    districts, with no bridge (a row that is not of the district file), with
    another quantity or another period than its state row, or with a
    district of its state missing."""

    with pytest.raises(ValueError, match=refusal):
        _nest(specs, crosswalk=crosswalk)


def test_a_district_row_of_a_one_seat_state_leaves_whatever_its_file() -> None:
    """In a state with one seat on the source plan, a district row is a copy
    of a state row: the district file's own row there, or a seat that the
    crosswalk filled from a Historic Table 2 state total. The register keeps
    both off, beside the nested rows of the states with districts, and the
    call records them."""

    crosswalk = pd.concat(
        [
            CROSSWALK,
            pd.DataFrame(
                {
                    "source_geography_id": ["5001700US5000"],
                    "target_geography_id": ["5001900US5000"],
                }
            ),
        ],
        ignore_index=True,
    )
    filled = _district("5000", 3.0, record_set=STATES)
    filled = TargetSpec(**{**filled.__dict__, "name": "filled_5000"})
    receipts = target_nesting.start_nesting_receipts()
    try:
        nested = _nest(
            _registry(*_block("01", 10.0, 15.0), _district("5000", 3.0), filled),
            crosswalk=crosswalk,
        )
    finally:
        target_nesting.stop_nesting_receipts()

    assert not {"district_5000", "filled_5000"} & set(nested)
    assert nested["district_0101"].value == pytest.approx(36.0 * 10.0 / 25.0)
    district = target_nesting.last_pass_receipt(receipts, DISTRICT_SOI)
    assert district["dropped"] == {"at_large_on_source_plan": 2}
    assert district["at_large_on_source_plan"] == ["50"]


def test_a_filtered_row_of_the_same_measure_is_no_total() -> None:
    """A row with one more filter is not the total of its file: the count of
    the returns with three or more EITC children has the measure id of the
    return count in its record set. So it neither controls nor stops binding.
    A filtered row of the state rows' own file is a part of that file's
    total, so it keeps its share and takes the pair's factor: a state row on
    the leg of its own concept, a US row as a part of the own total."""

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
    assert "own" not in nested and nested["control"].value == 120.0
    assert nested["control_filtered"].value == 3.0
    assert "uprating_factor" not in nested["control_filtered"].metadata
    concepts = set()
    for name, value in (
        ("own_filtered", 3.0),
        ("state_06_band", 2.0),
        ("state_36_joint", 2.0),
    ):
        metadata = nested[name].metadata
        assert nested[name].value == pytest.approx(value * FACTOR)
        assert float(metadata[FACTOR_KEY]) == pytest.approx(FACTOR)
        assert metadata["uprating_to_period"] == "2023"
        concepts.add(metadata[CONTROL_KEY])
    # Each filtered row is a concept of its own, apart from the total's.
    assert len(concepts) == 3 and f"{NATIONAL_SOI}:{MEASURE}" not in concepts
    assert nested["state_06"].value == pytest.approx(50.0 * FACTOR)


def test_the_second_copy_of_the_own_total_stops_binding_too() -> None:
    """The return count has its Historic Table 2 US total in a second record
    set, and the declaration retires it with the first."""

    (pair,) = [pair for pair in us_national_soi_nesting().pairs if pair.retire_also]
    assert (pair.lower_measure, pair.retire_also) == ("return_count", ("state_2023",))
    (copy_family,) = pair.retire_also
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
            record_set=f"irs_soi.ty2023.{copy_family}.us.return_count",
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
    if any(
        s.name == "control" and s.metadata["source_period"] == "2021" for s in specs
    ):
        with pytest.raises(ValueError, match="older than its distribution"):
            _nest(specs)
        return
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


def _plan(specs: list) -> object:
    """The plan of the pair of ``MEASURE`` for a small registry."""

    nesting = us_national_soi_nesting()
    rows, totals = fiscal_targets._soi_rows_and_totals(specs)
    (pair,) = [pair for pair in nesting.pairs if pair.lower_measure == MEASURE]
    return fiscal_targets._plan_national_soi_pair(
        pair, nesting, specs, rows, totals, frozenset()
    )


@pytest.mark.parametrize(
    ("specs", "shape", "states"),
    [
        (_registry(drop=("control", "own", *STATE_NAMES)), "ABSENT", 0),
        (_registry(drop=("control",)), "NO_CONTROL", 0),
        (_registry(drop=("own", *STATE_NAMES)), "CONTROL_ONLY", 0),
        (
            _registry(
                control=_spec(
                    "control", 120.0, record_set=CONTROL, level="country", period=2021
                )
            ),
            "OLDER_CONTROL",
            0,
        ),
        (_registry(), "SCALE", 3),
        (_registry(*_block("01", 10.0, 15.0)), "SCALE", 3),
        (_registry(drop=STATE_NAMES), "SCALE", 0),
    ],
    ids=[
        "absent",
        "no-control",
        "control-only",
        "older-control",
        "states",
        "states-and-districts",
        "own-total-only",
    ],
)
def test_each_layout_of_a_pair_has_one_shape(specs, shape, states) -> None:
    """The call plans each pair into one shape, then applies the plans. A
    district row is not in a pair's plan: it takes its level from its state
    row, in the district tier of the same call."""

    if shape == "OLDER_CONTROL":
        with pytest.raises(ValueError, match="older than its distribution"):
            _plan(specs)
        return
    plan = _plan(specs)
    assert plan.shape.name == shape
    assert len(plan.states) == states
    if shape == "SCALE":
        assert [specs[index].name for index in plan.retired] == ["own"]
    else:
        assert plan.retired == ()


#: One pair of each kind: the control and the state rows of one concept, a
#: concept bridge (row 1 of microcosm#1760, capital gains) and a universe
#: bridge (row 2, taxable interest, as ``table_4_3_universe_bridge_nesting``
#: declares it).
PAIR_KINDS = {
    "same-concept": MEASURE,
    "concept-bridge": "net_capital_gains_amount",
    "universe-bridge": "taxable_interest_amount",
}


def _declared_pair(measure: str):
    """The pair of ``measure`` in the pass that the compile reads."""

    (pair,) = [
        pair
        for pair in fiscal_targets.us_national_soi_nesting().pairs
        if pair.lower_measure == measure
    ]
    return pair


def _pair_control(pair, value: float, period: int = 2023, **changes) -> TargetSpec:
    """The national control of a declared pair, in its declared universe."""

    universe = (
        {"soi_return_universe": pair.control_universe} if pair.control_universe else {}
    )
    options = {
        "record_set": f"irs_soi.ty{period}.{pair.control_record_set_family}",
        "level": "country",
        "measure": pair.control_measure,
        "period": period,
        "ledger_source_concept": pair.control_concept,
        **universe,
        **changes,
    }
    return _spec("control", value, **options)


def _pair_rows(pair, own: float | None, states: dict[str, float], **changes) -> list:
    """The own file's US total (unless ``own`` is None) and state rows."""

    concept = {
        "measure": pair.lower_measure,
        "ledger_source_concept": pair.source_concept,
        **changes,
    }
    rows = [_state(code, value, **concept) for code, value in states.items()]
    if own is not None:
        rows.insert(0, _spec("own", own, record_set=OWN_US, level="country", **concept))
    return rows


@pytest.mark.usefixtures("table_4_3_universe_bridge")
def test_every_state_row_below_a_scaled_control_takes_the_pair_factor() -> None:
    """Property over the layouts of one declared pair of each kind
    (``PAIR_KINDS``): the control absent, of an older tax year or of a newer
    one; the own total absent, of the state rows' tax year or of an older one;
    zero to three state rows. Each layout refuses, or stops the own total from
    binding and gives every state row the one factor control / own total.
    Where no control applies, the rows stay as they were, or, for a pair that
    binds its concept only as shares of a control of another concept, every
    row of that concept leaves ("no control, no target"). The expected
    outcome follows the documented rule, not the code's branches."""

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    rows_year = 2022
    values = st.integers(min_value=1, max_value=10_000_000)

    def expected(pair, control_year, own_year, states):
        left = "drop" if pair.drops_without_control else "unchanged"
        if control_year is None or not (own_year or states):
            return left
        lower = rows_year if states else own_year
        if control_year < lower:
            return "drop" if pair.drops_without_control else "refuse"
        if states and own_year != rows_year:
            return "refuse"
        return "scale"

    @settings(max_examples=300, deadline=None)
    @given(
        kind=st.sampled_from(sorted(PAIR_KINDS)),
        control_year=st.sampled_from([None, 2021, 2023]),
        own_year=st.sampled_from([None, 2020, rows_year]),
        state_values=st.lists(values, max_size=3),
        control_value=values,
        own_value=values,
    )
    def check(kind, control_year, own_year, state_values, control_value, own_value):
        pair = _declared_pair(PAIR_KINDS[kind])
        codes = ("01", "06", "36")
        specs = [
            *(
                [_pair_control(pair, float(control_value), period=control_year)]
                if control_year is not None
                else []
            ),
            *(
                _pair_rows(
                    pair,
                    None,
                    {
                        code: float(value)
                        for code, value in zip(codes, state_values, strict=False)
                    },
                )
            ),
            *(
                [
                    _spec(
                        "own",
                        float(own_value),
                        record_set=OWN_US,
                        level="country",
                        measure=pair.lower_measure,
                        period=own_year,
                        ledger_source_concept=pair.source_concept,
                    )
                ]
                if own_year is not None
                else []
            ),
        ]
        outcome = expected(pair, control_year, own_year, len(state_values))
        if outcome == "refuse":
            with pytest.raises(ValueError):
                _nest(specs)
            return
        nested = _nest(specs)
        before = {spec.name: spec for spec in specs}
        if outcome == "drop":
            assert set(nested) == ({"control"} if control_year is not None else set())
            return
        if outcome == "unchanged":
            assert {name: spec.value for name, spec in nested.items()} == {
                name: spec.value for name, spec in before.items()
            }
            assert all("uprating_factor" not in s.metadata for s in nested.values())
            return
        # Scaled: the own total stops binding, the control stays, and every
        # state row takes the one factor.
        assert "own" not in nested and nested["control"].value == control_value
        below = [name for name in before if name.startswith("state_")]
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


def test_a_concept_bridge_binds_its_rows_only_as_shares_of_the_control() -> None:
    """Row 1 of microcosm#1760. The state and district rows of capital gains
    count Form 1040 line 7, gain or loss; the control counts the Schedule D
    taxable gain. With the control, each row of the line-7 concept takes a
    factor, in a state or a district, and no other national row of it binds
    (here the district file's US row). With no control, every row of the
    concept leaves, at every level."""

    pair = _declared_pair("net_capital_gains_amount")
    assert pair.concept_bridged and pair.drops_without_control
    line_7 = {
        "measure": pair.lower_measure,
        "ledger_source_concept": pair.source_concept,
    }
    district_file_us = _spec(
        "district_file_us", 95.0, record_set=DISTRICTS, level="country", **line_7
    )
    rows = [
        *_pair_rows(pair, 100.0, STATE_VALUES),
        *_block("01", 10.0, 15.0, **line_7),
        district_file_us,
    ]
    nested = _nest([_pair_control(pair, 120.0), *rows])
    districts = ("district_0101", "district_0102")
    assert set(nested) == {"control", *STATE_NAMES, *districts}
    assert nested["state_01"].value == pytest.approx(30.0 * FACTOR)
    assert all(
        CONTROL_KEY in nested[name].metadata for name in (*STATE_NAMES, *districts)
    )
    assert math.fsum(nested[name].value for name in districts) == pytest.approx(
        nested["state_01"].value
    )
    # No control, no target.
    assert _nest(rows) == {}
    older = _pair_control(pair, 120.0, period=2021)
    assert set(_nest([older, *rows])) == {"control"}


def test_rows_that_leave_by_their_concept_must_carry_it() -> None:
    """A pair that drops its rows where no control binds finds them by their
    publisher concept. A row of its own file with another concept would stay
    at its own level, so the compile refuses."""

    pair = _declared_pair("net_capital_gains_amount")
    rows = _pair_rows(pair, 100.0, STATE_VALUES)
    rows[1] = _state(
        "01",
        30.0,
        measure=pair.lower_measure,
        ledger_source_concept="irs_soi.net_capital_gains",
    )
    with pytest.raises(ValueError, match="the concept match of the pair"):
        _nest(rows)


#: A row of the quantity of the taxable interest pair, over all returns.
INTEREST = {
    "measure": "taxable_interest_amount",
    "ledger_source_concept": "irs_soi.taxable_interest",
}


@pytest.mark.parametrize(
    "exact",
    [
        *(
            _spec(
                "exact",
                118.0,
                record_set=f"irs_soi.ty{year}.table_1_4",
                level="country",
                period=year,
                **INTEREST,
            )
            for year in (2021, 2023, 2024)
        ),
        # The district file's US row, a processing-window subset (#489).
        _spec(
            "exact",
            93.0,
            record_set=DISTRICTS,
            level="country",
            period=2023,
            **INTEREST,
        ),
    ],
    ids=["older", "of-the-controls-year", "newer", "district-file"],
)
@pytest.mark.usefixtures("table_4_3_universe_bridge")
def test_a_universe_bridge_beside_a_total_of_the_own_universe_is_refused(
    exact,
) -> None:
    """Row 2 of microcosm#1760. Table 4.3 counts the returns excluding
    dependents, a universe that the slice cannot mask, so it is the control of
    the interest rows only through the declared bridge. A national total of
    the quantity over all returns would bind beside it as a second level of
    one quantity, whatever its file or tax year: the compile refuses, and the
    declaration says which row is the control. The re-pin to Chronicle
    00151520 met this refusal (the Table 1.4 row of chronicle#463), and the
    declaration now names the Table 1.4 row."""

    pair = _declared_pair("taxable_interest_amount")
    assert pair.control_universe == "returns_excluding_dependents"
    specs = [_pair_control(pair, 120.0), *_pair_rows(pair, 100.0, STATE_VALUES)]
    with pytest.raises(ValueError, match="declares a universe bridge"):
        _nest([*specs, exact])
    nested = _nest(specs)
    assert nested["state_01"].value == pytest.approx(30.0 * FACTOR)
    assert nested["state_01"].metadata[PARENT_KEY] == "control"


def test_one_call_gives_what_the_tiers_give_top_down() -> None:
    """Property of the one call (microcosm#1760): the national tier, then the
    district tier on its result. The district rows move no state row (a child
    tier never moves its parent). Each district row is its state row after
    the call times the row's share of its state's district rows, and it
    carries its state row's period keys. A state with no district row takes
    no share of a district target: its leg is licensed empty. The expected
    values follow this rule, not the code's branches."""

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    codes = tuple(STATE_VALUES)
    values = st.floats(min_value=1.0, max_value=1e9)
    three = {"min_size": 3, "max_size": 3}

    @settings(max_examples=150, deadline=None)
    @given(
        # The national control is within a factor of two of the file's own
        # total: a lower leg that is 1e-9 of its control is refused by the
        # operator, whatever the level.
        ratio=st.floats(min_value=0.5, max_value=2.0),
        own=values,
        state_values=st.lists(values, **three),
        with_districts=st.lists(st.booleans(), **three),
        shares=st.lists(st.floats(min_value=0.05, max_value=0.95), **three),
        # The district rows of a state sum to its state row within 5%, so no
        # state's factor is outside the band around the median.
        gaps=st.lists(st.floats(min_value=0.95, max_value=1.05), **three),
    )
    def check(ratio, own, state_values, with_districts, shares, gaps):
        control = own * ratio
        specs = [
            _spec("control", control, record_set=CONTROL, level="country", period=2023),
            _spec("own", own, record_set=OWN_US, level="country"),
            *(
                _state(code, value)
                for code, value in zip(codes, state_values, strict=True)
            ),
        ]
        districts = []
        for code, value, on, share, gap in zip(
            codes, state_values, with_districts, shares, gaps, strict=True
        ):
            if on:
                districts += _block(
                    code, value * gap * share, value * gap * (1 - share)
                )
        alone = _nest(specs)
        together = _nest([*specs, *districts])
        assert set(together) == set(alone) | {spec.name for spec in districts}
        for code in codes:
            parent = together[f"state_{code}"]
            assert parent == alone[f"state_{code}"]
            block = [spec for spec in districts if spec.metadata["state_fips"] == code]
            before = math.fsum(spec.value for spec in block)
            for spec in block:
                row = together[spec.name]
                assert row.value == pytest.approx(
                    parent.value * spec.value / before, rel=1e-12
                )
                assert row.metadata[PARENT_KEY] == parent.name
                for key in ("uprating_index", "uprating_to_period"):
                    assert row.metadata[key] == parent.metadata[key]

    check()


def test_the_county_facts_move_no_row_that_the_call_makes_without_them() -> None:
    """Property of the one call (microcosm#1760, ruling 5): the county facts
    add a child tier. So every row that the call makes without them is the
    same row, byte for byte and in the same place, with them, whatever the
    national control, the district rows and the county facts, and the county
    rows come after it. Each county SOI row is its state row after the call
    times the row's share of its state's county facts, and it carries its
    state row's period keys. Each state's households row is the sum of its
    counties' estimates, and each county's row is its estimate. The expected
    values follow this rule, not the code's branches."""

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    codes = tuple(STATE_VALUES)
    values = st.floats(min_value=1.0, max_value=1e9)
    three = {"min_size": 3, "max_size": 3}
    # Every state must carry the county return count and AGI.
    measures = (MEASURE, "return_count", "adjusted_gross_income")

    @settings(max_examples=100, deadline=None)
    @given(
        # The national control is within a factor of two of the file's own
        # total, as in the property above.
        ratio=st.floats(min_value=0.5, max_value=2.0),
        own=values,
        state_values=st.lists(st.lists(values, **three), **three),
        with_districts=st.lists(st.booleans(), **three),
        counties=st.lists(
            st.lists(st.floats(min_value=0.05, max_value=1.0), min_size=1, max_size=4),
            **three,
        ),
        # A state's county facts sum to its state row within 5%, so no
        # state's factor is outside the band around the median.
        gaps=st.lists(st.floats(min_value=0.95, max_value=1.05), **three),
        households=st.lists(st.floats(min_value=1.0, max_value=1e6), min_size=12),
    )
    def check(ratio, own, state_values, with_districts, counties, gaps, households):
        control = own * ratio
        specs = [
            _spec("control", control, record_set=CONTROL, level="country", period=2023),
            _spec("own", own, record_set=OWN_US, level="country"),
        ]
        facts, estimates = [], iter(households)
        for code, by_measure, on, weights, gap in zip(
            codes, state_values, with_districts, counties, gaps, strict=True
        ):
            for measure, value in zip(measures, by_measure, strict=True):
                name = "state_" + code if measure == MEASURE else f"{measure}_{code}"
                specs.append(
                    _spec(
                        name,
                        value,
                        record_set=STATES,
                        level="state",
                        measure=measure,
                        state_fips=code,
                    )
                )
                total = math.fsum(weights)
                facts += [
                    us_county_tier.soi_county_fact(
                        int(code) * 1000 + 2 * index + 1,
                        measure,
                        value * gap * weight / total,
                    )
                    for index, weight in enumerate(weights)
                ]
            facts += [
                us_county_tier.households_fact(
                    int(code) * 1000 + 2 * index + 1, next(estimates)
                )
                for index in range(len(weights))
            ]
            if on:
                value = by_measure[0]
                specs += _block(code, value * gap * 0.4, value * gap * 0.6)

        def nest(**county):
            return fiscal_targets._nest_soi_levels(
                TargetRegistry(specs, country="us"), (), crosswalk=CROSSWALK, **county
            ).specs

        alone = nest()
        together = nest(county_facts=facts, target_period=2024)
        assert [spec.to_dict() for spec in together[: len(alone)]] == [
            spec.to_dict() for spec in alone
        ]
        by_name = {spec.name: spec for spec in alone}
        added = together[len(alone) :]
        soi = [spec for spec in added if spec.family == "irs_soi"]
        acs = [spec for spec in added if spec.family != "irs_soi"]
        assert [spec.family for spec in added] == ["irs_soi"] * len(soi) + [
            "acs_households"
        ] * len(acs)
        values_of = {
            (
                fact["geography"]["id"][-5:],
                fact["observed_measure"]["source_measure_id"],
            ): fact["value"]
            for fact in facts
        }
        n_counties = sum(map(len, counties))
        assert len(soi) == len(measures) * n_counties
        for spec in soi:
            parent = by_name[spec.metadata[PARENT_KEY]]
            measure = parent.metadata["source_measure_id"]
            state = parent.metadata["state_fips"]
            block = [
                value
                for (county, of), value in values_of.items()
                if of == measure and county[:2] == state
            ]
            own_value = values_of[(spec.metadata["county_fips"], measure)]
            assert spec.value == pytest.approx(
                parent.value * own_value / math.fsum(block), rel=1e-12
            )
            for key in ("uprating_index", "uprating_to_period", "source_period"):
                assert spec.metadata.get(key) == parent.metadata.get(key), key
        assert len(acs) == len(codes) + n_counties
        for spec in acs:
            if spec.metadata["geography_level"] == "county":
                estimate = values_of[(spec.metadata["county_fips"], "B11001_001E")]
                assert spec.value == pytest.approx(estimate, rel=1e-12)
            else:
                state = spec.metadata["state_fips"]
                assert spec.value == math.fsum(
                    value
                    for (county, of), value in values_of.items()
                    if of == "B11001_001E" and county[:2] == state
                )

    check()


def _ladder(totals: dict[str, float], **changes) -> target_nesting.LadderPopulations:
    """Ladder districts of ``DISTRICT_CODES`` that share each state's total."""

    districts = {}
    for state, total in totals.items():
        codes = [int(code) for code in DISTRICT_CODES if code[:2] == state]
        districts.update({code: total / len(codes) for code in codes})
    return target_nesting.LadderPopulations(
        **{"districts": districts, "period": "2020", **changes}
    )


def test_the_ladder_moves_no_row_that_the_call_makes_without_it() -> None:
    """Property of the one call (decision 4 of microcosm#1760): the ladder
    adds a population tier below the state level. So every row that the
    call makes without it is the same row, byte for byte and in the same
    place, with it, and the population rows come after it. Each state's
    population row is the sum of its Census PEP age rows. Each district row
    is the sum of its ACS age bands as they nest in the state's age rows
    (microcosm#2036), here one band of its value, so it is its state's total
    times its value over its state's districts' values. Each county row is
    its state's total times its ladder population over the ladder
    populations of its state's counties. So each block adds up to its
    state's total. The expected values follow this rule, not the code's
    branches."""

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    codes = tuple(STATE_VALUES)
    three = {"min_size": 3, "max_size": 3}
    counts = st.floats(min_value=1.0, max_value=4e7)

    @settings(max_examples=100, deadline=None)
    @given(
        with_districts=st.lists(st.booleans(), **three),
        ages=st.lists(st.lists(counts, **three), **three),
        shares=st.lists(st.floats(min_value=0.05, max_value=0.95), **three),
        counties=st.one_of(
            st.none(),
            st.lists(
                st.lists(
                    st.floats(min_value=0.05, max_value=1.0), min_size=1, max_size=4
                ),
                **three,
            ),
        ),
        # A state's lower rows of a level sum to its total within 15%, so no
        # factor is outside the band that the age and county bridges declare.
        gaps=st.lists(st.floats(min_value=0.85, max_value=1.15), **three),
    )
    def check(with_districts, ages, shares, counties, gaps):
        specs = _registry()
        districts, county_values = {}, None if counties is None else {}
        for index, (code, on, values, share, gap) in enumerate(
            zip(codes, with_districts, ages, shares, gaps, strict=True)
        ):
            if on:
                value = STATE_VALUES[code]
                specs += _block(code, value * 0.4, value * 0.6)
            specs += us_population_tier.pep_age_rows(int(code), values)
            total = math.fsum(values)
            first, second = (int(d) for d in DISTRICT_CODES if d[:2] == code)
            districts[first] = total * share / gap
            districts[second] = total * (1 - share) / gap
            if counties is not None:
                weights = counties[index]
                for number, weight in enumerate(weights):
                    county_values[int(code) * 1000 + 2 * number + 1] = (
                        total * weight / math.fsum(weights) / gap
                    )
        # The compile nests the district age bands before the one call, with
        # or without the ladder (microcosm#2036).
        specs = us_population_tier.with_nested_district_bands(specs, districts)
        ladder = target_nesting.LadderPopulations(
            districts=districts, counties=county_values, period="2020"
        )

        def nest(**population):
            return fiscal_targets._nest_soi_levels(
                TargetRegistry(specs, country="us"),
                (),
                crosswalk=CROSSWALK,
                **population,
            ).specs

        alone = nest()
        together = nest(population_ladder=ladder)
        assert [spec.to_dict() for spec in together[: len(alone)]] == [
            spec.to_dict() for spec in alone
        ]
        added = together[len(alone) :]
        assert {spec.family for spec in added} == {target_nesting.POPULATION_FAMILY}
        assert len(added) == len(codes) + len(districts) + len(county_values or {})
        level_of = {"congressional_district": ("congressional_district_geoid", 100)}
        level_of["county"] = ("county_fips", 1000)
        lower = {"congressional_district": districts, "county": county_values}
        state_rows = {}
        for spec in added:
            metadata = spec.metadata
            assert metadata["target_role"] == target_nesting.POPULATION_TOTAL_ROLE
            assert metadata["source_period"] == "2024"
            if metadata["geography_level"] == "state":
                state = metadata["state_fips"]
                assert spec.value == pytest.approx(
                    math.fsum(ages[codes.index(state)]), rel=1e-12
                )
                state_rows[spec.name] = spec
                continue
            parent = state_rows[metadata[PARENT_KEY]]
            key, scale = level_of[metadata["geography_level"]]
            code = int(metadata[key])
            values = lower[metadata["geography_level"]]
            block = [
                value
                for other, value in values.items()
                if other // scale == code // scale
            ]
            assert metadata["state_fips"] == parent.metadata["state_fips"]
            assert spec.value == pytest.approx(
                parent.value * values[code] / math.fsum(block), rel=1e-12
            )
        assert len(state_rows) == len(codes)
        report = target_nesting.population_block_closure(together, rtol=1e-9)
        assert len(report) == len(codes) * (1 if counties is None else 2)
        assert all(block["ok"] for block in report)

    check()


@pytest.mark.parametrize(
    ("ladder", "pep_period", "crosswalk", "refusal"),
    [
        pytest.param(
            {"period": "2010"},
            "2024",
            CROSSWALK,
            "ladder's counts are of '2010'",
            id="ladder-of-another-year",
        ),
        pytest.param(
            {},
            "2023",
            CROSSWALK,
            "PEP state rows are of",
            id="state-rows-of-another-year",
        ),
        pytest.param(
            {"districts": {101: 10.0, 102: 10.0}},
            "2024",
            CROSSWALK,
            "not the districts of the current plan",
            id="districts-off-the-plan",
        ),
        pytest.param(
            {"counties": {1001: 1000.0, 6001: 1000.0, 36001: 1000.0, 57001: 10.0}},
            "2024",
            CROSSWALK,
            "name different states",
            id="a-ladder-state-with-no-census-rows",
        ),
        pytest.param(
            {"counties": {1001: 1000.0, 6001: 0.0, 6003: 0.0, 36001: 1000.0}},
            "2024",
            CROSSWALK,
            "vanishing lower-leg total",
            id="a-state-with-no-ladder-county-population",
        ),
        pytest.param(
            {},
            "2024",
            None,
            "needs the congressional-district crosswalk",
            id="no-crosswalk",
        ),
    ],
)
def test_a_ladder_that_cannot_share_the_state_total_is_refused(
    ladder, pep_period, crosswalk, refusal
) -> None:
    """Review cases of the population tier (microcosm#1760, decision 4): the
    declared year relation, the plan's districts and the crosswalk that
    names them, and the ladder's counties. The districts' nested ACS age
    bands are those of the plan (microcosm#2036)."""

    totals = {code: 1000.0 for code in STATE_VALUES}
    specs = [
        *_registry(),
        *(
            row
            for code in STATE_VALUES
            for row in us_population_tier.pep_age_rows(
                int(code), [300.0, 500.0, 200.0], period=pep_period
            )
        ),
    ]
    specs = us_population_tier.with_nested_district_bands(
        specs, _ladder(totals).districts
    )
    with pytest.raises(ValueError, match=refusal):
        fiscal_targets._nest_soi_levels(
            TargetRegistry(specs, country="us"),
            (),
            crosswalk=crosswalk,
            population_ladder=_ladder(totals, **ladder),
        )


def _population_inputs() -> tuple[list[TargetSpec], target_nesting.LadderPopulations]:
    """Each state's age rows of 1,000 people, and its districts' nested bands."""

    totals = {code: 1000.0 for code in STATE_VALUES}
    ladder = _ladder(totals)
    specs = [
        *_registry(),
        *(
            row
            for code in STATE_VALUES
            for row in us_population_tier.pep_age_rows(int(code), [300.0, 500.0, 200.0])
        ),
    ]
    return us_population_tier.with_nested_district_bands(
        specs, ladder.districts
    ), ladder


def test_a_ladder_far_from_the_state_total_is_refused() -> None:
    """The county bridge refuses a factor outside its declared band: a ladder
    whose counties are not shares of the state's total is the wrong ladder.
    The district rows are the sums of their nested ACS age bands, so their
    factor is one (microcosm#2036)."""

    specs, ladder = _population_inputs()
    counties = {int(code) * 1000 + 1: 1000.0 for code in STATE_VALUES}
    counties[6001] = 500.0
    with pytest.raises(ValueError, match="by 2.0 .* outside its declared shift"):
        fiscal_targets._nest_soi_levels(
            TargetRegistry(specs, country="us"),
            (),
            crosswalk=CROSSWALK,
            population_ladder=replace(ladder, counties=counties),
        )


def _bands_changed(specs: list[TargetSpec], change) -> list[TargetSpec]:
    """``specs`` with ``change`` applied to each district age band."""

    out = []
    for spec in specs:
        if spec.name.startswith("acs_cd_"):
            spec = change(spec)
        if spec is not None:
            out.append(spec)
    return out


def _raw_bands() -> list[TargetSpec]:
    """The districts' bands of :func:`_population_inputs`, not nested."""

    _specs, ladder = _population_inputs()
    return [
        row
        for code, value in sorted(ladder.districts.items())
        for row in us_population_tier.district_age_bands(code, [value])
    ]


def _with_metadata(**changes):
    return lambda spec: replace(spec, metadata={**spec.metadata, **changes})


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        pytest.param(
            lambda specs: _bands_changed(specs, lambda spec: None),
            "the compiled targets hold none",
            id="a-ladder-without-the-district-age-bands",
        ),
        pytest.param(
            lambda specs: _bands_changed(
                specs, lambda spec: None if "_0612_" in spec.name else spec
            ),
            "districts with ACS age bands are not the districts of the current plan",
            id="a-plan-district-with-no-band",
        ),
        pytest.param(
            lambda specs: [*_bands_changed(specs, lambda spec: None), *_raw_bands()],
            "is not nested in its state's Census age groups",
            id="bands-that-were-not-nested",
        ),
        pytest.param(
            lambda specs: _bands_changed(specs, _with_metadata(source_period="2023")),
            "district age bands are of",
            id="bands-of-another-year",
        ),
        pytest.param(
            lambda specs: _bands_changed(
                specs,
                _with_metadata(
                    **{target_nesting.RECORD_SET_SPEC_KEY: "census_acs.other.v1"}
                ),
            ),
            "is of the record set",
            id="bands-of-another-record-set",
        ),
        pytest.param(
            lambda specs: _bands_changed(
                specs,
                lambda spec: (
                    replace(spec, value=spec.value * 1.01)
                    if "_0611_" in spec.name
                    else spec
                ),
            ),
            "outside its declared shift",
            id="bands-that-do-not-sum-to-the-state-total",
        ),
    ],
)
def test_district_rows_that_are_not_their_nested_bands_are_refused(
    change, refusal
) -> None:
    """The ruling of 15 December 2026 on microcosm#2036: a district's
    population row is the sum of its ACS age bands as the district age tier
    nests them in its state's age groups. A ladder without them is refused,
    as are bands that are not nested, are off the plan or of another year or
    record set: no district row falls back on the ladder's populations. The
    bands of a state sum to its total, so the district bridge's factor is
    one, and its bound is the closure tolerance."""

    specs, ladder = _population_inputs()
    with pytest.raises(ValueError, match=refusal):
        fiscal_targets._nest_soi_levels(
            TargetRegistry(change(specs), country="us"),
            (),
            crosswalk=CROSSWALK,
            population_ladder=ladder,
        )


def test_a_district_whose_bands_skip_an_age_is_refused() -> None:
    """A district's population row sums bands that cover every age once. The
    district age tier checks the ages of a state's bands taken together, so a
    district with no band of an age it covers in another district still
    nests; its population row is refused."""

    districts = {601: 400.0, 602: 600.0}
    ages = [0.0, 50.0, math.inf]
    specs = [
        *us_population_tier.pep_age_rows(6, [700.0, 300.0], ages=ages),
        *us_population_tier.district_age_bands(601, [150.0, 250.0], ages=ages),
        *us_population_tier.district_age_bands(602, [550.0], ages=[0.0, 50.0]),
    ]
    nested, _receipt = target_nesting.nest_district_age_bands(
        specs,
        crosswalk=us_population_tier.crosswalk(districts),
        state_record_set_spec_id=target_nesting.PEP_STATE_AGE_ESTIMATES[0][0],
        district_record_set_spec_id=target_nesting.ACS_DISTRICT_AGE_BANDS_RECORD_SET[0],
    )
    with pytest.raises(ValueError, match="age bands of district 0602 of state 06"):
        target_nesting.nest_soi_levels(
            nested,
            crosswalk=us_population_tier.crosswalk(districts),
            population_ladder=target_nesting.LadderPopulations(
                districts=districts, period="2020"
            ),
        )


def test_a_district_row_is_the_sum_of_its_nested_age_bands() -> None:
    """Candidate (a) of the ruling of 15 December 2026 on microcosm#2036: a
    district's population row is the sum of its ACS age bands as they nest in
    its state's age groups, so the row and its age rows agree and the
    districts of a state sum to its total. Two districts with the same ACS
    total and different ages take different rows: the row is not the
    district's ACS share of the state's total (candidate (b))."""

    # The bands that the population tier sums are the ones the compile makes.
    assert target_nesting.ACS_DISTRICT_AGE_BANDS_RECORD_SET[0] == (
        fiscal_targets.US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID
    )
    districts = {601: 500.0, 602: 500.0}
    ages = [0.0, 50.0, math.inf]
    groups = [690.0, 380.0]
    specs = [
        *us_population_tier.pep_age_rows(6, groups, ages=ages),
        *us_population_tier.district_age_bands(601, [400.0, 100.0], ages=ages),
        *us_population_tier.district_age_bands(602, [200.0, 300.0], ages=ages),
    ]
    nested, _receipt = target_nesting.nest_district_age_bands(
        specs,
        crosswalk=us_population_tier.crosswalk(districts),
        state_record_set_spec_id=target_nesting.PEP_STATE_AGE_ESTIMATES[0][0],
        district_record_set_spec_id=target_nesting.ACS_DISTRICT_AGE_BANDS_RECORD_SET[0],
    )
    levels = target_nesting.nest_soi_levels(
        nested,
        crosswalk=us_population_tier.crosswalk(districts),
        population_ladder=target_nesting.LadderPopulations(
            districts=districts, period="2020"
        ),
    )
    rows = {
        spec.metadata["congressional_district_geoid"]: spec
        for spec in levels.added
        if spec.metadata.get("geography_level") == "congressional_district"
    }
    # Ages 0 to 50: 690 people over 600 in the bands; 50 and over: 380 over 400.
    expected = {
        "0601": 400.0 * 690 / 600 + 100.0 * 380 / 400,
        "0602": 200.0 * 690 / 600 + 300.0 * 380 / 400,
    }
    for code, value in expected.items():
        assert rows[code].value == pytest.approx(value, rel=1e-12)
        bands = [
            spec.value
            for spec in levels.specs
            if spec.metadata.get("congressional_district_geoid") == code
            and spec.metadata.get("target_role") == target_nesting.POPULATION_AGE_ROLE
        ]
        assert rows[code].value == pytest.approx(math.fsum(bands), rel=1e-12)
        assert float(rows[code].metadata["cross_grain_factor"]) == pytest.approx(
            1.0, abs=1e-12
        )
        assert rows[code].metadata["share_source_period"] == "2024"
        assert rows[code].source == (
            "US Census Bureau 2024 ACS 1-year age bands (S0101), district: the sum "
            "of its age rows, nested in the state's Vintage 2025 age groups"
        )
    assert math.fsum(row.value for row in rows.values()) == pytest.approx(1070.0)
    # Candidate (b), the ACS share of the state's total, would give each 535.
    assert rows["0601"].value == pytest.approx(555.0)
    assert rows["0602"].value == pytest.approx(515.0)
    receipt = levels.population
    assert receipt["district_rows"] == {
        "source": target_nesting.ACS_DISTRICT_AGE_BANDS,
        "record_set_spec_id": target_nesting.ACS_DISTRICT_AGE_BANDS_RECORD_SET[0],
        "source_period": "2024",
        "bands": 4,
    }
    assert receipt["county_factor"] is None
    (block,) = receipt["blocks"]
    assert block["district_acs_sum"] == pytest.approx(1000.0)
    assert block["district_sum"] == pytest.approx(1070.0)


def test_each_state_total_is_of_the_newest_estimate_that_the_compile_holds() -> None:
    """Property of the population tier (decision 4 of microcosm#1760): the
    compile can hold the age rows of more than one Census PEP estimate (the
    ACS local-area release compiles the Vintage 2025 age groups beside the
    Vintage 2024 five-year groups, microcosm#1528). Each state's total is the
    sum of its age rows of the newest declared estimate that the compile
    holds, whatever the other estimates' rows are, and the population rows'
    sources name that estimate. The districts' ACS age bands nest in that
    estimate's groups (microcosm#2036), which every state has, as the Census
    tables do. An age row of a record set that no estimate names is
    refused."""

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    estimates = target_nesting.PEP_STATE_AGE_ESTIMATES
    # The newest estimate is the record set that the age clause selects.
    assert estimates[0][0] == fiscal_targets.US_STATE_AGE_BAND_RECORD_SET_SPEC_ID
    codes = tuple(STATE_VALUES)
    counts = st.floats(min_value=1.0, max_value=4e7)
    # The states of an estimate share its age groups.
    by_state = st.integers(min_value=1, max_value=4).flatmap(
        lambda groups: st.lists(
            st.lists(counts, min_size=groups, max_size=groups),
            min_size=len(codes),
            max_size=len(codes),
        )
    )
    each = {"min_size": len(estimates), "max_size": len(estimates)}

    def age_rows(record_set: str, code: str, values) -> list[TargetSpec]:
        return [
            replace(row, name=f"{record_set}|{row.name}")
            for row in us_population_tier.pep_age_rows(
                int(code), values, record_set_spec_id=record_set
            )
        ]

    @settings(max_examples=50, deadline=None)
    @given(
        held=st.lists(st.booleans(), **each).filter(any),
        values=st.lists(by_state, **each),
    )
    def check(held, values):
        specs = [
            row
            for (record_set, _name), on, by_state in zip(
                estimates, held, values, strict=True
            )
            if on
            for code, state_values in zip(codes, by_state, strict=True)
            for row in age_rows(record_set, code, state_values)
        ]
        newest = held.index(True)
        record_set, name = estimates[newest]
        totals = target_nesting.pep_state_totals(specs)
        assert sorted(totals) == sorted(int(code) for code in codes)
        for code, state_values in zip(codes, values[newest], strict=True):
            total = totals[int(code)]
            assert total.total == pytest.approx(math.fsum(state_values), rel=1e-12)
            assert (total.estimate, total.record_set_spec_id) == (name, record_set)
            assert total.age_rows == len(state_values)
        ladder = _ladder({code: totals[int(code)].total for code in codes})
        # The district age bands nest in the newest estimate's age rows, which
        # the state totals sum (microcosm#2036).
        nested = us_population_tier.with_nested_district_bands(
            [*_registry(), *specs],
            ladder.districts,
            state_record_set_spec_id=record_set,
        )
        made = fiscal_targets._nest_soi_levels(
            TargetRegistry(nested, country="us"),
            (),
            crosswalk=CROSSWALK,
            population_ladder=ladder,
        ).specs
        population = [
            spec
            for spec in made
            if spec.metadata.get("target_role") == target_nesting.POPULATION_TOTAL_ROLE
        ]
        assert len(population) == len(codes) + len(DISTRICT_CODES)
        for spec in population:
            assert name in spec.source, spec.source
            assert not any(
                other in spec.source for _set, other in estimates if other != name
            ), spec.source

    check()

    stray = "census_pep.v2023.state_resident_population_age.v1"
    with pytest.raises(ValueError, match="no declared estimate names"):
        target_nesting.pep_state_totals(
            age_rows(stray, "06", [600.0, 400.0])
            + age_rows(estimates[0][0], "06", [1000.0])
        )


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


def test_the_call_records_what_it_did_where_a_stage_keeps_the_receipts() -> None:
    older = _second_pair({"01": 60.0})
    older[0] = TargetSpec(
        **{
            **older[0].__dict__,
            "metadata": {**older[0].metadata, "source_period": "2021"},
        }
    )
    with pytest.raises(ValueError, match="wages_salaries_amount.*older than"):
        _nest([*_registry(*_block("01", 10.0, 15.0)), *older])
    receipts = target_nesting.start_nesting_receipts()
    try:
        _nest([*_registry(*_block("01", 10.0, 15.0)), *older[1:]])
    finally:
        target_nesting.stop_nesting_receipts()
    # The operator's receipt of the one call, then the receipt of each tier
    # and of the band partitions of the state rows.
    assert [entry["pass"] for entry in receipts] == [
        target_nesting.SOI_LEVELS,
        NATIONAL_SOI,
        DISTRICT_SOI,
        STATE_AGI_BANDS,
    ]
    groups = receipts[0]["operator_receipt"]["groups"]
    assert [(group["winning_grain"], group["lower_grain"]) for group in groups] == [
        ("country", "state"),
        ("state", "congressional_district"),
    ]
    own = receipts[1]["pass_receipt"]
    assert (own["pairs"], own["legs"], own["parts"]) == (1, 1, 0)
    assert own["retired"] == ["own"] and own["dropped_without_control"] == []
    (block,) = own["blocks"]
    assert (block["concept"], block["control"], block["own_total"]) == (
        MEASURE,
        "control",
        "own",
    )
    assert block["factor"] == pytest.approx(FACTOR)
    assert block["lower_rows"] == 3
    (left,) = own["left_as_they_are"]
    assert left["measure"] == "wages_salaries_amount"
    assert left["reason"] == "no control row"
    district = receipts[2]["pass_receipt"]["counts"]
    assert district["congressional_district_by_parent_basis"] == {"historic_table_2": 2}
    # No state row of this registry is divided into AGI bands.
    assert receipts[3]["pass_receipt"]["groups"] == 0
    # With no record started, the call records nothing and runs the same.
    assert _nest(_registry())["state_01"].value == pytest.approx(30.0 * FACTOR)


def test_a_derivation_that_cannot_run_names_its_quantity() -> None:
    leg = target_nesting.ShareLeg(
        concept=MEASURE,
        control_name="control",
        control_value=120.0,
        total_name="own",
        total_value=0.0,
        rows=(0,),
    )
    with pytest.raises(ValueError, match=f"{MEASURE}.*control over own.*zero"):
        target_nesting.nest_soi_levels([_state("01", 30.0)], [leg], crosswalk=None)


@pytest.mark.parametrize(
    ("rows", "refusal"),
    [
        ((), "holds no state row"),
        ((0, 3), "is not a row of the state surface"),
        ((1, 2), "one row for each state"),
        ((1,), "are not rows of the national leg"),
    ],
    ids=["no-row", "a-country-row", "two-concepts", "a-row-left-out"],
)
def test_a_national_leg_that_is_not_the_state_rows_of_its_concept_is_refused(
    rows, refusal
) -> None:
    """A leg is the state rows of one concept, one row for each state, and all
    of them: a state row that the leg left out would take its factor
    unplanned, through the bridge of its target."""

    band = _state("06", 5.0, agi_lower_bound="100000", agi_upper_bound="200000")
    specs = [
        _state("01", 30.0),
        _state("06", 50.0),
        TargetSpec(**{**band.__dict__, "name": "state_06_band"}),
        _spec("own", 100.0, record_set=OWN_US, level="country"),
        # A district row brings its state row into the call.
        *_block("01", 10.0, 15.0),
    ]
    leg = target_nesting.ShareLeg(
        concept=MEASURE,
        control_name="control",
        control_value=120.0,
        total_name="own",
        total_value=100.0,
        rows=rows,
    )
    with pytest.raises(ValueError, match=refusal):
        target_nesting.nest_soi_levels(specs, [leg], crosswalk=CROSSWALK)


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
        # A row that another rule rebased takes no second control: the one
        # check of the typed record (review of microcosm#1791, step 3).
        (
            _registry(
                state_06=adjust(
                    _state("06", 50.0),
                    Rescale("another_rule", 2.0, "another_control", to_period="2023"),
                    record={"uprating_factor": "2.0"},
                    value=50.0,
                )
            ),
            "takes the control .* after 'another_rule'; a row takes one control",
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
    ],
)
def test_a_pair_that_is_not_one_quantity_from_one_file_is_refused(
    specs, refusal
) -> None:
    with pytest.raises(ValueError, match=refusal):
        _nest(specs)


#: Each pair on the pinned feed: the factor of its state rows (the newer
#: national value over the Historic Table 2 US total, both as published), and
#: the sum of its state rows over the control after the pass. Since the move
#: of the SOI state and US rows to tax year 2023 (microcosm#1760) the two
#: national values are of one tax year, so each factor is within 3% of 1,
#: except where a pair bridges two concepts: a Form 1040 line-7 count also
#: counts the returns with a capital loss or with distributions only.
PINNED_PAIRS = {
    "adjusted_gross_income": (1.003409, 0.9938),
    "return_count": (1.004083, 0.9942),
    "wages_salaries_amount": (1.003245, 0.9926),
    "wages_salaries_returns": (1.004278, 0.9948),
    "taxable_ira_distributions_amount": (1.008188, 0.9967),
    "taxable_ira_distributions_returns": (1.001315, 0.9974),
    "taxable_pension_income_amount": (1.003564, 0.9952),
    "taxable_pension_income_returns": (0.995492, 0.9957),
    "taxable_social_security_amount": (1.006912, 0.9979),
    "taxable_social_security_returns": (1.004228, 0.9969),
    "unemployment_compensation_amount": (1.015871, 0.9977),
    "unemployment_compensation_returns": (0.998194, 0.9984),
    "itemized_deductions_amount": (1.018871, 0.9972),
    "taxable_income_amount": (1.003316, 0.9931),
    # The three Schedule A items under Table 2.1 (re-pin to Chronicle
    # e24e290e, microcosm#1760).
    "charitable_amount": (1.005020, 0.9966),
    "charitable_returns": (1.016065, 0.9988),
    "limited_state_local_taxes_amount": (1.003451, 0.9990),
    "limited_state_local_taxes_returns": (1.013272, 0.9989),
    "real_estate_taxes_amount": (1.008324, 0.9989),
    "real_estate_taxes_claims": (1.015693, 0.9992),
    # The returns with itemized deductions under the number of returns of
    # Table 2.1 (microcosm#1731).
    "itemized_deductions_returns": (1.011093, 0.9982),
    # Rows 1 and 2 of microcosm#1760: capital gains under Table 1.4 (a concept
    # bridge) and taxable interest under Table 1.4 since the re-pin to
    # Chronicle 00151520 (under Table 4.3, through a universe bridge, before).
    "net_capital_gains_amount": (1.024047, 0.9866),
    "net_capital_gains_returns": (0.420327, 0.9919),
    "taxable_interest_amount": (1.007525, 0.9884),
    "taxable_interest_returns": (1.004422, 0.9927),
    # Fix 2 of microcosm#1760, and qualified dividends: the Table 1.4 rows of
    # chronicle#463 hold the level since the re-pin to Chronicle 00151520.
    "ordinary_dividends_amount": (1.012902, 0.9854),
    "ordinary_dividends_returns": (1.006864, 0.9914),
    "qualified_dividends_amount": (1.016817, 0.9860),
    "qualified_dividends_returns": (1.008888, 0.9923),
    "taxable_income_returns": (1.004484, 0.9957),
    # Tax-exempt interest: the Table 1.4 rows of chronicle#474 hold the level
    # since the re-pin to Chronicle b3e7b412 (microcosm#2147).
    "tax_exempt_interest_amount": (1.025135, 0.9956),
    "tax_exempt_interest_returns": (1.022227, 0.9949),
    # The earned income credit under Table 2.5 (fix 3 of microcosm#1760): one
    # concept that Chronicle names with two ids.
    "eitc_amount": (1.019440, 0.9996),
    "eitc_claims": (1.021604, 0.9995),
}
#: The district rows of each paired measure that the district file binds:
#: the fourteen of microcosm#1243, the six charitable, SALT and real estate
#: taxes measures, capital gains, taxable interest, the count of returns
#: with the earned income credit (the file gives no amount), the four
#: dividend measures (since the re-pin to Chronicle 00151520), the returns
#: with taxable income, the returns with itemized deductions (since
#: microcosm#1731), and tax-exempt interest (since the re-pin to Chronicle
#: b3e7b412, microcosm#2147). Until microcosm#1731 the compile deferred the district
#: rows of wages, taxable income, SALT and real estate taxes. Each
#: has 429 rows: 436 districts less the seven of the states that are at-large
#: on the source plan, the 118th Congress's since the move to tax year 2023.
#: The capital gains amount has 421: its rows in Arkansas and Iowa (four
#: districts each) are out of the band and do not bind.
PINNED_DISTRICT_ROWS = dict.fromkeys(
    (
        "adjusted_gross_income",
        "return_count",
        "taxable_ira_distributions_amount",
        "taxable_ira_distributions_returns",
        "taxable_pension_income_amount",
        "taxable_pension_income_returns",
        "taxable_social_security_amount",
        "taxable_social_security_returns",
        "unemployment_compensation_amount",
        "unemployment_compensation_returns",
        "itemized_deductions_amount",
        "wages_salaries_amount",
        "wages_salaries_returns",
        "taxable_income_amount",
        "taxable_income_returns",
        "limited_state_local_taxes_amount",
        "limited_state_local_taxes_returns",
        "real_estate_taxes_amount",
        "real_estate_taxes_claims",
        "charitable_returns",
        "charitable_amount",
        "net_capital_gains_returns",
        "taxable_interest_amount",
        "taxable_interest_returns",
        "eitc_claims",
        "ordinary_dividends_amount",
        "ordinary_dividends_returns",
        "qualified_dividends_amount",
        "qualified_dividends_returns",
        "itemized_deductions_returns",
        "tax_exempt_interest_amount",
        "tax_exempt_interest_returns",
    ),
    429,
) | {"net_capital_gains_amount": 421}


def test_the_pinned_feed_nests_the_thirty_four_pairs() -> None:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned feed")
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
    district_rows: dict[str, int] = {}
    class_rows: Counter = Counter()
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
        # Every row of the pair carries the declared concept, and the control
        # the concept of its side of the bridge.
        assert {spec.metadata["ledger_source_concept"] for spec in rows} == {
            pair.source_concept
        }
        assert parent.metadata["ledger_source_concept"] == pair.control_concept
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
        # A district row of the measure nests in a state row of the pair,
        # after the state row took the control, and the two age from one
        # period by one factor.
        names = {spec.name for spec in rows}
        for spec in registry.specs:
            metadata = spec.metadata
            if not (
                metadata.get("ledger_geography_level") == "congressional_district"
                and metadata.get("source_measure_id") == pair.lower_measure
            ):
                continue
            # A row of the district file's AGI classes nests in its state's
            # bands of the class, not in the state's all-returns row
            # (microcosm#1731, test_us_target_nesting_district_agi_classes.py).
            if (
                str(metadata.get("agi_lower_bound", "-inf")),
                str(metadata.get("agi_upper_bound", "inf")),
            ) != ("-inf", "inf"):
                class_rows[pair.lower_measure] += 1
                continue
            district_rows[pair.lower_measure] = (
                district_rows.get(pair.lower_measure, 0) + 1
            )
            state = by_name[metadata[PARENT_KEY]]
            assert state.name in names, spec.name
            assert metadata[CONTROL_KEY].startswith(f"{DISTRICT_SOI}:")
            for key in ("uprating_index", "uprating_to_period", "aging_factor"):
                assert metadata[key] == state.metadata[key], (spec.name, key)
    assert district_rows == PINNED_DISTRICT_ROWS
    # The three classes from $100,000 up, in the 429 districts (microcosm#1731).
    assert class_rows == {"adjusted_gross_income": 3 * 429, "return_count": 3 * 429}
    # No Historic Table 2 US total of a paired measure is left, nor the copy
    # that a pair retires with it.
    retired_families = {
        "historic_table_2",
        *(family for pair in nesting.pairs for family in pair.retire_also),
    }
    assert not [
        spec.name
        for spec in registry.specs
        if spec.metadata.get("ledger_geography_level") == "country"
        and fiscal_targets._is_soi_total(spec)
        and (fiscal_targets._soi_row_key(spec) or ("", ""))[1] in retired_families
        and spec.metadata.get("source_measure_id") in PINNED_PAIRS
    ]
    # The other US rows of an own file are parts of its total: the ten AGI
    # bins of taxable interest keep their shares and take the pair's factor.
    parts = Counter(
        spec.metadata["source_measure_id"]
        for spec in registry.specs
        if spec.metadata.get("ledger_geography_level") == "country"
        and str(spec.metadata.get(CONTROL_KEY, "")).startswith(f"{NATIONAL_SOI}:")
    )
    assert parts == {"taxable_interest_amount": 10, "taxable_interest_returns": 10}
    # No row of the line-7 concept binds as a level of its own: each one took
    # its share of the Table 1.4 control, in a state or a district.
    line_7 = {pair.source_concept for pair in nesting.pairs if pair.concept_bridged}
    assert Counter(
        (spec.metadata["ledger_geography_level"], CONTROL_KEY in spec.metadata)
        for spec in registry.specs
        if spec.metadata.get("ledger_source_concept") in line_7
    ) == {("state", True): 102, ("congressional_district", True): 850}
    # A state AGI band follows its state total onto the control's period.
    bands = [
        spec
        for spec in registry.specs
        if str(spec.metadata.get(CONTROL_KEY, "")).startswith(f"{STATE_AGI_BANDS}#")
    ]
    assert len(bands) == 408
    assert {spec.metadata["uprating_to_period"] for spec in bands} == {"2023"}
    assert {spec.metadata["uprating_index"] for spec in bands} == {
        "national_control_adjusted_gross_income",
        "national_control_return_count",
    }
