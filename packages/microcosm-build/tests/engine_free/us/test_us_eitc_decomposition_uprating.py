"""Cross-period uprating of the SOI Table 2.5 EITC child decomposition.

Each child split's record set carries its AGI bins and an all-AGI total row
that sums them. The uprating first scales a stale row by (active EITC in its
AGI group) / (source-period EITC in that group, summed over child splits).
That source sum must count each split once: a split's total row and its bins
describe the same returns. With AGI groups that grow at different rates, the
total rows (all-AGI child split) and the bins (each group's child split) then
disagree, so the bins are raked (iterative proportional fitting) to both
margins: the splits' total rows and the active AGI groups.

Invariants exercised by the property tests (decompositions with bins that tile
AGI and total rows equal to their bins, active filing-season AGI bins that
coarsen the Table 2.5 bins):

* conservation: the uprated total rows sum to the active EITC, and so do the
  uprated bins;
* the total rows keep the source's all-AGI child split: every total row takes
  active EITC / source total rows;
* each split's bins sum to its total row;
* each active AGI group's bins, over all splits, sum to the group's EITC;
* every bin of one split in one AGI group takes one factor, so the source's
  shape inside the cell is kept;
* the rake keeps the source's cross-product ratios between splits and groups
  (what makes it iterative proportional fitting and not some other
  reconciliation);
* when every group grows by the same factor the rake changes nothing.

``_rake_two_margins`` is also checked against the closed-form 2 x 2 solution.
"""

from __future__ import annotations

import itertools
import math
import re
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime.fiscal_targets import (
    _EITC_RAKE_TOLERANCE,
    _rake_two_margins,
)
from test_support.microcosm_build.us_fiscal_targets import (
    _soi_eitc_child_fact,
    _soi_eitc_child_total_facts,
    _soi_eitc_filing_season_agi_fact,
    _soi_eitc_filing_season_total_fact,
    compile_us_fiscal_target_registry,
    packaged_reference_facts,
    positive_scaling_slack,
    scaling_boundary_distance,
)

_SPLITS = (
    "no_qualifying_children",
    "one_qualifying_child",
    "two_qualifying_children",
    "three_or_more_qualifying_children",
)
# (Table 2.5 measure, active filing-season measure, uprating index)
_KINDS = {
    "amount": ("eitc_total", "total_earned_income_credit_amount", "agi_eitc_amount"),
    "returns": (
        "eitc_returns",
        "total_earned_income_credit_returns",
        "agi_eitc_returns",
    ),
}
_CUTS = (1, 1_000, 5_000, 10_000, 15_000, 20_000, 25_000, 30_000, 40_000, 50_000)
_SETTINGS = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _bins(cuts: tuple[float, ...]) -> list[tuple[float | None, float | None]]:
    edges: list[float | None] = [None, *cuts, None]
    return list(zip(edges[:-1], edges[1:], strict=True))


def _bin_id(lower: float | None, upper: float | None) -> str:
    return f"{'under' if lower is None else int(lower)}_to_{'up' if upper is None else int(upper)}"


def _decomposition_facts(
    *,
    kind: str,
    source: dict[str, dict[tuple[float | None, float | None], float]],
    active: dict[tuple[float | None, float | None], float],
    total_rows: bool = True,
    all_returns: bool = True,
) -> list[dict[str, object]]:
    """TY2023 Table 2.5 rows (bins plus total rows) and TY2024 active bins,
    with the TY2024 all-returns total unless ``all_returns`` is false."""

    measure, active_measure, _ = _KINDS[kind]
    facts: list[dict[str, object]] = [*packaged_reference_facts()]
    if all_returns:
        facts.append(
            _soi_eitc_filing_season_total_fact(
                measure_id=active_measure, value=sum(active.values())
            )
        )
    if total_rows:
        facts.extend(
            _soi_eitc_child_total_facts(
                2023,
                measure_id=measure,
                values={split: sum(rows.values()) for split, rows in source.items()},
            )
        )
    for (lower, upper), value in active.items():
        facts.append(
            _soi_eitc_filing_season_agi_fact(
                measure_id=active_measure,
                value=value,
                income_range=_bin_id(lower, upper),
                lower=lower,
                upper=upper,
            )
        )
    for split, rows in source.items():
        for (lower, upper), value in rows.items():
            facts.append(_child_fact(measure, split, (lower, upper), value))
    return facts


def _child_fact(measure: str, split: str, bounds, value: float) -> dict[str, object]:
    income_range = _bin_id(*bounds)
    return _soi_eitc_child_fact(
        2023,
        source_record_id=(
            "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
            f"{split}.{income_range}.{measure}"
        ),
        measure_id=measure,
        value=value,
        income_range=income_range,
        child_group=split,
        lower=bounds[0],
        upper=bounds[1],
    )


def _compile(facts: list[dict[str, object]]):
    registry = compile_us_fiscal_target_registry(
        facts, target_period=2024, allow_unaged_dollar_targets=True
    )
    return {spec.name: spec for spec in registry.specs}


def _total_name(split: str, measure: str) -> str:
    return f"irs_soi.ty2023.table_2_5.eitc_by_agi_children.{split}.total.{measure}"


def _bin_name(split: str, measure: str, bounds) -> str:
    return (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
        f"{split}.{_bin_id(*bounds)}.{measure}"
    )


_LOW, _HIGH = (None, 25_000.0), (25_000.0, None)
# Two splits' bins (100 + 300, 100 + 200) under active groups of 500 and 900.
_TWO_BY_TWO = {
    "one_qualifying_child": {_LOW: 100, _HIGH: 300},
    "two_qualifying_children": {_LOW: 100, _HIGH: 200},
}
_TWO_BY_TWO_ACTIVE = {_LOW: 500, _HIGH: 900}


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_all_agi_total_row_counts_each_child_split_once(kind: str) -> None:
    """Both splits' bins and total rows (400, 300) sit inside the all-AGI
    group. The source EITC there is 700, not 1,400, so the 1,400 active EITC
    doubles each total row instead of leaving it at its TY2023 value."""

    measure, _, index = _KINDS[kind]
    by_name = _compile(
        _decomposition_facts(kind=kind, source=_TWO_BY_TWO, active=_TWO_BY_TWO_ACTIVE)
    )

    one = by_name[_total_name("one_qualifying_child", measure)]
    two = by_name[_total_name("two_qualifying_children", measure)]
    assert one.value == 800
    assert two.value == 600
    for total in (one, two):
        assert total.metadata["uprating_index"] == index
        assert total.metadata["uprating_factor"] == "2"
        assert total.metadata["uprating_agi_lower_bound"] == "-inf"
        assert total.metadata["uprating_agi_upper_bound"] == "inf"
        assert total.metadata["uprating_reconciliation"] == "two_margin_rake"
    assert one.value + two.value == 1_400


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_bins_rake_to_their_total_rows_and_the_active_groups(kind: str) -> None:
    """Uprated per group alone, the bins would be 250 + 540 and 250 + 360:
    the one-child bins would sum to 790 against a total row of 800. Raking
    keeps the total rows and the active groups and the source's
    cross-product ratio (100 x 200) / (300 x 100) = 2/3. With ``a`` the
    one-child bin under $25,000, the other bins are 800 - a, 500 - a and
    100 + a, so a (100 + a) = 2/3 (800 - a)(500 - a), that is
    a^2 + 2,900 a - 800,000 = 0."""

    measure, _, index = _KINDS[kind]
    by_name = _compile(
        _decomposition_facts(kind=kind, source=_TWO_BY_TWO, active=_TWO_BY_TWO_ACTIVE)
    )
    a = (-2_900 + math.sqrt(2_900**2 + 4 * 800_000)) / 2  # 253.67...
    expected = {
        ("one_qualifying_child", _LOW): a,
        ("one_qualifying_child", _HIGH): 800 - a,
        ("two_qualifying_children", _LOW): 500 - a,
        ("two_qualifying_children", _HIGH): 100 + a,
    }
    for (split, bounds), value in expected.items():
        spec = by_name[_bin_name(split, measure, bounds)]
        assert spec.value == pytest.approx(value, rel=1e-12)
        assert spec.metadata["uprating_index"] == index
        assert spec.metadata["uprating_reconciliation"] == "two_margin_rake"
        source = _TWO_BY_TWO[split][bounds]
        group_factor = _TWO_BY_TWO_ACTIVE[bounds] / sum(
            rows[bounds] for rows in _TWO_BY_TWO.values()
        )
        assert float(spec.metadata["uprating_factor"]) == pytest.approx(
            value / source, rel=1e-12
        )
        assert float(spec.metadata["uprating_agi_group_factor"]) == pytest.approx(
            group_factor, rel=1e-12
        )
        assert float(spec.metadata["uprating_child_split_adjustment"]) == pytest.approx(
            value / source / group_factor, rel=1e-12
        )


def test_a_subtotal_row_takes_the_sum_of_its_raked_bins() -> None:
    """A row between the bins and the total row (here $25,000 and over, over
    bins $25,000-$50,000 and $50,000 and over) is the sum of its raked bins."""

    measure, _, _ = _KINDS["amount"]
    middle, top = (25_000.0, 50_000.0), (50_000.0, None)
    source = {
        "one_qualifying_child": {_LOW: 100, middle: 200, top: 100},
        "two_qualifying_children": {_LOW: 100, middle: 150, top: 50},
    }
    facts = _decomposition_facts(
        kind="amount", source=source, active={_LOW: 500, _HIGH: 900}
    )
    for split, rows in source.items():
        facts.append(_child_fact(measure, split, _HIGH, rows[middle] + rows[top]))
    by_name = _compile(facts)

    for split in source:
        subtotal = by_name[_bin_name(split, measure, _HIGH)]
        bins = [by_name[_bin_name(split, measure, b)] for b in (middle, top)]
        assert subtotal.value == pytest.approx(sum(b.value for b in bins), rel=1e-12)
        assert subtotal.metadata["uprating_reconciliation"] == "two_margin_rake"
        total = by_name[_total_name(split, measure)].value
        low = by_name[_bin_name(split, measure, _LOW)].value
        assert total == pytest.approx(low + subtotal.value, rel=1e-12)
    # The subtotals are the high group's whole: the bins under it are not
    # counted again.
    assert sum(
        by_name[_bin_name(split, measure, _HIGH)].value for split in source
    ) == pytest.approx(900, rel=1e-12)


_MIDDLE, _TOP = (25_000.0, 50_000.0), (50_000.0, None)


@pytest.mark.parametrize("all_returns", [True, False])
def test_a_group_with_no_eitc_in_either_year_takes_a_zero_factor(
    all_returns: bool,
) -> None:
    """microcosm#1235 review: a $50,000-and-over group with no EITC in either
    year made the per-row uprating fall back to the all-returns total for its
    bins, and that used to skip the rake for the whole decomposition. With no
    all-returns total the per-row uprating has no factor for those bins at
    all (review round 5), and the rake still emits them at zero."""

    measure, _, index = _KINDS["amount"]
    source = {
        "one_qualifying_child": {_LOW: 100, _MIDDLE: 300, _TOP: 0},
        "two_qualifying_children": {_LOW: 100, _MIDDLE: 200, _TOP: 0},
    }
    by_name = _compile(
        _decomposition_facts(
            kind="amount",
            source=source,
            active={_LOW: 500, _MIDDLE: 900, _TOP: 0},
            all_returns=all_returns,
        )
    )

    for split, rows in source.items():
        total = by_name[_total_name(split, measure)].value
        bins = [by_name[_bin_name(split, measure, bounds)] for bounds in rows]
        assert sum(spec.value for spec in bins) == pytest.approx(total, rel=1e-12)
        top = by_name[_bin_name(split, measure, _TOP)]
        assert top.value == 0
        assert top.metadata["uprating_index"] == index
        assert top.metadata["uprating_agi_lower_bound"] == "50000"
        assert top.metadata["uprating_factor"] == "0"
        assert top.metadata["uprating_agi_group_factor"] == "0"
        assert top.metadata["uprating_child_split_adjustment"] == "1"
        assert {spec.metadata["uprating_reconciliation"] for spec in bins} == {
            "two_margin_rake"
        }


@pytest.mark.parametrize("kind", sorted(_KINDS))
@pytest.mark.parametrize("all_returns", [True, False])
def test_a_group_with_active_but_no_source_eitc_is_refused(
    kind: str, all_returns: bool
) -> None:
    """No source bin can carry the 10 of active EITC at $50,000 and over, so
    neither level can hold; the compile refuses rather than drop it. Review
    round 5: with no all-returns total the per-row uprating dropped those
    bins, and the compile shipped each total row over bins that missed it."""

    with pytest.raises(ValueError, match="has no source EITC to scale"):
        _compile(
            _decomposition_facts(
                kind=kind,
                source={
                    "one_qualifying_child": {_LOW: 100, _MIDDLE: 300, _TOP: 0},
                    "two_qualifying_children": {_LOW: 100, _MIDDLE: 200, _TOP: 0},
                },
                active={_LOW: 500, _MIDDLE: 900, _TOP: 10},
                all_returns=all_returns,
            )
        )


def test_an_unraked_decomposition_drops_the_bins_it_cannot_uprate() -> None:
    """Without one split's total row the decomposition is not raked, and with
    no all-returns total the zero-source group's bins have no factor: they
    are left out, and the other bins keep their group factors, 500 / 200."""

    measure, _, _ = _KINDS["amount"]
    split_total_name = _total_name("two_qualifying_children", measure)
    facts = [
        fact
        for fact in _decomposition_facts(
            kind="amount",
            source={
                "one_qualifying_child": {_LOW: 100, _HIGH: 0},
                "two_qualifying_children": {_LOW: 100, _HIGH: 0},
            },
            active={_LOW: 500, _HIGH: 100},
            all_returns=False,
        )
        if fact["lineage"]["source_record_id"] != split_total_name
    ]
    by_name = _compile(facts)

    for split in ("one_qualifying_child", "two_qualifying_children"):
        assert _bin_name(split, measure, _HIGH) not in by_name
        low = by_name[_bin_name(split, measure, _LOW)]
        assert low.value == 250
        assert "uprating_reconciliation" not in low.metadata


def test_a_split_with_only_its_total_row_is_not_raked() -> None:
    """Review round 5: a split that publishes only its all-AGI total row has
    no bins. Its total row used to stand in as one bin spanning AGI, which
    merged every AGI group into one, so the other split's bins took one
    factor, 200 and 600, and none met its own group. The decomposition is now
    not raked: each bin keeps its group's factor, 500 / 100 and 900 / 300."""

    measure, _, _ = _KINDS["amount"]
    facts = [
        *_decomposition_facts(
            kind="amount",
            source={"one_qualifying_child": {_LOW: 100, _HIGH: 300}},
            active=_TWO_BY_TWO_ACTIVE,
        ),
        *_soi_eitc_child_total_facts(
            2023, measure_id=measure, values={"two_qualifying_children": 300}
        ),
    ]
    by_name = _compile(facts)

    for bounds, value in {_LOW: 500, _HIGH: 900}.items():
        spec = by_name[_bin_name("one_qualifying_child", measure, bounds)]
        assert spec.value == value
        assert "uprating_reconciliation" not in spec.metadata
    assert by_name[_total_name("one_qualifying_child", measure)].value == 800
    assert by_name[_total_name("two_qualifying_children", measure)].value == 600


@pytest.mark.parametrize(
    ("source", "totals", "active"),
    [
        # Review round 5: the factors are finite, but split one's factor times
        # group two's overflows, so its zero bin there would be 0 * inf.
        (
            {
                "one_qualifying_child": {_LOW: 1e-308, _HIGH: 0},
                "two_qualifying_children": {_LOW: 1, _HIGH: 1 / 3},
            },
            {"one_qualifying_child": 1, "two_qualifying_children": 2},
            {_LOW: 2, _HIGH: 1},
        ),
        # Review round 5: the cell of two bins of 5e-324 is raked to 5e-324,
        # but each bin, scaled by the cell's factor of one half, rounds to 0.
        (
            {
                "one_qualifying_child": {
                    (None, 0.0): 5e-324,
                    (0.0, 25_000.0): 5e-324,
                    _HIGH: 2,
                },
            },
            {"one_qualifying_child": 2},
            {_LOW: 5e-324, _HIGH: 1},
        ),
    ],
)
def test_bins_the_factors_cannot_carry_are_refused(source, totals, active) -> None:
    """At float extremes the rake's factors can meet every cell while the bins
    they scale do not: the compile refuses with the decomposition's label
    rather than emit a NaN, or bins that miss their margins."""

    measure, active_measure, _ = _KINDS["amount"]
    facts = [
        *packaged_reference_facts(),
        _soi_eitc_filing_season_total_fact(
            measure_id=active_measure, value=sum(active.values())
        ),
        *_soi_eitc_child_total_facts(2023, measure_id=measure, values=totals),
        *(
            _soi_eitc_filing_season_agi_fact(
                measure_id=active_measure,
                value=value,
                income_range=_bin_id(*bounds),
                lower=bounds[0],
                upper=bounds[1],
            )
            for bounds, value in active.items()
        ),
        *(
            _child_fact(measure, split, bounds, value)
            for split, rows in source.items()
            for bounds, value in rows.items()
        ),
    ]
    with pytest.raises(ValueError, match=r"EITC decomposition \(amount"):
        _compile(facts)


def test_an_ill_conditioned_decomposition_is_raked() -> None:
    """microcosm#1235 review: the splits sit almost wholly in opposite
    groups, and the groups' margins sit near the edge of what the source
    allows; 10,000 IPF sweeps did not converge on this."""

    measure, _, _ = _KINDS["amount"]
    source = {
        "one_qualifying_child": {_LOW: 10_000, _HIGH: 1},
        "two_qualifying_children": {_LOW: 1, _HIGH: 10_000},
    }
    active = {_LOW: 10_011.001, _HIGH: 9_990.999}
    by_name = _compile(
        _decomposition_facts(kind="amount", source=source, active=active)
    )

    for split, rows in source.items():
        total = by_name[_total_name(split, measure)].value
        assert sum(
            by_name[_bin_name(split, measure, bounds)].value for bounds in rows
        ) == pytest.approx(total, rel=1e-12)
    for bounds, value in active.items():
        assert sum(
            by_name[_bin_name(split, measure, bounds)].value for split in source
        ) == pytest.approx(value, rel=1e-11)


def test_strict_slack_below_rounding_is_raked() -> None:
    """microcosm#1235 review round 2: the one-child split's total falls short
    of the low group by less than 1e-12 of the total. That is strict slack,
    which the two-child split's $1,000 bin there fills; it used to be taken
    for an exact (infeasible) fill and refused."""

    measure, _, _ = _KINDS["amount"]
    source = {
        "one_qualifying_child": {_LOW: 1_048_575_000, _HIGH: 0},
        "two_qualifying_children": {_LOW: 1_000, _HIGH: 1_048_576_000},
    }
    active = {_LOW: 1_048_576_000, _HIGH: 1_048_578_000}
    by_name = _compile(
        _decomposition_facts(kind="amount", source=source, active=active)
    )

    for split, rows in source.items():
        total = by_name[_total_name(split, measure)].value
        assert sum(
            by_name[_bin_name(split, measure, bounds)].value for bounds in rows
        ) == pytest.approx(total, rel=1e-12)
    for bounds, value in active.items():
        assert sum(
            by_name[_bin_name(split, measure, bounds)].value for split in source
        ) == pytest.approx(value, rel=1e-11)


@pytest.mark.parametrize("two_child_total", [0, 300])
def test_a_zero_total_over_positive_bins_is_refused(two_child_total: int) -> None:
    measure, _, _ = _KINDS["amount"]
    facts = _decomposition_facts(
        kind="amount", source=_TWO_BY_TWO, active=_TWO_BY_TWO_ACTIVE, total_rows=False
    )
    facts.extend(
        _soi_eitc_child_total_facts(
            2023,
            measure_id=measure,
            values={
                "one_qualifying_child": 0,
                "two_qualifying_children": two_child_total,
            },
        )
    )

    with pytest.raises(ValueError, match=r"zero all-AGI total over positive AGI bins"):
        _compile(facts)


def test_a_zero_subtotal_over_positive_bins_is_refused() -> None:
    """microcosm#1235 review round 2: a published $25,000-and-over subtotal of
    zero over bins of $1 and $1 contradicts itself; the per-row uprating
    found no source EITC in that group, so no factor it records is true."""

    measure, _, _ = _KINDS["amount"]
    source = {
        "one_qualifying_child": {_LOW: 100, _MIDDLE: 1, _TOP: 1},
        "two_qualifying_children": {_LOW: 100, _MIDDLE: 1, _TOP: 1},
    }
    facts = _decomposition_facts(
        kind="amount", source=source, active={_LOW: 500, _HIGH: 10}
    )
    for split in source:
        facts.append(_child_fact(measure, split, _HIGH, 0))

    with pytest.raises(ValueError, match="is zero, but bins inside it are not"):
        _compile(facts)


def test_rounded_equality_with_strict_slack_is_raked() -> None:
    """microcosm#1235 review round 3: the one- and two-child splits hold
    2**-24 less than the low group, but a float sum of their totals rounds
    to the group's total exactly; summed exactly, it is slack, which the
    three-or-more split's $1 bin there fills."""

    measure, _, _ = _KINDS["amount"]
    source = {
        "one_qualifying_child": {_LOW: 1_056_964_608, _HIGH: 0},
        "two_qualifying_children": {_LOW: 16_777_215, _HIGH: 0},
        "three_or_more_qualifying_children": {_LOW: 1, _HIGH: 16_777_216},
    }
    active = {_LOW: 1_073_741_887, _HIGH: 16_777_218}
    by_name = _compile(
        _decomposition_facts(kind="amount", source=source, active=active)
    )

    for split, rows in source.items():
        total = by_name[_total_name(split, measure)].value
        assert sum(
            by_name[_bin_name(split, measure, bounds)].value for bounds in rows
        ) == pytest.approx(total, rel=1e-12)
    for bounds, value in active.items():
        assert sum(
            by_name[_bin_name(split, measure, bounds)].value for split in source
        ) == pytest.approx(value, rel=1e-11)


def test_a_zero_subtotal_inside_a_group_is_refused() -> None:
    """microcosm#1235 review round 3: a published zero over the
    $25,000-$40,000 bins ($1 and $1) sits inside the $25,000-and-over
    group, whose own source is not zero. The subtotal would become $3.33 on a
    zero source, so no factor for it would be true."""

    measure, _, _ = _KINDS["amount"]
    first, second, top = (25_000.0, 30_000.0), (30_000.0, 40_000.0), (40_000.0, None)
    source = {
        split: {_LOW: 100, first: 1, second: 1, top: 1}
        for split in ("one_qualifying_child", "two_qualifying_children")
    }
    facts = _decomposition_facts(
        kind="amount", source=source, active={_LOW: 500, _HIGH: 10}
    )
    for split in source:
        facts.append(_child_fact(measure, split, (25_000.0, 40_000.0), 0))

    with pytest.raises(ValueError, match="is zero, but bins inside it are not"):
        _compile(facts)


def test_a_bin_that_straddles_two_active_bins_joins_them() -> None:
    """microcosm#1577 binds a misplaced Table 2.5 cell pair as one $25,000 to
    $35,000 row, which crosses the filing season's $30,000 edge. The rake joins
    the two filing-season bins it touches into one group, $25,000 and over,
    instead of skipping the decomposition: each split's bins still sum to its
    total row, and the low group and the joined group each to their active
    EITC."""

    measure, _, index = _KINDS["amount"]
    low, middle, high = _LOW, (25_000.0, 30_000.0), (30_000.0, None)
    straddle, upper = (25_000.0, 35_000.0), (35_000.0, None)
    source = {
        "one_qualifying_child": {low: 100, middle: 120, high: 180},
        "two_qualifying_children": {low: 60, straddle: 200, upper: 40},
    }
    active = {low: 300, middle: 250, high: 350}
    by_name = _compile(
        _decomposition_facts(kind="amount", source=source, active=active)
    )

    for split, rows in source.items():
        total = by_name[_total_name(split, measure)]
        bins = [by_name[_bin_name(split, measure, bounds)] for bounds in rows]
        assert sum(spec.value for spec in bins) == pytest.approx(total.value, rel=1e-12)
        for spec in bins:
            metadata = spec.metadata
            assert metadata["uprating_reconciliation"] == "two_margin_rake"
            assert metadata["uprating_index"] == index
            assert float(metadata["uprating_agi_group_factor"]) * float(
                metadata["uprating_child_split_adjustment"]
            ) == pytest.approx(float(metadata["uprating_factor"]), rel=1e-12)
    joined = [
        by_name[_bin_name(split, measure, bounds)]
        for split, rows in source.items()
        for bounds in rows
        if bounds != low
    ]
    assert {
        (
            spec.metadata["uprating_agi_lower_bound"],
            spec.metadata["uprating_agi_upper_bound"],
        )
        for spec in joined
    } == {("25000", "inf")}
    assert sum(spec.value for spec in joined) == pytest.approx(600, rel=1e-11)
    assert sum(
        by_name[_bin_name(split, measure, low)].value for split in source
    ) == pytest.approx(300, rel=1e-11)


def test_the_adjustment_is_relative_to_the_recorded_group_factor() -> None:
    """microcosm#1235 review: a published subtotal ($301) can differ from its
    bins ($200 + $100) by rounding. The per-row factor of the $25,000-and-over
    group divides by the subtotal (900 / 501); the adjustment is relative to
    that recorded factor, so the two multiply to the bin's factor."""

    measure, _, _ = _KINDS["amount"]
    source = {
        "one_qualifying_child": {_LOW: 100, _MIDDLE: 200, _TOP: 100},
        "two_qualifying_children": {_LOW: 100, _MIDDLE: 150, _TOP: 50},
    }
    facts = _decomposition_facts(
        kind="amount", source=source, active={_LOW: 500, _HIGH: 900}
    )
    facts.append(_child_fact(measure, "one_qualifying_child", _HIGH, 301))
    facts.append(_child_fact(measure, "two_qualifying_children", _HIGH, 200))
    by_name = _compile(facts)

    for split, rows in source.items():
        for bounds in rows:
            metadata = by_name[_bin_name(split, measure, bounds)].metadata
            assert float(metadata["uprating_agi_group_factor"]) * float(
                metadata["uprating_child_split_adjustment"]
            ) == pytest.approx(float(metadata["uprating_factor"]), rel=1e-12)
        middle = by_name[_bin_name(split, measure, _MIDDLE)].metadata
        assert float(middle["uprating_agi_group_factor"]) == pytest.approx(900 / 501)


def test_a_decomposition_without_total_rows_keeps_its_group_factors() -> None:
    """With no total row there is nothing to rake to: each bin keeps its AGI
    group's factor, 500 / 200 and 900 / 500."""

    measure, _, _ = _KINDS["amount"]
    by_name = _compile(
        _decomposition_facts(
            kind="amount",
            source=_TWO_BY_TWO,
            active=_TWO_BY_TWO_ACTIVE,
            total_rows=False,
        )
    )

    expected = {
        ("one_qualifying_child", _LOW): 250,
        ("one_qualifying_child", _HIGH): 540,
        ("two_qualifying_children", _LOW): 250,
        ("two_qualifying_children", _HIGH): 360,
    }
    for (split, bounds), value in expected.items():
        spec = by_name[_bin_name(split, measure, bounds)]
        assert spec.value == value
        assert "uprating_reconciliation" not in spec.metadata


def test_a_decomposition_on_the_all_returns_total_is_not_raked() -> None:
    """Without active AGI bins every row takes the all-returns factor,
    1,400 / 700, so the levels already agree and the rows keep it."""

    measure, active_measure, _ = _KINDS["amount"]
    facts = [
        *packaged_reference_facts(),
        _soi_eitc_filing_season_total_fact(measure_id=active_measure, value=1_400),
        *_soi_eitc_child_total_facts(
            2023,
            measure_id=measure,
            values={split: sum(rows.values()) for split, rows in _TWO_BY_TWO.items()},
        ),
        *(
            _child_fact(measure, split, bounds, value)
            for split, rows in _TWO_BY_TWO.items()
            for bounds, value in rows.items()
        ),
    ]
    by_name = _compile(facts)

    for split, rows in _TWO_BY_TWO.items():
        total = by_name[_total_name(split, measure)]
        assert total.value == 2 * sum(rows.values())
        assert "uprating_reconciliation" not in total.metadata
        for bounds, value in rows.items():
            spec = by_name[_bin_name(split, measure, bounds)]
            assert spec.value == 2 * value
            assert spec.metadata["uprating_factor"] == "2"
            assert "uprating_reconciliation" not in spec.metadata


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(((None, 30_000.0), (20_000.0, None)), id="crossing"),
        pytest.param(((None, 25_000.0), (None, 25_000.0)), id="identical"),
    ],
)
def test_overlapping_decomposition_rows_are_refused(rows) -> None:
    """A split whose AGI rows cross, or repeat one interval under two ids,
    can't be summed without counting some returns twice, so the compile
    refuses it rather than guess."""

    measure, _, _ = _KINDS["amount"]
    facts = _decomposition_facts(
        kind="amount",
        source={"one_qualifying_child": {_LOW: 100, _HIGH: 300}},
        active=_TWO_BY_TWO_ACTIVE,
    )
    for (lower, upper), income_range in zip(
        rows, ("overlap_a", "overlap_b"), strict=True
    ):
        facts.append(
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    f"two_qualifying_children.{income_range}.{measure}"
                ),
                measure_id=measure,
                value=10,
                income_range=income_range,
                child_group="two_qualifying_children",
                lower=lower,
                upper=upper,
            )
        )

    with pytest.raises(ValueError, match="has overlapping AGI rows"):
        _compile(facts)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "message"),
    [
        ([[1.0, -1.0]], [0.0], [1.0, -1.0], "cannot rake negative EITC"),
        # A NaN passes every comparison, so it is refused before any.
        ([[1.0, math.nan]], [2.0], [1.0, 1.0], "cannot rake non-finite EITC"),
        ([[1.0, 1.0]], [math.nan], [1.0, 1.0], "cannot rake non-finite EITC"),
        ([[1.0, 1.0]], [2.0], [math.inf, 1.0], "cannot rake non-finite EITC"),
        ([[1.0, 1.0]], [3.0], [1.0, 1.0], "the rake needs one total"),
        # Review round 5: margins whose float sums overflow, which compared
        # infinity with infinity and then raised OverflowError.
        (
            [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
            [1e308, 1.0, 1e308],
            [1e308, 1e308],
            "total exceeds float range",
        ),
        (
            [[1.0, 1.0], [1.0, 1.0]],
            [1e308, 1e308],
            [1.7e308, 1.7e308],
            "total exceeds float range",
        ),
        ([[1.0, 0.0], [1.0, 0.0]], [1.0, 1.0], [1.0, 1.0], "has no source EITC"),
        ([[0.0, 0.0], [1.0, 1.0]], [1.0, 1.0], [1.0, 1.0], "has no EITC in any AGI"),
        # Block-diagonal: split one only in group one, split two only in group
        # two, so both margins hold only if they match, and here they don't.
        ([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0], [2.0, 1.0], "meets both margins"),
        # Split two reaches only group two and fills it exactly, so split
        # one's positive bin in group two would have to be zero.
        ([[1.0, 1.0], [0.0, 1.0]], [1.0, 1.0], [1.0, 1.0], "meets both margins"),
        # Seventeen splits: checked over the two groups instead. Group two
        # holds only split one's bin and fills split one exactly, so split
        # one's bin in group one would have to be zero.
        (
            [[1.0, 1.0], *([[1.0, 0.0]] * 16)],
            [1.0] * 17,
            [16.0, 1.0],
            "AGI groups \\[1\\] total 1.0",
        ),
        # Seventeen splits and seventeen groups: too many to check exactly.
        (
            [
                [1.0 if i == j or (i, j) == (1, 0) else 0.0 for j in range(17)]
                for i in range(17)
            ],
            [1.0] * 17,
            [1.0] * 17,
            "at most 16 child splits or AGI groups",
        ),
    ],
)
def test_rake_refuses_margins_it_cannot_meet(seed, rows, columns, message) -> None:
    with pytest.raises(ValueError, match=message):
        _rake_two_margins(seed, rows, columns, label="test")


@pytest.mark.parametrize(
    ("seed", "rows", "columns"),
    [
        # With the first AGI group's factor pinned near 1, the second split's
        # factor is about 1e-330, below the smallest float: it would round to
        # zero (a limit: other factor scales would fit).
        ([[1.0, 1.0], [1e300, 1e300]], [1.0, 1e-30], [1.0, 1e-30]),
        # Review round 5: factors of about 1e-319 and 1e-320 are subnormal,
        # with too few significant bits to hold the split's total.
        ([[1e307, 0.0], [1.0, 1.0]], [1e-12, 1.0], [0.5 + 1e-12, 0.5]),
        ([[1.0, 1.0], [1e300, 1e300]], [1.0, 1e-20], [1.0, 1e-20]),
        # Review round 5: every factor is finite, but the caller's product of
        # a row and a column factor, about 1e313, is not.
        (
            [[2.75e-308, 1.28e12], [1.79e-200, 8.88e-311], [1.5e308, 1.69e-310]],
            [1000.0, 1e12 + 1, 1000.0],
            [1e12, 2001.0],
        ),
    ],
)
def test_rake_refuses_a_factor_beyond_float_range(seed, rows, columns) -> None:
    """A bin factor beyond float range would round to zero, lose precision or
    overflow, and the split would miss its total, so the rake raises instead
    of returning it."""

    with pytest.raises(ValueError, match="did not converge"):
        _rake_two_margins(seed, rows, columns, label="test")


@pytest.mark.parametrize(
    ("seed", "rows", "columns"),
    [
        # microcosm#1235 review: 10,000 IPF sweeps did not converge on these.
        ([[1e4, 1.0], [1.0, 1e4]], [10_001.0, 10_001.0], [10_011.0, 9_991.0]),
        ([[1e4, 1.0], [1.0, 1e4]], [10_001.0, 10_001.0], [10_011.001, 9_990.999]),
        # Factors spanning about 1e15.
        ([[1e7, 1.0], [1.0, 1e7]], [1e7 + 1, 1e7 + 1], [2e7 + 1.9, 0.1]),
        # Two separate blocks whose margins match.
        ([[1.0, 0.0], [0.0, 1.0]], [2.0, 1.0], [2.0, 1.0]),
        # A group with no EITC in either year.
        ([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]], [3.0, 4.0], [5.0, 2.0, 0.0]),
        # Review round 2: split one's 1,048,575,999.999 sits below group one's
        # 1,048,576,000 by less than 1e-12 of the total; it is strict slack,
        # filled by split two's bin there, not an exact (infeasible) fill.
        (
            [[1_048_575_000.0, 0.0], [1_000.0, 1_048_576_000.0]],
            [1_048_575_000.0 * (1 + 2**-20), 1_048_577_000.0 * (1 + 2**-20)],
            [1_048_576_000.0, 1_048_578_000.0],
        ),
        # Review round 2: rounding makes the Newton system singular.
        ([[1e16, 1.0], [1.0, 1e16]], [1.0, 1.0], [1.01, 0.99]),
        # Review round 2: the seed's sum overflows.
        ([[1e308, 1e308], [1e308, 1e308]], [1.0, 1.0], [1.0, 1.0]),
        # Seventeen splits, checked over the two groups.
        ([[1.0, 1.0]] * 17, [1.0] * 17, [10.0, 7.0]),
        # Review round 3: splits one and two hold 2**-24 less than group one,
        # but their float sum rounds to the group's total exactly.
        (
            [[1_056_964_608.0, 0.0], [16_777_215.0, 0.0], [1.0, 16_777_216.0]],
            [
                1_056_964_608.0 * (1 + 2**-24),
                16_777_215.0 * (1 + 2**-24),
                16_777_217.0 * (1 + 2**-24),
            ],
            [1_073_741_887.0, 16_777_218.0],
        ),
        # Review round 3: dividing 1e-308 by the largest cell underflowed.
        ([[1e-308, 0.0], [0.0, 1e308]], [1.0, 1.0], [1.0, 1.0]),
        # Dividing the first margin by its peak overflows before normalization.
        ([[1e-308, 1e-308], [1.0, 1.0]], [2.0, 2.0], [1.0, 3.0]),
        # Review round 4: split two's share of the total (1e-330) underflows
        # to zero, which took the log of zero.
        ([[1.0, 0.0], [0.0, 1.0]], [1e300, 1e-30], [1e300, 1e-30]),
    ],
)
def test_rake_meets_feasible_ill_conditioned_margins(seed, rows, columns) -> None:
    r, s = _rake_two_margins(seed, rows, columns, label="test")
    _assert_meets_margins(seed, rows, columns, r, s)


def test_rake_meets_or_labels_a_margin_whose_share_underflows() -> None:
    """Review round 4: group two's share of the total (1e-330) underflows to
    zero, which divided by zero. The scaling r = 1e300, s = (1, 1e-30) exists,
    so the rake either finds it or raises its own error, never another."""

    seed, rows, columns = [[1.0, 1e-300]], [1e300], [1e300, 1e-30]
    try:
        r, s = _rake_two_margins(seed, rows, columns, label="test")
    except ValueError as error:
        assert "did not converge" in str(error)
    else:
        _assert_meets_margins(seed, rows, columns, r, s)


#: Review round 5: on a path support, split one holds 28 across two groups
#: through cells whose seeds are 1e10 apart. HEAD's first Newton step moved
#: two column factors by e^(1e7) along a direction the Hessian holds only to
#: rounding, and the rake gave up after two steps although the margins sit 14
#: (1.6e-8 of the total) inside the edge.
_PATH_SUPPORT = (
    [[0.0, 1.0, 14e9], [360e6, 62e9, 0.0], [0.0, 0.0, 1.35e9]],
    [28.0, 455e6, 413e6],
    [142_000_014.0, 313e6, 413_000_014.0],
)


@pytest.mark.parametrize(
    ("seed", "rows", "columns"),
    [
        _PATH_SUPPORT,
        # Review round 5 verification: 5 (5.8e-9 of the total) inside the
        # edge, solved by cb1347d406 but not by a step cap of 8 alone.
        (
            [
                [0.0, 3.0283537232680673, 13508276496.982079],
                [1443819319.8929365, 8701827.310608024, 0.0],
                [0.0, 0.0, 1386910823.3663518],
            ],
            [15.0, 755469982.0, 108444005.0],
            [729849018.0, 25620969.0, 108444015.0],
        ),
    ],
)
def test_rake_meets_feasible_margins_outside_the_band(seed, rows, columns) -> None:
    assert scaling_boundary_distance(
        seed, rows, columns, relative_rounding=1e-13
    ) > 1e-9 * sum(rows)
    r, s = _rake_two_margins(seed, rows, columns, label="test")
    _assert_meets_margins(seed, rows, columns, r, s)


def test_rake_finds_the_unique_scaling_of_a_path_support() -> None:
    """A path support has one scaling that meets both margins, so every raked
    cell is known: each to within the tolerance of its larger margin."""

    seed, rows, columns = _PATH_SUPPORT
    expected = [[0, 14, 14], [142_000_014, 312_999_986, 0], [0, 0, 413_000_000]]
    r, s = _rake_two_margins(seed, rows, columns, label="test")
    for i, j in itertools.product(range(3), range(3)):
        assert seed[i][j] * (r[i] * s[j]) == pytest.approx(
            expected[i][j], rel=0, abs=2e-12 * max(rows[i], columns[j])
        )


@pytest.mark.parametrize(
    ("seed", "rows", "columns"),
    [
        # Review round 5: column three takes 7 more than split four, which
        # holds only there, and split one's large bin must shrink to fit it:
        # factors spanning 1e20, 3 (6e-11 of the total) inside the edge.
        (
            [
                [0.0, 0.0, 6.5, 2.5e10],
                [8.8e9, 0.0, 0.0, 0.0],
                [0.0, 8.1e10, 1.4e10, 0.0],
                [0.0, 0.0, 0.0, 8.75e8],
            ],
            [10.0, 4.3e9, 4.38e10, 4.18e9],
            [4.3e9, 2_900_000_003.0, 4.09e10, 4_180_000_007.0],
        ),
        # The same shape with unrounded margins.
        (
            [
                [0.0, 0.0, 6.52876040993387, 25078934211.6018],
                [8809608095.385578, 0.0, 0.0, 0.0],
                [0.0, 81031097380.30414, 14261914558.38641, 0.0],
                [0.0, 0.0, 0.0, 875433689.677],
            ],
            [
                10.664752505284973,
                4322195644.722558,
                43809235342.77926,
                4183113240.0689445,
            ],
            [
                4322195644.722558,
                2908897351.7378855,
                40900337994.7117,
                4183113247.063369,
            ],
        ),
        # Review round 5: 0.04 (2e-11 of the total) inside the edge, once a
        # rounding-level mismatch of the totals is set aside.
        (
            [
                [0.0, 0.02152306638430544, 0.0, 0.0],
                [0.006257006412171267, 0.0, 0.0, 0.0],
                [819741402.9548184, 0.03607339687416593, 0.04662998140213796, 0.0],
                [0.0, 48976220762.931755, 937256944.3500129, 0.0],
            ],
            [
                1191928703.2531047,
                389341143.61525077,
                0.15749924781849528,
                759229548.4498764,
            ],
            [389341143.6970743, 1191928703.2929153, 759229548.4857414, 0.0],
        ),
    ],
)
def test_rake_meets_feasible_margins_whose_factors_span_1e20(
    seed, rows, columns
) -> None:
    """Review round 5: these sit within 1e-10 of the total of the edge, and
    HEAD gave up on each after two Newton steps. The trust radius keeps each
    step's factors representable, and the rake meets them."""

    assert 0 < scaling_boundary_distance(seed, rows, columns, relative_rounding=1e-13)
    r, s = _rake_two_margins(seed, rows, columns, label="test")
    _assert_meets_margins(seed, rows, columns, r, s)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "distance"),
    [
        # One block, room to spare: split two's 2 against the 3 both groups take.
        ([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0], [1.5, 1.5], 1),
        # Split two exactly fills group two, which split one also reaches.
        ([[1.0, 1.0], [0.0, 1.0]], [1.0, 1.0], [1.0, 1.0], 0),
        # Two blocks whose totals differ by one.
        ([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0], [2.0, 1.0], -1),
        # Two blocks whose totals match: no move keeping the total reaches
        # the edge.
        ([[1.0, 0.0], [0.0, 1.0]], [2.0, 1.0], [2.0, 1.0], math.inf),
        # One block whose float totals differ by rounding: outside the edge
        # as given.
        (
            [[1.0, 1.0]],
            [0.1 + 0.2],
            [0.3, 0.0],
            -(Fraction(0.1 + 0.2) - Fraction(0.3)),
        ),
        # A positive group no split reaches.
        ([[1.0, 0.0], [1.0, 0.0]], [1.0, 1.0], [1.0, 1.0], None),
        # Review round 5's tight column, 3 inside the edge.
        (
            [
                [0.0, 0.0, 6.5, 2.5e10],
                [8.8e9, 0.0, 0.0, 0.0],
                [0.0, 8.1e10, 1.4e10, 0.0],
                [0.0, 0.0, 0.0, 8.75e8],
            ],
            [10.0, 4.3e9, 4.38e10, 4.18e9],
            [4.3e9, 2_900_000_003.0, 4.09e10, 4_180_000_007.0],
            3,
        ),
    ],
)
def test_scaling_boundary_distance_on_known_margins(
    seed, rows, columns, distance
) -> None:
    assert scaling_boundary_distance(seed, rows, columns) == distance


def test_scaling_boundary_distance_ignores_a_total_mismatch_at_rounding_level() -> None:
    seed, rows, columns = [[1.0, 1.0]], [0.1 + 0.2], [0.3, 0.0]
    assert (
        scaling_boundary_distance(seed, rows, columns, relative_rounding=1e-13)
        == math.inf
    )


def test_scaling_boundary_distance_keeps_a_small_block_s_mismatch() -> None:
    """Review round 5: an allowance of the whole total's rounding hid a block
    of 1 whose totals differ by 1e-5; each block's allowance is its own."""

    seed, rows, columns = [[1.0, 0.0], [0.0, 1.0]], [1e9, 1.0], [1e9, 1.00001]
    assert scaling_boundary_distance(seed, rows, columns, relative_rounding=1e-13) == -(
        Fraction(1.00001) - 1
    )


def test_scaling_boundary_distance_enumerates_at_most_16_rows() -> None:
    with pytest.raises(ValueError, match="at most 16 rows"):
        scaling_boundary_distance(
            [[1.0, 2.0]] * 17, [float(k + 1) for k in range(17)], [100.0, 53.0]
        )


def _assert_meets_margins(seed, rows, columns, r, s) -> None:
    """Both margins to the rake's own tolerance, with the cells computed and
    added as the rake checks them (in order, without compensation): relative
    for a positive margin, exact for a zero one. Every positive margin's
    factor must be positive and finite."""

    assert all(0 < r[i] < math.inf for i, total in enumerate(rows) if total > 0)
    assert all(0 < s[j] < math.inf for j, total in enumerate(columns) if total > 0)
    row_sums = [0.0] * len(rows)
    column_sums = [0.0] * len(columns)
    for i in range(len(rows)):
        for j in range(len(columns)):
            cell = seed[i][j] * (r[i] * s[j])
            row_sums[i] += cell
            column_sums[j] += cell
    for fitted, total in (
        *zip(row_sums, rows, strict=True),
        *zip(column_sums, columns, strict=True),
    ):
        if total:
            assert abs(fitted / total - 1) <= _EITC_RAKE_TOLERANCE, (fitted, total)
        else:
            assert fitted == 0.0, fitted


def test_assert_meets_margins_holds_columns_to_the_rake_tolerance() -> None:
    """Review round 5: the check allowed a 5e-12 column miss, five times the
    rake's tolerance."""

    e = 5e-12
    with pytest.raises(AssertionError):
        _assert_meets_margins(
            [[1.0, 1.0], [0.0, 1.0]],
            [2.0, 1.0],
            [1.0, 2.0],
            [1.0, 1 / (1 + e)],
            [1 - e, 1 + e],
        )


def test_assert_meets_margins_sees_a_missed_tiny_margin() -> None:
    with pytest.raises(AssertionError):
        _assert_meets_margins(
            [[1.0, 1e-300]], [1e300], [1e300, 1e-30], [1e300], [1.0, 0.0]
        )


@st.composite
def _sparse_margins(draw):
    n_rows = draw(st.integers(1, 4))
    n_columns = draw(st.integers(1, 5))
    seed = [
        [float(draw(st.sampled_from([0, 0, 1, 2, 5, 100]))) for _ in range(n_columns)]
        for _ in range(n_rows)
    ]
    rows = [float(draw(st.integers(0, 12))) for _ in range(n_rows)]
    total = sum(rows)
    columns = [float(draw(st.integers(0, 12))) for _ in range(n_columns - 1)]
    last = total - sum(columns)
    if last < 0:
        columns = [value * total / sum(columns) for value in columns]
        last = 0.0
    return seed, rows, [*columns, last]


@given(_sparse_margins())
@_SETTINGS
def test_rake_succeeds_exactly_when_a_positive_scaling_exists(case) -> None:
    """The rake returns a scaling meeting both margins, keeping the seed's
    cross-product ratios, whenever one exists by more than 1e-9 of the total,
    and refuses when none exists by more than that. Within that band of the
    edge either outcome is sound: rescaling the drawn margins to one total
    can leave an exact fill one rounding error over or under it.

    The exact distance from the edge decides, ignoring a mismatch of the
    grand totals at rounding level, and the independent linear program must
    agree with it away from the edge."""

    seed, rows, columns = case
    band = 1e-9 * sum(rows)
    distance = scaling_boundary_distance(seed, rows, columns, relative_rounding=1e-13)
    slack = positive_scaling_slack(seed, rows, columns)
    if distance is None or distance < -band:
        assert slack is None or slack <= 1e-7 * max(sum(rows), 1.0)
    elif distance > band:
        assert slack is not None and slack > 0
    try:
        r, s = _rake_two_margins(seed, rows, columns, label="test")
    except ValueError as error:
        assert distance is None or distance <= band, error
        labels = "meets both margins|has no source EITC|has no EITC in any AGI"
        if distance is not None and distance >= -band:
            labels += "|did not converge"
        assert re.search(labels, str(error))
        return
    assert distance is not None and distance >= -band
    _assert_meets_margins(seed, rows, columns, r, s)
    for (i, k), (j, m) in itertools.product(
        itertools.combinations(range(len(rows)), 2),
        itertools.combinations(range(len(columns)), 2),
    ):
        corners = (seed[i][j], seed[k][m], seed[i][m], seed[k][j])
        if min(corners) > 0 and min(r[i], r[k], s[j], s[m]) > 0:
            fitted = (r[i] * s[j] * seed[i][j] * r[k] * s[m] * seed[k][m]) / (
                r[i] * s[m] * seed[i][m] * r[k] * s[j] * seed[k][j]
            )
            assert fitted == pytest.approx(
                (seed[i][j] * seed[k][m]) / (seed[i][m] * seed[k][j]), rel=1e-9
            )


@given(
    exponents=st.lists(st.floats(-3, 7), min_size=12, max_size=12),
    rows=st.lists(st.integers(1, 10**8), min_size=3, max_size=3),
    shares=st.lists(st.floats(0.001, 1.0), min_size=4, max_size=4),
)
@_SETTINGS
def test_rake_meets_margins_on_positive_seeds_spanning_ten_orders(
    exponents, rows, shares
) -> None:
    seed = [[10.0**e for e in exponents[k * 4 : (k + 1) * 4]] for k in range(3)]
    row_totals = [float(value) for value in rows]
    columns = [sum(row_totals) * share / sum(shares) for share in shares]
    r, s = _rake_two_margins(seed, row_totals, columns, label="test")
    _assert_meets_margins(seed, row_totals, columns, r, s)


@st.composite
def _path_supports(draw):
    """The review's path support (:data:`_PATH_SUPPORT`) with every seed and
    heavy cell moved up to tenfold and split one's two cells drawn from 1 to
    1,000. The margins are the sums of positive integer cells on the seed's
    support, so a positive scaling always exists, often within 1e-8 of the
    total of the edge."""

    base_seed = _PATH_SUPPORT[0]
    base_cells = [[0, 14, 14], [142_000_014, 312_999_986, 0], [0, 0, 413_000_000]]
    largest = 10 ** draw(st.integers(0, 3))
    cells = [[0] * 3 for _ in range(3)]
    seed = [[0.0] * 3 for _ in range(3)]
    for i, j in itertools.product(range(3), range(3)):
        if not base_cells[i][j]:
            continue
        if i == 0:
            cells[i][j] = draw(st.integers(1, largest))
        else:
            cells[i][j] = max(1, round(base_cells[i][j] * 10 ** draw(st.floats(-1, 1))))
        seed[i][j] = base_seed[i][j] * 10 ** draw(st.floats(-1, 1))
    rows = [float(sum(row)) for row in cells]
    columns = [float(sum(cells[i][j] for i in range(3))) for j in range(3)]
    return seed, rows, columns


@given(_path_supports())
@_SETTINGS
def test_rake_meets_margins_on_path_supports_with_seeds_far_apart(case) -> None:
    """Review round 5: HEAD gave up on about one in seven of these, all
    feasible and most well outside the band. Within the band the rake may
    still label its non-convergence; outside it, it meets both margins."""

    seed, rows, columns = case
    distance = scaling_boundary_distance(seed, rows, columns, relative_rounding=1e-13)
    assert distance > 0
    try:
        r, s = _rake_two_margins(seed, rows, columns, label="test")
    except ValueError as error:
        assert distance <= 1e-9 * sum(rows), error
        assert "did not converge" in str(error), error
        return
    _assert_meets_margins(seed, rows, columns, r, s)


def _two_by_two_reference(seed, rows, columns) -> list[list[float]]:
    """The 2 x 2 rake in closed form, by bisection on the cross-product ratio.

    With ``a`` the top-left cell the others are r1 - a, c1 - a and
    c2 - r1 + a. IPF keeps theta = (p v) / (q u), so ``a`` solves
    a (c2 - r1 + a) = theta (r1 - a)(c1 - a), whose left side minus right
    side is negative at the smallest feasible ``a`` and positive at the
    largest.
    """

    (p, q), (u, v) = seed
    r1, _ = rows
    c1, c2 = columns
    theta = (p * v) / (q * u)
    lo, hi = max(0.0, r1 - c2), min(r1, c1)
    for _ in range(400):
        mid = (lo + hi) / 2
        if mid * (c2 - r1 + mid) - theta * (r1 - mid) * (c1 - mid) < 0:
            lo = mid
        else:
            hi = mid
    a = (lo + hi) / 2
    return [[a, r1 - a], [c1 - a, c2 - r1 + a]]


@given(
    seed=st.lists(st.integers(1, 10**6), min_size=4, max_size=4),
    rows=st.tuples(st.integers(1, 10**7), st.integers(1, 10**7)),
    share=st.floats(0.01, 0.99),
)
@_SETTINGS
def test_rake_matches_the_closed_form_two_by_two(seed, rows, share) -> None:
    matrix = [[float(seed[0]), float(seed[1])], [float(seed[2]), float(seed[3])]]
    row_totals = [float(rows[0]), float(rows[1])]
    grand = sum(row_totals)
    column_totals = [grand * share, grand - grand * share]
    r, s = _rake_two_margins(matrix, row_totals, column_totals, label="test")
    expected = _two_by_two_reference(matrix, row_totals, column_totals)
    for i, j in itertools.product(range(2), range(2)):
        assert r[i] * s[j] * matrix[i][j] == pytest.approx(
            expected[i][j], rel=1e-7, abs=1e-6 * grand
        )


@st.composite
def _decompositions(draw, *, uniform_growth: bool = False):
    kind = draw(st.sampled_from(sorted(_KINDS)))
    cuts = tuple(sorted(draw(st.sets(st.sampled_from(_CUTS), min_size=1, max_size=5))))
    # Active filing-season bins coarsen the Table 2.5 bins, and never into a
    # single all-AGI bin (that is the all-returns total, not an AGI bucket).
    active_cuts = tuple(
        sorted(draw(st.sets(st.sampled_from(cuts), min_size=1, max_size=len(cuts))))
    )
    splits = draw(
        st.lists(st.sampled_from(_SPLITS), min_size=1, max_size=4, unique=True)
    )
    source = {
        split: {
            bounds: draw(st.integers(min_value=1, max_value=10**7))
            for bounds in _bins(cuts)
        }
        for split in splits
    }
    growth = draw(st.integers(min_value=50, max_value=200)) / 100
    active = {}
    for lower, upper in _bins(active_cuts):
        group_source = _group_sum(source, lower, upper)
        active[(lower, upper)] = (
            group_source * growth
            if uniform_growth
            else draw(st.integers(min_value=1, max_value=10**8))
        )
    return kind, source, active


def _inside(lower, upper, outer_lower, outer_upper) -> bool:
    lo = -float("inf") if lower is None else lower
    hi = float("inf") if upper is None else upper
    outer_lo = -float("inf") if outer_lower is None else outer_lower
    outer_hi = float("inf") if outer_upper is None else outer_upper
    return outer_lo <= lo and hi <= outer_hi


def _group_sum(cells, lower, upper) -> float:
    return sum(
        value
        for rows in cells.values()
        for bounds, value in rows.items()
        if _inside(*bounds, lower, upper)
    )


@given(_decompositions())
@_SETTINGS
def test_uprated_decomposition_reconciles_its_child_splits_and_agi_groups(
    case,
) -> None:
    kind, source, active = case
    measure, _, _ = _KINDS[kind]
    by_name = _compile(_decomposition_facts(kind=kind, source=source, active=active))
    active_total = sum(active.values())
    source_total = sum(sum(rows.values()) for rows in source.values())
    totals = {split: by_name[_total_name(split, measure)].value for split in source}
    uprated = {
        split: {bounds: by_name[_bin_name(split, measure, bounds)] for bounds in rows}
        for split, rows in source.items()
    }
    values = {
        split: {bounds: spec.value for bounds, spec in rows.items()}
        for split, rows in uprated.items()
    }

    # Conservation, and the total rows keep the all-AGI child split.
    assert sum(totals.values()) == pytest.approx(active_total, rel=1e-9)
    for split, total in totals.items():
        assert total == pytest.approx(
            sum(source[split].values()) * active_total / source_total, rel=1e-9
        )
    # Each split's bins sum to its total row.
    for split, rows in values.items():
        assert sum(rows.values()) == pytest.approx(totals[split], rel=1e-9)
    # Each active group's bins sum to its active EITC.
    for (lower, upper), group_active in active.items():
        assert _group_sum(values, lower, upper) == pytest.approx(group_active, rel=1e-9)
    # One factor per (split, group) cell, which the metadata records.
    for split, rows in uprated.items():
        for lower, upper in active:
            factors = {
                spec.value / source[split][bounds]
                for bounds, spec in rows.items()
                if _inside(*bounds, lower, upper)
            }
            assert max(factors) == pytest.approx(min(factors), rel=1e-12)
        for bounds, spec in rows.items():
            assert float(spec.metadata["uprating_factor"]) == pytest.approx(
                spec.value / source[split][bounds], rel=1e-12
            )
    # The source's cross-product ratios between splits and groups survive.
    groups = list(active)
    for one, two in itertools.combinations(source, 2):
        for g, h in itertools.combinations(groups, 2):

            def ratio(cells, one=one, two=two, g=g, h=h):
                def cell(split, group):
                    return _group_sum({split: cells[split]}, *group)

                return (cell(one, g) * cell(two, h)) / (cell(one, h) * cell(two, g))

            assert ratio(values) == pytest.approx(ratio(source), rel=1e-6)


@given(_decompositions(uniform_growth=True))
@_SETTINGS
def test_uniform_growth_leaves_the_rake_nothing_to_do(case) -> None:
    kind, source, active = case
    measure, _, _ = _KINDS[kind]
    by_name = _compile(_decomposition_facts(kind=kind, source=source, active=active))
    growth = sum(active.values()) / sum(sum(rows.values()) for rows in source.values())

    for split, rows in source.items():
        total = by_name[_total_name(split, measure)].value
        assert total == pytest.approx(sum(rows.values()) * growth, rel=1e-9)
        for bounds, value in rows.items():
            spec = by_name[_bin_name(split, measure, bounds)]
            assert spec.value == pytest.approx(value * growth, rel=1e-9)
            assert float(
                spec.metadata["uprating_child_split_adjustment"]
            ) == pytest.approx(1, rel=1e-9)
