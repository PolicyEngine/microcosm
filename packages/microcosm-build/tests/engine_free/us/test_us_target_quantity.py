"""The column of a US target, and one national SOI row for each column.

A target binds the column that its materializer builds: what it reads, where
and when (:func:`~microcosm.build.us_runtime.ledger_filter_rules.us_target_quantity`,
review of microcosm#1791, step 5). Of the national SOI rows of one column
that give two values, the compile keeps the one that the rulings of 4
December 2026 name (fixes 1 and 3 of the quantities bound twice,
microcosm#1760); rows of one value are one target (fix 4).
"""

from __future__ import annotations

from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import fiscal_targets
from microcosm.build.us_runtime.ledger_filter_rules import (
    eitc_child_count_mask_id,
    us_target_quantity,
)
from microcosm.calibrate import TargetRegistry, TargetSpec

#: Spellings of a child-count filter that names every group: no mask.
_EVERY_GROUP = ("all", "All", "all_qualifying_children", "All qualifying children")

#: Spellings of each child-count mask that the feed's files use.
_CHILD_SPELLINGS = {
    "0": ("0", "none", "no_children", "No qualifying children"),
    "1": ("1", "one", "one_child", "One qualifying child"),
    "2": ("2", "two", "two_children", "Two qualifying children"),
    "3plus": ("3plus", "3+", "three_or_more_qualifying_children", "Three or more"),
}
#: The Table 2.5 record set of each mask, and the Historic Table 2 measure
#: prefix: the two other ways a row names its child count.
_RECORD_SET = {
    "0": "no_qualifying_children",
    "1": "one_qualifying_child",
    "2": "two_qualifying_children",
    "3plus": "three_or_more_qualifying_children",
}
_MEASURE_PREFIX = {
    "0": "eitc_no_children_",
    "1": "eitc_one_child_",
    "2": "eitc_two_children_",
    "3plus": "eitc_three_or_more_children_",
}
_EITC_RETURNS = "individual_income_tax_returns_with_earned_income_credit"

#: A column: variable, mode, child mask, itemized only, returns with the
#: credit only, state and period.
_COLUMN = st.tuples(
    st.sampled_from(("eitc", "adjusted_gross_income")),
    st.sampled_from(("sum", "indicator_sum")),
    st.sampled_from(("", "0", "1", "2", "3plus")),
    st.booleans(),
    st.booleans(),
    st.sampled_from(("", "06")),
    st.sampled_from((2023, 2024)),
)
#: How a row writes its column: the spelling and route of its child count,
#: a universe name that the slice does not apply, and its table.
_SPELLING = st.tuples(
    st.integers(0, 11),
    st.sampled_from(("all_returns", "returns_excluding_dependents")),
    st.sampled_from(("table_1_1", "table_4_3", "table_2_5", "historic_table_2")),
)


def _soi(
    name: str,
    *,
    value: float = 1.0,
    table: str = "table_1_1",
    universe: str = "all_returns",
    variable: str = "adjusted_gross_income",
    mode: str = "sum",
    domain: str = "all_individual_income_tax_returns",
    state: str = "",
    period: int = 2024,
    metadata: dict[str, str] | None = None,
) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="tax_unit",
        value=value,
        measure=name,
        period=period,
        source="IRS SOI",
        family="irs_soi",
        metadata={
            "materializer": "irs_soi_slice",
            "variable": variable,
            "source_variable": variable,
            "source_measure_id": "amount",
            "measure_mode": mode,
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "filing_status": "All",
            "soi_return_universe": universe,
            "ledger_domain": domain,
            "ledger_geography_level": "state" if state else "country",
            **({"state_fips": state} if state else {}),
            "ledger_layout_record_set_id": f"irs_soi.ty2023.{table}.all",
            "ledger_source_record_id": f"irs_soi.ty2023.{table}.{name}",
            **(metadata or {}),
        },
    )


def _row(column: tuple, spelling: tuple) -> TargetSpec:
    variable, mode, child, itemized, eitc_returns, state, period = column
    index, universe, table = spelling
    metadata: dict[str, str] = {}
    if itemized:
        metadata["itemized_only"] = "true"
    if child:
        route = index % 3
        if route == 0:
            metadata["ledger_filter_eitc_child_count"] = _CHILD_SPELLINGS[child][
                index % 4
            ]
        elif route == 1:
            metadata["ledger_layout_record_set_id"] = (
                f"irs_soi.ty2023.table_2_5.eitc_by_agi_children.{_RECORD_SET[child]}"
            )
        else:
            metadata["source_measure_id"] = f"{_MEASURE_PREFIX[child]}amount"
    elif index % 3 == 0:
        metadata["ledger_filter_eitc_child_count"] = _EVERY_GROUP[index % 4]
    # A row that measures the credit over the returns with the credit says
    # nothing more; for that row the domain is a spelling.
    returns_with_credit = eitc_returns or (variable == "eitc" and index % 2 == 1)
    return _soi(
        f"row{index}",
        table=table,
        universe=universe,
        variable=variable,
        mode=mode,
        domain=_EITC_RETURNS
        if returns_with_credit
        else "all_individual_income_tax_returns",
        state=state,
        period=period,
        metadata=metadata,
    )


def _column(column: tuple) -> tuple:
    """A column as the slice builds it: the credit implies its own domain."""

    variable, mode, child, itemized, eitc_returns, state, period = column
    return (
        variable,
        mode,
        child,
        itemized,
        eitc_returns and variable != "eitc",
        state,
        period,
    )


@settings(max_examples=300, deadline=None)
@given(
    first=_COLUMN,
    other=_COLUMN,
    same=st.booleans(),
    spellings=st.tuples(_SPELLING, _SPELLING),
)
# Table 4.3 over the returns excluding dependents and Table 1.1 over all
# returns bind one column (fix 1).
@example(
    first=("adjusted_gross_income", "sum", "", False, False, "", 2024),
    other=("adjusted_gross_income", "sum", "", False, False, "", 2024),
    same=True,
    spellings=(
        (0, "returns_excluding_dependents", "table_4_3"),
        (0, "all_returns", "table_1_1"),
    ),
)
# The count of returns with three or more children of the Historic Table 2
# US spreadsheet and the Table 2.5 cell are one column (fix 3).
@example(
    first=("eitc", "indicator_sum", "3plus", False, False, "", 2024),
    other=("eitc", "indicator_sum", "3plus", False, False, "", 2024),
    same=True,
    spellings=((2, "all_returns", "state_2023"), (1, "all_returns", "table_2_5")),
)
# The credit over the returns with it and over all returns is one column;
# income over the returns with the credit is not the income of all returns.
@example(
    first=("eitc", "sum", "", False, False, "", 2024),
    other=("eitc", "sum", "", False, False, "", 2024),
    same=True,
    spellings=((1, "all_returns", "table_2_5"), (0, "all_returns", "historic_table_2")),
)
@example(
    first=("adjusted_gross_income", "sum", "", False, True, "", 2024),
    other=("adjusted_gross_income", "sum", "", False, False, "", 2024),
    same=False,
    spellings=((0, "all_returns", "table_2_5"), (0, "all_returns", "table_1_1")),
)
def test_two_rows_bind_one_column_when_the_slice_builds_one(
    first, other, same, spellings
) -> None:
    """Two rows bind one column exactly when the slice builds one: the same
    variable, mode and masks, at one place and period. The source, the table,
    a universe that the slice cannot apply, the spelling of a child count
    (and a filter that names every group, which restricts nothing) and a
    domain that the measured variable implies are not part of a column."""

    second = first if same else other
    left, right = _row(first, spellings[0]), _row(second, spellings[1])
    assert (us_target_quantity(left) == us_target_quantity(right)) == (
        _column(first) == _column(second)
    )


def test_each_spelling_of_a_child_count_selects_one_mask() -> None:
    for mask_id, spellings in _CHILD_SPELLINGS.items():
        assert {eitc_child_count_mask_id(spelling) for spelling in spellings} == {
            mask_id
        }


def test_a_target_of_no_materializer_here_has_no_column() -> None:
    spec = TargetSpec(
        name="jct.reform",
        entity="tax_unit",
        value=1.0,
        measure="jct.reform",
        source="JCT",
        metadata={"target_role": "tax_expenditure"},
    )
    assert us_target_quantity(spec) is None


#: A national row of the national pass: its column (0 to 2), table, the
#: variable of its column, its value, and whether a pair names it as its
#: control.
_NATIONAL = st.lists(
    st.tuples(
        st.integers(0, 2),
        st.sampled_from(("table_1_1", "table_4_3", "table_2_5", "state_2023")),
        st.sampled_from((1.0, 2.0)),
        st.booleans(),
    ),
    max_size=8,
)
_VARIABLES = ("adjusted_gross_income", "eitc", "eitc")
_CHILDREN = ("", "", "3plus")
_PASS = "newer_national_soi_control_vs_historic_table_2_states"


def _national(rows) -> list[TargetSpec]:
    specs = []
    for index, (column, table, value, control) in enumerate(rows):
        metadata = (
            {"ledger_filter_eitc_child_count": _CHILDREN[column]}
            if _CHILDREN[column]
            else {}
        )
        specs.append(
            _soi(
                f"national{index}",
                value=value,
                table=table,
                universe=(
                    "returns_excluding_dependents"
                    if table == "table_4_3"
                    else "all_returns"
                ),
                variable=_VARIABLES[column],
                mode="indicator_sum" if column == 2 else "sum",
                metadata={
                    **metadata,
                    "ledger_layout_record_set_id": f"irs_soi.ty2023.{table}.all",
                },
            )
        )
        if control:
            # A state row that names it as the control of its pair.
            specs.append(
                _soi(
                    f"state{index}",
                    value=value / 10,
                    table="historic_table_2",
                    state="06",
                    variable=_VARIABLES[column],
                    metadata={
                        "cross_grain_control": f"{_PASS}:measure{column}",
                        "cross_grain_parent": f"national{index}",
                    },
                )
            )
    return specs


@settings(max_examples=300, deadline=None)
@given(rows=_NATIONAL)
# Fix 1: Table 4.3 beside Table 1.1 of the income of all returns.
@example(rows=[(0, "table_1_1", 1.0, False), (0, "table_4_3", 2.0, False)])
# A Table 4.3 row that a pair names as its control stays (the taxable
# interest rows), and the rule of one target refuses the two values later.
@example(rows=[(0, "table_1_1", 1.0, False), (0, "table_4_3", 2.0, True)])
# Fix 3: the Historic Table 2 US count of three or more children leaves
# beside the Table 2.5 cell; fix 4 leaves one value to the next rule.
@example(rows=[(2, "state_2023", 1.0, False), (2, "table_2_5", 2.0, False)])
@example(rows=[(1, "table_1_1", 2.0, False), (1, "table_2_5", 2.0, False)])
def test_one_national_row_holds_each_column(rows) -> None:
    """Of the national rows of one column that give two values, a row over a
    universe that the slice cannot apply leaves beside one that it applies
    (fix 1), and a row of the credit leaves beside the Table 2.5 row (fix
    3). A row that a pair names as its control stays. The rows that stay
    name those that left; a column of one value, and every other row, stay
    as they are."""

    specs = _national(rows)
    out = fiscal_targets._one_national_soi_row_per_quantity(
        TargetRegistry(specs, country="us")
    ).specs
    kept = {spec.name: spec for spec in out}
    assert [spec.name for spec in out] == [
        spec.name for spec in specs if spec.name in kept
    ]
    controls = {spec.metadata.get("cross_grain_parent") for spec in specs}
    by_column: dict[tuple, list[TargetSpec]] = {}
    for spec in specs:
        if spec.metadata["ledger_geography_level"] == "country":
            by_column.setdefault(us_target_quantity(spec), []).append(spec)
    for column in by_column.values():
        values = {spec.value for spec in column}
        applied = any(
            spec.metadata["soi_return_universe"] == "all_returns" for spec in column
        )
        table_2_5 = any(
            spec.metadata["ledger_layout_record_set_id"].startswith(
                "irs_soi.ty2023.table_2_5"
            )
            for spec in column
        )
        for spec in column:
            fix_1 = applied and spec.metadata["soi_return_universe"] != "all_returns"
            fix_3 = (
                table_2_5
                and spec.metadata["variable"] == "eitc"
                and not spec.metadata["ledger_layout_record_set_id"].startswith(
                    "irs_soi.ty2023.table_2_5"
                )
            )
            leaves = len(values) > 1 and spec.name not in controls and (fix_1 or fix_3)
            assert (spec.name not in kept) == leaves, spec.name
        gone = [spec for spec in column if spec.name not in kept]
        for spec in column:
            if spec.name in kept and gone:
                named = kept[spec.name].metadata[
                    fiscal_targets.SUPERSEDED_NATIONAL_ROWS_KEY
                ]
                assert all(
                    gone_spec.metadata["ledger_source_record_id"] in named
                    for gone_spec in gone
                )
    # Every state row stays.
    assert all(
        spec.name in kept
        for spec in specs
        if spec.metadata["ledger_geography_level"] == "state"
    )
