"""The US side of the invariant check: the column, the levels and the
declared relations.

The compile of US targets ends with the shared invariant check
(:mod:`microcosm.build.target_invariants`, review of microcosm#1791, step 5).
The US passes what only it knows: the column of a target
(``us_target_quantity``), the level of a target and the relations that
``us/cross_grain_declarations.json`` declares. These tests read the packaged
declarations.
"""

from __future__ import annotations

import pytest

from microcosm.build.cross_grain import PARENT_KEY
from microcosm.build.target_adjustments import Rescale, adjust
from microcosm.build.target_invariants import BLOCK, LEVELS, TargetInvariantError
from microcosm.build.us_runtime import cross_grain_declarations as declarations
from microcosm.build.us_runtime.fiscal_targets import (
    require_us_target_invariants,
    us_level_relation,
)
from microcosm.calibrate import TargetSpec

_HT2_STATE = "irs_soi.ty2023.historic_table_2.state_broad.la"
_HT2_US = "irs_soi.ty2023.historic_table_2.us"
_HT2_EITC = "irs_soi.ty2023.historic_table_2.state_eitc.pa"
_TABLE_1_1 = "irs_soi.ty2023.table_1_1"
_TABLE_2_5 = "irs_soi.ty2023.table_2_5.eitc_by_agi_children"


def _row(
    name: str,
    family: str,
    role: str,
    level: str,
    *,
    record_set: str = "",
    measure: str = "",
    variable: str = "a_variable",
) -> TargetSpec:
    """A target of a variable column at a level, as the compile reads it."""

    metadata = {
        "target_role": role,
        "ledger_geography_level": level,
        "materializer": "policyengine_variable",
        "base_variable": variable,
        "measure_mode": "sum",
    }
    if level == "state":
        metadata["state_fips"] = "06"
    if record_set:
        metadata["ledger_layout_record_set_id"] = record_set
    if measure:
        metadata["source_measure_id"] = measure
    return TargetSpec(
        name=name,
        entity="household",
        value=1.0,
        measure=name,
        period=2024,
        source="A publisher",
        family=family,
        metadata=metadata,
    )


_SOI = "soi_fiscal_distribution"


@pytest.mark.parametrize(
    ("lower", "higher", "tie"),
    [
        # Cells of one publication, of one role at both levels.
        pytest.param(
            ("usda_snap", "snap_total", "", ""),
            ("usda_snap", "snap_total", "", ""),
            "subset: usda_snap.snap_total@state / usda_snap.snap_total@country",
            id="one role",
        ),
        # The SSI payments of the states under the US SSI total: two roles.
        pytest.param(
            ("ssa", "ssi_state_payments", "", ""),
            ("ssa", "ssi_total", "", ""),
            "subset: ssa.ssi_state_payments@state / ssa.ssi_total@country",
            id="two roles",
        ),
        # Historic Table 2 states under the US row of their own file.
        pytest.param(
            ("irs_soi", _SOI, _HT2_STATE, "qualified_dividends_amount"),
            ("irs_soi", _SOI, _HT2_US, "qualified_dividends_amount"),
            "historic_table_2_states_under_their_us_row",
            id="own file",
        ),
        # Under a row of another table they need a pair of the national pass.
        pytest.param(
            ("irs_soi", _SOI, _HT2_STATE, "adjusted_gross_income"),
            ("irs_soi", _SOI, _TABLE_1_1, "adjusted_gross_income"),
            None,
            id="another table",
        ),
        # The state rows of the credit by number of children: a known gap
        # of its measures, until their US totals are ruled.
        pytest.param(
            ("irs_soi", _SOI, _HT2_EITC, "eitc_one_child_amount"),
            ("irs_soi", _SOI, _TABLE_2_5, "eitc_amount"),
            "state_eitc_rows_by_qualifying_children",
            id="gap of measures",
        ),
        pytest.param(
            ("irs_soi", _SOI, _HT2_EITC, "eitc_amount"),
            ("irs_soi", _SOI, _TABLE_2_5, "eitc_amount"),
            None,
            id="measure outside the gap",
        ),
        # The state age rows: a known gap of a role.
        pytest.param(
            ("census_population", "population_age", "", "population"),
            ("census_population", "population_age", "", "population"),
            "state_age_rows_and_national_age_rows",
            id="gap of a role",
        ),
        # A local route says that no row above binds, so it ties no row that
        # has one.
        pytest.param(
            ("ssa", "ssi_recipients", "", ""),
            ("ssa", "ssa_ssi_age_band_recipients", "", ""),
            None,
            id="local route",
        ),
    ],
)
def test_a_declared_relation_ties_a_row_to_the_level_above(lower, higher, tie) -> None:
    declared = declarations.load_us_cross_grain_declarations()
    family, role, record_set, measure = lower
    row = _row("state", family, role, "state", record_set=record_set, measure=measure)
    family, role, record_set, measure = higher
    above = _row("us", family, role, "country", record_set=record_set, measure=measure)
    assert us_level_relation(row, [above], declared) == tie


def test_the_compile_refuses_a_row_that_nothing_ties_to_the_level_above() -> None:
    """I2: a state row of a column that a country row binds, with no control
    and no declared relation, refuses the compile. A control or a declared
    relation ties it."""

    country = _row("us", "a_publisher", "a_total", "country")
    state = _row("state", "a_publisher", "a_total", "state")
    with pytest.raises(
        TargetInvariantError, match=r"I2 levels: 1 \(state, us: "
    ) as raised:
        require_us_target_invariants([country, state])
    assert [violation.invariant for violation in raised.value.violations] == [LEVELS]
    require_us_target_invariants(
        [country, adjust(state, Rescale("a_bridge", 1.5, "us"))]
    )
    require_us_target_invariants(
        [
            _row("us", "usda_snap", "snap_total", "country"),
            _row("state", "usda_snap", "snap_total", "state"),
        ]
    )


@pytest.mark.parametrize(
    ("family", "lower_metadata", "place"),
    [
        pytest.param(
            "irs_soi",
            {"ledger_geography_level": "congressional_district"},
            "congressional_district_geoid",
            id="soi-district",
        ),
        pytest.param(
            "irs_soi",
            {"ledger_geography_level": "county"},
            "county_fips",
            id="soi-county",
        ),
        pytest.param(
            "acs_households",
            {"geography_level": "county"},
            "county_fips",
            id="acs-households",
        ),
        pytest.param(
            "census_population",
            {"geography_level": "county", "target_role": "population_total"},
            "county_fips",
            id="population",
        ),
    ],
)
def test_the_compile_refuses_a_nested_block_that_does_not_add_up(
    family, lower_metadata, place
) -> None:
    """I2 blocks: the rows that name one state row as their parent add up to
    it, for each kind of block that the US passes make. Each lower row has its
    own place and took its parent as its control, as the operator gives it,
    so only its block can refuse it. The example is the one of the review of
    microcosm#2014: a state households row of 100 with county rows of 60 and
    80, which the check took before it read the households blocks."""

    def row(name: str, value: float, metadata: dict) -> TargetSpec:
        return TargetSpec(
            name=name,
            entity="household",
            value=value,
            measure=name,
            period=2024,
            source="A publisher",
            family=family,
            metadata={"state_fips": "06", **metadata},
        )

    def block(*values: float) -> list[TargetSpec]:
        return [
            row("state", 100.0, {"geography_level": "state"}),
            *(
                adjust(
                    row(
                        f"lower_{n}",
                        value,
                        {**lower_metadata, place: f"06{n:03d}", PARENT_KEY: "state"},
                    ),
                    Rescale("a_bridge", 1.0, "state"),
                )
                for n, value in enumerate(values)
            ),
        ]

    with pytest.raises(TargetInvariantError, match=r"I2 block: 1 \(") as raised:
        require_us_target_invariants(block(60.0, 80.0))
    assert [violation.invariant for violation in raised.value.violations] == [BLOCK]
    require_us_target_invariants(block(40.0, 60.0))


@pytest.mark.parametrize(
    ("level", "measure", "members", "allowed"),
    [
        ("state", "return_count", "both", True),
        ("state", "adjusted_gross_income", "both", True),
        ("state", "return_count", "", False),
        ("state", "return_count", "lower", False),
        ("state", "return_count", "upper", False),
        ("state", "wages", "both", False),
        ("congressional_district", "return_count", "both", False),
    ],
)
def test_agi_partition_relation_is_only_for_members(level, measure, members, allowed):
    from dataclasses import replace

    def row(grain, partition, side):
        spec = _row(grain, "irs_soi", _SOI, grain, measure=measure)
        metadata = dict(spec.metadata)
        if grain == "congressional_district":
            metadata["congressional_district_geoid"] = "0601"
        metadata["agi_lower_bound"] = "100000"
        metadata["agi_upper_bound"] = "200000"
        if members in (side, "both"):
            metadata["cross_grain_control"] = f"{partition}#0"
        return replace(spec, metadata=metadata)

    country = row("country", declarations.NATIONAL_AGI_CLASSES, "upper")
    lower = row(level, declarations.STATE_AGI_BANDS, "lower")
    if allowed:
        require_us_target_invariants([country, lower])
    else:
        with pytest.raises(TargetInvariantError, match="I2 levels"):
            require_us_target_invariants([country, lower])
