"""The UK local rules that read loss families and nest the national line.

``nation_nested_loss_family_sqrt_count`` is ``nation_grain_family_equal_sqrt_count``
with two declared changes: a national row of the SPI's families weighs in its
loss family, and a family's rows in the national and nation_region grains take
one budget. ``nation_nested_loss_family_sized_sqrt_count`` sizes each family's
share inside a grain by its row count. These are properties over generated UK
rows; the examples are the cases that motivated the rules. Every name, code
and value is made up for the test.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st

from microcosm.build.uk_runtime.loss_families import (
    UK_LOSS_FAMILIES,
    UK_LOSS_FAMILY_SIZE_POWER,
)
from microcosm.build.uk_runtime.target_weights import (
    NATION_REGION_GRAIN,
    NATIONAL_GRAIN,
    UK_LOCAL_LOSS_FAMILY_RULES,
    UK_LOCAL_LOSS_FAMILY_SOURCES,
    UK_LOCAL_NESTS,
    uk_local_loss_families,
    uk_target_loss_rows,
    uk_target_loss_weights_for_rows,
    uk_target_rows,
)

NESTED = "nation_nested_loss_family_sqrt_count"
SIZED = "nation_nested_loss_family_sized_sqrt_count"
EARLIER = "nation_grain_family_equal_sqrt_count"

_LOCAL = (
    ("households", "census_households"),
    ("age/0_10", "age_structure"),
    ("tenure/private_rent", "tenure"),
    ("rent/private_mean", "private_rent"),
)
#: UK-wide, two nations and an English region.
_GEOGRAPHIES = ("K02000001", "W92000004", "S92000003", "E12000008")
_UNDECLARED = ("ons_population", "obr", "hmrc_spi_region")


def _targets(family: str) -> list[str]:
    return [t for targets in UK_LOSS_FAMILIES[family].values() for t in targets]


@st.composite
def _surfaces(draw, *, plain: bool = False):
    """UK rows of both lines; ``plain``: no declared family, none in two grains."""

    families = _UNDECLARED if plain else (*_UNDECLARED, *sorted(UK_LOSS_FAMILIES))
    home = {family: draw(st.sampled_from(_GEOGRAPHIES)) for family in families}
    names, metadata, values, local = [], [], [], []
    for index in range(draw(st.integers(0, 12))):
        grain = draw(st.sampled_from(("constituency", "la")))
        metric, family = draw(st.sampled_from(_LOCAL))
        names.append(f"local/{index}")
        metadata.append(
            {
                "area_type": grain,
                "area_code": f"{'E14' if grain == 'constituency' else 'W06'}{index:06d}",
                "metric": metric,
                "family": family,
            }
        )
        values.append(draw(st.floats(0.0, 1e6, allow_nan=False)))
        local.append(True)
    for index in range(draw(st.integers(1, 16))):
        family = draw(st.sampled_from(families))
        target = (
            draw(st.sampled_from(_targets(family)))
            if family in UK_LOSS_FAMILIES
            else None
        )
        geography = home[family] if plain else draw(st.sampled_from(_GEOGRAPHIES))
        unit = draw(st.sampled_from(("count", "gbp")))
        value = draw(st.floats(0.0, 1e10, allow_nan=False))
        names.append(f"national/{index}")
        metadata.append(
            {
                "family": family,
                "ledger_geography_id": geography,
                "ledger_measure_unit": unit,
                **({"contract_target_id": target} if target else {}),
            }
        )
        values.append(value)
        local.append(False)
    return uk_target_rows(names, metadata, values, local=local)


def _uk_rows(*rows):
    """Rows of (name, family, contract target, geography, unit, value)."""

    return uk_target_rows(
        [row[0] for row in rows],
        [
            {
                "family": family,
                "ledger_geography_id": geography,
                "ledger_measure_unit": unit,
                **({"contract_target_id": target} if target else {}),
            }
            for _, family, target, geography, unit, _ in rows
        ],
        [row[5] for row in rows],
        local=[False] * len(rows),
    )


# The SPI's employment and property sources at UK level, and Scotland's two
# property rows: the property rows of both families form one loss family, in
# the national grain that holds most of them.
_SPI_EXAMPLE = _uk_rows(
    (
        "emp.amount",
        "hmrc_spi",
        "hmrc.spi.employment_income.amount_by_total_income_band",
        "K02000001",
        "gbp",
        5e11,
    ),
    (
        "emp.count",
        "hmrc_spi",
        "hmrc.spi.employment_income.count_by_total_income_band",
        "K02000001",
        "count",
        3e7,
    ),
    (
        "prop.amount",
        "hmrc_spi",
        "hmrc.spi.property_income.amount_by_total_income_band",
        "K02000001",
        "gbp",
        3e10,
    ),
    (
        "prop.count.1",
        "hmrc_spi",
        "hmrc.spi.property_income.count_by_total_income_band",
        "K02000001",
        "count",
        2e6,
    ),
    (
        "prop.count.2",
        "hmrc_spi",
        "hmrc.spi.property_income.count_by_total_income_band",
        "K02000001",
        "count",
        1e6,
    ),
    (
        "scot.taxpayers",
        "hmrc_spi_scotland_property",
        "hmrc.spi_scotland_property.taxpayers",
        "S92000003",
        "count",
        2e5,
    ),
    (
        "scot.amount",
        "hmrc_spi_scotland_property",
        "hmrc.spi_scotland_property.amount",
        "S92000003",
        "gbp",
        2e9,
    ),
    ("pop.uk", "ons_population", None, "K02000001", "count", 69e6),
)
# A family with one UK row and two nation rows takes one budget, in the
# nation_region grain that holds most of its rows.
_NATION_EXAMPLE = _uk_rows(
    ("pop.uk", "ons_population", None, "K02000001", "count", 69e6),
    ("pop.wales", "ons_population", None, "W92000004", "count", 3e6),
    ("pop.scotland", "ons_population", None, "S92000003", "count", 5e6),
    ("obr.uk", "obr", None, "K02000001", "gbp", 1e11),
)


def test_the_nested_rules_are_the_loss_family_rules() -> None:
    assert UK_LOCAL_LOSS_FAMILY_RULES == {NESTED, SIZED}
    assert UK_LOCAL_NESTS == ((NATIONAL_GRAIN, NATION_REGION_GRAIN),)
    # The SPI's split is read locally; Universal Credit's stays national.
    assert UK_LOCAL_LOSS_FAMILY_SOURCES == ("hmrc_spi", "hmrc_spi_scotland_property")
    assert set(UK_LOCAL_LOSS_FAMILY_SOURCES) < set(UK_LOSS_FAMILIES)


def test_a_universal_credit_row_keeps_its_register_family_locally() -> None:
    target = next(iter(UK_LOSS_FAMILIES["dwp_universal_credit"].values()))[0]
    rows = _uk_rows(
        ("uc", "dwp_universal_credit", target, "K02000001", "count", 1e6),
        ("pop.uk", "ons_population", None, "K02000001", "count", 69e6),
    )
    assert uk_target_loss_rows(rows, rule=NESTED).families == (
        "dwp_universal_credit",
        "ons_population",
    )


@given(_surfaces())
@example(_SPI_EXAMPLE)
@example(_NATION_EXAMPLE)
def test_national_rows_weigh_in_their_loss_families_with_one_budget(rows) -> None:
    nested = uk_target_loss_rows(rows, rule=NESTED)
    earlier = uk_target_loss_rows(rows, rule=EARLIER)
    national = [i for i, is_local in enumerate(rows.local) if not is_local]
    declared = uk_local_loss_families(
        [rows.family[i] for i in national], [rows.contract_target[i] for i in national]
    )
    for i, is_local in enumerate(rows.local):
        if is_local:
            # A local row keeps its census family and its grain.
            assert nested.families[i] == earlier.families[i] == rows.family[i]
            assert nested.levels[i] == earlier.levels[i]
    for i, label in zip(national, declared, strict=True):
        assert nested.families[i] == label
    # Each family of the national line takes one level: the grain that holds
    # most of its rows, the national grain on a tie.
    line = {NATIONAL_GRAIN, NATION_REGION_GRAIN}
    for family in {nested.families[i] for i in national}:
        rows_of = [i for i in national if nested.families[i] == family]
        assert {nested.levels[i] for i in rows_of} <= line
        assert len({nested.levels[i] for i in rows_of}) == 1
        held = Counter(earlier.levels[i] for i in rows_of)
        level = nested.levels[rows_of[0]]
        assert held[level] == max(held.values())
        if held[NATIONAL_GRAIN] == held[NATION_REGION_GRAIN]:
            assert level == NATIONAL_GRAIN
    weights = uk_target_loss_weights_for_rows(rows, rule=NESTED)
    assert abs(weights.sum() - 1.0) < 1e-12
    levels = np.asarray(nested.levels, dtype=object)
    for level in set(nested.levels):
        assert abs(weights[levels == level].sum() - 1 / len(set(nested.levels))) < 1e-12


@given(_surfaces(plain=True))
def test_without_a_declared_family_or_a_split_one_the_rule_is_the_earlier_one(
    rows,
) -> None:
    # Nothing to declare and nothing to nest: the same vector, bit for bit.
    assert (
        uk_target_loss_weights_for_rows(rows, rule=NESTED).tobytes()
        == uk_target_loss_weights_for_rows(rows, rule=EARLIER).tobytes()
    )


@given(_surfaces())
@example(_SPI_EXAMPLE)
@example(_NATION_EXAMPLE)
def test_the_sized_rule_sizes_each_family_by_its_rows_in_the_same_cells(
    rows,
) -> None:
    nested = uk_target_loss_rows(rows, rule=NESTED)
    sized = uk_target_loss_rows(rows, rule=SIZED)
    # The same levels, families and bases: only the family budgets move.
    assert (sized.levels, sized.families, sized.bases) == (
        nested.levels,
        nested.families,
        nested.bases,
    )
    nested_weights = uk_target_loss_weights_for_rows(rows, rule=NESTED)
    sized_weights = uk_target_loss_weights_for_rows(rows, rule=SIZED)
    levels = np.asarray(nested.levels, dtype=object)
    families = np.asarray(nested.families, dtype=object)
    for level in set(nested.levels):
        in_level = levels == level
        # Each grain keeps its equal share.
        assert abs(sized_weights[in_level].sum() - 1 / len(set(nested.levels))) < 1e-12
        cells = Counter(families[in_level])
        total = sum(n**UK_LOSS_FAMILY_SIZE_POWER for n in cells.values())
        for family, n in cells.items():
            cell = in_level & (families == family)
            share = sized_weights[cell].sum() * len(set(nested.levels))
            assert abs(share - n**UK_LOSS_FAMILY_SIZE_POWER / total) < 1e-12
            # Inside the cell the rows split as they do under the nested rule.
            np.testing.assert_allclose(
                sized_weights[cell] / sized_weights[cell].sum(),
                nested_weights[cell] / nested_weights[cell].sum(),
                rtol=1e-12,
                atol=0,
            )


def test_the_spi_example_weighs_each_source_once() -> None:
    nested = uk_target_loss_rows(_SPI_EXAMPLE, rule=NESTED)
    assert list(nested.families) == [
        "hmrc_spi_employment_income",
        "hmrc_spi_employment_income",
        *["hmrc_spi_property_income"] * 5,
        "ons_population",
    ]
    # Three property rows at UK level outnumber Scotland's two.
    assert set(nested.levels) == {NATIONAL_GRAIN}
    weights = uk_target_loss_weights_for_rows(_SPI_EXAMPLE, rule=NESTED)
    families = np.asarray(nested.families, dtype=object)
    for family in set(nested.families):
        assert abs(weights[families == family].sum() - 1 / 3) < 1e-12


def test_the_nation_example_gives_the_family_one_budget() -> None:
    nested = uk_target_loss_rows(_NATION_EXAMPLE, rule=NESTED)
    earlier = uk_target_loss_rows(_NATION_EXAMPLE, rule=EARLIER)
    assert earlier.levels == (
        NATIONAL_GRAIN,
        *[NATION_REGION_GRAIN] * 2,
        NATIONAL_GRAIN,
    )
    assert nested.levels == (*[NATION_REGION_GRAIN] * 3, NATIONAL_GRAIN)
    weights = uk_target_loss_weights_for_rows(_NATION_EXAMPLE, rule=NESTED)
    # Two levels of one half each: the population rows share theirs.
    assert abs(weights[:3].sum() - 0.5) < 1e-12
    assert abs(weights[3] - 0.5) < 1e-12
