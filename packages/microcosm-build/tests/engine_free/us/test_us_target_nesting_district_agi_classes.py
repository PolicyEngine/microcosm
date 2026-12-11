"""The district file's AGI classes nest in their states' bands (microcosm#1731).

The compile binds the IRS SOI congressional-district file's AGI classes from
the $100,000 floor of the state bands up, for all filing statuses
(``fiscal_targets._soi_district_agi_class_status``): below the floor a count of
tax units is not a count of returns, the reason of the floor
(microcosm#1644). In the one call over the SOI levels
(``target_nesting.nest_soi_levels``), a district row of a class keeps its share
of its state: its parent is the state's Historic Table 2 band of the class, at
the value that the partition of the state's all-returns row leaves it, in a
second call of the operator. The district file's top class ($500,000 or more)
has no band of its own, since Historic Table 2 splits it at $1,000,000: its
control is the sum of the two bands that make it up, and its rows name both in
``cross_grain_parents``. These small cases pin that rule.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from microcosm.build.cross_grain import FACTOR_KEY, PARENT_KEY, VALUE_BEFORE_KEY
from microcosm.build.us_runtime import fiscal_targets, target_nesting
from microcosm.build.us_runtime.cross_grain_declarations import STATE_AGI_BANDS
from microcosm.build.us_runtime.ledger_filter_rules import soi_concept_identity
from microcosm.build.us_runtime.target_nesting import (
    PARENTS_KEY,
    StatePartition,
    parents_of,
)
from microcosm.calibrate import TargetSpec
from test_support.microcosm_build.us_fiscal_targets import (
    _dynamic_ledger_fact,
    soi_record_set_spec_id,
)

AGI = "us:statutes/26/62#adjusted_gross_income"
_BROAD = soi_record_set_spec_id("irs_soi.ty2023.historic_table_2.state_broad.ca")
_BANDS = soi_record_set_spec_id("irs_soi.ty2023.historic_table_2.state_agi.ca")
_CD_FILE = "irs_soi.congressional_district_2023.all_returns.v1"
_CD_CLASSES = "irs_soi.congressional_district_2023.agi_classes.v1"
INF = math.inf
#: The Historic Table 2 bands of a state: the four from the floor up bind,
#: the six below it enter the partition's denominator only.
BINDING_BANDS = (
    (100_000.0, 200_000.0),
    (200_000.0, 500_000.0),
    (500_000.0, 1_000_000.0),
    (1_000_000.0, INF),
)
BELOW_FLOOR = (
    (-INF, 1.0),
    (1.0, 10_000.0),
    (10_000.0, 25_000.0),
    (25_000.0, 50_000.0),
    (50_000.0, 75_000.0),
    (75_000.0, 100_000.0),
)
#: The district file's classes from the floor up.
CLASSES = ((100_000.0, 200_000.0), (200_000.0, 500_000.0), (500_000.0, INF))
DISTRICTS = ("01", "02")


def _bound(value: float) -> str:
    return repr(float(value))


def _spec(name, value, *, level, record_set, state, lower=-INF, upper=INF, **extra):
    metadata = {
        "ledger_geography_level": level,
        "ledger_layout_record_set_spec_id": record_set,
        "source_measure_id": "return_count",
        "variable": "count",
        "source_variable": "count",
        "measure_mode": "sum",
        "agi_lower_bound": _bound(lower),
        "agi_upper_bound": _bound(upper),
        "filing_status": "All",
        "state_fips": state,
        "source_period": "2023",
        **extra,
    }
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        source="property",
        family="irs_soi",
        metadata=metadata,
    )


def _band_name(state: str, lower: float, upper: float) -> str:
    return f"ht2.{state}.band_{lower:g}_{upper:g}.return_count"


def _state(state: str, *, bands: dict, classes: dict, omit_band=None):
    """One state's specs and its partition: the all-returns row, the bands from
    the floor up, the two districts' all-returns rows and their class rows.

    ``bands`` maps each binding band to its value, and the bands below the
    floor take 100 each; the all-returns row is their sum, so the partition
    leaves each band at its value. ``classes`` maps each class to its two
    districts' values. ``omit_band`` leaves one band out of the specs and of
    the partition.
    """

    below = {interval: 100.0 for interval in BELOW_FLOOR}
    total = math.fsum([*bands.values(), *below.values()])
    specs = [
        _spec(
            f"ht2.{state}.all.return_count",
            total,
            level="state",
            record_set=_BROAD,
            state=state,
        )
    ]
    members = []
    for (lower, upper), value in bands.items():
        if (lower, upper) == omit_band:
            continue
        members.append(len(specs))
        specs.append(
            _spec(
                _band_name(state, lower, upper),
                value,
                level="state",
                record_set=_BANDS,
                state=state,
                lower=lower,
                upper=upper,
            )
        )
    others = tuple(
        (
            soi_concept_identity(
                _spec(
                    "other",
                    0.0,
                    level="state",
                    record_set=_BANDS,
                    state=state,
                    lower=lower,
                    upper=upper,
                )
            ),
            value,
        )
        for (lower, upper), value in below.items()
    )
    partition = StatePartition(
        partition_id=STATE_AGI_BANDS,
        parent=0,
        members=tuple(members),
        others=others,
    )
    for index, district in enumerate(DISTRICTS):
        geoid = f"{state}{district}"
        specs.append(
            _spec(
                f"cd.{geoid}.all.return_count",
                total * (0.6 if index == 0 else 0.4) / 1.01,
                level="congressional_district",
                record_set=_CD_FILE,
                state=state,
                congressional_district_geoid=geoid,
            )
        )
        for (lower, upper), values in classes.items():
            specs.append(
                _spec(
                    f"cd.{geoid}.class_{lower:g}_{upper:g}.return_count",
                    values[index],
                    level="congressional_district",
                    record_set=_CD_CLASSES,
                    state=state,
                    lower=lower,
                    upper=upper,
                    congressional_district_geoid=geoid,
                )
            )
    return specs, partition


def _crosswalk(states) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_geography_id": f"5001700US{state}{district}",
                "target_geography_id": f"5001900US{state}{district}",
            }
            for state in states
            for district in DISTRICTS
        ]
    )


def _nest(states: dict, *, factor_band: float | None = None):
    specs, partitions = [], []
    for state_specs, partition in states.values():
        offset = len(specs)
        specs.extend(state_specs)
        partitions.append(
            StatePartition(
                partition_id=partition.partition_id,
                parent=partition.parent + offset,
                members=tuple(member + offset for member in partition.members),
                others=partition.others,
            )
        )
    levels = target_nesting.nest_soi_levels(
        specs,
        crosswalk=_crosswalk(states),
        state_partitions=partitions,
        factor_band=factor_band,
    )
    return specs, levels


BANDS = {
    BINDING_BANDS[0]: 300.0,
    BINDING_BANDS[1]: 120.0,
    BINDING_BANDS[2]: 20.0,
    BINDING_BANDS[3]: 10.0,
}
#: Each class's two districts sum to 99% of its control.
CLASS_VALUES = {
    CLASSES[0]: (160.0, 137.0),
    CLASSES[1]: (70.0, 48.8),
    CLASSES[2]: (18.0, 11.7),
}


def _class_rows(specs) -> dict[str, TargetSpec]:
    return {
        spec.name: spec for spec in specs if spec is not None and ".class_" in spec.name
    }


def test_a_class_row_is_a_share_of_its_states_band() -> None:
    given, levels = _nest({"06": _state("06", bands=BANDS, classes=CLASS_VALUES)})
    before = {spec.name: spec for spec in given}
    rows = _class_rows(levels.specs)
    assert len(rows) == 6
    for lower, upper in CLASSES[:2]:
        children = [
            rows[f"cd.06{district}.class_{lower:g}_{upper:g}.return_count"]
            for district in DISTRICTS
        ]
        parent = _band_name("06", lower, upper)
        control = BANDS[(lower, upper)]
        assert {spec.metadata[PARENT_KEY] for spec in children} == {parent}
        assert all(PARENTS_KEY not in spec.metadata for spec in children)
        assert math.isclose(math.fsum(spec.value for spec in children), control)
        factor = control / math.fsum(before[spec.name].value for spec in children)
        for spec in children:
            assert math.isclose(float(spec.metadata[FACTOR_KEY]), factor)
            assert float(spec.metadata[VALUE_BEFORE_KEY]) == before[spec.name].value
            assert parents_of(spec) == (parent,)
    # The top class: the sum of the two bands that make it up, in band order.
    top = [
        rows[f"cd.06{district}.class_500000_inf.return_count"] for district in DISTRICTS
    ]
    parents = (
        _band_name("06", 500_000.0, 1_000_000.0),
        _band_name("06", 1_000_000.0, INF),
    )
    for spec in top:
        assert PARENT_KEY not in spec.metadata
        assert spec.metadata[PARENTS_KEY] == ",".join(parents)
        assert parents_of(spec) == parents
    assert math.isclose(math.fsum(spec.value for spec in top), 30.0)

    receipt = levels.district["agi_classes"]
    assert receipt["operator_pass"] == target_nesting.SOI_DISTRICT_AGI_CLASSES
    assert receipt["district_rows"] == 6
    assert [
        (entry["agi_lower_bound"], entry["agi_upper_bound"], len(entry["parents"]))
        for entry in receipt["classes"]
    ] == [
        ("100000.0", "200000.0", 1),
        ("200000.0", "500000.0", 1),
        ("500000.0", "inf", 2),
    ]
    assert receipt["bridge"]["unbound"] == []
    # The blocks add up to their parents, the top class to its two bands.
    surface = [spec for spec in levels.specs if spec is not None]
    blocks = {
        block["parent"]: block
        for block in target_nesting.district_block_closure(surface, rtol=1e-9)
    }
    assert all(block["ok"] for block in blocks.values())
    assert math.isclose(blocks[",".join(parents)]["parent_value"], 30.0)


def test_a_class_with_no_band_of_its_state_leaves() -> None:
    """Without the state's $1,000,000-or-more band, no bands make up the top
    class: its rows leave, and the receipt says why."""

    _given, levels = _nest(
        {
            "06": _state(
                "06", bands=BANDS, classes=CLASS_VALUES, omit_band=BINDING_BANDS[3]
            )
        }
    )
    rows = _class_rows(levels.specs)
    assert sorted(rows) == sorted(
        f"cd.06{district}.class_{lower:g}_{upper:g}.return_count"
        for district in DISTRICTS
        for lower, upper in CLASSES[:2]
    )
    assert levels.district["dropped"]["no_state_band:return_count"] == 2


def test_a_state_whose_class_factor_is_out_of_bound_leaves_its_class_rows() -> None:
    """Three states; one state's districts give half its band in the first
    class. Its factor, 2, is outside the bound around the median, so its rows
    of that class leave, and the receipt names it."""

    states = {
        state: _state(state, bands=BANDS, classes=CLASS_VALUES)
        for state in ("06", "12")
    }
    halved = dict(CLASS_VALUES)
    halved[CLASSES[0]] = (75.0, 75.0)
    states["36"] = _state("36", bands=BANDS, classes=halved)
    _given, levels = _nest(states, factor_band=1.25)
    rows = _class_rows(levels.specs)
    assert not [
        name for name in rows if name.startswith("cd.36") and "100000_200000" in name
    ]
    assert len(rows) == 3 * 6 - 2
    [unbound] = levels.district["agi_classes"]["bridge"]["unbound"]
    assert unbound["state_fips"] == "36"
    assert (unbound["agi_lower_bound"], unbound["agi_upper_bound"]) == (
        "100000.0",
        "200000.0",
    )
    assert math.isclose(unbound["factor"], 2.0)
    assert levels.district["dropped"]["agi_class_out_of_band:return_count"] == 2


def _period_spec(name, *, level, parents=None, source_period="2023"):
    metadata = {"ledger_geography_level": level, "source_period": source_period}
    if parents is not None:
        metadata[PARENTS_KEY] = ",".join(parents)
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=1.0,
        source="property",
        family="irs_soi",
        metadata=metadata,
    )


def test_a_row_of_two_parents_takes_their_one_period() -> None:
    parents = [
        _period_spec("band_a", level="state"),
        _period_spec("band_b", level="state"),
    ]
    child = _period_spec(
        "class", level="congressional_district", parents=("band_a", "band_b")
    )
    out = target_nesting.children_take_parent_periods(
        [*parents, child], level="congressional_district"
    )
    assert out[-1] is child

    split = [
        _period_spec("band_a", level="state"),
        _period_spec("band_b", level="state", source_period="2022"),
    ]
    with pytest.raises(ValueError, match="different periods"):
        target_nesting.children_take_parent_periods(
            [*split, child], level="congressional_district"
        )
    with pytest.raises(ValueError, match="which is not a target"):
        target_nesting.children_take_parent_periods(
            [parents[0], child], level="congressional_district"
        )


def _district_fact(lower, upper, *, measure="return_count", status="all", level=None):
    constraints = []
    if lower is not None:
        constraints.append({"variable": AGI, "operator": ">=", "value": lower})
    if upper is not None:
        constraints.append({"variable": AGI, "operator": "<", "value": upper})
    return _dynamic_ledger_fact(
        source_record_id=f"irs_soi.ty2023.congressional_district_2023.c.0601.{measure}",
        source_name="irs_soi",
        measure_id=measure,
        value=1.0,
        period_value=2023,
        geography_level=level or "congressional_district",
        geography_id="5001800US0601",
        dimensions={"filing_status": status},
        universe_constraints=constraints,
        layout_record_set_id="irs_soi.ty2023.congressional_district_2023.agi_classes",
    )


@pytest.mark.parametrize(
    ("fact", "measure", "status", "binds"),
    [
        (_district_fact(100_000, 200_000), "return_count", "binding", True),
        (
            _district_fact(500_000, None, measure="adjusted_gross_income"),
            "adjusted_gross_income",
            "binding",
            True,
        ),
        (_district_fact(75_000, 100_000), "return_count", "below_floor", False),
        (_district_fact(None, 1), "return_count", "below_floor", False),
        (
            _district_fact(100_000, 200_000, status="single"),
            "return_count",
            "binding",
            False,
        ),
        (_district_fact(None, None), "return_count", None, False),
        (
            _district_fact(100_000, 200_000, measure="taxable_interest_amount"),
            "taxable_interest_amount",
            None,
            False,
        ),
        (
            _district_fact(100_000, 200_000, level="state"),
            "return_count",
            None,
            False,
        ),
    ],
)
def test_the_compile_binds_the_district_classes_from_the_floor_up(
    fact, measure, status, binds
) -> None:
    assert fiscal_targets._soi_district_agi_class_status(fact, measure) == status
    assert fiscal_targets._is_soi_district_agi_class_fact(fact, measure) is binds
