"""The comparison of two compiled target registries (microcosm#1760).

One property holds the rule with made-up sources: a registry is changed
target by target (kept, revalued, relabelled to another period, relabelled
and revalued, dropped) and new targets are added; the comparison finds
exactly those classes, each target falls in one class, and for each group the
targets before, less the ones gone, plus the new ones, are the targets after.
"""

from __future__ import annotations

from collections import Counter

from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.registry_comparison import (
    CLASSES,
    compare_registries,
    comparison_markdown,
    period_free_record_set,
)

_SOURCES = ("publisher_a.table_1", "publisher_b.state_table")
_LEVELS = ("country", "state")
_VALUES = (0.0, 1.0, 2.5, -4.0, 1e9)


def _record(index: int, source: str, level: str, year: int, value: float) -> dict:
    publisher, table = source.split(".")
    record_set = f"{publisher}.ty{year}.{table}"
    return {
        "name": f"{record_set}.{level}.target_{index}",
        "value": value,
        "family": publisher,
        "entity": "household",
        "metadata": {
            "ledger_layout_record_set_spec_id": f"{source}.v1",
            "ledger_layout_record_set_id": record_set,
            "ledger_geography_level": level,
            "ledger_geography_id": f"area_{index}",
            "ledger_layout_measure_id": f"measure_{index}",
        },
    }


@st.composite
def _registries(draw):
    """A registry, a changed copy of it, and the class of each change."""

    before, after, expected = [], [], Counter()
    for index in range(draw(st.integers(0, 12))):
        source = draw(st.sampled_from(_SOURCES))
        level = draw(st.sampled_from(_LEVELS))
        year = draw(st.sampled_from((2022, 2023)))
        value = draw(st.sampled_from(_VALUES))
        change = draw(st.sampled_from(CLASSES[:-2] + ("gone",)))
        before.append(_record(index, source, level, year, value))
        expected[change] += 1
        later_year = year + 2 if change.startswith("renamed") else year
        later_value = value + 1.0 if change.endswith("changed") else value
        if change != "gone":
            after.append(_record(index, source, level, later_year, later_value))
    for index in range(100, 100 + draw(st.integers(0, 4))):
        after.append(_record(index, _SOURCES[0], "state", 2024, 3.0))
        expected["new"] += 1
    return before, after, expected


@settings(max_examples=300, deadline=None)
@given(registries=_registries())
def test_each_target_falls_in_one_class_and_each_group_adds_up(registries) -> None:
    before, after, expected = registries
    report = compare_registries(before, after)

    totals = report["totals"]
    assert {kind: totals[kind] for kind in CLASSES} == {
        kind: expected[kind] for kind in CLASSES
    }
    assert (totals["before"], totals["after"]) == (len(before), len(after))
    for group in report["groups"]:
        kept = sum(group[kind] for kind in ("same", "changed", "renamed"))
        kept += group["renamed_changed"]
        assert kept + group["gone"] == group["before"]
        assert kept + group["new"] == group["after"]
    itself = compare_registries(before, before)["totals"]
    assert itself["same"] == len(before)
    assert all(itself[kind] == 0 for kind in CLASSES if kind != "same")


def test_a_fiscal_year_relabel_with_the_same_value_is_a_rename() -> None:
    """The cy2024 to fy2024 relabel of the JCT tax expenditures (#1760)."""

    def jct(period: str) -> dict:
        return {
            "name": f"jct.{period}.tax_expenditures.mortgage_interest",
            "value": 24.1e9,
            "family": "jct",
            "entity": "tax_unit",
            "metadata": {
                "ledger_layout_record_set_spec_id": "jct.tax_expenditures.v1",
                "ledger_layout_record_set_id": f"jct.{period}.tax_expenditures",
                "ledger_geography_level": "country",
                "ledger_geography_id": "0100000US",
                "ledger_layout_measure_id": "mortgage_interest",
            },
        }

    assert period_free_record_set("jct.cy2024.tax_expenditures") == (
        "jct.tax_expenditures"
    )
    report = compare_registries([jct("cy2024")], [jct("fy2024")])
    assert report["totals"]["renamed"] == 1
    (group,) = report["groups"]
    assert group["examples"] == {
        "renamed": ["jct.fy2024.tax_expenditures.mortgage_interest"]
    }


def test_a_target_with_no_ledger_fact_is_keyed_by_its_family_and_name() -> None:
    derived = {
        "name": "derived_total",
        "value": 5.0,
        "family": "derived",
        "metadata": {},
    }
    report = compare_registries([derived], [{**derived, "value": 6.0}])
    (group,) = report["groups"]
    assert (group["source"], group["level"], group["changed"]) == (
        "family:derived",
        "unspecified",
        1,
    )
    assert (group["ratio_min"], group["ratio_max"]) == (1.2, 1.2)
    assert "`family:derived` | unspecified | 1 | 1 | 0 | 1 | 1.2 |" in (
        comparison_markdown(report)
    )
