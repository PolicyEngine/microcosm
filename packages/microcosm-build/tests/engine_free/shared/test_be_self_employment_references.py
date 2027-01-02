"""The reference rows of Belgium's self-employment step, and the facts behind them.

The generator writes 320 rows once the pinned feed holds ten more Chronicle packages:
306 that say who works and 14 classes of income. ``be_self_employment_facts`` makes up a
feed of the same shape with the published figures, typed there a second time.
``test_be_self_employment.py`` tests what the builder does with the rows.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import json
import re
import textwrap
from collections import Counter
from copy import deepcopy
from fractions import Fraction

import pytest

from microcosm.build.country_spec import _carried_value_keys
from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.transport.target_kernels import parse_reference_document
from test_support.microcosm_build.be_jobs_on import job_facts
from test_support.microcosm_build.be_self_employment_facts import (
    CLASSES,
    JOB_FACTORS,
    MAIN_WORK_FACTORS,
    REGION_FACTORS,
    SPLIT_JOB_FACTORS,
    by_age,
    household_facts,
    self_facts,
)
from test_support.microcosm_build.be_self_employment_on import (
    generated_rows,
    income_rows,
    is_work_row,
    turn_self_employment_on,
    work_rows,
)
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

REGIONS = ("be1", "be2", "be3")
WOMEN_AGES = ("25_29", "30_34", "35_39", "40_44", "45_49")
EGAPS, POPULATION = "eurostat.lfsa_egaps.cy2025", "eurostat.lfsa_pganws.cy2025"
BY_REGION = "eurostat.lfst_r_lfe2estat.cy2025"
HOMES = "eurostat.lfst_hhindws.cy2025.female"
STUDY = "fps_social_security.actuarial_study_2022.cy2019"
INASTI = "inasti.self_employed_income_classes.cy2022"


@pytest.fixture
def pooled(monkeypatch):
    """The 157 figures and 320 rows belong to the pooled rule."""
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)


def _generate(facts):
    return generator.self_employment_references(generator.Inventory(facts))


def _feed():
    return [*job_facts(), *self_facts(split=generator.SPLIT_MOTHERS)]


def _record_set(fact):
    return fact["layout"]["record_set_id"]


def _cell(facts, record_set, **pins):
    """The one fact of a record set with these pins, written without their prefix."""
    (fact,) = (
        fact
        for fact in facts
        if _record_set(fact) == record_set
        and all(
            pin
            in [
                member
                for name, member in fact["dimensions"].items()
                if name.rpartition(".")[2] == wanted
            ]
            for wanted, pin in pins.items()
        )
    )
    return fact


# ---------------------------------------------------------------------------
# The weights
# ---------------------------------------------------------------------------


def test_self_employment_factors_and_splits(pooled):
    """To six places, as worked out by hand from the published figures."""
    for group, sex in (("men", "male"), ("women", "female")):
        found = {
            region: round(float(generator.region_factor(region.upper(), sex)), 6)
            for region in REGIONS
        }
        assert found == REGION_FACTORS[group]
    factors = generator.women_group_factors()
    jobs = {group: round(float(job), 6) for group, (job, _) in factors.items()}
    assert jobs == JOB_FACTORS | {"other_mothers": 0.985089}
    main = {group: round(float(factor), 6) for group, (_, factor) in factors.items()}
    assert main == MAIN_WORK_FACTORS
    # The groups make up all women, so their factors average one, exactly.
    women = {"lone_mothers": 152_800, "women_without_children": 741_500}
    women["other_mothers"] = 1_901_500 - sum(women.values())
    for column in (0, 1):
        total = sum(women[group] * factors[group][column] for group in women)
        assert total == 1_901_500

    splits = {key: float(generator.class_split(*key)) for key in generator.SELF_CUTS}
    assert {key: round(share, 7) for key, share in splits.items()} == {
        ("main", "main_minimum_to_intermediate"): 0.7675766,
        ("side", "side_threshold_to_main_minimum"): 0.8190808,
        ("side", "main_minimum_to_intermediate"): 0.8563396,
    }


@pytest.mark.parametrize("key", generator.SELF_CUTS)
def test_a_split_class_keeps_the_studys_mean(key):
    """People spread evenly on each side of the cut have the study's relative mean."""
    cut, lower, upper = generator.SELF_CUTS[key]
    below = generator.class_split(*key)
    mean = below * cut / 2 + (1 - below) * (cut + 1) / 2
    figure = Fraction(generator.SELF_STUDY_MEANS[key[0], lower, upper])
    assert mean == (figure - int(lower)) / (int(upper) - int(lower))


def test_a_mean_outside_reach_cannot_be_split(monkeypatch):
    key = ("main", "14042", "60638")
    monkeypatch.setitem(generator.SELF_STUDY_MEANS, key, "14100")
    with pytest.raises(ValueError, match="can't be split"):
        generator.class_split("main", "main_minimum_to_intermediate")


def test_the_edges_are_inastis_times_its_coefficient():
    found = {
        activity: [round(float(lower), 2) for lower, _ in edges[2:]]
        for activity, edges in (
            (activity, generator.self_income_edges(activity))
            for activity in ("main", "side")
        )
    }
    assert found == {
        "main": [16_011.86, 42_577.02, 69_142.18, 101_893.71],
        "side": [1_771.45, 8_891.66, 16_011.86, 33_721.97, 69_142.18, 101_893.71],
    }
    for activity, revalued in itertools.product(("main", "side"), (True, False)):
        edges = generator.self_income_edges(activity, revalued=revalued)
        assert edges[0] == (0, Fraction("0.004")) and edges[-1][1] is None
        assert all(
            upper == after for (_, upper), (after, _) in itertools.pairwise(edges)
        )
        assert all(lower < upper for lower, upper in edges[:-1])
    main = generator.self_income_edges("main")
    assert main[4][0] == Fraction("63297.86") * Fraction("1.09233053")
    assert generator.self_income_edges("side", revalued=False)[2][0] == (
        Fraction("1621.72")
    )


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


def test_the_generator_writes_the_builders_rows_parked(pooled):
    rows, facts = _generate(_feed())
    assert json.loads(json.dumps(rows)) == generated_rows()
    assert sum(map(len, facts.values())) == 157
    drawn = [
        name
        for cell in (*builder.women_job_cells(), *builder.main_work_cells())
        for name in (*cell["numerator"], *cell["denominator"])
    ]
    work = [row["name"] for row in rows if is_work_row(row)]
    assert Counter(work) == Counter(drawn) and len(work) == 306
    assert [row["name"] for row in rows[306:]] == [
        f"inasti_self_employed_by_income_class__{activity}__band_{band}"
        for activity, last in (("main", 6), ("side", 8))
        for band in range(1, last + 1)
    ]
    assert Counter(
        (row["metadata"]["contract_target_id"], row["metadata"]["precal_use"])
        for row in rows
    ) == {
        (
            "rsz_employees_by_residence_region_women_group_age",
            "women_job_rate:employees",
        ): 120,
        (
            "statbel_residents_by_region_women_group_age",
            "women_job_rate:residents",
        ): 30,
        (
            "eurostat_self_employed_main_work_by_region_group_age",
            "main_work_rate:self_employed",
        ): 78,
        ("eurostat_residents_by_region_group_age", "main_work_rate:residents"): 78,
        (
            "inasti_self_employed_by_income_class",
            "quantile_surface:self_employment",
        ): 14,
    }
    statuses = {row["metadata"]["activation_status"] for row in rows}
    assert statuses == {"requires_self_employment_step"}
    assert not _carried_value_keys(rows)
    assert {row["metadata"]["target_role"] for row in rows} == {"pre_calibration"}


def test_the_rows_go_at_the_end_and_nothing_else_changes(pooled):
    given = [{"name": "before"}], {"a": "b"}, "Text.", ["identity", "sum"]
    same = generator.add_self_references(*given, [])
    assert all(new is old for new, old in zip(same, given, strict=True))
    rows = generated_rows()
    added = generator.add_self_references(*given, rows)
    assert added[0] == [{"name": "before"}, *rows]
    assert added[1] == {"a": "b"} | generator.SELF_LABELS
    assert added[2] == "Text." + generator.SELF_SENTENCE
    assert added[3] == ["identity", "sum", "linear_combination"]
    assert given == ([{"name": "before"}], {"a": "b"}, "Text.", ["identity", "sum"])
    text = generator.IDENTITY_SENTENCE
    assert "Identity" not in generator.add_self_references([], {}, text, [], rows)[2]


@pytest.mark.parametrize("found", ["nothing", "the job step's", "lfst_hhindws too"])
def test_a_feed_without_the_ten_packages_makes_no_row(pooled, found):
    """An earlier pin was one of these. lfst_hhindws may reach a feed first."""
    facts = {
        "nothing": [],
        "the job step's": job_facts(),
        "lfst_hhindws too": [*job_facts(), *household_facts()],
    }[found]
    assert _generate(facts) == ([], None)


def test_the_package_holds_all_of_the_step_or_nothing():
    """Before the facts are pinned, and after."""
    rows = [
        row["name"]
        for row in builder.read("precal_references")["target_references"]
        if row["metadata"]["contract_target_id"] in generator.SELF_LABELS
    ]
    assert len(rows) in (0, 545 if generator.SPLIT_MOTHERS else 320)
    if rows:
        assert Counter(rows) == Counter(row["name"] for row in generated_rows())
    held = {
        (builder.BE / "self_employment_bands.json").exists(),
        "self_employment" in builder.read("reference_inventory"),
        "self_employment" in builder.read("quantile_surfaces"),
    }
    assert held == {bool(rows)}


# Pytest collects parameters before the pooled fixture can select the rule.
PACKAGES = [
    "eurostat-lfsa-egaps-2025",
    "eurostat-lfsa-pganws-2025",
    "eurostat-lfst-hhacwnc-2025",
    "eurostat-lfst-hhsety-2025",
    "eurostat-lfst-r-lfe2estat-2025",
    "eurostat-lfst-r-lfsd2pop-2025",
    "fps-social-security-actuarial-study-self-employed-2019",
    "inasti-income-revaluation-coefficient-2025",
    "inasti-self-employed-contribution-schedule-2022",
    "inasti-self-employed-income-classes-2022",
    "eurostat-lfst-hhindws-2025",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_a_part_of_the_packages_is_refused(pooled, package):
    assert len(PACKAGES) == 11
    ten, homes = generator.self_employment_packages()
    assert set(PACKAGES) == ten.keys() | homes.keys()
    dropped = {**ten, **homes}[package]
    feed = _feed()
    without = [fact for fact in feed if _record_set(fact) not in dropped]
    assert len(feed) - len(without) == sum(
        len(declared["cells"]) for declared in dropped.values()
    )
    with pytest.raises(ValueError, match="a part of the self-employment") as error:
        _generate(without)
    assert package in str(error.value)
    # One record set short, one fact short, one fact twice and one fact too many.
    first = next(iter(dropped))
    if len(dropped) > 1:
        with pytest.raises(ValueError, match="a part of the self-employment"):
            _generate([fact for fact in feed if _record_set(fact) != first])
    fact = next(fact for fact in feed if _record_set(fact) == first)
    if len(dropped[first]["cells"]) > 1:
        with pytest.raises(ValueError, match="Expected one source cell"):
            _generate([other for other in feed if other is not fact])
    with pytest.raises(ValueError, match="Expected one source cell"):
        _generate([*feed, fact])
    more = deepcopy(fact)
    more["dimensions"]["another"] = "one"
    with pytest.raises(ValueError, match="holds more than its"):
        _generate([*feed, more])


def _trade(one, other):
    one["value"], other["value"] = other["value"], one["value"]


def _sexes_traded(facts):
    for area in ("BE", "BE1", "BE2", "BE3"):
        _trade(
            *(
                _cell(facts, f"{BY_REGION}.{sex}.self_employed.by_region", geo=area)
                for sex in ("male", "female")
            )
        )


def _regions_traded(facts):
    record_set = f"{BY_REGION}.female.self_employed.by_region"
    _trade(*(_cell(facts, record_set, geo=area) for area in ("BE1", "BE3")))


def _everybody_for_workers(facts):
    for home in ("TOTAL", "A1_CH", "A_NCH"):
        everybody, in_work = (
            _cell(facts, f"{HOMES}.{what}.by_household_composition", phhcomp=home)
            for what in ("residents", "employed")
        )
        in_work["value"] = everybody["value"]


def _change(record_set, figure, **pins):
    def apply(facts):
        _cell(facts, record_set, **pins)["value"] = figure

    return apply


@pytest.mark.parametrize(
    ("change", "place"),
    [
        (_sexes_traded, "lfst_r_lfe2estat.cy2025.male"),
        (_regions_traded, "lfst_r_lfe2estat.cy2025.female.*BE1"),
        (_everybody_for_workers, "lfst_hhindws.cy2025.female.employed.*TOTAL"),
        (
            _change(
                "eurostat.lfst_hhsety.cy2025.female.self_employed_share"
                ".by_household_composition",
                8.3,
                phhcomp="A1_CH",
            ),
            "lfst_hhsety.*A1_CH",
        ),
        # Some of the study's later tables print this edge.
        (
            _change(f"{STUDY}.class_edges", 1533, class_edge="edge_1553"),
            "class_edges 1553",
        ),
        (
            _change(f"{STUDY}.main_activity.mean_income_by_class", 31_107),
            "main_activity.mean_income_by_class",
        ),
        (
            _change(
                "inasti.self_employed_contribution_schedule.cy2022.income_thresholds",
                63_297.85,
                schedule_item="intermediate_ceiling",
            ),
            "intermediate_ceiling",
        ),
        (
            _change(
                "inasti.income_revaluation_coefficient.cy2025.reference_year_2022",
                1.0923305,
            ),
            "income_revaluation_coefficient",
        ),
    ],
    ids=[
        "sexes traded",
        "regions traded",
        "population for people in work",
        "another percentage",
        "another study edge",
        "another study mean",
        "another threshold",
        "another coefficient",
    ],
)
def test_another_figure_behind_a_weight_is_refused(pooled, change, place):
    facts = _feed()
    change(facts)
    with pytest.raises(ValueError, match=f"Reviewed figure .*{place}.* changed"):
        _generate(facts)


def test_each_of_the_157_figures_is_compared(pooled):
    """Each one off by one in turn, whether or not a row or a weight reads it."""
    _, facts = _generate(_feed())
    places = {(name, cell) for name, cells in facts.items() for cell in cells}
    assert generator.reviewed_self_figures().keys() == places and len(places) == 157
    generator.check_self_figures(facts)
    for name, cell in places:
        fact = facts[name][cell]
        other = {**facts[name], cell: {**fact, "value": fact["value"] + 1}}
        message = re.escape(f"Reviewed figure {name} {cell} changed")
        with pytest.raises(ValueError, match=message):
            generator.check_self_figures({**facts, name: other})


HOUSEHOLDS = "by_household_composition"


@pytest.mark.parametrize(
    ("record_set", "dimension", "cells"),
    [
        (
            f"{INASTI}.main_activity.income_known",
            "income_class",
            ("zero_or_less", "positive_below_main_minimum"),
        ),
        (
            f"{INASTI}.side_activity.income_known",
            "income_class",
            ("intermediate_to_maximum", "above_maximum"),
        ),
        (f"{EGAPS}.male.self_employed.by_age", "age", ("Y25-29", "Y30-34")),
        (f"{POPULATION}.both_sexes.residents.by_age", "age", ("Y15-24", "Y_GE65")),
        (
            "eurostat.lfst_hhacwnc.cy2025.female.residents.by_age_of_youngest_child",
            "agechild",
            ("Y_LT6", "Y6-11"),
        ),
        (
            f"eurostat.lfst_hhindws.cy2025.male.employed.{HOUSEHOLDS}",
            "phhcomp",
            ("A_CPL_CH", "A_OTH_CH"),
        ),
        (f"{STUDY}.main_activity.people_by_sex", "sex", ("men", "women")),
    ],
)
def test_two_cells_that_trade_their_figures_are_refused(
    pooled, record_set, dimension, cells
):
    """The total stays, so a check of sums alone would let these pass."""
    facts = _feed()
    _generate(facts)
    traded = [_cell(facts, record_set, **{dimension: cell}) for cell in cells]
    own = [fact for fact in facts if _record_set(fact) == record_set]
    total = sum(fact["value"] for fact in own)
    before = [fact["value"] for fact in traded]
    _trade(*traded)
    assert [fact["value"] for fact in traded] == before[::-1] != before
    assert sum(fact["value"] for fact in own) == total
    with pytest.raises(ValueError, match=f"Reviewed figure {record_set} .* changed"):
        _generate(facts)


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f["observed_measure"].update(unit="percent"),
        lambda f: f["observed_measure"].update(
            source_concept="eurostat.lfsa_egaps.EMP"
        ),
        lambda f: f["observed_measure"].update(source_name="statbel"),
        lambda f: f["aggregation"].update(method="mean"),
        lambda f: f["period"].update(value=2024),
        lambda f: f["geography"].update(vintage="NUTS_2021"),
        lambda f: f.update(assertion="source_projection"),
    ],
    ids=["unit", "concept", "source", "method", "year", "vintage", "projection"],
)
def test_a_fact_of_another_kind_is_refused(pooled, change):
    facts = _feed()
    change(_cell(facts, f"{EGAPS}.male.self_employed.by_age", age="Y30-34"))
    with pytest.raises(ValueError, match="Y30-34 isn't the reviewed observation"):
        _generate(facts)


def test_a_missing_quarter_is_refused(pooled):
    facts = [
        fact
        for fact in _feed()
        if (fact["layout"]["record_set_spec_id"], fact["period"]["value"])
        != (generator.JOB_SPEC, "2025-Q3")
    ]
    with pytest.raises(ValueError, match="must hold each quarter"):
        _generate(facts)


# ---------------------------------------------------------------------------
# Each row reads its own cell
# ---------------------------------------------------------------------------


def _references(rows):
    return {"target_references": rows}


def _named(rows, ending):
    (row,) = (row for row in rows if row["name"].endswith(ending))
    return row


def _operand(field, new):
    def apply(row):
        row["value_operands"][0][field] = new

    return apply


def _pin(new, **pins):
    def apply(row):
        held = row["value_operands"][0] if row.get("value_operands") else None
        held = held or row["ledger_selector"]
        held["dimension_values"] |= pins | new

    return apply


def _selected(field, new):
    return lambda row: row["ledger_selector"].update({field: new})


MEN = "main_work_by_region_group_age__be1__men__25_29"
ALONE = "main_work_by_region_group_age__be2__lone_mothers__25_49"
JOBS = "women_group_age__be3__lone_mothers__30_34__2025q2"
PEOPLE = "residents_by_region_group_age__be1__women_without_children__40_44"
HOME = "statbel_residents_by_region_women_group_age__be2__lone_mothers__45_49"
CLASS = "inasti_self_employed_by_income_class__side__band_5"


@pytest.mark.parametrize(
    ("name", "change", "field"),
    [
        # Another region or another group is another weight.
        (MEN, _operand("weight", float(generator.region_factor("BE2", "male"))), "w"),
        (MEN, _operand("weight", float(generator.region_factor("BE1", "female"))), "w"),
        (
            ALONE,
            _operand("weight", float(generator.main_work_weight("BE2", "women"))),
            "w",
        ),
        (JOBS, _operand("weight", 1), "w"),
        (MEN, _pin({}, sex="F"), "dimension_values"),
        (MEN, _pin({}, age="Y30-34"), "dimension_values"),
        (MEN, _pin({}, wstatus="POP"), "dimension_values"),
        (
            MEN,
            _selected("source_concept", "eurostat.lfsa_pganws.POP"),
            "source_concept",
        ),
        (MEN, _selected("source_measure_id", "people"), "source_measure_id"),
        (
            MEN,
            _selected("record_set_id", f"{POPULATION}.male.residents.by_age"),
            "record_set_id",
        ),
        (ALONE, _operand("expected_member_count", 4), "expected_member_count"),
        (
            ALONE,
            _pin({}, age=["Y25-29", "Y30-34", "Y35-39", "Y40-44"]),
            "dimension_values",
        ),
        (JOBS, _selected("period_value", "2025-Q3"), "period_value"),
        (JOBS, _pin({"rsz.sex": "Man-Homme"}), "dimension_values"),
        (JOBS, _pin({"rsz.residence_region": "BE2"}), "dimension_values"),
        (JOBS, _pin({"rsz.age_class": "25-29"}), "dimension_values"),
        (PEOPLE, _pin({}, sex="M"), "dimension_values"),
        (PEOPLE, _pin({}, citizen="NAT"), "dimension_values"),
        (HOME, _selected("geography_id", "BE1"), "geography_id"),
        (HOME, lambda row: row.update(period=2024), "period"),
        (CLASS, _operand("weight", 1), "w"),
        (
            CLASS,
            _pin({"inasti.income_class": "intermediate_to_maximum"}),
            "dimension_values",
        ),
        (CLASS, _pin({"inasti.activity": "main"}), "dimension_values"),
        (
            MEN,
            lambda row: row["value_operands"].append({"weight": 1}),
            "value_operands",
        ),
        (MEN, lambda row: row.update(value_operation="sum"), "value_operation"),
        (PEOPLE, lambda row: row.update(filter="is_employed"), "filter"),
        (
            PEOPLE,
            lambda row: row.update(assertion_policy="allow_source_projection"),
            "assertion_policy",
        ),
    ],
)
def test_each_row_reads_its_own_cell(pooled, name, change, field):
    rows = generated_rows()
    generator.check_self_rows(_references(rows))
    change(_named(rows, name))
    field = "weight" if field == "w" else field
    with pytest.raises(ValueError, match=f"{name} doesn't read its own.*'{field}'"):
        generator.check_self_rows(_references(rows))


READS = (
    "ledger_selector",
    "value_operands",
    "value_operation",
    "expected_member_count",
)


def test_none_of_the_rows_may_read_its_neighbours_cell(pooled):
    """Each row in turn takes the next one's reads. Both keep their names."""
    rows = generated_rows()
    cells = generator.self_row_cells()
    refused = 0
    for contract in generator.SELF_LABELS:
        own = [row for row in rows if row["metadata"]["contract_target_id"] == contract]
        for row, other in zip(own, [*own[1:], own[0]], strict=True):
            kept = deepcopy(row)
            for field in (*READS, "period"):
                row.pop(field, None)
                if field in other:
                    row[field] = deepcopy(other[field])
            if cells[kept["name"]] == cells[other["name"]]:
                # The national population stands below several cells.
                generator.check_self_rows(_references(rows))
            else:
                refused += 1
                with pytest.raises(ValueError, match=f"^{kept['name']} doesn't read"):
                    generator.check_self_rows(_references(rows))
            row.clear()
            row.update(kept)
    generator.check_self_rows(_references(rows))
    assert refused >= 120 + 78 + 14


@pytest.mark.parametrize("which", [slice(0, 306), slice(306, 320), slice(7, 8)])
@pytest.mark.parametrize(
    "lost",
    [("contract_target_id",), ("precal_use",), ("contract_target_id", "precal_use")],
)
def test_rows_that_lose_their_labels_are_still_checked(pooled, which, lost):
    """A row counts by its name too, so nothing hides it from the check."""
    rows = generated_rows()
    for row in rows[which]:
        for field in lost:
            row["metadata"][field] = "obsolete"
    with pytest.raises(ValueError, match="must state its own contract and use"):
        generator.check_self_rows(_references(rows))


@pytest.mark.parametrize("which", [0, 119, 150, 305, 306, 319])
def test_one_row_short_is_refused(pooled, which):
    rows = generated_rows()
    short = [row for place, row in enumerate(rows) if place != which]
    size, left = (306, 305) if which < 306 else (14, 13)
    with pytest.raises(ValueError, match=f"exactly {size} rows .* not {left}"):
        generator.check_self_rows(_references(short))
    with pytest.raises(ValueError, match=f"exactly {size} rows .* not {size + 1}"):
        generator.check_self_rows(_references([*rows, rows[which]]))


@pytest.mark.parametrize("state", ["who", "parked"])
def test_the_builder_checks_what_each_row_reads(pooled, monkeypatch, tmp_path, state):
    """Parked rows too, so that switching them on isn't the first look."""
    served = turn_self_employment_on(monkeypatch, tmp_path, unemployment=False)
    rows = [
        row
        for row in served["precal_references"]["target_references"]
        if is_work_row(row)
    ]
    if state == "parked":
        held = served["reference_selection"]["resources"]["precal_references"]
        for row in rows:
            row["metadata"]["activation_status"] = generator.SELF_PARKED
            held["exempt"].append(
                {
                    "name": row["name"],
                    "activation_status": generator.SELF_PARKED,
                    "reason": "test",
                }
            )
    builder.documents()
    _named(rows, MEN)["value_operands"][0]["weight"] = 1.0
    with pytest.raises(ValueError, match=f"{MEN} doesn't read its own cell"):
        builder.documents()


# ---------------------------------------------------------------------------
# The shared compiler, the bands and the inventory
# ---------------------------------------------------------------------------


def _compiled(rows):
    """What the shared compiler makes of active rows, by name."""
    parsed = parse_reference_document(
        {
            "country": "be",
            "schema_version": 2,
            "hierarchy": generator._hierarchy(rows, generator.SELF_LABELS),
            "target_references": rows,
        },
        country="be",
    )
    registry = compile_ledger_target_references(_feed(), parsed, country="be")
    return {spec.name: spec for spec in registry.specs}


def test_the_shared_compiler_gives_each_cell_its_count(pooled):
    specs = _compiled(work_rows())
    assert len(specs) == 306
    assert {spec.metadata["ledger_measure_unit"] for spec in specs.values()} == {
        "count"
    }
    counts = {
        (what, sex): by_age(what, sex)
        for what in ("self_employed", "residents")
        for sex in ("male", "female")
    }
    above, below = generator.main_work_name, generator.main_work_residents_name
    for region in REGIONS:
        men, women = (REGION_FACTORS[group][region] for group in ("men", "women"))
        for name, count in (
            (
                above(region, "men", "25_29"),
                men * counts["self_employed", "male"]["Y25-29"],
            ),
            (below(region, "men", "25_29"), counts["residents", "male"]["Y25-29"]),
            (
                above(region, "women", "65_plus"),
                women * counts["self_employed", "female"]["Y_GE65"],
            ),
            (
                above(region, "other_mothers", "45_49"),
                women * 1.162113 * counts["self_employed", "female"]["Y45-49"],
            ),
            (
                above(region, "lone_mothers", "25_49"),
                women
                * 0.702685
                * sum(
                    counts["self_employed", "female"][f"Y{age.replace('_', '-')}"]
                    for age in WOMEN_AGES
                ),
            ),
            (
                below(region, "lone_mothers", "25_49"),
                sum(
                    counts["residents", "female"][f"Y{age.replace('_', '-')}"]
                    for age in WOMEN_AGES
                ),
            ),
        ):
            assert specs[name].value == pytest.approx(count, rel=3e-6), name


@pytest.mark.parametrize("split", [False, True])
def test_a_groups_job_rate_is_the_regions_times_its_factor(monkeypatch, split):
    """The kernel divides the mean above the line by the mean below it."""
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", split)
    factors = SPLIT_JOB_FACTORS if split else JOB_FACTORS
    specs = _compiled(work_rows())
    assert len(specs) == (531 if split else 306)
    facts = job_facts()
    for cell in builder.women_job_cells():
        region, group, ages = cell["name"].split("__")
        first, last = map(int, ages.split("_"))
        ages = tuple(f"{age}_{age + 4}" for age in range(first, last, 5))
        classes = {age.replace("_", "-") for age in ages}
        women = [
            fact
            for fact in facts
            if fact["dimensions"].get("rsz.residence_region") == region.upper()
            and fact["dimensions"]["rsz.sex"] == "Vrouw-Femme"
            and fact["dimensions"]["rsz.age_class"] in classes
        ]
        everybody = [
            fact
            for fact in facts
            if fact["geography"]["id"] == region.upper()
            and fact["dimensions"].get("person.sex") == "female"
            and fact["dimensions"]["person.age_band"] in ages
        ]
        rate = sum(fact["value"] for fact in women) / 4
        rate /= sum(fact["value"] for fact in everybody)
        above, below = (
            sum(specs[name].value for name in cell[side]) / len(cell[side])
            for side in ("numerator", "denominator")
        )
        assert above / below == pytest.approx(rate * factors[group], rel=2e-6)


def test_the_income_rows_keep_every_known_person(pooled):
    specs = _compiled(income_rows())
    assert len(specs) == 14
    for activity, bands in generator.SELF_BANDS.items():
        held = Counter()
        for band, (income, _) in enumerate(bands, start=1):
            held[income] += specs[generator.self_income_name(activity, band)].value
        assert held == pytest.approx(
            {name: n for name, n in CLASSES[activity].items() if name != "all"},
            rel=1e-12,
        )
    first = specs[generator.self_income_name("main", 3)].value
    assert first == pytest.approx(0.7675766 * 439_342, rel=1e-6)


def test_the_bands_document(pooled):
    document = generator.self_employment_bands_document()
    assert not _carried_value_keys(document)
    assert document["status"] == "decided_d4718"
    # The packaged summary says the same: decided, and still parked.
    inventory = builder.read("reference_inventory")
    summary, counts = inventory["method_card_status"], inventory["reference_counts"]
    assert "(decided_d4718). Its 14 rows stay parked while" in summary
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generator, "SELF_INCOME_STATUS", "active")
        on = generator._method_card_status(counts)
    assert "Its 14 rows are active" in on and "stay parked" not in on
    assert "two exceptions" in summary and "two exceptions" not in on
    assert "pending_d4718" not in summary
    # A feed from before the step gives no such rows, and the summary names none.
    assert summary == generator._method_card_status(counts)
    counts = deepcopy(counts)
    held = counts["precal_references.json"]["by_contract"]
    assert held.pop(generator.SELF_INCOME_CONTRACT) == 14
    older = generator._method_card_status(counts)
    assert "d4718" not in older and "14 rows" not in older
    assert "recorded here yet, except that legal pensions" in older
    names = {row["name"] for row in income_rows()}
    for activity, last in (("main", 6), ("side", 8)):
        made = document["activities"][activity]
        bands = made["map_bands"]["bands"]
        assert [set(band) for band in bands] == [{"lower", "upper", "reference"}] * last
        assert names.issuperset(band["reference"] for band in bands)
        assert (bands[0]["lower"], bands[0]["upper"]) == (0, 0.004)
        assert bands[-1]["upper"] is None
        assert all(a["upper"] == b["lower"] for a, b in itertools.pairwise(bands))
        assert made["tail"]["estimator"]["anchor_references"] == [
            band["reference"] for band in bands[-2:]
        ]
    surface = generator._self_surface()
    assert not _carried_value_keys(surface)
    provenance = surface["band_provenance"]["side"]
    assert (provenance[2]["lower_eur"], provenance[2]["lower_edge"]) == (
        1_621.72,
        "side_threshold",
    )
    assert provenance[-1]["lower_eur"] == 93_281.02


def test_the_inventory_shows_how_each_weight_is_made(pooled):
    _, facts = _generate(_feed())
    evidence = generator._self_evidence(facts)
    assert not _carried_value_keys(evidence)
    assert sum(evidence["packages"].values()) == 157 and len(evidence["packages"]) == 11
    found = {
        (row["region"].lower(), {"male": "men", "female": "women"}[row["sex"]]): row
        for row in evidence["region_factors"]
    }
    for group, factors in REGION_FACTORS.items():
        for region, factor in factors.items():
            assert round(found[region, group]["factor"], 6) == factor
            assert len(found[region, group]["facts"]) == 4
    assert len(evidence["group_factors"]["facts"]) == 9
    assert [len(split["facts"]) for split in evidence["class_splits"]] == [3, 3, 3]
    assert evidence["income_classes"]["main"]["known_incomes"] == 701_178
    assert evidence["income_classes"]["side"]["unknown_incomes"] == 98_532


def test_the_documents_change_only_with_the_rows():
    """Nobody can build the documents without the feed, so read how they are built."""
    source = textwrap.dedent(inspect.getsource(generator.build_reference_documents))
    tree = ast.parse(source).body[0]
    guarded = [
        ast.unparse(step)
        for step in tree.body
        if isinstance(step, ast.If) and ast.unparse(step.test) == "self_rows"
    ]
    assert len(guarded) == 2
    rest = "\n".join(
        ast.unparse(step) for step in tree.body if ast.unparse(step) not in guarded
    )
    for name in ("_self_surface", "self_employment_bands_document", "_self_evidence"):
        assert sum(name in text for text in guarded) == 1
        assert name not in rest
    assert rest.count("self_employment_references(inventory)") == 1
