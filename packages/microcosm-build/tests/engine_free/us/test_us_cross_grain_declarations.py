"""The US nesting declarations and the adapter's path to the operator.

``us/cross_grain_declarations.json`` holds the US choices of the shared
cross-grain operator (microcosm#1760), under the key names of the UK's file.
These tests check:

- the registers that were Python literals in the local tools: the tools read
  them from the declaration under their old names, and each one is the
  literal it replaces (``test_support/microcosm_build/
  us_target_nesting_reference.py`` is the tool code before the move);
- the declaration's shape, and that a malformed one is refused when it loads;
- the typed views of it;
- one pass on the operator, and the record of the operator's receipts.
"""

from __future__ import annotations

import copy
import datetime
import importlib
import json
import sys
from importlib import resources as importlib_resources

import pytest

from microcosm.build import cross_grain_controls as controls
from microcosm.build.cross_grain import (
    EXACT_SIGNATURE_CONTROL,
    CrossGrainBridgeSelector,
)
from microcosm.build.us_runtime import cross_grain_declarations as declarations
from microcosm.build.us_runtime import target_nesting
from test_support.microcosm_build import us_target_nesting_reference as reference
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

DISTRICT_REGISTERS = (
    "STATE_CD_VINTAGE_RULE",
    "STATE_CD_UNPARENTED_CD_MEASURES",
    "STATE_CD_EXCLUDED_CD_STATES",
    "STATE_CD_FACTOR_BAND",
    "RECONCILIATION_RTOL",
)
COUNTY_REGISTERS = (
    "COUNTY_SOI_REQUIRED_MEASURES",
    "DECLARED_SOI_COMBINED_CELLS",
    "SOI_COMBINED_CELL_BASIS",
)
PASSES = (
    declarations.DISTRICT_SOI,
    declarations.COUNTY_SOI,
    declarations.COUNTY_ACS_HOUSEHOLDS,
    declarations.DISTRICT_POPULATION,
    declarations.COUNTY_POPULATION,
    declarations.DISTRICT_AGE,
)


def _load_tool(name: str):
    """A tool module by its own name, as the local release tool imports it."""

    tools = _TEST_PATHS.repository / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def district_tool():
    return _load_tool("us_acs_local_cd_surface")


@pytest.fixture(scope="module")
def county_tool():
    return _load_tool("us_acs_local_county_surface")


def _same(new, old) -> bool:
    """Equal in value, type and, for a mapping, order of entries."""

    if type(new) is not type(old) or new != old:
        return False
    if isinstance(old, dict):
        return list(new.items()) == list(old.items()) and all(
            type(new[key]) is type(old[key]) for key in old
        )
    return True


#: The registers that a ruling changed after the move, with the value each
#: holds now. Every other register is the literal it replaces.
RULED_SINCE_THE_MOVE = {
    # The compile keeps the filer count's state and US rows, so its district
    # rows nest like every other measure (ruled 7 December 2026,
    # microcosm#1760), and no district measure is unparented.
    "STATE_CD_UNPARENTED_CD_MEASURES": {},
}


@pytest.mark.parametrize("name", DISTRICT_REGISTERS)
def test_a_district_register_is_the_literal_it_replaces(district_tool, name) -> None:
    expected = RULED_SINCE_THE_MOVE.get(name, getattr(reference, name))
    assert _same(getattr(district_tool, name), expected)


@pytest.mark.parametrize("name", COUNTY_REGISTERS)
def test_a_county_register_is_the_literal_it_replaces(county_tool, name) -> None:
    assert _same(getattr(county_tool, name), getattr(reference, name))


def test_the_tools_hold_copies_not_the_cached_declaration(district_tool) -> None:
    declared = declarations.us_district_soi_nesting()
    assert district_tool.STATE_CD_PAIRED_MEASURE_IDS == declared.paired_measure_ids
    assert district_tool.STATE_CD_PAIRED_MEASURE_IDS is not declared.paired_measure_ids


def test_the_registers_of_the_feed_repin_are_gone(district_tool) -> None:
    """The level bridges and the defective-column register went with the re-pin."""

    for name in ("STATE_CD_LEVEL_BRIDGES", "STATE_CD_DEFECTIVE_CD_FILE_MEASURES"):
        assert not hasattr(district_tool, name)


# --- The shape of the declaration --------------------------------------------


def test_the_declaration_names_the_operators_keys_as_the_uk_file_does() -> None:
    declared = declarations.load_us_cross_grain_declarations()
    uk = json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath("cross_grain_declarations.json")
        .read_text(encoding="utf-8")
    )
    # A key of the US file is a key of the UK file, or one of the general
    # constructs that the UK does not use yet, or the gaps that no rule
    # covers yet.
    general = {"bridge_selectors", "derived_controls", "same_measurement"}
    assert set(declared) - set(uk) == general | {"members", "registers", "known_gaps"}
    assert declared["schema_version"] == uk["schema_version"] == 1
    # The US levels are the feed's own geography levels, widest first.
    assert declared["grain_precedence"] == [
        "country",
        "state",
        "congressional_district",
        "county",
    ]
    assert declared["control_grains"] == ["country", "state"]
    assert set(declared["signature_fields"]) <= set(uk["signature_fields"])
    # The AGI partitions divide state and national all-returns rows.
    assert declared["bridges"] == []
    assert [entry["partition_id"] for entry in declared["partitions"]] == [
        declarations.STATE_AGI_BANDS,
        declarations.NATIONAL_AGI_CLASSES,
    ]
    # A relation and a local route read as the UK's do.
    relation_keys = {key for relation in uk["relations"] for key in relation}
    relation_kinds = {relation["relation"] for relation in uk["relations"]}
    for relation in declared["relations"]:
        assert set(relation) <= relation_keys
        assert relation["relation"] in relation_kinds
    for route in declared["local_routes"].values():
        assert route["route"] in {
            entry["route"] for entry in uk["local_routes"].values()
        }


def test_each_pass_is_declared_once_with_its_issue_row() -> None:
    declared = declarations.load_us_cross_grain_declarations()
    rows = {
        entry.get("bridge_id", entry.get("id")): entry.get("issue_row")
        for section in ("bridge_selectors", "derived_controls", "same_measurement")
        for entry in declared[section]
    }
    # The national-to-state pass comes from the issue's list of rows that did
    # not nest (microcosm#1243), so it has no row number, nor does the
    # district age tier, which came with the district targets (microcosm#1731).
    assert rows == {
        declarations.DISTRICT_SOI: 5,
        declarations.COUNTY_SOI: 6,
        declarations.COUNTY_ACS_HOUSEHOLDS: 7,
        declarations.DISTRICT_POPULATION: 8,
        declarations.COUNTY_POPULATION: 8,
        declarations.DISTRICT_AGE: None,
        declarations.NATIONAL_SOI: None,
        "historic_table_2_states_under_their_us_row": None,
    }
    assert declarations.us_pass_grains(declarations.NATIONAL_SOI) == (
        "country",
        "state",
    )
    assert declarations.us_pass_grains(
        "historic_table_2_states_under_their_us_row"
    ) == ("country", "state")
    # Districts and counties both divide a state.
    assert {pass_id: declarations.us_pass_grains(pass_id) for pass_id in PASSES} == {
        declarations.DISTRICT_SOI: ("state", "congressional_district"),
        declarations.COUNTY_SOI: ("state", "county"),
        declarations.COUNTY_ACS_HOUSEHOLDS: ("state", "county"),
        declarations.DISTRICT_POPULATION: ("state", "congressional_district"),
        declarations.COUNTY_POPULATION: ("state", "county"),
        declarations.DISTRICT_AGE: ("state", "congressional_district"),
    }
    with pytest.raises(ValueError, match="Unknown US cross-grain pass"):
        declarations.us_pass_grains("state_tract_soi")


def test_no_pass_declares_an_allocator() -> None:
    """The allocators went at the feed re-pin, as ruled (microcosm#1760): every
    pass divides its controls by the operator's own rule."""

    declared = declarations.load_us_cross_grain_declarations()
    assert "allocator" not in json.dumps(declared)
    assert "until_the_feed_repin" not in declared
    assert not hasattr(declarations, "us_allocator_name")
    assert not hasattr(controls, "ALLOCATORS")


def test_rows_1_to_3_of_the_issue_run_in_the_one_call() -> None:
    """Rows 1 and 2 of microcosm#1760 are pairs of the national pass, with
    their bridges, and row 3 is a partition: no rule of the compile is
    declared beside the one call. Row 4 retired with the feed re-pin."""

    declared = declarations.load_us_cross_grain_declarations()
    assert "compile_rules" not in declared
    rows = sorted(
        pair["issue_row"]
        for pair in _scaled(dict(declared))["pairs"]
        if "issue_row" in pair
    )
    assert rows == [1, 1, 2, 2]
    assert [entry["issue_row"] for entry in declared["partitions"]] == [3, 3]


def test_a_derived_control_names_a_derivation_that_the_adapter_runs() -> None:
    assert declarations.us_derivation(declarations.COUNTY_ACS_HOUSEHOLDS) == (
        "sum_of_lower_rows"
    )
    assert declarations.us_derivation(declarations.NATIONAL_SOI) == "scaled"
    assert set(declarations.US_DERIVATIONS) == set(target_nesting.DERIVATIONS)
    with pytest.raises(ValueError, match="Unknown US cross-grain derived control"):
        declarations.us_derivation(declarations.COUNTY_SOI)


def test_the_limits_of_a_bound_and_a_lower_target_with_no_pair() -> None:
    district = declarations.us_bridge_selector(declarations.DISTRICT_SOI)
    assert target_nesting.bound_limits(district) == (0.8, 1.25)
    unbounded = declarations.us_bridge_selector(
        declarations.DISTRICT_SOI, bounded=False
    )
    assert target_nesting.bound_limits(unbounded) == (0.0, float("inf"))
    # A band that a caller asks for, as a ratio to the median.
    wider = target_nesting.bounded_selector(declarations.COUNTY_SOI, 1.5)
    assert target_nesting.bound_limits(wider) == pytest.approx((1 / 1.5, 1.5))
    assert target_nesting.bounded_selector(
        declarations.COUNTY_SOI, 1.25
    ) == declarations.us_bridge_selector(declarations.COUNTY_SOI)
    # A lower target that the selector pairs with nothing has no control.
    unpaired = {declarations.COUNTY_SOI: ("county_file|wages|2022",)}
    with pytest.raises(ValueError, match="pairs no higher target"):
        target_nesting.refuse_unpaired(declarations.COUNTY_SOI, unpaired)
    target_nesting.refuse_unpaired(
        declarations.COUNTY_SOI, unpaired, own_control=["county_file|wages|2022"]
    )
    target_nesting.refuse_unpaired(declarations.COUNTY_SOI, {})


def test_a_selector_is_the_operators_selector() -> None:
    district = declarations.us_bridge_selector(declarations.DISTRICT_SOI)
    assert district == CrossGrainBridgeSelector(
        bridge_id=declarations.DISTRICT_SOI,
        concept="irs_soi",
        higher={"source": "state_surface", "grain": "state"},
        lower={"source": "lower_file", "grain": "congressional_district"},
        pair_on=(
            "source_measure_id",
            "agi_lower_bound",
            "agi_upper_bound",
            "filing_status",
            "eitc_child_count",
        ),
        paired_values={
            "source_measure_id": {
                "qbi_amount": "qualified_business_income_deduction_amount",
                "qbi_claims": "qualified_business_income_deduction_returns",
            }
        },
        max_factor_shift=0.25,
        min_factor_shift=-0.2,
        shift_around="median",
        out_of_bound="unbind",
    )
    # A caller can turn the bound off. The pairing stays.
    unbounded = declarations.us_bridge_selector(
        declarations.DISTRICT_SOI, bounded=False
    )
    assert unbounded.max_factor_shift is None and unbounded.out_of_bound == "refuse"
    assert (unbounded.higher, unbounded.lower) == (district.higher, district.lower)
    # The county bridge has the bound of the district bridge.
    county = declarations.us_bridge_selector(declarations.COUNTY_SOI)
    assert county.pair_on == ("source_measure_id", "source_period")
    assert (
        county.max_factor_shift,
        county.min_factor_shift,
        county.shift_around,
        county.out_of_bound,
    ) == (0.25, -0.2, "median", "unbind")
    # The population bridges pair a state's Census total with its lower rows
    # of one quantity, and refuse a factor far from one (microcosm#1760,
    # decision 4). The ladder gives the county shares of the state total. A
    # state's district rows are the sums of their nested ACS age bands, which
    # sum to its total (microcosm#2036): their bound is the closure tolerance.
    bounds = {
        declarations.DISTRICT_POPULATION: (1e-9, -1e-9, "one", "refuse"),
        declarations.COUNTY_POPULATION: (0.25, -0.2, "one", "refuse"),
    }
    for pass_id, bound in bounds.items():
        population = declarations.us_bridge_selector(pass_id)
        assert population.pair_on == ("quantity",)
        assert (
            population.max_factor_shift,
            population.min_factor_shift,
            population.shift_around,
            population.out_of_bound,
        ) == bound
    assert (
        declarations.us_population_nesting().closure_rtol
        == bounds[declarations.DISTRICT_POPULATION][0]
    )
    with pytest.raises(ValueError, match="Unknown US cross-grain bridge selector"):
        declarations.us_bridge_selector(declarations.COUNTY_ACS_HOUSEHOLDS)


def test_the_typed_views_read_the_declaration() -> None:
    declared = declarations.load_us_cross_grain_declarations()
    district = declarations.us_district_soi_nesting()
    assert district.factor_band == 1.25
    assert (district.max_factor_shift, district.min_factor_shift) == (0.25, -0.2)
    # The two-sided bound is the old band: 1 / 1.25 is 1 - 0.2 in floats too.
    assert 1.0 + district.min_factor_shift == 1.0 / district.factor_band
    assert district.paired_measure_ids == dict(
        declared["bridge_selectors"][0]["paired_values"]["source_measure_id"]
    )
    assert district.closure_rtol == 1e-9
    # The pairing is on the fields of the identity that the adapter builds.
    assert tuple(declared["bridge_selectors"][0]["pair_on"]) == (
        target_nesting.IDENTITY_FIELDS
    )
    county = declarations.us_county_soi_nesting()
    assert county.factor_band == district.factor_band == 1.25
    assert county.required_measures == ("return_count", "adjusted_gross_income")
    assert county.combined_cells == {15005: 15009}
    assert "fewer than 20 returns" in county.combined_cell_basis


def _tampered(change) -> dict:
    payload = copy.deepcopy(dict(declarations.load_us_cross_grain_declarations()))
    change(payload)
    return payload


def test_each_soi_quantity_at_two_levels_is_a_pair_or_a_dated_gap() -> None:
    """The SOI state rows nest in a pair of the national pass, or wait in a
    known gap with a review date (microcosm#1760, #1243).

    The charitable deduction, the limited state and local taxes deduction and
    the real estate taxes deduction were known gaps: two national rows of two
    tax years, or state rows with no US total of their own file. They are
    pairs of the national-to-state pass now, and the hold-out of the national
    solve went with the last of them. The earned income credit of the states
    binds under Table 2.5 (fix 3 of the quantities bound twice). The state
    rows of the credit by qualifying children have no US row of their own
    on the feed, so they wait in a gap until their US totals are ruled. The
    state age rows sit under the national age rows of the same band, and the
    ACS district age bands never meet the state Vintage 2024 age rows on one
    surface (microcosm#1731, #1531).
    """

    declared = declarations.load_us_cross_grain_declarations()
    assert [gap["id"] for gap in declared["known_gaps"]] == [
        "state_age_rows_and_national_age_rows",
        "district_acs_age_bands_and_state_vintage_2024_age_rows",
        "state_eitc_rows_by_qualifying_children",
    ]
    paired = {
        pair.lower_measure for pair in declarations.us_national_soi_nesting().pairs
    }
    assert {
        "charitable_amount",
        "charitable_returns",
        "limited_state_local_taxes_amount",
        "limited_state_local_taxes_returns",
        "real_estate_taxes_amount",
        "real_estate_taxes_claims",
        "eitc_amount",
        "eitc_claims",
    } <= paired


def test_no_known_gap_is_past_its_review_date() -> None:
    """A known gap with a review date is a decision that waits: after its
    date this test fails, and the compile never does (microcosm#1760)."""

    today = datetime.date.today()
    for gap in declarations.load_us_cross_grain_declarations()["known_gaps"]:
        if "review_by" in gap:
            assert datetime.date.fromisoformat(gap["review_by"]) >= today, gap["id"]


def _scaled(payload: dict) -> dict:
    """The derived control of the kind ``scaled`` of a declarations payload."""

    (entry,) = [
        entry
        for entry in payload["derived_controls"]
        if entry["bridge_id"] == declarations.NATIONAL_SOI
    ]
    return entry


def _independent(payload: dict) -> dict:
    """The relation of the one partition that declares one."""

    (entry,) = [p for p in payload["partitions"] if "independent_of" in p]
    return entry["independent_of"]


def _pair(payload: dict, measure: str) -> dict:
    """The pair of the national pass with lower measure ``measure``."""

    (pair,) = [
        entry
        for entry in _scaled(payload)["pairs"]
        if entry["lower_measure"] == measure
    ]
    return pair


def _last_with_year_relation(payload: dict) -> dict:
    """The last bridge selector that declares a ``year_relation``.

    The district age tier (microcosm#1731) has none: its two sides are of one
    year.
    """

    selectors = payload["bridge_selectors"]
    return [entry for entry in selectors if "year_relation" in entry][-1]


def test_the_national_pass_declares_each_pair_one_time_with_its_concept() -> None:
    """The fourteen quantities of microcosm#1243, the three Schedule A items
    under Table 2.1, rows 1 and 2 of microcosm#1760 (capital gains and
    taxable interest under Table 1.4), the earned income credit under Table
    2.5 (fix 3), the five Table 1.4 pairs of the re-pin to Chronicle
    00151520 (ordinary and qualified dividends and the returns with taxable
    income), and the returns with itemized deductions under Table 2.1
    (microcosm#1731): each names the Historic Table 2 measure of its
    state rows, the table and the measure of its newer national control, and
    the publisher's concept of its state rows. A pair whose control is of
    another concept or universe declares that bridge, and a pair whose control
    names the same concept with another id says so."""

    nesting = declarations.us_national_soi_nesting()
    assert nesting.pass_id == declarations.NATIONAL_SOI
    assert nesting.lower_record_set_family == "historic_table_2"
    lowers = [pair.lower_measure for pair in nesting.pairs]
    # 32 until the re-pin to Chronicle b3e7b412 (microcosm#2147) paired
    # tax-exempt interest, amount and returns, under Table 1.4.
    assert len(lowers) == len(set(lowers)) == 34
    assert {pair.control_record_set_family for pair in nesting.pairs} == {
        "table_1_1",
        "table_1_2",
        "table_1_4",
        "table_2_1",
        "table_2_5",
    }
    assert all(pair.source_concept.startswith("irs_soi.") for pair in nesting.pairs)
    # These measures have another id in their control table.
    assert {
        pair.lower_measure: pair.control_measure
        for pair in nesting.pairs
        if pair.lower_measure != pair.control_measure
    } == {
        "itemized_deductions_amount": "total_itemized_deductions_amount",
        "itemized_deductions_returns": "itemized_return_count",
        "eitc_amount": "total_earned_income_credit_amount",
        "eitc_claims": "total_earned_income_credit_returns",
    }
    # The return count has a second copy of its own-file total.
    assert {
        pair.lower_measure: pair.retire_also
        for pair in nesting.pairs
        if pair.retire_also
    } == {"return_count": ("state_2023",)}
    # Capital gains binds Form 1040 line 7 only as shares of the Schedule D
    # taxable gain, and its rows leave where no control binds.
    assert {
        pair.lower_measure: (pair.control_concept, pair.without_control)
        for pair in nesting.pairs
        if pair.concept_bridged
    } == {
        "net_capital_gains_amount": (
            "irs_soi.taxable_net_capital_gains",
            declarations.WITHOUT_CONTROL_DROP,
        ),
        "net_capital_gains_returns": (
            "irs_soi.returns_with_taxable_net_capital_gains",
            declarations.WITHOUT_CONTROL_DROP,
        ),
    }
    # Table 2.5 names the earned income credit of Historic Table 2 with
    # another id: a plain pair, whose rows by number of children stay.
    assert {
        pair.lower_measure: (pair.control_concept, pair.without_control)
        for pair in nesting.pairs
        if pair.control_concept != pair.source_concept and not pair.concept_bridged
    } == {
        "eitc_amount": (
            "irs_soi.total_earned_income_credit",
            declarations.WITHOUT_CONTROL_KEEP,
        ),
        "eitc_claims": (
            "irs_soi.returns_with_total_earned_income_credit",
            declarations.WITHOUT_CONTROL_KEEP,
        ),
    }
    # No pair declares a universe bridge since the re-pin to Chronicle
    # 00151520: Table 1.4 gives taxable interest over all returns. The tests
    # of the bridge declare the one of Table 4.3 that it replaced
    # (test_support's table_4_3_universe_bridge_nesting).
    assert not [pair.lower_measure for pair in nesting.pairs if pair.control_universe]
    # Each pair gives the evidence of its concept match, or of its bridge.
    typed = {pair.lower_measure: pair for pair in nesting.pairs}
    for pair in _scaled(dict(declarations.load_us_cross_grain_declarations()))["pairs"]:
        held = typed[pair["lower_measure"]]
        if held.concept_bridged or held.control_universe:
            assert "bridge" in pair["reason"]
        elif held.control_concept != held.source_concept:
            # One concept that Chronicle names with two ids: the reason names
            # both and the year of its comparison (fix 3).
            assert pair["source_concept"] in pair["reason"]
            assert pair["control_concept"] in pair["reason"]
            assert "tax year 2023" in pair["reason"]
        else:
            # The reason names the tax year of its comparison: 2022 for the
            # pairs declared on the files of that year, 2023 for the returns
            # with itemized deductions (microcosm#1731), whose Table 2.1 row
            # the pinned feed gives for tax year 2023 only.
            assert pair["source_concept"] in pair["reason"]
            assert any(f"tax year {year}" in pair["reason"] for year in (2022, 2023))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(control_grains=["country", "tract"]), "control_grains"),
        (
            lambda d: d["bridge_selectors"][0]["lower"].update(grain="state"),
            "a control grain above its lower grain",
        ),
        (
            lambda d: d["bridge_selectors"][0].update(pair_on=[]),
            "what its sides are paired on",
        ),
        (
            lambda d: d["bridge_selectors"][1].update(reason=" "),
            "what its sides are paired on",
        ),
        (
            lambda d: d["derived_controls"][0].update(derive="mean_of_lower_rows"),
            "unknown derivation",
        ),
        (
            lambda d: d["bridge_selectors"][-1]["higher"].update(grain="county"),
            "a control grain above its lower grain",
        ),
        (
            lambda d: d["bridge_selectors"][-1].update(
                bridge_id=d["derived_controls"][0]["bridge_id"]
            ),
            "pass ids repeat",
        ),
        (
            lambda d: _last_with_year_relation(d)["year_relation"].update(
                lower_gives="levels"
            ),
            "malformed year_relation",
        ),
        (
            lambda d: _last_with_year_relation(d)["year_relation"].update(
                lower_period="2024"
            ),
            "malformed year_relation",
        ),
        (
            lambda d: d["bridge_selectors"][0]["paired_values"].update(
                source_period={"2022": "2023"}
            ),
            "which it is not paired on",
        ),
        (lambda d: d.update(inventory=[]), "unknown key"),
        (lambda d: d.update(until_the_feed_repin={}), "unknown key"),
        (
            lambda d: d.update(bridges=[{"bridge_id": "by_id"}]),
            "no US pass runs them",
        ),
        (
            lambda d: d.update(partitions=[{"partition_id": "bands"}]),
            "must be one of",
        ),
        (lambda d: d["partitions"][0].update(kind="nested"), "must be one of"),
        (lambda d: d["partitions"][0].update(grain="tract"), "must be one of"),
        (
            lambda d: d["partitions"][0].pop("member_record_set_prefix"),
            "must be one of",
        ),
        (
            lambda d: d["partitions"][0].update(
                measures=["return_count", "return_count"]
            ),
            "measures one time each",
        ),
        (
            lambda d: d["partitions"][0].update(binding_lower_bound=float("inf")),
            "a finite binding_lower_bound",
        ),
        (
            lambda d: d["relations"][0].update(
                part=d["relations"][0]["whole"], whole=d["relations"][0]["part"]
            ),
            "a lower level than its whole",
        ),
        (lambda d: d["relations"][0].update(relation="equal"), "is malformed"),
        (lambda d: d["relations"][0].update(reason=""), "is malformed"),
        (
            lambda d: d["relations"][0].update(whole="usda_snap.snap_total@state"),
            "is malformed",
        ),
        (
            lambda d: d["relations"][0].update(
                targets=["usda_snap.snap_total@tract", "usda_snap.snap_total@country"],
                part="usda_snap.snap_total@tract",
            ),
            "family.role@level",
        ),
        (
            lambda d: d["local_routes"].update(
                {"ssa@tract": d["local_routes"]["ssa@state"]}
            ),
            "family@level",
        ),
        (
            lambda d: d["local_routes"]["ssa@state"].update(route="merged"),
            "with a reason",
        ),
        (
            lambda d: d["known_gaps"][0].update(levels=["tract"]),
            "a reason and an issue",
        ),
        # A concept bridge binds only as shares, so its rows leave with no
        # control; a bridge field is complete or absent.
        (
            lambda d: _pair(d, "net_capital_gains_amount").pop("without_control"),
            "must declare without_control 'drop'",
        ),
        (
            lambda d: _pair(d, "net_capital_gains_amount").update(
                without_control="scale"
            ),
            "names without_control",
        ),
        (
            lambda d: _pair(d, "taxable_interest_amount").update(control_universe=" "),
            "an empty 'control_universe'",
        ),
        # One concept with two ids is a plain pair only where the ids differ;
        # a concept bridge again needs its rows to leave with no control.
        (
            lambda d: _pair(d, "eitc_amount").update(concept_bridge="no"),
            "not true or false",
        ),
        (
            lambda d: _pair(d, "charitable_amount").update(concept_bridge=False),
            "no second id to read",
        ),
        (
            lambda d: _pair(d, "eitc_amount").update(concept_bridge=True),
            "must declare without_control 'drop'",
        ),
        (
            lambda d: _pair(d, "taxable_interest_amount").update(issue_row=True),
            "not an integer",
        ),
        (
            lambda d: _scaled(d).update(derive="rescaled"),
            "unknown derivation",
        ),
        (
            lambda d: _scaled(d).pop("lower_record_set_family"),
            "is scaled",
        ),
        (lambda d: _scaled(d).update(pairs=[]), "is scaled"),
        # A lower measure two times, between two pairs that are in order.
        (
            lambda d: _scaled(d)["pairs"].insert(1, dict(_scaled(d)["pairs"][2])),
            "is scaled",
        ),
        *(
            (
                lambda d, field=field: _scaled(d)["pairs"][1].pop(field),
                "is scaled",
            )
            for field in (
                "lower_measure",
                "control_record_set_family",
                "control_measure",
                "source_concept",
                "reason",
            )
        ),
        # The district rows take a pair's factor through their state row, in
        # the one call over the SOI levels (microcosm#1760): no file follows.
        (
            lambda d: _scaled(d).update(
                follower_record_set_families={"congressional_district": "rows"}
            ),
            "names follower_record_set_families",
        ),
        (lambda d: _scaled(d).update(reason=""), "is scaled"),
        # One partition is independent of another by name and for a reason.
        (lambda d: _independent(d).update(reason=" "), "partition id and a reason"),
        (
            lambda d: _independent(d).update(partition_id="no_such_partition"),
            "partition id and a reason",
        ),
        (
            lambda d: _independent(d).update(
                partition_id=declarations.NATIONAL_AGI_CLASSES
            ),
            "above its lower grain",
        ),
    ],
)
def test_a_malformed_declaration_is_refused_when_the_file_loads(
    change, message
) -> None:
    with pytest.raises(ValueError, match=message):
        declarations._validate(_tampered(change))
    declarations._validate(_tampered(lambda payload: None))


def _selector(payload: dict, bridge_id: str) -> dict:
    (entry,) = [
        entry
        for entry in payload["bridge_selectors"]
        if entry["bridge_id"] == bridge_id
    ]
    return entry


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda d: _selector(d, declarations.DISTRICT_POPULATION).update(
                year_relation={
                    "higher_period": "2024",
                    "lower_period": "2020",
                    "lower_gives": "shares",
                }
            ),
            "levels and not shares",
        ),
        (
            lambda d: _selector(d, declarations.COUNTY_POPULATION).pop("year_relation"),
            "must declare a year_relation",
        ),
        (
            lambda d: _selector(d, declarations.COUNTY_POPULATION).update(
                closure_rtol=1e-6
            ),
            "must agree on closure_rtol",
        ),
    ],
)
def test_only_the_county_population_selector_declares_a_year_relation(
    monkeypatch, change, message
) -> None:
    """A state's district rows are the sums of its districts' nested ACS age
    bands, of the state rows' year (microcosm#2036): their selector declares
    no year relation. The ladder gives the county shares, of 2020, as the
    county selector declares. The two divide one state row, with one closure
    tolerance."""

    nesting = declarations.us_population_nesting.__wrapped__()
    assert (nesting.higher_period, nesting.ladder_period) == ("2024", "2020")
    tampered = _tampered(change)
    monkeypatch.setattr(
        declarations, "load_us_cross_grain_declarations", lambda: tampered
    )
    with pytest.raises(ValueError, match=message):
        declarations.us_population_nesting.__wrapped__()


# --- One pass on the operator ------------------------------------------------


def _population_rows(*states: tuple[str, float, tuple[float, ...]]):
    """A state control row and its county rows, for each state."""

    rows, legs = [], {}
    for state, control, values in states:
        area = target_nesting.geography_id("state", state)
        rows.append(controls.SurfaceRow("state", area, "population", control))
        for index, value in enumerate(values, start=1):
            county = target_nesting.geography_id("county", f"{state}{index:03d}")
            legs[county] = area
            rows.append(controls.SurfaceRow("county", county, "population", value))
    return rows, legs


def test_a_pass_runs_on_the_operator_with_its_own_rule() -> None:
    rows, legs = _population_rows(("06", 100.0, (30.0, 20.0)), ("36", 8.0, (1.0, 3.0)))
    outcomes, receipt = target_nesting.run_pass(
        declarations.COUNTY_POPULATION,
        rows,
        bound_higher_targets=["population"],
        legs=legs,
    )
    assert [outcome.value for outcome in outcomes] == [
        100.0,
        60.0,
        40.0,
        8.0,
        2.0,
        6.0,
    ]
    assert [(outcome.status, outcome.parent) for outcome in outcomes] == [
        (controls.UNTOUCHED, None),
        (controls.RECONCILED, 0),
        (controls.RECONCILED, 0),
        (controls.UNTOUCHED, None),
        (controls.RECONCILED, 3),
        (controls.RECONCILED, 3),
    ]
    assert {outcome.control for outcome in outcomes[1:3]} == {EXACT_SIGNATURE_CONTROL}
    # One group for the quantity, one leg for each state, divided by the
    # operator's own rule.
    (group,) = receipt["groups"]
    assert (group["winning_grain"], group["lower_grain"]) == ("state", "county")
    assert sorted(leg["parent_geography_id"] for leg in group["legs"]) == [
        "state:06",
        "state:36",
    ]
    assert not [leg for leg in group["legs"] if "allocator" in leg]
    # The operator's own refusals reach the caller.
    rows, legs = _population_rows(("06", 2.0, (0.0, 0.0)))
    with pytest.raises(ValueError, match="vanishing lower-leg total"):
        target_nesting.run_pass(
            declarations.COUNTY_POPULATION,
            rows,
            bound_higher_targets=["population"],
            legs=legs,
        )


def test_the_operators_receipts_are_recorded_only_when_asked(tmp_path) -> None:
    rows, legs = _population_rows(("06", 100.0, (30.0, 20.0)))

    def run():
        return target_nesting.run_pass(
            declarations.COUNTY_POPULATION,
            rows,
            bound_higher_targets=["population"],
            legs=legs,
        )

    recorded = target_nesting.start_nesting_receipts()
    _outcomes, receipt = run()
    assert recorded == [
        {
            "pass": declarations.COUNTY_POPULATION,
            "operator_receipt": receipt,
        }
    ]

    path = target_nesting.write_nesting_receipts(tmp_path, recorded)
    assert path.name == target_nesting.NESTING_RECEIPTS_FILENAME
    written = json.loads(path.read_text())
    assert written["operator"] == "microcosm.build.cross_grain"
    assert written["declarations"] == "us/cross_grain_declarations.json"
    assert [entry["pass"] for entry in written["passes"]] == [
        declarations.COUNTY_POPULATION
    ]

    # A new record starts empty, and the earlier list gains nothing more.
    fresh = target_nesting.start_nesting_receipts()
    run()
    assert len(fresh) == 1 and len(recorded) == 1
    # After a stop, a pass records nothing.
    target_nesting.stop_nesting_receipts()
    run()
    assert len(fresh) == 1
