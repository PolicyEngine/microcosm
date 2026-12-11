"""The US products' declared target sets (microcosm#1728).

``us/spec/target_sets.yaml`` declares what the national release and the ACS local
release calibrate to. The engine-free tests check the declarations against
the tools. The pinned-feed tests prove that the declarations select the same
rows, in the same order, as the tool code they replace: each surface's count
and ``TargetRegistry.version`` (an order-sensitive content hash) were measured
on main ``0f963ac77`` before the change. They run only when
``MICROCOSM_US_CHRONICLE_FACTS`` points at the pinned feed.

The local ``age`` clause (microcosm#1528) came after that change: it has no
tool code to replace, and its pins (``PINNED_LOCAL_WITH_AGE``) were measured
on the pinned feed, whose scope lists the state age rows since that change.
The pins of the surfaces without it did not move.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from microcosm.build.us_runtime.fiscal_targets import (
    US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
)
from microcosm.build.us_runtime.target_sets import (
    CONGRESSIONAL_DISTRICT_PREDICATE,
    HELD_OUT_KNOWN_GAP_PREDICATE,
    LOCAL_PRODUCT,
    NATIONAL_PRODUCT,
    STATE_CD_RULE,
    require_declared_us_target_levels,
    us_target_set_declaration,
    us_target_set_declarations,
)
from microcosm.calibrate import TargetRegistry
from microcosm.calibrate.target_sets import (
    TargetLevelError,
    select_target_set,
    target_set_census,
    undeclared_cells,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

#: The level labels of US targets: the ledger compiler's
#: ``ledger_geography_level`` and the ladder's ``geography_level``.
US_LEVELS = {"country", "state", "congressional_district", "county"}

#: Each surface on the pinned feed: (count, TargetRegistry.version).
#: Measured again for the feed re-pin to Chronicle 13294b93 (microcosm#1760).
#: The district file there has no state or US row of its own, its newly read
#: measures are deferred, Historic Table 2 carries the state rows of
#: charitable contributions and the QBI deduction, and ``full`` nests its
#: district rows in the Historic Table 2 state row as ``state_cd`` does, so the
#: two give the same SOI rows. Measured again for decision 2 of that issue:
#: fifteen national SOI rows stop binding (microcosm#1243), and the state rows
#: of fourteen quantities, with the district rows under them, take the level of
#: the newer national control. Measured again for the rows that a known gap
#: holds out of ``national_state`` (102 rows; it was 6,301 at 66fca9192006).
#: Measured again for the shared rule of one target for each calibration
#: cell (review of microcosm#1791): Table 1.2 gives the TY2023 national
#: return count and adjusted gross income with the values of Table 1.1, so
#: those two cells keep one target each (28,101 and 6,199 before).
#: Measured again after the merge of microcosm#1905 (28,099 and 6,197
#: before): 53 CMS ACA rows come in (2 US, 51 state), and the 104 stale SOI
#: premium tax credit rows that the newer CMS ACA rows replace go out (2 US,
#: 102 state).
#: The feed's scope also lists the Census Vintage 2025 state age rows
#: (microcosm#1528; 816 rows more, at the same Chronicle commit). The national
#: compile and the local clauses ``snap``, ``medicaid`` and ``soi`` read none
#: of them, so the pins below are the ones measured without those rows.
PINNED_NATIONAL = {
    "full": (28_048, "129b1df58dee"),
    "national_state": (6_146, "5d9b9a958936"),
}
#: The rows that a known gap of us/cross_grain_declarations.json holds out of
#: the national solve, on the pinned feed: gap id -> rows.
PINNED_HELD_OUT = {
    "soi_state_charitable_rows_with_no_us_total_of_their_file": 102,
}
#: The local surfaces of ``--families snap,medicaid,soi``, the families before
#: microcosm#1528. Measured again when the ACS local compile stopped keeping
#: the stale SOI premium tax credit rows (microcosm#1720; 4,584, 255 and
#: 25,463 before): the CMS 2024 ACA rows supersede the 102 state rows, as in
#: the national build, and the local families have no cms_aca yet
#: (microcosm#1994), so ``totals`` keeps no SOI row.
PINNED_LOCAL = {
    "state": (4_482, "ae41a53d3d68"),
    "totals": (153, "b36bca3f10f8"),
    "full": (25_361, "980d84cc391c"),
    "state_cd": (25_361, "980d84cc391c"),
    "state_county": (4_482, "ae41a53d3d68"),
}
#: The Census Vintage 2025 state age groups: fifteen in each state and DC.
STATE_AGE_GROUPS = 765
#: The local surfaces of ``--families snap,medicaid,soi,age``, the default
#: since microcosm#1528: each mode's surface above, then the age groups.
#: Measured again after microcosm#1720, which takes the 102 state SOI premium
#: tax credit rows out of each surface above (5,349, 1,020 and 26,228 before).
PINNED_LOCAL_WITH_AGE = {
    "state": (5_247, "411494cb221c"),
    "totals": (918, "dfdfec16f1cc"),
    "full": (26_126, "404fd7443099"),
    "state_cd": (26_126, "404fd7443099"),
    "state_county": (5_247, "411494cb221c"),
}
#: The compiled targets of the local families that each local mode leaves out
#: because of their level, on the pinned feed: (family, level) -> targets.
#: No local mode keeps a country row. The ``state`` and ``state_county``
#: modes also leave out every district row of IRS SOI: the district file's
#: rows (50 bound measures x 436 districts).
_COUNTRY_ROWS_LEFT_OUT = {
    ("cms_medicaid", "country"): 3,
    # 387 before the rule of one target for each cell (two equal national
    # rows of Table 1.2 stop binding), 385 before the CMS ACA rows supersede
    # the two US SOI premium tax credit rows in the local compile too
    # (microcosm#1720).
    ("irs_soi", "country"): 383,
    ("usda_snap", "country"): 2,
}
_STATE_ROWS_LEFT_OUT = {
    **_COUNTRY_ROWS_LEFT_OUT,
    ("irs_soi", "congressional_district"): 21_800,
}
PINNED_LOCAL_LEVELS_LEFT_OUT = {
    "state": _STATE_ROWS_LEFT_OUT,
    "totals": _COUNTRY_ROWS_LEFT_OUT,
    "full": _COUNTRY_ROWS_LEFT_OUT,
    "state_cd": _COUNTRY_ROWS_LEFT_OUT,
    "state_county": _STATE_ROWS_LEFT_OUT,
}
#: With the age clause on, every local mode also leaves out the compile's 18
#: national age rows. The compile's 918 state rows of the Vintage 2024
#: five-year groups are at a level the clause keeps, so they are no level
#: record: the clause's record-set test leaves them to the national build.
_AGE_ROWS_LEFT_OUT = {("census_population", "country"): 18}
PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE = {
    mode: {**left_out, **_AGE_ROWS_LEFT_OUT}
    for mode, left_out in PINNED_LOCAL_LEVELS_LEFT_OUT.items()
}
#: What the ``ssa`` clause adds on the pinned feed when ``--families`` turns
#: it on (microcosm#1973): SSA's state SSI rows, 51 recipient counts and 51
#: payment totals, and, left out by level in every local mode, the SSA
#: country rows (six OASDI and SSI payment totals and three age bands). These
#: are the SSA cells of ``PINNED_NATIONAL_STATE_CENSUS``; no local surface
#: with the clause on has been measured on the feed.
PINNED_LOCAL_SSA_STATE_ROWS = {"ssi_recipients": 51, "ssi_state_payments": 51}
PINNED_LOCAL_SSA_LEVELS_LEFT_OUT = {("ssa", "country"): 9}
#: The national_state surface by family and level: every compiled family's
#: country and state rows; every district row is out, and so are the rows
#: that a known gap holds out (102 IRS SOI state rows).
PINNED_NATIONAL_STATE_CENSUS = {
    ("bea", "country"): 2,
    ("cbo", "country"): 5,
    ("census_population", "country"): 18,
    ("census_population", "state"): 918,
    ("cms_aca", "country"): 2,
    ("cms_aca", "state"): 153,
    ("cms_medicaid", "country"): 3,
    ("cms_medicaid", "state"): 132,
    ("cms_medicare", "country"): 1,
    ("federal_reserve", "country"): 1,
    ("hhs_acf_liheap", "country"): 1,
    ("hhs_acf_tanf", "country"): 1,
    ("hhs_acf_tanf", "state"): 29,
    ("irs_soi", "country"): 383,
    ("irs_soi", "state"): 4_227,
    ("jct", "country"): 11,
    ("ssa", "country"): 9,
    ("ssa", "state"): 102,
    ("state_income_tax", "state"): 44,
    ("usda_snap", "country"): 2,
    ("usda_snap", "state"): 102,
}
#: The ``state`` mode with the PUMA ladder's 487 state and district totals
#: (--geographies state,cd). Without the age clause it is microcosm#1728's
#: 4,867, 5,071 since the feed re-pin to Chronicle 13294b93 (204 Historic
#: Table 2 state rows more), and 4,969 since the CMS ACA rows supersede the
#: 102 state SOI premium tax credit rows (microcosm#1720). With the clause,
#: the default since microcosm#1528, the 765 age groups join and the 487
#: population rows take the Vintage 2025 levels: 5,734 targets (5,836 before
#: microcosm#1720). That registry's version is not pinned: it has not been
#: measured on the pinned ladder.
PINNED_LADDER_SHA256 = (
    "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8"
)
PINNED_LOCAL_WITH_POPULATION = (4_969, "33fd4adc0f92")
PINNED_LOCAL_DEFAULT_WITH_POPULATION_TARGETS = 5_734


def _load_tool(name: str):
    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def local_tool():
    return _load_tool("build_us_acs_local_release")


@pytest.fixture(scope="module")
def national_tool():
    return _load_tool("build_us_fiscal_refresh_release")


def _pinned_feed() -> str:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip(
            "set MICROCOSM_US_CHRONICLE_FACTS to the pinned consumer-facts feed"
        )
    return feed


# ---------------------------------------------------------------------------
# The declarations agree with the tools
# ---------------------------------------------------------------------------


def test_the_products_and_modes_are_the_tools_options(
    national_tool, local_tool
) -> None:
    declarations = us_target_set_declarations()
    national = declarations.product(NATIONAL_PRODUCT)
    local = declarations.product(LOCAL_PRODUCT)

    assert tuple(declarations.products) == (NATIONAL_PRODUCT, LOCAL_PRODUCT)
    assert national.option == "--target-surface"
    assert national.mode_names == national_tool.TARGET_SURFACE_MODES
    assert national.default_mode == national_tool.TARGET_SURFACE_FULL
    assert local.option == "--soi-mode"
    assert local.mode_names == local_tool.SOI_MODES
    assert local.default_mode == local_tool.DEFAULT_SOI_MODE
    base = ["--ledger-facts", "facts.jsonl", "--out", "release"]
    assert national_tool._parse_args(base).target_surface == national.default_mode
    for product in (national, local):
        assert (_TEST_PATHS.repository / product.tool).is_file(), product.tool


def test_every_local_mode_declares_the_families_option_clauses(
    local_tool, tmp_path: Path
) -> None:
    """``--families`` turns local clauses on by id, including explicit opt-ins."""

    args = local_tool._parse_args(
        [
            "--stage",
            "materialize",
            "--staging-h5",
            str(tmp_path / "staging.h5"),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--feed",
            str(tmp_path / "facts.jsonl"),
        ]
    )
    assert args.families == local_tool.DEFAULT_FAMILIES == "snap,medicaid,soi,age"
    # The families before microcosm#1528 are the default without ``age``.
    assert local_tool.LEGACY_FAMILIES == "snap,medicaid,soi"
    assert args.geographies == "state,cd"
    for mode in local_tool.SOI_MODES:
        declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
        opt_ins = ("ssa", "ny_place_shares") if mode == "state_county" else ("ssa",)
        assert declaration.clause_ids == (*args.families.split(","), *opt_ins), mode
        population = declaration.built_rows("population")
        assert population.option == "--geographies"
        assert set(args.geographies.split(",")) <= set(population.levels), mode
        # The age clause also moves the state totals to its own estimates.
        state_population = declaration.built_rows("state_population")
        assert state_population.option == "--families"
        assert dict(state_population.levels) == {local_tool.AGE_FAMILY: "state"}, mode
        assert state_population.family == population.family, mode


def test_the_feed_scope_lists_the_state_age_groups_the_default_families_read(
    local_tool,
) -> None:
    """The default ``--families`` turns the ``age`` clause on, and the tool
    refuses a feed without the clause's rows. So the feed scope lists the
    Census Vintage 2025 state age-group record set of each state and DC at the
    build period. A re-pin whose scope drops one fails here, with no feed and
    before a build."""

    from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL

    assert local_tool.AGE_FAMILY in local_tool.DEFAULT_FAMILIES.split(",")
    builder = _load_tool("build_us_chronicle_feed")
    scope = builder.load_scope(builder.default_scope_path())
    period = str(local_tool.PERIOD)
    namespace = f"census_pep.v2025.cy{period}.state_resident_population_age_bands."
    listed = {
        record_set_id.removeprefix(namespace): period_value
        for record_set_id, _period_type, period_value in scope["pairs"]
        if record_set_id.startswith(namespace)
    }
    assert listed == dict.fromkeys(US_STATE_FIPS_TO_POSTAL, period)


def test_the_declared_names_are_the_ones_the_code_uses(local_tool) -> None:
    declarations = us_target_set_declarations()
    assert declarations.level_rule.keys == (
        "ledger_geography_level",
        "geography_level",
    )
    # The rule is closed: the four US levels, and two keys that disagree are
    # refused. The loader holds every clause and built entry to these names.
    assert declarations.level_rule.values == frozenset(US_LEVELS)
    assert declarations.level_rule.conflict == "refuse"
    national_state = declarations.declaration(NATIONAL_PRODUCT, "national_state")
    assert national_state.compiled[0].exclude == (
        CONGRESSIONAL_DISTRICT_PREDICATE,
        HELD_OUT_KNOWN_GAP_PREDICATE,
    )
    for mode in ("state", "state_county"):
        clause = us_target_set_declaration(LOCAL_PRODUCT, mode).clause("soi")
        (prefix_test,) = [t for t in clause.metadata if t.kind == "not_prefix"]
        assert (
            prefix_test.value
            == local_tool.CONGRESSIONAL_DISTRICT_RECORD_SET_SPEC_PREFIX
        )
        assert prefix_test.value == local_tool.cd_surface.CD_FILE_RECORD_SET_SPEC_PREFIX
    state_cd = us_target_set_declaration(LOCAL_PRODUCT, "state_cd").clause("soi")
    assert state_cd.rule == STATE_CD_RULE
    for mode in local_tool.SOI_MODES:
        declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
        # The age clause keeps one record set of the feed, the one whose
        # all-ages rows the tool reads as the state totals.
        age = declaration.clause(local_tool.AGE_FAMILY)
        assert age == us_target_set_declaration(LOCAL_PRODUCT, "state").clause(
            local_tool.AGE_FAMILY
        ), mode
        (record_set_test,) = [t for t in age.metadata if t.kind == "equals"]
        assert record_set_test.key == "ledger_layout_record_set_spec_id"
        assert record_set_test.value == US_STATE_AGE_BAND_RECORD_SET_SPEC_ID
        assert age.families == frozenset({"census_population"})
        assert age.levels == frozenset({"state"})
        assert age.rule is None and not age.exclude
        # The tool spells the two sources of a state's population total. The
        # declaration names the same two, each with the option that gives it.
        assert declaration.built_rows("state_population").source == (
            f"{local_tool.CENSUS_STATE_POPULATION_SOURCE}, the all-ages rows of "
            "the ledger feed (--feed)"
        ), mode
        assert declaration.built_rows("population").source == (
            f"{local_tool.LADDER_POPULATION_SOURCE} (--ladder)"
        ), mode
    county = us_target_set_declaration(LOCAL_PRODUCT, "state_county")
    assert county.built_rows("acs_households").family == (
        local_tool.county_surface.ACS_HOUSEHOLDS_FAMILY
    )
    place_shares = county.built_rows("ny_place_share_cells")
    assert place_shares.option == "--families"
    assert dict(place_shares.levels) == {"ny_place_shares": "county"}
    for product in declarations.products.values():
        for declaration in product.modes.values():
            for clause in declaration.compiled:
                assert clause.levels is None or clause.levels <= US_LEVELS
            for built in declaration.built:
                assert set(built.levels.values()) <= US_LEVELS


def test_ladder_population_rows_have_the_declared_family_and_levels(
    local_tool,
) -> None:
    built = us_target_set_declaration(LOCAL_PRODUCT, "state").built_rows("population")
    level_rule = us_target_set_declarations().level_rule
    populations = {"state": {6: 39_000_000.0}, "cd": {601: 760_000.0}}

    specs = local_tool.ladder_population_target_specs(populations, ["state", "cd"])
    county = local_tool.county_surface.population_spec(
        "pop_county_06001", 1_600_000.0, period=local_tool.PERIOD
    )

    census = target_set_census((*specs, county), level_rule)
    assert census == {
        (built.family, built.levels["state"]): 1,
        (built.family, built.levels["cd"]): 1,
        (built.family, built.levels["county"]): 1,
    }


def _target_geography_level_before_the_declared_rule(spec) -> str:
    """``target_loss_weights.target_geography_level`` as it was in code, before
    it read the level rule of ``us/spec/target_sets.yaml`` (a verbatim copy)."""

    metadata = spec.metadata
    return str(
        metadata.get("ledger_geography_level")
        or metadata.get("geography_level")
        or "unspecified"
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"ledger_geography_level": "state"},
        {"geography_level": "county"},
        {"ledger_geography_level": "state", "geography_level": "state"},
        {"ledger_geography_level": "state", "geography_level": "county"},
        {"ledger_geography_level": "", "geography_level": "county"},
        {"ledger_geography_level": None, "geography_level": ""},
        {"ledger_geography_level": "parish"},
        {},
    ],
)
def test_the_target_loss_rows_read_the_declared_level_rule(metadata) -> None:
    """The declared rule's keys read a level as the target-loss code did.

    The target-loss rows read with no check, so the solve is never the step
    that refuses a target: a level that the closed rule refuses at the
    compile, and a row with no level, still have their old reading here."""

    from types import SimpleNamespace

    from microcosm.build.us_runtime.target_loss_weights import (
        target_geography_level,
    )
    from microcosm.build.us_runtime.target_sets import us_target_level

    spec = SimpleNamespace(name="row", family="irs_soi", metadata=metadata)

    assert (
        target_geography_level(spec)
        == us_target_level(spec)
        == _target_geography_level_before_the_declared_rule(spec)
    )


def _row(name: str, family: str, **metadata):
    from types import SimpleNamespace

    return SimpleNamespace(name=name, family=family, metadata=metadata)


def test_county_compiled_selection_is_identical_with_ny_place_shares_off(local_tool):
    mode = "state_county"
    declared = us_target_set_declaration(LOCAL_PRODUCT, mode)
    previous = replace(
        declared,
        compiled=tuple(
            clause
            for clause in declared.compiled
            if clause.clause_id != "ny_place_shares"
        ),
        built=tuple(
            entry
            for entry in declared.built
            if entry.built_id != "ny_place_share_cells"
        ),
    )
    rows = (
        _row("snap", "usda_snap", ledger_geography_level="state", state_fips="36"),
        _row(
            "soi",
            "irs_soi",
            ledger_geography_level="state",
            state_fips="36",
            ledger_layout_record_set_spec_id="irs_soi.historic_table_2.state_agi.v1",
        ),
        _row("left-out-soi", "irs_soi", ledger_geography_level="country"),
    )
    families = local_tool.DEFAULT_FAMILIES.split(",")
    before = select_target_set(previous, rows, clause_ids=families)
    after = select_target_set(declared, rows, clause_ids=families)
    assert before.specs == after.specs == rows[:2]
    assert before.left_out_by_level == after.left_out_by_level


def test_the_level_check_of_the_compile_takes_the_four_us_levels() -> None:
    """``require_declared_us_target_levels`` is the last step of
    ``compile_us_fiscal_target_registry``. It takes a compiled row (the
    Ledger's key) and a built row (the local key) at each declared level."""

    rows = [
        _row(f"{key}_{level}", "irs_soi", **{key: level})
        for key in ("ledger_geography_level", "geography_level")
        for level in sorted(US_LEVELS)
    ]
    require_declared_us_target_levels(rows)
    require_declared_us_target_levels(
        [
            _row(
                "both",
                "irs_soi",
                ledger_geography_level="state",
                geography_level="state",
            )
        ]
    )

    with pytest.raises(TargetLevelError) as refusal:
        require_declared_us_target_levels(
            [
                *rows,
                _row("puma_row", "census_population", ledger_geography_level="puma"),
                _row("no_level", "cms_medicaid"),
                _row(
                    "two_levels",
                    "irs_soi",
                    ledger_geography_level="state",
                    geography_level="county",
                ),
            ]
        )
    message = str(refusal.value)
    assert message.startswith("3 of the compiled US targets have a geography level")
    assert (
        "family 'census_population', the level 'puma' is not a declared level"
        in message
    )
    assert "family 'cms_medicaid', it has no level" in message
    assert "family 'irs_soi', its level keys disagree (county, state)" in message


FAMILY_CLAUSE = {
    "usda_snap": "snap",
    "cms_medicaid": "medicaid",
    "irs_soi": "soi",
    "census_population": "age",
    "ssa": "ssa",
}
#: The record set of a made state row, where a clause tests it: the SOI
#: clauses refuse the district file's prefix, and the age clause keeps one
#: record set.
_STATE_ROW_RECORD_SET = {"census_population": US_STATE_AGE_BAND_RECORD_SET_SPEC_ID}
#: The engine variable of a made state row, where a clause tests it: the SSA
#: clause keeps the rows bound to ssi.
_STATE_ROW_BASE_VARIABLE = {"ssa": "ssi"}


def test_each_local_mode_leaves_out_on_purpose_what_the_pinned_feed_leaves_out() -> (
    None
):
    """The declared ``left_out_levels`` are the levels that each local mode
    leaves out on the pinned feed with every clause on
    (``PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE`` and
    ``PINNED_LOCAL_SSA_LEVELS_LEFT_OUT``), and no other. So the selection,
    which refuses a level that no clause keeps or leaves out, does not refuse
    the pinned feed, and a new level in a later feed is a refusal until the
    declaration states it."""

    for mode, left_out_on_the_feed in PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE.items():
        declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
        declared = {
            (family, level)
            for family, clause_id in FAMILY_CLAUSE.items()
            for level in declaration.clause(clause_id).left_out_levels
        }
        assert declared == set(left_out_on_the_feed) | set(
            PINNED_LOCAL_SSA_LEVELS_LEFT_OUT
        ), mode
        for clause in declaration.compiled:
            assert all(clause.left_out_levels.values()), (mode, clause.clause_id)
    # The national modes keep every level, so they leave none out.
    for mode in us_target_set_declarations().product(NATIONAL_PRODUCT).mode_names:
        for clause in us_target_set_declaration(NATIONAL_PRODUCT, mode).compiled:
            assert clause.levels is None and not clause.left_out_levels


@pytest.mark.parametrize("mode", sorted(PINNED_LOCAL_LEVELS_LEFT_OUT))
def test_a_local_mode_refuses_a_row_at_a_level_it_does_not_state(mode) -> None:
    """A county row of a local family: no clause keeps the county level, and
    none leaves it out, so the selection stops. The local tool selects right
    after the compile, before it loads the staging frame."""

    declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
    state_rows = [
        _row(
            f"{family}_state",
            family,
            ledger_geography_level="state",
            state_fips="06",
            target_role="medicaid_enrollment",
            ledger_layout_record_set_spec_id=_STATE_ROW_RECORD_SET.get(
                family, "irs_soi.historic_table_2_state"
            ),
            base_variable=_STATE_ROW_BASE_VARIABLE.get(family),
        )
        for family in FAMILY_CLAUSE
    ]
    left_out_rows = [
        _row(f"{family}_country", family, ledger_geography_level="country")
        for family in FAMILY_CLAUSE
    ]
    rules = {STATE_CD_RULE: lambda specs: (specs, {})}

    kept = select_target_set(declaration, [*state_rows, *left_out_rows], rules=rules)
    assert [spec.name for spec in kept.specs] == [row.name for row in state_rows]
    assert dict(kept.left_out_by_level) == {
        (family, "country"): 1 for family in sorted(FAMILY_CLAUSE)
    }

    county = _row(
        "snap_county", "usda_snap", ledger_geography_level="county", state_fips="06"
    )
    with pytest.raises(TargetLevelError) as refusal:
        select_target_set(
            declaration, [*state_rows, *left_out_rows, county], rules=rules
        )
    assert (
        f"local/{mode}: 1 target(s) are at a level that no clause keeps and no "
        "clause leaves out on purpose" in str(refusal.value)
    )
    assert "family 'usda_snap', level 'county': 1 target(s) ('snap_county')" in str(
        refusal.value
    )
    # With --families medicaid the SNAP clause is off: the run names no SNAP row.
    select_target_set(
        declaration, [*state_rows, county], clause_ids=["medicaid"], rules=rules
    )

    # The age clause keeps the state level alone. A district age row is a
    # refusal until the clause states the district level, and it is no
    # refusal with the clause off (--families snap,medicaid,soi).
    district_age = _row(
        "age_district",
        "census_population",
        ledger_geography_level="congressional_district",
        state_fips="06",
        ledger_layout_record_set_spec_id=US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
    )
    with pytest.raises(TargetLevelError) as age_refusal:
        select_target_set(declaration, [*state_rows, district_age], rules=rules)
    assert (
        "family 'census_population', level 'congressional_district': 1 target(s) "
        "('age_district')" in str(age_refusal.value)
    )
    without_age = select_target_set(
        declaration,
        [*state_rows, district_age],
        clause_ids=["snap", "medicaid", "soi"],
        rules=rules,
    )
    assert [spec.name for spec in without_age.specs] == [
        row.name
        for row in state_rows
        if FAMILY_CLAUSE[row.family] in ("snap", "medicaid", "soi")
    ]
    # A state age row of another record set (the Vintage 2024 five-year groups
    # that the national build calibrates to) is at a level the clause keeps:
    # the record-set test leaves it out, with no refusal and no level record.
    other_vintage = _row(
        "v2024_state",
        "census_population",
        ledger_geography_level="state",
        state_fips="06",
        ledger_layout_record_set_spec_id=(
            "census_pep.v2024.state_resident_population_age.v1"
        ),
    )
    with_other = select_target_set(
        declaration, [*state_rows, other_vintage], rules=rules
    )
    assert [spec.name for spec in with_other.specs] == [row.name for row in state_rows]
    assert not with_other.left_out_by_level


@pytest.mark.parametrize("mode", sorted(PINNED_LOCAL_LEVELS_LEFT_OUT))
def test_the_ssa_clause_keeps_the_state_ssi_rows_and_no_age_band(mode) -> None:
    """microcosm#1973: ``ssa`` keeps SSA's state SSI recipient and payment
    rows, leaves its country rows out by level (the OASDI and SSI payment
    totals and the age bands), and keeps an age-band row out at any level.
    Its ``base_variable`` test keeps out a state row bound to another
    variable, such as an OASDI row. The default families leave the clause
    off: no SSA row is kept or counted."""

    def ssa(name, level, role, base_variable="ssi", **metadata):
        return _row(
            name,
            "ssa",
            ledger_geography_level=level,
            target_role=role,
            base_variable=base_variable,
            **metadata,
        )

    snap = _row("ca_snap", "usda_snap", ledger_geography_level="state", state_fips="06")
    rows = [
        snap,
        ssa("us_ssi_total", "country", "ssi_total"),
        ssa("ca_recipients", "state", "ssi_recipients", state_fips="06"),
        ssa("us_under_18", "country", "ssa_ssi_age_band_recipients"),
        ssa("ny_payments", "state", "ssi_state_payments", state_fips="36"),
        # No feed has a state age band; the role test keeps one out.
        ssa("ca_under_18", "state", "ssa_ssi_age_band_recipients", state_fips="06"),
        # A state row bound to another variable, such as an OASDI row, is at
        # a level the clause keeps: the base_variable test leaves it out,
        # with no refusal and no level record.
        ssa(
            "ca_oasdi",
            "state",
            "oasdi_benefits",
            base_variable="social_security",
            state_fips="06",
        ),
    ]
    rules = {STATE_CD_RULE: lambda specs: (specs, {})}
    declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
    clause = declaration.clause("ssa")
    assert clause.families == frozenset({"ssa"})
    assert clause.levels == frozenset({"state"})
    assert set(clause.left_out_levels) == {"country"}

    selection = select_target_set(
        declaration, rows, clause_ids=["snap", "ssa"], rules=rules
    )
    assert [spec.name for spec in selection.specs] == [
        "ca_snap",
        "ca_recipients",
        "ny_payments",
    ]
    assert dict(selection.clause_counts) == {"snap": 1, "ssa": 2}
    assert dict(selection.left_out_by_level) == {("ssa", "country"): 2}

    default = select_target_set(
        declaration, rows, clause_ids=["snap", "medicaid", "soi", "age"], rules=rules
    )
    assert [spec.name for spec in default.specs] == ["ca_snap"]
    assert dict(default.left_out_by_level) == {}


@pytest.mark.parametrize("mode", sorted(PINNED_LOCAL_LEVELS_LEFT_OUT))
def test_the_local_tool_refuses_a_families_id_its_mode_lacks(
    local_tool, monkeypatch, mode
) -> None:
    """microcosm#1973: an id that no clause has would turn nothing on, and
    the run would calibrate without the family it names. The tool refuses it
    before it reads the feed; the five declared ids reach the feed."""

    class FeedReachedError(Exception):
        pass

    def read_feed(*_args, **_kwargs):
        raise FeedReachedError

    monkeypatch.setattr(local_tool, "_ledger_feed_facts", read_feed)
    with pytest.raises(ValueError, match=r"--families names \['ssi'\], which no"):
        local_tool.state_admin_surface("facts.jsonl", ["snap", "ssi"], soi_mode=mode)
    with pytest.raises(FeedReachedError):
        local_tool.state_admin_surface(
            "facts.jsonl", ["snap", "medicaid", "soi", "age", "ssa"], soi_mode=mode
        )


def test_the_soi_predicate_is_the_declared_clause(local_tool) -> None:
    """``soi_surface_predicate`` reads the declaration, whatever the mode."""

    from types import SimpleNamespace

    ht2 = "irs_soi.historic_table_2.state_broad_totals.v1"
    rows = {
        "state_band": {
            "state_fips": "06",
            "ledger_geography_level": "state",
            "ledger_layout_record_set_spec_id": ht2,
            "target_role": "soi_fiscal_distribution",
        },
        "district": {
            "state_fips": "06",
            "ledger_geography_level": "congressional_district",
            "ledger_layout_record_set_spec_id": "irs_soi.congressional_district_2022.x",
            "target_role": "aca_ptc_returns",
        },
        "national": {
            "ledger_geography_level": "country",
            "ledger_layout_record_set_spec_id": ht2,
        },
    }
    expected = {
        "state": {"state_band"},
        "state_county": {"state_band"},
        "totals": {"district"},
        "full": {"state_band", "district"},
        "state_cd": {"state_band", "district"},
    }
    for mode, kept in expected.items():
        predicate = local_tool.soi_surface_predicate(mode)
        assert {
            name
            for name, metadata in rows.items()
            if predicate(SimpleNamespace(metadata=metadata))
        } == kept, mode


# ---------------------------------------------------------------------------
# On the pinned feed: the same rows in the same order as before the change
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pinned_compile(local_tool):
    feed = _pinned_feed()
    registry, _substitutions = local_tool._compiled_fiscal_registry(feed)
    return feed, registry


@pytest.fixture(scope="module")
def pinned_compile_with_state_age(local_tool):
    """The local compile with the Vintage 2025 state age groups (``age``)."""

    feed = _pinned_feed()
    registry, _substitutions = local_tool._compiled_fiscal_registry(
        feed, state_age_band_targets=True
    )
    return feed, registry


@pytest.fixture(scope="module")
def pinned_national_compile():
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.fiscal_targets import (
        compile_us_fiscal_target_registry,
    )
    from microcosm.build.us_runtime.medicaid_take_up import (
        apply_us_medicaid_enrollment_substitutions,
    )

    feed = _pinned_feed()
    facts = load_ledger_consumer_artifact(feed).facts
    crosswalk = load_congressional_district_vintage_crosswalk(
        default_congressional_district_vintage_crosswalk_path()
    )
    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        age_targets=True,
        congressional_district_vintage_crosswalk=crosswalk,
    )
    registry, _substitutions = apply_us_medicaid_enrollment_substitutions(registry)
    return feed, registry


def test_pinned_feed_levels_are_the_target_loss_levels(pinned_compile) -> None:
    """Every compiled target has the level the target-loss rows read
    (``target_loss_weights.target_geography_level``, microcosm#1729), and it
    names that level in the Ledger's key alone, so the two level keys of a
    compiled target cannot disagree."""

    from microcosm.build.us_runtime.target_loss_weights import (
        target_geography_level,
    )

    _feed, registry = pinned_compile
    rule = us_target_set_declarations().level_rule

    assert all(
        rule.level_of(spec)
        == target_geography_level(spec)
        == _target_geography_level_before_the_declared_rule(spec)
        for spec in registry.specs
    )
    assert {rule.level_of(spec) for spec in registry.specs} == {
        "country",
        "state",
        "congressional_district",
    }
    keys_held = {
        tuple(bool(spec.metadata.get(key)) for key in rule.keys)
        for spec in registry.specs
    }
    assert keys_held == {(True, False)}


def test_pinned_feed_national_surfaces_are_unchanged(
    pinned_national_compile, national_tool
) -> None:
    _feed, registry = pinned_national_compile
    assert len(registry.specs) == PINNED_NATIONAL["full"][0]

    for mode, (count, version) in PINNED_NATIONAL.items():
        kept, receipt = national_tool._select_target_surface(registry.specs, mode)
        assert (len(kept), TargetRegistry(list(kept), country="us").version) == (
            count,
            version,
        ), mode
        assert receipt["calibrated_targets"] == count
        declaration = us_target_set_declaration(NATIONAL_PRODUCT, mode)
        if mode == "national_state":
            census = target_set_census(kept, declaration.level_rule)
            assert census == PINNED_NATIONAL_STATE_CENSUS
            held_out = sum(PINNED_HELD_OUT.values())
            assert receipt["held_out_known_gap_targets"] == held_out
            assert receipt["dropped_congressional_district_targets"] == (
                len(registry.specs) - count - held_out
            )
        else:
            assert "held_out_known_gap_targets" not in receipt


def test_pinned_feed_holds_out_the_rows_of_a_known_gap(pinned_compile) -> None:
    """The hold-out finds its rows, and it is still needed.

    A hold-out is for rows that no rule can reconcile yet. The state rows of
    the charitable deduction wait for the US total of their own file, which
    the feed does not hold. A feed re-pin that brings it in moves this test:
    the quantity can then be a pair of the national-to-state pass.
    """

    from microcosm.build.us_runtime.cross_grain_declarations import (
        us_national_hold_outs,
    )
    from microcosm.build.us_runtime.fiscal_targets import (
        _soi_all_returns_total_key,
        us_target_is_held_out_known_gap,
    )

    _feed, registry = pinned_compile
    keys = {}
    for spec in registry.specs:
        key = _soi_all_returns_total_key(spec)
        if key is not None:
            keys.setdefault(key, []).append(spec)
    held = [spec for spec in registry.specs if us_target_is_held_out_known_gap(spec)]
    assert len(held) == sum(PINNED_HELD_OUT.values())
    measured = {}
    for hold in us_national_hold_outs():
        rows = [
            spec
            for measure in sorted(hold.measures)
            for spec in keys.get((hold.level, hold.record_set_family, measure), [])
        ]
        measured[hold.gap_id] = len(rows)
        assert all(us_target_is_held_out_known_gap(spec) for spec in rows)
    assert measured == PINNED_HELD_OUT
    # No district row is held out here: the district file is another record
    # set family, and the local surfaces keep the state rows as its parents.
    assert {spec.metadata["ledger_geography_level"] for spec in held} == {"state"}
    for measure in ("charitable_amount", "charitable_returns"):
        assert ("country", "historic_table_2", measure) not in keys
        assert len(keys[("state", "historic_table_2", measure)]) == 51


def test_pinned_feed_local_surfaces_are_unchanged(pinned_compile, local_tool) -> None:
    feed, registry = pinned_compile
    families = ["snap", "medicaid", "soi"]

    for mode, (count, version) in PINNED_LOCAL.items():
        surface = local_tool.state_admin_surface(feed, families, soi_mode=mode)
        specs = surface.registry.specs
        assert (len(specs), surface.registry.version) == (count, version), mode
        # Every compiled row of the three families is kept or is in the
        # record of the rows left out by level, with nothing else at a level
        # the mode does not list.
        left_out = {
            (record["family"], record["geography_level"]): record["targets"]
            for record in surface.levels_left_out
        }
        assert left_out == PINNED_LOCAL_LEVELS_LEFT_OUT[mode], mode
        assert len(left_out) == len(surface.levels_left_out), mode
        assert surface.soi_receipt["soi_mode"] == mode
        # ``state_cd`` and ``full`` run the district rule, whose receipt
        # counts its rows by kind.
        if mode not in ("state_cd", "full"):
            soi = sum(spec.family == "irs_soi" for spec in specs)
            assert surface.soi_receipt["counts"] == {"total": soi}

    # The shared selector, run directly on the compile (after the Medicaid
    # substitution), gives the same state surface as the tool.
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    direct = select_target_set(declaration, registry.specs, clause_ids=families).specs
    assert (
        TargetRegistry(list(direct), country="us").version == PINNED_LOCAL["state"][1]
    )


def test_pinned_feed_ssa_clause_adds_the_state_ssi_rows(
    pinned_compile_with_state_age, local_tool
) -> None:
    """microcosm#1973: with ``ssa`` on, a local surface is the default one
    (``age`` included) followed by SSA's 102 state SSI rows, and the SSA
    country rows are left out by level. Written without the feed at hand: the
    counts are the SSA cells of the national census, not a measurement of
    these surfaces."""

    feed, registry = pinned_compile_with_state_age
    families = [*local_tool.DEFAULT_FAMILIES.split(","), "ssa"]
    selected = {}
    for mode in ("state", "state_county"):
        count, version = PINNED_LOCAL_WITH_AGE[mode]
        declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
        selection = select_target_set(declaration, registry.specs, clause_ids=families)
        specs = selection.specs
        assert TargetRegistry(list(specs[:count]), country="us").version == version
        added = specs[count:]
        assert {spec.family for spec in added} == {"ssa"}, mode
        roles = Counter(spec.metadata["target_role"] for spec in added)
        assert dict(roles) == PINNED_LOCAL_SSA_STATE_ROWS, mode
        assert len({spec.metadata["state_fips"] for spec in added}) == 51, mode
        assert dict(selection.left_out_by_level) == {
            **PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE[mode],
            **PINNED_LOCAL_SSA_LEVELS_LEFT_OUT,
        }, mode
        selected[mode] = [spec.name for spec in specs]
    # The tool keeps the same rows: the County Files' mode, as the runbook runs it.
    surface = local_tool.state_admin_surface(feed, families, soi_mode="state_county")
    assert [spec.name for spec in surface.registry.specs] == selected["state_county"]


def test_pinned_feed_the_age_groups_join_the_compile_and_change_no_other_target(
    pinned_compile, pinned_compile_with_state_age, local_tool
) -> None:
    """``state_age_band_targets`` adds the 765 age groups that the declared
    ``age`` clause keeps. Every other target of the compile, and their order,
    is as without the flag."""

    _feed, plain = pinned_compile
    _feed, with_age = pinned_compile_with_state_age
    accepted = local_tool.state_age_predicate()

    groups = [spec for spec in with_age.specs if accepted(spec)]
    others = [spec for spec in with_age.specs if not accepted(spec)]
    assert len(groups) == STATE_AGE_GROUPS
    assert not any(accepted(spec) for spec in plain.specs)
    assert len(others) == len(plain.specs)
    assert TargetRegistry(others, country="us").version == plain.version
    # Each group is a state row of the Census population family, of one
    # record set, and a count: the target-loss rows read it as a count row.
    assert {
        (
            spec.family,
            spec.metadata["ledger_geography_level"],
            spec.metadata["ledger_layout_record_set_spec_id"],
            spec.metadata["ledger_measure_unit"],
        )
        for spec in groups
    } == {("census_population", "state", US_STATE_AGE_BAND_RECORD_SET_SPEC_ID, "count")}
    assert len({spec.metadata["state_fips"] for spec in groups}) == 51


def test_pinned_feed_local_surfaces_with_the_age_clause(
    pinned_compile_with_state_age, local_tool
) -> None:
    """``--families snap,medicaid,soi,age``, the default: each mode's surface
    without the clause, row for row, and then the 765 age groups."""

    feed, registry = pinned_compile_with_state_age
    families = local_tool.DEFAULT_FAMILIES.split(",")

    for mode, (count, version) in PINNED_LOCAL_WITH_AGE.items():
        surface = local_tool.state_admin_surface(feed, families, soi_mode=mode)
        specs = surface.registry.specs
        assert (len(specs), surface.registry.version) == (count, version), mode
        before, before_version = PINNED_LOCAL[mode]
        assert count == before + STATE_AGE_GROUPS, mode
        assert (
            TargetRegistry(list(specs[:before]), country="us").version == before_version
        ), mode
        assert {spec.family for spec in specs[before:]} == {"census_population"}, mode
        left_out = {
            (record["family"], record["geography_level"]): record["targets"]
            for record in surface.levels_left_out
        }
        assert left_out == PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE[mode], mode
        assert len(left_out) == len(surface.levels_left_out), mode
        # The state totals are the same estimates' all-ages rows: each
        # state's fifteen groups sum to its total.
        assert surface.age_receipt["targets"] == STATE_AGE_GROUPS, mode
        assert surface.age_receipt["record_set_spec_id"] == (
            US_STATE_AGE_BAND_RECORD_SET_SPEC_ID
        )
        assert len(surface.state_population_totals) == 51, mode
        assert sum(spec.value for spec in specs[before:]) == sum(
            surface.state_population_totals.values()
        ), mode

    # The shared selector, run directly on the compile with the age groups,
    # gives the same default surface as the tool.
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    direct = select_target_set(declaration, registry.specs, clause_ids=families).specs
    assert (
        TargetRegistry(list(direct), country="us").version
        == PINNED_LOCAL_WITH_AGE["state"][1]
    )


@pytest.mark.parametrize("with_age", [False, True], ids=["without_age", "default"])
def test_pinned_feed_local_state_mode_with_ladder_population(
    pinned_compile, local_tool, with_age
) -> None:
    """Runs when ``MICROCOSM_US_PUMA_LADDER_ARTIFACT`` names the pinned ladder.

    Without the age clause the registry is the pinned 4,969, row for row
    (microcosm#1728's 4,867 before the re-pin to Chronicle 13294b93, and
    5,071 before microcosm#1720). With it, the default since microcosm#1528,
    the 765 age groups join and the 487 population rows name the Vintage
    2025 estimates."""

    ladder = os.environ.get("MICROCOSM_US_PUMA_LADDER_ARTIFACT", "")
    if not ladder or not Path(ladder).exists():
        pytest.skip("set MICROCOSM_US_PUMA_LADDER_ARTIFACT to the PUMA ladder")
    assert hashlib.sha256(Path(ladder).read_bytes()).hexdigest() == PINNED_LADDER_SHA256
    feed, _registry = pinned_compile
    geographies = ["state", "cd"]
    families = (
        local_tool.DEFAULT_FAMILIES if with_age else local_tool.LEGACY_FAMILIES
    ).split(",")

    surface = local_tool.state_admin_surface(feed, families, soi_mode="state")
    totals = surface.state_population_totals
    assert (totals is not None) is with_age
    populations = local_tool.ladder_population(
        Path(ladder), sorted(set(geographies) | {"cd"}), state_totals=totals
    )
    joint = local_tool.require_one_label_per_geography(
        surface.registry, populations, geographies, census_state_totals=with_age
    )

    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    assert undeclared_cells(declaration, joint.specs) == {}
    population_rows = joint.specs[len(surface.registry.specs) :]
    assert len(population_rows) == 487
    if not with_age:
        assert (len(joint.specs), joint.version) == PINNED_LOCAL_WITH_POPULATION
        assert {spec.source for spec in population_rows} == {
            local_tool.LADDER_POPULATION_SOURCE
        }
        return
    assert len(joint.specs) == PINNED_LOCAL_DEFAULT_WITH_POPULATION_TARGETS
    assert {spec.source for spec in population_rows} == set(
        local_tool.CENSUS_POPULATION_SOURCES.values()
    )
