"""The US products' declared target sets (microcosm#1728).

``us/spec/target_sets.yaml`` declares what the national release and the ACS local
release calibrate to. The engine-free tests check the declarations against
the tools. The pinned-feed tests prove that the declarations select the same
rows, in the same order, as the tool code they replace: each surface's count
and ``TargetRegistry.version`` (an order-sensitive content hash) were measured
on main ``0f963ac77`` before the change. They run only when
``MICROCOSM_US_CHRONICLE_FACTS`` points at the pinned feed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from collections import Counter
from pathlib import Path

import pytest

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
PINNED_NATIONAL = {
    "full": (28_048, "129b1df58dee"),
    "national_state": (6_146, "5d9b9a958936"),
}
#: The rows that a known gap of us/cross_grain_declarations.json holds out of
#: the national solve, on the pinned feed: gap id -> rows.
PINNED_HELD_OUT = {
    "soi_state_charitable_rows_with_no_us_total_of_their_file": 102,
}
PINNED_LOCAL = {
    "state": (4_584, "87e120627519"),
    "totals": (255, "90e0995f7349"),
    "full": (25_463, "f13dbab3dba0"),
    "state_cd": (25_463, "f13dbab3dba0"),
    "state_county": (4_584, "87e120627519"),
}
#: The compiled targets of the local families that each local mode leaves out
#: because of their level, on the pinned feed: (family, level) -> targets.
#: No local mode keeps a country row. The ``state`` and ``state_county``
#: modes also leave out every district row of IRS SOI: the district file's
#: rows (50 bound measures x 436 districts).
_COUNTRY_ROWS_LEFT_OUT = {
    ("cms_medicaid", "country"): 3,
    # 387 before the rule of one target for each cell (two equal national
    # rows of Table 1.2 stop binding).
    ("irs_soi", "country"): 385,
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
#: The local default with the PUMA ladder's state and district totals
#: (--geographies state,cd): microcosm#1728's 4,867, and 5,071 since the feed
#: re-pin to Chronicle 13294b93 (204 Historic Table 2 state rows more).
PINNED_LADDER_SHA256 = (
    "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8"
)
PINNED_LOCAL_DEFAULT_WITH_POPULATION = (5_071, "8f515ec0b209")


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
    """``--families`` turns the local clauses on by id. Its default names all
    but ``ssa``, SSA's state SSI rows, which a run asks for (microcosm#1973)."""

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
    assert args.families == "snap,medicaid,soi"
    assert args.geographies == "state,cd"
    for mode in local_tool.SOI_MODES:
        declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
        assert declaration.clause_ids == (*args.families.split(","), "ssa"), mode
        population = declaration.built_rows("population")
        assert population.option == "--geographies"
        assert set(args.geographies.split(",")) <= set(population.levels), mode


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
    county = us_target_set_declaration(LOCAL_PRODUCT, "state_county")
    assert county.built_rows("acs_households").family == (
        local_tool.county_surface.ACS_HOUSEHOLDS_FAMILY
    )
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
    "ssa": "ssa",
}


def test_each_local_mode_leaves_out_on_purpose_what_the_pinned_feed_leaves_out() -> (
    None
):
    """The declared ``left_out_levels`` are the levels that each local mode
    leaves out on the pinned feed (``PINNED_LOCAL_LEVELS_LEFT_OUT``, and
    ``PINNED_LOCAL_SSA_LEVELS_LEFT_OUT`` with the ``ssa`` clause on), and no
    other. So the selection, which refuses a level that no clause keeps or
    leaves out, does not refuse the pinned feed, and a new level in a later
    feed is a refusal until the declaration states it."""

    for mode, left_out_on_the_feed in PINNED_LOCAL_LEVELS_LEFT_OUT.items():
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
            ledger_layout_record_set_spec_id="irs_soi.historic_table_2_state",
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


@pytest.mark.parametrize("mode", sorted(PINNED_LOCAL_LEVELS_LEFT_OUT))
def test_the_ssa_clause_keeps_the_state_ssi_rows_and_no_age_band(mode) -> None:
    """microcosm#1973: ``ssa`` keeps SSA's state SSI recipient and payment
    rows, leaves its country rows out by level (the OASDI and SSI payment
    totals and the age bands), and keeps an age-band row out at any level.
    The default families leave the clause off: no SSA row is kept or
    counted."""

    def ssa(name, level, role, **metadata):
        return _row(
            name, "ssa", ledger_geography_level=level, target_role=role, **metadata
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
        declaration, rows, clause_ids=["snap", "medicaid", "soi"], rules=rules
    )
    assert [spec.name for spec in default.specs] == ["ca_snap"]
    assert dict(default.left_out_by_level) == {}


@pytest.mark.parametrize("mode", sorted(PINNED_LOCAL_LEVELS_LEFT_OUT))
def test_the_local_tool_refuses_a_families_id_its_mode_lacks(
    local_tool, monkeypatch, mode
) -> None:
    """microcosm#1973: an id that no clause has would turn nothing on, and
    the run would calibrate without the family it names. The tool refuses it
    before it compiles; the four declared ids reach the compile."""

    class CompileReachedError(Exception):
        pass

    def compiled(*_args, **_kwargs):
        raise CompileReachedError

    monkeypatch.setattr(local_tool, "_compiled_fiscal_registry", compiled)
    with pytest.raises(ValueError, match=r"--families names \['ssi'\], which no"):
        local_tool.state_admin_surface("facts.jsonl", ["snap", "ssi"], soi_mode=mode)
    with pytest.raises(CompileReachedError):
        local_tool.state_admin_surface(
            "facts.jsonl", ["snap", "medicaid", "soi", "ssa"], soi_mode=mode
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
    pinned_compile, local_tool
) -> None:
    """microcosm#1973: with ``ssa`` on, a local surface is the default one
    followed by SSA's 102 state SSI rows, and the SSA country rows are left
    out by level. Written without the feed at hand: the counts are the SSA
    cells of the national census, not a measurement of these surfaces."""

    feed, registry = pinned_compile
    families = ["snap", "medicaid", "soi", "ssa"]
    selected = {}
    for mode in ("state", "state_county"):
        count, version = PINNED_LOCAL[mode]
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
            **PINNED_LOCAL_LEVELS_LEFT_OUT[mode],
            **PINNED_LOCAL_SSA_LEVELS_LEFT_OUT,
        }, mode
        selected[mode] = [spec.name for spec in specs]
    # The tool keeps the same rows: the County Files' mode, as the runbook runs it.
    surface = local_tool.state_admin_surface(feed, families, soi_mode="state_county")
    assert [spec.name for spec in surface.registry.specs] == selected["state_county"]


def test_pinned_feed_local_default_with_ladder_population_is_pinned(
    pinned_compile, local_tool
) -> None:
    """Runs when ``MICROCOSM_US_PUMA_LADDER_ARTIFACT`` names the pinned ladder."""

    ladder = os.environ.get("MICROCOSM_US_PUMA_LADDER_ARTIFACT", "")
    if not ladder or not Path(ladder).exists():
        pytest.skip("set MICROCOSM_US_PUMA_LADDER_ARTIFACT to the PUMA ladder")
    assert hashlib.sha256(Path(ladder).read_bytes()).hexdigest() == PINNED_LADDER_SHA256
    feed, _registry = pinned_compile
    geographies = ["state", "cd"]

    surface = local_tool.state_admin_surface(
        feed, ["snap", "medicaid", "soi"], soi_mode="state"
    )
    populations = local_tool.ladder_population(
        Path(ladder), sorted(set(geographies) | {"cd"})
    )
    joint = local_tool.require_one_label_per_geography(
        surface.registry, populations, geographies
    )

    assert (len(joint.specs), joint.version) == PINNED_LOCAL_DEFAULT_WITH_POPULATION
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    assert undeclared_cells(declaration, joint.specs) == {}
