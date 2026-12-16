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

The local ``aca`` clause (microcosm#1994) came after both. It adds the 51
state CMS 2024 APTC recipient rows after the age groups, before the county
mode's county rows and the population rows, so each default surface without
them is the pinned surface with the age clause, row for row. Its counts
(``PINNED_LOCAL_DEFAULT``) were measured on the pinned feed with the SNAP
persons rows of microcosm#1850, except the county mode's, which needs the
county facts. The default surfaces' versions are not pinned: each is the
pinned surface with the age clause, then the 51 rows of the stage's table.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from collections import Counter
from pathlib import Path

import pytest

from microcosm.build.us_runtime import target_nesting
from microcosm.build.us_runtime.fiscal_targets import (
    US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
)
from microcosm.build.us_runtime.target_sets import (
    CONGRESSIONAL_DISTRICT_PREDICATE,
    LOCAL_PRODUCT,
    NATIONAL_PRODUCT,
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
from test_support.microcosm_build import us_population_tier
from test_support.microcosm_build.us_fiscal_targets import (
    _cms_aptc_recipients_fact,
    _cms_avg_monthly_fact,
    _cms_marketplace_enrollment_fact,
    packaged_reference_facts,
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
#: those two cells keep one target each (28,101 and 6,199 before). Measured
#: again for the re-pin to Chronicle e24e290e (microcosm#1760): three
#: Schedule A items are pairs of the national-to-state pass under Table 2.1,
#: so four Historic Table 2 US rows stop binding (28,099 and 6,197 before),
#: and the 102 charitable state rows that a known gap held out of
#: national_state bind again, at the national level. Measured again for the
#: one call of microcosm#1760 over the SOI country, state and district rows:
#: the compile nests every district row in its state row, so national
#: ``full`` binds no district row raw, and 921 district rows leave it
#: (28,095 before): 441 in the states that are at-large on the source plan,
#: the 436 rows of the filer count, whose state and US rows the compile then
#: dropped, and 44 rows of states whose factor is outside the bridge's band
#: (27,174 ``e7d30aa39523`` and 6,295 ``c4f3666efca6``). Measured again when
#: the compile kept the filer count's Historic Table 2 state rows and its US
#: row (ruled 7 December 2026): ``full`` gains those 52 rows and the 427
#: district rows that nest in them; ``national_state`` gains the 52.
#: Measured again for the move of the SOI state, US and district rows to tax
#: year 2023 (microcosm#1760; 27,653 ``a2c0261bfc3a`` and 6,347
#: ``90acdb8028d1`` before): the state AGI-band package splits the top band of
#: taxable interest at $1 million (102 state rows more), and the district file
#: of tax year 2023 has no EITC amount (427 rows fewer), Montana's two
#: districts nest (98 more) and 34 district rows are outside the band, not 44
#: (10 more).
#: Measured again when rows 1 to 3 of microcosm#1760 joined the one call
#: (``bdd8f541c79e`` and ``4c88dc9efc48`` before): the same targets bind, the
#: taxable-interest slices move in the last bits, and the metadata of the
#: capital-gains, taxable-interest and state AGI band rows moves.
#: Measured again after the merge of microcosm#1905 (``3597bda1b526`` and
#: ``a23a596c09e5`` before): 53 CMS ACA rows come in (2 US, 51 state), and
#: the 104 stale SOI premium tax credit rows that the newer CMS ACA rows
#: replace go out (2 US, 102 state).
#: Measured again when the earned income credit took the level of Table 2.5
#: (fix 3 of microcosm#1760; ``cb3e4f39156e`` and ``05a49010dfa4`` before):
#: the 34 filing-season rows and the 2 Historic Table 2 US rows of the credit
#: leave both surfaces, and the credit's state rows and district counts take
#: the factors of their Table 2.5 pairs.
#: Measured again when one national row holds each column (fixes 1, 3 and 4
#: of microcosm#1760; ``b6966485f127`` and ``a8805987b7ec`` before): 9 US
#: rows leave both surfaces (the 7 Table 4.3 rows of the returns excluding
#: dependents, the US row of the credit for three or more children and the
#: Table 2.1 itemized total), and the rows that hold their columns name them.
#: Measured again for the merge of main with the Census Vintage 2025 state age
#: rows (microcosm#1528; 816 feed rows more, at the same Chronicle commit): the
#: national compile reads none of them, so no count and no version moves.
#: Measured again for the re-pin to Chronicle 00151520 (microcosm#1760;
#: ``0556df040b7f`` and ``13c14c2ccffd`` before): the 7 Table 1.4 rows of
#: chronicle#463 bind in place of the 2 Table 4.3 rows of taxable interest and
#: 5 Historic Table 2 US rows (ordinary and qualified dividends, the returns
#: with taxable income), so no count moves, and the state, band and district
#: rows of the seven quantities take the level of their Table 1.4 rows.
#: Measured again for the FNS average monthly SNAP persons of microcosm#1850
#: (27,340 ``af4c8262dad1`` and 6,353 ``2d3b382a0cdd`` before): its 51 state
#: rows and its US row bind both surfaces, tied by the subset relation that
#: ``us/cross_grain_declarations.json`` declares for them, as for the
#: household rows.
#: Measured again on main with two changes that move only the metadata of
#: SOI rows (15 December 2026; ``30585d8d26ed`` and ``d6c696d8162c`` before,
#: which microcosm#1228 had moved to ``c473fea63762`` and ``660a176b4ddf`` in
#: ``test_us_fiscal_targets.py`` only): the six signed net-income measures of
#: microcosm#1228 read their model variables from one source concept, and
#: the income tax after credits rows of microcosm#1539 (A06500 and N06500)
#: take Form 1040 line 22 as ``income_tax_after_nonrefundable_credits`` in
#: place of ``income_tax``. No count moves.
#: Measured again for microcosm#1248 (16 December 2026; ``6e33ee1745a4`` and
#: ``f99aec47ad30`` before): aging model 1.3.0 ages the four TY2023 Table 1.4
#: partnership and S corporation rows on CBO net business income, the series
#: of the other business income rows (ruling R6). Those four values move, and
#: the model's version moves the metadata of every aged row. No count moves.
PINNED_NATIONAL = {
    "full": (27_392, "8e2d6233eff2"),
    "national_state": (6_405, "7fac1ed455ad"),
}
#: The versions of ``full`` and ``state_cd`` were measured again for the one
#: call (``4b25bbad85bf`` before): the counts and the values hold (8,444
#: district values move by 7.0e-16 at most), and the district rows' metadata
#: moves. ``cross_grain_value_before`` and ``cross_grain_factor`` are read
#: before aging and before any pair's factor, the taxable-interest district
#: rows take their state row's rebase and period keys, and the keys of the
#: retired rules leave. Measured again for the filer count's rows (7 December
#: 2026, 4,584 ``e610833b933c`` and 25,463 ``8eb0420a9e92`` before): every
#: mode with state rows gains its 51 state rows, and ``full`` and
#: ``state_cd`` its 427 district rows. Measured again for the move to tax
#: year 2023 (4,635 ``6dbcf385f957``, 255 ``90e0995f7349`` and 25,941
#: ``f90c724d6b31`` before): every mode with state rows gains the 102 state
#: rows of the split taxable-interest band, ``full`` and ``state_cd`` lose 319
#: district rows, and the values move, ``totals``' too. Measured again when
#: rows 1 to 3 joined the one call (4,737 ``bb83bc2d3fb4`` and 25,724
#: ``97a516117559`` before): no count moves, and ``totals`` keeps its version.
#: ``state_county`` was the ``state`` surface, as the tool built its county
#: rows after the selection. The compile makes them now, from the county
#: facts that a county run passes (microcosm#1760): the mode binds the
#: ``state`` rows, then 6,286 SOI county rows and 3,195 ACS households rows.
#: Measured again for fix 3 of microcosm#1760 (``c8306bbabe8d``,
#: ``0812d5616e6b`` and ``2bae0c9f6c4b`` before): the state rows of the earned
#: income credit and the district counts take the factors of their Table 2.5
#: pairs. No count moves, and ``totals`` keeps its version. One national row
#: for each column (fixes 1, 3 and 4) moves no local version: no local mode
#: binds a country row.
#: Measured again for the merge of main (microcosm#1720 and microcosm#1528;
#: 4,737 ``80e1c035bea8``, 255 ``f22a85a75c13``, 25,724 ``fcb7c83626a1`` and
#: 14,218 ``ada448ae1163`` before): the CMS 2024 ACA rows supersede the 102
#: state SOI premium tax credit rows in the local compile too, as in the
#: national build, and the local families have no cms_aca yet
#: (microcosm#1994), so ``totals`` keeps no SOI row. The local compile also
#: holds the 765 Census Vintage 2025 state age groups now; these surfaces of
#: ``--families snap,medicaid,soi`` leave them out.
#: Measured again for the re-pin to Chronicle 00151520 (``3521d2a44213``,
#: ``733b82385714`` and ``dcba94268b1e`` before): the state rows of the seven
#: Table 1.4 pairs, and the district rows of taxable interest and of the four
#: dividend measures, take the level of their Table 1.4 rows. No count moves,
#: and ``totals`` keeps its version.
#: microcosm#1994 retired the ``totals`` mode (153 targets, ``b36bca3f10f8``,
#: at its last measure) and binds the CMS rows with the ``aca`` clause, which
#: these families leave off.
#: Measured again for microcosm#1850 (4,635 ``00ca78db03e7`` and 25,622
#: ``8c1c9532369d`` before): the ``snap`` clause keeps the 51 state rows of
#: the FNS average monthly SNAP persons and leaves out their US row by
#: level. ``state_county`` is not measured again: that needs the pinned
#: county facts. Its pins are those from before microcosm#1850; its surface
#: now has 51 rows more, and its version moves.
#: Measured again for microcosm#1228 and microcosm#1539, as for the national
#: surfaces (``aa036d13e8f6`` and ``a580291fa873`` before): no count moves.
#: ``state_county`` is not measured again, and its version moves too.
#: Measured again for microcosm#1248, as for the national surfaces
#: (``33c321d9b3f8`` and ``a6a428f4eb44`` before): no local mode binds the
#: four national rows, so only the metadata of the aged rows moves. No count
#: moves. ``state_county`` is measured again too, on the pinned county facts
#: (14,116 ``e4a55cd33508`` before): it gains the 51 state rows of the SNAP
#: persons of microcosm#1850.
PINNED_LOCAL = {
    "state": (4_686, "2e8ac62b651a"),
    "full": (25_673, "0eaf31ee76d2"),
    "state_cd": (25_673, "0eaf31ee76d2"),
    "state_county": (14_167, "39a6b53a325b"),
}
#: The Census Vintage 2025 state age groups: fifteen in each state and DC.
STATE_AGE_GROUPS = 765
#: The local surfaces of ``--families snap,medicaid,soi,age``, the default
#: from microcosm#1528 to microcosm#1994: each mode's surface above, then the
#: age groups. Measured again for the re-pin to Chronicle 00151520, as above
#: (``d2e5028aedc9``, ``29fff010c508`` and ``80acb104fc40`` before), and for
#: microcosm#1850, as above (5,400 ``c08a7f6ff7b2`` and 26,387
#: ``d8a34bce28ac`` before; ``state_county`` not again). Measured again for
#: microcosm#1228 and microcosm#1539, as above (``b324084cafb9`` and
#: ``0dc288d7b841`` before; ``state_county`` not again). Measured again for
#: microcosm#1248, as above (``adf6b5bf947c``, ``0cb1b8098f3f`` and 14,881
#: ``d82bfb76ea45`` before).
PINNED_LOCAL_WITH_AGE = {
    "state": (5_451, "36259dc20dae"),
    "full": (26_438, "82a7f3113b10"),
    "state_cd": (26_438, "82a7f3113b10"),
    "state_county": (14_932, "9631ef10e5ea"),
}
#: The CMS 2024 Marketplace APTC recipients of each state and DC: the rows of
#: the ``aca`` clause (microcosm#1994), and of the ACS ACA take-up stage's
#: table.
STATE_APTC_RECIPIENT_ROWS = 51
#: The local surfaces of ``--families snap,medicaid,soi,age,aca``, the default
#: since microcosm#1994: each mode's surface with the age clause, row for row,
#: with the 51 state APTC recipient rows after the age groups (and before the
#: county mode's county rows). Measured on the pinned feed with the SNAP
#: persons rows of microcosm#1850 (see the module docstring); ``state_county``
#: measured again for microcosm#1248 on the pinned county facts (14,932
#: before, from before those rows).
PINNED_LOCAL_DEFAULT = {
    "state": 5_502,
    "full": 26_489,
    "state_cd": 26_489,
    "state_county": 14_983,
}
#: The compiled targets of the local families that each local mode leaves out
#: because of their level, on the pinned feed: (family, level) -> targets.
#: No local mode keeps a country row. The ``state`` and ``state_county``
#: modes also leave out every district row of IRS SOI: the district file's
#: rows that the compile nests (21,800 before the one call of microcosm#1760:
#: 50 bound measures x 436 districts; 20,879 before the filer count's rows;
#: 21,306 before the move to tax year 2023).
_COUNTRY_ROWS_LEFT_OUT = {
    ("cms_medicaid", "country"): 3,
    # 387 before the rule of one target for each cell (two equal national
    # rows of Table 1.2 stop binding), 385 before the re-pin to Chronicle
    # e24e290e (four Historic Table 2 US rows stop binding beside Table 2.1),
    # 381 before the filer count's US row (7 December 2026), and 382 before
    # fix 3 of microcosm#1760 (the 34 filing-season rows and the 2 Historic
    # Table 2 US rows of the earned income credit leave), and 346 before one
    # national row held each column (9 US rows leave), and 337 before the CMS
    # ACA rows superseded the two US SOI premium tax credit rows in the local
    # compile too (microcosm#1720).
    ("irs_soi", "country"): 335,
    # 2 before the US row of the SNAP persons (microcosm#1850).
    ("usda_snap", "country"): 3,
}
_STATE_ROWS_LEFT_OUT = {
    **_COUNTRY_ROWS_LEFT_OUT,
    ("irs_soi", "congressional_district"): 20_987,
}
PINNED_LOCAL_LEVELS_LEFT_OUT = {
    "state": _STATE_ROWS_LEFT_OUT,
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
#: With the aca clause on too, every local mode also leaves out the compile's
#: two US rows of ``cms_aca``: the APTC recipients and outlays that it sums
#: from the 51 states. Its other state rows, the derived outlays and the
#: Marketplace enrollment, are at a level the clause keeps, so they are no
#: level record: the clause's role test leaves them to the national build.
_ACA_ROWS_LEFT_OUT = {("cms_aca", "country"): 2}
PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT = {
    mode: {**left_out, **_ACA_ROWS_LEFT_OUT}
    for mode, left_out in PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE.items()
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
#: country and state rows; every district row is out.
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
    ("irs_soi", "country"): 335,
    ("irs_soi", "state"): 4_482,
    ("jct", "country"): 11,
    ("ssa", "country"): 9,
    ("ssa", "state"): 102,
    ("state_income_tax", "state"): 44,
    # 2 and 102 before the SNAP persons rows (microcosm#1850).
    ("usda_snap", "country"): 3,
    ("usda_snap", "state"): 153,
}
#: The local default with the PUMA ladder's state and district totals
#: (--geographies state,cd): microcosm#1728's 4,867, 5,071 since the feed
#: re-pin to Chronicle 13294b93 (204 Historic Table 2 state rows more),
#: 5,122 since the filer count's 51 state rows (7 December 2026), and 5,224
#: since the move to tax year 2023 (102 state rows of the split
#: taxable-interest band). Its version moved when rows 1 to 3 joined the one
#: call (``cb4444c1688e`` before), and again when the compile made the
#: population rows from the ladder (``567361a8f309`` before): each state's
#: total is the sum of its Census PEP age rows and each district row its
#: ladder share (decision 4 of microcosm#1760), and for fix 3 of
#: microcosm#1760 (``476d012a5fef`` before): the state rows of the earned
#: income credit take the factors of their Table 2.5 pairs. No count moves.
#: Measured again for the merge of main (microcosm#1720 and microcosm#1528;
#: 5,224 ``83b363058bcf`` before): the 102 state SOI premium tax credit rows
#: leave, and each state's population total is the sum of its Census Vintage
#: 2025 age groups (July 1, 2024), the newest estimate that the compile holds,
#: with its districts' ladder shares of it. With the ``age`` clause, the
#: default from microcosm#1528 to microcosm#1994, the 765 age groups join.
#: Measured again for the re-pin to Chronicle 00151520 (``d115b3bb9006`` and
#: ``2f7f840fdae4`` before): the state rows of the seven Table 1.4 pairs take
#: their level. No count moves. Measured again for microcosm#1850 (5,122
#: ``8cb56576e3ee`` and 5,887 ``9b05e4bf4816`` before): the 51 state rows of
#: the SNAP persons join. The default's ``aca`` clause adds the 51 state
#: APTC recipient rows before the population rows (microcosm#1994): 5,989
#: targets. That registry's version is not pinned: without the 51 rows it
#: is the registry with the age clause, row for row. Measured again for
#: microcosm#1228 and microcosm#1539, as for the national surfaces
#: (``1a03d4ea6c4a`` and ``23632378682b`` before). No count moves. Measured
#: again for microcosm#1248, as for the local surfaces (``c62222dd1acb`` and
#: ``f9da523120ca`` before). No count moves.
PINNED_LADDER_SHA256 = (
    "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8"
)
PINNED_LOCAL_WITH_POPULATION = (5_173, "9611b0d0c1e2")
PINNED_LOCAL_WITH_AGE_AND_POPULATION = (5_938, "10ccfc08019a")
PINNED_LOCAL_DEFAULT_WITH_POPULATION_TARGETS = 5_989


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
    assert args.families == local_tool.DEFAULT_FAMILIES == "snap,medicaid,soi,age,aca"
    # Every family clause but ssa, which a run asks for (microcosm#1973).
    assert (
        *args.families.split(","),
        local_tool.SSA_FAMILY,
    ) == local_tool.FAMILY_CLAUSES
    # The families before microcosm#1528 are the default without ``age`` and
    # ``aca`` (microcosm#1994).
    assert local_tool.LEGACY_FAMILIES == "snap,medicaid,soi"
    assert args.geographies == "state,cd"
    population = tuple(local_tool.POPULATION_CLAUSES.values())
    for mode in local_tool.SOI_MODES:
        declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
        families = len(local_tool.FAMILY_CLAUSES)
        assert declaration.clause_ids[:families] == local_tool.FAMILY_CLAUSES, mode
        # The county mode's county clauses are always on (microcosm#1760),
        # and --geographies turns on the population clause of each level that
        # it names (decision 4). No mode builds rows of its own.
        county = ("county_soi", "acs_households") if mode == "state_county" else ()
        assert declaration.clause_ids[families:] == (*county, *population), mode
        assert declaration.built == (), mode
    assert set(args.geographies.split(",")) <= set(local_tool.POPULATION_CLAUSES)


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


def test_the_declared_names_are_the_ones_the_code_uses(
    local_tool, national_tool
) -> None:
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
    assert national_state.compiled[0].exclude == (CONGRESSIONAL_DISTRICT_PREDICATE,)
    for mode in ("state", "state_county"):
        clause = us_target_set_declaration(LOCAL_PRODUCT, mode).clause("soi")
        (prefix_test,) = [t for t in clause.metadata if t.kind == "not_prefix"]
        assert (
            prefix_test.value
            == local_tool.CONGRESSIONAL_DISTRICT_RECORD_SET_SPEC_PREFIX
        )
        assert prefix_test.value == local_tool.cd_surface.CD_FILE_RECORD_SET_SPEC_PREFIX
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
        # The aca clause keeps the role whose state table the ACS ACA take-up
        # stage meets (microcosm#1994): the fiscal lane's APTC recipient
        # table, which the stage reads with the same release tool.
        aca = declaration.clause(local_tool.ACA_FAMILY)
        assert aca == us_target_set_declaration(LOCAL_PRODUCT, "state").clause(
            local_tool.ACA_FAMILY
        ), mode
        assert aca.families == frozenset({"cms_aca"})
        assert aca.levels == frozenset({"state"})
        assert aca.rule is None and not aca.exclude
        (role_test,) = [t for t in aca.metadata if t.kind == "equals"]
        assert role_test.key == "target_role"
        assert (
            national_tool.US_ACA_TARGET_ROLE_TABLES[role_test.value]
            == national_tool.US_ACA_APTC_TARGET_TABLE
        )
    # The compile makes the county rows that the county mode selects.
    county = us_target_set_declaration(LOCAL_PRODUCT, "state_county")
    assert county.clause("acs_households").families == {
        local_tool.county_surface.ACS_HOUSEHOLDS_FAMILY
    }
    assert county.clause("county_soi").levels == {"county"}
    # The compile makes the population rows that each mode selects, one
    # clause for each level (microcosm#1760, decision 4).
    for clause_id, level in (
        ("population_state", "state"),
        ("population_cd", "congressional_district"),
        ("population_county", "county"),
    ):
        clause = county.clause(clause_id)
        assert clause.families == {target_nesting.POPULATION_FAMILY}
        assert clause.levels == {level}
        (role,) = clause.metadata
        assert (role.key, role.kind, role.value) == (
            "target_role",
            "equals",
            target_nesting.POPULATION_TOTAL_ROLE,
        )
    for product in declarations.products.values():
        for declaration in product.modes.values():
            for clause in declaration.compiled:
                assert clause.levels is None or clause.levels <= US_LEVELS
                # The compile reconciles every level before a mode selects,
                # so a mode only selects: no clause runs a rule of its own
                # (microcosm#1760).
                assert clause.rule is None
            for built in declaration.built:
                assert set(built.levels.values()) <= US_LEVELS


def test_each_population_clause_selects_the_compiled_rows_of_its_level() -> None:
    """The compile's population rows (microcosm#1760, decision 4) are of the
    declared levels, and the clause of each level selects that level's rows
    and no age row."""

    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    level_rule = us_target_set_declarations().level_rule
    levels = us_population_tier.population_tier(
        {6: 39_000_000.0},
        districts={601: 760_000.0, 602: 38_240_000.0},
        counties={6001: 1_600_000.0, 6003: 37_400_000.0},
    )
    census = target_set_census(levels.added, level_rule)
    assert census == {
        (target_nesting.POPULATION_FAMILY, "state"): 1,
        (target_nesting.POPULATION_FAMILY, "congressional_district"): 2,
        (target_nesting.POPULATION_FAMILY, "county"): 2,
    }
    specs = [*levels.specs, *levels.added]
    for clause_id, level in (
        ("population_state", "state"),
        ("population_cd", "congressional_district"),
        ("population_county", "county"),
    ):
        selected = select_target_set(declaration, specs, clause_ids=[clause_id]).specs
        assert {spec.metadata["geography_level"] for spec in selected} == {level}
        assert len(selected) == census[(target_nesting.POPULATION_FAMILY, level)]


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
    "census_population": "age",
    "cms_aca": "aca",
    "ssa": "ssa",
}
#: The record set of a made state row, where a clause tests it: the SOI
#: clauses refuse the district file's prefix, and the age clause keeps one
#: record set.
_STATE_ROW_RECORD_SET = {"census_population": US_STATE_AGE_BAND_RECORD_SET_SPEC_ID}
#: The target role of a made state row, where a clause tests it: the Medicaid
#: clause keeps enrollment, and the aca clause the APTC recipients.
_STATE_ROW_ROLE = {"cms_aca": "aca_ptc_recipients"}
#: The engine variable of a made state row, where a clause tests it: the SSA
#: clause keeps the rows bound to ssi.
_STATE_ROW_BASE_VARIABLE = {"ssa": "ssi"}


def test_each_local_mode_leaves_out_on_purpose_what_the_pinned_feed_leaves_out() -> (
    None
):
    """The declared ``left_out_levels`` are the levels that each local mode
    leaves out on the pinned feed with every clause on
    (``PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT`` and
    ``PINNED_LOCAL_SSA_LEVELS_LEFT_OUT``), and no other. So the selection,
    which refuses a level that no clause keeps or leaves out, does not refuse
    the pinned feed, and a new level in a later feed is a refusal until the
    declaration states it."""

    for mode, left_out_on_the_feed in PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT.items():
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
            target_role=_STATE_ROW_ROLE.get(family, "medicaid_enrollment"),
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
    kept = select_target_set(declaration, [*state_rows, *left_out_rows])
    assert [spec.name for spec in kept.specs] == [row.name for row in state_rows]
    assert dict(kept.left_out_by_level) == {
        (family, "country"): 1 for family in sorted(FAMILY_CLAUSE)
    }

    county = _row(
        "snap_county", "usda_snap", ledger_geography_level="county", state_fips="06"
    )
    with pytest.raises(TargetLevelError) as refusal:
        select_target_set(declaration, [*state_rows, *left_out_rows, county])
    assert (
        f"local/{mode}: 1 target(s) are at a level that no clause keeps and no "
        "clause leaves out on purpose" in str(refusal.value)
    )
    assert "family 'usda_snap', level 'county': 1 target(s) ('snap_county')" in str(
        refusal.value
    )
    # With --families medicaid the SNAP clause is off: the run names no SNAP row.
    select_target_set(declaration, [*state_rows, county], clause_ids=["medicaid"])

    # The age clause keeps the state level alone, so it selects no district
    # age row. The population_cd clause states the district level of the
    # family for the compile's population rows (microcosm#1760), so the level
    # check does not refuse the row: no clause selects it, as the record-set
    # test below leaves out a state row of another estimate. With the clause
    # off (--families snap,medicaid,soi, which also leaves the aca and ssa
    # clauses off), the state age, APTC recipient and SSA rows leave too.
    district_age = _row(
        "age_district",
        "census_population",
        ledger_geography_level="congressional_district",
        state_fips="06",
        ledger_layout_record_set_spec_id=US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
    )
    with_age = select_target_set(declaration, [*state_rows, district_age])
    assert [spec.name for spec in with_age.specs] == [row.name for row in state_rows]
    assert "population_cd" in declaration.clause_ids
    without_age = select_target_set(
        declaration,
        [*state_rows, district_age],
        clause_ids=["snap", "medicaid", "soi"],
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
    with_other = select_target_set(declaration, [*state_rows, other_vintage])
    assert [spec.name for spec in with_other.specs] == [row.name for row in state_rows]
    assert not with_other.left_out_by_level

    # The aca clause keeps the state APTC recipients alone (microcosm#1994).
    # The compile's other state rows of cms_aca, the derived outlays and the
    # Marketplace enrollment, are at a level the clause keeps: the role test
    # leaves them out, with no refusal and no level record. A district row of
    # cms_aca is a refusal until the clause states the district level.
    other_aca_roles = [
        _row(
            f"aca_{role}",
            "cms_aca",
            ledger_geography_level="state",
            state_fips="06",
            target_role=role,
        )
        for role in ("aca_spending", "aca_enrollment")
    ]
    with_other_roles = select_target_set(declaration, [*state_rows, *other_aca_roles])
    assert [spec.name for spec in with_other_roles.specs] == [
        row.name for row in state_rows
    ]
    assert not with_other_roles.left_out_by_level
    district_aca = _row(
        "aca_district",
        "cms_aca",
        ledger_geography_level="congressional_district",
        state_fips="06",
        target_role="aca_ptc_recipients",
    )
    with pytest.raises(TargetLevelError) as aca_refusal:
        select_target_set(declaration, [*state_rows, district_aca])
    assert (
        "family 'cms_aca', level 'congressional_district': 1 target(s) "
        "('aca_district')" in str(aca_refusal.value)
    )
    select_target_set(
        declaration,
        [*state_rows, district_aca],
        clause_ids=["snap", "medicaid", "soi", "age"],
    )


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
    declaration = us_target_set_declaration(LOCAL_PRODUCT, mode)
    clause = declaration.clause("ssa")
    assert clause.families == frozenset({"ssa"})
    assert clause.levels == frozenset({"state"})
    assert set(clause.left_out_levels) == {"country"}

    selection = select_target_set(declaration, rows, clause_ids=["snap", "ssa"])
    assert [spec.name for spec in selection.specs] == [
        "ca_snap",
        "ca_recipients",
        "ny_payments",
    ]
    assert dict(selection.clause_counts) == {"snap": 1, "ssa": 2}
    assert dict(selection.left_out_by_level) == {("ssa", "country"): 2}

    default = select_target_set(
        declaration, rows, clause_ids=["snap", "medicaid", "soi", "age", "aca"]
    )
    assert [spec.name for spec in default.specs] == ["ca_snap"]
    assert dict(default.left_out_by_level) == {}


@pytest.mark.parametrize("mode", sorted(PINNED_LOCAL_LEVELS_LEFT_OUT))
def test_the_local_tool_refuses_a_families_id_its_mode_lacks(
    local_tool, monkeypatch, mode
) -> None:
    """microcosm#1973: an id that no family clause has would turn nothing on,
    and the run would calibrate without the family it names. The tool refuses
    it before it reads the feed, and a population clause's id with it; the six
    family ids reach the feed. The county mode takes county facts, so a
    stand-in passes them."""

    class FeedReachedError(Exception):
        pass

    def read_feed(*_args, **_kwargs):
        raise FeedReachedError

    monkeypatch.setattr(local_tool, "_ledger_feed_facts", read_feed)
    county_facts = object() if mode == local_tool.SOI_MODE_STATE_COUNTY else None
    for wrong in ("ssi", "population_state"):
        with pytest.raises(
            ValueError, match=rf"--families names \['{wrong}'\], which no"
        ):
            local_tool.state_admin_surface(
                "facts.jsonl", ["snap", wrong], soi_mode=mode, county_facts=county_facts
            )
    with pytest.raises(FeedReachedError):
        local_tool.state_admin_surface(
            "facts.jsonl",
            list(local_tool.FAMILY_CLAUSES),
            soi_mode=mode,
            county_facts=county_facts,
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


def _cms_aca_state_facts() -> list[dict[str, object]]:
    """The three CMS 2024 Marketplace measures of each state and DC that the
    pinned feed carries: APTC recipients, average monthly APTC and plan
    selections."""

    from microcosm.build.us_runtime.fiscal_targets import US_STATE_FIPS_TO_POSTAL

    facts = []
    for index, (fips, postal) in enumerate(sorted(US_STATE_FIPS_TO_POSTAL.items()), 1):
        st = postal.lower()
        facts += [
            _cms_aptc_recipients_fact(st=st, fips=fips, value=index * 10_000.0),
            _cms_avg_monthly_fact(st=st, fips=fips, value=400.0 + index),
            _cms_marketplace_enrollment_fact(st=st, fips=fips, value=index * 11_000.0),
        ]
    return facts


def test_every_local_mode_fits_the_rows_that_the_aca_take_up_stage_aims_at(
    local_tool, monkeypatch
) -> None:
    """microcosm#1994, through the tool's own compile: the ``aca`` clause of
    every local mode keeps the 51 state CMS 2024 APTC recipient rows and no
    other ``cms_aca`` row. They are, name for name, value for value and in
    order, the table that the ACS ACA take-up stage aims at
    (``acs_local_aca_take_up_targets``), and the ACS local loss weights read
    them as count rows. The compile's derived state outlays and Marketplace
    enrollment rows are at a level the clause keeps, so its role test leaves
    them out with no level record; its two US rows are left out by level.
    Without ``aca`` in ``--families`` the solve fits no ACA row."""

    from microcosm.build.us_runtime.target_loss_weights import (
        acs_local_target_value_basis,
    )

    facts = [*packaged_reference_facts(), *_cms_aca_state_facts()]
    monkeypatch.setattr(local_tool, "_ledger_feed_facts", lambda feed: facts)
    compiled = local_tool._compiled_fiscal_registry("facts.jsonl")
    compiled_aca = {}
    for spec in compiled[0].specs:
        if spec.family == "cms_aca":
            key = (
                spec.metadata["ledger_geography_level"],
                spec.metadata["target_role"],
            )
            compiled_aca[key] = compiled_aca.get(key, 0) + 1
    # The shape of the pinned feed's compile: 51 state rows of each role and
    # the two US sums (PINNED_NATIONAL_STATE_CENSUS).
    assert compiled_aca == {
        ("state", "aca_ptc_recipients"): STATE_APTC_RECIPIENT_ROWS,
        ("state", "aca_spending"): STATE_APTC_RECIPIENT_ROWS,
        ("state", "aca_enrollment"): STATE_APTC_RECIPIENT_ROWS,
        ("country", "aca_ptc_recipients"): 1,
        ("country", "aca_spending"): 1,
    }
    stage_table = local_tool.acs_local_aca_take_up_targets(
        "facts.jsonl", compiled=compiled
    )["target_tables"]["cms_aca_aptc_recipients_by_state"]

    for mode in local_tool.SOI_MODES:
        if mode == local_tool.SOI_MODE_STATE_COUNTY:
            # The county mode needs the county facts and the soi clause
            # (microcosm#1760). Its aca clause is the state mode's, and the
            # pinned county test runs it with the default families.
            continue
        surface = local_tool.state_admin_surface(
            "facts.jsonl", [local_tool.ACA_FAMILY], soi_mode=mode
        )
        kept = surface.registry.specs
        assert len(kept) == STATE_APTC_RECIPIENT_ROWS, mode
        assert [spec.name for spec in kept] == list(stage_table["source_record_id"])
        assert [spec.value for spec in kept] == list(stage_table["target"]), mode
        assert {spec.metadata["target_role"] for spec in kept} == {
            "aca_ptc_recipients"
        }, mode
        assert {acs_local_target_value_basis(spec) for spec in kept} == {"count"}
        assert surface.levels_left_out == [
            {
                "family": "cms_aca",
                "geography_level": "country",
                "targets": _ACA_ROWS_LEFT_OUT[("cms_aca", "country")],
            }
        ], mode
        without = local_tool.state_admin_surface(
            "facts.jsonl", local_tool.LEGACY_FAMILIES.split(","), soi_mode=mode
        )
        assert not [s for s in without.registry.specs if s.family == "cms_aca"], mode


# ---------------------------------------------------------------------------
# On the pinned feed: the same rows in the same order as before the change
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pinned_compile(local_tool):
    """The local compile, which always holds the Census Vintage 2025 state age
    groups (microcosm#1528, microcosm#1760)."""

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
            assert receipt["dropped_congressional_district_targets"] == (
                len(registry.specs) - count
            )


def test_pinned_feed_every_critical_requirement_matches_a_national_state_row(
    pinned_national_compile, national_tool
) -> None:
    """The release gate and the publish contract refuse a release with no row
    of a critical-target requirement (``microcosm.data.us_critical_targets``).
    So each requirement must match a ``national_state`` target, by the
    builder's own matcher. Both read only rows that are not of a district,
    which ``full`` and ``national_state`` share. A compile that stops binding
    or renames a row that a requirement names fails here, before a build
    solves (review of microcosm#2014: the Table 2.5 earned income credit rows
    and the Table 1.4 taxable Social Security rows)."""

    from microcosm.data.us_critical_targets import (
        US_CRITICAL_TARGET_FIT_REQUIREMENTS,
    )

    _feed, registry = pinned_national_compile
    kept, _receipt = national_tool._select_target_surface(
        registry.specs, "national_state"
    )
    unmatched = [
        requirement.requirement_id
        for requirement in US_CRITICAL_TARGET_FIT_REQUIREMENTS
        if not any(
            national_tool._critical_requirement_matches_target(
                requirement,
                row_name=national_tool._target_row_name(spec),
                target=spec,
            )
            for spec in kept
        )
    ]
    assert unmatched == []


def test_pinned_feed_local_surfaces_are_unchanged(pinned_compile, local_tool) -> None:
    feed, registry = pinned_compile
    families = ["snap", "medicaid", "soi"]

    for mode, (count, version) in PINNED_LOCAL.items():
        if mode == local_tool.SOI_MODE_STATE_COUNTY:
            # The county mode reads the county facts: its own test below.
            continue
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
        # ``state_cd`` and ``full`` keep district rows: their receipt is the
        # compile's district receipt, with the mode's own rows counted by
        # kind.
        if mode not in ("state_cd", "full"):
            soi = sum(spec.family == "irs_soi" for spec in specs)
            assert surface.soi_receipt["counts"] == {"total": soi}

    # The shared selector, run directly on the compile (after the Medicaid
    # substitution) with the same three clauses, gives the same state surface
    # as the tool.
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    direct = select_target_set(declaration, registry.specs, clause_ids=families).specs
    assert (
        TargetRegistry(list(direct), country="us").version == PINNED_LOCAL["state"][1]
    )


def test_pinned_feed_ssa_clause_adds_the_state_ssi_rows(
    pinned_compile, local_tool
) -> None:
    """microcosm#1973: with ``ssa`` on, a local surface is the default one, row
    for row, and SSA's 102 state SSI rows after the APTC recipient rows of the
    ``aca`` clause, and the SSA country rows are left out by level. In the
    county mode the SSA rows come before the county rows, as the clause order
    says; that part runs when ``MICROCOSM_US_CHRONICLE_COUNTY_FACTS`` names the
    pinned county facts file. Written without the feed at hand: the counts are
    the SSA cells of the national census, not a measurement of these
    surfaces."""

    feed, registry = pinned_compile
    default_families = local_tool.DEFAULT_FAMILIES.split(",")
    families = [*default_families, local_tool.SSA_FAMILY]
    ssa_rows = sum(PINNED_LOCAL_SSA_STATE_ROWS.values())

    def check_ssa_rows(added, mode) -> None:
        assert {spec.family for spec in added} == {"ssa"}, mode
        roles = Counter(spec.metadata["target_role"] for spec in added)
        assert dict(roles) == PINNED_LOCAL_SSA_STATE_ROWS, mode
        assert len({spec.metadata["state_fips"] for spec in added}) == 51, mode

    for mode, count in PINNED_LOCAL_DEFAULT.items():
        if mode == local_tool.SOI_MODE_STATE_COUNTY:
            continue
        default = local_tool.state_admin_surface(feed, default_families, soi_mode=mode)
        surface = local_tool.state_admin_surface(feed, families, soi_mode=mode)
        specs = surface.registry.specs
        assert len(specs) == count + ssa_rows, mode
        assert (
            TargetRegistry(list(specs[:count]), country="us").version
            == default.registry.version
        ), mode
        check_ssa_rows(specs[count:], mode)
        left_out = {
            (record["family"], record["geography_level"]): record["targets"]
            for record in surface.levels_left_out
        }
        assert left_out == {
            **PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT[mode],
            **PINNED_LOCAL_SSA_LEVELS_LEFT_OUT,
        }, mode
    # The shared selector, run directly on the compile with the same clauses,
    # gives the same state surface as the tool.
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    direct = select_target_set(declaration, registry.specs, clause_ids=families).specs
    state = local_tool.state_admin_surface(feed, families, soi_mode="state")
    assert TargetRegistry(list(direct), country="us").version == state.registry.version

    # The County Files' mode: the SSA rows come after the state mode's rows
    # and before the county rows.
    path = os.environ.get("MICROCOSM_US_CHRONICLE_COUNTY_FACTS", "")
    if not path or not Path(path).exists():
        return
    from microcosm.build.us_runtime.county_facts import load_us_county_facts

    county_facts = load_us_county_facts(path)
    mode = local_tool.SOI_MODE_STATE_COUNTY
    default = local_tool.state_admin_surface(
        feed, default_families, soi_mode=mode, county_facts=county_facts
    )
    surface = local_tool.state_admin_surface(
        feed, families, soi_mode=mode, county_facts=county_facts
    )
    specs = surface.registry.specs
    start = PINNED_LOCAL_DEFAULT[local_tool.SOI_MODE_STATE]
    check_ssa_rows(specs[start : start + ssa_rows], mode)
    rest = [*specs[:start], *specs[start + ssa_rows :]]
    assert TargetRegistry(rest, country="us").version == default.registry.version


def test_pinned_feed_county_mode_is_the_state_mode_and_the_county_rows(
    pinned_compile, local_tool
) -> None:
    """The county mode binds the state mode's rows, then the county rows.

    The compile makes the county rows when the run passes the county facts
    (microcosm#1760), and a county row never moves another row. So the
    county mode's selection starts with the state mode's rows of the same
    families, with the same values, and its county rows follow: the SOI
    shares, then the ACS households rows. Runs when
    ``MICROCOSM_US_CHRONICLE_COUNTY_FACTS`` names the pinned county facts
    file.
    """

    path = os.environ.get("MICROCOSM_US_CHRONICLE_COUNTY_FACTS", "")
    if not path or not Path(path).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_COUNTY_FACTS to the county facts")
    from microcosm.build.us_runtime.county_facts import load_us_county_facts

    feed, _registry = pinned_compile
    mode = local_tool.SOI_MODE_STATE_COUNTY
    # Without the county facts the mode refuses before the compile.
    with pytest.raises(ValueError, match="county facts"):
        local_tool.state_admin_surface(
            feed, local_tool.LEGACY_FAMILIES.split(","), soi_mode=mode
        )
    county_facts = load_us_county_facts(path)
    for families, pins, left_out_pins in (
        (local_tool.LEGACY_FAMILIES, PINNED_LOCAL, PINNED_LOCAL_LEVELS_LEFT_OUT),
        (
            f"{local_tool.LEGACY_FAMILIES},{local_tool.AGE_FAMILY}",
            PINNED_LOCAL_WITH_AGE,
            PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE,
        ),
    ):
        surface = local_tool.state_admin_surface(
            feed, families.split(","), soi_mode=mode, county_facts=county_facts
        )
        specs = surface.registry.specs
        count, version = pins[mode]
        assert (len(specs), surface.registry.version) == (count, version), families
        state = pins[local_tool.SOI_MODE_STATE]
        assert (
            TargetRegistry(list(specs[: state[0]]), country="us").version == state[1]
        ), families
        county_rows = specs[state[0] :]
        assert [(spec.family, _level(spec)) for spec in county_rows] == sorted(
            ((spec.family, _level(spec)) for spec in county_rows),
            key=lambda cell: cell != ("irs_soi", "county"),
        )
        assert {(spec.family, _level(spec)) for spec in county_rows} == {
            ("irs_soi", "county"),
            ("acs_households", "state"),
            ("acs_households", "county"),
        }
        left_out = {
            (record["family"], record["geography_level"]): record["targets"]
            for record in surface.levels_left_out
        }
        assert left_out == left_out_pins[mode], families
        assert surface.soi_receipt == {
            "soi_mode": mode,
            "counts": {
                "total": sum(
                    spec.family == "irs_soi" and _level(spec) == "state"
                    for spec in specs
                )
            },
        }
        assert set(surface.county_receipts) == {"soi", "households"}
    # The default's aca clause puts the 51 state APTC recipient rows after
    # the age groups and before the county rows (microcosm#1994): without
    # them the surface is the one with the age clause, row for row.
    default = local_tool.state_admin_surface(
        feed,
        local_tool.DEFAULT_FAMILIES.split(","),
        soi_mode=mode,
        county_facts=county_facts,
    )
    specs = default.registry.specs
    assert len(specs) == PINNED_LOCAL_DEFAULT[mode]
    start = PINNED_LOCAL_WITH_AGE[local_tool.SOI_MODE_STATE][0]
    end = start + STATE_APTC_RECIPIENT_ROWS
    assert {
        (spec.family, spec.metadata["target_role"]) for spec in specs[start:end]
    } == {("cms_aca", "aca_ptc_recipients")}
    rest = [*specs[:start], *specs[end:]]
    assert TargetRegistry(rest, country="us").version == PINNED_LOCAL_WITH_AGE[mode][1]
    left_out = {
        (record["family"], record["geography_level"]): record["targets"]
        for record in default.levels_left_out
    }
    assert left_out == PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT[mode]


def _level(spec) -> str:
    return us_target_set_declarations().level_rule.level_of(spec)


def test_pinned_feed_the_local_compile_is_the_national_one_and_the_age_groups(
    pinned_compile, pinned_national_compile, local_tool
) -> None:
    """The local compile is the national compile and the 765 Census Vintage
    2025 state age groups (microcosm#1528), which the declared ``age`` clause
    keeps. The two products reconcile their targets in one compile, and a
    mode only selects (microcosm#1760): every other target of the local
    compile, and their order, is the national compile's, row for row."""

    _feed, local = pinned_compile
    _feed, national = pinned_national_compile
    accepted = local_tool.state_age_predicate()

    groups = [spec for spec in local.specs if accepted(spec)]
    others = [spec for spec in local.specs if not accepted(spec)]
    assert len(groups) == STATE_AGE_GROUPS
    assert not any(accepted(spec) for spec in national.specs)
    assert [spec.to_dict() for spec in others] == [
        spec.to_dict() for spec in national.specs
    ]
    assert TargetRegistry(others, country="us").version == national.version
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
    pinned_compile, local_tool
) -> None:
    """``--families snap,medicaid,soi,age``, the default until microcosm#1994:
    each mode's surface without the clause, row for row, and then the 765 age
    groups."""

    feed, registry = pinned_compile
    families = ["snap", "medicaid", "soi", local_tool.AGE_FAMILY]

    for mode, (count, version) in PINNED_LOCAL_WITH_AGE.items():
        if mode == local_tool.SOI_MODE_STATE_COUNTY:
            # The county mode reads the county facts: its own test above.
            continue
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
        # The same estimates' all-ages rows: each state's fifteen groups sum
        # to its total.
        assert surface.age_receipt["targets"] == STATE_AGE_GROUPS, mode
        assert surface.age_receipt["record_set_spec_id"] == (
            US_STATE_AGE_BAND_RECORD_SET_SPEC_ID
        )
        assert surface.age_receipt["states"] == 51, mode
        assert (
            math.fsum(spec.value for spec in specs[before:])
            == surface.age_receipt["population"]
        ), mode

    # The shared selector, run directly on the compile with the same clauses
    # on, gives the same surface as the tool.
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    direct = select_target_set(declaration, registry.specs, clause_ids=families).specs
    assert (
        TargetRegistry(list(direct), country="us").version
        == PINNED_LOCAL_WITH_AGE["state"][1]
    )


def test_pinned_feed_local_default_surfaces_end_with_the_stage_aptc_rows(
    pinned_compile, local_tool
) -> None:
    """``--families snap,medicaid,soi,age,aca``, the default since
    microcosm#1994: each mode's surface with the age clause, row for row, and
    then the 51 state APTC recipient rows, which are the ACS ACA take-up
    stage's table, name for name and value for value. The stage reads the
    compile that the surface made, as materialize passes it."""

    feed, registry = pinned_compile
    families = local_tool.DEFAULT_FAMILIES.split(",")

    for mode, count in PINNED_LOCAL_DEFAULT.items():
        if mode == local_tool.SOI_MODE_STATE_COUNTY:
            # The county mode reads the county facts: its own test above.
            continue
        surface = local_tool.state_admin_surface(feed, families, soi_mode=mode)
        stage_table = local_tool.acs_local_aca_take_up_targets(
            feed, compiled=(surface.compiled_registry, surface.ri_substitutions)
        )["target_tables"]["cms_aca_aptc_recipients_by_state"]
        specs = surface.registry.specs
        before, before_version = PINNED_LOCAL_WITH_AGE[mode]
        assert len(specs) == count == before + STATE_APTC_RECIPIENT_ROWS, mode
        assert (
            TargetRegistry(list(specs[:before]), country="us").version == before_version
        ), mode
        aca = specs[before:]
        assert [spec.name for spec in aca] == list(stage_table["source_record_id"])
        assert [spec.value for spec in aca] == list(stage_table["target"]), mode
        assert {
            (spec.family, spec.metadata["target_role"], spec.metadata["state_fips"])
            for spec in aca
        } == {
            ("cms_aca", "aca_ptc_recipients", state)
            for state in stage_table["state_fips"]
        }, mode
        left_out = {
            (record["family"], record["geography_level"]): record["targets"]
            for record in surface.levels_left_out
        }
        assert left_out == PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT[mode], mode
        assert len(left_out) == len(surface.levels_left_out), mode

    # The shared selector, run directly on the compile with every family
    # clause on, gives the same default surface as the tool.
    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    direct = select_target_set(declaration, registry.specs, clause_ids=families).specs
    default_state = local_tool.state_admin_surface(feed, families, soi_mode="state")
    assert (
        TargetRegistry(list(direct), country="us").version
        == default_state.registry.version
    )


@pytest.mark.parametrize("with_age", [False, True], ids=["without_age", "default"])
def test_pinned_feed_local_state_mode_with_ladder_population(
    pinned_compile, local_tool, with_age
) -> None:
    """Runs when ``MICROCOSM_US_PUMA_LADDER_ARTIFACT`` names the pinned ladder.

    The compile makes the 487 population rows from the ladder (decision 4 of
    microcosm#1760): each state's total is the sum of its Census Vintage 2025
    age groups, the newest estimate that the local compile holds, and each
    district row is the ladder's share of it. That holds with or without the
    ``age`` clause, which only selects the age groups too. The default's
    ``aca`` clause adds the 51 state APTC recipient rows (microcosm#1994)."""

    ladder = os.environ.get("MICROCOSM_US_PUMA_LADDER_ARTIFACT", "")
    if not ladder or not Path(ladder).exists():
        pytest.skip("set MICROCOSM_US_PUMA_LADDER_ARTIFACT to the PUMA ladder")
    assert hashlib.sha256(Path(ladder).read_bytes()).hexdigest() == PINNED_LADDER_SHA256
    feed, registry = pinned_compile
    geographies = ["state", "cd"]
    families = (
        local_tool.DEFAULT_FAMILIES if with_age else local_tool.LEGACY_FAMILIES
    ).split(",")

    # The compile makes the population rows from the ladder (microcosm#1760,
    # decision 4); the mode selects those of the run's geographies.
    surface = local_tool.state_admin_surface(
        feed,
        families,
        soi_mode="state",
        population_ladder=local_tool.population_ladder_input(Path(ladder), geographies),
        geographies=geographies,
    )
    joint = local_tool.require_one_label_per_geography(
        surface.registry, surface.population_specs
    )

    declaration = us_target_set_declaration(LOCAL_PRODUCT, "state")
    assert undeclared_cells(declaration, joint.specs) == {}
    if with_age:
        # Without the aca clause's 51 rows (microcosm#1994), the default is
        # the pinned registry with the age clause, row for row.
        assert len(joint.specs) == PINNED_LOCAL_DEFAULT_WITH_POPULATION_TARGETS
        rest = [spec for spec in joint.specs if spec.family != "cms_aca"]
        assert len(joint.specs) - len(rest) == STATE_APTC_RECIPIENT_ROWS
        assert (
            len(rest),
            TargetRegistry(rest, country="us").version,
        ) == PINNED_LOCAL_WITH_AGE_AND_POPULATION
    else:
        assert (len(joint.specs), joint.version) == PINNED_LOCAL_WITH_POPULATION
    population_rows = joint.specs[len(surface.registry.specs) :]
    assert len(population_rows) == 487
    sources = {
        "source": (
            "US Census Bureau Vintage 2025 population estimates (PEP), state: the "
            "sum of its age rows"
        ),
        "district_source": (
            "US Census Bureau 2020 PUMA ladder district share of the state's "
            "Vintage 2025 population estimate"
        ),
    }
    assert {spec.source for spec in population_rows} == set(sources.values())
    receipt = local_tool.state_population_receipt(surface)
    assert {key: receipt[key] for key in sources} == sources
    assert ("record_set_spec_id" in receipt) is with_age
    # Each state's total is the sum of its age groups in the compile.
    accepted = local_tool.state_age_predicate()
    groups: dict[str, list[float]] = {}
    for spec in registry.specs:
        if accepted(spec):
            groups.setdefault(spec.metadata["state_fips"], []).append(spec.value)
    totals = {
        spec.metadata["state_fips"]: spec.value
        for spec in population_rows
        if spec.metadata["geography_level"] == "state"
    }
    assert totals.keys() == groups.keys()
    for state, total in totals.items():
        assert total == pytest.approx(math.fsum(groups[state]), rel=1e-12), state
