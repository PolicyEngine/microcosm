"""The bytes the ACS local materialize stage writes for its targets (microcosm#1728).

The shared-code work of microcosm#1728 moves the code that builds the local
target surface out of the tools. Each move must leave every target, role and
receipt as it was. ``TargetRegistry.version`` sorts metadata keys, so it does
not see a change of key order; the stage writes ``target_registry.json`` and
``target_roles.json`` with the keys in insertion order, and their sha256 is in
the run identity. These tests pin those bytes.

For each non-county ``--soi-mode``, the test follows the target part of
``do_materialize``: the admin surface with the population rows that the
compile makes from the ladder, the role records, the district pro-rata
populations and scored-only roles (``state_cd``), the population rows'
matrix, and the district and county hold-outs. The household frame
and the engine pass are not needed for that: a release keeps every compiled
target (a lost one stops the run) and every ladder cell (a cell with no
household stops the run without ``--allow-partial-geography``). So the test
gives the population rows a small household table that supports every ladder
cell, and pins the rows' matrix on that table too.

The pins were measured at ``3316038cc``. That is after the declared target
sets replaced the selection code (``7f4006fff``), and before any other code
moved. So these bytes hold the later moves: the filter rules, the hold-outs,
the ladder rows and the compile registers. The declared selection itself is
held by ``test_us_target_sets.py``, whose registry versions, censuses and
receipts were measured on main before that change.

Every pin was measured again for the feed re-pin to Chronicle 13294b93
(microcosm#1760): the feed moves targets, ``full`` nests its district rows in
the Historic Table 2 state row as ``state_cd`` does (so the two modes write the
same registry), and the operator's own rule divides every control.
``test_us_target_nesting_district.py`` holds the rule on the same feed.
The registry, role and receipt digests of ``full``, ``state`` and
``state_cd`` were measured again for the re-pin to Chronicle e24e290e: the
state rows of the charitable, SALT and real estate taxes deductions, and the
charitable district rows, take the level of their Table 2.1 row (six pairs of
the national-to-state pass). No count moves.
The registry, role and receipt digests of ``full`` and ``state_cd`` were
measured again for the one call of microcosm#1760 over the SOI country, state
and district rows. The compile nests the district rows before aging and
before any mode selects, so their ``cross_grain_value_before`` and
``cross_grain_factor`` are read on the file's values, the taxable-interest
district rows take their state row's rebase and period keys, the keys of the
retired rules leave, and the district receipt is the compile's. No count
moves, the values move in the last bits only, and ``state`` and ``totals``
keep their bytes.
The registry, role and receipt digests and the counts of ``full``,
``state`` and ``state_cd`` were measured again when the compile kept the
filer count's Historic Table 2 state rows (ruled 7 December 2026): each mode
gains those 51 rows, and ``full`` and ``state_cd`` the 427 district rows
that nest in them (5,071 and 25,950 targets before). ``totals`` keeps its
bytes, and no other target's value moves.
The registry and role digests of every mode, and the counts and receipt
digests of ``full``, ``state`` and ``state_cd``, were measured again for the
move of the SOI state, US and district rows to tax year 2023 (5,122 and
26,428 targets before): the modes with state rows gain the 102 state rows of
the split taxable-interest band, ``full`` and ``state_cd`` lose 319 district
rows, and the SOI values move, ``totals``' too. The population matrix keeps
its bytes.
The registry and role digests of ``full``, ``state`` and ``state_cd`` were
measured again when rows 1 to 3 of microcosm#1760 joined the one call: no
count moves and the receipts keep their bytes. The taxable-interest slices
move in the last bits (5.6e-16 at most), and the metadata of the
capital-gains, taxable-interest and state AGI band rows moves. ``totals``
keeps its bytes.
The registry and role digests of every mode were measured again when the
population rows joined the compile (decision 4 of microcosm#1760): each
state's population row is the sum of its Census PEP Vintage 2024 age rows,
in place of the ladder's 2020 state total, and each district row is the
ladder's share of it. The rows carry the compile's metadata (the state, the
role, the periods and the operator's keys), and the district pro-rata
populations of ``state_cd`` are the compiled ones. No count moves, and the
receipts and the population matrix keep their bytes.
The registry and role digests of ``full``, ``state`` and ``state_cd``, and
the receipt digests of ``full`` and ``state_cd``, were measured again when
the earned income credit took the level of Table 2.5 (fix 3 of
microcosm#1760): the 102 state rows of the credit and of the returns with it
take the factors of their Table 2.5 pair (1.0194 and 1.0216), and the 429
district counts their state rows' factor. No count moves, ``totals`` keeps
its bytes, and the population matrix keeps its bytes.
Every pin was measured again for the merge of main (microcosm#1720 and
microcosm#1528). The CMS 2024 ACA rows supersede the 102 state SOI premium
tax credit rows in the local compile too, so each mode has 102 targets fewer.
Each state's population row is the sum of its Census Vintage 2025 age groups
(July 1, 2024), the newest estimate that the local compile holds, in place of
its Vintage 2024 age rows, and each district row is the ladder's share of it.
The population matrix keeps its bytes.
The registry and role digests of ``full``, ``state`` and ``state_cd``, and
the receipt digests of ``full`` and ``state_cd``, were measured again for
the re-pin to Chronicle 00151520 (microcosm#1760): taxable interest takes the
level of its Table 1.4 row, and the state rows of ordinary and qualified
dividends and of the returns with taxable income take the level of theirs,
with the district rows of the four dividend measures. No count moves,
``totals`` keeps its bytes, and the population matrix keeps its bytes.
The registry, role and receipt digests and the counts of ``full`` and
``state_cd`` were measured again for microcosm#1731, on the feed with the
district AGI classes and the ACS district tables: each mode gains 6,864
district rows (26,109 targets before), the 4,290 rows of the ten measures
that left ``deferred_district_measures`` and the 2,574 rows of the AGI
classes from $100,000 up. ``state_cd`` also writes the scored-only roles of
the district measures with a recorded concept gap, and their receipt.
``state`` and ``totals`` keep their bytes, and the population matrix keeps
its bytes. The registry, role and receipt digests and the counts of
``full``, ``state`` and ``state_cd`` were measured again for the returns with
itemized deductions (microcosm#1731): ``state`` gains their 51 state rows
(5,122 targets before), and ``full`` and ``state_cd`` the 51 state rows and
429 district rows (32,973 before). ``totals`` keeps its bytes, and the
population matrix keeps its bytes. The registry digests of every mode were
measured again for the merge of main with the SNAP households counted by
average month (microcosm#1713): the SNAP household rows carry
``indicator_months``. No count, role, receipt or population digest moves.
The count and the registry and role digests of every mode were measured
again for the SNAP persons of microcosm#1850, merged in with microcosm#1994:
each mode keeps the 51 state rows of the FNS average monthly SNAP persons,
so it has 51 targets more. microcosm#1994 retired ``totals``. The registry
digests of every mode were measured again for the merge of main with the
signed net-income rows of microcosm#1228: the six measures bind their signed
concepts on 306 state rows, and in ``full`` and ``state_cd`` on 2,548
district rows. No count, role, receipt or population digest moves. The role
digests of ``full`` and ``state_cd``, and the receipt digest of ``state_cd``,
were measured again when eight measures left the scored-only register
(microcosm#1731): their district rows train in ``state_cd``, and no record
writes the AGI class bounds that only the scored-only pass read. No count,
registry or population digest moves, and ``state`` keeps its bytes. The
registry digests of every mode were measured again for the merge of main
with microcosm#2121: the income tax after credits rows (A06500 and N06500)
take Form 1040 line 22 in place of ``income_tax``. No count, role, receipt
or population digest moves.
The role and receipt digests of ``state_cd`` were measured again when the
two income tax liability measures left the scored-only register
(microcosm#1731): their 858 district rows join the draw. No count,
registry or population digest moves, and ``full`` and ``state`` keep
their bytes.
The registry and role digests of ``full``, ``state`` and ``state_cd`` were
measured again when each district population row became the sum of the
district's ACS 2024 age bands as they nest in its state's age groups (the
ruling of 15 December 2026 on microcosm#2036): the 436 district rows' values
and sources move, and the district pro-rata populations of ``state_cd`` with
them. No count, receipt or population digest moves.
The receipt digest of ``state_cd`` was measured again when the register
entry of the net capital gains returns named microcosm#2136 beside its
document: the scored-only receipt gives each measure's references. No
count, registry, role or population digest moves.
The registry digests of every mode were measured again when the aging model
went from 1.3.0 to 1.4.0, which every aged row records, and the Medicaid row
that stands in for Rhode Island took its own state's name (microcosm#2253).
No count, value, role, receipt or population digest moves.

The pins run only
when ``MICROCOSM_US_CHRONICLE_FACTS`` names the pinned feed and
``MICROCOSM_US_PUMA_LADDER_ARTIFACT`` names the pinned PUMA ladder. The
county mode (``state_county``) needs the pinned county facts and a household
frame for its support moves; it is not pinned here.
The registry digests of every mode were measured again when the Medicaid row
that stands in for Rhode Island took its own state's name in place of
Virginia's (microcosm#2297). No count, value, role, receipt or population
digest moves.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate import TargetRegistry
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

#: The pinned PUMA ladder (as in ``test_us_target_sets.py``).
PINNED_LADDER_SHA256 = (
    "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8"
)

#: The families before microcosm#1528 (``--families`` now adds ``age`` by
#: default, which these pins do not cover), and the default ``--geographies``.
FAMILIES = ("snap", "medicaid", "soi")
GEOGRAPHIES = ("state", "cd")

#: For each mode on the pinned feed and ladder: the number of targets, and the
#: sha256 of ``target_registry.json``, of ``target_roles.json``, of the target
#: receipts (SOI surface, district hold-out, county hold-out) and of the
#: population rows' matrix on the supporting household table.
#: Measured again for microcosm#1248 (16 December 2026): the version of
#: aging model 1.3.0 is in the aged rows' metadata, so the registry's bytes
#: move in each mode. No count, role, receipt or population matrix moves.
#: Measured again for the re-pin to Chronicle b3e7b412 (microcosm#2147): the
#: state rows of tax-exempt interest, and in ``full`` and ``state_cd`` its
#: district rows, take the level of its Table 1.4 rows. The registry and role
#: digests move in each mode, and the receipt digests of ``full`` and
#: ``state_cd``. No count or population matrix moves.
PINNED_BYTES: dict[str, dict[str, object]] = {
    "full": {
        "targets": 33_504,
        "target_registry_sha256": (
            "62ed701ae832c8e5bc0d9b102dce613920f2f8637db501873a342accda845013"
        ),
        "target_roles_sha256": (
            "febe0a627f375ff69744f344d1944dc106d5d770a4aefd6795cf4b1d4572d025"
        ),
        "receipts_sha256": (
            "257ee4673e29b56d381fa8135a3bf1ad72ce9a31be1f8cb1ee8f906f98bdf969"
        ),
        "population_matrix_sha256": (
            "ae7785b655538f802e9ef7203c3ae6160ad250ed9e22c06c39475ae4614994f4"
        ),
    },
    "state": {
        "targets": 5_224,
        "target_registry_sha256": (
            "5b2859cd17a73d78f318402c54bee022f8ddf01d871ff3204e069130cb5fb79d"
        ),
        "target_roles_sha256": (
            "2faa3c47ad236c704778b61c459dfb7a45dc76e22dd6c4277cfd5f1b8dd68e09"
        ),
        "receipts_sha256": (
            "a678d76f21ab2c1084ea41d997438528a6217b9e68c11570627efe433629dd24"
        ),
        "population_matrix_sha256": (
            "ae7785b655538f802e9ef7203c3ae6160ad250ed9e22c06c39475ae4614994f4"
        ),
    },
    "state_cd": {
        "targets": 33_504,
        "target_registry_sha256": (
            "62ed701ae832c8e5bc0d9b102dce613920f2f8637db501873a342accda845013"
        ),
        "target_roles_sha256": (
            "f4fa78a309c81ba7d469b74e410a8b50dfe5cc41f5ba01d49e8c0438ee7805d6"
        ),
        "receipts_sha256": (
            "d0a00e8b0a871d698b16abc5450f9755c77efbd4eefb81b93649d394a985dc4b"
        ),
        "population_matrix_sha256": (
            "ae7785b655538f802e9ef7203c3ae6160ad250ed9e22c06c39475ae4614994f4"
        ),
    },
}


def _load_tool(name: str):
    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pinned_inputs() -> tuple[str, Path]:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned feed")
    ladder = os.environ.get("MICROCOSM_US_PUMA_LADDER_ARTIFACT", "")
    if not ladder or not Path(ladder).exists():
        pytest.skip("set MICROCOSM_US_PUMA_LADDER_ARTIFACT to the PUMA ladder")
    assert hashlib.sha256(Path(ladder).read_bytes()).hexdigest() == PINNED_LADDER_SHA256
    return feed, Path(ladder)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _supporting_households(populations) -> tuple[pd.DataFrame, np.ndarray]:
    """One household in each ladder district, and in each state with none."""

    districts = sorted(int(code) for code in populations["cd"])
    states = {code // 100 for code in districts}
    rows = [
        {"state_fips": code // 100, "congressional_district_geoid": code}
        for code in districts
    ]
    rows += [
        {"state_fips": int(code), "congressional_district_geoid": 0}
        for code in sorted(populations["state"])
        if int(code) not in states
    ]
    households = pd.DataFrame(rows)
    return households, np.ones(len(households), dtype=np.float32)


def materialize_target_part(local_tool, feed: str, ladder: Path, soi_mode: str):
    """The target part of ``do_materialize`` for one mode, without a frame.

    Returns ``(specs, roles, receipts, population_matrix)`` in the order the
    stage writes them.
    """

    cd_surface = local_tool.cd_surface
    county_surface = local_tool.county_surface
    args = SimpleNamespace(
        soi_mode=soi_mode,
        cd_holdout_fraction=None,
        county_column="county_fips",
        county_holdout_fraction=county_surface.DEFAULT_COUNTY_HOLDOUT_FRACTION,
        county_holdout_salt=county_surface.COUNTY_HOLDOUT_SALT,
    )
    holdout_fraction = local_tool._cd_holdout_fraction(args)
    # The compile makes the population rows from the ladder (microcosm#1760,
    # decision 4), and the run reads their values from the surface.
    surface = local_tool.state_admin_surface(
        feed,
        list(FAMILIES),
        soi_mode=soi_mode,
        population_ladder=local_tool.population_ladder_input(
            ladder, list(GEOGRAPHIES), county_column="county_fips"
        ),
        geographies=list(GEOGRAPHIES),
    )
    registry = surface.registry
    populations = surface.populations
    local_tool.require_one_label_per_geography(registry, surface.population_specs)
    compiled_specs = list(registry.specs)
    admin_roles = [county_surface.target_record(spec) for spec in compiled_specs]
    scored_only = None
    if soi_mode == local_tool.SOI_MODE_STATE_CD:
        local_tool._attach_pro_rata_populations(admin_roles, populations["cd"])
        local_tool._require_pro_rata_populations(admin_roles)
        scored_only = cd_surface.assign_scored_only_roles(admin_roles)
    households, sizes = _supporting_households(populations)
    pop_roles, pop_matrix, pop_dropped = cd_surface.population_rows(
        households,
        sizes,
        populations,
        list(GEOGRAPHIES),
        county_column="county_fips",
    )
    assert pop_dropped == []
    pop_specs = local_tool.selected_population_specs(
        surface.population_specs, pop_roles, pop_dropped
    )
    roles = admin_roles + pop_roles
    holdout = cd_surface.assign_target_roles(roles, fraction=holdout_fraction)
    county_holdout = county_surface.assign_roles(roles, args)
    receipts = {
        "soi_surface": surface.soi_receipt,
        "cd_holdout": holdout,
        **({"cd_scored_only": scored_only} if scored_only is not None else {}),
        "county_holdout": county_holdout,
    }
    return (*compiled_specs, *pop_specs), roles, receipts, pop_matrix


def surface_bytes(local_tool, feed: str, ladder: Path, soi_mode: str, tmp_path: Path):
    """The pinned measurements of one mode (see ``PINNED_BYTES``)."""

    specs, roles, receipts, pop_matrix = materialize_target_part(
        local_tool, feed, ladder, soi_mode
    )
    registry_path = tmp_path / f"target_registry_{soi_mode}.json"
    TargetRegistry(specs, country="us").to_json(registry_path)
    matrix = (
        str(pop_matrix.shape).encode()
        + pop_matrix.indptr.astype(np.int64).tobytes()
        + pop_matrix.indices.astype(np.int64).tobytes()
        + pop_matrix.data.astype(np.float32).tobytes()
    )
    return {
        "targets": len(specs),
        "target_registry_sha256": _sha256(registry_path.read_bytes()),
        "target_roles_sha256": _sha256(json.dumps(roles, indent=1).encode()),
        "receipts_sha256": _sha256(json.dumps(receipts, indent=1).encode()),
        "population_matrix_sha256": _sha256(matrix),
    }


@pytest.fixture(scope="module")
def local_tool():
    return _load_tool("build_us_acs_local_release")


@pytest.mark.parametrize("soi_mode", sorted(PINNED_BYTES))
def test_pinned_feed_local_surface_bytes_are_unchanged(
    local_tool, soi_mode: str, tmp_path: Path
) -> None:
    feed, ladder = _pinned_inputs()
    assert (
        surface_bytes(local_tool, feed, ladder, soi_mode, tmp_path)
        == (PINNED_BYTES[soi_mode])
    )


def test_every_non_county_mode_is_pinned(local_tool) -> None:
    assert set(PINNED_BYTES) == set(local_tool.SOI_MODES) - {
        local_tool.county_surface.SOI_MODE
    }


def test_the_supporting_households_cover_every_cell() -> None:
    populations = {"state": {6: 1.0, 11: 1.0, 72: 1.0}, "cd": {601: 1.0, 1198: 1.0}}
    households, sizes = _supporting_households(populations)
    assert households.to_dict("records") == [
        {"state_fips": 6, "congressional_district_geoid": 601},
        {"state_fips": 11, "congressional_district_geoid": 1198},
        {"state_fips": 72, "congressional_district_geoid": 0},
    ]
    assert sizes.tolist() == [1.0, 1.0, 1.0]
