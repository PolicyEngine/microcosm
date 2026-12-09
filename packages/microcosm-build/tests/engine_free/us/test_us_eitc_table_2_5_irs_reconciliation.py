"""SOI Table 2.5 EITC child splits on the real TY2023 rows, in CI.

``tests/fixtures/us_soi_eitc_table_2_5_feed_rows.jsonl`` holds, verbatim and in
source-record-id order, the 274 rows of the pinned Chronicle feed
(``consumer_facts_us_13294b9.jsonl``, sha256 2e880fd3...) that the EITC
decomposition uprating reads. They were refreshed at the re-pin from
``41b2fb2`` (microcosm#1760): no value changed; the rows are on the v5 row
contract, 32 carry a new Chronicle record-set spec hash and two a package
label:

* IRS SOI Publication 1304 Table 2.5, tax year 2023 (``23in25ic.xls``, sha256
  c6a58f63...): the all-returns total row, and for each of the four
  qualifying-child splits its 28 AGI bins and its total row, as returns and
  amount;
* IRS SOI Filing Season Statistics Table 1, 2025 week 47, tax year 2024
  (``25inweek47.xlsx``, sha256 5b8f0573...): EITC returns and amount in 16 AGI
  bins and in total.

The pinned-feed tests in ``test_us_fiscal_targets.py`` skip in CI, which has no
feed. These run everywhere, so the halving that microcosm#1227 fixed cannot
come back unnoticed: the compile summed each split's AGI bins and its total row
into the all-AGI source total, uprated the four total rows by 0.4877 (returns)
and 0.5209 (amount), and shipped them at 11.92 million returns and $34.52
billion against the TY2024 filing season's 23.84 million and $69.04 billion.

IRS-published EITC (EITC statistics pages, read 2026-10-14):

* TY2023, returns IRS processed by December 2024: "more than 23 million"
  workers and families received "about $64 billion"; 27% had no qualifying
  child, 36% one, 24% two and 13% three or more.
* TY2024, returns IRS processed by December 2025: about 24 million and $69.6
  billion.

IRS labels those "returns processed in" the filing year, "as of December".
Publication 1304 Table 2.5 gives SOI's sample estimate for "Tax Year 2023
(Filing Year 2024)"; its footnote 1 defines EIC earned income "for prior-year
returns", which implies that the table includes them. Its TY2023 EITC
(24,439,936 returns, $66.27 billion) exceeds the TY2023 December figures by
6.3% and 3.5%; the two products' bases differ, and this module does not
attribute the gap. The reconciliation allows 10%: enough for that observed gap,
and far too little for a halving. The tests compare child shares within 1.5
percentage points because IRS rounds them to whole percents.

The filing-season rows count the returns of a part of a year, so the packaged
register of partial-year record sets drops them, and Table 2.5's all-returns
total is the active total (fix 3 of microcosm#1760). The real-data compile
reads that register. The two properties over any filing season read the
filing-season rows as a newer full-year total would be read, with the register
empty (:func:`_filing_season_as_a_full_year`), so they keep covering the
uprating by AGI group on the real layout.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.us_runtime import fiscal_targets
from test_support.microcosm_build.us_fiscal_targets import (
    _load_repo_tool,
    compile_us_fiscal_target_registry,
    packaged_reference_facts,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_FIXTURE = _TEST_PATHS.tests / "fixtures" / "us_soi_eitc_table_2_5_feed_rows.jsonl"

_SPLITS = (
    "no_qualifying_children",
    "one_qualifying_child",
    "two_qualifying_children",
    "three_or_more_qualifying_children",
)
_TABLE_2_5 = "irs_soi.ty2023.table_2_5."
_CHILD_RECORD_SET = f"{_TABLE_2_5}eitc_by_agi_children."
_ALL_RETURNS_RECORD_SET = f"{_TABLE_2_5}eitc_all_returns"
_FILING_SEASON = "irs_soi.ty2024.filing_season_week47."
_FILING_SEASON_BINS = f"{_FILING_SEASON}eitc_by_agi."
_FILING_SEASON_TOTAL = f"{_FILING_SEASON}eitc_all_returns."
# kind -> (Table 2.5 child-split measure, all-returns and filing-season measure)
_KINDS = {
    "returns": ("eitc_returns", "total_earned_income_credit_returns"),
    "amount": ("eitc_total", "total_earned_income_credit_amount"),
}

# IRS-published EITC; see the module docstring.
_IRS_PUBLISHED = {
    2023: {"returns": 23_000_000, "amount": 64_000_000_000},
    2024: {"returns": 24_000_000, "amount": 69_600_000_000},
}
_IRS_TY2023_CHILD_SHARES = {
    "no_qualifying_children": 0.27,
    "one_qualifying_child": 0.36,
    "two_qualifying_children": 0.24,
    "three_or_more_qualifying_children": 0.13,
}
_PUBLISHED_TOLERANCE = 0.10
_SHARE_TOLERANCE = 0.015
# SOI rounds each cell ("Detail may not add to totals because of rounding"):
# counts to the return, amounts to $1,000. In the TY2023 workbook a split's
# bins and its total row differ by at most 3 returns and $1,000.
_ROUNDING = {"returns": 5, "amount": 5_000}

_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@functools.cache
def _feed_rows() -> tuple[dict[str, object], ...]:
    return tuple(load_ledger_consumer_artifact(_FIXTURE).facts)


def _record_id(fact: dict[str, object]) -> str:
    return fact["lineage"]["source_record_id"]


def _agi_bounds(fact: dict[str, object]) -> tuple[float, float]:
    lower, upper = -float("inf"), float("inf")
    for constraint in fact.get("universe_constraints", {}).get("constraints", ()):
        if not constraint["variable"].endswith("adjusted_gross_income"):
            continue
        if constraint["operator"] == ">=":
            lower = float(constraint["value"])
        elif constraint["operator"] == "<":
            upper = float(constraint["value"])
        else:  # pragma: no cover - the fixture uses only >= and <
            raise AssertionError(f"unexpected AGI operator in {_record_id(fact)}")
    return lower, upper


def _inside(inner: tuple[float, float], outer: tuple[float, float]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _split_rows(kind: str) -> dict[str, dict[str, dict[str, object]]]:
    """split -> AGI row id (28 bins and ``total``) -> fact."""

    measure = _KINDS[kind][0]
    rows: dict[str, dict[str, dict[str, object]]] = {}
    for fact in _feed_rows():
        layout = fact["layout"]
        record_set = layout["record_set_id"]
        if record_set.startswith(_CHILD_RECORD_SET) and layout["measure_id"] == measure:
            split = record_set.removeprefix(_CHILD_RECORD_SET)
            rows.setdefault(split, {})[layout["groupby_value_id"]] = fact
    return rows


def _filing_season_bins(kind: str) -> dict[str, dict[str, object]]:
    measure = _KINDS[kind][1]
    return {
        fact["layout"]["groupby_value_id"]: fact
        for fact in _feed_rows()
        if _record_id(fact).startswith(_FILING_SEASON_BINS)
        and fact["layout"]["measure_id"] == measure
    }


def _single(prefix: str, measure: str) -> dict[str, object]:
    (fact,) = (
        fact
        for fact in _feed_rows()
        if _record_id(fact).startswith(prefix)
        and fact["layout"]["measure_id"] == measure
    )
    return fact


def _compile(facts) -> dict[str, object]:
    registry = compile_us_fiscal_target_registry(
        [*packaged_reference_facts(), *facts],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )
    return {spec.name: spec for spec in registry.specs}


@contextlib.contextmanager
def _filing_season_as_a_full_year():
    """The compile with the register of partial-year record sets empty: the
    filing-season rows give a newer total of each AGI group."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fiscal_targets, "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS", {})
        yield


@functools.cache
def _compiled_real() -> dict[str, object]:
    return _compile(_feed_rows())


def _compiled_split_rows(by_name, kind: str) -> dict[str, dict[str, object]]:
    """split -> AGI row id -> compiled spec, for every Table 2.5 child row."""

    measure = _KINDS[kind][0]
    return {
        split: {
            row_id: by_name[f"{_CHILD_RECORD_SET}{split}.{row_id}.{measure}"]
            for row_id in rows
        }
        for split, rows in _split_rows(kind).items()
    }


def _uprating_groups(kind: str) -> dict[tuple[float, float], list[str]]:
    """Map each AGI uprating group to the Table 2.5 bins the compile uprates in it.

    The compile puts a bin in the narrowest filing-season bin that contains it,
    or, when the filing-season bins run finer (Table 2.5's $50,000-and-over
    bin), in the bin's own interval, which the filing-season bins inside it
    cover.
    """

    season = [_agi_bounds(fact) for fact in _filing_season_bins(kind).values()]
    groups: dict[tuple[float, float], list[str]] = {}
    for row_id, fact in next(iter(_split_rows(kind).values())).items():
        if row_id == "total":
            continue
        bounds = _agi_bounds(fact)
        containing = [group for group in season if _inside(bounds, group)]
        group = (
            min(containing, key=lambda item: item[1] - item[0])
            if containing
            else bounds
        )
        groups.setdefault(group, []).append(row_id)
    return groups


def test_fixture_holds_every_table_2_5_and_filing_season_row() -> None:
    """Four child splits x (28 AGI bins + total) x 2 measures, the 8-measure
    all-returns total row, and 16 filing-season AGI bins plus a total for each
    measure: 274 rows."""

    assert len(_feed_rows()) == 274
    for kind in _KINDS:
        rows = _split_rows(kind)
        assert set(rows) == set(_SPLITS)
        for split_rows in rows.values():
            assert len(split_rows) == 29
            assert "total" in split_rows
        assert len(_filing_season_bins(kind)) == 16
    assert (
        sum(
            1
            for fact in _feed_rows()
            if fact["layout"]["record_set_id"] == _ALL_RETURNS_RECORD_SET
        )
        == 8
    )


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_each_child_split_s_agi_bins_tile_agi_and_sum_to_its_total_row(
    kind: str,
) -> None:
    """In each split, the 28 Table 2.5 AGI bins tile AGI and add to the split's
    total row within SOI rounding, so the extraction neither drops a bin, reads
    one twice nor takes one from the total row. A sum can't see two bins'
    values swapped; the verbatim-feed check and the extraction's row guards
    catch that."""

    for split, rows in _split_rows(kind).items():
        bins = {row_id: fact for row_id, fact in rows.items() if row_id != "total"}
        edges = sorted(_agi_bounds(fact) for fact in bins.values())
        assert edges[0][0] == -float("inf")
        assert edges[-1][1] == float("inf")
        assert all(
            left[1] == right[0] for left, right in zip(edges, edges[1:], strict=False)
        ), split
        assert _agi_bounds(rows["total"]) == (-float("inf"), float("inf"))
        gap = sum(fact["value"] for fact in bins.values()) - rows["total"]["value"]
        assert abs(gap) <= _ROUNDING[kind], (split, gap)


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_filing_season_agi_bins_sum_to_the_filing_season_total(kind: str) -> None:
    """Source check for the uprating index: the 16 TY2024 filing-season AGI
    bins tile AGI and add to its all-returns total within SOI rounding."""

    bins = _filing_season_bins(kind)
    edges = sorted(_agi_bounds(fact) for fact in bins.values())
    assert edges[0][0] == -float("inf")
    assert edges[-1][1] == float("inf")
    assert all(
        left[1] == right[0] for left, right in zip(edges, edges[1:], strict=False)
    )
    total = _single(_FILING_SEASON_TOTAL, _KINDS[kind][1])["value"]
    assert abs(sum(fact["value"] for fact in bins.values()) - total) <= _ROUNDING[kind]


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_child_split_totals_add_to_the_all_returns_total(kind: str) -> None:
    """The four splits' total rows add to Table 2.5's all-returns total
    (24,439,936 returns; $66,270,000,000), so no split holds only a subset such
    as one filing status or one component of the credit."""

    split_total = sum(rows["total"]["value"] for rows in _split_rows(kind).values())
    all_returns = _single(_ALL_RETURNS_RECORD_SET, _KINDS[kind][1])["value"]
    assert abs(split_total - all_returns) <= _ROUNDING[kind]


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_ty2023_table_2_5_totals_reconcile_with_irs_published(kind: str) -> None:
    """The TY2023 child-split total rows add to within 10% of the IRS-published
    TY2023 EITC (more than 23 million returns, about $64 billion): 24.44
    million is 6.3% above it and $66.27 billion 3.5% above."""

    total = sum(rows["total"]["value"] for rows in _split_rows(kind).values())
    assert total == pytest.approx(_IRS_PUBLISHED[2023][kind], rel=_PUBLISHED_TOLERANCE)


def test_ty2023_child_split_shares_match_irs_published() -> None:
    """Childless 27.7%, one child 35.5%, two 23.7%, three or more 13.1%,
    against IRS's published 27/36/24/13."""

    rows = _split_rows("returns")
    total = sum(split_rows["total"]["value"] for split_rows in rows.values())
    for split, share in _IRS_TY2023_CHILD_SHARES.items():
        assert rows[split]["total"]["value"] / total == pytest.approx(
            share, abs=_SHARE_TOLERANCE
        ), split


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_compiled_total_rows_sum_to_the_table_2_5_total_and_irs_published(
    kind: str,
) -> None:
    """The regression for microcosm#1227 on real data. The filing-season rows
    bind no target, and every child row takes one factor, Table 2.5's
    all-returns total over the source total rows (24,439,936 returns and
    $66,270,000,000, within the rounding of the rows). So the four total rows
    add to that total, their 112 compiled bins add to it within the rounding
    of the rows, and both are within 10% of IRS's published TY2023 EITC."""

    by_name = _compiled_real()
    assert not [name for name in by_name if name.startswith(_FILING_SEASON)]
    compiled = _compiled_split_rows(by_name, kind)
    source = _split_rows(kind)
    all_returns = _single(_ALL_RETURNS_RECORD_SET, _KINDS[kind][1])
    active = all_returns["value"]
    source_total = sum(rows["total"]["value"] for rows in source.values())
    factor = active / source_total

    totals = {split: rows["total"] for split, rows in compiled.items()}
    bins = [
        spec
        for rows in compiled.values()
        for row_id, spec in rows.items()
        if row_id != "total"
    ]
    assert len(bins) == 4 * 28
    assert sum(spec.value for spec in totals.values()) == pytest.approx(
        active, rel=1e-12
    )
    assert abs(sum(spec.value for spec in bins) - active) <= (
        len(_SPLITS) * _ROUNDING[kind] * factor
    )
    for split, rows in compiled.items():
        for spec in rows.values():
            assert spec.metadata["uprating_index_source_record_id"] == (
                _record_id(all_returns)
            )
            assert float(spec.metadata["uprating_factor"]) == pytest.approx(
                factor, rel=1e-12
            )
        assert rows["total"].value == pytest.approx(
            source[split]["total"]["value"] * factor, rel=1e-12
        )
    compiled_total = sum(spec.value for spec in totals.values())
    assert compiled_total == pytest.approx(
        _IRS_PUBLISHED[2023][kind], rel=_PUBLISHED_TOLERANCE
    )


def _with_filing_season(
    values: dict[tuple[str, str], float],
) -> list[dict[str, object]]:
    """Return the fixture rows with ``values`` (a map from kind and AGI row id)
    in place of the filing-season AGI bins, and each filing-season total equal
    to their sum."""

    measure_kind = {measures[1]: kind for kind, measures in _KINDS.items()}
    totals = {
        kind: sum(
            value for (value_kind, _), value in values.items() if value_kind == kind
        )
        for kind in _KINDS
    }
    rows = []
    for fact in _feed_rows():
        record_id = _record_id(fact)
        kind = measure_kind.get(fact["layout"]["measure_id"])
        if record_id.startswith(_FILING_SEASON_BINS):
            fact = {**fact, "value": values[(kind, fact["layout"]["groupby_value_id"])]}
        elif record_id.startswith(_FILING_SEASON_TOTAL):
            fact = {**fact, "value": totals[kind]}
        rows.append(fact)
    return rows


@st.composite
def _filing_seasons(draw):
    """Any nonnegative TY2024 filing-season EITC by AGI, returns and amount,
    with at least one return and one dollar in total."""

    values = {}
    for kind, ceiling in (("returns", 10**7), ("amount", 5 * 10**10)):
        for row_id in _filing_season_bins(kind):
            values[(kind, row_id)] = draw(st.integers(min_value=0, max_value=ceiling))
        if not any(
            value for (value_kind, _), value in values.items() if value_kind == kind
        ):
            values[(kind, "10k_to_15k")] = 1
    return values


@given(_filing_seasons())
@_SETTINGS
def test_compiled_agi_bins_and_total_rows_both_sum_to_any_filing_season(values) -> None:
    """For any filing-season EITC by AGI, on the real Table 2.5 layout:

    * the four total rows add to the filing season's total, and keep the
      TY2023 child split of the total rows;
    * the 112 AGI bins add to the same total, and within each uprating AGI
      group to the filing season's EITC in that group, keeping the group's
      TY2023 child split.

    The real layout covers both grouping paths: Table 2.5 bins inside one
    filing-season bin, and the $50,000-and-over bin, which spans seven."""

    with _filing_season_as_a_full_year():
        by_name = _compile(_with_filing_season(values))
    for kind in _KINDS:
        compiled = _compiled_split_rows(by_name, kind)
        source = _split_rows(kind)
        season = {
            row_id: (_agi_bounds(fact), values[(kind, row_id)])
            for row_id, fact in _filing_season_bins(kind).items()
        }
        active = sum(value for _, value in season.values())
        source_total = sum(rows["total"]["value"] for rows in source.values())

        totals = sum(rows["total"].value for rows in compiled.values())
        assert totals == pytest.approx(active, rel=1e-9, abs=1e-6)
        for split, rows in compiled.items():
            assert rows["total"].value == pytest.approx(
                source[split]["total"]["value"] * active / source_total,
                rel=1e-9,
                abs=1e-6,
            )

        bins_total = 0.0
        for group, row_ids in _uprating_groups(kind).items():
            group_active = sum(
                value for bounds, value in season.values() if _inside(bounds, group)
            )
            group_source = sum(
                source[split][row_id]["value"]
                for split in _SPLITS
                for row_id in row_ids
            )
            group_compiled = 0.0
            for split in _SPLITS:
                for row_id in row_ids:
                    spec = compiled[split][row_id]
                    assert spec.value == pytest.approx(
                        source[split][row_id]["value"] * group_active / group_source,
                        rel=1e-9,
                        abs=1e-6,
                    )
                    group_compiled += spec.value
            assert group_compiled == pytest.approx(group_active, rel=1e-9, abs=1e-6)
            bins_total += group_compiled
        assert bins_total == pytest.approx(active, rel=1e-9, abs=1e-6)


@given(growth=st.integers(min_value=25, max_value=400))
@_SETTINGS
def test_uniform_growth_keeps_each_split_s_bins_summing_to_its_total_row(
    growth: int,
) -> None:
    """When every AGI group's EITC grows by one factor, each split's 28
    compiled AGI bins add to its compiled total row within twice the source's
    rounding allowance (10 returns or $10,000) times the factor.

    The compile scales each total row by the filing-season bins' sum over the
    four total rows' sum, here the factor times all Table 2.5 bins over all
    total rows. A split's compiled gap (bins less total row) then equals
    ``factor * (g - t / T * G)``, where ``g`` is its source gap, ``t`` its
    source total row, ``T`` the four source total rows' sum and ``G`` the four
    source gaps' sum. On this fixture ``g - t / T * G`` stays within one
    allowance, so each compiled gap stays within one allowance times the
    factor.
    """

    factor = growth / 100
    values: dict[tuple[str, str], float] = {}
    for kind in _KINDS:
        source = _split_rows(kind)
        season = {
            row_id: _agi_bounds(fact)
            for row_id, fact in _filing_season_bins(kind).items()
        }
        for row_id in season:
            values[(kind, row_id)] = 0.0
        for group, row_ids in _uprating_groups(kind).items():
            group_source = sum(
                source[split][row_id]["value"]
                for split in _SPLITS
                for row_id in row_ids
            )
            # Put the whole group on one filing-season bin inside it; the
            # $50,000-and-over group sums its seven filing-season bins.
            first = min(
                (row_id for row_id, bounds in season.items() if _inside(bounds, group)),
                key=lambda row_id: season[row_id],
            )
            values[(kind, first)] = group_source * factor

    with _filing_season_as_a_full_year():
        by_name = _compile(_with_filing_season(values))
    for kind in _KINDS:
        for split, rows in _compiled_split_rows(by_name, kind).items():
            bins = sum(spec.value for row_id, spec in rows.items() if row_id != "total")
            assert bins == pytest.approx(
                rows["total"].value, abs=2 * _ROUNDING[kind] * factor
            ), (kind, split)


def test_fixture_rows_are_verbatim_pinned_feed_rows() -> None:
    """On a machine that has the pinned feed (CI has none), the fixture matches
    the feed's rows for these record sets byte for byte.

    It first checks the feed's sha256 against the pin in ``chronicle_feed.json``.
    It fails after a re-pin that changes any of those rows. To refresh the
    fixture, take the new feed's lines for the same record sets, sort them by
    ``lineage.source_record_id`` and write one per line. Compare the old and
    new rows field by field first, and check any changed value against the
    workbooks this module's docstring names.
    """

    feed_path = _load_repo_tool("build_us_target_parity_manifest").DEFAULT_FEED_PATH
    if not feed_path.exists():
        pytest.skip(f"pinned feed not present at {feed_path}")
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    pinned = load_us_chronicle_feed().facts_sha256
    with feed_path.open("rb") as feed:
        digest = hashlib.file_digest(feed, "sha256").hexdigest()
    assert digest == pinned, (
        f"{feed_path.name} has sha256 {digest}; chronicle_feed.json pins {pinned}"
    )
    record_sets = {fact["layout"]["record_set_id"] for fact in _feed_rows()}
    with feed_path.open(encoding="utf-8") as feed:
        feed_rows = sorted(
            line.rstrip("\n")
            for line in feed
            if json.loads(line)["layout"]["record_set_id"] in record_sets
        )
    fixture_rows = sorted(
        line.rstrip("\n")
        for line in _FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    assert fixture_rows == feed_rows, (
        f"{_FIXTURE.name} differs from {feed_path.name}'s rows for its record "
        "sets; refresh it as this test's docstring says"
    )
