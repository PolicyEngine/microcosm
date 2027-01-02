"""Universal Credit take-up by award band and family type (microcosm#1334)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime import uc_take_up
from microcosm.build.uk_runtime.frs_take_up import (
    UK_TAKE_UP_SIGNAL_OUTPUTS,
    UKTakeUpPopulationPolicy,
)
from microcosm.build.uk_runtime.measure_simulation import (
    _uc_calibration_composition,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract
from microcosm.build.uk_runtime.uc_deduction_attributes import (
    UC_DEDUCTION_OUTPUT_COLUMNS,
)
from microcosm.build.uk_runtime.uc_take_up import (
    UC_AWARD_BAND_LABELS,
    UC_FAMILY_TYPES,
    UC_TAKE_UP_AGE_MONTHS,
    UC_TAKE_UP_AGE_RESOURCE,
    UC_TAKE_UP_ENTITLEMENT_VARIABLES,
    UC_TAKE_UP_LCWRA_MONTHS,
    UC_TAKE_UP_LCWRA_RECORD_SETS,
    UC_TAKE_UP_LCWRA_RESOURCE,
    UC_TAKE_UP_MONTHS,
    UC_TAKE_UP_RESOURCE,
    UC_TAKE_UP_STAGE_NAME,
    UKUCTakeUpStageTransform,
    _assert_stage_parameters,
    assign_award_band_take_up,
    load_uc_award_band_targets,
    load_uc_lcwra_households_target,
    load_uc_young_people_target,
    redraw_uc_take_up,
    uc_award_band_targets_from_rows,
    uc_award_bands,
    uc_family_types,
    uc_lcwra_households_target_from_rows,
    uc_young_people_target_from_rows,
    working_age_housing_benefit_receipt,
)
from microcosm.frame import WeightKind

_POLICY = UKTakeUpPopulationPolicy(
    adult_age=18, state_pension_age=66, instant="2024-01-01", source="test"
)


def _targets(**cells: float) -> dict[tuple[str, int], float]:
    """Every cell zero but the ones named ``FAMILY_band``."""

    targets = {
        (name, index): 0.0
        for name, _ in UC_FAMILY_TYPES
        for index in range(len(UC_AWARD_BAND_LABELS))
    }
    for key, value in cells.items():
        name, index = key.rsplit("_", 1)
        targets[(name, int(index))] = value
    return targets


def _assign(**overrides):
    count = len(overrides["award"])
    arguments = {
        "family": np.full(count, "SINGLE", dtype=object),
        "population": np.ones(count, dtype=bool),
        "reporter": np.zeros(count, dtype=bool),
        "moved": np.zeros(count, dtype=bool),
        "moved_claim": np.zeros(count),
        "previous": np.zeros(count, dtype=bool),
        "weights": np.ones(count),
        "draws": np.linspace(0.01, 0.99, count),
        "great_britain": np.ones(count, dtype=bool),
        "source_ids": np.arange(count),
        "minimum_pool_sources": 1,
        **overrides,
    }
    return assign_award_band_take_up(**arguments)


def test_award_bands_follow_the_registry_pence_edges() -> None:
    # (1,200 i, 1,200 (i + 1)] a year in whole pence, -1 for no award, and one
    # open band above GBP 30,000 (DWP's "GBP 2,500.01 or over").
    awards = np.asarray([0.0, 0.004, 0.006, 1200.0, 1200.01, 30_000.0, 30_000.01])
    assert uc_award_bands(awards).tolist() == [-1, -1, 0, 0, 1, 24, 25]
    assert UC_AWARD_BAND_LABELS[0] == "£0.01 to £100.00"
    assert UC_AWARD_BAND_LABELS[24] == "£2400.01 to £2500.00"
    assert UC_AWARD_BAND_LABELS[25] == "£2500.01 or over"


def _rows(value_for=lambda family, band, month: 10.0):
    rows = []
    for month in UC_TAKE_UP_MONTHS:
        for _, family in (*UC_FAMILY_TYPES, (None, "Unknown or missing family type")):
            for band in (*UC_AWARD_BAND_LABELS, "No payment"):
                rows.append(
                    {
                        "concept": "dwp.uc_households",
                        "measure_id": "benefit_units",
                        "dimensions": {
                            "family_type": family,
                            "monthly_award_amount_bands": band,
                        },
                        "period": {"type": "month", "value": month},
                        "value": value_for(family, band, month),
                    }
                )
    return rows


def test_targets_are_the_mean_of_the_nine_monthly_counts() -> None:
    months = {month: index for index, month in enumerate(UC_TAKE_UP_MONTHS)}
    targets = uc_award_band_targets_from_rows(
        _rows(lambda family, band, month: 9.0 * months[month])
    )
    # The unknown family type and the households with no payment are no cell.
    assert len(targets) == 4 * 26
    assert targets[("SINGLE", 0)] == pytest.approx(36.0)
    assert targets[("COUPLE_WITH_CHILDREN", 25)] == pytest.approx(36.0)

    short = [row for row in _rows() if row["period"]["value"] != "2025-12"]
    with pytest.raises(ValueError, match="every family type and award band"):
        uc_award_band_targets_from_rows(short)
    repeated = [*_rows(), _rows()[0]]
    with pytest.raises(ValueError, match="repeat"):
        uc_award_band_targets_from_rows(repeated)


def test_committed_targets_are_the_registry_rows_values() -> None:
    targets = load_uc_award_band_targets()
    assert len(targets) == 4 * 26
    # The registry's dwp/uc_payment_dist rows average the same months: their
    # 2025 values for two cells, as published facts (Stat-Xplore, GB).
    assert targets[("SINGLE", 0)] == pytest.approx(805_314 / 9)
    assert targets[("COUPLE_NO_CHILDREN", 0)] == pytest.approx(7_506.333, abs=1e-3)


def test_family_types_are_the_calibration_measures() -> None:
    # Single; lone parent with an under-20 child who is no UC child; couple
    # without children; couple with a UC child; a single parent's 20-year-old
    # non-dependent who is not a child for DWP.
    person = pd.DataFrame(
        {
            "person_id": range(9),
            "person_benunit_id": [1, 2, 2, 3, 3, 4, 4, 4, 5],
            "age": [30, 40, 19, 35, 36, 30, 31, 5, 45],
            "is_benunit_head": [1, 1, 0, 1, 0, 1, 0, 0, 1],
            "is_parent": [0, 1, 0, 0, 0, 1, 1, 0, 0],
        }
    )
    benunit = pd.DataFrame(
        {"benunit_id": [1, 2, 3, 4, 5], "dependent_children": [0, 1, 0, 1, 0]}
    )
    qualifying = np.asarray([0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=bool)
    frame = SimpleNamespace(
        table=lambda name: {"person": person, "benunit": benunit}[name]
    )
    simulation = SimpleNamespace(calculate=lambda variable, year: qualifying)
    measured, _ = _uc_calibration_composition(frame, simulation, 2025)

    families = uc_family_types(person, benunit, qualifying)
    assert families.tolist() == measured.tolist()
    assert families.tolist() == [
        "SINGLE",
        "LONE_PARENT",
        "COUPLE_NO_CHILDREN",
        "COUPLE_WITH_CHILDREN",
        "SINGLE",
    ]


def test_a_pool_realizes_dwp_count_with_reporters_first() -> None:
    # Ten entitled singles in band 0: two reporters of weight 2, eight
    # non-reporters of weight 1. DWP counts 7, so the drawn units must carry 3.
    award = np.full(10, 600.0)
    reporter = np.asarray([True, True] + [False] * 8)
    weights = np.asarray([2.0, 2.0] + [1.0] * 8)
    draws = np.asarray([0.9, 0.9, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    would_claim, receipt = _assign(
        award=award,
        reporter=reporter,
        weights=weights,
        draws=draws,
        targets=_targets(SINGLE_0=7.0),
    )

    assert would_claim[reporter].all()
    # The three drawn units with the lowest uniforms claim, the rest do not.
    assert would_claim[2:].tolist() == [True, True, True] + [False] * 5
    assert float(weights[would_claim].sum()) == pytest.approx(7.0)
    single = receipt["families"]["SINGLE"]
    assert single["caseload_after"] == pytest.approx(7.0)
    assert single["reachable_pools_caseload_after"] == pytest.approx(7.0)
    assert single["reachable_pools_dwp_caseload"] == pytest.approx(7.0)
    assert receipt["reporters_not_claiming"] == 0
    assert receipt["changed_outside_draw"] == 0


def test_the_draw_keeps_earlier_claimants_when_the_rate_rises() -> None:
    # The early single-rate draw claimed the two lowest uniforms; a pool that
    # needs five claims keeps them and adds the next three.
    award = np.full(8, 2_000.0)
    draws = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    previous = draws < 0.25
    would_claim, _ = _assign(
        award=award, draws=draws, previous=previous, targets=_targets(SINGLE_1=5.0)
    )
    assert would_claim.tolist() == [True] * 5 + [False] * 3
    assert (would_claim | ~previous).all()


def test_a_pool_nearer_zero_than_its_first_unit_draws_no_claimant() -> None:
    # Two entitled non-reporters of weight 100 and a DWP count of 10: no
    # claimant (0) is nearer the count than one (100), so neither claims
    # (Vahid's review of #1344, item 15).
    award = np.full(2, 600.0)
    would_claim, _ = _assign(
        award=award,
        weights=np.asarray([100.0, 100.0]),
        draws=np.asarray([0.2, 0.7]),
        targets=_targets(SINGLE_0=10.0),
    )
    assert not would_claim.any()
    # One unit's weight past half the count, and the first claimant is nearer.
    would_claim, _ = _assign(
        award=award,
        weights=np.asarray([100.0, 100.0]),
        draws=np.asarray([0.2, 0.7]),
        targets=_targets(SINGLE_0=60.0),
    )
    assert would_claim.tolist() == [True, False]


def test_a_family_type_that_cannot_meet_its_count_is_flagged_unreachable() -> None:
    # Band 0: reporters alone exceed DWP's count; band 2: the count exceeds
    # every entitled unit. Each band keeps its own pool: the two gaps offset,
    # the remaining shortfall takes band 0's one drawn unit, and the family
    # type still falls short, so every drawn unit claims (microcosm#1428).
    award = np.asarray([100.0] * 4 + [3_000.0] * 4)
    reporter = np.asarray([True, True, True, False, False, False, False, False])
    would_claim, receipt = _assign(
        award=award,
        reporter=reporter,
        previous=np.asarray([False, False, False, True, False, False, False, False]),
        targets=_targets(SINGLE_0=2.0, SINGLE_2=10.0),
        # Band 0's four units copy two source households.
        source_ids=np.asarray([0, 0, 1, 1, 4, 5, 6, 7]),
        minimum_pool_sources=1,
    )
    assert would_claim.all()
    flags = {
        pool["bands"][0]: pool["target_unreachable"]
        for pool in receipt["pools"]
        if pool["family_type"] == "SINGLE"
    }
    # A pool on fewer than three sources withholds its flag; band 2's pool,
    # with the empty band 1 and those above, rests on four.
    assert flags == {
        UC_AWARD_BAND_LABELS[0]: "<3",
        UC_AWARD_BAND_LABELS[1]: "target_exceeds_entitled",
    }
    assert all("rate" not in pool for pool in receipt["pools"])
    # With three or more sources behind a pool the flag says which side it is
    # on: the singles' reporters exceed their count, and the couples' count
    # exceeds every entitled unit.
    family = np.asarray(["SINGLE"] * 12 + ["COUPLE_NO_CHILDREN"] * 12, dtype=object)
    _, receipt = _assign(
        award=np.asarray([100.0] * 12 + [3_000.0] * 12),
        family=family,
        reporter=np.asarray([True] * 12 + [False] * 12),
        targets=_targets(SINGLE_0=2.0, COUPLE_NO_CHILDREN_2=50.0),
        minimum_pool_sources=1,
    )
    flags = {
        pool["family_type"]: pool["target_unreachable"]
        for pool in receipt["pools"]
        if pool["family_type"] in {"SINGLE", "COUPLE_NO_CHILDREN"}
    }
    assert flags == {
        "SINGLE": "undrawn_claims_reach_target",
        "COUPLE_NO_CHILDREN": "target_exceeds_entitled",
    }
    # No pool is reachable, so the gate's reachable totals are empty.
    assert receipt["families"]["SINGLE"]["reachable_pools_dwp_caseload"] == 0.0


def test_an_unmet_pool_passes_its_gap_to_the_neighbour_with_more_room() -> None:
    # Band 0: four drawn units and a count of 3 (one to spare); band 2: two
    # drawn units and a count of 5 (three short); band 4: ten drawn units and a
    # count of 5 (five to spare). Band 2 is held at its two claims and passes
    # its three to band 4, which has more room; band 0 keeps its own count, and
    # the singles land on DWP's 13 (microcosm#1428 review, finding 7).
    award = np.asarray([600.0] * 4 + [3_000.0] * 2 + [5_500.0] * 10)
    would_claim, receipt = _assign(
        award=award, targets=_targets(SINGLE_0=3.0, SINGLE_2=5.0, SINGLE_4=5.0)
    )
    assert int(would_claim[:4].sum()) == 3
    assert would_claim[4:6].all()
    assert int(would_claim[6:].sum()) == 8
    single = receipt["families"]["SINGLE"]
    assert single["caseload_after"] == pytest.approx(13.0)
    assert single["reachable_pools_dwp_caseload"] == pytest.approx(13.0)
    # On equal room the lower neighbour takes the gap.
    award = np.asarray([600.0] * 3 + [3_000.0] + [5_500.0] * 3)
    would_claim, _ = _assign(
        award=award, targets=_targets(SINGLE_0=1.0, SINGLE_2=2.0, SINGLE_4=1.0)
    )
    assert [
        int(would_claim[:3].sum()),
        int(would_claim[3]),
        int(would_claim[4:].sum()),
    ] == [2, 1, 1]


def test_an_overshooting_pool_passes_its_excess_to_one_with_drawn_claims() -> None:
    # Band 0: three reporters, one drawn unit and a count of 1 (two over);
    # band 2: six drawn units and a count of 4. Band 0 is held at its
    # reporters and its drawn unit does not claim; its two over come off band
    # 2, whose drawn units carry the two claims DWP's 5 leaves. A joined pool
    # had let band 0's drawn unit claim (microcosm#1428 review, finding 7).
    award = np.asarray([600.0] * 4 + [3_000.0] * 6)
    reporter = np.asarray([True] * 3 + [False] * 7)
    would_claim, receipt = _assign(
        award=award, reporter=reporter, targets=_targets(SINGLE_0=1.0, SINGLE_2=4.0)
    )
    assert would_claim[:3].all()
    assert not would_claim[3]
    assert int(would_claim[4:].sum()) == 2
    assert receipt["families"]["SINGLE"]["caseload_after"] == pytest.approx(5.0)


def test_gaps_offset_before_they_pass() -> None:
    # One pool overshoots by 1 and another falls short by 6: the excess
    # offsets the shortfall, and only the remaining 5 look for room
    # (microcosm#1428 review, finding 7).
    counts, unplaced = uc_take_up._pass_unmet_gaps([(2.0, 3.0, 1.0), (10.0, 0.0, 4.0)])
    assert counts == [4.0, 4.0]
    assert unplaced == [0.0, 4.0]
    # A feasible family type keeps its total: 3 + 5 + 5 over pools that hold
    # 0-4, 0-2 and 0-10.
    counts, unplaced = uc_take_up._pass_unmet_gaps(
        [(3.0, 0.0, 4.0), (5.0, 0.0, 2.0), (5.0, 0.0, 10.0)]
    )
    assert counts == [3.0, 2.0, 8.0]
    assert not any(unplaced)


def test_undrawn_units_keep_their_flag_and_count_at_their_expected_claim() -> None:
    # Twice over: a unit with no award (keeps its early claim); one outside
    # the age population (keeps no claim); one moved off its legacy benefits,
    # with an expected claim of 0.5 at the closure (kept, counted at 0.5); and
    # four drawn units. DWP counts 5, so four of the eight drawn units claim.
    award = np.tile([0.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0], 2)
    draws = np.concatenate(
        [
            [0.9, 0.1, 0.1, 0.2, 0.4, 0.6, 0.8],
            [0.9, 0.1, 0.1, 0.201, 0.401, 0.601, 0.801],
        ]
    )
    would_claim, receipt = _assign(
        award=award,
        population=np.tile([True, False, True, True, True, True, True], 2),
        moved=np.tile([False, False, True, False, False, False, False], 2),
        moved_claim=np.tile([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], 2),
        previous=np.tile([True, False, False, True, True, True, True], 2),
        draws=draws,
        targets=_targets(SINGLE_0=5.0),
    )
    assert would_claim.tolist() == [True, False, False, True, True, False, False] * 2
    single = receipt["families"]["SINGLE"]
    # Before: the moved units at 0.5 each and eight drawn claimants.
    assert single["caseload_before"] == pytest.approx(9.0)
    assert single["caseload_after"] == pytest.approx(5.0)
    assert receipt["changed_outside_draw"] == 0
    assert receipt["moved_units"] == "<3"


def test_rates_are_solved_over_great_britain_and_drawn_in_northern_ireland() -> None:
    # Four Great Britain units and four heavy Northern Ireland units in one
    # pool. DWP counts 2 in Great Britain: its two lowest uniforms claim, and
    # Northern Ireland's units claim below the same uniform.
    award = np.full(8, 900.0)
    gb = np.asarray([True] * 4 + [False] * 4)
    draws = np.asarray([0.1, 0.3, 0.5, 0.7, 0.05, 0.25, 0.35, 0.9])
    would_claim, receipt = _assign(
        award=award,
        great_britain=gb,
        weights=np.asarray([1.0] * 4 + [50.0] * 4),
        draws=draws,
        targets=_targets(SINGLE_0=2.0),
    )
    assert would_claim[gb].tolist() == [True, True, False, False]
    assert would_claim[~gb].tolist() == [True, True, False, False]


def test_bands_pool_until_the_drawn_units_rest_on_enough_sources() -> None:
    # Bands 0 and 1 each hold one source household's drawn unit, band 3 two,
    # band 5 one: with three sources a pool, bands 0 to 3 pool, and band 5's
    # short pool joins them.
    award = np.asarray([600.0, 1_800.0, 4_000.0, 4_100.0, 6_500.0])
    _, receipt = _assign(
        award=award,
        source_ids=np.asarray([1, 2, 3, 4, 5]),
        targets=_targets(SINGLE_0=1.0),
        minimum_pool_sources=3,
    )
    singles = [
        pool["bands"] for pool in receipt["pools"] if pool["family_type"] == "SINGLE"
    ]
    assert singles == [list(UC_AWARD_BAND_LABELS)]
    _, receipt = _assign(
        award=award,
        source_ids=np.asarray([1, 2, 3, 4, 5]),
        targets=_targets(SINGLE_0=1.0),
        minimum_pool_sources=2,
    )
    singles = [
        pool["bands"] for pool in receipt["pools"] if pool["family_type"] == "SINGLE"
    ]
    assert singles[0] == list(UC_AWARD_BAND_LABELS[:2])
    assert singles[1] == list(UC_AWARD_BAND_LABELS[2:])
    # Copies of one source household count once.
    _, receipt = _assign(
        award=award,
        source_ids=np.asarray([1, 1, 1, 1, 1]),
        targets=_targets(SINGLE_0=1.0),
        minimum_pool_sources=2,
    )
    assert [
        pool["bands"] for pool in receipt["pools"] if pool["family_type"] == "SINGLE"
    ] == [list(UC_AWARD_BAND_LABELS)]


def test_the_receipt_bands_counts_and_carries_no_rate() -> None:
    award = np.full(40, 1_500.0)
    _, receipt = _assign(
        award=award,
        weights=np.full(40, 3.0),
        targets=_targets(SINGLE_1=60.0),
    )
    # Counts of records are banded or rounded, and one or two are withheld
    # (UKDS CD137 cl. 8).
    assert receipt["drawn_units"] == 40
    assert receipt["drawn_units_northern_ireland"] == 0
    pool = next(
        pool
        for pool in receipt["pools"]
        if pool["family_type"] == "SINGLE" and pool["support"] != 0
    )
    assert pool["support"] == "30+"
    assert pool["drawn_support"] == "30+"
    assert set(pool) == {
        "family_type",
        "bands",
        "dwp_caseload",
        "support",
        "drawn_support",
        "target_unreachable",
    }
    _, small = _assign(award=np.full(2, 1_500.0), targets=_targets(SINGLE_1=2.0))
    assert small["drawn_units"] == "<3"
    assert small["families"]["SINGLE"]["caseload_after"] == "<3"


def test_the_receipt_counts_clone_zero_source_households_at_any_k() -> None:
    """Three geographic clones that repeat clone 0's units, each at a third of
    its weight, give clone 0's receipt: the drawn, moved, kept and changed
    units are counted in distinct source households among clone 0's units, so
    two units of one household count once, where counts of rows would read
    three times as many (microcosm#931)."""

    units = 40
    arrays = {
        "award": np.full(units, 1_500.0),
        "family": np.full(units, "SINGLE", dtype=object),
        "population": np.ones(units, dtype=bool),
        "reporter": np.arange(units) < 4,
        "moved": (np.arange(units) >= 4) & (np.arange(units) < 8),
        "moved_claim": np.where(np.arange(units) < 8, 0.5, 0.0),
        "previous": np.arange(units) % 5 == 0,
        "draws": np.linspace(0.01, 0.99, units),
        "great_britain": np.arange(units) < 36,
        "source_ids": np.repeat(np.arange(units // 2), 2),
    }
    receipts = {}
    for clones in (1, 3):
        _, receipts[clones] = _assign(
            **{name: np.tile(values, clones) for name, values in arrays.items()},
            weights=np.full(units * clones, 3.0 / clones),
            counted=np.arange(units * clones) < units,
            targets=_targets(SINGLE_1=60.0),
        )
    keys = (
        "reporters_not_claiming",
        "changed_outside_draw",
        "drawn_units",
        "drawn_units_northern_ireland",
        "moved_units",
        "legacy_kept_units",
        "set_true",
        "set_false",
    )
    assert {key: receipts[3][key] for key in keys} == {
        key: receipts[1][key] for key in keys
    }
    # 32 drawn units in 16 households, rounded to the nearest ten.
    assert receipts[1]["drawn_units"] == 20


def test_inputs_must_align_and_name_known_cells() -> None:
    with pytest.raises(ValueError, match="must align"):
        _assign(award=np.ones(3), draws=np.ones(2), targets=_targets())
    with pytest.raises(ValueError, match="unknown"):
        _assign(
            award=np.ones(2),
            family=np.asarray(["SINGLE", "TRIPLE"], dtype=object),
            targets=_targets(),
        )
    with pytest.raises(ValueError, match="missing cells"):
        _assign(award=np.ones(2), targets={("SINGLE", 0): 1.0})


class _StubEngine:
    country = "uk"

    def __init__(
        self, awards: dict[int, float], lcwra: dict[int, float] | None = None
    ) -> None:
        self.awards = awards
        self.lcwra = lcwra or {}
        self.calls: list[tuple[tuple[str, ...], str, str | None]] = []
        self.claims_seen: list[bool] | None = None
        self.deduction_columns_seen: bool | None = None

    def materialize(self, frame, variables, period, *, dataset_period=None):
        self.calls.append(
            (
                tuple(variables),
                str(period),
                None if dataset_period is None else str(dataset_period),
            )
        )
        benunit = frame.table("benunit")
        self.claims_seen = benunit["would_claim_uc"].tolist()
        self.deduction_columns_seen = set(UC_DEDUCTION_OUTPUT_COLUMNS) <= set(
            benunit.columns
        )
        ids = benunit["benunit_id"].to_numpy()
        person = frame.table("person")
        values = {
            "universal_credit": np.asarray([self.awards[int(i)] for i in ids]),
            "legacy_benefits_closed": np.zeros(len(ids), dtype=bool),
            "is_child_or_qualifying_young_person_for_universal_credit": (
                person["age"].to_numpy() < 16
            ),
            "uc_LCWRA_element": np.asarray([self.lcwra.get(int(i), 0.0) for i in ids]),
        }
        return {name: values[name] for name in variables}


_LEGACY_REPORTS = (
    "child_tax_credit_reported",
    "working_tax_credit_reported",
    "housing_benefit_reported",
    "esa_income_reported",
    "income_support_reported",
    "jsa_income_reported",
)


def _frame(time_period: str = "2024"):
    # Units 1 to 3 in Wales, unit 4 in Northern Ireland; unit 1 reports UC,
    # unit 3 has no award.
    person = pd.DataFrame(
        {
            "person_id": [11, 21, 31, 41],
            "person_benunit_id": [1, 2, 3, 4],
            "person_household_id": [1, 2, 3, 4],
            "age": [30, 40, 50, 35],
            "is_uc_claimant": [True] * 4,
            "is_benunit_head": [True] * 4,
            "is_parent": [False] * 4,
            # The legacy reports that count are the claimant's and partner's
            # (pe-uk#2549).
            "is_claimant_or_partner": [True] * 4,
            "universal_credit_reported": [1_000.0, 0.0, 0.0, 0.0],
            **{column: [0.0] * 4 for column in _LEGACY_REPORTS},
        }
    )
    benunit = pd.DataFrame(
        {
            "benunit_id": [1, 2, 3, 4],
            "dependent_children": [0, 0, 0, 0],
            "would_claim_uc": [True, True, True, False],
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3, 4],
            "region": ["WALES", "WALES", "WALES", "NORTHERN_IRELAND"],
            "source_household_id": [101, 102, 103, 104],
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        household_weights=np.asarray([10.0, 10.0, 10.0, 10.0]),
        weight_kind=WeightKind.IMPORTANCE,
        time_period=time_period,
    )


def _redraw(frame, engine):
    return redraw_uc_take_up(
        frame,
        engine=engine,
        population_policy=_POLICY,
        targets=_targets(SINGLE_0=10.0),
        closure_rates={"all": 0.8},
        minimum_pool_sources=1,
    )


def test_redraw_reads_the_paid_award_once_and_rewrites_only_would_claim_uc() -> None:
    engine = _StubEngine({1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0})
    frame = _frame()

    result = _redraw(frame, engine)

    # One read at the calibration year on the frame stamped with its survey
    # year, every unit claiming and carrying its deduction attributes, so the
    # award is the one the engine pays a claimant.
    assert engine.calls == [(UC_TAKE_UP_ENTITLEMENT_VARIABLES, "2025", "2024")]
    assert engine.claims_seen == [True, True, True, True]
    assert engine.deduction_columns_seen is True
    after = result.frame.table("benunit")
    # The reporter's 10 meets DWP's 10, so the drawn unit 2 stops claiming and
    # Northern Ireland's unit 4 draws at the same rate; unit 3, with no award,
    # keeps its claim.
    assert after["would_claim_uc"].tolist() == [True, False, True, False]
    for entity in ("person", "household"):
        pd.testing.assert_frame_equal(
            result.frame.table(entity), frame.table(entity), check_exact=True
        )
    pd.testing.assert_frame_equal(
        after.drop(columns=["would_claim_uc"]),
        frame.table("benunit").drop(columns=["would_claim_uc"]),
    )
    evidence = result.evidence()
    assert evidence["stage"] == UC_TAKE_UP_STAGE_NAME
    assert evidence["entitlement_year"] == 2025
    assert evidence["solve_scope"] == "great_britain"
    assert evidence["population_state_pension_age"] == 66


def test_redraw_refuses_a_frame_outside_the_declared_dataset_year() -> None:
    engine = _StubEngine({1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0})
    with pytest.raises(ValueError, match="survey_year 2024 values"):
        _redraw(_frame("2025"), engine)
    assert engine.calls == []


def _stage() -> SourceStageSpec:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    return spec.sources.stage_map()[UC_TAKE_UP_STAGE_NAME]


def test_committed_manifest_declares_the_stage_and_its_rewrite() -> None:
    stage = _stage()

    assert stage.grain == "benunit"
    assert stage.outputs == ()
    assert stage.rewrites == ("would_claim_uc",)
    _assert_stage_parameters(stage)
    assert [artifact["resource"] for artifact in stage.artifacts] == [
        UC_TAKE_UP_RESOURCE,
        UC_TAKE_UP_AGE_RESOURCE,
        UC_TAKE_UP_LCWRA_RESOURCE,
        uc_take_up.UC_TAKE_UP_YOUNG_LCWRA_RESOURCE,
    ]
    transform = UKUCTakeUpStageTransform(
        stage=stage,
        engine=_StubEngine({1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0}),
        population_policy=_POLICY,
        targets=_targets(SINGLE_0=10.0),
        closure_rates={"all": 0.8},
    )
    # The stage passes DWP's young LCWRA count, so the frame carries the flag
    # uc_limited_capability stores before it (part 3 of
    # PolicyEngine/microcosm#1663).
    frame = _frame()
    person = frame.table("person").copy()
    person["uc_limited_capability_for_WRA"] = False
    transform(
        uk_national_frame(
            person=person,
            benunit=frame.table("benunit"),
            household=frame.table("household"),
            household_weights=frame.weights_for("household").values,
            weight_kind=WeightKind.IMPORTANCE,
            time_period="2024",
        )
    )
    assert transform.checkpoint_metadata()["evidence"]["stage"] == UC_TAKE_UP_STAGE_NAME
    # The stage runs after the last writer of the capital and UC reports, the
    # UC limited capability flags (microcosm#1095, Y1) and the housing costs
    # element claim (microcosm#1710), so its draw sees the awards that claim
    # leaves, and before the Move to UC draw reads would_claim_uc.
    order = [stage.stage for stage in load_country_spec("uk").sources.stages]
    position = order.index(UC_TAKE_UP_STAGE_NAME)
    assert order[position - 3 : position] == [
        "uc_capital_coherence",
        "uc_limited_capability",
        "uc_housing_costs_claim",
    ]
    assert order[position + 1] == "uc_legacy_closure_take_up"


def test_stage_parameters_refuse_drift() -> None:
    stage = _stage()
    operations = []
    for operation in stage.operations:
        payload = {"kind": operation.kind, **dict(operation.parameters)}
        if operation.kind == "assign_award_band_take_up_residual":
            payload["minimum_pool_sources"] = 10
        operations.append(payload)
    drifted = SourceStageSpec.from_mapping({**stage.__dict__, "operations": operations})
    with pytest.raises(ValueError, match="declaration drifted"):
        _assert_stage_parameters(drifted)
    with pytest.raises(ValueError, match="expected 'uc_take_up'"):
        _assert_stage_parameters(replace(stage, stage="frs_take_up"))


def test_terminal_signal_gate_leaves_would_claim_uc_to_the_stage_gate() -> None:
    assert all(output != "would_claim_uc" for _, output, _ in UK_TAKE_UP_SIGNAL_OUTPUTS)


def test_contract_records_the_u8_ruling_and_keeps_the_early_rate() -> None:
    # María's ruling of 2026-10-21 lifts U8 for entitled units, which uc_take_up
    # draws by award band and family type; 0.55 stays the early draw's rate,
    # which a unit with no award keeps (microcosm#1334).
    contract = load_uk_take_up_contract()
    entry = contract.entry("universal_credit")
    assert contract.rate("universal_credit") == 0.55
    assert entry.source["status"] == "frozen_by_adjudication"
    freeze = entry.source["freeze"]
    assert freeze["approved_by"] == "juaristi22"
    assert freeze["approved_on"] == "2026-10-21"
    assert "microcosm#1334" in freeze["adjudication"]
    assert "uc_take_up" in freeze["decision"]


def test_the_receipt_counts_working_age_housing_benefit_kept_and_drawn() -> None:
    # Vahid's review of #1344, item 7: 30 units, each its own source; 20 report
    # Housing Benefit, 4 of those the engine moves off legacy benefits, and the
    # redraw sets 6 of the other 16 to claim UC, so 10 keep the award.
    count = 30
    person = pd.DataFrame(
        {
            "person_id": np.arange(count),
            "person_benunit_id": np.arange(count),
            "housing_benefit_reported": [100.0] * 20 + [0.0] * 10,
        }
    )
    benunit = pd.DataFrame({"benunit_id": np.arange(count)})
    moved = np.zeros(count, dtype=bool)
    moved[16:20] = True
    uc_after = np.zeros(count, dtype=bool)
    uc_after[:6] = True

    def receipt_for(uc_after: np.ndarray) -> dict:
        return working_age_housing_benefit_receipt(
            person=person,
            benunit=benunit,
            population=np.ones(count, dtype=bool),
            moved=moved,
            uc_before=np.zeros(count, dtype=bool),
            uc_after=uc_after,
            weights=np.ones(count),
            great_britain=np.ones(count, dtype=bool),
            source_ids=np.arange(count),
        )

    receipt = receipt_for(uc_after)
    assert receipt["reporting_units"] == pytest.approx(16.0)
    assert receipt["keeping_housing_benefit_before"] == pytest.approx(16.0)
    assert receipt["keeping_housing_benefit_after"] == pytest.approx(10.0)
    # Six drawn units rest on six sources: their weight is given.
    assert receipt["drawn_onto_universal_credit"] == pytest.approx(6.0)
    # Two drawn units rest on fewer than three sources: no weighted figure.
    two = np.zeros(count, dtype=bool)
    two[:2] = True
    receipt = receipt_for(two)
    assert receipt["keeping_housing_benefit_after"] == pytest.approx(14.0)
    assert receipt["drawn_onto_universal_credit"] == "<3"


def test_a_unit_keeping_a_legacy_benefit_is_not_drawn_onto_uc() -> None:
    # Vahid's review of #1344, item 7: a unit reporting a legacy benefit the
    # engine leaves in place keeps it, so the pool's draw skips it and counts
    # it at its stored flag, however many claims the pool needs.
    award = np.full(4, 600.0)
    legacy_kept = np.asarray([True, False, False, False])
    draws = np.asarray([0.01, 0.2, 0.3, 0.4])
    would_claim, receipt = _assign(
        award=award,
        draws=draws,
        legacy_kept=legacy_kept,
        targets=_targets(SINGLE_0=3.0),
    )
    assert would_claim.tolist() == [False, True, True, True]
    kept_previous, _ = _assign(
        award=award,
        draws=draws,
        legacy_kept=legacy_kept,
        previous=np.asarray([True, False, False, False]),
        targets=_targets(SINGLE_0=3.0),
    )
    # Counted at its stored flag: the pool then needs only two more claims.
    assert kept_previous.tolist() == [True, True, True, False]


@pytest.mark.parametrize(
    ("claimant_or_partner", "claims"),
    [(True, False), (False, True)],
)
def test_a_unit_keeping_income_related_esa_claims_no_universal_credit(
    claimant_or_partner: bool, claims: bool
) -> None:
    """policyengine-uk ends a claimant's or partner's income-related ESA once
    the family claims Universal Credit (pe-uk#2563, from 2.149.0): a unit on
    the award at the interview, neither a UC reporter nor moved off its
    legacy benefits, claims none. A report by anyone else does not count, as
    the engine leaves that person's award alone (microcosm#1095)."""

    engine = _StubEngine({1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0})
    frame = _frame()
    person = frame.table("person")
    unit_three = person["person_benunit_id"] == 3
    # Unit 3 has no award, so the solve leaves it at its stored claim.
    person.loc[unit_three, "esa_income_reported"] = 4_000.0
    person.loc[unit_three, "is_claimant_or_partner"] = claimant_or_partner
    frame = frame.replace_tables(person=person)

    result = _redraw(frame, engine)

    after = result.frame.table("benunit").set_index("benunit_id")
    assert bool(after.loc[3, "would_claim_uc"]) is claims
    kept = result.evidence()["income_related_esa_kept"]
    assert kept["scope"] == "great_britain"
    assert kept["column"] == "esa_income_reported"
    # One source household carries it: a band, never a count or a weight.
    assert kept["kept_off_support"] == ("<3" if claimant_or_partner else 0)
    assert kept["units_kept_off_universal_credit"] == (
        "<3" if claimant_or_partner else 0.0
    )


def _age_rows(value_for=lambda age, month: 100.0 * age):
    """DWP's every-regime people by single age in Great Britain, with the rows the
    fit leaves out: an English row, a regime split and an age band."""

    rows = []
    for month in UC_TAKE_UP_AGE_MONTHS:
        for age in range(16, 25):
            rows.append(
                {
                    "concept": "dwp.people_on_universal_credit",
                    "measure_id": "people",
                    "geography": {"id": "K03000001"},
                    "dimensions": {
                        "age_bands_and_single_year": age,
                        "conditionality_regime": "all",
                    },
                    "period": {"type": "month", "value": month},
                    "value": value_for(age, month),
                }
            )
        for geography, dimensions in (
            (
                "E92000001",
                {"age_bands_and_single_year": 20, "conditionality_regime": "all"},
            ),
            (
                "K03000001",
                {
                    "age_bands_and_single_year": 20,
                    "conditionality_regime": "Searching for work",
                },
            ),
            (
                "K03000001",
                {"age_bands_and_single_year": "25-29", "conditionality_regime": "all"},
            ),
        ):
            rows.append(
                {
                    "concept": "dwp.people_on_universal_credit",
                    "measure_id": "people",
                    "geography": {"id": geography},
                    "dimensions": dimensions,
                    "period": {"type": "month", "value": month},
                    "value": 1e9,
                }
            )
    return rows


def test_the_age_count_is_the_mean_of_four_months_single_years_16_to_24() -> None:
    months = {month: index for index, month in enumerate(UC_TAKE_UP_AGE_MONTHS)}
    target = uc_young_people_target_from_rows(
        _age_rows(lambda age, month: age + 1_000.0 * months[month])
    )
    # Ages 16 to 24 sum to 180; the four months add 0, 9,000, 18,000 and 27,000.
    assert target == pytest.approx(180.0 + 9_000.0 * 1.5)

    short = [
        row
        for row in _age_rows()
        if row["dimensions"]["age_bands_and_single_year"] != 24
        or row["period"]["value"] != "2025-08"
    ]
    with pytest.raises(ValueError, match="every-regime count"):
        uc_young_people_target_from_rows(short)
    with pytest.raises(ValueError, match="repeat age"):
        uc_young_people_target_from_rows([*_age_rows(), _age_rows()[0]])
    stray = {**_age_rows()[0], "period": {"type": "month", "value": "2025-03"}}
    with pytest.raises(ValueError, match="unexpected month"):
        uc_young_people_target_from_rows([*_age_rows(), stray])


def test_the_committed_age_count_is_the_diagnostics_dwp_value() -> None:
    # The dwp.uc.people_aged_16_to_24 reference compiles 762,585.25 from the
    # same 36 facts (PR2 memo, section 6b).
    assert load_uc_young_people_target() == pytest.approx(762_585.25)


def _young_pool(**overrides):
    """Sixty drawn singles in one band, the first thirty with a young claimant."""

    count = 60
    young = np.asarray([1.0] * 30 + [0.0] * 30)
    arguments = {
        "award": np.full(count, 600.0),
        "draws": np.linspace(0.01, 0.99, count),
        "targets": _targets(SINGLE_0=30.0),
        "young_people": young,
        "young_target": 10.0,
        **overrides,
    }
    return _assign(**arguments), young


def test_the_age_fit_keeps_the_pool_count_and_meets_dwp_young_count() -> None:
    (would_claim, receipt), young = _young_pool()

    # The pool still realizes DWP's 30 claims, now 10 of them young.
    assert float(would_claim.sum()) == pytest.approx(30.0, abs=1.0)
    assert float((young * would_claim).sum()) == pytest.approx(10.0, abs=1.0)
    fit = receipt["age_fit"]
    assert fit["dwp_young_people"] == pytest.approx(10.0)
    assert fit["young_people_after"] == pytest.approx(10.0, abs=1.0)
    assert fit["target_unreachable"] is None
    assert 0.0 < fit["odds_ratio"] < 1.0
    assert receipt["families"]["SINGLE"]["caseload_after"] == pytest.approx(
        30.0, abs=1.0
    )

    (unfitted, _), _ = _young_pool(young_people=None, young_target=None)
    # Without the fit one rate draws the lowest uniforms, all of them young.
    assert float((young * unfitted).sum()) == pytest.approx(30.0)


def test_the_age_fit_holds_at_its_bound_where_dwp_count_is_out_of_reach() -> None:
    reporter = np.asarray([True] * 15 + [False] * 45)
    (would_claim, receipt), young = _young_pool(reporter=reporter, young_target=5.0)

    # Fifteen young reporters claim whatever the ratio, so DWP's 5 cannot be met.
    assert receipt["age_fit"]["target_unreachable"] == "target_below_least_young_claims"
    assert would_claim[reporter].all()
    assert float(would_claim.sum()) == pytest.approx(30.0, abs=1.0)


def test_with_older_weights_a_passed_shortfall_fills_only_older_units() -> None:
    # Pool 0 holds four drawn units against DWP's 10 (six short); pool 1 holds
    # eight against DWP's 2. Unrestricted, pool 1 takes the six. With the age
    # fit, only pool 1's three older units can take passed claims, and it
    # already needs two of them for its own count, so it takes one and five
    # stay unplaced (María's call of 2026-11-09).
    sums = [(10.0, 0.0, 4.0), (2.0, 0.0, 8.0)]
    counts, unplaced = uc_take_up._pass_unmet_gaps(sums)
    assert counts == [4.0, 8.0]
    assert not any(unplaced)
    counts, unplaced = uc_take_up._pass_unmet_gaps(sums, older=[4.0, 3.0])
    assert counts == [4.0, 3.0]
    assert unplaced == [5.0, 0.0]
    # An excess still comes off any drawn claims.
    counts, unplaced = uc_take_up._pass_unmet_gaps(
        [(1.0, 3.0, 1.0), (4.0, 0.0, 6.0)], older=[1.0, 0.0]
    )
    assert counts == [3.0, 2.0]
    assert not any(unplaced)


def test_the_age_fit_leaves_a_shortfall_unplaced_rather_than_draw_young_units() -> None:
    # Band 2: two older drawn units against DWP's 5 (three short). Band 4: ten
    # drawn units, the first five young, against DWP's 5. Without the fit band
    # 4 takes band 2's three and claims 8, young units among them. With it,
    # band 4's five older units are all its own count needs, so the three
    # stay unplaced and the singles land at 7 against DWP's 10.
    award = np.asarray([3_000.0] * 2 + [5_500.0] * 10)
    young = np.asarray([0.0] * 2 + [1.0] * 5 + [0.0] * 5)
    targets = _targets(SINGLE_2=5.0, SINGLE_4=5.0)
    unfitted, _ = _assign(award=award, targets=targets)
    assert unfitted[:2].all()
    assert int(unfitted[2:].sum()) == 8
    would_claim, receipt = _assign(
        award=award, targets=targets, young_people=young, young_target=0.5
    )
    assert would_claim[:2].all()
    assert int(would_claim[2:].sum()) == 5
    assert int((young * would_claim).sum()) == 0
    single = receipt["families"]["SINGLE"]
    assert single["caseload_after"] == pytest.approx(7.0)
    assert receipt["age_fit"]["unplaced_shortfall"]["SINGLE"] == pytest.approx(3.0)
    # Nothing unplaced is an exact zero, which needs no withholding.
    assert receipt["age_fit"]["unplaced_shortfall"]["LONE_PARENT"] == 0.0


def test_the_age_fit_needs_both_its_inputs() -> None:
    with pytest.raises(ValueError, match="needs both"):
        _young_pool(young_target=None)
    with pytest.raises(ValueError, match="must align"):
        _young_pool(young_people=np.ones(3))


def test_redraw_counts_young_claimants_and_partners_for_the_age_fit() -> None:
    engine = _StubEngine({1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0})
    frame = _frame()
    person = frame.table("person").assign(age=[30, 20, 50, 35])
    young = uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        household_weights=frame.weights_for("household").values,
        weight_kind=WeightKind.IMPORTANCE,
        time_period="2024",
    )

    result = redraw_uc_take_up(
        young,
        engine=engine,
        population_policy=_POLICY,
        targets=_targets(SINGLE_0=10.0),
        closure_rates={"all": 0.8},
        minimum_pool_sources=1,
        young_target=5.0,
    )

    # The reporter alone meets DWP's 10, so no drawn unit claims at any ratio
    # and the young drawn unit 2 cannot reach DWP's 5.
    assert result.frame.table("benunit")["would_claim_uc"].tolist() == [
        True,
        False,
        True,
        False,
    ]
    fit = result.evidence()["age_fit"]
    assert fit["target_unreachable"] == "target_above_most_young_claims"
    # One source household carries the young claimant: withheld.
    assert fit["young_people_after"] == "<3"
    assert fit["odds_ratio"] == "<3"

    no_role = uk_national_frame(
        person=person.drop(columns=["is_claimant_or_partner"]),
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        household_weights=frame.weights_for("household").values,
        weight_kind=WeightKind.IMPORTANCE,
        time_period="2024",
    )
    with pytest.raises(ValueError, match="is_claimant_or_partner"):
        redraw_uc_take_up(
            no_role,
            engine=engine,
            population_policy=_POLICY,
            targets=_targets(SINGLE_0=10.0),
            closure_rates={"all": 0.8},
            minimum_pool_sources=1,
            young_target=5.0,
        )


def _lcwra_rows(value_for=lambda month: 1_000.0):
    """DWP's LCWRA households in Great Britain by payment indicator, with the
    rows the count leaves out: the nil awards, an English row, another
    entitlement group and another measure."""

    rows = []
    for month in UC_TAKE_UP_LCWRA_MONTHS:
        for geography, measure, group, paid, value in (
            ("K03000001", "benefit_units", "LCWRA", "Yes", value_for(month)),
            ("K03000001", "benefit_units", "LCWRA", "No", 1e9),
            ("E92000001", "benefit_units", "LCWRA", "Yes", 1e9),
            ("K03000001", "benefit_units", "LCW", "Yes", 1e9),
            ("K03000001", "total_benefit_units", "LCWRA", "all", 1e9),
        ):
            rows.append(
                {
                    "concept": "dwp.uc_benefit_units",
                    "measure_id": measure,
                    "geography": {"id": geography},
                    "dimensions": {
                        "limited_capability_for_work_entitlement": group,
                        "payment_indicator": paid,
                    },
                    "period": {"type": "month", "value": month},
                    "value": value,
                }
            )
    return rows


def test_the_lcwra_count_is_the_mean_of_twelve_months_paid_households() -> None:
    months = {month: index for index, month in enumerate(UC_TAKE_UP_LCWRA_MONTHS)}
    target = uc_lcwra_households_target_from_rows(
        _lcwra_rows(lambda month: 100.0 + 10.0 * months[month])
    )
    # The twelve paid counts run 100 to 210 by tens.
    assert target == pytest.approx(155.0)
    assert UC_TAKE_UP_LCWRA_RECORD_SETS[0] == (
        "dwp.statx.uc_benefit_units.lcw_entitlement_group_payment_indicator."
        "month2025_01"
    )
    assert len(UC_TAKE_UP_LCWRA_RECORD_SETS) == 12

    short = [row for row in _lcwra_rows() if row["period"]["value"] != "2025-07"]
    with pytest.raises(ValueError, match="each month of 2025"):
        uc_lcwra_households_target_from_rows(short)
    with pytest.raises(ValueError, match="repeat"):
        uc_lcwra_households_target_from_rows([*_lcwra_rows(), _lcwra_rows()[0]])
    stray = {**_lcwra_rows()[0], "period": {"type": "month", "value": "2024-12"}}
    with pytest.raises(ValueError, match="unexpected month"):
        uc_lcwra_households_target_from_rows([*_lcwra_rows(), stray])


def test_the_committed_lcwra_count_is_the_bound_rows_dwp_value() -> None:
    # The dwp.uc.households_lcwra_element reference resolves 2,272,425.17 from
    # the same twelve facts (target_reference_membership.json).
    assert load_uc_lcwra_households_target() == pytest.approx(2_272_425.1666666665)


def _lcwra_pool(**overrides):
    """Sixty drawn singles in one band, the first thirty with the LCWRA element."""

    count = 60
    lcwra = np.asarray([True] * 30 + [False] * 30)
    arguments = {
        "award": np.full(count, 600.0),
        "draws": np.linspace(0.01, 0.99, count),
        "targets": _targets(SINGLE_0=30.0),
        "lcwra_units": lcwra,
        "lcwra_target": 10.0,
        **overrides,
    }
    return _assign(**arguments), lcwra


def test_the_lcwra_fit_keeps_the_pool_count_and_meets_dwp_lcwra_count() -> None:
    (would_claim, receipt), lcwra = _lcwra_pool()

    # The pool still realizes DWP's 30 claims, now 10 of them with the element.
    assert float(would_claim.sum()) == pytest.approx(30.0, abs=1.0)
    assert float(would_claim[lcwra].sum()) == pytest.approx(10.0, abs=1.0)
    fit = receipt["lcwra_fit"]
    assert fit["dwp_lcwra_households"] == pytest.approx(10.0)
    assert fit["lcwra_households_after"] == pytest.approx(10.0, abs=1.0)
    assert fit["target_unreachable"] is None
    assert 0.0 < fit["odds_ratio"] < 1.0
    assert "age_fit" not in receipt
    assert receipt["families"]["SINGLE"]["caseload_after"] == pytest.approx(
        30.0, abs=1.0
    )

    (unfitted, plain), _ = _lcwra_pool(lcwra_units=None, lcwra_target=None)
    # Without the fit one rate draws the lowest uniforms, all of them LCWRA.
    assert float(unfitted[lcwra].sum()) == pytest.approx(30.0)
    assert "lcwra_fit" not in plain


def test_the_joint_fit_meets_dwp_young_and_lcwra_counts_together() -> None:
    # Four groups of twenty drawn singles in one band: young with the element,
    # young only, the element only, neither. At base odds 1 with ratios 1/3
    # (young) and 3 (LCWRA) the groups claim 10, 5, 15 and 10: DWP's pool count
    # of 40, 15 young claimants and 25 LCWRA households.
    count = 80
    young = np.asarray([1.0] * 40 + [0.0] * 40)
    lcwra = np.asarray(([True] * 20 + [False] * 20) * 2)
    rng = np.random.default_rng(7)
    would_claim, receipt = _assign(
        award=np.full(count, 600.0),
        draws=rng.permutation(np.linspace(0.005, 0.995, count)),
        targets=_targets(SINGLE_0=40.0),
        young_people=young,
        young_target=15.0,
        lcwra_units=lcwra,
        lcwra_target=25.0,
    )

    assert float(would_claim.sum()) == pytest.approx(40.0, abs=1.0)
    assert float((young * would_claim).sum()) == pytest.approx(15.0, abs=1.0)
    assert float(would_claim[lcwra].sum()) == pytest.approx(25.0, abs=1.0)
    age, element = receipt["age_fit"], receipt["lcwra_fit"]
    assert age["target_unreachable"] is None
    assert element["target_unreachable"] is None
    assert 0.0 < age["odds_ratio"] < 1.0 < element["odds_ratio"]
    # The shortfall the fits leave unplaced is the age fit's block's alone.
    assert "unplaced_shortfall" in age
    assert "unplaced_shortfall" not in element


def test_the_lcwra_fit_holds_at_its_bound_where_dwp_count_is_out_of_reach() -> None:
    reporter = np.asarray([True] * 15 + [False] * 45)
    (would_claim, receipt), _ = _lcwra_pool(reporter=reporter, lcwra_target=5.0)

    # Fifteen LCWRA reporters claim whatever the ratio, so DWP's 5 cannot be met.
    assert receipt["lcwra_fit"]["target_unreachable"] == (
        "target_below_least_lcwra_claims"
    )
    assert would_claim[reporter].all()
    assert float(would_claim.sum()) == pytest.approx(30.0, abs=1.0)


def test_the_lcwra_fit_leaves_a_shortfall_unplaced_rather_than_draw_its_units() -> None:
    # Band 2: two drawn units with neither fit's mark against DWP's 5 (three
    # short). Band 4: ten drawn units, the first five with the element, against
    # DWP's 5. With the fit, band 4's five other units are all its own count
    # needs, so the three stay unplaced and the singles land at 7 against
    # DWP's 10 (María's choices of 2026-11-11).
    award = np.asarray([3_000.0] * 2 + [5_500.0] * 10)
    lcwra = np.asarray([False] * 2 + [True] * 5 + [False] * 5)
    targets = _targets(SINGLE_2=5.0, SINGLE_4=5.0)
    would_claim, receipt = _assign(
        award=award, targets=targets, lcwra_units=lcwra, lcwra_target=0.5
    )
    assert would_claim[:2].all()
    assert int(would_claim[2:].sum()) == 5
    assert int(would_claim[lcwra].sum()) == 0
    assert receipt["families"]["SINGLE"]["caseload_after"] == pytest.approx(7.0)
    fit = receipt["lcwra_fit"]
    assert fit["unplaced_shortfall"]["SINGLE"] == pytest.approx(3.0)
    assert fit["unplaced_shortfall"]["LONE_PARENT"] == 0.0


def test_the_lcwra_fit_needs_both_its_inputs() -> None:
    with pytest.raises(ValueError, match="needs both lcwra_units and lcwra_target"):
        _lcwra_pool(lcwra_target=None)
    with pytest.raises(ValueError, match="must align"):
        _lcwra_pool(lcwra_units=np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="positive and finite"):
        _lcwra_pool(lcwra_target=0.0)


def test_redraw_reads_the_lcwra_element_for_the_lcwra_fit() -> None:
    engine = _StubEngine({1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0}, lcwra={2: 4_800.0})

    result = redraw_uc_take_up(
        _frame(),
        engine=engine,
        population_policy=_POLICY,
        targets=_targets(SINGLE_0=10.0),
        closure_rates={"all": 0.8},
        minimum_pool_sources=1,
        lcwra_target=5.0,
    )

    assert "uc_LCWRA_element" in engine.calls[0][0]
    # The reporter alone meets DWP's 10, so the drawn unit 2, the one with the
    # element, cannot claim at any ratio and DWP's 5 is out of reach.
    assert result.frame.table("benunit")["would_claim_uc"].tolist() == [
        True,
        False,
        True,
        False,
    ]
    fit = result.evidence()["lcwra_fit"]
    assert fit["target_unreachable"] == "target_above_most_lcwra_claims"
    # One source household carries the drawn unit with the element: withheld.
    assert fit["drawn_support"] == "<3"
    assert fit["odds_ratio"] == "<3"
    assert fit["lcwra_households_after"] == "<3"
    assert "lcwra_fit" not in _redraw(_frame(), engine).evidence()


def _young_lcwra_pool(**overrides):
    """A hundred drawn singles in one band, in five groups of twenty.

    In order: young with the element held by a young claimant; young with the
    element held by an older partner; young only; the element only; neither.
    At base odds 1, the age fit's ratio 1/3, the LCWRA fit's 3 and the young
    LCWRA fit's 1, the groups claim 5, 10, 5, 15 and 10: DWP's pool count of 45,
    20 young claimants, 30 LCWRA households and 5 young people with the element.
    """

    count = 100
    young = np.asarray([1.0] * 60 + [0.0] * 40)
    lcwra = np.asarray([True] * 40 + [False] * 20 + [True] * 20 + [False] * 20)
    young_lcwra = np.asarray([1.0] * 20 + [0.0] * 80)
    rng = np.random.default_rng(11)
    arguments = {
        "award": np.full(count, 600.0),
        "draws": rng.permutation(np.linspace(0.005, 0.995, count)),
        "targets": _targets(SINGLE_0=45.0),
        "young_people": young,
        "young_target": 20.0,
        "lcwra_units": lcwra,
        "lcwra_target": 30.0,
        "young_lcwra_people": young_lcwra,
        "young_lcwra_target": 5.0,
        **overrides,
    }
    return _assign(**arguments), (young, lcwra, young_lcwra)


def test_the_young_lcwra_fit_meets_dwps_three_counts_together() -> None:
    (would_claim, receipt), (young, lcwra, young_lcwra) = _young_lcwra_pool()

    assert float(would_claim.sum()) == pytest.approx(45.0, abs=1.0)
    assert float((young * would_claim).sum()) == pytest.approx(20.0, abs=1.0)
    assert float(would_claim[lcwra].sum()) == pytest.approx(30.0, abs=1.0)
    assert float((young_lcwra * would_claim).sum()) == pytest.approx(5.0, abs=1.0)
    fit = receipt["young_lcwra_fit"]
    assert fit["dwp_young_lcwra_people"] == pytest.approx(5.0)
    assert fit["young_lcwra_people_after"] == pytest.approx(5.0, abs=1.0)
    assert fit["target_unreachable"] is None
    # Young people with the element claim below the LCWRA fit's ratio.
    assert 0.0 < fit["odds_ratio"] < receipt["lcwra_fit"]["odds_ratio"]
    assert receipt["age_fit"]["target_unreachable"] is None
    assert receipt["lcwra_fit"]["target_unreachable"] is None


def test_without_the_young_lcwra_count_the_redraw_is_the_two_fits_alone() -> None:
    (fitted, receipt), (young, lcwra, young_lcwra) = _young_lcwra_pool(
        young_lcwra_people=None, young_lcwra_target=None
    )
    plain, plain_receipt = _assign(
        award=np.full(100, 600.0),
        draws=np.random.default_rng(11).permutation(np.linspace(0.005, 0.995, 100)),
        targets=_targets(SINGLE_0=45.0),
        young_people=young,
        young_target=20.0,
        lcwra_units=lcwra,
        lcwra_target=30.0,
    )

    assert fitted.tolist() == plain.tolist()
    assert "young_lcwra_fit" not in receipt
    assert receipt == plain_receipt
    # Tied to the LCWRA fit's ratio, young people with the element claim about
    # six; given a young count of two, the third ratio brings them down to it
    # while the pool, young and LCWRA counts still hold.
    (held, held_receipt), _ = _young_lcwra_pool(young_lcwra_target=2.0)
    assert float((young_lcwra * fitted).sum()) >= 5.0
    assert float((young_lcwra * held).sum()) == pytest.approx(2.0, abs=1.0)
    assert held_receipt["young_lcwra_fit"]["target_unreachable"] is None
    assert float(held.sum()) == pytest.approx(45.0, abs=1.0)
    assert float((young * held).sum()) == pytest.approx(20.0, abs=1.0)
    assert float(held[lcwra].sum()) == pytest.approx(30.0, abs=1.0)


def test_the_young_lcwra_fit_needs_its_inputs_and_both_other_fits() -> None:
    with pytest.raises(ValueError, match="needs both young_lcwra_people"):
        _young_lcwra_pool(young_lcwra_target=None)
    with pytest.raises(ValueError, match="beside the age and LCWRA fits"):
        _young_lcwra_pool(young_people=None, young_target=None)
    with pytest.raises(ValueError, match="must align"):
        _young_lcwra_pool(young_lcwra_people=np.ones(3))
    with pytest.raises(ValueError, match="only in young units"):
        _young_lcwra_pool(young_lcwra_people=np.asarray([0.0] * 60 + [1.0] * 40))
    with pytest.raises(ValueError, match="positive and finite"):
        _young_lcwra_pool(young_lcwra_target=0.0)


def test_redraw_counts_young_people_holding_the_element_for_its_fit() -> None:
    engine = _StubEngine(
        {1: 900.0, 2: 900.0, 3: 0.0, 4: 900.0}, lcwra={1: 4_800.0, 2: 4_800.0}
    )
    frame = _frame()
    person = frame.table("person").copy()
    person["age"] = [20, 22, 50, 35]
    person["uc_limited_capability_for_WRA"] = [True, True, False, False]
    young_frame = uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        household_weights=frame.weights_for("household").values,
        weight_kind=WeightKind.IMPORTANCE,
        time_period="2024",
    )

    result = redraw_uc_take_up(
        young_frame,
        engine=engine,
        population_policy=_POLICY,
        targets=_targets(SINGLE_0=10.0),
        closure_rates={"all": 0.8},
        minimum_pool_sources=1,
        young_target=10.0,
        lcwra_target=10.0,
        young_lcwra_target=10.0,
    )

    fit = result.evidence()["young_lcwra_fit"]
    # The reporter (unit 1, aged 20, with the flag and the element) is a young
    # person with the element whatever the ratios; one source household
    # carries the drawn one, so the counts are withheld.
    assert fit["drawn_support"] == "<3"
    assert fit["odds_ratio"] == "<3"
    with pytest.raises(ValueError, match="needs the age fit's and the LCWRA"):
        redraw_uc_take_up(
            young_frame,
            engine=engine,
            population_policy=_POLICY,
            targets=_targets(SINGLE_0=10.0),
            closure_rates={"all": 0.8},
            minimum_pool_sources=1,
            lcwra_target=10.0,
            young_lcwra_target=10.0,
        )
    with pytest.raises(ValueError, match="uc_limited_capability_for_WRA"):
        redraw_uc_take_up(
            _frame(),
            engine=engine,
            population_policy=_POLICY,
            targets=_targets(SINGLE_0=10.0),
            closure_rates={"all": 0.8},
            minimum_pool_sources=1,
            young_target=10.0,
            lcwra_target=10.0,
            young_lcwra_target=10.0,
        )


def test_a_units_young_people_holding_the_element_are_its_young_and_flagged() -> None:
    # Vahid's review of PolicyEngine/microcosm#1663: the count is young people
    # who hold the flag, in units whose award includes the element; counting
    # the young alone or the flagged alone would not give these.
    person = pd.DataFrame(
        {
            "person_benunit_id": [1, 1, 2, 2, 3, 4],
            uc_take_up.UC_TAKE_UP_LCWRA_FLAG: [True, True, False, True, True, True],
        }
    )
    # Unit 1: two young people with the flag. Unit 2: a young person without it
    # and an older partner with it. Unit 3: a young person with it, whose award
    # would not include the element. Unit 4: an older person with it.
    young = np.asarray([True, True, True, False, True, False])
    lcwra_units = np.asarray([True, True, False, True])

    counts = uc_take_up.young_people_holding_the_element(
        person, np.asarray([1, 2, 3, 4]), young, lcwra_units
    )

    assert counts.tolist() == [2.0, 0.0, 0.0, 0.0]


def test_the_joint_solve_records_its_rounds_and_whether_it_converged(
    monkeypatch,
) -> None:
    # Two fits: the logs settle inside the cap.
    _, two = _young_lcwra_pool(young_lcwra_people=None, young_lcwra_target=None)[0]
    solve = two["lcwra_fit"]["joint_solve"]
    assert solve["converged"] is True
    assert solve["claims_settled"] is True
    assert 1 < solve["rounds"] < solve["round_cap"] == uc_take_up._JOINT_ROUNDS

    # Three fits: a log keeps moving inside a stretch of equal claims, so the
    # cap stops the solve, but its last round changed no unit's claim.
    _, three = _young_lcwra_pool()[0]
    assert three["lcwra_fit"]["joint_solve"]["claims_settled"] is True

    # Stopped by the cap after one round, the receipt says neither.
    monkeypatch.setattr(uc_take_up, "_JOINT_ROUNDS", 1)
    _, capped = _young_lcwra_pool()[0]
    assert capped["lcwra_fit"]["joint_solve"] == {
        "rounds": 1,
        "round_cap": 1,
        "converged": False,
        "claims_settled": False,
    }


def test_a_joint_solve_settling_in_its_first_round_says_its_claims_settled(
    monkeypatch,
) -> None:
    # Vahid's final review of PolicyEngine/microcosm#1663: the first round's
    # claims are compared with the starting ratios' claims, so a solve whose
    # first round leaves every log and claim where they started reads as both
    # converged and settled. Bounds at zero hold every ratio at one.
    monkeypatch.setattr(uc_take_up, "_LOG_ODDS_BOUNDS", (0.0, 0.0))
    _, receipt = _young_lcwra_pool()[0]
    assert receipt["lcwra_fit"]["joint_solve"] == {
        "rounds": 1,
        "round_cap": uc_take_up._JOINT_ROUNDS,
        "converged": True,
        "claims_settled": True,
    }


def test_a_scoped_young_lcwra_count_is_met_inside_its_geography() -> None:
    # Part 3 of PolicyEngine/microcosm#1663: DWP's young LCWRA count is England
    # and Wales's, so the ratio is solved on the units inside that geography
    # and applies to every unit with such a person.
    scope = np.asarray([True] * 10 + [False] * 10 + [True] * 80)
    (would_claim, receipt), (young, lcwra, young_lcwra) = _young_lcwra_pool(
        young_lcwra_target=2.5, young_lcwra_scope=scope
    )

    inside = float((young_lcwra * would_claim)[scope].sum())
    assert inside == pytest.approx(2.5, abs=1.0)
    assert receipt["young_lcwra_fit"]["young_lcwra_people_after"] == pytest.approx(
        2.5, abs=1.0
    )
    # The scope does not split the group: its units claim in the order of
    # their uniform whatever their geography, at the one ratio.
    draws = np.random.default_rng(11).permutation(np.linspace(0.005, 0.995, 100))
    group = young_lcwra > 0.0
    claimers = group & would_claim
    assert claimers[~scope].any()
    assert draws[claimers].max() < draws[group & ~would_claim].min()
    with pytest.raises(ValueError, match="needs the young LCWRA fit"):
        _young_lcwra_pool(
            young_lcwra_people=None, young_lcwra_target=None, young_lcwra_scope=scope
        )
    with pytest.raises(ValueError, match="one flag per benefit unit"):
        _young_lcwra_pool(young_lcwra_scope=scope[:-1])


def test_the_young_lcwra_fits_support_is_counted_inside_its_scope() -> None:
    # Vahid's final review of PolicyEngine/microcosm#1663: the count is the
    # scope's, so its support is too. Two of the twenty young LCWRA units are
    # inside the scope: on fewer than three sources the receipt withholds the
    # count and the ratio, though all twenty together would pass the floor.
    scope = np.asarray([True] * 2 + [False] * 18 + [True] * 80)
    (_, receipt), _ = _young_lcwra_pool(young_lcwra_target=1.0, young_lcwra_scope=scope)
    fit = receipt["young_lcwra_fit"]
    assert fit["support"] == "<3"
    assert fit["drawn_support"] == "<3"
    assert fit["young_lcwra_people_before"] == "<3"
    assert fit["young_lcwra_people_after"] == "<3"
    assert fit["odds_ratio"] == "<3"

    # Without the scope, the same twenty units carry the count and it prints.
    (_, unscoped), _ = _young_lcwra_pool(young_lcwra_target=1.0)
    assert unscoped["young_lcwra_fit"]["support"] == "10-29"
    assert unscoped["young_lcwra_fit"]["drawn_support"] == "10-29"
    assert isinstance(unscoped["young_lcwra_fit"]["odds_ratio"], float)


def test_the_young_lcwra_count_is_table_28s_calendar_2025_window() -> None:
    # Part 3 of PolicyEngine/microcosm#1663: DWP's Young people and work interim
    # report, Table 28 (PolicyEngine/chronicle#443), England and Wales, the UC
    # health element at 16 to 24: three twelfths of 2024-25 and nine of 2025-26.
    rows = uc_take_up.vendored_young_lcwra_rows()
    by_year = {
        int(row["period"]["value"]): float(row["value"])
        for row in rows
        if row["dimensions"]["health_and_disability_benefit"] == "uc_health_lcwra"
    }
    assert set(by_year) == {2024, 2025}
    assert uc_take_up.load_uc_young_lcwra_people_target() == pytest.approx(
        0.25 * by_year[2024] + 0.75 * by_year[2025]
    )


def test_the_young_lcwra_count_refuses_another_geography_or_a_missing_year() -> None:
    rows = [dict(row) for row in uc_take_up.vendored_young_lcwra_rows()]
    lcwra = [
        row
        for row in rows
        if row["dimensions"]["health_and_disability_benefit"] == "uc_health_lcwra"
    ]
    with pytest.raises(ValueError, match="England and Wales"):
        uc_take_up.uc_young_lcwra_people_target_from_rows(
            [{**lcwra[0], "geography": {"id": "K03000001"}}, lcwra[1]]
        )
    with pytest.raises(ValueError, match="years opening"):
        uc_take_up.uc_young_lcwra_people_target_from_rows(lcwra[:1])
    with pytest.raises(ValueError, match="repeat"):
        uc_take_up.uc_young_lcwra_people_target_from_rows([lcwra[0], lcwra[0]])
