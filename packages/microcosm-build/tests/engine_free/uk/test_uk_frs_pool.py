"""The UK's pooled FRS years: vintages, ids, years, weights and receipts
(microcosm#1765)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.frs_pool import (
    frs_row_years,
    frs_year_scales,
    mint_frs_pool_ids,
    newest_pinned_frs_vintages,
    parse_frs_years,
    raw_dirs_by_vintage,
    uk_frs_pool,
)

_THREE = ("2022_23", "2023_24", "2024_25")


def test_the_default_pool_is_the_anchor_alone() -> None:
    pool = uk_frs_pool()

    assert pool.vintages == ("2024_25",)
    assert pool.anchor == "2024_25"
    assert pool.is_single_year
    assert pool.anchor_year == 2024
    assert pool.ordinal("2024_25") == 0


def test_a_three_year_pool_orders_its_years_and_their_ordinals() -> None:
    pool = uk_frs_pool(["2024_25", "2022_23", "2023_24"])

    assert pool.vintages == _THREE
    assert [pool.ordinal(vintage) for vintage in pool.vintages] == [2, 1, 0]
    assert pool.vintage_of_survey_year(2023) == "2023_24"


def test_a_pool_refuses_strays_repeats_and_a_missing_anchor() -> None:
    with pytest.raises(ValueError, match="not pinned"):
        uk_frs_pool(["2021_22", "2024_25"])
    with pytest.raises(ValueError, match="each vintage once"):
        uk_frs_pool(["2024_25", "2024_25"])
    with pytest.raises(ValueError, match="must include its anchor"):
        uk_frs_pool(["2022_23", "2023_24"])


def test_years_parse_as_vintages_or_survey_years() -> None:
    assert parse_frs_years(["2022", "2023_24", "2024"]) == _THREE
    with pytest.raises(ValueError, match="'2021' is not a pinned"):
        parse_frs_years(["2021"])
    with pytest.raises(ValueError, match="must be unique"):
        parse_frs_years(["2022", "2022_23"])


def test_newest_pinned_vintages() -> None:
    assert newest_pinned_frs_vintages(1) == ("2024_25",)
    assert newest_pinned_frs_vintages(3) == _THREE
    with pytest.raises(ValueError):
        newest_pinned_frs_vintages(4)


def _year_tables(sernums: list[int]) -> dict[str, pd.DataFrame]:
    person = pd.DataFrame(
        {
            "person_id": np.array([s * 1000 + 1 for s in sernums], dtype=np.int64),
            "person_household_id": np.array(sernums, dtype=np.int64),
            "person_benunit_id": np.array(
                [s * 100 + 1 for s in sernums], dtype=np.int64
            ),
        }
    )
    benunit = pd.DataFrame(
        {"benunit_id": np.array([s * 100 + 1 for s in sernums], dtype=np.int64)}
    )
    household = pd.DataFrame({"household_id": np.array(sernums, dtype=np.int64)})
    return {"person": person, "benunit": benunit, "household": household}


def test_minted_ids_keep_the_anchor_and_separate_a_shared_sernum() -> None:
    pool = uk_frs_pool(_THREE)
    # Every year reuses SERNUMs 7 and 99_999 on purpose.
    minted = {
        vintage: mint_frs_pool_ids(
            _year_tables([7, 99_999]), pool=pool, vintage=vintage
        )
        for vintage in pool.vintages
    }

    anchor = minted["2024_25"]["household"]["household_id"].tolist()
    assert anchor == [7, 99_999]
    households = np.concatenate(
        [tables["household"]["household_id"].to_numpy() for tables in minted.values()]
    )
    persons = np.concatenate(
        [tables["person"]["person_id"].to_numpy() for tables in minted.values()]
    )
    assert len(set(households)) == len(households) == 6
    assert len(set(persons)) == len(persons) == 6
    # Every minted id stays below the next copy-id field, so later copies
    # still find their parents.
    for tables in minted.values():
        for table in tables.values():
            for column in table.columns:
                copy_id_table.require_below(table[column], "geographic_support")
    # A person's membership points at its own year's household and unit.
    for tables in minted.values():
        person = tables["person"]
        assert set(person["person_household_id"]) == set(
            tables["household"]["household_id"]
        )
        assert set(person["person_benunit_id"]) == set(tables["benunit"]["benunit_id"])


def test_row_years_read_off_any_id_at_any_copy_depth() -> None:
    pool = uk_frs_pool(_THREE)
    ids = np.concatenate(
        [
            mint_frs_pool_ids(_year_tables([5]), pool=pool, vintage=vintage)[
                "household"
            ]["household_id"].to_numpy()
            for vintage in pool.vintages
        ]
    )

    assert frs_row_years(ids, pool).tolist() == [2022, 2023, 2024]
    # A geographic clone of each household keeps its year.
    cloned = copy_id_table.mint(ids, "geographic_support", 3)
    assert frs_row_years(cloned, pool).tolist() == [2022, 2023, 2024]


def test_row_years_refuse_an_ordinal_the_pool_lacks() -> None:
    three = uk_frs_pool(_THREE)
    ids = mint_frs_pool_ids(_year_tables([5]), pool=three, vintage="2022_23")[
        "household"
    ]["household_id"].to_numpy()

    with pytest.raises(ValueError, match="1 rows carry a vintage ordinal"):
        frs_row_years(ids, uk_frs_pool())
    assert frs_row_years(np.array([5, 6]), uk_frs_pool()).tolist() == [2024, 2024]


def test_equal_shares_hold_the_anchor_total() -> None:
    pool = uk_frs_pool(_THREE)
    raw = {"2022_23": 70_100_000.0, "2023_24": 68_250_000.0, "2024_25": 69_400_000.0}

    scales = frs_year_scales(pool, raw)

    assert sum(year.pooled_total for year in scales.values()) == pytest.approx(
        raw["2024_25"]
    )
    for year in scales.values():
        assert year.share == pytest.approx(1 / 3)
        assert year.pooled_total == pytest.approx(raw["2024_25"] / 3)


def test_a_one_year_pool_scales_by_exactly_one() -> None:
    scales = frs_year_scales(uk_frs_pool(), {"2024_25": 69_400_123.25})

    assert scales["2024_25"].scale == 1.0


def test_raw_dirs_name_each_pooled_vintage_once(tmp_path: Path) -> None:
    pool = uk_frs_pool(_THREE)
    pairs = [("2022", tmp_path / "a"), ("2023_24", tmp_path / "b")]

    dirs = raw_dirs_by_vintage(tmp_path / "c", pairs, pool)

    assert dirs == {
        "2022_23": tmp_path / "a",
        "2023_24": tmp_path / "b",
        "2024_25": tmp_path / "c",
    }
    with pytest.raises(ValueError, match=r"missing \['2023_24'\]"):
        raw_dirs_by_vintage(tmp_path / "c", pairs[:1], pool)
    with pytest.raises(ValueError, match=r"not pooled \['2022_23'\]"):
        raw_dirs_by_vintage(tmp_path / "c", pairs[:1], uk_frs_pool())
    with pytest.raises(ValueError, match="twice"):
        raw_dirs_by_vintage(None, [*pairs, ("2023", tmp_path / "d")], pool)


def _year_frame(sernums: list[int], weight: float):
    from microcosm.build.uk_runtime.national_frame import uk_national_frame

    household = pd.DataFrame({"household_id": np.array(sernums, dtype=np.int64)})
    benunit = pd.DataFrame(
        {"benunit_id": np.array([s * 100 + 1 for s in sernums], dtype=np.int64)}
    )
    person = pd.DataFrame(
        {
            "person_id": np.array(
                [p for s in sernums for p in (s * 1000 + 1, s * 1000 + 2)],
                dtype=np.int64,
            ),
            "person_household_id": np.repeat(np.array(sernums, dtype=np.int64), 2),
            "person_benunit_id": np.repeat(
                np.array([s * 100 + 1 for s in sernums], dtype=np.int64), 2
            ),
            "age": np.tile(np.array([40, 10], dtype=np.int64), len(sernums)),
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2024",
        household_weights=np.full(len(sernums), weight),
    )


def _pooled_frame(pool, sernums_by_vintage, weights):
    from microcosm.build.uk_runtime.frs_pool import (
        concat_frs_years,
        mint_frs_frame_ids,
    )

    frames = {
        vintage: mint_frs_frame_ids(
            _year_frame(sernums_by_vintage[vintage], weights[vintage]),
            pool=pool,
            vintage=vintage,
        )
        for vintage in pool.vintages
    }
    return concat_frs_years(frames, pool)


def test_pooled_frames_keep_shared_sernums_apart_and_in_id_order() -> None:
    from microcosm.build.uk_runtime.frs_pool import frame_frs_years

    pool = uk_frs_pool(_THREE)
    sernums = {vintage: [3, 8] for vintage in pool.vintages}

    frame = _pooled_frame(pool, sernums, dict.fromkeys(pool.vintages, 10.0))

    household = frame.table("household")["household_id"].to_numpy()
    assert list(household) == sorted(household)
    assert len(set(household)) == 6
    assert frame_frs_years(frame, pool).tolist() == [2024] * 4 + [2023] * 4 + [2022] * 4


def test_minting_a_years_ids_copies_no_other_column(monkeypatch) -> None:
    """An older year's frame gets new id columns and shares the rest with the
    frame it was given, which keeps its own ids."""

    from microcosm.build.uk_runtime.frs_pool import mint_frs_frame_ids
    from microcosm.frame import Frame
    from test_support.microcosm_build.frame_contents import (
        frame_constructor_calls,
        frame_contents_sha256,
    )

    pool = uk_frs_pool(_THREE)
    year_frame = _year_frame([3, 8], 10.0)
    given = frame_contents_sha256(year_frame)
    minted_tables = mint_frs_pool_ids(
        {entity: year_frame.table(entity) for entity in year_frame.entities},
        pool=pool,
        vintage="2022_23",
    )
    copied = Frame(
        minted_tables,
        year_frame.schema,
        {"household": year_frame.weights_for("household")},
        year_frame.strata,
        mass_log=year_frame.mass_log,
        metadata=year_frame.metadata,
    )
    constructor_calls = frame_constructor_calls(monkeypatch)

    minted = mint_frs_frame_ids(year_frame, pool=pool, vintage="2022_23")

    assert constructor_calls == []
    assert frame_contents_sha256(minted) == frame_contents_sha256(copied)
    assert frame_contents_sha256(year_frame) == given
    assert np.shares_memory(
        minted.table("person")["age"].to_numpy(),
        year_frame.table("person")["age"].to_numpy(),
    )
    for column in ("person_id", "person_household_id", "person_benunit_id"):
        assert not minted.table("person")[column].equals(
            year_frame.table("person")[column]
        ), column


def test_by_frs_year_runs_each_year_and_rejoins_the_rows() -> None:
    from microcosm.build.uk_runtime.frs_pool import by_frs_year

    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(
        pool,
        {"2022_23": [3, 8], "2023_24": [3], "2024_25": [3, 8, 11]},
        dict.fromkeys(pool.vintages, 10.0),
    )
    seen: list[str] = []

    def mark(part, vintage):
        seen.append(vintage)
        person = part.table("person").copy()
        person["marked_year"] = np.full(len(person), pool.survey_year(vintage))
        return part.replace_tables(person=person)

    result = by_frs_year(frame, pool, mark)

    assert seen == ["2024_25", "2023_24", "2022_23"]
    assert (
        result.table("person")["person_id"].tolist()
        == frame.table("person")["person_id"].tolist()
    )
    assert (
        result.table("person")["marked_year"].tolist()
        == [2024] * 6 + [2023] * 2 + [2022] * 4
    )
    assert np.array_equal(
        result.weights_for("household").values, frame.weights_for("household").values
    )


def test_by_frs_year_on_one_year_is_one_call_on_the_whole_frame() -> None:
    from microcosm.build.uk_runtime.frs_pool import by_frs_year

    frame = _year_frame([3, 8], 10.0)
    calls: list[object] = []

    def run(part, vintage):
        calls.append((part, vintage))
        return part

    assert by_frs_year(frame, uk_frs_pool(), run) is frame
    assert calls == [(frame, "2024_25")]


def _scaled_pool(pool, sernums_by_vintage, weights):
    """A pooled frame as the root stage leaves it: each year's weights scaled
    to an equal share of the anchor's weighted persons, with one mass
    record."""
    from microcosm.build.uk_runtime.frs_pool import (
        frs_weighted_persons,
        scale_pooled_frs_weights,
    )

    raw = {
        vintage: frs_weighted_persons(
            _year_frame(sernums_by_vintage[vintage], weights[vintage])
        )
        for vintage in pool.vintages
    }
    frame = _pooled_frame(pool, sernums_by_vintage, weights)
    return scale_pooled_frs_weights(frame, pool, frs_year_scales(pool, raw))


def test_each_years_rows_see_their_own_mass_and_the_join_keeps_the_pools_log() -> None:
    """The FRS stages rebuild and check their frame, so a frame's last
    household mass record must hold its weights' total. A pooled frame's last
    record is the pool's scaling, over every year. So each year's rows run
    with an empty log, and the joined frame takes the pool's log back, with
    the scaling last, however many per-year stages run (microcosm#1765)."""
    from microcosm.build.uk_runtime.frs_pool import (
        FRS_POOL_MASS_CHANGE_REASON,
        by_frs_year,
    )
    from microcosm.build.uk_runtime.national_frame import validate_uk_national_frame

    pool = uk_frs_pool(_THREE)
    frame = _scaled_pool(
        pool,
        {"2022_23": [3, 8], "2023_24": [3], "2024_25": [3, 8, 11]},
        dict.fromkeys(pool.vintages, 10.0),
    )
    assert frame.mass_log[-1].reason == FRS_POOL_MASS_CHANGE_REASON
    checked: list[str] = []

    def stage(part, vintage):
        validate_uk_national_frame(part)
        checked.append(vintage)
        return part

    result = frame
    for _ in range(3):
        result = by_frs_year(result, pool, stage)

    assert checked == ["2024_25", "2023_24", "2022_23"] * 3
    assert result.mass_log == frame.mass_log
    validate_uk_national_frame(result)
    assert np.array_equal(
        result.weights_for("household").values, frame.weights_for("household").values
    )


def test_a_per_year_stage_that_changes_weights_is_refused() -> None:
    """The pool's scaling holds each year's mass, so a per-year stage may not
    change weights (microcosm#1765)."""
    from microcosm.build.uk_runtime.frs_pool import by_frs_year
    from microcosm.frame import MassChange, Weights

    pool = uk_frs_pool(_THREE)
    frame = _scaled_pool(
        pool,
        {vintage: [3, 8] for vintage in pool.vintages},
        dict.fromkeys(_THREE, 10.0),
    )

    def rescale(part, vintage):
        weights = part.weights_for("household")
        return part.with_weights(
            "household",
            Weights(np.asarray(weights.values, dtype=np.float64) * 2.0, weights.kind),
            mass=MassChange(factor=None, reason="a stand-in rescale"),
        )

    with pytest.raises(
        ValueError, match=r"changed FRS 2024_25's weights \(mass record 'a stand-in"
    ):
        by_frs_year(frame, pool, rescale)


def test_a_year_rule_stage_core_runs_on_each_year_of_a_scaled_pool() -> None:
    """The education grant split's own core, which rebuilds and checks its
    frame, runs once per pooled year at that year's rules through the pooled
    wrapper, on a pool the root has scaled (microcosm#1765)."""
    from microcosm.build.uk_runtime import frs_education_grants as grants
    from microcosm.build.uk_runtime.frs_pool import UKFRSPooledYearRuleTransform

    pool = uk_frs_pool(_THREE)
    frame = _scaled_pool(
        pool,
        {vintage: [3, 8] for vintage in pool.vintages},
        dict.fromkeys(_THREE, 10.0),
    )
    person = frame.table("person").copy()
    person["education_grants"] = np.zeros(len(person))
    frame = frame.replace_tables(person=person)
    years: list[int] = []

    class Split:
        def __init__(self, survey_year: int) -> None:
            years.append(survey_year)

        def __call__(self, part):
            rows = len(part.table("person"))
            return grants.add_frs_education_grant_split(
                part,
                capacities={
                    name: np.zeros(rows)
                    for name in grants.UK_EDUCATION_GRANT_CAPACITY_PREDICTORS
                },
                policy=grants.UKDSAPolicy(
                    maximum=0.0, instant="2024-01-01", source="test"
                ),
                policy_year=grants.DISABLED_STUDENTS_ALLOWANCE_FIRST_MODELED_YEAR - 1,
            )

    result = UKFRSPooledYearRuleTransform(
        "frs_education_grant_split", Split, pool=pool
    )(frame)

    assert years == [2024, 2023, 2022]
    assert result.mass_log == frame.mass_log
    assert (
        result.table("person")["person_id"].tolist()
        == frame.table("person")["person_id"].tolist()
    )


def test_pooled_weights_hold_the_anchor_years_persons_in_equal_shares() -> None:
    from microcosm.build.uk_runtime.frs_pool import (
        FRS_POOL_MASS_CHANGE_REASON,
        scale_pooled_frs_weights,
    )

    pool = uk_frs_pool(_THREE)
    weights = {"2022_23": 30.0, "2023_24": 20.0, "2024_25": 10.0}
    sernums = {"2022_23": [3, 8, 9], "2023_24": [3, 8], "2024_25": [3, 8]}
    frame = _pooled_frame(pool, sernums, weights)
    # Weighted persons per year: two persons in each household.
    raw = {v: 2 * len(sernums[v]) * weights[v] for v in pool.vintages}

    scaled = scale_pooled_frs_weights(frame, pool, frs_year_scales(pool, raw))

    household = scaled.table("household")
    years = frs_row_years(household["household_id"].to_numpy(), pool)
    values = scaled.weights_for("household").values
    for vintage in pool.vintages:
        persons = 2 * values[years == pool.survey_year(vintage)].sum()
        assert persons == pytest.approx(raw["2024_25"] / 3)
    assert scaled.mass_log[-1].reason == FRS_POOL_MASS_CHANGE_REASON
    one = _year_frame([3], 10.0)
    assert (
        scale_pooled_frs_weights(one, uk_frs_pool(), {"2024_25": None}) is one  # type: ignore[dict-item]
    )


def test_the_pooled_stage_runs_each_years_transform_on_its_own_rows() -> None:
    from microcosm.build.uk_runtime.frs_pool import UKFRSPooledStageTransform

    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(
        pool,
        {"2022_23": [3], "2023_24": [3, 8], "2024_25": [3]},
        dict.fromkeys(pool.vintages, 10.0),
    )
    made: list[tuple[str, int]] = []

    class _Stage:
        def __init__(self, raw_dir, vintage, ordinal):
            assert raw_dir == Path(vintage)
            made.append((vintage, ordinal))
            self.ordinal = ordinal
            self.last_result = {"evidence": "per year"}

        def __call__(self, part):
            person = part.table("person").copy()
            # The year's own tab ids, minted at its ordinal, join its rows.
            assert set(copy_id_table.ordinal(person["person_id"], "vintage")) == {
                self.ordinal
            }
            person["ordinal_seen"] = np.full(len(person), self.ordinal)
            return part.replace_tables(person=person)

    transform = UKFRSPooledStageTransform(
        "frs_example",
        _Stage,
        pool=pool,
        raw_dirs={vintage: Path(vintage) for vintage in pool.vintages},
    )

    result = transform(frame)

    assert made == [("2024_25", 0), ("2023_24", 1), ("2022_23", 2)]
    assert result.table("person")["ordinal_seen"].tolist() == [0, 0, 1, 1, 1, 1, 2, 2]
    evidence = transform.checkpoint_metadata()["evidence"]["frs_years"]
    assert set(evidence) == set(_THREE)


def test_the_pooled_root_reads_each_year_and_scales_the_pool() -> None:
    from microcosm.build.uk_runtime.frs_pool import (
        UKFRSPooledSpineTransform,
        frame_frs_years,
        frs_weighted_persons,
    )

    pool = uk_frs_pool(_THREE)
    sernums = {"2022_23": [3, 8, 9], "2023_24": [3, 8], "2024_25": [3, 8]}
    weights = {"2022_23": 30.0, "2023_24": 20.0, "2024_25": 10.0}

    class _Root:
        def __init__(self, raw_dir, vintage):
            self.vintage = vintage
            self.last_result = {"evidence": vintage}

        def __call__(self, _seed):
            return _year_frame(sernums[self.vintage], weights[self.vintage])

    transform = UKFRSPooledSpineTransform(
        _Root,
        pool=pool,
        raw_dirs={vintage: Path(vintage) for vintage in pool.vintages},
    )

    pooled = transform(None)

    assert (
        frame_frs_years(pooled, pool).tolist() == [2024] * 4 + [2023] * 4 + [2022] * 6
    )
    anchor_persons = frs_weighted_persons(_year_frame(sernums["2024_25"], 10.0))
    assert frs_weighted_persons(pooled) == pytest.approx(anchor_persons)
    record = transform.checkpoint_metadata()["evidence"]
    assert record["frs_pool"]["vintages"] == list(_THREE)
    assert record["frs_pool"]["shares"] == pytest.approx(dict.fromkeys(_THREE, 1 / 3))
    assert set(record["frs_years"]) == set(_THREE)


_LEAVES = "frs_hmrc_spine_leaves"
#: The source-signal check on the HMRC leaves, with a synthetic floor.
_SIGNAL_CHECK = {
    "stage": _LEAVES,
    "check": "source_signal",
    "minimum_signal_rows": 50,
    "structural_zero_columns": [],
}


def _signal_receipt(rows: int) -> dict[str, object]:
    return {
        "stage": _LEAVES,
        "source_signal_rows": {"example_income": rows},
        "structural_zero_columns": [],
    }


def _signal_gate(receipt):
    from microcosm.build.gate_battery import EvidenceContext
    from microcosm.build.uk_runtime.battery_bindings import _evaluate_stage_health

    return _evaluate_stage_health(
        EvidenceContext(artifacts={"stage_evidence": {_LEAVES: receipt}}),
        _SIGNAL_CHECK,
        "source_signal",
    )


def test_the_pool_keeps_each_years_receipt_where_the_gates_read_it() -> None:
    from microcosm.build.uk_runtime import frs_pool, stage_health

    assert frs_pool.FRS_YEARS_EVIDENCE == stage_health.FRS_YEAR_RECEIPTS


def test_a_one_run_receipt_is_checked_as_it_was() -> None:
    from microcosm.build.uk_runtime.stage_health import (
        frs_year_receipts,
        uk_stage_health_gate,
    )

    receipt = _signal_receipt(80)

    assert frs_year_receipts(receipt) is None
    assert _signal_gate(receipt) == uk_stage_health_gate(
        evidence=receipt,
        stage=_LEAVES,
        check="source_signal",
        parameters=_SIGNAL_CHECK,
    )


def test_a_pooled_stage_passes_its_check_only_when_each_year_does() -> None:
    receipts = {
        "2022_23": _signal_receipt(80),
        "2023_24": _signal_receipt(90),
        "2024_25": _signal_receipt(85),
    }

    passed = _signal_gate({"frs_years": receipts})

    assert passed.passed and passed.failures == ()
    assert passed.details["frs_years"]["2024_25"] == dict(
        _signal_gate(receipts["2024_25"]).details
    )

    failed = _signal_gate({"frs_years": {**receipts, "2022_23": _signal_receipt(20)}})

    assert not failed.passed
    assert failed.failures == tuple(
        f"2022_23: {line}" for line in _signal_gate(_signal_receipt(20)).failures
    )
    with pytest.raises(ValueError, match="names no FRS year"):
        _signal_gate({"frs_years": {}})


def test_the_gates_read_the_receipts_a_pooled_stage_keeps() -> None:
    from microcosm.build.stage_evidence import snapshot_stage_evidence
    from microcosm.build.uk_runtime.frs_pool import UKFRSPooledYearRuleTransform

    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(
        pool,
        dict.fromkeys(pool.vintages, [3, 8]),
        dict.fromkeys(pool.vintages, 10.0),
    )

    class _Leaves:
        def __init__(self, survey_year):
            # Only the oldest year falls below the check's floor.
            self.receipt = _signal_receipt(20 if survey_year == 2022 else 80)

        def __call__(self, part):
            return part

        def checkpoint_metadata(self):
            return {"evidence": self.receipt}

    transform = UKFRSPooledYearRuleTransform(_LEAVES, _Leaves, pool=pool)
    transform(frame)

    result = _signal_gate(snapshot_stage_evidence(_LEAVES, transform)["evidence"])

    assert not result.passed
    assert result.failures
    assert all(line.startswith("2022_23: ") for line in result.failures)
    assert set(result.details["frs_years"]) == set(_THREE)


def test_no_check_that_reads_the_frame_is_declared_on_a_pooled_stage() -> None:
    """Each pooled year's receipt is checked against the phase's one frame,
    which holds every year's rows, so a frame check cannot hold one year."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.battery_bindings import (
        _STAGE_HEALTH_FRAME_CHECKS,
    )
    from microcosm.build.uk_runtime.graph import UK_FRS_RAW_TAB_STAGES

    # The root and the raw-tab stages, and the two stages the spine build
    # runs once per year at that year's rules (spine_build._frs_year_rules).
    pooled = UK_FRS_RAW_TAB_STAGES | {"frs_disability", "frs_education_grant_split"}
    # Each stage receipt check is declared as ``uk_stage_<check>``.
    declared = {
        (str(entry.parameters["stage"]), entry.gate.removeprefix("uk_stage_"))
        for entry in load_country_spec("uk").gates.gates
        if entry.gate.startswith("uk_stage_") and entry.parameters["stage"] in pooled
    }

    assert not {check for _, check in declared} & _STAGE_HEALTH_FRAME_CHECKS
    # A new check on a pooled stage must hold each year's receipt on its own.
    assert declared == {
        ("frs_hmrc_spine_leaves", "source_signal"),
        ("frs_annual_income_spells", "frs_annual_income_spells"),
        ("frs_relationships", "household_composition"),
    }
