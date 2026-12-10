"""The base build's seeded sample of whole Census households (tracker task 2.7 · 3).

``tools/build_us_puf_support_base.py --asec-sample-fraction F
[--asec-sample-seed S]`` keeps, in each pooled ASEC year, a seeded random draw
of whole households after the Census person columns are restored from the
year's complete Census person file, and keeps whole, at their own weight,
the households the export sampler's two rules keep on seven Census-reported
amounts (tracker task 2.7 · 1's decision). The drawn households' weights are
scaled so the year's weighted person count equals the whole file's. The run
records the sample in its plan and its run config, and writes a sample
receipt beside the base H5 that the national release reads.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from microcosm.build.us_runtime import asec_pool
from microcosm.build.us_runtime.asec_household_sample import (
    ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS,
    ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD,
    ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME,
    ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND,
    ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION,
    ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER,
    AsecHouseholdSample,
    asec_household_sample_count,
)
from microcosm.build.us_runtime.asec_pool import (
    ASEC_PERSON_WEIGHT_COLUMN,
    AsecSource,
    pool_asec_sources,
)
from test_support.paths import paths_for

pytest.importorskip("tables")

_TOOLS = paths_for("microcosm-build").repository / "tools"
_RELEASE_SAMPLER_KIND = "us_base_source_household_sample"


def _tool(file_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        file_name.removesuffix(".py"), _TOOLS / file_name
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Raw ASEC fixtures
# ---------------------------------------------------------------------------


#: The raw Census-reported amounts the keep rules read, all 0 unless a
#: fixture gives a household's head an amount.
_CENSUS_AMOUNT_COLUMNS = (
    "WSAL_VAL",
    "SEMP_VAL",
    "INT_VAL",
    "DIV_VAL",
    "CAP_VAL",
    "RNT_VAL",
    "FRSE_VAL",
)


def _write_asec(
    path: Path,
    households: list[tuple[int, int, int]],
    *,
    head_amounts: dict[int, dict[str, float]] | None = None,
    without: tuple[str, ...] = (),
    household_keys: dict[int, int] | None = None,
) -> None:
    """A raw ASEC H5 of ``(H_SEQ, persons, HSUP_WGT)`` households.

    Each household's first person heads it and every other person is a
    child of the head, so the relationship recode reads them as one family.
    ``head_amounts`` gives a household's head Census-reported amounts by raw
    column; ``without`` leaves raw person columns out of the file.
    ``household_keys`` gives a household's H_IDNUM, the first 20 digits of
    its persons' 22-digit PERIDNUM (its H_SEQ by default), so two years can
    hold the same household under different H_SEQ.
    """

    head_amounts = head_amounts or {}
    household_keys = household_keys or {}

    person_rows = []
    household_rows = []
    for household_id, persons, household_weight in households:
        household_rows.append(
            {
                "H_SEQ": household_id,
                "HSUP_WGT": household_weight,
                "GESTFIPS": 6,
                "H_TENURE": 1 + (household_id % 2),
            }
        )
        for line in range(1, persons + 1):
            person_rows.append(
                {
                    "PERIDNUM": (
                        f"{household_keys.get(household_id, household_id):020d}"
                        f"{line:02d}"
                    ),
                    "PH_SEQ": household_id,
                    "P_SEQ": line,
                    "A_LINENO": line,
                    "PF_SEQ": 1,
                    "A_AGE": 40 if line == 1 else 10,
                    "A_SEX": 1 if line == 1 else 2,
                    "A_MARITL": 7,
                    "A_SPOUSE": 0,
                    "PEPAR1": 0 if line == 1 else 1,
                    "PEPAR2": 0,
                    "SPM_ID": household_id,
                    "A_EXPRRP": 2 if line == 1 else 5,
                    "A_FNLWGT": household_weight,
                    **{
                        column: (
                            float(head_amounts.get(household_id, {}).get(column, 0.0))
                            if line == 1
                            else 0.0
                        )
                        for column in _CENSUS_AMOUNT_COLUMNS
                    },
                }
            )
    person_table = pd.DataFrame(person_rows).drop(columns=list(without))
    person_table.to_hdf(path, key="person", mode="w")
    pd.DataFrame(household_rows).to_hdf(path, key="household", mode="a")


def _year_households(first_id: int, count: int) -> list[tuple[int, int, int]]:
    """``count`` households of one to four persons with unequal weights."""

    return [
        (first_id + index, 1 + index % 4, 1_000 + 37 * (index % 11))
        for index in range(count)
    ]


@pytest.fixture
def two_years(tmp_path: Path) -> tuple[AsecSource, AsecSource]:
    prior = tmp_path / "asec_2023.h5"
    current = tmp_path / "asec_2024.h5"
    _write_asec(prior, _year_households(101, 40))
    _write_asec(current, _year_households(501, 60))
    return (
        AsecSource(year=2023, path=prior),
        AsecSource(year=2024, path=current),
    )


def _sampled(
    sources: tuple[AsecSource, ...], fraction: float, seed: int = 0
) -> list[AsecSource]:
    sample = AsecHouseholdSample(fraction=fraction, seed=seed)
    return [replace(source, sample=sample) for source in sources]


def _households_by_year(person: pd.DataFrame) -> dict[int, set[int]]:
    return {
        int(year): set(group["source_household_id"].tolist())
        for year, group in person.groupby("source_year")
    }


# ---------------------------------------------------------------------------
# The draw
# ---------------------------------------------------------------------------


def test_the_sample_count_follows_the_samplers_rule() -> None:
    """min(N, max(2, floor(fraction * N))) of a year's N households, as the
    release's samplers count; a year of fewer than two households is kept."""

    assert asec_household_sample_count(1_000, 0.05) == 50
    assert asec_household_sample_count(60, 0.25) == 15
    assert asec_household_sample_count(40, 0.05) == 2
    assert asec_household_sample_count(3, 0.05) == 2
    assert asec_household_sample_count(1, 0.05) == 1
    assert asec_household_sample_count(0, 0.05) == 0
    assert asec_household_sample_count(56_284, 0.05) == math.floor(0.05 * 56_284)


def test_a_sample_keeps_whole_households_drawn_in_each_year(two_years) -> None:
    full = pool_asec_sources(two_years, anchor_year=2024)
    sampled = pool_asec_sources(_sampled(two_years, 0.25), anchor_year=2024)

    full_households = _households_by_year(full.person)
    drawn = _households_by_year(sampled.person)
    assert {year: len(ids) for year, ids in drawn.items()} == {2023: 10, 2024: 15}
    assert drawn[2023] <= full_households[2023]
    assert drawn[2024] <= full_households[2024]
    persons_per_household = full.person.groupby(["source_year", "source_household_id"])
    full_sizes = persons_per_household.size()
    sampled_sizes = sampled.person.groupby(
        ["source_year", "source_household_id"]
    ).size()
    # Every drawn household enters with every one of its persons.
    assert sampled_sizes.to_dict() == {
        key: full_sizes[key] for key in sampled_sizes.index
    }


def test_a_sample_keeps_each_years_weighted_person_count(two_years) -> None:
    """The pool sets each year's weighted person count from the anchor
    year's, so scaling each drawn year to its whole file's count makes every
    year's scale and the pooled total equal the full build's."""

    full = pool_asec_sources(two_years, anchor_year=2024)
    sampled = pool_asec_sources(_sampled(two_years, 0.25, seed=3), anchor_year=2024)

    assert len(sampled.person) < len(full.person)
    assert sampled.metadata["target_person_population"] == pytest.approx(
        full.metadata["target_person_population"], rel=1e-12
    )
    assert sampled.metadata["weighted_person_population"] == pytest.approx(
        full.metadata["weighted_person_population"], rel=1e-12
    )
    for full_year, sampled_year in zip(
        full.metadata["sources"], sampled.metadata["sources"], strict=True
    ):
        for key in ("raw_person_population", "scale", "weighted_person_population"):
            assert sampled_year[key] == pytest.approx(full_year[key], rel=1e-12), key
    by_year = sampled.person.groupby("source_year")[ASEC_PERSON_WEIGHT_COLUMN].sum()
    full_by_year = full.person.groupby("source_year")[ASEC_PERSON_WEIGHT_COLUMN].sum()
    assert by_year.to_dict() == pytest.approx(full_by_year.to_dict(), rel=1e-12)
    # A household's persons still share one weight.
    assert sampled.household_weights.values.sum() > 0


def _draw_number(seed: int, household_key: str) -> int:
    """The draw number the module docstring's rule gives a household."""

    digest = hashlib.sha256(
        f"asec_household_sample:{seed}:{household_key}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _drawn_keys(pooled, year: int) -> set[str]:
    persons = pooled.person.loc[pooled.person["source_year"] == year, "PERIDNUM"]
    return {str(peridnum)[:20] for peridnum in persons}


def test_the_draw_depends_only_on_the_seed_and_each_households_key(
    two_years, tmp_path: Path
) -> None:
    """A household keeps its H_IDNUM in every survey year that interviews
    it, and the prior-year income step finds a person's previous record by
    PERIDNUM in the previous pooled year. So the draw depends on the seed and
    each household's H_IDNUM, not on the year, the file's row order, its
    H_SEQ or the other years pooled: a household interviewed in two pooled
    years tends to be drawn in both."""

    first = pool_asec_sources(_sampled(two_years, 0.25, seed=5), anchor_year=2024)
    again = pool_asec_sources(_sampled(two_years, 0.25, seed=5), anchor_year=2024)
    other_seed = pool_asec_sources(_sampled(two_years, 0.25, seed=6), anchor_year=2024)
    _prior, current = two_years
    alone = pool_asec_sources(_sampled((current,), 0.25, seed=5), anchor_year=2024)
    # The same households in another row order.
    shuffled_path = tmp_path / "asec_2024_shuffled.h5"
    _write_asec(shuffled_path, list(reversed(_year_households(501, 60))))
    shuffled = pool_asec_sources(
        _sampled((replace(current, path=shuffled_path),), 0.25, seed=5),
        anchor_year=2024,
    )

    # The same households a year later, under other H_SEQ.
    later_path = tmp_path / "asec_2025.h5"
    later_households = [
        (id_ + 400, size, weight) for id_, size, weight in _year_households(501, 60)
    ]
    _write_asec(
        later_path,
        later_households,
        household_keys={
            id_ + 400: id_ for id_, _size, _weight in _year_households(501, 60)
        },
    )
    later = pool_asec_sources(
        _sampled((AsecSource(year=2025, path=later_path),), 0.25, seed=5),
        anchor_year=2025,
    )

    drawn = _households_by_year(first.person)
    assert _households_by_year(again.person) == drawn
    assert _households_by_year(other_seed.person) != drawn
    assert _households_by_year(alone.person)[2024] == drawn[2024]
    assert _households_by_year(shuffled.person)[2024] == drawn[2024]
    assert _drawn_keys(later, 2025) == _drawn_keys(first, 2024)


def test_each_year_draws_its_households_of_smallest_draw_number(
    tmp_path: Path,
) -> None:
    """Each household's draw number comes from the seed and its H_IDNUM
    alone; a year draws the households of smallest number among those the
    keep rules leave. Half the 2024 households were interviewed in 2023."""

    prior_households = _year_households(101, 60)
    current_households = list(reversed(_year_households(501, 60)))
    # 2024's 501..530 are 2023's 101..130 again; 531..560 are new.
    prior_keys = {id_: 7_000 + id_ for id_, _size, _weight in prior_households}
    current_keys = {
        id_: (7_000 + id_ - 400) if id_ <= 530 else (9_000 + id_)
        for id_, _size, _weight in current_households
    }
    prior_path = tmp_path / "asec_2023.h5"
    current_path = tmp_path / "asec_2024.h5"
    _write_asec(prior_path, prior_households, household_keys=prior_keys)
    _write_asec(current_path, current_households, household_keys=current_keys)
    sources = (
        AsecSource(year=2023, path=prior_path),
        AsecSource(year=2024, path=current_path),
    )

    pooled = pool_asec_sources(_sampled(sources, 0.25, seed=4), anchor_year=2024)

    for year, household_keys in ((2023, prior_keys), (2024, current_keys)):
        keys = [f"{key:020d}" for key in household_keys.values()]
        smallest = sorted(keys, key=lambda key: _draw_number(4, key))[:15]
        assert _drawn_keys(pooled, year) == set(smallest), year
    assert _drawn_keys(pooled, 2023) & _drawn_keys(pooled, 2024)


def _rewrite_peridnum(path: Path, peridnum) -> None:
    """Give each person of the H5 at ``path`` ``peridnum(H_SEQ, line)``."""

    person = pd.read_hdf(path, "person")
    household = pd.read_hdf(path, "household")
    person["PERIDNUM"] = [
        peridnum(int(household_id), int(line))
        for household_id, line in zip(person["PH_SEQ"], person["P_SEQ"], strict=True)
    ]
    person.to_hdf(path, key="person", mode="w")
    household.to_hdf(path, key="household", mode="a")


def _heads_key_differs(household_id: int, line: int) -> str:
    key = household_id if line == 1 else household_id + 1_000
    return f"{key:020d}{line:02d}"


def _not_22_digits(household_id: int, line: int) -> str:
    return f"{household_id}-{line}"


@pytest.mark.parametrize(
    ("peridnum", "match"),
    [(_heads_key_differs, "H_IDNUM"), (_not_22_digits, "22-digit")],
)
def test_a_sample_refuses_persons_without_one_household_key(
    tmp_path: Path, peridnum, match
) -> None:
    """The draw keys a household by the first 20 digits of its persons'
    PERIDNUM, so they must be exact 22-digit IDs agreeing on those digits."""

    source = _one_year(tmp_path, _year_households(1, 40))
    _rewrite_peridnum(source.path, peridnum)

    pool_asec_sources([source], anchor_year=2024)  # a full build reads them
    with pytest.raises(ValueError, match=match):
        pool_asec_sources(_sampled((source,), 0.25), anchor_year=2024)


def test_a_sample_needs_each_persons_peridnum(tmp_path: Path) -> None:
    source = _one_year(tmp_path, _year_households(1, 40), without=("PERIDNUM",))
    with pytest.raises(ValueError, match="PERIDNUM"):
        pool_asec_sources(_sampled((source,), 0.25), anchor_year=2024)


def test_a_sampled_person_keeps_its_row_in_the_census_file(two_years) -> None:
    """The SPM role step requires each person's ``source_row_id`` to equal the
    person's row in the year's full Census person file, as a full build
    numbers it; a sample must not renumber the persons it keeps."""

    full = pool_asec_sources(two_years, anchor_year=2024)
    sampled = pool_asec_sources(_sampled(two_years, 0.25, seed=3), anchor_year=2024)

    keys = ["source_year", "source_person_id"]
    joined = sampled.person[[*keys, "source_row_id"]].merge(
        full.person[[*keys, "source_row_id"]],
        on=keys,
        how="left",
        suffixes=("_sampled", "_full"),
        validate="one_to_one",
    )
    assert len(joined) < len(full.person)
    assert joined["source_row_id_full"].notna().all()
    assert (joined["source_row_id_sampled"] == joined["source_row_id_full"]).all()


def test_the_census_person_columns_are_restored_from_the_whole_file(
    two_years, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The restoration joins on exact PERIDNUM and checks the complete Census
    person universe, so it must see every person of the file."""

    restored_rows: list[int] = []

    def fake_restore(person, *, income_year, source_path, pin):
        restored_rows.append(len(person))
        return person, {"income_year": income_year}

    monkeypatch.setattr(asec_pool, "restore_asec_census_person_columns", fake_restore)
    census = tmp_path / "pppub.csv"
    sources = [
        replace(source, census_person_source=census)
        for source in _sampled(two_years, 0.25)
    ]

    pooled = pool_asec_sources(sources, anchor_year=2024)

    full_rows = [sum(size for _id, size, _weight in _year_households(101, 40))]
    full_rows.append(sum(size for _id, size, _weight in _year_households(501, 60)))
    assert restored_rows == full_rows
    assert len(pooled.person) < sum(full_rows)


def test_a_sample_record_says_what_was_drawn(two_years) -> None:
    full = pool_asec_sources(two_years, anchor_year=2024)
    sampled = pool_asec_sources(_sampled(two_years, 0.25, seed=2), anchor_year=2024)

    # A full build's pool metadata is unchanged: no sample key.
    assert all("sample" not in source for source in full.metadata["sources"])
    records = {
        source["year"]: source.get("sample") for source in sampled.metadata["sources"]
    }
    record = records[2024]
    assert isinstance(record, dict)
    drawn_ids = sorted(
        sampled.person.loc[
            sampled.person["source_year"] == 2024, "source_household_id"
        ].unique()
    )
    full_2024 = next(
        source for source in full.metadata["sources"] if source["year"] == 2024
    )
    assert record["fraction"] == 0.25
    assert record["seed"] == 2
    assert record["households"] == 60
    assert record["persons"] == full_2024["raw_person_rows"]
    assert record["drawn_households"] == 15
    assert record["drawn_persons"] == int((sampled.person["source_year"] == 2024).sum())
    assert record["weighted_persons"] == pytest.approx(
        full_2024["raw_person_population"], rel=1e-12
    )
    assert record["weight_factor"] == pytest.approx(
        record["weighted_persons"] / record["drawn_weighted_persons"], rel=1e-12
    )
    assert (
        record["drawn_household_ids_sha256"]
        == hashlib.sha256(
            json.dumps(
                [int(value) for value in drawn_ids], separators=(",", ":")
            ).encode()
        ).hexdigest()
    )


@pytest.mark.parametrize(
    ("fraction", "seed"),
    [
        (0.0, 0),
        (1.0, 0),
        (-0.05, 0),
        (1.5, 0),
        (float("nan"), 0),
        (True, 0),
        ("0.05", 0),
        (0.05, -1),
        (0.05, True),
        (0.05, 1.5),
    ],
)
def test_a_sample_refuses_settings_it_cannot_draw(fraction, seed) -> None:
    with pytest.raises(ValueError):
        AsecHouseholdSample(fraction=fraction, seed=seed)


def test_a_source_takes_a_sample_or_a_household_limit_not_both(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="max_households"):
        AsecSource(
            year=2024,
            path=tmp_path / "asec_2024.h5",
            max_households=10,
            sample=AsecHouseholdSample(fraction=0.05),
        )


def test_a_draw_whose_households_weigh_nothing_is_refused(tmp_path: Path) -> None:
    """Weights cannot be scaled up from drawn households that weigh 0."""

    path = tmp_path / "asec_2024.h5"
    # One weighted household among forty: a 5% draw takes two weightless ones
    # unless it happens to take the weighted one.
    households = [(1, 2, 5_000)] + [(id_, 1, 0) for id_ in range(2, 41)]
    _write_asec(path, households)
    source = AsecSource(year=2024, path=path)

    refused = 0
    for seed in range(5):
        sample = AsecHouseholdSample(fraction=0.05, seed=seed)
        try:
            pool_asec_sources([replace(source, sample=sample)], anchor_year=2024)
        except ValueError as error:
            assert "weigh" in str(error)
            refused += 1
    assert refused > 0


# ---------------------------------------------------------------------------
# Households kept whole whatever the draw (tracker task 2.7 · 1's decision)
# ---------------------------------------------------------------------------


def _person_weights(pooled) -> dict[int, float]:
    """Each source household's pooled person weight, in one year's pool."""

    first = pooled.person.groupby("source_household_id")[ASEC_PERSON_WEIGHT_COLUMN]
    return {int(key): float(value) for key, value in first.first().items()}


def _one_year(tmp_path: Path, households, **written) -> AsecSource:
    path = tmp_path / "asec_2024.h5"
    _write_asec(path, households, **written)
    return AsecSource(year=2024, path=path)


def test_the_keep_rules_are_the_release_samplers_on_seven_census_amounts() -> None:
    """Anthony's decision (2.7 · 1, question 1, answer (b)): the release
    sampler's two rules at its defaults, on Census-reported wages,
    self-employment, interest, dividends, capital gains, rent and farm
    income. Each amount is the raw ASEC column the base build later reads it
    from (``cps_carried``)."""

    assert ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS == {
        "wages": "WSAL_VAL",
        "self_employment": "SEMP_VAL",
        "interest": "INT_VAL",
        "dividends": "DIV_VAL",
        "capital_gains": "CAP_VAL",
        "rent": "RNT_VAL",
        "farm": "FRSE_VAL",
    }
    assert ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD == 30.0
    assert ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER == 2.0


def test_every_carrier_of_a_rare_census_amount_is_kept_at_its_weight(
    tmp_path: Path,
) -> None:
    """An amount whose carriers would give fewer than 30 drawn carriers has
    every carrier kept, a loss as much as a gain."""

    households = _year_households(501, 60)
    farm = {505: 1_200.0, 530: -800.0, 551: 50.0}
    source = _one_year(
        tmp_path,
        households,
        head_amounts={
            household: {"FRSE_VAL": value} for household, value in farm.items()
        },
    )
    full_weights = _person_weights(pool_asec_sources([source], anchor_year=2024))

    for seed in range(4):
        sampled = pool_asec_sources(_sampled((source,), 0.25, seed), anchor_year=2024)
        weights = _person_weights(sampled)
        assert set(farm) <= set(weights), seed
        for household in farm:
            assert weights[household] == pytest.approx(
                full_weights[household], rel=1e-12
            )
        # 3 kept, and min(57, max(2, floor(0.25 * 57))) drawn from the rest.
        assert len(weights) == 3 + 14


def test_every_household_holding_a_large_share_of_an_amount_is_kept(
    tmp_path: Path,
) -> None:
    """Carriers holding at least twice the weighted amount one drawn carrier
    stands for are kept, and the rule repeats on the rest: 577 and 640 on
    the first pass, 520 only once they are set aside."""

    households = _year_households(501, 200)
    wages = {household: 30_000.0 for household, _persons, _weight in households}
    wages.update({577: 40_000_000.0, 640: 25_000_000.0, 520: 600_000.0})
    source = _one_year(
        tmp_path,
        households,
        head_amounts={
            household: {"WSAL_VAL": value} for household, value in wages.items()
        },
    )

    sampled = pool_asec_sources(_sampled((source,), 0.25, seed=1), anchor_year=2024)

    [year] = sampled.metadata["sources"]
    assert "amounts" in year["sample"]
    assert year["sample"]["amounts"]["wages"]["rare"] is False
    assert year["sample"]["amounts"]["wages"]["size_certainty_households"] == 3
    assert year["sample"]["certainty_households"] == 3
    assert {520, 577, 640} <= set(_person_weights(sampled))
    # None of the other 197 earners is kept whatever the draw: at 0.25 each
    # seed draws 49 of them.
    assert len(_person_weights(sampled)) == 3 + 49


def test_only_the_drawn_households_carry_the_rest_of_the_years_weight(
    tmp_path: Path,
) -> None:
    households = _year_households(501, 60)
    source = _one_year(
        tmp_path,
        households,
        head_amounts={505: {"CAP_VAL": 90_000.0}, 530: {"DIV_VAL": 4_000.0}},
    )
    full = pool_asec_sources([source], anchor_year=2024)
    full_weights = _person_weights(full)

    sampled = pool_asec_sources(_sampled((source,), 0.25, seed=4), anchor_year=2024)

    weights = _person_weights(sampled)
    assert {505, 530} <= set(weights)
    drawn = sorted(set(weights) - {505, 530})
    factors = {
        household: weights[household] / full_weights[household] for household in drawn
    }
    factor = max(factors.values())
    assert max(factors.values()) - min(factors.values()) <= 1e-12 * factor
    assert factor > 1.0
    assert weights[505] == pytest.approx(full_weights[505], rel=1e-12)
    assert weights[530] == pytest.approx(full_weights[530], rel=1e-12)
    by_year = sampled.person[ASEC_PERSON_WEIGHT_COLUMN].sum()
    assert by_year == pytest.approx(
        full.person[ASEC_PERSON_WEIGHT_COLUMN].sum(), rel=1e-12
    )
    [year] = sampled.metadata["sources"]
    record = year["sample"]
    assert record["weight_factor"] == pytest.approx(
        (record["weighted_persons"] - record["certainty_weighted_persons"])
        / record["drawn_weighted_persons"],
        rel=1e-12,
    )


def test_a_sample_record_names_the_kept_households(tmp_path: Path) -> None:
    households = _year_households(501, 60)
    source = _one_year(
        tmp_path,
        households,
        head_amounts={505: {"RNT_VAL": -2_000.0}, 551: {"RNT_VAL": 700.0}},
    )

    sampled = pool_asec_sources(_sampled((source,), 0.25, seed=0), anchor_year=2024)

    [year] = sampled.metadata["sources"]
    record = year["sample"]
    assert {"certainty_households", "amounts"} <= set(record)
    persons = {household: size for household, size, _weight in households}
    assert record["certainty_households"] == 2
    assert record["certainty_persons"] == persons[505] + persons[551]
    assert record["eligible_households"] == 58
    assert record["drawn_households"] == 14
    assert record["drawn_persons"] + record["certainty_persons"] == len(sampled.person)
    assert (
        record["certainty_household_ids_sha256"]
        == hashlib.sha256(b"[505,551]").hexdigest()
    )
    rent = record["amounts"]["rent"]
    assert rent == {
        "column": "RNT_VAL",
        "carriers": 2,
        "expected_drawn_carriers": 0.5,
        "rare": True,
        "size_certainty_households": 0,
        "certainty_households": 2,
    }
    assert record["amounts"]["wages"]["carriers"] == 0
    assert record["amounts"]["wages"]["certainty_households"] == 0


def test_a_sampled_year_needs_its_census_amount_columns(tmp_path: Path) -> None:
    """Without an amount's column the keep rules could not see its carriers,
    so a sample refuses the file; a full build does not read them."""

    source = _one_year(tmp_path, _year_households(501, 60), without=("CAP_VAL",))

    with pytest.raises(ValueError, match="CAP_VAL"):
        pool_asec_sources(_sampled((source,), 0.25), anchor_year=2024)
    assert len(pool_asec_sources([source], anchor_year=2024).person) > 0


# ---------------------------------------------------------------------------
# The base build's options
# ---------------------------------------------------------------------------


def _base_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--asec-h5",
        f"2023={tmp_path / 'asec_2023.h5'}",
        "--asec-h5",
        f"2024={tmp_path / 'asec_2024.h5'}",
        "--asec-education-source",
        f"2023={tmp_path / 'asecpub24csv.zip'}",
        "--asec-education-source",
        f"2024={tmp_path / 'asecpub25csv.zip'}",
        "--target-year",
        "2024",
        "--puf-h5",
        str(tmp_path / "puf.h5"),
        "--out",
        str(tmp_path / "out"),
        "--without-block-ladder",
        *extra,
    ]


def _parse_refusal(builder, argv: list[str], capsys) -> str:
    try:
        builder._parse_args(argv)
    except SystemExit:
        return capsys.readouterr().err
    return ""


def _error_message(refusal: str) -> str:
    """argparse's error message alone, without the usage text, which names
    every option."""

    assert "error:" in refusal, refusal
    return refusal.rsplit("error:", 1)[1]


def test_the_base_build_takes_a_sample_fraction_and_seed(tmp_path: Path) -> None:
    builder = _tool("build_us_puf_support_base.py")

    args = builder._parse_args(
        _base_argv(
            tmp_path, "--asec-sample-fraction", "0.05", "--asec-sample-seed", "7"
        )
    )
    default_seed = builder._parse_args(
        _base_argv(tmp_path, "--asec-sample-fraction", "0.05")
    )
    full = builder._parse_args(_base_argv(tmp_path))

    assert builder._asec_household_sample(args) == AsecHouseholdSample(0.05, seed=7)
    assert builder._asec_household_sample(default_seed) == AsecHouseholdSample(
        0.05, seed=0
    )
    assert builder._asec_household_sample(full) is None


def test_the_base_build_refuses_a_sample_it_cannot_draw(tmp_path: Path, capsys) -> None:
    builder = _tool("build_us_puf_support_base.py")
    sampled = ("--asec-sample-fraction", "0.05")
    base_h5_argv = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--puf-h5",
        str(tmp_path / "puf.h5"),
        "--out",
        str(tmp_path / "out"),
        "--without-block-ladder",
    ]

    refusals = (
        ([*base_h5_argv, *sampled], "--base-h5"),
        (
            _base_argv(tmp_path, *sampled, "--asec-max-households", "50"),
            "--asec-max-households",
        ),
        (_base_argv(tmp_path, "--asec-sample-seed", "3"), "--asec-sample-fraction"),
        (_base_argv(tmp_path, "--asec-sample-fraction", "0"), "--asec-sample-fraction"),
        (_base_argv(tmp_path, "--asec-sample-fraction", "1"), "--asec-sample-fraction"),
        (
            _base_argv(tmp_path, "--asec-sample-fraction", "nan"),
            "--asec-sample-fraction",
        ),
        (
            _base_argv(tmp_path, *sampled, "--asec-sample-seed", "-1"),
            "--asec-sample-seed",
        ),
    )
    for argv, named in refusals:
        message = _error_message(_parse_refusal(builder, argv, capsys))
        assert named in message, (argv, message)


def test_every_pooled_year_carries_the_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    captured = {}

    def fake_build_pooled_asec_unit_frame(sources, *, target_year):
        captured["sources"] = tuple(sources)
        return object(), {"weighted_person_population": 1.0}

    monkeypatch.setattr(
        builder, "build_pooled_asec_unit_frame", fake_build_pooled_asec_unit_frame
    )
    monkeypatch.setattr(builder, "_sha256", lambda path: f"sha:{Path(path).name}")
    args = builder._parse_args(
        _base_argv(
            tmp_path, "--asec-sample-fraction", "0.05", "--asec-sample-seed", "7"
        )
    )

    _frame, receipt = builder._load_base_frame_from_args(args)

    sample = AsecHouseholdSample(0.05, seed=7)
    assert [source.sample for source in captured["sources"]] == [sample, sample]
    assert [source.max_households for source in captured["sources"]] == [None, None]
    assert [entry["sample"] for entry in receipt["sources"]] == [
        {"fraction": 0.05, "seed": 7},
        {"fraction": 0.05, "seed": 7},
    ]


def test_a_full_builds_source_receipt_names_no_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    monkeypatch.setattr(
        builder,
        "build_pooled_asec_unit_frame",
        lambda sources, *, target_year: (object(), {}),
    )
    monkeypatch.setattr(builder, "_sha256", lambda path: f"sha:{Path(path).name}")

    _frame, receipt = builder._load_base_frame_from_args(
        builder._parse_args(_base_argv(tmp_path))
    )

    assert all("sample" not in entry for entry in receipt["sources"])


def test_the_support_spine_path_carries_the_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    args = builder._parse_args(
        _base_argv(
            tmp_path,
            "--support-spine-spec",
            "default",
            "--asec-sample-fraction",
            "0.05",
        )
    )

    sources = builder._pooled_asec_sources_from_args(
        args, support_spine_spec=builder._support_spine_spec_from_args(args)
    )

    assert sorted(source.year for source in sources) == [2023, 2024]
    assert {source.sample for source in sources} == {AsecHouseholdSample(0.05)}


def test_each_stage_process_gets_the_sample_options(tmp_path: Path) -> None:
    builder = _tool("build_us_puf_support_base.py")
    args = builder._parse_args(
        _base_argv(
            tmp_path,
            "--asec-sample-fraction",
            "0.05",
            "--asec-sample-seed",
            "7",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
        )
    )
    full = builder._parse_args(
        _base_argv(tmp_path, "--checkpoint-dir", str(tmp_path / "checkpoints"))
    )

    command = builder._stage_cli_args(args, "source_construction")
    full_command = builder._stage_cli_args(full, "source_construction")

    assert "--asec-sample-fraction" in command
    assert "--asec-sample-seed" in command
    fraction_at = command.index("--asec-sample-fraction")
    assert command[fraction_at + 1] == "0.05"
    seed_at = command.index("--asec-sample-seed")
    assert command[seed_at + 1] == "7"
    assert "--asec-sample-fraction" not in full_command
    assert "--asec-sample-seed" not in full_command
    # The stage process parses its own arguments back to the same sample.
    assert builder._asec_household_sample(
        builder._parse_args(command)
    ) == AsecHouseholdSample(0.05, seed=7)


def test_a_sampled_builds_checkpoints_never_resume_as_a_full_builds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    monkeypatch.setattr(
        builder, "_builder_code_identity", lambda: {"source_sha256": "builder"}
    )
    full_args = builder._parse_args(_base_argv(tmp_path))
    sampled_args = builder._parse_args(
        _base_argv(tmp_path, "--asec-sample-fraction", "0.05")
    )

    full = builder._stage_run_config(full_args)
    sampled = builder._stage_run_config(sampled_args)

    # A full build's run config, which every existing checkpoint directory
    # locked, is unchanged.
    assert "asec_sample" not in full
    assert sampled.get("asec_sample") == {"fraction": 0.05, "seed": 0}
    builder.StageRuntime(
        tmp_path / "checkpoints", builder.OUTER_STAGE_PIPELINE, run_config=full
    )
    with pytest.raises(ValueError, match="run_config differs"):
        builder.StageRuntime(
            tmp_path / "checkpoints", builder.OUTER_STAGE_PIPELINE, run_config=sampled
        )


def test_a_sampled_builds_plan_records_its_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_telemetry_emitters
) -> None:
    """The per-stage cost model keeps a sampled run's figures apart from
    full-size runs' (resource_plan.SampleSize)."""

    builder = _tool("build_us_puf_support_base.py")
    args = SimpleNamespace(
        stage="all",
        checkpoint_dir=None,
        out=tmp_path / "base-out",
        asec_max_households=None,
        asec_sample_fraction=0.05,
        asec_sample_seed=None,
    )
    monkeypatch.setattr(builder, "_parse_args", lambda argv: args)
    monkeypatch.setattr(builder, "_run_all", lambda parsed: None)
    monkeypatch.setenv("MICROCOSM_TELEMETRY_RUN_ID", "sampled-run.all")

    builder.main([])

    [emitter] = fake_telemetry_emitters
    plan = emitter.start_options.get("resource_plan")
    assert isinstance(plan, dict)
    assert plan.get("sample") == {"fraction": 0.05, "households": None}
    assert "household_limit" not in plan


# ---------------------------------------------------------------------------
# The sample receipt
# ---------------------------------------------------------------------------


def _sampled_summary(tmp_path: Path, output_bytes: bytes) -> dict[str, object]:
    """The base build's summary of a sampled build, as its export writes it."""

    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    output_h5 = out / "base_populace_us_2024_puf_support.h5"
    output_h5.write_bytes(output_bytes)
    year_records = {
        2023: {
            "fraction": 0.05,
            "seed": 0,
            "households": 40,
            "persons": 100,
            "certainty_households": 0,
            "certainty_persons": 0,
            "certainty_weighted_persons": 0.0,
            "eligible_households": 40,
            "drawn_households": 2,
            "drawn_persons": 5,
            "weighted_persons": 1_000.0,
            "drawn_weighted_persons": 50.0,
            "weight_factor": 20.0,
            "drawn_household_ids_sha256": "1" * 64,
        },
        2024: {
            "fraction": 0.05,
            "seed": 0,
            "households": 60,
            "persons": 150,
            "certainty_households": 1,
            "certainty_persons": 2,
            "certainty_weighted_persons": 50.0,
            "eligible_households": 59,
            "drawn_households": 3,
            "drawn_persons": 7,
            "weighted_persons": 1_500.0,
            "drawn_weighted_persons": 72.5,
            "weight_factor": 20.0,
            "drawn_household_ids_sha256": "2" * 64,
        },
    }
    return {
        "base_source": {
            "kind": "pooled_asec",
            "target_year": 2024,
            "sources": [
                {
                    "year": year,
                    "path": f"/inputs/asec_{year}.h5",
                    "sha256": f"{year}" * 16,
                    "share": None,
                    "max_households": None,
                    "sample": {"fraction": 0.05, "seed": 0},
                }
                for year in (2023, 2024)
            ],
            "support_spine_spec": None,
            "metadata": {
                "sources": [
                    {"year": year, "sample": record}
                    for year, record in year_records.items()
                ]
            },
        },
        "puf_h5": "/inputs/puf_2024.h5",
        "puf_sha256": "p" * 64,
        "puf_source_year_csv": "/inputs/puf_2015.csv",
        "puf_source_year_csv_sha256": "c" * 64,
        "acs_h5": "/inputs/acs_2022.h5",
        "acs_sha256": "a" * 64,
        "output_h5": str(output_h5),
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "expanded_rows": {"household": 12, "person": 30},
    }


def _sampled_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        out=tmp_path / "out",
        target_year=2024,
        asec_sample_fraction=0.05,
        asec_sample_seed=None,
    )


def test_a_sampled_build_writes_its_receipt_beside_the_base_h5(
    tmp_path: Path,
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")

    builder._write_asec_household_sample_receipt(_sampled_args(tmp_path), summary)

    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text())
    assert ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME == "sample_receipt.json"
    assert receipt["kind"] == ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND
    assert receipt["kind"] != _RELEASE_SAMPLER_KIND
    assert receipt["schema_version"] == ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION
    assert receipt["tool"] == "tools/build_us_puf_support_base.py"
    # The fields the release reads, at the base sampler's paths.
    assert receipt["design"]["fraction"] == 0.05
    assert receipt["design"]["seed"] == 0
    assert receipt["selection"]["households"] == 12
    assert receipt["selection"]["source_households"] == 6
    assert receipt["selection"]["certainty_source_households"] == 1
    assert receipt["selection"]["drawn_source_households"] == 5
    assert receipt["selection"]["persons"] == 14
    # The keep rules, as the base sampler declares its own.
    design = receipt["design"]
    assert design["certainty_threshold"] == 30.0
    assert design["size_certainty_multiplier"] == 2.0
    assert design["amounts"] == ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS
    for rule in (
        "certainty_rule",
        "size_certainty_rule",
        "noncertainty_count_rule",
        "draw_rule",
        "weight_rule",
    ):
        assert isinstance(design[rule], str) and design[rule], rule
    assert receipt["output"] == {
        "path": str(output_h5),
        "sha256": hashlib.sha256(b"sampled base").hexdigest(),
        "size_bytes": len(b"sampled base"),
    }
    # Where the base sampler names a full base, the raw inputs.
    assert receipt["source"]["asec"] == [
        {
            "year": 2023,
            "path": "/inputs/asec_2023.h5",
            "sha256": "2023" * 16,
            "households": 40,
            "persons": 100,
            "weighted_persons": 1_000.0,
        },
        {
            "year": 2024,
            "path": "/inputs/asec_2024.h5",
            "sha256": "2024" * 16,
            "households": 60,
            "persons": 150,
            "weighted_persons": 1_500.0,
        },
    ]
    assert receipt["source"]["puf_h5"] == {
        "path": "/inputs/puf_2024.h5",
        "sha256": "p" * 64,
    }
    assert receipt["source"]["puf_source_year_csv"] == {
        "path": "/inputs/puf_2015.csv",
        "sha256": "c" * 64,
    }
    assert receipt["source"]["acs_h5"] == {
        "path": "/inputs/acs_2022.h5",
        "sha256": "a" * 64,
    }
    assert receipt["strata"]["2024"]["drawn_households"] == 3
    assert receipt["strata"]["2024"]["certainty_households"] == 1
    assert receipt["strata"]["2024"]["weight_factor"] == 20.0
    assert receipt["complete"] is True
    # Written from the build alone, so a resumed export writes the same bytes.
    first = receipt_path.read_bytes()
    builder._write_asec_household_sample_receipt(_sampled_args(tmp_path), summary)
    assert receipt_path.read_bytes() == first


def test_a_sampled_h5_is_never_written_without_a_receipt_naming_it(
    tmp_path: Path,
) -> None:
    """Before the H5 is written, a sampled build marks it with a pending
    receipt, so a build stopped between the two leaves a base the release
    refuses to run as a full build."""

    builder = _tool("build_us_puf_support_base.py")
    output_h5 = tmp_path / "out" / "base_populace_us_2024_puf_support.h5"
    output_h5.parent.mkdir()

    builder._reset_asec_household_sample_receipt(_sampled_args(tmp_path), output_h5)

    receipt_path = output_h5.parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text())
    assert receipt["kind"] == ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND
    assert receipt["complete"] is False
    assert receipt["output"]["path"] == str(output_h5)
    assert receipt["output"]["sha256"] is None
    assert receipt["design"]["fraction"] == 0.05


def test_a_full_build_removes_an_earlier_sampled_builds_receipt(
    tmp_path: Path,
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")
    builder._write_asec_household_sample_receipt(_sampled_args(tmp_path), summary)
    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    full_args = SimpleNamespace(
        out=tmp_path / "out",
        target_year=2024,
        asec_sample_fraction=None,
        asec_sample_seed=None,
    )

    # Before its H5 is written, a full build leaves the earlier receipt: the
    # earlier sampled H5 is still there until the new one replaces it.
    builder._reset_asec_household_sample_receipt(full_args, output_h5)
    assert receipt_path.is_file()

    # Once its H5 and summary are written, the receipt goes, and a full
    # build writes none.
    builder._write_asec_household_sample_receipt(full_args, summary)
    assert not receipt_path.exists()
    # Another tool's receipt, or one naming another H5, is left alone.
    for kept in (
        {"kind": _RELEASE_SAMPLER_KIND, "output": {"path": str(output_h5)}},
        {
            "kind": ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND,
            "output": {"path": str(output_h5.parent / "other.h5")},
        },
    ):
        receipt_path.write_text(json.dumps(kept))
        builder._write_asec_household_sample_receipt(full_args, summary)
        assert json.loads(receipt_path.read_text()) == kept


def test_a_sampled_build_refuses_an_out_holding_another_samples_receipt(
    tmp_path: Path, capsys
) -> None:
    """One receipt file serves a whole --out, and the release finds a
    sample only by a receipt there naming it. A sampled build for another
    target year, or beside the base sampler's sample, would replace that
    receipt and leave the other sample to run as a full build."""

    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled 2024 base")
    builder._write_asec_household_sample_receipt(_sampled_args(tmp_path), summary)
    receipt_path = tmp_path / "out" / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    before = receipt_path.read_bytes()
    later_year = SimpleNamespace(
        out=tmp_path / "out",
        target_year=2025,
        asec_sample_fraction=0.05,
        asec_sample_seed=None,
    )
    later_h5 = tmp_path / "out" / "base_populace_us_2025_puf_support.h5"

    with pytest.raises(ValueError, match="another --out"):
        builder._reset_asec_household_sample_receipt(later_year, later_h5)
    assert receipt_path.read_bytes() == before

    # The parser refuses such an --out before the build starts.
    other = tmp_path / "out" / "base_sampler_sample.h5"
    other.write_bytes(b"base sampler's sample")
    receipt_path.write_text(
        json.dumps({"kind": _RELEASE_SAMPLER_KIND, "output": {"path": str(other)}})
    )
    message = _error_message(
        _parse_refusal(
            builder, _base_argv(tmp_path, "--asec-sample-fraction", "0.05"), capsys
        )
    )
    assert str(receipt_path) in message

    # A receipt naming a file no longer there holds nothing.
    other.unlink()
    builder._reset_asec_household_sample_receipt(later_year, later_h5)
    assert json.loads(receipt_path.read_text())["output"]["path"] == str(later_h5)


def _full_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        out=tmp_path / "out",
        target_year=2024,
        checkpoint_dir=tmp_path / "checkpoints",
        asec_sample_fraction=None,
        asec_sample_seed=None,
    )


def test_a_full_export_that_fails_to_write_keeps_the_earlier_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dataset writer can refuse before it replaces the old H5; the
    earlier sampled H5 must then still be marked as a sample."""

    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")
    builder._write_asec_household_sample_receipt(_sampled_args(tmp_path), summary)
    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    before = receipt_path.read_bytes()

    def refuse(args, frame, path):
        raise RuntimeError("Export contract violated; nothing was written.")

    monkeypatch.setattr(builder, "_ensure_capital_gains_tail_manifest", lambda _: None)
    monkeypatch.setattr(builder, "_write_policyengine_dataset", refuse)

    with pytest.raises(RuntimeError, match="nothing was written"):
        builder._export_staged_result(
            _full_args(tmp_path),
            None,
            {builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME: {}},
        )

    assert receipt_path.is_file()
    assert receipt_path.read_bytes() == before


def test_resuming_a_completed_full_export_removes_a_sample_receipt_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sampled build that stopped before replacing a full H5 leaves its
    pending receipt naming that H5; re-running the completed full build
    removes it, so the release no longer refuses the full base."""

    builder = _tool("build_us_puf_support_base.py")
    out = tmp_path / "out"
    out.mkdir()
    output_h5 = out / "base_populace_us_2024_puf_support.h5"
    output_h5.write_bytes(b"full base")
    summary_path = out / "base_populace_us_2024_puf_support_summary.json"
    summary_path.write_text(json.dumps({"output_h5": str(output_h5)}))
    builder._reset_asec_household_sample_receipt(_sampled_args(tmp_path), output_h5)
    receipt_path = out / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    runtime = SimpleNamespace(
        metadata={
            builder.PUF_CAPITAL_GAINS_TAIL_STAGE_NAME: {},
            "final_export": {
                "output_h5": str(output_h5),
                "summary_path": str(summary_path),
                "output_sha256": builder._sha256(output_h5),
                "summary_sha256": builder._sha256(summary_path),
            },
        },
        load=lambda stage: SimpleNamespace(path=tmp_path / "checkpoint.h5", frame=None),
    )
    monkeypatch.setattr(builder, "_ensure_capital_gains_tail_manifest", lambda _: None)
    monkeypatch.setattr(builder, "_link_all_stage_checkpoint", lambda *_: None)

    builder._repair_completed_final_stage(_full_args(tmp_path), runtime)

    assert not receipt_path.exists()
    assert output_h5.read_bytes() == b"full base"


# ---------------------------------------------------------------------------
# The release
# ---------------------------------------------------------------------------


def test_the_release_runs_a_base_built_on_a_sample_only_as_a_sample_build(
    tmp_path: Path, capsys
) -> None:
    """Without --sample-receipt the release would run a base built on a
    household sample as a full build, under an ID that claims no sample."""

    release = _tool("build_us_fiscal_refresh_release.py")
    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")
    builder._write_asec_household_sample_receipt(_sampled_args(tmp_path), summary)
    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME

    assert release._base_sample_receipt_beside(output_h5) == receipt_path
    refusal = _parse_refusal(
        release,
        [
            "--base-h5",
            str(output_h5),
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            str(tmp_path / "release-out"),
            "--no-staging",
        ],
        capsys,
    )
    assert "--sample-receipt" in refusal
    assert str(receipt_path) in refusal
    # --sample-receipt reads only the base sampler's receipt for now, so the
    # refusal names the base build's receipt and does not offer it.
    assert "base build" in refusal
    assert f"Run it with --sample-receipt {receipt_path}" not in refusal
    # A pending receipt, from a build that stopped before writing the H5's
    # digest, names the H5 too.
    builder._reset_asec_household_sample_receipt(_sampled_args(tmp_path), output_h5)
    assert release._base_sample_receipt_beside(output_h5) == receipt_path
