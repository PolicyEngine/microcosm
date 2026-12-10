"""The base build's seeded sample (tracker task 2.7 · 3).

``tools/build_us_puf_support_base.py --sample-fraction F
[--sample-seed S]`` builds the base on a seeded sample, as tracker task
2.7 · 1 decided. Once every pooled ASEC year's Census person columns are
restored from its complete Census person file, it draws whole household
units (a household, or the households of adjacent years that share a
person) within groups by the years they cover, keeping whole, at their own
weight, the units the export sampler's two rules keep on Census-reported
amounts, and scaling drawn households' weights so each year's weighted
person count equals the whole file's. It draws the PUF donor returns within
filing status and the ACS rent-donor household heads within state by the
same rules, keeping each group's total weight. The run records the sample
in its plan, run config and summary, and writes a sample receipt beside the
base H5 that the national release reads.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import asec_pool
from microcosm.build.us_runtime.asec_pool import (
    ASEC_PERSON_WEIGHT_COLUMN,
    AsecSource,
    pool_asec_sources,
)
from microcosm.build.us_runtime.base_sample import (
    ACS_KEEP_AMOUNT_COLUMNS,
    ASEC_KEEP_AMOUNT_COLUMNS,
    BASE_SAMPLE_CERTAINTY_THRESHOLD,
    BASE_SAMPLE_RECEIPT_FILENAME,
    BASE_SAMPLE_RECEIPT_KIND,
    BASE_SAMPLE_RECEIPT_SCHEMA_VERSION,
    BASE_SAMPLE_SIZE_CERTAINTY_MULTIPLIER,
    PUF_KEEP_AMOUNT_COLUMNS,
    BaseSample,
    base_sample_count,
    draw_acs_rent_donor_heads,
    draw_puf_donor_returns,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
)
from microcosm.build.us_runtime.qbi_inputs import US_QBI_BOOLEAN_OUTPUT_COLUMNS
from test_support.paths import paths_for

pytest.importorskip("tables")

_TOOLS = paths_for("microcosm-build").repository / "tools"
_BASE_SAMPLER_KIND = "us_base_source_household_sample"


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
#: fixture gives a household's head an amount: seven amounts, and four
#: retirement-distribution slots, each an account code and an amount.
_CENSUS_AMOUNT_COLUMNS = (
    "WSAL_VAL",
    "SEMP_VAL",
    "INT_VAL",
    "DIV_VAL",
    "CAP_VAL",
    "RNT_VAL",
    "FRSE_VAL",
    "DST_SC1",
    "DST_VAL1",
    "DST_SC2",
    "DST_VAL2",
    "DST_SC1_YNG",
    "DST_VAL1_YNG",
    "DST_SC2_YNG",
    "DST_VAL2_YNG",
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
    sample = BaseSample(fraction=fraction, seed=seed)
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

    assert base_sample_count(1_000, 0.05) == 50
    assert base_sample_count(60, 0.25) == 15
    assert base_sample_count(40, 0.05) == 2
    assert base_sample_count(3, 0.05) == 2
    assert base_sample_count(1, 0.05) == 1
    assert base_sample_count(0, 0.05) == 0
    assert base_sample_count(56_284, 0.05) == math.floor(0.05 * 56_284)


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


def test_the_draw_depends_only_on_the_seed_and_the_units(
    two_years, tmp_path: Path
) -> None:
    """Each group of units has its own generator, so a group's draw depends
    on the seed, its years and its units, not on the file's row order or on
    years that share no person with it."""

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

    drawn = _households_by_year(first.person)
    assert _households_by_year(again.person) == drawn
    assert _households_by_year(other_seed.person) != drawn
    assert _households_by_year(alone.person)[2024] == drawn[2024]
    assert _households_by_year(shuffled.person)[2024] == drawn[2024]


def test_a_group_draws_its_units_with_its_own_generator(tmp_path: Path) -> None:
    """The documented rule: numpy.random.default_rng([seed, 1, *years]) chooses
    count of the group's N units, ordered by their first household's H_SEQ,
    without replacement (1 numbers the Census draw)."""

    households = _year_households(501, 60)
    pooled = pool_asec_sources(
        _sampled((_one_year(tmp_path, households),), 0.25, seed=4), anchor_year=2024
    )

    ordered = np.array(sorted(id_ for id_, _size, _weight in households))
    chosen = np.random.default_rng([4, 1, 2024]).choice(60, size=15, replace=False)
    assert _households_by_year(pooled.person)[2024] == set(ordered[chosen].tolist())


def _paired_years(tmp_path: Path, **prior_written) -> tuple[AsecSource, AsecSource]:
    """2023 holds households 101..160; 2024 holds 501..560, of which 501..530
    are 2023's 101..130 again (the same persons, so the same PERIDNUM)."""

    prior_households = _year_households(101, 60)
    current_households = list(reversed(_year_households(501, 60)))
    prior_path = tmp_path / "asec_2023.h5"
    current_path = tmp_path / "asec_2024.h5"
    _write_asec(prior_path, prior_households, **prior_written)
    _write_asec(
        current_path,
        current_households,
        household_keys={
            id_: id_ - 400 for id_, _size, _weight in current_households if id_ <= 530
        },
    )
    return (
        AsecSource(year=2023, path=prior_path),
        AsecSource(year=2024, path=current_path),
    )


def test_households_sharing_a_person_in_adjacent_years_are_drawn_together(
    tmp_path: Path,
) -> None:
    """Anthony's decision (2.7 · 1, question 4, "Draw pairs together (a)"; and
    here, "Okay, let's do A"): a unit is one household, or the two households
    in adjacent pooled years that share a PERIDNUM, so every sampled person
    keeps the previous-year record the prior-year income step reads. Units
    are drawn within groups by the years they cover: here 30 2023-only, 30
    2024-only and 30 pairs, floor(0.25 * 30) = 7 drawn from each."""

    sources = _paired_years(tmp_path)

    for seed in range(4):
        pooled = pool_asec_sources(_sampled(sources, 0.25, seed), anchor_year=2024)
        drawn = _households_by_year(pooled.person)
        paired_2023 = {id_ for id_ in drawn[2023] if id_ <= 130}
        paired_2024 = {id_ - 400 for id_ in drawn[2024] if id_ <= 530}
        assert paired_2023 == paired_2024, seed
        assert len(paired_2023) == 7, seed
        assert len(drawn[2023]) == 14, seed
        assert len(drawn[2024]) == 14, seed
        persons = pooled.person
        current = persons.loc[persons["source_year"] == 2024, "PERIDNUM"]
        prior = set(persons.loc[persons["source_year"] == 2023, "PERIDNUM"])
        linked = [
            peridnum for peridnum in current if str(peridnum)[:20] <= f"{130:020d}"
        ]
        assert linked and set(linked) <= prior, seed


def test_a_kept_households_partner_is_kept_at_its_own_weight(tmp_path: Path) -> None:
    """A unit is kept whole: when the keep rules keep a household, its
    partner in the adjacent year enters at its own weight too."""

    sources = _paired_years(tmp_path, head_amounts={105: {"FRSE_VAL": 900.0}})
    full = pool_asec_sources(sources, anchor_year=2024)
    full_weights = {
        (int(year), int(household)): float(weight)
        for (year, household), weight in full.person.groupby(
            ["source_year", "source_household_id"]
        )[ASEC_PERSON_WEIGHT_COLUMN]
        .first()
        .items()
    }

    for seed in range(4):
        pooled = pool_asec_sources(_sampled(sources, 0.25, seed), anchor_year=2024)
        weights = {
            (int(year), int(household)): float(weight)
            for (year, household), weight in pooled.person.groupby(
                ["source_year", "source_household_id"]
            )[ASEC_PERSON_WEIGHT_COLUMN]
            .first()
            .items()
        }
        for kept in ((2023, 105), (2024, 505)):
            assert kept in weights, (seed, kept)
            assert weights[kept] == pytest.approx(full_weights[kept], rel=1e-12)


def test_a_sample_record_counts_units_by_the_years_they_cover(
    tmp_path: Path,
) -> None:
    sources = _paired_years(tmp_path, head_amounts={105: {"FRSE_VAL": 900.0}})

    pooled = pool_asec_sources(_sampled(sources, 0.25, seed=1), anchor_year=2024)
    full = pool_asec_sources(sources, anchor_year=2024)

    assert "sample" not in full.metadata
    record = pooled.metadata.get("sample")
    assert isinstance(record, dict)
    assert record.get("fraction") == 0.25
    assert record.get("seed") == 1
    assert record.get("groups") == [
        {
            "years": [2023],
            "units": 30,
            "kept_units": 0,
            "eligible_units": 30,
            "drawn_units": 7,
        },
        {
            "years": [2023, 2024],
            "units": 30,
            "kept_units": 1,
            "eligible_units": 29,
            "drawn_units": 7,
        },
        {
            "years": [2024],
            "units": 30,
            "kept_units": 0,
            "eligible_units": 30,
            "drawn_units": 7,
        },
    ]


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


def _repeated_in_the_year(household_id: int, line: int) -> str:
    return f"{min(household_id, 2):020d}{line:02d}"


def _not_22_digits(household_id: int, line: int) -> str:
    return f"{household_id}-{line}"


@pytest.mark.parametrize(
    ("peridnum", "match"),
    [(_repeated_in_the_year, "repeats"), (_not_22_digits, "22-digit")],
)
def test_a_sample_refuses_person_ids_it_cannot_pair(
    tmp_path: Path, peridnum, match
) -> None:
    """Units pair households by their persons' PERIDNUM, so each must be an
    exact 22-digit ID, once in its year."""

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
        BaseSample(fraction=fraction, seed=seed)


def test_a_source_takes_a_sample_or_a_household_limit_not_both(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="max_households"):
        AsecSource(
            year=2024,
            path=tmp_path / "asec_2024.h5",
            max_households=10,
            sample=BaseSample(fraction=0.05),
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
        sample = BaseSample(fraction=0.05, seed=seed)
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


def test_the_keep_rules_are_the_export_samplers_on_seven_census_amounts() -> None:
    """Anthony's decision (2.7 · 1, question 1, answer (b)): the release
    sampler's two rules at its defaults, on Census-reported wages,
    self-employment, interest, dividends, capital gains, rent and farm
    income. Each amount is the raw ASEC column the base build later reads it
    from (``cps_carried``)."""

    assert ASEC_KEEP_AMOUNT_COLUMNS == {
        "wages": "WSAL_VAL",
        "self_employment": "SEMP_VAL",
        "interest": "INT_VAL",
        "dividends": "DIV_VAL",
        "capital_gains": "CAP_VAL",
        "rent": "RNT_VAL",
        "farm": "FRSE_VAL",
    }
    assert BASE_SAMPLE_CERTAINTY_THRESHOLD == 30.0
    assert BASE_SAMPLE_SIZE_CERTAINTY_MULTIPLIER == 2.0


def test_the_keep_rules_read_retirement_distributions_by_account_code(
    tmp_path: Path,
) -> None:
    """Anthony's decision (2.7 · 1, question 4, no objection): retirement
    distributions by account code (DST_SC 1 to 6 in any of the four slots)
    join the keep rules' amounts. About 14 ASEC records carry Keogh
    distributions (code 5), so a draw alone would often miss them all."""

    households = _year_households(501, 60)
    keogh = {
        505: {"DST_SC1": 5, "DST_VAL1": 3_000.0},
        540: {"DST_SC2_YNG": 5, "DST_VAL2_YNG": 1_500.0},
    }
    source = _one_year(tmp_path, households, head_amounts=keogh)
    full_weights = _person_weights(pool_asec_sources([source], anchor_year=2024))

    for seed in range(4):
        sampled = pool_asec_sources(_sampled((source,), 0.25, seed), anchor_year=2024)
        weights = _person_weights(sampled)
        for household in keogh:
            assert household in weights, (seed, household)
            assert weights[household] == pytest.approx(
                full_weights[household], rel=1e-12
            )
        # 2 kept, and min(58, max(2, floor(0.25 * 58))) drawn from the rest.
        assert len(weights) == 2 + 14, seed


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

    for column in ("CAP_VAL", "DST_SC2_YNG"):
        source = _one_year(tmp_path, _year_households(501, 60), without=(column,))

        with pytest.raises(ValueError, match=column):
            pool_asec_sources(_sampled((source,), 0.25), anchor_year=2024)
        assert len(pool_asec_sources([source], anchor_year=2024).person) > 0


# ---------------------------------------------------------------------------
# The PUF donor and ACS rent-donor draws
# ---------------------------------------------------------------------------


#: The amounts the PUF models impute: the tax-detail outputs without the
#: mortgage origination years and the QBI yes-no outputs.
_PUF_IMPUTED_AMOUNTS = tuple(
    column
    for column in (
        *PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
        *PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    )
    if column not in US_QBI_BOOLEAN_OUTPUT_COLUMNS
    and not column.endswith("_origination_year")
)


def _puf_donor(
    returns_per_status: int = 40, amounts: dict[int, dict[str, float]] | None = None
) -> pd.DataFrame:
    """A PUF donor table of four filing statuses, ``returns_per_status`` returns
    each, with unequal weights, every amount 0 unless ``amounts`` gives a
    return one; rows in reverse ``tax_unit_id`` order."""

    rows = []
    tax_unit_id = 1
    for status in (1, 2, 3, 4):
        for position in range(returns_per_status):
            rows.append(
                {
                    "tax_unit_id": tax_unit_id,
                    "filing_status_code": float(status),
                    "puf_predictor_head_age": 30.0 + position,
                    "weight": 50.0 + 7.0 * position + status,
                    **dict.fromkeys(_PUF_IMPUTED_AMOUNTS, 0.0),
                    **(amounts or {}).get(tax_unit_id, {}),
                }
            )
            tax_unit_id += 1
    return pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)


def _weight_by_group(table: pd.DataFrame, group: str, weight: str) -> dict:
    return table.groupby(group)[weight].sum().to_dict()


def test_the_puf_keep_rules_read_the_amounts_the_models_impute() -> None:
    """Anthony's decision (2.7 · 1, question 2, "Sample them too (b)"): the
    keep rules read every amount the PUF models impute, capital gains
    included; the mortgage origination years and the QBI yes-no outputs are
    not amounts."""

    assert PUF_KEEP_AMOUNT_COLUMNS == _PUF_IMPUTED_AMOUNTS
    assert "long_term_capital_gains_before_response" in PUF_KEEP_AMOUNT_COLUMNS
    assert ACS_KEEP_AMOUNT_COLUMNS == ("rent", "real_estate_taxes")


def test_the_puf_donor_draw_keeps_each_filing_statuss_weight() -> None:
    """Returns are drawn within filing status; a return carrying a rare amount
    is kept at its own weight; drawn returns' weights are scaled so each
    filing status keeps its total."""

    farm = {3: {"farm_income": 4_000.0}, 50: {"farm_income": -1_500.0}}
    donor = _puf_donor(amounts=farm)
    whole_weights = donor.set_index("tax_unit_id")["weight"]

    for seed in range(4):
        drawn, record = draw_puf_donor_returns(donor, sample=BaseSample(0.25, seed))
        assert list(drawn.columns) == list(donor.columns), seed
        assert drawn.index.equals(pd.RangeIndex(len(drawn))), seed
        weights = drawn.set_index("tax_unit_id")["weight"]
        for tax_unit_id in farm:
            assert weights.get(tax_unit_id) == pytest.approx(
                whole_weights[tax_unit_id], rel=1e-12
            ), seed
        # One kept and floor(0.25 * 39) drawn in statuses 1 and 2, and
        # floor(0.25 * 40) in statuses 3 and 4.
        assert drawn["filing_status_code"].value_counts().to_dict() == {
            1.0: 10,
            2.0: 10,
            3.0: 10,
            4.0: 10,
        }, seed
        whole_totals = _weight_by_group(donor, "filing_status_code", "weight")
        drawn_totals = _weight_by_group(drawn, "filing_status_code", "weight")
        assert drawn_totals == pytest.approx(whole_totals, rel=1e-12), seed
        assert record.get("fraction") == 0.25
        assert record.get("seed") == seed
        assert record.get("rows") == 160
        assert record.get("certainty_rows") == 2
        assert record.get("drawn_rows") == 38


def test_a_filing_status_draws_its_returns_with_its_own_generator() -> None:
    """numpy.random.default_rng([seed, 2, filing status]) chooses among the
    status's returns not kept, ordered by tax_unit_id (2 numbers the PUF
    draw), so the draw does not depend on the table's row order."""

    donor = _puf_donor()
    drawn, _record = draw_puf_donor_returns(donor, sample=BaseSample(0.25, 7))
    again, _record = draw_puf_donor_returns(
        donor.iloc[::-1].reset_index(drop=True), sample=BaseSample(0.25, 7)
    )

    status_two = np.sort(
        donor.loc[donor["filing_status_code"] == 2.0, "tax_unit_id"].to_numpy()
    )
    chosen = np.random.default_rng([7, 2, 2]).choice(40, size=10, replace=False)
    drawn_status_two = drawn.loc[drawn["filing_status_code"] == 2.0, "tax_unit_id"]
    assert set(drawn_status_two) == set(status_two[chosen].tolist())
    assert set(again["tax_unit_id"]) == set(drawn["tax_unit_id"])


def _acs_rent_donor(heads_per_state: int = 40) -> pd.DataFrame:
    """ACS rent-donor household heads of two states, interleaved, with
    unequal weights; rent and real estate taxes on two heads only."""

    rows = []
    for position in range(heads_per_state):
        for state in ("06", "36"):
            rows.append(
                {
                    "state_code_str": state,
                    "tenure_type": "RENTED",
                    "rent": 0.0,
                    "real_estate_taxes": 0.0,
                    "household_weight": 20.0 + 3.0 * position + int(state),
                }
            )
    donor = pd.DataFrame(rows)
    donor.loc[4, "rent"] = 2_400.0
    donor.loc[9, "real_estate_taxes"] = 9_000.0
    return donor


def test_the_acs_rent_donor_draw_keeps_each_states_weight() -> None:
    """Anthony's decision (2.7 · 1, question 2): ACS rent-donor heads are
    drawn within state, heads carrying a rare rent or real estate tax are kept
    at their own weight, and drawn heads' weights are scaled so each state
    keeps its total."""

    donor = _acs_rent_donor()

    for seed in range(4):
        drawn, record = draw_acs_rent_donor_heads(donor, sample=BaseSample(0.25, seed))
        assert list(drawn.columns) == list(donor.columns), seed
        assert drawn.index.equals(pd.RangeIndex(len(drawn))), seed
        for amount in ("rent", "real_estate_taxes"):
            carrier = donor.loc[donor[amount] > 0.0].iloc[0]
            kept = drawn.loc[drawn[amount] > 0.0]
            assert len(kept) == 1, (seed, amount)
            assert kept["household_weight"].iloc[0] == pytest.approx(
                carrier["household_weight"], rel=1e-12
            )
        # Row 4 is in state 06 and row 9 in state 36: one kept in each, and
        # floor(0.25 * 39) drawn.
        assert drawn["state_code_str"].value_counts().to_dict() == {
            "06": 10,
            "36": 10,
        }, seed
        whole_totals = _weight_by_group(donor, "state_code_str", "household_weight")
        drawn_totals = _weight_by_group(drawn, "state_code_str", "household_weight")
        assert drawn_totals == pytest.approx(whole_totals, rel=1e-12), seed
        assert record.get("rows") == 80
        assert record.get("certainty_rows") == 2


def test_a_state_draws_its_heads_with_its_own_generator() -> None:
    """numpy.random.default_rng([seed, 3, state FIPS code]) chooses among the
    state's heads not kept, in file order (3 numbers the ACS draw; the
    loader gives the heads no identifier)."""

    donor = _acs_rent_donor()
    donor["rent"] = 0.0
    donor["real_estate_taxes"] = 0.0
    donor["head"] = np.arange(len(donor))

    drawn, _record = draw_acs_rent_donor_heads(donor, sample=BaseSample(0.25, 7))

    state_36 = donor.loc[donor["state_code_str"] == "36", "head"].to_numpy()
    chosen = np.random.default_rng([7, 3, 36]).choice(40, size=10, replace=False)
    drawn_36 = drawn.loc[drawn["state_code_str"] == "36", "head"]
    assert set(drawn_36) == set(state_36[chosen].tolist())


@pytest.mark.parametrize(
    ("table", "draw", "column"),
    [
        ("puf", draw_puf_donor_returns, "farm_income"),
        ("puf", draw_puf_donor_returns, "filing_status_code"),
        ("puf", draw_puf_donor_returns, "weight"),
        ("acs", draw_acs_rent_donor_heads, "real_estate_taxes"),
        ("acs", draw_acs_rent_donor_heads, "state_code_str"),
    ],
)
def test_a_donor_draw_needs_its_columns(table: str, draw, column: str) -> None:
    donor = _puf_donor() if table == "puf" else _acs_rent_donor()
    with pytest.raises(ValueError, match=column):
        draw(donor.drop(columns=[column]), sample=BaseSample(0.25, 0))


def _donor_args(tmp_path: Path, **options) -> SimpleNamespace:
    return SimpleNamespace(
        puf_h5=tmp_path / "puf_2024.h5",
        puf_source_year_csv=tmp_path / "puf_2015.csv",
        acs_h5=tmp_path / "acs_2022.h5",
        checkpoint_dir=tmp_path / "checkpoints",
        out=tmp_path / "out",
        target_year=2024,
        seed=0,
        n_estimators=1,
        **options,
    )


def test_the_clone_stage_draws_the_puf_donor_after_its_reconciliation(
    tmp_path: Path, monkeypatch
) -> None:
    """Anthony's decision (2.7 · 1, section "Decision", item 3): the E01000
    reconciliation basis is built on every return; the models train on the
    drawn returns, and the stage records the draw only on a sampled build."""

    builder = _tool("build_us_puf_support_base.py")
    donor = _puf_donor()
    seen: dict[str, pd.DataFrame] = {}
    monkeypatch.setattr(builder, "clone_us_frame_for_puf_support", lambda base: base)
    monkeypatch.setattr(
        builder, "_puf_tax_unit_donor_from_h5", lambda *args, **kwargs: donor.copy()
    )

    def reconciliation_basis(args, table, summary):
        seen["reconciliation"] = table
        return {}

    def chain(expanded, table, qrf_dir, **kwargs):
        seen["models"] = table

    monkeypatch.setattr(
        builder, "_puf_e01000_reconciliation_basis", reconciliation_basis
    )
    monkeypatch.setattr(builder, "initialize_primary_puf_qrf_chain", chain)
    monkeypatch.setattr(builder, "_sha256", lambda path: "0" * 64)

    args = _donor_args(tmp_path, sample_fraction=0.25, sample_seed=3)
    _expanded, metadata = builder._clone_feature_extraction_stage(args, object())
    expected, expected_record = draw_puf_donor_returns(
        donor, sample=BaseSample(0.25, 3)
    )

    assert len(seen["reconciliation"]) == len(donor)
    assert len(seen["models"]) == 40
    assert seen["models"]["tax_unit_id"].tolist() == expected["tax_unit_id"].tolist()
    assert seen["models"]["weight"].tolist() == expected["weight"].tolist()
    assert metadata["puf_donor_rows"] == len(expected)
    assert metadata.get("puf_donor_sample") == expected_record

    _expanded, full = builder._clone_feature_extraction_stage(
        _donor_args(tmp_path), object()
    )
    assert len(seen["models"]) == len(donor)
    assert "puf_donor_sample" not in full


def test_the_capital_gains_step_reads_the_same_drawn_donor(
    tmp_path: Path, monkeypatch
) -> None:
    """A staged build's capital-gains copy step reads the PUF donor again;
    it draws the same returns the models trained on."""

    builder = _tool("build_us_puf_support_base.py")
    donor = _puf_donor()
    seen: dict[str, pd.DataFrame] = {}

    class TransferReachedError(Exception):
        pass

    def transfer(frame, table, **kwargs):
        seen["donor"] = table
        raise TransferReachedError

    monkeypatch.setattr(
        builder, "_puf_tax_unit_donor_from_h5", lambda *args, **kwargs: donor.copy()
    )
    monkeypatch.setattr(builder, "transfer_puf_capital_gains_tail", transfer)

    args = _donor_args(tmp_path, sample_fraction=0.25, sample_seed=3)
    with pytest.raises(TransferReachedError):
        builder._capital_gains_tail_transfer_stage(args, object())
    expected, _record = draw_puf_donor_returns(donor, sample=BaseSample(0.25, 3))

    assert len(seen["donor"]) == 40
    assert seen["donor"]["tax_unit_id"].tolist() == expected["tax_unit_id"].tolist()
    assert seen["donor"]["weight"].tolist() == expected["weight"].tolist()


def test_the_acs_rent_donor_is_drawn_where_it_is_loaded(
    tmp_path: Path, monkeypatch
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    donor = _acs_rent_donor()
    monkeypatch.setattr(builder, "load_acs_2022_rent_donor", lambda path: donor.copy())

    drawn, record = builder._load_acs_rent_donor(
        _donor_args(tmp_path, sample_fraction=0.25, sample_seed=3)
    )
    expected, expected_record = draw_acs_rent_donor_heads(
        donor, sample=BaseSample(0.25, 3)
    )
    whole, no_record = builder._load_acs_rent_donor(_donor_args(tmp_path))

    assert len(drawn) == 20
    pd.testing.assert_frame_equal(drawn, expected)
    assert record == expected_record
    pd.testing.assert_frame_equal(whole, donor)
    assert no_record is None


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
        _base_argv(tmp_path, "--sample-fraction", "0.05", "--sample-seed", "7")
    )
    default_seed = builder._parse_args(
        _base_argv(tmp_path, "--sample-fraction", "0.05")
    )
    full = builder._parse_args(_base_argv(tmp_path))

    assert builder._base_sample(args) == BaseSample(0.05, seed=7)
    assert builder._base_sample(default_seed) == BaseSample(0.05, seed=0)
    assert builder._base_sample(full) is None


def test_the_base_build_refuses_a_sample_it_cannot_draw(tmp_path: Path, capsys) -> None:
    builder = _tool("build_us_puf_support_base.py")
    sampled = ("--sample-fraction", "0.05")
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
        (_base_argv(tmp_path, "--sample-seed", "3"), "--sample-fraction"),
        (_base_argv(tmp_path, "--sample-fraction", "0"), "--sample-fraction"),
        (_base_argv(tmp_path, "--sample-fraction", "1"), "--sample-fraction"),
        (
            _base_argv(tmp_path, "--sample-fraction", "nan"),
            "--sample-fraction",
        ),
        (
            _base_argv(tmp_path, *sampled, "--sample-seed", "-1"),
            "--sample-seed",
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
        _base_argv(tmp_path, "--sample-fraction", "0.05", "--sample-seed", "7")
    )

    _frame, receipt = builder._load_base_frame_from_args(args)

    sample = BaseSample(0.05, seed=7)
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
            "--sample-fraction",
            "0.05",
        )
    )

    sources = builder._pooled_asec_sources_from_args(
        args, support_spine_spec=builder._support_spine_spec_from_args(args)
    )

    assert sorted(source.year for source in sources) == [2023, 2024]
    assert {source.sample for source in sources} == {BaseSample(0.05)}


def test_each_stage_process_gets_the_sample_options(tmp_path: Path) -> None:
    builder = _tool("build_us_puf_support_base.py")
    args = builder._parse_args(
        _base_argv(
            tmp_path,
            "--sample-fraction",
            "0.05",
            "--sample-seed",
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

    assert "--sample-fraction" in command
    assert "--sample-seed" in command
    fraction_at = command.index("--sample-fraction")
    assert command[fraction_at + 1] == "0.05"
    seed_at = command.index("--sample-seed")
    assert command[seed_at + 1] == "7"
    assert "--sample-fraction" not in full_command
    assert "--sample-seed" not in full_command
    # The stage process parses its own arguments back to the same sample.
    assert builder._base_sample(builder._parse_args(command)) == BaseSample(
        0.05, seed=7
    )


def test_a_sampled_builds_checkpoints_never_resume_as_a_full_builds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    monkeypatch.setattr(
        builder, "_builder_code_identity", lambda: {"source_sha256": "builder"}
    )
    full_args = builder._parse_args(_base_argv(tmp_path))
    sampled_args = builder._parse_args(
        _base_argv(tmp_path, "--sample-fraction", "0.05")
    )

    full = builder._stage_run_config(full_args)
    sampled = builder._stage_run_config(sampled_args)

    # A full build's run config, which every existing checkpoint directory
    # locked, is unchanged.
    assert "sample" not in full
    assert sampled.get("sample") == {"fraction": 0.05, "seed": 0}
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
        sample_fraction=0.05,
        sample_seed=None,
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
                ],
                "sample": _POOL_SAMPLE_RECORD,
            },
        },
        "puf_h5": "/inputs/puf_2024.h5",
        "puf_sha256": "p" * 64,
        "puf_source_year_csv": "/inputs/puf_2015.csv",
        "puf_source_year_csv_sha256": "c" * 64,
        "acs_h5": "/inputs/acs_2022.h5",
        "acs_sha256": "a" * 64,
        "puf_donor_sample": dict(_PUF_DONOR_RECORD),
        "acs_rent_donor_sample": dict(_ACS_RENT_DONOR_RECORD),
        "output_h5": str(output_h5),
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "expanded_rows": {"household": 12, "person": 30},
    }


#: The pool's draw record in :func:`_sampled_summary`.
_POOL_SAMPLE_RECORD = {
    "fraction": 0.05,
    "seed": 0,
    "numpy_version": "9.9.9",
    "groups": [
        {
            "years": [2023],
            "units": 40,
            "kept_units": 0,
            "eligible_units": 40,
            "drawn_units": 2,
        },
        {
            "years": [2024],
            "units": 60,
            "kept_units": 1,
            "eligible_units": 59,
            "drawn_units": 3,
        },
    ],
}
#: The PUF donor and ACS rent-donor draw records in :func:`_sampled_summary`.
_PUF_DONOR_RECORD = {
    "fraction": 0.05,
    "seed": 0,
    "rows": 1_000,
    "certainty_rows": 40,
    "eligible_rows": 960,
    "drawn_rows": 48,
}
_ACS_RENT_DONOR_RECORD = {
    "fraction": 0.05,
    "seed": 0,
    "rows": 500,
    "certainty_rows": 5,
    "eligible_rows": 495,
    "drawn_rows": 24,
}


@pytest.mark.parametrize(
    "puf_donor_sample",
    [None, {**_PUF_DONOR_RECORD, "seed": 1}],
    ids=["missing", "another_seed"],
)
def test_a_receipt_needs_the_builds_puf_donor_draw(
    tmp_path: Path, puf_donor_sample
) -> None:
    """A sampled build always draws the PUF donor, with the build's fraction
    and seed; a summary without that draw, or with another, is refused."""

    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")
    summary["puf_donor_sample"] = puf_donor_sample

    with pytest.raises(ValueError, match="PUF donor"):
        builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)


def _sampled_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        out=tmp_path / "out",
        target_year=2024,
        sample_fraction=0.05,
        sample_seed=None,
    )


def test_a_sampled_build_writes_its_receipt_beside_the_base_h5(
    tmp_path: Path,
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")

    builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)

    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / BASE_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text())
    assert BASE_SAMPLE_RECEIPT_FILENAME == "sample_receipt.json"
    assert receipt["kind"] == BASE_SAMPLE_RECEIPT_KIND
    assert receipt["kind"] != _BASE_SAMPLER_KIND
    assert receipt["schema_version"] == BASE_SAMPLE_RECEIPT_SCHEMA_VERSION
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
    assert design["amounts"] == ASEC_KEEP_AMOUNT_COLUMNS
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
    # The three draws (2.7 · 1's decision): the numpy version the generators
    # ran on, the Census units' groups, and the PUF and ACS draws.
    assert design.get("numpy_version") == "9.9.9"
    assert receipt.get("census_groups") == _POOL_SAMPLE_RECORD["groups"]
    without_sample = ("fraction", "seed")
    assert receipt.get("puf_donor") == {
        key: value
        for key, value in _PUF_DONOR_RECORD.items()
        if key not in without_sample
    }
    assert receipt.get("acs_rent_donor") == {
        key: value
        for key, value in _ACS_RENT_DONOR_RECORD.items()
        if key not in without_sample
    }
    assert receipt["selection"].get("puf_donor_returns") == 40 + 48
    assert receipt["selection"].get("acs_rent_donor_heads") == 5 + 24
    puf_design = design.get("puf_donor", {})
    assert puf_design.get("group_column") == "filing_status_code"
    assert puf_design.get("weight_column") == "weight"
    assert puf_design.get("amounts") == list(PUF_KEEP_AMOUNT_COLUMNS)
    acs_design = design.get("acs_rent_donor", {})
    assert acs_design.get("group_column") == "state_code_str"
    assert acs_design.get("weight_column") == "household_weight"
    assert acs_design.get("amounts") == list(ACS_KEEP_AMOUNT_COLUMNS)
    for draw_design in (puf_design, acs_design):
        assert isinstance(draw_design.get("draw_rule"), str), draw_design
    assert receipt["complete"] is True
    # Written from the build alone, so a resumed export writes the same bytes.
    first = receipt_path.read_bytes()
    builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)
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

    builder._reset_base_sample_receipt(_sampled_args(tmp_path), output_h5)

    receipt_path = output_h5.parent / BASE_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text())
    assert receipt["kind"] == BASE_SAMPLE_RECEIPT_KIND
    assert receipt["complete"] is False
    assert receipt["output"]["path"] == str(output_h5)
    assert receipt["output"]["sha256"] is None
    assert receipt["design"]["fraction"] == 0.05


def test_a_full_build_removes_an_earlier_sampled_builds_receipt(
    tmp_path: Path,
) -> None:
    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")
    builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)
    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / BASE_SAMPLE_RECEIPT_FILENAME
    assert receipt_path.is_file()
    full_args = SimpleNamespace(
        out=tmp_path / "out",
        target_year=2024,
        sample_fraction=None,
        sample_seed=None,
    )

    # Before its H5 is written, a full build leaves the earlier receipt: the
    # earlier sampled H5 is still there until the new one replaces it.
    builder._reset_base_sample_receipt(full_args, output_h5)
    assert receipt_path.is_file()

    # Once its H5 and summary are written, the receipt goes, and a full
    # build writes none.
    builder._write_base_sample_receipt(full_args, summary)
    assert not receipt_path.exists()
    # Another tool's receipt, or one naming another H5, is left alone.
    for kept in (
        {"kind": _BASE_SAMPLER_KIND, "output": {"path": str(output_h5)}},
        {
            "kind": BASE_SAMPLE_RECEIPT_KIND,
            "output": {"path": str(output_h5.parent / "other.h5")},
        },
    ):
        receipt_path.write_text(json.dumps(kept))
        builder._write_base_sample_receipt(full_args, summary)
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
    builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)
    receipt_path = tmp_path / "out" / BASE_SAMPLE_RECEIPT_FILENAME
    before = receipt_path.read_bytes()
    later_year = SimpleNamespace(
        out=tmp_path / "out",
        target_year=2025,
        sample_fraction=0.05,
        sample_seed=None,
    )
    later_h5 = tmp_path / "out" / "base_populace_us_2025_puf_support.h5"

    with pytest.raises(ValueError, match="another --out"):
        builder._reset_base_sample_receipt(later_year, later_h5)
    assert receipt_path.read_bytes() == before

    # The parser refuses such an --out before the build starts.
    other = tmp_path / "out" / "base_sampler_sample.h5"
    other.write_bytes(b"base sampler's sample")
    receipt_path.write_text(
        json.dumps({"kind": _BASE_SAMPLER_KIND, "output": {"path": str(other)}})
    )
    message = _error_message(
        _parse_refusal(
            builder, _base_argv(tmp_path, "--sample-fraction", "0.05"), capsys
        )
    )
    assert str(receipt_path) in message

    # A receipt naming a file no longer there holds nothing.
    other.unlink()
    builder._reset_base_sample_receipt(later_year, later_h5)
    assert json.loads(receipt_path.read_text())["output"]["path"] == str(later_h5)


def _full_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        out=tmp_path / "out",
        target_year=2024,
        checkpoint_dir=tmp_path / "checkpoints",
        sample_fraction=None,
        sample_seed=None,
    )


def test_a_full_export_that_fails_to_write_keeps_the_earlier_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dataset writer can refuse before it replaces the old H5; the
    earlier sampled H5 must then still be marked as a sample."""

    builder = _tool("build_us_puf_support_base.py")
    summary = _sampled_summary(tmp_path, b"sampled base")
    builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)
    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / BASE_SAMPLE_RECEIPT_FILENAME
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
    builder._reset_base_sample_receipt(_sampled_args(tmp_path), output_h5)
    receipt_path = out / BASE_SAMPLE_RECEIPT_FILENAME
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
    builder._write_base_sample_receipt(_sampled_args(tmp_path), summary)
    output_h5 = Path(str(summary["output_h5"]))
    receipt_path = output_h5.parent / BASE_SAMPLE_RECEIPT_FILENAME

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
    builder._reset_base_sample_receipt(_sampled_args(tmp_path), output_h5)
    assert release._base_sample_receipt_beside(output_h5) == receipt_path
