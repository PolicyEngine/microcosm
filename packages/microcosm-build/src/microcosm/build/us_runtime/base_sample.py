"""A seeded sample of the base build's Census households and donor tables.

Tracker task 2.7 · 3. The 5% national run builds its own base from the raw
inputs on a sample, so the whole build, the base included, runs on part of
the population. ``tools/build_us_puf_support_base.py --sample-fraction F
[--sample-seed S]`` passes a :class:`BaseSample` to every pooled ASEC year
(``asec_pool.AsecSource.sample``), and the pool draws the years' household
units with :func:`draw_asec_household_units` once every year is prepared:

- **When.** After each year's Census person columns are restored from its
  complete Census person file (``restore_asec_census_person_columns``), which
  matches every person of the file by exact ``PERIDNUM``, and after the
  relationship recode, and before the years are combined.
- **Unit** (:data:`UNIT_RULE`; tracker task 2.7 · 1's decision, question 4,
  "Draw pairs together (a)", and Anthony's "Okay, let's do A" in this task).
  One household (``H_SEQ``), or the households of adjacent pooled years
  linked by a shared ``PERIDNUM``. The Census interviews a housing unit in
  March in at most two consecutive years, so a unit is one household or a
  pair (38,459 pairs and 91,934 single households in the 19 October base).
  The prior-year income step finds a person's previous-year record by
  ``PERIDNUM`` in the previous pooled year (``prior_year_income``), so every
  sampled person keeps the record a full build would find.
- **Kept whatever the draw** (2.7 · 1's decision, questions 1 and 4). The
  export sampler's two rules, which the base sampler also applies
  (``tools/sample_us_export_households.py``, at its defaults), applied
  within each year to each Census-reported amount of
  :data:`ASEC_KEEP_AMOUNT_COLUMNS` and to retirement distributions by
  account code (:data:`ASEC_KEEP_RETIREMENT_ACCOUNT_CODES`):
  :data:`CERTAINTY_RULE` keeps every household holding an amount too few
  households hold for a draw to catch, and :data:`SIZE_CERTAINTY_RULE`
  every household holding a large share of an amount's weighted total. A
  kept household's whole unit is kept, each household at its own weight.
  The base build later ranks tax units by these amounts to give them PUF
  tax detail, so the largest Census-reported amounts are the ones a draw
  must not miss; Keogh distributions sit on about 14 records.
- **Groups and count.** Units are drawn within groups by the pooled years
  they cover (:data:`GROUP_RULE`), :data:`NONCERTAINTY_COUNT_RULE` of each
  group's units not kept, so each year keeps about the fraction of its
  households.
- **Draw.** :data:`DRAW_RULE`: one numpy generator per group, from the seed,
  the Census draw's number and the group's years, so a group's draw depends
  only on the seed and its units.
- **Weights.** :data:`WEIGHT_RULE`: every drawn household's ``HSUP_WGT`` is
  multiplied by one factor per year, so the drawn households carry the
  weighted person count (each person at its household's weight) of the
  year's households not kept, and the year's equals the whole file's. The
  pool then scales each year to the anchor year's weighted person count
  times the year's share, so with this factor every year's scale, and the
  pooled population, equal the full build's.
- **PUF donor returns and ACS rent-donor household heads** (2.7 · 1's
  decision, question 2, "Sample them too (b)"). The base build draws the PUF
  donor table with :func:`draw_puf_donor_returns` once the E01000
  reconciliation basis has read every return, and the ACS 2022 rent donor
  with :func:`draw_acs_rent_donor_heads` where it loads it, by
  :data:`TABLE_DRAW_RULE`: each row a unit, the keep rules over the whole
  table (:data:`PUF_KEEP_AMOUNT_COLUMNS`, :data:`ACS_KEEP_AMOUNT_COLUMNS`),
  the rest drawn within filing status or state, and drawn rows' weights
  scaled so each group keeps its total. The models and the capital-gains
  copy step read the same drawn returns. The lookup files and the release's
  own donor files stay whole.
- **Generators.** Each draw has its own number in its generators' seeds (1
  Census, 2 PUF, 3 ACS), so a change to one file's draw leaves the others'
  selections unchanged.

The base build records the Census draw in the pool metadata (``sample``,
with each group's counts, and each year's ``sample`` record), the donor
draws in its summary (``puf_donor_sample``, ``acs_rent_donor_sample``), its
resource plan (``sample``), its run config (so a sampled build's checkpoints
never resume as a full build's) and the receipt it writes beside the base H5
as
:data:`BASE_SAMPLE_RECEIPT_FILENAME` (:func:`base_sample_receipt`). The
receipt has its own ``kind``, since it names the raw inputs where the base
sampler's receipt names a full base, and keeps the base sampler's paths for
the fields the release reads: ``design.fraction``, ``design.seed``,
``selection.households`` (base households in the H5),
``selection.source_households`` (Census households in the sample, kept and
drawn), ``output.path`` and ``output.sha256``. It has no ``source.sha256``,
which the base sampler's receipt gives for the full base it sampled, since
no full base exists here. Where the two receipts record the same thing,
such as the kept (``certainty``) households and the rules, they use the
same names.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.artifact_files import materialize_bytes
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
)
from microcosm.build.us_runtime.qbi_inputs import US_QBI_BOOLEAN_OUTPUT_COLUMNS

__all__ = [
    "ASEC_KEEP_AMOUNT_COLUMNS",
    "ASEC_KEEP_RETIREMENT_ACCOUNT_CODES",
    "ACS_KEEP_AMOUNT_COLUMNS",
    "ACS_RENT_DONOR_DRAW",
    "PUF_DONOR_DRAW",
    "PUF_KEEP_AMOUNT_COLUMNS",
    "TABLE_DRAW_RULE",
    "BASE_SAMPLE_CERTAINTY_THRESHOLD",
    "BASE_SAMPLE_RECEIPT_FILENAME",
    "BASE_SAMPLE_RECEIPT_KIND",
    "BASE_SAMPLE_RECEIPT_SCHEMA_VERSION",
    "BASE_SAMPLE_SIZE_CERTAINTY_MULTIPLIER",
    "BASE_SAMPLE_TOOL",
    "BaseSample",
    "base_sample_count",
    "base_sample_receipt",
    "draw_acs_rent_donor_heads",
    "draw_asec_household_units",
    "draw_puf_donor_returns",
    "pending_base_sample_receipt",
    "read_base_sample_receipt_beside",
    "write_base_sample_receipt",
]

#: The receipt the base build writes beside a base H5 built on a sample.
BASE_SAMPLE_RECEIPT_KIND = "us_base_build_sample"
#: Raise with any change to the draw, the weights or the receipt layout.
BASE_SAMPLE_RECEIPT_SCHEMA_VERSION = 1
#: The release looks for a base sample's receipt under this name beside the
#: base H5 (``_base_sample_receipt_beside``), as for the base sampler's.
BASE_SAMPLE_RECEIPT_FILENAME = "sample_receipt.json"
BASE_SAMPLE_TOOL = "tools/build_us_puf_support_base.py"
#: The Census-reported amounts the keep rules read, by the raw ASEC person
#: column the base build later reads each from (``cps_carried``). The base
#: splits dividends and capital gains and takes a fixed share of interest,
#: each by a constant fraction, so the households kept are the same.
ASEC_KEEP_AMOUNT_COLUMNS: dict[str, str] = {
    "wages": "WSAL_VAL",
    "self_employment": "SEMP_VAL",
    "interest": "INT_VAL",
    "dividends": "DIV_VAL",
    "capital_gains": "CAP_VAL",
    "rent": "RNT_VAL",
    "farm": "FRSE_VAL",
}
#: The export sampler's defaults (``DEFAULT_CERTAINTY_THRESHOLD`` and
#: ``DEFAULT_SIZE_CERTAINTY_MULTIPLIER`` in tools/sample_us_export_households.py).
BASE_SAMPLE_CERTAINTY_THRESHOLD = 30.0
BASE_SAMPLE_SIZE_CERTAINTY_MULTIPLIER = 2.0

#: Retirement distributions the keep rules read, by the account code the
#: base build reads each from (``retirement_distributions``): a person's
#: amount for a code is the sum of the ``DST_VAL`` slots whose ``DST_SC`` is
#: that code.
ASEC_KEEP_RETIREMENT_ACCOUNT_CODES: dict[str, int] = {
    "taxable_401k_distributions": 1,
    "taxable_403b_distributions": 2,
    "tax_exempt_ira_distributions": 3,
    "taxable_ira_distributions": 4,
    "keogh_distributions": 5,
    "taxable_sep_distributions": 6,
}
#: The four retirement-distribution slots of a Census person record.
_RETIREMENT_DISTRIBUTION_SLOTS = (
    ("DST_SC1", "DST_VAL1"),
    ("DST_SC2", "DST_VAL2"),
    ("DST_SC1_YNG", "DST_VAL1_YNG"),
    ("DST_SC2_YNG", "DST_VAL2_YNG"),
)
#: Each draw's number in its generators' seeds (``numpy.random.default_rng
#: ([seed, number, ...])``), so one draw's selection never moves another's.
_CENSUS_DRAW_NUMBER = 1

UNIT_RULE = (
    "the Census draw's unit is one household (H_SEQ) of a pooled ASEC year, "
    "or the households of adjacent pooled years linked by a person's "
    "PERIDNUM (a housing unit is in the March sample in at most two "
    "consecutive years, so almost always a pair); a unit enters with every "
    "household and person in it"
)
GROUP_RULE = (
    "Census units are drawn within groups by the pooled years they cover, "
    "once every year's Census person columns are restored from its complete "
    "Census person file and the relationship recode has run"
)
CERTAINTY_RULE = (
    "within a year, an amount's carriers are the households in which a person "
    "has a nonzero value of it (missing counts as 0); every carrier of an "
    "amount with 0 < fraction * carriers < certainty_threshold is a certainty "
    "household; a certainty household's whole unit is kept"
)
SIZE_CERTAINTY_RULE = (
    "within a year, a household's mass in an amount is its HSUP_WGT times the "
    "sum of its persons' absolute values of it; amount by amount, every "
    "carrier with mass >= size_certainty_multiplier * residual mass / "
    "max(fraction * residual carriers, 1) is a certainty household, repeated "
    "on the rest until none qualifies"
)
NONCERTAINTY_COUNT_RULE = (
    "min(N, max(2, floor(fraction * N))) of a group's N units not kept (N when N < 2)"
)
DRAW_RULE = (
    "numpy.random.default_rng([seed, 1, *the group's years]).choice(N, count, "
    "replace=False) picks among the group's N units not kept, ordered by "
    "their first household's (year, H_SEQ); a group that takes every such "
    "unit consumes no draws"
)
#: The PUF donor table's amounts the keep rules read: every amount the PUF
#: models impute (``puf_support``'s tax-detail outputs), capital gains
#: included, without the mortgage origination years and the QBI yes-no
#: outputs, which are not amounts.
PUF_KEEP_AMOUNT_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in (
        *PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
        *PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    )
    if column not in US_QBI_BOOLEAN_OUTPUT_COLUMNS
    and column
    not in (
        "first_home_mortgage_origination_year",
        "second_home_mortgage_origination_year",
    )
)
#: The ACS 2022 rent donor's amounts the keep rules read.
ACS_KEEP_AMOUNT_COLUMNS: tuple[str, ...] = ("rent", "real_estate_taxes")

TABLE_DRAW_RULE = (
    "the keep rules over the whole table, each row its own unit; then, in "
    "each group, min(N, max(2, floor(fraction * N))) of the group's N rows not "
    "kept, chosen by numpy.random.default_rng([seed, draw number, group]) "
    "without replacement among them in the order column's order (file order "
    "without one); kept rows keep their weight, and drawn rows' weights are "
    "multiplied by (group weight - kept weight) / drawn weight, so each group "
    "keeps its total"
)


@dataclass(frozen=True)
class _TableDraw:
    """How one donor table is drawn (:data:`TABLE_DRAW_RULE`)."""

    label: str
    #: The draw's number in its generators' seeds.
    number: int
    group_column: str
    weight_column: str
    amount_columns: tuple[str, ...]
    #: The column ordering a group's rows; ``None`` for file order.
    order_column: str | None

    def design(self) -> dict[str, object]:
        return {
            "unit": "row",
            "draw_number": self.number,
            "group_column": self.group_column,
            "weight_column": self.weight_column,
            "order_column": self.order_column,
            "amounts": list(self.amount_columns),
            "draw_rule": TABLE_DRAW_RULE,
        }


#: The PUF donor draw: one return per row, groups by filing status, returns
#: in ``tax_unit_id`` order.
PUF_DONOR_DRAW = _TableDraw(
    label="PUF donor table",
    number=2,
    group_column="filing_status_code",
    weight_column="weight",
    amount_columns=PUF_KEEP_AMOUNT_COLUMNS,
    order_column="tax_unit_id",
)
#: The ACS rent-donor draw: one household head per row, groups by state
#: FIPS code; the loader gives the heads no identifier, so file order.
ACS_RENT_DONOR_DRAW = _TableDraw(
    label="ACS 2022 rent donor",
    number=3,
    group_column="state_code_str",
    weight_column="household_weight",
    amount_columns=ACS_KEEP_AMOUNT_COLUMNS,
    order_column=None,
)

WEIGHT_RULE = (
    "kept households keep their HSUP_WGT; every drawn household's HSUP_WGT is "
    "multiplied by E / e per year, E the weighted person count of the year's "
    "households not kept and e the drawn households' (each person at its "
    "household's HSUP_WGT), so the year's weighted person count equals the "
    "whole file's"
)


def _ids_sha256(ids: Iterable[int]) -> str:
    """The base sampler's digest of a list of IDs."""

    return hashlib.sha256(
        json.dumps([int(value) for value in ids], separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class BaseSample:
    """The base build's seeded sample: its Census households, PUF donor
    returns and ACS rent-donor household heads.

    Attributes:
        fraction: The fraction of each draw's units to draw, above 0 and
            below 1.
        seed: The draw's seed, a non-negative integer, separate from the
            base build's ``--seed`` so the sample can change without changing
            the models' random numbers.
    """

    fraction: float
    seed: int = 0

    def __post_init__(self) -> None:
        fraction = self.fraction
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, int | float)
            or not math.isfinite(float(fraction))
            or not 0.0 < float(fraction) < 1.0
        ):
            raise ValueError(
                "A base sample's fraction is a number above 0 and "
                f"below 1, not {fraction!r}."
            )
        seed = self.seed
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int | np.integer)
            or int(seed) < 0
        ):
            raise ValueError(
                f"A base sample's seed is a non-negative integer, not {seed!r}."
            )
        object.__setattr__(self, "fraction", float(fraction))
        object.__setattr__(self, "seed", int(seed))

    def record(self) -> dict[str, object]:
        return {"fraction": self.fraction, "seed": self.seed}


def base_sample_count(households: int, fraction: float) -> int:
    """How many of a year's non-certainty ``households`` the draw takes
    (:data:`NONCERTAINTY_COUNT_RULE`)."""

    if households < 2:
        return int(households)
    return min(households, max(2, math.floor(fraction * households)))


def _size_certainty(mass: np.ndarray, fraction: float) -> np.ndarray:
    """Households :data:`SIZE_CERTAINTY_RULE` keeps for one amount."""

    residual = mass > 0.0
    certain = np.zeros(len(mass), dtype=bool)
    while residual.any():
        expected = fraction * int(residual.sum())
        cutoff = (
            BASE_SAMPLE_SIZE_CERTAINTY_MULTIPLIER
            * float(mass[residual].sum())
            / max(expected, 1.0)
        )
        large = residual & (mass >= cutoff)
        if not large.any():
            break
        certain |= large
        residual &= ~large
    return certain


def _kept_by_rules(
    held: Mapping[str, tuple[str, np.ndarray]],
    *,
    weights: np.ndarray,
    fraction: float,
) -> tuple[np.ndarray, dict[str, dict[str, object]]]:
    """The records :data:`CERTAINTY_RULE` and :data:`SIZE_CERTAINTY_RULE`
    keep, and a record per amount.

    ``held`` gives, by amount name, its source description and each record's
    absolute amount; ``weights`` the records' weights.
    """

    certain = np.zeros(len(weights), dtype=bool)
    amounts: dict[str, dict[str, object]] = {}
    for name, (source, values) in held.items():
        carriers = values > 0.0
        carrier_count = int(carriers.sum())
        expected = fraction * carrier_count
        rare = bool(carrier_count > 0 and expected < BASE_SAMPLE_CERTAINTY_THRESHOLD)
        by_size = _size_certainty(values * weights, fraction)
        kept = by_size | carriers if rare else by_size
        certain |= kept
        amounts[name] = {
            "column": source,
            "carriers": carrier_count,
            "expected_drawn_carriers": expected,
            "rare": rare,
            "size_certainty_households": int(by_size.sum()),
            "certainty_households": int(kept.sum()),
        }
    return certain, amounts


def _numeric(person: pd.DataFrame, column: str) -> np.ndarray:
    return (
        pd.to_numeric(person[column], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _certainty_households(
    person: pd.DataFrame,
    *,
    positions: np.ndarray,
    weights: np.ndarray,
    fraction: float,
    year: int,
) -> tuple[np.ndarray, dict[str, dict[str, object]]]:
    """The year's certainty households, and a record per amount.

    ``positions`` gives each person's household position in the sorted
    household IDs and ``weights`` those households' ``HSUP_WGT``. Refuses a
    person table without one of the amount or retirement-distribution
    columns, since the rules could not then see that amount's carriers.
    """

    needed = [
        *ASEC_KEEP_AMOUNT_COLUMNS.values(),
        *(column for slot in _RETIREMENT_DISTRIBUTION_SLOTS for column in slot),
    ]
    missing = [column for column in needed if column not in person.columns]
    if missing:
        raise ValueError(
            f"ASEC {year}'s person table lacks the Census-reported amount "
            f"column(s) {missing}: a sample keeps every household the export "
            "sampler's rules keep on those amounts, and could not see their "
            "carriers."
        )

    def by_household(values: np.ndarray) -> np.ndarray:
        held = np.zeros(len(weights), dtype=np.float64)
        np.add.at(held, positions, np.abs(values))
        return held

    held: dict[str, tuple[str, np.ndarray]] = {
        name: (column, by_household(_numeric(person, column)))
        for name, column in ASEC_KEEP_AMOUNT_COLUMNS.items()
    }
    slots = [
        (_numeric(person, code_column), _numeric(person, amount_column))
        for code_column, amount_column in _RETIREMENT_DISTRIBUTION_SLOTS
    ]
    for name, code in ASEC_KEEP_RETIREMENT_ACCOUNT_CODES.items():
        amount = np.zeros(len(person), dtype=np.float64)
        for codes, values in slots:
            amount += np.where(codes == code, values, 0.0)
        held[name] = (f"DST_VAL where DST_SC == {code}", by_household(amount))
    return _kept_by_rules(held, weights=weights, fraction=fraction)


def _exact_person_ids(person: pd.DataFrame, *, year: int) -> pd.Series:
    """The year's PERIDNUM as exact 22-digit strings, one per person.

    Bytes are decoded, as the SPM role step reads them. Refuses a person
    table without ``PERIDNUM``, an ID that is not an exact 22-digit string,
    and an ID repeated in the year, since units pair households by them.
    """

    if "PERIDNUM" not in person:
        raise ValueError(
            f"ASEC {year} person table has no PERIDNUM: a sample pairs "
            "households of adjacent years by their persons' PERIDNUM."
        )
    decoded = (
        person["PERIDNUM"]
        .map(lambda value: value.decode("ascii") if isinstance(value, bytes) else value)
        .reset_index(drop=True)
    )
    exact = decoded.map(
        lambda value: (
            isinstance(value, str)
            and len(value) == 22
            and value.isascii()
            and value.isdigit()
        )
    ).to_numpy(dtype=bool)
    if not exact.all():
        examples = decoded[~exact].head().tolist()
        raise ValueError(
            f"ASEC {year} PERIDNUM must be exact 22-digit strings for a sample, "
            f"which pairs households by them; {int((~exact).sum())} are not, "
            f"e.g. {examples}."
        )
    repeated = decoded.duplicated(keep=False)
    if repeated.any():
        examples = sorted(set(decoded[repeated].tolist()))[:5]
        raise ValueError(
            f"ASEC {year} person table repeats PERIDNUM {examples}: a sample "
            "pairs households by each person's PERIDNUM, which must name one "
            "person in a year."
        )
    return decoded


class _Units:
    """Households linked into units across the pooled years (union-find)."""

    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)

    def root(self, node: int) -> int:
        parent = self.parent
        top = node
        while parent[top] != top:
            top = int(parent[top])
        while parent[node] != top:
            parent[node], node = top, int(parent[node])
        return top

    def link(self, first: int, second: int) -> None:
        first_root, second_root = self.root(first), self.root(second)
        if first_root != second_root:
            self.parent[max(first_root, second_root)] = min(first_root, second_root)


def draw_asec_household_units(
    years: Sequence[tuple[int, pd.DataFrame, pd.DataFrame]],
    *,
    sample: BaseSample,
    weight_scale: float,
) -> tuple[
    list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]],
    dict[str, Any],
]:
    """The pooled years' sampled households, their persons, and the records.

    ``years`` holds each pooled year's ``(year, household, person)`` whole
    tables, after the Census person columns are restored. Returns, per year
    in the order given: the kept households at their own ``HSUP_WGT`` and the
    drawn households with ``HSUP_WGT`` scaled by :data:`WEIGHT_RULE`'s factor,
    in file order; their persons in file order; each of those persons' row
    position in the whole person table, which the pool keeps as
    ``source_row_id`` (the SPM role step compares it with the person's row in
    the full Census person file); and the year's record. Then the pool's
    record: the fraction, seed, numpy version and each group's unit counts.
    Weighted person counts in the records are in the pool's units
    (``HSUP_WGT`` times ``weight_scale``).

    Refuses a household table that repeats an ``H_SEQ``, a person whose
    household is not in it, a person table without an amount column or
    without exact ``PERIDNUM`` (:func:`_exact_person_ids`), and a year whose
    drawn households weigh 0 while its households not kept do not.
    """

    entries: list[dict[str, Any]] = []
    offset = 0
    for year, household, person in years:
        household_ids = household["H_SEQ"]
        if household_ids.duplicated().any():
            repeated = household_ids[household_ids.duplicated()].head().tolist()
            raise ValueError(
                f"ASEC {year} household table repeats H_SEQ value(s) {repeated}: "
                "a sample draws each household once."
            )
        orphaned = ~person["PH_SEQ"].isin(household_ids)
        if orphaned.any():
            missing = person.loc[orphaned, "PH_SEQ"].head().tolist()
            raise ValueError(
                "ASEC person rows reference household ids missing from "
                f"household: {missing}."
            )
        person_ids = _exact_person_ids(person, year=year)
        weights = (
            pd.to_numeric(household["HSUP_WGT"], errors="coerce")
            .fillna(0.0)
            .astype(float)
        )
        weight_by_id = pd.Series(weights.to_numpy(), index=household_ids.to_numpy())
        # Work in household-ID order, so nothing depends on the file's row order.
        sorted_ids = np.sort(household_ids.to_numpy())
        positions = pd.Index(sorted_ids).get_indexer(person["PH_SEQ"].to_numpy())
        rule_kept, amounts = _certainty_households(
            person,
            positions=positions,
            weights=weight_by_id.reindex(sorted_ids).to_numpy(dtype=np.float64),
            fraction=sample.fraction,
            year=year,
        )
        entries.append(
            {
                "year": int(year),
                "household": household,
                "person": person,
                "person_ids": person_ids,
                "weights": weights,
                "person_weights": person["PH_SEQ"]
                .map(weight_by_id)
                .astype(float)
                .to_numpy(),
                "sorted_ids": sorted_ids,
                "positions": positions,
                "rule_kept": rule_kept,
                "amounts": amounts,
                "offset": offset,
            }
        )
        offset += len(sorted_ids)

    # Link each household to the households of the next pooled year that
    # hold one of its persons.
    units = _Units(offset)
    by_year = {entry["year"]: entry for entry in entries}
    for entry in entries:
        later = by_year.get(entry["year"] + 1)
        if later is None:
            continue
        links = pd.DataFrame(
            {
                "PERIDNUM": entry["person_ids"].to_numpy(),
                "earlier": entry["offset"] + entry["positions"],
            }
        ).merge(
            pd.DataFrame(
                {
                    "PERIDNUM": later["person_ids"].to_numpy(),
                    "later": later["offset"] + later["positions"],
                }
            ),
            on="PERIDNUM",
        )
        for earlier, following in zip(
            links["earlier"].to_numpy(), links["later"].to_numpy(), strict=True
        ):
            units.link(int(earlier), int(following))

    nodes = pd.DataFrame(
        {
            "year": np.concatenate(
                [np.full(len(entry["sorted_ids"]), entry["year"]) for entry in entries]
            ),
            "H_SEQ": np.concatenate([entry["sorted_ids"] for entry in entries]),
            "rule_kept": np.concatenate([entry["rule_kept"] for entry in entries]),
        }
    )
    nodes["unit"] = [units.root(node) for node in range(offset)]
    pooled_years = sorted(by_year)
    for year in pooled_years:
        nodes[f"in_{year}"] = nodes["year"] == year
    grouped = nodes.sort_values(["year", "H_SEQ"]).groupby("unit", sort=False)
    unit_table = grouped.agg(
        first_year=("year", "first"),
        first_h_seq=("H_SEQ", "first"),
        kept=("rule_kept", "any"),
        **{f"in_{year}": (f"in_{year}", "any") for year in pooled_years},
    )
    unit_years = pd.Series(
        [
            tuple(year for year in pooled_years if row[f"in_{year}"])
            for row in unit_table.to_dict("records")
        ],
        index=unit_table.index,
        dtype=object,
    )
    unit_table = unit_table.loc[
        unit_table.sort_values(["first_year", "first_h_seq"]).index
    ]
    unit_years = unit_years.reindex(unit_table.index)
    drawn_units: set[int] = set()
    groups: list[dict[str, Any]] = []
    for group_years in sorted(set(unit_years)):
        members = unit_table[
            unit_years.map(lambda years, wanted=group_years: years == wanted)
        ]
        eligible = members.index[~members["kept"].to_numpy(dtype=bool)].to_numpy()
        count = base_sample_count(len(eligible), sample.fraction)
        if count == len(eligible):
            chosen = eligible
        else:
            generator = np.random.default_rng(
                [sample.seed, _CENSUS_DRAW_NUMBER, *group_years]
            )
            chosen = eligible[
                generator.choice(len(eligible), size=count, replace=False)
            ]
        drawn_units.update(int(unit) for unit in chosen)
        groups.append(
            {
                "years": list(group_years),
                "units": int(len(members)),
                "kept_units": int(members["kept"].sum()),
                "eligible_units": int(len(eligible)),
                "drawn_units": int(count),
            }
        )
    kept_units = set(unit_table.index[unit_table["kept"].to_numpy(dtype=bool)])
    node_kept = nodes["unit"].isin(kept_units).to_numpy()
    node_drawn = nodes["unit"].isin(drawn_units).to_numpy()

    results: list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]] = []
    for entry in entries:
        year = entry["year"]
        span = slice(entry["offset"], entry["offset"] + len(entry["sorted_ids"]))
        kept = node_kept[span]
        drawn = node_drawn[span]
        certainty_ids = entry["sorted_ids"][kept]
        drawn_ids = entry["sorted_ids"][drawn]
        person = entry["person"]
        household = entry["household"]
        household_ids = household["H_SEQ"]
        person_weights = entry["person_weights"]
        certain_persons = person["PH_SEQ"].isin(certainty_ids).to_numpy()
        drawn_persons = person["PH_SEQ"].isin(drawn_ids).to_numpy()
        whole_weight = float(person_weights.sum())
        certainty_weight = float(person_weights[certain_persons].sum())
        eligible_weight = float(person_weights[~certain_persons].sum())
        drawn_weight = float(person_weights[drawn_persons].sum())
        if eligible_weight > 0.0 and drawn_weight <= 0.0:
            raise ValueError(
                f"ASEC {year}'s {len(drawn_ids)} drawn household(s) weigh 0 "
                f"against {eligible_weight * weight_scale:,.3f} weighted persons "
                "in the households not kept whatever the draw, so their weights "
                "cannot be scaled up to them. Raise the fraction or change the "
                "seed."
            )
        factor = eligible_weight / drawn_weight if eligible_weight > 0.0 else 1.0
        weights = entry["weights"].to_numpy()
        kept_households = household_ids.isin(certainty_ids).to_numpy()
        drawn_households = household_ids.isin(drawn_ids).to_numpy()
        sampled = kept_households | drawn_households
        sampled_household = household.loc[sampled].copy()
        sampled_household["HSUP_WGT"] = np.where(
            drawn_households[sampled], weights[sampled] * factor, weights[sampled]
        )
        sampled_persons = certain_persons | drawn_persons
        sampled_person = person.loc[sampled_persons].copy()
        record: dict[str, Any] = {
            **sample.record(),
            "households": int(len(entry["sorted_ids"])),
            "persons": int(len(person)),
            "weighted_persons": whole_weight * weight_scale,
            "certainty_households": int(len(certainty_ids)),
            "rule_certainty_households": int(entry["rule_kept"].sum()),
            "partner_certainty_households": int((kept & ~entry["rule_kept"]).sum()),
            "certainty_persons": int(certain_persons.sum()),
            "certainty_weighted_persons": certainty_weight * weight_scale,
            "certainty_household_ids_sha256": _ids_sha256(certainty_ids),
            "eligible_households": int(len(entry["sorted_ids"]) - len(certainty_ids)),
            "eligible_weighted_persons": eligible_weight * weight_scale,
            "drawn_households": int(len(drawn_ids)),
            "drawn_persons": int(drawn_persons.sum()),
            "drawn_weighted_persons": drawn_weight * weight_scale,
            "weight_factor": factor,
            "drawn_household_ids_sha256": _ids_sha256(drawn_ids),
            "amounts": entry["amounts"],
        }
        person_rows = np.flatnonzero(sampled_persons).astype(np.int64)
        results.append((sampled_household, sampled_person, person_rows, record))
    pool_record: dict[str, Any] = {
        **sample.record(),
        "numpy_version": np.__version__,
        "groups": groups,
    }
    return results, pool_record


def _draw_table(
    table: pd.DataFrame,
    *,
    sample: BaseSample,
    draw: _TableDraw,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``table``'s kept and drawn rows, and the draw's record.

    :data:`TABLE_DRAW_RULE`: the keep rules over the whole table, then, in
    each group, :data:`NONCERTAINTY_COUNT_RULE` of the rows not kept, chosen
    by ``numpy.random.default_rng([seed, draw.number, group number])`` among
    them in ``draw.order_column`` order (row order without one), and the
    drawn rows' weights scaled so the group keeps its total. Returns the rows
    in the table's order, with a fresh index and every column.
    """

    needed = [
        draw.group_column,
        draw.weight_column,
        *draw.amount_columns,
        *([draw.order_column] if draw.order_column is not None else []),
    ]
    missing = [column for column in needed if column not in table.columns]
    if missing:
        raise ValueError(
            f"The {draw.label} lacks column(s) {missing}: a sample draws it "
            f"within {draw.group_column} groups, scales {draw.weight_column} and "
            "keeps the rows the export sampler's rules keep on its amounts."
        )
    weights = (
        pd.to_numeric(table[draw.weight_column], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    kept, amounts = _kept_by_rules(
        {
            column: (column, np.abs(_numeric(table, column)))
            for column in draw.amount_columns
        },
        weights=weights,
        fraction=sample.fraction,
    )
    group_numbers = _group_numbers(table[draw.group_column], draw=draw)
    order = (
        np.argsort(table[draw.order_column].to_numpy(), kind="stable")
        if draw.order_column is not None
        else np.arange(len(table))
    )
    drawn = np.zeros(len(table), dtype=bool)
    factors = np.ones(len(table), dtype=np.float64)
    groups: list[dict[str, Any]] = []
    for group_number in sorted(set(group_numbers.tolist())):
        in_group = group_numbers == group_number
        members = order[in_group[order]]
        eligible = members[~kept[members]]
        count = base_sample_count(len(eligible), sample.fraction)
        if count == len(eligible):
            chosen = eligible
        else:
            generator = np.random.default_rng([sample.seed, draw.number, group_number])
            chosen = eligible[
                generator.choice(len(eligible), size=count, replace=False)
            ]
        drawn[chosen] = True
        group_weight = float(weights[in_group].sum())
        certainty_weight = float(weights[in_group & kept].sum())
        eligible_weight = group_weight - certainty_weight
        drawn_weight = float(weights[chosen].sum())
        if eligible_weight > 0.0 and drawn_weight <= 0.0:
            raise ValueError(
                f"The {draw.label}'s {count} drawn row(s) in {draw.group_column} "
                f"{group_number} weigh 0 against {eligible_weight:,.3f} in its "
                "rows not kept whatever the draw, so their weights cannot be "
                "scaled up to them. Raise the fraction or change the seed."
            )
        factor = eligible_weight / drawn_weight if eligible_weight > 0.0 else 1.0
        factors[chosen] = factor
        groups.append(
            {
                "group": int(group_number),
                "rows": int(in_group.sum()),
                "certainty_rows": int((in_group & kept).sum()),
                "eligible_rows": int(len(eligible)),
                "drawn_rows": int(count),
                "weight": group_weight,
                "certainty_weight": certainty_weight,
                "drawn_weight": drawn_weight,
                "weight_factor": factor,
            }
        )
    sampled_rows = np.flatnonzero(kept | drawn)
    result = table.iloc[sampled_rows].reset_index(drop=True)
    scaled = table[draw.weight_column].to_numpy(dtype=np.float64)[sampled_rows]
    result[draw.weight_column] = np.where(
        drawn[sampled_rows], scaled * factors[sampled_rows], scaled
    )
    record: dict[str, Any] = {
        **sample.record(),
        "rows": int(len(table)),
        "certainty_rows": int(kept.sum()),
        "eligible_rows": int(len(table) - kept.sum()),
        "drawn_rows": int(drawn.sum()),
        "weight": float(weights.sum()),
        "certainty_row_positions_sha256": _ids_sha256(np.flatnonzero(kept)),
        "drawn_row_positions_sha256": _ids_sha256(np.flatnonzero(drawn)),
        "groups": groups,
        "amounts": amounts,
    }
    return result, record


def _group_numbers(groups: pd.Series, *, draw: _TableDraw) -> np.ndarray:
    """Each row's group as the non-negative integer its generator's seed
    holds; refuses a group value that is not one."""

    numbers = pd.to_numeric(groups, errors="coerce")
    integral = numbers.notna() & (numbers >= 0) & (numbers == numbers.round())
    if not integral.all():
        examples = groups[~integral].drop_duplicates().head().tolist()
        raise ValueError(
            f"The {draw.label}'s {draw.group_column} must be non-negative "
            f"integers (or their digits) for a sample, which seeds a group's "
            f"generator with it; got {examples}."
        )
    return numbers.to_numpy(dtype=np.int64)


def draw_puf_donor_returns(
    donor: pd.DataFrame, *, sample: BaseSample
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The PUF donor table's kept and drawn returns, and the draw's record
    (:data:`PUF_DONOR_DRAW`; 2.7 · 1's decision, question 2)."""

    return _draw_table(donor, sample=sample, draw=PUF_DONOR_DRAW)


def draw_acs_rent_donor_heads(
    donor: pd.DataFrame, *, sample: BaseSample
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The ACS 2022 rent donor's kept and drawn household heads, and the
    draw's record (:data:`ACS_RENT_DONOR_DRAW`; 2.7 · 1's decision,
    question 2)."""

    return _draw_table(donor, sample=sample, draw=ACS_RENT_DONOR_DRAW)


def _design(sample: BaseSample) -> dict[str, object]:
    return {
        "unit": "asec_household_unit",
        "unit_rule": UNIT_RULE,
        **sample.record(),
        "group_rule": GROUP_RULE,
        "amounts": dict(ASEC_KEEP_AMOUNT_COLUMNS),
        "retirement_distribution_account_codes": dict(
            ASEC_KEEP_RETIREMENT_ACCOUNT_CODES
        ),
        "certainty_threshold": BASE_SAMPLE_CERTAINTY_THRESHOLD,
        "certainty_rule": CERTAINTY_RULE,
        "size_certainty_multiplier": BASE_SAMPLE_SIZE_CERTAINTY_MULTIPLIER,
        "size_certainty_rule": SIZE_CERTAINTY_RULE,
        "noncertainty_count_rule": NONCERTAINTY_COUNT_RULE,
        "draw_rule": DRAW_RULE,
        "weight_rule": WEIGHT_RULE,
        "puf_donor": PUF_DONOR_DRAW.design(),
        "acs_rent_donor": ACS_RENT_DONOR_DRAW.design(),
    }


def _donor_record(
    record: Mapping[str, Any] | None,
    *,
    sample: BaseSample,
    label: str,
    required: bool,
) -> dict[str, Any] | None:
    """A donor draw's record for the receipt, without the fraction and seed
    it must share with the build."""

    if record is None:
        if required:
            raise ValueError(
                f"A sampled build draws the {label}, but its summary has no "
                "record of that draw."
            )
        return None
    if (record.get("fraction"), record.get("seed")) != (sample.fraction, sample.seed):
        raise ValueError(
            f"The {label} was drawn with fraction {record.get('fraction')!r} and "
            f"seed {record.get('seed')!r}, not the build's {sample.fraction!r} "
            f"and {sample.seed!r}."
        )
    return {
        key: value for key, value in record.items() if key not in ("fraction", "seed")
    }


def pending_base_sample_receipt(
    sample: BaseSample, *, output_h5: Path
) -> dict[str, object]:
    """The receipt written before a sampled base H5 is written.

    It names the H5 and no digest, so a build stopped before the H5 is
    complete leaves a file the release recognises as a sample and refuses
    to run as a full build, and whose digest matches no H5.
    """

    return {
        "kind": BASE_SAMPLE_RECEIPT_KIND,
        "schema_version": BASE_SAMPLE_RECEIPT_SCHEMA_VERSION,
        "tool": BASE_SAMPLE_TOOL,
        "complete": False,
        "design": _design(sample),
        "output": {"path": str(output_h5), "sha256": None},
    }


def base_sample_receipt(
    sample: BaseSample,
    *,
    base_source: Mapping[str, Any],
    inputs: Mapping[str, Mapping[str, Any]],
    output_h5: Path,
    output_sha256: str,
    households: int,
    puf_donor: Mapping[str, Any] | None,
    acs_rent_donor: Mapping[str, Any] | None,
) -> dict[str, object]:
    """The receipt of a base H5 built on ``sample``.

    ``base_source`` is the base build's source construction receipt
    (``kind`` ``pooled_asec``): each ASEC file's path and SHA-256, and the
    pool metadata with the pool's draw record and each year's. ``inputs``
    names the other raw inputs' paths and SHA-256 (the PUF, its source-year
    CSV, the ACS). ``households`` counts the household rows of the written
    H5. ``puf_donor`` and ``acs_rent_donor`` are those draws' records
    (:func:`draw_puf_donor_returns`, :func:`draw_acs_rent_donor_heads`);
    the PUF donor is always drawn, the ACS rent donor only when the build
    loads it. The receipt holds nothing the build does not determine, so a
    resumed export writes the same bytes.
    """

    records = {
        int(entry["year"]): dict(entry["sample"])
        for entry in base_source["metadata"]["sources"]
        if entry.get("sample") is not None
    }
    files = {int(entry["year"]): entry for entry in base_source["sources"]}
    if set(records) != set(files):
        raise ValueError(
            "The source receipt's draw records name ASEC year(s) "
            f"{sorted(records)}, its files {sorted(files)}: every pooled year "
            "is sampled."
        )
    strata: dict[str, dict[str, object]] = {}
    asec: list[dict[str, object]] = []
    for year in sorted(files):
        record = records[year]
        if (record.get("fraction"), record.get("seed")) != (
            sample.fraction,
            sample.seed,
        ):
            raise ValueError(
                f"ASEC {year} was drawn with fraction {record.get('fraction')!r} "
                f"and seed {record.get('seed')!r}, not the build's "
                f"{sample.fraction!r} and {sample.seed!r}."
            )
        strata[str(year)] = {
            key: value
            for key, value in record.items()
            if key not in ("fraction", "seed")
        }
        asec.append(
            {
                "year": year,
                "path": files[year]["path"],
                "sha256": files[year]["sha256"],
                "households": record["households"],
                "persons": record["persons"],
                "weighted_persons": record["weighted_persons"],
            }
        )
    pool = base_source["metadata"].get("sample")
    if not isinstance(pool, Mapping) or (pool.get("fraction"), pool.get("seed")) != (
        sample.fraction,
        sample.seed,
    ):
        raise ValueError(
            "The source receipt's pool metadata has no draw record with the "
            f"build's fraction {sample.fraction!r} and seed {sample.seed!r}."
        )
    puf = _donor_record(
        puf_donor, sample=sample, label=PUF_DONOR_DRAW.label, required=True
    )
    acs = _donor_record(
        acs_rent_donor, sample=sample, label=ACS_RENT_DONOR_DRAW.label, required=False
    )
    certainty_households = sum(
        int(record["certainty_households"]) for record in records.values()
    )
    drawn_households = sum(
        int(record["drawn_households"]) for record in records.values()
    )
    return {
        "kind": BASE_SAMPLE_RECEIPT_KIND,
        "schema_version": BASE_SAMPLE_RECEIPT_SCHEMA_VERSION,
        "tool": BASE_SAMPLE_TOOL,
        "complete": True,
        "source": {
            "asec": asec,
            **{name: dict(value) for name, value in sorted(inputs.items())},
        },
        "design": {**_design(sample), "numpy_version": pool.get("numpy_version")},
        "strata": strata,
        "census_groups": pool.get("groups"),
        "puf_donor": puf,
        "acs_rent_donor": acs,
        "selection": {
            "source_households": certainty_households + drawn_households,
            "certainty_source_households": certainty_households,
            "drawn_source_households": drawn_households,
            "persons": sum(
                int(record["certainty_persons"]) + int(record["drawn_persons"])
                for record in records.values()
            ),
            "households": int(households),
            "puf_donor_returns": int(puf["certainty_rows"]) + int(puf["drawn_rows"]),
            "acs_rent_donor_heads": (
                None
                if acs is None
                else int(acs["certainty_rows"]) + int(acs["drawn_rows"])
            ),
        },
        "output": {
            "path": str(output_h5),
            "sha256": output_sha256,
            "size_bytes": Path(output_h5).stat().st_size,
        },
    }


def write_base_sample_receipt(
    receipt: Mapping[str, object], *, output_h5: Path
) -> Path:
    """Write ``receipt`` beside ``output_h5``, replacing any file there whole."""

    path = Path(output_h5).parent / BASE_SAMPLE_RECEIPT_FILENAME
    materialize_bytes(
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(), path
    )
    return path


def read_base_sample_receipt_beside(output_h5: Path) -> Path | None:
    """The base build's sample receipt beside ``output_h5`` that names it.

    ``None`` when there is none, when the file there does not read as JSON,
    is another tool's receipt, or names another H5.
    """

    path = Path(output_h5).parent / BASE_SAMPLE_RECEIPT_FILENAME
    try:
        receipt = json.loads(path.read_bytes())
        described = Path(str(receipt["output"]["path"])).name
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if receipt.get("kind") != BASE_SAMPLE_RECEIPT_KIND:
        return None
    if described != Path(output_h5).name:
        return None
    return path
