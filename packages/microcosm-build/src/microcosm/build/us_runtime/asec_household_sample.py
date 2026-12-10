"""A seeded sample of whole Census households in each pooled ASEC year.

Tracker task 2.7 · 3. The 5% national run builds its own base from the raw
inputs on a sample of the Census households, so the whole build, the base
included, runs on part of the population. ``tools/build_us_puf_support_base.py
--asec-sample-fraction F [--asec-sample-seed S]`` passes an
:class:`AsecHouseholdSample` to every pooled ASEC year
(``asec_pool.AsecSource.sample``), and the pool draws the year's households
with :func:`draw_asec_households`:

- **When.** After the year's Census person columns are restored from its
  complete Census person file (``restore_asec_census_person_columns``), which
  matches every person of the file by exact ``PERIDNUM``, and after the
  relationship recode. Only the ASEC years are sampled: the PUF, the ACS and
  the other donor files stay whole.
- **Unit.** The Census household (``H_SEQ``): a household in the sample
  enters with every one of its persons.
- **Households kept whatever the draw** (tracker task 2.7 · 1's decision,
  question 1, answer (b)). The export sampler's two rules, which the base sampler also applies
  (``tools/sample_us_export_households.py``, at its defaults), applied within
  the year to each Census-reported amount of
  :data:`ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS`: :data:`CERTAINTY_RULE` keeps
  every household holding an amount too few households hold for a draw to
  catch, and :data:`SIZE_CERTAINTY_RULE` every household holding a large
  share of an amount's weighted total. Kept households enter at their own
  weight. The base build later ranks tax units by these amounts to give
  them PUF tax detail, so the largest Census-reported amounts are the ones a
  draw must not miss.
- **Count.** :data:`NONCERTAINTY_COUNT_RULE`, the base and export samplers' rule,
  applied to the year's other households.
- **Draw.** :data:`DRAW_RULE`: each household gets a draw number from the
  seed and its Census household identifier ``H_IDNUM``, the first 20 digits
  of its persons' ``PERIDNUM`` (:func:`asec_household_draw_number`), and a
  year draws its other households of smallest number. Each year's draw is
  still a simple random sample of its other households, and depends only on
  its file and the seed, not on the year, the other years pooled or the
  file's row order. The Census interviews many households again the next
  year under the same ``H_IDNUM``, and the prior-year income step finds a
  person's previous-year record by ``PERIDNUM`` in the previous pooled year
  (``prior_year_income``), so a household interviewed in two pooled years
  tends to be drawn in both, and a sample keeps about the full build's share
  of persons with that record (tracker task 2.7 · 3, Anthony's answer "1A,
  coordinate years"). Independent draws per year would keep it for about
  one person in ``1 / fraction``.
- **Weights.** :data:`WEIGHT_RULE`: every drawn household's ``HSUP_WGT`` is
  multiplied by one factor per year, so the drawn households carry the
  weighted person count (each person at its household's weight) of the
  households not kept, and the year's equals the whole file's. The pool then
  scales each year to the anchor year's weighted person count times the
  year's share, so with this factor every year's scale, and the pooled
  population, equal the full build's.

The base build records the draw in the pool metadata (each year's
``sample`` record), its resource plan (``sample``), its run config (so a
sampled build's checkpoints never resume as a full build's) and the receipt
it writes beside the base H5 as :data:`ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME`
(:func:`asec_household_sample_receipt`). The receipt has its own ``kind``,
since it names the raw inputs where the base sampler's receipt names a
full base, and keeps the base sampler's paths for the fields the release
reads: ``design.fraction``, ``design.seed``, ``selection.households`` (base
households in the H5), ``selection.source_households`` (Census households in
the sample, kept and drawn), ``output.path`` and ``output.sha256``. It has
no ``source.sha256``, which the base sampler's receipt gives for the full
base it sampled, since no full base exists here. Where the
two receipts record the same thing, such as the kept (``certainty``)
households and the rules, they use the same names.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.artifact_files import materialize_bytes

__all__ = [
    "ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS",
    "ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION",
    "ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER",
    "ASEC_HOUSEHOLD_SAMPLE_TOOL",
    "AsecHouseholdSample",
    "asec_household_draw_number",
    "asec_household_sample_count",
    "asec_household_sample_receipt",
    "draw_asec_households",
    "pending_asec_household_sample_receipt",
    "read_asec_household_sample_receipt_beside",
    "write_asec_household_sample_receipt",
]

#: The receipt the base build writes beside a base H5 built on a sample.
ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND = "us_base_build_asec_household_sample"
#: Raise with any change to the draw, the weights or the receipt layout.
ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION = 1
#: The release looks for a base sample's receipt under this name beside the
#: base H5 (``_base_sample_receipt_beside``), as for the base sampler's.
ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME = "sample_receipt.json"
ASEC_HOUSEHOLD_SAMPLE_TOOL = "tools/build_us_puf_support_base.py"
#: The Census-reported amounts the keep rules read, by the raw ASEC person
#: column the base build later reads each from (``cps_carried``). The base
#: splits dividends and capital gains and takes a fixed share of interest,
#: each by a constant fraction, so the households kept are the same.
ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS: dict[str, str] = {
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
ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD = 30.0
ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER = 2.0

UNIT_RULE = (
    "the draw's unit is the Census household (H_SEQ) of one pooled ASEC "
    "year: a drawn household enters with every one of its persons"
)
GROUP_RULE = (
    "each pooled ASEC year is drawn on its own, after its Census person "
    "columns are restored from its complete Census person file and after the "
    "relationship recode; the PUF, the ACS and the other donor files are not "
    "sampled"
)
CERTAINTY_RULE = (
    "within a year, an amount's carriers are the households in which a person "
    "has a nonzero value of its column (missing counts as 0); every carrier of "
    "an amount with 0 < fraction * carriers < certainty_threshold is a "
    "certainty household"
)
SIZE_CERTAINTY_RULE = (
    "within a year, a household's mass in an amount is its HSUP_WGT times the "
    "sum of its persons' absolute values of the column; amount by amount, "
    "every carrier with mass >= size_certainty_multiplier * residual mass / "
    "max(fraction * residual carriers, 1) is a certainty household, repeated "
    "on the rest until none qualifies"
)
NONCERTAINTY_COUNT_RULE = (
    "min(N, max(2, floor(fraction * N))) of a year's N non-certainty "
    "households (N when N < 2)"
)
DRAW_RULE = (
    "a household's draw number is the first 8 bytes, read as a big-endian "
    "unsigned integer, of the SHA-256 of the ASCII text "
    "'asec_household_sample:<seed>:<H_IDNUM>', H_IDNUM being the first 20 "
    "digits of its persons' 22-digit PERIDNUM, which a household keeps in "
    "every survey year that interviews it (a household without persons uses "
    "'<year>:H_SEQ:<H_SEQ>' in place of H_IDNUM); a year draws the count "
    "non-certainty households of smallest draw number, ties by H_SEQ"
)
#: Prefix of the text whose SHA-256 gives a household its draw number.
_DRAW_NUMBER_PREFIX = "asec_household_sample"
WEIGHT_RULE = (
    "certainty households keep their HSUP_WGT; every drawn household's "
    "HSUP_WGT is multiplied by E / e, E the weighted person count of the "
    "year's non-certainty households and e the drawn households' (each person "
    "at its household's HSUP_WGT), so the year's weighted person count equals "
    "the whole file's"
)


def asec_household_draw_number(seed: int, household_key: str) -> int:
    """A household's draw number under :data:`DRAW_RULE`.

    ``household_key`` is the household's ``H_IDNUM``. The number depends on
    nothing else, so a household interviewed in two pooled years has the
    same number in both.
    """

    digest = hashlib.sha256(
        f"{_DRAW_NUMBER_PREFIX}:{int(seed)}:{household_key}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _household_keys(person: pd.DataFrame, *, year: int) -> dict[int, str]:
    """Each household's ``H_IDNUM`` by ``H_SEQ``, from its persons' PERIDNUM.

    Refuses a person table without ``PERIDNUM``, an ID that is not an exact
    22-digit string (bytes are decoded, as the SPM role step reads them), and
    a household whose persons' IDs begin with different ``H_IDNUM``.
    """

    if "PERIDNUM" not in person:
        raise ValueError(
            f"ASEC {year} person table has no PERIDNUM: a household sample "
            "draws each household by its H_IDNUM, the first 20 digits of its "
            "persons' PERIDNUM."
        )
    decoded = person["PERIDNUM"].map(
        lambda value: value.decode("ascii") if isinstance(value, bytes) else value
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
            f"ASEC {year} PERIDNUM must be exact 22-digit strings for a "
            f"household sample, which draws by their first 20 digits; "
            f"{int((~exact).sum())} are not, e.g. {examples}."
        )
    pairs = pd.DataFrame(
        {
            "H_SEQ": person["PH_SEQ"].to_numpy(),
            "H_IDNUM": decoded.str.slice(0, 20).to_numpy(),
        }
    ).drop_duplicates()
    split = pairs["H_SEQ"].duplicated(keep=False)
    if split.any():
        households = sorted(set(pairs.loc[split, "H_SEQ"].tolist()))[:5]
        raise ValueError(
            f"ASEC {year} household(s) {households} hold persons whose PERIDNUM "
            "begin with different H_IDNUM, so a household sample cannot give "
            "each household one draw number."
        )
    return {
        int(household_id): str(key)
        for household_id, key in zip(pairs["H_SEQ"], pairs["H_IDNUM"], strict=True)
    }


def _ids_sha256(ids: Iterable[int]) -> str:
    """The base sampler's digest of a list of IDs."""

    return hashlib.sha256(
        json.dumps([int(value) for value in ids], separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class AsecHouseholdSample:
    """A seeded sample of each pooled ASEC year's households.

    Attributes:
        fraction: The fraction of each year's households to draw, above 0
            and below 1.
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
                "An ASEC household sample's fraction is a number above 0 and "
                f"below 1, not {fraction!r}."
            )
        seed = self.seed
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int | np.integer)
            or int(seed) < 0
        ):
            raise ValueError(
                "An ASEC household sample's seed is a non-negative integer, "
                f"not {seed!r}."
            )
        object.__setattr__(self, "fraction", float(fraction))
        object.__setattr__(self, "seed", int(seed))

    def record(self) -> dict[str, object]:
        return {"fraction": self.fraction, "seed": self.seed}


def asec_household_sample_count(households: int, fraction: float) -> int:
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
            ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER
            * float(mass[residual].sum())
            / max(expected, 1.0)
        )
        large = residual & (mass >= cutoff)
        if not large.any():
            break
        certain |= large
        residual &= ~large
    return certain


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
    person table without one of the amount columns, since the rules could
    not then see that amount's carriers.
    """

    missing = [
        column
        for column in ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS.values()
        if column not in person.columns
    ]
    if missing:
        raise ValueError(
            f"ASEC {year}'s person table lacks the Census-reported amount "
            f"column(s) {missing}: a household sample keeps every household the "
            "export sampler's rules keep on those amounts, and could not see "
            "their carriers."
        )
    certain = np.zeros(len(weights), dtype=bool)
    amounts: dict[str, dict[str, object]] = {}
    for name, column in ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS.items():
        values = (
            pd.to_numeric(person[column], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        held = np.zeros(len(weights), dtype=np.float64)
        np.add.at(held, positions, np.abs(values))
        carriers = held > 0.0
        carrier_count = int(carriers.sum())
        expected = fraction * carrier_count
        rare = bool(
            carrier_count > 0 and expected < ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD
        )
        by_size = _size_certainty(held * weights, fraction)
        kept = by_size | carriers if rare else by_size
        certain |= kept
        amounts[name] = {
            "column": column,
            "carriers": carrier_count,
            "expected_drawn_carriers": expected,
            "rare": rare,
            "size_certainty_households": int(by_size.sum()),
            "certainty_households": int(kept.sum()),
        }
    return certain, amounts


def draw_asec_households(
    household: pd.DataFrame,
    person: pd.DataFrame,
    *,
    year: int,
    sample: AsecHouseholdSample,
    weight_scale: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]:
    """One ASEC year's sampled households, their persons, and the record.

    ``household`` and ``person`` are the year's whole tables, after the
    Census person columns are restored. Returns the certainty households at
    their own ``HSUP_WGT`` and the drawn households with ``HSUP_WGT`` scaled
    by :data:`WEIGHT_RULE`'s factor, in file order; their persons in file
    order; each of those persons' row position in the whole person table,
    which the pool keeps as ``source_row_id`` (the SPM role step compares it
    with the person's row in the full Census person file); and the record
    the pool metadata keeps for the year. Weighted person counts in the
    record are in the pool's units (``HSUP_WGT`` times ``weight_scale``).

    Refuses a household table that repeats an ``H_SEQ``, a person whose
    household is not in it, a person table without an amount column or
    without exact ``PERIDNUM`` agreeing on each household's ``H_IDNUM``
    (:func:`_household_keys`), and a draw whose households weigh 0 while the
    non-certainty households do not.
    """

    household_ids = household["H_SEQ"]
    if household_ids.duplicated().any():
        repeated = household_ids[household_ids.duplicated()].head().tolist()
        raise ValueError(
            f"ASEC {year} household table repeats H_SEQ value(s) {repeated}: "
            "a household sample draws each household once."
        )
    orphaned = ~person["PH_SEQ"].isin(household_ids)
    if orphaned.any():
        missing = person.loc[orphaned, "PH_SEQ"].head().tolist()
        raise ValueError(
            "ASEC person rows reference household ids missing from household: "
            f"{missing}."
        )
    household_keys = _household_keys(person, year=year)
    weights = (
        pd.to_numeric(household["HSUP_WGT"], errors="coerce").fillna(0.0).astype(float)
    )
    weight_by_id = pd.Series(weights.to_numpy(), index=household_ids.to_numpy())
    person_weights = person["PH_SEQ"].map(weight_by_id).astype(float).to_numpy()

    # Work in household-ID order, so nothing depends on the file's row order.
    sorted_ids = np.sort(household_ids.to_numpy())
    positions = pd.Index(sorted_ids).get_indexer(person["PH_SEQ"].to_numpy())
    certain, amounts = _certainty_households(
        person,
        positions=positions,
        weights=weight_by_id.reindex(sorted_ids).to_numpy(dtype=np.float64),
        fraction=sample.fraction,
        year=year,
    )
    certainty_ids = sorted_ids[certain]
    eligible_ids = sorted_ids[~certain]
    count = asec_household_sample_count(len(eligible_ids), sample.fraction)
    if count == len(eligible_ids):
        drawn_ids = eligible_ids
    else:
        draw_numbers = np.array(
            [
                asec_household_draw_number(
                    sample.seed,
                    household_keys.get(
                        int(household_id), f"{int(year)}:H_SEQ:{int(household_id)}"
                    ),
                )
                for household_id in eligible_ids
            ],
            dtype=np.uint64,
        )
        # Smallest draw number first, ties by H_SEQ (eligible_ids is sorted).
        order = np.lexsort((eligible_ids, draw_numbers))
        drawn_ids = np.sort(eligible_ids[order[:count]])

    certain_persons = person["PH_SEQ"].isin(certainty_ids).to_numpy()
    drawn_persons = person["PH_SEQ"].isin(drawn_ids).to_numpy()
    whole_weight = float(person_weights.sum())
    certainty_weight = float(person_weights[certain_persons].sum())
    eligible_weight = float(person_weights[~certain_persons].sum())
    drawn_weight = float(person_weights[drawn_persons].sum())
    if eligible_weight > 0.0 and drawn_weight <= 0.0:
        raise ValueError(
            f"ASEC {year}'s {count} drawn household(s) weigh 0 against "
            f"{eligible_weight * weight_scale:,.3f} weighted persons in the "
            "households not kept whatever the draw, so their weights cannot "
            "be scaled up to them. Raise the fraction or change the seed."
        )
    factor = eligible_weight / drawn_weight if eligible_weight > 0.0 else 1.0

    certain_households = household_ids.isin(certainty_ids).to_numpy()
    drawn_households = household_ids.isin(drawn_ids).to_numpy()
    sampled = certain_households | drawn_households
    sampled_household = household.loc[sampled].copy()
    sampled_household["HSUP_WGT"] = np.where(
        drawn_households[sampled],
        weights.to_numpy()[sampled] * factor,
        weights.to_numpy()[sampled],
    )
    sampled_persons = certain_persons | drawn_persons
    sampled_person = person.loc[sampled_persons].copy()
    record: dict[str, Any] = {
        **sample.record(),
        "households": int(len(sorted_ids)),
        "persons": int(len(person)),
        "weighted_persons": whole_weight * weight_scale,
        "certainty_households": int(len(certainty_ids)),
        "certainty_persons": int(certain_persons.sum()),
        "certainty_weighted_persons": certainty_weight * weight_scale,
        "certainty_household_ids_sha256": _ids_sha256(certainty_ids),
        "eligible_households": int(len(eligible_ids)),
        "eligible_weighted_persons": eligible_weight * weight_scale,
        "drawn_households": int(len(drawn_ids)),
        "drawn_persons": int(drawn_persons.sum()),
        "drawn_weighted_persons": drawn_weight * weight_scale,
        "weight_factor": factor,
        "drawn_household_ids_sha256": _ids_sha256(drawn_ids),
        "amounts": amounts,
    }
    person_rows = np.flatnonzero(sampled_persons).astype(np.int64)
    return sampled_household, sampled_person, person_rows, record


def _design(sample: AsecHouseholdSample) -> dict[str, object]:
    return {
        "unit": "asec_household",
        "unit_rule": UNIT_RULE,
        **sample.record(),
        "group_rule": GROUP_RULE,
        "amounts": dict(ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS),
        "certainty_threshold": ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD,
        "certainty_rule": CERTAINTY_RULE,
        "size_certainty_multiplier": ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER,
        "size_certainty_rule": SIZE_CERTAINTY_RULE,
        "noncertainty_count_rule": NONCERTAINTY_COUNT_RULE,
        "draw_rule": DRAW_RULE,
        "weight_rule": WEIGHT_RULE,
    }


def pending_asec_household_sample_receipt(
    sample: AsecHouseholdSample, *, output_h5: Path
) -> dict[str, object]:
    """The receipt written before a sampled base H5 is written.

    It names the H5 and no digest, so a build stopped before the H5 is
    complete leaves a file the release recognises as a sample and refuses
    to run as a full build, and whose digest matches no H5.
    """

    return {
        "kind": ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND,
        "schema_version": ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION,
        "tool": ASEC_HOUSEHOLD_SAMPLE_TOOL,
        "complete": False,
        "design": _design(sample),
        "output": {"path": str(output_h5), "sha256": None},
    }


def asec_household_sample_receipt(
    sample: AsecHouseholdSample,
    *,
    base_source: Mapping[str, Any],
    inputs: Mapping[str, Mapping[str, Any]],
    output_h5: Path,
    output_sha256: str,
    households: int,
) -> dict[str, object]:
    """The receipt of a base H5 built on ``sample``.

    ``base_source`` is the base build's source construction receipt
    (``kind`` ``pooled_asec``): each ASEC file's path and SHA-256, and the
    pool metadata with each year's draw record. ``inputs`` names the other
    raw inputs' paths and SHA-256 (the PUF, its source-year CSV, the ACS).
    ``households`` counts the household rows of the written H5. The receipt
    holds nothing the build does not determine, so a resumed export writes
    the same bytes.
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
    certainty_households = sum(
        int(record["certainty_households"]) for record in records.values()
    )
    drawn_households = sum(
        int(record["drawn_households"]) for record in records.values()
    )
    return {
        "kind": ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND,
        "schema_version": ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION,
        "tool": ASEC_HOUSEHOLD_SAMPLE_TOOL,
        "complete": True,
        "source": {
            "asec": asec,
            **{name: dict(value) for name, value in sorted(inputs.items())},
        },
        "design": _design(sample),
        "strata": strata,
        "selection": {
            "source_households": certainty_households + drawn_households,
            "certainty_source_households": certainty_households,
            "drawn_source_households": drawn_households,
            "persons": sum(
                int(record["certainty_persons"]) + int(record["drawn_persons"])
                for record in records.values()
            ),
            "households": int(households),
        },
        "output": {
            "path": str(output_h5),
            "sha256": output_sha256,
            "size_bytes": Path(output_h5).stat().st_size,
        },
    }


def write_asec_household_sample_receipt(
    receipt: Mapping[str, object], *, output_h5: Path
) -> Path:
    """Write ``receipt`` beside ``output_h5``, replacing any file there whole."""

    path = Path(output_h5).parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    materialize_bytes(
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(), path
    )
    return path


def read_asec_household_sample_receipt_beside(output_h5: Path) -> Path | None:
    """The base build's sample receipt beside ``output_h5`` that names it.

    ``None`` when there is none, when the file there does not read as JSON,
    is another tool's receipt, or names another H5.
    """

    path = Path(output_h5).parent / ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME
    try:
        receipt = json.loads(path.read_bytes())
        described = Path(str(receipt["output"]["path"])).name
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if receipt.get("kind") != ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND:
        return None
    if described != Path(output_h5).name:
        return None
    return path
