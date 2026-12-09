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
- **Unit.** The Census household (``H_SEQ``): a drawn household enters with
  every one of its persons.
- **Count.** :data:`COUNT_RULE`, the release's samplers' rule
  (``tools/sample_us_base_households.py``) applied to a year's households.
- **Draw.** :data:`DRAW_RULE`: one ``numpy.random.default_rng((seed, year))``
  stream per year over the year's sorted household IDs, so a year's draw
  depends only on its file, the seed and the year, not on the other years
  pooled or the file's row order.
- **Weights.** :data:`WEIGHT_RULE`: every drawn household's ``HSUP_WGT`` is
  multiplied by one factor per year, so the year's weighted person count
  (each person at its household's weight) equals the whole file's. The pool
  then scales each year to the anchor year's weighted person count times the
  year's share, so with this factor every year's scale, and the pooled
  population, equal the full build's.

The base build records the draw in the pool metadata (each year's
``sample`` record), its resource plan (``sample``), its run config (so a
sampled build's checkpoints never resume as a full build's) and the receipt
it writes beside the base H5 as :data:`ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME`
(:func:`asec_household_sample_receipt`). The receipt has its own ``kind``,
since it names the raw inputs where the release sampler's receipt names a
full base, and keeps the release sampler's paths for the fields the release
reads: ``design.fraction``, ``design.seed``, ``selection.households`` (base
households in the H5), ``selection.source_households`` (drawn Census
households), ``output.path`` and ``output.sha256``.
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
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION",
    "ASEC_HOUSEHOLD_SAMPLE_TOOL",
    "AsecHouseholdSample",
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
#: base H5 (``_base_sample_receipt_beside``), as for the release sampler's.
ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME = "sample_receipt.json"
ASEC_HOUSEHOLD_SAMPLE_TOOL = "tools/build_us_puf_support_base.py"
# Placeholders for the keep rules (tracker task 2.7 · 1's decision).
ASEC_HOUSEHOLD_SAMPLE_AMOUNT_COLUMNS: dict[str, str] = {}
ASEC_HOUSEHOLD_SAMPLE_CERTAINTY_THRESHOLD = 0.0
ASEC_HOUSEHOLD_SAMPLE_SIZE_CERTAINTY_MULTIPLIER = 0.0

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
COUNT_RULE = (
    "min(N, max(2, floor(fraction * N))) of a year's N households (N when N < 2)"
)
DRAW_RULE = (
    "numpy.random.default_rng((seed, year)).choice(the year's sorted H_SEQ, "
    "count, replace=False); a year that keeps every household consumes no draws"
)
WEIGHT_RULE = (
    "every drawn household's HSUP_WGT is multiplied by P / p, P the year's "
    "weighted person count over the whole file and p the drawn households' "
    "(each person at its household's HSUP_WGT), so the year's weighted "
    "person count equals the whole file's"
)


def _ids_sha256(ids: Iterable[int]) -> str:
    """The release sampler's digest of a list of IDs."""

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
    """How many of a year's ``households`` the draw keeps (:data:`COUNT_RULE`)."""

    if households < 2:
        return int(households)
    return min(households, max(2, math.floor(fraction * households)))


def draw_asec_households(
    household: pd.DataFrame,
    person: pd.DataFrame,
    *,
    year: int,
    sample: AsecHouseholdSample,
    weight_scale: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """One ASEC year's drawn households, their persons, and the draw's record.

    ``household`` and ``person`` are the year's whole tables, after the
    Census person columns are restored. Returns the drawn households, with
    ``HSUP_WGT`` scaled by :data:`WEIGHT_RULE`'s factor, their persons in file
    order, and the record the pool metadata keeps for the year. Weighted
    person counts in the record are in the pool's units (``HSUP_WGT`` times
    ``weight_scale``).

    Refuses a household table that repeats an ``H_SEQ``, a person whose
    household is not in it, and a draw whose households weigh 0 while the
    file does not.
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
    weights = (
        pd.to_numeric(household["HSUP_WGT"], errors="coerce").fillna(0.0).astype(float)
    )
    weight_by_id = pd.Series(weights.to_numpy(), index=household_ids.to_numpy())
    person_weights = person["PH_SEQ"].map(weight_by_id).astype(float)

    sorted_ids = np.sort(household_ids.to_numpy())
    count = asec_household_sample_count(len(sorted_ids), sample.fraction)
    if count == len(sorted_ids):
        drawn_ids = sorted_ids
    else:
        rng = np.random.default_rng((sample.seed, int(year)))
        drawn_ids = np.sort(rng.choice(sorted_ids, size=count, replace=False))
    drawn_households = household_ids.isin(drawn_ids).to_numpy()
    drawn_persons = person["PH_SEQ"].isin(drawn_ids).to_numpy()

    whole_weight = float(person_weights.sum())
    drawn_weight = float(person_weights[drawn_persons].sum())
    if whole_weight > 0.0 and drawn_weight <= 0.0:
        raise ValueError(
            f"ASEC {year}'s {count} drawn household(s) weigh 0 against "
            f"{whole_weight * weight_scale:,.3f} weighted persons in the whole "
            "file, so their weights cannot be scaled up to it. Raise the "
            "fraction or change the seed."
        )
    factor = whole_weight / drawn_weight if whole_weight > 0.0 else 1.0

    sampled_household = household.loc[drawn_households].copy()
    sampled_household["HSUP_WGT"] = weights.loc[drawn_households] * factor
    sampled_person = person.loc[drawn_persons].copy()
    record: dict[str, Any] = {
        **sample.record(),
        "households": int(len(sorted_ids)),
        "persons": int(len(person)),
        "drawn_households": int(len(drawn_ids)),
        "drawn_persons": int(drawn_persons.sum()),
        "weighted_persons": whole_weight * weight_scale,
        "drawn_weighted_persons": drawn_weight * weight_scale,
        "weight_factor": factor,
        "drawn_household_ids_sha256": _ids_sha256(drawn_ids),
    }
    return sampled_household, sampled_person, record


def _design(sample: AsecHouseholdSample) -> dict[str, object]:
    return {
        "unit": "asec_household",
        "unit_rule": UNIT_RULE,
        **sample.record(),
        "group_rule": GROUP_RULE,
        "count_rule": COUNT_RULE,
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
            "source_households": sum(
                int(record["drawn_households"]) for record in records.values()
            ),
            "persons": sum(int(record["drawn_persons"]) for record in records.values()),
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
