"""Scotland's property income by income band, from the SPI 2023-24 tape.

The national solve binds Scottish taxpayers' property income in total: the
Scottish Government's 2023-24 outturn shares applied to SPI Table 3.11's
Scottish taxpayers and income (``hmrc.spi_scotland_property.taxpayers`` and
``.amount``, microcosm#1868). No published table splits that total by income,
and the Scottish Government's comparison of the data with HMRC's outturn
found the split wrong: too many landlords at £40,000 to £49,999 and over
£90,000, too few at £20,000 to £24,999 and £30,000 to £34,999 (microcosm#1999).

This module takes the split from the SPI 2023-24 Public Use Tape and leaves
the total as published. The committed resource
(``uk/hmrc_spi_scotland_property_band_shares.json``, written by
``tools/build_uk_scottish_property_band_shares.py``) holds each band's share
of Scotland's taxpayers with property income and of their property income;
each band row of the contract applies its share to the total row's published
cell, so the band rows add to the total rows exactly:

- **The universe** is Table 3.7's: taxpayers (``TAXPAYER`` 1) with net
  income from property above zero (``INCPROP``), each weighted by ``FACT``.
  Scottish taxpayers are those the tape flags (``SCOT_TXP`` 1), as HMRC's
  outturn and the Scottish Fiscal Commission count them.
- **The bands** are Table 3.7's ranges of total income (``TI``). The lowest
  range also holds the few taxpayers below the personal allowance, as the
  table's note 8 says it does.
- **Each band is set to the published UK table first.** A band's Scottish
  count and amount are multiplied by the published UK cell over the tape's UK
  cell for the same band. Below £300,000 the tape's UK cells are within
  about 1% of Table 3.7's, so the factor changes little. Above it the tape
  holds HMRC's composite records, averages of several taxpayers' records, and
  a composite has property income when any of its members has. So the tape
  counts several times Table 3.7's landlords there, while its amounts agree.
- **Thin bands are merged.** Adjacent bands join until each band's effective
  sample size (:func:`microcosm.build.band_shares.merged_band_runs`) is at
  least :data:`MINIMUM_EFFECTIVE_SIZE` for both the count and the amount, so
  each share's sampling error is about 10% or less.
- **The split is moved to the calibration year as the UK rows are.** Each
  band's share is multiplied by HMRC's Income Tax Liabilities Table 2.5
  growth for the band, the index the contract's Table 3.7 property rows are
  uprated by (taxpayers for the count, total income for the amount), and the
  shares are scaled back to one. The growth is the UK's: Table 2.5 projects
  ranges of total income for the UK, and the contract uprates Scotland's
  Table 3.11 rows by the same growth, so each band moves with the regional
  rows it sits inside. The factors come from the uprating applier
  itself (:func:`microcosm.build.uk_runtime.hmrc_uprating.align_hmrc_row_by_itl_growth`).
  The total rows keep their own all-ranges uprating, so the total stays as
  published and only the split moves.
- **Each band row is declared inside the rows it overlaps.** SPI Table
  3.11's regional rows count taxpayers by the same ranges of total income
  at the region tier. Where a band shares both edges with one of them, the
  cross-grain coverage check sees two overlapping targets at different
  grains. :func:`scottish_property_band_relations` declares each such pair a
  subset relation, the band row in the regional row, and the compiled values
  are tested against it (part <= whole).

The resource holds shares of merged bands only: no record counts and no
cell of a band that was merged away. Every band is a weighted total over at
least :data:`MINIMUM_EFFECTIVE_SIZE` effective records, so every cell is far
above the disclosure floor (``receipt_counts.UK_DISCLOSURE_FLOOR``).
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.band_shares import (
    band_sums,
    drifted_shares,
    effective_size,
    merged_band_runs,
    shares,
)
from microcosm.build.derived_resource import payload_sha256
from microcosm.build.uk_runtime.cross_grain_declarations import (
    _filter_set,
    uk_cross_grain_overlap_candidates,
)
from microcosm.build.uk_runtime.receipt_counts import UK_DISCLOSURE_FLOOR

__all__ = [
    "BAND_TARGET_MEASURES",
    "MINIMUM_EFFECTIVE_SIZE",
    "SCOTTISH_PROPERTY_BAND_RESOURCE",
    "SCOTTISH_PROPERTY_TOTAL_TARGETS",
    "ScottishPropertyBand",
    "ScottishPropertyBandShares",
    "UK_PROPERTY_BAND_TARGETS",
    "band_label",
    "band_token",
    "contract_with_scottish_property_bands",
    "declarations_with_scottish_property_band_relations",
    "load_uk_scottish_property_band_shares",
    "render_contract",
    "render_declarations",
    "scottish_property_band_contract_targets",
    "scottish_property_band_payload",
    "scottish_property_band_relations",
    "scottish_property_band_target_ids",
    "scottish_property_band_unmapped_reason",
    "tabulate_scottish_property_bands",
]

SCOTTISH_PROPERTY_BAND_RESOURCE = "hmrc_spi_scotland_property_band_shares.json"
SCOTTISH_PROPERTY_BAND_KIND = "uk_derived_band_shares"
SCOTTISH_PROPERTY_BAND_SCHEMA_VERSION = 1
SCOTTISH_PROPERTY_BAND_TOOL = "tools/build_uk_scottish_property_band_shares.py"
SCOTTISH_PROPERTY_BAND_METHOD = "uk-scottish-property-bands-v1"
#: Each merged band's least Kish effective sample size, for the count and the
#: amount alike: a share's relative sampling error is about one over its
#: square root, so 100 keeps it near 10% or under.
MINIMUM_EFFECTIVE_SIZE = 100.0
#: The measures a band carries, each with the total row whose cell its
#: share divides.
BAND_TARGET_MEASURES = ("count", "amount")
SCOTTISH_PROPERTY_TOTAL_TARGETS = {
    "count": "hmrc.spi_scotland_property.taxpayers",
    "amount": "hmrc.spi_scotland_property.amount",
}
#: The UK Table 3.7 rows whose uprating each measure's split follows.
UK_PROPERTY_BAND_TARGETS = {
    "count": "hmrc.spi.property_income.count_by_total_income_band",
    "amount": "hmrc.spi.property_income.amount_by_total_income_band",
}
TRACKING_ISSUE = "microcosm#1999"

#: The tape's columns this tabulation reads (Annex A's upper-case names).
TAPE_COLUMNS = ("FACT", "TAXPAYER", "SCOT_TXP", "TI", "INCPROP")
_TOTAL_INCOME_CONCEPT = "uk.income.total.amount"
_TOTAL_INCOME_VARIABLE = "total_income_after_loss_relief_annual"


@dataclass(frozen=True)
class ScottishPropertyBand:
    """One merged band: its edges in pounds and its four shares.

    ``lower`` is ``None`` for the lowest band (it holds every taxpayer below
    its upper edge) and ``upper`` is ``None`` for the highest. ``base`` shares
    are 2023-24's; ``target`` shares are moved to the calibration year.
    """

    lower: int | None
    upper: int | None
    count_share_base: float
    amount_share_base: float
    count_share_target: float
    amount_share_target: float

    def share(self, measure: str, *, target: bool = True) -> float:
        name = f"{measure}_share_{'target' if target else 'base'}"
        return float(getattr(self, name))


@dataclass(frozen=True)
class ScottishPropertyBandShares:
    """The committed resource, read and checked."""

    payload: Mapping[str, Any]
    bands: tuple[ScottishPropertyBand, ...]
    calibration_year: int

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ScottishPropertyBandShares:
        bands = _validated_bands(payload)
        year = (payload.get("parameters") or {}).get("calibration_year")
        if not isinstance(year, int):
            raise ValueError(
                f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: parameters.calibration_year "
                "must be a year."
            )
        return cls(payload=payload, bands=bands, calibration_year=year)


def band_token(lower: int | None, upper: int | None) -> str:
    """The band's part of a target id: ``under_20000``, ``20000_to_30000``."""

    if lower is None and upper is None:
        raise ValueError("A band needs at least one edge.")
    if lower is None:
        return f"under_{upper}"
    if upper is None:
        return f"{lower}_and_over"
    return f"{lower}_to_{upper}"


def band_label(lower: int | None, upper: int | None) -> str:
    """The band in words: ``under £20,000``, ``£20,000 to £30,000``."""

    if lower is None and upper is None:
        raise ValueError("A band needs at least one edge.")
    if lower is None:
        return f"under £{upper:,}"
    if upper is None:
        return f"£{lower:,} and over"
    return f"£{lower:,} to £{upper:,}"


def _fine_band_index(
    total_income: np.ndarray, lower_edges: Sequence[int]
) -> np.ndarray:
    """Each record's Table 3.7 range; the lowest also holds income below it."""

    inner = np.asarray(lower_edges[1:], dtype=float)
    return np.searchsorted(inner, np.asarray(total_income, dtype=float), side="right")


def tabulate_scottish_property_bands(
    tape: pd.DataFrame,
    published: Mapping[str, Mapping[int, float]],
    growth: Mapping[str, Mapping[int, float]],
    *,
    minimum_effective_size: float = MINIMUM_EFFECTIVE_SIZE,
) -> tuple[tuple[ScottishPropertyBand, ...], dict[str, Any]]:
    """Scotland's property income split over merged Table 3.7 bands.

    ``published`` gives the UK Table 3.7 property cells, ``{"count": {lower
    edge: taxpayers}, "amount": {lower edge: pounds}}``, and ``growth`` each
    band's factor from the tape's year to the calibration year under the same
    keys. Returns the bands and a private audit (effective sizes and record
    counts by band, never for publication), which the tool prints.
    """

    missing = sorted(set(TAPE_COLUMNS) - set(tape.columns))
    if missing:
        raise ValueError(f"The SPI tape lacks the columns {missing}.")
    for name, table in (("published", published), ("growth", growth)):
        if set(table) != set(BAND_TARGET_MEASURES):
            raise ValueError(
                f"{name} needs exactly the measures {BAND_TARGET_MEASURES}."
            )
    edges = sorted(int(edge) for edge in published["count"])
    for name, table in (("published", published), ("growth", growth)):
        for measure in BAND_TARGET_MEASURES:
            if sorted(int(edge) for edge in table[measure]) != edges:
                raise ValueError(
                    f"{name} {measure} cells must name the same bands as the "
                    f"published counts, {edges}."
                )
    numeric = tape[list(TAPE_COLUMNS)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("The SPI tape's tabulated columns must be finite.")
    if (numeric["FACT"] <= 0).any():
        raise ValueError("Every SPI tape record needs a positive weight.")
    landlord = (numeric["TAXPAYER"] == 1) & (numeric["INCPROP"] > 0)
    scottish = landlord & (numeric["SCOT_TXP"] == 1)
    band = _fine_band_index(numeric["TI"].to_numpy(dtype=float), edges)
    weight = numeric["FACT"].to_numpy(dtype=float)
    amount = numeric["INCPROP"].to_numpy(dtype=float)
    band_count = len(edges)
    values = {"count": weight, "amount": weight * amount}

    factors: dict[str, list[float]] = {}
    for measure in BAND_TARGET_MEASURES:
        uk = band_sums(
            band[landlord.to_numpy()], values[measure][landlord.to_numpy()], band_count
        )
        factors[measure] = []
        for index, edge in enumerate(edges):
            own = uk[index].total
            if not own > 0:
                raise ValueError(
                    f"The tape holds no UK landlord {measure} in the band from {edge}."
                )
            factors[measure].append(float(published[measure][edge]) / own)

    scot = scottish.to_numpy()
    scot_band = band[scot]
    scaled = {
        measure: values[measure][scot] * np.asarray(factors[measure])[scot_band]
        for measure in BAND_TARGET_MEASURES
    }
    sums = {
        measure: band_sums(scot_band, scaled[measure], band_count)
        for measure in BAND_TARGET_MEASURES
    }
    runs = merged_band_runs(sums, minimum_effective_size)
    if len(runs) < 2:
        raise ValueError(
            "The Scottish landlords reach the minimum effective size in one band "
            "only: there is no split to take."
        )
    fine_totals = {
        measure: [cell.total for cell in sums[measure]]
        for measure in BAND_TARGET_MEASURES
    }
    base = {
        measure: shares([math.fsum(fine_totals[measure][a:b]) for a, b in runs])
        for measure in BAND_TARGET_MEASURES
    }
    target = {}
    for measure in BAND_TARGET_MEASURES:
        fine = drifted_shares(
            shares(fine_totals[measure]),
            [float(growth[measure][edge]) for edge in edges],
        )
        target[measure] = tuple(math.fsum(fine[a:b]) for a, b in runs)

    bands = []
    for position, (start, stop) in enumerate(runs):
        bands.append(
            ScottishPropertyBand(
                lower=None if start == 0 else edges[start],
                upper=None if stop == band_count else edges[stop],
                count_share_base=base["count"][position],
                amount_share_base=base["amount"][position],
                count_share_target=target["count"][position],
                amount_share_target=target["amount"][position],
            )
        )
    for band_ in bands:
        for measure in BAND_TARGET_MEASURES:
            if not band_.share(measure) > 0:
                raise ValueError(f"A merged band has no Scottish {measure}.")
    audit = {
        "private": "Effective sizes and record counts of the licensed tape: never publish.",
        "runs": [
            {
                "band": band_token(b.lower, b.upper),
                "records": int(sum(cell.records for cell in sums["count"][s:e])),
                **{
                    f"effective_size_{measure}": effective_size(sums[measure][s:e])
                    for measure in BAND_TARGET_MEASURES
                },
            }
            for b, (s, e) in zip(bands, runs, strict=True)
        ],
        "post_stratification_factors": {
            measure: dict(
                zip((str(edge) for edge in edges), factors[measure], strict=True)
            )
            for measure in BAND_TARGET_MEASURES
        },
    }
    if min(run["records"] for run in audit["runs"]) < UK_DISCLOSURE_FLOOR:
        raise ValueError(
            "A merged band rests on fewer records than the disclosure floor."
        )
    return tuple(bands), audit


def _band_rows(bands: Sequence[ScottishPropertyBand]) -> list[list[Any]]:
    return [
        [
            band.lower,
            band.upper,
            band.count_share_base,
            band.amount_share_base,
            band.count_share_target,
            band.amount_share_target,
        ]
        for band in bands
    ]


BAND_ROW_COLUMNS = (
    "total_income_lower_bound",
    "total_income_upper_bound",
    "count_share_2023_24",
    "amount_share_2023_24",
    "count_share_calibration_year",
    "amount_share_calibration_year",
)


def _validated_bands(payload: Mapping[str, Any]) -> tuple[ScottishPropertyBand, ...]:
    if payload.get("kind") != SCOTTISH_PROPERTY_BAND_KIND:
        raise ValueError(f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: unexpected kind.")
    if payload.get("schema_version") != SCOTTISH_PROPERTY_BAND_SCHEMA_VERSION:
        raise ValueError(
            f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: unexpected schema version."
        )
    if list(payload.get("band_columns") or ()) != list(BAND_ROW_COLUMNS):
        raise ValueError(f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: unexpected band columns.")
    rows = payload.get("bands") or []
    bands = tuple(ScottishPropertyBand(*row) for row in rows)
    if len(bands) < 2:
        raise ValueError(f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: needs two bands or more.")
    if bands[0].lower is not None or bands[-1].upper is not None:
        raise ValueError(
            f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: the bands must run from no lower "
            "edge to no upper edge."
        )
    for below, above in zip(bands, bands[1:], strict=False):
        if below.upper is None or below.upper != above.lower:
            raise ValueError(f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: the bands must tile.")
    for measure in BAND_TARGET_MEASURES:
        for target in (False, True):
            values = [band.share(measure, target=target) for band in bands]
            if any(not (0 < value < 1) for value in values):
                raise ValueError(
                    f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: every share must lie in (0, 1)."
                )
            if not math.isclose(math.fsum(values), 1.0, rel_tol=0, abs_tol=1e-12):
                raise ValueError(
                    f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: {measure} shares must add to one."
                )
    if payload.get("bands_sha256") != payload_sha256(rows):
        raise ValueError(f"{SCOTTISH_PROPERTY_BAND_RESOURCE}: bands_sha256 is stale.")
    return bands


def scottish_property_band_payload(
    bands: Sequence[ScottishPropertyBand],
    *,
    inputs: Mapping[str, Any],
    parameters: Mapping[str, Any],
    built_on: str,
) -> dict[str, Any]:
    """The resource the tool commits."""

    rows = _band_rows(bands)
    payload = {
        "resource": SCOTTISH_PROPERTY_BAND_RESOURCE,
        "kind": SCOTTISH_PROPERTY_BAND_KIND,
        "schema_version": SCOTTISH_PROPERTY_BAND_SCHEMA_VERSION,
        "built_on": built_on,
        "generator": {
            "tool": SCOTTISH_PROPERTY_BAND_TOOL,
            "method": SCOTTISH_PROPERTY_BAND_METHOD,
        },
        "description": (
            "Microcosm-derived split of Scottish taxpayers with property "
            "income, and of their net property income, over merged SPI Table "
            "3.7 ranges of total income, from the SPI 2023-24 Public Use Tape "
            "(UK Data Service SN 9638). Each band's Scottish cells are set to "
            "the published UK Table 3.7 cell for the band, thin bands are "
            "merged until each has an effective sample size of at least "
            f"{MINIMUM_EFFECTIVE_SIZE:g}, and the split is moved to the "
            "calibration year by HMRC's Income Tax Liabilities Table 2.5 "
            "growth for each band. Shares of merged bands only; no record "
            f"counts ({TRACKING_ISSUE})."
        ),
        "inputs": dict(inputs),
        "parameters": dict(parameters),
        "band_columns": list(BAND_ROW_COLUMNS),
        "bands": rows,
        "bands_sha256": payload_sha256(rows),
    }
    _validated_bands(payload)
    return payload


def load_uk_scottish_property_band_shares() -> ScottishPropertyBandShares:
    """The committed band shares, checked."""

    text = (
        resources.files("microcosm.build.uk")
        .joinpath(SCOTTISH_PROPERTY_BAND_RESOURCE)
        .read_text(encoding="utf-8")
    )
    return ScottishPropertyBandShares.from_payload(json.loads(text))


def scottish_property_band_target_ids(
    bands: Sequence[ScottishPropertyBand],
) -> tuple[str, ...]:
    """Every band row's target id, the count rows first."""

    return tuple(
        f"{SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]}_{band_token(b.lower, b.upper)}"
        for measure in BAND_TARGET_MEASURES
        for b in bands
    )


def _band_filters(band: ScottishPropertyBand, *, key: str, name: str) -> list[dict]:
    filters = []
    if band.lower is not None:
        filters.append({key: name, "operator": ">=", "value": band.lower})
    if band.upper is not None:
        filters.append({key: name, "operator": "<", "value": band.upper})
    return filters


def _band_note(measure: str, band: ScottishPropertyBand, band_total: int) -> str:
    noun = "taxpayers with property income" if measure == "count" else "property income"
    edges = band_label(band.lower, band.upper)
    lowest = (
        " The lowest band also holds the few taxpayers below the personal "
        "allowance, as SPI Table 3.7's lowest range does (its note 8)."
        if band.lower is None
        else ""
    )
    return (
        f"One of the {band_total} bands that split Scotland's {noun} by total "
        f"income ({edges}; {TRACKING_ISSUE}). The total row's published cell "
        f"({SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]}: the Scottish Government's "
        "2023-24 outturn share of SPI 2023-24 Table 3.11's Scottish row over "
        "all ranges) is multiplied by the band's share, so the band rows add "
        "to the total row and the total stays as published. The share is "
        f"{SCOTTISH_PROPERTY_BAND_RESOURCE}'s, which "
        f"{SCOTTISH_PROPERTY_BAND_TOOL} tabulates from the SPI 2023-24 Public "
        "Use Tape (UK Data Service SN 9638): Scottish taxpayers (SCOT_TXP) "
        "with net income from property above zero, by Table 3.7's ranges of "
        "total income, each range set to the published UK Table 3.7 cell "
        "(above GBP 300,000 the tape's composite records count several times "
        "the published landlords), ranges merged until each band's effective "
        f"sample size is at least {MINIMUM_EFFECTIVE_SIZE:g}, and the split "
        "moved to the calibration year by HMRC's Income Tax Liabilities Table "
        "2.5 growth for each range, the UK growth that the UK Table 3.7 "
        "property rows and Scotland's Table 3.11 rows are uprated by. Sliced "
        "on the year's total income "
        f"({_TOTAL_INCOME_VARIABLE}) by the band's edges, half-open as the "
        f"SPI bands are.{lowest}"
    )


def scottish_property_band_contract_targets(
    shares_resource: ScottishPropertyBandShares,
    totals: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The contract's band rows, rendered from the resource and the totals.

    ``totals`` maps each measure to its total row's contract declaration.
    Each band row is its total row with the band's filters added and its one
    operand's weight multiplied by the band's share in the calibration year.
    """

    bands = shares_resource.bands
    rendered = []
    for measure in BAND_TARGET_MEASURES:
        total = totals[measure]
        if total.get("target_id") != SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]:
            raise ValueError(f"The {measure} total row is not the one declared.")
        operands = total.get("value_operands") or []
        if total.get("value_operation") != "linear_combination" or len(operands) != 1:
            raise ValueError(
                f"{total.get('target_id')}: a band row divides a total row of one "
                "linear_combination operand."
            )
        for band in bands:
            token = band_token(band.lower, band.upper)
            label = band_label(band.lower, band.upper)
            note = _band_note(measure, band, len(bands))
            row = copy.deepcopy(dict(total))
            row["target_id"] = f"{total['target_id']}_{token}"
            operand = row["value_operands"][0]
            operand["weight"] = float(operands[0]["weight"]) * band.share(measure)
            operand["label"] = f"{operands[0]['label']}, times the {label} band's share"
            row["measurement"]["filters"] = [
                *row["measurement"]["filters"],
                *_band_filters(band, key="concept", name=_TOTAL_INCOME_CONCEPT),
            ]
            policyengine = row["bindings"]["policyengine"]
            policyengine["metric_name"] = f"{policyengine['metric_name']}_{token}"
            policyengine["filters"] = [
                *policyengine["filters"],
                *_band_filters(band, key="variable", name=_TOTAL_INCOME_VARIABLE),
            ]
            policyengine["notes"] = note
            axiom = row["bindings"]["axiom"]
            axiom["metric_name"] = f"{axiom['metric_name']}_{token}"
            row["label"] = f"{total['label']}, total income {label}"
            row["selector_note"] = note
            rendered.append(row)
    return rendered


def scottish_property_band_unmapped_reason(measure: str) -> str:
    """The registry parity reason every band row of a measure gives."""

    noun = "taxpayers with property income" if measure == "count" else "property income"
    return (
        "No incumbent target: uk-data binds no Scottish property income row. "
        f"Scotland's {noun} by total income band: the published total of "
        f"{SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]} split by the SPI 2023-24 "
        f"Public Use Tape's shares ({SCOTTISH_PROPERTY_BAND_RESOURCE}), so the "
        "solve can no longer meet Scotland's total with the wrong landlords "
        f"({TRACKING_ISSUE})."
    )


def _is_band_row(target_id: str) -> bool:
    return target_id.startswith(
        tuple(f"{total}_" for total in SCOTTISH_PROPERTY_TOTAL_TARGETS.values())
    )


def _after_last_total(keys: Sequence[str]) -> int:
    totals = SCOTTISH_PROPERTY_TOTAL_TARGETS.values()
    missing = sorted(set(totals) - set(keys))
    if missing:
        raise ValueError(f"The contract lacks the total rows {missing}.")
    return max(list(keys).index(total) for total in totals) + 1


def contract_with_scottish_property_bands(
    contract: Mapping[str, Any], shares_resource: ScottishPropertyBandShares
) -> dict[str, Any]:
    """The contract with its band rows rendered from the resource.

    Any band rows the contract holds are dropped first, so the result is the
    same whatever bands it held. The rows go right after the total rows, and
    their registry parity entries right after the totals' entries: the
    contract keeps its national targets in the order of
    ``registry_parity.scope_target_ids``.
    """

    out = copy.deepcopy(dict(contract))
    kept = [
        target for target in out["targets"] if not _is_band_row(target["target_id"])
    ]
    by_id = {target["target_id"]: target for target in kept}
    totals = {
        measure: by_id[SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]]
        for measure in BAND_TARGET_MEASURES
    }
    rows = scottish_property_band_contract_targets(shares_resource, totals)
    at = _after_last_total([target["target_id"] for target in kept])
    out["targets"] = [*kept[:at], *rows, *kept[at:]]

    reasons = {
        f"{SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]}_{band_token(b.lower, b.upper)}": (
            scottish_property_band_unmapped_reason(measure)
        )
        for measure in BAND_TARGET_MEASURES
        for b in shares_resource.bands
    }
    if list(reasons) != [row["target_id"] for row in rows]:
        raise AssertionError("Band row ids and parity entries are out of step.")
    parity = out["registry_parity"]
    declarations = [
        (target_id, reason)
        for target_id, reason in parity["unmapped_declarations"].items()
        if not _is_band_row(target_id)
    ]
    at = _after_last_total([target_id for target_id, _ in declarations])
    parity["unmapped_declarations"] = dict(
        [*declarations[:at], *reasons.items(), *declarations[at:]]
    )
    scope = [
        target_id
        for target_id in parity["scope_target_ids"]
        if not _is_band_row(target_id)
    ]
    at = _after_last_total(scope)
    parity["scope_target_ids"] = [*scope[:at], *reasons, *scope[at:]]
    return out


def render_contract(contract: Mapping[str, Any]) -> str:
    """The committed text of ``uk_population_targets.json``."""

    return json.dumps(contract, indent=2, ensure_ascii=False) + "\n"


def _predicate_text(predicate: str) -> str:
    """One measurement filter (``_filter_set``'s JSON form), in words."""

    clause = json.loads(predicate)
    if set(clause) == {"concept", "equals"}:
        return f"{clause['concept']} = {clause['equals']}"
    if set(clause) == {"concept", "operator", "value"}:
        return f"{clause['concept']} {clause['operator']} {clause['value']}"
    return predicate


def scottish_property_band_relations(
    targets: Mapping[str, Mapping[str, Any]],
    declarations: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """The subset relation each band row needs, one per row it overlaps.

    The cross-grain coverage check refuses two targets at different grains
    whose populations overlap (same concept, entity and mapping, one filter
    set inside the other) unless ``relations`` says how they stand
    (:func:`microcosm.build.uk_runtime.cross_grain_declarations.uk_cross_grain_overlap_candidates`).
    A band row applies its total row's filters and a range of total income,
    so a row it overlaps by narrowing is a broader population: the band row
    is the part, the other row the whole, and
    :func:`microcosm.build.uk_runtime.national_reconciliation.assert_uk_subset_relations`
    tests part <= whole on the compiled values. SPI Table 3.11's regional
    rows of taxpayers by total income are such rows wherever a band shares
    both edges with them. An overlap the band row does not narrow, a
    narrower row or another band row, refuses: no rule here says how those
    stand.
    """

    order = {target_id: index for index, target_id in enumerate(targets)}
    relations: list[dict[str, Any]] = []
    for left, right in uk_cross_grain_overlap_candidates(targets, declarations):
        bands = [target_id for target_id in (left, right) if _is_band_row(target_id)]
        if not bands:
            continue
        part, whole = (left, right) if _is_band_row(left) else (right, left)
        part_filters = _filter_set(targets[part])
        whole_filters = _filter_set(targets[whole])
        if len(bands) == 2 or not whole_filters < part_filters:
            raise ValueError(
                f"{part!r} overlaps {whole!r} across grains without narrowing it, "
                "so no subset relation follows; extend "
                "scottish_property_band_relations for this case."
            )
        added = " and ".join(
            sorted(
                _predicate_text(predicate) for predicate in part_filters - whole_filters
            )
        )
        relations.append(
            {
                "targets": sorted((part, whole)),
                "relation": "subset",
                "part": part,
                "whole": whole,
                "reason": (
                    f"The part applies every filter of the whole and adds {added}, "
                    "so it counts part of the whole's population; part <= whole "
                    f"({TRACKING_ISSUE}: Scotland's property income split by total "
                    "income)."
                ),
            }
        )
    return sorted(
        relations, key=lambda relation: (order[relation["part"]], relation["whole"])
    )


def declarations_with_scottish_property_band_relations(
    declarations: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """The cross-grain declarations with the band rows' relations derived afresh.

    Every relation that names a band row is dropped first and the derived
    ones are appended, so the result is the same whatever relations the
    declarations held.
    """

    out = copy.deepcopy(dict(declarations))
    out["relations"] = [
        relation
        for relation in out["relations"]
        if not any(_is_band_row(str(target_id)) for target_id in relation["targets"])
    ]
    targets = {target["target_id"]: target for target in contract["targets"]}
    out["relations"].extend(scottish_property_band_relations(targets, out))
    return out


def render_declarations(declarations: Mapping[str, Any]) -> str:
    """The committed text of ``uk/cross_grain_declarations.json``."""

    return json.dumps(declarations, indent=2, ensure_ascii=False) + "\n"
