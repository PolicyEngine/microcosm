"""UK firm input ratios centred on the ONS Supply and Use Tables (opt-in).

The paper generator draws each firm's input costs as turnover times a ratio
``0.2 + Beta(4, 2) * 0.6`` with sector tilts, noise and a clamp to
``[0.1, 0.95]``, centred near 0.6 in every section. This module re-centres
that draw on each SIC section's cost structure in the ONS Supply and Use
Tables 2024 (Blue Book 2026, ``tests/fixtures/uk/firm_sut_industry_2024``),
the first source of tier 2.

How the whole-economy tables line up with the generated firms
------------------------------------------------------------
The generated population is the ONS VAT/PAYE frame, mostly market firms, and
its turnover covers about 57% of SUT output, from 2% of section O to more
than all of section G. SUT section *totals* are therefore not solve targets;
only *ratios* are used, as draw centres:

- the target input ratio of section ``s`` is ``1 - phi_s * (1 - IC_s / Y_s)``,
  where ``IC_s`` is intermediate consumption at purchasers' prices and ``Y_s``
  output at basic prices, both from the use table's industry accounts;
- ``phi_s`` is 1 except in section G. A trader's turnover is gross sales,
  but SUT trade output is the margin: goods bought for resale are netted out
  of both. ``phi_G = Y_G / (M / mu + (Y_G - M))`` rescales G's value added
  from output to gross sales, where ``M`` is distributors' trading margins on
  the goods that bear them and ``mu = M / supply`` their average margin rate
  (supply table). It is an assumption: margins are not split by wholesale,
  retail and motor trade, and ``M / mu`` stands for the purchasers' value of
  goods sold through trade. Supply at purchasers' prices includes product
  taxes and goods not sold through distributors, so it probably overstates
  trade's gross sales and so the G target. This is an industry-basis
  definition; #1786's report-only ``firm_sut_input_ratio`` column uses a
  product basis with ABS gross turnover for G, so the two differ;
- the imputed rent of owner-occupiers (``L68A``), households as employers
  (section T) and taxes less subsidies on production are left out;
- sections K, O, P and Q keep their SUT centres but are flagged ``assumed``:
  their tables are whole-industry (non-market output, FISIM), while frame
  firms are their market fringe.

How the draw is re-centred
--------------------------
The existing draw is kept, with the same random numbers, so thinning and
employment are identical with the flag on or off; only input costs, VAT
liability and the solved weights change. With ``raw`` the paper's draw
before its clamp, each row's ratio becomes
``r = 1 - phi_s * (1 - clamp(raw + delta_s, 0.1, 0.95))``, and the one shift
``delta_s`` per section is found by bisection on the full pre-thinning frame
(unit weights) so that the section's turnover-weighted input ratio equals its
target. Dispersion is the paper's (SUT publishes none), shrunk by ``phi_G``
in trade.

Compensation of employees and gross operating surplus are report-only
checks (:func:`uk_firm_sut_cost_checks`), never targets or scalings.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "UK_FIRM_SUT_ACCOUNTS_FILE",
    "UK_FIRM_SUT_ASSUMED_SECTIONS",
    "UK_FIRM_SUT_EXCLUDED_SECTIONS",
    "UK_FIRM_SUT_MARGINS_FILE",
    "UK_FIRM_SUT_STATUS",
    "UKFirmSUTSource",
    "read_uk_firm_sut_source",
    "sut_centred_input_ratios",
    "uk_firm_sut_cost_checks",
    "uk_firm_sut_input_ratio_fit",
]

UK_FIRM_SUT_ACCOUNTS_FILE = "sut_industry_accounts.csv"
UK_FIRM_SUT_MARGINS_FILE = "sut_trade_margins.csv"
#: The input ratios' status: centred on published ratios, with an assumed
#: trade adjustment and the paper's assumed dispersion.
UK_FIRM_SUT_STATUS = "assumed"
#: Sections with no firm-side centre: households as employers.
UK_FIRM_SUT_EXCLUDED_SECTIONS = frozenset({"T"})
#: Sections whose SUT tables are whole-industry (non-market output, FISIM)
#: while frame firms are their market fringe: centred, but outside the
#: headline fit.
UK_FIRM_SUT_ASSUMED_SECTIONS = frozenset({"K", "O", "P", "Q"})
#: The paper draw's clamp on the ratio before the trade rescaling.
_RATIO_LOWER = 0.1
_RATIO_UPPER = 0.95
_BISECTION_STEPS = 80


@dataclass(frozen=True)
class UKFirmSUTSource:
    """Section cost ratios from the SUT industry accounts, with the trade scale.

    ``sections`` holds, per SIC section A-S, output, intermediate
    consumption, compensation of employees and gross operating surplus with
    mixed income (pounds million, imputed rent excluded); ``phi`` the
    gross-sales scale per section (1 outside G); ``target_input_ratio`` the
    turnover-weighted input ratio each section's draw is centred on.
    """

    sections: pd.DataFrame
    phi: Mapping[str, float]
    target_input_ratio: Mapping[str, float]
    margins: Mapping[str, float]
    sha256: Mapping[str, str] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        """The JSON-safe parameters a build receipt records."""

        return {
            "status": UK_FIRM_SUT_STATUS,
            "phi": {k: round(v, 6) for k, v in self.phi.items() if v != 1.0},
            "trade_margins": dict(self.margins),
            "target_input_ratio": {
                k: round(v, 6) for k, v in sorted(self.target_input_ratio.items())
            },
            "assumed_sections": sorted(UK_FIRM_SUT_ASSUMED_SECTIONS),
            "excluded": ["L68A imputed rent", "section T", "taxes on production"],
        }


def read_uk_firm_sut_source(directory: str | Path) -> UKFirmSUTSource:
    """Read the SUT industry fixture and derive each section's centre."""

    directory = Path(directory)
    accounts_path = directory / UK_FIRM_SUT_ACCOUNTS_FILE
    margins_path = directory / UK_FIRM_SUT_MARGINS_FILE
    accounts = pd.read_csv(accounts_path, dtype={"industry_code": str})
    imputed = accounts["imputed_rent"].astype(str).str.lower().eq("true")
    accounts = accounts.loc[~imputed]
    columns = {
        "output_basic_prices": "output",
        "intermediate_consumption": "ic",
        "compensation_of_employees": "coe",
        "gross_operating_surplus_mixed_income": "gos_mi",
    }
    sections = (
        accounts.groupby("sic_section")[list(columns)]
        .sum()
        .rename(columns=columns)
        .astype(np.float64)
    )
    sections = sections.loc[~sections.index.isin(UK_FIRM_SUT_EXCLUDED_SECTIONS)]
    if (sections["output"] <= 0).any():
        raise ValueError("Every SUT section needs positive output.")
    with margins_path.open(newline="", encoding="utf-8") as handle:
        (row,) = list(csv.DictReader(handle))
    margin = float(row["distributors_margins"])
    supply = float(row["total_supply_purchasers_prices"])
    if not 0 < margin < supply:
        raise ValueError("SUT trade margins must be positive and below supply.")
    rate = margin / supply
    output_g = float(sections.loc["G", "output"])
    phi = {section: 1.0 for section in sections.index}
    phi["G"] = float(output_g / (margin / rate + (output_g - margin)))
    target = {
        section: float(
            1.0
            - phi[section]
            * (1.0 - sections.loc[section, "ic"] / sections.loc[section, "output"])
        )
        for section in sections.index
    }
    return UKFirmSUTSource(
        sections=sections,
        phi=MappingProxyType(phi),
        target_input_ratio=MappingProxyType(target),
        margins=MappingProxyType(
            {
                "distributors_margins_gbp_million": margin,
                "margin_bearing_supply_gbp_million": supply,
                "margin_rate": rate,
            }
        ),
        sha256=MappingProxyType(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (accounts_path, margins_path)
            }
        ),
    )


def _section_ratio(
    raw: np.ndarray, turnover: np.ndarray, delta: float, phi: float
) -> float:
    shifted = np.clip(raw + delta, _RATIO_LOWER, _RATIO_UPPER)
    ratio = 1.0 - phi * (1.0 - shifted)
    return float(np.dot(turnover, ratio) / turnover.sum())


def sut_centred_input_ratios(
    raw: np.ndarray,
    turnover: np.ndarray,
    sections: np.ndarray,
    source: UKFirmSUTSource,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Re-centre the paper's raw input-ratio draw on each section's SUT target.

    ``raw`` is the paper's ratio before its clamp, one per row; ``turnover``
    the rows' turnover (only positive turnover counts toward a section's
    ratio); ``sections`` their SIC section letters. A section with no SUT
    centre keeps the paper's clamped ratio. Returns the ratios and a record
    with each section's shift, its achieved ratio and the share of its rows
    the clamp holds.
    """

    raw = np.asarray(raw, dtype=np.float64)
    turnover = np.asarray(turnover, dtype=np.float64)
    sections = np.asarray(sections).astype(str)
    if not raw.shape == turnover.shape == sections.shape:
        raise ValueError("raw, turnover and sections must align.")
    ratios = np.clip(raw, _RATIO_LOWER, _RATIO_UPPER)
    record: dict[str, Any] = {}
    for section, target in sorted(source.target_input_ratio.items()):
        rows = (sections == section) & (turnover > 0)
        if not rows.any():
            continue
        phi = float(source.phi[section])
        lo, hi = -1.0, 1.0
        for _ in range(_BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            if _section_ratio(raw[rows], turnover[rows], mid, phi) < target:
                lo = mid
            else:
                hi = mid
        delta = 0.5 * (lo + hi)
        achieved = _section_ratio(raw[rows], turnover[rows], delta, phi)
        if abs(achieved - target) > 1e-6:
            raise ValueError(
                f"SUT input ratio target {target:.4f} for section {section} is "
                f"out of the draw's reach (best {achieved:.4f}); the clamp to "
                f"[{_RATIO_LOWER}, {_RATIO_UPPER}] and phi {phi:.4f} bound it."
            )
        shifted = raw[rows] + delta
        ratios[rows] = 1.0 - phi * (1.0 - np.clip(shifted, _RATIO_LOWER, _RATIO_UPPER))
        record[section] = {
            "target_input_ratio": round(float(target), 6),
            "achieved_input_ratio": round(achieved, 6),
            "delta": round(delta, 6),
            "phi": round(phi, 6),
            "clamped_share": round(
                float(np.mean((shifted <= _RATIO_LOWER) | (shifted >= _RATIO_UPPER))),
                6,
            ),
            "rows": int(rows.sum()),
        }
    return ratios, record


def uk_firm_sut_input_ratio_fit(
    turnover: np.ndarray,
    inputs: np.ndarray,
    weights: np.ndarray,
    sections: np.ndarray,
    source: UKFirmSUTSource,
) -> pd.DataFrame:
    """Weighted input ratio by section against its SUT target."""

    frame = pd.DataFrame(
        {
            "section": np.asarray(sections).astype(str),
            "turnover": np.asarray(turnover, dtype=np.float64)
            * np.asarray(weights, dtype=np.float64),
            "inputs": np.asarray(inputs, dtype=np.float64)
            * np.asarray(weights, dtype=np.float64),
        }
    )
    grouped = frame.groupby("section")[["turnover", "inputs"]].sum()
    grouped = grouped.loc[grouped.index.isin(list(source.target_input_ratio))]
    grouped["model_input_ratio"] = grouped["inputs"] / grouped["turnover"]
    grouped["target_input_ratio"] = [
        source.target_input_ratio[s] for s in grouped.index
    ]
    grouped["abs_error"] = (
        grouped["model_input_ratio"] - grouped["target_input_ratio"]
    ).abs()
    grouped["assumed"] = grouped.index.isin(list(UK_FIRM_SUT_ASSUMED_SECTIONS))
    return grouped.reset_index()


def uk_firm_sut_cost_checks(
    turnover: np.ndarray,
    inputs: np.ndarray,
    paybill: np.ndarray,
    weights: np.ndarray,
    sections: np.ndarray,
    source: UKFirmSUTSource,
    *,
    wages_to_compensation: float,
) -> pd.DataFrame:
    """Report-only compensation and surplus shares by section against SUT.

    Model compensation is ``paybill / wages_to_compensation`` (paybill is
    gross pay; D.1 adds employers' social contributions), and the model's
    derived surplus is ``turnover - inputs - compensation``. Both are shares
    of turnover; SUT's are shares of output scaled by ``phi`` to gross sales.
    GOS includes mixed income, so sections with many self-employed can show
    a model surplus above the target. Also reports each section's weighted
    share of firms with a negative derived surplus, among firms with positive
    turnover (the appended zero-turnover traders are left out of that share).
    """

    weights = np.asarray(weights, dtype=np.float64)
    turnover = np.asarray(turnover, dtype=np.float64)
    compensation = np.asarray(paybill, dtype=np.float64) / wages_to_compensation
    surplus = turnover - np.asarray(inputs, dtype=np.float64) - compensation
    frame = pd.DataFrame(
        {
            "section": np.asarray(sections).astype(str),
            "w": weights,
            "turnover": turnover * weights,
            "compensation": compensation * weights,
            "surplus": surplus * weights,
            "negative": ((surplus < 0) & (turnover > 0)) * weights,
            "w_trading": (turnover > 0) * weights,
        }
    )
    grouped = frame.groupby("section")[
        ["w", "w_trading", "turnover", "compensation", "surplus", "negative"]
    ].sum()
    grouped = grouped.loc[grouped.index.isin(list(source.sections.index))]
    sut = source.sections.loc[grouped.index]
    phi = np.array([source.phi[s] for s in grouped.index])
    out = pd.DataFrame(
        {
            "section": grouped.index,
            "model_compensation_share": grouped["compensation"] / grouped["turnover"],
            "sut_compensation_share": (sut["coe"] / sut["output"]).to_numpy() * phi,
            "model_surplus_share": grouped["surplus"] / grouped["turnover"],
            "sut_surplus_share": (sut["gos_mi"] / sut["output"]).to_numpy() * phi,
            "negative_surplus_share": grouped["negative"] / grouped["w_trading"],
        }
    )
    return out.reset_index(drop=True)
