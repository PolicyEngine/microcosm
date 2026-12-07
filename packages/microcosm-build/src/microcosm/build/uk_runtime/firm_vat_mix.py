"""UK firm VAT purchase and sales mix from the Supply and Use Tables (opt-in).

Tier 2, step 2. The paper scores every firm's VAT on wholly standard-rated
turnover with input VAT at 20% of input costs. With this mix the solve scores
each candidate firm's liability if registered on its SIC section's split of
sales into standard-, reduced-, zero-rated and exempt supplies, and its input
VAT at the section's effective rate on business purchases, recovered in the
section's taxable proportion. The section figures come from the ONS Supply
and Use Tables 2024 (Blue Book 2026) read through the hand-written VAT Act
1994 treatment table of ``firm_vat_composition.py`` (#1786). The mix is a
rule input only: no draw changes, no new solve target is added, and HMRC VAT
by sector stays held out.

**One source.** Everything here is the SUT (product uses, the intermediate
consumption matrix, dwellings GFCF, trade margins and industry accounts).
The VATA treatment table is method, pinned by sha256
(:data:`UK_FIRM_VAT_TREATMENT_SHA256`). Unlike #1786's report columns, no ABS
figure is read: section G is rebuilt on the SUT alone.

**Sections other than G** take #1786's product shares (each product's sales
to households, other domestic buyers and exports, each at its buyer's
treatment), weighted by SUT domestic output, and the input VAT rate
weighted by intermediate consumption over the section's industries.

**Section G (trade)** is on gross sales, as in step 1 (``firm_sut_ratio``):
gross sales are ``M / mu + (Y_G - M)``, with ``M`` distributors' margins on
goods, ``mu`` their average rate and ``Y_G`` trade output. Its sales mix uses
domestic demand only (goods exports are assumed not routed through
distributors): motor trade (G45) is standard; wholesale (G46) takes the mix
of other domestic demand for goods; retail (G47) the mix of household demand
for goods; the three are weighted by SUT domestic output. Goods bought for
resale (gross sales less trade output) carry the rate they are sold at
(pass-through, from the law), and trade's own intermediate consumption its
SUT rate. These are assumptions.

**Recovery** mirrors policyengine-uk's partial exemption: the recoverable
share is ``taxable / (taxable + exempt)`` with taxable = standard + reduced
+ zero, rounded up to whole percent (to four decimals when monthly input VAT
is above £400,000), 1 with no supplies, clipped to [0, 1]. De minimis and the
flat rate scheme are not applied. :func:`uk_firm_vat_mix_liability` is the
test double the fit report scores VAT with.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime import firm_vat_composition as _vc
from microcosm.build.uk_runtime.firm_consumption import read_uk_firm_supply_use_source
from microcosm.build.uk_runtime.firm_sut_ratio import read_uk_firm_sut_source

__all__ = [
    "UK_FIRM_VAT_MIX_STATUS",
    "UK_FIRM_VAT_MIX_SUPPLY_COLUMNS",
    "UK_FIRM_VAT_TREATMENT_SHA256",
    "UKFirmVATMixSource",
    "compose_uk_firm_vat_mix",
    "read_uk_firm_vat_mix_source",
    "uk_firm_vat_mix_liability",
    "uk_firm_vat_recovery_share",
]

UK_FIRM_VAT_MIX_STATUS = "assumed"
#: The treatment table the mix was designed and pre-registered on.
UK_FIRM_VAT_TREATMENT_SHA256 = (
    "8851ac7bc00404b90bab5ae3e7558f3139a663397f4a09a2cb3f0552c3315bf2"
)
#: Treatment -> policyengine-uk supply column the mix writes.
UK_FIRM_VAT_MIX_SUPPLY_COLUMNS: Mapping[str, str] = MappingProxyType(
    {
        "standard": "firm_standard_rated_supplies",
        "reduced": "firm_reduced_rated_supplies",
        "zero": "firm_zero_rated_supplies",
        "exempt": "firm_exempt_supplies",
    }
)
_TREATMENTS = ("standard", "reduced", "zero", "exempt")
_FILES = (
    _vc.UK_FIRM_VAT_TREATMENT_FILE,
    _vc.UK_FIRM_VAT_INT_CON_FILE,
    _vc.UK_FIRM_VAT_DWELLINGS_FILE,
)
#: Monthly input VAT above which pe-uk rounds the recovery share to four
#: decimals instead of whole percent.
_FINE_ROUNDING_MONTHLY_INPUT_VAT = 400_000.0


@dataclass(frozen=True)
class UKFirmVATMixSource:
    """Section VAT shares and input VAT rates, from the SUT alone.

    ``shares`` is indexed by SIC section with columns ``standard``,
    ``reduced``, ``zero``, ``exempt`` (summing to 1) and ``input_vat_rate``.
    ``trade`` records how section G was built.
    """

    shares: pd.DataFrame
    trade: Mapping[str, float]
    sha256: Mapping[str, str] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        """The JSON-safe parameters a build receipt records."""

        return {
            "status": UK_FIRM_VAT_MIX_STATUS,
            "treatment_sha256": UK_FIRM_VAT_TREATMENT_SHA256,
            "sections": {
                s: {k: round(float(v), 6) for k, v in row.items()}
                for s, row in self.shares.iterrows()
            },
            "trade": {k: round(float(v), 6) for k, v in self.trade.items()},
        }


def read_uk_firm_vat_mix_source(
    vat_composition_dir: str | Path,
    consumption_dir: str | Path,
    sut_industry_dir: str | Path,
) -> UKFirmVATMixSource:
    """Build the section mix from the SUT fixtures, reading no ABS file.

    Raises ``ValueError`` when a file differs from its provenance, when the
    treatment table differs from the pinned one, or when a section's shares
    do not sum to 1.
    """

    directory = Path(vat_composition_dir)
    provenance = json.loads((directory / "provenance.json").read_text())
    hashes: dict[str, str] = {}
    for name in _FILES:
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if provenance["files"][name]["sha256"] != digest:
            raise ValueError(f"{name} sha256 differs from provenance.json.")
        hashes[name] = digest
    if hashes[_vc.UK_FIRM_VAT_TREATMENT_FILE] != UK_FIRM_VAT_TREATMENT_SHA256:
        raise ValueError(
            "vat_product_treatment.csv differs from the treatment table step 2 was "
            "pre-registered on; a change to it is a post-hoc change."
        )
    supply_use = read_uk_firm_supply_use_source(consumption_dir)
    treatment = pd.read_csv(directory / _vc.UK_FIRM_VAT_TREATMENT_FILE, dtype=str)
    _vc._validate_treatment(treatment, set(supply_use.uses.index))
    source = _vc.UKFirmVATCompositionSource(
        treatment=treatment,
        intermediate=pd.read_csv(directory / _vc.UK_FIRM_VAT_INT_CON_FILE),
        dwellings_gfcf_gbp_million=float(
            pd.read_csv(directory / _vc.UK_FIRM_VAT_DWELLINGS_FILE)[
                "dwellings_gfcf_gbp_million"
            ].iloc[0]
        ),
        abs_turnover=pd.DataFrame(),
        relief_costs=pd.DataFrame(),
        supply_use=supply_use,
        sha256={},
    )
    sut = read_uk_firm_sut_source(sut_industry_dir)
    products = _vc.uk_firm_vat_product_shares(source)
    sections = supply_use.divisions[["product_code", "sic_section"]].drop_duplicates()
    sections = sections[sections["product_code"].isin(products.index)]
    rows: dict[str, dict[str, float]] = {}
    for section, group in sections.groupby("sic_section"):
        p = products.loc[group["product_code"]]
        weights = p["domestic_output"]
        row = {k: float(np.average(p[k], weights=weights)) for k in _TREATMENTS}
        ic = p["intermediate_consumption"]
        row["input_vat_rate"] = (
            float(np.average(p["input_vat_rate"].fillna(0.0), weights=ic))
            if ic.sum() > 0
            else 0.0
        )
        rows[str(section)] = row

    # Section G on the SUT alone: domestic demand, SUT weights, pass-through.
    uses = supply_use.uses
    goods = _vc._goods(uses)
    wholesale = np.zeros(4)
    mass = 0.0
    for g in goods:
        domestic = float(uses.loc[g, list(_vc._WHOLESALE_DOMESTIC)].clip(lower=0).sum())
        wholesale += domestic * _vc._vector(source, g, "other", nested=True)
        mass += domestic
    mixes = {
        "CPA_G45": _vc._vector(source, "CPA_G45", "all"),
        "CPA_G46": wholesale / mass,
        "CPA_G47": _vc._vector(source, "CPA_G47", "all"),
    }
    trade = products.loc[list(mixes)]
    weights = trade["domestic_output"] / trade["domestic_output"].sum()
    mix = sum(weights[p] * mixes[p] for p in mixes)
    sale_rate = (
        _vc.UK_FIRM_VAT_STANDARD_RATE * mix[0] + _vc.UK_FIRM_VAT_REDUCED_RATE * mix[1]
    )
    own_rate = float(
        np.average(trade["input_vat_rate"], weights=trade["intermediate_consumption"])
    )
    output_g = float(sut.sections.loc["G", "output"])
    ic_g = float(sut.sections.loc["G", "ic"])
    margin = float(sut.margins["distributors_margins_gbp_million"])
    rate = float(sut.margins["margin_rate"])
    gross = margin / rate + (output_g - margin)
    resold = gross - output_g
    rows["G"] = dict(zip(_TREATMENTS, map(float, mix), strict=True)) | {
        "input_vat_rate": (resold * sale_rate + ic_g * own_rate) / (resold + ic_g)
    }
    frame = pd.DataFrame(rows).T.sort_index()
    frame.index.name = "sic_section"
    if not np.allclose(frame[list(_TREATMENTS)].sum(axis=1), 1.0, atol=1e-9):
        raise ValueError("VAT mix section shares do not sum to 1.")
    return UKFirmVATMixSource(
        shares=frame,
        trade=MappingProxyType(
            {
                "gross_sales_gbp_million": gross,
                "goods_resold_gbp_million": resold,
                "sale_rate": float(sale_rate),
                "own_input_vat_rate": own_rate,
                **{f"weight_{p}": float(weights[p]) for p in mixes},
            }
        ),
        sha256=MappingProxyType(hashes | dict(supply_use.sha256) | dict(sut.sha256)),
    )


def compose_uk_firm_vat_mix(
    candidates: pd.DataFrame, source: UKFirmVATMixSource
) -> pd.DataFrame:
    """The candidate table with supplies and input VAT from the section mix.

    Writes the four ``UK_FIRM_VAT_MIX_SUPPLY_COLUMNS`` as each row's section
    shares of ``firm_turnover`` and ``firm_input_vat`` as the section rate
    times ``firm_input_costs``. A section with no mix raises ``ValueError``.
    """

    sections = candidates["firm_sic_section"].astype(str)
    missing = sorted(set(sections) - set(source.shares.index))
    if missing:
        raise ValueError(f"No VAT mix for sections {missing}.")
    rows = source.shares.reindex(sections.to_numpy())
    turnover = candidates["firm_turnover"].to_numpy(np.float64)
    out = candidates.copy()
    for key, column in UK_FIRM_VAT_MIX_SUPPLY_COLUMNS.items():
        out[column] = turnover * rows[key].to_numpy(np.float64)
    out["firm_input_vat"] = rows["input_vat_rate"].to_numpy(np.float64) * out[
        "firm_input_costs"
    ].to_numpy(np.float64)
    return out


def uk_firm_vat_recovery_share(
    taxable: np.ndarray, exempt: np.ndarray, input_vat: np.ndarray
) -> np.ndarray:
    """policyengine-uk's partial exemption recovery share, per firm."""

    taxable = np.asarray(taxable, dtype=np.float64)
    exempt = np.asarray(exempt, dtype=np.float64)
    input_vat = np.asarray(input_vat, dtype=np.float64)
    total = taxable + exempt
    raw = np.divide(taxable, total, out=np.ones_like(total), where=total > 0)
    fine = input_vat / 12.0 > _FINE_ROUNDING_MONTHLY_INPUT_VAT
    scale = np.where(fine, 10_000.0, 100.0)
    rounded = np.ceil(raw * scale - 1e-6) / scale
    rounded = np.where(total > 0, rounded, 1.0)
    return np.clip(rounded, 0.0, 1.0)


def uk_firm_vat_mix_liability(table: pd.DataFrame) -> np.ndarray:
    """Net VAT liability if registered under the mix, in pounds (test double).

    ``0.20 * standard + 0.05 * reduced - input VAT * recovery share``, with
    the recovery share of :func:`uk_firm_vat_recovery_share`.
    """

    standard = table["firm_standard_rated_supplies"].to_numpy(np.float64)
    reduced = table["firm_reduced_rated_supplies"].to_numpy(np.float64)
    zero = table["firm_zero_rated_supplies"].to_numpy(np.float64)
    exempt = table["firm_exempt_supplies"].to_numpy(np.float64)
    input_vat = table["firm_input_vat"].to_numpy(np.float64)
    recovery = uk_firm_vat_recovery_share(standard + reduced + zero, exempt, input_vat)
    return (
        _vc.UK_FIRM_VAT_STANDARD_RATE * standard
        + _vc.UK_FIRM_VAT_REDUCED_RATE * reduced
        - input_vat * recovery
    )
