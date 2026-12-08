"""The VAT mix level against HMRC, term by term (tier 2 step T9, check only).

Step 2's SUT mix, scored on BPE-anchored turnover (step 3c's cell Tm), puts
net VAT above HMRC, although a rule that reclaims import VAT and charges none
should sit below it. This module writes the difference as an account,

    H = M + a1 + a2 + a3 + a4 + a6 + u,

with H HMRC's net liability over all eight turnover bands with section O
taken out, M the mix's, each ``a`` a named term with a fixed sign and range
rule, and ``u`` the unexplained residual. It judges the 8 December bar on the
account (clauses B1-B4) and computes the what-ifs the pre-registration names:
the retail/wholesale tilt (a8) and the taxable share by industry group (a10).

Nothing here moves a weight, a column or a receipt, and the build does not
import this module. The functions take fixtures, saved aggregate tables and
kept tables and return figures; the report tool supplies them.

Sources:

* HMRC Annual UK VAT Statistics 2024-25, Tables 1a and 9 only, as constants
  (:data:`HMRC_VAT_TABLE_1A`, :data:`HMRC_VAT_TABLE_9`) with the ODS sha256.
* The held fixtures of step 2 (SUT product uses, intermediate consumption,
  dwellings GFCF, the VAT Act treatment table), step 1 (SUT industry
  accounts) and step 4 (ABS), and HMRC's liability by band and by sector.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime import firm_vat_composition as _vc
from microcosm.build.uk_runtime.firm_consumption import read_uk_firm_supply_use_source
from microcosm.build.uk_runtime.firm_generation import (
    HMRC_BAND_COLUMNS,
    VAT_LIABILITY_BANDS_CALIBRATED,
)
from microcosm.build.uk_runtime.firm_vat_mix import uk_firm_vat_recovery_share
from microcosm.build.uk_runtime.firm_vat_target_spec import (
    UK_FIRM_O_TRADE_SECTOR,
    uk_firm_o_out_band_targets,
)

#: HMRC Annual UK VAT Statistics 2024-25 (ODS), read once into the notes.
HMRC_VAT_ODS_SHA256 = "03593a96d41bc91a7471a96ec2253efa34b21ed080484bb21a4b876391c93f06"
#: Table 1a, VAT receipts by financial year, £m: payments, repayments, import
#: VAT, net home VAT, total.
HMRC_VAT_TABLE_1A: Mapping[str, Mapping[str, float]] = {
    "2019-20": {
        "payments": 189_500.0,
        "repayments": -92_000.0,
        "import_vat": 32_400.0,
        "home_vat": 97_500.0,
        "total": 129_900.0,
    },
    "2024-25": {
        "payments": 275_200.0,
        "repayments": -113_500.0,
        "import_vat": 9_250.0,
        "home_vat": 161_700.0,
        "total": 171_000.0,
    },
}
#: Table 9, input tax, output tax and net home VAT liability, £m.
HMRC_VAT_TABLE_9: Mapping[str, Mapping[str, float]] = {
    "2019-20": {"input_tax": 564_900.0, "output_tax": 674_100.0, "net": 109_100.0},
    "2024-25": {"input_tax": 726_700.0, "output_tax": 903_800.0, "net": 177_100.0},
}

STANDARD_RATE = _vc.UK_FIRM_VAT_STANDARD_RATE
REDUCED_RATE = _vc.UK_FIRM_VAT_REDUCED_RATE
BANDS: tuple[str, ...] = tuple(HMRC_BAND_COLUMNS)
CALIBRATED_BANDS: tuple[str, ...] = tuple(VAT_LIABILITY_BANDS_CALIBRATED)
UNCALIBRATED_BANDS: tuple[str, ...] = tuple(
    b for b in BANDS if b not in CALIBRATED_BANDS
)
BAND_PREFIX = "hmrc_vat_liability/"

#: Frozen goods method (3c section 4.6): the final uses sent through G.
FINAL_USE_COLUMNS: tuple[str, ...] = (
    "households",
    "npish",
    "central_government",
    "local_government",
    "gfcf",
    "valuables",
    "changes_in_inventories",
)
GOODS_SECTIONS = ("A", "B", "C")
#: The trade product the dwellings fixture belongs to.
CONSTRUCTION_PRODUCT = "CPA_F41, F42 & F43"

#: Section 5: the bar's clauses.
B1_RESIDUAL_SHARE = 0.05
B2_INTERVAL_SHARE = 0.10
B3_PINNED_SHARE = 0.025
B4_BAND_SHARE = 0.15
B4_BAND_FLOOR_M = 1_000.0
#: Section 4, a8 and a10.
TILT_DRIVES_SHARE = 0.025
RHO_PERMITS = 0.5
SHORT_GROUPS: tuple[str, ...] = ("86-88", "64-66", "84", "85")
#: Amendment 1: P6 rules.
P6_EXCLUDE_GAP = 0.02
P6_WIDEN = 0.01
P6_EXCLUDED_SHARE = 0.10

#: Industry group -> SIC sections, for a10 (G's groups use division mixes).
GROUP_SECTIONS: Mapping[str, tuple[str, ...]] = {
    "01-03": ("A",),
    "05-39": ("B", "C", "D", "E"),
    "41-43": ("F",),
    "49-53": ("H",),
    "55-56": ("I",),
    "58-63": ("J",),
    "64-66": ("K",),
    "68": ("L",),
    "69-75": ("M",),
    "77-82": ("N",),
    "84": ("O",),
    "85": ("P",),
    "86-88": ("Q",),
    "90-99": ("R", "S", "T", "U"),
}
TRADE_GROUP_PRODUCTS: Mapping[str, str] = {
    "45": "CPA_G45",
    "46": "CPA_G46",
    "47": "CPA_G47",
}


#: Step 3c's saved results (``fit3c/results.pkl``), pinned before T9.
FIT3C_RESULTS_SHA256 = (
    "11b0a53a8517fb3aa9376d2f6a1d0c3afc435192d236c909db87fe582bb7c764"
)
FIT3C_CELLS: tuple[str, ...] = ("A", "T", "Tm")
#: Section 3's bases: H, then the memo bases.
BASIS_KEYS: tuple[str, ...] = ("H", "six_o_out", "six_o_in", "all_bands_o_in", "cash")


# --- inputs ------------------------------------------------------------------


def require_sha256(path: str | Path, digest: str) -> str:
    """The file's sha256, or ``ValueError`` if it is not ``digest``."""

    found = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if found != digest:
        raise ValueError(f"{path}: sha256 {found} is not the pinned {digest}")
    return found


def select_cell(
    results: Sequence[Mapping[str, Any]], seed: int, cell: str
) -> Mapping[str, Any]:
    """The one saved result for ``seed`` and ``cell``; ``ValueError`` otherwise."""

    found = [r for r in results if r.get("seed") == seed and r.get("cell") == cell]
    if len(found) != 1:
        raise ValueError(f"{len(found)} saved results for seed {seed}, cell {cell}")
    return found[0]


def basis_value(bases: Mapping[str, Any], key: str) -> float:
    """One of section 3's bases; ``ValueError`` for an unknown or absent one."""

    if key not in BASIS_KEYS or key not in bases:
        raise ValueError(f"unknown basis {key!r}")
    return float(bases[key])


# --- bases ----------------------------------------------------------------


def hmrc_bases(
    band_csv: str | Path,
    sector_csv: str | Path,
    vintage: str = "2024-25",
    cash_m: float | None = None,
) -> dict[str, Any]:
    """H and the memo bases, £m, from HMRC's liability by band and by sector."""

    bands = pd.read_csv(band_csv)
    row = bands.loc[bands["Financial_Year"].astype(str) == vintage]
    if len(row) != 1:
        raise ValueError(f"no single {vintage} row in {band_csv}")
    row = row.iloc[0]
    missing = [b for b in BANDS if b not in row.index]
    if missing:
        raise ValueError(f"band table lacks band(s) {missing}")
    by_band = {b: float(row[b]) for b in BANDS}
    total = float(row["Total"])
    sectors = pd.read_csv(sector_csv, dtype={"Trade_Sector": str})
    code = sectors["Trade_Sector"].str.strip()
    o_rows = sectors.loc[code == f"{UK_FIRM_O_TRADE_SECTOR:05d}"]
    if len(o_rows) != 1:
        raise ValueError("sector table has no single section O row")
    o_m = float(o_rows.iloc[0][vintage])
    six_in = {b: by_band[b] for b in CALIBRATED_BANDS}
    six_out = uk_firm_o_out_band_targets(six_in, o_m, "top_band")
    out = {
        "H": total - o_m,
        "all_bands_o_in": total,
        "o_liability": o_m,
        "six_o_in": float(sum(six_in.values())),
        "six_o_out": float(sum(six_out.values())),
        "bands_o_in": by_band,
        "six_o_out_by_band": {b: float(v) for b, v in six_out.items()},
        "sum_of_bands": float(sum(by_band.values())),
    }
    if cash_m is not None:
        out["cash"] = float(cash_m)
    return out


def hmrc_sector_liability(
    sector_csv: str | Path, vintage: str = "2024-25"
) -> pd.Series:
    """HMRC net liability by SIC division, £m (the 'Total' row dropped)."""

    sectors = pd.read_csv(sector_csv, dtype={"Trade_Sector": str})
    sectors = sectors.loc[sectors["Trade_Sector"].str.strip() != "Total"]
    return pd.Series(
        sectors[vintage].astype(float).to_numpy(),
        index=sectors["Trade_Sector"].astype(int).to_numpy(),
        name="hmrc_liability_m",
    )


# --- the frozen allocation and its services and capital variants ------------


@dataclass(frozen=True)
class SUTInputs:
    """The SUT fixtures the import-VAT and capital terms read."""

    uses: pd.DataFrame
    sections: Mapping[str, str]
    intermediate: pd.DataFrame
    treatment: pd.DataFrame
    dwellings_gfcf_m: float


def read_sut_inputs(fixtures: str | Path) -> SUTInputs:
    """Read the four SUT fixtures of the frozen method and the dwellings file."""

    fixtures = Path(fixtures)
    uses = pd.read_csv(fixtures / "firm_supply_use_2024/sut_product_uses.csv")
    mapping = pd.read_csv(
        fixtures / "firm_supply_use_2024/sut_product_sic_division.csv", dtype=str
    )
    dwellings = pd.read_csv(
        fixtures / "firm_vat_composition_2024/sut_dwellings_gfcf.csv"
    )
    return SUTInputs(
        uses=uses.set_index("product_code"),
        sections=mapping.set_index("product_code")["sic_section"].to_dict(),
        intermediate=pd.read_csv(
            fixtures / "firm_vat_composition_2024/sut_intermediate_consumption.csv"
        ),
        treatment=pd.read_csv(
            fixtures / "firm_vat_composition_2024/vat_product_treatment.csv", dtype=str
        ),
        dwellings_gfcf_m=float(dwellings["dwellings_gfcf_gbp_million"].iloc[0]),
    )


def frozen_rate(
    treatment: pd.DataFrame, product: str, users: Iterable[str]
) -> float | None:
    """The frozen method's rate: 0.20 x standard + 0.05 x reduced for the first
    user row found; ``None`` for a non-numeric marker or no row."""

    rows = treatment[treatment["product_code"] == product]
    for user in users:
        row = rows[rows["user"] == user]
        if len(row):
            row = row.iloc[0]
            try:
                return STANDARD_RATE * float(row["standard"]) + REDUCED_RATE * float(
                    row["reduced"]
                )
            except ValueError:
                return None
    return None


def import_vat_allocation(
    sut: SUTInputs,
    products: Iterable[str] | None = None,
    *,
    final_columns: Iterable[str] = FINAL_USE_COLUMNS,
    final_key: str = "G",
    intermediate: bool = True,
) -> dict[str, Any]:
    """Theoretical VAT on imports by the frozen method of step 3c.

    Each product's imports are spread over its domestic uses in proportion
    to use: intermediate consumption to the using industry's section, final
    uses to G (allocation a), at the business rate (households' rate for
    household final use). Exports are not allocated. Products with a
    non-numeric treatment marker are skipped and listed. ``products``
    defaults to the goods products (sections A, B and C). ``final_columns``
    and ``final_key`` say which final uses are allocated and where; the
    defaults are the frozen goods method. ``intermediate`` False leaves out
    intermediate consumption (for a memo of final uses only).
    """

    uses = sut.uses
    if products is None:
        products = [p for p in uses.index if sut.sections.get(p, "?") in GOODS_SECTIONS]
    ic_by = sut.intermediate.pivot_table(
        index="product_code",
        columns="industry_product_code",
        values="value_gbp_million",
        aggfunc="sum",
    ).fillna(0.0)
    industry_section = {c: sut.sections.get(c, "?") for c in ic_by.columns}
    allocation: dict[str, float] = {}
    total = 0.0
    export_vat = 0.0
    imports_total = 0.0
    skipped: list[str] = []
    for product in products:
        imports = float(uses.loc[product, "imports"])
        if imports <= 0:
            continue
        demand = float(uses.loc[product, "total_demand"])
        r_bus = frozen_rate(sut.treatment, product, ["other", "all"])
        r_hh = frozen_rate(sut.treatment, product, ["households", "all"])
        if r_bus is None or r_hh is None:
            skipped.append(product)
            continue
        imports_total += imports
        export_vat += imports * float(uses.loc[product, "exports"]) / demand * r_bus
        if intermediate and product in ic_by.index:
            for industry, value in ic_by.loc[product].items():
                if value <= 0:
                    continue
                vat = imports * value / demand * r_bus
                section = industry_section[industry]
                allocation[section] = allocation.get(section, 0.0) + vat
                total += vat
        for column in final_columns:
            value = float(uses.loc[product, column])
            vat = imports * value / demand * (r_hh if column == "households" else r_bus)
            allocation[final_key] = allocation.get(final_key, 0.0) + vat
            total += vat
    return {
        "allocation": allocation,
        "total": total,
        "export_share_vat": export_vat,
        "imports": imports_total,
        "skipped": skipped,
    }


def services_products(sut: SUTInputs) -> list[str]:
    """Every SUT product whose section is outside A, B and C."""

    return [p for p in sut.uses.index if sut.sections.get(p, "?") not in GOODS_SECTIONS]


#: Amendment 2 (R-b): final consumption left out of a2, printed as a memo.
SERVICES_MEMO_FINAL_COLUMNS: tuple[str, ...] = (
    "households",
    "npish",
    "central_government",
    "local_government",
)


def services_reverse_charge(sut: SUTInputs) -> dict[str, Any]:
    """a2's high end (amendment 2): services imports over intermediate
    consumption (to the using section) and GFCF only; nothing through G.
    The final-consumption part is a memo and enters nothing."""

    products = services_products(sut)
    term = import_vat_allocation(
        sut, products, final_columns=("gfcf",), final_key="GFCF"
    )
    memo = import_vat_allocation(
        sut,
        products,
        final_columns=SERVICES_MEMO_FINAL_COLUMNS,
        final_key="final_consumption",
        intermediate=False,
    )
    return {**term, "memo_final_consumption": memo["total"]}


def capital_vat(sut: SUTInputs) -> dict[str, Any]:
    """VAT on non-dwelling GFCF at the treatment table's business rate, £m.

    Construction's GFCF less dwellings is at the standard rate; another
    product with a non-numeric marker is skipped and listed.
    """

    by_product: dict[str, float] = {}
    skipped: list[str] = []
    for product in sut.uses.index:
        gfcf = float(sut.uses.loc[product, "gfcf"])
        if gfcf == 0:
            continue
        if product == CONSTRUCTION_PRODUCT:
            by_product[product] = (gfcf - sut.dwellings_gfcf_m) * STANDARD_RATE
            continue
        rate = frozen_rate(sut.treatment, product, ["other", "all"])
        if rate is None:
            skipped.append(product)
            continue
        by_product[product] = gfcf * rate
    return {
        "total": float(sum(by_product.values())),
        "by_product": by_product,
        "skipped": skipped,
    }


# --- account and bar --------------------------------------------------------


@dataclass(frozen=True)
class Term:
    """One account term, £m: what must be added to the mix to reach HMRC."""

    key: str
    central: float
    low: float
    high: float
    pinned: bool
    note: str = ""

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"term {self.key}: low end above high end")
        if not self.low <= self.central <= self.high:
            raise ValueError(f"term {self.key}: central value outside its range")

    @property
    def half_range(self) -> float:
        return (self.high - self.low) / 2.0


def term_from_range(
    key: str, a: float, b: float, central: float, *, pinned: bool, note: str = ""
) -> Term:
    """A term whose two ends may come in either order."""

    return Term(key, central, min(a, b), max(a, b), pinned, note)


def account_terms(
    *,
    import_low: float,
    import_high: float,
    services_high: float,
    capital_high: float,
    input_ratio_sensitivity: float,
    basis: float,
) -> dict[str, Term]:
    """The terms of section 4 with their fixed central and range rules."""

    return {
        "a1": term_from_range(
            "a1",
            import_low,
            import_high,
            (import_low + import_high) / 2.0,
            pinned=False,
            note="range between two methods",
        ),
        "a2": term_from_range(
            "a2",
            0.5 * services_high,
            services_high,
            0.75 * services_high,
            pinned=False,
            note="computed high end; low end half",
        ),
        "a3": term_from_range(
            "a3",
            -0.4 * capital_high,
            -capital_high,
            -0.6 * capital_high,
            pinned=False,
            note="assumed multipliers 0.4-1.0",
        ),
        "a4": term_from_range(
            "a4",
            0.0,
            input_ratio_sensitivity,
            0.0,
            pinned=True,
            note="computed sensitivity, central 0",
        ),
        "a6": term_from_range(
            "a6",
            0.0,
            -0.10 * basis,
            -0.05 * basis,
            pinned=False,
            note="VAT gap, unpinned bracket",
        ),
    }


def account_residual(
    basis: float, mix: float, terms: Mapping[str, Term]
) -> dict[str, float]:
    """u = H - M - sum of terms, at central values and at the interval's ends."""

    central = basis - mix - sum(t.central for t in terms.values())
    low = basis - mix - sum(t.high for t in terms.values())
    high = basis - mix - sum(t.low for t in terms.values())
    return {"central": central, "low": low, "high": high, "width": high - low}


def bar_clauses(
    basis: float,
    residual: Mapping[str, float],
    terms: Mapping[str, Term],
    band_mix: Mapping[str, float],
    band_target: Mapping[str, float],
) -> dict[str, Any]:
    """B1-B4 with their margins (positive passes) and the verdict."""

    b1_limit = B1_RESIDUAL_SHARE * abs(basis)
    b2_limit = B2_INTERVAL_SHARE * abs(basis)
    b3_limit = B3_PINNED_SHARE * abs(basis)
    unpinned = [
        k
        for k, t in terms.items()
        if (abs(t.central) > b3_limit or t.half_range > b3_limit) and not t.pinned
    ]
    bands: dict[str, dict[str, float]] = {}
    for band in CALIBRATED_BANDS:
        target = float(band_target[band])
        allowed = max(B4_BAND_SHARE * abs(target), B4_BAND_FLOOR_M)
        error = float(band_mix[band]) - target
        bands[band] = {
            "mix": float(band_mix[band]),
            "target": target,
            "error": error,
            "allowed": allowed,
            "margin": allowed - abs(error),
        }
    out = {
        "B1": {
            "value": abs(residual["central"]),
            "limit": b1_limit,
            "margin": b1_limit - abs(residual["central"]),
        },
        "B2": {
            "value": residual["width"],
            "limit": b2_limit,
            "margin": b2_limit - residual["width"],
        },
        "B3": {
            "unpinned": unpinned,
            "limit": b3_limit,
            "margin": -float(len(unpinned)),
        },
        "B4": {"bands": bands, "margin": min(v["margin"] for v in bands.values())},
    }
    for key in ("B1", "B2", "B4"):
        out[key]["holds"] = out[key]["margin"] >= 0
    out["B3"]["holds"] = not unpinned
    out["met"] = all(out[k]["holds"] for k in ("B1", "B2", "B3", "B4"))
    return out


# --- F-Tm: the saved 3c tables ---------------------------------------------


def scale_factors(
    table: pd.DataFrame, totals_m: Mapping[str, float]
) -> dict[str, float]:
    """3c's ``_scaled`` factor per calibrated band: solver total / drawn liability."""

    drawn = table["liability_m"].groupby(level="band").sum()
    factors = {}
    for band in CALIBRATED_BANDS:
        exact = float(totals_m[f"{BAND_PREFIX}{band}"])
        factors[band] = (
            exact / float(drawn[band]) if band in drawn.index and drawn[band] else 1.0
        )
    return factors


def mix_level(cell: Mapping[str, Any], stage: str) -> dict[str, Any]:
    """M by band, £m: calibrated bands at the solver's totals, the two
    uncalibrated bands as drawn. ``stage`` is ``"pre"`` or ``"post"``."""

    table = cell[f"band_section_{stage}"]
    totals = cell["band_initial_m" if stage == "pre" else "band_estimate_m"]
    missing = [b for b in CALIBRATED_BANDS if f"{BAND_PREFIX}{b}" not in totals]
    if missing:
        raise ValueError(f"solver totals lack band(s) {missing}")
    unknown = sorted(set(table.index.get_level_values("band")) - set(BANDS))
    if unknown:
        raise ValueError(f"band table has unknown band(s) {unknown}")
    drawn = table["liability_m"].groupby(level="band").sum()
    by_band = {b: float(totals[f"{BAND_PREFIX}{b}"]) for b in CALIBRATED_BANDS}
    for band in UNCALIBRATED_BANDS:
        by_band[band] = float(drawn.get(band, 0.0))
    return {
        "by_band": by_band,
        "M": float(sum(by_band.values())),
        "M6": float(sum(by_band[b] for b in CALIBRATED_BANDS)),
        "M6_unscaled": float(sum(drawn.get(b, 0.0) for b in CALIBRATED_BANDS)),
        "unscaled_over_solver": {
            b: float(drawn.get(b, 0.0)) / by_band[b] if by_band[b] else float("nan")
            for b in CALIBRATED_BANDS
        },
    }


@dataclass(frozen=True)
class SectionRates:
    """Per section: output rate a, input VAT rate r, and the recovery share
    under the two rounding regimes and unrounded."""

    output_rate: pd.Series
    input_rate: pd.Series
    recovery_coarse: pd.Series
    recovery_fine: pd.Series
    recovery_raw: pd.Series
    exempt: pd.Series


def section_rates(shares: pd.DataFrame) -> SectionRates:
    """Rates from the mix source's section shares (columns standard, reduced,
    zero, exempt, input_vat_rate)."""

    taxable = shares["standard"] + shares["reduced"] + shares["zero"]
    exempt = shares["exempt"]
    ones = np.ones(len(shares))
    coarse = uk_firm_vat_recovery_share(taxable.to_numpy(), exempt.to_numpy(), 0 * ones)
    fine = uk_firm_vat_recovery_share(
        taxable.to_numpy(), exempt.to_numpy(), 1e12 * ones
    )
    total = (taxable + exempt).to_numpy()
    raw = np.divide(taxable.to_numpy(), total, out=ones.copy(), where=total > 0)
    index = shares.index
    return SectionRates(
        output_rate=STANDARD_RATE * shares["standard"]
        + REDUCED_RATE * shares["reduced"],
        input_rate=shares["input_vat_rate"].astype(float),
        recovery_coarse=pd.Series(coarse, index=index),
        recovery_fine=pd.Series(fine, index=index),
        recovery_raw=pd.Series(raw, index=index),
        exempt=exempt.astype(float),
    )


def p6_draw_check(
    t_cell: Mapping[str, Any], tm_cell: Mapping[str, Any], rates: SectionRates
) -> dict[str, Any]:
    """Amendment 1's draw-basis P6, post-solve, by band."""

    paper = t_cell["band_section_post"]["liability_m"]
    mix = tm_cell["band_section_post"]["liability_m"]
    saved_turnover = tm_cell["band_section_post"]["turnover_m"]
    draw = tm_cell["band_turnover_m"]
    a = rates.output_rate
    gaps = {
        "coarse": a - rates.input_rate * rates.recovery_coarse,
        "fine": a - rates.input_rate * rates.recovery_fine,
    }
    present = set(mix.index.get_level_values("section"))
    excluded = sorted(
        {
            s
            for s in a.index
            if min(abs(gaps["coarse"][s]), abs(gaps["fine"][s])) < P6_EXCLUDE_GAP
        }
        | (present - set(a.index))
    )
    bands: dict[str, Any] = {}
    for band in (*CALIBRATED_BANDS, UNCALIBRATED_BANDS[-1]):
        cells = [k for k in mix.index if k[0] == band]
        sums = {}
        for regime, gap in gaps.items():
            c = a - gap
            total = 0.0
            for key in cells:
                section = key[1]
                if section in excluded:
                    total += float(saved_turnover[key])
                    continue
                l_m = float(mix[key])
                l_p = float(paper.get(key, 0.0))
                total += (l_m - c[section] * l_p / STANDARD_RATE) / gap[section]
            sums[regime] = total
        band_turnover = float(draw.get(band, 0.0))
        band_saved = float(sum(float(saved_turnover[k]) for k in cells))
        excluded_share = (
            sum(float(saved_turnover[k]) for k in cells if k[1] in excluded)
            / band_saved
            if band_saved
            else 0.0
        )
        low, high = min(sums.values()), max(sums.values())
        widen = P6_WIDEN * abs(band_turnover)
        checked = excluded_share <= P6_EXCLUDED_SHARE
        bands[band] = {
            "draw_turnover": band_turnover,
            "rebuilt_low": low,
            "rebuilt_high": high,
            "excluded_share": excluded_share,
            "checked": checked,
            "passes": (low - widen <= band_turnover <= high + widen)
            if checked
            else None,
        }
    largest = CALIBRATED_BANDS[-2:]
    holds = all(v["passes"] for v in bands.values() if v["checked"]) and all(
        bands[b]["checked"] for b in largest
    )
    return {"excluded_sections": excluded, "bands": bands, "holds": holds}


def gross_flows(tm_cell: Mapping[str, Any], rates: SectionRates) -> dict[str, Any]:
    """Amendment 1's Q2: output and input tax, post-solve, on the draw basis.

    Exact in total and by band; the split by section is indicative.
    """

    table = tm_cell["band_section_post"]
    draw = tm_cell["band_turnover_m"]
    factors = scale_factors(table, tm_cell["band_estimate_m"])
    saved_by_band = table["turnover_m"].groupby(level="band").sum()
    rows = []
    for (band, section), values in table.iterrows():
        rho = (
            float(draw.get(band, 0.0)) / float(saved_by_band[band])
            if saved_by_band[band]
            else 0.0
        )
        output = (
            float(rates.output_rate.get(section, 0.0))
            * float(values["turnover_m"])
            * rho
        )
        input_tax = output - float(values["liability_m"])
        factor = factors.get(band, 1.0)
        rows.append(
            {
                "band": band,
                "section": section,
                "output_tax": output * factor,
                "input_tax": input_tax * factor,
                "liability": float(values["liability_m"]) * factor,
                "rho": rho,
            }
        )
    frame = pd.DataFrame(rows)
    by_band = frame.groupby("band")[["output_tax", "input_tax", "liability"]].sum()
    rho_by_band = frame.groupby("band")["rho"].first()
    return {
        "output_tax": float(frame["output_tax"].sum()),
        "input_tax": float(frame["input_tax"].sum()),
        "liability": float(frame["liability"].sum()),
        "by_band": by_band,
        "rho_by_band": rho_by_band,
        "by_section": frame.groupby("section")[["output_tax", "input_tax"]].sum(),
    }


def registered_turnover_by_section(
    cell: Mapping[str, Any], stage: str = "post"
) -> pd.Series:
    """Saved registered turnover (propensity basis) by section, £m."""

    return cell[f"band_section_{stage}"]["turnover_m"].groupby(level="section").sum()


def input_ratio_sensitivity(
    turnover_by_section: pd.Series,
    rates: SectionRates,
    sut_ratio: Mapping[str, float],
    abs_ratio: Mapping[str, float],
) -> dict[str, Any]:
    """a4's computed end: -input rate x recovery x (ABS - SUT ratio) x turnover."""

    by_section = {}
    for section, ratio in abs_ratio.items():
        if section not in sut_ratio or section not in rates.input_rate.index:
            raise ValueError(f"section {section} lacks a SUT ratio or a mix rate")
        by_section[section] = (
            -float(rates.input_rate[section])
            * float(rates.recovery_raw[section])
            * (float(ratio) - float(sut_ratio[section]))
            * float(turnover_by_section.get(section, 0.0))
        )
    return {"total": float(sum(by_section.values())), "by_section": by_section}


# --- a8: the tilt -----------------------------------------------------------


@dataclass(frozen=True)
class TradeComponents:
    """Section G's build in step 2's mix, with the division mixes exposed."""

    mixes: Mapping[str, np.ndarray]
    sut_weights: Mapping[str, float]
    own_rate: float
    goods_resold: float
    trade_ic: float


def trade_components(
    vat_composition_dir: str | Path, consumption_dir: str | Path, sut: Any
) -> TradeComponents:
    """Rebuild G's division mixes as ``read_uk_firm_vat_mix_source`` does."""

    directory = Path(vat_composition_dir)
    supply_use = read_uk_firm_supply_use_source(consumption_dir)
    treatment = pd.read_csv(directory / _vc.UK_FIRM_VAT_TREATMENT_FILE, dtype=str)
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
    products = _vc.uk_firm_vat_product_shares(source)
    uses = supply_use.uses
    wholesale = np.zeros(4)
    mass = 0.0
    for g in _vc._goods(uses):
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
    own_rate = float(
        np.average(trade["input_vat_rate"], weights=trade["intermediate_consumption"])
    )
    output_g = float(sut.sections.loc["G", "output"])
    ic_g = float(sut.sections.loc["G", "ic"])
    margin = float(sut.margins["distributors_margins_gbp_million"])
    rate = float(sut.margins["margin_rate"])
    gross = margin / rate + (output_g - margin)
    return TradeComponents(
        mixes={k: np.asarray(v, dtype=np.float64) for k, v in mixes.items()},
        sut_weights={k: float(v) for k, v in weights.items()},
        own_rate=own_rate,
        goods_resold=gross - output_g,
        trade_ic=ic_g,
    )


def trade_row(
    components: TradeComponents, weights: Mapping[str, float]
) -> dict[str, float]:
    """G's shares and input VAT rate with division weights in place of SUT's."""

    total = float(sum(weights.values()))
    w = {k: float(v) / total for k, v in weights.items()}
    mix = sum(w[p] * components.mixes[p] for p in components.mixes)
    sale_rate = STANDARD_RATE * mix[0] + REDUCED_RATE * mix[1]
    input_rate = (
        components.goods_resold * sale_rate + components.trade_ic * components.own_rate
    ) / (components.goods_resold + components.trade_ic)
    return {
        "standard": float(mix[0]),
        "reduced": float(mix[1]),
        "zero": float(mix[2]),
        "exempt": float(mix[3]),
        "input_vat_rate": float(input_rate),
        "sale_rate": float(sale_rate),
    }


def trade_net_rate(row: Mapping[str, float], input_ratio: float) -> float:
    """Net liability per pound of registered G turnover (unrounded recovery)."""

    taxable = row["standard"] + row["reduced"] + row["zero"]
    total = taxable + row["exempt"]
    recovery = taxable / total if total > 0 else 1.0
    return float(row["sale_rate"] - row["input_vat_rate"] * recovery * input_ratio)


def tilt(
    components: TradeComponents,
    input_ratio: float,
    frame_weights: Mapping[str, float],
    abs_weights: Mapping[str, float],
    g_turnover_m: float,
) -> dict[str, Any]:
    """a8: G's net rate under SUT, frame and ABS division weights, and
    Delta_tilt = (rate at ABS - rate at frame) x G registered turnover."""

    def keyed(weights: Mapping[str, float]) -> dict[str, float]:
        return {TRADE_GROUP_PRODUCTS[k]: float(v) for k, v in weights.items()}

    rates = {
        "sut": trade_net_rate(
            trade_row(components, components.sut_weights), input_ratio
        ),
        "frame": trade_net_rate(
            trade_row(components, keyed(frame_weights)), input_ratio
        ),
        "abs": trade_net_rate(trade_row(components, keyed(abs_weights)), input_ratio),
    }
    return {
        "rates": rates,
        "delta": (rates["abs"] - rates["frame"]) * float(g_turnover_m),
        "weights": {
            "sut": {k[-3:].lstrip("G"): v for k, v in components.sut_weights.items()},
            "frame": dict(frame_weights),
            "abs": dict(abs_weights),
        },
    }


# --- a10: who is registered -------------------------------------------------


def group_taxable_shares(
    shares: pd.DataFrame,
    section_output: Mapping[str, float],
    components: TradeComponents,
) -> tuple[pd.Series, dict[str, list[str]]]:
    """1 - exempt share by industry group (section 4, a10), and the sections
    left out of a group's average because the mix or the SUT lacks them."""

    out: dict[str, float] = {}
    left_out: dict[str, list[str]] = {}
    for group, sections in GROUP_SECTIONS.items():
        present = [s for s in sections if s in shares.index and s in section_output]
        missing = [s for s in sections if s not in present]
        if missing:
            left_out[group] = missing
        if not present:
            raise ValueError(f"group {group} has no section with a mix and output")
        weights = np.array([float(section_output[s]) for s in present])
        exempt = np.array([float(shares.loc[s, "exempt"]) for s in present])
        out[group] = float(1.0 - np.average(exempt, weights=weights))
    for group, product in TRADE_GROUP_PRODUCTS.items():
        out[group] = float(1.0 - components.mixes[product][3])
    return pd.Series(out, name="taxable_share"), left_out


def spearman(x: Iterable[float], y: Iterable[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""

    x = pd.Series(list(x), dtype=float)
    y = pd.Series(list(y), dtype=float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("spearman needs two series of equal length, at least 3")
    rx, ry = x.rank(method="average"), y.rank(method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def registration_permit(
    taxable: pd.Series, net_target_share: Mapping[str, float]
) -> dict[str, Any]:
    """O4's rule: rho >= 0.5 over the 16 groups other than 47, and the four
    short groups all in the lower half by taxable share."""

    groups = [g for g in taxable.index if g != "47"]
    target = pd.Series({g: float(net_target_share[g]) for g in groups})
    rho = spearman(taxable[groups], target[groups])
    order = taxable[groups].sort_values(kind="mergesort")
    lower = set(order.index[: len(groups) // 2])
    short_low = all(g in lower for g in SHORT_GROUPS)
    return {
        "rho": rho,
        "short_groups_in_lower_half": short_low,
        "lower_half": sorted(lower),
        "permitted": rho >= RHO_PERMITS and short_low,
    }


# --- post hoc (P6 ruling, 2026-12-08 15:06 UTC) ------------------------------
#
# P6 failed on every seed because its exclusion rule left no band to check.
# The reviewer's ruling applies fallback F3: Q2's gross flows from fixtures
# (``f_fix_gross_flows``). ``d6_forward_liability`` is a diagnostic with no
# threshold and no verdict. Both are post hoc; nothing above is changed.


def f_fix_gross_flows(
    rates: SectionRates,
    blocks: pd.DataFrame,
    input_ratio: Mapping[str, float],
    output_weight: Mapping[str, float],
) -> dict[str, Any]:
    """F3's gross flows on F-fix (post hoc, P6 ruling 5.3), £m.

    ``blocks`` is the BPE coverage source's block table (columns
    ``sections``, space-separated letters; ``target_k``; ``published``).
    Each published block's turnover is ``target_k`` / 1000. Per section, the
    output rate is 0.20 x standard + 0.05 x reduced and the input rate per
    pound of turnover is input VAT rate x unrounded recovery x step 1's
    target input ratio. A block of several sections averages them by SUT
    output. Sections with no rate, ratio or weight are left out and listed;
    a block left with none is dropped and listed.
    """

    rows = []
    left_out: dict[str, list[str]] = {}
    dropped: list[str] = []
    unpublished: list[str] = []
    for block, info in blocks.iterrows():
        if not bool(info["published"]):
            unpublished.append(str(block))
            continue
        sections = str(info["sections"]).split()
        present = [
            s
            for s in sections
            if s in rates.output_rate.index and s in input_ratio and s in output_weight
        ]
        missing = [s for s in sections if s not in present]
        if missing:
            left_out[str(block)] = missing
        if not present:
            dropped.append(str(block))
            continue
        weights = np.array([float(output_weight[s]) for s in present])
        a = np.array([float(rates.output_rate[s]) for s in present])
        i = np.array(
            [
                float(rates.input_rate[s])
                * float(rates.recovery_raw[s])
                * float(input_ratio[s])
                for s in present
            ]
        )
        turnover = float(info["target_k"]) / 1000.0
        a_b = float(np.average(a, weights=weights))
        i_b = float(np.average(i, weights=weights))
        rows.append(
            {
                "block": str(block),
                "turnover_m": turnover,
                "output_rate": a_b,
                "input_rate": i_b,
                "output_tax": a_b * turnover,
                "input_tax": i_b * turnover,
            }
        )
    by_block = pd.DataFrame(rows).set_index("block")
    output = float(by_block["output_tax"].sum())
    input_tax = float(by_block["input_tax"].sum())
    return {
        "output_tax": output,
        "input_tax": input_tax,
        "net": output - input_tax,
        "by_block": by_block,
        "left_out": left_out,
        "dropped": dropped,
        "unpublished": unpublished,
    }


def d6_forward_liability(
    t_cell: Mapping[str, Any], tm_cell: Mapping[str, Any], rates: SectionRates
) -> dict[str, Any]:
    """D6 (post hoc, P6 ruling 5.5): no threshold, no verdict.

    Per post-solve cell, unscaled: predicted mix liability
    (a - c_g) x turnover_m x rho_b + c_g x L_P / 0.20 for each rounding
    regime g, with rho_b the band's draw over saved turnover and L_P cell T's
    saved paper liability. A section with no rate adds its saved liability
    to both sides and is listed.
    """

    paper = t_cell["band_section_post"]["liability_m"]
    table = tm_cell["band_section_post"]
    draw = tm_cell["band_turnover_m"]
    regimes = {"coarse": rates.recovery_coarse, "fine": rates.recovery_fine}
    no_rate: set[str] = set()
    bands: dict[str, dict[str, float]] = {}
    for band in (*CALIBRATED_BANDS, UNCALIBRATED_BANDS[-1]):
        cells = [k for k in table.index if k[0] == band]
        saved_turnover = float(sum(float(table.loc[k, "turnover_m"]) for k in cells))
        rho = float(draw.get(band, 0.0)) / saved_turnover if saved_turnover else 0.0
        saved = 0.0
        predicted = {g: 0.0 for g in regimes}
        for key in cells:
            section = key[1]
            l_m = float(table.loc[key, "liability_m"])
            saved += l_m
            if section not in rates.output_rate.index:
                no_rate.add(section)
                for g in regimes:
                    predicted[g] += l_m
                continue
            a = float(rates.output_rate[section])
            l_p = float(paper.get(key, 0.0))
            turnover = float(table.loc[key, "turnover_m"])
            for g, recovery in regimes.items():
                c = float(rates.input_rate[section]) * float(recovery[section])
                predicted[g] += (a - c) * turnover * rho + c * l_p / STANDARD_RATE
        bands[band] = {
            "saved": saved,
            "predicted_coarse": predicted["coarse"],
            "predicted_fine": predicted["fine"],
            "gap_coarse": (predicted["coarse"] - saved) / abs(saved)
            if saved
            else float("nan"),
            "gap_fine": (predicted["fine"] - saved) / abs(saved)
            if saved
            else float("nan"),
            "rho": rho,
        }
    saved_all = sum(b["saved"] for b in bands.values())
    totals = {
        "saved": saved_all,
        **{
            f"predicted_{g}": sum(b[f"predicted_{g}"] for b in bands.values())
            for g in regimes
        },
    }
    for g in regimes:
        totals[f"gap_{g}"] = (
            (totals[f"predicted_{g}"] - saved_all) / abs(saved_all)
            if saved_all
            else float("nan")
        )
    return {"bands": bands, "total": totals, "no_rate_sections": sorted(no_rate)}
