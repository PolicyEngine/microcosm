"""UK firm tax totals record: the seven firm taxes under the rule doubles (check).

Tier 2 step T2 (``build_uk_firm_dataset(tax_totals_dir=...)``). After the firm
table is written, the record evaluates the rule doubles of
``firm_tax_doubles.py`` on the exported table's policyengine-uk columns and
puts in the receipt, under ``uk_firm_tax_totals``:

- each weighted tax total, its components, and its taxes by SIC section;
- each total against its official figure on a stated basis, read from
  ``tax_total_bases.csv`` (``tests/fixtures/uk/firm_tax_totals_2024_25``,
  written by ``tools/extract_uk_firm_tax_total_bases.py`` from fixtures the
  repo already holds);
- VAT by HMRC turnover band beside each band's HMRC liability;
- the weight baselines (rows, sum of weights, Kish effective sample size,
  p99 and maximum of final over base weight, maximum weights).

It is a check. Nothing in generation, the targets, the solve, a draw or the
firm table reads it, and no total is a target. A tax whose inputs the table
does not carry is recorded as not populated, never as a shortfall.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_tax_doubles import (
    UK_FIRM_TAX_DOUBLES_NOT_MODELLED,
    UK_FIRM_TAX_DOUBLES_PARITY_INPUTS_SHA256,
    UK_FIRM_TAX_DOUBLES_PARITY_OUTPUTS_SHA256,
    UK_FIRM_TAX_DOUBLES_PERIOD,
    UK_FIRM_TAX_DOUBLES_POLICYENGINE_UK_COMMIT,
    uk_firm_tax_doubles,
)

UK_FIRM_TAX_TOTALS_STATUS = "assumed"
UK_FIRM_TAX_TOTALS_FILE = "tax_total_bases.csv"
UK_FIRM_TAX_TOTALS_COLUMNS = (
    "total",
    "role",
    "basis",
    "value",
    "unit",
    "source_fixture",
    "source_locator",
    "source_sha256",
    "status",
    "note",
)
UK_FIRM_TAX_TOTALS_ROLES = frozenset({"compare", "memo"})
UK_FIRM_TAX_TOTALS_STATUSES = frozenset({"pinned", "derived", "not_pinned"})

#: HMRC VAT turnover bands, in order, with their lower edges in pounds. A firm
#: with turnover at or below 0 is in the first band; a firm exactly on an edge
#: goes to the band above it (pre-registration section 6).
UK_FIRM_VAT_TURNOVER_BANDS: tuple[str, ...] = (
    "Negative_or_Zero",
    "£1_to_Threshold",
    "£Threshold_to_£150k",
    "£150k_to_£300k",
    "£300k_to_£500k",
    "£500k_to_£1m",
    "£1m_to_£10m",
    "Greater_than_£10m",
)
UK_FIRM_VAT_TURNOVER_EDGES = (
    90_000.0,
    150_000.0,
    300_000.0,
    500_000.0,
    1_000_000.0,
    10_000_000.0,
)
UK_FIRM_VAT_TARGET_BANDS = UK_FIRM_VAT_TURNOVER_BANDS[2:]
_BAND_BASIS = "hmrc_net_liability_band:"

#: The model figure each (total, basis) row is compared with. ``None``: no
#: model counterpart (the row is reported without a ratio).
UK_FIRM_TAX_TOTALS_BASES: Mapping[tuple[str, str], str | None] = {
    ("firm_vat", "hmrc_net_liability_all_bands"): "firm_vat",
    ("firm_vat", "hmrc_net_liability_six_target_bands"): "vat_six_target_bands",
    ("firm_vat", "cash"): "firm_vat",
    ("firm_employer_ni", "cash_nic1_employer_including_class_1a"): "firm_employer_ni",
    ("firm_employer_ni", "cash_less_class_1a"): "firm_employer_ni",
    ("apprenticeship_levy", "cash"): "apprenticeship_levy",
    ("apprenticeship_levy", "payer_count"): "apprenticeship_levy_payers",
    ("employment_allowance", "hmrc_cost"): "employment_allowance",
    ("employment_allowance_claimants", "hmrc_claimants"): (
        "employment_allowance_claimants"
    ),
    ("corporation_tax", "hmrc_liabilities_fy"): "corporation_tax",
    ("corporation_tax", "cash"): "corporation_tax",
    ("bank_surcharge", "cash"): "bank_surcharge",
    ("firm_business_rates", "nndr_net_collectable_england"): "firm_business_rates",
    ("firm_business_rates", "nndr3_gross_rates_payable"): "rates_gross",
    ("firm_business_rates", "nndr3_empty_premises_relief"): None,
    ("firm_business_rates", "nndr3_total_reliefs"): "rates_reliefs",
    ("firm_business_rates", "nndr3_small_business_rate_relief"): (
        "rates_small_business_rate_relief"
    ),
    ("firm_business_rates", "nndr3_charitable_rate_relief"): (
        "rates_charitable_rate_relief"
    ),
    ("firm_business_rates", "nndr3_retail_hospitality_leisure_relief"): (
        "rates_retail_hospitality_leisure_rate_relief"
    ),
    ("firm_paybill", "paye_rti_aggregate_pay"): "firm_paybill",
    ("firm_employees", "paye_rti_payrolled_employees"): "firm_employees",
}

#: The table column a tax needs before its total means anything.
_POPULATED_BY = {
    "firm_vat": "firm_standard_rated_supplies",
    "firm_employer_ni": "firm_paybill",
    "firm_employer_ni_before_allowance": "firm_paybill",
    "employment_allowance": "firm_paybill",
    "employment_allowance_claimants": "firm_paybill",
    "apprenticeship_levy": "firm_paybill",
    "corporation_tax": "firm_taxable_trading_profit",
    "bank_surcharge": "firm_taxable_trading_profit",
    "firm_business_rates": "firm_rateable_value",
    "firm_paybill": "firm_paybill",
    "firm_taxable_trading_profit": "firm_taxable_trading_profit",
    "firm_rateable_value": "firm_rateable_value",
    "firm_turnover": "firm_turnover",
    "firms_weighted": "firm_weight",
}
_EMPLOYEE_BANDS = ("0", "1-9", "10-49", "50-249", "250+")
_SECTION_TAXES = (
    "firm_vat",
    "firm_employer_ni",
    "employment_allowance",
    "apprenticeship_levy",
    "corporation_tax",
    "bank_surcharge",
    "firm_business_rates",
)


@dataclass(frozen=True)
class UKFirmTaxTotalBases:
    rows: tuple[dict[str, str], ...]
    sha256: str
    file: str = UK_FIRM_TAX_TOTALS_FILE


def read_uk_firm_tax_total_bases(directory: str | Path) -> UKFirmTaxTotalBases:
    """Read and validate ``tax_total_bases.csv``."""
    path = Path(directory) / UK_FIRM_TAX_TOTALS_FILE
    if not path.is_file():
        raise ValueError(f"UK firm tax totals directory has no {path.name}: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        rows = tuple(dict(row) for row in reader)
    missing = [c for c in UK_FIRM_TAX_TOTALS_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}")
    seen: set[tuple[str, str]] = set()
    compares: dict[str, int] = {}
    for row in rows:
        key = (row["total"], row["basis"])
        if key in seen:
            raise ValueError(f"{path.name} has a duplicated row {key}")
        seen.add(key)
        if not row["basis"].startswith(_BAND_BASIS) and key not in (
            UK_FIRM_TAX_TOTALS_BASES
        ):
            raise ValueError(f"{path.name} has an unknown basis {key}")
        if row["basis"].startswith(_BAND_BASIS):
            band = row["basis"][len(_BAND_BASIS) :]
            if row["total"] != "firm_vat" or band not in UK_FIRM_VAT_TURNOVER_BANDS:
                raise ValueError(f"{path.name} has an unknown VAT band row {key}")
        if row["role"] not in UK_FIRM_TAX_TOTALS_ROLES:
            raise ValueError(f"{path.name}: unknown role {row['role']!r} for {key}")
        if row["status"] not in UK_FIRM_TAX_TOTALS_STATUSES:
            raise ValueError(f"{path.name}: unknown status {row['status']!r}")
        if (row["status"] == "not_pinned") != (row["value"] == ""):
            raise ValueError(f"{path.name}: {key} value and status disagree")
        if row["role"] == "compare":
            compares[row["total"]] = compares.get(row["total"], 0) + 1
    doubled = sorted(t for t, n in compares.items() if n != 1)
    if doubled:
        raise ValueError(f"{path.name}: more than one compare row for {doubled}")
    bands = {r["basis"] for r in rows if r["basis"].startswith(_BAND_BASIS)}
    if bands and len(bands) != len(UK_FIRM_VAT_TURNOVER_BANDS):
        raise ValueError(f"{path.name} must hold all eight VAT band rows or none")
    return UKFirmTaxTotalBases(rows=rows, sha256=sha256_file(path))


def check_uk_firm_tax_totals(
    *, tax_totals_dir: str | Path, data_vintage: str
) -> UKFirmTaxTotalBases:
    """Fail fast, before generation, on a bad directory or vintage."""
    if data_vintage != "2024-25":
        raise ValueError(
            "The UK firm tax_totals_dir source is for tax year 2024-25; "
            f"config.data_vintage is {data_vintage}."
        )
    return read_uk_firm_tax_total_bases(tax_totals_dir)


def _weight_baselines(table: pd.DataFrame) -> dict[str, Any]:
    weight = table["firm_weight"].to_numpy(np.float64)
    base = table["base_weight"].to_numpy(np.float64)
    ratio = weight / base
    return {
        "rows": int(len(table)),
        "sum_of_weights": float(weight.sum()),
        "kish_effective_sample_size": float(
            weight.sum() ** 2 / np.square(weight).sum()
        ),
        "p99_final_over_base": float(np.percentile(ratio, 99)),
        "max_final_over_base": float(ratio.max()),
        "max_weight": float(weight.max()),
        "max_base_weight": float(base.max()),
    }


def uk_firm_vat_turnover_band(turnover: np.ndarray) -> np.ndarray:
    """HMRC band index (0-7) of each turnover in pounds."""
    turnover = np.asarray(turnover, dtype=np.float64)
    index = 1 + np.searchsorted(UK_FIRM_VAT_TURNOVER_EDGES, turnover, side="right")
    return np.where(turnover <= 0, 0, index)


def uk_firm_tax_totals_record(
    table: pd.DataFrame, bases: UKFirmTaxTotalBases
) -> dict[str, Any]:
    """The receipt's ``uk_firm_tax_totals`` record for an exported table."""
    taxes = uk_firm_tax_doubles(table)
    w = table["firm_weight"].to_numpy(np.float64)

    def total(x: np.ndarray, mask: np.ndarray | None = None) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float((x * w).sum() if mask is None else (x * w)[mask].sum())

    def count(mask: np.ndarray) -> float:
        return float(w[np.asarray(mask, dtype=bool)].sum())

    def column(name: str) -> np.ndarray:
        if name in table.columns:
            return table[name].to_numpy(np.float64)
        return np.zeros(len(table))

    paybill = column("firm_paybill")
    employees = column("firm_employees")
    public = (
        table["firm_is_public_body"].to_numpy(bool)
        if "firm_is_public_body" in table.columns
        else np.zeros(len(table), dtype=bool)
    )
    ea = taxes["employment_allowance"]
    before = taxes["firm_employer_ni_before_allowance"]
    levy = taxes["apprenticeship_levy"]
    ct = taxes["corporation_tax"]
    taxable = taxes["firm_taxable_profit"]
    liable = taxes["firm_liable_to_corporation_tax"]
    registered = taxes["firm_vat_registered"]
    employee_band = np.asarray(
        pd.cut(
            employees,
            [-1, 0, 9, 49, 249, np.inf],
            labels=list(_EMPLOYEE_BANDS),
        ).astype(str)
    )

    present = set(table.columns)
    totals = {}
    for key in (
        "firm_vat",
        "firm_employer_ni",
        "firm_employer_ni_before_allowance",
        "employment_allowance",
        "apprenticeship_levy",
        "corporation_tax",
        "bank_surcharge",
        "firm_business_rates",
    ):
        totals[key] = total(taxes[key])
    totals["employment_allowance_claimants"] = count(ea > 0)
    for key in (
        "firm_paybill",
        "firm_taxable_trading_profit",
        "firm_rateable_value",
        "firm_turnover",
    ):
        totals[key] = total(column(key))
    totals["firms_weighted"] = float(w.sum())
    totals_record = {
        key: {
            "value": value if _POPULATED_BY[key] in present else None,
            "inputs_populated": _POPULATED_BY[key] in present,
        }
        for key, value in totals.items()
    }

    components = {
        "nic": {
            "paybill": total(paybill),
            "employees": total(employees),
            "earnings_above_st": total(
                taxes["firm_class_1_earnings_above_secondary_threshold"]
            ),
            "ni_before_allowance": total(before),
            "ni_after_allowance": total(taxes["firm_employer_ni"]),
            "implied_rate_on_paybill": _ratio(total(before), total(paybill)),
        },
        "ea": {
            "cost": total(ea),
            "claimants": count(ea > 0),
            "eligible": count(taxes["employment_allowance_eligible"]),
            "claimants_at_full_5000": count(ea >= 4999.5),
            "mean_per_claimant": _ratio(total(ea), count(ea > 0)),
            "claimants_by_employee_band": {
                b: count((ea > 0) & (employee_band == b)) for b in _EMPLOYEE_BANDS
            },
            "cost_by_employee_band": {
                b: total(ea, (ea > 0) & (employee_band == b)) for b in _EMPLOYEE_BANDS
            },
        },
        "levy": {
            "total": total(levy),
            "payers": count(levy > 0),
            "per_payer": _ratio(total(levy), count(levy > 0)),
            "paybill_of_payers": total(paybill, levy > 0),
            "public_body_levy": total(levy, public),
        },
        "rates": {
            "gross": total(taxes["firm_gross_business_rates"]),
            "small_business_rate_relief": total(
                taxes["firm_small_business_rate_relief"]
            ),
            "charitable_rate_relief": total(taxes["firm_charitable_rate_relief"]),
            "retail_hospitality_leisure_rate_relief": total(
                taxes["firm_retail_hospitality_leisure_rate_relief"]
            ),
            "reliefs_total": total(taxes["firm_business_rates_reliefs"]),
            "net": total(taxes["firm_business_rates"]),
        },
        "ct": {
            "payers": count(ct > 0),
            "taxable_profit": total(taxable),
            "ct_before_credits": total(taxes["corporation_tax_before_credits"]),
            "marginal_relief": total(taxes["firm_marginal_relief"]),
            "rd_expenditure_credit": total(taxes["firm_rd_expenditure_credit"]),
            "ct": total(ct),
            "payers_small_profits_rate": count(
                liable & (taxable > 0) & (taxable <= 50_000)
            ),
            "payers_marginal": count(
                liable & (taxable > 50_000) & (taxable <= 250_000)
            ),
            "payers_main_rate": count(liable & (taxable > 250_000)),
            "rdec_excess_payable": total(taxes["firm_rdec_excess_payable"]),
            "bank_surcharge": total(taxes["bank_surcharge"]),
        },
        "vat": {
            "registered": count(registered),
            "output_vat_registered": total(taxes["firm_output_vat"], registered),
            "recoverable_input_vat_registered": total(
                taxes["firm_recoverable_input_vat"], registered
            ),
            "vat": total(taxes["firm_vat"]),
        },
    }

    band = uk_firm_vat_turnover_band(column("firm_turnover"))
    hmrc_band = {
        r["basis"][len(_BAND_BASIS) :]: float(r["value"])
        for r in bases.rows
        if r["basis"].startswith(_BAND_BASIS)
    }
    by_band = []
    for i, label in enumerate(UK_FIRM_VAT_TURNOVER_BANDS):
        in_band = band == i
        model = total(taxes["firm_vat"], in_band)
        official = hmrc_band.get(label)
        by_band.append(
            {
                "band": label,
                "firm_vat": model,
                "registered_firms": count(registered & in_band),
                "hmrc_net_liability": official,
                "ratio": None if official is None else _ratio(model, official),
            }
        )
    components["vat"]["by_turnover_band"] = by_band
    six = float(
        sum(
            row["firm_vat"]
            for row in by_band
            if row["band"] in UK_FIRM_VAT_TARGET_BANDS
        )
    )

    model_figures = {
        **{key: entry["value"] for key, entry in totals_record.items()},
        "firm_employees": total(employees) if "firm_employees" in present else None,
        "vat_six_target_bands": six
        if "firm_standard_rated_supplies" in present
        else None,
        "apprenticeship_levy_payers": components["levy"]["payers"],
        "rates_gross": components["rates"]["gross"],
        "rates_reliefs": components["rates"]["reliefs_total"],
        "rates_small_business_rate_relief": components["rates"][
            "small_business_rate_relief"
        ],
        "rates_charitable_rate_relief": components["rates"]["charitable_rate_relief"],
        "rates_retail_hospitality_leisure_rate_relief": components["rates"][
            "retail_hospitality_leisure_rate_relief"
        ],
    }
    against: dict[str, list[dict[str, Any]]] = {}
    for row in bases.rows:
        if row["basis"].startswith(_BAND_BASIS):
            continue
        model_key = UK_FIRM_TAX_TOTALS_BASES[(row["total"], row["basis"])]
        model = None if model_key is None else model_figures.get(model_key)
        official = None if row["value"] == "" else float(row["value"])
        entry = {
            "role": row["role"],
            "basis": row["basis"],
            "status": row["status"],
            "official": official,
            "unit": row["unit"],
            "model": model,
            "model_figure": model_key,
            "ratio": (
                None
                if official is None or model is None or row["status"] == "not_pinned"
                else _ratio(model, official)
            ),
        }
        against.setdefault(row["total"], []).append(entry)
    for entries in against.values():
        entries.sort(key=lambda e: e["role"] != "compare")

    sections = table["firm_sic_section"].astype(str).to_numpy()
    by_section = {}
    for section in sorted(set(sections)):
        mask = sections == section
        entry = {"firms": count(mask)}
        for key in _SECTION_TAXES:
            entry[key] = total(taxes[key], mask)
        entry["employment_allowance_claimants"] = count(mask & (ea > 0))
        entry["ct_payers"] = count(mask & (ct > 0))
        by_section[section] = entry

    return {
        "status": UK_FIRM_TAX_TOTALS_STATUS,
        "role": "check",
        "targets": "none",
        "rules": {
            "kind": "rule doubles",
            "policyengine_uk_commit": UK_FIRM_TAX_DOUBLES_POLICYENGINE_UK_COMMIT,
            "period": UK_FIRM_TAX_DOUBLES_PERIOD,
            "parity_inputs_sha256": UK_FIRM_TAX_DOUBLES_PARITY_INPUTS_SHA256,
            "parity_outputs_sha256": UK_FIRM_TAX_DOUBLES_PARITY_OUTPUTS_SHA256,
            "not_modelled": {
                k: list(v) for k, v in UK_FIRM_TAX_DOUBLES_NOT_MODELLED.items()
            },
        },
        "totals": totals_record,
        "components": components,
        "by_section": by_section,
        "against_official": against,
        "weights": _weight_baselines(table),
        "bases_sha256": bases.sha256,
        "bases": [dict(row) for row in bases.rows],
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)
