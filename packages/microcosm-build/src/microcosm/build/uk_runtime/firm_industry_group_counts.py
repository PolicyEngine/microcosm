"""Firm counts by ONS industry group on a kept build (tier 2 step T2b, check only).

Compares in-frame weighted firm counts by ONS industry group with ONS UK
Business 2025 Table 12 (enterprises by group, legal status and employment
band), sets the registered share by group on two measures beside HMRC's
trader counts by sector, and runs the pre-registered gate arithmetic for T9b.

Nothing here moves a weight, a column or a receipt. The functions take a
built firm table, Table 12 and the receipt's ``target_diagnostics`` rows and
return tables; the build does not import this module.

Measures (pre-registration section 3):

* In frame: ``in_frame`` is True. Out-of-frame rows never enter a count.
* Group: ``firm_sic_division`` through
  :func:`~microcosm.build.uk_runtime.firm_attributes.industry_group_divisions`
  on Table 12's ``industry_group`` keys.
* N_g: Table 12 enterprises summed over legal status and employment band.
* Company: ``ons_legal_status == 1``; memo ``firm_legal_form == "COMPANY"``.
* Registered, flag measure: ``in_frame & vat_registered``.
* Registered, solve measure: the receipt's
  ``hmrc_vat_population_sector/{division}`` rows, read not recomputed.
* O_g: ``firm_weight`` over out-of-frame rows.

Gate arithmetic G (section 4): in each group the in-frame unregistered rows
are multiplied by m_g = (N_g - R_g) / U_g; a group with m_g < 0 is a named
residual and keeps its weights; registered and out-of-frame rows keep theirs.
Memo E sets a residual group's unregistered rows to 0; memo U multiplies
every in-frame row of a group by N_g / M_g.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_attributes import industry_group_divisions
from microcosm.build.uk_runtime.firm_tax_totals import _weight_baselines

UK_FIRM_INDUSTRY_GROUPS: tuple[str, ...] = (
    "01-03",
    "05-39",
    "41-43",
    "45",
    "46",
    "47",
    "49-53",
    "55-56",
    "58-63",
    "64-66",
    "68",
    "69-75",
    "77-82",
    "84",
    "85",
    "86-88",
    "90-99",
)
UK_FIRM_INDUSTRY_GROUP_COLUMNS: tuple[str, ...] = (
    "firm_weight",
    "base_weight",
    "in_frame",
    "vat_registered",
    "firm_sic_division",
    "ons_legal_status",
    "firm_legal_form",
    "firm_employees",
    "firm_paybill",
    "firm_sic_section",
)
UK_FIRM_TABLE12_COLUMNS: tuple[str, ...] = (
    "industry_group",
    "legal_status",
    "employment_band",
    "enterprises",
)
SECTOR_ROW_PREFIX = "hmrc_vat_population_sector/"
BAND_ROW_PREFIX = "hmrc_vat_population/"
POPULATION_ROW = "ons_firm_population/total"
GATE_VARIANTS: tuple[str, ...] = ("G", "E", "U")


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], what: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{what} lacks column(s) {missing}")


def ons_group_counts(
    table12: pd.DataFrame, groups: Iterable[str] = UK_FIRM_INDUSTRY_GROUPS
) -> pd.DataFrame:
    """Table 12 enterprises and companies (legal status 1) by group.

    Every group in ``groups`` must have at least one Table 12 row, and Table 12
    must hold no other group.
    """

    _require_columns(table12, UK_FIRM_TABLE12_COLUMNS, "Table 12")
    groups = tuple(str(group) for group in groups)
    keys = table12["industry_group"].astype(str)
    absent = [group for group in groups if not (keys == group).any()]
    if absent:
        raise ValueError(f"industry group(s) {absent} have no Table 12 row")
    extra = sorted(set(keys) - set(groups))
    if extra:
        raise ValueError(f"Table 12 holds industry group(s) {extra} not stated")
    enterprises = table12["enterprises"].to_numpy(np.float64)
    company = table12["legal_status"].astype(int).to_numpy() == 1
    frame = pd.DataFrame(
        {"group": keys, "enterprises": enterprises, "companies": enterprises * company}
    )
    out = frame.groupby("group", sort=False)[["enterprises", "companies"]].sum()
    return out.reindex(list(groups))


def table_groups(table: pd.DataFrame, groups: Iterable[str]) -> np.ndarray:
    """Each row's industry group; a division in no group raises."""

    division_group = industry_group_divisions(groups)
    divisions = table["firm_sic_division"].to_numpy()
    mapped = pd.Series(divisions).map(division_group)
    if mapped.isna().any():
        unmapped = sorted(set(divisions[mapped.isna().to_numpy()].tolist()))
        raise ValueError(f"SIC division(s) {unmapped} map to no industry group")
    return mapped.to_numpy(dtype=object)


def receipt_rows(receipt: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The receipt's ``target_diagnostics`` rows by ``target_name``."""

    rows = receipt.get("target_diagnostics")
    if not isinstance(rows, list):
        raise ValueError("receipt has no target_diagnostics list")
    return {str(row["target_name"]): row for row in rows}


def receipt_sector_rows(
    receipt: Mapping[str, Any], groups: Iterable[str]
) -> pd.DataFrame:
    """The ``hmrc_vat_population_sector/{division}`` rows, each with its group.

    Raises if the receipt has none, or if a division maps to no group.
    """

    rows = receipt_rows(receipt)
    sector = [
        (
            int(name[len(SECTOR_ROW_PREFIX) :]),
            float(row["estimate"]),
            float(row["target"]),
        )
        for name, row in rows.items()
        if name.startswith(SECTOR_ROW_PREFIX)
    ]
    if not sector:
        raise ValueError("receipt has no hmrc_vat_population_sector rows")
    frame = pd.DataFrame(sector, columns=["division", "estimate", "target"])
    division_group = industry_group_divisions(groups)
    frame["group"] = frame["division"].map(division_group)
    if frame["group"].isna().any():
        unmapped = sorted(frame.loc[frame["group"].isna(), "division"].tolist())
        raise ValueError(f"receipt sector division(s) {unmapped} map to no group")
    return frame


def receipt_band_target_total(receipt: Mapping[str, Any]) -> tuple[int, float]:
    """The number of ``hmrc_vat_population/{band}`` rows and their target sum."""

    rows = receipt_rows(receipt)
    targets = [
        float(row["target"])
        for name, row in rows.items()
        if name.startswith(BAND_ROW_PREFIX)
    ]
    return len(targets), float(sum(targets))


def receipt_population_row(receipt: Mapping[str, Any]) -> dict[str, float]:
    """The receipt's ``ons_firm_population/total`` estimate and target."""

    rows = receipt_rows(receipt)
    if POPULATION_ROW not in rows:
        raise ValueError(f"receipt has no {POPULATION_ROW} row")
    row = rows[POPULATION_ROW]
    return {"estimate": float(row["estimate"]), "target": float(row["target"])}


def _sum_by_group(
    values: np.ndarray, group: np.ndarray, groups: tuple[str, ...]
) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=np.float64)).groupby(group).sum()
    return series.reindex(list(groups), fill_value=0.0).to_numpy(np.float64)


def total_variation_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Half the summed absolute difference of the two shares."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def group_quantities(
    table: pd.DataFrame,
    table12: pd.DataFrame,
    sector_rows: pd.DataFrame,
    groups: Iterable[str] = UK_FIRM_INDUSTRY_GROUPS,
) -> pd.DataFrame:
    """Q1-Q6 by group, unrounded, in float64.

    Columns: ``M`` in-frame weight, ``N`` ONS enterprises, ``companies_model``,
    ``companies_ons``, ``legal_form_companies`` (memo), ``base`` in-frame base
    weight, ``R`` registered in-frame weight, ``U`` unregistered in-frame
    weight, ``O`` out-of-frame weight, ``T`` and ``E`` the receipt's sector
    targets and estimates, and the ratios built from them.
    """

    _require_columns(table, UK_FIRM_INDUSTRY_GROUP_COLUMNS, "firm table")
    groups = tuple(str(group) for group in groups)
    ons = ons_group_counts(table12, groups)
    group = table_groups(table, groups)
    weight = table["firm_weight"].to_numpy(np.float64)
    base = table["base_weight"].to_numpy(np.float64)
    in_frame = table["in_frame"].to_numpy(bool)
    registered = table["vat_registered"].to_numpy(bool)
    company = table["ons_legal_status"].to_numpy() == 1
    legal_form_company = table["firm_legal_form"].astype(str).to_numpy() == "COMPANY"

    out = pd.DataFrame(index=pd.Index(groups, name="group"))
    out["M"] = _sum_by_group(weight * in_frame, group, groups)
    out["N"] = ons["enterprises"].to_numpy(np.float64)
    out["companies_model"] = _sum_by_group(weight * (in_frame & company), group, groups)
    out["companies_ons"] = ons["companies"].to_numpy(np.float64)
    out["legal_form_companies"] = _sum_by_group(
        weight * (in_frame & legal_form_company), group, groups
    )
    out["base"] = _sum_by_group(base * in_frame, group, groups)
    out["R"] = _sum_by_group(weight * (in_frame & registered), group, groups)
    out["U"] = _sum_by_group(weight * (in_frame & ~registered), group, groups)
    out["O"] = _sum_by_group(weight * ~in_frame, group, groups)
    sector_group = sector_rows["group"].to_numpy(dtype=object)
    out["T"] = _sum_by_group(
        sector_rows["target"].to_numpy(np.float64), sector_group, groups
    )
    out["E"] = _sum_by_group(
        sector_rows["estimate"].to_numpy(np.float64), sector_group, groups
    )

    out["M_over_N"] = out["M"] / out["N"]
    out["companies_ratio"] = out["companies_model"] / out["companies_ons"]
    out["company_share_model"] = out["companies_model"] / out["M"]
    out["company_share_ons"] = out["companies_ons"] / out["N"]
    out["company_share_gap"] = out["company_share_model"] - out["company_share_ons"]
    out["legal_form_company_share"] = out["legal_form_companies"] / out["M"]
    out["base_over_N"] = out["base"] / out["N"]
    out["R_over_M"] = out["R"] / out["M"]
    out["R_over_N"] = out["R"] / out["N"]
    out["T_gross_over_N"] = out["T"] / out["N"]
    out["T_net_over_N"] = (out["T"] - out["O"]) / out["N"]
    out["E_over_T"] = out["E"] / out["T"]
    out["mean_propensity"] = (out["E"] - out["O"]) / out["M"]
    out["flag_vs_solve_over_N"] = (out["R"] - (out["E"] - out["O"])).abs() / out["N"]
    return out


def summary_distances(quantities: pd.DataFrame) -> dict[str, float]:
    """TVD of counts (Q1) and of companies (Q2) across groups."""

    return {
        "tvd_counts": total_variation_distance(quantities["M"], quantities["N"]),
        "tvd_companies": total_variation_distance(
            quantities["companies_model"], quantities["companies_ons"]
        ),
    }


def gate_multipliers(
    quantities: pd.DataFrame, residual: Iterable[str] = ()
) -> pd.Series:
    """m_g = (N_g - R_g) / U_g.

    Raises if a group outside ``residual`` needs a change (N_g != R_g) but
    has no unregistered in-frame weight. A group with U_g = 0 and nothing to
    change gets m_g = 1.
    """

    need = quantities["N"] - quantities["R"]
    outside = ~quantities.index.isin(list(residual))
    zero = (quantities["U"] <= 0) & (need != 0) & outside
    if zero.any():
        raise ValueError(
            "industry group(s) "
            f"{list(quantities.index[zero])} need a change but have no "
            "unregistered in-frame weight"
        )
    unregistered = quantities["U"].where(quantities["U"] > 0, np.nan)
    return (need / unregistered).fillna(1.0).rename("m")


def residual_groups(quantities: pd.DataFrame) -> tuple[str, ...]:
    """Groups with R_g > N_g (m_g < 0), in group order."""

    return tuple(quantities.index[quantities["R"] > quantities["N"]])


def gate_weights(
    table: pd.DataFrame,
    quantities: pd.DataFrame,
    variant: str,
    *,
    residual: Iterable[str] | None = None,
    groups: Iterable[str] = UK_FIRM_INDUSTRY_GROUPS,
) -> tuple[np.ndarray, pd.Series]:
    """After-weights and per-group multipliers under variant G, E or U.

    G and E multiply in-frame unregistered rows by m_g outside the residual
    set (by default the groups with R_g > N_g; ``residual`` overrides it);
    in the residual set G keeps the weights and E sets them to 0. U
    multiplies every in-frame row by N_g / M_g. Registered rows (G, E) and
    out-of-frame rows (all three) keep their weights.
    """

    if variant not in GATE_VARIANTS:
        raise ValueError(f"unknown gate variant {variant!r}")
    groups = tuple(str(group) for group in groups)
    group = table_groups(table, groups)
    weight = table["firm_weight"].to_numpy(np.float64)
    in_frame = table["in_frame"].to_numpy(bool)
    registered = table["vat_registered"].to_numpy(bool)
    if variant == "U":
        multiplier = (quantities["N"] / quantities["M"]).rename("m")
        row_multiplier = pd.Series(group).map(multiplier).to_numpy(np.float64)
        return np.where(in_frame, weight * row_multiplier, weight), multiplier
    residual = residual_groups(quantities) if residual is None else tuple(residual)
    multiplier = gate_multipliers(quantities, residual).copy()
    multiplier[list(residual)] = 1.0 if variant == "G" else 0.0
    row_multiplier = pd.Series(group).map(multiplier).to_numpy(np.float64)
    moves = in_frame & ~registered
    return np.where(moves, weight * row_multiplier, weight), multiplier


def gate_figures(
    table: pd.DataFrame,
    after_weight: np.ndarray,
    multiplier: pd.Series,
    groups: Iterable[str] = UK_FIRM_INDUSTRY_GROUPS,
) -> dict[str, Any]:
    """Weight diagnostics after a variant, with labour totals before and after."""

    groups = tuple(str(group) for group in groups)
    before = table["firm_weight"].to_numpy(np.float64)
    after = np.asarray(after_weight, dtype=np.float64)
    after_table = pd.DataFrame(
        {"firm_weight": after, "base_weight": table["base_weight"].to_numpy(np.float64)}
    )
    in_frame = table["in_frame"].to_numpy(bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_ratio = np.where(before > 0, after / before, 1.0)
    employees = table["firm_employees"].to_numpy(np.float64)
    paybill = table["firm_paybill"].to_numpy(np.float64)
    company = in_frame & (table["ons_legal_status"].to_numpy() == 1)
    section = table["firm_sic_section"].astype(str).to_numpy()
    return {
        "baselines": _weight_baselines(after_table),
        "in_frame_total": float(after[in_frame].sum()),
        "rows_multiplied_over_3": int((row_ratio > 3).sum()),
        "share_rows_multiplied_over_3": float((row_ratio > 3).mean()),
        "largest_multiplier": float(multiplier.max()),
        "multipliers": {str(key): float(value) for key, value in multiplier.items()},
        "employees_before": float((employees * before).sum()),
        "employees_after": float((employees * after).sum()),
        "paybill_before": float((paybill * before).sum()),
        "paybill_after": float((paybill * after).sum()),
        "companies_by_section": {
            letter: {
                "before": float(before[company & (section == letter)].sum()),
                "after": float(after[company & (section == letter)].sum()),
            }
            for letter in ("K", "Q")
        },
    }


def gate_limits(cell_a: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """W1-W3 from cell A's p99, maximum ratio and Kish size."""

    p99 = float(cell_a["p99_final_over_base"])
    return {
        "W1": {"limit": min(3.0, p99 + 0.25), "kind": "max"},
        "W2": {"limit": 2.0 * float(cell_a["max_final_over_base"]), "kind": "max"},
        "W3": {
            "limit": 0.85 * float(cell_a["kish_effective_sample_size"]),
            "kind": "min",
        },
    }


def gate_verdict(
    baselines: Mapping[str, float], limits: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Each limit's value, margin (positive passes) and pass, and the verdict."""

    values = {
        "W1": float(baselines["p99_final_over_base"]),
        "W2": float(baselines["max_final_over_base"]),
        "W3": float(baselines["kish_effective_sample_size"]),
    }
    out: dict[str, Any] = {}
    for name, value in values.items():
        limit = float(limits[name]["limit"])
        margin = limit - value if limits[name]["kind"] == "max" else value - limit
        out[name] = {
            "value": value,
            "limit": limit,
            "margin": margin,
            "passes": margin >= 0,
        }
    out["failing"] = [name for name in values if not out[name]["passes"]]
    out["open"] = not out["failing"]
    return out
