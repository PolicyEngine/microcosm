"""UK firm PAYE RTI check, national (tier 2 step 6a): a report after the solve.

Opt-in (``build_uk_firm_dataset(paye_rti_check=True)``, CLI
``--paye-rti-check``; needs ``paybill_anchor_dir``), status ``assumed``, role
**check**, targets none. It reads the pinned paybill anchors
(``firm_paybill_anchor_2024``: ONS D.11 wages and salaries, calendar 2024;
ONS/HMRC PAYE RTI aggregate pay and mean payrolled employees, 2024-25) and
ONS UK Business 2025 Table 12 (``ons_legal_status_employment.csv`` in
``attributes_dir``). Nothing in generation, thinning, the targets, the solve,
the legal-status draw or the firm table reads it, and it writes only the
receipt key ``uk_firm_paye_rti_check`` and ``inputs.paye_rti_check``.

The record has two parts:

- ``national``: weighted paybill and headcount against each anchor, in total
  and split into four groups (in-frame ONS legal statuses 1-4, 5-6, 7, and
  out of frame), with statuses 5 and 6 apart and the ratios on in-frame rows
  only. Each group's share of an anchor is group ÷ anchor, so the four shares
  sum to the national ratio. Step 6b may add ``by_section`` beside it.
- ``firm_counts``: in-frame rows, final weights, by ONS employment band and
  legal status group, against Table 12 summed over its industry groups. The
  solve pins the all-status count in each band; legal status is drawn after
  the solve, and nothing pins counts by status and band.

**How to read the ratios.** None is a coverage rate. The frame's headcount
is ONS employment (jobs, working proprietors included) on every row, and its
paybill is headcount × ASHE section mean pay; RTI counts payrolled persons
and their PAYE pay, and D.11 is national-accounts wages and salaries. The
frame's public sector is partial and its out-of-frame rows are included. A
national ratio nets these gaps against each other and says nothing by
section, size band or region.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_attributes import (
    UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE,
)
from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    employment_band_index_array,
)
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_MID_BAND_STATUSES,
    uk_firm_employees,
)
from microcosm.build.uk_runtime.firm_paybill_anchor import (
    UK_FIRM_PAYBILL_ANCHOR_FILE,
    UKFirmPaybillAnchors,
)

UK_FIRM_PAYE_RTI_CHECK_STATUS = "assumed"
#: The four groups, in order.
UK_FIRM_PAYE_RTI_GROUPS: tuple[str, ...] = (
    "in_frame_statuses_1_4",
    "in_frame_statuses_5_6",
    "in_frame_status_7",
    "out_of_frame",
)
#: Legal status groups of the count table, in order.
UK_FIRM_PAYE_RTI_COUNT_GROUPS: tuple[str, ...] = ("1-4", "5-6", "7", "unknown", "all")
UK_FIRM_PAYE_RTI_CONCEPTS = (
    "Frame headcount is ONS employment (jobs; working proprietors included) "
    "on every row, in and out of the frame, unless bpe_dir split employees "
    "off. Frame paybill is headcount times ASHE 2024 section mean annual pay.",
    "PAYE RTI: payrolled employees (persons, mean of April 2024 to March "
    "2025) and their PAYE pay (pensions excluded), all employers.",
    "ONS D.11: national-accounts wages and salaries, calendar 2024, wages in "
    "kind included, all employers.",
    "The frame's public sector is partial and its out-of-frame rows are "
    "included; no ratio is a coverage rate, and none says anything by "
    "section, size band or region.",
)


def check_uk_firm_paye_rti_check(
    *, paybill_anchor_dir: str | Path | None, attributes_dir: str | Path
) -> None:
    """Raise ``ValueError`` for an input the check cannot take."""

    if paybill_anchor_dir is None:
        raise ValueError("paye_rti_check needs paybill_anchor_dir.")
    if not (Path(attributes_dir) / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE).is_file():
        raise ValueError(
            f"paye_rti_check needs {UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE} in "
            "attributes_dir."
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def uk_firm_paye_rti_reference_counts(attributes_dir: str | Path) -> pd.DataFrame:
    """ONS Table 12 enterprises by legal status group (rows) and band (columns)."""

    frame = pd.read_csv(
        Path(attributes_dir) / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE,
        dtype={"industry_group": str, "legal_status": int, "employment_band": str},
        keep_default_na=False,
    )
    group = np.select(
        [
            frame["legal_status"].isin(UK_FIRM_MID_BAND_STATUSES),
            frame["legal_status"].isin((5, 6)),
            frame["legal_status"] == 7,
        ],
        ["1-4", "5-6", "7"],
        default="unknown",
    )
    table = (
        frame.assign(group=group)
        .pivot_table(
            index="group",
            columns="employment_band",
            values="enterprises",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=list(UK_FIRM_PAYE_RTI_COUNT_GROUPS[:-1]), fill_value=0.0)
        .reindex(columns=list(EMPLOYMENT_BANDS), fill_value=0.0)
        .astype(np.float64)
    )
    table.loc["all"] = table.sum(axis=0)
    return table


def _anchor_editions(paybill_anchor_dir: Path) -> dict[str, str]:
    provenance = json.loads((paybill_anchor_dir / "provenance.json").read_text())
    return {
        name: str(source.get("edition", ""))
        for name, source in provenance.get("sources", {}).items()
    }


def _figures(
    rows: np.ndarray,
    weight: np.ndarray,
    employees: np.ndarray,
    employees_less_proprietors: np.ndarray,
    paybill: np.ndarray,
    anchors: UKFirmPaybillAnchors,
) -> dict[str, float]:
    v = anchors.values
    pay = float(np.dot(weight[rows], paybill[rows]))
    heads = float(np.dot(weight[rows], employees[rows]))
    return {
        "weighted_firms": float(weight[rows].sum()),
        "weighted_employees": heads,
        "weighted_employees_less_proprietors": float(
            np.dot(weight[rows], employees_less_proprietors[rows])
        ),
        "weighted_paybill_gbp": pay,
        "employees_share_of_paye_rti": heads / v["paye_rti_payrolled_employees"],
        "paybill_share_of_paye_rti": pay / v["paye_rti_aggregate_pay"],
        "paybill_share_of_ons_d11": pay / v["ons_d11_wages_and_salaries"],
    }


def uk_firm_paye_rti_check_record(
    table: pd.DataFrame,
    anchors: UKFirmPaybillAnchors,
    *,
    paybill_anchor_dir: str | Path,
    attributes_dir: str | Path,
) -> dict[str, Any]:
    """The receipt record ``uk_firm_paye_rti_check`` from the firm table."""

    weight = table["firm_weight"].to_numpy(np.float64)
    employees = table["firm_employees"].to_numpy(np.float64)
    paybill = table["firm_paybill"].to_numpy(np.float64)
    status = table["ons_legal_status"].to_numpy(np.int64)
    in_frame = table["in_frame"].to_numpy(bool)
    band_column = (
        "ons_employment" if "ons_employment" in table.columns else "firm_employees"
    )
    employment = table[band_column].to_numpy(np.float64)
    less_proprietors = uk_firm_employees(status, employment.astype(np.int64)).astype(
        np.float64
    )
    private = np.isin(status, UK_FIRM_MID_BAND_STATUSES)
    masks = {
        "in_frame_statuses_1_4": in_frame & private,
        "in_frame_statuses_5_6": in_frame & np.isin(status, (5, 6)),
        "in_frame_status_7": in_frame & (status == 7),
        "out_of_frame": ~in_frame,
    }
    every = np.ones(len(table), dtype=bool)
    figures = {
        name: _figures(rows, weight, employees, less_proprietors, paybill, anchors)
        for name, rows in masks.items()
    }
    totals = _figures(every, weight, employees, less_proprietors, paybill, anchors)
    framed = _figures(in_frame, weight, employees, less_proprietors, paybill, anchors)

    reference = uk_firm_paye_rti_reference_counts(attributes_dir)
    bands = np.asarray(EMPLOYMENT_BANDS, dtype=object)[
        employment_band_index_array(employment)
    ]
    count_group = np.select(
        [private, np.isin(status, (5, 6)), status == 7],
        ["1-4", "5-6", "7"],
        default="unknown",
    )
    firm_counts: dict[str, dict[str, dict[str, float]]] = {}
    for group in UK_FIRM_PAYE_RTI_COUNT_GROUPS:
        in_group = in_frame if group == "all" else in_frame & (count_group == group)
        firm_counts[group] = {}
        for band in (*EMPLOYMENT_BANDS, "total"):
            rows = in_group if band == "total" else in_group & (bands == band)
            model = float(weight[rows].sum())
            ons = (
                float(reference.loc[group].sum())
                if band == "total"
                else float(reference.at[group, band])
            )
            firm_counts[group][band] = {
                "model_firms": model,
                "ons_firms": ons,
                "ratio": model / ons if ons > 0 else None,
            }

    anchor_dir = Path(paybill_anchor_dir)
    table_12 = Path(attributes_dir) / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE
    return {
        "status": UK_FIRM_PAYE_RTI_CHECK_STATUS,
        "role": "check",
        "targets": "none",
        "files_sha256": {
            UK_FIRM_PAYBILL_ANCHOR_FILE: anchors.sha256,
            UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE: _sha256(table_12),
        },
        "anchor_editions": _anchor_editions(anchor_dir),
        "anchors": dict(anchors.values),
        "headcount_column": "firm_employees",
        "band_column": band_column,
        "concepts": list(UK_FIRM_PAYE_RTI_CONCEPTS),
        "national": {
            "totals": {
                "weighted_paybill_gbp": totals["weighted_paybill_gbp"],
                "weighted_employees": totals["weighted_employees"],
                "weighted_employees_less_proprietors": totals[
                    "weighted_employees_less_proprietors"
                ],
                "paybill_over_ons_d11": totals["paybill_share_of_ons_d11"],
                "paybill_over_paye_rti": totals["paybill_share_of_paye_rti"],
                "employees_over_paye_rti": totals["employees_share_of_paye_rti"],
            },
            "groups": figures,
            "statuses_5_and_6": {
                str(code): _figures(
                    in_frame & (status == code),
                    weight,
                    employees,
                    less_proprietors,
                    paybill,
                    anchors,
                )
                for code in (5, 6)
            },
            "in_frame_only": {
                "paybill_over_ons_d11": framed["paybill_share_of_ons_d11"],
                "paybill_over_paye_rti": framed["paybill_share_of_paye_rti"],
                "employees_over_paye_rti": framed["employees_share_of_paye_rti"],
            },
        },
        "firm_counts": firm_counts,
    }


__all__ = [
    "UK_FIRM_PAYE_RTI_CHECK_STATUS",
    "UK_FIRM_PAYE_RTI_COUNT_GROUPS",
    "UK_FIRM_PAYE_RTI_GROUPS",
    "check_uk_firm_paye_rti_check",
    "uk_firm_paye_rti_check_record",
    "uk_firm_paye_rti_reference_counts",
]
