"""UK firm PAYE RTI check by SIC section (tier 2 step 6b): a report after the solve.

Opt-in (``build_uk_firm_dataset(rti_section_dir=...)``, CLI
``--rti-section-dir``; needs ``paye_rti_check``), status ``assumed``, role
**check**, targets none. It reads ``paye_rti_section.csv``
(``tests/fixtures/uk/firm_rti_section_2024_25``): ONS/HMRC PAYE RTI
payrolled employees (mean of April 2024 to March 2025) and aggregate pay
(their sum) by industry, extracted from the November 2026 reference table by
``tools/extract_uk_firm_rti_section.py``. Nothing in generation, thinning,
the targets, the solve, the draws or the firm table reads it. It adds only
``by_section`` to step 6a's ``uk_firm_paye_rti_check`` record and
``inputs.rti_section_check`` to the receipt; step 6a's module and keys are
untouched.

``by_section`` holds, for each frame section A to S, the frame's weighted
firms, employees, employees less assumed working proprietors (6a's rule) and
paybill on the whole table, on in-frame rows, and for in-frame statuses 5-6
and status 7; the RTI figures; the ratios frame ÷ RTI on both readings; and
each section's gap (RTI − frame) as a share of the national RTI anchor. The
RTI rows the frame has no section for (``T-U``) are listed under
``rti_only``. ``groups`` sums O, P and Q; K; and the other frame sections.

**How to read it.** No ratio is a coverage rate. The frame's section is the
enterprise's SIC section and its headcount is ONS employment (jobs,
proprietors included); RTI's industry is the sector of the recipient's PAYE
scheme and it counts payrolled persons. Frame paybill is headcount × the
ASHE section mean, so within a section it adds one frame-independent factor
to the headcount ratio. Public bodies can sit in O on one side and P or Q on
the other, so O, P and Q are read together.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_headcount import (
    uk_firm_employees,
)
from microcosm.build.uk_runtime.firm_paybill_anchor import UKFirmPaybillAnchors

UK_FIRM_RTI_SECTION_FILE = "paye_rti_section.csv"
UK_FIRM_RTI_SECTION_STATUS = "assumed"
UK_FIRM_RTI_SECTION_COLUMNS: tuple[str, ...] = (
    "sic_section",
    "workbook_label",
    "payrolled_employees",
    "aggregate_pay_gbp",
    "pay_basis",
)
#: The frame's sections, each needing one fixture row.
UK_FIRM_RTI_FRAME_SECTIONS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRS")
UK_FIRM_RTI_PAY_BASES: tuple[str, ...] = ("published", "formed")
#: Section groups of the record, in order.
UK_FIRM_RTI_SECTION_GROUPS: dict[str, tuple[str, ...]] = {
    "O_P_Q": ("O", "P", "Q"),
    "K": ("K",),
    "other": tuple(s for s in UK_FIRM_RTI_FRAME_SECTIONS if s not in "KOPQ"),
}
UK_FIRM_RTI_SECTION_CONCEPTS = (
    "Frame industry is the enterprise's SIC section; RTI industry is the "
    "sector of the recipient's PAYE scheme. One enterprise can run several "
    "schemes, and public bodies can sit in O on one side and P or Q on the "
    "other.",
    "Frame headcount is ONS employment (jobs; working proprietors included) "
    "on every row, in and out of the frame. RTI counts payrolled persons, "
    "the mean of April 2024 to March 2025.",
    "Frame paybill is headcount times the ASHE 2024 section mean; RTI pay is "
    "PAYE pay (pensions excluded) summed over the same twelve months.",
    "No ratio is a coverage rate. The frame's public sector is partial and "
    "its out-of-frame rows are included.",
)
_FIGURE_KEYS = (
    "weighted_firms",
    "weighted_employees",
    "weighted_employees_less_proprietors",
    "weighted_paybill_gbp",
)


@dataclass(frozen=True)
class UKFirmRtiSectionSource:
    """PAYE RTI payrolled employees and pay by industry (``T-U`` included)."""

    rows: pd.DataFrame
    pay_basis: str
    sha256: str
    edition: str


def read_uk_firm_rti_section(path: str | Path) -> UKFirmRtiSectionSource:
    """Read and validate ``paye_rti_section.csv`` in ``path``."""

    directory = Path(path)
    csv_path = directory / UK_FIRM_RTI_SECTION_FILE
    if not csv_path.is_file():
        raise ValueError(f"rti_section_dir has no {UK_FIRM_RTI_SECTION_FILE}.")
    payload = csv_path.read_bytes()
    rows = pd.read_csv(
        io.BytesIO(payload),
        dtype={"sic_section": str, "workbook_label": str, "pay_basis": str},
        keep_default_na=False,
    )
    missing = [c for c in UK_FIRM_RTI_SECTION_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"{UK_FIRM_RTI_SECTION_FILE} lacks columns {missing}.")
    duplicated = sorted(set(rows.loc[rows["sic_section"].duplicated(), "sic_section"]))
    if duplicated:
        raise ValueError(f"{UK_FIRM_RTI_SECTION_FILE} repeats sections {duplicated}.")
    absent = [
        s for s in UK_FIRM_RTI_FRAME_SECTIONS if s not in set(rows["sic_section"])
    ]
    if absent:
        raise ValueError(
            f"{UK_FIRM_RTI_SECTION_FILE} has no row for sections {absent}."
        )
    for column in ("payrolled_employees", "aggregate_pay_gbp"):
        rows[column] = pd.to_numeric(rows[column], errors="raise").astype(np.float64)
    frame_rows = rows["sic_section"].isin(UK_FIRM_RTI_FRAME_SECTIONS)
    if not (rows.loc[frame_rows, ["payrolled_employees", "aggregate_pay_gbp"]] > 0).all(
        axis=None
    ):
        raise ValueError(
            f"{UK_FIRM_RTI_SECTION_FILE} has a non-positive value in sections A to S."
        )
    bases = set(rows["pay_basis"])
    if len(bases) != 1 or not bases <= set(UK_FIRM_RTI_PAY_BASES):
        raise ValueError(
            f"{UK_FIRM_RTI_SECTION_FILE} needs one pay_basis of "
            f"{UK_FIRM_RTI_PAY_BASES}; it has {sorted(bases)}."
        )
    edition = ""
    provenance = directory / "provenance.json"
    if provenance.is_file():
        edition = str(
            json.loads(provenance.read_text()).get("source", {}).get("edition", "")
        )
    return UKFirmRtiSectionSource(
        rows=rows.reset_index(drop=True),
        pay_basis=bases.pop(),
        sha256=hashlib.sha256(payload).hexdigest(),
        edition=edition,
    )


def check_uk_firm_rti_section_check(
    *, rti_section_dir: str | Path, paye_rti_check: bool
) -> UKFirmRtiSectionSource:
    """Raise ``ValueError`` for an input the check cannot take; return the source."""

    if not paye_rti_check:
        raise ValueError("rti_section_dir needs paye_rti_check.")
    return read_uk_firm_rti_section(rti_section_dir)


def _figures(rows: np.ndarray, columns: dict[str, np.ndarray]) -> dict[str, float]:
    weight = columns["weight"][rows]
    return {
        "weighted_firms": float(weight.sum()),
        "weighted_employees": float(np.dot(weight, columns["employees"][rows])),
        "weighted_employees_less_proprietors": float(
            np.dot(weight, columns["less_proprietors"][rows])
        ),
        "weighted_paybill_gbp": float(np.dot(weight, columns["paybill"][rows])),
    }


def _sum_figures(parts: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(sum(part[key] for part in parts)) for key in _FIGURE_KEYS}


def _ratios(frame: dict[str, float], employees: float, pay: float) -> dict[str, Any]:
    heads = frame["weighted_employees"]
    return {
        "employees_over_rti": heads / employees,
        "employees_less_proprietors_over_rti": (
            frame["weighted_employees_less_proprietors"] / employees
        ),
        "paybill_over_rti": frame["weighted_paybill_gbp"] / pay,
        "pay_per_head_over_rti": (
            (frame["weighted_paybill_gbp"] / heads) / (pay / employees)
            if heads > 0
            else None
        ),
    }


def _entry(
    frame: dict[str, dict[str, float]],
    employees: float,
    pay: float,
    anchors: UKFirmPaybillAnchors,
) -> dict[str, Any]:
    v = anchors.values
    whole = frame["whole_table"]
    return {
        "frame": frame,
        "rti": {
            "payrolled_employees": employees,
            "aggregate_pay_gbp": pay,
            "pay_per_employee_gbp": pay / employees,
        },
        "ratios": {
            "whole_table": _ratios(whole, employees, pay),
            "in_frame_only": _ratios(frame["in_frame_only"], employees, pay),
        },
        "gap_share_of_national": {
            "employees": (employees - whole["weighted_employees"])
            / v["paye_rti_payrolled_employees"],
            "pay": (pay - whole["weighted_paybill_gbp"]) / v["paye_rti_aggregate_pay"],
        },
    }


def uk_firm_rti_section_record(
    table: pd.DataFrame,
    anchors: UKFirmPaybillAnchors,
    source: UKFirmRtiSectionSource,
) -> dict[str, Any]:
    """The ``by_section`` record for ``uk_firm_paye_rti_check``."""

    status = table["ons_legal_status"].to_numpy(np.int64)
    in_frame = table["in_frame"].to_numpy(bool)
    band_column = (
        "ons_employment" if "ons_employment" in table.columns else "firm_employees"
    )
    employment = table[band_column].to_numpy(np.float64)
    columns = {
        "weight": table["firm_weight"].to_numpy(np.float64),
        "employees": table["firm_employees"].to_numpy(np.float64),
        "paybill": table["firm_paybill"].to_numpy(np.float64),
        # 6a's rule, so section sums equal 6a's national figures.
        "less_proprietors": uk_firm_employees(
            status, employment.astype(np.int64)
        ).astype(np.float64),
    }
    section = table["firm_sic_section"].to_numpy().astype(str)
    readings = {
        "whole_table": np.ones(len(table), dtype=bool),
        "in_frame_only": in_frame,
        "in_frame_statuses_5_6": in_frame & np.isin(status, (5, 6)),
        "in_frame_status_7": in_frame & (status == 7),
    }
    rti = source.rows.set_index("sic_section")

    frame_by_section = {
        s: {
            name: _figures(mask & (section == s), columns)
            for name, mask in readings.items()
        }
        for s in UK_FIRM_RTI_FRAME_SECTIONS
    }
    sections = {
        s: _entry(
            frame_by_section[s],
            float(rti.at[s, "payrolled_employees"]),
            float(rti.at[s, "aggregate_pay_gbp"]),
            anchors,
        )
        for s in UK_FIRM_RTI_FRAME_SECTIONS
    }
    v = anchors.values
    rti_only = {
        str(s): {
            "workbook_label": str(row["workbook_label"]),
            "payrolled_employees": float(row["payrolled_employees"]),
            "aggregate_pay_gbp": float(row["aggregate_pay_gbp"]),
            "employees_share_of_national": float(row["payrolled_employees"])
            / v["paye_rti_payrolled_employees"],
            "pay_share_of_national": float(row["aggregate_pay_gbp"])
            / v["paye_rti_aggregate_pay"],
        }
        for s, row in rti.iterrows()
        if s not in UK_FIRM_RTI_FRAME_SECTIONS
    }
    groups = {
        name: _entry(
            {
                reading: _sum_figures([frame_by_section[s][reading] for s in members])
                for reading in readings
            },
            float(rti.loc[list(members), "payrolled_employees"].sum()),
            float(rti.loc[list(members), "aggregate_pay_gbp"].sum()),
            anchors,
        )
        for name, members in UK_FIRM_RTI_SECTION_GROUPS.items()
    }
    outside = ~np.isin(section, UK_FIRM_RTI_FRAME_SECTIONS)
    fixture_employees = float(rti["payrolled_employees"].sum())
    fixture_pay = float(rti["aggregate_pay_gbp"].sum())
    return {
        "status": UK_FIRM_RTI_SECTION_STATUS,
        "role": "check",
        "targets": "none",
        "file_sha256": {UK_FIRM_RTI_SECTION_FILE: source.sha256},
        "edition": source.edition,
        "pay_basis": source.pay_basis,
        "headcount_column": "firm_employees",
        "band_column": band_column,
        "concepts": list(UK_FIRM_RTI_SECTION_CONCEPTS),
        "sections": sections,
        "rti_only": rti_only,
        "groups": groups,
        "totals": {
            "frame": {
                "whole_table": _figures(readings["whole_table"], columns),
                "in_frame_only": _figures(in_frame, columns),
                # Frame rows in no section A to S (expected none).
                "outside_sections_a_to_s": {
                    **_figures(outside, columns),
                    "sections": sorted(set(section[outside])),
                },
            },
            "fixture": {
                "payrolled_employees": fixture_employees,
                "aggregate_pay_gbp": fixture_pay,
                "employees_residual_to_anchor": fixture_employees
                / v["paye_rti_payrolled_employees"]
                - 1.0,
                "pay_residual_to_anchor": fixture_pay / v["paye_rti_aggregate_pay"]
                - 1.0,
            },
        },
    }


__all__ = [
    "UK_FIRM_RTI_FRAME_SECTIONS",
    "UK_FIRM_RTI_SECTION_COLUMNS",
    "UK_FIRM_RTI_SECTION_FILE",
    "UK_FIRM_RTI_SECTION_GROUPS",
    "UK_FIRM_RTI_SECTION_STATUS",
    "UKFirmRtiSectionSource",
    "check_uk_firm_rti_section_check",
    "read_uk_firm_rti_section",
    "uk_firm_rti_section_record",
]
