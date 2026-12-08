"""UK firm headcount coverage: BPE employee bands for private in-frame firms.

Opt-in (``build_uk_firm_dataset(headcount_coverage=True)``, CLI
``--headcount-coverage``; tier 2 step 5), status ``assumed``, role **draw**.
It names a bundle of three existing opt-ins from ``firm_headcount.py``, all of
which run after the solve and keep every row's ONS employment band:

- ``bpe_dir``: the 0-4 band redraw by legal status (BPE 2025 Table 3) and the
  employees / working proprietors split;
- ``bpe_mid_headcount``: the 5-9 to 100-249 remap to BPE Table 1 shapes;
- ``bpe_large_headcount``: the 250+ remap to BPE Table 1's large rows.

The flag needs ``bpe_dir`` and turns the two remaps on. Nothing in generation,
thinning, the targets or the solve reads it, so the weights cannot move.
Employment enters the target matrix only through its ONS band, which every
piece keeps.

The receipt's ``uk_firm_headcount_coverage`` compares in-frame rows of ONS
legal statuses 1 to 4 (``firm_employees``, final weights) with BPE 2025
Table 1's private-sector registered rows, in eleven employee bands. BPE's
"With no employees (registered)" and "1" rows are merged into "0-1": BPE files
a company whose only employee is its director under "no employees", and the
frame files it under 1. The unregistered row is outside the frame. It also
splits weighted employees and paybill into four groups (in-frame statuses
1-4, 5-6, 7, and out of frame) and records the largest single row's share of
1000+ employees.

**The known limit.** Headcount is assigned by headcount rank. Turnover is the
paper's, capped at £50m and drawn independently of headcount, so after the
remap the largest firms by headcount carry small turnovers. No per-firm ratio
of pay or headcount to turnover is meaningful in a build with this flag.

The BPE employee bands are in-sample once this flag is on: the 500+ bands
match BPE by construction. BPE is not a Chronicle source yet, so the flag must
stay out of a default build until it is.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_BPE_LEGAL_STATUS_FILE,
    UK_FIRM_BPE_SIZE_BANDS_FILE,
    UK_FIRM_HEADCOUNT_METHOD,
    UK_FIRM_LARGE_HEADCOUNT_METHOD,
    UK_FIRM_MID_BAND_STATUSES,
    UK_FIRM_MID_HEADCOUNT_METHOD,
    UKFirmBPESource,
    uk_firm_employee_size_bands,
)

UK_FIRM_HEADCOUNT_COVERAGE_STATUS = "assumed"
UK_FIRM_BPE_PROVENANCE_FILE = "firm_bpe_2025.provenance.json"
UK_FIRM_BPE_EDITION = (
    "Business population estimates for the UK and regions 2025, published "
    "2 October 2025 (official statistics in development)"
)
#: The eleven bands: BPE's employee bands with 0 and 1 merged.
UK_FIRM_HEADCOUNT_COVERAGE_BANDS: tuple[str, ...] = (
    "0-1",
    "2-4",
    "5-9",
    "10-19",
    "20-49",
    "50-99",
    "100-199",
    "200-249",
    "250-499",
    "500-999",
    "1000+",
)
#: BPE 2025 Table 1 private-sector rows behind each band.
_BPE_ROWS: Mapping[str, tuple[str, ...]] = {
    "0-1": ("With no employees (registered)", "1"),
    "2-4": ("2 to 4",),
    "5-9": ("5 to 9",),
    "10-19": ("10 to 19",),
    "20-49": ("20 to 49",),
    "50-99": ("50 to 99",),
    "100-199": ("100 to 199",),
    "200-249": ("200 to 249",),
    "250-499": ("250 to 499",),
    "500-999": ("500 to 999",),
    "1000+": ("1000 or more",),
}
UK_FIRM_HEADCOUNT_COVERAGE_POPULATION = (
    "in-frame rows of ONS legal statuses 1 to 4, firm_employees (employment "
    "less assumed working proprietors), final weights; against BPE 2025 Table "
    "1 private-sector registered rows, 'no employees (registered)' and '1' "
    "merged into 0-1"
)
UK_FIRM_HEADCOUNT_COVERAGE_NOTE = (
    "Headcount is assigned by headcount rank. Turnover is the paper's, capped "
    "at £50m and drawn independently of headcount; no per-firm ratio of pay "
    "or headcount to turnover is meaningful."
)


def check_uk_firm_headcount_coverage(
    *,
    bpe_dir: str | Path | None,
    bpe_turnover: bool,
    large_employment_mean: float | None,
) -> None:
    """Raise ``ValueError`` for a pairing the flag cannot take."""

    if bpe_dir is None:
        raise ValueError("headcount_coverage needs bpe_dir.")
    if bpe_turnover:
        raise ValueError("headcount_coverage cannot be combined with bpe_turnover.")
    if large_employment_mean is not None:
        raise ValueError(
            "headcount_coverage cannot be combined with large_employment_mean."
        )


def _bpe_table_1(source: UKFirmBPESource) -> pd.DataFrame:
    rows = source.size_bands[
        (source.size_bands["table"] == "Table 1")
        & (source.size_bands["sector"] == "private_sector")
    ].set_index("size_band")
    out = {}
    for band, labels in _BPE_ROWS.items():
        picked = rows.loc[list(labels)]
        out[band] = {
            "businesses": float(picked["business_number"].sum()),
            "employment": float(picked["employment_thousand"].sum()) * 1_000.0,
            "employees": float(picked["employees_thousand"].sum()) * 1_000.0,
        }
    return pd.DataFrame(out).T


def _coverage_band(employees: np.ndarray) -> np.ndarray:
    labels = uk_firm_employee_size_bands(employees)
    return np.where(np.isin(labels, ["0", "1"]), "0-1", labels)


def _workbook_sha256(bpe_dir: Path) -> str | None:
    path = bpe_dir / UK_FIRM_BPE_PROVENANCE_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text())["source"]["sha256"]


def uk_firm_headcount_coverage_record(
    table: pd.DataFrame, source: UKFirmBPESource, bpe_dir: str | Path
) -> dict[str, Any]:
    """The receipt record ``uk_firm_headcount_coverage`` from the firm table."""

    weight = table["firm_weight"].to_numpy(np.float64)
    employees = table["firm_employees"].to_numpy(np.float64)
    employment = table["ons_employment"].to_numpy(np.float64)
    paybill = (
        table["firm_paybill"].to_numpy(np.float64)
        if "firm_paybill" in table.columns
        else np.zeros(len(table))
    )
    status = table["ons_legal_status"].to_numpy(np.int64)
    in_frame = table["in_frame"].to_numpy(bool)
    private = in_frame & np.isin(status, UK_FIRM_MID_BAND_STATUSES)
    bands = _coverage_band(employees.astype(np.int64))
    bpe = _bpe_table_1(source)

    by_band = {}
    for band in UK_FIRM_HEADCOUNT_COVERAGE_BANDS:
        rows = private & (bands == band)
        model = {
            "businesses": float(weight[rows].sum()),
            "employment": float(np.dot(weight[rows], employment[rows])),
            "employees": float(np.dot(weight[rows], employees[rows])),
        }
        by_band[band] = {
            **{f"model_{k}": v for k, v in model.items()},
            **{f"bpe_{k}": float(bpe.at[band, k]) for k in model},
            **{f"{k}_ratio": model[k] / float(bpe.at[band, k]) for k in model},
        }
    totals = {}
    for key in ("businesses", "employment", "employees"):
        model = sum(v[f"model_{key}"] for v in by_band.values())
        reference = sum(v[f"bpe_{key}"] for v in by_band.values())
        totals[f"model_{key}"] = model
        totals[f"bpe_{key}"] = reference
        totals[f"{key}_ratio"] = model / reference

    groups = {
        "in_frame_statuses_1_4": private,
        "in_frame_statuses_5_6": in_frame & np.isin(status, (5, 6)),
        "in_frame_status_7": in_frame & (status == 7),
        "out_of_frame": ~in_frame,
    }
    top = private & (bands == "1000+")
    top_employees = weight[top] * employees[top]
    return {
        "status": UK_FIRM_HEADCOUNT_COVERAGE_STATUS,
        "role": "draw",
        "targets": "none",
        "pieces": {
            "small_band_redraw": UK_FIRM_HEADCOUNT_METHOD,
            "mid_band_remap": UK_FIRM_MID_HEADCOUNT_METHOD,
            "large_band_remap": UK_FIRM_LARGE_HEADCOUNT_METHOD,
        },
        "tables_read": {
            "Table 1": "private sector: mid and large remaps, this record",
            "Table 2": "the bpe_reconciliation in uk_firm_headcount",
            "Table 3": "the small-band redraw",
        },
        "edition": UK_FIRM_BPE_EDITION,
        "files_sha256": {
            name: source.sha256[name]
            for name in (UK_FIRM_BPE_SIZE_BANDS_FILE, UK_FIRM_BPE_LEGAL_STATUS_FILE)
        },
        "workbook_sha256": _workbook_sha256(Path(bpe_dir)),
        "population": UK_FIRM_HEADCOUNT_COVERAGE_POPULATION,
        "by_band": by_band,
        "totals": totals,
        "groups": {
            name: {
                "weighted_employees": float(np.dot(weight[rows], employees[rows])),
                "weighted_paybill_gbp": float(np.dot(weight[rows], paybill[rows])),
            }
            for name, rows in groups.items()
        },
        "largest_row_share_of_1000_plus_employees": (
            float(top_employees.max() / top_employees.sum())
            if top_employees.sum() > 0
            else None
        ),
        "note": UK_FIRM_HEADCOUNT_COVERAGE_NOTE,
    }
