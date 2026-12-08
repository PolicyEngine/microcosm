"""Public sector coverage of the UK firm frame (tier 2 step T4): a read-only check.

A check on a ``ref``/``step`` pair of exported firm tables (T3's kept builds),
following the T4 pre-registration (notes folder,
``tier2-T4-public-sector-preregistration.md``; Opus, standing in for Fable).
Pure functions: no RNG, no file is written, no column, weight or receipt
changes. Nothing in a build calls this module: ``firm_build.py`` does not
import it and ``uk_runtime/__init__.py`` does not export it.

Definitions (section 3 of the pre-registration):

- Groups, mutually exclusive: private = in-frame statuses 1-4; public =
  in-frame 5-6; non-profit = in-frame 7; out of frame = every out-of-frame
  row. Public bodies = the ``firm_is_public_body`` column (statuses 4-6, any
  frame), reconciled through in-frame status 4 and out-of-frame 4-6.
- Headcount ``firm_employees`` (headline), ``ons_employment`` (memo);
  paybill ``firm_paybill``; taxes from ``uk_firm_tax_doubles``.
- Row classes by status on the two builds, with S = {5, 6}: C1a (in S on
  both, same status), C1b (in S on both, switched), C2 (in on ``step``
  only), C3 (in on ``ref`` only), C4 (in neither).
- Bands at 250+ on final ``ons_employment``: 250-499, 500-999, 1000+ (memo
  1000-4999 and 5000+); draw-time counts from T3's record.

Readings of the pre-registration chosen here (each also in the fit report):

- A section's "frame" figures are on the whole table (every group, in and
  out of the frame): the section ratio ranges were inverted from
  whole-table section NIC.
- RTI rows are needed for every section in the table and for O, P and Q
  (R4: "a frame section with no RTI row" is an error).
- Section 5.4 item 2 counts C1a and C1b in and out of the frame (the class
  definition covers both; out-of-frame rows can only be C1a or C4).
- Section 5.4 item 6's second clause is C2's ``ref`` NIC divided by the fall
  in NIC outside public bodies (``ref`` minus ``step``).
- The RTI source is read by the tool with ``read_uk_firm_rti_section`` and
  passed in; this module does not import ``firm_rti_section_check``, whose
  import of ``firm_headcount`` reaches ``firm_generation`` (torch) and
  ``policyengine_uk``, which R1 rules out of this module's import graph.
- The T4a inputs' pre-rescale headcount of a status 5 or 6 row is
  ``round(ons_employment / f)``: exact when the factor ``f`` exceeds 2,
  because the rescale floors ``e * f`` and may add one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_attributes import (
    parse_turnover_band_lowers,
    turnover_band_index,
)
from microcosm.build.uk_runtime.firm_public_sector import (
    read_uk_firm_public_sector_source,
)
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles

__all__ = [
    "UK_FIRM_PUBLIC_SECTOR_COVERAGE_COLUMNS",
    "UK_FIRM_PUBLIC_SECTOR_COVERAGE_CLASSES",
    "UK_FIRM_PUBLIC_SECTOR_COVERAGE_GROUPS",
    "UK_FIRM_PUBLIC_SECTOR_COVERAGE_PREDICTIONS",
    "UK_FIRM_PUBLIC_SECTOR_COVERAGE_TRIGGERS",
    "check_uk_firm_public_sector_pair",
    "class_decomposition",
    "coverage_values",
    "factor_test",
    "four_way_split",
    "identities",
    "os14_evidence",
    "pair_conditions",
    "pin_check",
    "placement",
    "predictions",
    "public_factors",
    "public_split",
    "read_uk_firm_public_sector_source",
    "row_classes",
    "seeds_outcome",
    "section14_checks",
    "section_table",
    "status_band_over_table12",
    "t3_ties",
    "t4a_inputs",
    "top_band_table",
    "trigger_flags",
    "uk_firm_public_sector_coverage",
]

#: Columns the check reads (the doubles read more, with policyengine-uk's
#: defaults when absent).
UK_FIRM_PUBLIC_SECTOR_COVERAGE_COLUMNS: tuple[str, ...] = (
    "firm_id",
    "firm_weight",
    "in_frame",
    "ons_legal_status",
    "firm_sic_section",
    "firm_employees",
    "ons_employment",
    "firm_paybill",
    "firm_is_public_body",
)
#: The frame's sections (as ``firm_rti_section_check.UK_FIRM_RTI_FRAME_SECTIONS``).
_FRAME_SECTIONS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRS")
#: Columns that must be bit-identical between ``ref`` and ``step`` (P2, R4).
_PAIR_IDENTICAL = ("firm_id", "firm_weight", "firm_sic_section", "in_frame")
UK_FIRM_PUBLIC_SECTOR_COVERAGE_GROUPS: tuple[str, ...] = (
    "private",
    "public",
    "non_profit",
    "out_of_frame",
)
UK_FIRM_PUBLIC_SECTOR_COVERAGE_CLASSES: tuple[str, ...] = (
    "C1a",
    "C1b",
    "C2",
    "C3",
    "C4",
)
_S = (5, 6)
_FOCUS = {"O": ("O",), "P": ("P",), "Q": ("Q",), "O+P+Q": ("O", "P", "Q")}
_AMOUNTS = (
    "employees",
    "ons_employment",
    "paybill",
    "nic",
    "nic_before_allowance",
    "employment_allowance",
    "levy",
)
_CLASS_FIGURES = (
    "firms",
    "rows",
    "employees",
    "ons_employment",
    "paybill",
    "nic",
    "levy",
)
_BAND_FIGURES = ("firms", "rows", "employees", "paybill", "nic", "levy")
#: Final bands at 250+ on ``ons_employment`` after the rescale: (label, lower,
#: upper exclusive). 1000-4999 and 5000+ are memo rows.
_FINAL_BANDS = (
    ("250+", 250.0, math.inf),
    ("250-499", 250.0, 500.0),
    ("500-999", 500.0, 1000.0),
    ("1000+", 1000.0, math.inf),
    ("1000-4999", 1000.0, 5000.0),
    ("5000+", 5000.0, math.inf),
)
#: T3's status groups for the status x band tie (P3).
_T3_GROUPS = {"1-4": (1, 2, 3, 4), "5": (5,), "6": (6,), "7": (7,)}
#: Section 9.1's official bases (design note section 3; fixed before the run).
# Section 12 lists the ranges, thresholds and bases as tool constants. The
# section 5.4 ranges, the section 10 trigger thresholds and these two bases sit
# here instead, because section 6 gives the module the factor test, the
# predictions' inputs and the trigger flags; the tool uses them from here.
NIC_OFFICIAL_GBP = 116_070_000_000.0  # cash incl. Class 1A (compare.md basis)
LEVY_OFFICIAL_GBP = 4_100_000_000.0  # cash

#: Section 5.4's predictions: ranges and thresholds (a dagger marks items whose
#: miss is unexpected; item 2's unexpected threshold is below 0.50).
UK_FIRM_PUBLIC_SECTOR_COVERAGE_PREDICTIONS: Mapping[str, Any] = {
    "1 factor test band": (0.97, 1.03),
    "2 C1 share of O's NIC change": (0.70, 1.10),
    "2 unexpected below": 0.50,
    "4 P share of C2 step employees": (0.55, 0.95),
    "5 C2 step employees": (2.2e6, 3.2e6),
    "5 C2 ref employees": (0.35e6, 0.65e6),
    "5 |delta C4| at most": 0.05e6,
    "6 C2 ref NIC": (1.2e9, 2.8e9),
    "6 C2 ref NIC / NIC fall outside public bodies at least": 0.6,
    "7 C3 ref employees below": 0.1e6,
    "7 C3 step employees below": 0.03e6,
}
#: Section 10's trigger thresholds (strict where the document says ">", "<").
UK_FIRM_PUBLIC_SECTOR_COVERAGE_TRIGGERS: Mapping[str, float] = {
    "PR1 P paybill / RTI above": 1.15,
    "PR1 Q paybill / RTI below": 0.50,
    "PR1 P share of public employees at least": 0.40,
    "PR2 P employees / RTI above": 1.10,
    "PR2 P private and non-profit / RTI employees at least": 0.15,
}


def _div(a: float, b: float) -> float | None:
    return a / b if b != 0 else None


# --- checks (R4, P2) ------------------------------------------------------------


def _check_table(table: pd.DataFrame, name: str) -> None:
    missing = [c for c in UK_FIRM_PUBLIC_SECTOR_COVERAGE_COLUMNS if c not in table]
    if missing:
        raise ValueError(f"{name} table lacks columns {missing}.")
    weight = table["firm_weight"].to_numpy(np.float64)
    if not np.all(np.isfinite(weight)) or np.any(weight < 0):
        raise ValueError(f"{name} firm_weight must be finite and non-negative.")
    status = table["ons_legal_status"].to_numpy()
    if not np.all(np.isin(status, np.arange(1, 8))):
        raise ValueError(f"{name} ons_legal_status must be in 1-7.")


def _bit_identical(a: pd.Series, b: pd.Series) -> bool:
    if a.dtype != b.dtype or len(a) != len(b):
        return False
    if a.dtype.kind in "biufc":
        return a.to_numpy().tobytes() == b.to_numpy().tobytes()
    return bool(a.reset_index(drop=True).equals(b.reset_index(drop=True)))


def check_uk_firm_public_sector_pair(ref: pd.DataFrame, step: pd.DataFrame) -> None:
    """Raise ``ValueError`` for a pair the check cannot read (R4)."""

    _check_table(ref, "ref")
    _check_table(step, "step")
    if len(ref) != len(step) or not _bit_identical(ref["firm_id"], step["firm_id"]):
        raise ValueError("ref and step differ in firm ids or row order.")
    unequal = [c for c in _PAIR_IDENTICAL if not _bit_identical(ref[c], step[c])]
    if unequal:
        raise ValueError(f"ref and step differ in {unequal}.")


def pair_conditions(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    """P2: rows, weights, sections and ``in_frame`` bit-identical; out-of-frame
    ``ons_legal_status`` identical. Never raises."""

    try:
        check_uk_firm_public_sector_pair(ref, step)
    except ValueError as error:
        return {"holds": False, "detail": str(error)}
    frame = ref["in_frame"].to_numpy(bool)
    a = ref["ons_legal_status"].to_numpy()[~frame]
    b = step["ons_legal_status"].to_numpy()[~frame]
    differ = int((a != b).sum())
    return {
        "holds": differ == 0,
        "detail": {"out-of-frame rows whose status differs": differ},
    }


def _receipt_sector(receipt: Mapping[str, Any], name: str) -> dict[int, dict]:
    if "uk_firm_public_sector" not in receipt:
        raise ValueError(f"{name} receipt has no uk_firm_public_sector record.")
    sectors = receipt["uk_firm_public_sector"]["sectors"]
    return {int(v["ons_legal_status"]): v for v in sectors.values()}


def public_factors(receipt: Mapping[str, Any], name: str = "receipt") -> dict:
    """The receipt's public factors, rows, weight and headcounts per status (M8)."""

    return {
        s: {
            "scale_factor": float(v["scale_factor"]),
            "rows": int(v["rows"]),
            "weight": float(v["weight"]),
            "weighted_employment_before": float(v["weighted_employment_before"]),
            "weighted_employment_after": float(v["weighted_employment_after"]),
            "largest_headcount_before": int(v["largest_headcount_before"]),
            "largest_headcount_after": int(v["largest_headcount_after"]),
        }
        for s, v in sorted(_receipt_sector(receipt, name).items())
    }


def _record(receipt: Mapping[str, Any]) -> dict[str, Any]:
    if "uk_firm_legal_status_counts" not in receipt:
        raise ValueError("step receipt has no uk_firm_legal_status_counts record.")
    return receipt["uk_firm_legal_status_counts"]


def _rti(rti: Any, sections) -> dict:
    # ``rti`` is ``read_uk_firm_rti_section(...)``'s source (its ``rows``) or a
    # frame with the same columns.
    rows = rti.rows if hasattr(rti, "rows") else rti
    for column in ("sic_section", "payrolled_employees", "aggregate_pay_gbp"):
        if column not in rows:
            raise ValueError(f"RTI by section lacks column {column}.")
    keys = rows["sic_section"].astype(str).str.strip()
    if keys.duplicated().any():
        raise ValueError("RTI by section repeats a section.")
    out: dict[str, tuple[float, float]] = {}
    for key, emp, pay in zip(
        keys,
        rows["payrolled_employees"].to_numpy(np.float64),
        rows["aggregate_pay_gbp"].to_numpy(np.float64),
        strict=True,
    ):
        if key in _FRAME_SECTIONS and not (
            np.isfinite(emp) and np.isfinite(pay) and emp > 0 and pay > 0
        ):
            raise ValueError(f"RTI section {key} has a non-positive value.")
        out[key] = (float(emp), float(pay))
    absent = sorted(set(sections) - set(out))
    if absent:
        raise ValueError(f"frame sections {absent} have no RTI row.")
    return out


# --- per-row values --------------------------------------------------------------


def coverage_values(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-row arrays the measures read, with weighted amounts ``w_*``."""

    _check_table(table, "table")
    taxes = uk_firm_tax_doubles(table)
    v: dict[str, np.ndarray] = {
        "weight": table["firm_weight"].to_numpy(np.float64),
        "in_frame": table["in_frame"].to_numpy(bool),
        "status": table["ons_legal_status"].to_numpy().astype(np.int64),
        "section": table["firm_sic_section"].astype(str).to_numpy(),
        "public_body": table["firm_is_public_body"].to_numpy(bool),
        "employees": table["firm_employees"].to_numpy(np.float64),
        "ons_employment": table["ons_employment"].to_numpy(np.float64),
        "paybill": table["firm_paybill"].to_numpy(np.float64),
        "nic": taxes["firm_employer_ni"].astype(np.float64),
        "nic_before_allowance": taxes["firm_employer_ni_before_allowance"].astype(
            np.float64
        ),
        "employment_allowance": taxes["employment_allowance"].astype(np.float64),
        "levy": taxes["apprenticeship_levy"].astype(np.float64),
        "levy_float32": taxes["apprenticeship_levy"],
    }
    for key in _AMOUNTS:
        v[f"w_{key}"] = v[key] * v["weight"]
    return v


def _figures(v: Mapping[str, np.ndarray], mask: np.ndarray, keys=None) -> dict:
    out: dict[str, Any] = {
        "firms": float(v["weight"][mask].sum()),
        "rows": int(mask.sum()),
    }
    for key in _AMOUNTS:
        out[key] = float(v[f"w_{key}"][mask].sum())
    if keys is not None:
        out = {k: out[k] for k in keys}
    return out


def _group_masks(v: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    f, s = v["in_frame"], v["status"]
    return {
        "private": f & np.isin(s, (1, 2, 3, 4)),
        "public": f & np.isin(s, _S),
        "non_profit": f & (s == 7),
        "out_of_frame": ~f,
    }


# --- M2-M5: the four-way split, public bodies, mean pay, shares --------------------


def four_way_split(v: Mapping[str, np.ndarray]) -> dict[str, Any]:
    f, s, pb = v["in_frame"], v["status"], v["public_body"]
    parts = {
        "all": np.ones(len(s), dtype=bool),
        **_group_masks(v),
        "public_5": f & (s == 5),
        "public_6": f & (s == 6),
        "in_frame_4": f & (s == 4),
        "out_of_frame_4": ~f & (s == 4),
        "out_of_frame_5_6": ~f & np.isin(s, _S),
        "out_of_frame_4_6": ~f & np.isin(s, (4, 5, 6)),
        "public_bodies": pb,
        "excluding_public_bodies": ~pb,
    }
    figures = {name: _figures(v, mask) for name, mask in parts.items()}
    # The reconciliation: public bodies by status (in-frame 4 + public +
    # out-of-frame 4-6), beside the column's figures.
    figures["public_bodies_by_status"] = {
        k: figures["in_frame_4"][k]
        + figures["public"][k]
        + figures["out_of_frame_4_6"][k]
        for k in figures["all"]
    }
    mean_pay = {
        name: _div(figures[name]["paybill"], figures[name]["employees"])
        for name in (
            "public_bodies",
            "excluding_public_bodies",
            "public",
            "public_5",
            "public_6",
            "in_frame_4",
            "non_profit",
            "private",
            "all",
        )
    }
    all_ = figures["all"]
    shares = {
        "public_bodies_nic": _div(figures["public_bodies"]["nic"], all_["nic"]),
        "public_bodies_levy": _div(figures["public_bodies"]["levy"], all_["levy"]),
        "public_nic": _div(figures["public"]["nic"], all_["nic"]),
        "public_levy": _div(figures["public"]["levy"], all_["levy"]),
    }
    against = {
        f"{part} {tax} / official": figures[part][tax] / base
        for part in ("all", "public_bodies", "excluding_public_bodies")
        for tax, base in (("nic", NIC_OFFICIAL_GBP), ("levy", LEVY_OFFICIAL_GBP))
    }
    return {
        "figures": figures,
        "mean_pay": mean_pay,
        "shares": shares,
        "against_official": against,
    }


def public_split(v: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """The doubles in ``public_split.json``'s layout (P5)."""

    pb = v["public_body"]
    out: dict[str, Any] = {}
    for name, key in (
        ("firm_employer_ni_before_allowance", "nic_before_allowance"),
        ("employment_allowance", "employment_allowance"),
        ("firm_employer_ni", "nic"),
        ("apprenticeship_levy", "levy"),
        ("firm_paybill", "paybill"),
        ("firm_employees", "employees"),
    ):
        wx = v[f"w_{key}"]
        out[name] = {
            "all": float(wx.sum()),
            "public_bodies": float(wx[pb].sum()),
            "excluding_public_bodies": float(wx[~pb].sum()),
        }
    out["public_body_weight"] = float(v["weight"][pb].sum())
    return out


# --- M6, M9: sections against RTI -------------------------------------------------


def section_table(v: Mapping[str, np.ndarray], rti: Any) -> dict[str, Any]:
    """Every section split by group, and O, P, Q, O+P+Q against RTI.

    A section's frame figures are on the whole table (every group, in and out
    of the frame).
    """

    sections = sorted(set(v["section"]))
    rti_rows = _rti(rti, set(sections) | {"O", "P", "Q"})
    groups = _group_masks(v)
    priv_np = groups["private"] | groups["non_profit"]
    by_section: dict[str, Any] = {}
    for section in sections:
        in_section = v["section"] == section
        entry = {"all": _figures(v, in_section)}
        for name, mask in groups.items():
            entry[name] = _figures(v, in_section & mask)
        entry["public_bodies"] = _figures(v, in_section & v["public_body"])
        emp, pay = rti_rows[section]
        entry["rti_employees"], entry["rti_pay"] = emp, pay
        entry["private_non_profit_over_rti"] = (
            float(v["w_employees"][in_section & priv_np].sum()) / emp
        )
        by_section[section] = entry
    focus: dict[str, Any] = {}
    for name, secs in _FOCUS.items():
        mask = np.isin(v["section"], secs)
        frame = _figures(v, mask)
        pnp = _figures(v, mask & priv_np)
        public = _figures(v, mask & groups["public"])
        rti_emp = sum(rti_rows[s][0] for s in secs)
        rti_pay = sum(rti_rows[s][1] for s in secs)
        frame_pay_per_head = _div(frame["paybill"], frame["employees"])
        focus[name] = {
            "frame_employees": frame["employees"],
            "frame_paybill": frame["paybill"],
            "rti_employees": rti_emp,
            "rti_pay": rti_pay,
            "paybill_over_rti": frame["paybill"] / rti_pay,
            "employees_over_rti": frame["employees"] / rti_emp,
            "pay_per_head_over_rti": (
                None
                if frame_pay_per_head is None
                else frame_pay_per_head / (rti_pay / rti_emp)
            ),
            "private_non_profit_employees": pnp["employees"],
            "public_employees": public["employees"],
            "private_non_profit_over_frame": _div(pnp["employees"], frame["employees"]),
            "private_non_profit_over_rti": pnp["employees"] / rti_emp,
            "public_over_rti": public["employees"] / rti_emp,
        }
    return {"by_section": by_section, "focus": focus}


# --- M10: placement of the pinned headcount ---------------------------------------


def placement(v: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Share of public (in-frame 5-6) ``firm_employees`` by section."""

    public = _group_masks(v)["public"]
    total = float(v["w_employees"][public].sum())
    sections = sorted(set(v["section"]))
    amounts = {
        s: float(v["w_employees"][public & (v["section"] == s)].sum()) for s in sections
    }
    other = float(
        v["w_employees"][public & ~np.isin(v["section"], ("O", "P", "Q"))].sum()
    )
    share = {s: _div(a, total) for s, a in amounts.items()}
    return {
        "public_employees": total,
        "employees_by_section": amounts,
        "share_by_section": share,
        "O": _div(amounts.get("O", 0.0), total),
        "P": _div(amounts.get("P", 0.0), total),
        "Q": _div(amounts.get("Q", 0.0), total),
        "other": _div(other, total),
    }


# --- M7: 250+ ----------------------------------------------------------------------


def _table12(table12: pd.DataFrame) -> pd.DataFrame:
    t = table12.copy()
    t["industry_group"] = t["industry_group"].astype(str).str.strip()
    t["employment_band"] = t["employment_band"].astype(str).str.strip()
    return t


def _t3_bands(values: np.ndarray, labels: list[str]) -> np.ndarray:
    # As the T3 tool's ``_bands``: lower edges, clipped into the label list.
    lowers = parse_turnover_band_lowers(labels)
    names = np.array(list(lowers), dtype=object)
    idx = turnover_band_index(np.asarray(values, dtype=np.float64), lowers)
    return names[np.clip(idx, 0, len(names) - 1)]


def top_band_table(
    v: Mapping[str, np.ndarray],
    table12: pd.DataFrame,
    pins: Mapping[int, float],
    record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Statuses 4-7 at 250+, in-frame rows, by final band; draw-time counts."""

    t12 = _table12(table12)
    labels = list(dict.fromkeys(t12["employment_band"]))
    top = labels[-1]
    f, s, emp = v["in_frame"], v["status"], v["ons_employment"]
    cells: dict[str, dict[str, Any]] = {}
    for name, codes in (
        ("4", (4,)),
        ("5", (5,)),
        ("6", (6,)),
        ("7", (7,)),
        ("5-6", _S),
    ):
        rows = f & np.isin(s, codes)
        cells[name] = {
            label: _figures(v, rows & (emp >= low) & (emp < high), _BAND_FIGURES)
            for label, low, high in _FINAL_BANDS
        }
    t12_top = {
        code: float(
            t12[(t12["legal_status"] == code) & (t12["employment_band"] == top)][
                "enterprises"
            ].sum()
        )
        for code in (4, 5, 6, 7)
    }
    out: dict[str, Any] = {
        "cells": cells,
        "table12_top": t12_top,
        "final_count_over_table12": {
            str(code): _div(cells[str(code)]["250+"]["firms"], t12_top[code])
            for code in (4, 5, 6, 7)
        },
        "B1 statuses 5-6 employees at 250+ / pins": cells["5-6"]["250+"]["employees"]
        / float(sum(pins.values())),
        "B2 statuses 5-6 employees at 1000+ / pins": cells["5-6"]["1000+"]["employees"]
        / float(sum(pins.values())),
        "B3 status 7 employees at 250+": cells["7"]["250+"]["employees"],
    }
    if record is not None:
        # Draw-time bands are Table 12's: at 250+ only the top band exists,
        # so the sub-bands have no draw-time count.
        draw = {
            str(code): float(
                sum(
                    c["statuses"][str(code)]["after"]
                    for c in record["cells"]
                    if c["employment_band"] == top
                )
            )
            for code in (4, 5, 6, 7)
        }
        out["draw_time_firms"] = draw
        out["draw_time_count_over_table12"] = {
            k: _div(x, t12_top[int(k)]) for k, x in draw.items()
        }
    return out


def status_band_over_table12(
    v: Mapping[str, np.ndarray],
    table12: pd.DataFrame,
    record: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """T3's status group x band / Table 12, with the T3 tool's scope (P3).

    In-frame rows, Table 12's bands on final ``ons_employment`` (no turnover
    filter), Table 12 summed over every industry group; with ``record``, the
    draw-time counts from its cells (``statuses.{s}.after``).
    """

    t12 = _table12(table12)
    labels = list(dict.fromkeys(t12["employment_band"]))
    band = _t3_bands(v["ons_employment"], labels)

    def denominator(codes, b) -> float:
        return max(
            float(
                t12[t12["legal_status"].isin(codes) & (t12["employment_band"] == b)][
                    "enterprises"
                ].sum()
            ),
            1e-300,
        )

    if record is None:
        return {
            g: {
                b: float(
                    v["weight"][
                        v["in_frame"] & np.isin(v["status"], codes) & (band == b)
                    ].sum()
                )
                / denominator(codes, b)
                for b in labels
            }
            for g, codes in _T3_GROUPS.items()
        }
    return {
        g: {
            b: sum(
                c["statuses"][str(k)]["after"]
                for c in record["cells"]
                if c["employment_band"] == b
                for k in codes
            )
            / denominator(codes, b)
            for b in labels
        }
        for g, codes in _T3_GROUPS.items()
    }


# --- M11: row classes ----------------------------------------------------------------


def row_classes(ref_status: np.ndarray, step_status: np.ndarray) -> np.ndarray:
    """Each row's class C1a, C1b, C2, C3 or C4 (section 3)."""

    a, b = np.isin(ref_status, _S), np.isin(step_status, _S)
    out = np.full(len(ref_status), "C4", dtype=object)
    out[a & b & (ref_status == step_status)] = "C1a"
    out[a & b & (ref_status != step_status)] = "C1b"
    out[~a & b] = "C2"
    out[a & ~b] = "C3"
    return out


def class_decomposition(
    vr: Mapping[str, np.ndarray], vs: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    """Per class, in and out of the frame apart, on both builds: nationally and
    for O, P and Q, with each scope's step - ref change."""

    labels = row_classes(vr["status"], vs["status"])
    frame = vr["in_frame"]
    scopes = {
        "national": np.ones(len(labels), dtype=bool),
        "O": vr["section"] == "O",
        "P": vr["section"] == "P",
        "Q": vr["section"] == "Q",
    }
    out: dict[str, Any] = {}
    for scope, in_scope in scopes.items():
        ref_total = _figures(vr, in_scope, _CLASS_FIGURES)
        step_total = _figures(vs, in_scope, _CLASS_FIGURES)
        entry: dict[str, Any] = {
            "ref": ref_total,
            "step": step_total,
            "change": {k: step_total[k] - ref_total[k] for k in _CLASS_FIGURES},
            "classes": {},
        }
        for cls in UK_FIRM_PUBLIC_SECTOR_COVERAGE_CLASSES:
            per: dict[str, Any] = {}
            for part, sel in (
                ("in_frame", frame),
                ("out_of_frame", ~frame),
                ("both", np.ones(len(labels), dtype=bool)),
            ):
                mask = in_scope & (labels == cls) & sel
                r = _figures(vr, mask, _CLASS_FIGURES)
                s = _figures(vs, mask, _CLASS_FIGURES)
                per[part] = {
                    "ref": r,
                    "step": s,
                    "change": {k: s[k] - r[k] for k in _CLASS_FIGURES},
                }
            entry["classes"][cls] = per
        out[scope] = entry
    return out


def factor_test(
    vr: Mapping[str, np.ndarray],
    vs: Mapping[str, np.ndarray],
    rho: Mapping[int, float],
) -> dict[int, dict[str, Any]]:
    """In-frame C1a rows of status s: weighted ``firm_employees`` step / ref,
    beside rho_s (section 5.4 item 1)."""

    labels = row_classes(vr["status"], vs["status"])
    low, high = UK_FIRM_PUBLIC_SECTOR_COVERAGE_PREDICTIONS["1 factor test band"]
    out = {}
    for s in _S:
        mask = (labels == "C1a") & vr["in_frame"] & (vr["status"] == s)
        ref_sum = float(vr["w_employees"][mask].sum())
        step_sum = float(vs["w_employees"][mask].sum())
        ratio = _div(step_sum, ref_sum)
        bounds = (low * rho[s], high * rho[s])
        out[s] = {
            "rows": int(mask.sum()),
            "ref": ref_sum,
            "step": step_sum,
            "ratio": ratio,
            "rho": float(rho[s]),
            "bounds": bounds,
            "holds": ratio is not None and bounds[0] <= ratio <= bounds[1],
        }
    return out


# --- section 5.4 predictions, 5.5 evidence, section 10 triggers ---------------------


def _in(value: float | None, rng: tuple[float, float]) -> bool:
    return value is not None and rng[0] <= value <= rng[1]


def predictions(
    dec: Mapping[str, Any],
    ft: Mapping[int, Mapping[str, Any]],
    sections: Mapping[str, Mapping[str, Any]],
    places: Mapping[str, Mapping[str, Any]],
    splits: Mapping[str, Mapping[str, Any]],
    pin_residuals: Mapping[str, float],
    c2_ref_nic_outside_public_bodies: float,
) -> dict[str, dict[str, Any]]:
    """Section 5.4 items 1-7 and the placement directions, per seed.

    ``c2_ref_nic_outside_public_bodies`` is C2's ``ref`` NIC on rows that were
    not public bodies on ``ref`` (item 6's numerator, amendment A4).

    Each item has ``holds``; dagger items have ``dagger`` True and an
    ``unexpected`` flag (item 2: below 0.50; items 1 and 3: any miss).
    """

    p = UK_FIRM_PUBLIC_SECTOR_COVERAGE_PREDICTIONS
    out: dict[str, dict[str, Any]] = {}
    out["1"] = {
        "dagger": True,
        "value": {s: ft[s]["ratio"] for s in _S},
        "bounds": {s: ft[s]["bounds"] for s in _S},
        "holds": all(ft[s]["holds"] for s in _S),
    }
    out["1"]["unexpected"] = not out["1"]["holds"]

    o = dec["O"]
    c1 = sum(o["classes"][c]["both"]["change"]["nic"] for c in ("C1a", "C1b"))
    share = _div(c1, o["change"]["nic"])
    out["2"] = {
        "dagger": True,
        "value": share,
        "range": p["2 C1 share of O's NIC change"],
        "holds": _in(share, p["2 C1 share of O's NIC change"]),
        "unexpected": share is None or share < p["2 unexpected below"],
    }

    def public_in(build: str, section: str) -> float:
        entry = sections[build]["by_section"].get(section)
        return entry["public"]["employees"] if entry else 0.0

    o_ref, o_step = public_in("ref", "O"), public_in("step", "O")
    out["3"] = {
        "dagger": True,
        "value": {"ref": o_ref, "step": o_step},
        "holds": o_step < o_ref,
    }
    out["3"]["unexpected"] = not out["3"]["holds"]

    nat_c2 = dec["national"]["classes"]["C2"]["both"]
    p_c2 = dec["P"]["classes"]["C2"]["both"]
    p_share = _div(p_c2["step"]["employees"], nat_c2["step"]["employees"])
    all_sections = sorted(
        set(sections["ref"]["by_section"]) | set(sections["step"]["by_section"])
    )
    rise = {s: public_in("step", s) - public_in("ref", s) for s in all_sections}
    # "P has the largest rise": strictly larger than every other section's.
    p_largest = "P" in rise and all(rise["P"] > r for s, r in rise.items() if s != "P")
    out["4"] = {
        "dagger": False,
        "value": {"P share of C2 step employees": p_share, "rise by section": rise},
        "range": p["4 P share of C2 step employees"],
        "holds": _in(p_share, p["4 P share of C2 step employees"]) and p_largest,
        "P largest rise": p_largest,
    }

    nat = dec["national"]
    c2_step = nat_c2["step"]["employees"]
    c2_ref = nat_c2["ref"]["employees"]
    c3_step = nat["classes"]["C3"]["both"]["step"]["employees"]
    c3_ref = nat["classes"]["C3"]["both"]["ref"]["employees"]
    d_c4 = nat["classes"]["C4"]["both"]["change"]["employees"]
    residuals = pin_residuals["step"] - pin_residuals["ref"]
    terms = -c2_ref + c3_step + d_c4 + residuals
    out["5"] = {
        "dagger": False,
        "value": {
            "C2 step employees": c2_step,
            "C2 ref employees": c2_ref,
            "delta C4": d_c4,
            "C3 step employees": c3_step,
            "pin residuals step - ref": residuals,
            "national change": nat["change"]["employees"],
            "-C2(ref) + C3(step) + delta C4 + residuals": terms,
            "identity residual": nat["change"]["employees"] - terms,
        },
        "holds": _in(c2_step, p["5 C2 step employees"])
        and _in(c2_ref, p["5 C2 ref employees"])
        and abs(d_c4) <= p["5 |delta C4| at most"],
    }

    # Item 6 (amendment A4, pre-run): the GBP 1.2-2.8bn clause is on all of
    # C2; the >= 0.6 clause's numerator is C2's ref NIC on rows that were not
    # public bodies on ref (a C2 row of status 4 on ref was a public body, so
    # its NIC is not part of the fall outside public bodies). The all-C2 ratio
    # is kept as a memo.
    c2_ref_nic = nat_c2["ref"]["nic"]
    fall = (
        splits["ref"]["figures"]["excluding_public_bodies"]["nic"]
        - splits["step"]["figures"]["excluding_public_bodies"]["nic"]
    )
    ratio = c2_ref_nic_outside_public_bodies / fall if fall > 0 else None
    out["6"] = {
        "dagger": False,
        "value": {
            "C2 ref NIC": c2_ref_nic,
            "C2 ref NIC outside public bodies on ref": c2_ref_nic_outside_public_bodies,
            "NIC fall outside public bodies (ref - step)": fall,
            "C2 ref NIC outside public bodies / fall": ratio,
            "memo: all C2 ref NIC / fall": c2_ref_nic / fall if fall > 0 else None,
        },
        "holds": _in(c2_ref_nic, p["6 C2 ref NIC"])
        and ratio is not None
        and ratio >= p["6 C2 ref NIC / NIC fall outside public bodies at least"],
    }

    out["7"] = {
        "dagger": False,
        "value": {"C3 ref employees": c3_ref, "C3 step employees": c3_step},
        "holds": c3_ref < p["7 C3 ref employees below"]
        and c3_step < p["7 C3 step employees below"],
    }

    o_share = (places["ref"]["O"], places["step"]["O"])
    p_share_l = (places["ref"]["P"], places["step"]["P"])
    falls = None not in o_share and o_share[1] < o_share[0]
    rises = None not in p_share_l and p_share_l[1] > p_share_l[0]
    # Section 9.2's direction line: O's share falling is tied to item 3's
    # dagger (a miss is unexpected); P's share rising has no dagger (a miss is
    # a surprise).
    out["O share falls"] = {
        "dagger": True,
        "value": o_share,
        "holds": falls,
        "unexpected": not falls,
    }
    out["P share rises"] = {"dagger": False, "value": p_share_l, "holds": rises}
    return out


def os14_evidence(
    focus_ref: Mapping[str, Mapping[str, Any]],
    focus_step: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Section 5.5: O and P paybill / RTI further from 1 on ``step`` than ``ref``."""

    out: dict[str, Any] = {}
    for name in ("O", "P", "Q", "O+P+Q"):
        r = focus_ref[name]["paybill_over_rti"]
        s = focus_step[name]["paybill_over_rti"]
        out[name] = {"ref": r, "step": s, "further": abs(s - 1) > abs(r - 1)}
    out["O and P further"] = out["O"]["further"] and out["P"]["further"]
    return out


def trigger_flags(
    focus_step: Mapping[str, Mapping[str, Any]], place_step: Mapping[str, Any]
) -> dict[str, Any]:
    """Section 10's PR1 and PR2 on one seed's ``step``."""

    t = UK_FIRM_PUBLIC_SECTOR_COVERAGE_TRIGGERS
    p, q = focus_step["P"], focus_step["Q"]
    share = place_step["P"]
    pr1 = {
        "P paybill / RTI": p["paybill_over_rti"],
        "Q paybill / RTI": q["paybill_over_rti"],
        "P share of public employees": share,
    }
    pr1["fires"] = (
        p["paybill_over_rti"] > t["PR1 P paybill / RTI above"]
        and q["paybill_over_rti"] < t["PR1 Q paybill / RTI below"]
        and share is not None
        and share >= t["PR1 P share of public employees at least"]
    )
    pr2 = {
        "P employees / RTI": p["employees_over_rti"],
        "P private and non-profit / RTI employees": p["private_non_profit_over_rti"],
    }
    pr2["fires"] = (
        p["employees_over_rti"] > t["PR2 P employees / RTI above"]
        and p["private_non_profit_over_rti"]
        >= t["PR2 P private and non-profit / RTI employees at least"]
    )
    return {"PR1": pr1, "PR2": pr2}


def seeds_outcome(flags: Mapping[Any, bool]) -> str:
    """ "yes" if every seed holds, "no" if none, "mixed" otherwise."""

    values = set(bool(x) for x in flags.values())
    if values == {True}:
        return "yes"
    if values == {False}:
        return "no"
    return "mixed"


def t4a_inputs(
    vs: Mapping[str, np.ndarray],
    step_receipt: Mapping[str, Any],
    sections_step: Mapping[str, Any],
) -> dict[str, Any]:
    """The inputs a T4a pre-registration would need (section 10)."""

    # By section and status over every status 5 or 6 row, in and out of the
    # frame: the rescale's own scope.
    factors = public_factors(step_receipt, "step")
    by: dict[str, Any] = {}
    for section in sorted(set(vs["section"])):
        entry = {}
        for s in _S:
            rows = (vs["section"] == section) & (vs["status"] == s)
            f = factors[s]["scale_factor"]
            post = vs["ons_employment"][rows]
            pre = np.round(post / f) if f > 2 else None
            entry[str(s)] = {
                "rows": int(rows.sum()),
                "weight": float(vs["weight"][rows].sum()),
                "pre_rescale_employees": (
                    None if pre is None else float((pre * vs["weight"][rows]).sum())
                ),
                "post_rescale_employees": float(vs["w_ons_employment"][rows].sum()),
                "largest_headcount": float(post.max()) if post.size else 0.0,
            }
        by[section] = entry
    q = sections_step["by_section"].get("Q")
    return {
        "by_section_and_status": by,
        "private_non_profit_over_rti": {
            s: e["private_non_profit_over_rti"]
            for s, e in sections_step["by_section"].items()
        },
        "Q public rows": q["public"]["rows"] if q else 0,
        "Q public weight": q["public"]["firms"] if q else 0.0,
    }


# --- P4, P3, section 14 ----------------------------------------------------------------


def pin_check(
    v: Mapping[str, np.ndarray],
    receipt: Mapping[str, Any],
    pins: Mapping[int, float],
    name: str = "receipt",
) -> dict[str, Any]:
    """P4 on one build: statuses 5 and 6 at the pin, the receipt, the sections."""

    sectors = public_factors(receipt, name)
    detail: dict[str, Any] = {}
    holds = True
    for s in _S:
        rows = v["status"] == s
        total = float(v["w_ons_employment"][rows].sum())
        limit = 0.5 * float(v["weight"][rows].max()) if rows.any() else 0.0
        after = sectors[s]["weighted_employment_after"]
        split = {
            sec: float(v["w_ons_employment"][rows & (v["section"] == sec)].sum())
            for sec in sorted(set(v["section"]))
        }
        by_section = sum(split.values())
        ok = (
            rows.any()
            and abs(total - pins[s]) <= limit
            and abs(total - after) <= 1e-9 * max(abs(after), 1.0)
            and abs(by_section - total) <= 1e-9 * max(abs(total), 1.0)
        )
        holds &= bool(ok)
        detail[str(s)] = {
            "weighted ons_employment": total,
            "pin": float(pins[s]),
            "half largest row weight": limit,
            "receipt weighted_employment_after": after,
            "by section (M1)": split,
            "sections sum": by_section,
            "holds": bool(ok),
        }
    rows = np.isin(v["status"], (4, 5, 6, 7))
    differ = int((v["employees"][rows] != v["ons_employment"][rows]).sum())
    detail["status 4-7 rows with firm_employees != ons_employment"] = differ
    return {"holds": bool(holds and differ == 0), "detail": detail}


def _taxes_by_section(v: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    # As ``uk_firm_tax_totals_record``'s ``by_section``: whole table.
    return {
        s: {
            "firm_employer_ni": float(
                (v["nic"] * v["weight"])[v["section"] == s].sum()
            ),
            "apprenticeship_levy": float(
                (v["levy"] * v["weight"])[v["section"] == s].sum()
            ),
        }
        for s in sorted(set(v["section"]))
    }


def _levy_payers(v: Mapping[str, np.ndarray]) -> dict[str, float]:
    payers = np.asarray(v["levy_float32"] > 0, dtype=bool)
    return {
        "payers": float(v["weight"][payers].sum()),
        "paybill_of_payers": float((v["paybill"] * v["weight"])[payers].sum()),
    }


def _public_bodies(v: Mapping[str, np.ndarray]) -> dict[str, float]:
    pb = v["public_body"]
    return {
        "paybill": float((v["weight"] * v["paybill"])[pb].sum()),
        "employer NIC": float((v["weight"] * v["nic"])[pb].sum()),
        "levy": float((v["weight"] * v["levy"])[pb].sum()),
    }


def t3_ties(
    vr: Mapping[str, np.ndarray],
    vs: Mapping[str, np.ndarray],
    ref_receipt: Mapping[str, Any],
    step_receipt: Mapping[str, Any],
    table12: pd.DataFrame,
) -> dict[str, Any]:
    """The P3 figures, in the T3 tool's ``figures[seed]`` layout and keys."""

    record = _record(step_receipt)
    f_ref = public_factors(ref_receipt, "ref")
    f_step = public_factors(step_receipt, "step")
    out: dict[str, Any] = {
        f"status {s} in frame": float(
            vs["weight"][vs["in_frame"] & (vs["status"] == s)].sum()
        )
        for s in range(1, 8)
    }
    out["public bodies"] = {"ref": _public_bodies(vr), "step": _public_bodies(vs)}
    out["taxes by section"] = {
        "ref": _taxes_by_section(vr),
        "step": _taxes_by_section(vs),
    }
    out["public factors, ref"] = {str(s): f_ref[s]["scale_factor"] for s in _S}
    out["central government factor"] = f_step[5]["scale_factor"]
    out["local government factor"] = f_step[6]["scale_factor"]
    out["status x band / Table 12"] = {
        "ref": status_band_over_table12(vr, table12),
        "step": status_band_over_table12(vs, table12),
        "step, draw-time (record)": status_band_over_table12(vs, table12, record),
    }
    out["levy payers"] = {"ref": _levy_payers(vr), "step": _levy_payers(vs)}
    return out


def section14_checks(v: Mapping[str, np.ndarray]) -> dict[str, int]:
    """Rows section 14 calls unexpected, on one build."""

    oof = ~v["in_frame"]
    public_oof = oof & np.isin(v["status"], _S)
    return {
        "out-of-frame rows outside 5-6 with paybill or employees": int(
            (
                oof
                & ~np.isin(v["status"], _S)
                & ((v["paybill"] > 0) | (v["employees"] > 0))
            ).sum()
        ),
        "out-of-frame 5-6 rows with firm_employees != 1": int(
            (public_oof & (v["employees"] != 1)).sum()
        ),
        "public-body rows with EA above 0": int(
            (v["public_body"] & (v["employment_allowance"] > 0)).sum()
        ),
    }


# --- R3 / P6 identities ------------------------------------------------------------------


def _rel(a: float, b: float, scale: float = 0.0) -> float:
    denominator = max(abs(b), abs(scale))
    return abs(a - b) / denominator if denominator > 0 else abs(a - b)


def identities(result: Mapping[str, Any]) -> dict[str, float]:
    """R3's identities on a seed's result; each value is a relative residual."""

    out: dict[str, float] = {}
    keys = ("firms", "rows", *_AMOUNTS)
    for build in ("ref", "step"):
        fig = result["split"][build]["figures"]
        for k in keys:
            groups = sum(fig[g][k] for g in UK_FIRM_PUBLIC_SECTOR_COVERAGE_GROUPS)
            out[f"{build}: four groups = all ({k})"] = _rel(groups, fig["all"][k])
            out[f"{build}: public bodies + excluding = all ({k})"] = _rel(
                fig["public_bodies"][k] + fig["excluding_public_bodies"][k],
                fig["all"][k],
            )
            out[
                f"{build}: public bodies = in-frame 4 + public + out-of-frame 4-6 ({k})"
            ] = _rel(fig["public_bodies_by_status"][k], fig["public_bodies"][k])
            by = result["sections"][build]["by_section"]
            for part in ("all", *UK_FIRM_PUBLIC_SECTOR_COVERAGE_GROUPS):
                total = sum(e[part][k] for e in by.values())
                out[f"{build}: sections sum to the total ({part}, {k})"] = _rel(
                    total, fig[part][k]
                )
        shares = result["placement"][build]["share_by_section"]
        if result["placement"][build]["public_employees"] > 0:
            out[f"{build}: placement shares sum to 1"] = _rel(
                sum(x for x in shares.values()), 1.0
            )
            parts = [result["placement"][build][k] for k in ("O", "P", "Q", "other")]
            out[f"{build}: placement O + P + Q + other = 1"] = _rel(sum(parts), 1.0)
    # Section 5.4 item 5's identity ("by identity (P6)"), at the level's scale.
    if "predictions" in result:
        five = result["predictions"]["5"]["value"]
        nat = result["classes"]["national"]
        out["item 5: national change = -C2(ref) + C3(step) + delta C4 + residuals"] = (
            _rel(
                five["-C2(ref) + C3(step) + delta C4 + residuals"],
                five["national change"],
                max(abs(nat["ref"]["employees"]), abs(nat["step"]["employees"])),
            )
        )
    for scope, entry in result["classes"].items():
        for k in _CLASS_FIGURES:
            scale = max(abs(entry["ref"][k]), abs(entry["step"][k]))
            for part, frames in (
                ("classes", ("both",)),
                ("classes x frame", ("in_frame", "out_of_frame")),
            ):
                pieces = [
                    entry["classes"][c][fr]["change"][k]
                    for c in UK_FIRM_PUBLIC_SECTOR_COVERAGE_CLASSES
                    for fr in frames
                ]
                out[f"{part} sum to the change ({scope}, {k})"] = _rel(
                    sum(pieces), entry["change"][k], scale
                )
    return out


# --- one seed --------------------------------------------------------------------------


def uk_firm_public_sector_coverage(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    ref_receipt: Mapping[str, Any],
    step_receipt: Mapping[str, Any],
    rti: Any,
    table12: pd.DataFrame,
    pins: Mapping[int, float],
) -> dict[str, Any]:
    """Every T4 figure for one seed's ``ref``/``step`` pair (sections 4, 5, 9, 10).

    ``pins`` maps statuses 5 and 6 to the ONS Table 1 headcounts
    (``read_uk_firm_public_sector_source(...).headcount``).
    """

    check_uk_firm_public_sector_pair(ref, step)
    record = _record(step_receipt)
    f_ref = public_factors(ref_receipt, "ref")
    f_step = public_factors(step_receipt, "step")
    vr, vs = coverage_values(ref), coverage_values(step)
    rho = {s: f_step[s]["scale_factor"] / f_ref[s]["scale_factor"] for s in _S}
    split = {"ref": four_way_split(vr), "step": four_way_split(vs)}
    sections = {"ref": section_table(vr, rti), "step": section_table(vs, rti)}
    places = {"ref": placement(vr), "step": placement(vs)}
    places["change"] = {
        k: (
            None
            if places["ref"][k] is None or places["step"][k] is None
            else places["step"][k] - places["ref"][k]
        )
        for k in ("O", "P", "Q", "other")
    }
    dec = class_decomposition(vr, vs)
    ft = factor_test(vr, vs, rho)
    pin_residuals = {
        name: float(v["w_employees"][np.isin(v["status"], _S)].sum())
        - float(sum(pins[s] for s in _S))
        for name, v in (("ref", vr), ("step", vs))
    }
    result: dict[str, Any] = {
        "factors": {"ref": f_ref, "step": f_step, "rho": rho},
        "split": split,
        "sections": sections,
        "placement": places,
        "top_band": {
            "ref": top_band_table(vr, table12, pins),
            "step": top_band_table(vs, table12, pins, record),
        },
        "classes": dec,
        "factor_test": ft,
        "pin_residuals_firm_employees": pin_residuals,
        "public_split": {"ref": public_split(vr), "step": public_split(vs)},
        "t3_ties": t3_ties(vr, vs, ref_receipt, step_receipt, table12),
        "pins": {
            "ref": pin_check(vr, ref_receipt, pins, "ref"),
            "step": pin_check(vs, step_receipt, pins, "step"),
        },
        "section14": {"ref": section14_checks(vr), "step": section14_checks(vs)},
    }
    c2_outside = (row_classes(vr["status"], vs["status"]) == "C2") & ~vr["public_body"]
    result["predictions"] = predictions(
        dec,
        ft,
        sections,
        places,
        split,
        pin_residuals,
        float(vr["w_nic"][c2_outside].sum()),
    )
    result["evidence"] = os14_evidence(
        sections["ref"]["focus"], sections["step"]["focus"]
    )
    result["triggers"] = trigger_flags(sections["step"]["focus"], places["step"])
    result["t4a_inputs"] = t4a_inputs(vs, step_receipt, sections["step"])
    result["identities"] = identities(result)
    return result
