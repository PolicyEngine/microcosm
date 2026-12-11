"""UK firm ABS check: the solved frame against the Annual Business Survey 2024.

Opt-in (``build_uk_firm_dataset(abs_check_dir=...)``, CLI
``--abs-check-dir``; tier 2 step 4), status ``assumed``, role **check**. It
reads one pinned file before the build, uses it only after the solve, and
changes nothing: no generation,
thinning, target, solve or export step reads it, and the weights and firm
table are the same with and without it. The receipt's ``uk_firm_abs_check``
records, by SIC section and for trade divisions 45, 46 and 47:

- turnover coverage: weighted frame turnover against ABS turnover, at base
  and final weights;
- the frame's turnover-weighted input ratio against ABS purchases over
  turnover, with ``1 - aGVA / turnover`` as a second reference; with step 1
  on (``sut_input_ratio``), each gap is split into the SUT target less ABS
  and the solve's drift from the target;
- in total only, frame turnover less inputs against ABS aGVA.

**Source** (``tests/fixtures/uk/firm_vat_composition_2024/``):
``abs_section_turnover.csv``, ABS 2024 results (released 26 May 2026), the
same file #1786 reads, pinned here by sha256. It covers the non-financial
business economy: no K or O row, and A, P and Q are "part" rows.

**Section sets.** The 14 comparable sections (B-J, L, M, N, R, S) enter the
totals. A, P and Q are shown apart and never totalled. K, O and any other
section have no ABS row; their frame turnover is recorded on its own.

**Concepts, assumed and not re-read from the ABS methodology:** turnover
excludes VAT; purchases include goods bought for resale and energy, exclude
employment costs and capital spending, and are not adjusted for stock
changes; trade is on gross sales on both sides (step 1 rescales G to gross
sales); ABS covers businesses on the same register as the frame; the "part"
rows leave out most of farming (A) and public provision (P, Q). ABS is
calendar 2024 and the frame 2024-25, with no adjustment.

This is not a held-out test of step 1: ABS was seen at design stage (step 1's
G ratio against ABS 0.842, #1786's G weights, the tier 2 design note).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections

UK_FIRM_ABS_CHECK_STATUS = "assumed"
UK_FIRM_ABS_CHECK_FILE = "abs_section_turnover.csv"
UK_FIRM_ABS_CHECK_SHA256 = (
    "ee9c712681512e65821c44c387c0eb6a6ed70db66ad24f394c62b33295f8faaa"
)
UK_FIRM_ABS_CHECK_EDITION = "ABS 2024 results, released 26 May 2026"
#: Sections whose ABS row covers the same population as the frame's section.
UK_FIRM_ABS_COMPARABLE_SECTIONS = (
    "B", "C", "D", "E", "F", "G", "H", "I", "J", "L", "M", "N", "R", "S",
)  # fmt: skip
#: Sections with an ABS "part" row: shown, never totalled.
UK_FIRM_ABS_PART_SECTIONS = ("A", "P", "Q")
UK_FIRM_ABS_TRADE_DIVISIONS = ("45", "46", "47")
_ALL_SECTIONS = "A-S (part)"
#: Tolerance on the fixture's own sums, in £ million (published rounding).
_SUM_TOLERANCE_GBP_MILLION = 5.0
_COLUMNS = ("turnover_gbp_million", "purchases_gbp_million", "agva_gbp_million")
UK_FIRM_ABS_CHECK_CONCEPTS = (
    "Assumed, not re-read: ABS turnover excludes VAT.",
    "Assumed: ABS purchases include goods bought for resale and energy, exclude "
    "employment costs and capital spending, and are not adjusted for stock "
    "changes; 1 - aGVA / turnover is a second reference.",
    "Trade is on gross sales on both sides; step 1 rescales G to gross sales.",
    "Assumed: ABS covers businesses on the same register as the frame.",
    "A, P and Q are ABS 'part' rows (most of farming and public provision "
    "left out, assumed): shown, never totalled. K and O have no ABS row.",
    "ABS is calendar 2024; the frame is 2024-25; no adjustment.",
    "Not a held-out test of step 1: ABS was seen at design stage.",
)


def _label(section: str) -> str:
    return f"{section} (part)" if section in UK_FIRM_ABS_PART_SECTIONS else section


@dataclass(frozen=True)
class UKFirmABSSource:
    """The pinned ABS 2024 table, indexed by its ``sic_section`` label."""

    table: pd.DataFrame
    file: str
    sha256: str

    def row(self, label: str) -> Mapping[str, float]:
        return {column: float(self.table.at[label, column]) for column in _COLUMNS}


def read_uk_firm_abs_check_source(directory: str | Path) -> UKFirmABSSource:
    """Read ``abs_section_turnover.csv``, refusing a file that is not the pin.

    Raises ``ValueError`` on a changed file, a missing row, or section rows
    that do not add up to the published totals.
    """

    path = Path(directory) / UK_FIRM_ABS_CHECK_FILE
    digest = sha256_file(path)
    if digest != UK_FIRM_ABS_CHECK_SHA256:
        raise ValueError(
            f"{UK_FIRM_ABS_CHECK_FILE} has sha256 {digest}; the ABS check is "
            f"pinned to {UK_FIRM_ABS_CHECK_SHA256}."
        )
    table = pd.read_csv(path, dtype={"sic_section": str}).set_index("sic_section")
    sections = [
        _label(s)
        for s in sorted(UK_FIRM_ABS_COMPARABLE_SECTIONS + UK_FIRM_ABS_PART_SECTIONS)
    ]
    needed = [*sections, *UK_FIRM_ABS_TRADE_DIVISIONS, _ALL_SECTIONS]
    missing = [label for label in needed if label not in table.index]
    if missing:
        raise ValueError(f"The ABS table lacks rows {missing}.")
    for parts, whole in ((sections, _ALL_SECTIONS), (UK_FIRM_ABS_TRADE_DIVISIONS, "G")):
        gap = (
            table.loc[list(parts), list(_COLUMNS)].sum()
            - table.loc[whole, list(_COLUMNS)]
        )
        if (gap.abs() > _SUM_TOLERANCE_GBP_MILLION).any():
            raise ValueError(f"ABS rows {list(parts)} do not add up to {whole}.")
    return UKFirmABSSource(table=table, file=UK_FIRM_ABS_CHECK_FILE, sha256=digest)


def _frame_by(keys: np.ndarray, turnover_k, inputs_k, weight) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "key": keys,
            "turnover": np.asarray(turnover_k, np.float64) * weight / 1000.0,
            "inputs": np.asarray(inputs_k, np.float64) * weight / 1000.0,
        }
    )
    return frame.groupby("key")[["turnover", "inputs"]].sum()


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 0 else None


def uk_firm_abs_check_record(
    *,
    turnover_k: np.ndarray,
    inputs_k: np.ndarray,
    final_weight: np.ndarray,
    base_weight: np.ndarray,
    sic_code: np.ndarray | pd.Series,
    source: UKFirmABSSource,
    sut_target_input_ratio: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The receipt record ``uk_firm_abs_check``. Reads nothing but its inputs."""

    sections = uk_firm_sic_sections(sic_code)
    divisions = np.asarray(
        pd.to_numeric(pd.Series(np.asarray(sic_code, dtype=object))), np.int64
    ).astype(str)
    final_w = np.asarray(final_weight, np.float64)
    base_w = np.asarray(base_weight, np.float64)
    final_s = _frame_by(sections, turnover_k, inputs_k, final_w)
    base_s = _frame_by(sections, turnover_k, inputs_k, base_w)
    final_d = _frame_by(divisions, turnover_k, inputs_k, final_w)
    base_d = _frame_by(divisions, turnover_k, inputs_k, base_w)

    def entry(key: str, label: str, final: pd.DataFrame, base: pd.DataFrame, target):
        abs_row = source.row(label)
        f_t = float(final["turnover"].get(key, 0.0))
        f_i = float(final["inputs"].get(key, 0.0))
        b_t = float(base["turnover"].get(key, 0.0))
        b_i = float(base["inputs"].get(key, 0.0))
        abs_ratio = abs_row["purchases_gbp_million"] / abs_row["turnover_gbp_million"]
        ratio = _ratio(f_i, f_t)
        out = {
            "abs_label": label,
            "abs_turnover_gbp_million": abs_row["turnover_gbp_million"],
            "abs_purchases_gbp_million": abs_row["purchases_gbp_million"],
            "abs_agva_gbp_million": abs_row["agva_gbp_million"],
            "abs_purchases_to_turnover": abs_ratio,
            "abs_one_minus_agva_to_turnover": 1.0
            - abs_row["agva_gbp_million"] / abs_row["turnover_gbp_million"],
            "frame_turnover_gbp_million": f_t,
            "frame_turnover_base_weight_gbp_million": b_t,
            "coverage": f_t / abs_row["turnover_gbp_million"],
            "coverage_base_weight": b_t / abs_row["turnover_gbp_million"],
            "frame_input_ratio": ratio,
            "frame_input_ratio_base_weight": _ratio(b_i, b_t),
            "gap_to_abs": None if ratio is None else ratio - abs_ratio,
        }
        if target is not None:
            out["sut_target_input_ratio"] = float(target)
            out["sut_target_minus_abs"] = float(target) - abs_ratio
            out["solve_drift_from_target"] = None if ratio is None else ratio - target
        return out

    targets = dict(sut_target_input_ratio or {})
    by_section = {}
    for section in sorted(UK_FIRM_ABS_COMPARABLE_SECTIONS + UK_FIRM_ABS_PART_SECTIONS):
        by_section[section] = {
            "set": "comparable"
            if section in UK_FIRM_ABS_COMPARABLE_SECTIONS
            else "part",
            **entry(section, _label(section), final_s, base_s, targets.get(section)),
        }
    trade = {
        division: entry(division, division, final_d, base_d, targets.get("G"))
        for division in UK_FIRM_ABS_TRADE_DIVISIONS
    }
    g_turnover = sum(v["frame_turnover_gbp_million"] for v in trade.values())
    for value in trade.values():
        value["share_of_frame_g_turnover"] = (
            value["frame_turnover_gbp_million"] / g_turnover if g_turnover > 0 else None
        )
        value["share_of_abs_g_turnover"] = (
            value["abs_turnover_gbp_million"] / source.row("G")["turnover_gbp_million"]
        )

    def totals(keys) -> dict[str, float]:
        rows = [by_section[k] for k in keys]
        abs_t = sum(r["abs_turnover_gbp_million"] for r in rows)
        frame_t = sum(r["frame_turnover_gbp_million"] for r in rows)
        base_t = sum(r["frame_turnover_base_weight_gbp_million"] for r in rows)
        frame_i = sum(
            r["frame_turnover_gbp_million"] * (r["frame_input_ratio"] or 0.0)
            for r in rows
        )
        abs_p = sum(r["abs_purchases_gbp_million"] for r in rows)
        abs_va = sum(r["abs_agva_gbp_million"] for r in rows)
        gaps = np.array([abs(r["gap_to_abs"] or 0.0) for r in rows])
        abs_w = np.array([r["abs_turnover_gbp_million"] for r in rows])
        frame_w = np.array([r["frame_turnover_gbp_million"] for r in rows])
        out = {
            "sections": list(keys),
            "abs_turnover_gbp_million": abs_t,
            "frame_turnover_gbp_million": frame_t,
            "coverage": frame_t / abs_t,
            "coverage_base_weight": base_t / abs_t,
            "input_ratio_mae_abs_weighted": float(np.average(gaps, weights=abs_w)),
            "input_ratio_mae_frame_weighted": float(np.average(gaps, weights=frame_w)),
            "pooled_frame_input_ratio": frame_i / frame_t,
            "pooled_abs_purchases_to_turnover": abs_p / abs_t,
            "frame_turnover_less_inputs_gbp_million": frame_t - frame_i,
            "abs_agva_gbp_million": abs_va,
            "frame_turnover_less_inputs_to_abs_agva": (frame_t - frame_i) / abs_va,
        }
        if targets:
            sut_gaps = np.array(
                [
                    abs(r["sut_target_minus_abs"])
                    for r in rows
                    if "sut_target_minus_abs" in r
                ]
            )
            sut_w = np.array(
                [
                    r["abs_turnover_gbp_million"]
                    for r in rows
                    if "sut_target_minus_abs" in r
                ]
            )
            if len(sut_gaps):
                out["sut_target_minus_abs_mae_abs_weighted"] = float(
                    np.average(sut_gaps, weights=sut_w)
                )
        return out

    comparable = UK_FIRM_ABS_COMPARABLE_SECTIONS
    no_row = sorted(set(final_s.index) - set(by_section))
    return {
        "status": UK_FIRM_ABS_CHECK_STATUS,
        "role": "check",
        "targets": "none",
        "file": source.file,
        "sha256": source.sha256,
        "edition": UK_FIRM_ABS_CHECK_EDITION,
        "step_1_on": bool(targets),
        "by_section": by_section,
        "trade_by_division": trade,
        "totals_comparable": totals(comparable),
        "totals_comparable_without_g": totals(tuple(s for s in comparable if s != "G")),
        "frame_turnover_no_abs_row_gbp_million": {
            s: float(final_s.at[s, "turnover"]) for s in no_row
        },
        "concepts": list(UK_FIRM_ABS_CHECK_CONCEPTS),
    }
