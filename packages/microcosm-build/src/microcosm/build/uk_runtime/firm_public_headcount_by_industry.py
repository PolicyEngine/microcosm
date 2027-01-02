"""UK firm public headcount by industry: an opt-in re-spread of the public pins.

``scale_uk_firm_public_sector_employment`` (``firm_public_sector.py``) scales
every ONS legal status 5 (central government) and status 6 (local
government) row by one factor per status, so their weighted employment equals
ONS *Public sector employment, UK: March 2025* Table 1. Where that headcount
lands by industry is then the generator's: on the tier 2 builds about three
quarters of it sits in SIC section P (education) and about 2% in Q (health),
far from where ONS counts it.

This module (tier 2 step T4a) replaces that one factor with one factor per
status x industry class (O, P, Q, other). Each class's weighted public
headcount equals the published level from the same workbook's Table 2
(headcount, seasonally adjusted, March 2025), and both Table 1 pins still hold:

- O = HM Forces + Police (including civilians) + Public administration;
- P = Education;
- Q = National Health Service + Other health and social work;
- other = the pins' total (5,997,000) less O, P and Q. It absorbs
  Construction, Other public sector less public corporations, Table 2's
  non-additivity (its note 7) and, with the opposite sign, any public
  corporation headcount in Table 2's O, P or Q industries.

Table 2 covers the whole public sector, public corporations included, and
has no central/local split. The rule assumes no public corporation
employment sits in the O, P or Q columns. That is a modelling assumption
beyond the source; the reader stops if Construction plus Other public
sector cannot hold all of public corporations.

The fit is an iterative proportional fit of the pre-rescale headcount over
status (5, 6) x class, then a per-status two-sided largest-remainder
rounding to whole heads in ascending ``source_firm_id`` order. Rows at
pre-rescale headcount 0 (out of frame, or drawn at 0) are held at 1, as the
one-factor rescale holds them. No row is added, no weight or status moves,
and no target is added. It is opt-in (``public_headcount_by_industry_dir`` in
``build_uk_firm_dataset``), an assumption rather than an estimate, and never a
fit to a tax receipt.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_public_sector import (
    UK_FIRM_PUBLIC_SECTOR_STATUSES,
    UKFirmPublicSectorSource,
    scale_uk_firm_public_sector_employment,
)
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections

#: The extracted CSV's file name in an industry source directory.
UK_FIRM_PUBLIC_INDUSTRY_FILE = "ons_public_sector_employment_by_industry.csv"
#: Its columns, in order.
UK_FIRM_PUBLIC_INDUSTRY_SOURCE_COLUMNS = (
    "table",
    "column",
    "series_id",
    "period",
    "headcount_thousand",
)
#: The 14 rows, in order: (table, column) -> ONS series identifier.
UK_FIRM_PUBLIC_INDUSTRY_SERIES = MappingProxyType(
    {
        ("table_2", "construction"): "G7ER",
        ("table_2", "hm_forces"): "G7EU",
        ("table_2", "police"): "G7EX",
        ("table_2", "public_administration"): "G7F2",
        ("table_2", "education"): "G7F5",
        ("table_2", "nhs"): "G7FG",
        ("table_2", "other_health_and_social_work"): "G7FJ",
        ("table_2", "other_public_sector"): "G7FM",
        ("table_2", "total_public_sector"): "G7AU",
        ("table_1", "central_government"): "G6NQ",
        ("table_1", "local_government"): "G6NT",
        ("table_1", "general_government"): "G6NW",
        ("table_1", "public_corporations"): "G7AR",
        ("table_1", "total_public_sector"): "G7AU",
    }
)
#: Table 2 component -> industry class.
UK_FIRM_PUBLIC_INDUSTRY_CLASSES = MappingProxyType(
    {
        "construction": "other",
        "hm_forces": "O",
        "police": "O",
        "public_administration": "O",
        "education": "P",
        "nhs": "Q",
        "other_health_and_social_work": "Q",
        "other_public_sector": "other",
    }
)
#: The classes, in record order; every SIC section but O, P and Q is "other".
UK_FIRM_PUBLIC_INDUSTRY_CLASS_ORDER = ("O", "P", "Q", "other")
UK_FIRM_PUBLIC_INDUSTRY_PERIOD = "Mar 2025"
UK_FIRM_PUBLIC_INDUSTRY_STATUS = "assumed"
UK_FIRM_PUBLIC_INDUSTRY_RULE = "table_2_levels_opq"
UK_FIRM_PUBLIC_INDUSTRY_METHOD = (
    "status 5 and 6 headcounts re-spread by an iterative proportional fit of "
    "the pre-rescale headcount over ONS legal status (5, 6) x industry class "
    "(O, P, Q, other): status margins ONS Public sector employment, UK: March "
    "2025 Table 1 (G6NQ, G6NT); class margins Table 2 levels for O (HM Forces, "
    "Police, Public administration), P (Education) and Q (NHS, Other health "
    "and social work), other = the pins' residual; public corporations "
    "assumed outside O, P and Q; per-status two-sided largest-remainder "
    "rounding by source_firm_id; rows at pre-rescale headcount 0 held at 1"
)
#: Fit controls (pre-registered).
UK_FIRM_PUBLIC_INDUSTRY_TOLERANCE = 1e-12
UK_FIRM_PUBLIC_INDUSTRY_MAX_ITERATIONS = 10_000

_COMPONENTS = tuple(UK_FIRM_PUBLIC_INDUSTRY_CLASSES)
_STATUSES = tuple(sorted(UK_FIRM_PUBLIC_SECTOR_STATUSES.values()))


@dataclass(frozen=True)
class UKFirmPublicIndustrySource:
    """ONS Public sector employment Table 2 and Table 1 values (thousands).

    ``table_2`` maps each Table 2 column (``UK_FIRM_PUBLIC_INDUSTRY_SERIES``)
    to its March 2025 headcount in thousands; ``table_1`` the same for the
    five Table 1 columns. ``checks`` holds E2-E7 as recomputed from the CSV.
    ``sha256`` is the CSV's hash.
    """

    table_2: Mapping[str, float]
    table_1: Mapping[str, float]
    checks: Mapping[str, Any]
    period: str
    file: str
    sha256: str


def uk_firm_public_industry_checks(
    table_2: Mapping[str, float], table_1: Mapping[str, float]
) -> dict[str, Any]:
    """E2-E7 of the T4a pre-registration on values in thousands.

    Returns each check's value and whether it holds; E7 is report-only.
    """

    total = float(table_2["total_public_sector"])
    components = math.fsum(float(table_2[c]) for c in _COMPONENTS)
    opq = math.fsum(
        float(table_2[c])
        for c, cls in UK_FIRM_PUBLIC_INDUSTRY_CLASSES.items()
        if cls != "other"
    )
    pins = float(table_1["central_government"]) + float(table_1["local_government"])
    outside = float(table_2["construction"]) + float(table_2["other_public_sector"])
    pc = float(table_1["public_corporations"])
    gg = float(table_1["general_government"])
    implied_other = outside - pc + (pins - gg)
    return {
        "E2": {
            "table_2_total": total,
            "table_1_total": float(table_1["total_public_sector"]),
            "holds": total == float(table_1["total_public_sector"]),
        },
        "E3": {
            "sum_of_components": components,
            "gap": components - total,
            "limit": 0.01 * total,
            "holds": abs(components - total) <= 0.01 * total,
        },
        "E4": {
            "general_government_plus_public_corporations": gg + pc,
            "gap": gg + pc - float(table_1["total_public_sector"]),
            "limit": 0.01 * total,
            "holds": abs(gg + pc - float(table_1["total_public_sector"]))
            <= 0.01 * total,
        },
        "E5": {"o_p_q": opq, "pins": pins, "holds": opq < pins},
        "E6": {
            "construction_plus_other_public_sector": outside,
            "public_corporations": pc,
            "slack": 0.005 * total,
            "holds": outside >= pc - 0.005 * total,
        },
        "E7": {
            "implied_general_government_other": implied_other,
            "residual_other": pins - opq,
            "difference": implied_other - (pins - opq),
            "unexpected_above": 60.0,
        },
    }


def read_uk_firm_public_industry_source(
    path: str | Path, public: UKFirmPublicSectorSource | None = None
) -> UKFirmPublicIndustrySource:
    """Read the extracted Table 2 / Table 1 CSV from a directory or the file.

    Raises ``ValueError`` unless the file has exactly
    ``UK_FIRM_PUBLIC_INDUSTRY_SOURCE_COLUMNS`` and the 14 rows of
    ``UK_FIRM_PUBLIC_INDUSTRY_SERIES`` in order, each for
    ``UK_FIRM_PUBLIC_INDUSTRY_PERIOD`` with a finite number (components
    non-negative, totals positive), and E2-E6 hold. With ``public``, its
    central and local government headcounts must equal the CSV's G6NQ and
    G6NT.
    """

    path = Path(path)
    if path.is_dir():
        path = path / UK_FIRM_PUBLIC_INDUSTRY_FILE
    payload = path.read_bytes()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != UK_FIRM_PUBLIC_INDUSTRY_SOURCE_COLUMNS:
        raise ValueError(
            f"UK firm public industry source columns {list(frame.columns)} are "
            f"not {list(UK_FIRM_PUBLIC_INDUSTRY_SOURCE_COLUMNS)}."
        )
    keys = [
        (t.strip(), c.strip())
        for t, c in zip(frame["table"], frame["column"], strict=True)
    ]
    if keys != list(UK_FIRM_PUBLIC_INDUSTRY_SERIES):
        raise ValueError(
            "UK firm public industry source rows are not the 14 expected "
            "(table, column) rows in order."
        )
    values: dict[tuple[str, str], float] = {}
    for key, record in zip(keys, frame.itertuples(index=False), strict=True):
        expected = UK_FIRM_PUBLIC_INDUSTRY_SERIES[key]
        if record.series_id.strip() != expected:
            raise ValueError(
                f"UK firm public industry {key} must be series {expected}, not "
                f"{record.series_id!r}."
            )
        if record.period.strip() != UK_FIRM_PUBLIC_INDUSTRY_PERIOD:
            raise ValueError(
                f"UK firm public industry {key} period {record.period!r} is not "
                f"{UK_FIRM_PUBLIC_INDUSTRY_PERIOD!r}."
            )
        try:
            value = float(record.headcount_thousand)
        except ValueError:
            raise ValueError(
                f"UK firm public industry {key} headcount "
                f"{record.headcount_thousand!r} is not a number."
            ) from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"UK firm public industry {key} headcount must be finite and "
                "non-negative."
            )
        if (key[0] == "table_1" or key[1] == "total_public_sector") and value <= 0:
            raise ValueError(f"UK firm public industry {key} must be positive.")
        values[key] = value
    table_2 = {c: v for (t, c), v in values.items() if t == "table_2"}
    table_1 = {c: v for (t, c), v in values.items() if t == "table_1"}
    checks = uk_firm_public_industry_checks(table_2, table_1)
    for name in ("E2", "E3", "E4", "E5", "E6"):
        if not checks[name]["holds"]:
            raise ValueError(
                f"UK firm public industry source fails {name}: {checks[name]}."
            )
    if public is not None:
        for sector, code in UK_FIRM_PUBLIC_SECTOR_STATUSES.items():
            if float(public.headcount[code]) != table_1[sector] * 1000.0:
                raise ValueError(
                    f"UK firm public industry {sector} ({table_1[sector]} thousand) "
                    f"differs from the Table 1 source ({public.headcount[code]})."
                )
    return UKFirmPublicIndustrySource(
        table_2=MappingProxyType(table_2),
        table_1=MappingProxyType(table_1),
        checks=MappingProxyType(checks),
        period=UK_FIRM_PUBLIC_INDUSTRY_PERIOD,
        file=path.name,
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def uk_firm_public_industry_class_targets(
    industry: UKFirmPublicIndustrySource, public: UKFirmPublicSectorSource
) -> dict[str, dict[str, float]]:
    """Class targets C_c (people) and the memo C'_c (OS61's default; unused).

    C_O, C_P and C_Q are Table 2's levels; C_other is the two Table 1 pins'
    total less those three. The memo spreads the pins' total by each class's
    share of Table 2's eight components.
    """

    pins = math.fsum(float(public.headcount[s]) for s in _STATUSES)
    levels = {
        cls: 1000.0
        * math.fsum(
            float(industry.table_2[c])
            for c, k in UK_FIRM_PUBLIC_INDUSTRY_CLASSES.items()
            if k == cls
        )
        for cls in UK_FIRM_PUBLIC_INDUSTRY_CLASS_ORDER
    }
    targets = {cls: levels[cls] for cls in ("O", "P", "Q")}
    targets["other"] = pins - math.fsum(targets.values())
    if not targets["other"] > 0:
        raise ValueError("UK firm public industry residual 'other' is not positive.")
    components = math.fsum(levels.values())
    memo = {cls: pins * levels[cls] / components for cls in levels}
    return {"targets": targets, "memo": memo}


def _classes(frame: pd.DataFrame) -> np.ndarray:
    if "firm_sic_section" in frame.columns:
        sections = frame["firm_sic_section"].astype(str).to_numpy()
    elif "sic_code" in frame.columns:
        sections = uk_firm_sic_sections(frame["sic_code"])
    else:
        raise ValueError(
            "UK firm public industry rescale needs firm_sic_section or sic_code."
        )
    return np.where(np.isin(sections, ("O", "P", "Q")), sections, "other")


def _source_ids(frame: pd.DataFrame) -> np.ndarray:
    if "source_firm_id" not in frame.columns:
        raise ValueError("UK firm public industry rescale needs source_firm_id.")
    ids = np.asarray(frame["source_firm_id"].to_numpy())
    if ids.dtype.kind not in "iu":
        raise ValueError("UK firm source_firm_id must be integers.")
    ids = ids.astype(np.int64)
    if np.unique(ids).size != ids.size:
        raise ValueError("UK firm source_firm_id repeats.")
    return ids


def _round_status(
    x: np.ndarray, weight: np.ndarray, ids: np.ndarray, target: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Whole headcounts (at least 1) for one status's scalable rows.

    Rows are taken in ascending id order. Floors (never below 1) are moved
    by one head in order of fractional part (descending to round up,
    ascending to round down; stable, so ids break ties) for the prefix whose
    cumulative weight is nearest the gap (ties to the shorter prefix).
    """

    order = np.argsort(ids, kind="stable")
    xs, ws = x[order], weight[order]
    floor = np.floor(xs)
    base = np.maximum(floor, 1.0)
    frac = np.where(floor >= 1.0, xs - floor, 0.0)
    gap = target - math.fsum(ws * base)
    up = down = 0
    if gap > 0:
        cand = np.argsort(-frac, kind="stable")
        cand = cand[(frac[cand] > 0) & (ws[cand] > 0)]
        step = 1.0
    elif gap < 0:
        cand = np.argsort(frac, kind="stable")
        cand = cand[(base[cand] >= 2) & (ws[cand] > 0)]
        step = -1.0
    else:
        cand = np.zeros(0, dtype=np.int64)
        step = 0.0
    if gap != 0:
        if math.fsum(ws[cand]) < abs(gap):
            raise ValueError(
                f"rounding candidates' weight {math.fsum(ws[cand])} is below the "
                f"gap {gap}"
            )
        cum = np.concatenate([[0.0], np.cumsum(ws[cand])])
        take = int(np.argmin(np.abs(abs(gap) - cum)))
        base[cand[:take]] += step
        if step > 0:
            up = take
        else:
            down = take
    out = np.empty_like(base)
    out[order] = base
    return out, {
        "gap": float(gap),
        "rows_rounded_up": int(up),
        "rows_rounded_down": int(down),
        "floor_of_one_rows": int(np.sum(xs < 1.0)),
    }


def uk_firm_public_headcount_by_industry_headcounts(
    before: pd.DataFrame,
    public: UKFirmPublicSectorSource,
    industry: UKFirmPublicIndustrySource,
    *,
    employment_column: str = "employment",
    one_factor: np.ndarray | None = None,
    max_iterations: int = UK_FIRM_PUBLIC_INDUSTRY_MAX_ITERATIONS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Headcounts of every row of ``before`` under the rule, and the record.

    ``before`` is the frame immediately before
    ``scale_uk_firm_public_sector_employment``: ``employment_column`` holds
    the pre-rescale headcount. Rows with status 5 or 6 and headcount 0 end
    at 1; the other status 5 and 6 rows are fitted; every other row keeps
    its headcount. ``one_factor`` (the one-factor rescale's headcounts) is
    used only for the record; without it the rescale is computed here.

    Raises ``ValueError`` (stop S4) when a status or class margin net of the
    held rows is not positive, a class or status has no scalable row, the
    fit does not converge within ``max_iterations``, or rounding has too
    few candidates.
    """

    for column in (employment_column, "firm_weight", "ons_legal_status"):
        if column not in before.columns:
            raise ValueError(f"UK firm public industry rescale needs {column}.")
    e = before[employment_column].to_numpy(dtype=np.float64)
    w = before["firm_weight"].to_numpy(dtype=np.float64)
    status = before["ons_legal_status"].to_numpy().astype(np.int64)
    if not np.all(np.isfinite(e)) or np.any(e != np.round(e)) or np.any(e < 0):
        raise ValueError(
            f"UK firm {employment_column} must be non-negative whole numbers."
        )
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("UK firm firm_weight must be non-negative and finite.")
    classes = _classes(before)
    ids = _source_ids(before)
    targets = uk_firm_public_industry_class_targets(industry, public)
    class_t = targets["targets"]
    status_t = {s: float(public.headcount[s]) for s in _STATUSES}
    pub_rows = np.isin(status, _STATUSES)
    if not pub_rows.any():
        raise ValueError("UK firm public industry rescale found no status 5 or 6 rows.")
    held = pub_rows & (e == 0)
    scalable = pub_rows & (e >= 1)
    stat_list, cls_list = list(_STATUSES), list(UK_FIRM_PUBLIC_INDUSTRY_CLASS_ORDER)

    def cell(mask: np.ndarray, s: int, c: str) -> np.ndarray:
        return mask & (status == s) & (classes == c)

    held_w = np.array(
        [[math.fsum(w[cell(held, s, c)]) for c in cls_list] for s in stat_list]
    )
    seed_e = np.array(
        [
            [math.fsum((w * e)[cell(scalable, s, c)]) for c in cls_list]
            for s in stat_list
        ]
    )
    net_s = np.array(
        [status_t[s] - math.fsum(held_w[i]) for i, s in enumerate(stat_list)]
    )
    net_c = np.array(
        [class_t[c] - math.fsum(held_w[:, j]) for j, c in enumerate(cls_list)]
    )
    for i, s in enumerate(stat_list):
        if not net_s[i] > 0:
            raise ValueError(f"status {s} margin net of held rows is not positive")
        if not seed_e[i].sum() > 0:
            raise ValueError(f"status {s} has no scalable row")
    for j, c in enumerate(cls_list):
        if not net_c[j] > 0:
            raise ValueError(f"class {c} margin net of held rows is not positive")
        if not seed_e[:, j].sum() > 0:
            raise ValueError(f"class {c} has no scalable row")
    if one_factor is None:
        one_factor = scale_uk_firm_public_sector_employment(
            before, public, employment_column=employment_column
        )[employment_column].to_numpy(dtype=np.float64)
    one_factor = np.asarray(one_factor, dtype=np.float64)
    m = seed_e.copy()
    iterations = 0
    residual = math.inf
    while iterations < max_iterations:
        iterations += 1
        for i in range(len(stat_list)):
            m[i] *= net_s[i] / math.fsum(m[i])
        for j in range(len(cls_list)):
            m[:, j] *= net_c[j] / math.fsum(m[:, j])
        residual = max(
            abs(math.fsum(m[i]) - net_s[i]) / net_s[i] for i in range(len(stat_list))
        )
        if residual <= UK_FIRM_PUBLIC_INDUSTRY_TOLERANCE:
            break
    else:
        raise ValueError(
            f"the fit did not converge in {max_iterations} iterations "
            f"(residual {residual})"
        )
    g = np.divide(m, seed_e, out=np.zeros_like(m), where=seed_e > 0)
    f = {
        s: status_t[s] / math.fsum((w * e)[pub_rows & (status == s)]) for s in stat_list
    }  # the one-factor rescale's factor
    after = e.copy()
    after[held] = 1.0
    per_status: dict[str, Any] = {}
    for i, s in enumerate(stat_list):
        rows = np.flatnonzero(scalable & (status == s))
        x = e[rows] * g[i, [cls_list.index(c) for c in classes[rows]]]
        try:
            r, info = _round_status(x, w[rows], ids[rows], float(net_s[i]))
        except ValueError as error:
            raise ValueError(f"status {s}: {error}") from None
        after[rows] = r
        in_status = pub_rows & (status == s)
        total = math.fsum((w * after)[in_status])
        per_status[str(s)] = {
            **info,
            "target": status_t[s],
            "held_weight": float(math.fsum(held_w[i])),
            "net_margin": float(net_s[i]),
            "weighted_headcount": total,
            "pin_residual": total - status_t[s],
            "half_largest_row_weight": 0.5 * float(w[in_status].max()),
            "one_factor": f[s],
        }
    per_class: dict[str, Any] = {}
    for c in cls_list:
        in_class = pub_rows & (classes == c)
        total = math.fsum((w * after)[in_class])
        per_class[c] = {
            "target": class_t[c],
            "memo_target": targets["memo"][c],
            "weighted_headcount": total,
            "residual": total - class_t[c],
            "bound": 2.0 * math.fsum(w[scalable & (classes == c)]),
            "one_factor_weighted_headcount": math.fsum((w * one_factor)[in_class]),
        }
    per_cell: dict[str, Any] = {}
    for i, s in enumerate(stat_list):
        for j, c in enumerate(cls_list):
            held_cell, scal = cell(held, s, c), cell(scalable, s, c)
            allc = held_cell | scal
            key = f"{s}/{c}"
            entry: dict[str, Any] = {
                "held_rows": int(held_cell.sum()),
                "held_weight": float(held_w[i, j]),
                "rows": int(scal.sum()),
                "weight": float(math.fsum(w[scal])),
                "E": float(seed_e[i, j]),
                "m": float(m[i, j]),
                "g": float(g[i, j]),
                "g_over_one_factor": float(g[i, j] / f[s]),
            }
            if allc.any():
                k = np.flatnonzero(allc)
                peak = after[k].max()
                top = k[after[k] == peak][np.argmin(ids[k][after[k] == peak])]
                entry.update(
                    largest_before=int(e[k].max()),
                    largest_one_factor=int(one_factor[k].max()),
                    largest_after=int(after[k].max()),
                    largest_after_source_firm_id=int(ids[top]),
                )
            per_cell[key] = entry
    record = {
        "status": UK_FIRM_PUBLIC_INDUSTRY_STATUS,
        "role": "input (post-solve rescale)",
        "level": (
            "ONS legal status (5, 6) x industry class (O, P, Q, other); ONS PSE "
            "Table 2, Mar 2025, headcount"
        ),
        "hook": "after scale_uk_firm_public_sector_employment; seeded on its input",
        "supersedes": (
            "status 5 and 6 headcounts of the one-factor rescale; "
            "uk_firm_public_sector's *_after fields describe that rescale, not "
            "this build"
        ),
        "method": UK_FIRM_PUBLIC_INDUSTRY_METHOD,
        "rule": UK_FIRM_PUBLIC_INDUSTRY_RULE,
        "source_file": industry.file,
        "source_sha256": industry.sha256,
        "period": industry.period,
        "mapping": dict(UK_FIRM_PUBLIC_INDUSTRY_CLASSES),
        "checks": dict(industry.checks),
        "status_targets": {str(s): status_t[s] for s in stat_list},
        "class_targets": dict(class_t),
        "memo_targets": dict(targets["memo"]),
        "iterations": iterations,
        "margin_residual": float(residual),
        "statuses_detail": per_status,
        "classes": per_class,
        "cells": per_cell,
        "weights": "unchanged",
        "statuses": "unchanged",
        "targets": "none added",
    }
    return after, record


def rescale_uk_firm_public_headcount_by_industry(
    before: pd.DataFrame,
    firms: pd.DataFrame,
    public: UKFirmPublicSectorSource,
    industry: UKFirmPublicIndustrySource,
    *,
    employment_column: str = "employment",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``firms`` with status 5 and 6 headcounts re-spread by industry class.

    ``before`` is ``scale_uk_firm_public_sector_employment``'s input and
    ``firms`` its output. They must have the same rows, order and index, and
    may differ only in ``employment_column`` on status 5 and 6 rows; anything
    else raises ``ValueError``. Returns the new frame (only
    ``employment_column`` changes) and the receipt record.
    """

    if len(before) != len(firms) or not before.index.equals(firms.index):
        raise ValueError("before and firms must have the same rows and index.")
    if list(before.columns) != list(firms.columns):
        raise ValueError("before and firms must have the same columns.")
    if not np.array_equal(_source_ids(before), _source_ids(firms)):
        raise ValueError("before and firms must have the same ids in order.")
    status = before["ons_legal_status"].to_numpy().astype(np.int64)
    public_rows = np.isin(status, _STATUSES)
    for column in before.columns:
        a, b = before[column], firms[column]
        if column == employment_column:
            if not np.array_equal(
                a.to_numpy()[~public_rows], b.to_numpy()[~public_rows]
            ):
                raise ValueError(
                    f"before and firms differ in {column} outside status 5 and 6."
                )
        elif not a.equals(b):
            raise ValueError(f"before and firms differ in {column}.")
    after, record = uk_firm_public_headcount_by_industry_headcounts(
        before,
        public,
        industry,
        employment_column=employment_column,
        one_factor=firms[employment_column].to_numpy(dtype=np.float64),
    )
    result = firms.copy()
    result[employment_column] = after.astype(firms[employment_column].dtype)
    return result, record


__all__ = [
    "UK_FIRM_PUBLIC_INDUSTRY_CLASSES",
    "UK_FIRM_PUBLIC_INDUSTRY_CLASS_ORDER",
    "UK_FIRM_PUBLIC_INDUSTRY_FILE",
    "UK_FIRM_PUBLIC_INDUSTRY_MAX_ITERATIONS",
    "UK_FIRM_PUBLIC_INDUSTRY_METHOD",
    "UK_FIRM_PUBLIC_INDUSTRY_PERIOD",
    "UK_FIRM_PUBLIC_INDUSTRY_RULE",
    "UK_FIRM_PUBLIC_INDUSTRY_SERIES",
    "UK_FIRM_PUBLIC_INDUSTRY_SOURCE_COLUMNS",
    "UK_FIRM_PUBLIC_INDUSTRY_STATUS",
    "UK_FIRM_PUBLIC_INDUSTRY_TOLERANCE",
    "UKFirmPublicIndustrySource",
    "read_uk_firm_public_industry_source",
    "rescale_uk_firm_public_headcount_by_industry",
    "uk_firm_public_headcount_by_industry_headcounts",
    "uk_firm_public_industry_checks",
    "uk_firm_public_industry_class_targets",
]
