"""Legal status counts by industry group and employment band (tier 2 step T3).

Opt-in (``build_uk_firm_dataset(..., legal_status_counts=True)``). The paper's
legal-status draw (``firm_attributes.assign_uk_firm_attributes``) runs
unchanged: one categorical draw per row, blind to the solved weights. With the
flag, the drawn statuses are then post-stratified within each ONS UK Business
2025 Table 12 cell (industry group x employment band), at the final weights,
in frame only: the fewest rows are relabelled so that each cell's weighted
status counts meet Table 12's status shares of the cell's weighted mass.

- Targets: ``t(g, e, s) = M(g, e) * N(g, s, e) / N(g, e)``, where ``M`` is the
  cell's in-frame weight and ``N`` Table 12's enterprises.
- Rows leave surplus statuses (ascending code) by one running total: the
  prefix of the status's rows, in a seeded permutation of the cell, whose
  cumulative weight is nearest the cumulative surplus (ties to the shorter).
- The leaving rows, in permutation order, form a pool; each row's scaled
  weight midpoint picks the first deficit status (ascending code) whose
  cumulative deficit it falls below.
- Each status then meets its target within 1.5 times the cell's largest row
  weight.

Out-of-frame rows, weights, row order and every other column are unchanged.
National status x band counts are not matched: the shortfall between groups
belongs to the solved weights. The rule follows the T3 pre-registration
(Opus, standing in for Fable, 8 December 2026); its status is "assumed".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_attributes import (
    UKFirmAttributeSourceData,
    industry_group_divisions,
    parse_turnover_band_lowers,
    turnover_band_index,
)

__all__ = [
    "UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG",
    "UK_FIRM_LEGAL_STATUS_COUNTS_STATUS",
    "relabel_uk_firm_legal_status_counts",
    "uk_firm_legal_status_count_targets",
]

#: Receipt status of the rule.
UK_FIRM_LEGAL_STATUS_COUNTS_STATUS = "assumed"
#: The relabel's own generator tag (ASCII "LSTC" as an integer).
UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG = int.from_bytes(b"LSTC", "big")
_STATUSES = np.arange(1, 8)
_PRIVATE = (1, 2, 3, 4)


def _table12(source: UKFirmAttributeSourceData) -> pd.DataFrame:
    table = source.legal_status_employment
    if table is None:
        raise ValueError("legal_status_counts needs Table 12 (legal_status_employment)")
    return table


def _keys(
    firms: pd.DataFrame, table: pd.DataFrame
) -> tuple[np.ndarray, list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """``(scope, groups, bands, group_idx, band_idx, counts)``.

    ``counts[g, e, s - 1]`` holds Table 12's enterprises. ``group_idx`` and
    ``band_idx`` are -1 outside the scope.
    """

    for column in (
        "sic_code",
        "annual_turnover_k",
        "employment",
        "ons_legal_status",
        "firm_weight",
    ):
        if column not in firms.columns:
            raise ValueError(f"firms frame is missing {column!r}")
    turnover = firms["annual_turnover_k"].to_numpy(dtype=np.float64)
    if np.isnan(turnover).any():
        raise ValueError("annual_turnover_k holds NaN")
    scope = turnover > 0
    if "in_frame" in firms.columns:
        scope &= firms["in_frame"].to_numpy(dtype=bool)

    group_keys = table["industry_group"].astype(str).str.strip()
    statuses = table["legal_status"].astype(str).str.strip().astype(int)
    if not statuses.between(1, 7).all():
        raise ValueError("ONS legal status codes run from 1 to 7")
    groups = sorted(set(group_keys))
    lowers = parse_turnover_band_lowers(
        table["employment_band"].astype(str).str.strip()
    )
    bands = list(lowers)
    g_pos = {key: i for i, key in enumerate(groups)}
    e_pos = {key: i for i, key in enumerate(bands)}
    counts = np.zeros((len(groups), len(bands), 7), dtype=np.float64)
    band_labels = table["employment_band"].astype(str).str.strip()
    np.add.at(
        counts,
        (
            group_keys.map(g_pos).to_numpy(),
            band_labels.map(e_pos).to_numpy(),
            statuses.to_numpy() - 1,
        ),
        table["enterprises"].to_numpy(dtype=np.float64),
    )

    division_group = industry_group_divisions(groups)
    division = firms["sic_code"].astype(str).str.strip().astype(int).to_numpy()
    group_idx = np.full(len(firms), -1, dtype=np.int64)
    mapped = np.array([g_pos.get(division_group.get(int(d), ""), -1) for d in division])
    missing = scope & (mapped < 0)
    if missing.any():
        codes = sorted({int(d) for d in division[missing]})
        raise ValueError(
            f"in-frame rows in SIC divisions with no Table 12 group: {codes}"
        )
    group_idx[scope] = mapped[scope]

    employment = firms["employment"].to_numpy(dtype=np.float64)
    if np.isnan(employment[scope]).any() or (employment[scope] < 0).any():
        raise ValueError("employment must be finite and non-negative in frame")
    band_idx = np.full(len(firms), -1, dtype=np.int64)
    band_idx[scope] = turnover_band_index(employment[scope], lowers)
    return scope, groups, bands, group_idx, band_idx, counts


def _weights(firms: pd.DataFrame) -> np.ndarray:
    weight = firms["firm_weight"].to_numpy(dtype=np.float64)
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("firm_weight must be finite and non-negative")
    return weight


def _status(firms: pd.DataFrame, scope: np.ndarray) -> np.ndarray:
    status = firms["ons_legal_status"].to_numpy()
    status = np.asarray(status, dtype=np.int64)
    if not np.isin(status[scope], _STATUSES).all():
        raise ValueError("ons_legal_status outside 1-7 in frame")
    return status


def _ids(firms: pd.DataFrame) -> np.ndarray:
    column = next(
        (c for c in ("source_firm_id", "firm_id") if c in firms.columns), None
    )
    ids = firms.index.to_numpy() if column is None else firms[column].to_numpy()
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise ValueError("UK firm ids must be integers.")
    ids = ids.astype(np.int64)
    if np.unique(ids).size != ids.size:
        raise ValueError("UK firm ids repeat.")
    return ids


def uk_firm_legal_status_count_targets(
    firms: pd.DataFrame, source: UKFirmAttributeSourceData
) -> pd.DataFrame:
    """One row per (group, band, status) cell with ``M``, ``N``, ``t`` and ``c``.

    ``c`` is the frame's current weighted count. Cells with ``M > 0`` and a
    Table 12 total of 0 raise.
    """

    table = _table12(source)
    scope, groups, bands, g_idx, e_idx, counts = _keys(firms, table)
    weight = _weights(firms)
    status = _status(firms, scope)
    rows = []
    for g, group in enumerate(groups):
        for e, band in enumerate(bands):
            in_cell = scope & (g_idx == g) & (e_idx == e)
            mass = float(weight[in_cell].sum())
            total = float(counts[g, e].sum())
            if mass > 0 and total <= 0:
                raise ValueError(
                    f"cell {group} x {band} has weight but no Table 12 count"
                )
            for s in _STATUSES:
                share = counts[g, e, s - 1] / total if total > 0 else 0.0
                rows.append(
                    {
                        "industry_group": group,
                        "employment_band": band,
                        "legal_status": int(s),
                        "enterprises": float(counts[g, e, s - 1]),
                        "share": float(share),
                        "mass": mass,
                        "target": mass * float(share),
                        "current": float(weight[in_cell & (status == s)].sum()),
                    }
                )
    return pd.DataFrame(rows)


def _nearest_prefix(weights: np.ndarray, start: float, goal: float) -> int:
    """Rows to take so that ``start + cumsum`` is nearest ``goal`` (ties: fewer)."""

    totals = start + np.concatenate([[0.0], np.cumsum(weights)])
    miss = np.abs(totals - goal)
    return int(np.flatnonzero(miss == miss.min())[0])


def _relabel_cell(
    rows: np.ndarray,
    weight: np.ndarray,
    status: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(pool_rows, new_status)`` for one cell; ``rows`` in permutation order."""

    w = weight[rows]
    s = status[rows]
    current = np.array([w[s == k].sum() for k in _STATUSES])
    gap = current - target
    surplus = [k for k in _STATUSES if gap[k - 1] > 0]
    deficit = [k for k in _STATUSES if gap[k - 1] < 0]
    if not surplus or not deficit:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    leaving = np.zeros(len(rows), dtype=bool)
    taken = 0.0
    goal = 0.0
    for k in surplus:
        goal += gap[k - 1]
        mine = np.flatnonzero(s == k)
        take = _nearest_prefix(w[mine], taken, goal)
        leaving[mine[:take]] = True
        taken += float(w[mine[:take]].sum())
    pool = np.flatnonzero(leaving)
    if pool.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pool_w = w[pool]
    pool_total = float(pool_w.sum())
    need = np.array([-gap[k - 1] for k in deficit])
    scale = float(need.sum()) / pool_total if pool_total > 0 else 0.0
    midpoint = (np.cumsum(pool_w) - pool_w / 2.0) * scale
    bounds = np.cumsum(need)
    pick = np.searchsorted(bounds, midpoint, side="right")
    pick = np.minimum(pick, len(deficit) - 1)
    return rows[pool], np.asarray(deficit, dtype=np.int64)[pick]


def relabel_uk_firm_legal_status_counts(
    firms: pd.DataFrame,
    source: UKFirmAttributeSourceData,
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``(firms, record)``: statuses post-stratified to Table 12 within cells.

    Cells are taken in ascending (group key, band) order. In each cell with
    weight, its rows are sorted by firm id and one permutation is drawn from
    ``default_rng(SeedSequence([seed, UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG]))``,
    whether or not the cell relabels. Only ``ons_legal_status`` changes, on
    in-frame rows.
    """

    table = _table12(source)
    scope, groups, bands, g_idx, e_idx, counts = _keys(firms, table)
    weight = _weights(firms)
    before = _status(firms, scope)
    after = before.copy()
    ids = _ids(firms)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG])
    )
    order = np.argsort(ids, kind="stable")
    cells: list[dict[str, Any]] = []
    for g, group in enumerate(groups):
        for e, band in enumerate(bands):
            in_cell = scope & (g_idx == g) & (e_idx == e)
            rows = order[in_cell[order]]
            mass = float(weight[rows].sum())
            total = float(counts[g, e].sum())
            if mass > 0 and total <= 0:
                raise ValueError(
                    f"cell {group} x {band} has weight but no Table 12 count"
                )
            if rows.size == 0 or mass <= 0:
                continue
            permuted = rows[rng.permutation(rows.size)]
            share = counts[g, e] / total
            target = mass * share
            pool, new = _relabel_cell(permuted, weight, before, target)
            after[pool] = new
            c_before = np.array(
                [weight[rows][before[rows] == k].sum() for k in _STATUSES]
            )
            c_after = np.array(
                [weight[rows][after[rows] == k].sum() for k in _STATUSES]
            )
            moves: dict[str, dict[str, float]] = {}
            for old, fresh, w in zip(before[pool], new, weight[pool], strict=True):
                key = f"{int(old)}->{int(fresh)}"
                entry = moves.setdefault(key, {"rows": 0, "weight": 0.0})
                entry["rows"] += 1
                entry["weight"] += float(w)
            largest_row = float(weight[rows].max())
            cells.append(
                {
                    "industry_group": group,
                    "employment_band": band,
                    "rows": int(rows.size),
                    "mass": mass,
                    "table12_total": total,
                    "largest_row_weight": largest_row,
                    "statuses": {
                        str(k): {
                            "enterprises": float(counts[g, e, k - 1]),
                            "share": float(share[k - 1]),
                            "target": float(target[k - 1]),
                            "before": float(c_before[k - 1]),
                            "after": float(c_after[k - 1]),
                        }
                        for k in _STATUSES
                    },
                    "rows_relabelled": int(pool.size),
                    "weight_relabelled": float(weight[pool].sum()),
                    "moves": moves,
                    "largest_miss": float(np.abs(c_after - target).max()),
                    "largest_miss_over_row_weight": (
                        float(np.abs(c_after - target).max() / largest_row)
                        if largest_row > 0
                        else 0.0
                    ),
                }
            )

    changed = after != before
    top = bands[-1]
    top_cells = [c for c in cells if c["employment_band"] == top]

    def _private(cells_: list[dict[str, Any]], key: str) -> float:
        return float(sum(c["statuses"][str(k)][key] for c in cells_ for k in _PRIVATE))

    table12_private_top = float(counts[:, -1, : len(_PRIVATE)].sum())
    private_target = _private(top_cells, "target")
    record: dict[str, Any] = {
        "status": UK_FIRM_LEGAL_STATUS_COUNTS_STATUS,
        "role": "input (post-solve draw)",
        "level": "industry_group x employment_band (ONS UK Business 2025 Table 12)",
        "source": "ons_legal_status_employment.csv (sha256 under inputs.attributes)",
        "hook": "after redraw_uk_firm_small_headcount",
        "seed_tag": UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG,
        "targets": "none added",
        "weights": "unchanged",
        "scope": {
            "rows": int(scope.sum()),
            "weight": float(weight[scope].sum()),
        },
        "cells": cells,
        "national": {
            "status_before": {
                str(k): float(weight[scope & (before == k)].sum()) for k in _STATUSES
            },
            "status_after": {
                str(k): float(weight[scope & (after == k)].sum()) for k in _STATUSES
            },
            "top_band": top,
            "private_top_band_before": _private(top_cells, "before"),
            "private_top_band_target": private_target,
            "private_top_band_after": _private(top_cells, "after"),
            "table12_private_top_band": table12_private_top,
            "between_group_residual": (
                private_target / table12_private_top - 1.0
                if table12_private_top > 0
                else None
            ),
            "between_group_residual_note": "between groups; not T3's lever",
        },
        "rows_relabelled": int(changed.sum()),
        "weight_relabelled": float(weight[changed].sum()),
        "largest_miss_over_row_weight": max(
            (c["largest_miss_over_row_weight"] for c in cells), default=0.0
        ),
    }
    result = firms.copy()
    result["ons_legal_status"] = pd.Series(
        after.astype(firms["ons_legal_status"].dtype), index=firms.index
    )
    return result, record
