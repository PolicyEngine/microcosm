"""UK firm turnover coverage from DBT Business Population Estimates (opt-in).

Tier 2, step 3. The paper generator draws the open ONS turnover band (£5m+)
log-uniform up to £50m, so the frame carries about half of real turnover and
no firm above £50m. This module gives the kept open-band rows of each pinned
SIC section block a truncated Pareto tail on [£5m, £50bn], with the shape
``alpha`` solved per block so that the block's base-weighted turnover equals
its registered-business turnover in DBT BPE 2025 Table 5
(``tests/fixtures/uk/firm_bpe_2025/bpe_section_bands.csv``).

It is a draw only: no solve target is added, nothing is re-paired, headcount
and the rules are untouched, and the solve still calibrates to the same VAT
and ONS targets. It runs after thinning, so firm ids, rows and base weights
are those of the default build.

**Population.** A block's target is Table 5's "All businesses" turnover less
its unregistered no-employee businesses (the frame is the ONS VAT/PAYE
register). A block is pinned only if

- its turnover is published (K's is not: BPE turnover excludes finance);
- non-private bodies (ONS legal statuses 5-7: central and local government,
  non-profit) hold at most 10% of its £5m+ enterprises in ONS UK Business 2025
  Table 13, because legal status is drawn after turnover and a private-only
  target cannot be pinned on a mixed population; and
- the solved ``alpha`` lies in [0.3, 3].

Other blocks keep the default draw and are reported, never scored. BDE and C
share one eligibility test (ONS group 05-39), as do R and S (90-99): the ONS
table has no finer split. The £50bn cap is assumed; with the mean held,
``alpha`` moves by 0.02-0.09 between £25bn and £100bn, most for BDE.

**Draw.** The block's open-band rows are ranked by their existing turnover
and given the means of consecutive slices of the Pareto, each slice's
probability its row's share of the block's open-band base weight; the
base-weighted mean is then the Pareto's mean exactly. Each tail row keeps its
input ratio. With step 1's Supply and Use Tables centring on, the centring is
rerun on the new base-weighted turnover. That shifts every row's ratio by a
per-section constant, including rows below £5m and unpinned blocks, and it
starts from the clamped ratio, not the original draw.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "UK_FIRM_BPE_COVERAGE_STATUS",
    "UK_FIRM_BPE_SECTION_BANDS_FILE",
    "UK_FIRM_BPE_TAIL_CAP_K",
    "UK_FIRM_BPE_TAIL_FLOOR_K",
    "UKFirmBPECoverageSource",
    "apply_uk_firm_bpe_section_tail",
    "read_uk_firm_bpe_coverage_source",
    "truncated_pareto_mean",
    "truncated_pareto_slice_means",
]

UK_FIRM_BPE_COVERAGE_STATUS = "assumed"
UK_FIRM_BPE_SECTION_BANDS_FILE = "bpe_section_bands.csv"
#: The open ONS turnover band's floor and the assumed tail cap, in £k.
UK_FIRM_BPE_TAIL_FLOOR_K = 5_000.0
UK_FIRM_BPE_TAIL_CAP_K = 50_000_000.0
_ALPHA_RANGE = (0.3, 3.0)
_NON_PRIVATE_LIMIT = 0.10
_NON_PRIVATE_STATUSES = frozenset({5, 6, 7})
_OPEN_ONS_BANDS = frozenset({"5000-9999", "10000-49999", "50000+"})
#: ONS UK Business industry groups (SIC 2007 division ranges) per BPE block.
_ONS_GROUPS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "A": ("01-03",),
        "BDE": ("05-39",),
        "C": ("05-39",),
        "F": ("41-43",),
        "G": ("45", "46", "47"),
        "H": ("49-53",),
        "I": ("55-56",),
        "J": ("58-63",),
        "K": ("64-66",),
        "L": ("68",),
        "M": ("69-75",),
        "N": ("77-82",),
        "P": ("85",),
        "Q": ("86-88",),
        "R": ("90-99",),
        "S": ("90-99",),
    }
)


def truncated_pareto_mean(alpha: float, low: float, high: float) -> float:
    """Mean of a Pareto(alpha) truncated to [low, high]."""

    ratio = low / high
    if abs(alpha - 1.0) < 1e-12:
        return low * np.log(high / low) / (1.0 - ratio)
    return (
        alpha
        / (alpha - 1.0)
        * low
        * (1.0 - ratio ** (alpha - 1.0))
        / (1.0 - ratio**alpha)
    )


def truncated_pareto_slice_means(
    shares: np.ndarray, alpha: float, low: float, high: float
) -> np.ndarray:
    """Means of consecutive probability slices of a truncated Pareto.

    ``shares`` are the slices' probabilities, in order from the bottom, and
    sum to 1; the share-weighted sum of the means is the Pareto's mean.
    """

    shares = np.asarray(shares, dtype=np.float64)
    edges = np.concatenate([[0.0], np.cumsum(shares)])
    edges[-1] = 1.0
    c = 1.0 - (low / high) ** alpha
    if abs(alpha - 1.0) < 1e-12:
        integral = -low / c * np.log(1.0 - c * edges)
    else:
        power = 1.0 - 1.0 / alpha
        integral = -low / (c * power) * (1.0 - c * edges) ** power
    width = np.diff(edges)
    out = np.diff(integral) / np.where(width > 0, width, 1.0)
    return np.where(width > 0, out, low)


def _solve_alpha(mean: float, low: float, high: float) -> float | None:
    """The alpha whose truncated Pareto mean is ``mean``, or None if unreachable."""

    lo, hi = 1e-3, 50.0
    if (
        not truncated_pareto_mean(hi, low, high)
        < mean
        < truncated_pareto_mean(lo, low, high)
    ):
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if truncated_pareto_mean(mid, low, high) > mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class UKFirmBPECoverageSource:
    """Per-block registered turnover targets and their eligibility."""

    blocks: pd.DataFrame
    sha256: Mapping[str, str] = field(default_factory=dict)

    def block_of(self, sections: np.ndarray) -> np.ndarray:
        """Each section letter's BPE block code ("" for none)."""

        lookup = {
            letter: block
            for block, row in self.blocks.iterrows()
            for letter in row["sections"].split()
        }
        return np.array([lookup.get(str(s), "") for s in sections], dtype=object)


def read_uk_firm_bpe_coverage_source(
    bpe_dir: str | Path, attributes_dir: str | Path
) -> UKFirmBPECoverageSource:
    """Targets per BPE block and the non-private eligibility test.

    ``attributes_dir`` holds ONS UK Business 2025 Table 13
    (``ons_legal_status_turnover.csv``), read for the eligibility test only.
    """

    bpe_path = Path(bpe_dir) / UK_FIRM_BPE_SECTION_BANDS_FILE
    ons_path = Path(attributes_dir) / "ons_legal_status_turnover.csv"
    bands = pd.read_csv(bpe_path, dtype={"block": str, "sections": str, "flag": str})
    bands = bands[bands["block"] != "ALL"]
    ons = pd.read_csv(ons_path, dtype={"industry_group": str, "turnover_band": str})
    open_band = ons[ons["turnover_band"].isin(_OPEN_ONS_BANDS)]
    rows = {}
    for block, group in bands.groupby("block", sort=False):
        by_band = group.set_index("size_band")
        total = by_band.loc["All businesses", "turnover_million"]
        unregistered = by_band.loc[
            "With no employees (unregistered)", "turnover_million"
        ]
        published = bool(pd.notna(total) and pd.notna(unregistered))
        groups = _ONS_GROUPS.get(block, ())
        cells = open_band[open_band["industry_group"].isin(groups)]
        enterprises = float(cells["enterprises"].sum())
        non_private = float(
            cells.loc[
                cells["legal_status"].astype(int).isin(_NON_PRIVATE_STATUSES),
                "enterprises",
            ].sum()
        )
        rows[block] = {
            "sections": group["sections"].iloc[0],
            "target_k": float(total - unregistered) * 1000.0 if published else np.nan,
            "published": published,
            "non_private_share": non_private / enterprises if enterprises else np.nan,
        }
    blocks = pd.DataFrame(rows).T
    blocks["eligible"] = blocks["published"].astype(bool) & (
        blocks["non_private_share"].astype(float) <= _NON_PRIVATE_LIMIT
    )
    blocks.index.name = "block"
    return UKFirmBPECoverageSource(
        blocks=blocks,
        sha256=MappingProxyType(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (bpe_path, ons_path)
            }
        ),
    )


def apply_uk_firm_bpe_section_tail(
    turnover_k: np.ndarray,
    input_k: np.ndarray,
    sections: np.ndarray,
    base_weights: np.ndarray,
    source: UKFirmBPECoverageSource,
    *,
    sut_input_ratio: Any = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Kept rows' turnover with each pinned block's tail, inputs rescaled.

    Returns new turnover and inputs (thousands of pounds) and a record with
    each block's target, ``alpha``, pinned flag and pre-solve fit.
    """

    turnover = np.asarray(turnover_k, dtype=np.float64).copy()
    inputs = np.asarray(input_k, dtype=np.float64).copy()
    weights = np.asarray(base_weights, dtype=np.float64)
    sections = np.asarray(sections).astype(str)
    ratio = np.divide(inputs, turnover, out=np.zeros_like(turnover), where=turnover > 0)
    blocks = source.block_of(sections)
    low, high = UK_FIRM_BPE_TAIL_FLOOR_K, UK_FIRM_BPE_TAIL_CAP_K
    record: dict[str, Any] = {}
    for block, info in source.blocks.iterrows():
        rows = blocks == block
        entry: dict[str, Any] = {
            "sections": info["sections"],
            "target_gbp_million": (
                None if pd.isna(info["target_k"]) else float(info["target_k"]) / 1000.0
            ),
            "non_private_share": round(float(info["non_private_share"]), 6),
            "default_gbp_million": float(np.dot(weights[rows], turnover[rows]))
            / 1000.0,
            "pinned": False,
        }
        open_rows = rows & (turnover >= low)
        mass = float(weights[open_rows].sum())
        if bool(info["eligible"]) and mass > 0:
            below = float(
                np.dot(weights[rows & ~open_rows], turnover[rows & ~open_rows])
            )
            alpha = _solve_alpha((float(info["target_k"]) - below) / mass, low, high)
            entry["alpha"] = None if alpha is None else round(alpha, 6)
            if alpha is not None and _ALPHA_RANGE[0] <= alpha <= _ALPHA_RANGE[1]:
                index = np.flatnonzero(open_rows)
                order = index[np.argsort(turnover[index], kind="stable")]
                means = truncated_pareto_slice_means(
                    weights[order] / mass, alpha, low, high
                )
                turnover[order] = means
                inputs[order] = ratio[order] * means
                entry["pinned"] = True
                block_total = float(np.dot(weights[rows], turnover[rows]))
                entry["pre_solve_gbp_million"] = block_total / 1000.0
                entry["largest_row_share"] = round(
                    float((weights[order] * means).max()) / block_total, 6
                )
        record[block] = entry
    if sut_input_ratio is not None:
        from microcosm.build.uk_runtime.firm_sut_ratio import sut_centred_input_ratios

        phi = np.array([sut_input_ratio.phi.get(s, 1.0) for s in sections])
        current = np.divide(
            inputs, turnover, out=np.zeros_like(turnover), where=turnover > 0
        )
        raw = 1.0 - (1.0 - current) / phi
        recentred, fit = sut_centred_input_ratios(
            raw, turnover * weights, sections, sut_input_ratio
        )
        inputs = np.where(turnover > 0, turnover * recentred, inputs)
        record["_sut_recentring"] = fit
    return turnover, inputs, record
