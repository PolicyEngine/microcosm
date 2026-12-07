"""UK firm VAT target specification (opt-in; tier 2, step 3b).

Two changes to the solve's targets, with no new source:

- **O out of the net-VAT bands** (``vat_bands_exclude_o``). HMRC's net-VAT
  band totals include public administration and defence (SIC division 84,
  section O), whose refunds (−£11.6bn in 2024-25) the frame's rules do not
  model. Without them the band totals are not the frame's universe. HMRC
  publishes O's liability by sector but not by band, so a rule places it:
  ``"top_band"`` (the pre-registered primary rule: all of it in
  ``Greater_than_£10m``), ``"pro_rata"`` (pro rata to the calibrated bands'
  liability; the sensitivity), or a mapping of band to O's published
  liability in £m.
- **BPE block turnover as solve targets** (``bpe_block_turnover_targets``,
  needs the step-3 tail). One row per pinned block: every row in the block,
  times its turnover, against the block's DBT BPE 2025 Table 5 registered
  turnover. Before this, the net-VAT bands were the only value targets, so
  weighted turnover was whatever band VAT divided by the rule's net rate
  allowed.

The draws, the rules, the other targets, importances and bounds are
unchanged; status "assumed".
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = [
    "UK_FIRM_BPE_BLOCK_TURNOVER_PREFIX",
    "UK_FIRM_O_RULES",
    "UK_FIRM_O_TRADE_SECTOR",
    "UK_FIRM_VAT_TARGET_SPEC_STATUS",
    "uk_firm_bpe_block_turnover_rows",
    "uk_firm_o_out_band_targets",
]

UK_FIRM_VAT_TARGET_SPEC_STATUS = "assumed"
#: HMRC trade sector for SIC division 84 (public administration and defence).
UK_FIRM_O_TRADE_SECTOR = 84
UK_FIRM_O_RULES = ("top_band", "pro_rata")
UK_FIRM_BPE_BLOCK_TURNOVER_PREFIX = "dbt_bpe_turnover"
_TOP_BAND = "Greater_than_£10m"


def uk_firm_o_out_band_targets(
    band_targets_m: Mapping[str, float],
    o_liability_m: float,
    rule: str | Mapping[str, float],
) -> dict[str, float]:
    """Calibrated net-VAT band targets (£m) with section O taken out.

    ``band_targets_m`` are HMRC's calibrated bands; ``o_liability_m`` is O's
    sector total (negative for net refunds). The result sums to the bands'
    total less ``o_liability_m``.
    """

    bands = {band: float(value) for band, value in band_targets_m.items()}
    if isinstance(rule, Mapping):
        placed = {band: float(rule.get(band, 0.0)) for band in bands}
        unknown = set(rule) - set(bands)
        if unknown:
            raise ValueError(f"O placed in uncalibrated bands: {sorted(unknown)}.")
        # Whatever the published table leaves unplaced (suppressed cells)
        # goes to the top band.
        placed[_TOP_BAND] += float(o_liability_m) - sum(placed.values())
    elif rule == "top_band":
        placed = {band: 0.0 for band in bands}
        placed[_TOP_BAND] = float(o_liability_m)
    elif rule == "pro_rata":
        total = sum(bands.values())
        placed = {
            band: float(o_liability_m) * value / total for band, value in bands.items()
        }
    else:
        raise ValueError(
            f"vat_bands_exclude_o must be one of {UK_FIRM_O_RULES} or a mapping; "
            f"got {rule!r}."
        )
    return {band: bands[band] - placed[band] for band in bands}


def uk_firm_bpe_block_turnover_rows(
    blocks: np.ndarray, record: Mapping[str, Any]
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Pinned blocks, each row's block index (-1 for none) and targets in £k.

    ``blocks`` is each row's BPE block code; ``record`` is the tail's
    per-block record, whose pinned blocks get a target row.
    """

    pinned = tuple(
        block
        for block, entry in record.items()
        if not block.startswith("_") and entry.get("pinned")
    )
    lookup = {block: i for i, block in enumerate(pinned)}
    index = np.array([lookup.get(str(b), -1) for b in blocks], dtype=np.int64)
    targets = np.array(
        [float(record[block]["target_gbp_million"]) * 1000.0 for block in pinned],
        dtype=np.float64,
    )
    return pinned, index, targets
