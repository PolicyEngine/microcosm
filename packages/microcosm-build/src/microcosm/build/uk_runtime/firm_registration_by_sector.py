"""VAT registration propensity by turnover band and SIC division (tier 2 step T9a).

Opt-in (``UKFirmGenerationConfig.vat_registration_by_sector``). The default
build gives every frame firm in an HMRC turnover band the same registration
propensity (``firm_universe.registration_propensity``) and draws the
registered flag after the solve within each band, blind to sector. With the
flag, both use HMRC's registered traders by trade sector as well:

- before the solve, the propensity of a frame firm in band ``b`` and SIC
  division ``d`` is ``min(1, a[b] * k[d])``, raked on base weights so that
  each division's registered mass (frame plus the appended traders placed
  there) equals HMRC's count for it, as scaled by ``hmrc_sector_targets``.
  Divisions whose net count exceeds their frame mass are capped at 1 (retail
  is the large one); their excess, and the traders of divisions with no frame
  row, are taken off the band totals (the bands give, the divisions hold);
- after the solve, the registered flag is drawn by band x division cell
  (``firms.registration_by_group``) so that the file agrees with the
  propensity the solve saw.

No target row, target value, importance or out-of-frame placement changes.
The source is ``hmrc_vat_population_by_sector.csv``, already a build input.
The rule follows the T9a pre-registration (Fable, 8 December 2026); its
status is "assumed" (the band split of capped divisions' excess has no
source).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from microcosm.build.firms.registration_by_group import (
    assign_scope_and_registration_by_group,
    registration_propensity_by_group,
)
from microcosm.build.uk_runtime.firm_universe import UK_VAT_REGISTRATION_SPEC

__all__ = [
    "UK_FIRM_VAT_REGISTRATION_BY_SECTOR_STATUS",
    "uk_firm_vat_registration_by_sector_propensity",
    "uk_firm_vat_scope_and_registration_by_sector",
]

#: Receipt status of the rule.
UK_FIRM_VAT_REGISTRATION_BY_SECTOR_STATUS = "assumed"


def _division_index(sic_divisions: np.ndarray, divisions: list[int]) -> np.ndarray:
    codes = np.asarray(sic_divisions, dtype=np.int64)
    lookup = np.asarray(divisions, dtype=np.int64)
    position = np.clip(np.searchsorted(lookup, codes), 0, len(lookup) - 1)
    found = lookup[position] == codes
    if not found.all():
        missing = sorted({int(c) for c in codes[~found]})
        raise ValueError(f"rows in SIC divisions with no HMRC sector count: {missing}")
    return position.astype(np.int64)


def uk_firm_vat_registration_by_sector_propensity(
    band_idx: np.ndarray,
    frame_mask: np.ndarray,
    base_weights: np.ndarray,
    hmrc_counts: np.ndarray,
    sic_divisions: np.ndarray,
    sector_targets: Mapping[int, float],
    *,
    tolerance: float = 1e-9,
    max_sweeps: int = 10_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The propensity by band and division, and the receipt record's first part.

    Args:
        band_idx: Integer array, shape ``(n,)``: HMRC band index (0-7).
        frame_mask: Boolean array, shape ``(n,)``: True for ONS-frame rows.
        base_weights: Float array, shape ``(n,)``.
        hmrc_counts: Float array, shape ``(8,)``: HMRC traders by band.
        sic_divisions: Integer array, shape ``(n,)``: each row's SIC division.
        sector_targets: HMRC traders by division, on the band universe
            (``firm_generation.hmrc_sector_targets``).
        tolerance: Relative tolerance of the raking.
        max_sweeps: The most raking sweeps.

    Returns:
        ``(propensity, record)``.
    """

    divisions = sorted(int(d) for d in sector_targets)
    group_idx = _division_index(sic_divisions, divisions)
    totals = np.asarray([float(sector_targets[d]) for d in divisions])
    propensity, raw = registration_propensity_by_group(
        UK_VAT_REGISTRATION_SPEC,
        np.asarray(band_idx),
        group_idx,
        np.asarray(frame_mask, dtype=bool),
        np.asarray(base_weights, dtype=np.float64),
        np.asarray(hmrc_counts, dtype=np.float64),
        totals,
        tolerance=tolerance,
        max_sweeps=max_sweeps,
    )
    by_division = {
        str(d): {
            "hmrc_target": raw["group_count"][i],
            "outside_frame": raw["group_outside_frame"][i],
            "net": raw["group_net"][i],
            "frame_mass": raw["group_frame_mass"][i],
            "factor": raw["group_factor"][i],
            "capped": raw["group_capped"][i],
            "no_frame_row": raw["group_no_frame"][i],
            "negative_net": raw["group_negative_net"][i],
            "base_registered_mass": raw["group_registered_mass"][i],
        }
        for i, d in enumerate(divisions)
    }
    by_band = {
        label: {
            "hmrc_count": raw["band_count"][j],
            "target": raw["band_target"][j],
            "factor": raw["band_factor"][j],
            "base_registered_mass": raw["band_registered_mass"][j],
            "shortfall": raw["band_shortfall"][j],
            "negative_net_term": raw["band_negative_net_term"][j],
        }
        for j, label in enumerate(raw["bands"])
    }
    capped = [d for i, d in enumerate(divisions) if raw["group_capped"][i]]
    no_frame = [d for i, d in enumerate(divisions) if raw["group_no_frame"][i]]
    negative = [d for i, d in enumerate(divisions) if raw["group_negative_net"][i]]
    record = {
        "status": UK_FIRM_VAT_REGISTRATION_BY_SECTOR_STATUS,
        "role": "input",
        "level": "sic_division",
        "source": "hmrc_vat_population_by_sector.csv (sha256 under inputs)",
        "targets": "none added",
        "divisions": by_division,
        "bands": by_band,
        "capped_divisions": capped,
        "capped_excess": raw["capped_excess"],
        "no_frame_row_divisions": no_frame,
        "no_frame_row_traders": raw["no_frame_count"],
        "negative_net_divisions": negative,
        "negative_net_surplus": raw["negative_net_surplus"],
        "sweeps": raw["sweeps"],
        "largest_division_miss": raw["largest_group_miss"],
        "largest_band_miss": raw["largest_band_miss"],
        "tolerance": raw["tolerance"],
        "base_registered_frame_mass": raw["base_registered_frame_mass"],
    }
    return propensity, record


def uk_firm_vat_scope_and_registration_by_sector(
    band_idx: np.ndarray,
    frame_mask: np.ndarray,
    weights: np.ndarray,
    hmrc_counts: np.ndarray,
    sic_divisions: np.ndarray,
    propensity: np.ndarray,
    sector_targets: Mapping[int, float],
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """VAT scope and registration drawn by band x division cell.

    Divisions are taken in ascending code. See
    ``firms.registration_by_group.assign_scope_and_registration_by_group``.

    Returns:
        ``(vat_scope, vat_registered, draw_record)``.
    """

    divisions = sorted(int(d) for d in sector_targets)
    group_idx = _division_index(sic_divisions, divisions)
    scope, registered, record = assign_scope_and_registration_by_group(
        UK_VAT_REGISTRATION_SPEC,
        np.asarray(band_idx),
        group_idx,
        np.asarray(frame_mask, dtype=bool),
        np.asarray(weights, dtype=np.float64),
        np.asarray(hmrc_counts, dtype=np.float64),
        np.asarray(propensity, dtype=np.float64),
        seed=seed,
    )
    return scope, registered, record
