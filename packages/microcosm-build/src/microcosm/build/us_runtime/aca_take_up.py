"""ACA Marketplace FPL-band take-up propensity and subsidy-depth diagnostics.

Microcosm #168 and #232.

The US ACA Marketplace stage (``aca_marketplace_inputs``) currently ships
without an income/FPL-band diagnostic or propensity table. On published 2024
releases, uniform take-up combined with IRS SOI TY2022 average-credit joint
calibration placed ~36% of APTC takers above 400% FPL and only ~4% at
100--150% FPL, whereas CMS's 2024 Marketplace Open Enrollment Period (OEP)
State-Level Public Use File reports 45.7% of known-FPL plan selections at
100--150% FPL and 7.3% above 400% FPL. When enhanced credits expire in 2026,
that flat income mix drops modeled PTC from $134B (CY2025 CMS run-rate) to
$46.4B.

This module provides three provenance-bound building blocks from CMS's pinned
2024 OEP State-Level Public Use File (``cms_aca_oep_2024_fpl_bands.json``,
SHA-256 verified on load, generated verbatim by
``tools/build_us_cms_aca_oep_fpl_bands.py`` from
``2024-oep-state-level-public-use-file.zip``):

1. :func:`classify_aca_fpl_band`: maps statutory ``aca_magi_fraction`` onto
   CMS's exact 8 known-FPL bands (``<100%``, ``100--150%``, ``150--200%``,
   ``200--250%``, ``250--300%``, ``300--400%``, ``400--500%``, ``>500%``).
2. :func:`us_aca_fpl_fill_propensity`: computes per-``(state_fips, fpl_band)``
   relative take-up propensities ``cms_known_fpl_share / eligible_share`` so
   a propensity-divided draw (``stable_tax_unit_draw / propensity``) targets
   each band's CMS share while keeping state totals anchored to CMS APTC
   recipient counts (never cited as an external take-up rate; strictly an
   in-build assignment order following the #1712 SNAP asset-propensity
   pattern).
3. :func:`us_aca_take_up_diagnostics`: reports national and per-state APTC
   people, positive-PTC tax units, APTC people per positive-PTC tax unit
   (#168), assigned vs. potential PTC dollars against CMS annualized OEP APTC,
   reported subsidized Marketplace anchor mass (#74), and the full 8-band +
   ``above_400_fpl`` subsidy-depth breakdown against CMS 2024 OEP shares
   (#232).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceOperationSpec
from microcosm.build.source_runtime import (
    SourceOperationHandler,
    SourceRuntimeContext,
    SourceRuntimeError,
)

__all__ = [
    "CMS_ACA_OEP_2024_FPL_BANDS_FILENAME",
    "CMS_ACA_OEP_2024_FPL_BANDS_PACKAGE",
    "CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE",
    "CMS_ACA_OEP_2024_FPL_BANDS_SHA256",
    "FULL_PRICE_STAY_RATE_400_500",
    "FULL_PRICE_STAY_RATE_GT_500",
    "MIN_CELL_ROWS_FOR_STATE_BAND_RATE",
    "OFF_DOMAIN_BASE_RATE",
    "OFF_DOMAIN_LT_100_BASE_RATE",
    "PRICE_RESPONSE_COSHARE",
    "PRICE_RESPONSE_NET_PREMIUM_SHARE",
    "PRICE_RESPONSE_ZERO_PREMIUM",
    "US_ACA_ABOVE_400_FPL_BANDS",
    "US_ACA_FPL_BANDS",
    "US_ACA_FPL_UNKNOWN_BAND",
    "US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS",
    "US_ACA_UNSUBSIDIZED_TARGET_TABLE",
    "classify_aca_fpl_band",
    "derive_us_aca_price_response_inputs",
    "derive_us_aca_price_response_inputs_from_manifest",
    "load_cms_aca_oep_2024_fpl_bands",
    "load_cms_aca_oep_2024_unsubsidized_state_targets",
    "prepare_us_aca_fpl_fill_draws_from_manifest",
    "us_aca_fpl_fill_propensity",
    "us_aca_full_price_stay_rate",
    "us_aca_full_price_stayers",
    "us_aca_source_operation_handlers",
    "us_aca_take_up_diagnostics",
    "write_us_aca_take_up_diagnostics",
]

CMS_ACA_OEP_2024_FPL_BANDS_PACKAGE = "microcosm.build.us_runtime.data"
CMS_ACA_OEP_2024_FPL_BANDS_FILENAME = "cms_aca_oep_2024_fpl_bands.json"
CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE = (
    f"{CMS_ACA_OEP_2024_FPL_BANDS_PACKAGE}/{CMS_ACA_OEP_2024_FPL_BANDS_FILENAME}"
)
CMS_ACA_OEP_2024_FPL_BANDS_SHA256 = (
    "e77ebc89d955b2e6e96b74c713ac445ca89a2a5f368c7de9edc0d94c6dc7c28f"
)

#: CMS 2024 OEP known-FPL bands in ascending order of ``aca_magi_fraction``.
US_ACA_FPL_BANDS: tuple[str, ...] = (
    "lt_100",
    "100_150",
    "150_200",
    "200_250",
    "250_300",
    "300_400",
    "400_500",
    "gt_500",
)
US_ACA_ABOVE_400_FPL_BANDS: tuple[str, ...] = ("400_500", "gt_500")
US_ACA_FPL_UNKNOWN_BAND = "unknown"

#: Option E1 off-domain baseline reference take-up probability for <100% FPL
#: (coverage gap) tax units.
OFF_DOMAIN_LT_100_BASE_RATE = 0.02
#: Option E1 off-domain baseline reference take-up probability for >=100% FPL
#: (e.g. >400% FPL $0-PTC) tax units.
OFF_DOMAIN_BASE_RATE = 0.06

# Full-price stayers (microcosm#2373). Some tax units buy a Marketplace plan
# with a premium tax credit in 2024 and have no credit in a later year. The
# two rates below are the shares of them that stay in the Marketplace at full
# price, by 2024 income. No source publishes them. They are worked out from a
# fall between 2025 and 2026 and a share for 2022. Each is
#
#     1 - (fall in plan selections, 2025 to 2026) / (share who had a credit).
#
# The falls come from CMS's open enrollment state-level public use files, plan
# selections by income, 2025 and 2026
# (https://www.cms.gov/files/zip/2025-oep-state-level-public-use-file.zip, and
# the same address with 2026). They cover 45 States and D.C. Connecticut,
# Minnesota and New York are left out because they report these incomes as
# "other" in 2026 (CMS's 2026 open enrollment report, note 11), and Colorado
# and Kentucky because their counts, down 97%, look the same. CMS suppresses
# the 2026 count at 400% to 500% for D.C. and Rhode Island (660 and 2,041 in
# 2025), and the sums take it as zero. Without those two the fall is 38.6%,
# and the rate still rounds to 0.52. The shares who had a credit come from the Treasury's
# Office of Tax Analysis, "Characteristics of Individuals with Marketplace
# Coverage in Households with Incomes Over 400% of the Federal Poverty Level
# (FPL) in 2022", 7 January 2025, tables 1 to 3
# (https://home.treasury.gov/system/files/131/Marketplace-Coverage-over-400pct-of-Poverty-2022-01072025.pdf),
# worked out from its rounded percentages.
#
# The base. These are the rates at which people who had a credit stay. In
# December 2026's files 2.42 million people over 400% of the poverty line have
# a 2024 credit (national file) and 2.67 million (State file). By hand, not
# from a 2026 run, the rates take out about 1.04 and 1.16 million of them:
# 22.6% and 28.5% of everybody enrolled over 400%, if everybody who paid full
# price stays. CMS's plan selections fell 28.1% among known incomes and 16.6%
# with unknown incomes added. The files use tax-year income and CMS uses income
# given at application, so this doesn't show whether the fall in 2026 is too
# large or too small.
#
# CMS's falls alone, as if everybody over 400% had a credit, would give 0.61 at
# 400% to 500% and 0.80 above 500%. Those are rates for the whole group, not for
# the people who lose a credit, so they aren't used here.
#
# A check. Covered California followed the same members ("Many Californians Go
# Uninsured after Expiration of Federal Enhanced Tax Credits", August 2026,
# figure 2,
# https://hbex.coveredca.com/data-research/library/Renewal%20Terminations%20Brief.pdf).
# Of its renewing members, 12% dropped out in 2025 and 27% in 2026 at 400% to
# 600% of the poverty line, and 11% and 19% at 600% and over. So 0.73 and 0.81
# stayed, the usual turnover included. That is one State, not a national rate.
#
# Limits.
# - As a measure of sign-ups the rates probably lean low: they assume that
#   nobody without a credit left, though premiums rose. As a measure of paid
#   coverage the direction isn't known.
# - One rate serves every age and State.
# - They are not on one curve with the engine's price response, which decides
#   while some credit is left. A small cut in the credit doesn't remove a unit
#   that these rates keep, but a large cut that leaves some credit can: such a
#   policy can keep fewer units than no credit at all. This holds over 400%,
#   and at 300% to 400%, where the larger of 0.52 and the price response
#   applies and the gap can be wider still. Under 300% it can happen too,
#   because the rate is worked out at 2024 premiums and the engine reads the
#   later year's.
# - A unit's place in the queue is the middle of its weight in its State and
#   band. The only taker in a cell is therefore at 0.50: it always stays at
#   0.52 and 0.61, and always leaves where the rate is under 0.50. This
#   matters for small samples and small areas.
# The long-run home for this rule is policyengine-us, which knows each year's
# income: when it moves there, retire the yes that this module gives to units
# with a 2024 credit.

#: Share that stays at 400% to 500% of the poverty line: 1 - 0.388 / 0.808.
#: CMS plan selections fell from 655,697 to 401,088 (38.8%). Treasury:
#: 0.43 x 2,144,000 / (0.32 x 3,563,600) = 0.808 had a credit.
FULL_PRICE_STAY_RATE_400_500 = 0.52
#: Share that stays above 500% of the poverty line: 1 - 0.196 / 0.504.
#: CMS plan selections fell from 826,000 to 664,457 (19.6%). Treasury:
#: 0.57 x 2,144,000 / (0.68 x 3,563,600) = 0.504 had a credit.
FULL_PRICE_STAY_RATE_GT_500 = 0.61
#: The engine's price response of subsidized take-up (effective_takes_up_aca),
#: which gives the stay rate where CMS and Treasury counts give none. The three
#: values are policyengine-us's calibration, in
#: gov.simulation.aca_take_up_price_response. The papers named here are the
#: ones it cites, not the source of the exact values.
#: net_premium_share_semi_elasticity: policyengine-us cites Finkelstein,
#: Hendren and Shepard, American Economic Review 109(4), 2019.
PRICE_RESPONSE_NET_PREMIUM_SHARE = 3.5
#: coshare_semi_elasticity, in the same folder: policyengine-us cites Tebaldi,
#: Review of Economic Studies 92(1), 2025.
PRICE_RESPONSE_COSHARE = 1.5
#: zero_premium_retention_bonus, in the same folder: policyengine-us cites
#: Drake and Anderson, Health Affairs 39(1), 2020.
PRICE_RESPONSE_ZERO_PREMIUM = 0.18
#: Minimum on-domain tax-unit row count per (state_fips, aca_fpl_band) cell
#: before falling back to the achieved national FPL-band rate.
MIN_CELL_ROWS_FOR_STATE_BAND_RATE = 10

US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS: tuple[str, ...] = (
    "aca_take_up_draw",
    "aca_take_up_reference_probability",
    "aca_take_up_reference_net_premium_share",
    "aca_take_up_reference_coshare",
)
US_ACA_UNSUBSIDIZED_TARGET_TABLE = "cms_aca_unsubsidized_consumers_by_state"

_MIN_POSITIVE_PROPENSITY = 1e-6
_MAX_POSITIVE_PROPENSITY = 1e12
#: The net premium share at or below which the engine reads a zero-dollar
#: premium (POSITIVE_NET_PREMIUM_SHARE_THRESHOLD in effective_takes_up_aca).
_ZERO_PREMIUM_SHARE = 1e-6
#: The draws' guard on each side of p_ref, as a share of the interval it
#: borders: of p_ref below it (takers) and of 1 - p_ref above it (non-takers).
#: effective_takes_up_aca's exit and entry thresholds move by shares of p_ref
#: and of 1 - p_ref, so the guard takes about the same small share of either
#: interval at any p_ref, rounded to float32 and never less than one step
#: (one step is about 6e-4 of the non-takers' interval at p_ref = 0.9999).
#: An absolute 1e-5 guard took a tenth of the unanchored takers' interval at
#: p_ref = 1e-4, and of the non-takers' interval at p_ref = 0.9999, so the
#: smallest price changes moved no one there (microcosm#1985).
_P_REF_RELATIVE_BOUNDARY_MARGIN = 1e-5
_MIN_FEASIBLE_TAKER_P_REF = 1e-4
_MAX_FEASIBLE_NONTAKER_P_REF = 1.0 - 1e-4
_FLOAT32_BELOW_ONE = float(np.nextafter(np.float32(1.0), np.float32(0.0)))


@lru_cache(maxsize=1)
def _load_cms_aca_oep_2024_fpl_bands_cached() -> dict[str, Any]:
    resource = files(CMS_ACA_OEP_2024_FPL_BANDS_PACKAGE).joinpath(
        CMS_ACA_OEP_2024_FPL_BANDS_FILENAME
    )
    raw_bytes = resource.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest()
    if actual != CMS_ACA_OEP_2024_FPL_BANDS_SHA256:
        raise RuntimeError(
            f"{CMS_ACA_OEP_2024_FPL_BANDS_FILENAME} digest mismatch: expected "
            f"{CMS_ACA_OEP_2024_FPL_BANDS_SHA256}, got {actual}. Regenerate "
            "with tools/build_us_cms_aca_oep_fpl_bands.py and re-pin."
        )
    return json.loads(raw_bytes.decode("utf-8"))


def load_cms_aca_oep_2024_fpl_bands() -> dict[str, Any]:
    """Load an isolated copy of the verified CMS 2024 OEP FPL-band table."""
    return copy.deepcopy(_load_cms_aca_oep_2024_fpl_bands_cached())


def load_cms_aca_oep_2024_unsubsidized_state_targets(
    fpl_bands_table: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Derive per-state CMS 2024 OEP unsubsidized QHP targets (QHP - APTC)."""
    table = (
        _load_cms_aca_oep_2024_fpl_bands_cached()
        if fpl_bands_table is None
        else fpl_bands_table
    )
    states_data: Mapping[str, Mapping[str, Any]] = table["states"]
    rows: list[dict[str, object]] = []
    for raw_state in sorted(states_data):
        entry = states_data[raw_state]
        qhp = int(entry["qhp_consumers"])
        aptc = int(entry["aptc_consumers"])
        unsubsidized = qhp - aptc
        if unsubsidized < 0:
            raise ValueError(
                f"CMS 2024 OEP state {raw_state!r} has qhp_consumers ({qhp}) "
                f"< aptc_consumers ({aptc})."
            )
        rows.append(
            {
                "state_fips": str(raw_state).strip().zfill(2),
                "target": float(unsubsidized),
            }
        )
    return pd.DataFrame(rows)


def classify_aca_fpl_band(aca_magi_fraction: np.ndarray | pd.Series) -> np.ndarray:
    """Classify tax-unit ``aca_magi_fraction`` into CMS 2024 OEP FPL bands.

    Exact CMS boundaries (sheet ``(8) by FPL`` of the 2024 OEP State-Level PUF):
    ``<1.00`` -> ``lt_100``, ``[1.00, 1.50]`` -> ``100_150``,
    ``(1.50, 2.00]`` -> ``150_200``, ``(2.00, 2.50]`` -> ``200_250``,
    ``(2.50, 3.00]`` -> ``250_300``, ``(3.00, 4.00]`` -> ``300_400``,
    ``(4.00, 5.00]`` -> ``400_500``, ``>5.00`` -> ``gt_500``.
    Missing, non-finite, or negative values map to ``unknown``.
    """
    values = pd.to_numeric(pd.Series(aca_magi_fraction), errors="coerce").to_numpy(
        dtype=np.float64
    )
    out = np.full(len(values), US_ACA_FPL_UNKNOWN_BAND, dtype=object)
    valid = np.isfinite(values) & (values >= 0.0)
    out[valid & (values < 1.00)] = "lt_100"
    out[valid & (values >= 1.00) & (values <= 1.50)] = "100_150"
    out[valid & (values > 1.50) & (values <= 2.00)] = "150_200"
    out[valid & (values > 2.00) & (values <= 2.50)] = "200_250"
    out[valid & (values > 2.50) & (values <= 3.00)] = "250_300"
    out[valid & (values > 3.00) & (values <= 4.00)] = "300_400"
    out[valid & (values > 4.00) & (values <= 5.00)] = "400_500"
    out[valid & (values > 5.00)] = "gt_500"
    return out


def _normalize_state_fips(values: pd.Series | np.ndarray) -> np.ndarray:
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError("ACA take-up state_fips contains missing values.")
    text = series.astype(str).str.replace(r"\.0$", "", regex=True)
    return text.str.zfill(2).to_numpy()


def _normalize_fpl_bands(values: pd.Series | np.ndarray) -> np.ndarray:
    """Normalize preclassified band labels so missing or unknown values map to ``unknown``."""
    series = pd.Series(values)
    out = np.full(len(series), US_ACA_FPL_UNKNOWN_BAND, dtype=object)
    not_na = ~series.isna().to_numpy(dtype=bool)
    if not_na.any():
        non_na_idx = np.flatnonzero(not_na)
        raw = series.iloc[non_na_idx].astype(str).to_numpy()
        valid = np.isin(raw, US_ACA_FPL_BANDS)
        out[non_na_idx[valid]] = raw[valid]
    return out


def us_aca_fpl_fill_propensity(
    tax_unit: pd.DataFrame,
    *,
    fpl_bands_table: Mapping[str, Any] | None = None,
    state_column: str = "state_fips",
    fpl_band_column: str = "aca_fpl_band",
    eligibility_column: str = "is_aca_ptc_eligible",
    weight_column: str = "tax_unit_weight",
    anchor_column: str | None = None,
    state_targets: pd.DataFrame | Mapping[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Compute per-``(state_fips, aca_fpl_band)`` relative take-up propensities.

    Within each state ``s`` and supported known FPL band ``b`` (a band with
    positive modeled eligible weight), CMS 2024 OEP's known-FPL enrollment
    shares ``pi_{s,b}`` are renormalized across the state's supported bands so
    unavailable CMS mass in unrepresented bands is redistributed proportionally
    rather than dragging down the state's unsaturated fill rate:

        pi^*_{s,b} = pi_{s,b} / sum_{k in supported(s)} pi_{s,k}

    Without preserved anchors / state targets, relative propensity is:

        propensity_{s,b} = pi^*_{s,b} / (E_{s,b} / E_s)

    When ``state_targets`` (target ``T_s > 0``) and ``anchor_column`` are
    provided and state ``s`` has positive eligible anchored weight ``A_{s,b}``
    alongside unanchored eligible weight ``U_{s,b}``, the anchored mass is
    subtracted from each band's desired target ``D_{s,b} = T_s * pi^*_{s,b}``
    first, yielding residual band needs ``r_{s,b} = max(0, D_{s,b} - A_{s,b})``.
    Over bands with positive unanchored support ``U_{s,b} > 0`` and positive
    total residual ``R_s = sum_k r_{s,k} > 0``:

        rho_{s,b} = r_{s,b} / R_s
        propensity_{s,b} = max(rho_{s,b} / (U_{s,b} / U_s), _MIN_POSITIVE_PROPENSITY)

    so greedy calibration over unanchored units in ascending ``u / propensity``
    order hits the CMS 2024 OEP target FPL mix *after* accounting for the FPL
    distribution of preserved ``NOW_MRKS == 1`` anchors (saturating bands
    already at or above target sort strictly last).

    Units with unknown FPL band, outside eligibility, or in states where all
    supported known-FPL bands have zero CMS share receive neutral propensity
    ``1.0``; bands with positive eligibles and zero CMS share (or zero residual
    need alongside positive-need bands) receive ``_MIN_POSITIVE_PROPENSITY`` so
    draws stay finite and sort strictly last.
    """
    required = [state_column, fpl_band_column, eligibility_column, weight_column]
    missing = [column for column in required if column not in tax_unit.columns]
    if missing:
        raise ValueError(
            f"ACA FPL fill propensity requires tax_unit column(s): {missing}."
        )
    table = (
        _load_cms_aca_oep_2024_fpl_bands_cached()
        if fpl_bands_table is None
        else fpl_bands_table
    )
    states_data: Mapping[str, Mapping[str, Any]] = table["states"]
    national_shares: Mapping[str, float] = table["national"][
        "fpl_band_shares_of_known_fpl"
    ]

    states = _normalize_state_fips(tax_unit[state_column])
    bands = _normalize_fpl_bands(tax_unit[fpl_band_column])
    eligible = tax_unit[eligibility_column].fillna(False).to_numpy(dtype=bool)
    weights = pd.to_numeric(tax_unit[weight_column], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(weights).all() or (weights < 0.0).any():
        raise ValueError(
            f"ACA FPL fill propensity requires finite non-negative {weight_column!r}."
        )

    has_anchors = anchor_column is not None and anchor_column in tax_unit.columns
    if has_anchors:
        anchored = tax_unit[anchor_column].fillna(False).to_numpy(dtype=bool) & eligible
    else:
        anchored = np.zeros(len(tax_unit), dtype=bool)

    targets_by_state: dict[str, float] = {}
    if isinstance(state_targets, pd.DataFrame) and not state_targets.empty:
        if "state_fips" in state_targets.columns:
            value_col = next(
                (
                    c
                    for c in ("target", "value", "count", "n")
                    if c in state_targets.columns
                ),
                None,
            )
            if value_col is not None:
                norm_targets = state_targets.copy()
                norm_targets["state_fips"] = _normalize_state_fips(
                    norm_targets["state_fips"]
                )
                targets_by_state = (
                    norm_targets.groupby("state_fips")[value_col]
                    .sum()
                    .astype(float)
                    .to_dict()
                )
    elif isinstance(state_targets, Mapping):
        for raw_state, raw_target in state_targets.items():
            targets_by_state[str(raw_state).strip().zfill(2)] = float(raw_target)

    propensity = np.ones(len(tax_unit), dtype=np.float64)
    state_records: dict[str, dict[str, object]] = {}

    for state in sorted(set(states.tolist())):
        in_state = states == state
        in_known = np.isin(bands, US_ACA_FPL_BANDS)
        state_elig_known = in_state & eligible & in_known
        known_weights = weights[state_elig_known]
        max_known_weight = float(known_weights.max()) if known_weights.size > 0 else 0.0
        with np.errstate(over="ignore"):
            total_eligible_raw = (
                float(known_weights.sum()) if known_weights.size > 0 else 0.0
            )
            anchored_eligible_raw = float(weights[state_elig_known & anchored].sum())
            unanchored_eligible_raw = float(weights[state_elig_known & ~anchored].sum())
        if state in states_data:
            cms_shares = states_data[state]["fpl_band_shares_of_known_fpl"]
            share_source = "state_cms_oep_2024"
        else:
            cms_shares = national_shares
            share_source = "national_cms_oep_2024_fallback"

        band_propensities: dict[str, float | None] = {}
        supported_cms_share = 0.0
        anchor_adjusted = False
        if max_known_weight > 0.0:
            # Rescale by the state's maximum known-FPL eligible weight so
            # share ratios remain finite and scale-invariant even for extreme
            # float64 weights (e.g. 1e308 or subnormals).
            total_scaled = float((known_weights / max_known_weight).sum())
            band_masks: dict[str, np.ndarray] = {}
            band_unanchored_masks: dict[str, np.ndarray] = {}
            band_scaled: dict[str, float] = {}
            band_anchored_scaled: dict[str, float] = {}
            band_unanchored_scaled: dict[str, float] = {}
            for band in US_ACA_FPL_BANDS:
                mask = in_state & eligible & (bands == band)
                elig_scaled = (
                    float((weights[mask] / max_known_weight).sum())
                    if mask.any()
                    else 0.0
                )
                if elig_scaled > 0.0:
                    band_masks[band] = mask
                    band_scaled[band] = elig_scaled
                    anc_mask = mask & anchored
                    unanc_mask = mask & ~anchored
                    band_unanchored_masks[band] = unanc_mask
                    band_anchored_scaled[band] = (
                        float((weights[anc_mask] / max_known_weight).sum())
                        if anc_mask.any()
                        else 0.0
                    )
                    band_unanchored_scaled[band] = (
                        float((weights[unanc_mask] / max_known_weight).sum())
                        if unanc_mask.any()
                        else 0.0
                    )

            raw_cms_by_band: dict[str, float] = {}
            for band in band_scaled:
                cms_share = float(cms_shares.get(band, 0.0))
                if not np.isfinite(cms_share) or cms_share < 0.0:
                    raise ValueError(
                        f"CMS share for state {state!r}, band {band!r} must be "
                        f"finite and non-negative, got {cms_share!r}."
                    )
                raw_cms_by_band[band] = cms_share
            supported_cms_share = float(sum(raw_cms_by_band.values()))

            state_target_raw = targets_by_state.get(state)
            total_anchored_scaled = sum(band_anchored_scaled.values())
            total_unanchored_scaled = sum(band_unanchored_scaled.values())
            use_residual = (
                supported_cms_share > 0.0
                and state_target_raw is not None
                and np.isfinite(state_target_raw)
                and state_target_raw > 0.0
                and total_anchored_scaled > 0.0
                and total_unanchored_scaled > 0.0
            )
            residual_by_band: dict[str, float] = {}
            total_residual_scaled = 0.0
            if use_residual:
                with np.errstate(over="ignore", invalid="ignore"):
                    target_scaled = float(state_target_raw) / max_known_weight
                if np.isfinite(target_scaled):
                    for band in band_scaled:
                        if band_unanchored_scaled[band] <= 0.0:
                            continue
                        effective_cms_share = (
                            raw_cms_by_band[band] / supported_cms_share
                        )
                        desired_scaled = target_scaled * effective_cms_share
                        residual_by_band[band] = max(
                            0.0, desired_scaled - band_anchored_scaled[band]
                        )
                    with np.errstate(over="ignore", invalid="ignore"):
                        total_residual_scaled = float(sum(residual_by_band.values()))
                    if (
                        np.isfinite(total_residual_scaled)
                        and total_residual_scaled > 0.0
                    ):
                        anchor_adjusted = True

            for band in US_ACA_FPL_BANDS:
                if band not in band_scaled:
                    band_propensities[band] = None
                    continue
                if supported_cms_share <= 0.0:
                    value = 1.0
                elif anchor_adjusted:
                    if band_unanchored_scaled[band] <= 0.0:
                        value = 1.0
                    else:
                        unanchored_share = (
                            band_unanchored_scaled[band] / total_unanchored_scaled
                        )
                        residual_share = (
                            residual_by_band.get(band, 0.0) / total_residual_scaled
                        )
                        if unanchored_share <= 0.0:
                            raw_prop = (
                                _MAX_POSITIVE_PROPENSITY
                                if residual_share > 0.0
                                else _MIN_POSITIVE_PROPENSITY
                            )
                        else:
                            with np.errstate(
                                over="ignore", divide="ignore", invalid="ignore"
                            ):
                                raw_prop = residual_share / unanchored_share
                        if not np.isfinite(raw_prop):
                            raw_prop = _MAX_POSITIVE_PROPENSITY
                        value = min(
                            max(raw_prop, _MIN_POSITIVE_PROPENSITY),
                            _MAX_POSITIVE_PROPENSITY,
                        )
                else:
                    eligible_share = band_scaled[band] / total_scaled
                    effective_cms_share = raw_cms_by_band[band] / supported_cms_share
                    if eligible_share <= 0.0:
                        raw_prop = (
                            _MAX_POSITIVE_PROPENSITY
                            if effective_cms_share > 0.0
                            else _MIN_POSITIVE_PROPENSITY
                        )
                    else:
                        with np.errstate(
                            over="ignore", divide="ignore", invalid="ignore"
                        ):
                            raw_prop = effective_cms_share / eligible_share
                    if not np.isfinite(raw_prop):
                        raw_prop = _MAX_POSITIVE_PROPENSITY
                    value = min(
                        max(raw_prop, _MIN_POSITIVE_PROPENSITY),
                        _MAX_POSITIVE_PROPENSITY,
                    )
                if anchor_adjusted:
                    propensity[band_unanchored_masks[band]] = value
                else:
                    propensity[band_masks[band]] = value
                band_propensities[band] = value
        else:
            for band in US_ACA_FPL_BANDS:
                band_propensities[band] = None

        with np.errstate(over="ignore"):
            unknown_eligible_raw = float(weights[in_state & eligible & ~in_known].sum())
        state_records[state] = {
            "share_source": share_source,
            "supported_cms_share": supported_cms_share,
            "anchor_adjusted": anchor_adjusted,
            "known_fpl_eligible_weight": (
                total_eligible_raw if np.isfinite(total_eligible_raw) else None
            ),
            "anchored_known_fpl_eligible_weight": (
                anchored_eligible_raw if np.isfinite(anchored_eligible_raw) else None
            ),
            "unanchored_known_fpl_eligible_weight": (
                unanchored_eligible_raw
                if np.isfinite(unanchored_eligible_raw)
                else None
            ),
            "unknown_fpl_eligible_weight": (
                unknown_eligible_raw if np.isfinite(unknown_eligible_raw) else None
            ),
            "band_propensities": band_propensities,
        }

    # Ensure every unit with an unrecognized/unknown band stays neutral 1.0.
    propensity[~np.isin(bands, US_ACA_FPL_BANDS)] = 1.0

    record: dict[str, object] = {
        "source_table": table.get("source", {}).get("table"),
        "source_archive_sha256": table.get("source", {}).get("archive_sha256"),
        "states": state_records,
    }
    return propensity, record


def _fpl_band_summary(
    *,
    bands: np.ndarray,
    eligible: np.ndarray,
    takers: np.ndarray,
    person_weights: np.ndarray,
    assigned_ptc: np.ndarray,
    cms_band_counts: Mapping[str, int] | None,
    cms_band_shares: Mapping[str, float] | None,
) -> dict[str, dict[str, object]]:
    known_mask = np.isin(bands, US_ACA_FPL_BANDS)
    known_takers_total = float(person_weights[takers & known_mask].sum())

    out: dict[str, dict[str, object]] = {}
    for band in (*US_ACA_FPL_BANDS, US_ACA_FPL_UNKNOWN_BAND):
        in_band = bands == band
        elig_people = float(person_weights[in_band & eligible].sum())
        taker_people = float(person_weights[in_band & takers].sum())
        ptc_dollars = float(assigned_ptc[in_band & takers].sum())
        take_up_rate = taker_people / elig_people if elig_people > 0.0 else None
        taker_share = (
            taker_people / known_takers_total
            if band != US_ACA_FPL_UNKNOWN_BAND and known_takers_total > 0.0
            else None
        )
        cms_count = (
            int(cms_band_counts[band])
            if cms_band_counts is not None and band in cms_band_counts
            else None
        )
        cms_share = (
            float(cms_band_shares[band])
            if cms_band_shares is not None and band in cms_band_shares
            else None
        )
        share_gap_pp = (
            round(100.0 * (taker_share - cms_share), 4)
            if taker_share is not None and cms_share is not None
            else None
        )
        out[band] = {
            "eligible_people": elig_people,
            "taker_people": taker_people,
            "take_up_rate": take_up_rate,
            "taker_share_of_known_fpl": taker_share,
            "assigned_aca_ptc": ptc_dollars,
            "cms_oep_consumers": cms_count,
            "cms_oep_share_of_known_fpl": cms_share,
            "share_gap_pp": share_gap_pp,
        }

    # Explicit >400% FPL rollup to surface post-ARPA/IRA expiry exposure (#168/#232).
    above_400 = np.isin(bands, US_ACA_ABOVE_400_FPL_BANDS)
    above_400_elig = float(person_weights[above_400 & eligible].sum())
    above_400_takers = float(person_weights[above_400 & takers].sum())
    above_400_ptc = float(assigned_ptc[above_400 & takers].sum())
    above_400_share = (
        above_400_takers / known_takers_total if known_takers_total > 0.0 else None
    )
    cms_above_400_count = (
        int(sum(cms_band_counts[b] for b in US_ACA_ABOVE_400_FPL_BANDS))
        if cms_band_counts is not None
        and all(b in cms_band_counts for b in US_ACA_ABOVE_400_FPL_BANDS)
        else None
    )
    cms_above_400_share = (
        float(sum(cms_band_shares[b] for b in US_ACA_ABOVE_400_FPL_BANDS))
        if cms_band_shares is not None
        and all(b in cms_band_shares for b in US_ACA_ABOVE_400_FPL_BANDS)
        else None
    )
    out["above_400_fpl"] = {
        "eligible_people": above_400_elig,
        "taker_people": above_400_takers,
        "take_up_rate": (
            above_400_takers / above_400_elig if above_400_elig > 0.0 else None
        ),
        "taker_share_of_known_fpl": above_400_share,
        "assigned_aca_ptc": above_400_ptc,
        "cms_oep_consumers": cms_above_400_count,
        "cms_oep_share_of_known_fpl": cms_above_400_share,
        "share_gap_pp": (
            round(100.0 * (above_400_share - cms_above_400_share), 4)
            if above_400_share is not None and cms_above_400_share is not None
            else None
        ),
    }
    return out


def us_aca_take_up_diagnostics(
    assigned: pd.DataFrame,
    *,
    fpl_bands_table: Mapping[str, Any] | None = None,
    state_targets: pd.DataFrame | None = None,
    weights_basis: str = "pre_calibration_design_weights",
) -> dict[str, object]:
    """Summarize ACA Marketplace take-up composition and FPL-band subsidy depth.

    Consumes a tax-unit-grain table carrying ``state_fips``,
    ``is_aca_ptc_eligible``, ``takes_up_aca_if_eligible``, ``tax_unit_weight``
    (eligible-person weight), ``household_weight`` (tax-unit weight),
    ``assigned_aca_ptc`` (potential PTC per tax unit), and either
    ``aca_fpl_band`` or ``aca_magi_fraction``. Optionally reads
    ``reported_has_subsidized_marketplace_health_coverage_at_interview`` to
    record anchored subsidized Marketplace mass (#74).

    Matching ``_aca_source_tax_unit_table_from_simulation``, only rows with
    ``is_aca_ptc_eligible`` and strictly positive finite ``assigned_aca_ptc``
    are counted in positive-PTC eligibility, take-up, and composition metrics.
    """
    required = [
        "state_fips",
        "is_aca_ptc_eligible",
        "takes_up_aca_if_eligible",
        "tax_unit_weight",
        "household_weight",
        "assigned_aca_ptc",
    ]
    missing = [column for column in required if column not in assigned.columns]
    if missing:
        raise ValueError(
            f"ACA take-up diagnostics require tax_unit column(s): {missing}."
        )

    table = (
        _load_cms_aca_oep_2024_fpl_bands_cached()
        if fpl_bands_table is None
        else fpl_bands_table
    )
    states = _normalize_state_fips(assigned["state_fips"])
    person_weights = (
        pd.to_numeric(assigned["tax_unit_weight"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    unit_weights = (
        pd.to_numeric(assigned["household_weight"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    potential_ptc_per_unit = (
        pd.to_numeric(assigned["assigned_aca_ptc"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    raw_eligible = assigned["is_aca_ptc_eligible"].fillna(False).to_numpy(dtype=bool)
    has_positive_ptc = np.isfinite(potential_ptc_per_unit) & (
        potential_ptc_per_unit > 0.0
    )
    eligible = raw_eligible & has_positive_ptc
    takes_up = assigned["takes_up_aca_if_eligible"].fillna(False).to_numpy(dtype=bool)
    takers = eligible & takes_up
    weighted_ptc = np.where(
        has_positive_ptc, potential_ptc_per_unit * unit_weights, 0.0
    )
    if "aca_fpl_band" in assigned.columns:
        bands = _normalize_fpl_bands(assigned["aca_fpl_band"])
    elif "aca_magi_fraction" in assigned.columns:
        bands = classify_aca_fpl_band(assigned["aca_magi_fraction"])
    else:
        bands = np.full(len(assigned), US_ACA_FPL_UNKNOWN_BAND, dtype=object)

    anchor_col = "reported_has_subsidized_marketplace_health_coverage_at_interview"
    if anchor_col in assigned.columns:
        anchored = assigned[anchor_col].fillna(False).to_numpy(dtype=bool)
    else:
        anchored = np.zeros(len(assigned), dtype=bool)
    anchored_eligible = anchored & eligible

    targets_by_state: dict[str, float] = {}
    if state_targets is not None and not state_targets.empty:
        norm_targets = state_targets.copy()
        norm_targets["state_fips"] = _normalize_state_fips(norm_targets["state_fips"])
        targets_by_state = (
            norm_targets.groupby("state_fips")["target"].sum().astype(float).to_dict()
        )

    cms_states = table.get("states", {})
    cms_national = table.get("national", {})

    state_rows: list[dict[str, object]] = []
    for state in sorted(set(states.tolist()) | set(targets_by_state.keys())):
        mask = states == state
        s_elig = eligible[mask]
        s_takers = takers[mask]
        s_pwt = person_weights[mask]
        s_uwt = unit_weights[mask]
        s_ptc = weighted_ptc[mask]
        s_anc = anchored_eligible[mask]
        s_bands = bands[mask]

        elig_people = float(s_pwt[s_elig].sum())
        taker_people = float(s_pwt[s_takers].sum())
        elig_units = float(s_uwt[s_elig].sum())
        taker_units = float(s_uwt[s_takers].sum())
        cms_state = cms_states.get(state)
        state_rows.append(
            {
                "state_fips": state,
                "target_aptc_people": targets_by_state.get(state),
                "eligible_people": elig_people,
                "taker_people": taker_people,
                "eligible_tax_units": elig_units,
                "taker_tax_units": taker_units,
                "aptc_people_per_taker_tax_unit": (
                    taker_people / taker_units if taker_units > 0.0 else None
                ),
                "anchored_eligible_people": float(s_pwt[s_anc].sum()),
                "anchored_eligible_tax_units": float(s_uwt[s_anc].sum()),
                "potential_aca_ptc_total": float(s_ptc[s_elig].sum()),
                "assigned_aca_ptc_total": float(s_ptc[s_takers].sum()),
                "cms_oep_2024": (
                    {
                        "qhp_consumers": int(cms_state["qhp_consumers"]),
                        "aptc_consumers": int(cms_state["aptc_consumers"]),
                        "csr_consumers": int(cms_state["csr_consumers"]),
                        "annualized_aptc": float(cms_state["annualized_aptc"]),
                    }
                    if cms_state is not None
                    else None
                ),
                "fpl_bands": _fpl_band_summary(
                    bands=s_bands,
                    eligible=s_elig,
                    takers=s_takers,
                    person_weights=s_pwt,
                    assigned_ptc=s_ptc,
                    cms_band_counts=(
                        cms_state["fpl_band_consumers"]
                        if cms_state is not None
                        else None
                    ),
                    cms_band_shares=(
                        cms_state["fpl_band_shares_of_known_fpl"]
                        if cms_state is not None
                        else None
                    ),
                ),
            }
        )

    nat_elig_people = float(person_weights[eligible].sum())
    nat_taker_people = float(person_weights[takers].sum())
    nat_elig_units = float(unit_weights[eligible].sum())
    nat_taker_units = float(unit_weights[takers].sum())
    return {
        "schema_version": 1,
        "classification": "release_diagnostics",
        "issues": ["microcosm#74", "microcosm#168", "microcosm#232"],
        "weights_basis": str(weights_basis),
        "cms_oep_2024_source": copy.deepcopy(table.get("source")),
        "cms_oep_2024_caveats": copy.deepcopy(table.get("caveats", [])),
        "national": {
            "target_aptc_people": (
                float(sum(targets_by_state.values())) if targets_by_state else None
            ),
            "eligible_people": nat_elig_people,
            "taker_people": nat_taker_people,
            "eligible_tax_units": nat_elig_units,
            "taker_tax_units": nat_taker_units,
            "aptc_people_per_taker_tax_unit": (
                nat_taker_people / nat_taker_units if nat_taker_units > 0.0 else None
            ),
            "anchored_eligible_people": float(person_weights[anchored_eligible].sum()),
            "anchored_eligible_tax_units": float(unit_weights[anchored_eligible].sum()),
            "potential_aca_ptc_total": float(weighted_ptc[eligible].sum()),
            "assigned_aca_ptc_total": float(weighted_ptc[takers].sum()),
            "cms_oep_2024": (
                {
                    "qhp_consumers": int(cms_national["qhp_consumers"]),
                    "aptc_consumers": int(cms_national["aptc_consumers"]),
                    "csr_consumers": int(cms_national["csr_consumers"]),
                    "annualized_aptc": float(cms_national["annualized_aptc"]),
                }
                if cms_national
                else None
            ),
            "fpl_bands": _fpl_band_summary(
                bands=bands,
                eligible=eligible,
                takers=takers,
                person_weights=person_weights,
                assigned_ptc=weighted_ptc,
                cms_band_counts=cms_national.get("fpl_band_consumers"),
                cms_band_shares=cms_national.get("fpl_band_shares_of_known_fpl"),
            ),
        },
        "states": state_rows,
    }


def write_us_aca_take_up_diagnostics(
    payload: Mapping[str, object], path: Path | str
) -> Path:
    """Write ACA take-up diagnostics as strict JSON."""
    target = Path(path)
    target.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    return target


_PREPARE_ACA_FPL_FILL_DRAWS_PARAMETER_KEYS = frozenset(
    {
        "output",
        "propensity_output",
        "base_draw",
        "fpl_column",
        "fpl_band_output",
        "eligibility",
        "weight",
        "state_column",
        "anchor_column",
        "targets",
        "fpl_bands_asset",
    }
)


def _aca_domain_clause_mask(
    frame: pd.DataFrame, clause: str, *, label: str
) -> pd.Series:
    clause = clause.strip()
    if clause in frame.columns:
        return frame[clause].fillna(False).astype(bool)
    if ">" in clause:
        column, raw_threshold = [piece.strip() for piece in clause.split(">", 1)]
        if column in frame.columns:
            threshold = float(raw_threshold)
            return pd.to_numeric(frame[column], errors="coerce").fillna(0.0) > threshold
    raise SourceRuntimeError(
        f"{label} domain must be a boolean column, a simple 'column > number' "
        f"expression, or an 'and'-conjunction thereof, got {clause!r}."
    )


def prepare_us_aca_fpl_fill_draws_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext,
) -> pd.DataFrame:
    """Attach CMS 2024 OEP FPL-band propensity-adjusted fill draws (#168/#232).

    Runs inside ``aca_marketplace_inputs`` after person-to-tax-unit anchor
    aggregation so preserved ``NOW_MRKS == 1`` anchors are subtracted from each
    state's CMS 2024 OEP FPL-band targets before computing unanchored fill
    propensities and ``aca_fill_draw = stable_tax_unit_draw / aca_fpl_propensity``.
    """

    from microcosm.build.us_runtime import source_runtime as us_source_runtime

    label = "US ACA FPL fill-draw preparation"
    if operation.kind != "prepare_aca_fpl_fill_draws":
        raise SourceRuntimeError(
            f"{label} received unexpected operation {operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(f"{label} requires a current frame.")
    params = operation.parameters
    us_source_runtime._reject_unexpected_parameters(
        params,
        allowed=_PREPARE_ACA_FPL_FILL_DRAWS_PARAMETER_KEYS,
        label=label,
    )
    output = us_source_runtime._required_string_param(params, "output", label=label)
    propensity_output = us_source_runtime._string_param_with_default(
        params, "propensity_output", default="aca_fpl_propensity", label=label
    )
    base_draw = us_source_runtime._string_param_with_default(
        params, "base_draw", default="stable_tax_unit_draw", label=label
    )
    fpl_column = us_source_runtime._string_param_with_default(
        params, "fpl_column", default="aca_magi_fraction", label=label
    )
    fpl_band_output = us_source_runtime._string_param_with_default(
        params, "fpl_band_output", default="aca_fpl_band", label=label
    )
    eligibility = us_source_runtime._string_param_with_default(
        params, "eligibility", default="is_aca_ptc_eligible", label=label
    )
    weight = us_source_runtime._string_param_with_default(
        params, "weight", default="tax_unit_weight", label=label
    )
    state_column = us_source_runtime._string_param_with_default(
        params, "state_column", default="state_fips", label=label
    )
    anchor_column = params.get("anchor_column")
    if anchor_column is not None and (
        not isinstance(anchor_column, str) or not anchor_column
    ):
        raise SourceRuntimeError(f"{label} anchor_column must be a non-empty string.")
    declared_asset = params.get("fpl_bands_asset")
    if (
        declared_asset is not None
        and declared_asset != CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE
    ):
        raise SourceRuntimeError(
            f"{label} requires fpl_bands_asset={CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE!r}, "
            f"got {declared_asset!r}."
        )

    result = frame.copy(deep=True)
    us_source_runtime._require_columns(
        result, [state_column, eligibility, weight], label=f"{label} frame"
    )
    if fpl_band_output not in result.columns:
        us_source_runtime._require_columns(result, [fpl_column], label=f"{label} frame")
        result[fpl_band_output] = classify_aca_fpl_band(result[fpl_column])

    state_targets: pd.DataFrame | None = None
    raw_targets = params.get("targets")
    if raw_targets is not None:
        target_names = us_source_runtime._required_string_sequence_param(
            params, "targets", label=label
        )
        try:
            _, state_targets = us_source_runtime._first_available_target_table(
                target_names, context, label=label
            )
        except SourceRuntimeError:
            state_targets = None

    try:
        propensity, _ = us_aca_fpl_fill_propensity(
            result,
            state_column=state_column,
            fpl_band_column=fpl_band_output,
            eligibility_column=eligibility,
            weight_column=weight,
            anchor_column=anchor_column if isinstance(anchor_column, str) else None,
            state_targets=state_targets,
        )
    except ValueError as error:
        raise SourceRuntimeError(str(error)) from error

    if base_draw in result.columns:
        base_draws = pd.to_numeric(result[base_draw], errors="coerce")
        if base_draws.isna().any() or not np.isfinite(base_draws.to_numpy()).all():
            raise SourceRuntimeError(
                f"{label} base draw column {base_draw!r} contains null or non-finite values."
            )
        base_draws = base_draws.clip(lower=0.0, upper=1.0)
    else:
        base_draws = us_source_runtime._stable_draws(
            result,
            seed=int(context.config.seed),
            salt="aca:takes_up_aca_if_eligible",
        )
        result[base_draw] = base_draws

    result[propensity_output] = propensity
    result[output] = base_draws.to_numpy(dtype=np.float64) / propensity
    return result


def _anchored_share(anchored: np.ndarray, weights: np.ndarray) -> float:
    """Return the anchored share of a group's weight, by count when it has none.

    The count rule matches ``_weighted_midpoint_ranks``, which ranks a group
    with no weight by count.
    """
    total_w = float(weights.sum())
    if np.isfinite(total_w) and total_w > 0.0:
        return float(weights[anchored].sum()) / total_w
    return float(anchored.mean())


def _safe_below_f32(bound: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """Return the takers' upper draw bound below ``bound`` (p_ref), not below ``floor``.

    The guard is _P_REF_RELATIVE_BOUNDARY_MARGIN of p_ref, capped at a tenth of
    the span above ``floor`` before float32 rounding, and at least one float32
    step.
    """
    bound_f32 = np.asarray(bound, dtype=np.float32)
    floor_f32 = np.asarray(floor, dtype=np.float32)
    span = np.maximum(
        np.float64(0.0),
        bound_f32.astype(np.float64) - floor_f32.astype(np.float64),
    )
    margin = np.minimum(
        _P_REF_RELATIVE_BOUNDARY_MARGIN * bound_f32.astype(np.float64), 0.1 * span
    )
    candidate = (bound_f32.astype(np.float64) - margin).astype(np.float32)
    stepped = np.nextafter(bound_f32, np.float32(0.0))
    out = np.where(candidate < bound_f32, candidate, stepped)
    return np.maximum(out, floor_f32)


def _safe_above_f32(bound: np.ndarray) -> np.ndarray:
    """Return the non-takers' lower draw bound above ``bound`` (p_ref).

    The guard is _P_REF_RELATIVE_BOUNDARY_MARGIN of 1 - p_ref, capped at a tenth
    of the span below the largest float32 under one before float32 rounding,
    and at least one float32 step.
    """
    bound_f32 = np.asarray(bound, dtype=np.float32)
    span = np.maximum(
        np.float64(0.0),
        _FLOAT32_BELOW_ONE - bound_f32.astype(np.float64),
    )
    margin = np.minimum(
        _P_REF_RELATIVE_BOUNDARY_MARGIN * (1.0 - bound_f32.astype(np.float64)),
        0.1 * span,
    )
    candidate = (bound_f32.astype(np.float64) + margin).astype(np.float32)
    stepped = np.nextafter(bound_f32, np.float32(1.0))
    out = np.where(candidate > bound_f32, candidate, stepped)
    return np.minimum(out, np.float32(_FLOAT32_BELOW_ONE))


def _weighted_midpoint_ranks(
    indices: np.ndarray,
    primary_key: np.ndarray,
    secondary_key: np.ndarray,
    tie_key: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Return weighted midpoint CDF ranks in ``(0, 1)`` for ``indices``."""
    count = len(indices)
    if count == 0:
        return np.empty(0, dtype=np.float64)
    order = np.lexsort((tie_key[indices], secondary_key[indices], primary_key[indices]))
    w_sorted = weights[indices[order]]
    total_w = float(w_sorted.sum())
    if np.isfinite(total_w) and total_w > 0.0:
        cum_w = np.cumsum(w_sorted)
        sorted_ranks = (cum_w - 0.5 * w_sorted) / total_w
    else:
        sorted_ranks = (np.arange(count, dtype=np.float64) + 0.5) / float(count)
    sorted_ranks = np.clip(sorted_ranks, 0.0, 1.0)
    ranks = np.empty(count, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def _finite_float_array(
    frame: pd.DataFrame, column: str, *, allow_negative: bool = True
) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(
            f"ACA price-response input {column!r} contains null or non-finite values."
        )
    if not allow_negative and (values < 0.0).any():
        raise ValueError(
            f"ACA price-response input {column!r} contains negative values."
        )
    return values


def us_aca_full_price_stay_rate(
    bands: np.ndarray,
    full_share: np.ndarray,
    s_ref: np.ndarray,
    f_ref: np.ndarray,
) -> np.ndarray:
    """Return each unit's share that stays at full price once its credit is gone.

    ``bands`` holds 2024 FPL-band labels (:data:`US_ACA_FPL_BANDS` or
    ``unknown``), ``full_share`` the full benchmark premium as a share of MAGI
    (of the poverty line where that is higher), at most 1, and ``s_ref`` and
    ``f_ref`` the 2024 net premium share and co-share.

    - Above 500% and at 400% to 500% of the poverty line, the rates worked out
      from CMS and Treasury counts (:data:`FULL_PRICE_STAY_RATE_GT_500`,
      :data:`FULL_PRICE_STAY_RATE_400_500`).
    - Under 300%, or where the band is unknown, the engine's price response to
      losing the whole credit: the net premium share rises to ``full_share``,
      the co-share to 1, and a zero-dollar premium becomes a positive one.
    - At 300% to 400%, the larger of the 400% to 500% rate and that price
      response. This is inferred, not worked out from counts: a family there
      that loses a little mostly stays, and one that loses a lot has usually
      crossed 400%, where the 0.52 comes from.
    """
    bands = np.asarray(bands, dtype=object)
    full_share = np.asarray(full_share, dtype=np.float64)
    s_ref = np.asarray(s_ref, dtype=np.float64)
    f_ref = np.asarray(f_ref, dtype=np.float64)
    dq = (
        PRICE_RESPONSE_NET_PREMIUM_SHARE * (full_share - s_ref)
        + PRICE_RESPONSE_COSHARE * (1.0 - f_ref)
        + PRICE_RESPONSE_ZERO_PREMIUM * (s_ref <= _ZERO_PREMIUM_SHARE)
    )
    price_response = np.exp(-dq)
    rate = np.where(
        bands == "300_400",
        # INFERRED, not worked out from counts (see above).
        np.maximum(FULL_PRICE_STAY_RATE_400_500, price_response),
        price_response,
    )
    rate = np.where(bands == "400_500", FULL_PRICE_STAY_RATE_400_500, rate)
    return np.where(bands == "gt_500", FULL_PRICE_STAY_RATE_GT_500, rate)


def us_aca_full_price_stayers(tax_unit: pd.DataFrame) -> np.ndarray:
    """Return which tax units hold the full-price yes on top of a 2024 credit.

    These are the units :func:`derive_us_aca_price_response_inputs` gave the
    yes to because their stay rate covers them (microcosm#2373), found again on
    a finished tax-unit table. A unit without a 2024 credit has a reference
    co-share of exactly 1, and a draw below 0 means that the unit has no draw,
    so neither is ever a stayer. That leaves out one case that no build has: a
    local-area unit with a stored take-up flag gets no draw, so its yes isn't
    found here.
    """
    columns = (
        "takes_up_unsubsidized_aca_marketplace",
        "aca_take_up_draw",
        "aca_take_up_reference_coshare",
    )
    missing = [column for column in columns if column not in tax_unit.columns]
    if missing:
        raise ValueError(
            f"ACA full-price stayers require tax_unit column(s): {missing}."
        )
    yes, draw, coshare = (tax_unit[column] for column in columns)
    return (
        yes.fillna(False).to_numpy(dtype=bool)
        & (pd.to_numeric(draw, errors="coerce").to_numpy(dtype=np.float64) >= 0.0)
        & (pd.to_numeric(coshare, errors="coerce").to_numpy(dtype=np.float64) < 1.0)
    )


def derive_us_aca_price_response_inputs(
    tax_unit: pd.DataFrame,
    *,
    on_domain_column: str = "is_aca_ptc_eligible",
    takes_up_subsidized_column: str = "takes_up_aca_if_eligible",
    takes_up_unsubsidized_column: str = "takes_up_unsubsidized_aca_marketplace",
    subsidized_anchor_column: str = (
        "reported_has_subsidized_marketplace_health_coverage_at_interview"
    ),
    unsubsidized_anchor_column: str = (
        "reported_has_unsubsidized_marketplace_health_coverage_at_interview"
    ),
    state_column: str = "state_fips",
    fpl_band_column: str = "aca_fpl_band",
    weight_column: str = "tax_unit_weight",
    unsubsidized_weight_column: str = "aca_unsubsidized_person_weight",
    base_draw_column: str = "stable_tax_unit_draw",
    fill_draw_column: str = "aca_fill_draw",
    slcsp_column: str = "aca_ptc_slcsp",
    ptc_column: str = "assigned_aca_ptc",
    magi_column: str = "aca_magi",
    fpg_column: str = "aca_fpg",
    off_domain_base_rate: float = OFF_DOMAIN_BASE_RATE,
    off_domain_lt_100_base_rate: float = OFF_DOMAIN_LT_100_BASE_RATE,
    min_cell_rows: int = MIN_CELL_ROWS_FOR_STATE_BAND_RATE,
) -> pd.DataFrame:
    """Enforce take-up monotonicity, emit Option E1 columns, add full-price stayers.

    Enforces ``takes_up_aca_if_eligible |= takes_up_unsubsidized_aca_marketplace``
    (preserving on-domain 2024 APTC rows bit-for-bit, because in the input no
    unsubsidized buyer is ``on_domain``: such a row is refused) and writes the
    four ``float32`` Option E1 tax-unit inputs consumed by
    ``policyengine_us.variables.gov.aca.effective_takes_up_aca``:

    - ``aca_take_up_draw`` in ``[0, 1)``
    - ``aca_take_up_reference_probability`` in ``[0, 1]``
    - ``aca_take_up_reference_net_premium_share`` in ``[0, 1]``
    - ``aca_take_up_reference_coshare`` in ``[0, 1]``

    Last, it sets ``takes_up_unsubsidized_aca_marketplace`` for the full-price
    stayers (microcosm#2373). In a year without a credit or a state subsidy the
    engine keeps a unit in the Marketplace only where this input is True, so
    without it every unit that loses its credit after 2024 leaves. A credit
    taker stays if its place in the queue of takers, ``aca_take_up_draw`` as a
    share of its reference probability, is below its stay rate
    (:func:`us_aca_full_price_stay_rate`). So in the output the yes and
    ``on_domain`` do overlap: the yes covers the input's buyers without a
    credit, unchanged, and these takers with one
    (:func:`us_aca_full_price_stayers`). Nothing else this function writes
    reads the stayers' yes, and no random number is drawn for it.
    """
    if not (0.0 < off_domain_base_rate < 1.0):
        raise ValueError(
            "off_domain_base_rate must lie strictly in (0, 1), got "
            f"{off_domain_base_rate!r}."
        )
    if not (0.0 < off_domain_lt_100_base_rate < 1.0):
        raise ValueError(
            "off_domain_lt_100_base_rate must lie strictly in (0, 1), got "
            f"{off_domain_lt_100_base_rate!r}."
        )
    if min_cell_rows < 1:
        raise ValueError(f"min_cell_rows must be >= 1, got {min_cell_rows!r}.")

    required = [
        on_domain_column,
        takes_up_subsidized_column,
        takes_up_unsubsidized_column,
        state_column,
        fpl_band_column,
        weight_column,
        base_draw_column,
        fill_draw_column,
        slcsp_column,
        ptc_column,
        magi_column,
        fpg_column,
    ]
    missing = [column for column in required if column not in tax_unit.columns]
    if missing:
        raise ValueError(
            f"ACA price-response derivation requires tax_unit column(s): {missing}."
        )

    n = len(tax_unit)
    result = tax_unit.copy(deep=True)
    if n == 0:
        result[takes_up_subsidized_column] = np.empty(0, dtype=bool)
        result[takes_up_unsubsidized_column] = np.empty(0, dtype=bool)
        for col in US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS:
            result[col] = np.empty(0, dtype=np.float32)
        return result

    states = _normalize_state_fips(result[state_column])
    bands = _normalize_fpl_bands(result[fpl_band_column])
    on_domain = result[on_domain_column].fillna(False).to_numpy(dtype=bool)
    takes_up_sub = result[takes_up_subsidized_column].fillna(False).to_numpy(dtype=bool)
    takes_up_unsub = (
        result[takes_up_unsubsidized_column].fillna(False).to_numpy(dtype=bool)
    )
    # This guards the input. The full-price stay rule at the end of this
    # function is what gives a unit with a credit a yes.
    if (on_domain & takes_up_unsub).any():
        raise ValueError(
            "takes_up_unsubsidized_aca_marketplace must be False on positive-PTC "
            "on-domain tax units in the input, before the full-price stay rule "
            "runs, so 2024 APTC take-up remains invariant."
        )
    if (~on_domain & takes_up_sub).any():
        raise ValueError(
            "takes_up_aca_if_eligible must be False on off-domain $0-PTC tax "
            "units before unsubsidized monotonicity is applied."
        )

    if subsidized_anchor_column in result.columns:
        anchored_sub = (
            result[subsidized_anchor_column].fillna(False).to_numpy(dtype=bool)
        )
    else:
        anchored_sub = np.zeros(n, dtype=bool)
    if unsubsidized_anchor_column in result.columns:
        anchored_unsub = (
            result[unsubsidized_anchor_column].fillna(False).to_numpy(dtype=bool)
        )
    else:
        anchored_unsub = np.zeros(n, dtype=bool)

    weights = _finite_float_array(result, weight_column, allow_negative=False)
    if unsubsidized_weight_column in result.columns:
        unsub_weights = _finite_float_array(
            result, unsubsidized_weight_column, allow_negative=False
        )
    else:
        unsub_weights = weights
    u_base = np.clip(
        _finite_float_array(result, base_draw_column, allow_negative=False),
        0.0,
        1.0,
    )
    fill_draw = _finite_float_array(result, fill_draw_column, allow_negative=False)
    slcsp_raw = _finite_float_array(result, slcsp_column, allow_negative=True)
    ptc_raw = _finite_float_array(result, ptc_column, allow_negative=True)
    magi_raw = _finite_float_array(result, magi_column, allow_negative=True)
    fpg_raw = _finite_float_array(result, fpg_column, allow_negative=True)

    if "tax_unit_id" in result.columns:
        tie_key = (
            pd.to_numeric(result["tax_unit_id"], errors="coerce").fillna(0).to_numpy()
        )
    else:
        tie_key = np.arange(n, dtype=np.int64)

    # Exact float32 reference net Silver premium share and co-share matching
    # policyengine_us.variables.gov.aca.effective_takes_up_aca.
    slcsp_f32 = np.maximum(np.float32(0.0), slcsp_raw.astype(np.float32))
    ptc_f32 = np.maximum(np.float32(0.0), ptc_raw.astype(np.float32))
    net_prem_f32 = np.maximum(np.float32(0.0), slcsp_f32 - ptc_f32)
    magi_f32 = magi_raw.astype(np.float32)
    fpg_f32 = fpg_raw.astype(np.float32)
    magi_floor_f32 = np.maximum(magi_f32, np.maximum(fpg_f32, np.float32(1.0)))
    s_ref = np.clip(
        net_prem_f32 / magi_floor_f32,
        np.float32(0.0),
        np.float32(1.0),
    ).astype(np.float32)

    raw_f = np.divide(
        net_prem_f32,
        slcsp_f32,
        out=np.where(ptc_f32 > 0.0, 0.0, 1.0),
        where=(slcsp_f32 > 0.0) & np.isfinite(slcsp_f32),
    )
    f_ref = np.clip(raw_f, 0.0, 1.0).astype(np.float32)

    # Monotonicity: unsubsidized Marketplace buyers also carry subsidized
    # take-up = True so enrolls_in_aca_marketplace activates cleanly. This reads
    # the input's yes, never the stayers': they take the credit up already.
    final_takes_up = takes_up_sub | takes_up_unsub

    # Reference take-up probability p_ref.
    p_ref = np.where(
        bands == "lt_100",
        float(off_domain_lt_100_base_rate),
        float(off_domain_base_rate),
    ).astype(np.float64)

    on_idx = np.flatnonzero(on_domain)
    if on_idx.size > 0:
        nat_total_w = float(weights[on_idx].sum())
        if nat_total_w > 0.0:
            nat_overall = (
                float(weights[on_idx][takes_up_sub[on_idx]].sum()) / nat_total_w
            )
        else:
            nat_overall = float(takes_up_sub[on_idx].mean())

        nat_band_rate: dict[str, float] = {}
        for band in (*US_ACA_FPL_BANDS, US_ACA_FPL_UNKNOWN_BAND):
            b_idx = on_idx[bands[on_idx] == band]
            if b_idx.size == 0:
                continue
            b_w = float(weights[b_idx].sum())
            if b_w > 0.0:
                nat_band_rate[band] = (
                    float(weights[b_idx][takes_up_sub[b_idx]].sum()) / b_w
                )
            else:
                nat_band_rate[band] = float(takes_up_sub[b_idx].mean())

        on_cells = pd.DataFrame(
            {"state": states[on_idx], "band": bands[on_idx]},
            index=on_idx,
        )
        for (_state, band), group_pos in on_cells.groupby(
            ["state", "band"], sort=False
        ).indices.items():
            cell_idx = on_idx[group_pos]
            if cell_idx.size >= min_cell_rows:
                cell_w = float(weights[cell_idx].sum())
                if cell_w > 0.0:
                    rate = (
                        float(weights[cell_idx][takes_up_sub[cell_idx]].sum()) / cell_w
                    )
                else:
                    rate = nat_band_rate.get(str(band), nat_overall)
            else:
                rate = nat_band_rate.get(str(band), nat_overall)
            p_ref[cell_idx] = rate

    p_ref = np.clip(p_ref, 0.0, 1.0)
    # Feasibility clamp guarantees strictly separated float32 intervals so
    # (draw < p_ref) == takes_up_aca_if_eligible holds on 100% of tax units.
    p_ref = np.where(
        final_takes_up, np.maximum(p_ref, _MIN_FEASIBLE_TAKER_P_REF), p_ref
    )
    p_ref = np.where(
        ~final_takes_up, np.minimum(p_ref, _MAX_FEASIBLE_NONTAKER_P_REF), p_ref
    )
    p_ref_f32 = p_ref.astype(np.float32)

    draw = np.full(n, np.nan, dtype=np.float32)

    # Each group's anchored takers get [0, a * p_ref) and its other takers
    # [a * p_ref, p_ref), where a is the anchored share of the group's taker
    # weight. A group is a (state, band) cell on the domain and all the
    # unsubsidized buyers off it, as the ranks below are. Within a group,
    # draw / p_ref then spreads evenly over [0, 1) by taker weight, whatever a
    # is. effective_takes_up_aca drops a taker with
    # aca_ptc_before_filing_gate > 0 when dq >= 0 and
    # draw >= p_ref * exp(-dq). So when every taker in a group has a positive
    # credit and the same dq >= 0, close to a share 1 - exp(-dq) of the group's
    # taker weight exits, as the constant semi-elasticity it documents
    # requires. A fixed split at 0.5 * p_ref gave 2 * (1 - a) * (1 - exp(-dq))
    # for dq up to ln 2.
    # The split stays below p_ref so that zero-weight unanchored takers still
    # draw below it.
    anchored_share = np.zeros(n, dtype=np.float64)
    on_taker_idx = np.flatnonzero(on_domain & takes_up_sub)
    if on_taker_idx.size > 0:
        taker_cells = pd.DataFrame(
            {"state": states[on_taker_idx], "band": bands[on_taker_idx]},
            index=on_taker_idx,
        )
        for _, group_pos in taker_cells.groupby(
            ["state", "band"], sort=False
        ).indices.items():
            idx = on_taker_idx[group_pos]
            anchored_share[idx] = _anchored_share(anchored_sub[idx], weights[idx])
    off_taker_idx = np.flatnonzero(~on_domain & takes_up_unsub)
    if off_taker_idx.size > 0:
        anchored_share[off_taker_idx] = _anchored_share(
            anchored_unsub[off_taker_idx], unsub_weights[off_taker_idx]
        )
    split = np.minimum(
        (anchored_share.astype(np.float32) * p_ref_f32).astype(np.float32),
        np.nextafter(p_ref_f32, np.float32(0.0)),
    )

    # 1. Anchored on-domain takers -> [0, a * p_ref)
    anc_on_mask = on_domain & takes_up_sub & anchored_sub
    anc_on_idx = np.flatnonzero(anc_on_mask)
    if anc_on_idx.size > 0:
        anc_cells = pd.DataFrame(
            {"state": states[anc_on_idx], "band": bands[anc_on_idx]},
            index=anc_on_idx,
        )
        for _, group_pos in anc_cells.groupby(
            ["state", "band"], sort=False
        ).indices.items():
            idx = anc_on_idx[group_pos]
            ranks = _weighted_midpoint_ranks(idx, u_base, fill_draw, tie_key, weights)
            hi = np.nextafter(split[idx], np.float32(0.0))
            draw[idx] = np.clip(
                (ranks * hi.astype(np.float64)).astype(np.float32),
                np.float32(0.0),
                hi,
            )

    # 2. Unanchored on-domain takers -> [a * p_ref, p_ref) in aca_fill_draw rank order
    unanc_on_mask = on_domain & takes_up_sub & ~anchored_sub
    unanc_on_idx = np.flatnonzero(unanc_on_mask)
    if unanc_on_idx.size > 0:
        unanc_cells = pd.DataFrame(
            {"state": states[unanc_on_idx], "band": bands[unanc_on_idx]},
            index=unanc_on_idx,
        )
        for _, group_pos in unanc_cells.groupby(
            ["state", "band"], sort=False
        ).indices.items():
            idx = unanc_on_idx[group_pos]
            ranks = _weighted_midpoint_ranks(idx, fill_draw, u_base, tie_key, weights)
            lo = split[idx]
            hi = _safe_below_f32(p_ref_f32[idx], lo)
            vals = (
                lo.astype(np.float64)
                + ranks * (hi.astype(np.float64) - lo.astype(np.float64))
            ).astype(np.float32)
            draw[idx] = np.clip(vals, lo, hi)

    # 3. Off-domain unsubsidized buyers -> [0, p_ref)
    #    NOW_MRKUN == 1 anchored buyers sit in [0, a * p_ref), unanchored
    #    unsubsidized buyers sit in [a * p_ref, p_ref).
    unsub_anc_idx = np.flatnonzero(~on_domain & takes_up_unsub & anchored_unsub)
    if unsub_anc_idx.size > 0:
        ranks = _weighted_midpoint_ranks(
            unsub_anc_idx, u_base, fill_draw, tie_key, unsub_weights
        )
        hi = np.nextafter(split[unsub_anc_idx], np.float32(0.0))
        draw[unsub_anc_idx] = np.clip(
            (ranks * hi.astype(np.float64)).astype(np.float32),
            np.float32(0.0),
            hi,
        )

    unsub_unanc_idx = np.flatnonzero(~on_domain & takes_up_unsub & ~anchored_unsub)
    if unsub_unanc_idx.size > 0:
        ranks = _weighted_midpoint_ranks(
            unsub_unanc_idx, u_base, fill_draw, tie_key, unsub_weights
        )
        lo = split[unsub_unanc_idx]
        hi = _safe_below_f32(p_ref_f32[unsub_unanc_idx], lo)
        vals = (
            lo.astype(np.float64)
            + ranks * (hi.astype(np.float64) - lo.astype(np.float64))
        ).astype(np.float32)
        draw[unsub_unanc_idx] = np.clip(vals, lo, hi)

    # 4. Non-takers (both on-domain non-takers and off-domain non-buyers) -> [p_ref, 1)
    nontaker_idx = np.flatnonzero(~final_takes_up)
    if nontaker_idx.size > 0:
        lo = _safe_above_f32(p_ref_f32[nontaker_idx])
        hi = np.full(
            nontaker_idx.size, np.float32(_FLOAT32_BELOW_ONE), dtype=np.float32
        )
        vals = (
            lo.astype(np.float64)
            + u_base[nontaker_idx] * (hi.astype(np.float64) - lo.astype(np.float64))
        ).astype(np.float32)
        draw[nontaker_idx] = np.clip(vals, lo, hi)

    if not (
        np.isfinite(draw).all()
        and (draw >= np.float32(0.0)).all()
        and (draw < np.float32(1.0)).all()
    ):
        raise RuntimeError(
            "ACA price-response draw generation produced out-of-range values."
        )
    if not np.array_equal(draw < p_ref_f32, final_takes_up):
        raise RuntimeError(
            "ACA price-response draw failed float32 baseline identity check: "
            "(aca_take_up_draw < aca_take_up_reference_probability) != "
            "takes_up_aca_if_eligible."
        )
    if np.any(draw == p_ref_f32):
        raise RuntimeError(
            "ACA price-response draw encountered a float32 boundary tie at p_ref."
        )

    # Full-price stayers (microcosm#2373). Only units that take a 2024 credit
    # can stay, so takes_up_sub keeps out every unit that refused one. The draw
    # is the one the engine compares with p_ref * exp(-dq) when a credit
    # shrinks, so both rules keep the front of one queue, and a small cut doesn't
    # remove a unit that this rule keeps. A large cut that leaves some credit
    # can (see the limits above the rates).
    full_share = np.clip(
        slcsp_f32 / magi_floor_f32, np.float32(0.0), np.float32(1.0)
    ).astype(np.float32)
    stay_rate = us_aca_full_price_stay_rate(bands, full_share, s_ref, f_ref)
    stays = (
        on_domain
        & takes_up_sub
        & (f_ref < np.float32(1.0))
        & (draw < p_ref_f32 * stay_rate.astype(np.float32))
    )

    result[takes_up_subsidized_column] = final_takes_up
    result[takes_up_unsubsidized_column] = takes_up_unsub | stays
    result["aca_take_up_draw"] = draw
    result["aca_take_up_reference_probability"] = p_ref_f32
    result["aca_take_up_reference_net_premium_share"] = s_ref
    result["aca_take_up_reference_coshare"] = f_ref
    return result


_DERIVE_ACA_PRICE_RESPONSE_PARAMETER_KEYS = frozenset(
    {
        "on_domain",
        "takes_up_subsidized",
        "takes_up_unsubsidized",
        "subsidized_anchor",
        "unsubsidized_anchor",
        "state_column",
        "fpl_band_column",
        "weight",
        "unsubsidized_weight",
        "base_draw",
        "fill_draw",
        "slcsp",
        "ptc",
        "magi",
        "fpg",
        "off_domain_base_rate",
        "off_domain_lt_100_base_rate",
        "min_cell_rows",
    }
)


def derive_us_aca_price_response_inputs_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    _context: SourceRuntimeContext,
) -> pd.DataFrame:
    """Manifest operation wrapper for :func:`derive_us_aca_price_response_inputs`."""
    from microcosm.build.us_runtime import source_runtime as us_source_runtime

    label = "US ACA price-response input derivation"
    if operation.kind != "derive_aca_price_response_inputs":
        raise SourceRuntimeError(
            f"{label} received unexpected operation {operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(f"{label} requires a current frame.")
    params = operation.parameters
    us_source_runtime._reject_unexpected_parameters(
        params,
        allowed=_DERIVE_ACA_PRICE_RESPONSE_PARAMETER_KEYS,
        label=label,
    )
    kwargs: dict[str, Any] = {
        "on_domain_column": us_source_runtime._string_param_with_default(
            params, "on_domain", default="is_aca_ptc_eligible", label=label
        ),
        "takes_up_subsidized_column": us_source_runtime._string_param_with_default(
            params,
            "takes_up_subsidized",
            default="takes_up_aca_if_eligible",
            label=label,
        ),
        "takes_up_unsubsidized_column": us_source_runtime._string_param_with_default(
            params,
            "takes_up_unsubsidized",
            default="takes_up_unsubsidized_aca_marketplace",
            label=label,
        ),
        "subsidized_anchor_column": us_source_runtime._string_param_with_default(
            params,
            "subsidized_anchor",
            default="reported_has_subsidized_marketplace_health_coverage_at_interview",
            label=label,
        ),
        "unsubsidized_anchor_column": us_source_runtime._string_param_with_default(
            params,
            "unsubsidized_anchor",
            default="reported_has_unsubsidized_marketplace_health_coverage_at_interview",
            label=label,
        ),
        "state_column": us_source_runtime._string_param_with_default(
            params, "state_column", default="state_fips", label=label
        ),
        "fpl_band_column": us_source_runtime._string_param_with_default(
            params, "fpl_band_column", default="aca_fpl_band", label=label
        ),
        "weight_column": us_source_runtime._string_param_with_default(
            params, "weight", default="tax_unit_weight", label=label
        ),
        "unsubsidized_weight_column": us_source_runtime._string_param_with_default(
            params,
            "unsubsidized_weight",
            default="aca_unsubsidized_person_weight",
            label=label,
        ),
        "base_draw_column": us_source_runtime._string_param_with_default(
            params, "base_draw", default="stable_tax_unit_draw", label=label
        ),
        "fill_draw_column": us_source_runtime._string_param_with_default(
            params, "fill_draw", default="aca_fill_draw", label=label
        ),
        "slcsp_column": us_source_runtime._string_param_with_default(
            params, "slcsp", default="aca_ptc_slcsp", label=label
        ),
        "ptc_column": us_source_runtime._string_param_with_default(
            params, "ptc", default="assigned_aca_ptc", label=label
        ),
        "magi_column": us_source_runtime._string_param_with_default(
            params, "magi", default="aca_magi", label=label
        ),
        "fpg_column": us_source_runtime._string_param_with_default(
            params, "fpg", default="aca_fpg", label=label
        ),
    }
    if "off_domain_base_rate" in params:
        kwargs["off_domain_base_rate"] = float(params["off_domain_base_rate"])
    if "off_domain_lt_100_base_rate" in params:
        kwargs["off_domain_lt_100_base_rate"] = float(
            params["off_domain_lt_100_base_rate"]
        )
    if "min_cell_rows" in params:
        kwargs["min_cell_rows"] = int(params["min_cell_rows"])

    try:
        return derive_us_aca_price_response_inputs(frame, **kwargs)
    except ValueError as error:
        raise SourceRuntimeError(str(error)) from error


def _assign_us_aca_binary_from_rate_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext,
) -> pd.DataFrame:
    from microcosm.build.us_runtime import source_runtime as us_source_runtime

    params = dict(operation.parameters)
    require_draw = bool(params.pop("require_draw", False))
    draw_column = params.get("draw", "stable_tax_unit_draw")
    if require_draw and (
        frame is None
        or not isinstance(draw_column, str)
        or draw_column not in frame.columns
    ):
        raise SourceRuntimeError(
            "US binary rate assignment requires precomputed draw column "
            f"{draw_column!r} (require_draw=true)."
        )
    delegated = replace(operation, parameters=params)
    return us_source_runtime.assign_us_binary_from_rate_from_manifest(
        frame, delegated, context
    )


def _calibrate_us_aca_binary_assignment_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext,
) -> pd.DataFrame:
    from microcosm.build.us_runtime import source_runtime as us_source_runtime

    params = dict(operation.parameters)
    require_draw = bool(params.pop("require_draw", False))
    targets_asset = params.pop("targets_asset", None)
    draw_column = params.get("draw", "stable_tax_unit_draw")
    if require_draw and (
        frame is None
        or not isinstance(draw_column, str)
        or draw_column not in frame.columns
    ):
        raise SourceRuntimeError(
            "US binary assignment calibration requires precomputed draw column "
            f"{draw_column!r} (require_draw=true)."
        )
    # The unsubsidized counts are required like the APTC counts: a caller that
    # runs the stage on part of the rows passes the counts left for those rows,
    # and the national tool passes the full counts
    # (_with_aca_marketplace_source_outputs).
    if (
        targets_asset is not None
        and targets_asset != CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE
    ):
        raise SourceRuntimeError(
            "US binary assignment calibration requires targets_asset="
            f"{CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE!r}, got {targets_asset!r}."
        )

    working = frame
    temp_domain_col: str | None = None
    domain = params.get("domain")
    if isinstance(domain, str) and " and " in domain:
        if working is None:
            raise SourceRuntimeError(
                "US binary assignment calibration requires a current frame."
            )
        mask = pd.Series(True, index=working.index)
        for clause in domain.split(" and "):
            mask &= _aca_domain_clause_mask(
                working, clause, label="US binary assignment calibration"
            )
        temp_domain_col = "__aca_domain_mask__"
        while temp_domain_col in working.columns:
            temp_domain_col += "_"
        working = working.copy(deep=False)
        working[temp_domain_col] = mask.to_numpy(dtype=bool)
        params["domain"] = temp_domain_col

    delegated = replace(operation, parameters=params)
    result = us_source_runtime.calibrate_us_binary_assignment_from_manifest(
        working, delegated, context
    )
    if temp_domain_col is not None and temp_domain_col in result.columns:
        result = result.drop(columns=[temp_domain_col])
    return result


def _compute_us_aca_ratio_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext,
) -> pd.DataFrame:
    from microcosm.build.us_runtime import source_runtime as us_source_runtime

    params = dict(operation.parameters)
    working = frame
    temp_where_col: str | None = None
    where = params.get("where")
    if isinstance(where, str) and " and " in where:
        if working is None:
            raise SourceRuntimeError("US ratio computation requires a current frame.")
        mask = pd.Series(True, index=working.index)
        for clause in where.split(" and "):
            mask &= _aca_domain_clause_mask(
                working, clause, label="US ratio computation"
            )
        temp_where_col = "__aca_ratio_where__"
        while temp_where_col in working.columns:
            temp_where_col += "_"
        working = working.copy(deep=False)
        working[temp_where_col] = mask.to_numpy(dtype=bool)
        params["where"] = temp_where_col

    delegated = replace(operation, parameters=params)
    result = us_source_runtime.compute_us_ratio_from_manifest(
        working, delegated, context
    )
    if temp_where_col is not None and temp_where_col in result.columns:
        result = result.drop(columns=[temp_where_col])
    return result


def us_aca_source_operation_handlers() -> Mapping[str, SourceOperationHandler]:
    """Return ``legacy-v1.1`` operation handlers for ``aca_marketplace_inputs``.

    Extends the frozen ``legacy-v1`` :func:`us_source_operation_handlers` with
    ``prepare_aca_fpl_fill_draws``, ``derive_aca_price_response_inputs``, strict
    ``require_draw`` enforcement, a required caller-supplied
    ``cms_aca_unsubsidized_consumers_by_state`` table, and conjunction-domain
    ratio/Bronze calibration without mutating the ``legacy-v1`` kernel module
    bytes.
    """

    from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers

    return {
        **us_source_operation_handlers(),
        "prepare_aca_fpl_fill_draws": prepare_us_aca_fpl_fill_draws_from_manifest,
        "derive_aca_price_response_inputs": (
            derive_us_aca_price_response_inputs_from_manifest
        ),
        "assign_binary_from_rate": _assign_us_aca_binary_from_rate_from_manifest,
        "calibrate_binary_assignment": _calibrate_us_aca_binary_assignment_from_manifest,
        "compute_ratio": _compute_us_aca_ratio_from_manifest,
    }
