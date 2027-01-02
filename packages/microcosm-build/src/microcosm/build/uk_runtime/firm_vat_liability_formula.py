"""UK firm VAT liability formula that the tier 2 steps' saved test builds use.

A test double: not UK VAT law, and no build uses it by default. It was first
written for tier 2 step 2, the VAT purchase and sales mix
(PolicyEngine/microcosm#1916). That step failed its pre-registered conditions
and is not in this code. This formula, its recovery share and one constant are
kept word for word, because the saved test builds of steps T3, T4a and T5-ph
used it and their tables depend on it to the last digit. The rules double that
calls it is not in this code.

Where every sale is standard-rated and nothing is exempt, as in all those
builds, it is the paper's ``0.20 * (turnover - input costs)`` up to rounding.

**Recovery** mirrors policyengine-uk's partial exemption: the recoverable
share is ``taxable / (taxable + exempt)`` with taxable = standard + reduced
+ zero, rounded up to whole percent (to four decimals when monthly input VAT
is above £400,000), 1 with no supplies, clipped to [0, 1]. De minimis and the
flat rate scheme are not applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime import firm_vat_composition as _vc

__all__ = ["uk_firm_vat_mix_liability", "uk_firm_vat_recovery_share"]

#: Monthly input VAT above which pe-uk rounds the recovery share to four
#: decimals instead of whole percent.
_FINE_ROUNDING_MONTHLY_INPUT_VAT = 400_000.0


def uk_firm_vat_recovery_share(
    taxable: np.ndarray, exempt: np.ndarray, input_vat: np.ndarray
) -> np.ndarray:
    """policyengine-uk's partial exemption recovery share, per firm."""

    taxable = np.asarray(taxable, dtype=np.float64)
    exempt = np.asarray(exempt, dtype=np.float64)
    input_vat = np.asarray(input_vat, dtype=np.float64)
    total = taxable + exempt
    raw = np.divide(taxable, total, out=np.ones_like(total), where=total > 0)
    fine = input_vat / 12.0 > _FINE_ROUNDING_MONTHLY_INPUT_VAT
    scale = np.where(fine, 10_000.0, 100.0)
    rounded = np.ceil(raw * scale - 1e-6) / scale
    rounded = np.where(total > 0, rounded, 1.0)
    return np.clip(rounded, 0.0, 1.0)


def uk_firm_vat_mix_liability(table: pd.DataFrame) -> np.ndarray:
    """Net VAT liability if registered under the mix, in pounds (test double).

    ``0.20 * standard + 0.05 * reduced - input VAT * recovery share``, with
    the recovery share of :func:`uk_firm_vat_recovery_share`.
    """

    standard = table["firm_standard_rated_supplies"].to_numpy(np.float64)
    reduced = table["firm_reduced_rated_supplies"].to_numpy(np.float64)
    zero = table["firm_zero_rated_supplies"].to_numpy(np.float64)
    exempt = table["firm_exempt_supplies"].to_numpy(np.float64)
    input_vat = table["firm_input_vat"].to_numpy(np.float64)
    recovery = uk_firm_vat_recovery_share(standard + reduced + zero, exempt, input_vat)
    return (
        _vc.UK_FIRM_VAT_STANDARD_RATE * standard
        + _vc.UK_FIRM_VAT_REDUCED_RATE * reduced
        - input_vat * recovery
    )
