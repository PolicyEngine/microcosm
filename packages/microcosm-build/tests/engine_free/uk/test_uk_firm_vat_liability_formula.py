"""The VAT liability formula the kept UK firm report tools score VAT with.

Both tests were written for tier 2 step 2 (PolicyEngine/microcosm#1916), which
failed; they moved here unchanged with the formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_vat_liability_formula import (
    uk_firm_vat_mix_liability,
    uk_firm_vat_recovery_share,
)


def test_recovery_share_rounds_as_policyengine_uk_does() -> None:
    share = uk_firm_vat_recovery_share(
        np.array([80.0, 0.0, 0.0, 1.0, 12_341.0, 1_234.1]),
        np.array([20.0, 0.0, 50.0, 0.0, 87_659.0, 8_765.9]),
        np.array([10.0, 10.0, 10.0, 10.0, 6_000_000.0, 10.0]),
    )
    # Whole percent, rounded up (0.12341 -> 0.13, not 0.12); 1 with no
    # supplies; 0 when wholly exempt; four decimals above £400k of monthly
    # input VAT (0.12341 -> 0.1235).
    np.testing.assert_allclose(share, [0.80, 1.0, 0.0, 1.0, 0.1235, 0.13])


def test_liability_double_applies_rates_and_recovery() -> None:
    table = pd.DataFrame(
        {
            "firm_standard_rated_supplies": [100.0],
            "firm_reduced_rated_supplies": [40.0],
            "firm_zero_rated_supplies": [10.0],
            "firm_exempt_supplies": [50.0],
            "firm_input_vat": [20.0],
        }
    )
    # Recovery 150 / 200 = 0.75.
    assert uk_firm_vat_mix_liability(table)[0] == pytest.approx(
        20.0 + 2.0 - 20.0 * 0.75
    )
