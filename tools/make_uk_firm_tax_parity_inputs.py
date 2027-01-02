"""Write the synthetic input rows of the UK firm tax parity fixture.

Writes ``packages/microcosm-build/tests/fixtures/uk/firm_tax_parity_2024/
parity_inputs.csv``: synthetic firms, from literal tables in this file, with
no random draw and no build. Each row sets every policyengine-uk input the
tax rule doubles read (``uk_runtime/firm_tax_doubles.py``); a column a row
does not name takes policyengine-uk's default, written out.

The policyengine-uk session runs ``tools/evaluate_uk_firm_tax_parity_fixture.py``
on this file and returns ``parity_outputs.csv`` and ``parity_parameters.json``
(tier 2 step T2 pre-registration, section 5, layer 2). The file is frozen
before any output exists; a row added later is labelled post hoc and the
file is regenerated in full.

Columns ``row_id``, ``family`` (N labour, R rates, C corporation tax, B bank
surcharge, V VAT, X whole firms), ``role`` (``condition`` or ``ulp``),
``edge`` (the name of a named edge row, else empty) and ``note`` come first,
then the inputs in policyengine-uk's names. ``ulp`` rows are the rows built
as near a kink of a derived quantity as the inputs allow; they are reported,
not conditions (pre-registration section 5). The writer checks that no other
row lies within 1.5e-4 relative of such a kink (nominal arithmetic on
float32-cast inputs; the condition rows beside a kink sit at 2e-4), so the
ulp list cannot grow after outputs exist.

    uv run --no-sync python -I tools/make_uk_firm_tax_parity_inputs.py [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

FIXTURE = Path("packages/microcosm-build/tests/fixtures/uk/firm_tax_parity_2024")
INPUTS = "parity_inputs.csv"

# Every input the doubles read, with policyengine-uk's default (32c8e0a37;
# unchanged from caaf7e11e). The last, the de minimis flag, was added in step
# N0 with pe-uk 14babd3d8's default (True); every earlier row takes it.
DEFAULTS: dict[str, object] = {
    "firm_employees": 0,
    "firm_employees_below_secondary_threshold": 0,
    "firm_paybill": 0.0,
    "firm_paybill_below_secondary_threshold": 0.0,
    "firm_claims_employment_allowance": True,
    "firm_is_public_body": False,
    "firm_is_charity": False,
    "firm_is_single_director_company": False,
    "firm_legal_form": "COMPANY",
    "firm_region": "LONDON",
    "firm_in_england": True,
    "firm_rateable_value": 0.0,
    "firm_is_rhl_property": False,
    "firm_taxable_trading_profit": 0.0,
    "firm_qualifying_rd_expenditure": 0.0,
    "firm_is_sme": False,
    "firm_is_bank": False,
    "firm_standard_rated_supplies": 0.0,
    "firm_reduced_rated_supplies": 0.0,
    "firm_zero_rated_supplies": 0.0,
    "firm_exempt_supplies": 0.0,
    "firm_input_vat": 0.0,
    "firm_vat_voluntarily_registered": False,
    "firm_applies_partial_exemption_de_minimis": True,
}
INT_COLUMNS = {"firm_employees", "firm_employees_below_secondary_threshold"}
BOOL_COLUMNS = {k for k, v in DEFAULTS.items() if isinstance(v, bool)}
ENUM_COLUMNS = {"firm_legal_form", "firm_region"}
META = ["row_id", "family", "role", "edge", "note"]

# Nominal 2024 values used only to place rows around kinks (the test compares
# the doubles' constants with the policyengine-uk parameters separately).
ST = 175.0 * 52  # secondary threshold, annual
NIC_RATE = 0.138
RD_RATE = 0.20


def f32_down(x: float) -> float:
    return float(np.nextafter(np.float32(x), np.float32(-np.inf)))


def f32_up(x: float) -> float:
    return float(np.nextafter(np.float32(x), np.float32(np.inf)))


def _rows() -> list[dict]:
    rows: list[dict] = []

    def add(family: str, note: str, role: str = "condition", edge: str = "", **inputs):
        unknown = set(inputs) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown input columns {sorted(unknown)}")
        rows.append(
            {
                "family": family,
                "role": role,
                "edge": edge,
                "note": note,
                **DEFAULTS,
                **inputs,
            }
        )

    # ---------------- N: labour (NIC, EA, levy) ----------------
    add("N", "no employees, no pay")
    for pay in (91_000.0 - 1, 91_000.0, 91_000.0 + 1):
        add(
            "N",
            f"10 heads, pay per head kink, paybill {pay}",
            firm_employees=10,
            firm_paybill=pay,
        )
    # NIC before EA at 5,000 (derived kink): above = 5,000 / 0.138.
    for scale, role, label in (
        (1 - 2e-4, "condition", "below"),
        (1.0, "ulp", "at"),
        (1 + 2e-4, "condition", "above"),
    ):
        above = 5_000.0 / NIC_RATE * scale
        add(
            "N",
            f"NIC before EA {label} 5,000",
            role=role,
            firm_employees=4,
            firm_paybill=round(4 * ST + above, 2),
        )
    # NIC before EA at 100,000 (derived kink; EA eligibility flips).
    for scale, role, label in (
        (1 - 2e-4, "condition", "below"),
        (1.0, "ulp", "at"),
        (1 + 2e-4, "condition", "above"),
    ):
        above = 100_000.0 / NIC_RATE * scale
        add(
            "N",
            f"NIC before EA {label} 100,000",
            role=role,
            firm_employees=10,
            firm_paybill=round(10 * ST + above, 2),
        )
    # Levy kink at paybill 3,000,000.
    for pay in (2_999_999.0, 3_000_000.0, 3_000_001.0):
        add("N", f"levy kink, paybill {pay}", firm_employees=80, firm_paybill=pay)
    # Paybill range.
    for heads, pay in (
        (1, 12_000.0),
        (2, 40_000.0),
        (5, 150_000.0),
        (25, 800_000.0),
        (120, 4_500_000.0),
        (900, 30_000_000.0),
        (6_000, 210_000_000.0),
        (30_000, 1_500_000_000.0),
    ):
        add("N", f"paybill range {pay}", firm_employees=heads, firm_paybill=pay)
    # Below-threshold columns and their caps.
    add(
        "N",
        "some heads below the threshold",
        firm_employees=10,
        firm_employees_below_secondary_threshold=3,
        firm_paybill=300_000.0,
        firm_paybill_below_secondary_threshold=15_000.0,
    )
    add(
        "N",
        "more heads below than heads",
        firm_employees=10,
        firm_employees_below_secondary_threshold=14,
        firm_paybill=300_000.0,
        firm_paybill_below_secondary_threshold=15_000.0,
    )
    add(
        "N",
        "pay below above heads-below cap",
        firm_employees=10,
        firm_employees_below_secondary_threshold=3,
        firm_paybill=300_000.0,
        firm_paybill_below_secondary_threshold=40_000.0,
    )
    add(
        "N",
        "pay below above paybill",
        firm_employees=3,
        firm_employees_below_secondary_threshold=3,
        firm_paybill=20_000.0,
        firm_paybill_below_secondary_threshold=25_000.0,
    )
    add(
        "N",
        "negative heads below",
        firm_employees=10,
        firm_employees_below_secondary_threshold=-2,
        firm_paybill=300_000.0,
        firm_paybill_below_secondary_threshold=5_000.0,
    )
    add(
        "N",
        "negative pay below",
        firm_employees=10,
        firm_employees_below_secondary_threshold=2,
        firm_paybill=300_000.0,
        firm_paybill_below_secondary_threshold=-5_000.0,
    )
    add(
        "N",
        "all heads below",
        firm_employees=6,
        firm_employees_below_secondary_threshold=6,
        firm_paybill=30_000.0,
        firm_paybill_below_secondary_threshold=30_000.0,
    )
    # EA eligibility.
    for label, flags in (
        ("claims flag off", {"firm_claims_employment_allowance": False}),
        ("public body", {"firm_is_public_body": True}),
        (
            "public body and charity",
            {"firm_is_public_body": True, "firm_is_charity": True},
        ),
        ("charity", {"firm_is_charity": True}),
        ("single-director company", {"firm_is_single_director_company": True}),
    ):
        for heads, pay in ((5, 150_000.0), (2, 40_000.0)):
            add(
                "N",
                f"{label}, paybill {pay}",
                firm_employees=heads,
                firm_paybill=pay,
                **flags,
            )
    for form in ("SOLE_TRADER", "PARTNERSHIP", "OTHER"):
        add(
            "N",
            f"legal form {form}",
            firm_employees=5,
            firm_paybill=150_000.0,
            firm_legal_form=form,
        )
    add(
        "N",
        "single-director sole trader",
        firm_employees=1,
        firm_paybill=50_000.0,
        firm_legal_form="SOLE_TRADER",
        firm_is_single_director_company=True,
    )
    add(
        "N",
        "public body, large",
        firm_employees=2_000,
        firm_paybill=70_000_000.0,
        firm_is_public_body=True,
    )
    add(
        "N",
        "235,000 heads: the int32 head-count product just under its bound",
        firm_employees=235_000,
        firm_paybill=9_400_000_000.0,
    )
    add(
        "N",
        "partial EA: NIC before EA under 5,000",
        firm_employees=4,
        firm_paybill=4 * ST + 20_000.0,
    )
    add("N", "no heads, positive paybill", firm_paybill=50_000.0)
    add(
        "N",
        "no heads, heads below set",
        firm_employees_below_secondary_threshold=3,
        firm_paybill=10_000.0,
        firm_paybill_below_secondary_threshold=10_000.0,
    )
    add(
        "N",
        "claims flag off, large",
        firm_employees=500,
        firm_paybill=20_000_000.0,
        firm_claims_employment_allowance=False,
    )
    add(
        "N",
        "charity, NIC before EA above 100,000",
        firm_employees=40,
        firm_paybill=1_400_000.0,
        firm_is_charity=True,
    )
    add(
        "N",
        "public body, below levy kink",
        firm_employees=30,
        firm_paybill=1_000_000.0,
        firm_is_public_body=True,
    )

    # ---------------- R: business rates ----------------
    rvs = [
        0.0,
        1.0,
        11_999.0,
        12_000.0,
        12_001.0,
        12_007.0,
        13_333.0,
        13_500.0,
        14_100.0,
        14_999.0,
        15_000.0,
        15_001.0,
        50_999.0,
        f32_down(51_000.0),
        51_000.0,
        f32_up(51_000.0),
        51_001.0,
        499_999.0,
        500_000.0,
        2_000_000.0,
    ]
    for rv in rvs:
        for charity in (False, True):
            for rhl in (False, True):
                add(
                    "R",
                    f"RV {rv}, charity {charity}, RHL {rhl}",
                    firm_rateable_value=rv,
                    firm_is_charity=charity,
                    firm_is_rhl_property=rhl,
                )
    for rhl in (False, True):
        add(
            "R",
            f"RV just below 51,000 in float64, 51,000 in float32, RHL {rhl}",
            edge="rv_51000_float32_flip",
            firm_rateable_value=50_999.999,
            firm_is_rhl_property=rhl,
        )
    add(
        "R",
        "firm_in_england false",
        firm_rateable_value=30_000.0,
        firm_in_england=False,
    )
    add(
        "R",
        "firm_in_england false, charity",
        firm_rateable_value=30_000.0,
        firm_in_england=False,
        firm_is_charity=True,
    )
    add("R", "Wales, RV 0", firm_region="WALES")
    add("R", "Scotland, RV 0", firm_region="SCOTLAND")
    add(
        "R",
        "North East, RV 13,500",
        firm_region="NORTH_EAST",
        firm_rateable_value=13_500.0,
    )
    add(
        "R",
        "large RV, RHL cap binds",
        firm_rateable_value=900_000.0,
        firm_is_rhl_property=True,
    )
    for rv in (100_000.0, 250_000.0):
        for charity in (False, True):
            for rhl in (False, True):
                add(
                    "R",
                    f"RV {rv}, charity {charity}, RHL {rhl}",
                    firm_rateable_value=rv,
                    firm_is_charity=charity,
                    firm_is_rhl_property=rhl,
                )

    # ---------------- C: corporation tax ----------------
    profits = [
        0.0,
        1.0,
        49_999.0,
        50_000.0,
        50_001.0,
        150_000.0,
        249_999.0,
        250_000.0,
        250_001.0,
        1_000_000.0,
        100_000_000.0,
        2_500_000_000.0,
        -100_000.0,
    ]
    for profit in profits:
        add("C", f"profit {profit}, no R&D", firm_taxable_trading_profit=profit)
        add(
            "C",
            f"profit {profit}, small R&D",
            firm_taxable_trading_profit=profit,
            firm_qualifying_rd_expenditure=1_000.0,
        )
        big = max(10 * abs(profit), 2_000_000.0)
        add(
            "C",
            f"profit {profit}, credit exceeds tax",
            firm_taxable_trading_profit=profit,
            firm_qualifying_rd_expenditure=big,
        )
    # The credit carries taxable profit across 50,000 and 250,000.
    add(
        "C",
        "credit carries taxable across 50,000",
        firm_taxable_trading_profit=45_000.0,
        firm_qualifying_rd_expenditure=30_000.0,
    )
    add(
        "C",
        "credit carries taxable across 250,000",
        firm_taxable_trading_profit=245_000.0,
        firm_qualifying_rd_expenditure=30_000.0,
    )
    for kink in (50_000.0, 250_000.0):
        for scale, label in ((1 - 2e-4, "below"), (1 + 2e-4, "above")):
            rd = 100_000.0
            add(
                "C",
                f"taxable incl credit {label} {kink:,.0f}",
                firm_taxable_trading_profit=round(kink * scale - RD_RATE * rd, 2),
                firm_qualifying_rd_expenditure=rd,
            )
        add(
            "C",
            f"taxable incl credit at {kink:,.0f} (credit 2,469.2, not whole)",
            role="ulp",
            firm_taxable_trading_profit=kink - RD_RATE * 12_346.0,
            firm_qualifying_rd_expenditure=12_346.0,
        )
    for profit, rd in (
        (30_000.0, 0.0),
        (30_000.0, 50_000.0),
        (400_000.0, 200_000.0),
        (-20_000.0, 300_000.0),
    ):
        add(
            "C",
            f"firm_is_sme, profit {profit}, R&D {rd}",
            firm_taxable_trading_profit=profit,
            firm_qualifying_rd_expenditure=rd,
            firm_is_sme=True,
        )
    for form in ("SOLE_TRADER", "PARTNERSHIP", "OTHER"):
        add(
            "C",
            f"{form} with profit and R&D",
            firm_taxable_trading_profit=300_000.0,
            firm_qualifying_rd_expenditure=100_000.0,
            firm_legal_form=form,
        )
        add(
            "C",
            f"{form} with profit",
            firm_taxable_trading_profit=60_000.0,
            firm_legal_form=form,
        )

    # ---------------- B: bank surcharge ----------------
    # The £100m kink is above 16,777,216, where float32 values are £8 apart:
    # 99,999,992 and 100,000,008 are its float32 neighbours; 99,999,999 and
    # 100,000,001 store as 100,000,000 (pre-output amendment, 8 Dec).
    for profit in (
        99_999_992.0,
        99_999_999.0,
        100_000_000.0,
        100_000_001.0,
        100_000_008.0,
        500_000_000.0,
    ):
        collapses = profit in (99_999_999.0, 100_000_001.0)
        add(
            "B",
            f"bank, profit {profit}, no R&D"
            + (" (stores as 100,000,000)" if collapses else ""),
            edge="profit_collapses_in_float32" if collapses else "",
            firm_is_bank=True,
            firm_taxable_trading_profit=profit,
        )
    for profit in (99_999_992.0, 100_000_000.0, 100_000_008.0):
        add(
            "B",
            f"bank, profit {profit}, R&D: surcharge profits near 100m",
            role="ulp",
            firm_is_bank=True,
            firm_taxable_trading_profit=profit,
            firm_qualifying_rd_expenditure=123_457.0,
        )
    for scale, label, edge in (
        (1 - 2e-4, "below", ""),
        (1 + 2e-4, "above", "float32_cancellation"),
    ):
        add(
            "B",
            f"bank, surcharge profits {label} 100m, R&D",
            edge=edge,
            firm_is_bank=True,
            firm_taxable_trading_profit=100_000_000.0 * scale,
            firm_qualifying_rd_expenditure=123_457.0,
        )
    add(
        "B",
        "bank, profit 500m, R&D",
        firm_is_bank=True,
        firm_taxable_trading_profit=500_000_000.0,
        firm_qualifying_rd_expenditure=123_457.0,
    )
    add(
        "B",
        "bank flag, sole trader",
        firm_is_bank=True,
        firm_legal_form="SOLE_TRADER",
        firm_taxable_trading_profit=300_000_000.0,
    )
    add(
        "B",
        "bank flag, low profit",
        firm_is_bank=True,
        firm_taxable_trading_profit=40_000.0,
    )
    for profit in (75_000.0, 125_000.0, 200_000.0, 500_000.0, 10_000_000.0):
        add("C", f"profit {profit}, no R&D (extra)", firm_taxable_trading_profit=profit)
        add(
            "C",
            f"profit {profit}, R&D 40,000 (extra)",
            firm_taxable_trading_profit=profit,
            firm_qualifying_rd_expenditure=40_000.0,
        )

    # ---------------- V: VAT ----------------
    for t in (89_999.0, 90_000.0, 90_001.0):
        add(
            "V",
            f"standard only, taxable {t}",
            firm_standard_rated_supplies=t,
            firm_input_vat=4_000.0,
        )
    add(
        "V",
        "voluntary, below threshold",
        firm_standard_rated_supplies=40_000.0,
        firm_input_vat=3_000.0,
        firm_vat_voluntarily_registered=True,
    )
    add(
        "V",
        "voluntary, no supplies, input VAT",
        firm_input_vat=2_000.0,
        firm_vat_voluntarily_registered=True,
    )
    add("V", "exempt only", firm_exempt_supplies=500_000.0, firm_input_vat=20_000.0)
    add(
        "V",
        "exempt only, voluntary",
        firm_exempt_supplies=500_000.0,
        firm_input_vat=20_000.0,
        firm_vat_voluntarily_registered=True,
    )
    add("V", "no supplies", firm_input_vat=0.0)
    add("V", "no supplies, voluntary, no input", firm_vat_voluntarily_registered=True)
    for big_input in (False, True):
        k = 1_000.0 if big_input else 1.0
        iv = 6_000_000.0 if big_input else 25_000.0
        tag = (
            "input VAT above monthly rounding threshold"
            if big_input
            else "small input VAT"
        )
        for std, exm, label in (
            (300_000.0, 700_000.0, "share exactly 30%"),
            (300_001.0, 699_999.0, "share just above 30%"),
            (1.0, 999_999.0, "share near 0"),
            (999_999.0, 1.0, "share near 1"),
            (123_456.0, 876_544.0, "share 12.3456%"),
        ):
            add(
                "V",
                f"{label}, {tag}",
                firm_standard_rated_supplies=std * k,
                firm_exempt_supplies=exm * k,
                firm_input_vat=iv,
            )
    for iv in (4_800_000.0, 4_800_001.0):
        add(
            "V",
            f"input VAT {iv} at the monthly rounding threshold",
            firm_standard_rated_supplies=60_000_000.0,
            firm_exempt_supplies=40_000_001.0,
            firm_input_vat=iv,
        )
    add(
        "V",
        "zero-rated only",
        firm_zero_rated_supplies=400_000.0,
        firm_input_vat=30_000.0,
    )
    add(
        "V",
        "reduced-rated only",
        firm_reduced_rated_supplies=400_000.0,
        firm_input_vat=5_000.0,
    )
    add(
        "V",
        "standard, reduced and zero",
        firm_standard_rated_supplies=200_000.0,
        firm_reduced_rated_supplies=150_000.0,
        firm_zero_rated_supplies=100_000.0,
        firm_input_vat=25_000.0,
    )
    add(
        "V",
        "repayment: input above output",
        firm_standard_rated_supplies=120_000.0,
        firm_zero_rated_supplies=800_000.0,
        firm_input_vat=90_000.0,
    )
    add(
        "V",
        "repayment, zero-rated and exempt",
        firm_zero_rated_supplies=900_000.0,
        firm_exempt_supplies=100_000.0,
        firm_input_vat=70_000.0,
    )
    add(
        "V",
        "reduced and exempt, share 50%",
        firm_reduced_rated_supplies=500_000.0,
        firm_exempt_supplies=500_000.0,
        firm_input_vat=30_000.0,
    )
    add(
        "V",
        "reduced and exempt, share 50%, large input",
        firm_reduced_rated_supplies=500_000_000.0,
        firm_exempt_supplies=500_000_000.0,
        firm_input_vat=7_000_000.0,
    )
    add(
        "V",
        "zero and exempt, share 25%",
        firm_zero_rated_supplies=250_000.0,
        firm_exempt_supplies=750_000.0,
        firm_input_vat=40_000.0,
    )
    add(
        "V",
        "standard only, very large",
        firm_standard_rated_supplies=1_000_000_000.0,
        firm_input_vat=120_000_000.0,
    )
    add(
        "V",
        "standard and exempt below threshold",
        firm_standard_rated_supplies=60_000.0,
        firm_exempt_supplies=200_000.0,
        firm_input_vat=10_000.0,
    )
    add(
        "V",
        "standard and exempt below threshold, voluntary",
        firm_standard_rated_supplies=60_000.0,
        firm_exempt_supplies=200_000.0,
        firm_input_vat=10_000.0,
        firm_vat_voluntarily_registered=True,
    )
    # Summed supplies at 90,000 with parts that are not whole pounds.
    for total, role, label in (
        (90_000.0 * (1 - 2e-4), "condition", "below"),
        (90_000.0, "ulp", "at"),
        (90_000.0 * (1 + 2e-4), "condition", "above"),
    ):
        std = 45_000.3
        add(
            "V",
            f"summed supplies {label} 90,000, fractional parts",
            role=role,
            firm_standard_rated_supplies=std,
            firm_zero_rated_supplies=total - std,
            firm_input_vat=1_500.0,
        )
    # Above the float32 integer limit (16,777,216).
    for std, exm, iv in (
        (20_000_001.0, 30_000_003.0, 1_000_000.0),
        (33_554_433.0, 66_108_867.0, 2_000_000.0),
        (250_000_001.0, 750_000_003.0, 9_000_000.0),
        (1_000_000_007.0, 3.0, 60_000_000.0),
        (16_777_217.0, 0.0, 500_000.0),
    ):
        add(
            "V",
            f"large mixed supplies, standard {std}, exempt {exm}",
            edge="large_mixed_supply",
            firm_standard_rated_supplies=std,
            firm_exempt_supplies=exm,
            firm_input_vat=iv,
        )

    # ---------------- X: whole firms ----------------
    whole = [
        (
            3,
            0,
            60_000.0,
            0.0,
            9_000.0,
            8_000.0,
            False,
            40_000.0,
            0.0,
            150_000.0,
            0.0,
            0.0,
            0.0,
            9_000.0,
        ),
        (
            12,
            2,
            380_000.0,
            12_000.0,
            28_000.0,
            95_000.0,
            False,
            120_000.0,
            20_000.0,
            700_000.0,
            50_000.0,
            30_000.0,
            0.0,
            80_000.0,
        ),
        (
            45,
            6,
            1_600_000.0,
            40_000.0,
            52_000.0,
            420_000.0,
            True,
            380_000.0,
            0.0,
            2_400_000.0,
            300_000.0,
            200_000.0,
            400_000.0,
            260_000.0,
        ),
        (
            150,
            10,
            6_200_000.0,
            60_000.0,
            140_000.0,
            1_100_000.0,
            False,
            900_000.0,
            250_000.0,
            9_000_000.0,
            0.0,
            1_500_000.0,
            2_000_000.0,
            1_250_000.0,
        ),
        (
            700,
            40,
            31_000_000.0,
            300_000.0,
            640_000.0,
            4_800_000.0,
            True,
            6_500_000.0,
            1_200_000.0,
            45_000_000.0,
            3_000_000.0,
            9_000_000.0,
            6_000_000.0,
            6_600_000.0,
        ),
        (
            5_200,
            300,
            240_000_000.0,
            2_000_000.0,
            2_600_000.0,
            61_000_000.0,
            False,
            34_000_000.0,
            9_000_000.0,
            600_000_000.0,
            20_000_000.0,
            50_000_000.0,
            80_000_000.0,
            90_000_000.0,
        ),
        (
            1,
            0,
            22_000.0,
            0.0,
            6_500.0,
            18_000.0,
            False,
            30_000.0,
            0.0,
            85_000.0,
            0.0,
            0.0,
            0.0,
            4_000.0,
        ),
        (
            8,
            8,
            52_000.0,
            52_000.0,
            11_000.0,
            12_000.0,
            True,
            8_000.0,
            0.0,
            110_000.0,
            0.0,
            0.0,
            30_000.0,
            7_000.0,
        ),
        (
            60,
            4,
            2_100_000.0,
            20_000.0,
            75_000.0,
            -150_000.0,
            False,
            0.0,
            400_000.0,
            1_800_000.0,
            0.0,
            600_000.0,
            0.0,
            200_000.0,
        ),
        (
            300,
            25,
            9_000_000.0,
            100_000.0,
            260_000.0,
            3_200_000.0,
            True,
            2_400_000.0,
            0.0,
            0.0,
            0.0,
            0.0,
            30_000_000.0,
            900_000.0,
        ),
        (
            20,
            1,
            700_000.0,
            5_000.0,
            14_000.0,
            230_000.0,
            False,
            260_000.0,
            60_000.0,
            1_000_000.0,
            200_000.0,
            300_000.0,
            500_000.0,
            120_000.0,
        ),
        (
            12_000,
            900,
            600_000_000.0,
            6_000_000.0,
            3_500_000.0,
            140_000_000.0,
            False,
            52_000_000.0,
            0.0,
            1_400_000_000.0,
            60_000_000.0,
            100_000_000.0,
            200_000_000.0,
            230_000_000.0,
        ),
    ]
    flags = [
        {},
        {"firm_is_single_director_company": False},
        {"firm_is_rhl_property": True},
        {},
        {"firm_is_rhl_property": True},
        {"firm_is_bank": True},
        {"firm_legal_form": "SOLE_TRADER"},
        {"firm_is_charity": True},
        {"firm_is_sme": True},
        {"firm_is_public_body": True},
        {"firm_legal_form": "PARTNERSHIP", "firm_region": "NORTH_WEST"},
        {"firm_is_bank": True, "firm_is_rhl_property": False},
    ]
    for i, (vals, extra) in enumerate(zip(whole, flags, strict=True), start=1):
        # Columns: heads, heads below, paybill, pay below, RV, profit, RHL,
        # R&D, reduced, standard, zero, exempt (two parts, summed), input VAT.
        (
            heads,
            below,
            pay,
            pay_below,
            rv,
            profit,
            rhl,
            rd,
            reduced,
            std,
            zero,
            exempt_a,
            exempt_b,
            iv,
        ) = vals
        inputs = {
            "firm_employees": heads,
            "firm_employees_below_secondary_threshold": below,
            "firm_paybill": pay,
            "firm_paybill_below_secondary_threshold": pay_below,
            "firm_rateable_value": rv,
            "firm_taxable_trading_profit": profit,
            "firm_is_rhl_property": rhl,
            "firm_qualifying_rd_expenditure": rd,
            "firm_reduced_rated_supplies": reduced,
            "firm_standard_rated_supplies": std,
            "firm_zero_rated_supplies": zero,
            "firm_exempt_supplies": exempt_a + exempt_b,
            "firm_input_vat": iv,
        }
        inputs.update(extra)
        add("X", f"whole firm {i}", **inputs)

    # ---------------- N, appended (pe-uk 32c8e0a37, Fable 8 Dec) ----------------
    # Headcount products above int32 range: pe-uk 32c8e0a37 casts headcounts to
    # float64 before multiplying by the threshold. Appended so no earlier id
    # moves; heads stay under 16,777,216 (read back through float32).
    add(
        "N",
        "235,988 heads, none below: heads x 9,100 is above int32 range",
        firm_employees=235_988,
        firm_paybill=8_000_000_000.0,
    )
    add(
        "N",
        "900,000 heads, 300,000 below: the supplied pay below binds",
        firm_employees=900_000,
        firm_employees_below_secondary_threshold=300_000,
        firm_paybill=20_000_000_000.0,
        firm_paybill_below_secondary_threshold=1_500_000_000.0,
    )
    add(
        "N",
        "500,000 heads, 400,000 below: the cap heads below x 9,100 binds",
        firm_employees=500_000,
        firm_employees_below_secondary_threshold=400_000,
        firm_paybill=12_000_000_000.0,
        firm_paybill_below_secondary_threshold=5_000_000_000.0,
    )

    # ------- V and N, appended (pe-uk 14babd3d8, step N0, Fable 17 Dec) -------
    # Frozen, with their sha256 recorded, before policyengine-uk evaluated
    # them. VAT de minimis (regs 106 and 105A) at its edges; every row is
    # registered (taxable supplies above 90,000, or voluntarily). Passing reg
    # 105A alone is not reachable without the direct attribution inputs,
    # which the doubles refuse: the recovery share is rounded up, so exempt
    # supplies within half of all supplies keep exempt input VAT within half
    # of input VAT, and input VAT within 7,500 keeps exempt input VAT within
    # 7,500.
    add(
        "V",
        "de minimis: 84% share, exempt input VAT exactly 7,500 (reg 106 monthly limit)",
        edge="dm_monthly_limit_exact",
        firm_standard_rated_supplies=100_000.0,
        firm_exempt_supplies=20_000.0,
        firm_input_vat=46_875.0,
    )
    add(
        "V",
        "de minimis: 84% share, exempt input VAT 7,500.01 fails reg 106",
        edge="dm_monthly_limit_plus_penny",
        firm_standard_rated_supplies=100_000.0,
        firm_exempt_supplies=20_000.0,
        firm_input_vat=46_875.0625,
    )
    add(
        "V",
        "de minimis: 90% share, exempt input VAT exactly 7,500, voluntarily registered",
        edge="dm_monthly_limit_exact_90",
        firm_standard_rated_supplies=90_000.0,
        firm_exempt_supplies=10_000.0,
        firm_input_vat=75_000.0,
        firm_vat_voluntarily_registered=True,
    )
    add(
        "V",
        "de minimis: 49.75% rounds up to 50%, exempt input VAT exactly half",
        edge="dm_half_exact",
        firm_standard_rated_supplies=99_500.0,
        firm_exempt_supplies=100_500.0,
        firm_input_vat=3_333.33,
    )
    add(
        "V",
        "de minimis: 50% share passes reg 106 on the half leg",
        edge="dm_half_pass",
        firm_standard_rated_supplies=100_000.0,
        firm_exempt_supplies=100_000.0,
        firm_input_vat=13_999.46,
    )
    add(
        "V",
        "de minimis: the same firm with the flag False keeps the standard method",
        edge="dm_flag_false",
        firm_standard_rated_supplies=100_000.0,
        firm_exempt_supplies=100_000.0,
        firm_input_vat=13_999.46,
        firm_applies_partial_exemption_de_minimis=False,
    )
    add(
        "V",
        "de minimis: 49% share fails reg 106 on the half leg only (and reg 105A)",
        edge="dm_half_fail",
        firm_standard_rated_supplies=98_000.0,
        firm_exempt_supplies=102_000.0,
        firm_input_vat=13_999.46,
    )
    add(
        "V",
        "de minimis: input VAT 7,500 and exempt supplies half pass reg 105A and 106",
        edge="dm_simplified_exact",
        firm_standard_rated_supplies=100_000.0,
        firm_exempt_supplies=100_000.0,
        firm_input_vat=7_500.0,
    )
    add(
        "V",
        "de minimis: input VAT 0, no test",
        edge="dm_input_zero",
        firm_standard_rated_supplies=200_000.0,
        firm_exempt_supplies=100_000.0,
        firm_input_vat=0.0,
    )
    add(
        "V",
        "de minimis: input VAT negative, no test",
        edge="dm_input_negative",
        firm_standard_rated_supplies=100_000.0,
        firm_exempt_supplies=100_000.0,
        firm_input_vat=-1_000.0,
    )
    # Prior-year liabilities (C10: this year's payroll at the previous year's
    # rate and threshold, float64 until stored) at the float32 values either
    # side of the Employment Allowance limit of 100,000 and on it. One head,
    # so earnings above the threshold are the paybill less 9,100.
    for paybill, label, edge in (
        (733_737.625, "99,999.9921875 (just below)", "prior_year_below_100000"),
        (733_737.6875, "exactly 100,000", "prior_year_at_100000"),
        (733_737.75, "100,000.0078125 (just above)", "prior_year_above_100000"),
        (
            733_737.375,
            "99,999.9609375, one float32 step from this year's 99,999.953125",
            "prior_year_differs_from_this_year",
        ),
    ):
        add(
            "N",
            f"prior-year liabilities {label}",
            role="ulp",
            edge=edge,
            firm_employees=1,
            firm_paybill=paybill,
        )

    # ------- C, appended (pe-uk 14babd3d8, step N0, Fable's second ruling) -------
    # The R&D expenditure credit is computed in float64 before it is stored
    # from 14babd3d8 (the rate is a float64 array), where it was float32 at
    # 32c8e0a37. These R&D amounts are ones where float32(0.2) x R&D in
    # float32 differs from the float64 product stored as float32; the profits
    # were chosen by comparing the doubles before and after N0, not from
    # policyengine-uk output, and frozen before policyengine-uk evaluated them.
    for edge, note, profit, rd, form in (
        (
            "rd_credit_ct_moves",
            "corporation tax moves",
            1_000_000.0,
            327_779.0,
            "COMPANY",
        ),
        (
            "rd_credit_mr_moves",
            "marginal relief and the excess move",
            75_000.0,
            220_272.0,
            "COMPANY",
        ),
        (
            "rd_credit_excess_moves",
            "the excess moves, no profit",
            0.0,
            10_081.0,
            "COMPANY",
        ),
        (
            "rd_credit_augmented_band",
            "augmented profits ex credit between the limits; the excess moves",
            150_000.0,
            246_977.0,
            "COMPANY",
        ),
        (
            "rd_credit_non_company",
            "not a company: no credit",
            1_000_000.0,
            327_779.0,
            "SOLE_TRADER",
        ),
        (
            "rd_credit_control",
            "control: the two products agree",
            1_000_000.0,
            327_780.0,
            "COMPANY",
        ),
    ):
        add(
            "C",
            f"R&D credit rounding: {note}",
            edge=edge,
            firm_taxable_trading_profit=profit,
            firm_qualifying_rd_expenditure=rd,
            firm_legal_form=form,
        )

    for i, row in enumerate(rows, start=1):
        row["row_id"] = f"{row['family']}{i:03d}"
    return rows


def _f32(value: object) -> float:
    return float(np.float32(value))


def _derived_kinks(row: dict) -> dict[str, float]:
    """Derived quantities whose kinks need ulp rows: nominal (float64)
    arithmetic on the float32-cast inputs policyengine-uk stores."""
    heads = int(row["firm_employees"])
    below_n = min(max(int(row["firm_employees_below_secondary_threshold"]), 0), heads)
    pay = _f32(row["firm_paybill"])
    below_pay = min(
        max(_f32(row["firm_paybill_below_secondary_threshold"]), 0.0),
        min(pay, below_n * ST),
    )
    nic = NIC_RATE * max((pay - below_pay) - (heads - below_n) * ST, 0.0)
    company = row["firm_legal_form"] == "COMPANY"
    rd = _f32(row["firm_qualifying_rd_expenditure"])
    credit = RD_RATE * rd if company else 0.0
    taxable = (
        max(_f32(row["firm_taxable_trading_profit"]) + credit, 0.0) if company else 0.0
    )
    supplies = sum(
        _f32(row[c])
        for c in (
            "firm_standard_rated_supplies",
            "firm_reduced_rated_supplies",
            "firm_zero_rated_supplies",
        )
    )
    out = {"nic_5000": nic, "nic_100000": nic}
    if company and credit > 0:
        out["taxable_50000"] = taxable
        out["taxable_250000"] = taxable
        if row["firm_is_bank"]:
            out["surcharge_1e8"] = max(taxable - credit, 0.0)
    if any(
        _f32(row[c]) % 1
        for c in (
            "firm_standard_rated_supplies",
            "firm_reduced_rated_supplies",
            "firm_zero_rated_supplies",
        )
    ):
        out["supplies_90000"] = supplies
    return out


KINKS = {
    "nic_5000": 5_000.0,
    "nic_100000": 100_000.0,
    "taxable_50000": 50_000.0,
    "taxable_250000": 250_000.0,
    "surcharge_1e8": 100_000_000.0,
    "supplies_90000": 90_000.0,
}


def _check_ulp_isolation(rows: list[dict]) -> None:
    ulp_by_kink: dict[str, list[str]] = {k: [] for k in KINKS}
    for row in rows:
        for name, value in _derived_kinks(row).items():
            kink = KINKS[name]
            near = abs(value - kink) < 1.5e-4 * kink
            if near and row["role"] != "ulp":
                raise ValueError(
                    f"{row['row_id']} ({row['note']}) lies within 1.5e-4 of the derived kink {name} "
                    "but is not an ulp row"
                )
            if near:
                ulp_by_kink[name].append(row["row_id"])
    for row in rows:
        if row["role"] == "ulp" and not any(
            row["row_id"] in v for v in ulp_by_kink.values()
        ):
            raise ValueError(f"ulp row {row['row_id']} is near no derived kink")
    missing = [k for k, v in ulp_by_kink.items() if not v]
    if missing:
        raise ValueError(f"no ulp row for derived kinks {missing}")


def _format(column: str, value: object) -> str:
    if column in META or column in ENUM_COLUMNS:
        return str(value)
    if column in BOOL_COLUMNS:
        return "True" if value else "False"
    if column in INT_COLUMNS:
        return str(int(value))
    return repr(float(value))


def render() -> bytes:
    rows = _rows()
    _check_ulp_isolation(rows)
    columns = META + list(DEFAULTS)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_format(c, row[c]) for c in columns])
    return buf.getvalue().encode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, default=FIXTURE)
    parser.add_argument(
        "--check", action="store_true", help="compare with the committed file"
    )
    args = parser.parse_args(argv)
    data = render()
    target = args.out_dir / INPUTS
    if args.check:
        if not target.exists() or target.read_bytes() != data:
            print(f"{target} differs from a fresh render", file=sys.stderr)
            return 1
        print(
            f"{target} matches ({len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()})"
        )
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    n = data.count(b"\n") - 1
    print(f"wrote {target}: {n} rows, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
