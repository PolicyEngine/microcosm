"""Put Belgium's modelled income and tax totals beside the published ones.

``takeup.compare@1`` gives each row's published and modelled totals. It carries
no role, label or known gap, so this report adds them, and refuses a row it has
no entry for. Report-only: it binds nothing and changes no figure. It has no
command yet, because no build runs the comparison nodes while pay is off.
"""

from __future__ import annotations

import numpy as np

DONOR = (
    "The US donor puts some tax-return income on children and other dependents "
    "(microcosm#2105) and holds too much self-employment income."
)
REUSES = "reuses our inputs"
ROWS = {
    "eurostat_d51a_c1_individual_income_tax": {
        "role": "holdout",
        "label": "income tax on work income, each person assessed alone",
        "published_as": "Eurostat D51A_C1, 2025",
        "overlaps": "It depends on the same pay as the contributions row.",
        "caveats": [
            DONOR,
            "The module's work-bonus credit is wrong (rulespec-be#162), so tax on low pay is too low.",
        ],
    },
    "fpb_net_mixed_income": {
        "role": "holdout",
        "label": "self-employment income, net of costs",
        "published_as": "FPB net mixed income, 2025",
        "overlaps": "None. Its fact is not read by any input.",
        "caveats": [
            DONOR,
            "FPB's figure is national accounts net mixed income, for households and non-profit institutions. Ours is US tax-return profit, converted and aged. No Belgian rule touches it.",
            "The wage index leaves the total 4.98% short of published growth. That says nothing about the 2024 level.",
        ],
    },
    "onss_worker_personal_contributions": {
        "role": "holdout",
        "label": "worker contributions before the work bonus",
        "published_as": "ONSS 2024, grown to 2025 by FPB's household social contributions, a wider series",
        "overlaps": "13.07% of a pay column shaped by RSZ. ONSS and RSZ are the same office.",
        "caveats": [
            "One rate for everyone. Civil servants pay about 3.55% on this line, which makes the total too high.",
            "Manual workers pay on 108% of their pay. Leaving that out makes the total too low.",
            "The special social security contribution is left out of ours. ONSS lists it apart from personal contributions, so we don't expect it in this figure.",
            "ONSS has published 2025, EUR 21,567.4m, but the pinned feed doesn't hold it. It is 0.5% below the grown figure.",
        ],
    },
    "rsz_people_with_pay": {
        "role": "dependent diagnostic",
        "label": f"people with pay ({REUSES})",
        "published_as": "RSZ table 7, 31 March 2025. 3,926,862 of them have a known pay class",
        "overlaps": "Its counts by pay class equal table 17's, which the pay map reads.",
        "caveats": [
            "RSZ counts people employed in Belgium at a quarter end, wherever they live. Ours counts residents with any pay in the year."
        ],
    },
    "rsz_pay": {
        "role": "dependent diagnostic",
        "label": f"pay, RSZ concept ({REUSES})",
        "published_as": "RSZ ordinary pay plus premiums, 2025",
        "overlaps": "Both facts enter the pay map's 224.1 factor. The ordinary total is in both RSZ wage factors too.",
        "caveats": [
            "RSZ counts pay for work in Belgium, wherever the worker lives, and leaves out posted workers. Ours is residents' pay, and its total also depends on how many people the donor gives pay to.",
            "RSZ's 2025 figures are pre-publication.",
            "Double holiday pay, severance, departure holiday pay and manual workers' holiday pay from a holiday fund are outside both figures.",
        ],
    },
    "fpb_gross_wages_and_salaries": {
        "role": "dependent diagnostic",
        "label": f"pay, national accounts ({REUSES})",
        "published_as": "FPB gross wages and salaries, 2025",
        "overlaps": "It is the numerator of the factor that ages money to 2025.",
        "caveats": [
            "FPB's total is about EUR 57bn above RSZ's. It is a wider concept and covers different people. We haven't split the gap. One pay column can't match both."
        ],
    },
}
TAX_LEAVES_OUT = (
    "pensions, unemployment, sickness and other replacement income",
    "couples: the marital quotient and transfers between spouses",
    "children, dependants and disability",
    "movable income, savings, and regional reductions and credits",
    "the refundable credits for low self-employment income and for own funds",
    "part-time and part-year work, beyond one average number of paid days",
    "manual workers' 108% base and civil servants' lower rate",
    "the special social security contribution",
    "double holiday pay",
    "self-employed starters, students and helping spouses",
)
PAY = "employment_income"
SELF_EMPLOYMENT = "belgium_self_employed_gross_professional_income"
BEFORE = "belgium_employee_social_security_article_38_contribution_before_reductions"
BONUS = "belgium_employee_social_security_article_38_total_worker_reduction"
SELF_EMPLOYED = "belgium_self_employed_selected_annual_social_contribution"
TAX = "belgium_pit_self_employment_federal_regional_and_local_tax_before_withholding"
COUPLES = [
    "US donor, 2024.",
    "Neither couple count sees legal cohabitation. The two counts are not bounds.",
]
# Text for each total that work_income_totals returns.
TOTALS = {
    "work_bonus": {
        "label": "work bonus",
        "caveats": [
            "No part-time fraction applies, so expect it to be too high.",
            "The pinned feed has no published bonus total to compare.",
        ],
    },
    "self_employed_contributions": {
        "label": "self-employed contributions, no published total found",
        "caveats": [
            DONOR,
            "Someone under pension age without pay owes at least the main minimum, EUR 3,486.82 in 2025, on any positive profit. That includes profit the donor puts on children: a 10-year-old with EUR 500 owes it.",
        ],
    },
    "mean_pay_per_person_with_pay": {
        "label": "mean pay per person with pay",
        "caveats": ["The pay map sets it, so it checks the map and nothing else."],
    },
    "contributions_before_bonus_over_pay": {
        "label": "worker contributions before the work bonus, over pay",
        "caveats": [
            "The module's one rate, 13.07%, sets it, so it checks the wiring and nothing else."
        ],
    },
    "under_18": {"label": "held by people under 18", "caveats": [DONOR]},
    "partner_couples": {"label": "couples who live together", "caveats": COUPLES},
    "married_couples": {
        "label": "couples the donor records as married",
        "caveats": COUPLES,
    },
}
RUNS_BASIS = (
    "The runs are not bounds. Each makes one change and keeps the main run's weights."
)
PART_TIME = "part-time and part-year work"
UNKNOWN_PAY = "the 5.0% of workers with unknown pay"
LIVE_ABROAD = "people who work in Belgium and live abroad"
PER_1_PERCENT = "Read it per 1% of workers: nobody has found ONSS's count yet."
# The ten runs of build_be_transport_graph.run_documents. weak_spot is the one
# that card d4552 names and the run covers, or None.
RUNS = {
    "q4_classes": {
        "change": "RSZ's pay classes for 2025-Q4, not 2025-Q1.",
        "weak_spot": None,
        "caveat": "The first quarter's class shares are closer to the year's.",
    },
    "unknown_low": {
        "change": "The 206,264 workers with unknown pay join the lowest two classes, in proportion.",
        "weak_spot": UNKNOWN_PAY,
        "caveat": "ONSS names unpaid service as a cause, so the run may give pay to people who had none.",
    },
    "uneven_work_time": {
        "change": "A quarter of each pay class works half as much as the rest. Average paid time stays the same.",
        "weak_spot": PART_TIME,
        "caveat": "The work bonus is too high in this run, because the module can't scale it by hours worked. The quarter and the half are assumptions.",
    },
    "residents_low": {
        "change": "1% of workers with known pay live abroad and leave the lowest two classes.",
        "weak_spot": LIVE_ABROAD,
        "caveat": PER_1_PERCENT,
    },
    "residents_high": {
        "change": "1% of workers with known pay live abroad and leave the highest two classes.",
        "weak_spot": LIVE_ABROAD,
        "caveat": PER_1_PERCENT,
    },
    "tail_150": {
        "change": "The top tail is fitted from EUR 150 a day, not EUR 200.",
        "weak_spot": None,
        "caveat": "Only pay in the open top class changes.",
    },
    "known_pay_days": {
        "change": "The annual factor is 235.7, not 224.1: RSZ's paid days are shared among workers with known pay only.",
        "weak_spot": None,
        "caveat": "It changes one number for everyone, so it doesn't cover part-time and part-year work.",
    },
    "reference_pay_251": {
        "change": "The work bonus reads pay x 251 / 224.1, not pay x 260 / 224.1.",
        "weak_spot": None,
        "caveat": "No legal basis found for the main run's 260 days.",
    },
    "no_pension_receipt": {
        "change": "Nobody past pension age receives a pension. The main run gives everyone one.",
        "weak_spot": None,
        "caveat": "Both cases are scenarios, not findings.",
    },
    "no_ageing": {
        "change": "Donor money stays at 2024 values, in euros.",
        "weak_spot": None,
        "caveat": "Pay doesn't change, because it comes from RSZ's 2025 classes.",
    },
}


def comparison_rows(holdouts, diagnostics):
    """Each compared row with its role, label, overlaps and caveats."""
    rows = []
    for role, document in (
        ("holdout", holdouts),
        ("dependent diagnostic", diagnostics),
    ):
        for row in document["comparisons"]:
            entry = ROWS.get(row["name"])
            if entry is None or entry["role"] != role:
                raise ValueError(f"{row['name']} has no report entry as a {role}.")
            rows.append(
                {
                    "name": row["name"],
                    **entry,
                    "published": row["comparator"],
                    "modelled": row["model"],
                    "difference": row["difference"],
                    "ratio": row["ratio"],
                }
            )
            if row["measure"] == TAX:
                rows[-1]["leaves_out"] = list(TAX_LEAVES_OUT)
    return rows


def work_income_totals(person, weights):
    """Totals with no published row, each with its label and caveats.

    ``person`` has the graph's columns. ``weights`` are each person's household
    weight, in the same order.
    """
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(person):
        raise ValueError("Weights must match the person table.")
    under_18 = person["age"].to_numpy() < 18

    def total(column, mask=slice(None)):
        return float((person[column].to_numpy(float)[mask] * weights[mask]).sum())

    pay, before, people = total(PAY), total(BEFORE), total("people_with_pay")
    if not pay or not people:
        raise ValueError(
            "The person table holds no pay, so nothing can be divided by it."
        )
    has_partner = person["partner_person_id"].notna().to_numpy()
    married = has_partner & person["legal_marital_status"].eq("married").to_numpy()
    values = {
        "work_bonus": total(BONUS),
        "self_employed_contributions": total(SELF_EMPLOYED),
        "mean_pay_per_person_with_pay": pay / people,
        "contributions_before_bonus_over_pay": before / pay,
        "under_18": {
            column: total(column, under_18)
            for column in (SELF_EMPLOYMENT, SELF_EMPLOYED, TAX)
        },
        # Each couple is two people.
        "partner_couples": float(weights[has_partner].sum() / 2),
        "married_couples": float(weights[married].sum() / 2),
    }
    return {name: {"value": value, **TOTALS[name]} for name, value in values.items()}
