"""Put Belgium's modelled income and tax totals beside the published ones.

``takeup.compare@1`` gives each row's published and modelled totals. It carries
no role, label or known gap, so this report adds them, and refuses a row it has
no entry for. Report-only: it binds nothing and changes no figure. The graph runs
both comparison nodes after calibration, but this report has no command yet: call
``comparison_rows`` and ``work_income_totals`` on a finished build.
"""

from __future__ import annotations

import numpy as np

DONOR = (
    "The US donor gives some children and likely dependents self-employment income, "
    "mostly in its tax-return half. microcosm#2105 describes the same fault for "
    "other income. We haven't compared the donor's total with a US one."
)
REUSES = "reuses our inputs"
HOLDS_THE_OLD = (
    "Our figure includes the corrections for self-employed people. "
    "self_employment_corrections holds the old amounts."
)
ROWS = {
    "eurostat_d51a_c1_individual_income_tax": {
        "role": "holdout",
        "label": "income tax on work income, each person assessed alone",
        "published_as": "Eurostat D51A_C1, 2025",
        "overlaps": "It depends on the same pay as the contributions row.",
        "caveats": [
            "Eurostat's figure is general government revenue in the national accounts, and it includes tax on holding gains. Ours is the tax assessed on residents' work income.",
            DONOR,
            "The module's work-bonus credit is wrong (rulespec-be#162), so tax on low pay is too low.",
            HOLDS_THE_OLD,
        ],
    },
    "fpb_net_mixed_income": {
        "role": "holdout",
        "label": "self-employment income, net of costs",
        "published_as": "FPB net mixed income, 2025",
        "overlaps": "None. Its fact is not read by any input.",
        "caveats": [
            DONOR,
            "FPB's figure is national accounts net mixed income, for households and non-profit institutions. Ours is self-employment income from a US survey and US tax returns, converted and aged. No Belgian rule touches it.",
            "From an equal 2024 base, the wage-indexed 2025 level is 4.98% below the mixed-income-indexed one. No comparison of real donor totals has established the gap.",
        ],
    },
    "onss_worker_personal_contributions": {
        "role": "holdout",
        "label": "worker contributions before the work bonus",
        "published_as": "ONSS 2024, grown to 2025 by FPB's household social contributions, a wider series",
        "overlaps": "13.07% of a pay column shaped by RSZ. ONSS and RSZ are the same office.",
        "caveats": [
            "ONSS counts the contributions that employers declare for the workers it covers. Ours are worked out for residents who have pay. The two groups differ.",
            "One rate for everyone. Civil servants pay about 3.55% on this line, which makes the total too high.",
            "Manual workers whose holiday pay comes through a holiday fund pay on 108% of their pay. Leaving that out makes the total too low.",
            "The special social security contribution is in neither figure. ONSS gives it a line of its own: EUR 1,333.3m in 2025. ONSS's figure also leaves out students' solidarity contributions, civil servants' pension contributions and deductions from double holiday pay.",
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
            "The pinned RSZ figures are a pre-publication version. The 2025 wage statistics that ONSS published on 3 December 2026 give the same figures.",
            "Double holiday pay, severance, departure holiday pay and manual workers' holiday pay from a holiday fund are outside both figures.",
        ],
    },
    "fpb_gross_wages_and_salaries": {
        "role": "dependent diagnostic",
        "label": f"pay, national accounts ({REUSES})",
        "published_as": "FPB gross wages and salaries, 2025",
        "overlaps": "It is the numerator of the factor that ages money to 2025.",
        "caveats": [
            "FPB's figure is national accounts wages for the sector of households and the non-profit institutions that serve them. Ours is residents' pay on RSZ's narrower concept.",
            "FPB's total is about EUR 57bn above RSZ's. We haven't split the gap. One pay column can't match both.",
        ],
    },
}
TAX_LEAVES_OUT = (
    "pensions, unemployment, sickness and other replacement income",
    "couples: the marital quotient and transfers between spouses",
    "children, dependants and disability",
    "movable income, savings, and regional reductions and credits",
    "the refundable credit for own funds",
    "the credit for low activity income of helping spouses, tenured civil servants and people past pension age",
    "the tax increase for self-employed people who pay too little in advance",
    "part-time and part-year work, beyond one average number of paid days",
    "the 108% base of manual workers with a holiday fund, and civil servants' lower rate",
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
COSTS = "belgium_self_employed_professional_expenses"
CREDIT = "belgium_pit_article_289ter_low_activity_income_credit"
CONTRIBUTION_BEFORE = "self_employed_contribution_before_corrections"
TAX_BEFORE = "income_tax_before_corrections"
TAX_BEFORE_CREDIT = "income_tax_before_low_income_credit"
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
            "ONSS publishes a total, EUR 1,684.3m for 2025, but the pinned feed doesn't hold it. ONSS says that series isn't final.",
        ],
    },
    "self_employed_contributions": {
        "label": "self-employed contributions, no published total found",
        "caveats": [
            DONOR,
            "For someone under pension age with no pay, the model treats any positive donor profit as main-activity income. So it assigns them at least the main minimum, EUR 3,486.82 in 2025. That includes children: it assigns it to a 10-year-old with EUR 500 of donor profit. This comes from the model, not from the law: a child doesn't owe it, because Belgium requires self-employed people to be adults.",
            HOLDS_THE_OLD,
        ],
    },
    "self_employment_corrections": {
        "label": "self-employed contributions and income tax, before and after two corrections",
        "caveats": [
            "The first correction charges contributions on income after contributions. The second adds the credit for low self-employment income (income tax code, article 289ter). Tax before the credit holds the first correction alone.",
            "The totals are of one build: the same people and the same weights, before and after.",
            "The donor's self-employment income sets their size.",
            "A gap to a published total, wider or narrower, is no reason to undo the correction.",
        ],
    },
    "mean_pay_per_person_with_pay": {
        "label": "mean pay per person with pay",
        "caveats": [
            "The pay map sets it, but ties in the donor's pay and its weights move it too. It is no check on Belgian pay."
        ],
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
        "label": "couples the donor records as married, both partners",
        "caveats": COUPLES,
    },
    "one_sided_marriages": {
        "label": "couples where the donor records only one partner as married",
        "caveats": [
            *COUPLES,
            "The donor's two records disagree, so these couples are not in the married count.",
        ],
    },
}
RUNS_BASIS = (
    "The runs are not bounds. Each makes one change and keeps the main run's weights."
)
PART_TIME = "part-time and part-year work"
UNKNOWN_PAY = "the 5.0% of workers with unknown pay"
LIVE_ABROAD = "people who work in Belgium and live abroad"
PER_1_PERCENT = (
    "Read it per 1% of the 3,926,862 workers with known pay. ONSS counted 73,630 "
    "employees with a known home abroad on 31 March 2025, 1.8% of all 4,133,126 "
    "employees. It couldn't place another 26,218. Its quarterly tables don't break "
    "pay classes down by residence."
)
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
        "change": "A quarter of each pay class works half as much as the rest. Average paid time stays the same. The run regroups the half-time workers into whole pay bands and spreads them evenly inside each closed band, which also changes the distribution.",
        "weak_spot": PART_TIME,
        "caveat": (
            "The work bonus is too high in this run, because the module can't scale it by hours worked. The quarter and the half are assumptions. "
            "The regrouping lowers pay by more than the assumption does. In a synthetic example with 100,000 equally weighted earners who all start with different pay, which is not a population estimate, mean pay is EUR 43,730.97 in the main run and EUR 42,847.63 in this one, 2.02% lower. "
            "If each half-time worker had exactly half the pay and each band kept its shape, the mean would be EUR 43,728.53, 0.01% lower, from rounding the annual factor. "
            "The regrouping causes the rest, and it lowers pay in the lowest band."
        ),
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


def one_per_person(name, values, count, *, signed=False):
    """The values as floats. Refuse any shape but one finite number per person."""
    values = np.asarray(values, dtype=float)
    if values.shape != (count,):
        raise ValueError(
            f"{name} must hold one number per person: it has shape {values.shape}, "
            f"not ({count},)."
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{name} holds a value that isn't finite.")
    if not signed and (values < 0).any():
        raise ValueError(f"{name} holds a negative value.")
    return values


def couple_counts(person, weights):
    """Weighted couples, each counted once, by what the donor says of marriage."""
    partner = person["partner_person_id"]
    paired = partner.notna().to_numpy()
    ids = person["person_id"][paired].astype("int64").tolist()
    married = person["legal_marital_status"].eq("married").fillna(False)
    says_married = dict(zip(ids, married[paired].tolist(), strict=True))
    partner_of = dict(zip(ids, partner[paired].astype("int64").tolist(), strict=True))
    weight_of = dict(zip(ids, weights[paired].tolist(), strict=True))
    counts = dict.fromkeys(
        ("partner_couples", "married_couples", "one_sided_marriages"), 0.0
    )
    for one, other in partner_of.items():
        if one == other or partner_of.get(other) != one:
            raise ValueError(f"Person {one}'s partner doesn't name them back.")
        if one > other:
            continue
        if weight_of[one] != weight_of[other]:
            raise ValueError(f"Person {one} and their partner have different weights.")
        counts["partner_couples"] += weight_of[one]
        both = says_married[one] + says_married[other]
        if both == 2:
            counts["married_couples"] += weight_of[one]
        elif both == 1:
            counts["one_sided_marriages"] += weight_of[one]
    return counts


# A loss is below zero, and so is a tax refund.
SIGNED = {SELF_EMPLOYMENT, TAX, TAX_BEFORE, TAX_BEFORE_CREDIT}
CENT = 0.01


def corrections(values, person_ids, weights, under_18):
    """Old and new contributions and tax side by side, and who gets the credit.

    ``values`` has one array per column. A person whose amounts don't fit together
    is refused by id.
    """
    old, new, costs = (
        values[name] for name in (CONTRIBUTION_BEFORE, SELF_EMPLOYED, COSTS)
    )
    old_tax, middle, tax = (
        values[name] for name in (TAX_BEFORE, TAX_BEFORE_CREDIT, TAX)
    )
    credit = values[CREDIT]
    for wrong, message in (
        (new > old + CENT, "pays more contributions than before the correction"),
        (
            middle < old_tax - CENT,
            "pays less tax before the credit than before the correction",
        ),
        (
            np.abs(middle - credit - tax) > CENT,
            "has a final tax that isn't the tax before the credit less the credit",
        ),
        (
            (new > 0) & (np.abs(costs - new) > CENT),
            "has contributions that differ from the solved costs",
        ),
    ):
        if wrong.any():
            raise ValueError(f"Person {person_ids[int(np.argmax(wrong))]} {message}.")

    def total(column, mask=slice(None)):
        return float((column[mask] * weights[mask]).sum())

    # Just above a threshold the solver finds costs, but the rule charges nothing.
    uncharged = (new == 0) & (costs > 0)
    return {
        "contributions": {
            "before": total(old),
            "after": total(new),
            "difference": total(new) - total(old),
        },
        "income_tax": {
            "before": total(old_tax),
            "after_contributions": total(middle),
            "after_credit": total(tax),
            "difference": total(tax) - total(old_tax),
        },
        "credit": {"total": total(credit), "people": float(weights[credit > 0].sum())},
        "just_above_a_threshold": {
            "people": float(weights[uncharged].sum()),
            "most_they_could_owe": total(old, uncharged),
        },
        "under_18": {"before": total(old, under_18), "after": total(new, under_18)},
    }


def work_income_totals(person, weights):
    """Totals with no published row, each with its label and caveats.

    ``person`` has the graph's columns. ``weights`` are each person's household
    weight, in the same order.
    """
    count = len(person)
    weights = one_per_person("The weights", weights, count)
    under_18 = person["age"].to_numpy() < 18

    def held(column):
        return one_per_person(column, person[column], count, signed=column in SIGNED)

    def total(column, mask=slice(None)):
        return float((held(column)[mask] * weights[mask]).sum())

    pay, before, people = total(PAY), total(BEFORE), total("people_with_pay")
    if not pay or not people:
        raise ValueError(
            "The person table holds no pay, so nothing can be divided by it."
        )
    values = {
        "work_bonus": total(BONUS),
        "self_employed_contributions": total(SELF_EMPLOYED),
        "self_employment_corrections": corrections(
            {
                column: held(column)
                for column in (
                    CONTRIBUTION_BEFORE,
                    SELF_EMPLOYED,
                    COSTS,
                    TAX_BEFORE,
                    TAX_BEFORE_CREDIT,
                    TAX,
                    CREDIT,
                )
            },
            person["person_id"].to_numpy(),
            weights,
            under_18,
        ),
        "mean_pay_per_person_with_pay": pay / people,
        "contributions_before_bonus_over_pay": before / pay,
        "under_18": {
            column: total(column, under_18)
            for column in (SELF_EMPLOYMENT, SELF_EMPLOYED, TAX)
        },
        **couple_counts(person, weights),
    }
    return {name: {"value": value, **TOTALS[name]} for name, value in values.items()}
