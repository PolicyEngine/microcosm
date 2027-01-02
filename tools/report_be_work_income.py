"""Put Belgium's modelled income and tax totals beside the published ones.

``takeup.compare@1`` gives each row's published and modelled totals. It carries
no role, label or known gap, so this report adds them, and refuses a row it has
no entry for. Report-only: it binds nothing and changes no figure. The graph runs
both comparison nodes after calibration, but this report has no command yet: call
``comparison_rows`` and ``work_income_totals`` on a finished build.

Both withhold the count and amounts of a group with 1 to 999 surveyed people, and
any figure that would give them back by subtraction. ``internal=True`` writes
everything and says first that the result is not for publication.

The caller gives the state. With ``income`` the Belgian maps supply gross income.
Both versions withhold figures pending joint disclosure review. With ``who`` the rules get no
self-employment, so contributions and income tax mean nothing. Both functions then
refuse a table where any self-employed amount isn't zero, and write no total of
contributions or income tax, ``internal`` or not. Without ``internal`` they give no
figure from the model at all.

``within``, ``public_copy`` and ``self_employment_step`` serve the other reports too:
one reading of a limit, one way to make a public report of the state ``who``, and one
check of the state.
"""

from __future__ import annotations

import math

import numpy as np

from tools.build_be_transport_graph import (
    CREDIT_CONDITIONS,
    CREDIT_INPUT,
    HAS_PROFIT,
    INCOME_COLUMNS,
    JOB_FLAG,
    MAIN_WORK_FLAG,
    NET_CONTRIBUTION,
    NET_INCOME,
    PENSION_AGE,
    POLICY_YEAR,
    PROFIT_CENTS,
    RECEIPT,
    RECEIVES_PENSION,
    SECONDARY,
    SELF_EMPLOYMENT_AMOUNTS,
    SELF_INCOME,
    SELF_OFF,
    SELF_READERS,
    SELF_WHO,
    SIDE_WORK_FLAG,
    TOTAL_TAX,
    pension_age_threshold,
)

# A group with fewer surveyed people than this is withheld. Rows count, not weights.
SMALLEST_GROUP = 1_000
WITHHELD = "withheld"
INTERNAL = "Internal: not for publication"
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
TAX_SOURCE = (
    "Eurostat's figure is general government revenue in the national accounts, "
    "and it includes tax on holding gains."
)
TAX_CAVEATS = (
    DONOR,
    "The module's work-bonus credit is wrong (rulespec-be#162), so tax on low pay "
    "is too low.",
)
ROWS = {
    "eurostat_d51a_c1_individual_income_tax": {
        "role": "holdout",
        "label": "income tax on work income, each person assessed alone",
        "published_as": "Eurostat D51A_C1, 2025",
        "overlaps": "It depends on the same pay as the contributions row.",
        "caveats": [
            TAX_SOURCE + " Ours is the tax assessed on residents' work income.",
            *TAX_CAVEATS,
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
        "published_as": "ONSS declared contributions, 2025",
        "overlaps": "13.07% of a pay column shaped by RSZ. ONSS and RSZ are the same office.",
        "caveats": [
            "ONSS counts the contributions that employers declare for the workers it covers. Ours are worked out for residents who have pay. The two groups differ.",
            "One rate for everyone. Civil servants pay about 3.55% on this line, which makes the total too high.",
            "Manual workers whose holiday pay comes through a holiday fund pay on 108% of their pay. Leaving that out makes the total too low.",
            "The special social security contribution is in neither figure. ONSS gives it a line of its own: EUR 1,333.3m in 2025. ONSS's figure also leaves out students' solidarity contributions, civil servants' pension contributions and deductions from double holiday pay.",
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
#: Every amount that must be zero for everybody while the state is ``who``. The build's
#: own stop reads the same list.
SELF_EMPLOYED_AMOUNTS = SELF_EMPLOYMENT_AMOUNTS
#: What stands in the place of a figure while the state is ``who``.
OFF_MONEY = "off, not measured"
NOT_SHOWN = "not shown"
WHO_REASON = (
    "This build says who is self-employed and gives the income rules no "
    "self-employment. So nobody may quote a total of contributions or income tax from "
    "it, the employees' included."
)
#: What stands above a public report of the state ``who``.
VERDICTS_NOTICE = (
    "Verdicts only: this report gives the marks, their limits and published figures, "
    "and no figure from the model."
)
#: In the shape of a public report: every item, or every field without its own name.
EACH = "*"
PUBLIC_ROWS = {
    EACH: dict.fromkeys(
        (
            *("name", "role", "label", "published_as", "published"),
            *("overlaps", "caveats", "leaves_out"),
        )
    )
}
PUBLIC_TOTALS = {
    EACH: dict.fromkeys(("label", "caveats")),
    "no_self_employment": dict.fromkeys(("value", "kind", "label", "caveats")),
}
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
            "ONSS publishes a total, EUR 1,684.3m for 2025. The pinned facts hold it by quarter, and no row reads it yet. ONSS says that series isn't final.",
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
            "Just above the threshold for a secondary activity or a pensioner, no amount is consistent. The model charges nothing, and this counts those people.",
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


# The caveat of rsz_people_with_pay when be.jobs.choose decides who has pay.
PEOPLE_WITH_JOBS = "RSZ counts people employed in Belgium on 31 March 2025, wherever they live: 4,133,126. With the job step on, ours are residents only, averaged over 2025's four quarter ends: 4,023,740.5. So expect a ratio near 0.97."


def small(group):
    """Whether a group has surveyed people, but too few to publish.

    ``group`` marks each person in it.
    """
    return 0 < np.count_nonzero(group) < SMALLEST_GROUP


def within(value, limit):
    """Whether a value is at most its limit. For "at least", give the limit first.

    Every limit of these reports is read here. A miss is above the limit by more than
    rounding.
    """
    return bool(
        value <= limit or math.isclose(value, limit, rel_tol=1e-9, abs_tol=1e-12)
    )


def public_copy(value, allowed):
    """A new document that holds only the fields named in ``allowed``.

    ``allowed`` has the document's shape: each field's name with the shape of what it
    holds. ``EACH`` stands for every item of a list and every field without a name of
    its own. None takes a text, a number, a verdict or a list of them, and refuses
    anything that has fields.
    """
    if allowed is None or value is None:
        items = value if isinstance(value, list) else [value]
        if any(isinstance(item, dict | list) for item in items):
            raise ValueError("A public report would hold fields that nobody allowed.")
        return value
    if isinstance(value, list):
        return [public_copy(item, allowed[EACH]) for item in value]
    return {
        name: public_copy(item, allowed[name if name in allowed else EACH])
        for name, item in value.items()
        if name in allowed or EACH in allowed
    }


def surveyed_people(person):
    """One number for each different surveyed person, in the table's order.

    A build holds copies of a household in several places. Its copies have one
    ``source_household_id``, and a person's copies have one ``take_up_seed``.
    """
    names = ["source_household_id", "take_up_seed"]
    if missing := [name for name in names if name not in person]:
        raise ValueError(f"The person table has no {missing}.")
    if person[names].isna().any(axis=None):
        raise ValueError("Somebody has no source_household_id or no take_up_seed.")
    return person.groupby(names, sort=False).ngroup().to_numpy()


def self_employment_step(person, state, needed=(), table="person"):
    """Check the declared state and return whether the work draw is on."""
    if state not in (SELF_OFF, SELF_WHO, SELF_INCOME):
        raise ValueError("The state must be 'off' or 'who' or 'income'.")
    if state != SELF_INCOME and any(name in person for name in INCOME_COLUMNS):
        raise ValueError(
            f"The {table} table holds income map columns in state {state!r}."
        )
    if state == SELF_OFF:
        if held := [name for name in SELF_READERS if name in person]:
            raise ValueError(
                f"The state is {SELF_OFF!r}, but the {table} table holds {held}. Only "
                f"a build with the state {SELF_WHO!r} writes them."
            )
        return False
    mapped = (
        (SIDE_WORK_FLAG, NET_INCOME, NET_CONTRIBUTION, SELF_EMPLOYMENT)
        if state == SELF_INCOME
        else ()
    )
    names = dict.fromkeys((MAIN_WORK_FLAG, *needed, *mapped))
    if missing := [name for name in names if name not in person]:
        raise ValueError(
            f"The state is {state!r}, but the {table} table has no {missing}."
        )
    if mapped:
        net, charge, gross = (
            one_per_person(name, person[name], len(person)) for name in mapped[1:]
        )
        if not np.array_equal(gross, net + charge):
            raise ValueError(
                "Gross income must equal net income plus its contribution."
            )
        if HAS_PROFIT in person and not np.array_equal(person[HAS_PROFIT], gross > 0):
            raise ValueError(
                "The profit flag differs from positive Belgian gross income."
            )
    return True


def check_mapped_income(person):
    """Check the activity, tariff and solved costs for every person."""
    needed = (
        MAIN_WORK_FLAG,
        SIDE_WORK_FLAG,
        JOB_FLAG,
        *PROFIT_CENTS,
        "age",
        PENSION_AGE,
        RECEIPT,
        SECONDARY,
        CREDIT_CONDITIONS,
        NET_INCOME,
        NET_CONTRIBUTION,
        SELF_EMPLOYMENT,
        COSTS,
        SELF_EMPLOYED,
        "belgium_self_employed_article_14_index_factor",
    )
    if missing := [name for name in needed if name not in person]:
        raise ValueError(f"The income check needs {missing}.")

    def numbers(name):
        return one_per_person(name, person[name], len(person))

    def flag(name):
        if person[name].dtype.kind != "b" or person[name].isna().any():
            raise ValueError(f"{name} must be true or false for every person.")
        return person[name].to_numpy(bool)

    main, side, job = map(flag, (MAIN_WORK_FLAG, SIDE_WORK_FLAG, JOB_FLAG))
    first, second = (person[name].to_numpy() for name in PROFIT_CENTS)
    if any(values.dtype.kind != "i" for values in (first, second)):
        raise ValueError("The two components must be signed cents.")
    if (main & (job | (numbers("age") < 18))).any() or not np.array_equal(
        side, job & ((first != 0) | (second != 0))
    ):
        raise ValueError(
            "The main or side activity flag disagrees with age, jobs or signed cents."
        )
    reached = flag(PENSION_AGE)
    if not np.array_equal(
        reached, numbers("age") >= pension_age_threshold(POLICY_YEAR)
    ):
        raise ValueError("The pension age flag disagrees with age.")
    pensioner = reached & flag(RECEIPT)
    secondary = flag(SECONDARY)
    if not np.array_equal(secondary, ~main & ~pensioner):
        raise ValueError(
            "The contribution tariff disagrees with activity or pension receipt."
        )
    eligible = main & ~reached
    if RECEIVES_PENSION in person:
        eligible &= ~flag(RECEIVES_PENSION)
    if not np.array_equal(flag(CREDIT_CONDITIONS), eligible):
        raise ValueError(
            "The credit conditions disagree with main activity or pension receipt."
        )
    if CREDIT in person or CREDIT_INPUT in person:
        if CREDIT not in person or CREDIT_INPUT not in person:
            raise ValueError(
                "The credit check needs both the credit and the tax input."
            )
        credit = numbers(CREDIT)
        if credit[~eligible].any() or not np.array_equal(credit, numbers(CREDIT_INPUT)):
            raise ValueError("The credit disagrees with eligibility or the tax input.")
    net, charge, gross = map(numbers, (NET_INCOME, NET_CONTRIBUTION, SELF_EMPLOYMENT))
    costs, paid = numbers(COSTS), numbers(SELF_EMPLOYED)
    zero = ~(main | side) | (side & (first < -second))
    if any(values[zero].any() for values in (net, charge, gross, paid)):
        raise ValueError(
            "Inactive people and side losses must have zero income and contributions."
        )
    if np.any(np.abs(gross - costs - net) > CENT):
        raise ValueError(
            "Solved costs do not return the mapped net income within a cent."
        )
    # Check the pinned schedule independently. The solver can land just below
    # an exemption even when the mapped base was exactly on the threshold.
    index = numbers("belgium_self_employed_article_14_index_factor")
    exempt = np.where(pensioner, 811.20, 405.60) * index
    base = np.where(main & ~pensioner, np.maximum(net, 3666.15 * index), net)
    first_limit, ceiling = 15831.12 * index, 23330.06 * index
    due = np.minimum(base, first_limit) * np.where(pensioner, 0.147, 0.205)
    due += np.maximum(0, np.minimum(base, ceiling) - first_limit) * 0.1416
    due[(secondary | pensioner) & (base < exempt)] = 0
    near = (
        (secondary | pensioner)
        & (paid == 0)
        & (net >= exempt)
        & (net - exempt <= CENT)
        & (gross - costs < exempt)
    )
    if (np.abs(charge - due) > CENT).any() or (
        (np.abs(paid - charge) > CENT) & ~near
    ).any():
        raise ValueError(
            "The contribution disagrees with the mapped base or its tariff."
        )


def check_no_self_employment(person, table="person"):
    """Refuse a table of the state ``who`` in which the rules got self-employment.

    It looks at each of these columns that the table has.
    """
    for name in (*SELF_EMPLOYED_AMOUNTS, CREDIT_CONDITIONS, HAS_PROFIT):
        if name in person and np.any(
            one_per_person(name, person[name], len(person), signed=True)
        ):
            raise ValueError(
                f"In the {table} table, {name} isn't zero for everybody, though this "
                "build gives the rules no self-employment."
            )


def _income_step(person, state):
    """Check the income table and return whether the rules got zero."""
    self_employment_step(person, state, SELF_EMPLOYED_AMOUNTS)
    if state == SELF_INCOME:
        check_mapped_income(person)
    if state == SELF_WHO:
        check_no_self_employment(person)
    return state == SELF_WHO


def withhold_linked(held, links):
    """Add to ``held`` until no link gives a withheld figure back.

    Any two figures of a link give the third. So when one alone is withheld, the
    first of the others is withheld too.
    """
    while True:
        alone = [link for link in links if len(held & set(link)) == 1]
        if not alone:
            return held
        held = held | {next(name for name in alone[0] if name not in held)}


def comparison_rows(
    holdouts, diagnostics, person, *, state, internal=False, jobs=False
):
    """Each compared row with its role, label, overlaps and caveats.

    ``person`` is the table that was compared. It says how many surveyed people
    are behind each modelled total. ``internal`` withholds nothing.
    ``jobs`` says whether the build ran with the job step on. ``state`` is the
    self-employment step's. With ``who``, only the rows of pay hold a modelled figure,
    and those only if the report is ``internal``.
    """
    who = _income_step(person, state)
    rows = [{"notice": INTERNAL}] if internal else []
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
            if jobs and row["name"] == "rsz_people_with_pay":
                rows[-1]["caveats"] = [PEOPLE_WITH_JOBS]
            if row["measure"] == TAX:
                rows[-1]["leaves_out"] = list(TAX_LEAVES_OUT)
            elif row["measure"] == TOTAL_TAX:
                rows[-1]["label"] = (
                    "income tax on work income and state pensions, "
                    "each person assessed alone"
                )
                rows[-1]["caveats"] = [
                    TAX_SOURCE + " The model covers residents' work income and state "
                    "pensions. For pensioners with self-employment profit or loss, "
                    "it takes the higher of two calculations: one leaves out the "
                    "pension, the other the profit or loss.",
                    *TAX_CAVEATS,
                    "Our figure includes the corrections for self-employed people. "
                    "self_employment_corrections holds the tax on work income alone, "
                    "so don't subtract it from this figure.",
                ]
                rows[-1]["leaves_out"] = [
                    "private pensions, unemployment, sickness and other "
                    "replacement income",
                    *TAX_LEAVES_OUT[1:],
                ]
            amounts = one_per_person(
                row["measure"], person[row["measure"]], len(person), signed=True
            )
            if state == SELF_INCOME:
                if row["measure"] == SELF_EMPLOYMENT:
                    rows[-1].update(
                        label="Belgian gross self-employment income before social contributions",
                        caveats=[
                            "The Planning Bureau's net mixed income is a different concept. It includes returns on capital."
                        ],
                    )
                rows[-1].update(
                    dict.fromkeys(("modelled", "difference", "ratio"), WITHHELD)
                )
            elif who and row["measure"] not in (PAY, "people_with_pay"):
                money = row["measure"] == SELF_EMPLOYMENT
                if money and row["model"] != 0:
                    raise ValueError(
                        f"The comparison {row['name']} holds self-employment income, "
                        "though this build gives the rules none."
                    )
                rows[-1].update(
                    dict.fromkeys(
                        ("modelled", "difference", "ratio"),
                        OFF_MONEY if money else NOT_SHOWN,
                    ),
                    caveats=[WHO_REASON],
                )
            elif not internal and small(amounts):
                # The published total and either of the others give the modelled one.
                rows[-1].update(
                    dict.fromkeys(("modelled", "difference", "ratio"), WITHHELD)
                )
    return public_copy(rows, PUBLIC_ROWS) if who and not internal else rows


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


def couple_counts(person, weights, *, internal=False):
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
    couples = dict.fromkeys(counts, 0)
    for one, other in partner_of.items():
        if one == other or partner_of.get(other) != one:
            raise ValueError(f"Person {one}'s partner doesn't name them back.")
        if one > other:
            continue
        if weight_of[one] != weight_of[other]:
            raise ValueError(f"Person {one} and their partner have different weights.")
        both = says_married[one] + says_married[other]
        names = ["partner_couples"]
        if both == 2:
            names.append("married_couples")
        elif both == 1:
            names.append("one_sided_marriages")
        for name in names:
            counts[name] += weight_of[one]
            couples[name] += 1
    if internal:
        return counts

    def few(number):
        # Each couple is two surveyed people.
        return 0 < 2 * number < SMALLEST_GROUP

    held = {name for name, number in couples.items() if few(number)}
    # All couples less the shown kinds leaves the withheld ones and those where
    # neither partner is married. If they are few, the total goes too.
    shown = {"married_couples", "one_sided_marriages"} - held
    if few(couples["partner_couples"] - sum(couples[name] for name in shown)):
        held.add("partner_couples")
    return {name: WITHHELD if name in held else counts[name] for name in counts}


# A loss is below zero, and so is a tax refund.
SIGNED = {SELF_EMPLOYMENT, TAX, TAX_BEFORE, TAX_BEFORE_CREDIT}
CENT = 0.01


def corrections(values, person_ids, weights, under_18, may_owe_none, *, internal=False):
    """Old and new contributions and tax side by side, and who gets the credit.

    ``values`` has one array per column. ``may_owe_none`` marks a secondary activity
    and a pensioner: only they have a threshold below which nothing is due. Everybody
    else owes at least the minimum. A person whose amounts don't fit together is
    refused by id. ``internal`` withholds nothing.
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
        (
            (new == 0) & ~may_owe_none,
            "is self-employed as a main activity and owes no contributions",
        ),
    ):
        if wrong.any():
            raise ValueError(f"Person {person_ids[int(np.argmax(wrong))]} {message}.")

    def total(column, mask=slice(None)):
        return float((column[mask] * weights[mask]).sum())

    # Just above a threshold the solver finds costs, but the rule charges nothing.
    uncharged = (new == 0) & (costs > 0)
    figures = {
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
    if internal:
        return figures

    def changed(one, other):
        # Every difference counts, because the totals hold it, however small.
        return one != other

    # Who is behind each figure. The names that figures lacks are not shown, but a
    # subtraction gives them.
    by_contributions = ("income_tax", "by_contributions")
    under_18_change = ("under_18", "difference")
    behind = {
        ("contributions", "before"): old,
        ("contributions", "after"): new,
        ("contributions", "difference"): changed(old, new),
        ("income_tax", "before"): old_tax,
        ("income_tax", "after_contributions"): middle,
        ("income_tax", "after_credit"): tax,
        ("income_tax", "difference"): changed(old_tax, tax),
        by_contributions: changed(old_tax, middle),
        ("credit", "total"): credit,
        ("credit", "people"): credit,
        ("just_above_a_threshold", "people"): uncharged,
        ("just_above_a_threshold", "most_they_could_owe"): uncharged,
        ("under_18", "before"): under_18 & (old > 0),
        ("under_18", "after"): under_18 & (new > 0),
        under_18_change: under_18 & changed(old, new),
    }
    held = {name for name, group in behind.items() if small(group)}
    # Children who paid before are one group, also when none of them pays now.
    if ("under_18", "before") in held:
        held.add(("under_18", "after"))
    # The figure to withhold first comes first. What the report also gives
    # elsewhere comes last.
    links = [
        tuple(("contributions", key) for key in ("before", "difference", "after")),
        tuple(("income_tax", key) for key in ("before", "difference", "after_credit")),
        (
            ("income_tax", "after_contributions"),
            ("credit", "total"),
            ("income_tax", "after_credit"),
        ),
    ]
    # A figure that isn't shown matters only when its group is small.
    if by_contributions in held:
        links.append(
            (
                ("income_tax", "before"),
                ("income_tax", "after_contributions"),
                by_contributions,
            )
        )
    if under_18_change in held:
        links.append((("under_18", "before"), ("under_18", "after"), under_18_change))
    held = withhold_linked(held, links)
    return {
        block: {
            key: WITHHELD if (block, key) in held else figure
            for key, figure in row.items()
        }
        for block, row in figures.items()
    }


def work_income_totals(person, weights, *, state, internal=False):
    """Totals with no published row, each with its label and caveats.

    ``person`` has the graph's columns. ``weights`` are each person's household
    weight, in the same order. ``internal`` withholds nothing, and puts a notice
    first. ``state`` is the self-employment step's. With ``who``, no figure of
    contributions or tax is written, and no other one unless the report is
    ``internal``.
    """
    who = _income_step(person, state)
    # With the state "who" a public report leaves every figure out at the end.
    everything = internal or who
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

    def shown(figure, *groups):
        few = any(small(group) for group in groups)
        return WITHHELD if few and not internal else figure

    flags = [RECEIPT, SECONDARY]
    if missing := [name for name in flags if name not in person]:
        raise ValueError(f"The person table has no {missing}.")
    if person[flags].isna().any(axis=None):
        raise ValueError(f"Somebody has no value for one of {flags}.")
    corrected = corrections(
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
        person[flags].to_numpy(dtype=bool).any(axis=1),
        # With the state "who" this only checks each person. Nothing of it is written.
        internal=everything,
    )
    payers = held(PAY), held("people_with_pay")
    couples = couple_counts(person, weights, internal=everything)
    if state == SELF_INCOME:
        rows = {
            name: {"label": text["label"], "value": WITHHELD}
            for name, text in TOTALS.items()
        }
        rows["self_employed_contributions"]["label"] = (
            "Personal contributions on main and side activities"
        )
        rows["self_employment_corrections"]["check"] = "pass"
        return {"notice": INTERNAL, **rows} if internal else rows
    if who:
        if (np.abs(held(TAX_BEFORE) - held(TAX_BEFORE_CREDIT)) > CENT).any():
            raise ValueError(
                "The corrections for self-employed people change somebody's tax, "
                "though this build gives the rules no self-employment."
            )
        rows = {
            name: {"value": NOT_SHOWN, "label": text["label"], "caveats": [WHO_REASON]}
            for name, text in TOTALS.items()
        }
        rows["under_18"]["value"] = {
            SELF_EMPLOYMENT: OFF_MONEY,
            SELF_EMPLOYED: NOT_SHOWN,
            TAX: NOT_SHOWN,
        }
        mean = "mean_pay_per_person_with_pay"
        for name, value in {mean: pay / people, **couples}.items():
            rows[name] = {"value": value, **TOTALS[name]}
        rows["no_self_employment"] = {
            "value": "pass",
            "kind": "check",
            "label": "The rules got no self-employment: gross income, costs, "
            "contributions, activity income and the credit are zero for everybody",
            "caveats": [WHO_REASON],
        }
        if not internal:
            return public_copy(rows, PUBLIC_TOTALS)
        return {"notice": INTERNAL, **rows}
    values = {
        "work_bonus": shown(total(BONUS), held(BONUS)),
        "self_employed_contributions": corrected["contributions"]["after"],
        "self_employment_corrections": corrected,
        "mean_pay_per_person_with_pay": shown(pay / people, *payers),
        "contributions_before_bonus_over_pay": shown(
            before / pay, held(BEFORE), *payers
        ),
        "under_18": {
            SELF_EMPLOYMENT: shown(
                total(SELF_EMPLOYMENT, under_18), held(SELF_EMPLOYMENT)[under_18]
            ),
            # The corrections give this figure too.
            SELF_EMPLOYED: corrected["under_18"]["after"],
            TAX: shown(total(TAX, under_18), held(TAX)[under_18]),
        },
        **couples,
    }
    rows = {name: {"value": value, **TOTALS[name]} for name, value in values.items()}
    return {"notice": INTERNAL, **rows} if internal else rows
