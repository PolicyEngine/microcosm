#!/usr/bin/env python3
"""Put Belgium's pension step beside the published figures.

``pensions_report`` takes finished tables and returns one dictionary: the marks, which
were fixed before any build, and the figures behind them. It fits nothing and changes
no figure. ``main`` reads the files named on its command line and writes one JSON file.
It finds no build by itself.

Every mark uses calibrated weights. The marital aims and the blind mark give
verdicts only, even internally, and M5 gives the published share only.
For other figures, ``--internal`` lifts that limit. Every verdict uses unrounded
figures. A mark whose columns or files are missing is ``not measured``.

The caller says whether the build says who is self-employed as main work (the state
``who``, ``income`` or ``off``), and the table is checked against it. With ``who`` that work counts
as a job from 62 on, as in the step's own queue, and US profits count for nothing. A
public report then holds verdicts only, and an internal one gives no figure of tax.

``civil_service_alternative`` tries another reading of civil servants' amounts. It is
for this report only, and it makes no rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from microcosm.build.transport.weight_quality import aggregate_source_weights
from microcosm.calibrate.solve import effective_sample_size
from microcosm.frame.concepts import MARITAL_STATUS_DOMAIN
from tools.build_be_additional_tax_rates import regional_rate
from tools.build_be_transport_graph import (
    COMMUNAL_RATE,
    FARM,
    GROSS_INCOME,
    HAS_PROFIT,
    JOB_FLAG,
    MAIN_WORK_FLAG,
    NONFARM,
    PAY,
    PENSION_AGE,
    PENSION_MAIN_WORK_AGE,
    REGIONS,
    SELF_INCOME,
    SELF_OFF,
    SELF_WHO,
)
from tools.check_be_pension_counts import (
    BANDS,
    BARRED,
    FAILED,
    INTERNAL_NOTICE,
    NOT_MEASURED,
    PASSED,
    PENSIONSTAT,
    RECORD_CLASSES,
    RECORD_VALUES,
    SEXES,
    STATBEL,
    WITHHELD_NOTICE,
    Book,
    Figure,
    add_common_arguments,
    age_band,
    group_totals,
    mark,
    number,
    pension_class,
    published_groups,
    ratio,
    share,
    total,
    withhold,
    write_new,
)
from tools.generate_be_target_references import (
    PENSION_AIMS,
    PENSION_COUNTS,
    PENSION_LIMITS,
    PENSION_STATUSES,
)
from tools.report_be_jobs import _published_counts as published_jobs
from tools.report_be_jobs import weights_in_order
from tools.report_be_work_income import (
    EACH,
    SELF_EMPLOYED,
    SELF_EMPLOYED_AMOUNTS,
    VERDICTS_NOTICE,
    WHO_REASON,
    check_no_self_employment,
    one_per_person,
    public_copy,
    self_employment_step,
    within,
)
from tools.report_be_work_income import TAX as TAX_S

YEAR = 2025
RECORD, STANDIN_CLASS = "us_pension_record", "pension_standin_class"
RECEIVES = "receives_legal_pension"
MONTHLY = "legal_pension_gross_monthly_cents"
ANNUAL = "legal_pension_gross_annual_cents"
STATE_S = "belgium_pit_self_employment_reduced_state_tax_after_autonomy_factor"
REGIONAL_S = "belgium_pit_self_employment_regional_additional_tax"
WITHHOLDING = "belgium_pit_pensioner_annual_social_withholding"
STATE_P = "belgium_pit_pensioner_reduced_state_tax_after_autonomy_factor"
#: Regional and communal tax together, because of the combined rate that P is given.
LOCAL_P = "belgium_pit_pensioner_local_additional_tax"
TAX_P = "belgium_pit_pensioner_federal_and_local_tax_before_withholding"
SHARE = "belgium_pit_pensioner_article_153_tax_share_attributable_to_pension_income"
TOTAL, FILE = "individual_income_tax_total", "income_tax_file"
BELOW_60 = 40_049

AFTER_THE_FILL = (
    "After the fill the count matches because it was made to. That is no evidence for "
    "the rule."
)
NO_PAST_WORK = (
    "This report never prints pensions by past occupation or education. Civil servants "
    "rank too low in the US order, so those figures would be wrong."
)
KNOWN_ERRORS = (
    "Working widows are taxed too much: at 63, with a pension of EUR 15,000 and pay of "
    "EUR 28,000, by EUR 1,168 a year (without the work bonus).",
    "Each partner is taxed alone and the marriage quotient is left out, so couples with "
    "one pension are taxed too much.",
    "The rules hold no 0.5% funeral levy on civil servants' retirement pensions, so "
    "marks 2 and 8 come out slightly low. Don't add it by hand.",
    "The rules use February 2025's contribution thresholds for January too. They were "
    "2% lower then.",
)
#: Mark K while the build says who is self-employed: a job as the step's queue counts it.
WHO_K = {
    "label": "Pensioners of 60 to 64 with a Belgian job or, from "
    f"{PENSION_MAIN_WORK_AGE} on, self-employment as main work",
    "note": f"Self-employment as main work counts as a job from {PENSION_MAIN_WORK_AGE} "
    "on, as in the step's own queue.",
}
#: The name of its line without and with that state.
K_LINES = {False: "with_a_belgian_job", True: "with_a_belgian_job_or_main_work"}
MARKS = {
    "H": {
        "label": "Barred people with a pension",
        "unit": "people",
        "passes_if": "None",
        "if_it_misses": "Stop",
        "source": None,
    },
    "I": {
        "label": "Pensioners from 60 in each region (mostly an aim)",
        "note": (
            "I checks the weights, the marital mix and five national cells. "
            "Never married women from 65 share one rate per age band across regions. "
            "On Belgian residents, an order independent of region would raise the "
            "Brussels total by about 0.75%. Extreme shifts range from -7.0% to "
            "+2.7% in Brussels, -0.5% to +0.5% in Flanders and -1.6% to +0.6% "
            "in Wallonia. Mark I decides. Never change a rate to fix a miss."
        ),
        "unit": "people, with the distance and the limit in percent",
        "passes_if": "Within 5%",
        "if_it_misses": "Fix by fitting, later",
        "source": PENSIONSTAT,
    },
    "J": {
        "label": "The share of residents who are pensioners, by sex and age band",
        "note": "An aim for men. For women it also reflects the marital mix.",
        "unit": "percent, with the distance and the limit in percent of the rate",
        "passes_if": "Within 8% in each of the 12 cells",
        "if_it_misses": "Report. Don't fit",
        "source": f"{PENSIONSTAT}, over {STATBEL}",
    },
    "K": {
        "label": "Pensioners of 60 to 64 with a Belgian job",
        "unit": "percent",
        "passes_if": "At most 10%",
        "if_it_misses": "Review the rule",
        "source": None,
    },
    "widowed_women": {
        "label": "The widowed among women pensioners from 65",
        "unit": "percent, with the distance in points",
        "passes_if": None,
        "if_it_misses": None,
        "source": PENSIONSTAT,
        "note": "No limit, so no verdict. Other marks took its place.",
    },
    "weights": {
        "label": "The spread of the weights, added up by surveyed household",
        "unit": "times the median, and households",
        "passes_if": "Largest to median at most 5, effective sample at least 3,000",
        "if_it_misses": "Report",
        "source": None,
    },
}
TAX_MARKS = {
    "1": {
        "label": "Total income tax",
        "unit": "EUR million",
        "passes_if": None,
        "if_it_misses": "Above 0.95 of the published total: look for a wrong reason "
        "first. Known pieces are missing",
        "source": "National Bank of Belgium (NBB.Stat), 2025: withholding on pay, "
        "pensions and benefits (63,890.7), advance payments (1,602.4) and net "
        "assessments (1,852.2). Beside it Eurostat's D51A_C1, provisional, which also "
        "holds tax on interest and dividends and the special social contribution",
        "note": "Held out. No pass mark.",
    },
    "2": {
        "label": "Contributions plus tax, over the pension, for people whose only "
        "income is a pension",
        "unit": "percent of the gross pension",
        "passes_if": "13% to 20%",
        "if_it_misses": "Stop and find out why before anyone reads a tax figure",
        "source": f"{PENSIONSTAT}: 15.8%, from EUR 2,076.68 gross and EUR 1,748.95 net "
        "a month",
    },
    "3": {
        "label": "Mark 2 again, on the run pension_credits_off",
        "unit": "percent of the gross pension",
        "passes_if": "It fails mark 2: it is outside 13% to 20%",
        "if_it_misses": "Mark 2 can't tell right from wrong. Replace it",
        "source": None,
    },
    "4": {
        "label": "The tax that this change adds, from both files' totals",
        "unit": "EUR billion",
        "passes_if": "EUR 8.0 billion to 11 billion",
        "if_it_misses": "Review the pension amounts, then the rates",
        "source": None,
    },
    "5": {
        "label": "Each region's share of the tax",
        "unit": "percent, with the distance and the limit in points",
        "passes_if": "Within 3 points",
        "if_it_misses": "Report",
        "source": "Statbel, income of 2024",
    },
    "6": {
        "label": "A gate: people with pay, against the job step's employees",
        "unit": "people, with the distance and the limit in percent",
        "passes_if": "Within 5%",
        "if_it_misses": "Don't read mark 1",
        "source": "ONSS table 6, average of the four quarter ends of 2025, from the job "
        "step's rows",
    },
    "7": {
        "label": "Regional tax over State tax",
        "unit": "percent",
        "passes_if": "The region's rate, to the thousandth of a percent in which the "
        "rate is stated",
        "if_it_misses": "Stop and find out why before anyone reads a tax figure",
        "source": "additional_tax_rates.json",
        "note": "Among people who owe State tax. For pensioners, the file's local tax "
        "holds regional and communal tax together, so the regional part is worked out: "
        "(1 + local / State) / (1 + communal rate) - 1.",
    },
    "8": {
        "label": "Contributions over pensions",
        "unit": "percent of the gross pension",
        "passes_if": None,
        "if_it_misses": "As mark 2, once it has a limit",
        "source": None,
        "note": "The limit comes with the real bands.",
    },
}
_PUBLIC_MARKS = {
    EACH: {
        **dict.fromkeys(("label", "unit", "passes_if", "if_it_misses")),
        **dict.fromkeys(("source", "note", "verdict")),
        "lines": {EACH: dict.fromkeys(("name", "published", "limit", "verdict"))},
    }
}
#: All that a public report holds while the build says who is self-employed.
WHO_PUBLIC = {
    **dict.fromkeys(("notice", "state", "notes")),
    "marks": {**_PUBLIC_MARKS, "M6": {"verdict": None}},
    "tax": {
        **dict.fromkeys(("before_reading", "known_errors", "missing_columns")),
        "marks": _PUBLIC_MARKS,
    },
}
WITHHELD_RANGE = (13, 20)
ADDED_TAX = (8.0, 11)
BANK_TOTAL, EUROSTAT_TOTAL = 67_345.3, 75_672.7
TAX_BY_REGION = {"BE1": 8.7, "BE2": 64.1, "BE3": 27.1}
#: EUR a month, all from PensionStat.
AVERAGES = {
    "female": 1_957.69,
    "male": 2_374.95,
    "BE1": 1_970.78,
    "BE2": 2_180.34,
    "BE3": 2_156.41,
}
MONTHLY_TOTAL = 5_196.0
NOT_TOO_HIGH = "This isn't above 0.95 of the National Bank's total."
TOO_HIGH = (
    "This is above 0.95 of the National Bank's total. Look for a wrong reason first: "
    "known pieces are missing."
)


def _yes_or_no(table, name):
    if table[name].isna().any():
        raise ValueError(f"{name} has empty rows.")
    values = table[name].to_numpy()
    if not np.isin(values, [True, False]).all():
        raise ValueError(f"{name} must be true or false for everybody.")
    return values.astype(bool)


def _state(person, credits_off, state):
    """Whether the build says who is self-employed. Both tables must be of that state.

    With ``who`` each must hold every amount of self-employment, zero for everybody.
    """
    tables = {"person": person, "pension_credits_off": credits_off}
    for name, table in tables.items():
        if table is None:
            continue
        self_employment_step(table, state, SELF_EMPLOYED_AMOUNTS, name)
        if state == SELF_INCOME and TOTAL in table and HAS_PROFIT not in table:
            raise ValueError(f"The {name} table lacks the Belgian profit flag.")
        if state == SELF_WHO:
            check_no_self_employment(table, name)
    return state != SELF_OFF


def _people(person, who, *, income=False):
    """What the marks read of the person table. Refuse a table that the step can't give."""
    count = len(person)

    def numbers(name, signed=False):
        return one_per_person(name, person[name], count, signed=signed)

    def refuse(wrong, what):
        if wrong.any():
            raise ValueError(f"Some people {what}.")

    region = pd.Index(REGIONS).get_indexer(person["region_nuts1"])
    sex = pd.Index(SEXES).get_indexer(person["sex"])
    if (region < 0).any() or (sex < 0).any():
        raise ValueError("The person table holds an unknown region or sex.")
    if not person["person_id"].is_unique:
        raise ValueError("The person table holds somebody twice.")
    age, record = numbers("age"), person[RECORD].to_numpy(dtype=object, na_value=None)
    refuse(~np.isin(record, RECORD_VALUES), f"have an unknown {RECORD}")
    status = person["labour_force_status"].to_numpy(dtype=object, na_value=None)
    receives, job = _yes_or_no(person, RECEIVES), _yes_or_no(person, JOB_FLAG)
    code = numbers(STANDIN_CLASS).astype(int)
    main = np.zeros(count, dtype=bool)
    if who:
        main = _yes_or_no(person, MAIN_WORK_FLAG)
        refuse(job & main, "have both a Belgian job and self-employment as main work")
    # What the step's queue takes for a job.
    counted = job | (main & (age >= PENSION_MAIN_WORK_AGE))
    refuse(receives & (age < 60), "under 60 have a pension, and no figure covers them")
    refuse(
        code != pension_class(age, record, status, counted),
        f"have a {STANDIN_CLASS} that the step's rule doesn't give",
    )
    if income:
        profit = numbers(GROSS_INCOME)
        own = _yes_or_no(person, HAS_PROFIT) if HAS_PROFIT in person else profit > 0
    else:
        nonfarm, farm = numbers(NONFARM[1], signed=True), numbers(FARM[1], signed=True)
        profit = np.zeros(count) if who else nonfarm + farm
        own = np.zeros(count, dtype=bool) if who else (nonfarm != 0) | (farm != 0)
    marital = person["legal_marital_status"].to_numpy(dtype=object, na_value=None)
    refuse(
        ~np.isin(marital, MARITAL_STATUS_DOMAIN), "have an unknown legal_marital_status"
    )
    return SimpleNamespace(
        who=who,
        everyone=np.ones(count, dtype=bool),
        age=age,
        band=age_band(age),
        region=region,
        sex=sex,
        code=code,
        receives=receives,
        employed=status == "employed",
        job=counted,
        pay=numbers(PAY[1]),
        profit=profit,
        own=own,
        works=job | main | own,
        widowed=marital == "widowed",
        # Belgium counts separated people as married until the divorce.
        married=np.isin(marital, PENSION_STATUSES["married"].values),
        never_married=marital == "never_married",
    )


def _count_lines(book, people, pensioners, residents):
    """The US records alone, the marks on who has a pension, and what has no mark."""
    from_60 = people.band >= 0
    recorded = np.isin(people.code, RECORD_CLASSES)
    receives, from_65 = people.receives, people.age >= 65
    women, men = (people.sex == at for at in range(len(SEXES)))
    regions = [people.region == at for at in range(len(REGIONS))]
    young = receives & (people.age < 65)

    def against(name, who, count, **more):
        return book.line(
            name, number(who), published=float(count), apart="percent", **more
        )

    first = {
        "label": "Pensioners by the US records alone, beside Belgium's count",
        "source": PENSIONSTAT,
        "note": AFTER_THE_FILL,
        "lines": [
            against("from_60", recorded, pensioners.sum()),
            *(
                against(name, recorded & (people.sex == at), pensioners[:, at].sum())
                for at, name in enumerate(SEXES)
            ),
        ],
    }
    lines = {
        "H": [
            book.line(
                "people",
                number(receives & (people.code == BARRED)),
                rule="at most",
                limit=0,
            )
        ],
        "I": [
            against(
                name, receives & here, pensioners[at].sum(), rule="distance", limit=5
            )
            for at, (name, here) in enumerate(zip(REGIONS, regions, strict=True))
        ],
        "J": [],
        "K": [
            book.line(
                K_LINES[people.who],
                share(people.job, young),
                rule="at most",
                limit=10,
            ),
            book.line("employed_at_the_us_interview", share(people.employed, young)),
        ],
        "widowed_women": [
            book.line(
                "women",
                share(people.widowed, receives & from_65 & women),
                published=37.6,
                apart="points",
            )
        ],
    }
    # A count that isn't zero, however small its weight, is a miss.
    lines["H"][0]["verdict"] = (
        FAILED if (receives & (people.code == BARRED)).any() else PASSED
    )
    mix = []
    for at, sex in enumerate(SEXES):
        same = people.sex == at
        for place, (name, *_) in enumerate(BANDS):
            cell = same & (people.band == place)
            residents_ = residents[:, at]
            lines["J"].append(
                book.line(
                    f"{sex}__{name}",
                    share(receives, cell),
                    published=float(
                        100
                        * pensioners[:, at, place].sum()
                        / residents_[:, place].sum()
                    ),
                    apart="percent",
                    rule="distance",
                    limit=8,
                )
            )
            mix.append(
                book.line(
                    f"{sex}__{name}",
                    share(cell, same & from_60),
                    published=float(
                        100 * residents_[:, place].sum() / residents_.sum()
                    ),
                    apart="points",
                )
            )
    for group in (receives, recorded, from_60 & ~receives, from_60):
        book.also([group & here for here in regions])
        book.also(
            [
                group & (people.sex == at) & (people.band == place)
                for at in range(len(SEXES))
                for place in range(len(BANDS))
            ]
        )
    without = from_65 & ~receives
    more = [
        book.line(
            "widowed_among_men_pensioners_from_65",
            share(people.widowed, receives & from_65 & men),
            published=11.4,
            apart="points",
            source=PENSIONSTAT,
        ),
        book.line("pensioners_who_work", number(receives & people.works)),
        book.line("of_pensioners_who_work", share(people.works, receives)),
        book.line("from_65_without_a_pension_who_work", number(without & people.works)),
        book.line(
            "of_people_from_65_without_a_pension_who_work",
            share(people.works, without),
        ),
    ]
    return first, lines, mix, more


def _surveyed(person, among):
    """Regional copies of a surveyed person have the same seed."""
    if "take_up_seed" not in person or person["take_up_seed"].isna().any():
        raise ValueError("The person table needs everybody's take_up_seed.")
    return person.loc[among, "take_up_seed"].nunique()


def _reading(value, published, limit):
    if value is None:
        return NOT_MEASURED
    return "pass" if within(abs(value - published), limit) else "miss"


def _older_aim(label, people, weights, among, published, residents):
    """Read the same five rates first at model ages, then at Belgian ages."""
    raw = share(people.receives, among).at(weights)
    bands = [
        share(people.receives, among & (people.band == index)).at(weights)
        for index in range(1, len(BANDS))
    ]
    adjusted = None if None in bands else np.average(bands, weights=residents)
    first, second = (_reading(value, published, 5) for value in (raw, adjusted))
    verdicts = {first, second}
    if "miss" in verdicts:
        verdict = "miss"
    elif NOT_MEASURED in verdicts:
        verdict = NOT_MEASURED
    else:
        verdict = "pass"
    result = {
        "label": label,
        "passes_if": f"Within 5 points of the published {published:.1f}%, both ways",
        "source": f"{PENSIONSTAT}; {STATBEL}",
        "lines": [
            {"name": "model_ages", "verdict": first},
            {"name": "belgian_ages", "verdict": second},
        ],
        "verdict": verdict,
    }
    if verdicts == {"pass", "miss"}:
        result["note"] = "The readings disagree because of the age mix."
    return result


def _aims(person, people, weights, groups):
    """M1 shares rows with divorced women, so its benchmark needs the source split."""
    women = people.sex == SEXES.index("female")
    older = women & (people.age >= 65)
    young = women & (people.band == 0) & people.widowed
    widow = PENSION_STATUSES["widowed"].code - 1
    widows = [
        sum(PENSION_COUNTS[region, "female", band][widow][1] for region in REGIONS)
        for band, *_ in BANDS[1:]
    ]

    def published(group, bands):
        return np.array(
            [
                [groups[region, "female", band, group] for region in REGIONS]
                for band, *_ in bands
            ]
        ).sum(axis=1)

    married = published("married", BANDS[1:])
    wives, residents = married.sum(axis=0)
    paid, total = published("widowed", BANDS[:1])[0]
    m3 = NOT_MEASURED
    if _surveyed(person, young) >= 100:
        m3 = _reading(share(people.receives, young).at(weights), 100 * paid / total, 10)
    return {
        "M1": _older_aim(
            "Widows from 65 with a pension (an aim)",
            people,
            weights,
            older & people.widowed,
            100 * 423_443 / 432_833,
            widows,
        ),
        "M2": _older_aim(
            "Married women from 65 with a pension (an aim)",
            people,
            weights,
            older & people.married,
            100 * wives / residents,
            married[:, 1],
        ),
        "M3": {
            "label": "Widows of 60 to 64 with a pension (an aim)",
            "passes_if": f"Within 10 points of the published {100 * paid / total:.1f}%, "
            "with at least 100 different surveyed widows",
            "source": f"{PENSIONSTAT}; {STATBEL}",
            "verdict": m3,
        },
    }


# The earlier plan already named ages 60 and 61. Never reconstruct the age
# or marriage comparisons from preview records or the donor check. Read M6
# only on the first pension build, on the main stream.
def published_men_gap():
    """M6's published figure in points, from the same counts as the rates.

    Never married men and husbands from 65: each one's share with a pension, less what
    all men's rate in their region and age band would give them.
    """
    paid, expected, residents = np.zeros(2), np.zeros(2), np.zeros(2)
    for (_, sex, band), counts in PENSION_COUNTS.items():
        if sex != "male" or band == "60_64":
            continue
        cell = np.array(counts, dtype=float)
        one, both = cell.sum(axis=0)
        paid += cell[:2, 0]
        residents += cell[:2, 1]
        expected += cell[:2, 1] * one / both
    single, husbands = 100 * (paid - expected) / residents
    return single - husbands


def _men_verdict(person, people, weights):
    """M6 compares departures from each man's own cell rate, at calibrated weights."""
    men = (people.sex == SEXES.index("male")) & (people.age >= 65)
    single, husbands = men & people.never_married, men & people.married
    if _surveyed(person, single) < 1_000:
        return NOT_MEASURED
    if not weights[single].sum() or not weights[husbands].sum():
        return NOT_MEASURED
    # Include widowers and divorced men when measuring the common rate.
    expected = np.zeros(len(person))
    for region in range(len(REGIONS)):
        for band in range(1, len(BANDS)):
            cell = men & (people.region == region) & (people.band == band)
            if weights[cell].sum():
                expected[cell] = np.average(
                    people.receives[cell], weights=weights[cell]
                )

    def departure(group):
        return np.average(
            people.receives[group] - expected[group], weights=weights[group]
        )

    gap = 100 * (departure(single) - departure(husbands))
    return _reading(gap, published_men_gap(), 3)


def _couples(book, person, people):
    """Couples of whom one has a pension. Each counts once, by its first partner."""
    ids = pd.Index(person["person_id"])
    partner = person["partner_person_id"]
    paired = partner.notna().to_numpy()
    at = np.full(len(person), -1)
    at[paired] = ids.get_indexer(partner[paired].astype(ids.dtype))
    if (at[paired] < 0).any() or (at[at[paired]] != np.flatnonzero(paired)).any():
        raise ValueError("Some people's partner doesn't name them back.")
    one = paired & (people.receives != people.receives[at])
    first = np.arange(len(person)) < at
    figure = number(one & first)
    # The step's own groups are people. A couple isn't one of them.
    figure.behind = {"couples": [one & first]}
    couples = book.line("couples_with_one_pension", figure)
    # An earlier rule's verdict was read on these US records. A second figure beside it
    # could show the few couples between the two, so the model's is never printed.
    m5 = mark(
        {
            "label": "Husbands from 75 with a pension whose wife has none (a weak check)",
            "note": (
                "Published only. The model's figure isn't shown, and there is no "
                "verdict. The published share counts husbands paid at the household "
                "rate."
            ),
            "source": PENSIONSTAT,
        },
        [
            {
                "name": "wife_without_a_pension",
                "published": 100 * 112_169 / 304_755,
                "limit": None,
                "verdict": None,
            }
        ],
    )
    return couples, m5


def _three_groups(book, person, people):
    """People whom the self-employed rules charge in a way that section 8.3 describes."""
    texts = {
        "pension_and_profit_under_pension_age": "The rules charge the main tariff with "
        "its minimum, or the second-activity tariff with pay. The law says 14.70%, and "
        "nothing under EUR 3,763.51.",
        "profit_and_no_pension_past_pension_age": "The rules charge the main tariff "
        "with its minimum all year. The law had no minimum until the fourth quarter of "
        "2025.",
        "pension_profit_and_pay_past_pension_age": "14.70% is right. The rules give it "
        "only because these people don't count as having a second activity.",
    }
    if missing := [name for name in (PENSION_AGE, SELF_EMPLOYED) if name not in person]:
        return {
            name: {
                "people": NOT_MEASURED,
                "contributions": NOT_MEASURED,
                "note": text,
                "missing_columns": missing,
            }
            for name, text in texts.items()
        }
    if people.who:
        # The rules get no self-employment income, so nobody can be in these groups.
        # A zero would look like a result.
        return {
            name: {
                "people": NOT_MEASURED,
                "contributions": NOT_MEASURED,
                "note": text,
            }
            for name, text in texts.items()
        }
    past, profit = _yes_or_no(person, PENSION_AGE), people.profit > 0
    owed = one_per_person(SELF_EMPLOYED, person[SELF_EMPLOYED], len(person))
    groups = (
        ~past & profit & people.receives,
        past & profit & ~people.receives,
        past & profit & people.receives & (people.pay > 0),
    )
    return {
        name: {
            "people": book.line("people", number(who)),
            "contributions": book.line(
                "contributions, EUR a year",
                total(owed, who, "self-employed contributions"),
            ),
            "note": text,
        }
        for (name, text), who in zip(texts.items(), groups, strict=True)
    }


def _spread(book, person, household, weights):
    """The weights of surveyed households, as the build's own two checks add them up."""
    ids = pd.Index(household["household_id"])
    home = (
        ids.get_indexer(person["person_household_id"])
        if ids.is_unique
        else np.array([-1])
    )
    if (home < 0).any():
        raise ValueError("The household table must hold each person's household once.")
    if "source_household_id" not in household:
        return []
    sources = household["source_household_id"].to_numpy(dtype=object)
    present = np.unique(home)

    def held(values):
        by_home = np.zeros(len(household))
        by_home[home] = values
        if (by_home[home] != values).any():
            raise ValueError("People of one household have different weights.")
        return aggregate_source_weights(by_home[present], sources[present])

    def largest(values):
        summed = held(values)
        above = summed[summed > 0]
        return float(above.max() / np.median(above)) if len(above) else None

    def effective(values):
        return float(effective_sample_size(held(values)))

    totals = pd.Series(held(weights["calibrated"]), pd.unique(sources[present]))
    # The largest weight is one household's.
    heaviest = sources[home] == totals.idxmax()
    everyone = np.ones(len(person), dtype=bool)
    return [
        book.line(
            "effective_sample",
            Figure(effective, {"weights": [everyone]}),
            rule="at least",
            limit=3_000,
        ),
        book.line(
            "largest_to_median",
            Figure(largest, {"weights": [heaviest]}),
            rule="at most",
            limit=5,
        ),
    ]


# ---------------------------------------------------------------------------
# Amounts and tax
# ---------------------------------------------------------------------------


def _missing(person, *names):
    return [name for name in names if name not in person]


def _amounts(book, person, people):
    """Monthly pensions beside PensionStat's. Nothing here has a limit."""
    notes = [
        "Averages by sex test only the mapping: the amounts are drawn for each sex "
        "apart.",
        NO_PAST_WORK,
    ]
    if missing := _missing(person, MONTHLY):
        return {"lines": NOT_MEASURED, "missing_columns": missing, "notes": notes}
    monthly = one_per_person(MONTHLY, person[MONTHLY], len(person)) / 100
    if (people.receives != (monthly > 0)).any():
        raise ValueError(f"In some rows, {RECEIVES} and {MONTHLY} disagree.")
    ones = np.ones(len(person))
    groups = {
        **{name: people.sex == at for at, name in enumerate(SEXES)},
        **{name: people.region == at for at, name in enumerate(REGIONS)},
    }
    lines = [
        book.line(
            "total, EUR million a month",
            total(monthly, people.receives, "pension", 1e-6),
            published=MONTHLY_TOTAL,
            apart="percent",
        ),
        *(
            book.line(
                f"average, {name}, EUR a month",
                ratio(monthly, ones, people.receives & who, ("pension", "people")),
                published=AVERAGES[name],
                apart="percent",
            )
            for name, who in groups.items()
        ),
    ]
    book.also(
        [people.receives & (people.region == at) for at in range(len(REGIONS))],
        "pension",
    )
    return {"source": PENSIONSTAT, "lines": lines, "notes": notes}


TAX_COLUMNS = (ANNUAL, TAX_S, TAX_P, TOTAL, FILE)


def _taxes(person, people):
    """The tax columns. Refuse a total that isn't the one the step's rule takes."""

    def numbers(name, signed=False):
        return one_per_person(name, person[name], len(person), signed=signed)

    tax_s, tax_p, tax = (numbers(name, signed=True) for name in (TAX_S, TAX_P, TOTAL))
    takes_p = people.receives & (~people.own | (tax_p >= tax_s))
    named = person[FILE].to_numpy(dtype=object, na_value=None)
    wrong = (tax != np.where(takes_p, tax_p, tax_s)) | (
        named != np.where(takes_p, "P", "S")
    )
    if wrong.any():
        raise ValueError(
            f"In some rows, {TOTAL} or {FILE} isn't what the step's rule gives."
        )
    gross = numbers(ANNUAL) / 100
    if (people.receives != (gross > 0)).any():
        raise ValueError(f"In some rows, {RECEIVES} and {ANNUAL} disagree.")
    return SimpleNamespace(
        gross=gross, tax=tax, tax_s=tax_s, takes_p=takes_p, columns=numbers
    )


def _withheld_share(book, person, people, taxes, rule):
    """Marks 2 and 3: what leaves a pension, for people with no other income."""
    only = people.receives & (people.pay == 0) & ~people.own
    taken = taxes.columns(WITHHOLDING) + taxes.tax
    return book.line(
        "contributions_plus_tax",
        ratio(taken, taxes.gross, only, ("contributions and tax", "pension"), 100),
        published=15.8,
        apart="points",
        rule=rule,
        limit=list(WITHHELD_RANGE),
    )


def _regional_lines(book, person, people, taxes, tax_rates):
    """Mark 7, for each region and each tax file."""
    others = {name: taxes.columns(name) for name in (STATE_S, REGIONAL_S)}
    state_p, local_p = taxes.columns(STATE_P), taxes.columns(LOCAL_P)
    # Take the communal rate out again, person by person.
    regional_p = (state_p + local_p) / (1 + taxes.columns(COMMUNAL_RATE)) - state_p
    lines = []
    for at, region in enumerate(REGIONS):
        rate = float(100 * regional_rate(tax_rates, region, YEAR))
        for name, who, regional, state in (
            ("everybody_else", ~people.receives, others[REGIONAL_S], others[STATE_S]),
            ("pensioners", people.receives, regional_p, state_p),
        ):
            among = who & (people.region == at) & (state > 0)
            lines.append(
                book.line(
                    f"{region}, {name}",
                    ratio(
                        regional,
                        state,
                        among,
                        (f"regional, {name}", f"State, {name}"),
                        100,
                    ),
                    published=rate,
                    apart="points",
                    rule="same to 0.001",
                )
            )
    return lines


def _credits_off(person, credits_off):
    """Refuse a table that isn't the run without credits of these same people."""
    if missing := _missing(credits_off, *TAX_COLUMNS, WITHHOLDING, SHARE):
        raise ValueError(f"The pension_credits_off table lacks {missing}.")
    for name in ("person_id", RECEIVES, ANNUAL):
        if not np.array_equal(credits_off[name], person[name]):
            raise ValueError(f"The pension_credits_off table has another {name}.")
    share_ = one_per_person(SHARE, credits_off[SHARE], len(credits_off))
    if (share_ != 0).any():
        raise ValueError(
            f"The pension_credits_off table has rows with a "
            f"{SHARE}. That run writes 0 for everyone. Is it the main run's?"
        )


def _tax_lines(book, person, people, *, credits_off, tax_rates, employees):
    """The lines of each tax mark. A mark that lacks something has none."""
    lines = {name: [] for name in TAX_MARKS}
    left_out = {
        "self_employment_profit_left_out": NOT_MEASURED,
        "self_employment_loss_left_out": NOT_MEASURED,
        "pension_left_out": NOT_MEASURED,
    }
    if employees is not None:
        lines["6"] = [
            book.line(
                "people_with_pay",
                number(people.pay > 0),
                published=float(employees),
                apart="percent",
                rule="distance",
                limit=5,
            )
        ]
    if _missing(person, *TAX_COLUMNS):
        if credits_off is not None:
            raise ValueError("The person table lacks tax that the other run has.")
        return lines, left_out
    taxes = _taxes(person, people)
    everyone = total(taxes.tax, people.everyone, "tax", 1e-6)
    lines["1"] = [
        book.line(name, everyone, published=published, over_published=NOT_MEASURED)
        for name, published in (
            ("beside the National Bank", BANK_TOTAL),
            ("beside Eurostat's D51A_C1", EUROSTAT_TOTAL),
        )
    ]
    for line in lines["1"]:
        line["over_published"] = line["model"] / line["published"]
        book.keep(line, ["over_published"], everyone.behind)
    model = lines["1"][0]["model"]
    low = within(model, 0.95 * BANK_TOTAL)
    lines["1"][0]["warning"] = NOT_TOO_HIGH if low else TOO_HIGH
    # The warning says how high the total is, so it goes with the total.
    book.keep(lines["1"][0], ["warning"], everyone.behind)
    lines["4"] = [
        book.line(
            "added_tax",
            total(taxes.tax - taxes.tax_s, people.everyone, "added tax", 1e-9),
            rule="between",
            limit=list(ADDED_TAX),
        )
    ]
    regions = [people.region == at for at in range(len(REGIONS))]
    # "Percent of the tax" rests on those who pay some, here and elsewhere.
    for at, region in enumerate(REGIONS):
        here = regions[at]
        figure = ratio(
            taxes.tax * here, taxes.tax, people.everyone, ("tax", "tax"), 100
        )
        lines["5"].append(
            book.line(
                region,
                figure,
                published=TAX_BY_REGION[region],
                apart="points",
                rule="distance",
                limit=3,
            )
        )
    book.also([here & (taxes.tax != 0) for here in regions], "tax")
    if not _missing(person, WITHHOLDING):
        # Mark 8 has everybody with a pension, and mark 2 only some of them.
        lines["8"] = [
            book.line(
                "contributions",
                ratio(
                    taxes.columns(WITHHOLDING),
                    taxes.gross,
                    people.receives,
                    ("contributions", "pension"),
                    100,
                ),
                rule="no limit yet",
            )
        ]
        lines["2"] = [_withheld_share(book, person, people, taxes, "between")]
        if credits_off is not None:
            _credits_off(person, credits_off)
            other = _taxes(credits_off, people)
            lines["3"] = [_withheld_share(book, credits_off, people, other, "outside")]
    if tax_rates is not None and not _missing(
        person, STATE_S, REGIONAL_S, STATE_P, LOCAL_P, COMMUNAL_RATE
    ):
        lines["7"] = _regional_lines(book, person, people, taxes, tax_rates)
    both = people.receives & people.own
    for name, values, among in (
        (
            "self_employment_profit_left_out",
            people.profit,
            both & taxes.takes_p & (people.profit > 0),
        ),
        (
            "self_employment_loss_left_out",
            people.profit,
            both & taxes.takes_p & (people.profit < 0),
        ),
        ("pension_left_out", taxes.gross, both & ~taxes.takes_p),
    ):
        left_out[name] = book.line(f"{name}, EUR a year", total(values, among, name))
    return lines, left_out


def _before_reading(marks):
    """What the marks say about reading a tax figure at all."""
    notes = [
        f"Mark {name} is {marks[name]['verdict']}. Stop and find out why before anyone "
        "reads a tax figure."
        for name in ("2", "7")
        if marks[name]["verdict"] != PASSED
    ]
    if marks["3"]["verdict"] != PASSED:
        notes.append(
            f"Mark 3 is {marks['3']['verdict']}, so nothing shows that mark 2 can tell "
            "right from wrong."
        )
    if marks["6"]["verdict"] != PASSED:
        notes.append(f"Mark 6 is {marks['6']['verdict']}. Don't read mark 1.")
    return notes


# ---------------------------------------------------------------------------
# Another reading of civil servants' amounts
# ---------------------------------------------------------------------------

WIDTH, SOURCE_BANDS, TARGET_BANDS = 125, 26, 49
SOURCE_TOP, TARGET_TOP = WIDTH * (SOURCE_BANDS - 1), WIDTH * (TARGET_BANDS - 1)
PERCENTILES = (10, 50, 90)


def _percentile(values, tail, percent):
    """The amount that ``percent`` of people stay under, spread evenly in each band."""
    wanted, below = percent / 100 * values.sum(), np.cumsum(values)
    band = int(np.searchsorted(below, wanted))
    inside = (wanted - (below[band] - values[band])) / values[band]
    if band < TARGET_BANDS - 1:
        return float(WIDTH * (band + inside))
    return float(TARGET_TOP * (1 - inside) ** (-1 / tail))


def civil_service_alternative(
    bands, *, removed, tail, without, civil_servants, main=None
):
    """Everybody with a civil-service pension in the band of their cell's average.

    For the report only: it returns values, never rows. The step stretches the bands of
    people without such a pension, and that stretch is its weakest assumption. Here
    those people keep their spread, and nobody is stretched.

    Every argument is a dictionary by sex. ``bands`` holds the 26 counts of the source,
    ``removed`` the share taken out under EUR 1,000, ``tail`` the tail exponent and
    ``without`` the residents without a civil-service pension. ``civil_servants`` holds
    a list of (region, age band, people, average a month). ``main`` holds the 49 values
    that the step uses, to compare with.
    """
    found = {"values": {}, "percentiles": {}}
    for sex in SEXES:
        counts = np.asarray(bands[sex], dtype=float)
        if counts.shape != (SOURCE_BANDS,) or not (counts >= 0).all():
            raise ValueError(f"The bands of {sex} must be {SOURCE_BANDS} counts.")
        kept = counts * np.where(
            WIDTH * np.arange(SOURCE_BANDS) < 1_000, 1 - removed[sex], 1
        )
        edges = WIDTH * np.arange(SOURCE_BANDS - 1, TARGET_BANDS, dtype=float)
        above = (SOURCE_TOP / edges) ** tail[sex]
        values = np.zeros(TARGET_BANDS)
        values[: SOURCE_BANDS - 1] = kept[:-1]
        values[SOURCE_BANDS - 1 :] = kept[-1] * -np.diff(above, append=0)
        values *= without[sex] / kept.sum()
        cells = civil_servants[sex]
        if len({(region, age) for region, age, *_ in cells}) != len(cells):
            raise ValueError(f"A cell of {sex} comes twice.")
        for region, age, people, average in cells:
            if region not in REGIONS or age not in {name for name, *_ in BANDS}:
                raise ValueError(f"Unknown region or age band for {sex}.")
            if people < 0 or not (people == 0 or average > 0):
                raise ValueError(f"A cell of {sex} needs people and an average.")
            if people:
                values[min(int(average // WIDTH), TARGET_BANDS - 1)] += people
        found["values"][sex] = values.tolist()
        alternative = {p: _percentile(values, tail[sex], p) for p in PERCENTILES}
        if main is None:
            step = dict.fromkeys(PERCENTILES, NOT_MEASURED)
        else:
            used = np.asarray(main[sex], dtype=float)
            if used.shape != (TARGET_BANDS,) or not (used >= 0).all():
                raise ValueError(f"The step's values of {sex} must be {TARGET_BANDS}.")
            step = {p: _percentile(used, tail[sex], p) for p in PERCENTILES}
        found["percentiles"][sex] = {
            f"p{p}": {
                "step": step[p],
                "alternative": alternative[p],
                "moves_by": NOT_MEASURED if main is None else alternative[p] - step[p],
            }
            for p in PERCENTILES
        }
    return {
        "label": "Everybody with a civil-service pension in the band of their cell's "
        "average, EUR a month",
        "note": "For this report only. The step stretches amounts instead, and that "
        "stretch is its weakest assumption. These figures come from published counts, "
        "not from surveyed people.",
        "source": PENSIONSTAT,
        **found,
    }


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def pensions_report(
    person,
    household,
    *,
    starting,
    calibrated,
    rates,
    state,
    credits_off=None,
    tax_rates=None,
    job_rates=None,
    alternative=None,
    internal=False,
):
    """One dictionary: marks, figures and labels. Writes nothing.

    ``person`` and ``household`` are the tables on be.family_benefits. ``starting`` and
    ``calibrated`` are each person's weight before and after calibration, in the
    table's order. ``rates`` holds the name and value of the step's rate rows, and
    ``job_rates`` of the job step's 360. ``credits_off`` is the person table of the run
    pension_credits_off, ``tax_rates`` is additional_tax_rates.json, and ``alternative``
    holds the arguments of ``civil_service_alternative``. What is None isn't measured.
    The marital aims and M6 give verdicts only. M5 has no figure from the model.
    ``state`` says whether the build says who is self-employed: ``who``, ``income`` or ``off``. With
    ``who`` the report holds no figure from the model, unless it is ``internal``, and
    none of tax in any case.
    """
    count = len(person)
    who = _state(person, credits_off, state)
    weights = {
        "calibrated": one_per_person("The calibrated weights", calibrated, count),
        "starting": one_per_person("The starting weights", starting, count),
    }
    regional_groups = published_groups(rates)
    pensioners, residents = group_totals(regional_groups)
    people = _people(person, who, income=state == SELF_INCOME)
    book = Book(weights, "calibrated", "starting")
    first, lines, mix, more = _count_lines(book, people, pensioners, residents)
    lines["weights"] = _spread(book, person, household, weights)
    marks = {name: mark(text, lines[name]) for name, text in MARKS.items()}
    if who:
        marks["K"] |= WHO_K
    marks.update(_aims(person, people, weights["calibrated"], regional_groups))
    couples, marks["M5"] = _couples(book, person, people)
    marks["M6"] = {"verdict": _men_verdict(person, people, weights["calibrated"])}
    both = book.line(
        "people_with_a_pension_and_a_profit_or_loss",
        number(people.receives & people.own),
    )
    groups = _three_groups(book, person, people)
    amounts = _amounts(book, person, people)
    employees = None if job_rates is None else next(published_jobs(job_rates)).sum()
    tax_lines, left_out = _tax_lines(
        book,
        person,
        people,
        credits_off=credits_off,
        tax_rates=tax_rates,
        employees=employees,
    )
    tax_marks = {name: mark(text, tax_lines[name]) for name, text in TAX_MARKS.items()}
    report = {
        "notice": INTERNAL_NOTICE
        if internal
        else VERDICTS_NOTICE
        if who
        else WITHHELD_NOTICE,
        **({"state": state} if who else {}),
        "us_records_alone": first,
        "marks": marks,
        "age_mix": {
            "label": "Each band's share of residents from 60, by sex",
            "unit": "percent, with the distance in points",
            "source": STATBEL,
            "lines": mix,
        },
        "without_a_mark": [
            *more,
            {
                "name": "record_holders_with_us_payments_under_12_months",
                "model": NOT_MEASURED,
                "note": "No column shows the months.",
            },
            couples,
            both,
        ],
        "income_left_out": {
            "note": "Of people with a pension and a profit or loss, one tax file "
            "counts. It leaves the other income out.",
            **left_out,
        },
        "left_out_under_60": {
            "people": BELOW_60,
            "note": "Belgian pensioners under 60, whom this step leaves out.",
            "source": PENSIONSTAT,
        },
        "self_employed_contributions": groups,
        "amounts": amounts,
        "civil_service_alternative": NOT_MEASURED
        if alternative is None
        else civil_service_alternative(**alternative),
        "tax": {
            "before_reading": _before_reading(tax_marks),
            "known_errors": list(KNOWN_ERRORS),
            "marks": tax_marks,
            "missing_columns": _missing(
                person,
                *TAX_COLUMNS,
                WITHHOLDING,
                STATE_S,
                REGIONAL_S,
                STATE_P,
                LOCAL_P,
                COMMUNAL_RATE,
            ),
        },
        "notes": [
            "Every mark uses calibrated weights. Figures at starting weights have no "
            "verdict.",
            PENSION_AIMS,
            PENSION_LIMITS,
            "An aim can miss because of the age mix, changed weights or a fault.",
            "Men share a rate within each region and age band. Published rates differ "
            "for never married men and husbands from 65 (89.7% and 97.0%) and for "
            "widowers and other men at 60 to 64 (51.2% and 31.6%).",
            # With 43,437 civil-service-only pensioners at home, the possible
            # range is about 16% to 35%. Only the published share belongs here.
            "The Pensions Service annual statistic for 2025 (pages 26 to 28) puts "
            "people aged 60 or 61 at 19.6% of pensioners aged 60 to 64. It includes "
            "people abroad and the transition allowance and omits civil servants "
            "with no other pension. The rule bars unexplained records through 61 and "
            "counts main self-employment from 62. This needs single ages for all "
            "schemes before it can be a mark.",
            NO_PAST_WORK,
        ],
    }
    if state == SELF_INCOME:
        report["notes"].append(
            "The pension comparison uses positive Belgian gross income, including in the run without credits."
        )
        return public_copy(report, WHO_PUBLIC)
    if who:
        report["notes"].append(WHO_REASON)
        # So an internal report gives no tax either.
        report["tax"] = public_copy(report["tax"], WHO_PUBLIC["tax"])
        return report if internal else public_copy(report, WHO_PUBLIC)
    if not internal:
        withhold(book.entries, count)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, text in {
        "--person": "Parquet: the person table on be.family_benefits",
        "--household": "Parquet: the household table on be.family_benefits",
        "--weights": "Parquet: person_id, starting and calibrated",
        "--rates": "JSON: the name and value of each pension rate row",
    }.items():
        parser.add_argument(name, type=Path, required=True, help=text)
    for name, text in {
        "--credits-off": "Parquet: the person table of the run pension_credits_off",
        "--tax-rates": "JSON: additional_tax_rates.json, for mark 7",
        "--job-rates": "JSON: the name and value of each of the 360 job rows, for "
        "mark 6",
        "--alternative": "JSON: the arguments of civil_service_alternative",
    }.items():
        parser.add_argument(name, type=Path, help=f"{text}. Without it: not measured")
    parser.add_argument(
        "--state",
        choices=(SELF_OFF, SELF_WHO, SELF_INCOME),
        required=True,
        help="The self-employment state of the build. The table is checked against it",
    )
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists already.")

    def document(path):
        return None if path is None else json.loads(path.read_text())

    person = pd.read_parquet(args.person)
    starting, calibrated = weights_in_order(person, pd.read_parquet(args.weights))
    report = pensions_report(
        person,
        pd.read_parquet(args.household),
        starting=starting,
        calibrated=calibrated,
        rates=document(args.rates),
        state=args.state,
        credits_off=None
        if args.credits_off is None
        else pd.read_parquet(args.credits_off),
        tax_rates=document(args.tax_rates),
        job_rates=document(args.job_rates),
        alternative=document(args.alternative),
        internal=args.internal,
    )
    write_new(args.out, report)


if __name__ == "__main__":
    main()
