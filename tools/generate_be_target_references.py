"""Generate Belgium's reviewed reference documents from a pinned Chronicle artifact.

Run with ``BE_CHRONICLE_ARTIFACT`` or ``--artifact``. References carry selectors
only: observations stay in Chronicle. The separate inventory resource records the
diagnostics the method card asks to publish (ageing ratios, stand-in gaps, the
B.1 checks, the counts behind the quantile surfaces) and every exclusion,
quantile_surfaces.json holds BE-MC3's band documents, and money_normalization.json
holds the donor money declaration, with a no-ageing copy beside it.
earnings_bands.json holds the annual pay bands, which be.earnings.map reads. The
pay runs go to tools/be_pay_scenarios.json, outside the package. The job step's rows
come only with a feed that holds ONSS's table 6. The pinned one does. The
self-employment step's rows, and self_employment_bands.json, come only with a feed that
holds twelve more packages. The pinned one does.

The policy year is 2025. The Belgium session decided it on Max's delegation
(d4540, 2026-12-22), replacing the 2026 of BE-MC0. Max adopted BE-MC0's method
(facts rolled forward by FPB ratio pairs) and BE-MC12 (the commune geography)
under d1902, and BE-MC6 (2026-12-07, d3517). The Belgium session decided the donor
money choices (2026-12-22), except pay and legal pensions. Max decided both on
2026-12-23. Pay is on (d4552). The legal-pension step exists but stays
off: PENSION_WAIT says what it lacks. The Belgium session decided
which five rows are compared, and how self-employment income will be mapped (d4718,
not built yet). No decision on the other reference rows is recorded here yet, and
each such row's label says whose it is.

The references come in four files by role. Calibration and pre-calibration rows
may feed a build once active. Holdouts are compared and never fitted, and no
calibration-side node reads them. A diagnostic is compared too, but may share
facts with the build's inputs: its ``reuses_inputs`` names what it shares.

``--pin-feed SOURCE_COMMIT`` also writes ``chronicle_feed.json``, from the loaded
artifact's verified identity; use it only when Chronicle re-pins (for example once
PolicyEngine/chronicle#401 merges). A feed that generation refuses changes no file.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from microcosm.build.ledger_artifact import (
    LexicalFloat,
    chronicle_feed_identity,
    load_ledger_consumer_artifact,
    validate_chronicle_feed_pin,
)
from microcosm.build.ledger_targets import (
    LINEAR_COMBINATION_OPERAND_KEYS,
    fact_matches_selector,
)
from microcosm.build.spec_engine import load_yaml12_file

SPEC = (
    Path(__file__).resolve().parents[1]
    / "packages/microcosm-build/src/microcosm/build/be"
)
# The bundle holds the one policy year. build_be_transport_graph.policy_year()
# reads the same field, with the same loader and the same refusal.
POLICY_YEAR = load_yaml12_file(SPEC / "spec/bundle.yaml")["dataset_run"][
    "target_period"
]
if type(POLICY_YEAR) is not int:
    raise ValueError(
        "spec/bundle.yaml dataset_run.target_period must be an integer year, "
        f"not {POLICY_YEAR!r}."
    )
# FPB's June 2026 outlook marks every level up to this year as observed.
FPB_LAST_OBSERVED_YEAR = 2025
POLICY_YEAR_DECISION = "d4540"
# Who decided each reference row, or whose decision it waits for. Max decided pay
# on 2026-12-23 (d4552). Max decided legal pensions the same day (d4553), but that
# step is off, so its rows keep their pending label. The Belgium session put the
# five compared rows on in pull request 2338, subject to an independent review of
# each row. It has the rest.
PAY_DECISION = "adopted_d4552"
PENSION_DECISION = "pending_d4553"
SESSION_DECISION = "pending_session_decision"
SESSION_REVIEWED = "session_reviewed_pr2338"
PENSION_WAIT = (
    "Max decided d4553 on 2026-12-23. The legal-pension step exists but stays off: "
    "the donor profile lacks the US pension record and rank, its rates are parked, "
    "the package lacks its amount bands by sex, and holiday pay isn't in the taxed "
    "pension yet."
)
# One file per role, in the order the inventory lists their rows.
REFERENCE_FILES = {
    "calibration": "target_references.json",
    "precal": "precal_references.json",
    "holdout": "holdout_references.json",
    "diagnostic": "diagnostic_references.json",
}
REGIONS = {
    "BE1": "Brussels-Capital Region",
    "BE2": "Flemish Region",
    "BE3": "Walloon Region",
}
AGE_BANDS = ("0_17", "18_64", "65_plus")
SEXES = ("male", "female")
FPB = "fpb.economic_outlook_2026_2031."
STATBEL_POPULATION = "statbel.population_structure.cy{year}.people.by_nuts1_age_sex"
COMMUNE_POPULATION = (
    "statbel.population_structure.cy2025.people.by_commune_nis2025.total"
)
A1 = "statbel.fiscal_income_distribution.income_year2023.{component}.by_income_class_eur1000"
A1_CLASS = "tax_return.net_taxable_income_class"
A1_COMPONENTS = (
    ("professional_income", "professional_income_eur", "in"),
    ("immovable_property_income", "immovable_property_income_eur", "gap"),
    (
        "capital_and_movable_property_income",
        "capital_and_movable_property_income_eur",
        "gap",
    ),
    ("miscellaneous_income", "miscellaneous_income_eur", "gap"),
    ("deductible_expenditures", "deductible_expenditures_eur", "gap_subtracted"),
)
B1_VALUES = "statbel.fiscal_income_distribution.b1.decile_values.v1"
B1_PERCENTILES = "statbel.fiscal_income_distribution.b1.top_decile_percentile_values.v1"
B1_BOUNDS = "statbel.fiscal_income_distribution.b1.decile_bounds.v1"
B1_PERCENTILE_BOUNDS = (
    "statbel.fiscal_income_distribution.b1.top_decile_percentile_bounds.v1"
)
B1_GROUPS = (
    *(f"decile_{decile:02d}" for decile in range(1, 10)),
    *(f"percentile_{percentile:03d}" for percentile in range(91, 101)),
)
B4 = "statbel.fiscal_income_distribution.b4.declaration_type_age_decile.v1"

# The d1952 stand-in bands, fixed in advance and before any candidate exists
# (BE-MC5; d1952 option A). Edges are income-year-2023 euros of total net
# taxable income, chosen on A.1's own class edges so every band is an exact sum
# of published EUR 1,000 classes and no cut is interpolated. EUR 10,000 steps
# cover the dense middle of the declaration distribution, which holds B.1's
# deciles 3 to 7 whole (their bounds run from EUR 16,867 to EUR 44,639); above
# EUR 50,000 counts thin, so the steps widen; A.1's open top class (EUR 100,000
# and more) stays whole. Eight bands give sixteen count and amount
# constraints, the "short list" d1952 asks for, not 101 classes. The
# lowest band is kept so the bands partition A.1's whole positive range and sum
# exactly to B.4's joint plus individual declarations.
STANDIN_BANDS = (
    ("under_10k", 0, 10_000),
    ("10k_20k", 10_000, 20_000),
    ("20k_30k", 20_000, 30_000),
    ("30k_40k", 30_000, 40_000),
    ("40k_50k", 40_000, 50_000),
    ("50k_75k", 50_000, 75_000),
    ("75k_100k", 75_000, 100_000),
    ("100k_plus", 100_000, None),
)
STANDIN_MEASUREMENT = "statbel_net_taxable_income_proxy_v1"
STANDIN_MONEY_COLUMN = f"{STANDIN_MEASUREMENT}_eur"
STANDIN_INCOME_COLUMN = f"{STANDIN_MEASUREMENT}_cents"
STANDIN_UNIVERSE_COLUMN = f"{STANDIN_MEASUREMENT}_universe_status"
STANDIN_TABLE = "statbel_a1_standin_bands_iy2023"
STANDIN_REASON = (
    "The graph does not yet compute statbel_net_taxable_income_proxy_v1 "
    "(net professional income per declaration on the S2-d tax_unit). "
    "Professional income includes legal pensions, but the pension step is off. "
    "The band cuts are income-year-2023 "
    "euros: ageing them to 2025 needs a shared operation that scales interval "
    "cuts by a declared annual ratio pair. scale_money_and_intervals needs a "
    "G8-r2 factor and singleton identity money rows, and G8-r2's resolver needs "
    "dated observations through the target period; neither fits summed bands, "
    "so reference_profile:aging_index stays "
    "deferred. The stand-in is never described as reproducing official "
    "taxable income."
)
B4_REASON = (
    "The graph lacks the tax units and legal-status proxy needed to count joint "
    "and individual declarations. B.4 and A.1 count only declarations with "
    "positive total net taxable income, so the model must count the same ones. "
    "Including Statbel's 523,770 zero-income declarations would raise the 2023 "
    "count by 7.65%."
)
DECLARATION_UNIVERSE = (
    "filed declarations with positive total net taxable income; zero-income "
    "declarations are outside A.1, B.1 and B.4"
)
B1_REASON = (
    "BE-MC5 activates B.1 only after its tax definition, income ranking and "
    "policy year are checked. All three checks fail or cannot be completed from "
    "the documents (reference_inventory.json b1_checks), so B.1 stays inactive "
    "and unaged at its source period."
)
EURO_INPUTS_REASON = (
    "the euro inputs it reads. be.money.normalize converts the donor's other "
    "money once at the donor-year rate (choice 19). be.earnings.map writes pay in "
    "euros of 2025, from RSZ's pay classes."
)
RULES_REASON = (
    "W3: needs a pinned rulespec-be binding for {module} on the transported "
    "frame, the S5 pre-calibration allowlist entry for it, and "
    + EURO_INPUTS_REASON
    + " Both run after calibration, so a binding that runs before calibration "
    "would also need pay and the donor's other money in euros earlier."
)

# Declared ratio pairs from the FPB June 2026 outlook. Each pair is one
# published annex row at two periods; its numerator is FPB's observed 2025 level
# and its denominator the observed value at the base fact's own period, so
# rolled_forward_by_ratio applies base * numerator / denominator. The reviewed
# lexical tokens are assertions of the feed, never arithmetic inputs. The
# series choice for each pair is a B3 proposal (reported as a finding).
AGEING_PAIRS = {
    "fpb_t07_total_population": {
        "row": "labour_market.levels.total_population",
        "operands": {2023: "11730600", 2025: "11850400"},
        "use": "calibration",
        "reason": "Declaration counts follow resident population (August's alignment); A.1 band counts and B.4 type counts share this pair so the bands still sum to B.4's joint plus individual total.",
    },
    "fpb_t11_total_resources": {
        "row": "household_account.total_resources",
        "operands": {2023: "518286000000", 2025: "554117000000"},
        "use": "calibration",
        "reason": "Net professional income mixes wages, replacement incomes, pensions and profits; the household account's total resources is the one FPB row spanning them (August's resource alignment).",
    },
    "fpb_t06_net_national_disposable_income": {
        "row": "national_income_account.net_national_disposable_income",
        "operands": {2024: "500699000000", 2025: "519140000000"},
        "use": "holdout",
        "reason": "FPB publishes no household disposable income; national net disposable income is the nearest disposable-income row (a proxy).",
    },
    "fpb_t11_social_benefits": {
        "row": "household_account.social_benefits",
        "operands": {2024: "124608000000", 2025: "128659000000"},
        "use": "holdout",
        "reason": "The household account row matching Eurostat D62 received.",
    },
    "fpb_t11_social_contributions": {
        "row": "household_account.social_contributions",
        "operands": {2024: "112346000000", 2025: "116379000000"},
        "use": "holdout",
        "reason": "The household account row matching Eurostat D61 paid.",
    },
    "fpb_t11_current_taxes_on_income_and_wealth": {
        "row": "household_account.current_taxes_on_income_and_wealth",
        "operands": {2024: "77033000000", 2025: "79273000000"},
        "use": "holdout",
        "reason": "The household account row matching Eurostat D5 paid.",
    },
}
# G8-r2 factors need operands with dated period coverage. FPB's gross wages for
# 2024 and 2025, both observations, age the donor's money (FPB_WAGE_FACTOR).
# RSZ's annual wage totals are diagnostic cross-checks of that series, never
# profile or money-normalization inputs.
# FPB T24 prints unemployment twice. The row takes line a.; these reviewed 2025
# levels keep the inventory's comparison with line 4 tied to the feed.
T24_UNEMPLOYMENT_2025 = {
    "chosen": ("social_security_cash_unemployment", "5602000000"),
    "alternative": ("social_security_cash_unemployment_total", "6510000000"),
    "company_supplement": (
        "social_security_cash_unemployment_with_company_supplement",
        "167000000",
    ),
    "career_breaks": (
        "social_security_cash_career_breaks_and_time_credit",
        "740000000",
    ),
}
FPB_WAGE_FACTOR = "fpb_t11_gross_wages_and_salaries_cy2024_to_cy2025_observed"
FPB_WAGE_ROW = "household_account.gross_wages_and_salaries"
# Reviewed levels in euros, and the ratio to six places.
FPB_WAGE_OPERANDS = {2024: "233079000000", 2025: "240536000000"}
FPB_WAGE_EXPECTED = 1031993
FPB_SOURCE_SHA256 = "b51b41fbe6a3bd797a2fc9de648af66ec318e872b4d90200e2e8edbe9d26e56e"
FPB_WAGE_VALIDITY = {
    "declared_on": "2026-12-22",
    "valid_from": "2026-12-22",
    "valid_until": "2027-06-30",
    "as_of": "2026-12-22",
}
# The FPB rows a reference reads directly, with no ratio, by their reviewed level at
# the policy year. Like the pair operands, each token asserts the feed and is never
# an arithmetic input.
FPB_DIRECT_LEVELS = {
    f"social_benefits_detail.{T24_UNEMPLOYMENT_2025['chosen'][0]}": {
        2025: T24_UNEMPLOYMENT_2025["chosen"][1]
    },
    "social_benefits_detail.federal_government_cash_income_guarantee_for_older_people": {
        2025: "1025000000"
    },
    "household_account.net_mixed_income": {2025: "39834000000"},
    FPB_WAGE_ROW: {2025: FPB_WAGE_OPERANDS[2025]},
}
# Workers' personal contributions in 2025, from ONSS's table 6 of declared
# contributions. Like the levels above, the token asserts the feed.
ONSS_CONTRIBUTIONS, ONSS_CONTRIBUTIONS_UNIT = "21567379042.371998", "eur"
RSZ_SOURCE_SHA256 = "7f97f510d332a0966b1afba110ce448f4a4a83d9d58fd5c3bb4d8d36d1aeca97"
RSZ_OPERANDS = {2023: "160796591.5", 2024: "165739460", 2025: "171074878.6"}
# Premiums, in the same thousands of euros. Only the rsz_pay diagnostic reads them.
RSZ_PREMIUMS = {2025: "12873048"}
RSZ_PAY_UNIT, RSZ_PAY_WEIGHT = "EUR_thousands", 1000
RSZ_FACTORS = {
    "rsz_ordinary_remuneration_cy2023_to_cy2025_observed": (2023, 1063921),
    "rsz_ordinary_remuneration_cy2024_to_cy2025_observed": (2024, 1032192),
}
FACTOR_VALIDITY = {
    "declared_on": "2026-11-01",
    "valid_from": "2026-11-01",
    "valid_until": "2027-06-30",
    "as_of": "2026-11-01",
}
MONEY_RESOURCE = "money_normalization.json"
MONEY_HOLD_FIXED_RESOURCE = "money_normalization_hold_fixed.json"
# The donor is the populace-us artifact Belgium pins (BE-MC2), for which NZ's
# declaration recorded the money as calendar 2024 by declared convention.
DONOR_MONEY_YEAR = 2024
# The donor artifact that convention is declared for. A repin of Belgium's donor,
# alone or jointly with NZ, fails test_be_money_normalization's donor-period test
# until the money period and its evidence are re-declared.
DONOR_MONEY_ARTIFACT = {
    "sha256": "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864",
    "size_bytes": 2594251268,
}
# Session choice 19 (22 December 2026): Eurostat's 2024 annual average, US
# dollars per euro. The one non-Belgian fact a Belgian resource reads. Every
# field of its selector and validation is reviewed here, so CI binds the
# committed rate block without the artifact, and a repin that changes any field
# refuses generation.
MONEY_RATE = {
    "record_set_id": "eurostat.ert_bil_eur_a.cy2024.usd_average",
    "aggregate_fact_key": "ledger.aggregate_fact.v2:9f3fc6250d094755b6206244",
    "source_name": "eurostat",
    "source_measure_id": "annual_average_exchange_rate",
    "source_concept": "eurostat.ert_bil_eur_a.value",
    "entity_name": "institutional_sector",
    "geography": ("statistical_scope", "eurostat:ert_bil_eur_a:USD", "not_applicable"),
    "dimension_values": {
        "currency": "USD",
        "freq": "A",
        "statinfo": "AVG",
        "time": 2024,
        "unit": "NAC",
    },
    "unit": "usd_per_eur",
    "token": "1.0824",
    "source_sha256": "3c96ca57c15266d07e1976d90ba806a5bb90ab46a503b6311df3aaa9f5ba66c7",
    "source_vintage": "eurostat_ert_bil_eur_a_usd_updated_2026_07_08",
    "entity_role": "currency_market",
    "provenance_class": "administrative",
    "source_column_id": "value",
}


def money_rate_selector():
    """The reviewed rate selector, from MONEY_RATE and DONOR_MONEY_YEAR alone."""

    level, area, vintage = MONEY_RATE["geography"]
    return {
        "source_name": MONEY_RATE["source_name"],
        "source_measure_id": MONEY_RATE["source_measure_id"],
        "source_concept": MONEY_RATE["source_concept"],
        "entity_name": MONEY_RATE["entity_name"],
        "period_type": "calendar_year",
        "period_value": DONOR_MONEY_YEAR,
        "geography_level": level,
        "geography_id": area,
        "geography_vintage": vintage,
        "record_set_id": MONEY_RATE["record_set_id"],
        "dimensions": list(MONEY_RATE["dimension_values"]),
        "dimension_values": dict(MONEY_RATE["dimension_values"]),
        "aggregate_fact_key": MONEY_RATE["aggregate_fact_key"],
        "assertion": "observation",
    }


def money_rate_validation():
    """The reviewed rate validation, from MONEY_RATE and DONOR_MONEY_YEAR alone."""

    return {
        "unit": MONEY_RATE["unit"],
        "source_sha256": MONEY_RATE["source_sha256"],
        "source_vintage": MONEY_RATE["source_vintage"],
        "entity_role": MONEY_RATE["entity_role"],
        "provenance_class": MONEY_RATE["provenance_class"],
        "assertion": "observation",
        "period_coverage": {
            "start_date": f"{DONOR_MONEY_YEAR}-01-01",
            "end_date": f"{DONOR_MONEY_YEAR}-12-31",
        },
        "source_column_id": MONEY_RATE["source_column_id"],
    }


# Chronicle labels Statbel's regions NUTS_2024, while the typed geography layer
# names vintage:be_nuts1_2025 and its closed alias set admits no NUTS label.
# Each selector keeps Chronicle's label, and its row names the layer's typed
# authority, so an unreviewed label refuses at generation.
GEOGRAPHY_VINTAGES = {
    "nuts1": ("NUTS_2024", "vintage:be_nuts1_2025"),
    "commune": ("nis_2025", "vintage:be_nis_2025"),
}
TRANSPORTED_INPUTS = {"employment_income"}
# The donor's non-farm plus farm profit, both signed. The Belgian rules read this
# sum as an input, so it is a prepared column despite its rulespec-be name.
SELF_EMPLOYMENT_INCOME = "belgium_self_employed_gross_professional_income"
TAX_HOLDOUT = "eurostat_d51a_c1_individual_income_tax"
WORK_TAX = (
    "belgium_pit_self_employment_federal_regional_and_local_tax_before_withholding"
)
TOTAL_TAX = "individual_income_tax_total"
LEGAL_PENSIONS = Path(__file__).with_name("be_legal_pensions.json")
# BE-MC3's quantile surfaces (B4a). RSZ T17 counts employees at the end of
# 2025-Q1 by daily-wage class, age and sex; each class spans one record set per
# sex, so a class's row sums its 24 age and sex cells. T17 prints its classes as
# bare labels, so their edges are reviewed here, in EUR a day: each class runs
# from its printed lower bound up to the next class's lower bound.
WAGE_SPEC = "rsz.t17.daily_wage_class.v1"
WAGE_CROSS_CHECK_SPEC = "rsz.t7.daily_wage_class.v1"
WAGE_PERIOD = "2025-Q1"
WAGE_STOCK_DAY = {"2025-Q1": "31 March 2025", "2025-Q4": "31 December 2025"}
WAGE_MEASURE = "employed_workers"
WAGE_CLASS = "rsz.daily_wage_class"
# T7 crosses the same classes with industry, sex and worker status. At 2025-Q1 it
# has 36 record sets, one per class, sex and status, and 1,072 cells.
WAGE_CROSS_CHECK_INDUSTRY = "rsz.nace2025_activity"
WAGE_CROSS_CHECK_SIZE = (36, 1072)
WAGE_UNKNOWN_CLASS = "Onbekend-Inconnu"
WAGE_CLASSES = (
    ("lt100", "<100", 0, 100),
    ("100_149", "100 - 149", 100, 150),
    ("150_199", "150 - 199", 150, 200),
    ("200_299", "200 - 299", 200, 300),
    ("300_plus", ">= 300", 300, None),
)
WAGE_CONTRACT = "rsz_employed_workers_by_daily_wage_class"
WAGE_STATUS = "active"
WAGE_NOTE = (
    "BE-MC3's pay map, be.earnings.map, reads this class after calibration. Max "
    "decided it on 2026-12-23 (d4552). The question was put for test builds only, and "
    "covered treating everyone as working an average year. The builder adds the map "
    "only when all five classes are active and none is exempt."
)
# SFPD group 1: every legal-pension recipient (employees and self-employed),
# all careers, categories and sexes, by gross monthly amount on 1 January 2025.
# Chronicle publishes each band's bounds as universe constraints.
PENSION_RECORD_SET = "sfpd.amount_bands.jan2025.group1.recipients"
PENSION_BAND = "sfpd.monthly_amount_band"
PENSION_AMOUNT = "sfpd.monthly_amount"
PENSION_TOTAL_LABEL = "Totaal"
PENSION_COHORT = {
    "sfpd.career": "Alle loopbanen",
    "sfpd.pension_category": "Totaal",
    "sfpd.population": "Pensioengerechtigden (werknemers en zelfstandigen)",
    "sfpd.sex": "Mannen en vrouwen",
}
PENSION_CONTRACT = "sfpd_legal_pension_recipients_by_monthly_amount_band"
PENSION_STATUS = "requires_pension_route_d1902"
PENSION_REASON = (
    "These SFPD bands pool men and women in January 2025. The pension step "
    "needs separate bands for men and women. " + PENSION_WAIT
)
# The job step's rows: employees by where they live over residents, in 72 cells
# (3 regions, 2 sexes, 12 age bands). be.jobs.choose reads them before calibration.
# The package holds the rows parked, by JOB_STATUS.
JOB_SPEC = "rsz.t6.residence_district.v1"
JOB_QUARTERS = tuple(f"{POLICY_YEAR}-Q{quarter}" for quarter in (1, 2, 3, 4))
JOB_SEXES = {"male": "Man-Homme", "female": "Vrouw-Femme"}
# The 43 districts by region, from their NIS codes in thousands.
JOB_DISTRICTS = {
    region: tuple(f"nis_{code}000" for code in codes)
    for region, codes in {
        "BE1": (21,),
        "BE2": (11, 12, 13, 23, 24, *range(31, 39), *range(41, 47), 71, 72, 73),
        "BE3": (25, 51, 52, 53, *range(55, 59), *range(61, 65), *range(81, 86))
        + (91, 92, 93),
    }.items()
}
# Table 6 lists these beside the districts. No row may read them.
JOB_OTHER_PLACES = (
    "neighbouring_countries",
    "not_locatable",
    "other_european_countries",
    "outside_europe",
)
# Name, ONSS's class, first age, age after the last, Statbel's bands.
JOB_AGES = (
    ("15_19", "-20", 15, 20, ("15_19",)),  # ONSS's "under 20" stands for 15 to 19
    *(
        (f"{age}_{age + 4}", f"{age}-{age + 4}", age, age + 5, (f"{age}_{age + 4}",))
        for age in range(20, 70, 5)
    ),
    ("70_plus", "70+", 70, None, ("70_74", "75_79", "80_84", "85_plus")),
)
JOB_CONTRACT = "rsz_employees_by_residence_region_sex_age"
JOB_RESIDENTS_CONTRACT = "statbel_residents_by_region_sex_job_age"
JOB_LABELS = {
    JOB_CONTRACT: (
        "RSZ/ONSS employees living in Belgium at each quarter end of 2025, by "
        "region of residence, sex and age (job rates, above the line)"
    ),
    JOB_RESIDENTS_CONTRACT: (
        "Statbel residents on 1 January 2025 by region, sex and age (job rates, "
        "below the line)"
    ),
}
JOB_EMPLOYEES_USE, JOB_RESIDENTS_USE = "job_rate:employees", "job_rate:residents"
JOB_STATUS = "requires_job_step_release"
JOB_DECISION = SESSION_DECISION
JOB_REASON = (
    "The job step is off. be.jobs.choose reads this row only when all 360 rows of "
    "the step are active and none is exempt. Turning them on needs an independent "
    "review of the rows."
)
JOB_NOTE = (
    "be.jobs.choose reads this row before calibration: ONSS's employees living in "
    "Belgium, averaged over four quarter ends, over Statbel's residents. It is never "
    "fitted."
)
# What the rows add to the description of precal_references.json.
JOB_SENTENCE = (
    " The job step's 360 rows are RSZ/ONSS employees living in Belgium at the four quarter "
    "ends of 2025, by region, sex and age, and Statbel's residents on 1 January 2025. "
    "be.jobs.choose reads them before calibration, and only when all are active."
)
# The rate rows wait for Statbel's marital breakdown. The amount rows still wait
# for complete bands from the Pensions Service.
PENSIONER_RECORD_SET = "pensionstat.2025.gepensioneerden"
PENSIONER_MEASURE = "aantal"
PENSIONER_PERIOD = {"type": "month", "value": "2025-01"}
PENSIONER_SOURCE = "sfpd_pensions"
PENSIONER_CONCEPT = "pensionstat.gepensioneerden.aantal"
PENSIONER_SEX = "pensionstat.geslacht"
PENSIONER_HOME = "pensionstat.woonplaats"
PENSIONER_AGE_CLASS = "pensionstat.leeftijdsklasse"
PENSIONER_SCHEME = "pensionstat.stelsel"
PENSIONER_SEXES = {"female": "V", "male": "M"}
# "BUI" (abroad) is published too. No row reads it.
PENSIONER_HOMES = {
    "BE1": "BRU",
    "BE2": "VLA",
    "BE3": "WAL",
}
PENSIONER_STATUS = "pensionstat.burgerlijke_staat"
PENSION_RESIDENT_SET = (
    f"{STATBEL_POPULATION.format(year=POLICY_YEAR)}_marital_status_60_plus"
)
PENSION_RESIDENT_STATUS = "statbel.marital_status"


class PensionStatus(NamedTuple):
    label: str
    code: int
    values: tuple[str, ...]


# A separation leaves the marriage in force until divorce.
PENSION_STATUSES = {
    "never_married": PensionStatus("Ongehuwd", 1, ("never_married",)),
    "married": PensionStatus("Gehuwd", 2, ("married", "separated")),
    "widowed": PensionStatus("Weduwnaar/Weduwe", 3, ("widowed",)),
    "divorced": PensionStatus("Gescheiden", 4, ("divorced",)),
}
PENSIONER_ROSTERS = {
    PENSIONER_STATUS: tuple(status.label for status in PENSION_STATUSES.values()),
    "pensionstat.nationaliteit": ("BE", "EU", "N-EU"),
    "pensionstat.pensioentype": ("OP", "RP", "RP_OP"),
    PENSIONER_SCHEME: (
        "Ambtenaar",
        "Werknemer",
        "Werknemer_Ambtenaar",
        "Werknemer_Zelfstandige",
        "Werknemer_Zelfstandige_Ambtenaar",
        "Zelfstandige",
        "Zelfstandige_Ambtenaar",
    ),
}
CIVIL_SERVICE = "Ambtenaar"  # in a scheme's name
# Name, PensionStat's classes, first age, age after the last. Statbel's band has the
# same name.
PENSION_AGES = (
    ("60_64", ("b) 60-64",), 60, 65),
    ("65_69", ("c) 65-69",), 65, 70),
    ("70_74", ("d) 70-74",), 70, 75),
    ("75_79", ("e) 75-79",), 75, 80),
    ("80_84", ("f) 80-84",), 80, 85),
    ("85_plus", ("g) 85-89", "h) >=90"), 85, None),
)


class PensionGroup(NamedTuple):
    name: str
    statuses: tuple[str, ...]
    national: bool = False

    @property
    def values(self):
        return [v for key in self.statuses for v in PENSION_STATUSES[key].values]

    @property
    def labels(self):
        return [PENSION_STATUSES[key].label for key in self.statuses]

    @property
    def codes(self):
        return [PENSION_STATUSES[key].code for key in self.statuses]


PENSION_GROUPS = {
    "female": {
        60: (
            PensionGroup("widowed", ("widowed",)),
            PensionGroup("all_others", ("never_married", "married", "divorced")),
        ),
        65: (
            PensionGroup("married", ("married",)),
            PensionGroup("never_married", ("never_married",), national=True),
            PensionGroup("widowed_or_divorced", ("widowed", "divorced")),
        ),
    },
    "male": {60: (PensionGroup("", tuple(PENSION_STATUSES)),)},
}


def pension_groups():
    """The choice order is fixed, even when several regions share one choice."""
    for sex, starts in PENSION_GROUPS.items():
        for age in PENSION_AGES:
            first = max(start for start in starts if start <= age[2])
            for group in starts[first]:
                yield sex, age, group


# January 2025. PensionStat pensioners and Statbel residents in code order
# (never married, married, widowed, divorced). Check before grouping, so that
# offsetting revisions in the same row cannot pass unnoticed.
PENSION_COUNTS = {
    ("BE1", "female", "60_64"): ((619, 7709), (1293, 13797), (1248, 2135), (741, 7182)),
    ("BE1", "female", "65_69"): (
        (3765, 5067),
        (7189, 10880),
        (3004, 3277),
        (5883, 6263),
    ),
    ("BE1", "female", "70_74"): (
        (2469, 3437),
        (5559, 8462),
        (4037, 4459),
        (4920, 5307),
    ),
    ("BE1", "female", "75_79"): (
        (1762, 2485),
        (4125, 6392),
        (4873, 5515),
        (3928, 4237),
    ),
    ("BE1", "female", "80_84"): (
        (1001, 1460),
        (2109, 3529),
        (4819, 5480),
        (2413, 2626),
    ),
    ("BE1", "female", "85_plus"): (
        (1119, 1575),
        (1202, 2228),
        (10271, 11126),
        (2158, 2317),
    ),
    ("BE1", "male", "60_64"): ((619, 7707), (1569, 16872), (140, 481), (565, 5305)),
    ("BE1", "male", "65_69"): ((3657, 4472), (11096, 12818), (576, 616), (4062, 4347)),
    ("BE1", "male", "70_74"): ((2129, 2583), (9218, 10445), (814, 853), (3138, 3288)),
    ("BE1", "male", "75_79"): ((1199, 1463), (7184, 8124), (1011, 1093), (2231, 2362)),
    ("BE1", "male", "80_84"): ((570, 711), (4675, 5324), (1106, 1171), (1164, 1241)),
    ("BE1", "male", "85_plus"): ((408, 543), (3751, 4234), (2306, 2440), (744, 801)),
    ("BE2", "female", "60_64"): (
        (4444, 21975),
        (43417, 148321),
        (11812, 14415),
        (13577, 49766),
    ),
    ("BE2", "female", "65_69"): (
        (12150, 14698),
        (111509, 132662),
        (22992, 23389),
        (39631, 40477),
    ),
    ("BE2", "female", "70_74"): (
        (7491, 9520),
        (83350, 109087),
        (32122, 32791),
        (28490, 28985),
    ),
    ("BE2", "female", "75_79"): (
        (4643, 6115),
        (58297, 86502),
        (45454, 46320),
        (18587, 18954),
    ),
    ("BE2", "female", "80_84"): (
        (3110, 3894),
        (27209, 46959),
        (49661, 50510),
        (9531, 9747),
    ),
    ("BE2", "female", "85_plus"): (
        (5750, 6652),
        (14645, 29197),
        (103089, 103978),
        (7234, 7397),
    ),
    ("BE2", "male", "60_64"): (
        (8695, 33435),
        (58632, 153235),
        (2624, 4646),
        (16031, 44438),
    ),
    ("BE2", "male", "65_69"): (
        (18839, 20746),
        (138329, 141662),
        (7278, 7380),
        (35097, 35842),
    ),
    ("BE2", "male", "70_74"): (
        (11086, 12118),
        (119192, 121385),
        (10498, 10590),
        (24218, 24614),
    ),
    ("BE2", "male", "75_79"): (
        (6954, 7764),
        (99034, 101015),
        (14615, 14778),
        (14778, 15071),
    ),
    ("BE2", "male", "80_84"): (
        (3421, 3795),
        (60023, 61330),
        (14734, 14868),
        (6632, 6803),
    ),
    ("BE2", "male", "85_plus"): (
        (3125, 3442),
        (46402, 47350),
        (29504, 29399),
        (3767, 3865),
    ),
    ("BE3", "female", "60_64"): (
        (2712, 15605),
        (14460, 64931),
        (8429, 10534),
        (7375, 33185),
    ),
    ("BE3", "female", "65_69"): (
        (8493, 10023),
        (47838, 59633),
        (16447, 16790),
        (27852, 28571),
    ),
    ("BE3", "female", "70_74"): (
        (5181, 6358),
        (36948, 49724),
        (22492, 22993),
        (20975, 21499),
    ),
    ("BE3", "female", "75_79"): (
        (3269, 3985),
        (26327, 37827),
        (29126, 29716),
        (14815, 15204),
    ),
    ("BE3", "female", "80_84"): (
        (1611, 2044),
        (10212, 16481),
        (25936, 26509),
        (6609, 6824),
    ),
    ("BE3", "female", "85_plus"): (
        (2157, 2641),
        (5104, 9583),
        (49120, 49980),
        (5185, 5376),
    ),
    ("BE3", "male", "60_64"): (
        (4160, 20939),
        (20750, 67023),
        (1315, 2837),
        (8280, 28561),
    ),
    ("BE3", "male", "65_69"): (
        (11239, 12392),
        (61182, 63452),
        (4459, 4519),
        (23221, 23808),
    ),
    ("BE3", "male", "70_74"): (
        (6271, 6856),
        (54355, 56164),
        (6230, 6322),
        (16537, 16869),
    ),
    ("BE3", "male", "75_79"): (
        (3441, 3761),
        (44524, 45910),
        (8029, 8144),
        (10465, 10706),
    ),
    ("BE3", "male", "80_84"): (
        (1395, 1524),
        (22422, 23184),
        (6426, 6543),
        (4041, 4140),
    ),
    ("BE3", "male", "85_plus"): (
        (1118, 1267),
        (16740, 17292),
        (11539, 11583),
        (2367, 2416),
    ),
}
PENSION_AIMS = (
    "Women's pension rates follow Belgium's published rates by marital status. "
    "So the shares of widows and of married women with a pension are aims, not tests. "
    "US records set no rate. They order people inside a cell and bar some people "
    "under 65, and nothing shows that they say more about marriage than chance does."
)
PENSION_LIMITS = (
    "An earlier rule did no better on wives and widows than chance (mark M4, missed). "
    "Mark M6 can test the order among men from 65, and nothing else about marriage. "
    "Couples and women's rates by marital status remain untested."
)
PENSIONERS_CONTRACT = "pensionstat_legal_pensioners"
PENSION_RESIDENTS_CONTRACT = "statbel_residents_by_region_sex_pension_age"
PENSION_BAND_CONTRACT = "sfpd_legal_pension_band"
PENSION_STEP_LABELS = {
    PENSIONERS_CONTRACT: (
        "PensionStat pensioners living in Belgium in January 2025, by region of "
        "residence, sex and age, and for women by marital status (pension rates, "
        "above the line)"
    ),
    PENSION_RESIDENTS_CONTRACT: (
        "Statbel residents on 1 January 2025 by region, sex and age, and for women "
        "by marital status (pension rates, below the line)"
    ),
    PENSION_BAND_CONTRACT: (
        "Pensioners in January 2025 by sex and gross monthly amount, reshaped from "
        "SFPD's bands for three careers (pension quantile surface)"
    ),
}
PENSION_RATE_USE = "pension_receipt_rate"
PENSION_BAND_USE = "quantile_surface:legal_pensions"
PENSION_STEP_STATUS = "requires_pension_step_release"
PENSION_RATE_REASON = (
    "The pension step is off. be.pensions.choose reads this row only when all rate rows "
    "of the step are active and none is exempt. Turning them on needs an independent "
    "review of the rows."
)
PENSION_BAND_STEP_REASON = (
    "Pension amounts and their tax are off. be.pensions.map reads this row only when "
    "all 98 band rows are active and none is exempt. Turning them on needs an "
    "independent review of the rows."
)
# The three careers without a civil-service pension.
PENSION_CAREERS = (
    "Zuivere loopbaan werknemer",
    "Zuivere loopbaan zelfstandige",
    "Gemengde loopbaan werknemer en zelfstandige",
)
PENSION_BAND_SEXES = {
    "female": "Vrouwen",
    "male": "Mannen",
}
# SFPD prints 26 bands of EUR 125, the last open. The rows have 49, the last open too.
PENSION_BAND_WIDTH, PENSION_SOURCE_BANDS, PENSION_TARGET_BANDS = 125, 26, 49
PENSION_LOW_BANDS = 8  # the bands under EUR 1,000
UNEMPLOYMENT_USE = "unemployment_receipt_rate"
# Parked until the change that switches the step on sets it to "active".
UNEMPLOYMENT_STATUS = "requires_unemployment_step"
UNEMPLOYMENT_DECISION = SESSION_DECISION
UNEMPLOYMENT_REASON = (
    "The unemployment step reads this row before calibration. It runs only when all "
    "its rows are active, ONEM's 2025 target is active and the jobs step is on."
)
UNEMPLOYMENT_NOTE = (
    "The unemployment step reads this row before calibration. ONEM counts payments, "
    "and they stand in for people. Full-time students are left out on purpose, "
    "although ONEM pays exemptions for study: the model can't tell an exempted "
    "jobseeker from another student."
)
UNEMPLOYMENT_TARGET_NOTE = (
    "ONEM counts payments, and they stand in for people. The draw before calibration "
    "aims at the same count, so a good fit is no evidence for the rule."
)
UNEMPLOYMENT_TARGET = "onem_complete_unemployment_recipients"
ONEM_AGEING = f"none: average of the twelve months of {POLICY_YEAR}"
_ONEM = "onem_rva."
_JOB_SEARCH = "onem_rva.job_search_status"
# ONEM prints the German-speaking Community apart from Wallonia, and Chronicle gives
# each its own scope: area slug -> model region, geography level, id and vintage.
ONEM_AREAS = {
    "brussels": ("be1", "nuts1", "BE1", "NUTS_2024"),
    "flanders": ("be2", "nuts1", "BE2", "NUTS_2024"),
    "wallonia_excl_dg": (
        "be3",
        "statistical_scope",
        "onem_rva:wallonia_excluding_german_speaking_community",
        "current",
    ),
    "german_speaking_community": (
        "be3",
        "statistical_scope",
        "ostbelgien:deutschsprachige_gemeinschaft",
        "nis_2025",
    ),
}
ONEM_SCOPES = {
    (area, vintage)
    for _, level, area, vintage in ONEM_AREAS.values()
    if level == "statistical_scope"
}
ONEM_RECORD_SETS = {
    "total": f"{_ONEM}unemployment.cy{POLICY_YEAR}.complete_unemployment.country",
    "parts": f"{_ONEM}unemployment.cy{POLICY_YEAR}.complete_unemployment.parts.country",
    **{
        area: f"{_ONEM}unemployment_region_status.cy{POLICY_YEAR}.{area}"
        for area in ONEM_AREAS
    },
    **{
        sex: f"{_ONEM}unemployment_sex_household.cy{POLICY_YEAR}.{sex}.country"
        for sex in (*SEXES, "all")
    },
}
UNEMPLOYMENT_LABELS = {
    "onem_jobseekers_by_area_sex": (
        "ONEM/RVA payments to registered jobseekers by area, "
        f"{POLICY_YEAR} monthly average. "
        "The model applies the national shares of women and men to all these payments. "
        "ONEM's table by sex covers only work-based admissions (91.4% of payments). "
        "It excludes admissions after studies and appears to omit most cases with a "
        "company supplement."
    ),
    "onem_other_payments": (
        "ONEM/RVA complete-unemployment payments to people not registered as "
        f"jobseekers and for specific exemptions, {POLICY_YEAR} monthly average"
    ),
    "statbel_people_18_64_for_jobseekers": (
        "Statbel residents aged 18 to 64 by region and sex, 1 January "
        f"{POLICY_YEAR} (below the line of the jobseeker rates)"
    ),
    "statbel_people_18_64_for_other_payments": (
        "Statbel residents aged 18 to 64 by region and sex, 1 January "
        f"{POLICY_YEAR} (below the line of the national rate of the other payments)"
    ),
}
# The two work draws switch together. The 14 income rows have their own switch.
SELF_PARKED = "requires_self_employment_step"
SELF_STATUS = SELF_PARKED
SELF_INCOME_STATUS = SELF_PARKED
SELF_DECISION = SESSION_DECISION
SELF_INCOME_DECISION = "decided_d4718"
WOMEN_EMPLOYEES_CONTRACT = "rsz_employees_by_residence_region_women_group_age"
WOMEN_RESIDENTS_CONTRACT = "statbel_residents_by_region_women_group_age"
MAIN_WORK_CONTRACT = "eurostat_self_employed_main_work_by_region_group_age"
MAIN_WORK_RESIDENTS_CONTRACT = "eurostat_residents_by_region_group_age"
SELF_INCOME_CONTRACT = "inasti_self_employed_by_income_class"
WOMEN_EMPLOYEES_USE = "women_job_rate:employees"
WOMEN_RESIDENTS_USE = "women_job_rate:residents"
MAIN_WORK_USE = "main_work_rate:self_employed"
MAIN_WORK_RESIDENTS_USE = "main_work_rate:residents"
SELF_INCOME_USE = "quantile_surface:self_employment"
#: What each of these rows says it is for.
SELF_USES = {
    WOMEN_EMPLOYEES_CONTRACT: WOMEN_EMPLOYEES_USE,
    WOMEN_RESIDENTS_CONTRACT: WOMEN_RESIDENTS_USE,
    MAIN_WORK_CONTRACT: MAIN_WORK_USE,
    MAIN_WORK_RESIDENTS_CONTRACT: MAIN_WORK_RESIDENTS_USE,
    SELF_INCOME_CONTRACT: SELF_INCOME_USE,
}
SELF_LABELS = {
    WOMEN_EMPLOYEES_CONTRACT: (
        "RSZ/ONSS women employees living in Belgium at each quarter end of 2025, by "
        "region and age, times their household group's factor (first job draw, above "
        "the line)"
    ),
    WOMEN_RESIDENTS_CONTRACT: (
        "Statbel women residents on 1 January 2025 by region and age (first job draw, "
        "below the line)"
    ),
    MAIN_WORK_CONTRACT: (
        "Eurostat self-employed people in Belgium by their main work, by sex and age, "
        "times the factors of a region and of a household group, 2025 (main work, "
        "above the line)"
    ),
    MAIN_WORK_RESIDENTS_CONTRACT: (
        "Eurostat population of Belgium by sex and age, 2025 (main work, below the "
        "line)"
    ),
    SELF_INCOME_CONTRACT: (
        "INASTI self-employed people by class of income of 2022, main and side "
        "activity (self-employment quantile surface)"
    ),
}
SELF_REASON = (
    "The self-employment step is off. be.jobs.choose_women and be.self.choose read "
    "this row only when all {rows} rows of the step are active and none is exempt. "
    "Turning them on needs an independent review of the rows."
)
SELF_NOTE = (
    "be.jobs.choose_women or be.self.choose reads this row before calibration, to say "
    "who works. It is never fitted."
)
SELF_INCOME_REASON = (
    "The map of self-employment income is off. be.self.map and be.self.side_map read "
    "this row only when all 14 rows of the map and every row on who works are active "
    "and none is exempt. The Belgium session decided the method on December 30, 2026 "
    "(d4718)."
)
SELF_INCOME_NOTE = (
    "The map of self-employment income reads this class after calibration."
)
# What the rows add to the description of precal_references.json.
_WORK_SENTENCE = (
    " The self-employment step's {rows} rows say who works: RSZ/ONSS women employees over "
    "Statbel's residents, and Eurostat's self-employed people over its population. 14 "
    "rows hold INASTI's classes of self-employment income. The weights come from other "
    "pinned facts, and reference_inventory.json shows how."
)
SELF_SENTENCE = _WORK_SENTENCE.format(rows=306)
# The women who get rates of their own, and Eurostat's code for their households.
WOMEN_FIRST_AGE, WOMEN_LAST_AGE = 25, 49
WOMEN_AGES = tuple(
    (age, lower, upper)
    for age, _, lower, upper, _ in JOB_AGES
    if WOMEN_FIRST_AGE <= lower <= WOMEN_LAST_AGE
)
ALL_WOMEN_AGES = f"{WOMEN_FIRST_AGE}_{WOMEN_LAST_AGE}"
LONE_HOME, CHILDLESS_HOME = "lone_mothers", "women_without_children"
WOMEN_HOMES = {LONE_HOME: "A1_CH", CHILDLESS_HOME: "A_NCH"}
OTHER_MOTHERS = "other_mothers"

# Keep the old rule until the feed has both household tables by number of children.
# The builder and the report read the same choice. No draw chooses from its people.
SPLIT_MOTHERS = True
YOUNG, LARGE, OLDER = "young", "young_large", "older"
CHILD_GROUPS = (YOUNG, LARGE, OLDER)
FIVE_YEARS = (25, 30, 35, 40, 45, 50)
POOLED = (25, 50)


class WomenGroup(NamedTuple):
    """A factor uses the women in this home and these child groups.

    Consecutive ages bound a cell, up to but excluding the second age. Ages
    outside the first draw take the jobs left in the ordinary draw. Main work
    always uses the rows and factor of the whole home group.
    """

    code: int
    name: str
    home: str
    children: tuple[str, ...]
    first: tuple[int, ...]
    main: tuple[int, ...]


def women_groups():
    """The groups in the order of the first draw."""
    lone, none = LONE_HOME, CHILDLESS_HOME
    other = OTHER_MOTHERS
    if not SPLIT_MOTHERS:
        return (
            WomenGroup(1, lone, lone, CHILD_GROUPS, POOLED, POOLED),
            WomenGroup(2, none, none, (), FIVE_YEARS, FIVE_YEARS),
            WomenGroup(3, other, other, CHILD_GROUPS, (), FIVE_YEARS),
        )
    return (
        WomenGroup(1, "lone_under_6", lone, (YOUNG, LARGE), POOLED, POOLED),
        WomenGroup(2, "lone_6_plus", lone, (OLDER,), POOLED, POOLED),
        WomenGroup(
            3,
            "other_under_6_one_two",
            other,
            (YOUNG,),
            (25, 30, 35, 40, 50),
            (25, 35, 50),
        ),
        WomenGroup(
            4, "other_under_6_three_plus", other, (LARGE,), (25, 35, 50), (25, 35, 50)
        ),
        WomenGroup(5, "other_6_plus", other, (OLDER,), (25, 35), FIVE_YEARS),
        WomenGroup(6, none, none, (), (35, 40, 45, 50), FIVE_YEARS),
    )


def women_job_rows():
    """Every underlying five-year band, even when the draw pools several."""
    return [
        (region, group.name, age)
        for region in REGIONS
        for group in women_groups()
        for age, lower, upper in WOMEN_AGES
        if group.first and group.first[0] <= lower and upper <= group.first[-1]
    ]


def work_row_count():
    first = len(women_job_rows()) * (len(JOB_QUARTERS) + 1)
    return first + 2 * len(REGIONS) * len(main_work_groups())


def work_sentence():
    return _WORK_SENTENCE.format(rows=work_row_count())


MAIN_WORK_AGES = (
    ("15_24", 15, 25),
    *((f"{age}_{age + 4}", age, age + 5) for age in range(25, 65, 5)),
    ("65_plus", 65, None),
)
# Eurostat's labour force survey: its sexes and ages.
SURVEY_SEXES = {"both_sexes": "T", "male": "M", "female": "F"}
SURVEY_AGES = {
    age: "Y_GE65" if upper is None else f"Y{lower}-{upper - 1}"
    for age, lower, upper in MAIN_WORK_AGES
}
SURVEY_ALL_AGES = "Y_GE15"
# The published figures of the step's packages, every one of them. Generation refuses a
# feed with another figure in any cell. The builder works out the weights again.
# By sex and area: self-employed people and everybody, of 15 to 64.
SELF_REGIONS = {
    ("male", "BE"): ("452800", "3750300"),
    ("male", "BE1"): ("49400", "428900"),
    ("male", "BE2"): ("294400", "2149500"),
    ("male", "BE3"): ("108900", "1171900"),
    ("female", "BE"): ("242300", "3730100"),
    ("female", "BE1"): ("20400", "433900"),
    ("female", "BE2"): ("159400", "2126400"),
    ("female", "BE3"): ("62500", "1169900"),
}
# Women of 25 to 49 by household: all, those in work, and the percentage of the latter
# who are self-employed.
SELF_HOMES = {
    "TOTAL": ("1901500", "1485600", "10"),
    "A1_CH": ("152800", "102300", "8.2"),
    "A_NCH": ("741500", "594200", "8.2"),
}
# The study's edges and its mean incomes within a class, in euros of 2021.
SELF_STUDY_EDGES = {"1553": "1553", "14042": "14042", "60638": "60638"}
SELF_STUDY_MEANS = {
    ("main", "14042", "60638"): "31106",
    ("side", "1553", "14042"): "5805",
    ("side", "14042", "60638"): "25155",
}
# INASTI's yearly incomes at which contributions of 2022 change, and what brings an
# income of 2022 to 2025.
SELF_THRESHOLDS = {
    "side_activity_threshold": "1621.72",
    "main_activity_minimum": "14658.44",
    "intermediate_ceiling": "63297.86",
    "maximum_ceiling": "93281.02",
}
SELF_COEFFICIENT = "1.09233053"
# Self-employed people and everybody, by sex and age: SURVEY_AGES in its order, then all
# from 15. Eurostat rounds each to 100 people, so ages can miss their total.
SELF_BY_AGE = {
    "self_employed": {
        "both_sexes": "19800 48400 81700 93800 99000 98700 88300 92300 73200 45700 740800",
        "male": "12800 27700 50900 59100 64900 66600 57900 64000 48900 32500 485200",
        "female": "7000 20700 30800 34700 34100 32000 30400 28300 24300 13200 255600",
    },
    "residents": {
        "both_sexes": (
            "1388000 726200 770200 775200 765300 752400 759300 772200 771700 2324000 "
            "9804400"
        ),
        "male": (
            "708300 363200 384000 384800 380100 376000 381800 388600 383500 1062800 "
            "4813100"
        ),
        "female": (
            "679700 363000 386200 390400 385200 376300 377500 383600 388200 1261200 "
            "4991300"
        ),
    },
}
# The other households of people of 25 to 49, as in SELF_HOMES. Three have no percentage
# in the feed.
SELF_OTHER_HOMES = {
    ("female", "A_CPL_CH"): ("781400", "636800", "12"),
    ("female", "A_OTH_CH"): ("225800", "152300", None),
    ("female", "A_CH"): ("1160000", "891400", "11.2"),
    ("male", "TOTAL"): ("1888100", "1607200", "16.8"),
    ("male", "A1_CH"): ("25200", "21600", None),
    ("male", "A_CPL_CH"): ("727500", "673300", "18.9"),
    ("male", "A_OTH_CH"): ("145200", "120500", None),
    ("male", "A_CH"): ("897900", "815300", "19.1"),
    ("male", "A_NCH"): ("990200", "791900", "14.5"),
}
# Women of 25 to 49 by the age of their youngest child: all, and those in work.
SELF_YOUNGEST = {
    "TOTAL": ("1901500", "1485600"),
    "Y_LT6": ("520100", "378500"),
    "Y6-11": ("367900", "290400"),
    "Y_GE12": ("272000", "222400"),
    "NAP": ("741500", "594200"),
}
# With a youngest child under six, by number of children. The first two counts
# are people and workers in lfst_hhacwnc, the last lone mothers in lfst_hhaceday.
YOUNG_MOTHERS = {
    1: ("203400", "155200", "20300"),
    2: ("203900", "161300", "19500"),
    "GE3": ("112800", "62000", "13500"),
}
# INASTI's people by class of income, and those whose income it doesn't know.
SELF_PEOPLE = {
    "main": {
        "zero_or_less": "37104",
        "positive_below_main_minimum": "168623",
        "main_minimum_to_intermediate": "439342",
        "intermediate_to_maximum": "33225",
        "above_maximum": "22884",
        "all": "701178",
        "unknown": "94103",
    },
    "side": {
        "zero_or_less": "73229",
        "positive_below_side_threshold": "63215",
        "side_threshold_to_main_minimum": "70463",
        "main_minimum_to_intermediate": "17181",
        "intermediate_to_maximum": "545",
        "above_maximum": "329",
        "all": "224962",
        "unknown": "98532",
    },
}
# The study's figures on people in main activity, men and women.
SELF_STUDY_BY_SEX = {
    "mean_income_by_sex": ("31051", "24220"),
    "people_below_14042_by_sex": ("141919", "98401"),
    "people_by_sex": ("469605", "228068"),
}
SELF_INCOME_YEAR, SELF_STUDY_YEAR, SELF_STUDY_INDEX_YEAR = 2022, 2019, 2021
# INASTI's classes: lower edge, whether it is in the class, upper edge, and the same.
SELF_CLASSES = {
    "zero_or_less": (None, None, "zero", "yes"),
    "positive_below_main_minimum": ("one_cent", "yes", "main_minimum", "no"),
    "positive_below_side_threshold": ("zero", "no", "side_threshold", "no"),
    "side_threshold_to_main_minimum": ("side_threshold", "yes", "main_minimum", "no"),
    "main_minimum_to_intermediate": (
        "main_minimum",
        "yes",
        "intermediate_threshold",
        "yes",
    ),
    "intermediate_to_maximum": ("intermediate_threshold", "no", "main_maximum", "yes"),
    "above_maximum": ("main_maximum", "no", None, None),
}
# The line of the schedule that gives each edge its amount.
SELF_EDGES = {
    "side_threshold": "side_activity_threshold",
    "main_minimum": "main_activity_minimum",
    "intermediate_threshold": "intermediate_ceiling",
    "main_maximum": "maximum_ceiling",
}
# The bands of each activity: a class, and which part of it if the class is cut in two.
SELF_BANDS = {
    "main": (
        ("zero_or_less", None),
        ("positive_below_main_minimum", None),
        ("main_minimum_to_intermediate", "lower"),
        ("main_minimum_to_intermediate", "upper"),
        ("intermediate_to_maximum", None),
        ("above_maximum", None),
    ),
    "side": (
        ("zero_or_less", None),
        ("positive_below_side_threshold", None),
        ("side_threshold_to_main_minimum", "lower"),
        ("side_threshold_to_main_minimum", "upper"),
        ("main_minimum_to_intermediate", "lower"),
        ("main_minimum_to_intermediate", "upper"),
        ("intermediate_to_maximum", None),
        ("above_maximum", None),
    ),
}
SELF_INCOME_BANDS = {activity: len(bands) for activity, bands in SELF_BANDS.items()}
# Where each class is cut, as a share of its width, and the study's class like it.
SELF_CUTS = {
    ("main", "main_minimum_to_intermediate"): (Fraction(1, 2), "14042", "60638"),
    ("side", "side_threshold_to_main_minimum"): (Fraction(1, 2), "1553", "14042"),
    ("side", "main_minimum_to_intermediate"): (Fraction(1, 3), "14042", "60638"),
}
# A recorded zero is a band up to this many euros, because the map needs positive amounts.
SELF_ZERO_TOP = "0.004"
SELF_BANDS_RESOURCE = "self_employment_bands.json"
IDENTITY_SENTENCE = "Identity and sums only; no observation is carried."
UNEMPLOYMENT_SENTENCE = (
    "No observation is carried. 21 rows give the unemployment step its rates: ONEM's "
    "payments over Statbel's residents."
)
SURFACE_RESOURCE = "quantile_surfaces.json"
EARNINGS_RESOURCE = "earnings_bands.json"
PAY_SCENARIOS = Path(__file__).resolve().parents[1] / "tools/be_pay_scenarios.json"
# RSZ 2025: 208.4275 full-time-equivalent days each, times 1.075248 for
# premiums, is 224.1113. Rounded once.
PAY_ANNUAL_FACTOR = "224.1"
PAY_TAIL_ANCHORS = ("200_299", "300_plus")
PAY_RUN_FACTORS = {"uneven_work_time": "256.1", "known_pay_days": "235.7"}
PAY_TAIL_150_ANCHORS = ("150_199", *PAY_TAIL_ANCHORS)
PAY_RUN_STATUS = "requires_run_approval"
PAY_RUN_REASON = (
    "An assumption for one sensitivity run. No decision approves this row yet. Max's "
    "d4552 covers the main run's classes, not these."
)
PAY_WORKERS_ABROAD = Fraction(1, 100)
# The shared estimator's answer for the main classes, to six places. A test
# recomputes it.
PAY_MAIN_EXPONENT = 3.429181
# The donor's money, decided by the Belgium session on 22 December 2026 after an
# independent review. tests/fixtures/be_money_decisions.json holds each record.
MONEY_COLUMNS = {
    "person": [
        "nonfarm_self_employment_income",
        "farm_self_employment_income",
        "interest_income",
        "dividend_income",
        "rental_income",
        "realized_capital_gains",
        "private_pension_income",
        "liquid_financial_assets",
    ],
    "household": [
        "rent",
        "mortgage_interest",
        "property_tax",
    ],
}
MONEY_STATUS = "session_decision_2026-12-22"
_CONVENTION = (
    " The index measures wages, so using it here is a convention, not a measurement."
)


def _aged(choice, text):
    return {
        "factor_id": FPB_WAGE_FACTOR,
        "disclosure": f"{MONEY_STATUS}, choice {choice}: converted once at the "
        "rate, then aged from 2024 to 2025 by FPB gross wages. " + text,
    }


def _held(choice, text):
    return {
        "identity": True,
        "reason": f"{MONEY_STATUS}, choice {choice}: converted once at the rate "
        "and not aged, so amounts stay at 2024 levels in 2025. " + text,
    }


MONEY_FAMILIES = {
    "mixed_income": _aged(
        "10, 20 and M4",
        "Both self-employment columns are signed. FPB gross wages grew 3.1993% "
        "and its net mixed income 8.6046%, 5.4053 percentage points apart. Per "
        "self-employed person, mixed income grew 6.9430%. From an equal 2024 "
        "base, the wage-indexed 2025 level is 4.98% below the "
        "mixed-income-indexed one, and raising it to that level takes 5.24%. No "
        "comparison of real donor totals has established the gap. This is for "
        "diagnostics; review it before any fit.",
    ),
    "capital_income": _aged(
        "M6",
        "Covers interest, dividends, rent received and realized capital gains."
        + _CONVENTION
        + " Amounts aren't at a Belgian level. No rule may read rent received: in "
        "this US donor it is about three times its official total.",
    ),
    "pensions": _aged(
        "M7",
        "Covers private pensions only." + _CONVENTION + " Legal pensions aren't in "
        "this file (choice M11, card d4553).",
    ),
    "consumer_prices": _held(
        "M8",
        "Covers the donor's bank, stock and bond assets, for internal results "
        "only. No valuation date is claimed.",
    ),
    "owner_housing_costs": _aged(
        "M10",
        "Covers mortgage interest and property tax." + _CONVENTION + " Replace both "
        "before a rule reads them. Mortgage principal is pending (choice M15).",
    ),
    "rents": _held(
        "M9",
        "This is Belgium's own assumption. Map rent paid to a Belgian "
        "distribution before use.",
    ),
}
MONEY_QUANTILE_MAPPED = {
    "person": {
        "employment_income": {
            "awaits": [
                "be.earnings.map, which reads precal_references rows "
                f"{WAGE_CONTRACT}__* (RSZ/ONSS T17 workers by daily-wage class, "
                "2025-Q1, euros a day) after calibration"
            ],
            "reason": f"{PAY_DECISION}, choice 18: pay ranks from raw donor dollars "
            "and is never converted at the rate or aged. be.earnings.map replaces "
            "those dollars with euros of 2025, after calibration.",
        }
    }
}
MONEY_PENDING = {
    "household": {
        "mortgage_principal": {
            "awaits": [
                "a donor input for mortgage principal repayments: the pinned "
                "populace-us donor holds no mortgage_payments column, and the "
                "shared US concept mapping binds mortgage principal only into "
                "mortgage_payments as a sum with mortgage interest, which no "
                "decoder can invert, so CREATE never defines the column"
            ],
            "reason": f"{MONEY_STATUS}, choice M15: left pending until the donor "
            "has an input. No Belgian reference reads it.",
        }
    }
}
DONOR_MONEY_EVIDENCE = [
    "tools/build_us_fiscal_refresh_release.py declares the module constant PERIOD = 2024, and its _dataset_from_frame passes PERIOD as time_period to USSingleYearDataset.",
    "microcosm.frame.adapters.policyengine_us.PolicyEngineUSEngine._write_and_verify writes the supplied model period as a one-row integer _time_period table. This is model-period lineage evidence, not authentication of the monetary basis of donor amounts.",
    "Belgium's source_stages.json pins the populace-us donor artifact with SHA-256 e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864 and 2,594,251,268 bytes, the same artifact that New Zealand's source_stages.json pins. New Zealand's money_normalization.json keeps its calendar-2024 convention (BE-MC2).",
]
_MONEY_NOTES = (
    "The rate is Eurostat ert_bil_eur_a's 2024 annual average in US dollars per "
    "euro, read from the pinned Chronicle feed and inverted exactly (choice 19). "
    "Calendar 2024 is a declared convention for the donor's money, flows and "
    "asset stocks alike (choice M13). It is tied to the donor pin and has not "
    "been authenticated against a producing manifest; the check on the donor's "
    "_time_period is a consistency check only. The policy year is 2025 (d4540). "
    "public_pension_income is dropped at CREATE and isn't declared (choice M11, "
    "card d4553)."
)
# Who tells the rules what self-employed people earn. With only the draw of main work
# on, nobody does: both gross-income inputs default to zero (be.work.no_self_employment).
_MONEY_SELF_ROUTE = (
    "No rule reads the two self-employment columns: be.self.gross gives the rules the "
    "Belgian income that is mapped, and FPB net mixed income is compared with that."
    if SELF_INCOME_STATUS == "active"
    else "be.encode.work passes the two self-employment columns to the contribution and "
    "tax rules, and FPB net mixed income is compared with their sum."
    if SELF_STATUS == SELF_PARKED
    else "No rule reads the two self-employment columns: the rules' gross-income "
    "inputs default to zero, and FPB net mixed income is compared with that zero."
)
MONEY_TEXT = {
    "description": f"{MONEY_STATUS}. The donor's unmapped money columns, "
    "converted once to euros at Eurostat's 2024 average (choice 19) and stated "
    "in 2025. Self-employment income, capital income, private pensions, mortgage "
    "interest and property tax are aged by FPB gross wages. Liquid assets and "
    "rent paid are not aged. Pay is not converted: be.earnings.map gives it euros "
    "from RSZ's pay classes instead (d4552).",
    "status": f"{MONEY_STATUS}: the Belgium session decided every choice here "
    "except pay, after an independent review (choices 10, 18 to 20, M4 and M6 to "
    "M15). Max decided pay on 2026-12-23 (d4552). be.money.normalize reads this file "
    f"after calibration. No target or export reads its output. {_MONEY_SELF_ROUTE}",
    "notes": f"{MONEY_STATUS}. " + _MONEY_NOTES,
}
MONEY_HOLD_FIXED_TEXT = {
    "description": f"{MONEY_STATUS}, choice M12: money_normalization.json with "
    "no ageing. Every column is converted once and kept at 2024 levels. It is "
    "for the no-ageing run, and no packaged node reads it.",
    "status": f"{MONEY_STATUS}: choice M12. For the no-ageing run only.",
    "notes": f"{MONEY_STATUS}. " + _MONEY_NOTES,
}
PROVIDERS = {
    "statbel": "Statbel",
    "fpb": "Federal Planning Bureau",
    "onss": "National Social Security Office",
    "onem": "National Employment Office",
    "eurostat": "Eurostat",
    "nbb": "National Bank of Belgium",
    "sfpd": "Federal Pension Service",
    "inasti": "National Institute for the Social Security of the Self-Employed",
}
CATEGORIES = {
    "statbel.demography": ("statbel", "Demography"),
    "statbel.geography_support": ("statbel", "Geography support"),
    "onss.wage_distribution": ("onss", "Daily-wage distribution"),
    "sfpd.pension_distribution": ("sfpd", "Legal-pension amount distribution"),
    "sfpd.pension_recipients": ("sfpd", "Legal-pension recipients"),
    "statbel.fiscal_income": ("statbel", "Fiscal income"),
    "statbel.income_tax": ("statbel", "Assessed income tax"),
    "onss.social_security": ("onss", "Social security contributions"),
    "onss.employment": ("onss", "Employment counts"),
    "onss.wages": ("onss", "Wages"),
    "onem.caseloads": ("onem", "Benefit caseloads"),
    "fpb.benefit_expenditure": ("fpb", "Benefit expenditure"),
    "fpb.self_employment": ("fpb", "Self-employment income"),
    "fpb.household_account": ("fpb", "Household account"),
    "eurostat.income_tax": ("eurostat", "Income tax revenue"),
    "eurostat.household_accounts": ("eurostat", "Household accounts"),
    "eurostat.labour_force": ("eurostat", "Labour force survey"),
    "inasti.self_employment": ("inasti", "Self-employed people by income"),
    "nbb.national_accounts": ("nbb", "National accounts"),
}
DEFERRED_JRC = (
    "jrc-euromod-be-baseline-statistics-2025 is outside the Chronicle be suite "
    "while d1822 (move it to the scorecard, its only consumer) is open; no "
    "reference selects JRC. August took two calibration rows from it: the "
    "unemployment recipient count, now read from ONEM/RVA's own count for 2025 "
    "(a different concept, parked), and the RIS amount and recipient count, "
    "for which the suite holds no source, so no RIS reference exists."
)


def _token(value):
    if isinstance(value, LexicalFloat):
        return value.lexical_token
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Non-numeric fact value {value!r}")
    return repr(value) if isinstance(value, float) else str(value)


def _belgian(fact, communes=None):
    """Refuse any fact outside Belgium before a selector can name it."""

    geography = fact["geography"]
    level, area = geography["level"], geography["id"]
    if (
        (level == "country" and area == "BE")
        or (level == "nuts1" and area in REGIONS)
        or (
            level == "commune"
            and re.fullmatch(r"[1-9][0-9]{4}", area)
            and (communes is None or area in communes)
        )
        or (
            level == "statistical_scope"
            and (area, geography.get("vintage")) in ONEM_SCOPES
        )
    ):
        return fact
    raise ValueError(
        f"Belgian selectors read Belgian facts only; got {level} {area!r} "
        f"({fact['aggregate_fact_key']})."
    )


# _selector, Inventory and _typed_equal follow tools/generate_nz_target_references.py
# (copied, not imported: Belgium must not bind to NZ's generator module).
def _selector(fact, *, pin_key=True):
    _belgian(fact)
    return _selector_fields(fact, pin_key=pin_key)


def _selector_fields(fact, *, pin_key=True):
    """_selector's field projection, without the Belgian-geography refusal."""

    measure, geography = fact["observed_measure"], fact["geography"]
    result = {
        "source_name": measure["source_name"],
        "source_measure_id": measure["source_measure_id"],
        "source_concept": measure["source_concept"],
        "entity_name": fact["entity"]["name"],
        "period_type": fact["period"]["type"],
        "period_value": fact["period"]["value"],
        "geography_level": geography["level"],
        "geography_id": geography["id"],
        "geography_vintage": geography["vintage"],
        "record_set_id": fact["layout"]["record_set_id"],
        "dimensions": list(fact["dimensions"]),
    }
    if fact["dimensions"]:
        result["dimension_values"] = dict(fact["dimensions"])
    if pin_key:
        result["aggregate_fact_key"] = fact["aggregate_fact_key"]
    return result


class Inventory:
    def __init__(self, facts):
        self.by_record_set, self.by_spec = {}, {}
        for fact in facts:
            layout = fact.get("layout", {})
            self.by_record_set.setdefault(layout.get("record_set_id"), []).append(fact)
            self.by_spec.setdefault(layout.get("record_set_spec_id"), []).append(fact)

    def cells(
        self,
        record_set=None,
        *,
        spec=None,
        measure=None,
        geography=None,
        period=None,
        dimensions=None,
    ):
        result = (
            self.by_record_set.get(record_set, [])
            if spec is None
            else self.by_spec.get(spec, [])
        )
        if measure is not None:
            result = [
                f
                for f in result
                if f["observed_measure"]["source_measure_id"] == measure
            ]
        if geography is not None:
            result = [f for f in result if f["geography"]["id"] == geography]
        if period is not None:
            result = [f for f in result if f["period"]["value"] == period]
        if dimensions is not None:
            result = [f for f in result if _typed_equal(f["dimensions"], dimensions)]
        return result

    def one(self, *args, **kwargs):
        matches = self.cells(*args, **kwargs)
        if len(matches) != 1:
            raise ValueError(
                f"Expected one source cell for {args!r} {kwargs!r}; found {len(matches)}"
            )
        return _belgian(matches[0])


def _typed_equal(actual, expected):
    return actual.keys() == expected.keys() and all(
        type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items()
    )


def _eurostat(inventory, spec, period, *, record_set=None, **dimensions):
    """One Belgian Eurostat cell. ``record_set`` names one of several editions."""

    cells = (
        inventory.cells(spec=spec, geography="BE", period=period)
        if record_set is None
        else [
            fact
            for fact in inventory.cells(record_set, geography="BE", period=period)
            if fact["layout"]["record_set_spec_id"] == spec
        ]
    )
    matches = [
        fact
        for fact in cells
        if all(
            fact["dimensions"].get(key) == value for key, value in dimensions.items()
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one Eurostat cell {record_set or spec} {period} {dimensions}"
        )
    return _belgian(matches[0])


def _fpb(inventory, row, period):
    fact = inventory.one(
        f"{FPB}cy{period}.{row}", geography="BE", dimensions={}, period=period
    )
    if fact["observed_measure"]["source_name"] != "fpb_economic_outlook":
        raise ValueError(f"FPB row {row} is not an FPB outlook fact")
    return fact


def _fpb_assertion(period):
    """What FPB's outlook asserts for a year: observed to 2025, projected after."""

    return "observation" if period <= FPB_LAST_OBSERVED_YEAR else "source_projection"


def _pair(inventory, pair_id, base_period):
    """Return the reviewed numerator/denominator facts of one declared pair."""

    pair = AGEING_PAIRS[pair_id]
    if set(pair["operands"]) != {base_period, POLICY_YEAR}:
        raise ValueError(f"{pair_id} is declared for {sorted(pair['operands'])}")
    numerator = _fpb(inventory, pair["row"], POLICY_YEAR)
    denominator = _fpb(inventory, pair["row"], base_period)
    for fact, period in ((numerator, POLICY_YEAR), (denominator, base_period)):
        if _token(fact["value"]) != pair["operands"][period] or fact[
            "assertion"
        ] != _fpb_assertion(period):
            raise ValueError(f"Reviewed FPB operand {pair_id} {period} changed")
    if (
        numerator["layout"]["record_set_spec_id"]
        != denominator["layout"]["record_set_spec_id"]
        or numerator["layout"]["source_row_id"]
        != denominator["layout"]["source_row_id"]
        or numerator["observed_measure"]["source_concept"]
        != denominator["observed_measure"]["source_concept"]
    ):
        raise ValueError(f"{pair_id} numerator and denominator are not one row")
    return numerator, denominator


def _operand(role, fact):
    selector = _selector(fact)
    selector["assertion"] = fact["assertion"]
    return {"role": role, **selector}


def _roll(reference, pair_id, numerator, denominator, *, base_fact=None, members=None):
    base = {"role": "base"}
    selector = reference["ledger_selector"]
    selector["assertion"] = "observation"
    if members is not None:
        dimension, values = members
        base["expected_member_count"] = len(values)
        selector.pop("aggregate_fact_key")
        selector["dimension_values"][dimension] = list(values)
    reference.update(
        {
            "value_operation": "rolled_forward_by_ratio",
            "value_operands": [
                base,
                _operand("numerator", numerator),
                _operand("denominator", denominator),
            ],
            "period": POLICY_YEAR,
            "period_match_policy": "latest_not_after",
            "assertion_policy": "allow_source_projection"
            if numerator["assertion"] == "source_projection"
            else "observed_only",
        }
    )
    if base_fact is not None and _value(base_fact) == _value(denominator):
        # A base equal to the denominator makes the target FPB's own level of
        # the row at the policy year: declared, not hidden.
        level = (
            "projection"
            if numerator["assertion"] == "source_projection"
            else "observed level"
        )
        own = base_fact["aggregate_fact_key"] == denominator["aggregate_fact_key"]
        reference["metadata"]["ageing_target_equals"] = (
            f"FPB's {POLICY_YEAR} {level} of "
            + (
                "the base's own row"
                if own
                else "the pair's row: the base equals its denominator"
            )
        )
    reference["metadata"].update(
        {
            "ageing": "rolled_forward_by_ratio",
            "ageing_pair": pair_id,
            "ageing_source": "FPB Economic Outlook 2026-2031, June 2026 annex",
            "source_period": str(denominator["period"]["value"]),
            "target_period": str(POLICY_YEAR),
        }
    )


def _check_direct_fpb_level(fact):
    """Refuse an FPB fact read directly unless it holds its reviewed level."""

    record_set = fact["layout"]["record_set_id"]
    row = record_set.removeprefix(f"{FPB}cy{POLICY_YEAR}.")
    reviewed = FPB_DIRECT_LEVELS.get(row, {}).get(POLICY_YEAR)
    if reviewed is None:
        raise ValueError(f"{record_set} has no reviewed {POLICY_YEAR} FPB level")
    if _token(fact["value"]) != reviewed:
        raise ValueError(f"Reviewed FPB level {row} {POLICY_YEAR} changed")


def _check_onss_contributions(fact):
    """Refuse ONSS's 2025 contributions unless they hold the reviewed value in euros."""

    measure = fact["observed_measure"]
    if (
        measure["source_name"] != "onss_contributions"
        or measure["unit"] != ONSS_CONTRIBUTIONS_UNIT
        or _token(fact["value"]) != ONSS_CONTRIBUTIONS
    ):
        raise ValueError(f"Reviewed ONSS contributions {POLICY_YEAR} changed")


def _observed(reference, fact):
    """Mark a row whose base is already the policy year's own observation.

    ``observed_only`` is this module's own label, so the fact must also say it is
    an observation. An FPB fact must hold its reviewed level too, and so must ONSS's
    contributions.
    """

    if (
        reference["period"] != POLICY_YEAR
        or reference["assertion_policy"] != "observed_only"
        or reference["ledger_selector"] != _selector(fact)
        or fact["period"]["value"] != POLICY_YEAR
        or fact.get("assertion") != "observation"
    ):
        raise ValueError(f"{reference['name']} is not a {POLICY_YEAR} observation")
    if reference["name"] == "onss_worker_personal_contributions":
        _check_onss_contributions(fact)
    elif fact["observed_measure"]["source_name"] == "fpb_economic_outlook":
        _check_direct_fpb_level(fact)
    reference["period_match_policy"] = "exact"
    reference["metadata"].update(
        ageing="none: observation for the target year",
        source_period=str(POLICY_YEAR),
        target_period=str(POLICY_YEAR),
    )


def _vintage_authority(fact):
    """Return a subnational fact's typed authority; refuse an unreviewed label."""

    geography = fact["geography"]
    # _belgian has checked the vintage of ONEM's two scopes. No layer types them.
    if geography["level"] in ("country", "statistical_scope"):
        return None
    vintage, authority = GEOGRAPHY_VINTAGES[geography["level"]]
    if geography["vintage"] != vintage:
        raise ValueError(
            f"{geography['level']} fact carries vintage {geography['vintage']!r}; "
            f"the reviewed mapping names {vintage!r}."
        )
    return authority


def _measure_kind(measure):
    if measure == SELF_EMPLOYMENT_INCOME:
        return "prepared_column"
    if measure.startswith("belgium_"):
        return "rules_output"
    return "transported_input" if measure in TRANSPORTED_INPUTS else "prepared_column"


def _reference(
    fact,
    *,
    name,
    contract,
    category,
    entity,
    measure,
    family,
    reference_set,
    status,
    method_card,
    measure_kind,
    method_card_status=SESSION_DECISION,
    reason=None,
    note=None,
    filter_column=None,
    period=None,
    tolerance=None,
):
    """One row. A parked row gives its ``reason``; an active one may give a ``note``."""

    if status == "active" and reason:
        raise ValueError(f"{name} is active, so it can't have a parking reason.")
    if reason and note:
        raise ValueError(f"{name} can't have both a parking reason and a note.")
    provider = CATEGORIES[category][0]
    role = {
        "calibration": "calibration",
        "precal": "pre_calibration",
        "holdout": "validation",
        "diagnostic": "diagnostic",
    }[reference_set]
    result = {
        "name": name,
        "ledger_selector": _selector(fact),
        "entity": entity,
        "measure": measure,
        "period": fact["period"]["value"] if period is None else period,
        "family": family,
        "category_id": category,
        "assertion_policy": "observed_only",
        "metadata": {
            "contract_target_id": contract,
            "activation_status": status,
            "criticality": "release_blocking"
            if reference_set in {"calibration", "precal"}
            else "diagnostic",
            "measure_kind": measure_kind,
            "publisher": PROVIDERS[provider],
            "target_role": role,
            "reference_set": reference_set,
            "method_card_row": method_card,
            "method_card_status": method_card_status,
        },
    }
    authority = _vintage_authority(fact)
    if authority is not None:
        result["metadata"].update(
            geography_vintage=fact["geography"]["vintage"],
            geography_vintage_authority=authority,
        )
    if tolerance is not None:
        result["metadata"]["fit_tolerance"] = tolerance
    if filter_column is not None:
        result["filter"] = filter_column
    if reason:
        result["metadata"]["parking_reason"] = reason
    if reason or note:
        result["notes"] = reason or note
    return result


def _hierarchy(rows, labels):
    used = sorted({row["category_id"] for row in rows})
    return {
        "providers": {
            provider: {"label": PROVIDERS[provider]}
            for provider in sorted({CATEGORIES[category][0] for category in used})
        },
        "categories": {
            category: {
                "provider_id": CATEGORIES[category][0],
                "label": CATEGORIES[category][1],
            }
            for category in used
        },
        "target_labels": {
            contract: labels[contract]
            for contract in sorted(
                {row["metadata"]["contract_target_id"] for row in rows}
            )
        },
    }


def _a1_classes(inventory):
    """Read A.1's EUR 1,000 classes and their bounds from Chronicle's constraints."""

    facts = inventory.cells(
        A1.format(component="taxable_income"), measure="declarations", geography="BE"
    )
    classes = []
    for fact in facts:
        code = fact["dimensions"][A1_CLASS]
        if code == "all":
            continue
        bounds = {"lower": None, "upper": None}
        for row in fact["universe_constraints"]["constraints"]:
            if row["variable"] != "tax_return.net_taxable_income":
                continue
            if row.get("unit") != "eur":
                raise ValueError(f"A.1 class {code} bound is not in euros")
            if row["operator"] in {">", ">="}:
                bounds["lower"] = (row["value"], row["operator"])
            elif row["operator"] == "<":
                bounds["upper"] = row["value"]
            else:
                raise ValueError(f"A.1 class {code} has operator {row['operator']}")
        classes.append((bounds["lower"], bounds["upper"], code))
    classes.sort(key=lambda row: row[0][0])
    previous = None
    for index, ((lower, operator), upper, code) in enumerate(classes):
        if index == 0:
            if (lower, operator) != (0, ">"):
                raise ValueError("A.1's first class must exclude zero income")
        elif (lower, operator) != (previous, ">="):
            raise ValueError(f"A.1 class {code} leaves a gap or overlap")
        previous = upper
    if classes[-1][1] is not None or len(classes) != 101:
        raise ValueError("A.1 must hold 101 classes ending in an open top class")
    return [(lower, upper, code) for (lower, _), upper, code in classes]


def _band_members(classes):
    members = {}
    ends = {code: end for _, end, code in classes}
    for band, lower, upper in STANDIN_BANDS:
        inside = [
            code
            for start, end, code in classes
            if start >= lower and (upper is None or (end is not None and end <= upper))
        ]
        edges = [start for start, _, code in classes if code in inside]
        if not inside or edges[0] != lower or ends[inside[-1]] != upper:
            raise ValueError(f"Band {band} does not sit on A.1 class edges")
        members[band] = inside
    flat = [code for band in members for code in members[band]]
    if flat != [code for _, _, code in classes]:
        raise ValueError("Stand-in bands must partition A.1's positive classes")
    return members


def onem_facts(inventory):
    """ONEM's 2025 facts for the step, or None without any. Some of them: an error."""

    if not any(inventory.cells(name) for name in ONEM_RECORD_SETS.values()):
        return None
    jobseeker = {_JOB_SEARCH: "jobseeker"}
    in_table = {**jobseeker, "onem_rva.admission_basis": "work_sex_household_table"}

    def read(name, dimensions):
        return inventory.one(ONEM_RECORD_SETS[name], dimensions=dimensions)

    facts = {
        "total": read("total", {}),
        "others": [
            read("parts", {_JOB_SEARCH: part})
            for part in ("non_jobseeker", "specific_exemption")
        ],
        # The row for all statuses, the only one without a status dimension.
        "areas": {area: read(area, jobseeker) for area in ONEM_AREAS},
        "sexes": {sex: read(sex, {**in_table, "person.sex": sex}) for sex in SEXES},
        "both_sexes": read("all", in_table),
    }
    for slug, (_, level, area, vintage) in ONEM_AREAS.items():
        place = facts["areas"][slug]["geography"]
        if (place["level"], place["id"], place["vintage"]) != (level, area, vintage):
            raise ValueError(f"ONEM's area {slug} has another geography: {place}.")
    return facts


def unemployment_target(inventory):
    """The national ONEM row and its label: 2025's payments, or 2024's without them."""

    shared = {
        "name": UNEMPLOYMENT_TARGET,
        "contract": UNEMPLOYMENT_TARGET,
        "category": "onem.caseloads",
        "entity": "person",
        "measure": "receives_unemployment_benefit",
        "family": "caseloads",
        "reference_set": "calibration",
        "method_card": "BE-MC6",
        "measure_kind": "receipt_flag",
        "tolerance": "0.05",
    }
    facts = onem_facts(inventory)
    if facts is None:
        row = _reference(
            # By record set: the 2025 fact has the same specification id.
            inventory.one(
                f"{_ONEM}unemployment.cy2024.complete_unemployment.country",
                geography="BE",
            ),
            status="requires_ageing_ruling_and_receipt_binding",
            reason=(
                "No declared ageing pair: FPB publishes jobseeker levels, not "
                "benefit recipients. Chronicle holds no 2025 ONEM/RVA count, so "
                "this 2024 count is never fitted. Kept unaged at its 2024 source "
                "period. Also needs W3's receipt contract for unemployment."
            ),
            **shared,
        )
        ageing = "none declared: no recipient series"
        label = (
            "ONEM/RVA complete-unemployment benefit recipients, 2024 monthly average "
            "(parked, unaged)"
        )
    else:
        parked = UNEMPLOYMENT_STATUS != "active"
        row = _reference(
            facts["total"],
            status=UNEMPLOYMENT_STATUS,
            method_card_status=UNEMPLOYMENT_DECISION,
            reason=UNEMPLOYMENT_REASON if parked else None,
            note=None if parked else UNEMPLOYMENT_TARGET_NOTE,
            **shared,
        )
        ageing = ONEM_AGEING
        label = (
            f"ONEM/RVA complete-unemployment payments, {POLICY_YEAR} monthly average"
        )
    row["period_match_policy"] = "exact"
    row["metadata"]["ageing"] = ageing
    return row, label


def calibration_references(inventory, pairs, members):
    rows, labels = [], {}
    for region in REGIONS:
        for sex in SEXES:
            for band in AGE_BANDS:
                fact = inventory.one(
                    STATBEL_POPULATION.format(year=POLICY_YEAR),
                    geography=region,
                    dimensions={"person.age_band": band, "person.sex": sex},
                )
                code = region.lower()
                rows.append(
                    _reference(
                        fact,
                        name=f"statbel_population_by_region_sex_age__{code}__{sex}__a{band}",
                        contract="statbel_population_by_region_sex_age",
                        category="statbel.demography",
                        entity="person",
                        measure="people",
                        family="demography",
                        reference_set="calibration",
                        status="active",
                        method_card="BE-MC6",
                        measure_kind="prepared_column",
                        method_card_status="adopted_d3517",  # Max, 2026-12-07, d3517
                        filter_column=f"population_region_{code}_{sex}_age_{band}_indicator",
                        tolerance="0.02",
                    )
                )
                rows[-1]["period_match_policy"] = "exact"
                rows[-1]["metadata"].update(
                    {
                        "ageing": "none: observation for the target year",
                        "source_snapshot": f"1 January {POLICY_YEAR} resident population",
                        "target_period": str(POLICY_YEAR),
                        "policy_year_decision": POLICY_YEAR_DECISION,
                    }
                )
    labels["statbel_population_by_region_sex_age"] = (
        f"Statbel resident population on 1 January {POLICY_YEAR} by region, sex and age band"
    )
    count_num, count_den = pairs["fpb_t07_total_population"]
    money_num, money_den = pairs["fpb_t11_total_resources"]
    for band, lower, upper in STANDIN_BANDS:
        anchor = inventory.one(
            A1.format(component="taxable_income"),
            measure="declarations",
            geography="BE",
            dimensions={A1_CLASS: members[band][0]},
        )
        money_anchor = inventory.one(
            A1.format(component="taxable_income"),
            measure="taxable_income_eur",
            geography="BE",
            dimensions={A1_CLASS: members[band][0]},
        )
        for kind, fact, contract, measure, numerator, denominator, pair_id in (
            (
                "count",
                anchor,
                "statbel_a1_standin_declarations_by_band",
                "tax_units",
                count_num,
                count_den,
                "fpb_t07_total_population",
            ),
            (
                "money",
                money_anchor,
                "statbel_a1_standin_taxable_income_by_band",
                STANDIN_MONEY_COLUMN,
                money_num,
                money_den,
                "fpb_t11_total_resources",
            ),
        ):
            row = _reference(
                fact,
                name=f"{contract.removesuffix('_by_band')}__{band}",
                contract=contract,
                category="statbel.fiscal_income",
                entity="tax_unit",
                measure=measure,
                family="fiscal_income",
                reference_set="calibration",
                status="requires_prerequisites",
                method_card="BE-MC5",
                measure_kind="prepared_column",
                reason=STANDIN_REASON,
                filter_column=f"statbel_a1_standin_band_{band}_indicator",
                tolerance="0.05",
            )
            _roll(
                row, pair_id, numerator, denominator, members=(A1_CLASS, members[band])
            )
            row["metadata"].update(
                {
                    "reference_value_kind": kind,
                    "required_reference_profile": "aging_index",
                    "required_measurement_binding": STANDIN_MEASUREMENT,
                    "reference_prerequisites": json.dumps(
                        [
                            "reference_profile:aging_index",
                            f"measurement:{STANDIN_MEASUREMENT}",
                        ],
                        separators=(",", ":"),
                    ),
                    "interval_table_id": STANDIN_TABLE,
                    "declaration_universe": DECLARATION_UNIVERSE,
                    "standin_band": band,
                    "standin_band_lower_eur_iy2023": str(lower),
                    "standin_band_upper_eur_iy2023": "open"
                    if upper is None
                    else str(upper),
                }
            )
            rows.append(row)
    labels["statbel_a1_standin_declarations_by_band"] = (
        "Stand-in income (d1952): Statbel A.1 declarations by broad band of total "
        "net taxable income, rolled to 2025 (parked)"
    )
    labels["statbel_a1_standin_taxable_income_by_band"] = (
        "Stand-in income (d1952): Statbel A.1 total net taxable income by broad "
        "band, rolled to 2025 (parked)"
    )
    for declaration_type in ("joint", "individual"):
        fact = inventory.one(
            spec=B4,
            measure="declarations",
            geography="BE",
            dimensions={
                "tax_return.age_band": "all",
                "tax_return.decile": 1,
                "tax_return.declaration_type": declaration_type,
            },
        )
        row = _reference(
            fact,
            name=f"statbel_b4_declarations__{declaration_type}",
            contract="statbel_b4_declarations_by_type",
            category="statbel.fiscal_income",
            entity="tax_unit",
            measure="tax_units",
            family="fiscal_income",
            reference_set="calibration",
            status="requires_declared_tax_units",
            method_card="BE-MC4",
            measure_kind="prepared_column",
            reason=B4_REASON,
            filter_column=f"{declaration_type}_declaration_indicator",
            tolerance="0.05",
        )
        _roll(
            row,
            "fpb_t07_total_population",
            count_num,
            count_den,
            members=("tax_return.decile", list(range(1, 11))),
        )
        row["metadata"].update(
            reference_value_kind="count", declaration_universe=DECLARATION_UNIVERSE
        )
        rows.append(row)
    labels["statbel_b4_declarations_by_type"] = (
        "Statbel B.4 joint and individual declarations (all ages, deciles 1-10 "
        "summed), rolled to 2025 (parked)"
    )
    for group in B1_GROUPS:
        fact = inventory.one(
            spec=B1_VALUES if group.startswith("decile") else B1_PERCENTILES,
            measure="total_tax_eur",
            geography="BE",
            dimensions={"tax_return.rank_group": group},
        )
        row = _reference(
            fact,
            name=f"statbel_b1_enrolled_tax__{group}",
            contract="statbel_b1_enrolled_tax_by_rank_group",
            category="statbel.income_tax",
            entity="tax_unit",
            measure="statbel_b1_enrolled_tax_proxy_v1_eur",
            family="income_tax",
            reference_set="calibration",
            status="inactive_pending_b1_checks",
            method_card="BE-MC5",
            measure_kind="prepared_column",
            reason=B1_REASON,
            filter_column=f"statbel_b1_rank_group_{group}_indicator",
            tolerance="0.05",
        )
        row["signed"] = True
        row["period_match_policy"] = "exact"
        row["metadata"].update(
            {
                "ageing": "none declared: B.1 checks failed",
                "reference_value_kind": "money",
                "source_period": "2023",
            }
        )
        rows.append(row)
    labels["statbel_b1_enrolled_tax_by_rank_group"] = (
        "Statbel B.1 total enrolled tax by decile 1-9 and top percentiles 91-100, "
        "income year 2023 (inactive: checks failed)"
    )
    # BE-MC6 sets the 5% tolerance of the three administrative rows below. Their
    # selection, ageing and measures are the Belgium session's to settle, except
    # that GRAPA waits for the legal-pension step to run. Each row keeps a
    # pending status. ONSS contributions and FPB net mixed income are holdouts.
    row, label = unemployment_target(inventory)
    rows.append(row)
    labels[UNEMPLOYMENT_TARGET] = label
    for (
        name,
        fpb_row,
        category,
        entity,
        measure,
        family,
        status,
        decision,
        reason,
        label,
    ) in (
        (
            "fpb_unemployment_benefit_expenditure",
            "social_benefits_detail.social_security_cash_unemployment",
            "fpb.benefit_expenditure",
            "household",
            "belgium_unemployment_ordinary_annual_payable_amount",
            "benefit_expenditure",
            "requires_receipt_contract_and_rules_binding",
            SESSION_DECISION,
            RULES_REASON.format(
                module="be/regulations/unemployment/pilot_oracle_pipeline.yaml"
            )
            + " Unemployment history inputs and W3's receipt contract are also missing.",
            "FPB social-security unemployment benefits, 2025 (parked)",
        ),
        (
            "fpb_grapa_expenditure",
            "social_benefits_detail.federal_government_cash_income_guarantee_for_older_people",
            "fpb.benefit_expenditure",
            "person",
            "belgium_grapa_income_guarantee_for_elderly_annual_amount",
            "benefit_expenditure",
            "requires_pension_route_d1902",
            PENSION_DECISION,
            "GRAPA tests pension income. "
            + PENSION_WAIT
            + " "
            + RULES_REASON.format(
                module="be/statutes/income_guarantee_for_elderly/payable_amount.yaml"
            ),
            "FPB income guarantee for older people (GRAPA), 2025 (parked)",
        ),
    ):
        fact = _fpb(inventory, fpb_row, POLICY_YEAR)
        row = _reference(
            fact,
            name=name,
            contract=name,
            category=category,
            entity=entity,
            measure=measure,
            family=family,
            reference_set="calibration",
            status=status,
            method_card="BE-MC6",
            measure_kind=_measure_kind(measure),
            method_card_status=decision,
            reason=reason,
            tolerance="0.05",
        )
        _observed(row, fact)
        rows.append(row)
        labels[name] = label
    return rows, labels


def precal_references(communes):
    rows = []
    for code in sorted(communes):
        fact = _belgian(communes[code], communes)
        row = _reference(
            fact,
            name=f"statbel_population_by_commune__nis{code}",
            contract="statbel_population_by_commune",
            category="statbel.geography_support",
            entity="person",
            measure="people",
            family="geography_support",
            reference_set="precal",
            status="active",
            method_card="BE-MC12",
            measure_kind="prepared_column",
            method_card_status="adopted_d1902",  # Max, 2026-11-28, d1902
        )
        row["metadata"].update(
            {
                "precal_use": "atomic_geography_support",
                "ageing": "none: support shares at 1 January 2025",
            }
        )
        rows.append(row)
    labels = {
        "statbel_population_by_commune": "Statbel resident population by NIS 2025 commune, 1 January 2025 (atomic geography support)",
    }
    return rows, labels


def _decimal(value):
    return Fraction(_token(value))


def _number(value):
    """An exact decimal edge as a JSON number: an integer when it is whole."""

    return int(value) if value.denominator == 1 else float(value)


def _member_selector(facts):
    """One selector that reads exactly ``facts`` through rosters, without keys.

    The members must agree on every scalar field. Dimensions that vary across
    them become rosters and their record sets a list; the roster product must
    equal the member count, so the rosters name no cell outside the members.
    The resolved-read entry lists the members' keys.
    """

    selector = _selector(facts[0], pin_key=False)
    varying = {"record_set_id", "dimension_values"}
    for fact in facts[1:]:
        other = _selector(fact, pin_key=False)
        if {key: other[key] for key in other if key not in varying} != {
            key: selector[key] for key in selector if key not in varying
        }:
            raise ValueError("Summed members disagree outside their dimension values")
    selector["record_set_id"] = sorted(
        {fact["layout"]["record_set_id"] for fact in facts}
    )
    product = 1
    for name in selector["dimensions"]:
        values = sorted({fact["dimensions"][name] for fact in facts}, key=str)
        selector["dimension_values"][name] = values if len(values) > 1 else values[0]
        product *= len(values)
    keys = {fact["aggregate_fact_key"] for fact in facts}
    if len(keys) != len(facts) or product != len(facts):
        raise ValueError("Summed members must fill their roster product exactly once")
    return selector


def _wage_classes(inventory, period=WAGE_PERIOD):
    """Return T17's cells at one quarter by class, each class one cell per age and sex.

    The quarter's labels must be exactly the reviewed classes plus unknown pay,
    and each class must lie in one record set per sex.
    """

    cells = inventory.cells(
        spec=WAGE_SPEC, measure=WAGE_MEASURE, geography="BE", period=period
    )
    expected = {label for _, label, _, _ in WAGE_CLASSES} | {WAGE_UNKNOWN_CLASS}
    if {fact["dimensions"].get(WAGE_CLASS) for fact in cells} != expected:
        raise ValueError(f"RSZ T17's {period} daily-wage classes changed")
    if {tuple(sorted(fact["dimensions"])) for fact in cells} != {
        ("rsz.age_class", WAGE_CLASS, "rsz.sex")
    }:
        raise ValueError("RSZ T17 cells must carry exactly age, sex and wage class")
    ages = sorted({fact["dimensions"]["rsz.age_class"] for fact in cells})
    sexes = sorted({fact["dimensions"]["rsz.sex"] for fact in cells})
    grid = sorted((age, sex) for age in ages for sex in sexes)
    by_class = {}
    for label in sorted(expected):
        members = [
            _belgian(fact) for fact in cells if fact["dimensions"][WAGE_CLASS] == label
        ]
        record_sets = {}
        for fact in members:
            record_sets.setdefault(fact["layout"]["record_set_id"], set()).add(
                fact["dimensions"]["rsz.sex"]
            )
        if (
            sorted(
                (fact["dimensions"]["rsz.age_class"], fact["dimensions"]["rsz.sex"])
                for fact in members
            )
            != grid
            or len(record_sets) != len(sexes)
            or any(len(owned) != 1 for owned in record_sets.values())
            or any(not name.endswith(f".{WAGE_MEASURE}") for name in record_sets)
            or any(
                fact["entity"]["name"] != "person"
                or fact["observed_measure"]["unit"] != "count"
                or fact["period"]["type"] != "quarter"
                or fact["assertion"] != "observation"
                for fact in members
            )
        ):
            raise ValueError(f"RSZ T17 class {label!r} is not one cell per age and sex")
        by_class[label] = members
    return by_class, ages, sexes


def wage_surface_references(inventory, period=WAGE_PERIOD):
    """Five active precal rows, one per known-pay class, each summing 24 cells."""

    by_class, ages, sexes = _wage_classes(inventory, period)
    rows = []
    for slug, label, lower, upper in WAGE_CLASSES:
        members = by_class[label]
        row = _reference(
            members[0],
            name=f"{WAGE_CONTRACT}__{slug}",
            contract=WAGE_CONTRACT,
            category="onss.wage_distribution",
            entity="person",
            measure="people",
            family="wage_distribution",
            reference_set="precal",
            status=WAGE_STATUS,
            method_card="BE-MC3",
            measure_kind="prepared_column",
            method_card_status=PAY_DECISION,
            note=WAGE_NOTE,
        )
        row["ledger_selector"] = _member_selector(members)
        row["value_operation"] = "sum"
        row["expected_member_count"] = len(members)
        row["period_match_policy"] = "exact"
        row["metadata"].update(
            {
                "precal_use": "quantile_surface:wages",
                "quantile_surface_resource": SURFACE_RESOURCE,
                "daily_wage_class": label,
                "daily_wage_lower_eur": str(lower),
                "daily_wage_upper_eur": "open" if upper is None else str(upper),
                "ageing": f"none: quarter-end stock on {WAGE_STOCK_DAY[period]}",
                "source_snapshot": f"RSZ/ONSS employees at the end of {period}",
            }
        )
        rows.append(row)
    labels = {
        WAGE_CONTRACT: (
            f"RSZ/ONSS employees on {WAGE_STOCK_DAY[period]} by daily-wage class, summed over "
            "age and sex (wage quantile surface)"
        )
    }
    return rows, labels, {"by_class": by_class, "ages": ages, "sexes": sexes}


def _wage_row(slug):
    return f"{WAGE_CONTRACT}__{slug}"


def pay_bands(annual_factor):
    """Daily class edges times one annual factor, computed exactly."""

    factor = Fraction(annual_factor)

    def edge(value):
        return None if value is None else float(value * factor)

    return {
        "bands": [
            {
                "lower": edge(lower),
                "upper": edge(upper),
                "reference": _wage_row(slug),
            }
            for slug, _, lower, upper in WAGE_CLASSES
        ]
    }


def pay_tail(anchors=PAY_TAIL_ANCHORS):
    return {
        "method": "pareto",
        "estimator": {
            "id": "grouped_pareto_mle@1",
            "anchor_references": [_wage_row(slug) for slug in anchors],
            "bracket": ["1.00000095367431640625", "64"],
            "iterations": 64,
        },
    }


def earnings_bands_document():
    return {
        "schema_version": 1,
        "country": "be",
        "generator": "tools/generate_be_target_references.py",
        "status": PAY_DECISION,
        "description": (
            "Annual pay bands in euros for transport.quantile_map@"
            f"{3 if JOB_STATUS == 'active' else 2}: RSZ's daily "
            "wage classes in quantile_surfaces.json times one annual factor. "
            "be.earnings.map reads them after calibration. Max decided the map and "
            "its factor on 2026-12-23 (d4552)."
        ),
        "surface_resource": SURFACE_RESOURCE,
        "source_period": WAGE_PERIOD,
        "annual_factor": PAY_ANNUAL_FACTOR,
        "annual_factor_basis": (
            "RSZ annual key figures 2025, all employees: 611,652,552 full-time "
            "paid days plus 1,887,231.3 thousand part-time hours at 7.6 hours a "
            "day, over 4,126,003 workers (the average of four quarter ends), "
            "times 1 plus premiums over ordinary pay (12,873,048 over "
            "171,074,878.6, in thousands of euros). Everyone is assumed to work "
            "the average year."
        ),
        "map_bands": pay_bands(PAY_ANNUAL_FACTOR),
        "tail": pay_tail(),
    }


def _pay_mix(by_class):
    """Literal weights for the four runs that mix RSZ classes, to 8 places."""

    count = {
        label: sum((_value(fact) for fact in facts), Fraction())
        for label, facts in by_class.items()
    }
    labels = [label for _, label, _, _ in WAGE_CLASSES]
    c1, c2, c3, c4, c5 = labels
    known = sum(count[label] for label in labels)
    low, high = count[c1] + count[c2], count[c4] + count[c5]

    def same(**changes):
        rows = [{label: 1.0} for label in labels]
        for key, row in changes.items():
            rows[int(key[1:]) - 1] = row
        return rows

    def rounded(value):
        return round(float(value), 8)

    keep_low = rounded(1 - known * PAY_WORKERS_ABROAD / low)
    keep_high = rounded(1 - known * PAY_WORKERS_ABROAD / high)
    # Where the top class's half-time workers land on the main run's tail.
    alpha = PAY_MAIN_EXPONENT
    third = 1 - (300 / 400) ** alpha
    fifth = (300 / 600) ** alpha
    fourth = 1 - third - fifth
    return {
        "unknown_low": same(
            c1={c1: 1.0, WAGE_UNKNOWN_CLASS: rounded(count[c1] / low)},
            c2={c2: 1.0, WAGE_UNKNOWN_CLASS: rounded(count[c2] / low)},
        ),
        "uneven_work_time": [
            {c1: 1.0, c2: 0.25, c3: 0.25},
            {c2: 0.75, c4: 0.25},
            {c3: 0.75, c5: rounded(third / 4)},
            {c4: 0.75, c5: rounded(fourth / 4)},
            {c5: rounded(0.75 + fifth / 4)},
        ],
        "residents_low": same(c1={c1: keep_low}, c2={c2: keep_low}),
        "residents_high": same(c4={c4: keep_high}, c5={c5: keep_high}),
    }


def _mixed_rows(rows, by_class, weights):
    result = []
    for row, mix in zip(rows, weights, strict=True):
        row = copy.deepcopy(row)
        operands = []
        for label, weight in mix.items():
            selector = _member_selector(by_class[label])
            operands.append(
                {
                    "label": label,
                    "weight": weight,
                    "record_set_id": selector["record_set_id"],
                    "dimension_values": selector["dimension_values"],
                    "expected_member_count": len(by_class[label]),
                }
            )
        for key in ("record_set_id", "dimension_values"):
            row["ledger_selector"].pop(key)
        row.pop("expected_member_count")
        row["value_operation"] = "linear_combination"
        row["value_operands"] = operands
        result.append(row)
    return result


def pay_scenarios_document(inventory):
    """The pay runs. None is packaged.

    Five change the pay rows. Nobody has approved their rows, so they are parked here,
    and the list of decided rows has no entry for them. The builder doesn't read that
    list: it can make every run's documents, with the main rows' labels.
    """

    rows, _, wages = wage_surface_references(inventory)
    q4_rows, _, _ = wage_surface_references(inventory, period="2025-Q4")
    by_class = wages["by_class"]
    sets = {
        "q4_classes": q4_rows,
        **{
            name: _mixed_rows(rows, by_class, weights)
            for name, weights in _pay_mix(by_class).items()
        },
    }
    for row in (row for changed in sets.values() for row in changed):
        row["metadata"].update(
            activation_status=PAY_RUN_STATUS,
            method_card_status=SESSION_DECISION,
            parking_reason=PAY_RUN_REASON,
        )
        row["notes"] = PAY_RUN_REASON

    def run(change, *, rows="main", factor=PAY_ANNUAL_FACTOR, tail=PAY_TAIL_ANCHORS):
        return {
            "change": change,
            "class_rows": rows,
            "annual_factor": factor,
            "map_bands": pay_bands(factor),
            "tail": pay_tail(tail),
        }

    return {
        "schema_version": 1,
        "country": "be",
        "generator": "tools/generate_be_target_references.py",
        "status": SESSION_DECISION,
        "description": (
            "Sensitivity runs for the Belgian pay map. Each changes one thing "
            "from the main run and keeps its weights. They are assumptions, not "
            "bounds or estimates. These rows are not in the package. The builder "
            "refuses every run while the pay switch is off, and rows that differ "
            "from the main run's need their own decision."
        ),
        "class_rows": sets,
        "runs": {
            "q4_classes": run(
                "RSZ classes for 2025-Q4 in place of 2025-Q1", rows="q4_classes"
            ),
            "unknown_low": run(
                "Workers with unknown pay join the lowest two classes in proportion",
                rows="unknown_low",
            ),
            "uneven_work_time": run(
                "A quarter of each class works half as much as the rest, with "
                "average paid time unchanged. The quarter and the half are "
                "assumptions",
                rows="uneven_work_time",
                factor=PAY_RUN_FACTORS["uneven_work_time"],
            ),
            "residents_low": run(
                "1% of known-pay workers live abroad, all in the lowest two classes",
                rows="residents_low",
            ),
            "residents_high": run(
                "1% of known-pay workers live abroad, all in the top two classes",
                rows="residents_high",
            ),
            "tail_150": run(
                "The top tail is fitted from EUR 150 a day",
                tail=PAY_TAIL_150_ANCHORS,
            ),
            "known_pay_days": run(
                "Paid days divided by known-pay workers",
                factor=PAY_RUN_FACTORS["known_pay_days"],
            ),
        },
    }


_PENSION_LABEL = re.compile(
    r"(?P<lower>[0-9.]+,[0-9]{2})(?: - (?P<upper>[0-9.]+,[0-9]{2})| en >)"
)


def _printed_eur(text):
    return Fraction(text.replace(".", "").replace(",", "."))


def _pension_bands(facts):
    """Read SFPD's bands from Chronicle's universe constraints, tiled half-open.

    Chronicle bounds each band lower <= amount <= upper in euro cents, and the
    top band below only. Each surface band runs from its lower bound to the
    next band's, which must sit exactly one cent above its upper bound; the
    printed label must state the same bounds. No band may end below its lower
    bound, so the floors rise strictly and no surface band is empty.
    """

    cent = Fraction(1, 100)
    bands = []
    for fact in facts:
        label = fact["dimensions"][PENSION_BAND]
        bounds = {}
        for row in fact["universe_constraints"]["constraints"]:
            if row["variable"] != PENSION_AMOUNT:
                continue
            if (
                row.get("unit") != "eur"
                or row["operator"] not in {">=", "<="}
                or row["operator"] in bounds
            ):
                raise ValueError(f"SFPD band {label!r} has an unexpected bound")
            bounds[row["operator"]] = _decimal(row["value"])
        printed = _PENSION_LABEL.fullmatch(label)
        if (
            printed is None
            or bounds.get(">=") != _printed_eur(printed["lower"])
            or bounds.get("<=")
            != (None if printed["upper"] is None else _printed_eur(printed["upper"]))
        ):
            raise ValueError(f"SFPD band {label!r} disagrees with its constraints")
        bands.append((bounds[">="], bounds.get("<="), label, fact))
    bands.sort(key=lambda band: band[0])
    if not bands or bands[0][0] != cent:
        raise ValueError("SFPD's first band must start at one cent")
    tiled = []
    for index, (lower, last_cent, label, fact) in enumerate(bands):
        following = bands[index + 1][0] if index + 1 < len(bands) else None
        if last_cent is not None and last_cent < lower:
            raise ValueError(f"SFPD band {label!r} ends below its lower bound")
        if (following is None) != (last_cent is None) or (
            following is not None and last_cent + cent != following
        ):
            raise ValueError(f"SFPD band {label!r} leaves a gap or overlap")
        tiled.append((lower, following, last_cent, label, fact))
    return tiled


def _edge_text(edge):
    return str(edge) if edge.denominator == 1 else str(float(edge))


def _edge_slug(edge):
    return _edge_text(edge).replace(".", "_")


def pension_surface_references(inventory):
    """Twenty-six parked precal rows, one per SFPD group 1 amount band."""

    facts = inventory.cells(PENSION_RECORD_SET, measure="recipients", geography="BE")
    for fact in facts:
        _belgian(fact)
        dimensions = dict(fact["dimensions"])
        dimensions.pop(PENSION_BAND, None)
        if (
            dimensions != PENSION_COHORT
            or fact["entity"]["name"] != "person"
            or fact["observed_measure"]["unit"] != "count"
            or fact["period"] != {"type": "month", "value": "2025-01"}
            or fact["assertion"] != "observation"
        ):
            raise ValueError("SFPD group 1 left its reviewed cohort")
    (total,) = [
        fact
        for fact in facts
        if fact["dimensions"][PENSION_BAND] == PENSION_TOTAL_LABEL
    ]
    bands = _pension_bands([fact for fact in facts if fact is not total])
    if len(bands) != 26 or sum(
        (_value(band[-1]) for band in bands), Fraction()
    ) != _value(total):
        raise ValueError("SFPD's 26 bands must sum to their published total")
    rows = []
    for lower, upper, _, label, fact in bands:
        row = _reference(
            fact,
            name=(
                f"{PENSION_CONTRACT}__{_edge_slug(lower)}_"
                + ("plus" if upper is None else f"to_{_edge_slug(upper)}")
            ),
            contract=PENSION_CONTRACT,
            category="sfpd.pension_distribution",
            entity="person",
            measure="people",
            family="pension_distribution",
            reference_set="precal",
            status=PENSION_STATUS,
            method_card="BE-MC3",
            measure_kind="prepared_column",
            method_card_status=PENSION_DECISION,
            reason=PENSION_REASON,
        )
        row["period_match_policy"] = "exact"
        row["metadata"].update(
            {
                "precal_use": "quantile_surface:legal_pensions",
                "quantile_surface_resource": SURFACE_RESOURCE,
                "monthly_amount_band": label,
                "band_lower_eur": _edge_text(lower),
                "band_upper_eur": "open" if upper is None else _edge_text(upper),
                "ageing": "none: beneficiary stock on 1 January 2025, monthly amounts",
                "source_snapshot": "SFPD legal-pension beneficiaries on 1 January 2025",
            }
        )
        rows.append(row)
    labels = {
        PENSION_CONTRACT: (
            "SFPD legal-pension recipients (employees and self-employed) on "
            "1 January 2025 by gross monthly amount band (pension quantile "
            "surface, parked)"
        )
    }
    return rows, labels, {"bands": bands, "total": total}


def job_employees_name(region, sex, age, quarter):
    """The row that counts one cell's employees at one quarter end."""

    ending = quarter.replace("-", "").lower()
    return f"{JOB_CONTRACT}__{region.lower()}__{sex}__{age}__{ending}"


def job_residents_name(region, sex, age):
    """The row that counts one cell's residents."""

    return f"{JOB_RESIDENTS_CONTRACT}__{region.lower()}__{sex}__{age}"


def _observed_people(fact, period_type):
    """Whether a fact is an observed count of persons over this type of period."""

    return (
        fact["entity"]["name"] == "person"
        and fact["observed_measure"]["unit"] == "count"
        and fact["period"]["type"] == period_type
        and fact["assertion"] == "observation"
    )


def _job_employees(inventory):
    """Table 6's cells by quarter, sex, age class and place, each there once.

    A district must lie in its own region. The four other places have no region.
    """

    places = {
        **{
            district: {
                "rsz.residence_district": district,
                "rsz.residence_region": region,
            }
            for region, districts in JOB_DISTRICTS.items()
            for district in districts
        },
        **{place: {"rsz.residence_district": place} for place in JOB_OTHER_PLACES},
    }
    age_classes = [age_class for _, age_class, *_ in JOB_AGES]
    expected = Counter(
        itertools.product(JOB_QUARTERS, JOB_SEXES.values(), age_classes, places)
    )
    found, cells = Counter(), {}
    for fact in inventory.cells(spec=JOB_SPEC):
        names = ("rsz.sex", "rsz.age_class", "rsz.residence_district")
        cell = (
            fact["period"]["value"],
            *(fact["dimensions"].get(name) for name in names),
        )
        found[cell] += 1
        cells[cell] = _belgian(fact)
    # repr keeps the number -20 apart from the label "-20".
    missing = sorted((expected - found).elements(), key=repr)
    extra = sorted((found - expected).elements(), key=repr)
    if missing or extra:
        raise ValueError(
            "RSZ table 6 must hold each quarter, sex, age class and place once. "
            f"{len(missing)} missing: {missing[:3]}. {len(extra)} extra: {extra[:3]}."
        )
    for cell, fact in cells.items():
        _, sex, age_class, place = cell
        dimensions = {"rsz.age_class": age_class, "rsz.sex": sex, **places[place]}
        if fact["dimensions"] != dimensions:
            raise ValueError(
                f"RSZ table 6's {cell} must have the dimensions {dimensions}, "
                f"not {fact['dimensions']}."
            )
        measure = fact["observed_measure"]["source_measure_id"]
        if measure != WAGE_MEASURE or not _observed_people(fact, "quarter"):
            raise ValueError(
                f"RSZ table 6's {cell} isn't an observed quarterly count of employees."
            )
    return cells


def _check_job_totals(inventory, employees):
    """Table 6's 47 places must add up to table 17's total, unknown pay included.

    This catches a source that reads the label "-20" as a number in some quarters.
    That would lose people under 20 without an error.
    """

    for quarter in JOB_QUARTERS:
        gaps = Counter()
        by_class, _, _ = _wage_classes(inventory, quarter)
        for fact in itertools.chain.from_iterable(by_class.values()):
            dimensions = fact["dimensions"]
            cell = dimensions["rsz.sex"], dimensions["rsz.age_class"]
            gaps[cell] += _value(fact)
        for (period, sex, age_class, _), fact in employees.items():
            if period == quarter:
                gaps[sex, age_class] -= _value(fact)
        if wrong := {cell: float(gap) for cell, gap in gaps.items() if gap}:
            raise ValueError(
                f"In {quarter}, RSZ table 17 less the places of table 6 must be zero "
                f"for each sex and age class: {wrong}."
            )


def _job_residents(inventory):
    """Statbel's residents by region, sex and age band. A missing band refuses."""

    cells = {}
    for region, sex, (_, _, first, _, bands) in itertools.product(
        REGIONS, JOB_SEXES, JOB_AGES
    ):
        ages = "15_to_59" if first < 60 else "60_plus"
        for band in bands:
            fact = inventory.one(
                f"{STATBEL_POPULATION.format(year=POLICY_YEAR)}_{ages}",
                measure="people",
                geography=region,
                period=POLICY_YEAR,
                dimensions={"person.age_band": band, "person.sex": sex},
            )
            if not _observed_people(fact, "calendar_year"):
                raise ValueError(
                    f"Statbel's residents {region} {sex} {band} aren't an observed "
                    "count of persons."
                )
            cells[region, sex, band] = fact
    return cells


def _job_row(facts, **fields):
    """An identity row on one fact, or a sum over several."""

    row = _reference(facts[0], **fields)
    if len(facts) > 1:
        row["ledger_selector"] = _member_selector(facts)
        row["value_operation"] = "sum"
        row["expected_member_count"] = len(facts)
    row["period_match_policy"] = "exact"
    return row


def job_references(inventory):
    """The job step's 360 rows and their labels, or none without ONSS's table 6.

    Statbel's bands alone add nothing, because they can reach the feed first. The
    kernel averages the four quarters: the shared compiler refuses operands from
    different periods.
    """

    if not inventory.cells(spec=JOB_SPEC):
        return [], {}
    employees = _job_employees(inventory)
    _check_job_totals(inventory, employees)
    residents = _job_residents(inventory)
    shared = {
        "entity": "person",
        "measure": "people",
        "family": "employee_rates",
        "reference_set": "precal",
        "status": JOB_STATUS,
        "method_card": "BE-MC3",
        "method_card_status": JOB_DECISION,
        "measure_kind": "prepared_column",
        **({"note": JOB_NOTE} if JOB_STATUS == "active" else {"reason": JOB_REASON}),
    }
    rows = []
    for region, sex, (age, age_class, *_), quarter in itertools.product(
        REGIONS, JOB_SEXES, JOB_AGES, JOB_QUARTERS
    ):
        row = _job_row(
            [
                employees[quarter, JOB_SEXES[sex], age_class, district]
                for district in JOB_DISTRICTS[region]
            ],
            name=job_employees_name(region, sex, age, quarter),
            contract=JOB_CONTRACT,
            category="onss.employment",
            **shared,
        )
        row["metadata"].update(
            {
                "precal_use": JOB_EMPLOYEES_USE,
                "ageing": f"none: quarter-end stock, {quarter}",
                "source_snapshot": (
                    f"RSZ/ONSS employees living in the region at the end of {quarter}"
                ),
            }
        )
        rows.append(row)
    for region, sex, (age, *_, bands) in itertools.product(
        REGIONS, JOB_SEXES, JOB_AGES
    ):
        row = _job_row(
            [residents[region, sex, band] for band in bands],
            name=job_residents_name(region, sex, age),
            contract=JOB_RESIDENTS_CONTRACT,
            category="statbel.demography",
            **shared,
        )
        row["metadata"].update(
            {
                "precal_use": JOB_RESIDENTS_USE,
                "ageing": f"none: residents on 1 January {POLICY_YEAR}",
                "source_snapshot": (
                    f"Statbel residents of the region on 1 January {POLICY_YEAR}"
                ),
            }
        )
        rows.append(row)
    return rows, JOB_LABELS


def add_job_references(precal, labels, description, inventory):
    """The pre-calibration rows, labels and description, with the job step's added.

    All three come back unchanged when the step has no rows.
    """

    rows, job_labels = job_references(inventory)
    if not rows:
        return precal, labels, description
    return [*precal, *rows], {**labels, **job_labels}, description + JOB_SENTENCE


def pension_cell_name(region, sex, band, group):
    suffix = f"__{group}" if group else ""
    return f"{region.lower()}__{sex}__{band}{suffix}"


def pensioners_name(region, sex, band, group):
    return f"{PENSIONERS_CONTRACT}__{pension_cell_name(region, sex, band, group)}"


def pension_residents_name(region, sex, band, group):
    return (
        f"{PENSION_RESIDENTS_CONTRACT}__{pension_cell_name(region, sex, band, group)}"
    )


def pension_row_pairs():
    """Even a national cell reads separate rows for the three regions."""
    for sex, age, group in pension_groups():
        for region in REGIONS:
            yield region, sex, age, group


def pension_band_name(sex, index):
    """The row of one of the 49 amount bands."""

    lower = PENSION_BAND_WIDTH * index
    last = index == PENSION_TARGET_BANDS - 1
    upper = "plus" if last else lower + PENSION_BAND_WIDTH
    return f"{PENSION_BAND_CONTRACT}__{sex}_{lower}_{upper}"


def _roster(values):
    """One value as itself, and several as a sorted list."""

    return sorted(values) if len(values) > 1 else values[0]


def _pensioners(inventory):
    """PensionStat's counts from 60 by region, sex, age and marital status.

    Not every combination is published, so this can't tell a combination that is
    missing from one that nobody is in. It refuses a cell without any fact, and a
    label that isn't among the declared ones.
    """

    regions = {home: region for region, home in PENSIONER_HOMES.items()}
    sexes = {label: sex for sex, label in PENSIONER_SEXES.items()}
    bands = {label: band for band, labels, *_ in PENSION_AGES for label in labels}
    statuses = {status.label: key for key, status in PENSION_STATUSES.items()}
    names = {PENSIONER_SEX, PENSIONER_HOME, PENSIONER_AGE_CLASS, *PENSIONER_ROSTERS}
    cells, seen = {}, set()
    for fact in inventory.cells(PENSIONER_RECORD_SET, measure=PENSIONER_MEASURE):
        read = fact["dimensions"]
        if set(read) != names:
            raise ValueError(
                f"PensionStat's pensioners must have the dimensions {sorted(names)}, "
                f"not {sorted(read)}."
            )
        # People abroad and people under 60 are published too. No row reads them.
        region, band = (
            regions.get(read[PENSIONER_HOME]),
            bands.get(read[PENSIONER_AGE_CLASS]),
        )
        if region is None or band is None:
            continue
        unknown = {
            name: read[name]
            for name, values in PENSIONER_ROSTERS.items()
            if read[name] not in values
        }
        if unknown or read[PENSIONER_SEX] not in sexes:
            raise ValueError(
                "PensionStat's pensioners have a label that the pension step doesn't "
                f"know: {unknown or {PENSIONER_SEX: read[PENSIONER_SEX]}}."
            )
        place = tuple(sorted(read.items()))
        if place in seen:
            raise ValueError(f"PensionStat publishes {dict(place)} twice.")
        seen.add(place)
        if (
            not _observed_people(fact, "month")
            or fact["period"] != PENSIONER_PERIOD
            or _belgian(fact)["geography"]["id"] != region
        ):
            raise ValueError(
                f"PensionStat's {dict(place)} isn't an observed count of persons in "
                f"{region} in January 2025."
            )
        key = region, sexes[read[PENSIONER_SEX]], band, statuses[read[PENSIONER_STATUS]]
        cells.setdefault(key, []).append(fact)
    missing = [
        cell
        for cell in itertools.product(
            REGIONS,
            PENSIONER_SEXES,
            [band for band, *_ in PENSION_AGES],
            PENSION_STATUSES,
        )
        if cell not in cells
    ]
    if missing:
        raise ValueError(
            f"No fact in {PENSIONER_RECORD_SET} matches {len(missing)} of the 144 "
            f"pension cells: {missing[:3]}."
        )
    return cells


def _pensioner_selector(inventory, facts, sex, home, classes, group):
    """One selector for a cell's published combinations, and for no other fact.

    ``_member_selector`` refuses a roster product larger than its members, which this
    one is: the rosters list every value, and the row's count says how many of the
    combinations are published.
    """

    selector = _selector(facts[0], pin_key=False)
    selector["dimension_values"] = dict(
        sorted(
            {
                PENSIONER_SEX: PENSIONER_SEXES[sex],
                PENSIONER_HOME: home,
                PENSIONER_AGE_CLASS: _roster(classes),
                **{name: _roster(values) for name, values in PENSIONER_ROSTERS.items()},
                PENSIONER_STATUS: _roster(group.labels),
            }.items()
        )
    )
    matched = sorted(
        fact["aggregate_fact_key"] for fact in _matching(inventory, selector)
    )
    if matched != sorted(fact["aggregate_fact_key"] for fact in facts):
        raise ValueError(
            f"A pension row's selector matches {len(matched)} facts, not exactly its "
            f"{len(facts)} members."
        )
    return selector


def _pension_residents(inventory):
    """No rows until the breakdown arrives. Then require it in full."""
    facts = inventory.cells(PENSION_RESIDENT_SET)
    if not facts:
        return {}
    residents = {}
    for region, sex, (band, *_) in itertools.product(
        REGIONS, PENSIONER_SEXES, PENSION_AGES
    ):
        dimensions = {"person.age_band": band, "person.sex": sex}
        args = {"measure": "people", "geography": region, "period": POLICY_YEAR}
        total = inventory.one(
            f"{STATBEL_POPULATION.format(year=POLICY_YEAR)}_60_plus",
            dimensions=dimensions,
            **args,
        )
        parts = []
        for key, status in PENSION_STATUSES.items():
            fact = inventory.one(
                PENSION_RESIDENT_SET,
                dimensions={**dimensions, PENSION_RESIDENT_STATUS: status.code},
                **args,
            )
            residents[region, sex, band, key] = fact
            parts.append(fact)
        if not all(_observed_people(f, "calendar_year") for f in [total, *parts]):
            raise ValueError(
                f"Statbel's residents {region} {sex} {band} aren't an observed count "
                "of persons."
            )
        if sum(map(_value, parts)) != _value(total):
            raise ValueError(
                f"Statbel's four counts for {region} {sex} {band} don't add up "
                "to the published population."
            )
    if len(facts) != len(residents):
        raise ValueError(f"Unexpected facts in {PENSION_RESIDENT_SET}.")
    return residents


def pension_rate_references(inventory):
    """One pair of rows for each regional group, all parked."""
    residents = _pension_residents(inventory)
    if not residents:
        return []
    pensioners = _pensioners(inventory)
    for key, fact in residents.items():
        region, sex, band, status = key
        expected = PENSION_COUNTS[region, sex, band][PENSION_STATUSES[status].code - 1]
        if (sum(map(_value, pensioners[key])), _value(fact)) != expected:
            raise ValueError(f"The published pension counts changed for {key}.")
    shared = {
        "entity": "person",
        "measure": "people",
        "family": "pension_receipt_rates",
        "reference_set": "precal",
        "status": PENSION_STEP_STATUS,
        "method_card": "BE-MC3",
        "method_card_status": PENSION_DECISION,
        "measure_kind": "prepared_column",
        "reason": PENSION_RATE_REASON,
    }
    rows = []
    for region, sex, (band, classes, *_), group in pension_row_pairs():
        keys = [(region, sex, band, key) for key in group.statuses]
        facts = [fact for key in keys for fact in pensioners[key]]
        row = _reference(
            facts[0],
            name=pensioners_name(region, sex, band, group.name),
            contract=PENSIONERS_CONTRACT,
            category="sfpd.pension_recipients",
            **shared,
        )
        row["ledger_selector"] = _pensioner_selector(
            inventory, facts, sex, PENSIONER_HOMES[region], classes, group
        )
        if len(facts) > 1:
            row["value_operation"] = "sum"
            row["expected_member_count"] = len(facts)
        row["period_match_policy"] = "exact"
        row["metadata"].update(
            {
                "precal_use": PENSION_RATE_USE,
                "ageing": "none: people paid a pension in January 2025",
                "source_snapshot": (
                    "PensionStat pensioners living in the region, January 2025"
                ),
            }
        )
        rows.append(row)
        row = _job_row(
            [residents[key] for key in keys],
            name=pension_residents_name(region, sex, band, group.name),
            contract=PENSION_RESIDENTS_CONTRACT,
            category="statbel.demography",
            **shared,
        )
        row["metadata"].update(
            {
                "precal_use": PENSION_RATE_USE,
                "ageing": f"none: residents on 1 January {POLICY_YEAR}",
                "source_snapshot": (
                    f"Statbel residents of the region on 1 January {POLICY_YEAR}"
                ),
            }
        )
        rows.append(row)
    return rows


def add_pension_references(precal, labels, description, inventory):
    rows = pension_rate_references(inventory)
    if not rows:
        return precal, labels, description
    contracts = (PENSIONERS_CONTRACT, PENSION_RESIDENTS_CONTRACT)
    return (
        [*precal, *rows],
        {**labels, **{key: PENSION_STEP_LABELS[key] for key in contracts}},
        f"{description} {PENSION_AIMS} {PENSION_LIMITS}",
    )


def pension_scheme_counts(inventory):
    """Pensioners from 60 in Belgium by sex: without, and with, a civil-service pension."""

    counts = {sex: [Fraction(), Fraction()] for sex in PENSIONER_SEXES}
    for (_, sex, _, _), facts in _pensioners(inventory).items():
        for fact in facts:
            scheme = fact["dimensions"][PENSIONER_SCHEME]
            counts[sex][CIVIL_SERVICE in scheme.split("_")] += _value(fact)
    return {sex: tuple(pair) for sex, pair in counts.items()}


def _band_share(source, target, factor, tail):
    """The share of a source band in a target band, its edges times ``factor``.

    People are spread evenly inside a closed band. The open one follows a Pareto law
    from its lower edge.
    """

    width = PENSION_BAND_WIDTH
    lower = Fraction(width * target)
    upper = None if target == PENSION_TARGET_BANDS - 1 else lower + width
    start = Fraction(width * source) * factor
    if source == PENSION_SOURCE_BANDS - 1:

        def above(amount):
            return 1.0 if amount <= start else float(start / amount) ** float(tail)

        return above(lower) - (0.0 if upper is None else above(upper))
    end = start + width * factor
    top = end if upper is None else min(end, upper)
    return float(max(top - max(start, lower), Fraction()) / (end - start))


def pension_band_weights(counts, without, with_civil, removed, stretch, tail):
    """How much of each of the 26 source bands goes into each of the 49 rows.

    ``counts`` is the three careers together. ``removed`` is the share taken out of the
    bands under EUR 1,000. People without a civil-service pension follow the bands that
    are left, and people with one follow the same bands times ``stretch``.
    """

    if len(counts) != PENSION_SOURCE_BANDS:
        raise ValueError(f"There must be {PENSION_SOURCE_BANDS} source bands.")
    if not 0 <= removed < 1 or not stretch > 0 or not tail > 0:
        raise ValueError(
            "A removed share is from 0 to under 1. A stretch and a tail exponent are "
            "above 0."
        )
    keep = [
        1 - removed if index < PENSION_LOW_BANDS else 1
        for index in range(PENSION_SOURCE_BANDS)
    ]
    total = float(sum(share * count for share, count in zip(keep, counts, strict=True)))
    factor = Fraction(str(stretch))
    return [
        [
            float(keep[source])
            / total
            * (
                float(without) * _band_share(source, target, Fraction(1), tail)
                + float(with_civil) * _band_share(source, target, factor, tail)
            )
            for source in range(PENSION_SOURCE_BANDS)
        ]
        for target in range(PENSION_TARGET_BANDS)
    ]


def pension_band_constants(removed, stretch, tail):
    """What a band row says of the constants that it was made with."""

    return {
        "removed_share": removed,
        "civil_service_stretch": stretch,
        "tail_exponent": tail,
    }


def _career_bands(inventory, sex):
    """The 26 bands of each of the three careers, for one sex."""

    result = {}
    for career in PENSION_CAREERS:
        cohort = {
            **PENSION_COHORT,
            "sfpd.career": career,
            "sfpd.sex": PENSION_BAND_SEXES[sex],
        }
        facts = [
            _belgian(fact)
            for found in inventory.by_record_set.values()
            for fact in found
            if fact["observed_measure"]["source_measure_id"] == "recipients"
            and PENSION_BAND in fact["dimensions"]
            and {k: v for k, v in fact["dimensions"].items() if k != PENSION_BAND}
            == cohort
        ]
        if not facts:
            raise ValueError(f"No SFPD amount band matches {cohort}.")
        if len({fact["layout"]["record_set_id"] for fact in facts}) != 1 or any(
            not _observed_people(fact, "month")
            or fact["period"] != {"type": "month", "value": "2025-01"}
            for fact in facts
        ):
            raise ValueError(
                f"SFPD's bands for {cohort} must be observed counts of persons in one "
                "record set of January 2025."
            )
        totals = [
            fact
            for fact in facts
            if fact["dimensions"][PENSION_BAND] == PENSION_TOTAL_LABEL
        ]
        tiled = _pension_bands([fact for fact in facts if fact not in totals])
        # SFPD's first band starts at one cent.
        edges = [Fraction(1, 100)] + [
            Fraction(PENSION_BAND_WIDTH * index)
            for index in range(1, PENSION_SOURCE_BANDS)
        ]
        bands = [fact for *_, fact in tiled]
        if [lower for lower, *_ in tiled] != edges or [
            _value(total) for total in totals
        ] != [sum(map(_value, bands), Fraction())]:
            raise ValueError(
                f"SFPD's bands for {cohort} must be {PENSION_SOURCE_BANDS}, each EUR "
                f"{PENSION_BAND_WIDTH} wide, and add up to their published total."
            )
        result[career] = bands
    return result


def pension_band_references(inventory, removed, stretch, tail):
    """The 98 amount rows, 49 for each sex, from SFPD's bands for three careers.

    ``removed`` and ``stretch`` each name both sexes. Each row adds up source bands,
    each times a weight that is worked out here and rounded to 8 places.
    """

    schemes = pension_scheme_counts(inventory)
    rows = []
    for sex in PENSION_BAND_SEXES:
        careers = _career_bands(inventory, sex)
        counts = [
            sum(map(_value, facts), Fraction())
            for facts in zip(*careers.values(), strict=True)
        ]
        weights = pension_band_weights(
            counts, *schemes[sex], removed[sex], stretch[sex], tail
        )
        for index, shares in enumerate(weights):
            operands = []
            for career, facts in careers.items():
                for fact, share in zip(facts, shares, strict=True):
                    weight = round(share, 8)
                    if weight == 0:
                        continue
                    label = fact["dimensions"][PENSION_BAND]
                    operands.append(
                        {
                            "label": f"{career}, {label}",
                            "weight": weight,
                            "record_set_id": fact["layout"]["record_set_id"],
                            "dimension_values": {
                                "sfpd.career": career,
                                PENSION_BAND: label,
                            },
                            "expected_member_count": 1,
                            "aggregate_fact_key": fact["aggregate_fact_key"],
                        }
                    )
            row = _reference(
                careers[PENSION_CAREERS[0]][0],
                name=pension_band_name(sex, index),
                contract=PENSION_BAND_CONTRACT,
                category="sfpd.pension_distribution",
                entity="person",
                measure="people",
                family="pension_distribution",
                reference_set="precal",
                status=PENSION_STEP_STATUS,
                method_card="BE-MC3",
                method_card_status=PENSION_DECISION,
                measure_kind="prepared_column",
                reason=PENSION_BAND_STEP_REASON,
            )
            # The operands hold what differs between them.
            for key in ("record_set_id", "aggregate_fact_key"):
                row["ledger_selector"].pop(key)
            for name in ("sfpd.career", PENSION_BAND):
                row["ledger_selector"]["dimension_values"].pop(name)
            row["value_operation"] = "linear_combination"
            row["value_operands"] = operands
            row["period_match_policy"] = "exact"
            lower = PENSION_BAND_WIDTH * index
            row["metadata"].update(
                {
                    "precal_use": PENSION_BAND_USE,
                    "made_with": pension_band_constants(
                        removed[sex], stretch[sex], tail
                    ),
                    "band_lower_eur": str(lower),
                    "band_upper_eur": "open"
                    if index == PENSION_TARGET_BANDS - 1
                    else str(lower + PENSION_BAND_WIDTH),
                    "ageing": "none: gross monthly amounts of January 2025",
                    "source_snapshot": (
                        "SFPD pension beneficiaries on 1 January 2025, reshaped to "
                        "PensionStat's pensioners"
                    ),
                }
            )
            rows.append(row)
    return rows


def pension_map_bands():
    """The 49 bands of euros a month for each sex, as the map reads them."""

    return {
        "components": [
            {
                "value": sex,
                "bands": [
                    {
                        "lower": float(PENSION_BAND_WIDTH * index),
                        "upper": None
                        if index == PENSION_TARGET_BANDS - 1
                        else float(PENSION_BAND_WIDTH * (index + 1)),
                        "reference": pension_band_name(sex, index),
                    }
                    for index in range(PENSION_TARGET_BANDS)
                ],
            }
            for sex in PENSION_BAND_SEXES
        ]
    }


def _surface_document(wage_rows, pension_rows, pensions):
    """The band resource: each band_document is transport.quantile_map@1's bands."""

    wage_bands = [
        (row["name"], label, lower, upper)
        for row, (_, label, lower, upper) in zip(wage_rows, WAGE_CLASSES, strict=True)
    ]
    pension_bands = [
        (row["name"], label, lower, upper, last_cent)
        for row, (lower, upper, last_cent, label, _) in zip(
            pension_rows, pensions["bands"], strict=True
        )
    ]
    return {
        "schema_version": 1,
        "country": "be",
        "generated_by": "tools/generate_be_target_references.py",
        "description": (
            "BE-MC3's surfaces for the quantile map. Max decided pay on 2026-12-23 "
            "(d4552), and its rows are active. The legal-pension rows are parked. "
            + PENSION_WAIT
            + " Each band_document is the bands parameter transport.quantile_map@1 takes "
            "verbatim; its references name precal_references.json rows, which "
            "compile into the target surface the kernel reads. Everything else "
            "stays outside band_document, because the kernel refuses any key "
            "beside its band lists. The graph's pay map takes its annual bands from "
            f"{EARNINGS_RESOURCE}, not from this file. Counts stay in Chronicle; "
            "reference_inventory.json records the evidence."
        ),
        "status": f"wages {PAY_DECISION}; legal pensions {PENSION_DECISION}",
        "method_card_row": "BE-MC3",
        "reference_resource": "precal_references.json",
        "wages": {
            "status": PAY_DECISION,
            "activation": (
                "Active: Max decided d4552 on 2026-12-23. be.earnings.map maps donor "
                f"pay onto these classes after calibration, through {EARNINGS_RESOURCE}."
            ),
            "ranked_entity": "person",
            "donor_column": "employment_income",
            "unit": "eur_per_day",
            "source_period": WAGE_PERIOD,
            "source": (
                "RSZ/ONSS quarterly labour-market tables, T17 (daily-wage class, "
                f"age and sex), record set spec {WAGE_SPEC}, measure "
                f"{WAGE_MEASURE}"
            ),
            "cohort": (
                "Employees registered with RSZ/ONSS at the end of the first "
                "quarter of 2025, a quarter-end stock on 31 March 2025. "
                "Chronicle's coverage note: it counts inbound cross-border "
                "workers and leaves out posted workers and the self-employed. "
                "BE-MC3 records that the classes rank normalized daily pay of the "
                "main job, without bonuses, 13th month or double holiday pay. It "
                "is not a distribution of resident earners over a year."
            ),
            "coverage": (
                "The five known-pay classes only. T17's unknown-pay class "
                f"({WAGE_UNKNOWN_CLASS}) has no numeric interval and gets no "
                "band, so the shares rank known pay only (choice 22)."
            ),
            "conversion": (
                "The donor's employment_income is annual gross pay from all "
                "employee jobs, bonuses included; these edges are euros a day. "
                f"{EARNINGS_RESOURCE} multiplies them by {PAY_ANNUAL_FACTOR} "
                "(choice 23, provisional, decided with d4552)."
            ),
            "edge_closure": (
                "Left-closed: each class runs from its printed lower bound up to "
                "the next class's lower bound, so '100 - 149' is [100, 150)."
            ),
            "top_band": (
                "Open from EUR 300 a day. Uniform interpolation refuses an open "
                "top band, so the map fits a Pareto tail (choice 24)."
            ),
            "band_provenance": [
                {
                    "reference": name,
                    "printed_label": label,
                    "lower": lower,
                    "upper": upper,
                }
                for name, label, lower, upper in wage_bands
            ],
            "band_document": {
                "bands": [
                    {"lower": lower, "upper": upper, "reference": name}
                    for name, _, lower, upper in wage_bands
                ]
            },
        },
        "legal_pensions": {
            "status": PENSION_DECISION,
            "activation": PENSION_REASON,
            "ranked_entity": "person",
            "donor_column": None,
            "donor_column_note": (
                "The current donor profile supplies no pension rank. The pension "
                "step needs a later profile that has one. That rank only orders "
                "people, and no US pension amount reaches Belgian income."
            ),
            "unit": "eur_per_month",
            "source_period": "2025-01",
            "source": (
                "SFPD Jaarlijkse statistiek 2025, amount bands of group 1, record "
                f"set {PENSION_RECORD_SET}"
            ),
            "cohort": (
                "Legal-pension beneficiaries of the employee and self-employed "
                "schemes, all careers, pension categories and sexes, a stock on "
                "1 January 2025."
            ),
            "coverage": (
                "Gross monthly payment. Includes beneficiaries residing abroad and "
                "excludes public-sector pension amounts. The Totaal row and the "
                "monthly_expenditure_eur measure are not bands."
            ),
            "annualization": (
                "These bands give monthly amounts in euros. This table does not "
                "convert January payments to annual pensions."
            ),
            "edge_closure": (
                "Chronicle bounds each band lower <= amount <= upper in cents; each "
                "surface band runs half-open to the next band's lower bound, one "
                "cent above, so '0,01 - 124,99' is [0.01, 125)."
            ),
            "top_band": (
                "Open from EUR 3,125 a month. Uniform interpolation refuses an "
                "open top band."
            ),
            "band_provenance": [
                {
                    "reference": name,
                    "printed_label": label,
                    "source_lower_eur": _edge_text(lower),
                    "source_upper_eur": None
                    if last_cent is None
                    else _edge_text(last_cent),
                    "lower": _number(lower),
                    "upper": None if upper is None else _number(upper),
                }
                for name, label, lower, upper, last_cent in pension_bands
            ],
            "band_document": {
                "bands": [
                    {
                        "lower": _number(lower),
                        "upper": None if upper is None else _number(upper),
                        "reference": name,
                    }
                    for name, _, lower, upper, _ in pension_bands
                ]
            },
        },
    }


def _surface_evidence(inventory, wage_rows, wages, pension_rows, pensions):
    """Counts behind the surfaces, so tests can close them without the feed."""

    def workers(facts):
        return sum((_value(fact) for fact in facts), Fraction())

    by_class = wages["by_class"]
    known = sum(
        (workers(by_class[label]) for _, label, _, _ in WAGE_CLASSES), Fraction()
    )
    unknown = workers(by_class[WAGE_UNKNOWN_CLASS])
    table = workers(
        inventory.cells(
            spec=WAGE_SPEC, measure=WAGE_MEASURE, geography="BE", period=WAGE_PERIOD
        )
    )
    t7 = {}
    for fact in inventory.cells(
        spec=WAGE_CROSS_CHECK_SPEC,
        measure=WAGE_MEASURE,
        geography="BE",
        period=WAGE_PERIOD,
    ):
        label = fact["dimensions"][WAGE_CLASS]
        t7[label] = t7.get(label, Fraction()) + _value(fact)
    total = pensions["total"]
    band_sum = sum((_value(band[-1]) for band in pensions["bands"]), Fraction())
    return {
        "resource": SURFACE_RESOURCE,
        "wages": {
            "record_set_spec_id": WAGE_SPEC,
            "period": WAGE_PERIOD,
            "measure": WAGE_MEASURE,
            "age_classes": wages["ages"],
            "sexes": wages["sexes"],
            "members_per_class": len(wages["ages"]) * len(wages["sexes"]),
            "classes": [
                {
                    "label": label,
                    "reference": row["name"],
                    "workers": float(workers(by_class[label])),
                }
                for row, (_, label, _, _) in zip(wage_rows, WAGE_CLASSES, strict=True)
            ],
            "unknown_pay": {
                "label": WAGE_UNKNOWN_CLASS,
                "workers": float(unknown),
                "facts": _keyed(by_class[WAGE_UNKNOWN_CLASS], "aggregate_fact_key"),
            },
            "known_pay_workers": float(known),
            "table_workers": float(table),
            "known_plus_unknown_equals_table": known + unknown == table,
            "unknown_share_of_table": float(unknown / table),
            "t7_cross_check": {
                "record_set_spec_id": WAGE_CROSS_CHECK_SPEC,
                "workers_by_class": {
                    label: float(t7[label]) for label in sorted(t7, key=str)
                },
                "equals_t17_by_class": t7
                == {label: workers(facts) for label, facts in by_class.items()},
                "use": (
                    "Diagnostic only: T7 crosses NACE 2025 activity, worker status "
                    "and sex. One diagnostic, rsz_people_with_pay, reads these "
                    "cells. No target, pre-calibration row or holdout does."
                ),
            },
            "measure_pin": (
                "employed_workers, never jobs: T17's jobs measure shares the "
                "person entity, the count unit and the classes, so _surface_bands "
                "cannot tell them apart; the generator and the package tests pin "
                "the measure."
            ),
        },
        "legal_pensions": {
            "record_set_id": PENSION_RECORD_SET,
            "period": "2025-01",
            "bands": [
                {
                    "label": label,
                    "reference": row["name"],
                    "recipients": float(_value(fact)),
                }
                for row, (_, _, _, label, fact) in zip(
                    pension_rows, pensions["bands"], strict=True
                )
            ],
            "band_recipients": float(band_sum),
            "total_fact": {
                "aggregate_fact_key": total["aggregate_fact_key"],
                "label": PENSION_TOTAL_LABEL,
                "recipients": float(_value(total)),
            },
            "bands_sum_to_total": band_sum == _value(total),
            "excluded": (
                "The bands exclude Totaal and monthly_expenditure_eur. Group 1 "
                "counts each beneficiary once. Groups 2 to 164 cut its people by "
                "career, pension category and sex. They include subtotals and "
                "overlapping careers. The FPD-beneficiary and IGO groups cover "
                "other populations."
            ),
        },
    }


def compare_pension_tax(precal, holdouts):
    """Compare the total tax only when the pension amount bands are active."""
    if not any(
        row["metadata"].get("contract_target_id") == PENSION_BAND_CONTRACT
        and row["metadata"]["activation_status"] == "active"
        for row in precal
    ):
        return
    (row,) = (row for row in holdouts if row["name"] == TAX_HOLDOUT)
    row["measure"] = TOTAL_TAX
    texts = json.loads(LEGAL_PENSIONS.read_text())["texts"]["amounts"]
    for before, after in (texts["holdout_notes"], texts["holdout_scope"]):
        if row["notes"].count(before) != 1:
            raise ValueError(f"{TAX_HOLDOUT}'s notes must hold {before!r} once.")
        row["notes"] = row["notes"].replace(before, after)


def mixed_income_compared():
    """What the comparison with FPB's net mixed income reads in each state."""
    if SELF_INCOME_STATUS == "active":
        return (
            "Neither part reaches the rules. The signed US parts say which employees "
            "have side work, and give the order of side workers and of main workers with "
            "a positive sum. be.self.gross writes the Belgian income that is mapped to "
            "them, and be.evidence.work_income_holdouts compares that. "
            "FPB's net mixed income also includes returns on capital. "
        )
    if SELF_STATUS != SELF_PARKED:
        return (
            "Neither part reaches the rules while a Belgian draw says who is "
            "self-employed and nothing says what they earn, so "
            "be.evidence.work_income_holdouts compares zero. "
        )
    return (
        "be.encode.work adds them, and "
        "be.evidence.work_income_holdouts compares the total. "
    )


def holdout_references(inventory, pairs):
    """Eight rows, compared and never fitted: none carries a tolerance.

    Income tax and net mixed income are active: the Belgium session decided to
    compare them after calibration. ONSS worker contributions read ONSS's own 2025
    total and stay parked until a review of the comparison. The five
    household-account rows after them have no measure yet. They stay in this file
    because compose protects only holdout_references.json: it refuses a target that
    measures a holdout's column.
    """

    rows, labels = [], {}
    d51 = _eurostat(
        inventory,
        "eurostat.gov_10a_taxag.income_tax_revenue_by_taxpayer.country.v1",
        2025,
        # July's edition, which the row was reviewed on. November's sits beside it
        # under the same specification id.
        record_set=(
            "eurostat.gov_10a_taxag.cy2025.income_tax_revenue_by_taxpayer.country"
        ),
        na_item="D51A_C1",
        sector="S13",
    )
    nbb = inventory.one(
        spec="nbb.national_accounts.household_disposable_income.country.v1",
        geography="BE",
    )
    onss = inventory.one(
        spec="onss.contributions.personal_social_security.country.v1",
        geography="BE",
        period=POLICY_YEAR,
    )
    mixed = _fpb(inventory, "household_account.net_mixed_income", POLICY_YEAR)

    def nasa(item, direction):
        return _eurostat(
            inventory,
            "eurostat.nasa_10_nf_tr.household_non_financial_transactions.direction.country.v1",
            2024,
            na_item=item,
            direct=direction,
            sector="S14_S15",
        )

    declarations = (
        (
            d51,
            TAX_HOLDOUT,
            None,
            "eurostat.income_tax",
            "person",
            WORK_TAX,
            "income_tax",
            "active",
            "BE-MC5",
            "Eurostat D51A_C1 taxes on individual or household income, 2025",
            "Accrual national-accounts revenue held out against assessed tax (BE-MC5). "
            "be.rules.individual_income_tax writes the measure after calibration, "
            "from be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml, "
            "and be.evidence.work_income_holdouts compares the total. The rule covers "
            "work income only and assesses each person alone.",
        ),
        (
            onss,
            "onss_worker_personal_contributions",
            None,
            "onss.social_security",
            "person",
            "belgium_employee_social_security_article_38_contribution_before_reductions",
            "social_security",
            "requires_rules_binding",
            "BE-MC6",
            "ONSS/RSZ worker-borne personal contributions, 2025",
            "The measure is the article 38 contribution before any reduction. "
            "be.rules.worker_contributions writes it after calibration, from "
            "be/regulations/social_security/workers/employee_contributions.yaml and "
            "the pay that be.earnings.map writes. The row reads ONSS's own total for "
            "2025. It stays parked until a review of the comparison.",
        ),
        (
            mixed,
            "fpb_net_mixed_income",
            None,
            "fpb.self_employment",
            "person",
            SELF_EMPLOYMENT_INCOME,
            "self_employment",
            "active",
            "BE-MC3",
            "FPB household net mixed income, 2025",
            "be.money.normalize converts and ages the two parts, non-farm and farm "
            "profit (choices 10, 20 and M4). " + mixed_income_compared() + "FPB "
            "gross wages grew 3.1993% and its mixed income 8.6046%. From an equal "
            "2024 base, the wage-indexed 2025 level is 4.98% below the "
            "mixed-income-indexed one. No comparison of real donor totals has "
            "established the gap.",
        ),
        (
            nbb,
            "nbb_household_gross_disposable_income",
            "fpb_t06_net_national_disposable_income",
            "nbb.national_accounts",
            "household",
            "household_gross_disposable_income_eur",
            "national_accounts",
            "requires_holdout_measure",
            "BE-MC5",
            "NBB household gross disposable income (B6G), 2024, rolled to 2025",
            "No producer: rulespec-be's disposable-income policy is a narrow worker bridge, not integrated disposable income.",
        ),
        (
            nasa("B6G", "RECV"),
            "eurostat_household_gross_disposable_income",
            "fpb_t06_net_national_disposable_income",
            "eurostat.household_accounts",
            "household",
            "household_gross_disposable_income_eur",
            "household_accounts",
            "requires_holdout_measure",
            "BE-MC5",
            "Eurostat household and NPISH gross disposable income (B6G), 2024, rolled to 2025",
            "No producer, as for NBB's B6G. Eurostat's S14_S15 sector adds non-profit institutions to NBB's household figure.",
        ),
        (
            nasa("D62", "RECV"),
            "eurostat_household_social_benefits_received",
            "fpb_t11_social_benefits",
            "eurostat.household_accounts",
            "household",
            "household_social_benefits_received_eur",
            "household_accounts",
            "requires_holdout_measure",
            "BE-MC5",
            "Eurostat household social benefits received (D62), 2024, rolled to 2025",
            "No producer: pensions (d4553), child benefits (not modelled at level) and unemployment receipts (W3) are missing.",
        ),
        (
            nasa("D61", "PAID"),
            "eurostat_household_social_contributions_paid",
            "fpb_t11_social_contributions",
            "eurostat.household_accounts",
            "household",
            "household_social_contributions_paid_eur",
            "household_accounts",
            "requires_holdout_measure",
            "BE-MC5",
            "Eurostat household social contributions paid (D61), 2024, rolled to 2025",
            "No producer: employer contributions are not bound (W3), and no node adds contributions up by household.",
        ),
        (
            nasa("D5", "PAID"),
            "eurostat_household_current_taxes_paid",
            "fpb_t11_current_taxes_on_income_and_wealth",
            "eurostat.household_accounts",
            "household",
            "household_current_taxes_on_income_paid_eur",
            "household_accounts",
            "requires_holdout_measure",
            "BE-MC5",
            "Eurostat household current taxes on income and wealth paid (D5), 2024, rolled to 2025",
            "No producer: no node adds income tax up by household (W3).",
        ),
    )
    for (
        fact,
        name,
        pair_id,
        category,
        entity,
        measure,
        family,
        status,
        method_card,
        label,
        text,
    ) in declarations:
        text = "Held out of calibration; compared, never fitted. " + text
        active = status == "active"
        row = _reference(
            fact,
            name=name,
            contract=name,
            category=category,
            entity=entity,
            measure=measure,
            family=family,
            reference_set="holdout",
            status=status,
            method_card=method_card,
            measure_kind=_measure_kind(measure),
            method_card_status=SESSION_REVIEWED if active else SESSION_DECISION,
            reason=None if active else text,
            note=text if active else None,
        )
        if pair_id is None:
            _observed(row, fact)
        else:
            _roll(row, pair_id, *pairs[pair_id], base_fact=fact)
        row["metadata"]["holdout_use"] = "validation_comparator"
        rows.append(row)
        labels[name] = label
    return rows, labels


def _combine(row, shared, operands):
    """Make a row the weighted sum of its operands, each laid over ``shared``."""

    row["ledger_selector"] = shared
    row["value_operation"] = "linear_combination"
    row["value_operands"] = operands


def _rate_row(fact, *, name, contract, category, extra):
    """One row that the unemployment step reads for its rates."""

    parked = UNEMPLOYMENT_STATUS != "active"
    row = _reference(
        fact,
        name=name,
        contract=contract,
        category=category,
        entity="person",
        # Not the flag: an active input may not share a diagnostic's measure.
        measure="people",
        measure_kind="prepared_column",
        family="unemployment_receipt",
        reference_set="precal",
        status=UNEMPLOYMENT_STATUS,
        method_card="BE-MC6",
        method_card_status=UNEMPLOYMENT_DECISION,
        reason=UNEMPLOYMENT_REASON if parked else None,
        note=None if parked else UNEMPLOYMENT_NOTE,
    )
    row["period_match_policy"] = "exact"
    row["metadata"].update(precal_use=UNEMPLOYMENT_USE, **extra)
    return row


def _people_18_64(inventory, region, sex, weight, use):
    """Statbel's residents of one region and sex, times ``weight``.

    Calibration's population rows read the same facts as their base, and the checks
    refuse a base that two files share. A linear combination has no base.
    """

    fact = inventory.one(
        STATBEL_POPULATION.format(year=POLICY_YEAR),
        geography=region,
        dimensions={"person.age_band": "18_64", "person.sex": sex},
    )
    contract = f"statbel_people_18_64_for_{use}"
    row = _rate_row(
        fact,
        name=f"{contract}__{region.lower()}__{sex}",
        contract=contract,
        category="statbel.demography",
        extra={"ageing": f"none: 1 January {POLICY_YEAR} resident population"},
    )
    shared = row["ledger_selector"]
    pins, key = shared.pop("dimension_values"), shared.pop("aggregate_fact_key")
    operand = {
        "weight": weight,
        "label": f"{region} {sex} 18 to 64",
        "dimension_values": pins,
        "aggregate_fact_key": key,
    }
    _combine(row, shared, [operand])
    return row


def unemployment_references(inventory):
    """The unemployment step's 21 rows and their labels, or none without the facts.

    takeup.assign_ordered@1 divides the mean of a cell's rows above the line by the
    mean of those below it. The rate is sum over sum, so each row below the line is
    weighted by the number of rows below over the number above.
    """

    facts = onem_facts(inventory)
    if facts is None:
        return [], {}
    ageing = {"ageing": ONEM_AGEING}
    rows = []
    for (area, fact), (sex, share) in itertools.product(
        facts["areas"].items(), facts["sexes"].items()
    ):
        row = _rate_row(
            fact,
            name=f"onem_jobseekers_by_area_sex__{area}__{sex}",
            contract="onem_jobseekers_by_area_sex",
            category="onem.caseloads",
            extra=ageing,
        )
        row["value_operation"] = "scaled_by_ratio"
        row["value_operands"] = [
            {"role": "base"},
            _operand("numerator", share),
            _operand("denominator", facts["both_sexes"]),
        ]
        rows.append(row)
    others = _rate_row(
        facts["others"][0],
        name="onem_other_payments",
        contract="onem_other_payments",
        category="onem.caseloads",
        extra=ageing,
    )
    others["ledger_selector"] = _member_selector(facts["others"])
    others["value_operation"] = "sum"
    others["expected_member_count"] = len(facts["others"])
    rows.append(others)
    cells = list(itertools.product(REGIONS, SEXES))
    areas = Counter(region for region, *_ in ONEM_AREAS.values())
    for region, sex in cells:
        weight = _number(Fraction(1, areas[region.lower()]))
        rows.append(_people_18_64(inventory, region, sex, weight, "jobseekers"))
    for region, sex in cells:
        weight = _number(Fraction(len(cells), 1))
        rows.append(_people_18_64(inventory, region, sex, weight, "other_payments"))
    return rows, UNEMPLOYMENT_LABELS


def add_unemployment_references(precal, labels, description, operations, inventory):
    """The pre-calibration parts, with the unemployment step's rows added at the end.

    All four come back unchanged when the step has no rows.
    """

    rows, added = unemployment_references(inventory)
    if not rows:
        return precal, labels, description, operations
    if description.count(IDENTITY_SENTENCE) != 1:
        raise ValueError(f"The description must say once: {IDENTITY_SENTENCE}")
    return (
        [*precal, *rows],
        {**labels, **added},
        description.replace(IDENTITY_SENTENCE, UNEMPLOYMENT_SENTENCE),
        [
            *operations,
            *(
                name
                for name in ("scaled_by_ratio", "linear_combination")
                if name not in operations
            ),
        ],
    )


def women_employees_name(region, group, age, quarter):
    """The row with one group's employees at one quarter end."""

    ending = quarter.replace("-", "").lower()
    return f"{WOMEN_EMPLOYEES_CONTRACT}__{region.lower()}__{group}__{age}__{ending}"


def women_residents_name(region, group, age):
    """The row with the residents that those employees are divided by."""

    return f"{WOMEN_RESIDENTS_CONTRACT}__{region.lower()}__{group}__{age}"


def main_work_name(region, group, age):
    """The row with one cell's self-employed people."""

    return f"{MAIN_WORK_CONTRACT}__{region.lower()}__{group}__{age}"


def main_work_residents_name(region, group, age):
    """The row with the people that they are divided by."""

    return f"{MAIN_WORK_RESIDENTS_CONTRACT}__{region.lower()}__{group}__{age}"


def self_income_name(activity, band):
    """The row with one income class's self-employed people."""

    return f"{SELF_INCOME_CONTRACT}__{activity}__band_{band}"


def main_work_groups():
    """Each group and age of the draw of main work, with its sex and Eurostat's ages.

    Women of 25 to 49 are split by household. Lone mothers are one cell for all ages.
    """

    grouped = [age for age, _, _ in WOMEN_AGES]
    alone = [age for age in SURVEY_AGES if age not in grouped]
    return [
        *(("men", age, "male", (age,)) for age in SURVEY_AGES),
        *(("women", age, "female", (age,)) for age in alone),
        *(
            (group, age, "female", (age,))
            for group in (CHILDLESS_HOME, OTHER_MOTHERS)
            for age in grouped
        ),
        (LONE_HOME, ALL_WOMEN_AGES, "female", tuple(grouped)),
    ]


def _survey_set(table, who, what, by, measure, code, name, values, **shared):
    """One record set of Eurostat's labour force survey: its id and its cells."""

    shared = {
        "freq": "A",
        "geo": "BE",
        "sex": SURVEY_SEXES[who],
        "time": POLICY_YEAR,
        "unit": "THS_PER",
        **shared,
    }
    return f"eurostat.{table}.cy{POLICY_YEAR}.{who}.{what}.{by}", {
        "source": ("eurostat", measure, f"eurostat.{table}.{code}"),
        "unit": ("percent", "rate") if measure.endswith("share") else ("count", "sum"),
        "period": POLICY_YEAR,
        "cells": {
            value: dict(sorted({**shared, name: value}.items())) for value in values
        },
    }


def _survey_packages():
    """Eurostat's tables, each record set with every one of its cells."""

    ages = (*SURVEY_AGES.values(), SURVEY_ALL_AGES)
    homes = {
        "male": ("TOTAL", "A_CPL_CH", "A_CH", "A_NCH"),
        "female": ("TOTAL", "A1_CH", "A_CPL_CH", "A_CH", "A_NCH"),
    }
    all_homes = ("TOTAL", "A1_CH", "A_CPL_CH", "A_OTH_CH", "A_CH", "A_NCH")
    youngest = ("TOTAL", "Y_LT6", "Y6-11", "Y_GE12", "NAP")
    working = "self_employed", "self_employed_people", "SELF"
    in_work = "employed", "people_in_work", "EMP"
    residents = "residents", "people", "POP"
    of_15_to_64 = {"age": "Y15-64"}
    of_25_to_49 = {"age": "Y25-49"}
    packages = {
        f"eurostat-{table.replace('_', '-')}-{POLICY_YEAR}": dict(sets)
        for table, sets in {
            "lfsa_egaps": [
                _survey_set(
                    "lfsa_egaps",
                    who,
                    working[0],
                    "by_age",
                    *working[1:],
                    "age",
                    ages,
                    wstatus="SELF",
                )
                for who in SURVEY_SEXES
            ],
            "lfsa_pganws": [
                _survey_set(
                    "lfsa_pganws",
                    who,
                    residents[0],
                    "by_age",
                    *residents[1:],
                    "age",
                    ages,
                    wstatus="POP",
                    citizen="TOTAL",
                )
                for who in SURVEY_SEXES
            ],
            "lfst_r_lfe2estat": [
                _survey_set(
                    "lfst_r_lfe2estat",
                    who,
                    working[0],
                    "by_region",
                    *working[1:],
                    "geo",
                    ("BE", *REGIONS),
                    wstatus="SELF",
                    **of_15_to_64,
                )
                for who in SEXES
            ],
            "lfst_r_lfsd2pop": [
                _survey_set(
                    "lfst_r_lfsd2pop",
                    who,
                    "residents",
                    "by_region",
                    "people",
                    "THS_PER",
                    "geo",
                    ("BE", *REGIONS),
                    isced11="TOTAL",
                    **of_15_to_64,
                )
                for who in SEXES
            ],
            "lfst_hhsety": [
                _survey_set(
                    "lfst_hhsety",
                    who,
                    "self_employed_share",
                    "by_household_composition",
                    "self_employed_share",
                    "PC",
                    "phhcomp",
                    values,
                    unit="PC",
                    **of_25_to_49,
                )
                for who, values in homes.items()
            ],
            "lfst_hhacwnc": [
                _survey_set(
                    "lfst_hhacwnc",
                    "female",
                    what,
                    "by_age_of_youngest_child",
                    measure,
                    code,
                    "agechild",
                    youngest,
                    wstatus=code,
                    n_child="TOTAL",
                    **of_25_to_49,
                )
                for what, measure, code in (residents, in_work)
            ],
            "lfst_hhindws": [
                _survey_set(
                    "lfst_hhindws",
                    who,
                    what,
                    "by_household_composition",
                    measure,
                    code,
                    "phhcomp",
                    all_homes,
                    wstatus=code,
                    **of_25_to_49,
                )
                for who in SEXES
                for what, measure, code in (residents, in_work)
            ],
        }.items()
    }
    if SPLIT_MOTHERS:
        # The age tables fix n_child at TOTAL. Only these sets vary it.
        by_children = "lfst_hhacwnc-children"
        for package, what, measure, code, filters in (
            (by_children, *residents, {"wstatus": "POP"}),
            (by_children, *in_work, {"wstatus": "EMP"}),
            ("lfst_hhaceday", "residents", "people", "THS_PER", {"phhcomp": "A1_CH"}),
        ):
            name, declared = _survey_set(
                package.split("-")[0],
                "female",
                what,
                "by_number_of_children",
                measure,
                code,
                "n_child",
                YOUNG_MOTHERS,
                agechild="Y_LT6",
                **filters,
                **of_25_to_49,
            )
            package = f"eurostat-{package.replace('_', '-')}-{POLICY_YEAR}"
            packages.setdefault(package, {})[name] = declared
    return packages


def _income_set(record_set, source, unit, period, cells):
    """One record set on self-employed people's incomes: its id and its cells."""

    return record_set, {
        "source": source,
        "unit": unit,
        "period": period,
        "cells": {cell: dict(sorted(pins.items())) for cell, pins in cells.items()},
    }


def _income_packages():
    """INASTI's three packages and the actuarial study of FPS Social Security."""

    inasti, study = "inasti.", "fps_social_security."
    counted, euros = ("count", "sum"), ("eur", "mean")
    edges = "lower_edge", "lower_edge_included", "upper_edge", "upper_edge_included"
    people = (
        "inasti_self_employed",
        "people",
        "inasti.statistics_service.assujettis",
    )
    classes = []
    for activity, bands in SELF_BANDS.items():
        name = (
            f"inasti.self_employed_income_classes.cy{SELF_INCOME_YEAR}."
            f"{activity}_activity.income_"
        )
        known = {
            f"{inasti}activity": activity,
            f"{inasti}income_status": "known",
        }
        cells = {
            income: {
                **known,
                f"{inasti}income_class": income,
                **{
                    f"{inasti}{edge}": pin
                    for edge, pin in zip(
                        edges, SELF_CLASSES.get(income, (None,) * 4), strict=True
                    )
                    if pin is not None
                },
            }
            for income in (*dict(bands), "all")
        }
        classes.append(
            _income_set(f"{name}known", people, counted, SELF_INCOME_YEAR, cells)
        )
        unknown = {**known, f"{inasti}income_status": "unknown"}
        classes.append(
            _income_set(
                f"{name}unknown",
                people,
                counted,
                SELF_INCOME_YEAR,
                {"unknown": unknown},
            )
        )

    years = {
        f"{study}income_year": SELF_STUDY_YEAR,
        f"{study}index_year": SELF_STUDY_INDEX_YEAR,
    }

    def studied(name, measure, concept, unit, cells):
        return _income_set(
            f"fps_social_security.actuarial_study_2022.cy{SELF_STUDY_YEAR}.{name}",
            (
                "fps_social_security_self_employed",
                measure,
                f"fps_social_security.actuarial_study_2022.{concept}",
            ),
            unit,
            SELF_STUDY_YEAR,
            {cell: {**years, **pins} for cell, pins in cells.items()},
        )

    def by_sex(income):
        return {
            sex: {
                f"{study}activity": "main",
                f"{study}income_class": income,
                f"{study}sex": sex,
            }
            for sex in ("men", "women")
        }

    means = {
        activity: {
            (lower, upper): {
                f"{study}activity": activity,
                f"{study}income_class": f"from_{lower}_to_{upper}",
                f"{study}sex": "men_and_women",
            }
            for owner, lower, upper in SELF_STUDY_MEANS
            if owner == activity
        }
        for activity in SELF_BANDS
    }
    mean = "mean_income", "revenu_moyen", euros
    number = "people", "nombre_independants", counted
    return {
        "inasti-self-employed-income-classes-2022": dict(classes),
        "inasti-self-employed-contribution-schedule-2022": dict(
            [
                _income_set(
                    "inasti.self_employed_contribution_schedule."
                    f"cy{SELF_INCOME_YEAR}.income_thresholds",
                    (
                        "inasti_self_employed",
                        "income_threshold",
                        "inasti.bijdragen_2022.beroepsinkomsten",
                    ),
                    euros,
                    SELF_INCOME_YEAR,
                    {
                        item: {f"{inasti}schedule_item": item}
                        for item in SELF_THRESHOLDS
                    },
                )
            ]
        ),
        "inasti-income-revaluation-coefficient-2025": dict(
            [
                _income_set(
                    f"inasti.income_revaluation_coefficient.cy{POLICY_YEAR}."
                    f"reference_year_{SELF_INCOME_YEAR}",
                    (
                        "inasti_self_employed",
                        "revaluation_coefficient",
                        "inasti.herwaarderingscoefficient",
                    ),
                    ("ratio", "ratio"),
                    POLICY_YEAR,
                    {
                        SELF_INCOME_YEAR: {
                            f"{inasti}income_reference_year": SELF_INCOME_YEAR
                        }
                    },
                )
            ]
        ),
        "fps-social-security-actuarial-study-self-employed-2019": dict(
            [
                studied(
                    "class_edges",
                    "income_class_edge",
                    "categorie_de_revenus",
                    euros,
                    {
                        edge: {f"{study}class_edge": f"edge_{edge}"}
                        for edge in SELF_STUDY_EDGES
                    },
                ),
                *(
                    studied(f"{activity}_activity.mean_income_by_class", *mean, cells)
                    for activity, cells in means.items()
                ),
                studied("main_activity.mean_income_by_sex", *mean, by_sex("all")),
                studied(
                    "main_activity.people_below_14042_by_sex",
                    *number,
                    by_sex("below_14042"),
                ),
                studied("main_activity.people_by_sex", *number, by_sex("all")),
            ]
        ),
    }


def self_employment_packages():
    """The packages that reach the feed together, and lfst_hhindws apart."""

    packages = {**_survey_packages(), **_income_packages()}
    homes = f"eurostat-lfst-hhindws-{POLICY_YEAR}"
    return packages, {homes: packages.pop(homes)}


def _set_selector(record_set, declared, pins):
    """All that a fact of a record set must be, but for its key. ``pins`` may list."""

    name, measure, concept = declared["source"]
    area = pins.get("geo", "BE")
    level, vintage = (
        ("country", "current")
        if area == "BE"
        else ("nuts1", GEOGRAPHY_VINTAGES["nuts1"][0])
    )
    return {
        "source_name": name,
        "source_measure_id": measure,
        "source_concept": concept,
        "entity_name": "person",
        "period_type": "calendar_year",
        "period_value": declared["period"],
        "geography_level": level,
        "geography_id": area,
        "geography_vintage": vintage,
        "record_set_id": record_set,
        "dimensions": list(pins),
        "dimension_values": dict(pins),
    }


def self_employment_facts(inventory):
    """The facts of the step's packages, by record set and cell, or None without any.

    A partial set of packages is refused, as is a feed with those packages but
    without lfst_hhindws. Each record set must hold exactly its
    published cells, each an observation from the named source in the named unit.
    """

    required, homes = self_employment_packages()
    if not SPLIT_MOTHERS and (
        any(
            inventory.cells(_women_by_number(what))
            for what in ("residents", "employed")
        )
        or any(
            isinstance(name, str) and name.startswith("eurostat.lfst_hhaceday.")
            for name in inventory.by_record_set
        )
    ):
        raise ValueError("The feed has figures by family size but the rule does not.")
    if not any(inventory.cells(name) for sets in required.values() for name in sets):
        return None
    short = sorted(
        package
        for package, sets in {**required, **homes}.items()
        if not all(inventory.cells(name) for name in sets)
    )
    if short:
        raise ValueError(
            "The feed holds a part of the self-employment packages. Missing, or not "
            f"whole: {short}."
        )
    facts = {}
    for sets in ({**required, **homes}).values():
        for record_set, declared in sets.items():
            cells = facts[record_set] = {
                cell: inventory.one(record_set, dimensions=pins)
                for cell, pins in declared["cells"].items()
            }
            if len(inventory.cells(record_set)) != len(cells):
                raise ValueError(
                    f"{record_set} holds more than its {len(cells)} cells."
                )
            for cell, fact in cells.items():
                expected = _set_selector(record_set, declared, declared["cells"][cell])
                if (
                    _selector(fact, pin_key=False) != expected
                    or fact["assertion"] != "observation"
                    or (fact["observed_measure"]["unit"], fact["aggregation"]["method"])
                    != declared["unit"]
                ):
                    raise ValueError(
                        f"{record_set}'s cell {cell} isn't the reviewed observation."
                    )
    return facts


def _survey_id(table, who, what, by):
    return f"eurostat.{table}.cy{POLICY_YEAR}.{who}.{what}.{by}"


def _lone_children():
    return _survey_id("lfst_hhaceday", "female", "residents", "by_number_of_children")


def _women_by_number(what):
    return _survey_id("lfst_hhacwnc", "female", what, "by_number_of_children")


def _women_by_child_age(what):
    return _survey_id("lfst_hhacwnc", "female", what, "by_age_of_youngest_child")


def _survey_ages(who, what):
    """The record set that counts self-employed people, or residents, by age."""

    table = {"self_employed": "lfsa_egaps", "residents": "lfsa_pganws"}[what]
    return _survey_id(table, who, what, "by_age")


def _income_classes(activity, status="known"):
    return (
        f"inasti.self_employed_income_classes.cy{SELF_INCOME_YEAR}."
        f"{activity}_activity.income_{status}"
    )


def reviewed_self_figures():
    """Every figure of the step's packages as an exact fraction, by record set and cell."""

    figures = {}
    for (sex, area), (working, everybody) in SELF_REGIONS.items():
        employed = _survey_id("lfst_r_lfe2estat", sex, "self_employed", "by_region")
        people = _survey_id("lfst_r_lfsd2pop", sex, "residents", "by_region")
        figures |= {(employed, area): working, (people, area): everybody}
    for what, by_sex in SELF_BY_AGE.items():
        for who, counts in by_sex.items():
            ages = zip(
                (*SURVEY_AGES.values(), SURVEY_ALL_AGES), counts.split(), strict=True
            )
            figures |= {(_survey_ages(who, what), age): count for age, count in ages}
    homes = {("female", home): figure for home, figure in SELF_HOMES.items()}
    for (sex, home), (everybody, in_work, share) in (homes | SELF_OTHER_HOMES).items():
        for table, what, figure in (
            ("lfst_hhindws", "residents", everybody),
            ("lfst_hhindws", "employed", in_work),
            ("lfst_hhsety", "self_employed_share", share),
        ):
            if figure is not None:
                place = _survey_id(table, sex, what, "by_household_composition")
                figures[place, home] = figure
    for age, counts in SELF_YOUNGEST.items():
        for what, count in zip(("residents", "employed"), counts, strict=True):
            figures[_women_by_child_age(what), age] = count
    if SPLIT_MOTHERS:
        for number, (people, workers, lone) in YOUNG_MOTHERS.items():
            figures[_women_by_number("residents"), number] = people
            figures[_women_by_number("employed"), number] = workers
            figures[_lone_children(), number] = lone
    for activity, people in SELF_PEOPLE.items():
        for income, count in people.items():
            status = "unknown" if income == "unknown" else "known"
            figures[_income_classes(activity, status), income] = count
    study = f"fps_social_security.actuarial_study_2022.cy{SELF_STUDY_YEAR}."
    for edge, amount in SELF_STUDY_EDGES.items():
        figures[f"{study}class_edges", edge] = amount
    for (activity, *edges), amount in SELF_STUDY_MEANS.items():
        place = f"{study}{activity}_activity.mean_income_by_class"
        figures[place, tuple(edges)] = amount
    for name, by_sex in SELF_STUDY_BY_SEX.items():
        for sex, figure in zip(("men", "women"), by_sex, strict=True):
            figures[f"{study}main_activity.{name}", sex] = figure
    schedule = "inasti.self_employed_contribution_schedule."
    for item, amount in SELF_THRESHOLDS.items():
        place = f"{schedule}cy{SELF_INCOME_YEAR}.income_thresholds"
        figures[place, item] = amount
    coefficient = (
        f"inasti.income_revaluation_coefficient.cy{POLICY_YEAR}."
        f"reference_year_{SELF_INCOME_YEAR}"
    )
    figures[coefficient, SELF_INCOME_YEAR] = SELF_COEFFICIENT
    return {place: Fraction(figure) for place, figure in figures.items()}


def check_self_figures(facts):
    """Refuse a feed with another figure than the reviewed one in any cell.

    Sums would miss two cells that trade their figures, so each cell is compared.
    """

    figures = reviewed_self_figures()
    found_cells = {(name, cell) for name, cells in facts.items() for cell in cells}
    if found_cells != figures.keys():
        raise ValueError("The facts must cover exactly the cells of the selected rule.")
    for record_set, cells in facts.items():
        for cell, fact in cells.items():
            found, figure = _value(fact), figures.get((record_set, cell))
            if found != figure:
                raise ValueError(
                    f"Reviewed figure {record_set} {cell} changed: {float(found)} "
                    f"instead of {None if figure is None else float(figure)}."
                )


def region_factor(region, sex):
    """A region's share of self-employed people over Belgium's, for one sex."""

    def rate(area):
        working, everybody = map(Fraction, SELF_REGIONS[sex, area])
        return working / everybody

    return rate(region) / rate("BE")


def _home_counts():
    """People, workers and self-employed workers. The other homes are the remainder."""

    def counts(home):
        people, work, share = map(Fraction, SELF_HOMES[home])
        return people, work, work * share / 100

    total = counts("TOTAL")
    homes = {group: counts(home) for group, home in WOMEN_HOMES.items()}
    homes[OTHER_MOTHERS] = tuple(
        whole - sum(parts) for whole, *parts in zip(total, *homes.values(), strict=True)
    )
    return total, homes


def _totals(rows):
    return tuple(map(sum, zip(*rows, strict=True)))


def _mother_counts(total, homes):
    """Divide each kind of home by the youngest child's age and family size.

    Eurostat gives work by child group and work by home, but not both together.
    Assume the same gap in points in each child group. If k is the lone share
    and d the gap, other mothers work at the group's rate plus k*d. Lone
    mothers work at that rate less (1-k)*d. Their published work fixes d.
    """
    people, work, _ = total
    none, none_work, _ = homes[CHILDLESS_HOME]
    lone, lone_work, _ = homes[LONE_HOME]
    small = _totals([map(Fraction, YOUNG_MOTHERS[n]) for n in (1, 2)])
    large = tuple(map(Fraction, YOUNG_MOTHERS["GE3"]))
    # Subtract to keep the rounding difference in the older group.
    older = tuple(
        whole - one - two
        for whole, one, two in zip(
            (people - none, work - none_work, lone), small, large, strict=True
        )
    )
    counts = {YOUNG: small, LARGE: large, OLDER: older}
    expected = sum(single * workers / size for size, workers, single in counts.values())
    scale = sum(single * (1 - single / size) for size, _, single in counts.values())
    gap = (expected - lone_work) / scale
    parts = {}
    for child, (size, workers, single) in counts.items():
        other_rate = workers / size + single / size * gap
        for home, number, rate in (
            (LONE_HOME, single, other_rate - gap),
            (OTHER_MOTHERS, size - single, other_rate),
        ):
            population, _, self_employed = homes[home]
            parts[home, child] = (
                number,
                number * rate,
                number * self_employed / population,
            )
    return parts


def women_group_counts():
    """Refuse any loss of people, work or self-employment, even within a home group."""
    total, homes = _home_counts()
    parts = _mother_counts(total, homes) if SPLIT_MOTHERS else {}
    groups = women_groups()
    counts = {
        group.name: _totals([parts[group.home, child] for child in group.children])
        if SPLIT_MOTHERS and group.children
        else homes[group.home]
        for group in groups
    }
    if _totals(counts.values()) != total or any(
        _totals([counts[g.name] for g in groups if g.home == home]) != whole
        for home, whole in homes.items()
    ):
        raise ValueError(
            "The groups must add up exactly in people, work and self-employment."
        )
    return counts


def women_group_factors():
    """Job and main-work rates relative to all women of 25 to 49."""
    (people, work, self_employed), _ = _home_counts()
    return {
        group: (
            ((workers - main) / size) / ((work - self_employed) / people),
            (main / size) / (self_employed / people),
        )
        for group, (size, workers, main) in women_group_counts().items()
    }


def main_work_weight(region, group):
    """A group's main-work rate stays pooled over children of all ages."""
    if group == "men":
        return region_factor(region, "male")
    factor = region_factor(region, "female")
    if group == "women":
        return factor
    (people, _, main), homes = _home_counts()
    size, _, workers = homes[group]
    return factor * (workers / size) / (main / people)


def class_split(activity, income):
    """The share of a class's people below its cut.

    People are spread evenly on each side of the cut. Then the class has the study's
    mean, at the same relative place between its edges.
    """

    cut, lower, upper = SELF_CUTS[activity, income]
    start, end = (Fraction(SELF_STUDY_EDGES[edge]) for edge in (lower, upper))
    mean = Fraction(SELF_STUDY_MEANS[activity, lower, upper])
    share = 1 + cut - 2 * (mean - start) / (end - start)
    if not 0 < share < 1:
        raise ValueError(f"The class {activity} {income} can't be split: {share}.")
    return share


def band_weight(activity, income, part):
    """The share of a class's people that one band takes, or None for the whole class."""

    if part is None:
        return None
    share = class_split(activity, income)
    return share if part == "lower" else 1 - share


def self_income_edges(activity, *, revalued=True):
    """Each band's lower and upper edge: euros of 2025, or of 2022 as INASTI has them."""

    factor = Fraction(SELF_COEFFICIENT) if revalued else 1
    amounts = {
        edge: Fraction(SELF_THRESHOLDS[item]) * factor
        for edge, item in SELF_EDGES.items()
    }
    # The zero band's top is ours, so nothing brings it from one year to another.
    amounts |= dict.fromkeys(("zero", "one_cent"), Fraction(SELF_ZERO_TOP))
    edges = []
    for income, part in SELF_BANDS[activity]:
        lower, _, upper, _ = SELF_CLASSES[income]
        start = Fraction() if lower is None else amounts[lower]
        end = None if upper is None else amounts[upper]
        if part is not None:
            middle = start + (end - start) * SELF_CUTS[activity, income][0]
            start, end = (start, middle) if part == "lower" else (middle, end)
        edges.append((start, end))
    return edges


def job_row_selectors():
    """What each of the 360 rows must read, by name.

    Record sets and fact keys are left out. They come from the feed, and a fact must
    match every other field too.
    """

    def roster(values):
        return list(values) if len(values) > 1 else values[0]

    selectors = {}
    for region, (sex, label), (age, age_class, _, _, bands) in itertools.product(
        REGIONS, JOB_SEXES.items(), JOB_AGES
    ):
        for quarter in JOB_QUARTERS:
            selectors[job_employees_name(region, sex, age, quarter)] = {
                "source_name": "rsz_employment_by_residence",
                "source_measure_id": "employed_workers",
                "source_concept": "rsz.employed_workers",
                "entity_name": "person",
                "period_type": "quarter",
                "period_value": quarter,
                "geography_level": "country",
                "geography_id": "BE",
                "geography_vintage": "current",
                "dimensions": [
                    "rsz.age_class",
                    "rsz.residence_district",
                    "rsz.residence_region",
                    "rsz.sex",
                ],
                "dimension_values": {
                    "rsz.age_class": age_class,
                    "rsz.residence_district": roster(JOB_DISTRICTS[region]),
                    "rsz.residence_region": region,
                    "rsz.sex": label,
                },
            }
        selectors[job_residents_name(region, sex, age)] = {
            "source_name": "statbel_population_structure",
            "source_measure_id": "people",
            "source_concept": "statbel.population_structure.population",
            "entity_name": "person",
            "period_type": "calendar_year",
            "period_value": POLICY_YEAR,
            "geography_level": "nuts1",
            "geography_id": region,
            "geography_vintage": "NUTS_2024",
            "dimensions": ["person.age_band", "person.sex"],
            "dimension_values": {
                "person.age_band": roster(bands),
                "person.sex": sex,
            },
        }
    return selectors


def self_row_cells():
    """What each row must read, by name: a selector, its facts and a weight.

    ``members`` counts the facts. ``weight`` is exact, or None for a plain count. The
    record sets of RSZ and Statbel are left out, as in job_row_selectors.
    """

    def cell(selector, weight=None):
        rosters = [
            value
            for value in selector["dimension_values"].values()
            if isinstance(value, list)
        ]
        members = math.prod(map(len, rosters))
        return {"selector": selector, "members": members, "weight": weight}

    jobs, cells = job_row_selectors(), {}
    factors = women_group_factors()
    for region, group, age in women_job_rows():
        for quarter in JOB_QUARTERS:
            cells[women_employees_name(region, group, age, quarter)] = cell(
                jobs[job_employees_name(region, "female", age, quarter)],
                factors[group][0],
            )
        cells[women_residents_name(region, group, age)] = cell(
            jobs[job_residents_name(region, "female", age)]
        )
    packages = {
        record_set: declared
        for sets in self_employment_packages()[0].values()
        for record_set, declared in sets.items()
    }

    def survey(sex, what, ages):
        record_set = _survey_ages(sex, what)
        declared = packages[record_set]
        codes = [SURVEY_AGES[age] for age in ages]
        pins = {
            **declared["cells"][codes[0]],
            "age": sorted(codes) if len(codes) > 1 else codes[0],
        }
        return _set_selector(record_set, declared, pins)

    for region, (group, age, sex, ages) in itertools.product(
        REGIONS, main_work_groups()
    ):
        cells[main_work_name(region, group, age)] = cell(
            survey(sex, "self_employed", ages), main_work_weight(region, group)
        )
        cells[main_work_residents_name(region, group, age)] = cell(
            survey(sex, "residents", ages)
        )
    for activity, bands in SELF_BANDS.items():
        record_set = _income_classes(activity)
        declared = packages[record_set]
        for band, (income, part) in enumerate(bands, start=1):
            cells[self_income_name(activity, band)] = cell(
                _set_selector(record_set, declared, declared["cells"][income]),
                band_weight(activity, income, part),
            )
    return cells


def _self_reads(row):
    """What a row reads, in the terms of self_row_cells, and how it adds it up."""

    operands = row.get("value_operands") or []
    combined = row.get("value_operation") == "linear_combination"
    selector, counted = dict(row["ledger_selector"]), row
    if combined and len(operands) == 1:
        (counted,) = operands
        selector = _operand_selector(row, counted)
    selector.pop("aggregate_fact_key", None)
    if isinstance(record_sets := selector.get("record_set_id"), list):
        if len(record_sets) == 1:
            (selector["record_set_id"],) = record_sets
    return {
        **selector,
        "value_operation": row.get("value_operation"),
        "value_operands": len(operands),
        "expected_member_count": counted.get("expected_member_count"),
        "weight": counted.get("weight"),
        "period": row.get("period"),
        "period_match_policy": row.get("period_match_policy"),
        "filter": row.get("filter"),
        "observation_period": row.get("observation_period"),
        "assertion_policy": row.get("assertion_policy"),
    }


def check_self_rows(references):
    """Refuse a self-employment row that doesn't read its own cell, whole and once.

    The kernels compare only units. A row could read another sex or age, a quarter
    twice, residents for self-employed people, or carry another region's or group's
    weight, and nothing else would stop it. The work rows come together, and so do the
    14: a part of them is refused. A row counts by its contract, its use or its name,
    as in the builder's switch, so losing one of them can't hide it from this check.
    """

    income = {SELF_INCOME_CONTRACT}
    cells = self_row_cells()
    for contracts in (SELF_LABELS.keys() - income, income):
        uses = {SELF_USES[contract] for contract in contracts}
        expected = {
            name: cell
            for name, cell in cells.items()
            if name.partition("__")[0] in contracts
        }
        rows = [
            row
            for row in references["target_references"]
            if row["metadata"].get("contract_target_id") in contracts
            or row["metadata"].get("precal_use") in uses
            or row["name"] in expected
        ]
        if not rows:
            continue
        names = Counter(row["name"] for row in rows)
        wanted_names = Counter(list(expected))
        if names != wanted_names:
            one_side = sorted((names - wanted_names) + (wanted_names - names))
            raise ValueError(
                f"There must be exactly {len(expected)} rows of {sorted(contracts)}, "
                f"not {len(rows)}. On one side only: {one_side[:3]}."
            )
        for row in rows:
            contract = row["name"].partition("__")[0]
            stated = tuple(
                row["metadata"].get(field)
                for field in ("contract_target_id", "precal_use")
            )
            if stated != (contract, SELF_USES[contract]):
                raise ValueError(
                    f"{row['name']} must state its own contract and use, not {stated}."
                )
            cell = expected[row["name"]]
            weight, members = cell["weight"], cell["members"]
            operation = "sum" if members > 1 else None
            wanted = {
                **cell["selector"],
                "value_operation": operation
                if weight is None
                else "linear_combination",
                "value_operands": 0 if weight is None else 1,
                "expected_member_count": members if members > 1 else None,
                "weight": None if weight is None else float(weight),
                "period": cell["selector"]["period_value"],
                "period_match_policy": "exact",
                "filter": None,
                "observation_period": None,
                "assertion_policy": "observed_only",
            }
            reads = _self_reads(row)
            if "record_set_id" not in wanted:
                # Only the feed can say it for RSZ and Statbel. Their facts must match
                # every other field too.
                reads.pop("record_set_id", None)
            wrong = sorted(
                field
                for field in {*wanted, *reads}
                if reads.get(field) != wanted.get(field)
            )
            if wrong:
                raise ValueError(
                    f"{row['name']} doesn't read its own cell. It differs in {wrong}."
                )


def _self_row(inventory, facts, weight=None, **fields):
    """One row over these facts: their plain sum, or their sum times ``weight``."""

    row = _job_row(facts, **fields)
    if weight is not None:
        selector = row.pop("ledger_selector")
        row.pop("value_operation", None)
        operand = {
            # The nearest double to an exact fraction. Nothing else is rounded.
            "weight": float(weight),
            "label": ", ".join(row["name"].split("__")[1:]).replace("_", " "),
            "dimension_values": selector.pop("dimension_values"),
        }
        if len(facts) > 1:
            (selector["record_set_id"],) = selector["record_set_id"]
            operand["expected_member_count"] = row.pop("expected_member_count")
        else:
            operand["aggregate_fact_key"] = selector.pop("aggregate_fact_key")
        _combine(row, selector, [operand])
    selector = (
        row["ledger_selector"] if weight is None else _operand_selector(row, operand)
    )
    matched = sorted(f["aggregate_fact_key"] for f in _matching(inventory, selector))
    if matched != sorted(fact["aggregate_fact_key"] for fact in facts):
        raise ValueError(
            f"{row['name']}'s selector matches {len(matched)} facts, not exactly its "
            f"{len(facts)}."
        )
    return row


def self_work_references(inventory, facts):
    """The first job draw's rows and the 156 rows of main work.

    An employees row is RSZ's count of one region, age and quarter times the group's job
    factor. A self-employed row is Eurostat's national count of one sex and age times
    the region's factor and, for women of 25 to 49, the group's. The rows below the line
    have no factor.
    """

    employees, residents = _job_employees(inventory), _job_residents(inventory)
    active = SELF_STATUS == "active"
    shared = {
        "entity": "person",
        "measure": "people",
        "reference_set": "precal",
        "status": SELF_STATUS,
        "method_card": "BE-MC3",
        "method_card_status": SELF_DECISION,
        "measure_kind": "prepared_column",
        **(
            {"note": SELF_NOTE}
            if active
            else {"reason": SELF_REASON.format(rows=work_row_count())}
        ),
    }
    jobs = {**shared, "family": "women_employee_rates"}
    main = {**shared, "family": "main_work_rates", "category": "eurostat.labour_force"}
    ages = {age: (age_class, bands) for age, age_class, _, _, bands in JOB_AGES}
    factors = women_group_factors()
    groups = women_job_rows()
    rows = []

    def add(members, weight=None, *, use, ageing, snapshot, **fields):
        row = _self_row(inventory, members, weight, **fields)
        row["metadata"].update(
            {"precal_use": use, "ageing": ageing, "source_snapshot": snapshot}
        )
        rows.append(row)

    for (region, group, age), quarter in itertools.product(groups, JOB_QUARTERS):
        add(
            [
                employees[quarter, JOB_SEXES["female"], ages[age][0], district]
                for district in JOB_DISTRICTS[region]
            ],
            factors[group][0],
            name=women_employees_name(region, group, age, quarter),
            contract=WOMEN_EMPLOYEES_CONTRACT,
            category="onss.employment",
            use=WOMEN_EMPLOYEES_USE,
            ageing=f"none: quarter-end stock, {quarter}",
            snapshot=f"RSZ/ONSS women employees living in the region at the end of {quarter}",
            **jobs,
        )
    for region, group, age in groups:
        add(
            [residents[region, "female", band] for band in ages[age][1]],
            name=women_residents_name(region, group, age),
            contract=WOMEN_RESIDENTS_CONTRACT,
            category="statbel.demography",
            use=WOMEN_RESIDENTS_USE,
            ageing=f"none: residents on 1 January {POLICY_YEAR}",
            snapshot=f"Statbel women residents of the region on 1 January {POLICY_YEAR}",
            **jobs,
        )
    survey = f"none: Eurostat's labour force survey of {POLICY_YEAR}"
    cells = list(itertools.product(REGIONS, main_work_groups()))
    for region, (group, age, sex, bands) in cells:
        counted = facts[_survey_ages(sex, "self_employed")]
        add(
            [counted[SURVEY_AGES[band]] for band in bands],
            main_work_weight(region, group),
            name=main_work_name(region, group, age),
            contract=MAIN_WORK_CONTRACT,
            use=MAIN_WORK_USE,
            ageing=survey,
            snapshot="Eurostat's self-employed people in Belgium, by their main work",
            **main,
        )
    for region, (group, age, sex, bands) in cells:
        counted = facts[_survey_ages(sex, "residents")]
        add(
            [counted[SURVEY_AGES[band]] for band in bands],
            name=main_work_residents_name(region, group, age),
            contract=MAIN_WORK_RESIDENTS_CONTRACT,
            use=MAIN_WORK_RESIDENTS_USE,
            ageing=survey,
            snapshot="Eurostat's population of Belgium in private households",
            **main,
        )
    return rows


def self_income_references(inventory, facts):
    """The 14 income rows: INASTI's classes, three of them split in two.

    People whose income INASTI doesn't know are in no row, so the known incomes stand
    for them too.
    """

    active = SELF_INCOME_STATUS == "active"
    texts = {"note": SELF_INCOME_NOTE} if active else {"reason": SELF_INCOME_REASON}
    rows = []
    for activity, bands in SELF_BANDS.items():
        edges = self_income_edges(activity)
        for band, ((income, part), (lower, upper)) in enumerate(
            zip(bands, edges, strict=True), start=1
        ):
            row = _self_row(
                inventory,
                [facts[_income_classes(activity)][income]],
                band_weight(activity, income, part),
                name=self_income_name(activity, band),
                contract=SELF_INCOME_CONTRACT,
                category="inasti.self_employment",
                entity="person",
                measure="people",
                family="self_employment_distribution",
                reference_set="precal",
                status=SELF_INCOME_STATUS,
                method_card="BE-MC3",
                method_card_status=SELF_INCOME_DECISION,
                measure_kind="prepared_column",
                **texts,
            )
            row["metadata"].update(
                {
                    "precal_use": SELF_INCOME_USE,
                    "quantile_surface_resource": SURFACE_RESOURCE,
                    "income_class": income,
                    "class_part": part or "whole",
                    "band_lower_eur": str(float(lower)),
                    "band_upper_eur": "open" if upper is None else str(float(upper)),
                    "ageing": (
                        f"none: people counted on 31 December {SELF_INCOME_YEAR}. The "
                        f"band's edges are in euros of {POLICY_YEAR}"
                    ),
                    "source_snapshot": (
                        "INASTI's insured people with a known income on 31 December "
                        f"{SELF_INCOME_YEAR}"
                    ),
                }
            )
            rows.append(row)
    return rows


def self_employment_references(inventory):
    """The step's rows and the facts behind them, or none and None without them."""

    facts = self_employment_facts(inventory)
    if facts is None:
        return [], None
    check_self_figures(facts)
    rows = [
        *self_work_references(inventory, facts),
        *self_income_references(inventory, facts),
    ]
    check_self_rows({"target_references": rows})
    return rows, facts


def add_self_references(precal, labels, description, operations, rows):
    """The pre-calibration parts, with the self-employment step's rows at the end.

    All four come back unchanged when the step has no rows.
    """

    if not rows:
        return precal, labels, description, operations
    return (
        [*precal, *rows],
        {**labels, **SELF_LABELS},
        # Without the unemployment step the text still says "identity and sums only".
        description.replace(IDENTITY_SENTENCE, "No observation is carried.")
        + work_sentence(),
        list(dict.fromkeys([*operations, "linear_combination"])),
    )


def _self_tail(activity):
    """The open band's tail, fitted to INASTI's last two classes, as for pay."""

    last = SELF_INCOME_BANDS[activity]
    tail = pay_tail()
    tail["estimator"]["anchor_references"] = [
        self_income_name(activity, band) for band in (last - 1, last)
    ]
    return tail


def self_employment_bands_document():
    """The yearly bands that a map of self-employment income would read."""

    def bands(activity):
        return [
            {
                "lower": float(lower),
                "upper": None if upper is None else float(upper),
                "reference": self_income_name(activity, band),
            }
            for band, (lower, upper) in enumerate(self_income_edges(activity), start=1)
        ]

    return {
        "schema_version": 1,
        "country": "be",
        "generator": "tools/generate_be_target_references.py",
        "status": SELF_INCOME_DECISION,
        "description": (
            "Yearly bands of self-employment income in euros of "
            f"{POLICY_YEAR}, from INASTI's classes of {SELF_INCOME_YEAR}. be.self.map "
            "and be.self.side_map read them when the map of self-employment income is "
            f"on. It is {'on' if SELF_INCOME_STATUS == 'active' else 'off'}. The "
            "Belgium session decided its method on December 30, 2026 "
            "(d4718). The income is after costs and social "
            "contributions and before income tax. Counts stay in Chronicle."
        ),
        "surface_resource": SURFACE_RESOURCE,
        "source_period": str(SELF_INCOME_YEAR),
        "revaluation_coefficient": SELF_COEFFICIENT,
        "revaluation_basis": (
            f"INASTI's own coefficient for incomes of {SELF_INCOME_YEAR} in the "
            f"provisional contributions of {POLICY_YEAR}. It follows prices, not the "
            "real growth of incomes. It multiplies the four legal edges before a class "
            "is cut."
        ),
        "zero_band": {
            "upper_eur": SELF_ZERO_TOP,
            "meaning": (
                "INASTI counts a loss as zero. The map needs positive amounts, so the "
                "first band stands for a recorded zero: every mapped amount up to its "
                "top must be turned into zero."
            ),
        },
        "unknown_income": (
            "People whose income INASTI doesn't know are in no class. The classes of "
            "the others stand for them."
        ),
        "activities": {
            activity: {
                "map_bands": {"bands": bands(activity)},
                "tail": _self_tail(activity),
            }
            for activity in SELF_BANDS
        },
    }


def _self_surface():
    """What quantile_surfaces.json says of the 14 rows, with INASTI's own edges."""

    def provenance(activity):
        named = zip(
            SELF_BANDS[activity],
            self_income_edges(activity, revalued=False),
            strict=True,
        )
        return [
            {
                "reference": self_income_name(activity, band),
                "income_class": income,
                "class_part": part or "whole",
                "lower_edge": SELF_CLASSES[income][0],
                "upper_edge": SELF_CLASSES[income][2],
                "lower_eur": float(lower),
                "upper_eur": None if upper is None else float(upper),
            }
            for band, ((income, part), (lower, upper)) in enumerate(named, start=1)
        ]

    return {
        "status": SELF_INCOME_DECISION,
        "activation": (
            "Active: be.self.map and be.self.side_map read its references."
            if SELF_INCOME_STATUS == "active"
            else f"Parked: its references carry activation_status {SELF_PARKED}. The "
            "builder maps these incomes only when they are active together with the "
            "rows on who works."
        ),
        "ranked_entity": "person",
        "unit": "eur_per_year",
        "source_period": str(SELF_INCOME_YEAR),
        "source": (
            "INASTI's Statistics Service, final income of people insured as "
            f"self-employed on 31 December {SELF_INCOME_YEAR}, and INASTI's schedule of "
            "contributions for the same year, which gives the edges their amounts"
        ),
        "band_resource": SELF_BANDS_RESOURCE,
        "splits": (
            "Two classes of the side activity and one of the main activity are cut in "
            "two, so that each has the relative mean of the same class in the actuarial "
            "study of FPS Social Security. reference_inventory.json shows the shares."
        ),
        "band_provenance": {activity: provenance(activity) for activity in SELF_BANDS},
    }


def _self_evidence(facts):
    """How the step's weights follow from the pinned facts, for the inventory."""

    def read(record_set, *cells):
        return [facts[record_set][cell] for cell in cells]

    def keyed(*groups):
        return _keyed(list(itertools.chain(*groups)), "aggregate_fact_key")

    required, homes = self_employment_packages()
    regions = []
    for sex, region in itertools.product(SEXES, REGIONS):
        above = _survey_id("lfst_r_lfe2estat", sex, "self_employed", "by_region")
        below = _survey_id("lfst_r_lfsd2pop", sex, "residents", "by_region")
        regions.append(
            {
                "region": region,
                "sex": sex,
                "factor": float(region_factor(region, sex)),
                "facts": keyed(read(above, "BE", region), read(below, "BE", region)),
            }
        )
    by_home = "by_household_composition"
    of_women = [
        fact
        for table, what in (
            ("lfst_hhindws", "residents"),
            ("lfst_hhindws", "employed"),
            ("lfst_hhsety", "self_employed_share"),
        )
        for fact in read(_survey_id(table, "female", what, by_home), *SELF_HOMES)
    ]
    if SPLIT_MOTHERS:
        for what in ("residents", "employed"):
            of_women += read(_women_by_number(what), *YOUNG_MOTHERS)
        of_women += read(_lone_children(), *YOUNG_MOTHERS)
    study = f"fps_social_security.actuarial_study_2022.cy{SELF_STUDY_YEAR}."
    splits = []
    for (activity, income), (cut, *edges) in SELF_CUTS.items():
        means = f"{study}{activity}_activity.mean_income_by_class"
        splits.append(
            {
                "activity": activity,
                "income_class": income,
                "cut": f"{cut.numerator}/{cut.denominator} of the class's width",
                "share_below_cut": float(class_split(activity, income)),
                "facts": keyed(
                    read(f"{study}class_edges", *edges), read(means, tuple(edges))
                ),
            }
        )
    classes = {}
    for activity, bands in SELF_BANDS.items():
        known = {
            cell: _value(fact)
            for cell, fact in facts[_income_classes(activity)].items()
        }
        (unknown,) = facts[_income_classes(activity, "unknown")].values()
        (before, _), (last, _) = bands[-2:]
        lower, upper = (
            float(SELF_THRESHOLDS[SELF_EDGES[SELF_CLASSES[income][0]]])
            for income in (before, last)
        )
        classes[activity] = {
            "known_incomes": float(known["all"]),
            "unknown_incomes": float(_value(unknown)),
            "tail_exponent": round(
                math.log(float((known[before] + known[last]) / known[last]))
                / math.log(upper / lower),
                6,
            ),
        }
    return {
        "packages": {
            package: sum(len(declared["cells"]) for declared in sets.values())
            for package, sets in {**required, **homes}.items()
        },
        "rounding": (
            "Every factor and share is worked out as an exact fraction. A row's weight "
            "is the nearest double to it. The two tail exponents are rounded to six "
            "decimals. Nothing else is rounded."
        ),
        "formulas": {
            "region_factor": (
                "self-employed people over everybody of 15 to 64 in the region, over "
                "the same rate in Belgium, for one sex. It applies at every age"
            ),
            "group_factors": (
                "women of 25 to 49. Self-employed people are those in work times the "
                "published percentage, and employees are the rest of those in work. "
                "Other mothers are all women less the two printed groups, count by "
                "count. A factor is the group's rate over that of all women"
            ),
            **(
                {
                    "child_groups": (
                        "The gap in work rates between lone and other mothers is the same "
                        "in each child group. It gives the published number of lone mothers "
                        "in work. Self-employment per person stays constant by kind of home."
                    )
                }
                if SPLIT_MOTHERS
                else {}
            ),
            "class_split": (
                "1 + cut - 2 x (mean - lower edge) / (upper edge - lower edge), with "
                "the study's mean and edges"
            ),
        },
        "region_factors": regions,
        "group_factors": {
            "groups": {
                group: {"job_factor": float(job), "main_work_factor": float(main)}
                for group, (job, main) in women_group_factors().items()
            },
            "facts": keyed(of_women),
        },
        "class_splits": splits,
        "income_classes": classes,
        "read_by_no_row": (
            "The packages also hold men's percentages by household, "
            + (
                "totals by youngest child, "
                if SPLIT_MOTHERS
                else "women by the age of their youngest child, "
            )
            + "the study's figures by sex, and people whose income "
            "INASTI doesn't know. No row and no weight reads them."
        ),
    }


def _people_with_pay_operands(inventory):
    """T7's cells at the wage surface's quarter: what they share, then operands.

    Each record set fixes a pay class, a sex and a worker status, and lists its own
    industries. One selector over all four rosters would name 1,368 cells, and
    RSZ publishes no cell for 296 of them. So each record set is one operand with
    its own industries and member count. The class counts must equal T17's,
    because the row says they do.
    """

    cells = inventory.cells(
        spec=WAGE_CROSS_CHECK_SPEC,
        measure=WAGE_MEASURE,
        geography="BE",
        period=WAGE_PERIOD,
    )
    by_record_set, workers = {}, {}
    for fact in cells:
        if (
            fact["entity"]["name"] != "person"
            or fact["observed_measure"]["unit"] != "count"
            or fact["period"]["type"] != "quarter"
            or fact["assertion"] != "observation"
        ):
            raise ValueError("RSZ T7 cells must be observed quarterly counts of people")
        by_record_set.setdefault(fact["layout"]["record_set_id"], []).append(fact)
        label = fact["dimensions"][WAGE_CLASS]
        workers[label] = workers.get(label, Fraction()) + _value(fact)
    if (len(by_record_set), len(cells)) != WAGE_CROSS_CHECK_SIZE:
        raise ValueError(f"RSZ T7's {WAGE_PERIOD} cells changed")
    by_class, _, _ = _wage_classes(inventory)
    if workers != {
        label: sum((_value(fact) for fact in facts), Fraction())
        for label, facts in by_class.items()
    }:
        raise ValueError(f"RSZ T7 and T17 disagree on the {WAGE_PERIOD} classes")
    order = [*(label for _, label, _, _ in WAGE_CLASSES), WAGE_UNKNOWN_CLASS]
    pinned = (WAGE_CLASS, "rsz.sex", "rsz.worker_status")
    shared, operands = None, []
    for facts in by_record_set.values():
        selector = _member_selector(facts)
        (record_set,) = selector.pop("record_set_id")
        pins = selector.pop("dimension_values")
        if set(pins) != {*pinned, WAGE_CROSS_CHECK_INDUSTRY} or any(
            isinstance(pins[name], list) for name in pinned
        ):
            raise ValueError(f"RSZ T7 record set {record_set} mixes classes")
        if shared not in (None, selector):
            raise ValueError("RSZ T7 record sets disagree outside their dimensions")
        shared = selector
        operands.append(
            {
                "weight": 1,
                "label": " / ".join(pins[name] for name in pinned),
                "record_set_id": record_set,
                "dimension_values": pins,
                "expected_member_count": len(facts),
            }
        )
    operands.sort(
        key=lambda operand: (
            order.index(operand["dimension_values"][WAGE_CLASS]),
            operand["label"],
        )
    )
    if len({operand["label"] for operand in operands}) != len(operands):
        raise ValueError("Two RSZ T7 record sets hold one class, sex and status")
    return cells[0], shared, operands


def _people_with_pay_reference(inventory):
    name, measure = "rsz_people_with_pay", "people_with_pay"
    fact, shared, operands = _people_with_pay_operands(inventory)
    row = _reference(
        fact,
        name=name,
        contract=name,
        category="onss.employment",
        entity="person",
        measure=measure,
        family="wages",
        reference_set="diagnostic",
        status="active",
        method_card="BE-MC5",
        method_card_status=SESSION_REVIEWED,
        measure_kind=_measure_kind(measure),
        note=(
            "Dependent diagnostic: compared, never fitted. RSZ table 7 counts "
            "employed people at the end of 2025-Q1, the unknown pay class included. "
            "It isn't independent of our inputs. Its counts by daily-wage class "
            "equal table 17's, which the pay surface reads. reuses_inputs is empty "
            "only because the two tables share no fact. RSZ includes people who "
            "work in Belgium and live abroad, and leaves out posted workers. "
            "be.work.flags sets people_with_pay to 1 when mapped pay is above zero, "
            "and be.evidence.work_income_diagnostics compares the count."
        ),
    )
    _combine(row, shared, operands)
    row["period_match_policy"] = "exact"
    row["metadata"].update(
        ageing=f"none: quarter-end stock on {WAGE_STOCK_DAY[WAGE_PERIOD]}",
        source_period=WAGE_PERIOD,
        target_period=str(POLICY_YEAR),
        reuses_inputs=[],
    )
    return row, {
        name: (
            f"RSZ/ONSS employees on {WAGE_STOCK_DAY[WAGE_PERIOD]}, unknown pay "
            "class included"
        )
    }


def _rsz_pay_reference(inventory):
    name, measure = "rsz_pay", "employment_income"
    facts = {
        part: _rsz(inventory, POLICY_YEAR, part)
        for part in ("ordinary_remuneration", "premiums")
    }
    if {fact["observed_measure"]["unit"] for fact in facts.values()} != {RSZ_PAY_UNIT}:
        raise ValueError("RSZ's annual pay is no longer in thousands of euros")
    row = _reference(
        facts["ordinary_remuneration"],
        name=name,
        contract=name,
        category="onss.wages",
        entity="person",
        measure=measure,
        family="wages",
        reference_set="diagnostic",
        status="active",
        method_card="BE-MC5",
        method_card_status=SESSION_REVIEWED,
        measure_kind=_measure_kind(measure),
        note=(
            "Dependent diagnostic: compared, never fitted. RSZ's ordinary "
            "remuneration plus premiums for 2025. RSZ publishes both in thousands of "
            "euros, so each has weight 1,000. Severance and simple departure holiday "
            "pay are left out. It isn't independent of our inputs: both RSZ factors "
            "in reference_aging.json read the same ordinary total, as reuses_inputs "
            "says. be.earnings.map writes the euro pay column from RSZ/ONSS's "
            "daily-wage classes, and be.evidence.work_income_diagnostics compares it."
        ),
    )
    # Before _combine, which replaces the selector this compares.
    _observed(row, facts["ordinary_remuneration"])
    own = ("source_measure_id", "source_concept", "record_set_id", "aggregate_fact_key")
    selectors = {part: _selector(fact) for part, fact in facts.items()}
    shared = [
        {key: value for key, value in selector.items() if key not in own}
        for selector in selectors.values()
    ]
    if shared[0] != shared[1]:
        raise ValueError("RSZ's ordinary remuneration and premiums differ in scope")
    _combine(
        row,
        shared[0],
        [
            {
                "weight": RSZ_PAY_WEIGHT,
                "label": part,
                **{key: selector[key] for key in own},
            }
            for part, selector in selectors.items()
        ],
    )
    # Both factors end on this row's own ordinary total.
    row["metadata"]["reuses_inputs"] = [f"factor:{factor}" for factor in RSZ_FACTORS]
    return row, {name: "RSZ/ONSS pay 2025: ordinary remuneration plus premiums"}


def diagnostic_references(inventory):
    """Active rows, compared and never fitted, that may share facts with inputs.

    FPB's gross wages, RSZ's count of people with pay and RSZ's pay. The last two
    are linear combinations: the row's selector holds what its operands share,
    and each operand adds its own fields. The Belgium session decided to compare all
    three, so each names the pull request that puts it on. Max decided the pay map
    that writes the two measured columns (d4552).

    Each names in reuses_inputs the resolved_reads entries it shares a fact or a
    semantic key with: pre-calibration rows, targets and factors. A test compares
    the list with the inventory both ways, so a new factor on FPB's gross wages
    fails it until the row names that factor.
    """

    people, people_labels = _people_with_pay_reference(inventory)
    pay, pay_labels = _rsz_pay_reference(inventory)
    name = "fpb_gross_wages_and_salaries"
    fact = _fpb(inventory, FPB_WAGE_ROW, POLICY_YEAR)
    row = _reference(
        fact,
        name=name,
        contract=name,
        category="fpb.household_account",
        entity="person",
        measure="employment_income",
        family="household_accounts",
        reference_set="diagnostic",
        status="active",
        method_card="BE-MC5",
        method_card_status=SESSION_REVIEWED,
        measure_kind=_measure_kind("employment_income"),
        note=(
            "Diagnostic: compared, never fitted. It isn't a holdout, because the "
            "factor that ages donor money reads this same FPB series, as "
            "reuses_inputs says. The card's wage-headline comparator (BE-MC5): gross "
            "wages, not compensation including employer contributions. "
            "be.earnings.map writes the euro pay column from RSZ/ONSS's daily-wage "
            "classes, ranking raw donor values that are never converted at the rate "
            "(choice 18), and be.evidence.work_income_diagnostics compares it."
        ),
    )
    _observed(row, fact)
    # The factor that ages donor money reads this row's own 2025 fact.
    row["metadata"]["reuses_inputs"] = [f"factor:{FPB_WAGE_FACTOR}"]
    return [row, people, pay], {
        name: "FPB gross wages and salaries (salaires bruts), 2025",
        **people_labels,
        **pay_labels,
    }


def _interval_document(classes, members):
    bands = []
    bands.append(
        {
            "id": "nil",
            "kind": "nil",
            "indicator": "statbel_a1_standin_nil_indicator",
            "source_label": "zero total net taxable income (outside A.1)",
        }
    )
    edges = {code: (lower, upper) for lower, upper, code in classes}
    for band, lower, upper in STANDIN_BANDS:
        if edges[members[band][0]][0] != lower or (
            edges[members[band][-1]][1] != upper
        ):
            raise ValueError(f"Band {band} edges differ from its member classes")
        bands.append(
            {
                "id": band,
                "kind": "positive",
                "upper_cent": None if upper is None else upper * 100,
                "indicator": f"statbel_a1_standin_band_{band}_indicator",
                "source_label": f"A.1 classes {members[band][0]} to {members[band][-1]}",
            }
        )
    return {
        "schema_version": 1,
        "country": "be",
        "description": "Generated by tools/generate_be_target_references.py from the class bounds Chronicle publishes on Statbel A.1 (universe constraints), checked to tile A.1's positive range without gaps.",
        "disclosure": (
            "Statbel's labels ('Minder dan 1', '1-2', '100 en meer') do not state a "
            "closure; Chronicle's A.1 universe constraints do: 0 < t < 1,000, then "
            "lower <= t < upper, and t >= 100,000 for the open top class. The "
            "table follows them: left-closed positive bands, a nil band for "
            "t == 0 (Statbel counts zero-income declarations outside A.1, and "
            "no reference fits the nil band, because the proxy's zeros are not "
            "Statbel's zeros), negative proxy income floored to zero, integer "
            "cents. Cuts are income-year-2023 euros and are not aged: no shared "
            "operation scales them by a declared annual ratio pair, so the A.1 "
            "references stay parked (BE-MC5, d1952; proposed pending d1902)."
        ),
        "tables": [
            {
                "id": STANDIN_TABLE,
                "entity": "tax_unit",
                "currency": "EUR",
                "input_unit": "integer_cent",
                "income_column": STANDIN_INCOME_COLUMN,
                "universe_column": STANDIN_UNIVERSE_COLUMN,
                "source_period": 2023,
                "target_period": POLICY_YEAR,
                "positive_band_closure": "left",
                "nil_band": "present",
                "negative_income_policy": "floor_zero",
                "first_lower_cut_cents": 0,
                "source_locator": "Chronicle statbel.fiscal_income_distribution.a1.by_income_class_eur1000.v1, Belgium, taxable income classes",
                "description": "The eight d1952 stand-in bands of total net taxable income, income year 2023, each an exact sum of A.1 EUR 1,000 classes.",
                "diagnostics": {
                    "boundary_window_cents": 100,
                    "alternative_positive_band_closure": "right",
                },
                "bands": bands,
            }
        ],
    }


def _reference_profiles():
    return {
        "schema_version": 1,
        "factor_context_resource": "reference_aging.json",
        "interval_resource": "reference_intervals.json",
        "dimensions": {
            "aging_index": {
                "default": "central",
                "profiles": {
                    "central": {
                        "deferred": True,
                        "notes": (
                            "Declared but not executable: ageing the A.1 stand-in "
                            "band cuts to 2025 needs a shared operation that scales "
                            "interval cuts by a declared annual ratio pair, and "
                            "reference_aging.json holds no profile_input factor for "
                            "it. The profile is deferred, so the resolver applies "
                            "no transformation and the A.1 rows keep both "
                            "prerequisites."
                        ),
                    }
                },
            }
        },
    }


def _factor_validation(fact):
    return {
        "unit": fact["observed_measure"]["unit"],
        "source_sha256": fact["source"]["source_sha256"],
        "source_vintage": fact["source"]["vintage"],
        "entity_role": fact["entity"]["role"],
        "provenance_class": fact["provenance_class"],
        "assertion": fact["assertion"],
        "period_coverage": {
            key: fact["period_coverage"][key] for key in ("start_date", "end_date")
        },
        "source_column_id": fact["layout"]["source_column_id"],
    }


def _rsz(inventory, year, part="ordinary_remuneration"):
    reviewed = {"ordinary_remuneration": RSZ_OPERANDS, "premiums": RSZ_PREMIUMS}[part]
    fact = inventory.one(
        f"rsz.annual_wages.year{year}.{part}",
        geography="BE",
        dimensions={"rsz.annual_worker_type_sex": "total"},
    )
    if (
        _token(fact["value"]) != reviewed[year]
        or fact["source"]["source_sha256"] != RSZ_SOURCE_SHA256
        or fact["assertion"] != "observation"
    ):
        raise ValueError(f"Reviewed RSZ operand changed for {part} {year}")
    return fact


def _fpb_wage(inventory, year):
    fact = _fpb(inventory, FPB_WAGE_ROW, year)
    if (
        _value(fact) != Fraction(FPB_WAGE_OPERANDS[year])
        or fact["source"]["source_sha256"] != FPB_SOURCE_SHA256
        or fact["assertion"] != "observation"
    ):
        raise ValueError(f"Reviewed FPB gross wages changed for {year}")
    return fact


def fpb_wage_declaration(inventory, feed_identity):
    """The one ageing factor Belgian money uses: FPB gross wages, 2024 to 2025."""

    def slot(year):
        fact = _fpb_wage(inventory, year)
        return {
            "selector": {**_selector(fact), "assertion": "observation"},
            "validation": _factor_validation(fact),
            "weight": "1",
            "sequence": 0,
        }

    return {
        "schema_version": 1,
        "id": FPB_WAGE_FACTOR,
        "operation": "projected_period_average_ratio",
        "operation_version": 1,
        "purpose": "money_normalization_input",
        "feed_identity": copy.deepcopy(feed_identity),
        "source_period": 2024,
        "target_period": 2025,
        "source_schedule": [slot(2024)],
        "target_schedule": [{**slot(2025), "projection_offset": 0}],
        "growth": None,
        "subperiods_per_year": 1,
        "projection_policy": "observed_preferred_latest_contiguous",
        "rounding": {"digits": 6, "mode": "nearest_half_even"},
        "expected_operational_factor": {
            "numerator": FPB_WAGE_EXPECTED,
            "denominator": 1000000,
        },
        "validity": dict(FPB_WAGE_VALIDITY),
        "evidence": [
            "Federal Planning Bureau, Economic outlook 2026-2031, June 2026 "
            "edition, household account table 11, gross wages and salaries, "
            "calendar years 2024 and 2025. Both years are observations in the "
            "pinned feed.",
            "The ratio measures wages. Its use for profits, capital income, "
            "private pensions and owner housing costs is a convention.",
        ],
        "decision_references": [
            "Session decisions, 22 December 2026: choices-ruled.md items 10, 13 "
            "and 20, and M4, M6, M7, M10 and M14",
            "G8-r2 factor resolver: projected_period_average_ratio@1",
        ],
    }


def build_aging_declarations(inventory, feed_identity):
    """Declare the G8-r2 factors whose operands carry dated coverage."""

    declarations = []
    target = _rsz(inventory, 2025)
    for factor_id, (source_year, expected) in RSZ_FACTORS.items():
        source = _rsz(inventory, source_year)

        def slot(fact, *, is_target=False):
            row = {
                "selector": {**_selector(fact), "assertion": "observation"},
                "validation": _factor_validation(fact),
                "weight": "1",
                "sequence": 0,
            }
            if is_target:
                row["projection_offset"] = 0
            return row

        declarations.append(
            {
                "schema_version": 1,
                "id": factor_id,
                "operation": "projected_period_average_ratio",
                "operation_version": 1,
                "purpose": "diagnostic",
                "feed_identity": copy.deepcopy(feed_identity),
                "source_period": source_year,
                "target_period": 2025,
                "source_schedule": [slot(source)],
                "target_schedule": [slot(target, is_target=True)],
                "growth": None,
                "subperiods_per_year": 1,
                "projection_policy": "observed_preferred_latest_contiguous",
                "rounding": {"digits": 6, "mode": "nearest_half_even"},
                "expected_operational_factor": {
                    "numerator": expected,
                    "denominator": 1000000,
                },
                "validity": dict(FACTOR_VALIDITY),
                "evidence": [
                    "RSZ/ONSS annual wages key figures (Kerncijfers), ordinary "
                    "remuneration, all employees, calendar years; pre-publication "
                    "raw data, 2024-2025 not final",
                    "Diagnostic cross-check of the observed segment of FPB "
                    "wage-driven ratio pairs; never a profile or money "
                    "normalization input",
                ],
                "decision_references": [
                    "BE-MC0 (method adopted by Max under d1902): targets rolled to the policy year, 2025 (d4540), by FPB June 2026 ratio pairs",
                    "G8-r2 factor resolver: projected_period_average_ratio@1",
                ],
            }
        )
    declarations.append(fpb_wage_declaration(inventory, feed_identity))
    return declarations


def build_reference_aging(inventory, feed_identity):
    from microcosm.build.reference_factors import resolve_reference_factor

    factors = []
    for declaration in build_aging_declarations(inventory, feed_identity):
        factor, receipt = resolve_reference_factor(
            declaration,
            [fact for rows in inventory.by_spec.values() for fact in rows],
            feed_identity,
        )
        factors.append(
            {
                "declaration": declaration,
                "operational_factor": factor,
                "receipt": receipt,
            }
        )
    return {"schema_version": 1, "feed_identity": feed_identity, "factors": factors}


def _same(left, right):
    """Equal, with JSON types: 2024, 2024.0 and "2024" differ."""

    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _money_rate_fact(inventory):
    """The reviewed Eurostat rate fact; any drift in any field refuses generation."""

    matches = inventory.cells(MONEY_RATE["record_set_id"])
    if len(matches) != 1:
        raise ValueError(
            "Reviewed money rate fact changed: expected one fact in "
            f"{MONEY_RATE['record_set_id']}; found {len(matches)}"
        )
    (fact,) = matches
    try:
        reviewed = (
            _same(
                {**_selector_fields(fact), "assertion": fact.get("assertion")},
                money_rate_selector(),
            )
            and _same(_factor_validation(fact), money_rate_validation())
            and _token(fact["value"]) == MONEY_RATE["token"]
        )
    except (KeyError, TypeError, ValueError):
        reviewed = False
    if not reviewed:
        raise ValueError("Reviewed money rate fact changed")
    return fact


def _money_rate(fact, feed_identity):
    return {
        "form": "feed_selector",
        "selector": {**_selector_fields(fact), "assertion": "observation"},
        "validation": _factor_validation(fact),
        "assertion_policy": "observed_only",
        "feed_identity": copy.deepcopy(feed_identity),
        "expected_decimal": MONEY_RATE["token"],
    }


def hold_fixed_families(families):
    """The same families with no ageing, for the no-ageing run."""

    return {
        name: {
            "identity": True,
            "reason": f"{MONEY_STATUS}, choice M12: converted once at the rate and "
            "kept at 2024 levels, to show what ageing changes.",
        }
        for name in families
    }


def money_hold_fixed_document(document):
    """money_normalization.json with no ageing (choice M12)."""

    from microcosm.build.money_normalization import validate_money_normalization

    held = {
        **copy.deepcopy(document),
        **MONEY_HOLD_FIXED_TEXT,
        "index_family_factors": hold_fixed_families(document["index_family_factors"]),
    }
    validate_money_normalization(copy.deepcopy(held))
    return held


def money_normalization_document(inventory, feed_identity):
    """The donor money declaration; the rate replays before it is written."""

    from microcosm.build.money_normalization import (
        resolve_money_rate,
        validate_money_normalization,
    )

    document = {
        "schema_version": 1,
        "description": MONEY_TEXT["description"],
        "status": MONEY_TEXT["status"],
        "from_currency": "USD",
        "to_currency": "EUR",
        "rate": _money_rate(_money_rate_fact(inventory), feed_identity),
        "quote": "from_per_to",
        "rounding": {"digits": 2, "mode": "half_even"},
        "donor_money_period": {
            "type": "calendar_year",
            "value": DONOR_MONEY_YEAR,
            "basis": "declared_convention",
            "evidence": list(DONOR_MONEY_EVIDENCE),
        },
        "target_period": POLICY_YEAR,
        "columns": copy.deepcopy(MONEY_COLUMNS),
        "factor_profile": None,
        "index_family_factors": copy.deepcopy(MONEY_FAMILIES),
        "cents_suffix": "_cents",
        "quantile_mapped": copy.deepcopy(MONEY_QUANTILE_MAPPED),
        "pending": copy.deepcopy(MONEY_PENDING),
        "notes": MONEY_TEXT["notes"],
    }
    declaration = validate_money_normalization(copy.deepcopy(document))
    rate, _ = resolve_money_rate(
        declaration,
        [fact for rows in inventory.by_spec.values() for fact in rows],
        feed_identity,
    )
    if rate != Fraction(MONEY_RATE["token"]):
        raise ValueError("Money rate replay changed")
    return document


def _value(fact):
    return Fraction(_token(fact["value"]))


def _share(part, whole):
    return float(part / whole)


def _standin_gaps(inventory, members):
    def component(name, measure, codes):
        return sum(
            (
                _value(
                    inventory.one(
                        A1.format(component=name),
                        measure=measure,
                        geography="BE",
                        dimensions={A1_CLASS: code},
                    )
                )
                for code in codes
            ),
            Fraction(),
        )

    def row(codes, label):
        total = component("taxable_income", "taxable_income_eur", codes)
        declarations = component("taxable_income", "declarations", codes)
        shares = {
            name: _share(component(name, measure, codes), total)
            for name, measure, _ in A1_COMPONENTS
        }
        identity = component("professional_income", "professional_income_eur", codes)
        for name, measure, role in A1_COMPONENTS[1:]:
            value = component(name, measure, codes)
            identity += -value if role == "gap_subtracted" else value
        return {
            "band": label,
            "declarations_iy2023": float(declarations),
            "taxable_income_eur_iy2023": float(total),
            "component_shares_of_taxable_income": shares,
            "omitted_share_gross": sum(
                shares[name] for name, _, role in A1_COMPONENTS if role != "in"
            ),
            "omitted_share_net": 1 - shares["professional_income"],
            "identity_residual_eur": float(identity - total),
        }

    national = row(["all"], "all")
    bands = [row(members[band], band) for band, _, _ in STANDIN_BANDS]
    professional = _value(
        inventory.one(
            A1.format(component="professional_income"),
            measure="declarations",
            geography="BE",
            dimensions={A1_CLASS: "all"},
        )
    )
    zero = _value(
        inventory.one(
            "statbel.fiscal_income_distribution.income_year2023.zero_income_declarations",
            geography="BE",
        )
    )
    return {
        "measure": STANDIN_MEASUREMENT,
        "unit": "tax declaration (S2-d tax_unit); joint declarations count once",
        "in_measure": "net professional income, rule-computed from transported gross amounts",
        "published_gaps": "Components of Statbel's total net taxable income left out of the stand-in, as shares of it (method card BE-MC5; d1952). Within bands they can be larger than nationally.",
        "national": national,
        "bands": bands,
        "declarations_with_taxable_but_no_professional_income": float(
            Fraction(national["declarations_iy2023"]) - professional
        ),
        "zero_income_declarations_outside_a1": float(zero),
        "zero_handling": "The proxy's zeros (no professional income, or losses floored to zero) are not Statbel's zero-income declarations; the nil band is not fitted.",
        "stress_test": "Declared, not executable in B3: rerun with unemployment and sickness benefits left out of the measure (d1952); a measurement variant owed by B4/W3.",
        "pension_gap": (
            "Net professional income includes legal pensions. The pension step is "
            "off, so the proxy misses that income on pensioners' declarations."
        ),
    }


def _b1_checks(inventory):
    """Run the three BE-MC5 checks the artifact allows; B.1 activates only if all pass."""

    def b1(spec, measure, group):
        return _value(
            inventory.one(
                spec=spec,
                measure=measure,
                geography="BE",
                dimensions={"tax_return.rank_group": group},
            )
        )

    total_tax = b1(B1_VALUES, "total_tax_eur", "all")
    spf = _value(
        inventory.one(
            spec="spf_finances.pit.tax_before_withholding.country.v1", geography="BE"
        )
    )
    deciles = [f"decile_{decile:02d}" for decile in range(1, 11)]
    decile_tax = sum((b1(B1_VALUES, "total_tax_eur", g) for g in deciles), Fraction())
    percentile_tax = sum(
        (
            b1(B1_PERCENTILES, "total_tax_eur", f"percentile_{p:03d}")
            for p in range(91, 101)
        ),
        Fraction(),
    )
    negative = [g for g in deciles if b1(B1_VALUES, "total_tax_eur", g) < 0]
    bounds = [b1(B1_BOUNDS, "upper_bound_eur", f"decile_{d:02d}") for d in range(1, 10)]
    top_bounds = [
        b1(B1_PERCENTILE_BOUNDS, "upper_bound_eur", f"percentile_{p:03d}")
        for p in range(91, 100)
    ]
    b1_income = b1(B1_VALUES, "taxable_income_eur", "all")
    a1_income = _value(
        inventory.one(
            A1.format(component="taxable_income"),
            measure="taxable_income_eur",
            geography="BE",
            dimensions={A1_CLASS: "all"},
        )
    )
    shares = sum(
        (b1(B1_VALUES, "taxable_income_share", g) for g in deciles), Fraction()
    )
    decile_10 = b1(B1_VALUES, "total_tax_eur", "decile_10")
    note = inventory.one(
        spec=B1_VALUES,
        measure="total_tax_eur",
        geography="BE",
        dimensions={"tax_return.rank_group": "all"},
    )["concept_alignment"]["evidence_notes"]
    cent = Fraction(1, 10)
    asserted = {
        "b1_total_matches_spf_total": abs(total_tax - spf) <= cent,
        "b1_deciles_sum_to_total": abs(decile_tax - total_tax) <= cent,
        "top_percentiles_sum_to_decile_10": abs(percentile_tax - decile_10) <= cent,
        "decile_bounds_strictly_increase": all(
            a < b for a, b in zip(bounds, bounds[1:], strict=False)
        ),
        "percentile_bounds_strictly_increase": all(
            a < b for a, b in zip(top_bounds, top_bounds[1:], strict=False)
        ),
        "decile_9_bound_below_percentile_91_bound": bounds[-1] < top_bounds[0],
        "b1_and_a1_taxable_income_totals_match": abs(b1_income - a1_income) <= cent,
        "chronicle_states_zero_income_exclusion": (
            "excludes declarations with zero total net taxable income" in note
        ),
    }
    if not all(asserted.values()):
        raise ValueError(f"Reviewed B.1 evidence changed: {asserted}")
    checks = {
        "tax_definition": {
            "evidence": {
                "b1_total_enrolled_tax_eur": float(total_tax),
                "spf_finances_total_taxes_eur": float(spf),
                "difference_eur": float(total_tax - spf),
                "b1_deciles_sum_minus_total_eur": float(decile_tax - total_tax),
                "top_percentiles_sum_minus_decile_10_eur": float(
                    percentile_tax - decile_10
                ),
                "negative_deciles": negative,
            },
            "passed": [
                "B.1's total enrolled tax equals the total taxes in Chronicle's spf-finances-pit-2023 package to EUR 0.06. That fact carries Statbel's concept and evidence URL, so the match reads one administrative total twice and corroborates nothing independently.",
                "B.1's deciles sum to its total, and percentiles 91-100 sum to decile 10, within EUR 0.10.",
            ],
            "missing": [
                "rulespec-be's candidate output belgium_pit_federal_and_local_tax_before_withholding (final_tax.yaml at 530849e) adds article 134 federal tax and the articles 465-466 local additions but not regional_surcharge.yaml's regional additional tax. No document in the suite says whether Statbel's total taxes include the regional additional tax.",
                "B.1 counts declarations (joint = one); every rulespec-be PIT output is per Person, and the couple pipeline needs relation bindings (S2-d) that are not built.",
                "The D51A_C1 holdout measures another output, belgium_pit_self_employment_federal_regional_and_local_tax_before_withholding, which includes the regional tax. S5 refuses a pre-calibration stage whose module produces a holdout measure, so a B.1 producer must be a declaration-level measure bound apart from that module.",
            ],
        },
        "income_ranking": {
            "evidence": {
                "decile_upper_bounds_strictly_increase": asserted[
                    "decile_bounds_strictly_increase"
                ],
                "percentile_upper_bounds_strictly_increase": asserted[
                    "percentile_bounds_strictly_increase"
                ],
                "decile_9_bound_below_percentile_91_bound": asserted[
                    "decile_9_bound_below_percentile_91_bound"
                ],
                "b1_minus_a1_total_taxable_income_eur": float(b1_income - a1_income),
                "decile_taxable_income_shares_sum": float(shares),
                "chronicle_concept_note": note,
            },
            "passed": [
                "Chronicle's B.1 facts state that B.1 excludes zero-income declarations, as A.1 does; B.1's and A.1's taxable-income totals agree to EUR 0.02, and the published bounds increase.",
            ],
            "missing": [
                "The stand-in ranks declarations by net professional income only; 42,007 declarations with taxable but no professional income, and every pensioner while pensions are unmodelled (d4553), would rank differently from Statbel's total net taxable income.",
                "B.1 publishes no declaration counts by decile; classifying model declarations needs either model-side ranking or the published bounds, and the bounds are income-year-2023 euros that need the same unavailable cut ageing as A.1.",
            ],
        },
        "policy_year": {
            "evidence": {
                "b1_legal_vintage": "income_year_2023_assessment_year_2024",
                "model_policy_year": POLICY_YEAR,
                "rulespec_be_final_tax_effective_from": "2025-01-01",
                "negative_deciles": negative,
            },
            "passed": [],
            "missing": [
                "B.1 is assessed under income-year-2023 law; the model applies 2025 law (d4540). rulespec-be defines its PIT outputs from 2025-01-01 (its article 134 module states income year 2025 parameters), so B.1's own year cannot be reproduced, and no document bridges 2023 to 2025 tax law: ageing a 2023 tax mass by an FPB ratio would mix growth with law changes.",
                "Deciles 1 and 2 are negative (refundable credits) and rolled_forward_by_ratio refuses a negative base, so the declared ageing route cannot carry them to 2025.",
            ],
        },
    }
    for check in checks.values():
        check["result"] = "fail" if check["missing"] else "pass"
    passing = all(check["result"] == "pass" for check in checks.values())
    return {
        "verdict": "B.1 may activate."
        if passing
        else "B.1 stays inactive: no check passes completely from the documents.",
        "asserted_evidence": asserted,
        **checks,
    }


def _digest(payload):
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def selector_digest(row):
    """Digest all that a reference row selects and what it does with it."""

    return _digest(
        {
            key: row[key]
            for key in ("ledger_selector", "value_operands", "value_operation")
            if key in row
        }
    )


def factor_digest(declaration):
    """Digest the selectors of one factor declaration's two schedules."""

    return _digest(
        [
            slot["selector"]
            for schedule in ("source_schedule", "target_schedule")
            for slot in declaration[schedule]
        ]
    )


def _matching(inventory, selector):
    record_sets = selector["record_set_id"]
    pool = [
        fact
        for record_set in (
            record_sets if isinstance(record_sets, list) else [record_sets]
        )
        for fact in inventory.by_record_set.get(record_set, [])
    ]
    return [fact for fact in pool if fact_matches_selector(fact, selector)]


def _partition_total(inventory, row):
    """Return the published total a row's bands or rank groups add up to."""

    if row["metadata"].get("interval_table_id") == STANDIN_TABLE:
        return inventory.one(
            A1.format(component="taxable_income"),
            measure=row["ledger_selector"]["source_measure_id"],
            geography="BE",
            dimensions={A1_CLASS: "all"},
        )
    if row["metadata"]["contract_target_id"] == "statbel_b1_enrolled_tax_by_rank_group":
        return inventory.one(
            spec=B1_VALUES,
            measure="total_tax_eur",
            geography="BE",
            dimensions={"tax_return.rank_group": "all"},
        )
    if row["metadata"]["contract_target_id"] == PENSION_CONTRACT:
        return inventory.one(
            PENSION_RECORD_SET,
            measure="recipients",
            geography="BE",
            dimensions={**PENSION_COHORT, PENSION_BAND: PENSION_TOTAL_LABEL},
        )
    return None


def _keyed(facts, field):
    """List distinct keys under the field name package scans admit as fact keys."""

    return [{field: key} for key in sorted({fact[field] for fact in facts})]


def _operand_selector(row, operand):
    """The full selector an operand reads through.

    A linear combination's operand holds only its own fields, which shared code
    lays over the row's selector. Any other operand is a full selector already.
    """

    if row.get("value_operation") != "linear_combination":
        return {key: value for key, value in operand.items() if key != "role"}
    shared = row["ledger_selector"]
    selector = {
        **shared,
        **{
            key: value
            for key, value in operand.items()
            if key not in LINEAR_COMBINATION_OPERAND_KEYS
        },
    }
    pins = {
        **shared.get("dimension_values", {}),
        **operand.get("dimension_values", {}),
    }
    return {**selector, "dimension_values": pins} if pins else selector


def _resolved_row(inventory, row, reference_set):
    # A linear combination reads nothing through its own selector, which holds
    # only what its operands share.
    base = (
        []
        if row.get("value_operation") == "linear_combination"
        else _matching(inventory, row["ledger_selector"])
    )
    operands = [
        fact
        for operand in row.get("value_operands", [])
        if operand.get("role") != "base"
        for fact in _matching(inventory, _operand_selector(row, operand))
    ]
    entry = {
        "name": row["name"],
        "reference_set": reference_set,
        "selector_sha256": selector_digest(row),
        "base_facts": _keyed(base, "aggregate_fact_key"),
        "operand_facts": _keyed(operands, "aggregate_fact_key"),
        "semantic_facts": _keyed([*base, *operands], "semantic_fact_key"),
    }
    total = _partition_total(inventory, row)
    if total is not None:
        entry["partition_total"] = {"semantic_fact_key": total["semantic_fact_key"]}
    return entry


def _resolved_factor(inventory, declaration):
    facts = [
        fact
        for schedule in ("source_schedule", "target_schedule")
        for slot in declaration[schedule]
        for fact in _matching(inventory, slot["selector"])
    ]
    return {
        "name": f"factor:{declaration['id']}",
        "reference_set": "factor_context",
        "selector_sha256": factor_digest(declaration),
        "base_facts": [],
        "operand_facts": _keyed(facts, "aggregate_fact_key"),
        "semantic_facts": _keyed(facts, "semantic_fact_key"),
    }


def resolved_reads(inventory, documents):
    """Bind each row and factor to the facts its selectors resolve to in the feed.

    CI holds no artifact, so it checks each digest against the committed row, each
    pinned key against its entry and the listed keys for disjointness. The feed
    audit proves every listed key, roster selectors included.
    """

    rows = [
        _resolved_row(inventory, row, document["reference_set"])
        for filename in REFERENCE_FILES.values()
        for document in (documents[filename],)
        for row in document["target_references"]
    ]
    factors = [
        _resolved_factor(inventory, entry["declaration"])
        for entry in documents["reference_aging.json"]["factors"]
    ]
    return [*rows, *factors]


def _unemployment_series_choice(inventory):
    lines = {
        key: _fpb(inventory, f"social_benefits_detail.{row}", 2025)
        for key, (row, _) in T24_UNEMPLOYMENT_2025.items()
    }
    for key, (_, token) in T24_UNEMPLOYMENT_2025.items():
        if _token(lines[key]["value"]) != token:
            raise ValueError(f"Reviewed FPB T24 level {key} changed")
    return {
        "lines_2025": {
            key: {
                "row": fact["layout"]["source_row_id"],
                "label": fact["layout"]["groupby_value_label"],
                "eur": float(_value(fact)),
            }
            for key, fact in lines.items()
        },
        "choice": (
            "The target takes line a. Line 4 also holds benefits with a company "
            "supplement and career breaks and time credit, about 14% of the level. "
            "This row choice is proposed with d1902."
        ),
        "open_question": (
            "No document in the suite says whether line a. includes temporary "
            "unemployment, which the ordinary-benefit output does not compute."
        ),
    }


def _ageing_receipts(pairs, documents):
    used = {}
    for filename in REFERENCE_FILES.values():
        for row in documents[filename]["target_references"]:
            pair = row["metadata"].get("ageing_pair")
            if pair:
                used.setdefault(pair, []).append(row["name"])
    receipts = []
    for pair_id, (numerator, denominator) in sorted(pairs.items()):
        num, den = _value(numerator), _value(denominator)
        receipt = {
            "id": pair_id,
            "use": AGEING_PAIRS[pair_id]["use"],
            "fpb_row": AGEING_PAIRS[pair_id]["row"],
            "record_set_spec_id": numerator["layout"]["record_set_spec_id"],
            "source_row_id": numerator["layout"]["source_row_id"],
            "row_label": numerator["layout"]["groupby_value_label"],
            "numerator_selector": _selector(numerator),
            "denominator_selector": _selector(denominator),
            "numerator": float(num),
            "denominator": float(den),
            "ratio": float(num / den),
            "base_period": denominator["period"]["value"],
            "target_period": POLICY_YEAR,
            "numerator_assertion": numerator["assertion"],
            "denominator_assertion": denominator["assertion"],
            "reason": AGEING_PAIRS[pair_id]["reason"],
            "status": "method adopted (BE-MC0, d1902); this pair's series choice is a B3 proposal, proposed_pending_d1902",
            "used_by": sorted(used.get(pair_id, [])),
        }
        receipts.append(receipt)
    return receipts


def _parked_targets_sentence():
    """What the calibration description says about the rows that aren't demography."""

    if UNEMPLOYMENT_STATUS == "active":
        return (
            f"ONEM's {POLICY_YEAR} total is active; every other row is parked with a "
            "named reason."
        )
    return "Every other row is parked with a named reason."


def build_reference_documents(artifact, *, package_dir=SPEC, feed_pin=None):
    """Return generated file-name/document pairs; verify the full feed identity first.

    ``feed_pin`` is a new pin that isn't written yet. Without it the package's counts.
    """

    if feed_pin is None:
        feed_pin = json.loads((Path(package_dir) / "chronicle_feed.json").read_text())
    validate_chronicle_feed_pin(artifact, feed_pin)
    feed_identity = chronicle_feed_identity(feed_pin)
    inventory = Inventory(artifact.facts)
    pairs = {}
    for pair_id, pair in AGEING_PAIRS.items():
        base = min(pair["operands"])
        pairs[pair_id] = _pair(inventory, pair_id, base)
    classes = _a1_classes(inventory)
    members = _band_members(classes)
    communes = {
        fact["geography"]["id"]: fact for fact in inventory.cells(COMMUNE_POPULATION)
    }
    if len(communes) != 565 or any(
        fact["geography"]["vintage"] != "nis_2025" for fact in communes.values()
    ):
        raise ValueError("Expected the 565 NIS 2025 communes")
    targets, target_labels = calibration_references(inventory, pairs, members)
    precal, precal_labels = precal_references(communes)
    wage_rows, wage_labels, wages = wage_surface_references(inventory)
    pension_rows, pension_labels, pensions = pension_surface_references(inventory)
    precal += [*wage_rows, *pension_rows]
    precal_labels |= wage_labels | pension_labels
    holdouts, holdout_labels = holdout_references(inventory, pairs)
    diagnostics, diagnostic_labels = diagnostic_references(inventory)
    documents = {}
    description = {
        "calibration": (
            "Belgian calibration references (reference set calibration), generated "
            "by tools/generate_be_target_references.py from the pinned Chronicle be "
            "feed. Selectors only: no observation is carried. BE-MC6 was adopted (Max, "
            "2026-12-07, d3517). Its 18 demography rows target Statbel's population. They count all residents on 1 January 2025, "
            "including people in care homes and other institutions. The model has no such "
            "people, because its US donor survey leaves institutions out. The 2021 census counted 146,265 people outside private "
            "households (1.27% of residents, 4.44% of those aged 65 or over and "
            "17.58% of those aged 85 or over, Eurostat table cens_21ctzhs_r2). "
            + _parked_targets_sentence()
            + " Each row selects a 2025 observation, rolls a 2023 fact forward "
            "using a pair of FPB June 2026 observations or keeps the source period. "
            "The policy year is 2025: the Belgium session decided it on Max's delegation "
            "(d4540). The roll-forward method is BE-MC0's, adopted by Max under d1902. "
            "BE-MC6 sets a 5% tolerance for three parked administrative rows. "
            "GRAPA needs pension income (pending_d4553). " + PENSION_WAIT + " The rest "
            "wait for the Belgium session (pending_session_decision). The holdouts in "
            "holdout_references.json include ONSS worker contributions and FPB net "
            "mixed income."
        ),
        "precal": (
            "Statbel commune populations on 1 January 2025 set the geography shares. "
            "The wage surface sums 24 age and sex cells for each of five RSZ/ONSS T17 "
            "daily-wage classes at the end of 2025-Q1. Max decided it on 2026-12-23 "
            "(d4552). be.earnings.map reads these "
            "rows after calibration. SFPD's 26 pension bands for January 2025 pool "
            "men and women. " + PENSION_WAIT + " " + IDENTITY_SENTENCE
        ),
        "holdout": "Belgian held-out references: compared with the model, never fitted. No calibration-side node may read this resource. be.evidence.work_income_holdouts compares income tax and net mixed income after calibration. ONSS worker contributions read ONSS's own 2025 total and are parked until a review of the comparison. The five household-account rows are parked until a node writes their measure; JRC's EUROMOD-BE statistics are deferred while d1822 is open.",
        "diagnostic": "Belgian diagnostic references: compared with the model, never fitted, and not holdouts, because they may share facts with the build's inputs. Each row's reuses_inputs names the pre-calibration rows, targets and factors it shares a fact or semantic key with. A linear_combination row's selector holds what its operands share; each operand adds its own fields and weight. Every row is active, and be.evidence.work_income_diagnostics compares them after calibration.",
    }
    precal, precal_labels, description["precal"] = add_job_references(
        precal, precal_labels, description["precal"], inventory
    )
    precal, precal_labels, description["precal"], precal_operations = (
        add_unemployment_references(
            precal,
            precal_labels,
            description["precal"],
            ["identity", "sum"],
            inventory,
        )
    )
    self_rows, self_facts = self_employment_references(inventory)
    precal, precal_labels, description["precal"], precal_operations = (
        add_self_references(
            precal,
            precal_labels,
            description["precal"],
            precal_operations,
            self_rows,
        )
    )
    precal, precal_labels, description["precal"] = add_pension_references(
        precal, precal_labels, description["precal"], inventory
    )
    compare_pension_tax(precal, holdouts)
    for reference_set, rows, labels, operations in (
        (
            "calibration",
            targets,
            target_labels,
            ["identity", "rolled_forward_by_ratio"],
        ),
        (
            "precal",
            precal,
            precal_labels,
            precal_operations,
        ),
        (
            "holdout",
            holdouts,
            holdout_labels,
            ["identity", "rolled_forward_by_ratio"],
        ),
        (
            "diagnostic",
            diagnostics,
            diagnostic_labels,
            ["identity", "linear_combination"],
        ),
    ):
        documents[REFERENCE_FILES[reference_set]] = {
            "country": "be",
            "schema_version": 2,
            "reference_set": reference_set,
            "description": description[reference_set],
            "allowed_value_operations": operations,
            "hierarchy": _hierarchy(rows, labels),
            "target_references": rows,
            "target_profile": {"schema_version": 1, "hierarchy_reconciliations": []},
        }
    documents["reference_intervals.json"] = _interval_document(classes, members)
    documents["reference_profiles.json"] = _reference_profiles()
    documents["reference_aging.json"] = build_reference_aging(inventory, feed_identity)
    documents[MONEY_RESOURCE] = money_normalization_document(inventory, feed_identity)
    documents[MONEY_HOLD_FIXED_RESOURCE] = money_hold_fixed_document(
        documents[MONEY_RESOURCE]
    )
    documents[SURFACE_RESOURCE] = _surface_document(wage_rows, pension_rows, pensions)
    documents[EARNINGS_RESOURCE] = earnings_bands_document()
    if self_rows:
        documents[SURFACE_RESOURCE]["self_employment"] = _self_surface()
        documents[SELF_BANDS_RESOURCE] = self_employment_bands_document()
    surfaces = _surface_evidence(inventory, wage_rows, wages, pension_rows, pensions)
    documents["reference_inventory.json"] = _inventory(
        inventory, pairs, documents, feed_pin, members, communes, surfaces
    )
    if self_rows:
        documents["reference_inventory.json"]["self_employment"] = _self_evidence(
            self_facts
        )
    return documents


def _method_card_status(counts):
    """Who decided what. ``counts`` says which rows the feed gives."""
    held = counts[REFERENCE_FILES["precal"]]["by_contract"]
    exceptions = (
        (
            "yet, except that legal pensions and GRAPA (pending_d4553) wait for a step "
            "that is off. The Belgium session decided on December 30, 2026 how "
            "self-employment income is mapped (decided_d4718). Its 14 rows are active: "
            "the two maps read them. "
            if SELF_INCOME_STATUS == "active"
            else "yet, with two exceptions. Legal pensions and GRAPA (pending_d4553) "
            "wait for a step that is off. The Belgium session decided on December 30, "
            "2026 how self-employment income is mapped (decided_d4718). Its 14 rows stay "
            "parked while that step is off. "
        )
        if SELF_INCOME_CONTRACT in held
        else "yet, except that legal pensions and GRAPA (pending_d4553) wait for a step "
        "that is off. "
    )
    return (
        "The policy year is 2025, decided by the Belgium session on Max's delegation "
        "(d4540); it replaces the 2026 of BE-MC0. BE-MC0's roll-forward method and "
        "BE-MC12 adopted under d1902. BE-MC6 adopted (Max, 2026-12-07, d3517). Max "
        "decided pay on 2026-12-23 (adopted_d4552). The Belgium session decided which "
        "five rows are compared, and session_reviewed_pr2338 names the pull request "
        "that puts them on, subject to an independent review of each row. No decision "
        "on the parked rows of BE-MC3 to BE-MC6 is recorded here "
        + exceptions
        + PENSION_WAIT
        + " pending_session_decision is the Belgium session's."
    )


def _inventory(inventory, pairs, documents, feed_pin, members, communes, surfaces):
    counts = {}
    for filename in REFERENCE_FILES.values():
        rows = documents[filename]["target_references"]
        counts[filename] = {
            "total": len(rows),
            "by_family": dict(Counter(row["family"] for row in rows)),
            "by_contract": dict(
                Counter(row["metadata"]["contract_target_id"] for row in rows)
            ),
            "by_activation_status": dict(
                Counter(row["metadata"]["activation_status"] for row in rows)
            ),
        }
    nuts = {
        year: sum(
            (
                _value(fact)
                for fact in inventory.cells(STATBEL_POPULATION.format(year=year))
            ),
            Fraction(),
        )
        for year in (POLICY_YEAR,)
    }
    commune_total = sum((_value(fact) for fact in communes.values()), Fraction())
    b4 = {
        kind: sum(
            (
                _value(
                    inventory.one(
                        spec=B4,
                        measure="declarations",
                        geography="BE",
                        dimensions={
                            "tax_return.age_band": "all",
                            "tax_return.decile": decile,
                            "tax_return.declaration_type": kind,
                        },
                    )
                )
                for decile in range(1, 11)
            ),
            Fraction(),
        )
        for kind in ("joint", "individual")
    }
    a1_total = _value(
        inventory.one(
            A1.format(component="taxable_income"),
            measure="declarations",
            geography="BE",
            dimensions={A1_CLASS: "all"},
        )
    )
    aging = documents["reference_aging.json"]
    rsz = {
        entry["declaration"]["id"]: entry["operational_factor"]["numerator"]
        / entry["operational_factor"]["denominator"]
        for entry in aging["factors"]
    }
    wage_pair = {
        year: Fraction(token)
        for year, token in (
            (2023, "226018000000"),
            (2024, "233079000000"),
            (2025, "240536000000"),
        )
    }
    for year, token in wage_pair.items():
        if (
            _value(_fpb(inventory, "household_account.gross_wages_and_salaries", year))
            != token
        ):
            raise ValueError("Reviewed FPB gross wages changed")
    excluded = [
        ("jrc_euromod_be_statistics", DEFERRED_JRC),
        (
            "ris_amount_and_recipients",
            "August's RIS amount and count came from JRC; the suite holds no RIS administrative source, so the gap is named, not filled.",
        ),
        (
            "legal_pensions",
            "The pension step is off. The package keeps SFPD group 1's 26 amount "
            "bands parked and excludes FPB pension amounts, Totaal and expenditure. "
            "Groups 2 to 164 cut group 1's people by career, pension category and "
            "sex. They include subtotals and overlapping careers, so adding them "
            "would count everybody several times. The FPD-beneficiary and IGO "
            "groups cover other populations.",
        ),
        (
            "family_allowances",
            "FPB family allowances and Opgroeien/Ostbelgien caseloads: child benefits are reported as not modelled at level until indexed amounts are encoded (BE-MC0).",
        ),
        (
            "rsz_wage_classes",
            "RSZ daily-wage classes (B2f): B4a's wage surface declares T17's five known-pay classes of employed workers at 2025-Q1 as active precal rows, which be.earnings.map reads. Other quarters, the jobs and FTE measures and T17's unknown-pay class are not read. T7's 2025-Q1 cells are read by one diagnostic, rsz_people_with_pay, which counts every class, unknown pay included.",
        ),
        (
            "usd_eur_rate",
            "Eurostat ert_bil_eur_a's 2024 USD average is money_normalization.json's feed-selected rate (choice 19), not a reference.",
        ),
        (
            "regional_a1_and_b1",
            "National bands only: the short list d1952 asks for; v0.5.1's 606 regional A.1 rows failed to fit.",
        ),
        (
            "a1_component_tables",
            "Professional, property, movable, miscellaneous and deduction tables are gap diagnostics in this inventory, not fitted rows.",
        ),
        (
            "a1_and_b1_totals",
            "Published totals duplicate the band and decile partitions; B.1's taxable-income masses duplicate A.1.",
        ),
        (
            "zero_income_declarations",
            "Statbel's 523,770 zero-income declarations are a diagnostic; the proxy's zeros differ, so the nil band is not fitted.",
        ),
        (
            "b3_b5_tables",
            "B.3 professional-category and B.5 dependant tables are outside the card's targets; v0.5.1's wage-only B.3 proxy destroyed weights.",
        ),
        (
            "b4_age_and_decile_cells",
            "Only the all-age joint and individual totals are targets (BE-MC4); age and decile cells would multiply weak cells.",
        ),
        (
            "statbel_commune_fiscal_income",
            "Commune fiscal income is a diagnostic surface for a later commune spine gate, not a B3 reference.",
        ),
        (
            "spf_finances_pit_total",
            "SPF Finances' total taxes equal B.1's total: one administrative total, read twice. The tax-definition check records it, and no row targets it.",
        ),
        (
            "spf_municipal_surcharge_rates",
            "Communal surcharge rates are W3 rule inputs, not references.",
        ),
        (
            "statbel_population_2026_nuts1",
            "Statbel's 1 January 2025 cells are the target-year observation; the 1 January 2026 cells belong to a later year and no reference reads them.",
        ),
        (
            "movable_income",
            "Movable income stays out of the stand-in (art. 313 CIR 92 withholding dispensation) and out of the targets until the investment-income match check (d1952 build item 5).",
        ),
        (
            "eurostat_d11_wages",
            "Eurostat D11 duplicates FPB's gross wages, the card's wage-headline comparator.",
        ),
        (
            "eurostat_b3g_mixed_income",
            "FPB net mixed income is already the held-out comparison for self-employment income, so no second mixed-income series is held out.",
        ),
        (
            "eurostat_survey_and_social_protection",
            "Eurostat ilc_* survey aggregates and spr_exp_func expenditure are excluded. The ilc_* aggregates come from a survey's incomes, which already contain taxes and benefits, and no target may come from those. They are outside the card's holdouts, and ESSPROS overlaps FPB's T24 rows.",
        ),
        (
            "fpb_projections_as_direct_targets",
            "No reference reads an FPB projection, as a base or as an operand: FPB's levels to 2025 are observations. Three rolled rows equal FPB's observed 2025 level, because each base equals its pair's denominator: the Eurostat D61, D62 and D5 rows. Those rows say so in ageing_target_equals.",
        ),
        (
            "german_and_french_rows",
            f"Four Eurostat members carry DE and FR rows (72 of {feed_pin['fact_row_count']:,}); the generator refuses any non-Belgian fact before it can name one.",
        ),
    ]
    return {
        "schema_version": 1,
        "country": "be",
        "generated_by": "tools/generate_be_target_references.py",
        "feed_identity": feed_pin,
        "policy_year": POLICY_YEAR,
        "method_card_status": _method_card_status(counts),
        "reference_counts": counts,
        "regions": list(REGIONS),
        "age_bands": list(AGE_BANDS),
        "standin_bands": [
            {
                "id": band,
                "lower_eur_iy2023": lower,
                "upper_eur_iy2023": upper,
                "a1_classes": members[band],
            }
            for band, lower, upper in STANDIN_BANDS
        ],
        "standin_band_reason": (
            "Fixed before any candidate (d1952): EUR 10,000 steps over the dense "
            "middle, wider steps above EUR 50,000, A.1's open top class whole; "
            "every edge is an A.1 class edge; eight bands, sixteen constraints."
        ),
        "standin_gaps": _standin_gaps(inventory, members),
        "ageing_pairs": _ageing_receipts(pairs, documents),
        "rsz_wage_cross_checks": [
            {
                "factor_id": factor_id,
                "rsz_observed_factor": factor,
                "fpb_gross_wages_observed_ratio": float(
                    wage_pair[2025] / wage_pair[RSZ_FACTORS[factor_id][0]]
                ),
                "use": "diagnostic only",
            }
            for factor_id, factor in rsz.items()
            if factor_id in RSZ_FACTORS
        ],
        "b4_identity": {
            "joint": float(b4["joint"]),
            "individual": float(b4["individual"]),
            "a1_declarations": float(a1_total),
            "closes_exactly": b4["joint"] + b4["individual"] == a1_total,
            "use": "A.1 band counts and B.4 type counts share fpb_t07_total_population, so the identity survives ageing.",
        },
        "destination_mass": {
            "commune_sum_2025": float(commune_total),
            "nuts1_sum_2025": float(nuts[2025]),
            "commune_minus_nuts1_2025": float(commune_total - nuts[2025]),
            "create_mass_reference": "Not in B3. CREATE needs exactly one unfiltered person count, and Belgium's mass row selects the national total. METHOD-CARD-BE row BE-MC11 adopts FPB's 2025 annual-average population in mass_references.json (Max, d1902). The suite has no national Statbel population fact, and a correctly labelled Statbel national row summed from the communes or regions needs a Belgian entry in the shared composed-geography label path, which labels only UK areas today.",
        },
        "b1_checks": _b1_checks(inventory),
        "unemployment_series_choice": _unemployment_series_choice(inventory),
        "geography_vintage_bindings": [
            {
                "layer": "nuts1",
                "chronicle_vintage": GEOGRAPHY_VINTAGES["nuts1"][0],
                "typed_authority": GEOGRAPHY_VINTAGES["nuts1"][1],
                "relation": "crosswalk",
                "basis": "Chronicle labels Statbel's regions NUTS_2024. The typed nuts1 layer records no code list, so the mapping rests on destination_mass: the three regions' 2025 population equals the 565 communes' sum. A package test holds every nuts1 row to this binding. This choice is proposed with d1902.",
            },
            {
                "layer": "commune",
                "chronicle_vintage": GEOGRAPHY_VINTAGES["commune"][0],
                "typed_authority": GEOGRAPHY_VINTAGES["commune"][1],
                "relation": "exact_alias",
                "basis": "nis_2025 is an exact typed alias of vintage:be_nis_2025.",
            },
        ],
        "holdout_information_overlaps": [
            "The tests check that no holdout shares a fact or a measure with an input: a target, a pre-calibration row or a factor. A test lets one pair of holdouts share facts, the two disposable-income rows, and holds them to the same two facts. These rows still share information:",
            "nbb_household_gross_disposable_income and eurostat_household_gross_disposable_income have the same measure, and the same FPB ratio (net national disposable income, 2025 over 2024) rolls both to 2025. They share both of its facts, so the two are not independent comparisons.",
            "Eurostat D62 social benefits received contain the unemployment and GRAPA aggregates that calibration would fit once active.",
            "Eurostat D61 social contributions paid contain the ONSS worker contributions, another holdout: the two are not independent comparisons.",
            "FPB gross wages is a diagnostic, not a holdout. ONSS worker contributions scale with wages.",
            "The tax measures overlap. Statbel B.1 records enrolled tax by "
            "declaration. Eurostat D51A_C1 records individual and household income "
            "tax revenue in the national accounts. D5 also covers wealth taxes "
            "and other current taxes.",
            "The A.1 stand-in is 98% net professional income, and its amount pair, FPB T11 total resources, contains gross wages, the wage diagnostic's own series, and net mixed income, a holdout's own series.",
            "RSZ T7's daily-wage cells at 2025-Q1 sum to the same class counts as the T17 wage surface, under different facts and semantic keys: a holdout on T7 would share the surface's information. So rsz_people_with_pay, which reads them, is a diagnostic, and its reuses_inputs can't show the overlap.",
            "RSZ pay is a diagnostic, not a holdout: the RSZ factors read its ordinary total. ONSS and RSZ are the same office, so ONSS worker contributions, a holdout, are not independent of it.",
        ],
        "grammar_gaps": [
            "A national row composed from commune facts refuses for Belgium: the composed-geography path labels only UK areas (ledger_targets._geography_fallback_label), so CREATE's single national mass reference cannot be the commune sum.",
            "A schema-2 target_profile requires period_match_policy 'exact', which refuses rolled_forward_by_ratio; the documents keep B1's schema-2 hierarchy catalogs with a schema-1 target_profile (NZ's documents use the same schema-1 profile, with inline hierarchies).",
            "No shared operation ages interval cuts by a declared annual ratio pair: scale_money_and_intervals needs a G8-r2 factor and singleton identity money rows, and G8-r2's projected_period_average_ratio cannot project an annual series past its last observation.",
            "G8-r2's resolver needs dated period_coverage on every operand; of the facts that the rows read, Statbel's three broad age groups by region, Statbel's fiscal statistics, NBB's and Eurostat's carry none.",
            "rolled_forward_by_ratio refuses a negative base, so signed targets (B.1 low deciles) cannot be aged by it.",
            "The typed vintage alias set admits only a layer's full id, its country-shortened id and its authority value, so Chronicle's NUTS_2024 label cannot be an alias of vintage:be_nuts1_2025; geography_vintage_bindings carries the mapping instead.",
            "The schema-1 target_profile drops B1's required_families, basis_periods, tolerance tiers and subnational vintage rule. Package tests restore required families, the vintage rule and each row's periods; social security is required among the holdouts, the other four among the targets. Caseload tolerance moves from B1's 15% to BE-MC6's 5%. The ONSS contribution row had B1's standard_admin_release 10%; it is held out now, so it has no tolerance.",
            "A selector cannot pair a record set with a dimension value, and T17 holds each daily-wage class in one record set per sex. Each wage row lists both record sets beside an age and a sex roster, so the package tests' cell check expands their product: 24 cells that exist and 24 that cannot. A list of the members' aggregate keys would bind each member without the artifact, but the package scan admits fact keys only as single strings, so the rosters stay key-free and the feed audit proves their members.",
            "Transport drops public_pension_income. The current donor profile "
            "lacks the separate pension rank that be.pensions.order uses. The "
            "pooled SFPD bands stay outside the active rows.",
            "Uniform interpolation refuses an open top band, and both surfaces' top bands are open; Pareto interpolation needs a declared alpha, and no shared mode scales the donor's own tail.",
            "The shared US concept mapping binds household.mortgage_principal only into mortgage_payments, as a sum with mortgage interest, which the decoder cannot invert, and the pinned donor holds no mortgage_payments column; CREATE therefore never defines mortgage principal, and money_normalization.json leaves it pending.",
        ],
        "quantile_surfaces": surfaces,
        "exclusions": [{"id": name, "reason": reason} for name, reason in excluded],
        "resolved_reads": resolved_reads(inventory, documents),
    }


def pin_feed(artifact, source_commit):
    """Return a feed pin for a reviewed artifact; identities are the loader's own."""

    manifest = artifact.manifest or {}
    return {
        "version": 1,
        "country": "be",
        "scope": "be_calibration",
        "source_repo": "PolicyEngine/chronicle",
        "source_commit": source_commit,
        "build": "build-bundle --suite be -> build-consumer-artifact",
        "artifact_schema_version": artifact.schema_version,
        "consumer_fact_schema_versions": list(artifact.fact_schema_versions),
        "consumer_fact_schema_sha256": manifest.get("consumer_fact_schema_sha256"),
        "fact_row_count": artifact.fact_row_count,
        "facts_sha256": artifact.facts_sha256,
        "manifest_sha256": artifact.manifest_sha256,
    }


def _encode(document):
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=os.environ.get("BE_CHRONICLE_ARTIFACT"))
    parser.add_argument("--out", type=Path, default=SPEC)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pin-feed", metavar="SOURCE_COMMIT")
    args = parser.parse_args()
    if not args.artifact:
        parser.error("--artifact or BE_CHRONICLE_ARTIFACT is required")
    if args.check and args.pin_feed:
        parser.error("--check and --pin-feed are exclusive")
    artifact = load_ledger_consumer_artifact(args.artifact, lexical_floats=True)
    feed_pin = pin_feed(artifact, args.pin_feed) if args.pin_feed else None
    documents = build_reference_documents(
        artifact, package_dir=args.out, feed_pin=feed_pin
    )
    if feed_pin is not None:
        documents = {"chronicle_feed.json": feed_pin, **documents}
    destinations = {args.out / name: document for name, document in documents.items()}
    # The pay runs live beside this tool, never in the package.
    scenarios = (
        PAY_SCENARIOS if args.out.resolve() == SPEC else args.out / PAY_SCENARIOS.name
    )
    destinations[scenarios] = pay_scenarios_document(Inventory(artifact.facts))
    # Every text is ready before the first file is written, a new pin's too. So a feed
    # that the generator refuses leaves the files as they were.
    texts = {place: _encode(document) for place, document in destinations.items()}
    stale = []
    for destination, encoded in texts.items():
        if args.check:
            if not destination.exists() or destination.read_text() != encoded:
                stale.append(str(destination))
        else:
            destination.write_text(encoded)
    if stale:
        raise SystemExit(f"Stale generated resource(s): {stale}")


if __name__ == "__main__":
    main()
