"""Raw FRS tab ingest for the UK spine Frame."""

from __future__ import annotations

import io
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.pinned_inputs import read_pinned_columns, verify_pinned_file
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.annuity_trust_column import (
    ANNUITY_AND_TRUST_INCOME_COLUMN,
)
from microcosm.build.uk_runtime.birth_month import (
    UK_BIRTH_MONTH_COLUMN,
    uk_months_since_last_birthday,
)
from microcosm.build.uk_runtime.council_tax_constants import (
    UK_COUNCIL_TAX_BANDS,
    UK_COUNCIL_TAX_BANDS_BY_REGION,
    UK_COUNCIL_TAX_PLACEHOLDER_BAND,
    UK_NATION_BY_REGION,
)
from microcosm.build.uk_runtime.frs_area_draw_columns import (
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
    FRS_IMD_DECILE_COLUMN,
    FRS_IMD_DECILE_UNOBSERVED,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_national_frame,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.pension_coherence import (
    cap_net_pay_contributions,
    coherence_receipt,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    own_source_households,
    rounded_count,
    support_band,
)
from microcosm.build.uk_runtime.uc_relationships import frs_uc_claimant_mask
from microcosm.build.uk_runtime.weekly_annualisation import WEEKS_IN_YEAR
from microcosm.frame import Frame, WeightKind

__all__ = [
    "FRS_AREA_CONDITIONING_COLUMNS",
    "FRS_BLANK_CONDIT_NOT_ASKED_VINTAGES",
    "FRS_SCOTTISH_WATER_FINAL_CHARGE_VINTAGES",
    "FRS_CARE_HELPER_BIT",
    "FRS_CARE_LINE_HOURS",
    "FRS_CARE_RECIPIENTS_COLUMN",
    "FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN",
    "FRS_IMD_DECILE_COLUMN",
    "FRS_SPINE_TABLES",
    "FRS_UC_CARER_ELEMENT_COLUMN",
    "FRS_UC_HOUSING_ELEMENT_COLUMN",
    "OUTPUT_COLUMNS",
    "REGION_MAP",
    "TIME_PERIOD",
    "UC_CAPITAL_UNAVAILABLE",
    "WEEKS_IN_YEAR",
    "UKFRSSpineStageTransform",
    "FRS_TABLE_ROLE",
    "artifact_by_table",
    "UK_FRS_DERIVED_COLUMNS",
    "DerivedFRSColumn",
    "ctpaid_from_whynoct",
    "frs_tab_artifacts",
    "harmonise_frs_tab",
    "mint_vintage_ids",
    "benefits_by_recipient",
    "build_uk_frs_spine_frame",
    "frs_care_recipients",
    "frs_claimant_or_partner",
    "frs_lcwra_proxy",
    "map_codes",
    "normalize_ids",
    "number",
    "positive",
    "raw_number",
    "read_pinned_tab",
    "reject_nan",
    "sum_to_entity",
    "uk_frs_spine_seed_frame",
]

FRS_SPINE_TABLES = (
    "accounts",
    "adult",
    "benefits",
    "benunit",
    "care",
    "child",
    "chldcare",
    "extchild",
    "househol",
    "job",
    "maint",
    "mortgage",
    "oddjob",
    "penprov",
    "pension",
)

#: Weekly FRS amounts annualise at 52 weeks a year (María's ruling of
#: 2026-10-23, uk-data#531). policyengine-uk reads an annual amount back to a
#: weekly or monthly one at policyengine-core's 52 weeks before a weekly or
#: monthly rule tests it (Housing Benefit, Council Tax Reduction, Pension
#: Credit, the non-dependant deductions, the hours tests), so at 365.25 / 7 a
#: weekly amount would read 0.34% above itself there, as a full-rate State
#: Pension read above the full rate before María's ruling of 2026-10-20 made it
#: the first amount at 52. LCFS spending keeps 365.25 / 7
#: (``lcfs_consumption``) and NTS trips 52.14 (``nts_bus_travel``): no weekly
#: rule reads them back. The figure is ``weekly_annualisation``'s, which the
#: rent stage reads too (microcosm#1815).
TIME_PERIOD = "2024"
#: The artifact role of a pinned raw FRS tab in a stage declaration.
FRS_TABLE_ROLE = "frs_table"

# Raw TOTCAPB4 blanks, nonnumeric values, and negative codes mean that the
# benefit-unit capital observation is unavailable. They map to this engine
# sentinel; observed zero remains a valid capital value.
UC_CAPITAL_UNAVAILABLE = -1.0

# FRS GVTREGNO uses skip-3 coding: code 3 (the retired Merseyside code) is
# absent from the domain, so the real codes are [1, 2, 4..13] with
# 12 = Scotland and 13 = Northern Ireland — matching the incumbent's
# ``[1, 2] + range(4, 15)`` categorical and its ``SCOTLAND_GVTREGNO = 12``
# water-charge branch below. Verified on the 2023-24 tabs: zero code-3
# households, 1,844 code-13 (Northern Ireland) households. A contiguous
# 1-12 map shifts every label from Yorkshire up by one region and drops
# Northern Ireland to UNKNOWN (#692 review). The SPI tape's GORCODE is a
# different coding with its own history — do not import lessons across.
REGION_MAP = {
    1: "NORTH_EAST",
    2: "NORTH_WEST",
    4: "YORKSHIRE",
    5: "EAST_MIDLANDS",
    6: "WEST_MIDLANDS",
    7: "EAST_OF_ENGLAND",
    8: "LONDON",
    9: "SOUTH_EAST",
    10: "SOUTH_WEST",
    11: "WALES",
    12: "SCOTLAND",
    13: "NORTHERN_IRELAND",
}

TENURE_MAP = {
    1: "RENT_FROM_COUNCIL",
    2: "RENT_FROM_HA",
    3: "RENT_PRIVATELY",
    4: "RENT_PRIVATELY",
    5: "OWNED_OUTRIGHT",
    6: "OWNED_WITH_MORTGAGE",
}

ACCOMMODATION_MAP = {
    1: "HOUSE_DETACHED",
    2: "HOUSE_SEMI_DETACHED",
    3: "HOUSE_TERRACED",
    4: "FLAT",
    5: "CONVERTED_HOUSE",
    6: "MOBILE",
    7: "OTHER",
}

#: FRS ``ctband`` codes 1-9 are the engine's bands A-I in order; any other
#: code takes the placeholder band (``frs_council_tax_band``).
COUNCIL_TAX_BAND_MAP = {
    code: band for code, band in enumerate(UK_COUNCIL_TAX_BANDS, start=1)
}

#: The two household carriers the clone-first spine's area assignment
#: conditions on (microcosm#931): each household's IMD decile within its own
#: nation, and whether its council_tax_band is a band the FRS gives it that
#: its region uses. The root writes them typed (an int64 decile, 0 where none
#: is observed, since the root refuses NaN; a bool flag); neither is an engine
#: input. The decile leaves at the release boundary
#: (``national_frame.UK_RELEASE_EXPORT_DROPPED_COLUMNS``); the flag stays in
#: the release, where the household land overlay reads it, and the area home
#: values use it to distinguish observed FRS bands from placeholders. SPI
#: rows use the housing shell's draw and export a false flag (microcosm#1521).
#: Both stay out of every receipt and of the spine sidecar's nonzero shares. The area
#: draw reads both here; the conditioned supports carry each area's decile in
#: a code column of their own (``atomic_area_support.IMD_DECILE_COLUMN``).
#: The two names live in ``frs_area_draw_columns``, which holds nothing else.
FRS_AREA_CONDITIONING_COLUMNS = (
    FRS_IMD_DECILE_COLUMN,
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
)
#: Each nation's FRS household IMD decile variable (HOUSEHOL IMDE, IMDW, IMDS
#: and IMDN), by the nation names of ``council_tax_constants``: the
#: deprivation tenth of the address within that nation's own index, 1 the
#: most deprived. A household reads its own nation's variable only.
FRS_IMD_DECILE_COLUMN_BY_NATION: Mapping[str, str] = MappingProxyType(
    {
        "ENGLAND": "imde",
        "WALES": "imdw",
        "SCOTLAND": "imds",
        "NORTHERN_IRELAND": "imdn",
    }
)
#: The decile codes; anything else, a blank included, is no observed decile.
FRS_IMD_DECILES = tuple(range(1, 11))

MARITAL_MAP = {
    1: "MARRIED",
    2: "SINGLE",
    3: "SINGLE",
    4: "WIDOWED",
    5: "SEPARATED",
    6: "DIVORCED",
}

# FRS BENEFITS codes summed into each reported amount. Scotland's Adult
# Disability Payment (117 daily living, 118 mobility) mirrors PIP's components
# and rates, and Child Disability Payment (121 care, 122 mobility) mirrors DLA's,
# so each lands in the column of the benefit it replaces (FRS 2024-25 variable
# listing, UKDS SN 9563; uk-data#500, microcosm#1095). Codes 69 and 70 are
# benefit recoveries, not income, and stay unmapped.
BENEFIT_CODES = {
    "child_benefit": (3,),
    "income_support": (19,),
    "housing_benefit": (94,),
    "attendance_allowance": (12,),
    "dla_sc": (1, 121),
    "dla_m": (2, 122),
    "iidb": (15,),
    "carers_allowance": (13,),
    "sda": (10,),
    "afcs": (8,),
    "ssmg": (22,),
    "pension_credit": (4,),
    "child_tax_credit": (91,),
    "working_tax_credit": (90,),
    "state_pension": (5,),
    "winter_fuel_allowance": (62,),
    "incapacity_benefit": (17,),
    "universal_credit": (95,),
    "pip_m": (97, 118),
    "pip_dl": (96, 117),
}

#: The disability benefits that move to the household member they are received
#: for (A3a of the November event-data plan's PR3, microcosm#1095). The FRS
#: records a benefit received for someone else on the receiving adult's
#: BENEFITS row, with WHOREC1 to WHOREC5 naming the person it is for: 1 to 14 a
#: household member's person number, 97 someone outside the household, negative
#: values missing (FRS 2024-25 BENEFITS dictionary, UKDS SN 9563). Every Child
#: Disability Payment row sits on an adult's row and names the child, while DLA
#: for children sits on the child's own row, so without the move a Scottish
#: child's payment counted as a parent's.
BENEFIT_RECIPIENT_FAMILIES = (
    "attendance_allowance",
    "dla_sc",
    "dla_m",
    "pip_dl",
    "pip_m",
)
BENEFIT_RECIPIENT_CODES = tuple(
    sorted(code for name in BENEFIT_RECIPIENT_FAMILIES for code in BENEFIT_CODES[name])
)
BENEFIT_RECIPIENT_COLUMNS = tuple(f"whorec{number}" for number in range(1, 6))
#: FRS person numbers within a household, and WHOREC's code for someone outside.
FRS_PERSON_NUMBER_RANGE = (1, 14)
FRS_NOT_A_HOUSEHOLD_MEMBER = 97
BENEFIT_RECIPIENT_RULE = (
    "a disability benefit row (Attendance Allowance, DLA and Child Disability "
    "Payment, PIP and Adult Disability Payment) moves to the household members "
    "its WHOREC1 to WHOREC5 name where they name anyone other than the row's "
    "own person; a row naming two or more splits its amount evenly between "
    "them (María's ruling of 2026-11-10); a row naming nobody, only its own "
    "person, someone outside the household (97) or a person number the "
    "household doesn't hold stays where it is; other benefits never move"
)


def benefits_by_recipient(
    benefits: pd.DataFrame, person_ids: Collection[int]
) -> tuple[pd.DataFrame, dict[str, object]]:
    """The BENEFITS rows with each disability benefit on the person it is for.

    ``benefits`` is the normalized table (``household_id`` and ``person_id``
    built as :func:`normalize_ids` builds them); ``person_ids`` are the frame's
    people. :data:`BENEFIT_RECIPIENT_RULE` says which rows move. The evidence
    counts the rows that moved in the receipts' rounded counts and support
    bands, never exactly.
    """

    frame = benefits.reset_index(drop=True)
    columns = [column for column in BENEFIT_RECIPIENT_COLUMNS if column in frame]
    code = _number(frame, "benefit").astype("int64").to_numpy()
    candidates = np.flatnonzero(np.isin(code, BENEFIT_RECIPIENT_CODES))
    moved: list[int] = []
    split: list[int] = []
    naming_outside = 0
    naming_unheld = 0
    pieces: list[pd.DataFrame] = []
    if columns and len(candidates):
        held = {int(person_id) for person_id in person_ids}
        named = (
            frame.loc[candidates, columns]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )
        household = _number(frame, "household_id").astype("int64").to_numpy()
        own = _number(frame, "person_id").astype("int64").to_numpy()
        amount = _number(frame, "benamt").to_numpy()
        low, high = FRS_PERSON_NUMBER_RANGE
        for position, row in enumerate(candidates):
            numbers = named[position][np.isfinite(named[position])]
            naming_outside += int((numbers == FRS_NOT_A_HOUSEHOLD_MEMBER).any())
            members = numbers[(numbers >= low) & (numbers <= high)].astype(np.int64)
            ids = list(dict.fromkeys((household[row] * 1000 + members).tolist()))
            recipients = [person_id for person_id in ids if person_id in held]
            naming_unheld += int(len(recipients) < len(ids))
            if not recipients or recipients == [int(own[row])]:
                continue
            piece = frame.loc[[row] * len(recipients)].copy()
            piece["person_id"] = np.asarray(recipients, dtype=np.int64)
            piece["benamt"] = amount[row] / len(recipients)
            pieces.append(piece)
            (moved if len(recipients) == 1 else split).append(int(row))
    changed = sorted(moved + split)
    result = frame
    if pieces:
        result = pd.concat([frame.drop(index=changed), *pieces], ignore_index=True)
    households = (
        _number(frame, "household_id").to_numpy()[changed] if changed else np.array([])
    )
    evidence: dict[str, object] = {
        "rule": BENEFIT_RECIPIENT_RULE,
        "codes": list(BENEFIT_RECIPIENT_CODES),
        # Record counts are rounded, never exact (UKDS CD137 cl. 8).
        "rows_moved": rounded_count(len(moved)),
        "rows_split": rounded_count(len(split)),
        "households": support_band(len(set(households.tolist()))),
        "by_code": {
            str(benefit): rounded_count(int((code[changed] == benefit).sum()))
            for benefit in BENEFIT_RECIPIENT_CODES
        },
        "rows_naming_someone_outside": rounded_count(naming_outside),
        "rows_naming_a_person_number_not_held": rounded_count(naming_unheld),
    }
    return result, evidence


# FRS adult HOURTOT: total hours of care provided per week, a banded derived
# variable (FRS derived-variable specification). Each code maps to the lower
# edge of its band in weekly hours; the engine's care_hours input is weekly
# hours, and its only consumer today tests the 35-hour Carer's Allowance line,
# which the codes 5, 6, 7 and 10 (35-49, 50-99, 100 or more, varies at 35 or
# more) reach and the codes 1-4, 8 and 9 do not (#882).
FRS_CARE_HOURS_BY_BAND = {
    0: 0.0,  # no care provided
    1: 0.0,  # 0-4 hours
    2: 5.0,  # 5-9 hours
    3: 10.0,  # 10-19 hours
    4: 20.0,  # 20-34 hours
    5: 35.0,  # 35-49 hours
    6: 50.0,  # 50-99 hours
    7: 100.0,  # 100 hours or more
    8: 0.0,  # varies, under 20 hours
    9: 20.0,  # varies, 20-34 hours
    10: 35.0,  # varies, 35 hours or more
}
#: FRS adult bands, coded as HOURTOT is, for the care a person gives inside
#: the household: HOURAB to adults and HOURCB to children of their own benefit
#: unit, HOURAH to adults and HOURCH to children of another benefit unit in the
#: household. HOURRE, HOURFR, HOUROT and HOURCL are the bands for relatives,
#: friends, others and a voluntary organisation's clients outside it.
FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMNS = ("hourab", "hourah", "hourcb", "hourch")
#: The weekly hours of a person's largest in-household care band (lower band
#: edge), which carers_allowance_take_up reads to find carers of a severely
#: disabled household member (microcosm#1418). It is no engine input and
#: leaves at the release boundary.
FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN = "frs_care_hours_in_household"
#: The FRS care tab holds one row per household and person helped. NEEDPER is
#: the person helped: 1 to 14 a household member's person number, 15 to 22
#: someone outside the household (a parent, another parent, a child, a spouse,
#: another relative, a friend or neighbour, a voluntary organisation's client,
#: or another). WHOLOO01 to WHOLOO14 (1 yes) mark which household members help
#: them, and HOUR01 to HOUR14 give each helper's weekly band, coded as HOURTOT
#: is (FRS 2024-25 CARE dictionary, UKDS SN 9563).
FRS_CARE_HELPER_NUMBERS = tuple(range(1, 15))
FRS_CARE_OUTSIDE_NEEDPER = tuple(range(15, 23))
#: Each person's care recipients at Carer's Allowance's line as a bitmask: bit
#: n for household member n whom the person gives at least
#: FRS_CARE_LINE_HOURS a week, bit FRS_CARE_OUTSIDE_BIT for anyone outside the
#: household given that, and bit FRS_CARE_HELPER_BIT for every person the care
#: tab lists as helping someone; 0 for a person who helps nobody in the care
#: tab. The line is per person cared for: the Social Security (Invalid Care
#: Allowance) Regulations 1976 reg. 4(1) need 35 hours a week caring for that
#: severely disabled person, and reg. 4(1A) counts care for two or more people
#: only where one of them gets 35 hours, considered without reference to any
#: other (Vahid's review of microcosm#1583, Should 1; María's decision of
#: 2026-11-12). UC Regs 2013 reg. 30(1)(a) reads the same conditions into the
#: carer element, and SSI 2023/302 reg. 5(2) into Carer Support Payment.
#: frs_disability reads it to write cares_for_severely_disabled_person (A3 of
#: the November event-data plan's PR3, microcosm#1095). It is no engine input
#: and leaves at the release.
FRS_CARE_RECIPIENTS_COLUMN = "frs_care_recipients"
FRS_CARE_HELPER_BIT = 0
FRS_CARE_OUTSIDE_BIT = 15
#: Carer's Allowance's 35 hours a week, the lower edge of HOURTOT's code 5
#: (35-49 hours): the bands that reach it are codes 5, 6, 7 and 10, so the
#: line is exact at the care tab's bands. frs_disability refuses an engine
#: minimum other than this one, which would need the bands read again.
FRS_CARE_LINE_HOURS = 35.0
#: DWP's limited capability for work status on a benefit unit's linked
#: Universal Credit claim: BENEFITS.UCLCW on the UC row, "Limited Capability
#: for Work Status (Admin UC)", coded 0 None, 1 LCFW Group and 2 LCFWRA Group
#: in SN 9563's UKDA data dictionary and value labels, and blank where the
#: claim has no linked record, as UCSTART is. The FRS keeps one UC row per
#: claim, couples included, so the status is the claim's: it rides on the UC
#: row's person, and every other person carries NOT_LINKED. The
#: uc_limited_capability stage reads it (microcosm#1095, Y1); it is no engine
#: input and leaves at the release boundary.
FRS_UC_LCW_STATUS_COLUMN = "frs_uc_lcw_status"
FRS_UC_LCW_STATUS_CODES = {0: "NONE", 1: "LCW", 2: "LCWRA"}
FRS_UC_LCW_NOT_LINKED = "NOT_LINKED"
#: Whether a long-standing illness or disability limits a person's day-to-day
#: activities: ADULT.CONDIT, "Whether condition limits day to day activities",
#: coded 1 "Yes, activities reduced a lot", 2 "Yes, activities reduced a
#: little" and 3 "Not at all" in SN 9563's variable listing, and asked exactly
#: where ADULT.HEALTH1, "Whether has a long standing illness", is 1. An adult
#: whose HEALTH1 is 2 carries NO_CONDITION, and a child, whom the child tab
#: asks neither, NOT_ASKED. The uc_limited_capability stage reads it for the
#: cells of its imputation (PolicyEngine/microcosm#1663); it is no engine
#: input and leaves at the release boundary.
FRS_CONDITION_LIMITS_COLUMN = "frs_condition_limits_activities"
FRS_CONDITION_LIMITS_CODES = {1: "A_LOT", 2: "A_LITTLE", 3: "NOT_AT_ALL"}
FRS_CONDITION_NONE = "NO_CONDITION"
FRS_CONDITION_NOT_ASKED = "NOT_ASKED"
#: The FRS vintages whose tape leaves CONDIT blank for a few adults with a
#: long-standing illness, who read as NOT_ASKED (microcosm#1765, María's
#: ruling of 1 December 2026). Every other vintage refuses such a blank.
FRS_BLANK_CONDIT_NOT_ASKED_VINTAGES = frozenset({"2023_24"})

#: How recent a benefit unit's linked Universal Credit claim is: the completed
#: calendar months from DWP's claim start (BENEFITS.UCSTART on the claim's UC
#: row) to the interview (HOUSEHOL.INTDATE), as the start-up period counts
#: them, or -1 where the unit has no linked claim start (no UC row, or UCSTART
#: blank). The uc_new_claimant_draw stage orders the new-claimant health
#: element draw by it (microcosm#1095); it is no engine input and leaves at
#: the release boundary.
FRS_UC_CLAIM_MONTHS_COLUMN = "frs_uc_claim_months"
FRS_UC_CLAIM_MONTHS_NOT_LINKED = -1.0
#: DWP's carer element on a benefit unit's linked Universal Credit claim:
#: BENEFITS.UCCAREEL on the UC row, "Weekly Carer Element Amount (Admin UC)"
#: in SN 9563's UKDA data dictionary, which gives it no value labels. The
#: 2024-25 end user licence file codes it 0 or 1 on every linked claim, read
#: here as whether the claim's award holds a carer element (NONE or CARER)
#: on a claim with a linked record, UCSTART present; any other claim is
#: NOT_LINKED, whatever the column holds.
#: Like the limited capability status it is the claim's, on the UC row's
#: person, every other person carrying NOT_LINKED. frs_disability reads it
#: only to check the carer link against DWP's record (A3 (f) of the November
#: event-data plan's PR3, microcosm#1095, María's choices of 2026-11-10); it
#: is no engine input and leaves at the release boundary.
FRS_UC_CARER_ELEMENT_COLUMN = "frs_uc_carer_element"
FRS_UC_CARER_ELEMENT_CODES = {0: "NONE", 1: "CARER"}
#: DWP's housing costs element on a benefit unit's linked Universal Credit
#: claim: BENEFITS.UCHOUSEL on the UC row, "Weekly Housing Element Amount
#: (Admin UC)" in SN 9563's variable listing, the element in DWP's award
#: statement for the assessment period that contains the interview (DWP,
#: Family Resources Survey transformation: integrating administrative data
#: for benefits, section 4.3.2). It is read only where the claim has a linked
#: record (UCSTART present), as the carer element is, and gives whether the
#: statement carries the element: PAID where the amount is positive, NONE
#: where it is zero. Any other claim is NOT_LINKED, whatever the column
#: holds. It is the claim's, on the UC row's person, every other person
#: carrying NOT_LINKED. The uc_housing_costs_claim stage reads it (B1 of
#: microcosm#1710); it is no engine input and leaves at the release boundary.
FRS_UC_HOUSING_ELEMENT_COLUMN = "frs_uc_housing_element_status"
FRS_UC_HOUSING_ELEMENT_CODES = {0: "NONE", 1: "PAID"}
#: B3 of the November event-data plan's PR3 (microcosm#1095; María's ruling of
#: 2026-11-11): DWP pays the Universal Credit carer element only for caring at
#: least 35 hours a week for a severely disabled person, so a linked claim whose
#: award DWP records with the element has a carer in its benefit unit whatever
#: the survey's care answers say. Where no claimant or partner of that unit
#: reports 35 or more care hours or Carer's Allowance, the claimant or partner
#: who reports more care hours takes the lower edge of the first band at that
#: line (HOURTOT code 5, 35-49 hours), the UC row's person on a tie (Vahid's
#: review of microcosm#1583, Should 2; María's decision of 2026-11-12). On a
#: claim DWP also records with the LCWRA element, a carer with LCWRA gets only
#: that element (UC Regs 2013 reg. 29(4)), so DWP's record says the carer isn't
#: the claimant who holds it: a claimant or partner whom Y1's proxy
#: (is_disabled_for_benefits, which uc_limited_capability keeps on such a claim)
#: flags is passed over while another isn't. frs_disability then holds the
#: unit's carers at the line caring for a severely disabled person. Claims with
#: no linked record keep the survey's answers.
FRS_DWP_CARER_CARE_HOURS = 35.0
FRS_DWP_CARER_RULE = (
    "on a linked Universal Credit claim whose award DWP records with a carer "
    "element (frs_uc_carer_element CARER), where no claimant or partner of the "
    "benefit unit reports 35 or more care hours (HOURTOT) or Carer's Allowance, "
    "the claimant or partner who reports more care hours takes 35 care hours, "
    "the lower edge of HOURTOT's first band at the line, the UC row's person on "
    "a tie; on a claim DWP records with LCWRA (frs_uc_lcw_status), one whom the "
    "LCWRA proxy (is_disabled_for_benefits: any reported disability benefit or "
    "ESA) flags is passed over while another isn't; other claims and people "
    "keep the survey's answers"
)

# FRS adult RENTPROF (question RentProf): whether the rent from other property
# in ROYYR1 is a profit (1) or a loss (2). ROYYR1 itself is always positive.
FRS_RENTPROF_LOSS = 2

#: The six owned-company inputs the root stage sets from the FRS job tab
#: (microcosm#1095); see frs_owner_manager_inputs.
OWNER_MANAGER_COLUMNS = (
    "stands_as_sole_owner_or_partner_of_company",
    "is_engaged_in_owned_company_trade",
    "owned_company_is_main_employment",
    "owned_company_carries_on_trade",
    "owned_company_carries_on_property_business",
    "owned_company_income_share",
)

#: FRS PENSION.PENTYPE codes of an annuity not bought with pension funds (4)
#: and a trust or covenant (5), the ADULT ANYPEN4 and ANYPEN5 sources. Their
#: payments stay in private_pension_income, where policyengine-uk's means
#: tests, household income and tax read them: trust and covenant payments
#: are generally non-savings income (ITA 2007 s. 18), and the FRS records the
#: whole annuity payment, of which only the income element is savings income
#: (ITTOIA 2005 s. 717). SPI Table 3.7 counts both as other income (note 6),
#: so the part they make of private_pension_income is stored apart, in
#: ANNUITY_AND_TRUST_INCOME_COLUMN, a calibration-only descriptor that the
#: Table 3.7 other-income measure adds (microcosm#1428 review, finding 1). The
#: descriptor's name lives in annuity_trust_column, which holds nothing else,
#: so the dense measures and the national problem, which read it, key on it
#: without keying on this module (microcosm#931, ruled 9 Nov (late)).
FRS_ANNUITY_AND_TRUST_PENSION_TYPES = (4, 5)
#: Each person's company car from the FRS job tab, the four carriers the
#: company_cars stage reads to set policyengine-uk's company car inputs
#: (PolicyEngine/uk-autumn-budget-dashboard-2026#316); see
#: frs_company_car_carriers. They are no engine inputs and leave at the
#: release boundary.
FRS_COMPANY_CAR_CARRIER_COLUMNS = (
    "frs_company_car_price_band",
    "frs_company_car_fuel_code",
    "frs_company_car_private_fuel",
    "frs_company_car_contribution",
)

OUTPUT_COLUMNS = (
    "person_id",
    "person_benunit_id",
    "person_household_id",
    "age",
    "gender",
    UK_BIRTH_MONTH_COLUMN,
    "marital_status",
    "hours_worked",
    "care_hours",
    FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN,
    FRS_CARE_RECIPIENTS_COLUMN,
    "is_household_head",
    "is_benunit_head",
    "is_parent",
    "is_blind",
    "is_uc_claimant",
    "is_claimant_or_partner",
    "is_hbai_dependent_child",
    "uc_is_in_startup_period",
    FRS_UC_LCW_STATUS_COLUMN,
    FRS_CONDITION_LIMITS_COLUMN,
    FRS_UC_CARER_ELEMENT_COLUMN,
    FRS_UC_HOUSING_ELEMENT_COLUMN,
    "uc_is_in_gainful_self_employment",
    "rent_paid_as_boarder",
    "rent_paid_as_lodger",
    "employment_income",
    "self_employment_income",
    "trading_loss",
    "loss_relief",
    "ni_class_4_losses_brought_forward",
    "private_pension_income",
    ANNUITY_AND_TRUST_INCOME_COLUMN,
    "individual_savings_account_interest_income",
    "savings_interest_income",
    "dividend_income",
    "other_investment_income",
    *OWNER_MANAGER_COLUMNS,
    "property_income",
    "reports_rent_from_other_property",
    "maintenance_income",
    "spousal_maintenance_income",
    "miscellaneous_income",
    "private_transfer_income",
    "lump_sum_income",
    "student_loan_repayments",
    "statutory_sick_pay",
    "statutory_maternity_pay",
    "statutory_paternity_pay",
    "student_loans",
    "access_fund",
    "education_grants",
    "healthy_start_vouchers",
    "free_school_breakfasts",
    "free_school_fruit_veg",
    "free_school_meals",
    "council_tax_benefit_reported",
    "maintenance_expenses",
    "childcare_expenses",
    "personal_pension_contributions",
    "employee_pension_contributions",
    "pension_contributions_via_salary_sacrifice",
    "salary_sacrifice_reported",
    "salary_sacrifice_asked",
    "frs_bonus_amount",
    *FRS_COMPANY_CAR_CARRIER_COLUMNS,
    "child_benefit_reported",
    "income_support_reported",
    "housing_benefit_reported",
    "attendance_allowance_reported",
    "dla_sc_reported",
    "dla_m_reported",
    "iidb_reported",
    "carers_allowance_reported",
    "would_claim_carers_allowance",
    "sda_reported",
    "afcs_reported",
    "ssmg_reported",
    "pension_credit_reported",
    "child_tax_credit_reported",
    "working_tax_credit_reported",
    "state_pension_reported",
    "winter_fuel_allowance_reported",
    "incapacity_benefit_reported",
    "universal_credit_reported",
    "pip_m_reported",
    "pip_dl_reported",
    "jsa_contrib_reported",
    "jsa_income_reported",
    "esa_contrib_reported",
    "esa_income_reported",
    "esa_includes_support_component",
    "bsp_reported",
    "war_widows_pension_reported",
    "widowed_parents_allowance_reported",
    "benunit_id",
    "frs_benunit_capital",
    FRS_UC_CLAIM_MONTHS_COLUMN,
    "is_married",
    "dependent_children",
    "liable_for_share_of_household_rent",
    "household_id",
    "region",
    FRS_IMD_DECILE_COLUMN,
    "tenure_type",
    "accommodation_type",
    "num_bedrooms",
    "council_tax_reported",
    "council_tax_band",
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
    "council_tax_rebate",
    "council_tax_single_adult_raw",
    "water_and_sewerage_charges",
    "domestic_rates",
    "rent",
    "subrent",
    "mortgage_interest_repayment",
    "mortgage_capital_repayment",
    "structural_insurance_payments",
    "housing_service_charges",
    "external_child_payments",
)


class UKFRSSpineStageTransform:
    """Whole-stage callable for the root FRS spine ingest."""

    def __init__(
        self,
        raw_dir: str | Path,
        *,
        stage: SourceStageSpec,
        vintage: str | None = None,
        survey_year: int | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.stage = stage
        self.vintage = vintage
        self.survey_year = survey_year
        self._sentinel_mapped_rows: int | None = None
        self._access_fund: dict[str, object] | None = None
        self._net_pay: dict[str, object] | None = None
        self._benefit_recipients: dict[str, object] | None = None
        self._care_recipients: dict[str, object] | None = None
        self._dwp_carer_hours: dict[str, object] | None = None

    def __call__(self, frame: Frame) -> Frame:
        evidence: dict[str, object] = {}
        result = build_uk_frs_spine_frame(
            self.raw_dir,
            stage=self.stage,
            evidence=evidence,
            vintage=self.vintage,
            survey_year=self.survey_year,
        )
        capital = result.table("benunit")["frs_benunit_capital"]
        self._sentinel_mapped_rows = int((capital == UC_CAPITAL_UNAVAILABLE).sum())
        self._access_fund = dict(evidence["access_fund"])
        self._net_pay = dict(evidence["net_pay_contributions"])
        self._benefit_recipients = dict(evidence["benefit_recipients"])
        self._care_recipients = dict(evidence["care_recipients"])
        self._dwp_carer_hours = dict(evidence["dwp_carer_hours"])
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        """Report how loudly the capital availability rule and the
        access-fund repair fired."""

        if (
            self._sentinel_mapped_rows is None
            or self._access_fund is None
            or self._net_pay is None
            or self._benefit_recipients is None
            or self._care_recipients is None
            or self._dwp_carer_hours is None
        ):
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                "stage": "frs_spine",
                "frs_benunit_capital": {
                    "unavailable_sentinel": UC_CAPITAL_UNAVAILABLE,
                    "mapped_rows": self._sentinel_mapped_rows,
                },
                "access_fund": dict(self._access_fund),
                "net_pay_contributions": dict(self._net_pay),
                "benefit_recipients": dict(self._benefit_recipients),
                "care_recipients": dict(self._care_recipients),
                "dwp_carer_hours": dict(self._dwp_carer_hours),
            }
        }


def uk_frs_spine_seed_frame() -> Frame:
    """A minimal valid Frame for the root stage; the stage ignores its rows."""

    person = pd.DataFrame(
        {
            "person_id": [1],
            "person_benunit_id": [1],
            "person_household_id": [1],
        }
    )
    benunit = pd.DataFrame({"benunit_id": [1]})
    household = pd.DataFrame({"household_id": [1], "household_weight": [1.0]})
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=TIME_PERIOD,
        weight_kind=WeightKind.DESIGN,
    )


def build_uk_frs_spine_frame(
    raw_dir: str | Path,
    *,
    stage: SourceStageSpec,
    evidence: dict[str, object] | None = None,
    vintage: str | None = None,
    survey_year: int | None = None,
) -> Frame:
    """Build the direct raw FRS spine Frame from pinned local tab files.

    ``evidence``, when given, receives the access-fund repair's record under
    ``"access_fund"`` (see :func:`access_fund_annual`). ``vintage`` names
    the FRS vintage whose tabs ``raw_dir`` holds (:func:`frs_tab_artifacts`),
    and ``survey_year`` the year whose rates its amounts are matched to (the
    anchor's by default; microcosm#1765).
    """

    raw_root = Path(raw_dir)
    artifacts = _artifact_by_table(stage, vintage=vintage)
    tables = {
        table: _read_pinned_tab(
            raw_root / str(artifacts[table]["locator"]), artifacts[table]
        )
        for table in FRS_SPINE_TABLES
    }
    normalized = {name: _normalize_ids(table) for name, table in tables.items()}
    frame = _assemble_frame(
        normalized, evidence=evidence, survey_year=survey_year, vintage=vintage
    )
    validate_uk_national_frame(frame)
    _require_raw_ids_below_copy_fields(frame)
    return frame


def _require_raw_ids_below_copy_fields(frame: Frame) -> None:
    """Refuse raw ids that reach the first copy-id field (microcosm#931).

    Every copy layer adds its ordinal times a declared radix to its copies'
    ids, the lowest radix being the reserved ``vintage`` field's, so a raw
    id (person_id is sernum x 1000 + p) must sit below it.
    """

    person = frame.table("person")
    for entity, column in (
        ("person", "person_id"),
        ("person", "person_household_id"),
        ("person", "person_benunit_id"),
        ("benunit", "benunit_id"),
        ("household", "household_id"),
    ):
        table = person if entity == "person" else frame.table(entity)
        copy_id_table.require_below(
            table[column], "vintage", what=f"raw FRS {column} values"
        )


def frs_tab_artifacts(
    stage: SourceStageSpec,
    *,
    tables: Collection[str],
    vintage: str | None = None,
) -> dict[str, Mapping[str, Any]]:
    """The stage's pinned FRS tabs of one vintage, by table (microcosm#1765).

    A stage declares its FRS tabs (role ``frs_table``) once per pinned
    vintage. ``vintage`` names the one to read; with none, the stage must
    declare a single vintage (a fixture's synthetic tabs, say), so no caller
    reads a vintage it did not choose. Each of ``tables`` must be declared
    exactly once for that vintage, and no other table. Refusals name stages,
    tables and vintages only.
    """

    name = getattr(stage, "stage", "the stage")
    # A tab artifact without a role is an FRS tab, as every reader took one
    # before roles were read.
    frs = [
        artifact
        for artifact in stage.artifacts
        if artifact.get("table") is not None
        and artifact.get("role", FRS_TABLE_ROLE) == FRS_TABLE_ROLE
    ]
    if vintage is None:
        declared = sorted({str(artifact.get("vintage")) for artifact in frs})
        if len(declared) > 1:
            raise ValueError(
                f"Stage {name!r} declares FRS tabs of {len(declared)} "
                f"vintages {declared}; name the vintage to read."
            )
        vintage = declared[0] if declared else "None"
    by_table: dict[str, Mapping[str, Any]] = {}
    for artifact in frs:
        if str(artifact.get("vintage")) != vintage:
            continue
        table = str(artifact.get("table"))
        if table in by_table:
            raise ValueError(
                f"Stage {name!r} declares the {vintage} FRS tab {table!r} twice."
            )
        by_table[table] = artifact
    missing = sorted(set(tables) - set(by_table))
    if missing:
        raise ValueError(f"Stage {name!r} declares no {vintage} FRS tab for {missing}.")
    unknown = sorted(set(by_table) - set(tables))
    if unknown:
        raise ValueError(
            f"Stage {name!r} declares unknown {vintage} FRS tab(s) {unknown}."
        )
    return by_table


def _artifact_by_table(
    stage: SourceStageSpec, *, vintage: str | None = None
) -> dict[str, Mapping[str, Any]]:
    return frs_tab_artifacts(stage, tables=FRS_SPINE_TABLES, vintage=vintage)


@dataclass(frozen=True)
class DerivedFRSColumn:
    """A raw column the anchor vintage's tab carries and an older vintage's
    lacks, derived from that vintage's own columns (microcosm#1765).

    ``derive(table)`` returns the column, row-aligned, from the numeric tab;
    ``sources`` are the columns it reads.
    """

    column: str
    sources: tuple[str, ...]
    derive: Callable[[pd.DataFrame], pd.Series]


#: CTPAID's answers (FRS 2024-25, "Does anyone living here pay Council Tax?"):
#: yes, and no because the household does not have to.
_CTPAID_YES = 1.0
_CTPAID_NO_NOT_LIABLE = 3.0
_CTREB_YES = 1
_NORTHERN_IRELAND_GVTREGNO = 13


def ctpaid_from_whynoct(table: pd.DataFrame) -> pd.Series:
    """CTPAID for a vintage that predates the question (microcosm#1765).

    María's ruling of 1 December 2026: derive it from WHYNOCT, "Reason for
    paying no Council Tax", which the FRS asks exactly when no council tax is
    paid and no reduction is received. A household that gives a reason pays
    none: CTPAID 3, the "no" that involves no rebate. A household that gives
    none pays: CTPAID 1. Where a reduction is reported (CTREB 1) CTPAID is
    left blank, since the council tax stage never reads it there and a
    recipient may or may not pay part of its bill; so it is in Northern
    Ireland, which the question skips, as 2024-25 leaves it. On 2024-25,
    which has both, the rule gives CTPAID's own "pays" for about 98% of the
    non-recipient households with a zero bill, the only ones whose bill it
    decides.
    """

    whynoct = pd.to_numeric(table["whynoct"], errors="coerce")
    ctreb = pd.to_numeric(table["ctreb"], errors="coerce")
    gvtregno = pd.to_numeric(table["gvtregno"], errors="coerce")
    derived = np.where(whynoct.notna(), _CTPAID_NO_NOT_LIABLE, _CTPAID_YES)
    not_asked = (ctreb == _CTREB_YES) | (gvtregno == _NORTHERN_IRELAND_GVTREGNO)
    return pd.Series(np.where(not_asked.to_numpy(), np.nan, derived), index=table.index)


#: The raw columns each older FRS vintage's tabs lack and derive, by vintage
#: and table (microcosm#1765). The anchor's tabs are read as they are.
UK_FRS_DERIVED_COLUMNS: Mapping[str, Mapping[str, tuple[DerivedFRSColumn, ...]]] = (
    MappingProxyType(
        {
            vintage: MappingProxyType(
                {
                    "househol": (
                        DerivedFRSColumn(
                            "ctpaid",
                            ("whynoct", "ctreb", "gvtregno"),
                            ctpaid_from_whynoct,
                        ),
                    )
                }
            )
            for vintage in ("2022_23", "2023_24")
        }
    )
)


def _derived_columns(
    artifact: Mapping[str, Any], table: str
) -> tuple[DerivedFRSColumn, ...]:
    vintage = artifact.get("vintage")
    by_table = UK_FRS_DERIVED_COLUMNS.get(str(vintage), {})
    return tuple(by_table.get(table, ()))


def harmonise_frs_tab(
    table: pd.DataFrame, derived: tuple[DerivedFRSColumn, ...]
) -> pd.DataFrame:
    """``table`` with each declared derived column added at its end.

    A derived column the raw tab already carries is refused: the declaration
    says its vintage lacks it. Refusals name columns only.
    """

    if not derived:
        return table
    harmonised = table.copy()
    for rule in derived:
        if rule.column in harmonised.columns:
            raise ValueError(
                f"The FRS tab already carries {rule.column!r}, which its vintage "
                "is declared to derive (microcosm#1765)."
            )
        missing = sorted(set(rule.sources) - set(harmonised.columns))
        if missing:
            raise ValueError(
                f"Deriving {rule.column!r} needs the tab's columns {missing}."
            )
        harmonised[rule.column] = rule.derive(harmonised).to_numpy()
    return harmonised


def _read_pinned_tab(
    path: Path,
    artifact: Mapping[str, Any],
    *,
    columns: Collection[str] | None = None,
) -> pd.DataFrame:
    """Read a size- and sha256-pinned tab with lower-cased column names.

    The tab's path is resolved first, so a linked tab reads as the file it
    links to, and that file is checked against the pins either way
    (``pinned_inputs.verify_pinned_file``). ``columns`` (matched
    case-insensitively) reads only those columns, a block of rows at a time
    (``pinned_inputs.read_pinned_columns``), for wide or long tabs where a
    full read costs gigabytes (the WAS round-8 person tab has 4,079 columns,
    the NTS trip tab 1 GB); every one must be present once. The columns read
    as text are converted afterwards as a whole read's are
    (:func:`_numeric_columns`).
    """

    if not path.exists():
        raise FileNotFoundError(f"FRS spine tab is missing: {path}.")
    resolved = Path(path).resolve()
    # The table, not the file name: an older vintage's administrative-data
    # tabs are named job_v2.tab and benefits_v2.tab (microcosm#1765).
    table = str(artifact.get("table") or path.stem)
    derived = _derived_columns(artifact, table)
    derived_names = {rule.column for rule in derived}
    if columns is None:
        verify_pinned_file(resolved, artifact)
        raw = pd.read_csv(resolved, sep="\t")
        raw.columns = raw.columns.str.lower()
        converted = raw.apply(pd.to_numeric, errors="coerce")
    else:
        requested = {str(column).lower() for column in columns}
        # A selective read derives only the derived columns it asks for, and
        # reads each through its sources (microcosm#1765).
        derived = tuple(rule for rule in derived if rule.column in requested)
        wanted = (requested - derived_names) | {
            source for rule in derived for source in rule.sources
        }
        raw = read_pinned_columns(resolved, artifact, sorted(wanted))
        raw.columns = raw.columns.str.lower()
        converted = _numeric_columns(raw)
    if table == "job" and "salsac" in raw.columns:
        converted["salsac_raw"] = raw["salsac"].astype(str)
    # UCSTART is a month/day/year date, which numeric conversion would blank.
    if table == "benefits" and "ucstart" in raw.columns:
        converted["ucstart_raw"] = raw["ucstart"].astype("string")
    return harmonise_frs_tab(converted, derived)


#: Integer text of 16 or more digits. ``pd.to_numeric`` converts some such
#: text to a different float than pandas' typed read of the file gives (from
#: 17 digits on), so a column holding any is converted by that typed read.
_LONG_INTEGER_TEXT = r"^\s*[+-]?\d{16,}\s*$"

#: Characters that make a value need quotes when it is written as one field:
#: a tab or line break would end the field, and a quote would start one.
_TEXT_NEEDING_QUOTES = r'[\t\r\n"]'


def _typed_read_of_text(values: pd.Series) -> pd.Series:
    """``values`` converted as pandas' typed read of the file converts them.

    The column's text is read again, one value per row, by the same parser
    with the same type rules (``low_memory=False``, as the old selective read
    used), then converted to numbers with ``errors="coerce"``. A missing value
    is an empty row. A value holding a tab, a line break or a quote is written
    in quotes, with its quotes doubled, so the parser reads the same text as
    in the file: ``"\t5"`` still reads as 5.
    """

    text = values.astype(object).where(values.notna(), "")
    needs_quotes = values.fillna("").str.contains(_TEXT_NEEDING_QUOTES)
    if needs_quotes.any():
        text[needs_quotes] = text[needs_quotes].map(
            lambda value: '"' + value.replace('"', '""') + '"'
        )
    parsed = pd.read_csv(
        io.StringIO("\n".join(text.tolist()) + "\n"),
        header=None,
        names=["value"],
        sep="\t",
        skip_blank_lines=False,
        low_memory=False,
    )["value"]
    parsed.index = values.index
    return pd.to_numeric(parsed, errors="coerce")


def _numeric_columns(text: pd.DataFrame) -> pd.DataFrame:
    """Columns read as text, converted as a typed read of the tab converts them.

    The typed read is pandas' read of the tab in one pass
    (``low_memory=False``, as the old selective read used): it types each
    column, then converts it to numbers with ``errors="coerce"``. A column whose present values are all true or
    false text, in any capitals, is read as bool there, and stays bool when
    no value is missing; with one missing it holds 1.0, 0.0 and NaN. Text
    with spaces around it is not true or false text. Every other column's
    text converts as pandas' own parse would: numbers to numbers, any other
    text (a field of spaces, a date) to NaN. A column holding integer text of
    16 or more digits goes through that typed read (``_typed_read_of_text``),
    so each value gets the same float as there. A tab with no rows gives
    empty object columns there, which the conversion leaves as they are.
    """

    converted = {}
    for name in text.columns:
        values = text[name]
        if not len(values):
            converted[name] = values.astype(object)
            continue
        present = values.notna()
        lowered = values.str.lower()
        truth_values = lowered[present]
        if len(truth_values) and truth_values.isin(("true", "false")).all():
            is_true = (lowered == "true").fillna(False).to_numpy(dtype=bool)
            converted[name] = (
                pd.Series(is_true, index=values.index)
                if present.all()
                else pd.Series(
                    np.where(present.to_numpy(), is_true.astype(np.float64), np.nan),
                    index=values.index,
                )
            )
        elif len(truth_values) and values[present].str.match(_LONG_INTEGER_TEXT).any():
            converted[name] = _typed_read_of_text(values)
        else:
            converted[name] = pd.to_numeric(values, errors="coerce")
    return pd.DataFrame(converted, index=text.index)


def mint_vintage_ids(table: pd.DataFrame, vintage_ordinal: int) -> pd.DataFrame:
    """A normalised raw FRS table with its ids minted at ``vintage_ordinal``.

    A pooled FRS year's ids are its raw ids plus its ordinal in the copy-id
    table's ``vintage`` field (microcosm#1765), so a stage that joins a year's
    tab to the pooled frame mints the tab's ids first. Ordinal 0, the anchor
    year, returns the table unchanged.
    """

    if vintage_ordinal == 0:
        return table
    minted = table.copy()
    for column in ("household_id", "benunit_id", "person_id"):
        if column in minted.columns:
            minted[column] = copy_id_table.mint(
                minted[column].to_numpy(dtype=np.int64), "vintage", vintage_ordinal
            )
    return minted


def _normalize_ids(table: pd.DataFrame) -> pd.DataFrame:
    frame = table.copy()
    if "sernum" in frame.columns:
        frame = frame.rename(columns={"sernum": "household_id"})
    if "benunit" in frame.columns:
        frame = frame.rename(columns={"benunit": "benunit_id"})
        frame["benunit_id"] = (
            _number(frame, "household_id") * 100 + _number(frame, "benunit_id")
        ).astype("int64")
    if "person" in frame.columns:
        frame = frame.rename(columns={"person": "person_id"})
        frame["person_id"] = (
            _number(frame, "household_id") * 1000 + _number(frame, "person_id")
        ).astype("int64")
    return frame


def _assemble_frame(
    frs: Mapping[str, pd.DataFrame],
    *,
    evidence: dict[str, object] | None = None,
    survey_year: int | None = None,
    vintage: str | None = None,
) -> Frame:
    person = (
        pd.concat([frs["adult"], frs["child"]], ignore_index=True, sort=False)
        .fillna(0)
        .sort_values(["household_id", "person_id"])
        .reset_index(drop=True)
    )
    adult_ids = set(frs["adult"]["person_id"].astype("int64"))
    benunit_raw = frs["benunit"].sort_values("benunit_id").reset_index(drop=True)
    household_raw = frs["househol"].set_index("household_id").sort_index()
    household_ids = np.sort(person["household_id"].unique())
    household = household_raw.loc[household_ids]

    pe_person = pd.DataFrame(
        {
            "person_id": person["person_id"].astype("int64"),
            "person_benunit_id": person["benunit_id"].astype("int64"),
            "person_household_id": person["household_id"].astype("int64"),
        }
    )
    pe_benunit = pd.DataFrame({"benunit_id": benunit_raw["benunit_id"].astype("int64")})
    pe_benunit["frs_benunit_capital"] = _frs_benunit_capital(benunit_raw)
    pe_household = pd.DataFrame(
        {"household_id": household_ids.astype("int64")},
        index=household.index,
    )
    pe_household["household_weight"] = _raw_number(household, "gross4").to_numpy()

    age = _number(person, "age80") + _number(person, "age")
    # The graph declares person.age int64 from the root (#845); the raw
    # AGE80/AGE columns are integer codes, and blanks coerce to 0 above, so
    # a non-integral value here is a vintage defect rather than data.
    if not np.array_equal(age.to_numpy(), np.floor(age.to_numpy())):
        raise ValueError("FRS age80/age columns must be integral to build person.age.")
    pe_person["age"] = age.astype("int64")
    pe_person["gender"] = np.where(_number(person, "sex") == 1, "MALE", "FEMALE")
    # The months since each person's last birthday, stored once here so the
    # engine reads the same date of birth at every later stage, in the solve
    # and in the release: left unset, it spreads them by the weights and the
    # identifiers each file carries (uk_runtime.birth_month, microcosm#1095).
    pe_person[UK_BIRTH_MONTH_COLUMN] = uk_months_since_last_birthday(
        age=pe_person["age"].to_numpy(),
        is_male=pe_person["gender"].to_numpy() == "MALE",
        person_ids=pe_person["person_id"].to_numpy(),
        weights=person["household_id"]
        .map(_raw_number(household, "gross4"))
        .fillna(0.0)
        .to_numpy(dtype=np.float64),
    )
    pe_person["marital_status"] = _map_codes(person, "marital", MARITAL_MAP, "SINGLE")
    pe_person["hours_worked"] = _positive(person, "tothours") * WEEKS_IN_YEAR
    pe_person["care_hours"] = frs_care_hours(person)
    pe_person[FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN] = frs_in_household_care_hours(person)
    care_recipients, care_evidence = frs_care_recipients(frs["care"], person)
    pe_person[FRS_CARE_RECIPIENTS_COLUMN] = care_recipients.to_numpy(dtype=np.int64)
    if evidence is not None:
        evidence["care_recipients"] = care_evidence
    pe_person["is_household_head"] = _number(person, "hrpid") == 1
    pe_person["is_benunit_head"] = _number(person, "uperson") == 1
    dependent_children = _dependent_children(benunit_raw, frs["child"])
    dependent_by_benunit = pd.Series(
        dependent_children.to_numpy(), index=benunit_raw["benunit_id"]
    )
    pe_person["is_parent"] = pe_person["person_id"].isin(adult_ids) & pe_person[
        "person_benunit_id"
    ].map(dependent_by_benunit).fillna(0).gt(0)
    # Registered blind or severely sight impaired with the local authority
    # (SPCREG1, asked on the adult and child tabs alike). Registration follows
    # the consultant ophthalmologist's certificate the engine's is_blind
    # names; partial-sight registration (SPCREG2) does not meet that test
    # (uk-data#523).
    pe_person["is_blind"] = _number(person, "spcreg1") == FRS_REGISTERED_YES

    # A dependent child's pay is CHILD.CHEARNS, DWP's derived income from
    # employment on the child tab (a spare-time job's pay plus any employment
    # training amount), as ADULT.INEARNS is an adult's; HBAI's BUEARNS sums
    # the two (FRS 2024-25 derived variables). Without it every dependent aged
    # 16 to 19 in full-time non-advanced education read as unpaid, and PAYE
    # RTI's young employees could never count them (Vahid's review of
    # PolicyEngine/microcosm#1663, María's call of 2026-11-18).
    # policyengine-uk counts a child's pay only where the household's income
    # does: UC and the legacy means tests read the claimant's and partner's
    # alone, and the employer's secondary rate is nil under 21.
    if "chearns" not in frs["child"].columns:
        raise KeyError(
            "FRS child.tab has no CHEARNS: a dependent child's pay would read as none."
        )
    is_adult_record = pe_person["person_id"].isin(adult_ids).to_numpy()
    pe_person["employment_income"] = (
        np.where(
            is_adult_record,
            _positive(person, "inearns"),
            _positive(person, "chearns"),
        )
        * WEEKS_IN_YEAR
    )
    # SEINCAM2 is the self-employment income the respondent gives, a loss as a
    # negative amount. policyengine-uk takes profits in self_employment_income,
    # never below zero, and the year's losses in trading_loss as a positive
    # amount (pe-uk#2085, from 2.131.0), so the amount splits by its sign
    # (uk-data#528).
    self_employment = _number(person, "seincam2") * WEEKS_IN_YEAR
    pe_person["self_employment_income"] = np.maximum(self_employment, 0)
    pe_person["trading_loss"] = np.maximum(-self_employment, 0)
    # The FRS records no losses of earlier years; the SPI channel moves the
    # tape's into both inputs (microcosm#1095).
    pe_person["loss_relief"] = 0.0
    pe_person["ni_class_4_losses_brought_forward"] = 0.0
    pe_person[ANNUITY_AND_TRUST_INCOME_COLUMN] = _add_private_pension(
        pe_person, person, frs["pension"]
    )
    _add_accounts(pe_person, person, frs["accounts"])
    owner_managers = frs_owner_manager_inputs(person, frs["job"])
    for column in OWNER_MANAGER_COLUMNS:
        pe_person[column] = owner_managers[column].to_numpy()
    pe_person[FRS_BONUS_CARRIER_COLUMN] = frs_annual_bonuses(person, frs["job"])
    company_cars = frs_company_car_carriers(person, frs["job"])
    for column in FRS_COMPANY_CAR_CARRIER_COLUMNS:
        pe_person[column] = company_cars[column].to_numpy()
    _add_person_income(pe_person, person, household, frs["oddjob"], evidence=evidence)
    recipient_benefits, recipient_evidence = benefits_by_recipient(
        frs["benefits"], person["person_id"]
    )
    if evidence is not None:
        evidence["benefit_recipients"] = recipient_evidence
    _add_benefits(pe_person, person, recipient_benefits, survey_year=survey_year)
    # The engine pays Carer's Allowance on hours or receipt; a dataset keeps it
    # on reported receipt so that care_hours qualifies carers for the UC carer
    # element without paying the allowance to every carer (#882).
    pe_person["would_claim_carers_allowance"] = (
        pe_person["carers_allowance_reported"] > 0
    )
    _add_person_expenses(pe_person, person, frs, evidence=evidence)

    pe_benunit["is_married"] = _number(benunit_raw, "famtypb2").isin([5, 7])
    pe_benunit["dependent_children"] = dependent_children
    # Preserve the FRS claimant/partner roles as a country-model input. Age
    # does not promote a dependent child to a partner, and legal marriage
    # alone does not establish that a partner lives in this benefit unit.
    # Adult-table membership is checked first and directly: the dependant-count
    # rule below reads DEPCHLDB, so it lets a unit with no adult record through
    # wherever DEPCHLDB is 0 beside child records.
    adult_record = frs_claimant_or_partner(
        pe_person["person_id"], pe_person["person_benunit_id"], list(adult_ids)
    )
    pe_person["is_uc_claimant"] = frs_uc_claimant_mask(pe_person, pe_benunit)
    # policyengine-uk derives is_uc_claimant from is_claimant_or_partner
    # (2.107.0 on), so the two supplied roles must name the same people. The
    # refusal counts the two ways they part, never naming a record: a
    # DEPCHLDB other than the unit's child records, or a child record at
    # UPERSON 1, which is_benunit_head reads as a second head.
    disagree = int((pe_person["is_uc_claimant"].to_numpy() != adult_record).sum())
    if disagree:
        child_records = (
            pd.Series(~adult_record).groupby(pe_person["person_benunit_id"]).sum()
        )
        miscounted = int(
            (
                child_records.reindex(pe_benunit["benunit_id"]).fillna(0).to_numpy()
                != pe_benunit["dependent_children"].to_numpy()
            ).sum()
        )
        child_heads = int(
            (pe_person["is_benunit_head"].to_numpy() & ~adult_record).sum()
        )
        raise ValueError(
            "FRS adult-table membership and the UC claimant rule (head, adult "
            "with dependants, or member of a unit without them) disagree for "
            f"{disagree} person(s): is_claimant_or_partner and is_uc_claimant "
            f"must be the same roles. {miscounted} benefit unit(s) have a "
            "DEPCHLDB other than their child-record count, and "
            f"{child_heads} child record(s) are at UPERSON 1."
        )
    pe_benunit["liable_for_share_of_household_rent"] = (
        frs_liable_for_share_of_household_rent(
            benunit_raw, person, household, frs["benefits"]
        )
    )
    boarder_rent, lodger_rent = frs_rent_paid_to_householder(person)
    pe_person["rent_paid_as_boarder"] = boarder_rent
    pe_person["rent_paid_as_lodger"] = lodger_rent
    # policyengine-uk's person types (pe-uk#1896). Every FRS person is on the
    # adult table or the child table: the adult table holds each benefit
    # unit's head and any partner (uk-data#524), the child table its HBAI
    # dependent children (uk-data#486). Supplying both stops the engine
    # inferring them from ages. ``adult_record`` above refused any benefit
    # unit without one or two adult records.
    pe_person["is_claimant_or_partner"] = adult_record
    pe_person["is_hbai_dependent_child"] = ~adult_record
    pe_person["uc_is_in_startup_period"] = frs_uc_start_up_period(
        person,
        pe_person,
        pe_benunit,
        household,
        job=frs["job"],
        benefits=frs["benefits"],
    )
    pe_benunit[FRS_UC_CLAIM_MONTHS_COLUMN] = frs_uc_claim_months(
        frs["benefits"], pe_benunit, household
    )
    pe_person[FRS_UC_LCW_STATUS_COLUMN] = frs_uc_lcw_status(frs["benefits"], pe_person)
    pe_person[FRS_CONDITION_LIMITS_COLUMN] = frs_condition_limits_activities(
        person,
        adult_record,
        blank_reads_not_asked=vintage in FRS_BLANK_CONDIT_NOT_ASKED_VINTAGES,
    )
    pe_person[FRS_UC_CARER_ELEMENT_COLUMN] = frs_uc_carer_element(
        frs["benefits"], pe_person
    )
    pe_person[FRS_UC_HOUSING_ELEMENT_COLUMN] = frs_uc_housing_element_status(
        frs["benefits"], pe_person
    )
    # Every column the LCWRA proxy reads is here after _add_benefits: strict,
    # so a renamed one is refused rather than read as no benefit.
    pe_person["care_hours"], dwp_carer_evidence = frs_dwp_carer_care_hours(
        pe_person, strict=True
    )
    if evidence is not None:
        evidence["dwp_carer_hours"] = dwp_carer_evidence
    pe_person["uc_is_in_gainful_self_employment"] = uc_gainful_self_employment(
        _number(person, "empstati").isin(FRS_SELF_EMPLOYED_EMPSTATI).to_numpy(),
        pe_person["self_employment_income"],
        pe_person["employment_income"],
    )

    _add_household_columns(pe_household, household, frs, vintage=vintage)

    _reject_nan(pe_person, "person")
    _reject_nan(pe_benunit, "benunit")
    _reject_nan(pe_household, "household")
    return uk_national_frame(
        person=pe_person,
        benunit=pe_benunit,
        household=pe_household,
        time_period=TIME_PERIOD,
        weight_kind=WeightKind.DESIGN,
    )


def _add_private_pension(
    pe_person: pd.DataFrame, person: pd.DataFrame, pension: pd.DataFrame
) -> pd.Series:
    """Write private pension income; return its annuity and trust part.

    Each row's gross weekly amount is the payment, any tax paid at source and
    any deductions taken out. Every row is private pension income; the rows
    of FRS_ANNUITY_AND_TRUST_PENSION_TYPES are also returned, annual, by
    person, as the descriptor of that part.
    """

    penpay = _number(pension, "penpay")
    ptamt = _number(pension, "ptamt")
    poamt = _number(pension, "poamt")
    gross = (
        penpay * (penpay > 0)
        + ptamt * ((_number(pension, "ptinc") == 2) & (ptamt > 0))
        + poamt
        * (
            ((_number(pension, "poinc") == 2) | (_number(pension, "penoth") == 1))
            & (poamt > 0)
        )
    )
    if len(pension) and "pentype" not in pension.columns:
        raise ValueError(
            "FRS PENSION tab needs PENTYPE to tell annuity and trust payments "
            "from pensions."
        )
    annuity_or_trust = _number(pension, "pentype").isin(
        FRS_ANNUITY_AND_TRUST_PENSION_TYPES
    )
    person_ids = pension.get("person_id", pd.Series(dtype="float64"))
    pe_person["private_pension_income"] = (
        _sum_to_entity(gross, person_ids, person["person_id"]) * WEEKS_IN_YEAR
    )
    return (
        _sum_to_entity(gross * annuity_or_trust, person_ids, person["person_id"])
        * WEEKS_IN_YEAR
    )


#: FRS ACCOUNTS.ACCOUNT codes (FRS 2024-25 variable listing, SN 9563) by the
#: input their weekly interest (ACCINT) lands in (microcosm#1418). ISA (21)
#: interest is tax-free and stored apart from non-ISA interest, in
#: individual_savings_account_interest_income (microcosm#1360).
FRS_ISA_ACCOUNT = 21
#: ISA interest under the producer's additive ISA income contract
#: (microcosm#1360); policyengine-uk's tax_free_savings_income adds it.
ISA_INTEREST_COLUMN = "individual_savings_account_interest_income"
#: Deposit interest, savings_interest_income: current (1), NS&I Direct Saver
#: (2), NS&I investment (3), savings and investment (5), National Savings
#: capital (10), Pensioners Guaranteed (13), income (16) and deposit (17)
#: bonds, First Option (18), fixed-rate, guaranteed income and guaranteed
#: growth (25) and guaranteed equity (26) bonds, basic (27) and credit union
#: (28) accounts. SPI has counted all interest paid gross or net, NS&I's
#: taxable products included, as interest from banks and building societies
#: since 2016-17 (Table 3.7 note 4), so the NS&I products sit here, not in
#: other income (microcosm#1428; PR A routed them to other income). On FRS
#: 2024-25 codes 16, 25 and 26 record no interest, and 10, 13, 17 and 18 do
#: not occur.
FRS_DEPOSIT_INTEREST_ACCOUNTS = (1, 2, 3, 5, 10, 13, 16, 17, 18, 25, 26, 27, 28)
#: Other interest, other_investment_income, which policyengine-uk taxes as
#: savings income beside deposit interest (taxable_savings_interest_income):
#: gilts (6, booked as dividends before microcosm#1418), the interest on
#: securities SPI counts as other income (Table 3.7 note 6). The tax-free
#: products stay out: National Savings certificates (11, 12), SAYE (14),
#: Premium Bonds (15), the Yearly Plan (19) and friendly society investments
#: (31). Of the codes no list maps, only a share club (24) records interest on
#: FRS 2024-25: the club's returns are on shares, so they are out of scope as
#: interest; profit sharing (22), company share option plans (23), an
#: endowment policy not linked (29) and informal assets (32) record none.
FRS_OTHER_INTEREST_ACCOUNTS = (6,)
#: Dividends: unit and investment trusts (7) and stocks, shares and bonds (8).
FRS_DIVIDEND_ACCOUNTS = (7, 8)


def _add_accounts(
    pe_person: pd.DataFrame, person: pd.DataFrame, accounts: pd.DataFrame
) -> None:
    account = _number(accounts, "account")
    accint = _number(accounts, "accint")
    acctax = _number(accounts, "acctax")
    invtax = _number(accounts, "invtax")
    person_id = accounts.get("person_id", pd.Series(dtype="float64"))
    inverted_basic_rate = 1.25

    def annual(codes: tuple[int, ...], after_tax: object) -> pd.Series:
        # Interest reported after tax (ACCTAX or INVTAX 1) is grossed up at
        # the basic rate.
        return (
            _sum_to_entity(
                (accint * np.where(after_tax, inverted_basic_rate, 1))
                * account.isin(codes),
                person_id,
                person["person_id"],
            )
            * WEEKS_IN_YEAR
        )

    tax_free = annual((FRS_ISA_ACCOUNT,), False)
    taxable = annual(FRS_DEPOSIT_INTEREST_ACCOUNTS, acctax == 1)
    # A savings product answers ACCTAX and a gilt INVTAX.
    other = annual(FRS_OTHER_INTEREST_ACCOUNTS, (acctax == 1) | (invtax == 1))
    dividends = annual(FRS_DIVIDEND_ACCOUNTS, invtax == 1)
    isa_interest = np.maximum(0, tax_free)
    pe_person[ISA_INTEREST_COLUMN] = isa_interest
    # Non-ISA interest is gross interest less the ISA part, as policyengine-uk
    # normalises the legacy gross layout, so base-year amounts match it exactly.
    pe_person["savings_interest_income"] = (
        np.maximum(0, taxable + tax_free) - isa_interest
    )
    pe_person["dividend_income"] = np.maximum(0, dividends)
    pe_person["other_investment_income"] = np.maximum(0, other)


#: FRS job-table answers that make a person like a sole owner or partner of a
#: company, which Universal Credit treats as self-employed (UC Regs 2013 reg
#: 77, policyengine-uk's owned-company inputs from pe-uk#1965): a director
#: (DIRECTOR 1, or NATURE 1 "Director") who owns at least half of the company
#: (DIRPERC 1 "100%", 2 "More than 50% but not 100%", 3 "50%"; María's
#: ruling of 2026-10-16, microcosm#1095).
OWNER_MANAGER_DIRPERC_CODES = (1, 2, 3)
#: JOBTYPE 1, the first (main) job.
FRS_MAIN_JOB_JOBTYPE = 1
#: SIC 2007 division 68, real estate activities. ADULT.SIC codes the main job
#: only, so it says whether an owned company held as the main job carries on
#: a property business or a trade; another job's company carries on neither
#: on this release, which leaves the engine's company-owner rules off for it.
PROPERTY_BUSINESS_SIC_DIVISION = 68
OWNER_MANAGER_JOB_COLUMNS = ("director", "nature", "dirperc", "jobtype", "dividend")
#: The JOB tab's bonus fields (FRS 2024-25): the amount of each of up to six
#: occasional bonuses received in the last 12 months (BONAMT1-6, the sum
#: received, not weekly), whether it was given before or after tax (BONTAX1-6:
#: 1 before, 2 after) and the weekly tax the FRS imputes on a bonus given
#: after tax (BONTXAM1-6, a weekly variable).
FRS_BONUS_JOB_COLUMNS = tuple(
    f"{stem}{index}"
    for index in range(1, 7)
    for stem in ("bonamt", "bontax", "bontxam")
)
#: Each adult's gross occasional bonuses over the last 12 months, the carrier
#: salary_sacrifice's bonus conversion reads (microcosm#1340). It is no engine
#: input and leaves at the release boundary. The FRS's earnings hold the
#: bonuses a respondent received (the FRS 2024-25 derived-variable notes, SN
#: 9563: UGRSPAY's final adjustments add them), but a sacrificed bonus is never
#: received, so it is in neither; the conversion reads a received bonus as a
#: sign of a bonus-paying job and its size, and adds the sacrifice beside pay
#: (María's ruling of 2026-10-24).
FRS_BONUS_CARRIER_COLUMN = "frs_bonus_amount"
FRS_BONUS_AFTER_TAX = 2


def frs_annual_bonuses(person: pd.DataFrame, job: pd.DataFrame) -> np.ndarray:
    """Each adult's gross bonuses over the last 12 months, over all their jobs.

    A bonus given after tax adds back the tax the FRS imputes on it, a weekly
    amount, over the year. A tab without the bonus fields refuses, rather
    than set nobody's.
    """

    missing = [column for column in FRS_BONUS_JOB_COLUMNS if column not in job]
    if missing:
        raise KeyError(
            f"The FRS job tab has no {missing} column(s), so bonuses cannot be set."
        )
    gross = pd.Series(0.0, index=job.index)
    for index in range(1, 7):
        amount = np.maximum(_number(job, f"bonamt{index}"), 0)
        after_tax = _number(job, f"bontax{index}") == FRS_BONUS_AFTER_TAX
        tax = np.maximum(_number(job, f"bontxam{index}"), 0) * WEEKS_IN_YEAR
        gross = gross + amount + tax.where(after_tax, 0.0)
    return np.asarray(
        _sum_to_entity(gross, job["person_id"], person["person_id"]), dtype=float
    )


def frs_owner_manager_inputs(person: pd.DataFrame, job: pd.DataFrame) -> pd.DataFrame:
    """Six of policyengine-uk's eleven owned-company inputs, from the job tab.

    A director owning at least half of a company stands as its sole owner or
    partner and works in it. The company is their main employment when the job
    is their first. Its income share is the dividends the job records (DIVIDEND,
    the last 12 months, after tax): the engine reads the company's profit,
    which the FRS does not ask, and the dividends paid out of it are its part
    the survey sees. The stocks and the intermediaries inputs keep the engine's
    defaults.
    """

    missing = [column for column in OWNER_MANAGER_JOB_COLUMNS if column not in job]
    if missing:
        raise KeyError(
            f"The FRS job tab has no {missing} column(s), so owner-managers "
            "cannot be set."
        )
    if "sic" not in person:
        raise KeyError("The FRS adult tab has no SIC column.")
    job_person = job["person_id"]
    director = (_number(job, "director") == 1) | (_number(job, "nature") == 1)
    owner = director & _number(job, "dirperc").isin(OWNER_MANAGER_DIRPERC_CODES)
    main = owner & (_number(job, "jobtype") == FRS_MAIN_JOB_JOBTYPE)
    persons = person["person_id"]
    stands = _sum_to_entity(owner.astype(float), job_person, persons) > 0
    main_employment = _sum_to_entity(main.astype(float), job_person, persons) > 0
    property_division = (
        _number(person, "sic").to_numpy() == PROPERTY_BUSINESS_SIC_DIVISION
    )
    return pd.DataFrame(
        {
            "stands_as_sole_owner_or_partner_of_company": stands,
            "is_engaged_in_owned_company_trade": stands,
            "owned_company_is_main_employment": main_employment,
            "owned_company_carries_on_trade": main_employment & ~property_division,
            "owned_company_carries_on_property_business": (
                main_employment & property_division
            ),
            "owned_company_income_share": _sum_to_entity(
                np.maximum(_number(job, "dividend"), 0) * owner,
                job_person,
                persons,
            ),
        },
        index=person.index,
    )


#: The JOB tab's company car answers (FRS 2024-25, SN 9563). EXPBEN01 and
#: EXPBEN03 (1 yes) record a company car and fuel for private use from the
#: present employer in the last 12 months. CARVAL is the respondent's estimate
#: of the car's list price when new, in bands; FUELTYP its fuel; CARCON (1
#: yes) whether the employee contributed to its purchase cost, and CARAMT the
#: contribution, one total to date: a lump sum, or the salary deductions so
#: far. JOBTYPE orders a person's jobs, the main job (1) first.
FRS_COMPANY_CAR_JOB_COLUMNS = (
    "expben01",
    "expben03",
    "carval",
    "fueltyp",
    "carcon",
    "caramt",
    "jobtype",
)
#: CARVAL's list price bands: 1 up to GBP 10,000, 2 GBP 10,001 to 13,000, 3 to
#: 16,000, 4 to 19,000, 5 to 22,000, 6 to 25,000, 7 to 30,000, 8 to 40,000
#: and 9 GBP 40,001 and over, each as (above, up to) in GBP of the price when
#: new; the top band is open. Its code 10, "Don't know", is also the carrier's
#: code for a car whose band is unanswered.
FRS_COMPANY_CAR_PRICE_BAND_BOUNDS: Mapping[int, tuple[float, float | None]] = (
    MappingProxyType(
        {
            1: (0.0, 10_000.0),
            2: (10_000.0, 13_000.0),
            3: (13_000.0, 16_000.0),
            4: (16_000.0, 19_000.0),
            5: (19_000.0, 22_000.0),
            6: (22_000.0, 25_000.0),
            7: (25_000.0, 30_000.0),
            8: (30_000.0, 40_000.0),
            9: (40_000.0, None),
        }
    )
)
FRS_COMPANY_CAR_PRICE_BANDS = tuple(FRS_COMPANY_CAR_PRICE_BAND_BOUNDS)
FRS_COMPANY_CAR_PRICE_BAND_OPEN = FRS_COMPANY_CAR_PRICE_BANDS[-1]
FRS_COMPANY_CAR_PRICE_BAND_UNKNOWN = 10
#: FUELTYP's fuels: 1 petrol, 2 diesel, 3 hybrid (petrol and electricity), 4
#: electric and 5 other. Its code 6, "Don't know", is also the carrier's code
#: for a car whose fuel is unanswered.
FRS_COMPANY_CAR_FUEL_PETROL = 1
FRS_COMPANY_CAR_FUEL_DIESEL = 2
FRS_COMPANY_CAR_FUEL_HYBRID = 3
FRS_COMPANY_CAR_FUEL_ELECTRIC = 4
FRS_COMPANY_CAR_FUEL_OTHER = 5
FRS_COMPANY_CAR_FUEL_CODES = (
    FRS_COMPANY_CAR_FUEL_PETROL,
    FRS_COMPANY_CAR_FUEL_DIESEL,
    FRS_COMPANY_CAR_FUEL_HYBRID,
    FRS_COMPANY_CAR_FUEL_ELECTRIC,
    FRS_COMPANY_CAR_FUEL_OTHER,
)
FRS_COMPANY_CAR_FUEL_UNKNOWN = 6


def frs_company_car_carriers(person: pd.DataFrame, job: pd.DataFrame) -> pd.DataFrame:
    """Each person's company car, from the job tab, as four carriers.

    EXPBEN, one of the FRS's Employee Pay Details questions, asked of each
    current employee job, records whether the present employer provided a
    company car (EXPBEN01) and fuel for private use (EXPBEN03) in the last 12
    months. A person's company car is the one on their car job with the
    lowest JOBTYPE, the main job (1) first, so a person has at most one, as in
    the engine. Its carriers are its list price band (CARVAL 1 to 9, or 10
    where the band is "Don't know" or unanswered), its fuel (FUELTYP 1 to 5,
    or 6 likewise), whether the job provides fuel for private use, and what
    the person contributed to its purchase cost (CARAMT where CARCON is 1, a
    negative or missing amount as 0). CARAMT is one total to date, so it is
    not annualised. A person without a company car carries 0, 0, false and 0.

    The survey asks CARVAL and CARCON of a company van (EXPBEN02) too, and
    they are taken as the car's; FUELTYP is asked of a car only. The carriers
    are no engine inputs and leave at the release boundary: the company_cars
    stage reads them, and SPI-channel rows inherit their FRS twin's carriers,
    as they do every root column. A tab without these columns refuses, rather
    than set nobody's car.
    """

    missing = [column for column in FRS_COMPANY_CAR_JOB_COLUMNS if column not in job]
    if missing:
        raise KeyError(
            f"The FRS job tab has no {missing} column(s), so company cars cannot "
            "be set."
        )
    car_jobs = pd.DataFrame(
        {
            "person_id": np.asarray(job["person_id"]),
            "jobtype": _number(job, "jobtype").to_numpy(),
            "carval": _number(job, "carval").to_numpy(),
            "fueltyp": _number(job, "fueltyp").to_numpy(),
            "private_fuel": (_number(job, "expben03") == 1).to_numpy(dtype=float),
            "contribution": np.where(
                _number(job, "carcon") == 1, np.maximum(_number(job, "caramt"), 0), 0.0
            ),
        }
    ).loc[(_number(job, "expben01") == 1).to_numpy()]
    # After a stable sort on JOBTYPE, each person's first car job is the one
    # with the lowest JOBTYPE, the tab's order breaking any tie.
    car = (
        car_jobs.sort_values("jobtype", kind="stable")
        .drop_duplicates("person_id")
        .set_index("person_id")
        .reindex(person["person_id"])
    )
    # A person without a company car reindexes to NaN, and carries 0 codes.
    holder = car["jobtype"].notna().to_numpy()
    carval = car["carval"].to_numpy()
    fueltyp = car["fueltyp"].to_numpy()
    price_band = np.select(
        [~holder, np.isin(carval, FRS_COMPANY_CAR_PRICE_BANDS)],
        [0, carval],
        default=FRS_COMPANY_CAR_PRICE_BAND_UNKNOWN,
    ).astype("int64")
    fuel_code = np.select(
        [~holder, np.isin(fueltyp, FRS_COMPANY_CAR_FUEL_CODES)],
        [0, fueltyp],
        default=FRS_COMPANY_CAR_FUEL_UNKNOWN,
    ).astype("int64")
    private_fuel = car["private_fuel"].fillna(0).to_numpy() > 0
    contribution = car["contribution"].fillna(0).to_numpy(dtype="float64")
    return pd.DataFrame(
        {
            "frs_company_car_price_band": price_band,
            "frs_company_car_fuel_code": fuel_code,
            "frs_company_car_private_fuel": private_fuel,
            "frs_company_car_contribution": contribution,
        },
        index=person.index,
    )


def _add_person_income(
    pe_person: pd.DataFrame,
    person: pd.DataFrame,
    household: pd.DataFrame,
    oddjob: pd.DataFrame,
    *,
    evidence: dict[str, object] | None = None,
) -> None:
    pe_person["property_income"] = frs_property_income(person, household)
    pe_person[FRS_LANDLORD_CARRIER_COLUMN] = frs_reports_rent_from_other_property(
        person
    )
    maintenance_to_self = np.maximum(
        np.where(
            _number(person, "mntus1") == 2,
            _number(person, "mntusam1"),
            _number(person, "mntamt1"),
        ),
        0,
    )
    pe_person["maintenance_income"] = (
        maintenance_to_self + _positive(person, "mntamt2").to_numpy()
    ) * WEEKS_IN_YEAR
    # Maintenance a spouse or civil partner, present or former, pays for the
    # adult's own keep, which Universal Credit (UC Regulations 2013 reg.
    # 66(1)(d)), Pension Credit and Housing Benefit count, unlike the child
    # maintenance above (pe-uk#2572; microcosm#1320, María's rulings of
    # 2026-10-22 and 2026-10-23). ALIAMT is alimony or an allowance from a
    # previous partner on the adult's own behalf, at its usual amount ALUAMT
    # where ALIUS says the last was not usual; APAMT is the allowances from a
    # husband or wife who lives away, which the FRS asks only of married
    # adults. A tab without the three refuses, rather than set nobody's.
    # ALIAMT is an approximation (Vahid's review of #1383, item 13): the FRS
    # 2024-25 asks for payments "from a previous partner" (AliMny), so it also
    # holds a former cohabitant's, which pe-uk's spousal_maintenance_income
    # leaves out and Universal Credit and Pension Credit do not count. The
    # survey does not say whether the previous partner was a spouse or civil
    # partner, so those payments count as unearned income here.
    missing_alimony = sorted(
        column for column in ("aliamt", "aluamt", "alius") if column not in person
    )
    if missing_alimony:
        raise KeyError(
            f"The FRS adult tab has no {', '.join(missing_alimony).upper()} "
            "column, so spousal maintenance cannot be set."
        )
    alimony = np.maximum(
        np.where(
            _number(person, "alius") == 2,
            _number(person, "aluamt"),
            _number(person, "aliamt"),
        ),
        0,
    )
    pe_person["spousal_maintenance_income"] = (
        alimony + _positive(person, "apamt").to_numpy()
    ) * WEEKS_IN_YEAR
    # ALLPAY2, "Amount of allowance: organisation", is one amount, so it is
    # miscellaneous income alone and not also a private transfer
    # (microcosm#1320, uk-data#627; María's ruling of 2026-10-20).
    pe_person["miscellaneous_income"] = (
        _odd_job_income(person, oddjob)
        + _sum_positive_fields(
            person, ("allpay2", "royyr2", "royyr3", "royyr4", "chamtern", "chamttst")
        )
    ) * WEEKS_IN_YEAR
    # APAMT is spousal maintenance (above). APDAMT, the household bills a
    # husband or wife who lives away pays directly, goes to third parties, not
    # to the adult, so it stays a private transfer (María's ruling of
    # 2026-10-23).
    pe_person["private_transfer_income"] = (
        _sum_positive_fields(person, ("apdamt", "pareamt", "allpay3", "allpay4"))
        * WEEKS_IN_YEAR
    )
    pe_person["lump_sum_income"] = _number(person, "redamt")
    pe_person["student_loan_repayments"] = _number(person, "slrepamt") * WEEKS_IN_YEAR
    pe_person["statutory_sick_pay"] = _number(person, "sspadj") * WEEKS_IN_YEAR
    pe_person["statutory_maternity_pay"] = _number(person, "smpadj") * WEEKS_IN_YEAR
    # SPPADJ, "SPP amount": the weekly statutory paternity pay an adult gets
    # for their main job (FRS 2024-25 adult table, beside SSPADJ and SMPADJ).
    # A tab without it refuses, rather than set nobody's (uk-data#575).
    # Annualised at 52 weeks, as the other statutory payments are, although
    # SPP lasts at most two weeks: the adults paid at interview stand for
    # everyone paid during the year, so the yearly total is right on average,
    # while each recipient's year carries 52 weeks of it. No bound row reads it
    # directly; it reaches Class 1 NI, the means tests and HBAI income
    # (María's ruling of 2026-10-25, microcosm#1095; for her signature).
    if "sppadj" not in person.columns:
        raise KeyError(
            "The FRS adult tab has no SPPADJ column, so statutory paternity pay "
            "cannot be set."
        )
    pe_person["statutory_paternity_pay"] = _number(person, "sppadj") * WEEKS_IN_YEAR
    pe_person["student_loans"] = _positive(person, "tuborr")
    access_fund_evidence: dict[str, object] = {}
    pe_person["access_fund"] = access_fund_annual(person, evidence=access_fund_evidence)
    if evidence is not None:
        evidence["access_fund"] = access_fund_evidence
    pe_person["education_grants"] = np.maximum(
        _number(person, "grtdir1") + _number(person, "grtdir2"), 0
    )
    # In-kind benefits recorded per person on the FRS tapes. Each is a direct
    # weeklyised amount with no derivation: healthy-start vouchers appear on
    # both the adult and child tapes, the three school ones only on the child
    # tape, so absent columns read as zero for adults through `_number`.
    pe_person["healthy_start_vouchers"] = _positive(person, "heartval") * WEEKS_IN_YEAR
    pe_person["free_school_breakfasts"] = _positive(person, "fsbval") * WEEKS_IN_YEAR
    pe_person["free_school_fruit_veg"] = _positive(person, "fsfvval") * WEEKS_IN_YEAR
    pe_person["free_school_meals"] = _positive(person, "fsmval") * WEEKS_IN_YEAR


#: The internal landlord carrier ``frs_reports_rent_from_other_property`` writes.
FRS_LANDLORD_CARRIER_COLUMN = "reports_rent_from_other_property"


def frs_reports_rent_from_other_property(person: pd.DataFrame) -> np.ndarray:
    """Whether the person reports rent from other property, at a profit or a loss.

    ROYYR1 is entered as a positive amount whether the letting made a profit or
    a loss (RENTPROF 2 marks the loss), so a positive ROYYR1 marks a landlord
    either way. ``property_income`` counts a loss as zero
    (``frs_property_income``), so this internal carrier keeps the landlord
    signal the CGT stages read for loss-making landlords too. It is not an
    engine input and does not leave the release.
    """

    return (_positive(person, "royyr1") > 0).to_numpy(dtype=bool)


def frs_property_income(person: pd.DataFrame, household: pd.DataFrame) -> np.ndarray:
    """Annual property income each person reports in the FRS.

    Two FRS amounts, both weekly in the released data:

    - SUBRENT, the rent the household received from sub-letting. The FRS asks
      every household (SubLet), whatever its tenure, and DWP's derived
      SUBLTAMT and INRINC count it for every tenure, so renting and rent-free
      households count too. It goes to the household reference person.
      ``household`` must be indexed by ``household_id``.
    - ROYYR1, the person's rent before tax from other property, in the UK or
      abroad, after paying for the things on show card K6 (question
      PropRent). The card lists mortgage payments and interest on a loan to
      buy the property alongside repairs, rent, rates, insurance and
      services, so ROYYR1 is also net of finance costs and mortgage capital,
      which a landlord cannot deduct for tax. The questionnaire cannot take a
      negative amount, so a loss is entered as a positive amount and
      RENTPROF = 2 (question RentProf) marks it. A loss counts as zero: the
      engine has no property loss input, and a loss is not set against the
      household's SUBRENT. That matches the general rule for the year: an
      individual's UK property loss is carried forward against future profits
      of the same property business (ITA 2007 ss. 118-119). Sideways relief
      against general income exists only for the part of a loss from capital
      allowances or agricultural expenses (ITA 2007 s. 120), which the FRS
      does not identify.

    Because ROYYR1 nets mortgage capital and interest, it sits below the SPI's
    net income from property (after allowable expenses, before residential
    finance costs) for landlords with a mortgage. Binding the SPI amounts on
    this variable (microcosm#1106) therefore leans on reweighting unless the
    other-property mortgage is added back.

    SUBRENT is used as reported. SUBALLOW records whether it is before (1) or
    after (2) allowable expenses, but the FRS records no sub-letting expense
    amount to take off the before-expenses answers.

    Negative values are FRS missing-value codes (-1 to -9), not amounts, so
    each amount is floored at zero before the two are added.

    CVPAY is not included. It is the rent a boarder or lodger pays the
    householder (question CvPay, "How much rent did [name] pay"), recorded on
    the boarder's or lodger's own adult record, so it is not their income.
    Within the household the payment is a transfer, so household totals are
    unaffected, but the householder's receipt is not credited to anyone: the
    householder's benefit unit understates that income.

    SUBRENT and lodger receipts qualify for Rent a Room relief (ITTOIA 2005
    Part 7 Chapter 1: £7,500 a year, £3,750 if shared) when the letting is of
    furnished accommodation in the householder's only or main residence
    (s. 786). Here SUBRENT is taxable
    ``property_income``, so the engine applies only the £1,000 property
    allowance and overstates tax on it, and lodger receipts are not counted at
    all (above). Routing SUBRENT to policyengine-uk's ``sublet_income`` and the
    lodgers' payments to the householder needs the engine to apply the relief
    first.

    From policyengine-uk 2.173.3 (PolicyEngine/policyengine-uk#1995) Income
    Support, Housing Benefit, Pension Credit and Council Tax Reduction treat
    rent from other property as capital: they no longer count
    ``property_income``, and they count ``sublet_income`` less the £20 weekly
    sub-tenant disregard. Income tax, HBAI income and household net income do
    not read ``sublet_income``. So SUBRENT stays here, where income tax and
    HBAI income count it, and the means tests do not count it until it moves
    to ``sublet_income``. uk-data#508 sets the order:
    first a release with PolicyEngine/policyengine-uk#2002 (the householder's
    rent-a-room relief), then the move with a lock bump (microcosm#1095).
    """

    is_head = (_number(person, "hrpid") == 1).to_numpy(dtype=float)
    subrent = pd.Series(
        _positive(household, "subrent").to_numpy(), index=household.index
    )
    persons_household_subrent = (
        person["household_id"].map(subrent).fillna(0).to_numpy(dtype="float64")
    )
    rent_from_other_property = (
        _positive(person, "royyr1")
        .where(_number(person, "rentprof") != FRS_RENTPROF_LOSS, 0)
        .to_numpy(dtype="float64")
    )
    return (
        is_head * persons_household_subrent + rent_from_other_property
    ) * WEEKS_IN_YEAR


def _odd_job_income(person: pd.DataFrame, oddjob: pd.DataFrame) -> np.ndarray:
    return _sum_to_entity(
        _number(oddjob, "ojamt") * (_number(oddjob, "ojnow") == 1),
        oddjob.get("person_id", pd.Series(dtype="float64")),
        person["person_id"],
    )


#: Bereavement Support Payment's monthly rates, frozen since the payment began
#: on 6 April 2017: the higher rate, with a child, and the standard rate (The
#: Bereavement Support Payment Regulations 2017, SI 2017/410, reg. 3).
BSP_MONTHLY_RATES = (350.0, 100.0)
#: The share of a rate's weekly equivalent within which an FRS code-6 weekly
#: amount is that rate. The equivalents are the monthly rate at 12/52, as a
#: month, quarter or year converts, and at 1/4, as four weeks converts.
BSP_RATE_MATCH_TOLERANCE = 0.01


#: Widowed Parent's Allowance's weekly rate in each FRS survey year (DWP,
#: Benefit and pension rates 2023 to 2024: GBP 126.35 in 2022-23 and GBP
#: 139.10 in 2023-24; 2024 to 2025: GBP 148.40). An award below a year's rate
#: is a reduced one (Vahid's review of #1383, item 12). A pooled FRS year's
#: amounts are matched to its own year's rate (microcosm#1765).
WPA_WEEKLY_RATES: Mapping[int, float] = MappingProxyType(
    {2022: 126.35, 2023: 139.10, 2024: 148.40}
)
#: The rate of the anchor FRS year, 2024-25, which a build that names no
#: survey year reads.
WPA_WEEKLY_RATE = WPA_WEEKLY_RATES[2024]


def wpa_rate_match(weekly: pd.Series, *, survey_year: int | None = None) -> pd.Series:
    """Whether each weekly amount is Widowed Parent's Allowance's rate or below
    it, in ``survey_year`` (the anchor's, 2024-25, by default)."""

    if survey_year is None:
        rate = WPA_WEEKLY_RATE
    elif int(survey_year) in WPA_WEEKLY_RATES:
        rate = WPA_WEEKLY_RATES[int(survey_year)]
    else:
        raise ValueError(
            f"No Widowed Parent's Allowance rate is pinned for FRS survey year "
            f"{survey_year}; pinned years are {sorted(WPA_WEEKLY_RATES)}."
        )
    return weekly <= rate * (1.0 + BSP_RATE_MATCH_TOLERANCE)


def bsp_rate_match(weekly: pd.Series) -> pd.Series:
    """Whether each weekly amount is one of Bereavement Support Payment's rates."""

    equivalents = [
        rate * factor for rate in BSP_MONTHLY_RATES for factor in (12 / 52, 1 / 4)
    ]
    match = pd.Series(False, index=weekly.index)
    for equivalent in equivalents:
        match |= (weekly - equivalent).abs() <= BSP_RATE_MATCH_TOLERANCE * equivalent
    return match


def _add_benefits(
    pe_person: pd.DataFrame,
    person: pd.DataFrame,
    benefits: pd.DataFrame,
    *,
    survey_year: int | None = None,
) -> None:
    benefit = _number(benefits, "benefit")
    var2 = _number(benefits, "var2")
    amount = _number(benefits, "benamt")
    person_id = benefits.get("person_id", pd.Series(dtype="float64"))
    for name, codes in BENEFIT_CODES.items():
        pe_person[f"{name}_reported"] = (
            _sum_to_entity(amount * benefit.isin(codes), person_id, person["person_id"])
            * WEEKS_IN_YEAR
        )
    pe_person["jsa_contrib_reported"] = (
        _sum_to_entity(
            amount * var2.isin((1, 3)) * (benefit == 14),
            person_id,
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )
    pe_person["jsa_income_reported"] = (
        _sum_to_entity(
            amount * var2.isin((2, 4)) * (benefit == 14),
            person_id,
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )
    pe_person["esa_contrib_reported"] = (
        _sum_to_entity(
            amount * var2.isin((1, 3)) * (benefit == 16),
            person_id,
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )
    pe_person["esa_income_reported"] = (
        _sum_to_entity(
            amount * var2.isin((2, 4)) * (benefit == 16),
            person_id,
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )
    pe_person["esa_includes_support_component"] = _esa_includes_support_component(
        benefits, person_id, person["person_id"]
    )
    # FRS code 6 is Bereavement Support Payment with its predecessors. A weekly
    # amount at one of the payment's frozen rates is the payment; one at Widowed
    # Parent's Allowance's 2024-25 rate, or below it as a reduced award, is the
    # allowance, the predecessor still in payment, which policyengine-uk 2.149.0
    # gives its own input (pe-uk#2572; #1222, María's ruling of 2026-10-22).
    # Any other amount, above the allowance's rate and at no rate (a lump sum,
    # a part month or a misreport), stays the payment, which is neither taxed
    # nor means-tested (Vahid's review of #1383, item 12); an allowance with an
    # inherited additional pension above its rate reads as the payment too,
    # which the FRS 2024-25 leaves rare: fewer than ten code-6 amounts sit
    # above the allowance's rate at no rate of the payment (his third review,
    # item 34).
    code_6 = benefit == 6
    wpa = (
        code_6
        & ~bsp_rate_match(amount)
        & wpa_rate_match(amount, survey_year=survey_year)
    )
    bsp = code_6 & ~wpa
    pe_person["bsp_reported"] = (
        _sum_to_entity(amount * bsp, person_id, person["person_id"]) * WEEKS_IN_YEAR
    )
    pe_person["widowed_parents_allowance_reported"] = (
        _sum_to_entity(amount * wpa, person_id, person["person_id"]) * WEEKS_IN_YEAR
    )
    # FRS code 9 is War Widow's or Widower's Pension, which rises with CPI while
    # Bereavement Support Payment's rates are frozen. policyengine-uk 2.135.7
    # gives it its own input (pe-uk#2382), so it leaves bsp_reported (#1222).
    pe_person["war_widows_pension_reported"] = (
        _sum_to_entity(amount * (benefit == 9), person_id, person["person_id"])
        * WEEKS_IN_YEAR
    )
    pe_person["winter_fuel_allowance_reported"] = (
        pe_person["winter_fuel_allowance_reported"] / WEEKS_IN_YEAR
    )
    # The State Pension's weekly amounts, re-summed on their own.
    pe_person["state_pension_reported"] = (
        _sum_to_entity(
            amount * benefit.isin(BENEFIT_CODES["state_pension"]),
            person_id,
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )


def _add_person_expenses(
    pe_person: pd.DataFrame,
    person: pd.DataFrame,
    frs: Mapping[str, pd.DataFrame],
    *,
    evidence: dict[str, object] | None = None,
) -> None:
    household = frs["househol"].set_index("household_id").sort_index()
    ctrebamt = pd.Series(_number(household, "ctrebamt").values, index=household.index)
    pe_person["council_tax_benefit_reported"] = np.maximum(
        (_number(person, "hrpid") == 1).to_numpy(dtype=float)
        * person["household_id"].map(ctrebamt).fillna(0).to_numpy()
        * WEEKS_IN_YEAR,
        0,
    )
    maintenance = frs["maint"]
    pe_person["maintenance_expenses"] = (
        _sum_to_entity(
            np.where(
                _number(maintenance, "mrus") == 2,
                _number(maintenance, "mruamt"),
                _number(maintenance, "mramt"),
            ),
            maintenance.get("person_id", pd.Series(dtype="float64")),
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )
    childcare = frs["chldcare"]
    pe_person["childcare_expenses"] = (
        _sum_to_entity(
            _number(childcare, "chamt")
            * (_number(childcare, "cost") == 1)
            * (_number(childcare, "registrd") == 1),
            childcare.get("person_id", pd.Series(dtype="float64")),
            person["person_id"],
        )
        * WEEKS_IN_YEAR
    )
    penprov = frs["penprov"]
    pension_amount = _number(penprov, "penamt")
    # Personal and stakeholder pension contributions as reported, no longer
    # clipped at the 95th percentile of every PENPROV amount: the clip removed
    # 28% of the reported amount (1.8% of rows) against HMRC's relief-at-source
    # total, which SPI Table 3.8 now binds by income band; the engine caps the
    # relief itself at the annual allowance (microcosm#1069 c8).
    pe_person["personal_pension_contributions"] = np.maximum(
        0,
        _sum_to_entity(
            pension_amount[_number(penprov, "stemppen").isin((5, 6))],
            penprov.loc[_number(penprov, "stemppen").isin((5, 6)), "person_id"],
            person["person_id"],
        )
        * WEEKS_IN_YEAR,
    )
    job = frs["job"]
    deducted = np.maximum(
        0,
        _sum_to_entity(
            _number(job, "deduc1").fillna(0),
            job.get("person_id", pd.Series(dtype="float64")),
            person["person_id"],
        )
        * WEEKS_IN_YEAR,
    )
    # A net-pay deduction cannot exceed the pay it comes out of; the FRS
    # records each job's deduction apart from the adult's usual earnings, so
    # the deduction is capped at them (uk_runtime.pension_coherence).
    capped, changed = cap_net_pay_contributions(
        np.asarray(deducted, dtype=np.float64),
        pe_person["employment_income"].to_numpy(dtype=np.float64),
    )
    pe_person["employee_pension_contributions"] = capped
    if evidence is not None:
        # A deduction beside no recorded pay may stand for pay the adult tab
        # left blank, not for a contribution above pay, so the two cases are
        # counted apart.
        recorded_pay = pe_person["employment_income"].to_numpy(dtype=np.float64) > 0.0
        receipt = {
            "before": np.asarray(deducted, dtype=np.float64),
            "after": capped,
            "weights": person["household_id"]
            .map(_raw_number(household, "gross4"))
            .fillna(0.0)
            .to_numpy(dtype=np.float64),
            "source_ids": person["household_id"].to_numpy(),
        }
        evidence["net_pay_contributions"] = {
            "above_recorded_pay": coherence_receipt(
                changed=changed & recorded_pay, **receipt
            ),
            "beside_no_recorded_pay": coherence_receipt(
                changed=changed & ~recorded_pay, **receipt
            ),
        }
    pe_person["pension_contributions_via_salary_sacrifice"] = np.maximum(
        0,
        _sum_to_entity(
            _number(job, "spnamt").fillna(0),
            job.get("person_id", pd.Series(dtype="float64")),
            person["person_id"],
        )
        * WEEKS_IN_YEAR,
    )
    salsac = job.get("salsac_raw", pd.Series(dtype=object)).map(
        {"1": 1, "2": 0, " ": -1, "": -1}
    )
    salsac = salsac.fillna(-1).astype(int)
    pe_person["salary_sacrifice_reported"] = np.clip(
        _sum_to_entity(
            (salsac == 1).astype(int),
            job.get("person_id", pd.Series(dtype="float64")),
            person["person_id"],
        ),
        0,
        1,
    )
    pe_person["salary_sacrifice_asked"] = np.clip(
        _sum_to_entity(
            (salsac >= 0).astype(int),
            job.get("person_id", pd.Series(dtype="float64")),
            person["person_id"],
        ),
        0,
        1,
    )


def _add_household_columns(
    pe_household: pd.DataFrame,
    household: pd.DataFrame,
    frs: Mapping[str, pd.DataFrame],
    *,
    vintage: str | None = None,
) -> None:
    pe_household["region"] = _map_dictionary_codes(
        household, "gvtregno", REGION_MAP, blank="UNKNOWN"
    )
    pe_household[FRS_IMD_DECILE_COLUMN] = frs_imd_decile(household)
    pe_household["tenure_type"] = _map_dictionary_codes(
        household, "ptentyp2", TENURE_MAP, blank="RENT_PRIVATELY"
    )
    # Some FRS 2024-25 households leave TYPEACC blank; they keep the
    # detached-house default, as uk-data#636 maps them.
    pe_household["accommodation_type"] = _map_dictionary_codes(
        household, "typeacc", ACCOMMODATION_MAP, blank="HOUSE_DETACHED"
    )
    pe_household["num_bedrooms"] = _number(household, "bedroom6")
    pe_household["council_tax_reported"] = _positive(household, "ctannual")
    pe_household["council_tax_band"] = frs_council_tax_band(household)
    pe_household[FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN] = frs_council_tax_band_observed(
        household
    )
    pe_household["council_tax_rebate"] = (
        _positive(household, "ctrebamt") * WEEKS_IN_YEAR
    )
    pe_household["council_tax_single_adult_raw"] = _number(household, "adulth")
    scotland = _number(household, "gvtregno") == 12
    pe_household["water_and_sewerage_charges"] = (
        np.where(
            scotland,
            scottish_water_and_sewerage_weekly(
                household,
                final_charge_where_unbilled=(
                    vintage in FRS_SCOTTISH_WATER_FINAL_CHARGE_VINTAGES
                ),
            ),
            _number(household, "watsewrt"),
        )
        * WEEKS_IN_YEAR
    )
    pe_household["domestic_rates"] = (
        np.select(
            [
                _number(household, "niratlia") >= 0,
                _number(household, "rt2rebam") >= 0,
                True,
            ],
            [_number(household, "niratlia"), _number(household, "rt2rebam"), 0],
        )
        * WEEKS_IN_YEAR
    ).astype(float)
    pe_household["rent"] = _number(household, "hhrent") * WEEKS_IN_YEAR
    pe_household["subrent"] = _positive(household, "subrent") * WEEKS_IN_YEAR
    pe_household["mortgage_interest_repayment"] = (
        _number(household, "mortint") * WEEKS_IN_YEAR
    )
    mortgage = frs["mortgage"]
    mortgage_capital = np.where(
        _number(mortgage, "rmort") == 1,
        _number(mortgage, "rmamt"),
        _number(mortgage, "borramt"),
    )
    mortgage_end = _number(mortgage, "mortend").replace(0, np.nan)
    pe_household["mortgage_capital_repayment"] = _sum_to_entity(
        pd.Series(mortgage_capital).divide(mortgage_end).fillna(0),
        mortgage.get("household_id", pd.Series(dtype="float64")),
        household.index,
    )
    pe_household["structural_insurance_payments"] = (
        _number(household, "struins") * WEEKS_IN_YEAR
    )
    pe_household["housing_service_charges"] = (
        sum(_positive(household, f"chrgamt{i}") for i in range(1, 10)) * WEEKS_IN_YEAR
    )
    extchild = frs["extchild"]
    pe_household["external_child_payments"] = _sum_to_entity(
        _number(extchild, "nhhamt") * WEEKS_IN_YEAR,
        extchild.get("household_id", pd.Series(dtype="float64")),
        household.index,
    )


def _dependent_children(benunit: pd.DataFrame, child: pd.DataFrame) -> pd.Series:
    if "depchldb" in benunit.columns:
        return _number(benunit, "depchldb")
    return (
        child.groupby("benunit_id")
        .size()
        .reindex(benunit["benunit_id"])
        .fillna(0)
        .astype(float)
        .reset_index(drop=True)
    )


def _sum_to_entity(values: Any, source_ids: Any, target_ids: pd.Series) -> np.ndarray:
    source = pd.Series(np.asarray(source_ids))
    value = pd.Series(np.asarray(values, dtype="float64")).fillna(0)
    if source.empty or value.empty:
        return np.zeros(len(target_ids), dtype="float64")
    totals = value.groupby(source).sum()
    return totals.reindex(target_ids).fillna(0).to_numpy(dtype="float64")


def _sum_positive_fields(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    total = np.zeros(len(frame), dtype="float64")
    for column in columns:
        total += _positive(frame, column).to_numpy()
    return total


def frs_council_tax_band(household: pd.DataFrame) -> pd.Series:
    """The engine's council-tax band for each FRS household.

    ``ctband`` maps through ``COUNCIL_TAX_BAND_MAP``. Northern Ireland pays
    domestic rates, not council tax, so its households take the placeholder
    band whatever ``ctband`` holds (microcosm#1278).
    """

    band = _map_codes(
        household, "ctband", COUNCIL_TAX_BAND_MAP, UK_COUNCIL_TAX_PLACEHOLDER_BAND
    )
    region = _map_dictionary_codes(household, "gvtregno", REGION_MAP, blank="UNKNOWN")
    return band.mask(region == "NORTHERN_IRELAND", UK_COUNCIL_TAX_PLACEHOLDER_BAND)


def frs_council_tax_band_observed(household: pd.DataFrame) -> pd.Series:
    """Whether each household's ``council_tax_band`` is a band the FRS gives it
    that its region uses.

    True where ``ctband`` codes a band, as ``frs_council_tax_band`` maps the
    codes 1-9, that the household's region uses
    (``UK_COUNCIL_TAX_BANDS_BY_REGION``: A-H in England and Scotland, A-I in
    Wales). False in Northern Ireland, which pays domestic rates, for any
    other code, which takes the placeholder band, for a band the region does
    not use (band I outside Wales), and for a household of no known region
    (microcosm#931). The band itself is unchanged; the flag tells the
    survey's band from the placeholder and from a band its region does not
    hold.
    """

    # The band each code maps to, by the band's own mapping; an unmapped code
    # takes the empty string, which no region uses.
    bands = _map_codes(household, "ctband", COUNCIL_TAX_BAND_MAP, "")
    region = _map_dictionary_codes(household, "gvtregno", REGION_MAP, blank="UNKNOWN")
    region_bands = region.map(lambda name: UK_COUNCIL_TAX_BANDS_BY_REGION.get(name, ()))
    in_region = np.fromiter(
        (
            band in allowed
            for band, allowed in zip(bands.tolist(), region_bands.tolist(), strict=True)
        ),
        dtype=bool,
        count=len(household),
    )
    observed = in_region & (region != "NORTHERN_IRELAND").to_numpy(dtype=bool)
    return pd.Series(observed, index=household.index, dtype=bool)


def frs_imd_decile(household: pd.DataFrame) -> pd.Series:
    """Each household's IMD decile within its own nation: 1-10, else 0.

    The FRS gives the decile of each address on its own nation's index, one
    variable per nation (``FRS_IMD_DECILE_COLUMN_BY_NATION``); a household
    reads its own nation's variable, its nation coming from its region. A
    code outside 1-10, a blank, and a household of no known region carry 0,
    no observed decile, since the root refuses NaN (microcosm#931). A tab
    without any of the four variables refuses, naming them, rather than read
    an absent variable as zeros and so give nobody a decile.
    """

    missing = [
        column.upper()
        for column in FRS_IMD_DECILE_COLUMN_BY_NATION.values()
        if column not in household.columns
    ]
    if missing:
        raise KeyError(
            f"The FRS household tab has no {missing} column(s), so the IMD "
            "decile cannot be set."
        )
    region = _map_dictionary_codes(household, "gvtregno", REGION_MAP, blank="UNKNOWN")
    nation = region.map(UK_NATION_BY_REGION)
    decile = np.full(len(household), FRS_IMD_DECILE_UNOBSERVED, dtype=np.int64)
    for name, column in FRS_IMD_DECILE_COLUMN_BY_NATION.items():
        codes = _raw_number(household, column)
        rows = ((nation == name) & codes.isin(FRS_IMD_DECILES)).to_numpy(dtype=bool)
        decile[rows] = codes.to_numpy(dtype=np.float64)[rows].astype(np.int64)
    return pd.Series(decile, index=household.index, dtype="int64")


def _map_codes(
    frame: pd.DataFrame,
    column: str,
    mapping: Mapping[int, str],
    default: str,
) -> pd.Series:
    values = _number(frame, column).astype("int64", errors="ignore")
    return values.map(mapping).fillna(default).astype(object)


def _map_dictionary_codes(
    frame: pd.DataFrame,
    column: str,
    mapping: Mapping[int, str],
    *,
    blank: str,
) -> pd.Series:
    """Map an FRS code through its data-dictionary table.

    A blank or non-numeric value takes ``blank``, as in ``_map_codes``. A
    numeric code outside the table is a vintage defect and refuses the build,
    naming the FRS variable, where ``_map_codes`` would give it the default
    (uk-data#636).
    """

    codes = _raw_number(frame, column)
    unknown = sorted(set(codes.dropna()) - set(mapping))
    if unknown:
        listed = ", ".join(f"{code:g}" for code in unknown)
        raise ValueError(
            f"FRS {column.upper()} carries code(s) {listed} outside the data "
            "dictionary."
        )
    return codes.map(
        lambda code: blank if pd.isna(code) else mapping[int(code)]
    ).astype(object)


def frs_care_hours(person: pd.DataFrame) -> pd.Series:
    """Weekly care hours from the banded FRS HOURTOT code (lower band edge).

    Blank or non-numeric codes (children, and adults not asked) map to zero;
    an unknown code is a vintage defect and refuses the build.
    """

    return _frs_care_band_hours(person, "hourtot", "person.care_hours")


def frs_in_household_care_hours(person: pd.DataFrame) -> pd.Series:
    """Weekly hours of the largest in-household care band (lower band edges).

    The four bands record care to adults and children of the carer's own and
    of another benefit unit of the household; the largest says whether the
    care inside the household alone reaches an hours line. Codes map as
    ``frs_care_hours`` maps HOURTOT.
    """

    bands = [
        _frs_care_band_hours(person, column, FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN)
        for column in FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMNS
    ]
    return pd.concat(bands, axis=1).max(axis=1).astype("float64")


def frs_care_recipients(
    care: pd.DataFrame, person: pd.DataFrame
) -> tuple[pd.Series, dict[str, object]]:
    """Each person's care recipients at the line, as :data:`FRS_CARE_RECIPIENTS_COLUMN`.

    ``care`` is the normalized care tab (``household_id`` from SERNUM) and
    ``person`` the spine's people. A helper's band for each person they help
    maps to weekly hours as HOURTOT does; the recipients the helper gives at
    least :data:`FRS_CARE_LINE_HOURS` are theirs at the line, and every helper
    the tab lists carries :data:`FRS_CARE_HELPER_BIT`. A household member
    helping themself, which the tab shouldn't hold, is left out. The evidence
    counts carers by where their recipients at the line live, and the carers
    the tab lists who give nobody the line, in the receipts' rounded counts
    and support bands, never exactly.
    """

    people = person["person_id"].astype("int64")
    result = pd.Series(np.zeros(len(person), dtype=np.int64), index=person.index)
    links: list[pd.DataFrame] = []
    if not care.empty and "needper" in care.columns:
        household = _number(care, "household_id").astype("int64")
        needper = _number(care, "needper").astype("int64")
        for number in FRS_CARE_HELPER_NUMBERS:
            helps = (_number(care, f"wholoo{number:02d}") == 1) & (needper != number)
            if not helps.any():
                continue
            hours = _frs_care_band_hours(
                care.loc[helps], f"hour{number:02d}", FRS_CARE_RECIPIENTS_COLUMN
            )
            links.append(
                pd.DataFrame(
                    {
                        "person_id": household[helps] * 1000 + number,
                        "household_id": household[helps],
                        "needper": needper[helps],
                        "hours": hours.to_numpy(),
                    }
                )
            )
    held = set(people.tolist())
    evidence: dict[str, object] = {
        "rule": (
            "a helper's care recipients at the line are the people given at "
            f"least {FRS_CARE_LINE_HOURS:g} hours a week by their weekly band "
            "(CARE.HOUR01 to HOUR14, coded as HOURTOT), household members by "
            "person number and anyone outside the household as one bit; every "
            "helper the tab lists carries bit "
            f"{FRS_CARE_HELPER_BIT}"
        ),
    }
    if not links:
        evidence.update(
            {
                "carers": 0,
                "household_only": 0,
                "outside_only": 0,
                "both": 0,
                "nobody_at_the_line": 0,
                "helpers_not_held": 0,
                "recipients_not_held": 0,
            }
        )
        return result, evidence
    frame = pd.concat(links, ignore_index=True)
    frame = frame.loc[
        frame["needper"].isin(FRS_CARE_HELPER_NUMBERS)
        | frame["needper"].isin(FRS_CARE_OUTSIDE_NEEDPER)
    ]
    at_line = frame.loc[frame["hours"] >= FRS_CARE_LINE_HOURS]
    inside = at_line["needper"].isin(FRS_CARE_HELPER_NUMBERS)
    at_line = at_line.assign(
        bit=np.where(inside, at_line["needper"], FRS_CARE_OUTSIDE_BIT)
    )
    line_masks = at_line.groupby("person_id")["bit"].agg(
        lambda column: int(sum(1 << int(bit) for bit in set(column)))
    )
    helpers = pd.Index(frame["person_id"].unique())
    # No recipient bit is the helper bit, so adding the two is their union.
    masks = (
        pd.Series(1 << FRS_CARE_HELPER_BIT, index=helpers, dtype="int64")
        .add(line_masks, fill_value=0)
        .astype("int64")
    )
    result = people.map(masks).fillna(0).astype("int64")
    result.index = person.index
    by_carer = frame.groupby("person_id").agg(household_id=("household_id", "first"))
    line_routes = at_line.groupby("person_id").agg(
        inside=("needper", lambda column: column.isin(FRS_CARE_HELPER_NUMBERS).any()),
        outside=(
            "needper",
            lambda column: column.isin(FRS_CARE_OUTSIDE_NEEDPER).any(),
        ),
    )
    by_carer = by_carer.join(line_routes).fillna({"inside": False, "outside": False})
    by_carer = by_carer.astype({"inside": bool, "outside": bool})
    held_carers = by_carer.loc[by_carer.index.isin(list(held))]
    # The survey holds no copies yet, so each carer's own household, from the
    # care tab, is their true source (microcosm#931).
    sources = own_source_households(
        held_carers.rename(columns={"household_id": "person_household_id"})
    )
    recipients = at_line.loc[at_line["needper"].isin(FRS_CARE_HELPER_NUMBERS)]
    recipient_ids = recipients["household_id"] * 1000 + recipients["needper"]
    evidence.update(
        {
            # Record counts are rounded, never exact (UKDS CD137 cl. 8).
            "carers": rounded_count(len(held_carers)),
            "carer_households": support_band(len(set(sources.tolist()))),
            "household_only": rounded_count(
                int((held_carers["inside"] & ~held_carers["outside"]).sum())
            ),
            "outside_only": rounded_count(
                int((~held_carers["inside"] & held_carers["outside"]).sum())
            ),
            "both": rounded_count(
                int((held_carers["inside"] & held_carers["outside"]).sum())
            ),
            "nobody_at_the_line": rounded_count(
                int((~held_carers["inside"] & ~held_carers["outside"]).sum())
            ),
            "helpers_not_held": rounded_count(
                int((~by_carer.index.isin(list(held))).sum())
            ),
            "recipients_not_held": rounded_count(
                int((~recipient_ids.isin(list(held))).sum())
            ),
        }
    )
    return result, evidence


def _frs_care_band_hours(person: pd.DataFrame, column: str, label: str) -> pd.Series:
    codes = _raw_number(person, column).fillna(0)
    if not np.array_equal(codes.to_numpy(), np.floor(codes.to_numpy())):
        raise ValueError(f"FRS {column} codes must be integral to build {label}.")
    unknown = sorted(set(codes.astype(int)) - set(FRS_CARE_HOURS_BY_BAND))
    if unknown:
        raise ValueError(f"FRS {column} carries unknown band code(s) {unknown}.")
    return codes.astype(int).map(FRS_CARE_HOURS_BY_BAND).astype("float64")


def frs_claimant_or_partner(
    person_ids: Any, person_benunit_ids: Any, adult_person_ids: Any
) -> np.ndarray:
    """Each FRS benefit unit's single adult or couple, in person-row order.

    An FRS benefit unit is one adult or a couple plus any dependent children.
    The adult table holds the head (UPERSON 1) and any partner (UPERSON 2);
    the child table holds the dependent children. Any other adult in the
    household, such as a grown-up son or daughter, forms and heads their own
    benefit unit. Adult-table membership is therefore policyengine-uk's
    ``is_claimant_or_partner``, which the model otherwise infers from ages.
    UPERSON alone is not enough: a dependent child can be UPERSON 2 under a
    single head. A benefit unit with no adult record, or with three or more,
    is refused. Mirrors policyengine-uk-data's
    ``derive_is_claimant_or_partner_from_frs_microdata`` (uk-data#524).
    """

    in_adult_table = np.isin(np.asarray(person_ids), np.asarray(adult_person_ids))
    counts = pd.Series(in_adult_table).groupby(np.asarray(person_benunit_ids)).sum()
    bad = int((~counts.between(1, 2)).sum())
    if bad:
        raise ValueError(
            "Every FRS benefit unit needs one or two adult-table records; "
            f"{bad} benefit unit(s) do not."
        )
    return in_adult_table


def _esa_includes_support_component(
    benefits: pd.DataFrame, person_id: pd.Series, person_ids: pd.Series
) -> np.ndarray:
    """Whether each person's ESA includes the support component.

    An ESA row (BENEFIT 16) records the group in VAR3 (ESAGROUP): 1 the
    work-related activity group, 2 the support group, 3 the assessment phase.
    The FRS 2024-25 variable listing gives the codes (UK Data Service SN 9563,
    ``9563_frs2425_variable_listing_eul.xlsx``, sheet BENEFITS_table): on an
    ESA row VAR3 holds the questionnaire's ESAGroup, formatted 1
    Work-related activity group, 2 Support group, 3 Assessment phase.
    A stored column replaces policyengine-uk's default for everyone, which
    assumes the support group for anyone with an ESA award of their own
    (2.129.0), so the column is false only where the survey records a group
    outside it and never the support group, and true everywhere else: the
    engine reads it only where there is an award of one's own (microcosm#1095).
    A tab without VAR3 refuses, rather than set nobody's group.
    """

    if "var3" not in benefits.columns:
        raise KeyError(
            "The FRS benefits tab has no VAR3 column, so the ESA group "
            "(esa_includes_support_component) cannot be set."
        )
    esa_row = _number(benefits, "benefit") == 16
    group = _number(benefits, "var3")
    outside = _sum_to_entity(
        (esa_row & group.isin((1, 3))).astype(float), person_id, person_ids
    )
    support = _sum_to_entity(
        (esa_row & (group == 2)).astype(float), person_id, person_ids
    )
    return ~((np.asarray(outside) > 0) & ~(np.asarray(support) > 0))


def _number(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.zeros(len(frame), dtype="float64"), index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0)


def _raw_number(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.full(len(frame), np.nan), index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce")


def _frs_benunit_capital(benunit: pd.DataFrame) -> pd.Series:
    """Map TOTCAPB4 to capital, using the sentinel only for unavailable values.

    The I1 FRS 2024-25 audit found all 18,850 rows populated and nonnegative.
    Future raw blanks, nonnumeric values, or negative codes map to
    ``UC_CAPITAL_UNAVAILABLE``; observed zero is preserved.
    """

    raw = _raw_number(benunit, "totcapb4")
    return raw.where(raw.notna() & raw.ge(0), UC_CAPITAL_UNAVAILABLE).astype(float)


def _positive(frame: pd.DataFrame, column: str) -> pd.Series:
    return np.maximum(_number(frame, column), 0)


#: HOUSEHOL.HHSTAT 2: a shared household (shared on an equal basis, the head
#: of household unclear or arbitrary).
FRS_HHSTAT_SHARED = 2
#: ADULT.CONVBL 1: the payer's rent to the householder includes meals (a
#: boarder); anything else is lodging alone (a lodger).
FRS_CONVBL_BOARD_AND_LODGING = 1


def frs_liable_for_share_of_household_rent(
    benunit: pd.DataFrame,
    person: pd.DataFrame,
    household: pd.DataFrame,
    benefits: pd.DataFrame,
) -> np.ndarray:
    """Whether each benefit unit shares liability for its household's rent.

    In a shared household (HHSTAT 2) each benefit unit after the first is
    asked the rent it pays (SRENTAMT, on its adults' records) and the Housing
    Benefit it gets (HBOTHAMT). SRENTAMT is asked after state help with the
    rent, so a unit whose share Universal Credit meets in full can report
    zero in both; a linked UC record with a housing element (UCHOUSEL on a
    BENEFIT 95 record) still makes it liable. A later unit with any of the
    three is one of the people liable for HHRENT, the whole dwelling's rent,
    which policyengine-uk splits among them (pe-uk#2006, uk-data#512).
    Conventional households (HHSTAT 1) are left out: their later units may
    owe the landlord a share or pay the householder as boarders or lodgers,
    and the survey does not say which.
    """

    missing = [
        f"{table}.{column}"
        for table, frame, column in (
            ("househol", household, "hhstat"),
            ("adult", person, "srentamt"),
            ("benunit", benunit, "hbothamt"),
            ("benefits", benefits, "uchousel"),
        )
        if column not in frame.columns
    ]
    if missing:
        raise KeyError(f"Shared rent liability needs the FRS columns {missing}.")
    benunit_id = benunit["benunit_id"].to_numpy()
    shared = (
        _number(household, "hhstat")
        .reindex(benunit["household_id"].to_numpy())
        .eq(FRS_HHSTAT_SHARED)
        .to_numpy()
    )
    share_paid = (
        _positive(person, "srentamt")
        .groupby(person["benunit_id"].to_numpy())
        .sum()
        .reindex(benunit_id, fill_value=0.0)
        .to_numpy()
    )
    housing_benefit = _positive(benunit, "hbothamt").to_numpy()
    with_housing_element = benefits.loc[
        _number(benefits, "benefit").isin(BENEFIT_CODES["universal_credit"])
        & _number(benefits, "uchousel").gt(0),
        "benunit_id",
    ]
    uc_housing = np.isin(benunit_id, with_housing_element.to_numpy())
    later_unit = benunit_id % 100 > 1
    return later_unit & shared & ((share_paid > 0) | (housing_benefit > 0) | uc_housing)


def frs_rent_paid_to_householder(person: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Annual rent a boarder and a lodger pays the householder (CVPAY on the payer).

    CONVBL 1 marks board and lodging, a room and at least some meals; anything
    else is lodging alone (pe-uk#2006's rent_paid_as_boarder and
    rent_paid_as_lodger, uk-data#506/#511).
    """

    paid = _positive(person, "cvpay").to_numpy() * WEEKS_IN_YEAR
    boarder = _number(person, "convbl").eq(FRS_CONVBL_BOARD_AND_LODGING).to_numpy()
    return np.where(boarder, paid, 0.0), np.where(boarder, 0.0, paid)


#: Universal Credit start-up period (UC Regs 2013 reg 63; uk-data#527). The
#: codes are from the FRS 2024-25 variable listing (SN 9563).
UC_START_UP_PERIOD_MONTHS = 12
#: ADULT.EMPSTATI full- and part-time self-employed.
FRS_SELF_EMPLOYED_EMPSTATI = (3, 4)
#: ADULT.SDEMP01-12 self employed working full- and part-time.
FRS_SELF_EMPLOYED_ACTIVITIES = (3, 4)
#: JOB.ETYPE: every self-employed description (1 is an employee).
FRS_SELF_EMPLOYED_JOB_ETYPES = (2, 3, 4, 5, 6, 7)
#: JOB.JOBBUS "A business", against "Job".
FRS_JOBBUS_BUSINESS = 2
#: ADULT.SAMESIT "No": the respondent's situation did not change in 12 months.
FRS_SITUATION_UNCHANGED = 2
#: The identity-keyed stream that draws the claim recency of a UC record
#: without a linked claim start date, one draw per benefit unit.
UC_START_UP_CLAIM_RECENCY_SEED = 0
UC_START_UP_CLAIM_RECENCY_SALT = "uc_is_in_startup_period"
_UC_START_UP_PERSON_COLUMNS = (
    "empstati",
    "samesit",
    "seincam2",
    *(f"sdemp{month:02d}" for month in range(1, 13)),
)
_UC_START_UP_JOB_COLUMNS = ("etype", "jobtype", "seend", "sejblong", "jobbus")


def frs_interview_dates(household: pd.DataFrame) -> pd.Series:
    """Interview dates from HOUSEHOL.INTDATE, a SAS date (days since 1960-01-01)."""

    raw = _raw_number(household, "intdate")
    if raw.isna().any():
        raise ValueError("FRS INTDATE (interview date) is missing for some households.")
    return pd.to_datetime(raw, unit="D", origin="1960-01-01")


def parse_frs_uc_claim_start(raw: pd.Series) -> pd.Series:
    """UC claim start dates from BENEFITS.UCSTART, written month/day/year.

    UCSTART comes from DWP administrative data; it is blank where the survey's
    UC record has no linked administrative record. Any other value refuses,
    so a changed format cannot pass silently.
    """

    text = pd.Series(raw, dtype="string").str.strip()
    text = text.mask(text == "")
    parsed = pd.to_datetime(text, format="%m/%d/%Y", errors="coerce")
    unparsed = text.notna() & parsed.isna()
    if unparsed.any():
        raise ValueError(
            f"{int(unparsed.sum())} FRS UCSTART values are not month/day/year dates."
        )
    return parsed


def completed_months(later: pd.Series, earlier: pd.Series) -> np.ndarray:
    """Whole calendar months from ``earlier`` to ``later``; NaN where either is missing."""

    later = pd.DatetimeIndex(later)
    earlier = pd.DatetimeIndex(earlier)
    months = (
        (later.year - earlier.year) * 12
        + (later.month - earlier.month)
        - (later.day < earlier.day)
    )
    return np.where(later.isna() | earlier.isna(), np.nan, months)


def uc_trade_years(
    years_in_job: np.ndarray,
    describes_business: np.ndarray,
    self_employed_all_year: np.ndarray,
) -> np.ndarray:
    """Completed years in the trade behind a self-employed job; NaN when unknown.

    SEJBLONG asks someone running a business how long they have run it and
    anyone else how long they have been in their current self-employed job.
    For a person self-employed throughout the last 12 months, a job under a
    year old is a new engagement in the same trade (ADM H4102 example 4 treats
    a hairdresser turned hairstylist as one trade), so it does not date the
    trade.
    """

    years = np.asarray(years_in_job, dtype=float)
    new_engagement = (
        (years < 1)
        & ~np.asarray(describes_business, dtype=bool)
        & np.asarray(self_employed_all_year, dtype=bool)
    )
    return np.where(new_engagement, np.nan, years)


def frs_uc_start_up_period(
    person: pd.DataFrame,
    pe_person: pd.DataFrame,
    pe_benunit: pd.DataFrame,
    household: pd.DataFrame,
    *,
    job: pd.DataFrame,
    benefits: pd.DataFrame,
) -> np.ndarray:
    """Whether each person is in a Universal Credit start-up period at interview.

    Reg 63(1), as substituted from 23 September 2020 (SI 2019/1152), starts a
    12-month start-up period when DWP finds a claimant in gainful
    self-employment, unless the minimum income floor already applied for the
    trade; the period is no longer limited to new trades. DWP decides that at
    the start of a claim or when a new trade is reported, so the period is
    running when the person is self-employed and either the benefit unit's UC
    claim (UCSTART) or the trade (SEJBLONG) began less than 12 calendar months
    before interview (INTDATE). A UC record without a linked claim date is
    drawn, keyed on its benefit unit, at the survey-weighted share of linked
    self-employed claimants whose claim began inside the window (uk-data#527).
    The FRS cannot see earlier awards, so a re-claim after the floor applied,
    or a second period within five years, reads as a start-up period; nor a
    move into the all-work-related-requirements group on an old claim, which
    starts a period the flag misses.
    """

    missing = [
        f"{table}.{column}"
        for table, frame, columns in (
            ("adult", person, _UC_START_UP_PERSON_COLUMNS),
            ("job", job, _UC_START_UP_JOB_COLUMNS),
            ("benefits", benefits, ("ucstart_raw",)),
        )
        for column in columns
        if column not in frame.columns
    ]
    if missing:
        raise KeyError(
            f"The UC start-up period needs the FRS columns {missing} (uk-data#527)."
        )
    interview = frs_interview_dates(household)
    uc_rows = benefits.loc[
        _number(benefits, "benefit").isin(BENEFIT_CODES["universal_credit"])
    ]
    claim_months = pd.Series(
        completed_months(
            interview.reindex(uc_rows["household_id"].to_numpy()),
            parse_frs_uc_claim_start(uc_rows["ucstart_raw"]),
        ),
        index=uc_rows["benunit_id"].to_numpy(),
    )
    benunit_ids = pe_benunit["benunit_id"].to_numpy()
    # One claim per benefit unit; the latest start where its rows disagree.
    months = claim_months.groupby(level=0).min().reindex(benunit_ids).to_numpy()
    unlinked = np.isin(benunit_ids, uc_rows["benunit_id"].to_numpy()) & np.isnan(months)

    held = job.loc[
        _number(job, "etype").isin(FRS_SELF_EMPLOYED_JOB_ETYPES)
        & ~(_number(job, "seend") > 0)
    ]
    # The person's first self-employed job (main job first) is the trade the
    # start-up period follows.
    first_job = (
        held.sort_values(["person_id", "jobtype"])
        .drop_duplicates("person_id")
        .set_index("person_id")
    )
    person_ids = person["person_id"].to_numpy()
    main_job_self_employed = (
        _number(person, "empstati").isin(FRS_SELF_EMPLOYED_EMPSTATI).to_numpy()
    )
    calendar = pd.concat(
        [_number(person, f"sdemp{month:02d}") for month in range(1, 13)], axis=1
    )
    self_employed_all_year = main_job_self_employed & (
        _number(person, "samesit").eq(FRS_SITUATION_UNCHANGED).to_numpy()
        | calendar.isin(FRS_SELF_EMPLOYED_ACTIVITIES).all(axis=1).to_numpy()
    )
    sejblong = _raw_number(first_job, "sejblong")
    trade_years = uc_trade_years(
        sejblong.where(sejblong >= 0).reindex(person_ids).to_numpy(),
        _number(first_job, "jobbus")
        .eq(FRS_JOBBUS_BUSINESS)
        .reindex(person_ids, fill_value=False)
        .to_numpy(),
        self_employed_all_year,
    )
    self_employed = (
        main_job_self_employed
        | np.isin(person_ids, held["person_id"].to_numpy())
        | (_number(person, "seincam2").to_numpy() != 0)
    )

    person_benunit = pd.Index(benunit_ids).get_indexer(pe_person["person_benunit_id"])
    if (person_benunit < 0).any():
        raise ValueError("A person's benefit unit is missing from the FRS spine.")
    person_months = months[person_benunit]
    linked = self_employed & ~np.isnan(person_months)
    weight = (
        _raw_number(household, "gross4")
        .reindex(pe_person["person_household_id"].to_numpy())
        .to_numpy()
    )
    # The household-weighted share of linked self-employed claimants whose
    # claim began inside the window; it treats a missing link as unrelated to
    # the claim's age.
    linked_share = (
        float(
            np.average(
                (person_months[linked] < UC_START_UP_PERIOD_MONTHS).astype(float),
                weights=weight[linked],
            )
        )
        if weight[linked].sum() > 0
        else 0.0
    )
    draws = stable_identity_uniforms(
        benunit_ids,
        seed=UC_START_UP_CLAIM_RECENCY_SEED,
        salt=UC_START_UP_CLAIM_RECENCY_SALT,
    )
    claim_in_window = (months < UC_START_UP_PERIOD_MONTHS) | (
        unlinked & (draws < linked_share)
    )
    return self_employed & (claim_in_window[person_benunit] | (trade_years < 1))


def frs_uc_claim_months(
    benefits: pd.DataFrame, pe_benunit: pd.DataFrame, household: pd.DataFrame
) -> np.ndarray:
    """How recent each benefit unit's linked UC claim is (``FRS_UC_CLAIM_MONTHS_COLUMN``).

    The completed calendar months from DWP's claim start (BENEFITS.UCSTART,
    kept as ``ucstart_raw``) on the unit's UC row to its interview (INTDATE),
    as :func:`frs_uc_start_up_period` counts them, and
    ``FRS_UC_CLAIM_MONTHS_NOT_LINKED`` where the unit has no UC row or its
    UCSTART is blank. A second UC row on one benefit unit, a UC row whose unit
    isn't on the spine, and a claim that starts after the interview are
    refused rather than guessed (microcosm#1095).
    """

    if "ucstart_raw" not in benefits.columns:
        raise KeyError(
            "The UC claim recency carrier needs the FRS column benefits.ucstart."
        )
    uc_rows = benefits.loc[
        _number(benefits, "benefit").isin(BENEFIT_CODES["universal_credit"])
    ]
    if uc_rows["benunit_id"].duplicated().any():
        raise ValueError(
            "A benefit unit has two FRS UC rows; UCSTART is read as one claim's start."
        )
    interview = frs_interview_dates(household)
    months = completed_months(
        interview.reindex(uc_rows["household_id"].to_numpy()),
        parse_frs_uc_claim_start(uc_rows["ucstart_raw"]),
    )
    if (months < 0).any():
        raise ValueError(
            f"{int((months < 0).sum())} FRS UC claim(s) start after the interview."
        )
    benunit_ids = pe_benunit["benunit_id"].to_numpy()
    absent = ~np.isin(uc_rows["benunit_id"].to_numpy(), benunit_ids)
    if absent.any():
        raise ValueError(
            f"{int(absent.sum())} FRS UC row(s) name a benefit unit the spine does not hold."
        )
    by_unit = (
        pd.Series(months, index=uc_rows["benunit_id"].to_numpy())
        .reindex(benunit_ids)
        .to_numpy(dtype=np.float64)
    )
    return np.where(np.isnan(by_unit), FRS_UC_CLAIM_MONTHS_NOT_LINKED, by_unit)


def frs_uc_lcw_status(benefits: pd.DataFrame, pe_person: pd.DataFrame) -> np.ndarray:
    """Each person's carrier of DWP's limited capability status on a linked UC claim.

    BENEFITS.UCLCW (``FRS_UC_LCW_STATUS_COLUMN``'s codes) comes from DWP's
    administrative record of the claim, on the claim's single UC row, and is
    blank exactly where UCSTART is: the claim has no linked record. The UC
    row's person carries NONE, LCW or LCWRA, or NOT_LINKED for a blank, and
    every other person NOT_LINKED. A second UC row on one benefit unit, a code
    outside the dictionary's, or a UC row whose person isn't on the spine is
    refused rather than guessed (microcosm#1095, Y1).
    """

    return _frs_uc_admin_claim_status(
        benefits,
        pe_person,
        column="uclcw",
        codes=FRS_UC_LCW_STATUS_CODES,
        carrier="UC limited capability",
        known="the data dictionary's",
    )


def frs_condition_limits_activities(
    person: pd.DataFrame, adult_record: object, *, blank_reads_not_asked: bool = False
) -> np.ndarray:
    """Each person's :data:`FRS_CONDITION_LIMITS_COLUMN` from ADULT.HEALTH1 and CONDIT.

    ``person`` is the spine's adult and child rows, blanks read as 0, and
    ``adult_record`` marks the adult tab's rows. An adult with a long-standing
    illness (HEALTH1 1) carries CONDIT's label, an adult without one (HEALTH1
    2) NO_CONDITION, and a child NOT_ASKED. An adult's HEALTH1 outside 1 and
    2, a CONDIT outside the listing's codes where HEALTH1 is 1, or a CONDIT
    where HEALTH1 isn't, is refused rather than guessed (PolicyEngine/
    microcosm#1663). The refusals count the rows, never naming one.

    ``blank_reads_not_asked`` is the rule of the vintages in
    :data:`FRS_BLANK_CONDIT_NOT_ASKED_VINTAGES` (microcosm#1765): an adult
    with a long-standing illness and a blank CONDIT reads as NOT_ASKED, and
    any other CONDIT outside the listing's codes still refuses.
    """

    missing = [column for column in ("health1", "condit") if column not in person]
    if missing:
        raise KeyError(
            "The FRS adult tab has no "
            f"{' or '.join(column.upper() for column in missing)} column, which "
            "the uc_limited_capability stage's imputation cells read."
        )
    adult = np.asarray(adult_record, dtype=bool)
    if adult.shape != (len(person),):
        raise ValueError("The adult record flags must align to the spine's people.")
    health = pd.to_numeric(person["health1"], errors="coerce").fillna(0).to_numpy()
    condit = pd.to_numeric(person["condit"], errors="coerce").fillna(0).to_numpy()
    bad_health = int((adult & ~np.isin(health, (1, 2))).sum())
    if bad_health:
        raise ValueError(
            f"{bad_health} adult row(s) carry a HEALTH1 outside 1 (yes) and 2 (no)."
        )
    ill = adult & (health == 1)
    not_asked = ill & (condit == 0) if blank_reads_not_asked else np.zeros_like(ill)
    bad_condit = int(
        (ill & ~not_asked & ~np.isin(condit, tuple(FRS_CONDITION_LIMITS_CODES))).sum()
    )
    if bad_condit:
        raise ValueError(
            f"{bad_condit} adult row(s) with a long-standing illness carry a "
            "CONDIT outside the variable listing's codes 1 to 3."
        )
    asked_otherwise = int((~ill & (condit != 0)).sum())
    if asked_otherwise:
        raise ValueError(
            f"{asked_otherwise} row(s) carry a CONDIT without a long-standing "
            "illness (HEALTH1 1), which the questionnaire asks it after."
        )
    out = np.full(len(person), FRS_CONDITION_NOT_ASKED, dtype=object)
    out[adult & ~ill] = FRS_CONDITION_NONE
    for code, label in FRS_CONDITION_LIMITS_CODES.items():
        out[ill & (condit == code)] = label
    return out


def frs_uc_carer_element(benefits: pd.DataFrame, pe_person: pd.DataFrame) -> np.ndarray:
    """Each person's carrier of DWP's carer element on a linked UC claim.

    BENEFITS.UCCAREEL (``FRS_UC_CARER_ELEMENT_COLUMN``) comes from DWP's
    administrative record of the claim, on the claim's single UC row, coded 0
    or 1, and is read only where the claim has a linked record (UCSTART,
    kept as ``ucstart_raw``, present). The UC row's person carries NONE or
    CARER, or NOT_LINKED for a claim without one, and every other person
    NOT_LINKED. A second UC row on one benefit unit, another code on a linked
    claim, or a UC row whose person isn't on the spine is refused rather than
    guessed (microcosm#1095, A3 (f)).
    """

    return _frs_uc_admin_claim_status(
        benefits,
        pe_person,
        column="uccareel",
        codes=FRS_UC_CARER_ELEMENT_CODES,
        carrier="UC carer element",
        known="the 0 and 1 the carrier reads",
        linked_by_start=True,
    )


def frs_uc_housing_element_status(
    benefits: pd.DataFrame, pe_person: pd.DataFrame
) -> np.ndarray:
    """Each person's carrier of DWP's housing costs element on a linked UC claim.

    BENEFITS.UCHOUSEL (``FRS_UC_HOUSING_ELEMENT_COLUMN``) is the weekly housing
    element in the claim's award statement, on the claim's single UC row, read
    only where the claim has a linked record (UCSTART, kept as ``ucstart_raw``,
    present). The UC row's person carries PAID for a positive amount, NONE for
    zero, or NOT_LINKED for a claim without a linked record or without an
    amount, as the other admin UC carriers read a blank (the 2024-25 file
    records one on every linked claim), and every other person NOT_LINKED.
    A negative amount on a linked claim, a second UC row on one benefit
    unit, or a UC row whose person isn't on the spine is refused rather
    than guessed (B1 of microcosm#1710). The refusals count the rows, never
    naming one.
    """

    for column in ("uchousel", "ucstart_raw"):
        if column not in benefits.columns:
            raise KeyError(
                "The UC housing element carrier needs the FRS column "
                f"benefits.{column.removesuffix('_raw')}."
            )
    uc_rows = benefits.loc[
        _number(benefits, "benefit").isin(BENEFIT_CODES["universal_credit"])
    ]
    start = pd.Series(uc_rows["ucstart_raw"], dtype="string").str.strip()
    linked = (start.notna() & (start != "")).to_numpy()
    amounts = _raw_number(uc_rows, "uchousel").to_numpy(dtype=float)
    negative = int((linked & (amounts < 0)).sum())
    if negative:
        raise ValueError(f"{negative} linked UC claim(s) carry a negative UCHOUSEL.")
    all_amounts = _raw_number(benefits, "uchousel")
    paid = all_amounts.where(all_amounts.isna(), (all_amounts > 0).astype(float))
    return _frs_uc_admin_claim_status(
        benefits.assign(uchousel_paid=paid),
        pe_person,
        column="uchousel_paid",
        codes=FRS_UC_HOUSING_ELEMENT_CODES,
        carrier="UC housing element",
        known="NONE and PAID",
        linked_by_start=True,
    )


def frs_dwp_carer_care_hours(
    pe_person: pd.DataFrame, *, strict: bool = False
) -> tuple[np.ndarray, dict[str, object]]:
    """``care_hours`` with DWP's UC carer element applied (:data:`FRS_DWP_CARER_RULE`).

    ``pe_person`` carries ``care_hours``, ``carers_allowance_reported``,
    ``is_claimant_or_partner``, the person's benefit unit and household,
    :data:`FRS_UC_CARER_ELEMENT_COLUMN`, :data:`FRS_UC_LCW_STATUS_COLUMN` and
    the reported benefits the LCWRA proxy reads (:func:`frs_lcwra_proxy`,
    which ``strict`` makes refuse a missing one). The
    evidence gives the claims and the people raised in rounded counts and
    support bands, withheld where one or two households carry them, split by
    whether the survey recorded no care or care below the line, with the
    raises that went to the partner of the UC row's person and the LCWRA
    claims where the proxy moved the raise or flags every claimant.
    """

    hours = pe_person["care_hours"].to_numpy(dtype=np.float64).copy()
    benunits = pe_person["person_benunit_id"].to_numpy()
    # Each person's own household is their true source: the spine has no
    # copies yet (microcosm#931).
    households = own_source_households(pe_person)
    adult = pe_person["is_claimant_or_partner"].to_numpy(dtype=bool)
    reported = (
        pd.to_numeric(pe_person["carers_allowance_reported"], errors="coerce")
        .fillna(0.0)
        .to_numpy()
        > 0
    )
    carer_row = pe_person[FRS_UC_CARER_ELEMENT_COLUMN].astype(str).to_numpy() == "CARER"
    lcwra_claim = carer_row & (
        pe_person[FRS_UC_LCW_STATUS_COLUMN].astype(str).to_numpy() == "LCWRA"
    )
    proxy = frs_lcwra_proxy(pe_person, strict=strict)
    at_line = adult & ((hours >= FRS_DWP_CARER_CARE_HOURS) | reported)
    covered = np.isin(benunits, benunits[at_line])
    claimants: dict[object, list[int]] = {}
    for row in np.flatnonzero(adult):
        claimants.setdefault(benunits[row], []).append(int(row))

    def more_care(rows: list[int], uc_row: int) -> int:
        # The one who reports more care hours; the UC row's person, then the
        # first in row order, on a tie.
        return max(rows, key=lambda row: (hours[row], row == uc_row))

    raised = np.zeros(len(hours), dtype=bool)
    proxy_moved = np.zeros(len(hours), dtype=bool)
    proxy_flags_every_claimant = np.zeros(len(hours), dtype=bool)
    for uc_row in np.flatnonzero(carer_row & ~covered):
        uc_row = int(uc_row)
        rows = claimants.get(benunits[uc_row]) or [uc_row]
        chosen = more_care(rows, uc_row)
        if lcwra_claim[uc_row]:
            unflagged = [row for row in rows if not proxy[row]]
            if not unflagged:
                proxy_flags_every_claimant[uc_row] = True
            elif proxy[chosen]:
                chosen = more_care(unflagged, uc_row)
                proxy_moved[uc_row] = True
        raised[chosen] = True
    before = hours[raised]
    hours[raised] = FRS_DWP_CARER_CARE_HOURS

    def counted(selected: np.ndarray) -> object:
        held = len(set(households[selected].tolist()))
        if 0 < held < UK_DISCLOSURE_FLOOR:
            return UK_WITHHELD
        return rounded_count(int(selected.sum()))

    def cell(selected: np.ndarray) -> dict[str, object]:
        return {
            "people": counted(selected),
            "support": support_band(len(set(households[selected].tolist()))),
        }

    no_care = np.zeros(len(hours), dtype=bool)
    below = np.zeros(len(hours), dtype=bool)
    no_care[np.flatnonzero(raised)[before == 0]] = True
    below[np.flatnonzero(raised)[before > 0]] = True
    evidence: dict[str, object] = {
        "carrier": FRS_UC_CARER_ELEMENT_COLUMN,
        "hours": FRS_DWP_CARER_CARE_HOURS,
        "rule": FRS_DWP_CARER_RULE,
        "carer_element_claims": cell(carer_row),
        "raised": cell(raised),
        "raised_from_no_care": cell(no_care),
        "raised_from_below_the_line": cell(below),
        "raised_the_partner_of_the_uc_rows_person": cell(raised & ~carer_row),
        "lcwra_claims": cell(lcwra_claim & ~covered),
        "lcwra_claims_the_proxy_moved": cell(proxy_moved),
        "lcwra_claims_the_proxy_flags_every_claimant": cell(proxy_flags_every_claimant),
    }
    return hours, evidence


def frs_lcwra_proxy(pe_person: pd.DataFrame, *, strict: bool = False) -> np.ndarray:
    """policyengine-uk's ``uc_limited_capability_for_WRA`` proxy, on the spine's stored inputs.

    The engine's formula: ``is_disabled_for_benefits``, which frs_disability
    sets from any reported disability benefit or ESA, unless the person's own
    ESA award lacks the support component (``esa_includes_support_component``
    false; it is false only for a person with such an award). Y1
    (uc_limited_capability) keeps this proxy for the claimants it flags on a
    claim DWP records with LCWRA.

    A reported column the frame lacks counts as no benefit, and a missing
    ``esa_includes_support_component`` as an award with it, which suits a test's
    partial frame. With ``strict`` (the spine's call, which has every column
    once ``_add_benefits`` has run) a missing column is refused instead, as the
    build refuses a missing VAR3, so a renamed column cannot quietly stop the
    proxy's skip (microcosm#1583's review).
    """

    # frs_disability imports this module, so its columns are read here.
    from microcosm.build.uk_runtime.frs_disability import (
        UK_DISABILITY_FLAG_REPORTED_COLUMNS,
    )

    if strict:
        missing = [
            column
            for column in (
                *UK_DISABILITY_FLAG_REPORTED_COLUMNS,
                "esa_includes_support_component",
            )
            if column not in pe_person
        ]
        if missing:
            raise ValueError(
                f"The LCWRA proxy needs the reported benefit columns {missing}, "
                "which the spine's person table does not carry."
            )
    total = np.zeros(len(pe_person), dtype=np.float64)
    for column in UK_DISABILITY_FLAG_REPORTED_COLUMNS:
        if column in pe_person:
            total += (
                pd.to_numeric(pe_person[column], errors="coerce").fillna(0.0).to_numpy()
            )
    support = (
        pe_person["esa_includes_support_component"].to_numpy(dtype=bool)
        if "esa_includes_support_component" in pe_person
        else np.ones(len(pe_person), dtype=bool)
    )
    return (total > 0) & support


def _frs_uc_admin_claim_status(
    benefits: pd.DataFrame,
    pe_person: pd.DataFrame,
    *,
    column: str,
    codes: Mapping[int, str],
    carrier: str,
    known: str,
    linked_by_start: bool = False,
) -> np.ndarray:
    """One admin UC column of the claim's single UC row, as a person carrier.

    With ``linked_by_start`` the column is read only on a claim whose UCSTART
    (``ucstart_raw``) is present, the linked claims, and every other claim is
    NOT_LINKED.
    """

    if column not in benefits.columns:
        raise KeyError(f"The {carrier} carrier needs the FRS column benefits.{column}.")
    if linked_by_start and "ucstart_raw" not in benefits.columns:
        raise KeyError(f"The {carrier} carrier needs the FRS column benefits.ucstart.")
    uc_rows = benefits.loc[
        _number(benefits, "benefit").isin(BENEFIT_CODES["universal_credit"])
    ]
    if uc_rows["benunit_id"].duplicated().any():
        raise ValueError(
            f"A benefit unit has two FRS UC rows; {column.upper()} is read as "
            "one claim's status."
        )
    values = _raw_number(uc_rows, column)
    if linked_by_start:
        start = pd.Series(uc_rows["ucstart_raw"], dtype="string").str.strip()
        values = values.where((start.notna() & (start != "")).to_numpy())
    unknown = values.notna() & ~values.isin(list(codes))
    if unknown.any():
        raise ValueError(
            f"FRS {column.upper()} codes outside {known}: "
            f"{sorted(values[unknown].unique().tolist())}."
        )
    status = pd.Series(
        values.map(codes).fillna(FRS_UC_LCW_NOT_LINKED).to_numpy(),
        index=uc_rows["person_id"].to_numpy(),
    )
    person_ids = pe_person["person_id"].to_numpy()
    absent = ~np.isin(status.index.to_numpy(), person_ids)
    if absent.any():
        raise ValueError(
            f"{int(absent.sum())} FRS UC row(s) name a person the spine does not hold."
        )
    return status.reindex(person_ids, fill_value=FRS_UC_LCW_NOT_LINKED).to_numpy(
        dtype=object
    )


def uc_gainful_self_employment(
    self_employed_main_job: Any, self_employment_income: Any, employment_income: Any
) -> np.ndarray:
    """Whether each person is in gainful self-employment for Universal Credit.

    UC Regs 2013 reg 64(a) asks whether the person carries on a trade as their
    main employment. DWP's Advice for Decision Making starts from hours (H4031)
    but lets earnings outweigh them (H4034). So the flag holds for a
    self-employed main job (FRS EMPSTATI 3 or 4) whatever its profit, since a
    trade at a loss or breaking even is still carried on (H4013, H4054,
    H4503), and for a side trade whose profit is above the person's employment
    income (uk-data#525). It overrides the engine's default, which reads any
    nonzero self-employment income as gainful. The flag is fixed at the
    survey-year (or SPI-drawn) incomes: uprating reprices the two incomes by
    different indices, and the flag does not follow.
    """

    profit = np.asarray(self_employment_income, dtype=float)
    pay = np.asarray(employment_income, dtype=float)
    main_job = np.asarray(self_employed_main_job, dtype=bool)
    return main_job | ((profit > 0) & (profit > pay))


#: FRS yes code for the local-authority registration questions (SPCREG1-3).
FRS_REGISTERED_YES = 1
#: FRS period codes (SN 9563 code frame) for an amount reported per calendar
#: month and per year.
FRS_PERIOD_CALENDAR_MONTH = 5
FRS_PERIOD_YEAR = 52
#: A calendar-month access-fund award is read as annual only when it
#: annualises to more than this multiple of the largest annual-coded award, so
#: a large but plausible monthly payment is left as reported.
ACCESS_FUND_MONTHLY_REPAIR_MULTIPLE = 2.0


def access_fund_annual(
    person: pd.DataFrame, evidence: dict[str, object] | None = None
) -> pd.Series:
    """Annual access-fund award, with one period-code repair.

    The FRS weeklyises ``ACCSSAMT`` from the reported amount and its period
    code ``ACCSSPD``, and the spine annualises it. An access-fund award is paid
    per academic year or term, and on the 2024-25 tab the calendar-month
    amounts run up to the size of a whole annual award: read as monthly, such
    an award annualises to more than ten times every award the survey records
    as annual (microcosm#1095, from the review of #1100). So a calendar-month
    award (code 5) that annualises to more than
    ``ACCESS_FUND_MONTHLY_REPAIR_MULTIPLE`` times the largest award the same
    tab records as annual (code 52) is read as the annual award: its
    per-period amount, ``ACCSSAMT`` x 52/12. On the 2024-25 tab that repairs
    fewer than 10 awards and leaves large but plausible monthly payments as
    reported. Every other award stays as the FRS weeklyised it, including the
    few with no period code on the tab. The threshold moves
    with the tab's largest annual-coded award, so a tab with calendar-month
    awards but no annual-coded award refuses rather than repair nothing
    silently, and so does a tab without the ``ACCSSPD`` column, since the rule
    cannot be applied to either.

    ``evidence``, when given, records the paid awards by period code, the
    annual threshold (``None`` when no award is paid) and how many awards
    were repaired, for the stage's checkpoint evidence.
    """

    amount = _positive(person, "accssamt")
    annual = amount * WEEKS_IN_YEAR
    paid = amount > 0
    record: dict[str, object] = {
        "paid_awards": int(paid.sum()),
        "annual_coded_awards": 0,
        "calendar_month_awards": 0,
        "repair_multiple": ACCESS_FUND_MONTHLY_REPAIR_MULTIPLE,
        "repair_threshold_annual": None,
        "repaired_awards": 0,
    }
    if evidence is not None:
        evidence.update(record)
    if not bool(paid.any()):
        return annual
    if "accsspd" not in person.columns:
        raise KeyError("FRS access fund needs the period code ACCSSPD beside ACCSSAMT.")
    period = _raw_number(person, "accsspd")
    annual_coded = paid & period.eq(FRS_PERIOD_YEAR)
    calendar_month = paid & period.eq(FRS_PERIOD_CALENDAR_MONTH)
    if not bool(annual_coded.any()):
        if bool(calendar_month.any()):
            raise ValueError(
                "FRS access fund has calendar-month awards (ACCSSPD 5) but no "
                "annual-coded award (ACCSSPD 52), so the calendar-month repair "
                "has no threshold on this tab."
            )
        return annual
    threshold = ACCESS_FUND_MONTHLY_REPAIR_MULTIPLE * float(annual[annual_coded].max())
    implausible = calendar_month & annual.gt(threshold)
    if evidence is not None:
        evidence.update(
            annual_coded_awards=int(annual_coded.sum()),
            calendar_month_awards=int(calendar_month.sum()),
            repair_threshold_annual=threshold,
            repaired_awards=int(implausible.sum()),
        )
    return annual.where(~implausible, amount * 52 / 12)


#: The Water Charges Reduction Scheme's maximum reduction, 2021-27. A council
#: tax reduction recipient's charges fall by R = 35 x (A/B) - D percentage
#: points of the gross charge, unless R < 0, on top of the council tax status
#: discount D, where A is the reduction and B the council tax before it, after
#: discounts (Scottish Government, "Water services - charging principles: 2021
#: to 2027", Annex A): the combined reduction is the larger of D and 35% x A/B.
SCOTTISH_WATER_CHARGES_REDUCTION_MAXIMUM = 0.35
#: Share of the gross charges a full council tax reduction recipient without a
#: status discount pays, and the share DWP's CTANNUAL carries for every
#: recipient, which ``frs_council_tax`` nets (uk-data#499, microcosm#1095).
SCOTTISH_WATER_CHARGES_REDUCTION_RECIPIENT_SHARE = (
    1.0 - SCOTTISH_WATER_CHARGES_REDUCTION_MAXIMUM
)
#: FRS 2024-25 CT25D50D codes to the status discount they record, for
#: households with CTDISC 1 (SN 9563 variable listing).
FRS_STATUS_DISCOUNT_BY_CODE = {1: 0.25, 2: 0.5}
#: The FRS vintages whose tape leaves a few Scottish households with a gross
#: sewerage charge and no gross water bill, and still carries the final
#: charges after discount (CWATAMT, CSEWAMT), which those households pay
#: (microcosm#1765, María's ruling of 1 December 2026).
FRS_SCOTTISH_WATER_FINAL_CHARGE_VINTAGES = frozenset({"2022_23", "2023_24"})
SCOTTISH_WATER_AND_SEWERAGE_RAW_COLUMNS = (
    "cwatamt1",
    "csewamt1",
    "cwatamtd",
    "ctdisc",
    "ct25d50d",
    "ctreb",
)


def scottish_water_and_sewerage_weekly(
    household: pd.DataFrame, *, final_charge_where_unbilled: bool = False
) -> pd.Series:
    """Weekly Scottish water + sewerage charge the household pays.

    Scotland is not asked ``WATSEWRT`` — its water and sewerage charges ride on
    the council tax bill — so the amount is assembled from the council-tax
    water/sewerage cells.

    FRS 2024-25 retired the two cells the incumbent used. ``CWATAMT``/
    ``CSEWAMT`` ("Wat./Sew. Charge: Final value after discount") are still
    present as headers but carry no data at all in this vintage, and the FRS
    replaced them with the derived ``CWATAMT1``/``CSEWAMT1`` ("Weeklyised gross
    annual dom. water/sew. charge on bill", Scotland only, "DV created in
    2024-25 as variable was removed from the dataset for 2024-25" — SN 9563
    ``9563_dv_summary_2425.xlsx``).

    The household pays the gross charges less the status discount its council
    tax records, which applies to the water and sewerage charges too (25% or
    50%: ``CTDISC`` 1 with ``CT25D50D`` 1 or 2). For a council tax reduction
    recipient (``CTREB`` 1) the Water Charges Reduction Scheme tops that
    discount up to ``SCOTTISH_WATER_CHARGES_REDUCTION_MAXIMUM`` of the gross
    charges, so a recipient pays the gross charges less the larger of its
    discount and 35% (uk-data#499, microcosm#1095). ``CWATAMTD`` ("Deriv
    Council Tax water charge -Scot") is not that amount: on the 2024-25 tab it
    sits at a median 0.83 of the gross water charge for undiscounted
    non-recipients and 0.87 for undiscounted recipients, so it is read only
    where no gross water cell exists.

    The scheme's 35% tapers with the share A/B of the council tax the
    reduction covers, but every recipient here takes the full-reduction case,
    A/B = 1. 86% of Scotland's recipients receive full council tax reduction
    (Council Tax Reduction in Scotland 2024-25, March 2025, average award
    GBP 16.55 a week), while none of the 234 Scottish recipients with a
    recorded ``CTREBAMT`` on the 2024-25 tab pays nothing after it (19% of
    English recipients do) and their recorded amounts have a median of GBP 6 a
    week, so the recorded amount cannot carry the share.

    Every value is weeklyised (all the amount cells sit in the FRS "weekly
    variables" listing), so callers apply ``WEEKS_IN_YEAR`` themselves.

    ``final_charge_where_unbilled`` is the rule of the vintages in
    :data:`FRS_SCOTTISH_WATER_FINAL_CHARGE_VINTAGES` (microcosm#1765): a
    household with a gross sewerage charge and no gross water bill pays its
    final water and sewerage charges after discount, ``CWATAMT`` plus
    ``CSEWAMT`` (weekly variables, empty on the 2024-25 tab). One whose final
    charges are empty too still refuses.

    On the 2024-25 tab the domain splits cleanly: 1,641 Scottish households
    carry a positive gross water charge; 22 carry a recorded ``CWATAMTD``
    with no gross bill cell, and their ``CSEWAMT1`` is zero, so they pay the
    recorded water charge; 21 carry no council-tax cells at all and fall to
    zero.
    """

    missing = sorted(set(SCOTTISH_WATER_AND_SEWERAGE_RAW_COLUMNS) - set(household))
    if missing:
        raise KeyError(f"Scottish water assembly needs raw household cells {missing}.")
    water_gross = _positive(household, "cwatamt1")
    sewerage_gross = _positive(household, "csewamt1")
    billed = water_gross > 0
    # A household with no gross water bill carries no gross sewerage either,
    # so its recorded CWATAMTD is the whole charge. That claim is a property
    # of the vintage, not of the code — so it is asserted, and a vintage that
    # breaks it refuses at build time instead of mixing the two bases.
    unbilled_sewerage = ~billed & (sewerage_gross > 0)
    unbilled_charge = _positive(household, "cwatamtd")
    if final_charge_where_unbilled:
        final = _positive(household, "cwatamt") + _positive(household, "csewamt")
        pays_final = unbilled_sewerage & (final > 0)
        unbilled_charge = unbilled_charge.where(~pays_final, final)
        unbilled_sewerage = unbilled_sewerage & ~pays_final
    if bool(unbilled_sewerage.any()):
        raise ValueError(
            "Scottish water assembly: "
            f"{int(unbilled_sewerage.sum())} household(s) carry a gross sewerage "
            "charge (CSEWAMT1 > 0) with no gross water bill (CWATAMT1 == 0), so "
            "their charge cannot be assembled on one basis; this vintage needs "
            "an adjudicated rule for these households."
        )
    discount = (
        _number(household, "ct25d50d")
        .map(FRS_STATUS_DISCOUNT_BY_CODE)
        .where(_number(household, "ctdisc") == 1, 0.0)
        .fillna(0.0)
    )
    reduction = np.where(
        _number(household, "ctreb") == 1,
        np.maximum(discount, SCOTTISH_WATER_CHARGES_REDUCTION_MAXIMUM),
        discount,
    )
    paid = (water_gross + sewerage_gross) * (1.0 - reduction)
    return pd.Series(np.where(billed, paid, unbilled_charge), index=household.index)


def _reject_nan(frame: pd.DataFrame, entity: str) -> None:
    if frame.isna().any().any():
        bad = sorted(frame.columns[frame.isna().any()].tolist())
        raise ValueError(f"FRS spine {entity} produced NaN column(s): {bad}.")


artifact_by_table = _artifact_by_table
read_pinned_tab = _read_pinned_tab
normalize_ids = _normalize_ids
sum_to_entity = _sum_to_entity
map_codes = _map_codes
number = _number
raw_number = _raw_number
positive = _positive
reject_nan = _reject_nan
