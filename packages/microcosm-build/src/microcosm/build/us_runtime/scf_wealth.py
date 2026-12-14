"""SIPP/SCF-blended financial assets and SCF-anchored household net worth.

Without this stage the published dataset stores none of the liquid-asset
input columns SSI's resource test reads, so each silently takes the
engine's 0 default: ``bank_account_assets``, ``stock_assets``, and
``bond_assets`` are absent, ``ssi_countable_resources`` (which sums exactly
these three per ``gov.ssa.ssi.eligibility.resources.countable``) computes 0
for every record, ``meets_ssi_resource_test`` is universally true, and every
SSI resource-limit reform silently scores $0. That is the failure of
microcosm issues #356/#368 (the dropped-column counterpart of #278's zeroed
input bases).

The three person columns are the SSI countable-resource leaves in
PolicyEngine-US (``bank_account_assets`` / ``stock_assets`` / ``bond_assets``).
Microcosm issue #374 restores the retired enhanced-CPS source blend: each
recipient household makes one seeded 50/50 source draw, then receives its full
three-leaf vector from either the Federal Reserve Survey of Consumer Finances
2022 or Census SIPP 2023. Leaves are never mixed within a household. SIPP
restores the realistic low liquid-asset mass absent from the SCF-only stage.

The SCF side uses the public summary extract (``rscfp2022.dta``) and the
regime-gated weighted QRF (``microcosm.fit.QRF``). Its targets exactly match
archived commit ``42ed5d45`` (``utils/asset_imputation.py``):

- ``bank_account_assets`` ← SCF ``liq`` (checking, savings, money-market,
  call accounts).
- ``stock_assets`` ← SCF ``stocks`` + ``nmmf`` (directly-held stock plus
  stock/non-money-market mutual funds — the one code-level summation the
  canonical pipeline applies).
- ``bond_assets`` ← SCF ``bond`` (directly held tax-exempt, mortgage-backed,
  U.S. government and agency, and corporate and foreign bonds). Bond funds
  are in ``nmmf``, so they land in ``stock_assets``; U.S. savings bonds are
  the SCF's separate ``savbnd``, which no liquid leaf reads (the balance
  sheet counts it in ``scf_other_financial_assets``).

The SCF QRFs share eight predictors: age, sex, race, marriage, own children,
employment income, interest/dividend income, and Social Security/pension
income. SCF-side values are ``age``, ``hhsex``, ``racecl5``, ``married``,
``kids``, ``wageinc``, ``intdivinc``, and ``ssretinc``; ``wgt`` is the survey
weight. Missing-data sentinels (-1, -7, -8, -9) become 0 at the source boundary.
The financial-asset QRF adds one income predictor (microcosm#1712):
business, farm and rental income (SCF ``bussefarminc``: Schedule C, E and F
income). Without it a family whose wage, interest and pension income is low but
whose business or rental income is not looks poor to the model, and the SCF half drew more liquid wealth for low-income families
than the SCF itself reports. The balance-sheet QRF below uses the same nine.

The SIPP side is the SHA-pinned ``pu2023.csv`` artifact and December
(``MONTHCODE == 12``) person records. It maps the three leaves directly from
``TVAL_BANK`` / ``TVAL_STMF`` / ``TVAL_BOND``. Its predictor mapping matches
the *final* asset QRF at ``42ed5d45``: employment, interest, dividend, rental,
Social Security, retirement, non-SSI income, age, sex, marriage, under-18
count, under-6 count, and household size. That is the reviewed 13-field mapping,
not the later ten-field shorthand quoted in #374. The pinned 2023 bytes plus
the final 13-field transform are intentional: the archived commit had already
changed its default file to ``pu2024.csv``, while #374 explicitly names the
earlier 2023 donor. See :mod:`microcosm.build.us_runtime.sipp_financial_assets`
for the exact annualization, target-quality masks, and target-balanced cap.

Grain is one three-leaf draw per household, carried by its reference person, the
member with the lowest line number (usually, not always, the CPS householder,
who carries ``home_equity``); every other member receives $0 from either source. This is the explicit #374
contract and fixes a literal archive asymmetry: archived
``combine_sipp_and_scf_financial_assets`` zeroed non-reference SCF values but
left person-level SIPP predictions in place. Microcosm applies the requested
reference-person carry to both sources. The selector consumes the build seed
and period; the archive instead used an unseeded stable hash of period and
household id. Using the stage seed is likewise an explicit #374 requirement.

Pre-blend measured baseline (retained for comparison): the microcosm #368
acceptance probe (seed 0, PolicyEngine-US 1.764.6) overlaid the former SCF-only
stage onto the Build H dense frame. ``ssi_countable_resources`` became nonzero
for 40.3% of people versus 42.5% in the dense-native reference, and the 2026
$10k/$20k reform scored +$9.7B versus the dense-native +$1.6B. Those figures
predate this #374 SIPP blend. Two effects explained the gap:

1. The probe overlays assets onto a frame whose weights were already calibrated
   with *no* assets, so the SSI caseload was absorbed by the weight solve;
   #356 requires the asset restore to ship with an SSI-target refit. Post-hoc
   asset overlays on microcosm are documented to land at baseline 3.0-4.0M and a
   $10k/$20k delta of +$9-26B (#356) — this probe's +$9.7B sits in that band.
   The stage itself runs in-build *before* calibration (the correct location),
   so a full certified rebuild re-solves the weights with assets present.
2. The probe used the former SCF-only draw, assigning more liquid wealth to the
   SSI-marginal population than the SIPP+SCF construction now shipped here.

The nonzero *incidence* already matches the dense-native reference (40.3% vs
42.5%); the gap is amount and calibration, not the grain.

Household ``net_worth`` is the signed sum of a drawn household balance sheet
(microcosm#49), not a draw of its own. After the liquid leaves are chosen, a
second chained SCF QRF draws the other 14 balance-sheet components
(:data:`SCF_BALANCE_SHEET_COMPONENTS`): primary residence and its debt,
retirement accounts, business equity, other residential real estate and its
debt, nonresidential real-estate equity, vehicles and their debt, education
and credit-card debt, and residual other financial assets, other nonfinancial
assets and other debt. With the three liquid leaves they cover every term of
the summary extract's ``networth = asset - debt`` identity. The draw
conditions on the nine asset predictors, the recipient's owner and mortgage
flags (household ``tenure_type`` and the householder's
``spm_unit_tenure_type``), and the household's own liquid leaves, from
whichever source supplied them. A non-owner gets no home value and no
mortgage; an owner without a mortgage gets no mortgage. ``net_worth`` is then
the liquid leaves plus the drawn assets minus the drawn debts, so a household
can no longer hold more liquid assets than its whole net worth unless its
other debts exceed its other assets. The stage writes three of the components
PolicyEngine-US programs read: ``home_equity`` (residence value less its debt,
on the householder, ``is_household_head``), ``household_business_assets_equity`` and
``household_other_real_estate_equity`` (other residential value less its debt,
plus nonresidential equity). The rest stay inside ``net_worth``: the vehicle,
student-loan and PUF mortgage stages own those inputs, and the residual terms
have no PolicyEngine-US variable. Before microcosm#49, ``net_worth`` was a
direct signed QRF draw from SCF ``networth`` on the shared eight predictors,
which kept the archive's anchor (``42ed5d45``) but drew it independently of
the liquid leaves. Indebted households may have negative net worth; it is
never clipped.

Healing behavior: liquid leaves a frame already carries (all three present,
finite and not all constant, with the matching blend audit when a SIPP donor
is supplied) pass through untouched. Supplying a SIPP donor to an old SCF-only
frame (no audit) redraws the three leaves, and so does an audit that names
another SCF predictor set; a constant asset surface is likewise healed. The
household balance sheet is drawn on every call, on the leaves, tenure and
predictors the frame then carries; the draw is seeded, so drawing it again on
an unchanged frame writes the same values.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import SourceStageSpec, load_source_manifest
from microcosm.build.us_runtime.eligibility_inputs import (
    _own_children_in_household,
)
from microcosm.build.us_runtime.housing_inputs import (
    _HOUSEHOLD_TENURE_VALUES,
    _SPM_TENURE_VALUES,
    _decode_text_series,
)
from microcosm.build.us_runtime.sipp_financial_assets import (
    SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_ID_PARTS,
    SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_TYPE,
    SIPP_2023_FINANCIAL_ASSET_DONOR_REVISION,
    SIPP_2023_FINANCIAL_ASSET_DONOR_SHA256,
    SIPP_2023_FINANCIAL_ASSET_DONOR_SIZE_BYTES,
    SIPP_FINANCIAL_ASSET_MODEL_PREDICTORS,
    SIPP_FINANCIAL_ASSET_SOURCE_COLUMNS,
    SIPP_FINANCIAL_ASSET_TARGET_ALLOCATION_COLUMNS,
    SIPP_FINANCIAL_ASSET_TARGET_SOURCE_COLUMNS,
    impute_us_sipp_financial_assets,
    recipient_household_snap_reported,
)
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "BALANCE_SHEET_AUDIT_KEY",
    "SCF_BALANCE_SHEET_COMPONENTS",
    "SCF_BALANCE_SHEET_PREDICTORS",
    "SCF_BALANCE_SHEET_TENURE_PREDICTORS",
    "US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS",
    "US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS",
    "SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256",
    "SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR",
    "SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS",
    "SCF_2022_SUMMARY_EXTRACT_MEMBER",
    "SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256",
    "SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256",
    "SCF_2022_SUMMARY_EXTRACT_READ_ATTR",
    "SCF_2022_SUMMARY_EXTRACT_URL",
    "SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256",
    "SCF_FINANCIAL_ASSET_INCOME_PREDICTORS",
    "SCF_FINANCIAL_ASSET_PREDICTORS",
    "SCF_FINANCIAL_ASSET_TARGET_COMPONENTS",
    "SCF_WEALTH_PREDICTORS",
    "FINANCIAL_ASSET_BLEND_AUDIT_KEY",
    "FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY",
    "US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS",
    "US_SCF_NET_WORTH_OUTPUT_COLUMNS",
    "US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS",
    "US_SCF_WEALTH_NONCONSTANT_PERSON_COLUMNS",
    "US_SCF_WEALTH_STAGE_NAME",
    "financial_asset_source_is_scf",
    "fetch_scf_2022_summary_extract",
    "impute_us_sipp_scf_financial_assets",
    "impute_us_scf_financial_assets",
    "balance_sheet_model_seed",
    "impute_us_scf_balance_sheet",
    "load_scf_2022_financial_asset_donor",
    "read_scf_2022_summary_extract",
    "require_pinned_scf_2022_summary_extract",
    "us_scf_wealth_signal_gate",
    "us_scf_wealth_stage_spec",
    "us_scf_wealth_summary",
    "with_us_scf_wealth_inputs",
]

US_SCF_WEALTH_STAGE_NAME = "scf_wealth"

#: One household chooses one source for its complete three-leaf vector.
FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY = 0.5
#: DataFrame ``attrs`` key carrying scalar diagnostics for the seeded blend.
FINANCIAL_ASSET_BLEND_AUDIT_KEY = "sipp_scf_financial_asset_blend"
#: Version of the blend audit record. Version 2: the SCF draw counts a head's
#: own children within the frame's household rather than within ``PH_SEQ``,
#: which repeats on the cloned frame (a PUF support clone shares its source's).
#: A carried draw from an earlier version used the overcounted predictor, so it
#: is redrawn. The audit covers the three asset leaves only. Version 3:
#: households reporting SNAP always take the SIPP draw (#1712), and the record
#: counts them. That change and version 2's were each first written as version
#: 2 on separate branches, so a version 2 record can lack either one; it is
#: redrawn. Version 4: the record digests each person's household, whether
#: they carry the leaves, their household's SNAP report and source, and the
#: leaves (``assignment_sha256``), so leaves carried past a changed SNAP report
#: or edited after the draw no longer match it (microcosm#49).
_FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION = 4
#: Every field a version-4 blend audit holds; the gate refuses any other
#: (:func:`_blend_audit_failures`), since it publishes the audit whole.
_FINANCIAL_ASSET_BLEND_AUDIT_FIELDS = frozenset(
    {
        "schema_version",
        "seed",
        "time_period",
        "scf_probability",
        "scf_predictors",
        "snap_reported_household_count",
        "household_count",
        "scf_household_count",
        "sipp_household_count",
        "scf_household_share",
        "scf_share_among_households_not_reporting_snap",
        "bank_low_tail_threshold",
        "scf_only_bank_low_tail_share",
        "blended_bank_low_tail_share",
        "scf_selected_bank_median",
        "sipp_selected_bank_median",
        "assignment_sha256",
    }
)

#: The manifest's name for the member who carries the three liquid leaves:
#: the lowest ``A_LINENO`` in the household, row order breaking ties
#: (:func:`_household_head_mask`). ``home_equity`` sits on the householder
#: (:func:`_balance_sheet_head`) instead.
_LIQUID_LEAF_CARRIER = "lowest_line_number_member"
#: The manifest step that puts the three liquid leaves on that member.
_LIQUID_LEAF_HEAD_CARRY: dict[str, object] = {
    "from_entity": "household",
    "to_entity": "person",
    "condition": _LIQUID_LEAF_CARRIER,
    "outputs": ["bank_account_assets", "bond_assets", "stock_assets"],
}
#: The blend step's normative statement of the SNAP override (microcosm#1712):
#: a household reporting SNAP takes the SIPP vector whatever its coin.
_BLEND_SIPP_REQUIRED_WHEN = "household_reports_snap"
#: Every normative field of the manifest's blend step, as the runtime applies
#: it: a seeded coin per household (seeded by the build seed and the period),
#: one source for all three leaves, and the SNAP override. The outputs keep
#: the manifest's order.
_SEEDED_HOUSEHOLD_BLEND_STEP: dict[str, object] = {
    "outputs": ["bank_account_assets", "bond_assets", "stock_assets"],
    "method": "seeded_household_source_block_blend",
    "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
    "one_source_per_household": True,
    "seed_from_build_config": True,
    "period_in_seed": True,
    "sipp_required_when": _BLEND_SIPP_REQUIRED_WHEN,
}
#: Derive fields outside the spec's normative surface (``sources.schema.json``
#: marks them ``documentation`` and ``operational``).
_NON_NORMATIVE_DERIVE_FIELDS = frozenset({"notes", "source"})

#: The Federal Reserve SCF 2022 public summary extract (SAS/Stata ``.dta``
#: inside a zip). The stage is fit on this fixed-vintage public file; the
#: source is declared in ``source_stages.json`` and ``US_DONORS`` with the
#: same citation.
SCF_2022_SUMMARY_EXTRACT_URL = (
    "https://www.federalreserve.gov/econres/files/scfp2022s.zip"
)
#: The Stata member inside the zip.
SCF_2022_SUMMARY_EXTRACT_MEMBER = "rscfp2022.dta"
#: SHA-256 of the downloaded zip and its extracted Stata member. The extract is
#: a fixed public artifact, so the build pins both digests and refuses any
#: payload that does not match — a silently reissued vintage cannot slip in
#: (the ``build_us_block_ladder_artifact._sha256`` provenance convention).
#: The Federal Reserve replaced the file on 2026-10-09, when it published the
#: 2025 SCF: the extract it serves states every dollar value in 2025 dollars,
#: and the original 2022-dollar file is no longer served (microcosm#1368). It
#: reissued the file again on 2026-11-18 (Last-Modified 15:38:13 GMT). These
#: pins are that reissue, checked against the Federal Reserve download on
#: 2026-11-30 (3,668,441-byte zip, 34,487,960-byte member). Compared through
#: :func:`read_scf_2022_summary_extract` with the original 2022-dollar member
#: on the 16 columns the wealth and auto-loan loaders read: the same 22,975
#: rows in the same (y1, yy1) order; the weight and the five demographic
#: columns equal; and the eight dollar columns, converted back to 2022
#: dollars, within 3.5e-16 relative of the original wherever the original is
#: nonzero, with weighted totals within 1.8e-16 relative. Neither file holds a
#: sentinel code in those 16 columns. The 20 balance-sheet component columns
#: (microcosm#49) were not in that comparison; in the pinned reissue no value
#: of theirs, of ``networth`` or of the four liquid columns equals a sentinel
#: code (checked 2026-12-10).
SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256 = (
    "474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79"
)
SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256 = (
    "ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a"
)
#: The member this module pinned on 2026-11-17, before that reissue, from the
#: 3,715,841-byte zip ``d4e139c6…`` (microcosm#1368 records that zip, served
#: with Last-Modified 2026-10-09). It also states dollars in 2025 dollars, so
#: a copy passed explicitly (``--scf-summary-extract``) is converted the same
#: way. The default fetch does not return it: it caches the reissue in a
#: folder of its own and leaves any copy of this member where it is. A release
#: build that fetches refuses it, and so does Route A's input check.
SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256 = (
    "6ff73d5206ed9344a955ba66f8edee2d9f74297188f03e823346413cfacfc4e0"
)
#: The original 2022-dollar member (pinned 2026-07-09, served until
#: 2026-10-09). A file with this digest is already in 2022 dollars and is read
#: as it is.
SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256 = (
    "6b8dd2d935a76ed225ddebc80fb2db22a467f0c80d9a1acaa67b4584aa4bafd1"
)
#: The republished extract's dollar values are the 2022 values times the
#: Fed's CPI-U-RS ratio for 2025 over 2022 (4789 / 4376), as its tables apply
#: it; dividing by the same ratio restores 2022 dollars (microcosm#1368).
SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR = 4789 / 4376
#: The extract's dollar columns that Microcosm reads: the asset and net-worth
#: targets and the four income predictors. Every other column read (weight,
#: age, sex, race, marital status, children, implicate keys) is not dollars.
SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS: tuple[str, ...] = (
    "liq",
    "stocks",
    "nmmf",
    "bond",
    "networth",
    "wageinc",
    "intdivinc",
    "ssretinc",
    "bussefarminc",
    # The balance-sheet components (microcosm#49).
    "houses",
    "mrthel",
    "retqliq",
    "bus",
    "oresre",
    "resdbt",
    "nnresre",
    "vehic",
    "veh_inst",
    "edn_inst",
    "ccbal",
    "cds",
    "savbnd",
    "cashli",
    "othma",
    "othfin",
    "othnfin",
    "oth_inst",
    "othloc",
    "odebt",
)
#: ``DataFrame.attrs`` key recording which extract was read and how.
SCF_2022_SUMMARY_EXTRACT_READ_ATTR = "scf_2022_summary_extract"
#: Federal Reserve econres rejects the default urllib user-agent (HTTP 403), so
#: the fetch presents a browser user-agent.
_SCF_HTTP_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

#: The PolicyEngine-facing person input columns this stage produces — the
#: three SSI countable-resource leaves (a real subset of the ``scf_wealth``
#: manifest stage's declared outputs).
US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS: tuple[str, ...] = (
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
)

#: The signed household-grain PolicyEngine input computed from the drawn
#: balance sheet (microcosm#49).
US_SCF_NET_WORTH_OUTPUT_COLUMNS: tuple[str, ...] = ("net_worth",)

#: Release gates require these person columns to carry signal (≥2 values).
US_SCF_WEALTH_NONCONSTANT_PERSON_COLUMNS: tuple[str, ...] = (
    US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
)
US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS: tuple[str, ...] = (
    US_SCF_NET_WORTH_OUTPUT_COLUMNS
)

#: Each output column and the SCF summary-extract components it sums
#: (retired pipeline @ 42ed5d45, ``utils/asset_imputation.py``).
SCF_FINANCIAL_ASSET_TARGET_COMPONENTS: dict[str, tuple[str, ...]] = {
    "bank_account_assets": ("liq",),
    "stock_assets": ("stocks", "nmmf"),
    "bond_assets": ("bond",),
}

#: The predictor columns the imputation conditions on, in the manifest's
#: declared order.
SCF_WEALTH_PREDICTORS: tuple[str, ...] = (
    "age",
    "is_female",
    "cps_race",
    "is_married",
    "own_children_in_household",
    "employment_income",
    "interest_dividend_income",
    "social_security_pension_income",
)

#: The income predictor the financial-asset QRF adds to the shared eight
#: (microcosm#1712). ``business_farm_rental_income`` is SCF ``bussefarminc``
#: (X5704 + X5714: Schedule C and F income plus Schedule E rent, royalty,
#: partnership, S-corp and trust income), signed. Capital gains and the SCF's
#: ``transfothinc`` items (X5716 unemployment and workers' compensation, X5718
#: child support and alimony, X5720 TANF, SNAP and SSI, and X5724 other
#: sources) stay out, so no means-tested benefit amount enters the draw.
SCF_FINANCIAL_ASSET_INCOME_PREDICTORS: tuple[str, ...] = (
    "business_farm_rental_income",
)
#: The financial-asset QRF's predictors, in the manifest's declared order.
SCF_FINANCIAL_ASSET_PREDICTORS: tuple[str, ...] = (
    *SCF_WEALTH_PREDICTORS,
    *SCF_FINANCIAL_ASSET_INCOME_PREDICTORS,
)

#: The household balance-sheet components drawn after the liquid leaves
#: (microcosm#49), in the order the chained QRF draws them. Each maps to the
#: SCF summary-extract columns it sums and its sign in net worth. With the
#: three liquid leaves (``liq``, ``stocks + nmmf``, ``bond``) they cover every
#: term of the extract's identity, per the Federal Reserve bulletin macro:
#: ``networth = fin + nfin - debt``, ``fin = liq + cds + nmmf + stocks + bond +
#: retqliq + savbnd + cashli + othma + othfin``, ``nfin = vehic + houses +
#: oresre + nnresre + bus + othnfin``, ``debt = mrthel + resdbt + othloc +
#: ccbal + install + odebt`` and ``install = veh_inst + edn_inst + oth_inst``.
#: ``bus`` and ``nnresre`` are net equity and may be negative; every other
#: column is a nonnegative value or balance.
SCF_BALANCE_SHEET_COMPONENTS: dict[str, tuple[tuple[str, ...], int]] = {
    "scf_primary_residence_value": (("houses",), 1),
    "scf_primary_residence_debt": (("mrthel",), -1),
    "scf_retirement_assets": (("retqliq",), 1),
    "scf_business_equity": (("bus",), 1),
    "scf_other_residential_real_estate_value": (("oresre",), 1),
    "scf_other_residential_real_estate_debt": (("resdbt",), -1),
    "scf_nonresidential_real_estate_equity": (("nnresre",), 1),
    "scf_vehicles_value": (("vehic",), 1),
    "scf_vehicle_debt": (("veh_inst",), -1),
    "scf_education_debt": (("edn_inst",), -1),
    "scf_credit_card_debt": (("ccbal",), -1),
    "scf_other_financial_assets": (("cds", "savbnd", "cashli", "othma", "othfin"), 1),
    "scf_other_nonfinancial_assets": (("othnfin",), 1),
    "scf_other_debt": (("oth_inst", "othloc", "odebt"), -1),
}
#: The balance-sheet components whose SCF columns are signed equity. Every
#: other component is a gross value or a debt balance, so none of its SCF
#: columns may be negative.
_SIGNED_BALANCE_SHEET_COMPONENTS = frozenset(
    {"scf_business_equity", "scf_nonresidential_real_estate_equity"}
)
#: Owner and mortgage flags the balance-sheet draw conditions on. SCF side:
#: ``houses > 0`` and ``mrthel > 0``. Recipient side: household
#: ``tenure_type`` (CPS ``H_TENURE``) and the householder's
#: ``spm_unit_tenure_type`` (CPS ``SPM_TENMORTSTATUS``).
SCF_BALANCE_SHEET_TENURE_PREDICTORS: tuple[str, ...] = (
    "is_homeowner",
    "has_mortgage",
)
#: The balance-sheet QRF's predictors: the nine asset predictors, the tenure
#: flags and the household's three liquid leaves, from whichever source
#: supplied them.
SCF_BALANCE_SHEET_PREDICTORS: tuple[str, ...] = (
    *SCF_FINANCIAL_ASSET_PREDICTORS,
    *SCF_BALANCE_SHEET_TENURE_PREDICTORS,
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
)
#: The household-grain PolicyEngine-US equity inputs the balance sheet writes.
US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS: tuple[str, ...] = (
    "household_business_assets_equity",
    "household_other_real_estate_equity",
)
#: The person-grain input the balance sheet writes on the householder.
US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS: tuple[str, ...] = ("home_equity",)
#: DataFrame ``attrs`` key carrying the balance-sheet draw's identity.
BALANCE_SHEET_AUDIT_KEY = "scf_household_balance_sheet"
_BALANCE_SHEET_AUDIT_SCHEMA_VERSION = 4
#: Every field a version-4 balance-sheet audit holds
#: (:func:`_balance_sheet_audit`); the gate refuses any other, since it
#: publishes the audit whole.
_BALANCE_SHEET_AUDIT_FIELDS = frozenset(
    {
        "schema_version",
        "seed",
        "head_selector",
        "predictors",
        "components",
        "household_count",
        "liquid_above_net_worth_count",
        "positive_residence_value_count",
        "liquid_sum",
        "net_worth_sum",
        "state_sha256",
        "component_sums",
    }
)
#: Household ``tenure_type`` values that mean the household owns its home.
_OWNER_TENURE_TYPES = frozenset({"OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"})
#: SPM-unit ``spm_unit_tenure_type`` value that means a mortgage is owed.
_MORTGAGE_SPM_TENURE_TYPE = "OWNER_WITH_MORTGAGE"
#: The manifest's balance-sheet component step. The terms are signed
#: (``bus`` and ``nnresre`` may be negative) and the loader reads them as the
#: extract reports them, checking instead that each row's terms sum to
#: ``networth`` within ``_DONOR_IDENTITY_TOLERANCE``; so the step neither
#: floors them nor replaces sentinel codes.
_BALANCE_SHEET_COMPONENT_STEP: dict[str, object] = {
    "outputs": ["balance_sheet_components", "tenure_flags"],
    "method": "signed_summary_extract_networth_terms",
    "net_worth_identity_column": "networth",
    "tenure_flags": {"is_homeowner": "houses > 0", "has_mortgage": "mrthel > 0"},
    "floor_negative_source_values": False,
    "replace_sentinels": False,
}
#: The manifest's identity step, stated exactly: the tenure zeros and the
#: formulas :func:`impute_us_scf_balance_sheet` applies after the chain.
_BALANCE_SHEET_IDENTITY_STEP: dict[str, object] = {
    "outputs": [
        "net_worth",
        "home_equity",
        "household_business_assets_equity",
        "household_other_real_estate_equity",
    ],
    "method": "household_balance_sheet_identity",
    "structural_zeros": {
        "scf_primary_residence_value": "is_homeowner == 0",
        "scf_primary_residence_debt": "has_mortgage == 0",
    },
    "identity_formulas": {
        "net_worth": (
            "bank_account_assets + stock_assets + bond_assets + sum(sign * component)"
        ),
        "home_equity": "scf_primary_residence_value - scf_primary_residence_debt",
        "household_business_assets_equity": "scf_business_equity",
        "household_other_real_estate_equity": (
            "scf_other_residential_real_estate_value - "
            "scf_other_residential_real_estate_debt + "
            "scf_nonresidential_real_estate_equity"
        ),
    },
}
#: The manifest step that puts ``home_equity`` on the householder only.
_HOME_EQUITY_HEAD_CARRY: dict[str, object] = {
    "from_entity": "household",
    "to_entity": "person",
    "condition": "is_household_head",
    "outputs": ["home_equity"],
}
#: Largest per-row gap, in dollars, the donor may show between the summed
#: components and SCF ``networth`` (conversion rounding only).
_DONOR_IDENTITY_TOLERANCE = 1.0
#: ``networth`` and the summary-extract columns its components sum. They are
#: signed dollars with no missing-data codes, so the dollar conversion divides
#: every value, even one equal to a sentinel code.
_SCF_SIGNED_BALANCE_SHEET_DOLLAR_COLUMNS = frozenset(
    {
        "networth",
        *(
            column
            for columns, _ in SCF_BALANCE_SHEET_COMPONENTS.values()
            for column in columns
        ),
    }
)

#: SCF summary-extract missing-data sentinels (manifest ``replace_sentinels``).
_SCF_SENTINELS: tuple[int, ...] = (-1, -7, -8, -9)

#: The Fed's macro moves 2021 income to 2022 dollars by CPI-U-RS 4315 / 3992
#: (bulletin.macro.txt, 2022 ``CPILAG``). Dividing a 2022-dollar income value
#: by it restores the survey's own units.
SCF_2022_INCOME_LAG_FACTOR = 4315 / 3992
#: Public-file codes in X5704 and X5714 (2022 codebook): -1 is "Nothing", and
#: -9 is a negative value masked because total income X5729 is negative (-2,
#: "negative value inferred", does not occur in 2022). The macro sets
#: ``BUSSEFARMINC = X5704 + X5714`` without decoding them and then adjusts
#: for inflation, so an exact-value sentinel check never matches. In survey
#: units the code-only sums are -1 and -2 (nothing) and -9, -10 and -18 (a
#: masked loss, with or without a "nothing" code).
_SCF_BUSINESS_NOTHING_SUMS: tuple[float, ...] = (-1.0, -2.0)
_SCF_BUSINESS_MASKED_LOSS_SUMS: tuple[float, ...] = (-9.0, -10.0, -18.0)
#: A masked loss keeps its sign at the smallest size, so it ranks just below
#: zero; the code's $10-$19 carries no information about its size (2022 $).
SCF_MASKED_BUSINESS_LOSS = -1.0


def _decode_scf_business_farm_rental_income(values: pd.Series) -> np.ndarray:
    """Decode ``bussefarminc`` codes in 2022 dollars.

    A "nothing" code becomes 0 and a masked loss becomes
    ``SCF_MASKED_BUSINESS_LOSS``. Two limits come from decoding the aggregate
    rather than X5704 and X5714 separately. A code beside a reported amount
    stays in the sum, shifting it by at most $19 (the pinned extract has 172
    such rows, at most $9.73 in 2022 dollars). A genuine reported sum of
    exactly -1, -2, -9, -10 or -18 survey dollars would decode as a code; the
    pinned extract has none.
    """

    dollars = (
        pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    )
    survey = dollars / SCF_2022_INCOME_LAG_FACTOR

    def _is_code(codes: tuple[float, ...]) -> np.ndarray:
        return np.isin(np.round(survey, 3), codes) & (
            np.abs(survey - np.round(survey)) < 1e-3
        )

    decoded = dollars.copy()
    decoded[_is_code(_SCF_BUSINESS_NOTHING_SUMS)] = 0.0
    decoded[_is_code(_SCF_BUSINESS_MASKED_LOSS_SUMS)] = SCF_MASKED_BUSINESS_LOSS
    return decoded


#: SCF ``racecl5`` -> ``cps_race`` code (retired ``datasets/scf/scf.py``:
#: 1 White, 2 Black, 3 Hispanic, 4 Asian, 5 -> 7 Other).
_SCF_RACECL5_TO_CPS_RACE: dict[int, int] = {1: 1, 2: 2, 3: 3, 4: 4, 5: 7}

_DEFAULT_N_ESTIMATORS = 100
_BANK_LOW_TAIL_THRESHOLD = 2_000.0
_SCF_SOURCE_SHARE_BAND = (0.4, 0.6)

#: The donor weight column name handed to the QRF DataFrame fit (kept
#: distinct from every predictor/target name so it is never read as a
#: feature).
_DONOR_WEIGHT_COLUMN = "scf_weight"

#: Raw SCF summary-extract columns used to construct the shared eight-feature
#: donor surface.  The auto-loan family reads the full SCF for its targets but
#: deliberately reuses this summary-extract predictor construction so its QRF
#: conditions on the same concepts as the retired pipeline and the SSI-assets
#: stage.
_SCF_SUMMARY_PREDICTOR_SOURCE_COLUMNS: tuple[str, ...] = (
    "wgt",
    "age",
    "hhsex",
    "racecl5",
    "married",
    "kids",
    "wageinc",
    "intdivinc",
    "ssretinc",
)

_PERSON_WEIGHT_COLUMN = "person_weight"
_HOUSEHOLD_ID_COLUMN = "person_household_id"

#: Weighted person-level nonzero-share plausibility bands. Centred on the
#: pinned incumbent eCPS parity reference (bank 0.54, stock 0.16, bond 0.03)
#: with generous width — the gate exists to catch an all-zero or constant
#: surface, not to pin a point estimate.
_BANK_NONZERO_SHARE_BAND = (0.25, 0.85)
_STOCK_NONZERO_SHARE_BAND = (0.03, 0.40)
_BOND_NONZERO_SHARE_BAND = (0.001, 0.12)
#: Household net worth is nearly always nonzero and legitimately signed. The
#: pinned eCPS nonzero share is 0.997241; the SHA-pinned SCF donor is 0.996678
#: nonzero, 0.921249 positive, and 0.075429 negative by survey weight.
_NET_WORTH_NONZERO_SHARE_BAND = (0.90, 1.0)
_NET_WORTH_POSITIVE_SHARE_BAND = (0.75, 1.0)
_NET_WORTH_NEGATIVE_SHARE_BAND = (0.001, 0.25)


def us_scf_wealth_stage_spec() -> SourceStageSpec:
    """Load the packaged ``scf_wealth`` source-stage manifest entry.

    The policy-facing produced columns must be a subset of the stage's declared
    outputs, so the manifest stays the single source declaration (survey,
    citation, sentinel policy) this runtime implements.
    """

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_SCF_WEALTH_STAGE_NAME not in stage_map:
        raise ValueError(
            f"US source manifest declares no {US_SCF_WEALTH_STAGE_NAME!r} stage."
        )
    spec = stage_map[US_SCF_WEALTH_STAGE_NAME]
    declared = set(spec.outputs)
    required_outputs = (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS,
    )
    missing = [column for column in required_outputs if column not in declared]
    if missing:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest stage does not declare "
            f"output(s) {missing}; the runtime and manifest have drifted."
        )
    sipp_artifacts = [
        artifact
        for artifact in spec.artifacts
        if artifact.get("member") == "pu2023.csv"
    ]
    if len(sipp_artifacts) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare exactly one "
            "pu2023.csv artifact."
        )
    sipp_artifact = sipp_artifacts[0]
    expected_pin = {
        "revision": SIPP_2023_FINANCIAL_ASSET_DONOR_REVISION,
        "sha256": SIPP_2023_FINANCIAL_ASSET_DONOR_SHA256,
        "size_bytes": SIPP_2023_FINANCIAL_ASSET_DONOR_SIZE_BYTES,
    }
    pin_drift = {
        key: (sipp_artifact.get(key), expected)
        for key, expected in expected_pin.items()
        if sipp_artifact.get(key) != expected
    }
    if pin_drift:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP artifact pin drift: {pin_drift}."
        )
    repository = sipp_artifact.get("repository")
    if not isinstance(repository, Mapping):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP artifact repository is missing."
        )
    name_parts = repository.get("name_parts", ())
    if not isinstance(name_parts, list) or not all(
        isinstance(part, str) for part in name_parts
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP repository name parts are invalid."
        )
    declared_repo_id = f"{repository.get('owner', '')}/{''.join(name_parts)}"
    expected_repo_id = "".join(SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_ID_PARTS)
    if (
        repository.get("provider") != "huggingface_hub"
        or declared_repo_id != expected_repo_id
        or repository.get("repo_type")
        != SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_TYPE
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP repository declaration has drifted."
        )
    sipp_reads = [
        operation
        for operation in spec.operations
        if operation.kind == "read_table"
        and operation.parameters.get("table") == "sipp_2023_person"
    ]
    if len(sipp_reads) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare exactly one "
            "SIPP person-table read."
        )
    sipp_read = sipp_reads[0].parameters
    declared_source_columns = tuple(sipp_read.get("source_columns", ()))
    if len(declared_source_columns) != len(set(declared_source_columns)) or set(
        declared_source_columns
    ) != set(SIPP_FINANCIAL_ASSET_SOURCE_COLUMNS):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP source columns have drifted."
        )
    declared_allocation_columns = {
        target: tuple(columns)
        for target, columns in sipp_read.get(
            "target_allocation_status_columns", {}
        ).items()
    }
    if (
        sipp_read.get("delimiter") != "|"
        or sipp_read.get("month_column") != "MONTHCODE"
        or sipp_read.get("month") != 12
        or sipp_read.get("weight") != "WPFINWGT"
        or sipp_read.get("targets") != SIPP_FINANCIAL_ASSET_TARGET_SOURCE_COLUMNS
        or sipp_read.get("allocation_status_observed_values") != [0, 1, 9]
        or declared_allocation_columns != SIPP_FINANCIAL_ASSET_TARGET_ALLOCATION_COLUMNS
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP read/mask declaration has drifted."
        )
    sipp_fits = [
        operation
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and operation.parameters.get("donor") == "sipp_2023_person"
    ]
    if len(sipp_fits) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare exactly one "
            "SIPP financial-asset QRF."
        )
    sipp_fit = sipp_fits[0].parameters
    if tuple(sipp_fit.get("predictors", ())) != SIPP_FINANCIAL_ASSET_MODEL_PREDICTORS:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP predictor mapping has drifted."
        )
    if sipp_fit.get("targets") != SIPP_FINANCIAL_ASSET_TARGET_SOURCE_COLUMNS:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP target mapping has drifted."
        )
    scf_fits = [
        operation
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and operation.parameters.get("donor") == "scf_2022_summary_extract"
    ]
    scf_asset_fits = [
        operation
        for operation in scf_fits
        if "financial_asset_targets" in operation.parameters
    ]
    scf_balance_sheet_fits = [
        operation
        for operation in scf_fits
        if "balance_sheet_targets" in operation.parameters
    ]
    if (
        len(scf_fits) != 2
        or len(scf_asset_fits) != 1
        or len(scf_balance_sheet_fits) != 1
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare one SCF "
            "financial-asset QRF and one SCF balance-sheet QRF."
        )
    scf_asset_fit = scf_asset_fits[0].parameters
    if (
        tuple(scf_asset_fit.get("predictors", ())) != SCF_FINANCIAL_ASSET_PREDICTORS
        or tuple(scf_asset_fit.get("financial_asset_targets", ()))
        != US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SCF financial-asset predictor mapping "
            "has drifted."
        )
    balance_sheet_fit = scf_balance_sheet_fits[0].parameters
    declared_targets = balance_sheet_fit.get("balance_sheet_targets", {})
    if (
        tuple(balance_sheet_fit.get("predictors", ())) != SCF_BALANCE_SHEET_PREDICTORS
        or not isinstance(declared_targets, Mapping)
        or list(declared_targets) != list(SCF_BALANCE_SHEET_COMPONENTS)
        or {
            name: (tuple(entry.get("columns", ())), entry.get("sign"))
            for name, entry in declared_targets.items()
            if isinstance(entry, Mapping)
        }
        != dict(SCF_BALANCE_SHEET_COMPONENTS)
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SCF balance-sheet mapping has drifted."
        )
    component_steps = [
        operation
        for operation in spec.operations
        if operation.kind == "derive"
        and "balance_sheet_components" in operation.parameters.get("outputs", ())
    ]
    if (
        len(component_steps) != 1
        or {
            key: component_steps[0].parameters.get(key)
            for key in _BALANCE_SHEET_COMPONENT_STEP
        }
        != _BALANCE_SHEET_COMPONENT_STEP
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SCF balance-sheet component step has "
            "drifted: the terms are signed and read as the extract reports "
            "them, so one step derives them, without flooring or sentinel "
            "replacement."
        )
    identity_steps = [
        operation
        for operation in spec.operations
        if operation.kind == "derive"
        and operation.parameters.get("method") == "household_balance_sheet_identity"
    ]
    identity = identity_steps[0].parameters if len(identity_steps) == 1 else {}
    home_equity_carries = [
        operation.parameters
        for operation in spec.operations
        if operation.kind == "head_carry"
        and "home_equity" in operation.parameters.get("outputs", ())
    ]
    if (
        {key: identity.get(key) for key in _BALANCE_SHEET_IDENTITY_STEP}
        != _BALANCE_SHEET_IDENTITY_STEP
        or len(home_equity_carries) != 1
        or {key: home_equity_carries[0].get(key) for key in _HOME_EQUITY_HEAD_CARRY}
        != _HOME_EQUITY_HEAD_CARRY
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} household balance-sheet identity step "
            "has drifted: its tenure zeros, formulas and householder carry "
            "must state what the draw computes."
        )
    blends = [
        operation
        for operation in spec.operations
        if operation.kind == "derive"
        and operation.parameters.get("method") == "seeded_household_source_block_blend"
    ]
    # The whole normative field set, so a dropped, added or changed field
    # (the period in the seed, one source per household, the SNAP override of
    # microcosm#1712, an output) cannot pass while the runtime keeps its rule.
    # JSON text keeps true and 1 apart.
    if len(blends) != 1 or json.dumps(
        {
            key: value
            for key, value in blends[0].parameters.items()
            if key not in _NON_NORMATIVE_DERIVE_FIELDS
        },
        sort_keys=True,
    ) != json.dumps(_SEEDED_HOUSEHOLD_BLEND_STEP, sort_keys=True):
        raise ValueError(f"{US_SCF_WEALTH_STAGE_NAME!r} 50/50 block blend has drifted.")
    leaf_carries = [
        operation.parameters
        for operation in spec.operations
        if operation.kind == "head_carry"
        and set(operation.parameters.get("outputs", ()))
        & set(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    ]
    if (
        len(leaf_carries) != 1
        or {key: leaf_carries[0].get(key) for key in _LIQUID_LEAF_HEAD_CARRY}
        != _LIQUID_LEAF_HEAD_CARRY
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} liquid-leaf carry has drifted: one "
            f"step carries the three leaves to the {_LIQUID_LEAF_CARRIER!r}."
        )
    return spec


def _replace_sentinels(values: pd.Series) -> pd.Series:
    """Replace SCF missing-data sentinels with 0 (manifest boundary rule)."""

    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.mask(numeric.isin(_SCF_SENTINELS), 0.0).fillna(0.0)


def _scf_summary_predictor_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the common SCF predictor/weight table from summary-extract rows.

    The function keeps row order and row count unchanged.  Callers that join a
    second SCF artifact (the auto-loan port) can therefore align the returned
    predictors through the summary extract's ``(y1, yy1)`` keys before applying
    the positive-weight filter.
    """

    missing = sorted(set(_SCF_SUMMARY_PREDICTOR_SOURCE_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(
            f"SCF 2022 summary extract missing required column(s): {missing}."
        )

    donor = pd.DataFrame(index=raw.index)
    donor["age"] = _replace_sentinels(raw["age"]).to_numpy(dtype=np.float64)
    donor["is_female"] = (pd.to_numeric(raw["hhsex"], errors="coerce") == 2).to_numpy(
        dtype=np.float64
    )
    donor["cps_race"] = (
        pd.to_numeric(raw["racecl5"], errors="coerce")
        .map(_SCF_RACECL5_TO_CPS_RACE)
        .fillna(7)
        .to_numpy(dtype=np.float64)
    )
    donor["is_married"] = (
        pd.to_numeric(raw["married"], errors="coerce") == 1
    ).to_numpy(dtype=np.float64)
    donor["own_children_in_household"] = np.maximum(
        _replace_sentinels(raw["kids"]).to_numpy(dtype=np.float64), 0.0
    )
    donor["employment_income"] = _replace_sentinels(raw["wageinc"]).to_numpy(
        dtype=np.float64
    )
    donor["interest_dividend_income"] = _replace_sentinels(raw["intdivinc"]).to_numpy(
        dtype=np.float64
    )
    donor["social_security_pension_income"] = _replace_sentinels(
        raw["ssretinc"]
    ).to_numpy(dtype=np.float64)
    weight = pd.to_numeric(raw["wgt"], errors="coerce").fillna(0.0)
    donor[_DONOR_WEIGHT_COLUMN] = np.maximum(weight.to_numpy(dtype=np.float64), 0.0)
    return donor.loc[:, [*SCF_WEALTH_PREDICTORS, _DONOR_WEIGHT_COLUMN]]


def _sha256_hexdigest(payload: bytes) -> str:
    """SHA-256 hex digest of a byte payload."""

    import hashlib

    return hashlib.sha256(payload).hexdigest()


def fetch_scf_2022_summary_extract(
    cache_dir: str | Path | None = None,
    *,
    expected_member_sha256: str | None = SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
    expected_zip_sha256: str | None = SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256,
) -> Path:
    """Download, verify, and cache the SCF 2022 public summary extract.

    The extract is a fixed public artifact (a single Stata file in a zip), so
    the build pins its SHA-256 and refuses any payload that does not match.
    Only the member is cached, not the zip, in a folder named for the
    member's SHA-256: ``<cache_dir>/<SHA-256>/rscfp2022.dta``. A member the
    Federal Reserve reissues therefore lands in a folder of its own, beside
    the copy of the one before it.

    - A cache folder that is a symbolic link, a file or anything else but a
      folder is refused before any download (:func:`_check_cache_root`).
      Symbolic links in the folders above it are followed.
    - A cached copy is returned without a network call when its digest
      matches ``expected_member_sha256`` and the lookup can open it as a
      regular file, reaching it from the cache folder down without following
      a symbolic link (:func:`_cached_scf_member`). Any other copy counts as
      missing.
    - Otherwise the zip is downloaded, and both it and its member are checked
      against their pins. A download that fails either check raises before
      the fetch creates any folder or file in the cache. A verified member is
      written by :func:`_install_scf_member`.

    The cache is a convenience, not the build's protection: the release
    builder checks the file it is given with
    :func:`require_pinned_scf_2022_summary_extract`, and each loader parses
    the bytes it hashed. The provisioning helper the release builder calls;
    unit tests inject a donor table directly and never hit the network.

    Args:
        cache_dir: The cache's root folder: missing, or a folder this process
            can read (a cache hit needs only that; a download also writes in
            it). Defaults to ``~/.cache/microcosm/scf``.
        expected_member_sha256: Pinned SHA-256 of ``rscfp2022.dta``, checked
            on a cache hit and on a download. ``None`` skips the member check:
            no cached copy can then be matched, so the zip is always
            downloaded, and its member is cached under its own SHA-256.
        expected_zip_sha256: Pinned SHA-256 of the downloaded zip. ``None``
            skips the zip check.

    Returns:
        The path to the cached, sha-verified ``rscfp2022.dta``.

    Raises:
        ValueError: If a freshly downloaded payload does not match its pin.
        OSError: If the cache folder is not a folder (before any download),
            or if reading the cache or writing to it fails.
    """

    import io
    import urllib.request
    import zipfile

    root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "microcosm" / "scf"
    )
    _check_cache_root(root)
    if expected_member_sha256 is not None:
        cached = _cached_scf_member(
            root, SCF_2022_SUMMARY_EXTRACT_MEMBER, expected_member_sha256
        )
        if cached is not None:
            return cached

    request = urllib.request.Request(
        SCF_2022_SUMMARY_EXTRACT_URL,
        headers={"User-Agent": _SCF_HTTP_USER_AGENT},
    )
    with urllib.request.urlopen(request) as response:  # noqa: S310
        payload = response.read()
    if expected_zip_sha256 is not None:
        digest = _sha256_hexdigest(payload)
        if digest != expected_zip_sha256:
            raise ValueError(
                "SCF 2022 summary-extract zip failed sha-256 verification: "
                f"expected {expected_zip_sha256}, got {digest}."
            )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(SCF_2022_SUMMARY_EXTRACT_MEMBER) as member:
            member_bytes = member.read()
    if expected_member_sha256 is not None:
        digest = _sha256_hexdigest(member_bytes)
        if digest != expected_member_sha256:
            raise ValueError(
                f"SCF 2022 summary-extract member "
                f"{SCF_2022_SUMMARY_EXTRACT_MEMBER!r} failed sha-256 "
                f"verification: expected {expected_member_sha256}, got {digest}."
            )
    return _install_scf_member(root, SCF_2022_SUMMARY_EXTRACT_MEMBER, member_bytes)


def _check_cache_root(root: Path) -> None:
    """Refuse a cache root that is there but is not a folder.

    The fetches call this before they look up or download, so a cache folder
    that is a symbolic link, a dangling link or a file fails at once rather
    than after a download. It decides on ``os.lstat``: a missing ``root``
    passes, and so does a folder; a symbolic link in the folders above
    ``root`` is followed. This check is only an earlier error. The install
    opens ``root`` without following a link whatever this check found
    (:func:`_install_scf_member`), and that open is what keeps a write out
    of a link's target. A missing ``root`` that cannot be created, such as
    one under a dangling link or under a folder this process cannot write,
    passes here and fails at the install, after a download.

    Raises:
        OSError: If ``root`` is there and is not a folder (the install's
            "not a plain folder" message), or the error ``os.lstat`` gives
            for any reason other than a missing ``root``, such as a file or
            an unsearchable folder above it.
    """

    import errno
    import os
    import stat

    try:
        mode = os.lstat(root).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        raise _not_a_plain_folder(errno.ENOTDIR, root)


def _cached_scf_member(root: Path, member: str, digest: str) -> Path | None:
    """The cache's copy of ``member`` whose SHA-256 is ``digest``, if it has one.

    Symbolic links in the folders above ``root`` are followed. From ``root``
    down, the lookup follows no link: it opens ``root``, then each folder and
    file below it, without following a symbolic link at that name, and reads
    each file through the handle it opened, so a link put in place after a
    check cannot redirect the read. Each place is read and hashed again
    rather than trusted by its name:

    1. ``<root>/<digest>/<member>``, where :func:`_install_scf_member` writes.
       If that folder is a plain folder, the member a regular file, and its
       bytes match, that path is returned.
    2. ``<root>/<member>``, where earlier versions of the SCF 2022 fetches
       cached the member. If it is a regular file whose bytes match, the
       bytes are installed in the folder of step 1 by
       :func:`_install_scf_member` and that path is returned, so a fetch that
       finds the member returns the same path whichever place held it. This
       file itself is read, not written.

    A ``root`` that is missing, a symbolic link or a file holds no copy, and
    so does a place the lookup cannot open. The returned path was checked
    when it was read and can name other bytes later; a caller that parses it
    checks its bytes again, as the release builder does.

    Returns:
        The path in ``<root>/<digest>/``, or ``None`` if the lookup can open
        no regular file with these bytes in either place.

    Raises:
        OSError: If a file opens but cannot be checked or read
            (:func:`_read_cache_file`), or if step 2 finds a match but cannot
            install it (:func:`_install_scf_member` raises), for example
            because of a symbolic link or a file at ``<root>/<digest>``, a
            folder at the member's path, or a folder it must create or write
            that does not allow it.
    """

    import os

    try:
        root_handle = _open_cache_folder(root)
    except OSError:
        return None
    try:
        try:
            folder_handle = _open_cache_folder(digest, root_handle)
        except OSError:
            folder_handle = None
        if folder_handle is not None:
            try:
                folder_bytes = _read_cache_file(member, folder_handle)
            finally:
                os.close(folder_handle)
            if folder_bytes is not None and _sha256_hexdigest(folder_bytes) == digest:
                return root / digest / member
        earlier_bytes = _read_cache_file(member, root_handle)
    finally:
        os.close(root_handle)
    if earlier_bytes is not None and _sha256_hexdigest(earlier_bytes) == digest:
        return _install_scf_member(root, member, earlier_bytes)
    return None


def _open_cache_folder(name: str | Path, parent_handle: int | None = None) -> int:
    """Open a cache folder without following a symbolic link at ``name``.

    ``name`` is opened relative to ``parent_handle`` when one is given.
    Links in the folders above ``name`` are followed. The folder is opened
    for reading, so a cache folder must be readable, not only searchable: a
    folder this process may search but not read is one it cannot open.

    Returns:
        A read-only handle on the folder; the caller closes it.

    Raises:
        OSError: If ``name`` is missing, a symbolic link or not a folder, or
            cannot be opened.
    """

    import os

    return os.open(
        name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_handle
    )


def _read_cache_file(name: str, folder_handle: int) -> bytes | None:
    """The bytes of ``name`` in an open cache folder, if it is a regular file.

    The file is opened relative to the folder, without following a symbolic
    link and without waiting on a named pipe, checked to be a regular file,
    and read through that handle.

    Returns:
        The file's bytes, or ``None`` if ``name`` is missing, a symbolic
        link, anything other than a regular file, or cannot be opened.

    Raises:
        OSError: If the file opens but cannot be checked or read (for
            example an I/O error); such a copy is not treated as missing.
    """

    import os
    import stat

    try:
        handle = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder_handle
        )
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(handle).st_mode):
            return None
        with os.fdopen(handle, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(handle)


def _install_scf_member(root: Path, member: str, member_bytes: bytes) -> Path:
    """Write member bytes to ``<root>/<their SHA-256>/<member>``.

    Symbolic links in the folders above ``root`` are followed, and those
    folders are created if missing. From ``root`` down, the install follows
    no link. ``root`` and then ``<root>/<SHA-256>`` are each
    created if missing and opened without following a symbolic link, the
    second relative to the first, so a link or a file at either name makes
    the install fail before it writes a file. The bytes go to a new
    temporary file created in the opened folder
    (``.<member>.<random>.partial``), are flushed to disk, and then take the
    member's name in one ``os.replace``, so a reader of that path sees a
    complete file. The create, the replace and the clean-up all name paths
    relative to the opened folder, so none of them can be redirected by a
    link put in place later. The path names its bytes, so an earlier file
    there, whole or not, is replaced by a correct one; a folder there makes
    the replace fail. Apart from ``<root>/<SHA-256>``, the temporary file and
    the member, nothing in ``root`` is created or written. If the write or
    the replace fails, the temporary file is removed and the error
    propagates.

    Returns:
        The member's path, ``<root>/<SHA-256>/<member>``.

    Raises:
        OSError: If ``root`` or ``<root>/<SHA-256>`` is a symbolic link or a
            file (the message says so), if creating or opening either fails
            for another reason (that error, unchanged), if creating a
            missing folder above ``root`` fails (a dangling link there gives
            :class:`FileExistsError`), or if the write or the replace fails.
    """

    import os
    import secrets

    digest = _sha256_hexdigest(member_bytes)
    root.parent.mkdir(parents=True, exist_ok=True)
    root_handle = _make_cache_folder(root, None, root)
    try:
        folder_handle = _make_cache_folder(digest, root_handle, root / digest)
    finally:
        os.close(root_handle)
    target = root / digest / member
    temporary = f".{member}.{secrets.token_hex(8)}.partial"
    try:
        handle = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=folder_handle,
        )
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(member_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(
                temporary,
                member,
                src_dir_fd=folder_handle,
                dst_dir_fd=folder_handle,
            )
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=folder_handle)
            except FileNotFoundError:
                pass
            raise
    finally:
        os.close(folder_handle)
    return target


def _make_cache_folder(name: str | Path, parent_handle: int | None, shown: Path) -> int:
    """Create a cache folder if it is missing, then open it without following a link.

    ``name`` is created and opened relative to ``parent_handle`` when one is
    given (:func:`_open_cache_folder`). A symbolic link at ``name`` is not
    followed.

    Returns:
        A read-only handle on the folder; the caller closes it.

    Raises:
        OSError: If a symbolic link or a file is at ``name`` (a message that
            names ``shown`` and says so), or the original error if creating
            or opening the folder fails for any other reason.
    """

    import errno
    import os

    try:
        os.mkdir(name, dir_fd=parent_handle)
    except FileExistsError:
        pass
    try:
        return _open_cache_folder(name, parent_handle)
    except OSError as error:
        # macOS and current Linux give ENOTDIR for a link at ``name`` under
        # O_DIRECTORY | O_NOFOLLOW; older Linux kernels give ELOOP.
        if error.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
        raise _not_a_plain_folder(error.errno, shown) from error


def _not_a_plain_folder(error_number: int, shown: Path) -> OSError:
    """The error for a cache folder whose place holds a link or a file."""

    return OSError(
        error_number,
        f"SCF cache folder {str(shown)!r} is not a plain folder (a symbolic "
        "link or a file is in its place); no file was written",
    )


def _read_stata_payload(
    payload: bytes, path: str | Path, **kwargs: object
) -> pd.DataFrame:
    """Parse Stata bytes read from ``path``, decompressing as the name implies.

    Parsing the bytes already hashed, rather than reopening ``path``, ties the
    parse to the digest; the compression pandas would infer from ``path``
    (``.dta.gz``, ``.zip`` and the like) is passed explicitly, because a
    buffer has no name to infer it from.
    """

    import io

    from pandas.io.common import infer_compression

    return pd.read_stata(
        io.BytesIO(payload),
        compression=infer_compression(str(path), "infer"),
        **kwargs,
    )


_SCF_2022_SUMMARY_EXTRACT_CONVERTED = "2025_dollars_converted_to_2022_dollars"
_SCF_2022_SUMMARY_EXTRACT_ORIGINAL = "2022_dollars"
_SCF_2022_SUMMARY_EXTRACT_UNPINNED = "unpinned_file_read_as_is"


def _scf_2022_summary_extract_read_case(digest: str) -> str:
    """Which read case a summary-extract member's SHA-256 selects.

    The pins are looked up when called, not bound at import, so a test can
    substitute one.
    """

    if digest in (
        SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
        SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256,
    ):
        return _SCF_2022_SUMMARY_EXTRACT_CONVERTED
    if digest == SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256:
        return _SCF_2022_SUMMARY_EXTRACT_ORIGINAL
    return _SCF_2022_SUMMARY_EXTRACT_UNPINNED


def read_scf_2022_summary_extract(
    path: str | Path, *, expected_member_sha256: str | None = None
) -> pd.DataFrame:
    """Read the SCF 2022 summary extract with its dollar columns in 2022 dollars.

    The file is identified by its SHA-256. The pinned reissue
    (:data:`SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256`) and the member pinned
    before it (:data:`SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256`) state
    dollars in 2025 dollars, so each of
    :data:`SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS` is divided by
    :data:`SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR`; a missing-data sentinel
    code keeps its value, except in ``networth`` and its signed balance-sheet
    components, which carry no codes (a $-9 business equity is dollars). The
    original 2022-dollar extract
    (:data:`SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256`) and any other
    file, such as a test fixture, are read as they are, so no file is converted
    twice. A release build refuses any other file first, with
    :func:`require_pinned_scf_2022_summary_extract`, and passes the digest it
    accepted as ``expected_member_sha256``. The file is read once, the digest
    is taken from those bytes, and a buffer whose digest differs from
    ``expected_member_sha256`` is refused, so the bytes parsed are always
    bytes with the accepted digest.
    ``attrs[SCF_2022_SUMMARY_EXTRACT_READ_ATTR]`` records the digest and which
    case applied.

    Raises:
        ValueError: If ``expected_member_sha256`` is given and the bytes read
            have another digest.
    """

    payload = Path(path).read_bytes()
    digest = _sha256_hexdigest(payload)
    if expected_member_sha256 is not None and digest != expected_member_sha256:
        raise ValueError(
            f"SCF 2022 summary extract {str(path)!r} has SHA-256 {digest}, not "
            f"the {expected_member_sha256} checked before this read."
        )
    raw = _read_stata_payload(payload, path, convert_categoricals=False)
    dollars = _scf_2022_summary_extract_read_case(digest)
    if dollars == _SCF_2022_SUMMARY_EXTRACT_CONVERTED:
        for column in SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS:
            if column not in raw.columns:
                continue
            values = pd.to_numeric(raw[column], errors="coerce")
            converted = values / SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR
            raw[column] = (
                converted
                if column in _SCF_SIGNED_BALANCE_SHEET_DOLLAR_COLUMNS
                else values.where(values.isin(_SCF_SENTINELS), converted)
            )
    raw.attrs[SCF_2022_SUMMARY_EXTRACT_READ_ATTR] = {
        "member_sha256": digest,
        "dollars": dollars,
    }
    return raw


def require_pinned_scf_2022_summary_extract(
    path: str | Path, *, require_current: bool = False
) -> str:
    """Refuse a summary-extract member whose SHA-256 no pin names.

    :func:`read_scf_2022_summary_extract` reads such a file as it stands, so
    test fixtures load; a release build must not, because a file the Federal
    Reserve reissues again could state its dollars another way. The release
    builder calls this on the resolved path, the fetched file or the one
    ``--scf-summary-extract`` names, before any stage reads it, and passes the
    returned digest to each loader so that each read is of these bytes.

    Args:
        path: The summary-extract member (``rscfp2022.dta``).
        require_current: Accept only the current reissue
            (:data:`SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256`). The builder sets
            it when it fetched the file, since the fetch verified that member;
            an explicit ``--scf-summary-extract`` may name any pinned member.

    Returns:
        The member's SHA-256, one of the pinned members.

    Raises:
        ValueError: If the file is none of the pinned members, or
            ``require_current`` is set and it is not the current reissue.
    """

    digest = _sha256_hexdigest(Path(path).read_bytes())
    case = _scf_2022_summary_extract_read_case(digest)
    if case == _SCF_2022_SUMMARY_EXTRACT_UNPINNED:
        raise ValueError(
            f"SCF 2022 summary extract {str(path)!r} has SHA-256 {digest}, "
            "which is none of the pinned members: the reissue "
            f"{SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256}, the member pinned "
            f"before it {SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256}, or "
            f"the original {SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256}."
        )
    if require_current and digest != SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256:
        raise ValueError(
            f"SCF 2022 summary extract {str(path)!r} has SHA-256 {digest}, not "
            f"the reissue {SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256} the fetch "
            "verified."
        )
    return digest


def load_scf_2022_financial_asset_donor(
    path: str | Path, *, expected_member_sha256: str | None = None
) -> pd.DataFrame:
    """Read the SCF 2022 summary extract into a financial-asset donor table.

    Args:
        path: Path to the Federal Reserve SCF 2022 public summary extract
            (``rscfp2022.dta``, from
            ``https://www.federalreserve.gov/econres/files/scfp2022s.zip``).
        expected_member_sha256: The digest the caller checked; the read is
            refused if the bytes read differ
            (:func:`read_scf_2022_summary_extract`).

    Returns:
        A household-grain donor DataFrame carrying the three liquid-asset
        targets, the 14 balance-sheet components
        (:data:`SCF_BALANCE_SHEET_COMPONENTS`), the two tenure flags, signed
        ``net_worth``, the nine financial-asset predictor columns (the shared
        eight among them), and the donor weight column (``scf_weight``).

    Raises:
        ValueError: If the extract is missing a required source column, or
            if the liquid leaves and the balance-sheet components do not sum
            to SCF ``networth`` on every row.
    """

    raw = read_scf_2022_summary_extract(
        path, expected_member_sha256=expected_member_sha256
    )
    required = {
        "liq",
        "stocks",
        "nmmf",
        "bond",
        "networth",
        "bussefarminc",
        *(
            column
            for columns, _ in SCF_BALANCE_SHEET_COMPONENTS.values()
            for column in columns
        ),
        *_SCF_SUMMARY_PREDICTOR_SOURCE_COLUMNS,
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(
            f"SCF 2022 summary extract missing required column(s): {missing}."
        )

    donor = pd.DataFrame(index=raw.index)
    # Targets: component sums, sentinel-cleaned, floored at zero.
    for output, components in SCF_FINANCIAL_ASSET_TARGET_COMPONENTS.items():
        total = np.zeros(len(raw), dtype=np.float64)
        for component in components:
            total = total + _replace_sentinels(raw[component]).to_numpy(
                dtype=np.float64
            )
        donor[output] = np.maximum(total, 0.0)
    # SCF networth is already the complete signed balance-sheet aggregate.
    # Preserve negative values: they are indebted-household source signal, not
    # missing-value sentinels.
    donor["net_worth"] = pd.to_numeric(raw["networth"], errors="coerce").fillna(0.0)
    # The balance-sheet components (microcosm#49) are read like networth: the
    # extract's aggregates are fully imputed, and two of them (bus, nnresre)
    # are signed equity, so no value is replaced or floored. Every other
    # component is a gross value or a debt balance, so a negative value in
    # one of its columns is refused. Their signed sum with the liquid leaves
    # as emitted (sentinels zeroed, floored at 0) must equal networth on every
    # row, so the donor's own balance sheet closes.
    signed_total = np.zeros(len(raw), dtype=np.float64)
    for output in SCF_FINANCIAL_ASSET_TARGET_COMPONENTS:
        signed_total = signed_total + donor[output].to_numpy(dtype=np.float64)
    for output, (columns, sign) in SCF_BALANCE_SHEET_COMPONENTS.items():
        total = np.zeros(len(raw), dtype=np.float64)
        for column in columns:
            values = (
                pd.to_numeric(raw[column], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            negative = int(np.count_nonzero(values < 0))
            if negative and output not in _SIGNED_BALANCE_SHEET_COMPONENTS:
                raise ValueError(
                    f"SCF 2022 summary extract column {column!r} has {negative} "
                    "negative value(s); only bus and nnresre are signed."
                )
            total = total + values
        donor[output] = total
        signed_total = signed_total + sign * total
    identity_gap = np.abs(signed_total - donor["net_worth"].to_numpy(dtype=np.float64))
    # A nonfinite term (an overflowed sum, say) gives a NaN or infinite gap,
    # which fails here rather than slipping past a maximum.
    failing = ~(identity_gap <= _DONOR_IDENTITY_TOLERANCE)
    if failing.any():
        finite_gap = identity_gap[np.isfinite(identity_gap)]
        largest = float(finite_gap.max()) if finite_gap.size else float("nan")
        raise ValueError(
            "SCF 2022 summary extract balance-sheet components do not sum to "
            f"networth on {int(np.count_nonzero(failing))} row(s) "
            f"({int(np.count_nonzero(~np.isfinite(identity_gap)))} nonfinite); "
            f"largest finite gap ${largest:,.2f}."
        )
    donor["is_homeowner"] = (
        donor["scf_primary_residence_value"].to_numpy(dtype=np.float64) > 0
    ).astype(np.float64)
    donor["has_mortgage"] = (
        donor["scf_primary_residence_debt"].to_numpy(dtype=np.float64) > 0
    ).astype(np.float64)
    predictors = _scf_summary_predictor_table(raw)
    for column in (*SCF_WEALTH_PREDICTORS, _DONOR_WEIGHT_COLUMN):
        donor[column] = predictors[column].to_numpy(dtype=np.float64)
    # Business, farm and rental income is signed: losses are source signal.
    # Public-file codes are decoded first (see _SCF_BUSINESS_NOTHING_SUMS).
    donor["business_farm_rental_income"] = _decode_scf_business_farm_rental_income(
        raw["bussefarminc"]
    )
    return donor.loc[donor[_DONOR_WEIGHT_COLUMN] > 0].reset_index(drop=True)


def _recipient_cps_race(person: pd.DataFrame) -> np.ndarray:
    """Map raw CPS race/Hispanic-origin onto the SCF ``cps_race`` coding."""

    race = pd.to_numeric(person["PRDTRACE"], errors="coerce").fillna(0)
    hispanic = pd.to_numeric(person["PRDTHSP"], errors="coerce").fillna(0)
    result = np.full(len(person), 7.0, dtype=np.float64)  # Other
    result[(race == 1).to_numpy()] = 1.0  # White
    result[(race == 2).to_numpy()] = 2.0  # Black
    result[(race == 4).to_numpy()] = 4.0  # Asian
    result[(hispanic > 0).to_numpy()] = 3.0  # Hispanic overrides race
    return result


def _sum_present(person: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """Sum the numeric columns that are present, treating absence as 0."""

    total = np.zeros(len(person), dtype=np.float64)
    for column in columns:
        if column in person.columns:
            total = total + pd.to_numeric(person[column], errors="coerce").fillna(
                0.0
            ).to_numpy(dtype=np.float64)
    return total


#: Person income components summed into each SCF income predictor, matching
#: the SCF summary extract's household income aggregates on the recipient's
#: own (person-grain) income.
_RECIPIENT_INTEREST_DIVIDEND_COLUMNS = (
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
)
_RECIPIENT_SS_PENSION_COLUMNS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
)
#: SCF ``bussefarminc`` counterpart, by the IRS lines the SCF questions name.
#: X5704 is Form 1040 Schedule 1 lines 3 and 6: Schedule C (non-SSTB and SSTB
#: self-employment, which are disjoint leaves) and Schedule F farm operations.
#: X5714 is line 5, Schedule E: rents and royalties, partnership and S-corp
#: income, estates and trusts, and farm rent. ``passive_partnership_s_corp_income``
#: and ``partnership_self_employment_net_earnings`` classify income already in
#: these leaves, and ``farm_income`` is Schedule J averaging, so none is added.
#: On ACS rows ``acs_self_employment_identity_gate`` requires all of ``SEMP``
#: to sit on one Schedule C leaf and none on farm operations, so farm income is
#: counted once on either spine. ASEC rows carry only Schedule C, F and rent:
#: partnership, S-corp, SSTB, estate and farm-rent leaves come from PUF
#: records, and ASEC survivor payments from estates and trusts (``SUR_SC1`` or
#: ``SUR_SC2`` == 8, amounts ``SUR_VAL1`` and ``SUR_VAL2``) are not carried at
#: all.
_RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS = (
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "farm_operations_income",
    "rental_income",
    "partnership_income",
    "s_corp_income",
    "estate_income",
    "farm_rent_income",
)

#: Raw/derived recipient person columns the predictor construction reads.
US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "age",
    "is_female",
    "PRDTRACE",
    "PRDTHSP",
    "A_MARITL",
    "PEPAR1",
    "PEPAR2",
    "PH_SEQ",
    "A_LINENO",
    "employment_income_before_lsr",
    _HOUSEHOLD_ID_COLUMN,
)


def _line_numbers(person: pd.DataFrame) -> np.ndarray:
    """Each person's ``A_LINENO`` as the head rule reads it, a missing one as 9,999.

    No float cast, so two wide line numbers stay apart wherever they are read.
    """

    return pd.to_numeric(person["A_LINENO"], errors="coerce").fillna(9_999).to_numpy()


def _household_head_mask(person: pd.DataFrame) -> np.ndarray:
    """One reference person (household head) per household.

    The head is the lowest-line-number person within each household (usually,
    not always, the CPS householder); ties/absent line numbers fall back to
    the first row. This mirrors the retired pipeline's reference-person rule
    (the first person of each household).
    """

    household = _integral_ids(
        person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
    )
    lineno = _line_numbers(person)
    position = np.arange(len(person))
    # Sort by household, then line number, then original position; the first
    # row of each household group in that order is its head.
    order = np.lexsort((position, lineno, household))
    ordered_household = household[order]
    is_first_in_group = np.empty(len(person), dtype=bool)
    is_first_in_group[0] = True
    is_first_in_group[1:] = ordered_household[1:] != ordered_household[:-1]
    mask = np.zeros(len(person), dtype=bool)
    mask[order[is_first_in_group]] = True
    return mask


#: The person column the manifest's balance-sheet head carry names: the CPS
#: householder (``P_SEQ == 1``), written by the relationship-inputs stage on
#: the CPS arm; a multispine pool carries each spine's own.
_DECLARED_HEAD_COLUMN = "is_household_head"
#: The fallback rule's name in the balance-sheet audit.
_LINE_NUMBER_HEAD_SELECTOR = "A_LINENO"


def _balance_sheet_head_selector(person: pd.DataFrame) -> str:
    """The head rule a frame gives: its declared column if it carries one."""

    return (
        _DECLARED_HEAD_COLUMN
        if _DECLARED_HEAD_COLUMN in person.columns
        else _LINE_NUMBER_HEAD_SELECTOR
    )


def _balance_sheet_head(
    person: pd.DataFrame, *, require_declared: bool = False
) -> tuple[np.ndarray, str]:
    """The person who carries each household's balance sheet, and the rule.

    The manifest's head carry names ``is_household_head``: the CPS
    householder (``P_SEQ == 1``). The householder is not always the member
    with the lowest line number (1,382 of 352,932 households in the
    2026-11-15 release), so a frame that carries the column uses it, and
    every household must have exactly one.
    A frame without it falls back to :func:`_household_head_mask` (lowest
    line number), unless ``require_declared``.

    Returns:
        ``(mask, selector)``: one ``True`` per household, and
        ``"is_household_head"`` or ``"A_LINENO"``.

    Raises:
        ValueError: If the column is missing and required, holds a value
            other than 0 or 1, or names other than one person in a household.
    """

    if _balance_sheet_head_selector(person) == _LINE_NUMBER_HEAD_SELECTOR:
        if require_declared:
            raise ValueError(
                "US SCF balance sheet requires the person column "
                f"{_DECLARED_HEAD_COLUMN!r} (the CPS householder)."
            )
        return _household_head_mask(person), _LINE_NUMBER_HEAD_SELECTOR
    values = pd.to_numeric(person[_DECLARED_HEAD_COLUMN], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError(
            f"US SCF balance sheet found an {_DECLARED_HEAD_COLUMN} value other "
            "than 0 or 1."
        )
    mask = values == 1.0
    households = _integral_ids(
        person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
    )
    heads = pd.Series(mask.astype(np.int64)).groupby(households).sum()
    bad = heads.index[heads.to_numpy() != 1][:5].tolist()
    if bad:
        # An ACS group-quarters household has no householder and a null
        # tenure; the housing gate refuses it before this stage, and this
        # stage has no rule for it yet.
        raise ValueError(
            f"US SCF balance sheet needs exactly one {_DECLARED_HEAD_COLUMN} "
            f"person per household; household(s) {bad} have another count "
            "(a group-quarters household, which has none, is not drawn yet)."
        )
    return mask, _DECLARED_HEAD_COLUMN


def _household_head_predictor_table(person: pd.DataFrame) -> pd.DataFrame:
    """Build the person-grain predictor table the QRF draws from.

    One row per person: the person's own demographics and their own
    (person-level) income components. The retired pipeline predicted the SCF
    model onto the CPS *person* frame using each person's own characteristics
    and then kept only the reference person's draw (the head-carry applied to
    the output, not the predictors). Conditioning on the applicant's own
    income — not a household total — is what keeps a low-income head who
    happens to live with a higher earner from being assigned that earner's
    asset profile and wrongly failing the SSI resource test.
    """

    missing = [
        column
        for column in US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS
        if column not in person.columns
    ]
    if missing:
        raise ValueError(
            f"US SCF-wealth imputation requires recipient person column(s): {missing}."
        )

    features = pd.DataFrame(index=person.index)
    features["age"] = pd.to_numeric(person["age"], errors="coerce").fillna(0.0)
    features["is_female"] = (
        person["is_female"].astype(float)
        if person["is_female"].dtype != object
        else pd.to_numeric(person["is_female"], errors="coerce").fillna(0.0)
    )
    features["cps_race"] = _recipient_cps_race(person)
    features["is_married"] = (
        pd.to_numeric(person["A_MARITL"], errors="coerce").isin([1, 2, 3])
    ).to_numpy(dtype=np.float64)
    # Keyed on the frame's household: this runs on the assembled, cloned
    # frame, where PH_SEQ repeats (a support clone keeps its source's PH_SEQ
    # and line numbers; pooled ASEC and ACS rows can share one).
    features["own_children_in_household"] = _own_children_in_household(
        person, household_column=_HOUSEHOLD_ID_COLUMN
    )
    features["employment_income"] = np.maximum(
        pd.to_numeric(person["employment_income_before_lsr"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64),
        0.0,
    )
    features["interest_dividend_income"] = _sum_present(
        person, _RECIPIENT_INTEREST_DIVIDEND_COLUMNS
    )
    features["social_security_pension_income"] = _sum_present(
        person, _RECIPIENT_SS_PENSION_COLUMNS
    )
    features["business_farm_rental_income"] = _sum_present(
        person, _RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS
    )
    return features.loc[:, list(SCF_FINANCIAL_ASSET_PREDICTORS)]


def _draw_us_scf_targets(
    person: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    predictors: tuple[str, ...],
    targets: tuple[str, ...],
    seed: int,
    n_estimators: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Draw SCF household targets for one reference person per household."""

    from microcosm.fit import QRF

    donor_missing = [
        column
        for column in (*predictors, *targets, _DONOR_WEIGHT_COLUMN)
        if column not in donor.columns
    ]
    if donor_missing:
        raise ValueError(f"SCF donor table missing column(s): {donor_missing}.")

    fit_frame = donor.loc[
        :,
        [*predictors, *targets, _DONOR_WEIGHT_COLUMN],
    ].copy()
    for column in (*predictors, *targets):
        fit_frame[column] = pd.to_numeric(fit_frame[column], errors="coerce")
        if not np.isfinite(fit_frame[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"SCF donor column {column!r} contains nonfinite values.")

    fitted = QRF(n_estimators=int(n_estimators), seed=int(seed)).fit(
        fit_frame,
        predictors=list(predictors),
        targets=list(targets),
        weights=_DONOR_WEIGHT_COLUMN,
    )
    head_mask = _household_head_mask(person)
    head_features = _household_head_predictor_table(person).loc[
        head_mask, list(predictors)
    ]
    return fitted.predict(head_features), head_mask


def impute_us_scf_financial_assets(
    person: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> pd.DataFrame:
    """Impute the three SSI financial-asset columns onto a person table.

    Fits the regime-gated weighted QRF on the SCF donor (weighted by the
    donor's survey weight), draws one liquid-wealth vector per household from
    the household head's characteristics, and carries it onto the head; every
    other household member takes $0 (the head-carry grain the module
    docstring documents).

    Args:
        person: The recipient person table (must carry the source columns in
            ``US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS``).
        donor: An SCF financial-asset donor table (as from
            :func:`load_scf_2022_financial_asset_donor`).
        seed: Imputation seed (drives the QRF fit and the draw).
        n_estimators: Forest size per target.

    Returns:
        A DataFrame indexed like ``person`` with the three output columns,
        each non-negative float64 and zero off the household heads.
    """

    drawn, head_mask = _draw_us_scf_targets(
        person,
        donor,
        predictors=SCF_FINANCIAL_ASSET_PREDICTORS,
        targets=US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        seed=seed,
        n_estimators=n_estimators,
    )
    result = pd.DataFrame(index=person.index)
    head_positions = np.flatnonzero(head_mask)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        values = np.zeros(len(person), dtype=np.float64)
        values[head_positions] = np.maximum(
            np.asarray(drawn[column], dtype=np.float64), 0.0
        )
        result[column] = values
    return result


def financial_asset_source_is_scf(
    household_ids: pd.Series | np.ndarray,
    *,
    seed: int,
    time_period: int,
    scf_probability: float = FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
    sipp_required: np.ndarray | None = None,
) -> np.ndarray:
    """Draw one reproducible financial-asset source per household.

    Household ids are sorted before drawing, so reordering people does not
    change a household's source.  The build seed and period feed a dedicated
    #374 seed stream; the returned mask is therefore independent of either
    source model's QRF draw stream.

    ``sipp_required``, aligned with ``household_ids``, marks households that
    always take the SIPP vector: those reporting SNAP, because only the SIPP
    model conditions on receipt and the SCF summary extract records none
    (#1712). Every household still takes its draw, so the others keep the
    source they would have had without the override.
    """

    probability = float(scf_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("scf_probability must lie in [0, 1].")
    try:
        ids = _integral_ids(
            pd.Series(household_ids), _HOUSEHOLD_ID_COLUMN, unique=False
        )
    except ValueError as error:
        raise ValueError(
            f"Financial-asset source selection requires household ids: {error}"
        ) from error
    unique_ids = np.unique(ids)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(time_period), 374])
    )
    source_by_household = pd.Series(
        rng.random(len(unique_ids)) < probability,
        index=unique_ids,
    )
    selected = source_by_household.reindex(ids)
    if selected.isna().any():  # pragma: no cover - guarded by the same id vector.
        raise ValueError("Financial-asset source selection failed to map a household.")
    source_is_scf = selected.to_numpy(dtype=bool)
    if sipp_required is None:
        return source_is_scf
    required = np.asarray(sipp_required, dtype=bool)
    if required.shape != source_is_scf.shape:
        raise ValueError(
            "sipp_required must align with household_ids: "
            f"{required.shape} against {source_is_scf.shape}."
        )
    return source_is_scf & ~required


def _blend_source_assignment(
    person: pd.DataFrame, *, seed: int, time_period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which rows carry the blended leaves, and each one's SNAP report and source.

    Returns the line-number head mask (:func:`_household_head_mask`), then,
    for those heads in row order, whether their household reports SNAP (read
    with exact ids, :func:`_with_exact_unit_ids`) and whether it takes the
    SCF vector: the seeded coin (:func:`financial_asset_source_is_scf`), with
    SIPP forced for SNAP reporters (microcosm#1712). The draw, the stage's
    carry check and the signal gate all read the assignment here.
    """

    head_mask = _household_head_mask(person)
    head_snap_reported = recipient_household_snap_reported(
        _with_exact_unit_ids(person)
    )[head_mask].astype(bool)
    head_source_is_scf = financial_asset_source_is_scf(
        person.loc[head_mask, _HOUSEHOLD_ID_COLUMN],
        seed=int(seed),
        time_period=int(time_period),
        sipp_required=head_snap_reported,
    )
    return head_mask, head_snap_reported, head_source_is_scf


def _financial_asset_blend_sha256(
    person: pd.DataFrame,
    leaves: pd.DataFrame,
    *,
    head_mask: np.ndarray,
    head_snap_reported: np.ndarray,
    head_source_is_scf: np.ndarray,
) -> str:
    """Digest of the blend's source assignment and the leaves it wrote.

    Person rows, in ``person_id`` order, give their household id, whether
    they carry the leaves, their household's SNAP report and source (0 off
    the carrier), and the three leaves from ``leaves`` (row-aligned with
    ``person``). A changed SNAP report, a moved person, another carrier or
    any changed leaf value changes the digest; reordering rows or storing the
    same values as another numeric dtype does not, unless two members of a
    household share the lowest ``A_LINENO`` (or both lack one), when row
    order picks the carrier (:func:`_household_head_mask`).

    Raises:
        KeyError: If an id or leaf column is missing.
        ValueError: If an id is missing, fractional or (for ``person_id``)
            duplicated.
    """

    person_ids = _integral_ids(
        person[US_SCHEMA.person_id_column], US_SCHEMA.person_id_column, unique=True
    )
    households = _integral_ids(
        person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
    )
    order = np.argsort(person_ids, kind="stable")
    carrier = np.asarray(head_mask, dtype=bool)
    snap = np.zeros(len(person), dtype=bool)
    snap[carrier] = np.asarray(head_snap_reported, dtype=bool)
    scf = np.zeros(len(person), dtype=bool)
    scf[carrier] = np.asarray(head_source_is_scf, dtype=bool)
    flags = np.stack([carrier, snap, scf], axis=1).astype(np.int8)[order]
    header = (
        f"v{_FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION};"
        f"person:{len(person_ids)}:carrier,snap,scf,"
        f"{','.join(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)};"
    ).encode()
    return _sha256_hexdigest(
        header
        + person_ids[order].astype("<i8").tobytes()
        + households[order].astype("<i8").tobytes()
        + np.ascontiguousarray(flags).tobytes()
        + _canonical_value_bytes(leaves, US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS, order)
    )


#: Values an audit field never holds, though Python or NumPy class them as
#: numbers: booleans, and NumPy durations (``np.timedelta64`` is a NumPy
#: integer type, and ``int()`` of a day-resolution one raises).
_AUDIT_NON_NUMBERS = (bool, np.bool_, np.timedelta64)


def _audit_integer(audit: Mapping[str, object], key: str) -> int | None:
    """The audit's ``key`` as an int, or None unless it is an integer.

    Booleans and durations are not integers here (:data:`_AUDIT_NON_NUMBERS`).
    """

    value = audit.get(key)
    if isinstance(value, _AUDIT_NON_NUMBERS) or not isinstance(
        value, (int, np.integer)
    ):
        return None
    return int(value)


def _audit_real(audit: Mapping[str, object], key: str) -> float | None:
    """The audit's ``key`` as a float, or None unless it is a real number.

    Booleans and durations are not real numbers here
    (:data:`_AUDIT_NON_NUMBERS`), nor is an integer too large for a float.
    """

    value = audit.get(key)
    if isinstance(value, _AUDIT_NON_NUMBERS) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        return None


def _audit_strings(audit: Mapping[str, object], key: str) -> tuple[str, ...] | None:
    """The audit's ``key`` as a tuple of strings, or None unless it is a list
    or tuple of strings, so a comparison never meets a missing marker."""

    value = audit.get(key)
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        return None
    return tuple(value)


def _blend_audit_header_failures(
    audit: Mapping[str, object],
    *,
    seed: int | None = None,
    time_period: int | None = None,
) -> list[str]:
    """Why the blend audit is not this stage's draw (empty if it is).

    The audit must come from this schema, SCF probability and predictor set,
    with an integer seed and period, equal to ``seed`` and ``time_period``
    when the caller knows them. The stage's carry check and the gate share
    it (microcosm#49).
    """

    failures: list[str] = []
    schema_version = _audit_integer(audit, "schema_version")
    if schema_version != _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION:
        failures.append(
            f"schema_version is {audit.get('schema_version')!r}, not "
            f"{_FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION}"
        )
    for key, expected in (("seed", seed), ("time_period", time_period)):
        value = _audit_integer(audit, key)
        if value is None:
            failures.append(f"{key} {audit.get(key)!r} is not an integer")
        elif expected is not None and value != int(expected):
            failures.append(f"{key} is {value}, not {int(expected)}")
    if _audit_real(audit, "scf_probability") != FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY:
        failures.append(
            f"scf_probability is {audit.get('scf_probability')!r}, not "
            f"{FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY}"
        )
    # A draw made with another SCF predictor set is stale (microcosm#1712).
    if _audit_strings(audit, "scf_predictors") != SCF_FINANCIAL_ASSET_PREDICTORS:
        failures.append("scf_predictors are not this stage's SCF predictor set")
    return failures


def _blend_assignment_failure(
    person: pd.DataFrame,
    audit: Mapping[str, object],
    *,
    assignment: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> str | None:
    """Why the blend audit does not attest the frame's assignment (None if it does).

    Recomputes :func:`_blend_source_assignment` with the audit's seed and
    period, unless the caller passes that result as ``assignment``, and
    digests it with the frame's leaves.
    """

    recorded = audit.get("assignment_sha256")
    if not isinstance(recorded, str):
        return "the audit records no assignment digest"
    seed = _audit_integer(audit, "seed")
    time_period = _audit_integer(audit, "time_period")
    if assignment is None and (seed is None or time_period is None):
        return "the audit records no integer seed and period"
    try:
        head_mask, head_snap_reported, head_source_is_scf = (
            assignment
            if assignment is not None
            else _blend_source_assignment(
                person,
                seed=seed,  # type: ignore[arg-type]
                time_period=time_period,  # type: ignore[arg-type]
            )
        )
        actual = _financial_asset_blend_sha256(
            person,
            person,
            head_mask=head_mask,
            head_snap_reported=head_snap_reported,
            head_source_is_scf=head_source_is_scf,
        )
    except (KeyError, TypeError, ValueError) as error:
        return f"the assignment cannot be recomputed: {error}"
    if actual != recorded:
        return "its digest differs from this frame's"
    return None


def impute_us_sipp_scf_financial_assets(
    person: pd.DataFrame,
    scf_donor: pd.DataFrame,
    sipp_donor: pd.DataFrame,
    *,
    seed: int,
    time_period: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> pd.DataFrame:
    """Blend complete SIPP or SCF leaf vectors at recipient-household grain.

    Both source models first produce their own reference-person-carried
    vectors.  A single seeded household mask then chooses all three columns
    from one of those vectors.  Scalar diagnostics in
    :data:`FINANCIAL_ASSET_BLEND_AUDIT_KEY` let the release gate compare the
    shipped blend with its parallel SCF-only draw without persisting a
    policy-facing source-indicator column.

    Raises:
        ValueError: If a ``person_household_id`` or ``person_spm_unit_id`` is
            missing, fractional, boolean, text or beyond int64: the blend
            reads both exactly (:func:`_integral_ids`), so no two ids merge.
    """

    scf = impute_us_scf_financial_assets(
        person,
        scf_donor,
        seed=int(seed),
        n_estimators=int(n_estimators),
    )
    exact = _with_exact_unit_ids(person)
    sipp = impute_us_sipp_financial_assets(
        exact,
        sipp_donor,
        seed=int(seed),
        n_estimators=int(n_estimators),
    )
    head_mask, head_snap_reported, head_source_is_scf = _blend_source_assignment(
        person, seed=int(seed), time_period=int(time_period)
    )
    head_positions = np.flatnonzero(head_mask)
    source_is_scf = np.zeros(len(person), dtype=bool)
    source_is_scf[head_positions] = head_source_is_scf

    result = pd.DataFrame(index=person.index)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        result[column] = np.where(
            source_is_scf,
            scf[column].to_numpy(dtype=np.float64),
            sipp[column].to_numpy(dtype=np.float64),
        )

    scf_head_bank = scf.loc[head_mask, "bank_account_assets"].to_numpy(dtype=np.float64)
    blended_head_bank = result.loc[head_mask, "bank_account_assets"].to_numpy(
        dtype=np.float64
    )
    selected_scf_bank = blended_head_bank[head_source_is_scf]
    selected_sipp_bank = blended_head_bank[~head_source_is_scf]

    def _median_or_nan(values: np.ndarray) -> float:
        return float(np.median(values)) if len(values) else float("nan")

    household_count = int(len(head_positions))
    scf_count = int(np.count_nonzero(head_source_is_scf))
    sipp_count = household_count - scf_count
    result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
        "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
        "seed": int(seed),
        "time_period": int(time_period),
        "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
        "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
        "snap_reported_household_count": int(np.count_nonzero(head_snap_reported)),
        "household_count": household_count,
        "scf_household_count": scf_count,
        "sipp_household_count": sipp_count,
        "scf_household_share": (
            float(scf_count / household_count) if household_count else float("nan")
        ),
        "scf_share_among_households_not_reporting_snap": (
            float(scf_count / (household_count - int(head_snap_reported.sum())))
            if household_count > int(head_snap_reported.sum())
            else float("nan")
        ),
        "bank_low_tail_threshold": _BANK_LOW_TAIL_THRESHOLD,
        "scf_only_bank_low_tail_share": (
            float(np.mean(scf_head_bank <= _BANK_LOW_TAIL_THRESHOLD))
            if household_count
            else float("nan")
        ),
        "blended_bank_low_tail_share": (
            float(np.mean(blended_head_bank <= _BANK_LOW_TAIL_THRESHOLD))
            if household_count
            else float("nan")
        ),
        "scf_selected_bank_median": _median_or_nan(selected_scf_bank),
        "sipp_selected_bank_median": _median_or_nan(selected_sipp_bank),
        "assignment_sha256": _financial_asset_blend_sha256(
            person,
            result,
            head_mask=head_mask,
            head_snap_reported=head_snap_reported,
            head_source_is_scf=head_source_is_scf,
        ),
    }
    return result


def balance_sheet_model_seed(seed: int) -> int:
    """The balance-sheet QRF's model seed, derived from the build seed.

    The liquid-asset QRF runs on the build seed itself, and both chains draw
    one uniform per household, on its head's row, in nearly the same order.
    Run on the same seed, a household's home-value quantile would mostly
    repeat its bank-asset quantile on top of the conditioning on bank assets, so the chain takes its own stream
    (the ``scf_education_debt`` stage's pattern).
    """

    sequence = np.random.SeedSequence([int(seed), 49])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _decoded_tenure(values: pd.Series, allowed: frozenset[str], name: str) -> pd.Series:
    """Decode a tenure column (bytes or text) and refuse null or unknown values.

    A value outside ``allowed`` (the housing stage's own vocabulary) would
    match no owner value, and a null would too, so the draw would silently
    treat the household as renting. Both raise.
    """

    decoded = _decode_text_series(values)
    if decoded.isna().any():
        raise ValueError(
            f"US SCF balance sheet found {int(decoded.isna().sum())} null {name} "
            f"value(s); expected one of {sorted(allowed)}."
        )
    unknown = sorted(set(decoded) - allowed)
    if unknown:
        raise ValueError(
            f"US SCF balance sheet found unknown {name} value(s) {unknown[:5]}; "
            f"expected one of {sorted(allowed)}."
        )
    return decoded


def _recipient_tenure_flags(
    person: pd.DataFrame,
    household: pd.DataFrame,
    spm_unit: pd.DataFrame,
) -> pd.DataFrame:
    """Owner and mortgage flags for each person's household.

    ``is_homeowner`` is the household's ``tenure_type`` (CPS ``H_TENURE``)
    naming an owner. ``has_mortgage`` also needs the person's SPM unit to
    report a mortgage (``spm_unit_tenure_type``, CPS ``SPM_TENMORTSTATUS``):
    the household tenure code does not separate owners with and without one.
    """

    for table, name, columns in (
        (household, "household", ("household_id", "tenure_type")),
        (spm_unit, "spm_unit", ("spm_unit_id", "spm_unit_tenure_type")),
        (person, "person", (_HOUSEHOLD_ID_COLUMN, "person_spm_unit_id")),
    ):
        missing = [column for column in columns if column not in table.columns]
        if missing:
            raise ValueError(
                f"US SCF balance sheet requires {name} column(s): {missing}."
            )
    household_tenure = _decoded_tenure(
        household["tenure_type"], _HOUSEHOLD_TENURE_VALUES, "household tenure_type"
    )
    unit_tenure = _decoded_tenure(
        spm_unit["spm_unit_tenure_type"],
        _SPM_TENURE_VALUES,
        "spm_unit_tenure_type",
    )
    household_index = _integral_ids(
        household["household_id"], "household_id", unique=True
    )
    unit_index = _integral_ids(spm_unit["spm_unit_id"], "spm_unit_id", unique=True)
    owner_by_household = pd.Series(
        household_tenure.isin(_OWNER_TENURE_TYPES).to_numpy(), index=household_index
    )
    mortgage_by_unit = pd.Series(
        unit_tenure.eq(_MORTGAGE_SPM_TENURE_TYPE).to_numpy(), index=unit_index
    )
    owner = owner_by_household.reindex(
        _integral_ids(person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False)
    )
    mortgage = mortgage_by_unit.reindex(
        _integral_ids(person["person_spm_unit_id"], "person_spm_unit_id", unique=False)
    )
    if owner.isna().any() or mortgage.isna().any():
        raise ValueError(
            "US SCF balance sheet could not map every person to a household "
            "tenure and an SPM-unit tenure."
        )
    is_homeowner = owner.to_numpy(dtype=bool)
    return pd.DataFrame(
        {
            "is_homeowner": is_homeowner.astype(np.float64),
            "has_mortgage": (is_homeowner & mortgage.to_numpy(dtype=bool)).astype(
                np.float64
            ),
        },
        index=person.index,
    )


def _household_liquid_leaves(
    person: pd.DataFrame, leaves: pd.DataFrame
) -> pd.DataFrame:
    """Each household's three liquid leaves, summed over its members.

    The one aggregation both the draw and the gate use: each leaf is read as
    float64 (a missing value counts as 0), members are summed in
    ``person_id`` order, and the result is indexed by the exact household id
    (:func:`_integral_ids`). So the same stored values give the same sums
    whatever their dtype or row order.

    Raises:
        KeyError: If ``person_id``, the household id or a leaf is missing.
        ValueError: If an id or a leaf cannot be read exactly
            (:func:`_real_values`).
    """

    columns = list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    person_ids = _integral_ids(
        person[US_SCHEMA.person_id_column], US_SCHEMA.person_id_column, unique=False
    )
    household_ids = _integral_ids(
        person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
    )
    values = _real_values(leaves, US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    order = np.argsort(person_ids, kind="stable")
    return (
        pd.DataFrame(values[order], index=household_ids[order], columns=columns)
        .fillna(0.0)
        .groupby(level=0, sort=True)
        .sum()
    )


def impute_us_scf_balance_sheet(
    person: pd.DataFrame,
    household: pd.DataFrame,
    spm_unit: pd.DataFrame,
    donor: pd.DataFrame,
    financial_assets: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw each household's balance sheet and compute net worth from it.

    One chained, SCF-weighted QRF draws the 14 components of
    :data:`SCF_BALANCE_SHEET_COMPONENTS` for each household's householder
    (:func:`_balance_sheet_head`), conditioned on the householder's nine asset
    predictors, the household's owner flag, the householder's SPM-unit
    mortgage flag, and the household's three liquid leaves as
    ``financial_assets`` holds them (summed over its members, so from
    whichever source the blend chose, in float64 and ``person_id`` order, as
    :func:`_household_liquid_leaves` sums them). A non-owner then gets no home
    value and no mortgage, and an owner without a mortgage gets no mortgage.

    Args:
        person: The recipient person table.
        household: The recipient household table (``household_id``,
            ``tenure_type``).
        spm_unit: The recipient SPM-unit table (``spm_unit_id``,
            ``spm_unit_tenure_type``).
        donor: The SCF donor table (:func:`load_scf_2022_financial_asset_donor`).
        financial_assets: The three liquid leaves, indexed like ``person``;
            none may be negative.
        seed: Build imputation seed. The chain runs on its own stream,
            :func:`balance_sheet_model_seed` of it, so a household's draw
            here does not reuse the uniforms of its liquid-asset draw.
        n_estimators: Forest size per target.

    Returns:
        ``(household_result, person_result)``. ``household_result`` is
        indexed like ``household``: the 14 components, ``liquid_assets``,
        signed ``net_worth`` and the two household equity inputs.
        ``person_result`` is indexed like ``person``: ``home_equity`` on each
        householder, 0 for everyone else. ``household_result.attrs`` names
        the head rule under ``"head_selector"``.
    """

    from microcosm.fit import QRF

    if "household_id" not in household:
        raise ValueError("US SCF balance sheet requires household_id.")
    components = tuple(SCF_BALANCE_SHEET_COMPONENTS)
    donor_missing = [
        column
        for column in (*SCF_BALANCE_SHEET_PREDICTORS, *components, _DONOR_WEIGHT_COLUMN)
        if column not in donor.columns
    ]
    if donor_missing:
        raise ValueError(f"SCF donor table missing column(s): {donor_missing}.")
    fit_frame = donor.loc[
        :, [*SCF_BALANCE_SHEET_PREDICTORS, *components, _DONOR_WEIGHT_COLUMN]
    ].copy()
    for column in (*SCF_BALANCE_SHEET_PREDICTORS, *components):
        fit_frame[column] = pd.to_numeric(fit_frame[column], errors="coerce")
        if not np.isfinite(fit_frame[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"SCF donor column {column!r} contains nonfinite values.")
    for column in components:
        if column in _SIGNED_BALANCE_SHEET_COMPONENTS:
            continue
        negative = int(np.count_nonzero(fit_frame[column].to_numpy() < 0))
        if negative:
            raise ValueError(
                f"SCF donor column {column!r} has {negative} negative value(s); "
                "only business and nonresidential real-estate equity are signed."
            )

    household_ids = _integral_ids(
        person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
    )
    liquid_columns = US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    missing_liquid = [c for c in liquid_columns if c not in financial_assets.columns]
    if missing_liquid or not financial_assets.index.equals(person.index):
        raise ValueError(
            "US SCF balance sheet needs the three liquid leaves for every person, "
            f"indexed like the person table: missing {missing_liquid}."
        )
    negative = {
        column: int(count)
        for column in liquid_columns
        if (count := np.count_nonzero(_real_values(financial_assets, (column,)) < 0))
    }
    if negative:
        raise ValueError(
            f"US SCF balance sheet found negative liquid leaves: {negative}."
        )
    liquid = _household_liquid_leaves(person, financial_assets)
    head_mask, head_selector = _balance_sheet_head(person)
    head_household_ids = household_ids[head_mask]
    features = pd.concat(
        [
            _household_head_predictor_table(person),
            _recipient_tenure_flags(person, household, spm_unit),
        ],
        axis=1,
    ).loc[head_mask]
    head_liquid = liquid.reindex(head_household_ids)
    for column in liquid_columns:
        features[column] = head_liquid[column].to_numpy(dtype=np.float64)

    fitted = QRF(
        n_estimators=int(n_estimators), seed=balance_sheet_model_seed(seed)
    ).fit(
        fit_frame,
        predictors=list(SCF_BALANCE_SHEET_PREDICTORS),
        targets=list(components),
        weights=_DONOR_WEIGHT_COLUMN,
    )
    drawn = fitted.predict(features.loc[:, list(SCF_BALANCE_SHEET_PREDICTORS)])
    sheet = pd.DataFrame(index=pd.Index(head_household_ids))
    for column in components:
        values = pd.to_numeric(drawn[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(values).all():
            raise ValueError(f"US SCF balance-sheet draw of {column!r} is nonfinite.")
        sheet[column] = values
    owner = features["is_homeowner"].to_numpy(dtype=np.float64) > 0
    mortgage = features["has_mortgage"].to_numpy(dtype=np.float64) > 0
    sheet.loc[~owner, "scf_primary_residence_value"] = 0.0
    sheet.loc[~owner, "scf_primary_residence_debt"] = 0.0
    sheet.loc[~mortgage, "scf_primary_residence_debt"] = 0.0
    sheet["liquid_assets"] = head_liquid.sum(axis=1).to_numpy(dtype=np.float64)
    sheet["net_worth"] = sheet["liquid_assets"] + sum(
        sign * sheet[column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    sheet["household_business_assets_equity"] = sheet["scf_business_equity"]
    sheet["household_other_real_estate_equity"] = (
        sheet["scf_other_residential_real_estate_value"]
        - sheet["scf_other_residential_real_estate_debt"]
        + sheet["scf_nonresidential_real_estate_equity"]
    )
    target_ids = _integral_ids(household["household_id"], "household_id", unique=True)
    aligned = sheet.reindex(target_ids)
    if aligned["net_worth"].isna().any():
        missing = target_ids[aligned["net_worth"].isna().to_numpy()][:5].tolist()
        raise ValueError(
            f"US SCF balance sheet does not cover household id(s) {missing}."
        )
    household_result = aligned.set_axis(household.index, axis=0)
    household_result.attrs["head_selector"] = head_selector

    home_equity = np.zeros(len(person), dtype=np.float64)
    home_equity[np.flatnonzero(head_mask)] = (
        sheet["scf_primary_residence_value"] - sheet["scf_primary_residence_debt"]
    ).to_numpy(dtype=np.float64)
    person_result = pd.DataFrame({"home_equity": home_equity}, index=person.index)
    return household_result, person_result


def _integral_ids(values: pd.Series, name: str, *, unique: bool) -> np.ndarray:
    """Entity ids as ``int64``, refusing ids that do not fit exactly.

    Integer storage (signed, unsigned or nullable) is read exactly and must
    fit in ``int64``. Float storage must be integral and within ``2**53``,
    where every integer has its own float. Object storage is read value by
    value: a Python or NumPy integer exactly, a float as above. Anything else
    (a missing, fractional, boolean or text id) is refused, so no two
    distinct ids share an encoding. With ``unique``, a duplicate id is
    refused too.
    """

    int64 = np.iinfo(np.int64)
    if values.isna().any():
        raise ValueError(f"US SCF balance sheet found a missing {name} value.")
    dtype = values.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"US SCF balance sheet found a boolean {name} column.")
    if pd.api.types.is_integer_dtype(dtype):
        if pd.api.types.is_unsigned_integer_dtype(dtype) and len(values):
            if int(values.max()) > int64.max:
                raise ValueError(
                    f"US SCF balance sheet found a {name} value beyond int64."
                )
        ids = values.to_numpy(dtype=np.int64)
    elif pd.api.types.is_float_dtype(dtype):
        numeric = values.to_numpy(dtype=np.float64)
        if not bool(
            (
                np.isfinite(numeric)
                & (numeric == np.trunc(numeric))
                & (np.abs(numeric) <= 2.0**53)
            ).all()
        ):
            raise ValueError(f"US SCF balance sheet found a non-integral {name} value.")
        ids = numeric.astype(np.int64)
    else:
        exact: list[int] = []
        for value in values.tolist():
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"US SCF balance sheet found a boolean {name} value.")
            if isinstance(value, (int, np.integer)):
                number = int(value)
            elif isinstance(value, (float, np.floating)) and (
                np.isfinite(value)
                and float(value) == np.trunc(value)
                and abs(float(value)) <= 2.0**53
            ):
                number = int(value)
            else:
                raise ValueError(
                    f"US SCF balance sheet found a non-integral {name} value."
                )
            if not int64.min <= number <= int64.max:
                raise ValueError(
                    f"US SCF balance sheet found a {name} value beyond int64."
                )
            exact.append(number)
        ids = np.asarray(exact, dtype=np.int64)
    if unique:
        duplicated = pd.Series(ids)
        duplicated = duplicated[duplicated.duplicated()].unique()[:5].tolist()
        if duplicated:
            raise ValueError(
                f"US SCF balance sheet found duplicate {name} value(s) {duplicated}."
            )
    return ids


def _with_exact_unit_ids(person: pd.DataFrame) -> pd.DataFrame:
    """The person table with household and SPM-unit ids read exactly as int64.

    The SIPP model and the SNAP-receipt flag (microcosm#1712) group and map on
    these ids with pandas, which is exact for integer storage but lossy past
    ``2**53`` in float or mixed object storage, where two ids can merge. So
    both get the ids as :func:`_integral_ids` reads them; integer values are
    unchanged. A missing column is left for the reader to refuse.
    """

    exact = {
        column: _integral_ids(person[column], column, unique=False)
        for column in (_HOUSEHOLD_ID_COLUMN, "person_spm_unit_id")
        if column in person.columns
    }
    return person.assign(**exact)


#: The largest magnitude up to which every integer has its own float64.
_FLOAT64_EXACT_INTEGER_LIMIT = 2**53


def _float64_holds_integer(value: int) -> bool:
    """Whether float64 holds the integer ``value`` exactly."""

    try:
        return int(float(value)) == value
    except OverflowError:
        return False


def _require_real_storage(values: pd.Series, name: str) -> None:
    """Refuse a column whose float64 reading would change a value.

    Integer storage (signed, unsigned, nullable) passes when float64 holds
    every value: all within ``2**53``, and past it only those float64 holds
    exactly. Float storage up to 64 bits is exact, and a wider float must
    round-trip. Object storage is read value by value: ``None``, ``pd.NA``,
    ``pd.NaT`` and NaN read as missing, as ``pd.to_numeric`` reads them;
    Python and NumPy integers float64 holds, and floats, pass. Every other
    value is refused: booleans, NumPy durations and dates (``np.timedelta64``
    is a NumPy integer type, so it is refused before the integer test),
    Decimals and Fractions (stored amounts are floats or integers; main read
    a Decimal through ``float()`` and a Fraction as missing), complex
    numbers and text. Every other dtype (categorical, datetime and so on) is
    refused too, so the digests and sums never read a real part, a parsed
    string or a rounded value in place of the stored one (microcosm#49).

    Raises:
        ValueError: If the column holds a value float64 would change, or is
            stored as anything but numbers.
    """

    dtype = values.dtype
    limit = _FLOAT64_EXACT_INTEGER_LIMIT
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"{name} is stored as {dtype}, not as amounts.")
    if pd.api.types.is_integer_dtype(dtype):
        present = values.dropna()
        for value in present[(present > limit) | (present < -limit)]:
            if not _float64_holds_integer(int(value)):
                raise ValueError(
                    f"{name} holds the integer {int(value)}, which float64 would round."
                )
        return
    if pd.api.types.is_float_dtype(dtype):
        if isinstance(dtype, np.dtype) and dtype.itemsize > 8:
            raw = values.to_numpy()
            finite = raw[np.isfinite(raw)]
            if (finite.astype(np.float64).astype(dtype) != finite).any():
                raise ValueError(f"{name} holds a {dtype} that float64 would round.")
        return
    if not pd.api.types.is_object_dtype(dtype):
        raise ValueError(f"{name} is stored as {dtype}, not as amounts.")
    for value in values:
        if value is None or value is pd.NA or value is pd.NaT:
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} holds the boolean {value!r}, not an amount.")
        if isinstance(value, (np.timedelta64, np.datetime64)):
            raise ValueError(
                f"{name} holds {type(value).__name__} {value!r}, not an amount."
            )
        if isinstance(value, (int, np.integer)):
            if not _float64_holds_integer(int(value)):
                raise ValueError(
                    f"{name} holds the integer {value!r}, which float64 would round."
                )
            continue
        if isinstance(value, np.floating) and np.dtype(type(value)).itemsize > 8:
            if np.isfinite(value) and np.float64(value) != value:
                raise ValueError(f"{name} holds {value!r}, which float64 would round.")
            continue
        if isinstance(value, (float, np.floating)):
            continue
        raise ValueError(
            f"{name} holds {type(value).__name__} {value!r}, not a real amount."
        )


def _real_values(table: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """``columns`` as a float64 array (a missing value as NaN), read exactly.

    Each column is checked first (:func:`_require_real_storage`); the reading
    itself is unchanged, so float64 storage gives the same bits as before.

    Raises:
        KeyError: If a column is missing.
        ValueError: If a column holds a value float64 cannot hold exactly.
    """

    for column in columns:
        _require_real_storage(table[column], column)
    return (
        table.loc[:, list(columns)]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64, na_value=np.nan)
    )


def _canonical_value_bytes(
    table: pd.DataFrame, columns: tuple[str, ...], order: np.ndarray
) -> bytes:
    """The columns' values in ``order``, as bytes that ignore storage dtype.

    Each value becomes a kind code (finite, NaN, +inf, -inf) and a
    little-endian float64 (0 for a nonfinite value, and -0.0 as 0.0), so a
    NaN written over a 0 changes the bytes, while the same values stored as
    another numeric dtype do not. A value float64 would change (a complex
    part, text, an integer float64 would round) raises ValueError
    (:func:`_real_values`), so it cannot hash as the value it replaced.
    """

    values = _real_values(table, columns)[order]
    kind = np.select(
        [np.isnan(values), np.isposinf(values), np.isneginf(values)],
        [1, 2, 3],
        default=0,
    ).astype(np.int8)
    canonical = np.where(kind == 0, values, 0.0) + 0.0
    return kind.tobytes() + np.ascontiguousarray(canonical, dtype="<f8").tobytes()


#: The balance-sheet state :func:`_balance_sheet_state_sha256` hashes.
_BALANCE_SHEET_STATE_PERSON_COLUMNS: tuple[str, ...] = (
    *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
    *US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS,
)
_BALANCE_SHEET_STATE_HOUSEHOLD_COLUMNS: tuple[str, ...] = (
    *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
    *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
)


def _balance_sheet_state_sha256(
    person: pd.DataFrame, household: pd.DataFrame, spm_unit: pd.DataFrame
) -> str:
    """Digest of the balance sheet as written, its householder and their tenure.

    Person rows, in ``person_id`` order, give their household id, whether
    they are the householder (:func:`_balance_sheet_head`), the householder's
    owner and mortgage flags (0 for everyone else), the three liquid leaves
    and ``home_equity``; household rows, in ``household_id`` order, give
    ``net_worth`` and the two equity inputs. The header names the head rule,
    so declaring the line-number heads as ``is_household_head`` after the
    draw changes the digest too. Nothing is summed, so moving
    ``home_equity`` to another member, writing a NaN over a 0, moving a
    person to another household, naming another householder, changing a
    householder's owner or mortgage flag, or changing any value changes the
    digest, while reordering rows or storing the same values as another
    numeric dtype does not. (On the line-number fallback, two members with
    the same or no line number tie, and row order breaks the tie, so
    reordering them can move the head.)

    The digest binds the ids, each person's household, the householder, the
    householder's owner and mortgage flags, and the outputs. It does not hash
    the householder's nine asset predictors
    (:data:`SCF_FINANCIAL_ASSET_PREDICTORS`, built from frame columns such as
    ``employment_income_before_lsr``), the line numbers beyond the head they
    pick, or the weights; the gate reads line numbers and weights from the
    frame itself. So a predictor edited after the stage, with the outputs
    left alone, keeps the digest and passes the gate. The stage redraws the
    balance sheet on every call, so a rerun draws it on the edit.

    Raises:
        KeyError: If a hashed column is missing.
        ValueError: If an id is missing, fractional or (for ``person_id`` and
            ``household_id``) duplicated, or the householder or tenure cannot
            be read.
    """

    person_ids = _integral_ids(
        person[US_SCHEMA.person_id_column], US_SCHEMA.person_id_column, unique=True
    )
    person_households = _integral_ids(
        person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
    )
    household_ids = _integral_ids(
        household["household_id"], "household_id", unique=True
    )
    person_order = np.argsort(person_ids, kind="stable")
    household_order = np.argsort(household_ids, kind="stable")
    head, head_selector = _balance_sheet_head(person)
    tenure = _recipient_tenure_flags(person, household, spm_unit)
    drawn_on = np.stack(
        [
            head,
            head & (tenure["is_homeowner"].to_numpy(dtype=np.float64) > 0),
            head & (tenure["has_mortgage"].to_numpy(dtype=np.float64) > 0),
        ],
        axis=1,
    ).astype(np.int8)[person_order]
    header = (
        f"v{_BALANCE_SHEET_AUDIT_SCHEMA_VERSION};"
        f"head_rule:{head_selector};"
        f"person:{len(person_ids)}:head,head_owner,head_mortgage,"
        f"{','.join(_BALANCE_SHEET_STATE_PERSON_COLUMNS)};"
        f"household:{len(household_ids)}:"
        f"{','.join(_BALANCE_SHEET_STATE_HOUSEHOLD_COLUMNS)};"
    ).encode()
    return _sha256_hexdigest(
        header
        + person_ids[person_order].astype("<i8").tobytes()
        + person_households[person_order].astype("<i8").tobytes()
        + np.ascontiguousarray(drawn_on).tobytes()
        + _canonical_value_bytes(
            person, _BALANCE_SHEET_STATE_PERSON_COLUMNS, person_order
        )
        + household_ids[household_order].astype("<i8").tobytes()
        + _canonical_value_bytes(
            household, _BALANCE_SHEET_STATE_HOUSEHOLD_COLUMNS, household_order
        )
    )


def _balance_sheet_audit(
    household_result: pd.DataFrame,
    *,
    seed: int,
    state_sha256: str,
    head_selector: str,
) -> dict[str, object]:
    """Identity of a balance-sheet draw, kept in household ``attrs``.

    ``state_sha256`` (:func:`_balance_sheet_state_sha256` of the tables as
    written) lets a later reader tell whether any household's balance sheet,
    liquid leaves, householder or householder tenure changed after the draw.
    ``head_selector`` names the head rule the draw used. The counts are
    households, households whose liquid leaves exceed net worth, and
    households with a positive drawn residence value.
    """

    net_worth = household_result["net_worth"].to_numpy(dtype=np.float64)
    liquid = household_result["liquid_assets"].to_numpy(dtype=np.float64)
    return {
        "schema_version": _BALANCE_SHEET_AUDIT_SCHEMA_VERSION,
        "seed": int(seed),
        "head_selector": str(head_selector),
        "predictors": list(SCF_BALANCE_SHEET_PREDICTORS),
        "components": list(SCF_BALANCE_SHEET_COMPONENTS),
        "household_count": int(len(net_worth)),
        "liquid_above_net_worth_count": int(np.count_nonzero(liquid > net_worth)),
        # Drawn residence values above 0: a subset of tenure owners, since a
        # non-owner's value is 0, not a count of owners.
        "positive_residence_value_count": int(
            np.count_nonzero(
                household_result["scf_primary_residence_value"].to_numpy() > 0
            )
        ),
        "liquid_sum": float(liquid.sum()),
        "net_worth_sum": float(net_worth.sum()),
        "state_sha256": state_sha256,
        "component_sums": {
            column: float(household_result[column].sum())
            for column in SCF_BALANCE_SHEET_COMPONENTS
        },
    }


def _financial_assets_carry_signal(person: pd.DataFrame) -> bool:
    """Whether the persisted financial-asset surface is trustworthy as-is.

    Nonfinite or negative values mark a corrupted surface and force
    re-imputation (no draw writes a negative leaf, and the balance sheet adds
    the leaves into net worth). The
    engine-default check is JOINT across the three leaves: a surface where
    every leaf is constant (the all-zero engine default) must be re-imputed,
    but a single legitimately constant leaf must not force a redraw — bond
    holdings are ~97% zero in the donor, so a small or chunked frame can
    draw a constant bond column from a perfectly healthy imputation. A
    per-leaf nonconstancy test made pass-through platform-dependent (the
    #510 CI failure) and would silently redraw small production chunks;
    flattened cross-leaf uniqueness would accept three DISTINCT constant
    leaves, so the check requires at least one genuinely nonconstant leaf.
    """

    any_nonconstant = False
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        try:
            values = _real_values(person, (column,))[:, 0]
        except ValueError:
            # A value float64 would change is not a value the draw wrote.
            return False
        if (
            len(values) != len(person)
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            return False
        if np.unique(values).size >= 2:
            any_nonconstant = True
    return any_nonconstant


def _blend_audit_matches(
    person: pd.DataFrame,
    *,
    seed: int,
    time_period: int,
) -> bool:
    """Whether the frame's blend audit is the stage's record for it.

    The gate's own record check (:func:`_blend_record_failures`) decides, so
    carry keeps only an audit the gate accepts. Leaves carried past a changed
    SNAP report, or edited after the draw, an edited field, or a field of the
    wrong type, are redrawn, never carried (microcosm#49).
    """

    audit = person.attrs.get(FINANCIAL_ASSET_BLEND_AUDIT_KEY)
    if not isinstance(audit, Mapping):
        return False
    try:
        failures, _ = _blend_record_failures(
            person, audit, seed=int(seed), time_period=int(time_period)
        )
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return False
    return not failures


def with_us_scf_wealth_inputs(
    frame: Frame,
    *,
    seed: int,
    time_period: int,
    scf_donor: pd.DataFrame,
    sipp_donor: pd.DataFrame | None = None,
) -> Frame:
    """Impute blended financial assets and the household balance sheet.

    Financial assets a frame already carries pass through untouched when all
    three leaves are finite, nonnegative and not all constant; when a SIPP donor is
    supplied, the frame must also carry the matching blend audit, so a former
    SCF-only checkpoint heals into the #374 blend. The household balance
    sheet is drawn on every call, on the leaves, tenure and predictors the
    returned frame carries, so no earlier draw can go stale (microcosm#49).
    The draw is seeded, so a repeated call writes the same values.

    Args:
        frame: A US-schema frame whose person table carries the recipient
            source columns.
        seed: Build-wide imputation seed.
        time_period: The dataset's time period, used with ``seed`` for the
            household source selector.
        scf_donor: The SCF financial-asset donor table (from
            :func:`load_scf_2022_financial_asset_donor`).
        sipp_donor: Optional SIPP financial-asset donor table. Supplying it
            enables the seeded 50/50 SIPP/SCF blend; omitting it preserves the
            historical SCF-only behavior for existing callers.

    Returns:
        A new frame whose person table carries all three asset columns and
        ``home_equity``, and whose household table carries signed
        ``net_worth`` and the two household equity inputs.

    Raises:
        ValueError: If the frame is not US-schema, or if a ``person_id``,
            ``person_household_id``, ``household_id``, ``person_spm_unit_id``
            or ``spm_unit_id`` is missing, fractional, boolean, text or
            beyond int64 (a float-stored id must be integral and within
            2**53), or a ``person_id``, ``household_id`` or ``spm_unit_id``
            repeats. The stage reads ids exactly (:func:`_integral_ids`);
            every frame microcosm builds carries integer ids. It also refuses
            a null or unknown tenure, a household without exactly one
            householder, missing recipient or donor columns, a nonfinite or
            wrongly signed donor value, a drifted manifest, and a draw that
            is nonfinite or misses a household.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US SCF-wealth inputs require the US schema.")
    # Load (and validate) the manifest stage for provenance even when the
    # imputation is skipped, so a manifest/runtime drift fails loudly.
    us_scf_wealth_stage_spec()
    person = frame.table("person")
    # The balance-sheet digest keys on these ids; refuse ones it cannot read
    # exactly before any fit runs.
    _integral_ids(
        person[US_SCHEMA.person_id_column], US_SCHEMA.person_id_column, unique=True
    )
    _integral_ids(person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False)
    _integral_ids(frame.table("household")["household_id"], "household_id", unique=True)
    for table, column, unique in (
        (person, "person_spm_unit_id", False),
        (frame.table("spm_unit"), "spm_unit_id", True),
    ):
        if column not in table.columns:
            raise ValueError(f"US SCF balance sheet requires column {column!r}.")
        _integral_ids(table[column], column, unique=unique)
    have_all_assets = all(
        column in person.columns for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    )
    blend_requested = sipp_donor is not None
    blend_carries_signal = not blend_requested or _blend_audit_matches(
        person,
        seed=int(seed),
        time_period=int(time_period),
    )
    assets_carry_signal = (
        have_all_assets
        and _financial_assets_carry_signal(person)
        and blend_carries_signal
    )
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    if not assets_carry_signal:
        if sipp_donor is None:
            imputed_assets = impute_us_scf_financial_assets(
                person,
                scf_donor,
                seed=int(seed),
            )
        else:
            imputed_assets = impute_us_sipp_scf_financial_assets(
                person,
                scf_donor,
                sipp_donor,
                seed=int(seed),
                time_period=int(time_period),
            )
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
            tables["person"][column] = imputed_assets[column].to_numpy(dtype=np.float64)
        if FINANCIAL_ASSET_BLEND_AUDIT_KEY in imputed_assets.attrs:
            tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = dict(
                imputed_assets.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
            )
        else:
            tables["person"].attrs.pop(FINANCIAL_ASSET_BLEND_AUDIT_KEY, None)
    # The balance sheet conditions on the liquid leaves, tenure and predictors
    # as they are now, so it is drawn on every call.
    _write_balance_sheet(tables, scf_donor, seed=int(seed))
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _write_balance_sheet(
    tables: dict[str, pd.DataFrame],
    scf_donor: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> None:
    """Draw the balance sheet on the tables' liquid leaves and write it in place.

    Writes household ``net_worth`` and the two equity inputs, person
    ``home_equity``, and the audit in the household table's ``attrs``.
    """

    household_result, person_result = impute_us_scf_balance_sheet(
        tables["person"],
        tables["household"],
        tables["spm_unit"],
        scf_donor,
        tables["person"].loc[:, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)],
        seed=int(seed),
        n_estimators=n_estimators,
    )
    for column in (
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
    ):
        tables["household"][column] = household_result[column].to_numpy(
            dtype=np.float64
        )
    for column in US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS:
        tables["person"][column] = person_result[column].to_numpy(dtype=np.float64)
    tables["household"].attrs[BALANCE_SHEET_AUDIT_KEY] = _balance_sheet_audit(
        household_result,
        seed=int(seed),
        state_sha256=_balance_sheet_state_sha256(
            tables["person"], tables["household"], tables["spm_unit"]
        ),
        head_selector=str(household_result.attrs["head_selector"]),
    )


def us_scf_wealth_summary(frame: Frame) -> dict[str, object]:
    """Weighted financial-asset, net-worth and balance-sheet diagnostics."""

    person = frame.table("person")
    household = frame.table("household")
    blend_audit = person.attrs.get(FINANCIAL_ASSET_BLEND_AUDIT_KEY)
    balance_sheet_audit = household.attrs.get(BALANCE_SHEET_AUDIT_KEY)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    total_weight = float(weights.sum())
    household_weights = np.asarray(
        frame.resolve_weights("household").values, dtype=np.float64
    )
    total_household_weight = float(household_weights.sum())

    def _nonzero_share(column: str) -> float:
        values = pd.to_numeric(person[column], errors="coerce").fillna(0.0).to_numpy()
        positive = values > 0
        return (
            float(weights[positive].sum()) / total_weight if total_weight > 0 else 0.0
        )

    def _mean_positive(column: str) -> float:
        values = pd.to_numeric(person[column], errors="coerce").fillna(0.0).to_numpy()
        positive = values > 0
        positive_weight = float(weights[positive].sum())
        return (
            float(np.average(values[positive], weights=weights[positive]))
            if positive_weight > 0
            else 0.0
        )

    unique_counts = {
        column: int(pd.to_numeric(person[column], errors="coerce").dropna().nunique())
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
        if column in person.columns
    }
    net_worth = (
        pd.to_numeric(household["net_worth"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if "net_worth" in household
        else np.asarray([], dtype=np.float64)
    )
    finite_net_worth = np.isfinite(net_worth)

    def _net_worth_share(mask: np.ndarray) -> float:
        return (
            float(household_weights[mask].sum()) / total_household_weight
            if total_household_weight > 0 and len(mask) == len(household_weights)
            else 0.0
        )

    return {
        "bank_account_assets_nonzero_share": _nonzero_share("bank_account_assets")
        if "bank_account_assets" in person.columns
        else 0.0,
        "stock_assets_nonzero_share": _nonzero_share("stock_assets")
        if "stock_assets" in person.columns
        else 0.0,
        "bond_assets_nonzero_share": _nonzero_share("bond_assets")
        if "bond_assets" in person.columns
        else 0.0,
        "bank_account_assets_mean_positive": _mean_positive("bank_account_assets")
        if "bank_account_assets" in person.columns
        else 0.0,
        "bank_nonzero_share_band": list(_BANK_NONZERO_SHARE_BAND),
        "stock_nonzero_share_band": list(_STOCK_NONZERO_SHARE_BAND),
        "bond_nonzero_share_band": list(_BOND_NONZERO_SHARE_BAND),
        "unique_counts": unique_counts,
        "net_worth_unique_count": int(
            pd.to_numeric(household["net_worth"], errors="coerce").dropna().nunique()
        )
        if "net_worth" in household
        else 0,
        "net_worth_nonfinite": int(np.count_nonzero(~np.isfinite(net_worth))),
        "net_worth_nonzero_share": _net_worth_share(
            finite_net_worth & (net_worth != 0)
        ),
        "net_worth_positive_share": _net_worth_share(
            finite_net_worth & (net_worth > 0)
        ),
        "net_worth_negative_share": _net_worth_share(
            finite_net_worth & (net_worth < 0)
        ),
        "net_worth_weighted_total": float(
            np.sum(np.where(finite_net_worth, net_worth, 0.0) * household_weights)
        )
        if len(net_worth) == len(household_weights)
        else 0.0,
        "net_worth_nonzero_share_band": list(_NET_WORTH_NONZERO_SHARE_BAND),
        "net_worth_positive_share_band": list(_NET_WORTH_POSITIVE_SHARE_BAND),
        "net_worth_negative_share_band": list(_NET_WORTH_NEGATIVE_SHARE_BAND),
        "financial_asset_blend": (
            dict(blend_audit) if isinstance(blend_audit, Mapping) else None
        ),
        "balance_sheet": (
            dict(balance_sheet_audit)
            if isinstance(balance_sheet_audit, Mapping)
            else None
        ),
        "liquid_above_net_worth_share": _liquid_above_net_worth_share(
            person, household, household_weights
        ),
    }


def _household_liquid(person: pd.DataFrame, household: pd.DataFrame) -> np.ndarray:
    """Each household's liquid leaves, in ``household`` row order.

    Summed by the draw's own aggregation (:func:`_household_liquid_leaves`:
    float64, members in ``person_id`` order, each leaf over the household,
    then the three leaves), so a household compares with its net worth
    exactly as in the draw, whatever dtype or row order the leaves are stored
    in. A missing leaf counts as 0, as in the share summaries (the frame
    checks report nonfinite and negative leaves).
    """

    households = _integral_ids(household["household_id"], "household_id", unique=True)
    return (
        _household_liquid_leaves(person, person)
        .reindex(households)
        .fillna(0.0)
        .sum(axis=1)
        .to_numpy(dtype=np.float64)
    )


def _liquid_above_net_worth_share(
    person: pd.DataFrame, household: pd.DataFrame, household_weights: np.ndarray
) -> float | None:
    """Weighted share of households whose liquid leaves exceed net worth."""

    columns = [
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        _HOUSEHOLD_ID_COLUMN,
        US_SCHEMA.person_id_column,
    ]
    if (
        "net_worth" not in household
        or "household_id" not in household
        or any(column not in person.columns for column in columns)
        or len(household_weights) != len(household)
    ):
        return None
    try:
        liquid = _household_liquid(person, household)
    except ValueError:
        return None
    net_worth = pd.to_numeric(household["net_worth"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    total = float(household_weights.sum())
    if total <= 0:
        return None
    return float(household_weights[liquid > net_worth].sum()) / total


def _sums_agree(recorded: float, current: float) -> bool:
    """Whether two finite sums agree to the audit's relative tolerance.

    A nonfinite operand never agrees: an overflowed sum would otherwise meet
    an infinite tolerance.
    """

    if not (np.isfinite(recorded) and np.isfinite(current)):
        return False
    return abs(recorded - current) <= 1e-6 * max(1.0, abs(recorded), abs(current))


def _frame_sum(table: pd.DataFrame, columns: tuple[str, ...]) -> float:
    """The sum of ``columns`` over every row, NaN if any value is missing.

    A value float64 cannot hold exactly also gives NaN, so no sum agrees.
    """

    try:
        return float(_real_values(table, columns).sum())
    except ValueError:
        return float("nan")


def _liquid_leaf_placement_failures(person: pd.DataFrame) -> list[str]:
    """Why the liquid leaves are not on one lowest-line-number member each.

    The blend carries the three leaves to the lowest-line-number member
    (:func:`_household_head_mask`, the manifest's ``lowest_line_number_member``)
    and writes 0 for everyone else, so a person holding a nonzero leaf must
    have the household's lowest line number (a missing one reads as 9,999,
    as in the mask), and no household has two such people. Read this way,
    line-number ties and row order cannot move the check (microcosm#49).
    """

    try:
        household = _integral_ids(
            person[_HOUSEHOLD_ID_COLUMN], _HOUSEHOLD_ID_COLUMN, unique=False
        )
        line_number = _line_numbers(person)
        leaves = _real_values(person, US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
        lowest = pd.Series(line_number).groupby(household).transform("min").to_numpy()
    except (KeyError, TypeError, ValueError) as error:
        return [f"Liquid-leaf carrier cannot be read: {error}"]
    holds = (np.isfinite(leaves) & (leaves != 0)).any(axis=1)
    failures: list[str] = []
    off_carrier = int(np.count_nonzero(holds & (line_number != lowest)))
    if off_carrier:
        failures.append(
            f"Liquid leaves are nonzero on {off_carrier} person(s) without their "
            "household's lowest line number, the blend's carrier "
            f"({_LIQUID_LEAF_CARRIER!r})."
        )
    shared = int(np.count_nonzero(pd.Series(holds).groupby(household).sum() > 1))
    if shared:
        failures.append(
            f"Liquid leaves are nonzero on more than one person in {shared} "
            "household(s); the blend writes them on one carrier."
        )
    return failures


def _balance_sheet_frame_failures(
    frame: Frame, *, check_leaf_carrier: bool
) -> list[str]:
    """Why the frame's balance-sheet outputs are malformed (empty if not).

    Needs no audit, so it also checks a frame read back from H5: the three
    liquid leaves are finite and nonnegative (the manifest's nonnegative
    outputs), the two household equity inputs and ``home_equity`` are
    finite, ``home_equity`` sits on householders only
    (:func:`_balance_sheet_head`), it is 0 where the household's
    ``tenure_type`` is not an owner's, and it is not negative for an owner
    without a mortgage (the draw writes no mortgage debt there, and the
    residence value is never negative). With ``check_leaf_carrier``, the
    liquid leaves must sit on one member per household, who has its lowest
    line number (:func:`_liquid_leaf_placement_failures`): that is the
    blend's carrier rule, and the SCF-only stage keeps leaves wherever a
    frame carries them. Every value these checks read, and ``net_worth``,
    must be one float64 holds exactly (:func:`_real_values`). Without the
    audit nothing ties ``net_worth`` or a mortgaged owner's equity to the
    draw: only placement, tenure, storage and these signs are checked.
    """

    person = frame.table("person")
    household = frame.table("household")
    failures: list[str] = []
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        try:
            values = _real_values(person, (column,))[:, 0]
        except ValueError as error:
            failures.append(f"{column}: {error}")
            continue
        if not np.isfinite(values).all():
            failures.append(
                f"{column}: {int(np.count_nonzero(~np.isfinite(values)))} "
                "nonfinite value(s)."
            )
        negative = int(np.count_nonzero(np.isfinite(values) & (values < 0)))
        if negative:
            failures.append(f"{column}: {negative} negative value(s).")
    if check_leaf_carrier:
        failures.extend(_liquid_leaf_placement_failures(person))
    for column in US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS:
        try:
            values = _real_values(household, (column,))[:, 0]
        except ValueError as error:
            failures.append(f"{column}: {error}")
            continue
        if not np.isfinite(values).all():
            failures.append(
                f"{column}: {int(np.count_nonzero(~np.isfinite(values)))} "
                "nonfinite value(s)."
            )
    for column in US_SCF_NET_WORTH_OUTPUT_COLUMNS:
        try:
            _real_values(household, (column,))
        except ValueError as error:
            failures.append(f"{column}: {error}")
    try:
        home_equity = _real_values(person, ("home_equity",))[:, 0]
    except ValueError as error:
        failures.append(f"home_equity: {error}")
        return failures
    finite = np.isfinite(home_equity)
    if not finite.all():
        failures.append(
            f"home_equity: {int(np.count_nonzero(~finite))} nonfinite value(s)."
        )
    try:
        head, _ = _balance_sheet_head(person)
        tenure = _recipient_tenure_flags(person, household, frame.table("spm_unit"))
        is_homeowner = tenure["is_homeowner"].to_numpy(dtype=np.float64)
        has_mortgage = tenure["has_mortgage"].to_numpy(dtype=np.float64)
    except (KeyError, ValueError) as error:
        failures.append(f"Balance-sheet householder or tenure cannot be read: {error}")
        return failures
    held = finite & (home_equity != 0)
    off_head = int(np.count_nonzero(held & ~head))
    if off_head:
        failures.append(
            f"home_equity is nonzero on {off_head} person(s) who are not their "
            "household's householder."
        )
    non_owner = int(np.count_nonzero(held & head & (is_homeowner == 0)))
    if non_owner:
        failures.append(
            f"home_equity is nonzero for {non_owner} household(s) whose "
            "tenure_type is not an owner's: the balance sheet was drawn on "
            "another tenure."
        )
    negative_outright = int(
        np.count_nonzero(
            finite
            & head
            & (is_homeowner == 1)
            & (has_mortgage == 0)
            & (home_equity < 0)
        )
    )
    if negative_outright:
        failures.append(
            f"home_equity is negative for {negative_outright} owner household(s) "
            "without a mortgage: the balance sheet draws no mortgage debt there."
        )
    return failures


def _balance_sheet_count_failures(
    frame: Frame, audit: Mapping[str, object]
) -> list[str]:
    """Why the audit's recorded counts are not the frame's (empty if they are)."""

    person = frame.table("person")
    household = frame.table("household")
    counts = {
        key: audit.get(key)
        for key in (
            "household_count",
            "liquid_above_net_worth_count",
            "positive_residence_value_count",
        )
    }
    bad = sorted(key for key in counts if _audit_integer(audit, key) is None)
    if bad:
        return [
            f"Balance-sheet audit cannot be verified: count(s) {bad} missing "
            "or not integers."
        ]
    try:
        liquid = _household_liquid(person, household)
        owners = int(
            _decoded_tenure(
                household["tenure_type"],
                _HOUSEHOLD_TENURE_VALUES,
                "household tenure_type",
            )
            .isin(_OWNER_TENURE_TYPES)
            .sum()
        )
        net_worth = _real_values(household, ("net_worth",))[:, 0]
        home_equity = _real_values(person, ("home_equity",))[:, 0]
    except (KeyError, ValueError) as error:
        return [f"Balance-sheet audit counts cannot be verified: {error}"]
    failures: list[str] = []
    for key, current in (
        ("household_count", len(household)),
        ("liquid_above_net_worth_count", int(np.count_nonzero(liquid > net_worth))),
    ):
        if int(counts[key]) != current:  # type: ignore[call-overload]
            failures.append(
                f"Balance-sheet audit records {key} {counts[key]}; the frame "
                f"gives {current}."
            )
    positive = int(counts["positive_residence_value_count"])  # type: ignore[call-overload]
    low = int(np.count_nonzero(home_equity > 0))
    if not low <= positive <= owners:
        failures.append(
            "Balance-sheet audit records positive_residence_value_count "
            f"{positive}, outside [{low}, {owners}]: the households with "
            "positive home_equity and the owner households."
        )
    return failures


def _balance_sheet_audit_failures(
    frame: Frame, audit: Mapping[str, object], *, require_declared_head: bool
) -> list[str]:
    """Why a balance-sheet audit does not attest the frame (empty if it does).

    The audit must come from this schema, predictor set and component list.
    Its head rule must be the one the frame now gives
    (:func:`_balance_sheet_head`), so a draw on ``is_household_head`` fails
    once the column is gone, and (with ``require_declared_head``) it must be
    ``is_household_head``. Its recorded sums must be finite and close (liquid
    plus signed components equal net worth). Its liquid and net-worth totals,
    and the component sums behind each shipped equity (business equity, other
    real-estate equity, and residence value less residence debt for
    ``home_equity``), must be the frame's. Its counts must be the frame's: the
    households, those whose liquid leaves exceed net worth, and a positive
    residence-value count between the households with positive
    ``home_equity`` and the owner households. Its digest
    (:func:`_balance_sheet_state_sha256`) must match the frame row by row,
    which also binds the head rule, each householder and their owner and
    mortgage flags.
    """

    person = frame.table("person")
    household = frame.table("household")
    failures: list[str] = []
    unknown = sorted(
        str(key) for key in audit if key not in _BALANCE_SHEET_AUDIT_FIELDS
    )
    if unknown:
        failures.append(
            f"Balance-sheet audit has fields this stage does not write: {unknown}."
        )
    if (
        _audit_integer(audit, "schema_version") != _BALANCE_SHEET_AUDIT_SCHEMA_VERSION
        or _audit_strings(audit, "predictors") != SCF_BALANCE_SHEET_PREDICTORS
        or _audit_strings(audit, "components") != tuple(SCF_BALANCE_SHEET_COMPONENTS)
    ):
        failures.append(
            "Balance-sheet audit comes from another audit schema, predictor set "
            "or component list."
        )
    seed = _audit_integer(audit, "seed")
    if seed is None or seed < 0:
        # The draw seeds a NumPy SeedSequence, which takes no negative seed.
        failures.append(
            "Balance-sheet audit records no nonnegative integer seed: "
            f"{audit.get('seed')!r}."
        )
    recorded_selector = audit.get("head_selector")
    if not isinstance(recorded_selector, str):
        failures.append(
            f"Balance-sheet audit records no head rule: {recorded_selector!r}."
        )
    else:
        if require_declared_head and recorded_selector != _DECLARED_HEAD_COLUMN:
            failures.append(
                "Balance-sheet audit was drawn on head rule "
                f"{recorded_selector!r}, not {_DECLARED_HEAD_COLUMN!r}."
            )
        current_selector = _balance_sheet_head_selector(person)
        if recorded_selector != current_selector:
            failures.append(
                "Balance-sheet audit was drawn on head rule "
                f"{recorded_selector!r}; the frame now gives {current_selector!r}."
            )
    failures.extend(_balance_sheet_count_failures(frame, audit))
    recorded = audit.get("component_sums")
    if not isinstance(recorded, Mapping) or set(recorded) != set(
        SCF_BALANCE_SHEET_COMPONENTS
    ):
        failures.append(
            "Balance-sheet audit cannot be verified: its component_sums are not "
            "one sum per component."
        )
        return failures
    sums = {
        "liquid_sum": _audit_real(audit, "liquid_sum"),
        "net_worth_sum": _audit_real(audit, "net_worth_sum"),
        **{column: _audit_real(recorded, column) for column in recorded},
    }
    untyped = sorted(key for key, value in sums.items() if value is None)
    if untyped:
        failures.append(
            f"Balance-sheet audit cannot be verified: sum(s) {untyped} are not "
            "real numbers."
        )
        return failures
    if not np.isfinite(list(sums.values())).all():
        failures.append("Balance-sheet audit cannot be verified: a sum is nonfinite.")
        return failures
    liquid_sum = float(sums["liquid_sum"])  # type: ignore[arg-type]
    net_worth_sum = float(sums["net_worth_sum"])  # type: ignore[arg-type]
    component_sums = {
        column: float(sums[column])  # type: ignore[arg-type]
        for column in SCF_BALANCE_SHEET_COMPONENTS
    }
    # Every component but the two signed equities is a gross value or a debt
    # balance, drawn nonnegative (the donor refuses negative values there).
    negative = sorted(
        column
        for column, total in component_sums.items()
        if column not in _SIGNED_BALANCE_SHEET_COMPONENTS and total < 0
    )
    if negative:
        failures.append(
            f"Balance-sheet audit records negative sums for unsigned components "
            f"{negative}."
        )
    implied = liquid_sum + sum(
        sign * component_sums[column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    if not _sums_agree(implied, net_worth_sum):
        failures.append(
            "Balance-sheet audit does not close: liquid plus signed "
            f"components sum to {implied:,.0f}, net worth to {net_worth_sum:,.0f}."
        )
    for label, recorded_total, current_total in (
        (
            "liquid",
            liquid_sum,
            _frame_sum(person, US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS),
        ),
        ("net-worth", net_worth_sum, _frame_sum(household, ("net_worth",))),
        (
            "business-equity",
            component_sums["scf_business_equity"],
            _frame_sum(household, ("household_business_assets_equity",)),
        ),
        (
            "other real-estate equity",
            component_sums["scf_other_residential_real_estate_value"]
            - component_sums["scf_other_residential_real_estate_debt"]
            + component_sums["scf_nonresidential_real_estate_equity"],
            _frame_sum(household, ("household_other_real_estate_equity",)),
        ),
        (
            "home-equity",
            component_sums["scf_primary_residence_value"]
            - component_sums["scf_primary_residence_debt"],
            _frame_sum(person, ("home_equity",)),
        ),
    ):
        if not _sums_agree(recorded_total, current_total):
            failures.append(
                f"Balance-sheet audit records {label} total "
                f"{recorded_total:,.0f}; the frame holds {current_total:,.0f}."
            )
    try:
        current_state = _balance_sheet_state_sha256(
            person, household, frame.table("spm_unit")
        )
    except (KeyError, ValueError) as error:
        failures.append(f"Balance-sheet state cannot be read: {error}")
    else:
        recorded_state = audit.get("state_sha256")
        if not isinstance(recorded_state, str) or recorded_state != current_state:
            failures.append(
                "Household balance sheet no longer matches its draw: a later "
                "stage changed net_worth, an equity input, home_equity, a "
                "liquid leaf, a householder or a householder's tenure, or "
                "moved a person or a value."
            )
    return failures


def _blend_record_failures(
    person: pd.DataFrame,
    audit: Mapping[str, object],
    *,
    seed: int | None = None,
    time_period: int | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Why the blend audit is not the stage's record for the frame, and the
    frame's own values.

    The stage's carry check and the gate share it, so carry keeps only an
    audit the gate accepts (microcosm#49). The audit must be this stage's draw
    (:func:`_blend_audit_header_failures`, with ``seed`` and ``time_period``
    when the caller knows them), hold no field the draw does not write, and
    its digest must attest the frame's SNAP reports, sources and leaves.
    Every field the frame determines must equal the frame's: the source and
    SNAP counts, the two shares, the threshold, the bank medians and the
    blended low tail. The SCF-only low tail needs the parallel draw, so it
    must be a share whose household count lies between the SCF-selected
    households' low-tail count and that count plus the SIPP-selected
    households: the shipped SCF banks are that draw's. A malformed field or
    an unreadable frame is a failure, not an exception. The second value
    holds the frame's counts, shares and medians, for the gate's plausibility
    bands.
    """

    failures = [
        f"SIPP/SCF blend audit {failure}."
        for failure in _blend_audit_header_failures(
            audit, seed=seed, time_period=time_period
        )
    ]
    unknown = sorted(
        str(key) for key in audit if key not in _FINANCIAL_ASSET_BLEND_AUDIT_FIELDS
    )
    if unknown:
        failures.append(
            f"SIPP/SCF blend audit has fields this stage does not write: {unknown}."
        )
    recorded_seed = _audit_integer(audit, "seed")
    recorded_period = _audit_integer(audit, "time_period")
    assigned = False
    try:
        if recorded_seed is None or recorded_period is None:
            raise ValueError("the audit records no integer seed and period")
        head_mask, head_sipp_required, expected_source_is_scf = (
            _blend_source_assignment(
                person, seed=recorded_seed, time_period=recorded_period
            )
        )
    except (KeyError, TypeError, ValueError) as error:
        failures.append(f"SIPP/SCF blend audit cannot be verified: {error}")
        expected_source_is_scf = np.asarray([], dtype=bool)
        head_sipp_required = np.asarray([], dtype=bool)
        head_mask = np.zeros(len(person), dtype=bool)
    else:
        assigned = True
        assignment_failure = _blend_assignment_failure(
            person,
            audit,
            assignment=(head_mask, head_sipp_required, expected_source_is_scf),
        )
        if assignment_failure is not None:
            failures.append(
                "SIPP/SCF blend audit does not attest this frame's SNAP "
                f"reports, sources and liquid leaves: {assignment_failure}."
            )
    household_count = int(len(expected_source_is_scf))
    scf_count = int(np.count_nonzero(expected_source_is_scf))
    sipp_count = household_count - scf_count
    snap_count = int(np.count_nonzero(head_sipp_required))
    count_keys = (
        "household_count",
        "scf_household_count",
        "sipp_household_count",
        "snap_reported_household_count",
    )
    recorded = {key: _audit_integer(audit, key) for key in count_keys}
    untyped = [key for key, value in recorded.items() if value is None]
    if untyped:
        failures.append(
            f"SIPP/SCF blend audit records no integer {untyped}: "
            f"{[audit.get(key) for key in untyped]!r}."
        )
    recorded_counts = tuple(recorded[key] for key in count_keys[:3])
    actual_counts = (household_count, scf_count, sipp_count)
    if recorded_counts != actual_counts:
        failures.append(
            "SIPP/SCF blend audit source counts do not match the seeded "
            f"household selector: recorded={recorded_counts}, "
            f"actual={actual_counts}."
        )
    recorded_snap = recorded["snap_reported_household_count"]
    if recorded_snap is not None and recorded_snap != snap_count:
        failures.append(
            "SIPP/SCF blend audit snap_reported_household_count does not "
            f"match the frame: recorded={recorded_snap}, actual={snap_count}."
        )
    # SNAP-reporting households always take SIPP (#1712), so the seeded
    # 50/50 draw is tested on the households free to take either source.
    unforced_count = household_count - snap_count
    try:
        head_bank = _real_values(person.loc[head_mask], ("bank_account_assets",))[:, 0]
    except (KeyError, TypeError, ValueError):
        # The frame checks name the column; no median or share can match.
        head_bank = np.full(int(np.count_nonzero(head_mask)), np.nan)

    def _median_or_nan(values: np.ndarray) -> float:
        return float(np.median(values)) if len(values) else float("nan")

    actual: dict[str, float] = {
        "scf_household_share": (
            float(scf_count / household_count) if household_count else float("nan")
        ),
        "scf_share_among_households_not_reporting_snap": (
            float(scf_count / unforced_count) if unforced_count else float("nan")
        ),
        "bank_low_tail_threshold": _BANK_LOW_TAIL_THRESHOLD,
        "blended_bank_low_tail_share": (
            float(np.mean(head_bank <= _BANK_LOW_TAIL_THRESHOLD))
            if household_count
            else float("nan")
        ),
        "scf_selected_bank_median": _median_or_nan(head_bank[expected_source_is_scf]),
        "sipp_selected_bank_median": _median_or_nan(head_bank[~expected_source_is_scf]),
    }
    # The draw computes each field from the same rows by the same formula, so
    # a fresh audit matches exactly: counts over counts, and medians and means
    # of the same float64 values.
    for key, value in actual.items():
        recorded_value = _audit_real(audit, key)
        if recorded_value is None or not (
            recorded_value == value or (np.isnan(recorded_value) and np.isnan(value))
        ):
            failures.append(
                f"SIPP/SCF blend audit {key} does not match the frame: "
                f"recorded={audit.get(key)!r}, actual={value:,.6g}."
            )
    scf_only_low_tail = _audit_real(audit, "scf_only_bank_low_tail_share")
    if scf_only_low_tail is None or not (
        0.0 <= scf_only_low_tail <= 1.0
        or (np.isnan(scf_only_low_tail) and household_count == 0)
    ):
        failures.append(
            "SIPP/SCF blend audit scf_only_bank_low_tail_share is not a share: "
            f"recorded={audit.get('scf_only_bank_low_tail_share')!r}."
        )
    elif assigned and household_count:
        # Each SCF-selected household ships its SCF-only bank, so that draw's
        # low tail holds at least those in the blended tail; each
        # SIPP-selected household may add one more.
        floor = int(
            np.count_nonzero(
                head_bank[expected_source_is_scf] <= _BANK_LOW_TAIL_THRESHOLD
            )
        )
        tail_count = round(scf_only_low_tail * household_count)
        if (
            tail_count / household_count != scf_only_low_tail
            or not floor <= tail_count <= floor + sipp_count
        ):
            failures.append(
                "SIPP/SCF blend audit scf_only_bank_low_tail_share "
                f"{scf_only_low_tail!r} is not a count of the "
                f"{household_count} households between {floor} and "
                f"{floor + sipp_count}: the SCF-selected households in the "
                "low tail, and those plus the SIPP-selected households."
            )
    facts = {
        "household_count": float(household_count),
        "scf_household_count": float(scf_count),
        "sipp_household_count": float(sipp_count),
        **actual,
        "scf_only_bank_low_tail_share": (
            float("nan") if scf_only_low_tail is None else scf_only_low_tail
        ),
    }
    return failures, facts


def _blend_audit_failures(
    person: pd.DataFrame, audit: Mapping[str, object]
) -> list[str]:
    """Why a required blend audit does not describe the frame (empty if it does).

    The audit must be the stage's record for the frame
    (:func:`_blend_record_failures`, which the stage's carry check also
    applies). The gate then requires a plausible blend: both sources selected,
    the SCF share among households not reporting SNAP inside the seeded band,
    the SIPP-selected bank median below the SCF-selected one, and the blend
    raising the low tail over the SCF-only draw (microcosm#49).
    """

    failures, facts = _blend_record_failures(person, audit)
    household_count = int(facts["household_count"])
    scf_count = int(facts["scf_household_count"])
    sipp_count = int(facts["sipp_household_count"])
    if household_count <= 0 or scf_count <= 0 or sipp_count <= 0:
        failures.append(
            "SIPP/SCF blend did not select both sources: "
            f"households={household_count}, SCF={scf_count}, "
            f"SIPP={sipp_count}."
        )
    scf_share = facts["scf_share_among_households_not_reporting_snap"]
    low, high = _SCF_SOURCE_SHARE_BAND
    if not np.isfinite(scf_share) or not low <= scf_share <= high:
        failures.append(
            f"SCF source share {scf_share:.3f} among households not "
            f"reporting SNAP is outside the seeded blend band [{low}, {high}]."
        )
    scf_median = facts["scf_selected_bank_median"]
    sipp_median = facts["sipp_selected_bank_median"]
    if scf_count > 0 and sipp_count > 0 and not sipp_median < scf_median:
        failures.append(
            "SIPP-selected household bank median is not below the "
            f"SCF-selected median: SIPP=${sipp_median:,.2f}, "
            f"SCF=${scf_median:,.2f}."
        )
    blended_low_tail = facts["blended_bank_low_tail_share"]
    scf_only_low_tail = facts["scf_only_bank_low_tail_share"]
    # A field that is not a share already failed the record check.
    if 0.0 <= scf_only_low_tail <= 1.0 and (
        not np.isfinite(blended_low_tail) or blended_low_tail <= scf_only_low_tail
    ):
        failures.append(
            "Blended bank-asset low-tail share did not increase over "
            f"SCF-only at ${_BANK_LOW_TAIL_THRESHOLD:,.0f}: "
            f"blend={blended_low_tail:.3f}, "
            f"SCF-only={audit.get('scf_only_bank_low_tail_share')!r}."
        )
    return failures


def us_scf_wealth_signal_gate(
    frame: Frame,
    *,
    require_sipp_blend: bool = False,
    require_balance_sheet_audit: bool | None = None,
    require_blend_carrier: bool | None = None,
) -> GateResult:
    """Require financial assets and net worth to carry plausible distributions.

    Fails when a column is missing or constant, or when a weighted
    nonzero-share leaves its plausibility band — each of which reproduces
    the everyone-has-$0-resources failure of microcosm #356 (SSI resource-test
    reforms silently score $0).

    The balance-sheet outputs must be finite and placed on householders of
    owner households, an owner without a mortgage may not hold negative
    ``home_equity``, and every value the checks read must be one float64
    holds exactly, with or without an audit
    (:func:`_balance_sheet_frame_failures`). With ``require_blend_carrier``,
    which defaults to ``require_sipp_blend``, the liquid leaves must also sit
    on one lowest-line-number member per household, the blend's carrier; the
    SCF-only stage keeps leaves wherever a frame carries them, so a default
    call does not check where they sit. A balance-sheet audit in the household
    ``attrs`` must be the stage's record for the frame (microcosm#49; see
    :func:`_balance_sheet_audit_failures`). The H5 writer drops ``attrs``, so
    a missing audit fails only with ``require_balance_sheet_audit``, which
    defaults to ``require_sipp_blend``; the build passes that for the stage's
    own output frame, which carries both stage audits. A required audit must
    also come from a draw on ``is_household_head``. With
    ``require_sipp_blend``, the blend audit must be the stage's record for the
    frame, as the stage's carry check also requires
    (:func:`_blend_record_failures`), and describe a plausible blend
    (:func:`_blend_audit_failures`). Without it the gate publishes a blend
    audit in ``details`` as found, unchecked. Malformed input of any kind
    fails the gate; it never raises past the missing-column check.
    """

    person = frame.table("person")
    missing = [
        column
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    missing += [
        column
        for column in US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    missing_household = [
        column
        for column in (
            *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
            *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
        )
        if column not in frame.table("household")
    ]
    if missing or missing_household:
        return GateResult(
            name="scf_wealth_signal",
            passed=False,
            failures=(
                f"person columns missing: {missing}; household columns missing: "
                f"{missing_household}.",
            ),
            details={
                "missing_person": missing,
                "missing_household": missing_household,
            },
        )

    try:
        summary, failures = _scf_wealth_gate_checks(
            frame,
            require_sipp_blend=require_sipp_blend,
            require_balance_sheet_audit=require_balance_sheet_audit,
            require_blend_carrier=require_blend_carrier,
        )
    except Exception as error:  # the gate fails closed on malformed input
        message = (
            "SCF-wealth gate cannot evaluate the frame: "
            f"{type(error).__name__}: {error}"
        )
        return GateResult(
            name="scf_wealth_signal",
            passed=False,
            failures=(message,),
            details={"error": message},
        )
    return GateResult(
        name="scf_wealth_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )


def _scf_wealth_gate_checks(
    frame: Frame,
    *,
    require_sipp_blend: bool,
    require_balance_sheet_audit: bool | None,
    require_blend_carrier: bool | None,
) -> tuple[dict[str, object], list[str]]:
    """The gate's summary and failures once every output column is present."""

    person = frame.table("person")
    summary = us_scf_wealth_summary(frame)
    failures: list[str] = []
    for column, count in summary["unique_counts"].items():
        if count < 2:
            failures.append(
                f"{column}: constant column (one observed value) — the "
                "financial-asset surface carries no signal."
            )
    for share_key, band, label in (
        ("bank_account_assets_nonzero_share", _BANK_NONZERO_SHARE_BAND, "bank"),
        ("stock_assets_nonzero_share", _STOCK_NONZERO_SHARE_BAND, "stock"),
        ("bond_assets_nonzero_share", _BOND_NONZERO_SHARE_BAND, "bond"),
    ):
        share = float(summary[share_key])
        low, high = band
        if not (low <= share <= high):
            failures.append(
                f"{label} nonzero share {share:.3f} outside plausibility band "
                f"[{low}, {high}]."
            )
    if int(summary["net_worth_nonfinite"]):
        failures.append(
            f"net_worth: {summary['net_worth_nonfinite']} nonfinite value(s)."
        )
    if int(summary["net_worth_unique_count"]) < 2:
        failures.append("net_worth: constant column carries no signal.")
    for share_key, band, label in (
        (
            "net_worth_nonzero_share",
            _NET_WORTH_NONZERO_SHARE_BAND,
            "nonzero",
        ),
        (
            "net_worth_positive_share",
            _NET_WORTH_POSITIVE_SHARE_BAND,
            "positive",
        ),
        (
            "net_worth_negative_share",
            _NET_WORTH_NEGATIVE_SHARE_BAND,
            "negative",
        ),
    ):
        share = float(summary[share_key])
        low, high = band
        if not low <= share <= high:
            failures.append(
                f"net_worth {label} share {share:.3f} outside plausibility "
                f"band [{low}, {high}]."
            )
    require_audit = (
        require_sipp_blend
        if require_balance_sheet_audit is None
        else bool(require_balance_sheet_audit)
    )
    check_leaf_carrier = (
        require_sipp_blend
        if require_blend_carrier is None
        else bool(require_blend_carrier)
    )
    failures.extend(
        _balance_sheet_frame_failures(frame, check_leaf_carrier=check_leaf_carrier)
    )
    balance_sheet = summary["balance_sheet"]
    if not isinstance(balance_sheet, Mapping):
        if require_audit:
            failures.append(
                "Balance-sheet audit is missing; net_worth may predate the "
                "microcosm#49 balance sheet."
            )
    else:
        failures.extend(
            _balance_sheet_audit_failures(
                frame, balance_sheet, require_declared_head=require_audit
            )
        )
    if require_sipp_blend:
        audit = summary["financial_asset_blend"]
        if not isinstance(audit, Mapping):
            failures.append(
                "SIPP/SCF blend audit is missing; assets may still be SCF-only."
            )
        else:
            failures.extend(_blend_audit_failures(person, audit))
    return summary, failures
