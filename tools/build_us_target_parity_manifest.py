"""Regenerate the US release target-parity manifest and feed-family inventory.

The target-side analog of ``tools/build_us_release_input_coverage_manifest.py``.
It declares which administrative target *families* the compiled microcosm registry
must carry — the families the retired us-data/eCPS pipeline calibrated to.

Chesterton's fence is the governing rule. A category label (``macro_control_total``,
``not_modeled``, ``superseded``) is not a sufficient reason to drop a target the
retired pipeline calibrated to. Every reviewed exclusion must carry a ``fence``
recovering *why the fence was built*: the target's origin (the introducing
us-data PR/commit, recovered by archaeology), the failure mode it
guarded (the PR/issue rationale, quoted where one exists), and the
purpose-informed verdict basis for not rebuilding it here. The absolute rule is
**us-data-targeted ⇒ compiled, unless source-absent**; ``macro_control_total`` is
only valid for families us-data did NOT target. Where archaeology is
inconclusive (no discoverable rationale), the fence is rebuilt — the target is
wired, not excluded.

Derivation (from the sha-pinned feed + the deterministic registry compile):

- **Feed-family inventory** = every ``namespace.concept`` family id the feed
  carries, with fact counts (``target_parity_feed_families.json``), and every
  dimension value the feed labels more than one way, with its labels
  (``dimension_value_label_variants``; microcosm#1343). CI reads the
  committed listing, so a re-pin that brings back a second label fails there
  without the feed.
- **Compiled families** = the families the one-surface registry compiles today
  (``compile_us_fiscal_target_registry(age_targets=True)`` + the reviewed CMS
  Medicaid enrollment substitution). Status ``compiled``.
- **Reviewed exclusions** = every non-compiling feed family, each with a fence.
  A feed family with neither a compile nor a fenced exclusion HALTS generation.
- **Source-absent us-data families** = us-data targets with no feed fact.

Run:  uv run python tools/build_us_target_parity_manifest.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from microcosm.build.ledger_artifact import consumer_fact_schema_versions_of
from microcosm.build.us_runtime import (
    default_congressional_district_vintage_crosswalk_path,
    load_congressional_district_vintage_crosswalk,
)
from microcosm.build.us_runtime.chronicle_feed import (
    load_us_chronicle_feed,
    require_us_chronicle_feed_row_contracts,
)
from microcosm.build.us_runtime.fiscal_targets import (
    US_SOI_SUPERSEDED_CTC_TOTAL_EXCLUSIONS,
    compile_us_fiscal_target_registry,
    household_type_fact_exclusion_reason,
    soi_filing_status_fact_exclusion_reason,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    apply_us_medicaid_enrollment_substitutions,
)
from microcosm.build.us_runtime.release_target_parity import (
    COMPILED_STATUS,
    REVIEWED_EXCLUSION_STATUS,
    SOURCE_ABSENT_CLASSIFICATION,
    us_target_family_id,
    us_target_family_vintage_free_id,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
US_PACKAGE_DIR = (
    REPO_ROOT / "packages" / "microcosm-build" / "src" / "microcosm" / "build" / "us"
)
MANIFEST_PATH = US_PACKAGE_DIR / "target_parity_manifest.json"
FEED_FAMILIES_PATH = US_PACKAGE_DIR / "target_parity_feed_families.json"

DEFAULT_FEED_NAME = "consumer_facts_us_0015152_880.jsonl"
DEFAULT_FEED_PATH = (
    Path.home() / "PolicyEngine" / "_buildh-runtime" / "inputs" / DEFAULT_FEED_NAME
)
#: The pinned feed digest (us/chronicle_feed.json); any other feed is refused.
EXPECTED_FEED_SHA256 = load_us_chronicle_feed().facts_sha256
TARGET_PERIOD = 2024


def _fence(origin: str, purpose: str, verdict_basis: str) -> dict[str, str]:
    return {"origin": origin, "purpose": purpose, "verdict_basis": verdict_basis}


# The fence for every BEA series the archaeology confirmed us-data never
# calibrated to (only nipa_wages_and_salaries + proprietors_income were
# direct-sum targets, PR #994; both are now compiled). The programs some NIPA
# series measure ARE calibrated by us-data, but from SSA/CMS/CBO administrative
# sources (compiled), never the BEA NIPA aggregate.
_BEA_NOT_A_TARGET_FENCE = _fence(
    origin=(
        "not a us-data calibration target: absent from us-data "
        "utils/loss.py and db/etl_national_targets.py (archaeology). The only BEA "
        "direct-sum targets were nipa_wages_and_salaries and proprietors_income "
        "(PR #994), both now compiled."
    ),
    purpose="n/a — a ledger reference fact carried by the feed, never a target.",
    verdict_basis=(
        "no fence to rebuild. Programs some of these NIPA aggregates measure "
        "(Social Security, Medicare, Medicaid, unemployment) are calibrated from "
        "SSA/CMS/CBO admin sources (compiled), not the BEA NIPA series."
    ),
)

# (classification, reason, evidence, fence) keyed by source_record_id namespace.
_NAMESPACE_EXCLUSIONS: dict[str, tuple[str, str, str, dict[str, str]]] = {
    "bea_nipa": (
        "macro_control_total",
        "BEA NIPA national-accounts aggregate the retired pipeline did not "
        "calibrate to (only wages and proprietors' income were NIPA direct-sum "
        "targets, both compiled). A macro control total retained as a ledger "
        "cross-check.",
        "compiled BEA targets bea_nipa.total_wages_salaries and "
        "bea_nipa.proprietors_income carry the household-linear NIPA income; "
        "sample fact bea_nipa.cy2023.personal_income.a065rc.amount",
        _BEA_NOT_A_TARGET_FENCE,
    ),
    "bea_regional": (
        "macro_control_total",
        "BEA regional (state) account aggregate us-data did not calibrate to "
        "(only state wages were a regional target, and it is deferred). State "
        "income is fit from IRS SOI state tables and Census STC, compiled.",
        "compiled siblings irs_soi.historic_table_2 (the state rows) and "
        "census_stc.individual_income_tax_collections; sample fact "
        "bea_regional.cy2023.state_personal_income.us.amount",
        _fence(
            origin=(
                "not a us-data calibration target: absent from loss.py and "
                "etl_national_targets.py (archaeology). The only targeted "
                "bea_regional series is state_wages_salaries (PR #1034), a "
                "separate deferred exclusion."
            ),
            purpose="n/a — a ledger reference fact, never a target.",
            verdict_basis=(
                "no fence to rebuild; state income is calibrated from IRS SOI "
                "state tables + Census STC (compiled)."
            ),
        ),
    ),
    # microcosm#1074: the six packages/ed_fsa packages (chronicle#347) enter
    # the feed at 41b2fb2b. Their location, age and debt-size facts bind only
    # in a build that carries the imputed federal student loan balances
    # (microcosm#1357, ``--scf-education-debt``; the loan-type table stays
    # diagnostic), so a default compile turns none into a target.
    "ed_fsa": (
        "off_by_default",
        "Federal Student Aid loan portfolio tables (chronicle#347). The "
        "location, age and debt-size tables bind only in a build that "
        "carries the imputed federal student loan balance columns "
        "(microcosm#1357: student_loan_targets=True, set by the release "
        "tool's --scf-education-debt), and the loan-type, repayment-plan and "
        "summary tables stay diagnostic there too; the default compile, which "
        "this manifest describes, turns none of them into a target.",
        "compile_us_fiscal_target_registry(age_targets=True) + "
        "apply_us_medicaid_enrollment_substitutions on the 41b2fb2b feed: "
        "31,748 targets, none from the feed's 461 ed_fsa facts; sample fact "
        "ed_fsa.portfolio_by_location.2026_03_31.ar.borrowers",
        _fence(
            origin=(
                "microcosm#1074 (re-pin to chronicle#347's packages): a source "
                "new to the feed, bound as an opt-in family by microcosm#1357. "
                "This re-pin did not search the retired us-data pipeline for "
                "a student loan portfolio target."
            ),
            purpose=(
                "a default build has no federal student loan balance columns, "
                "so it cannot materialize these targets; the opt-in keeps a "
                "default build and a --scf-education-debt build from failing "
                "each other on the one-surface contract."
            ),
            verdict_basis=(
                "off by default until a default build carries the balance "
                "columns; promote the bound families to compiled when the "
                "default compile binds them."
            ),
        ),
    ),
}

_RETIREMENT_CONTRIBUTION_EXCLUSION = (
    "input_side",
    "IRS SOI / W-2 retirement-contribution aggregate the retired pipeline "
    "calibrated (PR #496/#554) but which it and microcosm both moved to the input "
    "side: modeled as imputed pre-limit contribution INPUT columns, not "
    "reweighting targets.",
    "POST_REFERENCE_ECPS_REQUIRED_INPUTS declares the *_contributions_desired "
    "input columns in release_input_coverage.py",
    _fence(
        origin=(
            "us-data PR #496 (IRA targets) and PR #554 (401k/SE "
            "pension targets), converged at PR #1125"
        ),
        purpose=(
            'ensure income-contribution consistency ("$0-wage PUF clones get $0 '
            'in 401(k) contributions", PR #554); target the ALD deduction not '
            'raw contributions because "the variable flows directly into the ALD '
            "with no deductibility logic in policyengine-us, so the target must "
            'match the deduction, not total contributions" (loss.py)'
        ),
        verdict_basis=(
            "architecture retires it: us-data PR #1125 and microcosm both govern "
            "retirement contributions as imputed pre-limit INPUT columns "
            "(*_contributions_desired, POST_REFERENCE_ECPS_REQUIRED_INPUTS in the "
            "input-coverage contract) with PolicyEngine-US applying statutory "
            "limits — calibrating them here would double-govern a quantity the "
            "input-coverage gate owns. The feed carries the amounts, so this is "
            "not a source gap."
        ),
    ),
)

# (classification, reason, evidence, fence) keyed by exact family id.
_JCT_OBBBA_NO_TAX_ANCHOR_EXCLUSION = (
    "deferred",
    "JCT OBBBA Title VII no-tax-on-tips / no-tax-on-overtime revenue-effect "
    "projections (JCX-35-25, FY2026-FY2029), banked as the exact-valued "
    "official anchors for the OBBBA deduction channels (microcosm#451 items "
    "3-4; the only such anchors — no BLS or Census FLSA-premium aggregate "
    "exists, and Treasury filing-season releases publish claim floors only). "
    "Not compilable at the 2024 target period: both provisions are effective "
    "tyba 12/31/24, so a neutralize-variable reform_minus_baseline_income_tax "
    "matrix row is structurally zero at 2024 law. The 2026-law "
    "reform-coverage probes carry the anchors today "
    "(fsla_overtime_premium_neutralization, obbba_no_tax_on_overtime, "
    "tip_income_neutralization, obbba_no_tax_on_tips).",
    "reform_coverage_smoke, certified N (c3e378a-20260722T010408Z): overtime "
    "probes -$16.86B at 2026 law vs JCX-35-25 FY2026 -$32.806B; tips probes "
    "-$1.63B vs -$10.121B; support oracle 8,748 carriers / $114.79B "
    "(fsla_overtime_premium), 549 / $34.28B (tip_income)",
    _fence(
        origin=(
            "not a us-data calibration target: OBBBA (P.L. 119-21, July 2025) "
            "postdates the retired us-data pipeline. The anchors enter with "
            "the microcosm#451 quartet sourcing (ledger "
            "jct-obbba-revenue-estimates-2025 package, JCX-35-25 pinned)."
        ),
        purpose=(
            "exact-valued validation anchors for the OBBBA qualified-tips and "
            "qualified-overtime deduction channels, and the declared-value "
            "source for future reform-encoded jct targets (the "
            "fiscal_target_references.json SimpleTaxExpenditureReform "
            "pattern) once a build's target period sits inside TY2025-TY2028 "
            "law. Two conversion requirements are part of this fence so it "
            "cannot be followed naively: (a) sign — these facts are signed "
            "budget effects (negative = revenue loss) while a "
            "neutralize_variable reform_minus_baseline_income_tax row is "
            "positive when a deduction is removed, and the declared-reference "
            "contract currently allows only the identity value operation, so "
            "activation needs an explicit sign-normalizing step (extend "
            "allowed_value_operations or mint magnitude-normalized companion "
            "facts); (b) scope — the tips line bundles the section 45B "
            "employer-credit expansion (its FY2030-2034 remnant), which a "
            "tax-unit income-tax delta does not model, so tips activation "
            "must subtract or separately fence that component."
        ),
        verdict_basis=(
            "deferred, not droppable: the channel is modeled "
            "(overtime_income_deduction, tip_income_deduction) but both "
            "provisions score exactly $0 at TARGET_PERIOD 2024 law, so a "
            "compiled 2024-period row cannot bind; the 2026-law probes are "
            "the live gate surface until the target period advances."
        ),
    ),
)

_ESI_ORIGIN = (
    "a REAL us-data calibration target: utils/loss.py pinned "
    "employer_sponsored_insurance_premiums at 1_002.9e9 (this series, the NIPA "
    "7.8 employer-contribution aggregate, before BEA's 2026-09-30 revision; "
    "verified at archived commit 2e044571, loss.py line 33, with "
    "etl_national_targets carrying the row), removed at 9f320d2c ('Remove "
    "survey-based national calibration targets', PR #831). The input itself "
    "was imputed by the retired eCPS (MEPS-IC priors over ASEC NOW_* "
    "policyholder fields, archived commit 42ed5d45 datasets/cps/cps.py lines "
    "197-271 and 1575-1581)."
)

_ESI_NHE_ORIGIN = (
    "not itself a us-data calibration target: the retired pipeline calibrated "
    "employer_sponsored_insurance_premiums to the BEA NIPA 7.8 series (family "
    "bea_nipa.private_group_health_insurance; utils/loss.py 1_002.9e9 at "
    "archived commit 2e044571, removed at 9f320d2c, PR #831). The v9.2 feed "
    "banked the NHE Table 24 series for the microcosm#454 gate before "
    "decision d1317 moved the stage's anchor to BEA."
)

_ESI_BEA_ANCHOR_EXCLUSION = (
    "deferred",
    "BEA NIPA Table 7.8 line 17 (B4923C), employer contributions for private "
    "group health insurance: the scale anchor of the meps_esi_premiums base "
    "stage (microcosm#454, decision d1317). The stage prices every current ESI "
    "policyholder from MEPS-IC, scales that universe to this fact (BEA State "
    "Personal Income methodology, December 2025, paragraphs 3.18-3.19: "
    "contributions for active and retired employees) and writes the pe-us "
    "input (employer_sponsored_insurance_premiums) for employed policyholders "
    "only. So the fact is not a sum target on the column: the column carries "
    "about 88% of it and the rest is priced, not exported. Validation-gated "
    "instead: us_esi_premiums_anchor_gate recomputes the anchor-universe total "
    "at release weights and holds it within 5% of this fact, and the release "
    "tool refuses a feed whose values differ from the stage's pinned anchor "
    "(us_esi_premiums_anchor_feed_mismatches).",
    "experiments/us-esi-454/receipts/stage_on_pool_2023_2025.json: 92.4M "
    "weighted current policyholders; anchor-universe total $977.0B at scale "
    "factor 0.971; employed column $863.9B (88.4%); other policyholders "
    "$113.2B; private-sector part of the column $665.6B against MEPS-IC's own "
    "private active-employee total of $668.6B (2024)",
    _fence(
        origin=_ESI_ORIGIN,
        purpose=(
            "anchor the CBO market-income ESI component once the column has a "
            "live producer. The BEA annual update of 2026-09-30 revised CY2024 "
            "from the $1,002.9B the retired target used to $977.034B."
        ),
        verdict_basis=(
            "deferred, not dropped: the producer is live and scaled to this "
            "fact, but the column is the employed policyholders' part of it, "
            "so the fact cannot be compiled as a sum target on the column. "
            "Release validation (us_esi_premiums_anchor_gate, both dense and "
            "sparse exports) holds the anchor-universe total to it. Whether "
            "and how to calibrate the column is decision d1264."
        ),
    ),
)

_ESI_NHE_EXCLUSION = (
    "deferred",
    "NHE Table 24 employer contribution to ESI premiums, a second estimate of "
    "the concept the meps_esi_premiums stage scales to (microcosm#454): "
    "employer contributions for active employees, COBRA enrollees and "
    "retirees (NHEA methodology paper 2024, p. 29). Decision d1317 chose BEA "
    "NIPA 7.8 line 17 as the stage's anchor instead; this fact is 7.2% above "
    "it for CY2024. It is neither compiled nor gated: "
    "us_esi_premiums_anchor_gate records the anchor-universe total against it "
    "beside the verdict (cross_check_ratio).",
    "experiments/us-esi-454/receipts/stage_on_pool_2023_2025.json: "
    "anchor-universe total $977.0B, 0.933 of NHE's $1,047.0B; scaled to NHE "
    "instead, the employed column would be $925.7B",
    _fence(
        origin=_ESI_NHE_ORIGIN,
        purpose=(
            "a cross-check on the ESI anchor's level: an independent estimate "
            "of the same active-plus-retired concept from the national health "
            "accounts."
        ),
        verdict_basis=(
            "deferred, not dropped: the stage's anchor is BEA (d1317), and "
            "this fact, like it, includes retirees, so it is not a sum target "
            "on the employed column. It is recorded beside the anchor "
            "verdict. Whether and how to calibrate the column is decision "
            "d1264."
        ),
    ),
)

_ESI_PRIVATE_EMPLOYER_EXCLUSION = (
    "deferred",
    "NHE Table 24 private-employer contribution to ESI premiums, the private "
    "part of the NHE all-employer fact (microcosm#454). It is neither "
    "compiled nor gated: the stage scales one factor to BEA NIPA 7.8 line 17 "
    "over every current ESI policyholder, and nothing holds the private-sector "
    "part of the column to this fact, which also counts private retirees and "
    "COBRA enrollees. The private part is instead recorded beside the anchor "
    "verdict against MEPS-IC's own active-employee total "
    "(us_esi_premiums_anchor_gate, private_active_cross_check).",
    "experiments/us-esi-454/receipts/stage_on_pool_2023_2025.json: "
    "private-sector part of the column $665.6B; MEPS-IC private "
    "active-employee total $668.6B (2024)",
    _fence(
        origin=_ESI_NHE_ORIGIN,
        purpose=(
            "a sector cross-check that private employers' share of the ESI "
            "total is in range."
        ),
        verdict_basis=(
            "deferred, not dropped: no gate reads this fact. The private part "
            "of the column is compared with MEPS-IC's active-employee total "
            "instead, because this fact includes private retirees and COBRA "
            "enrollees. Whether and how to calibrate the column is decision "
            "d1264."
        ),
    ),
)

_FAMILY_EXCLUSIONS: dict[str, tuple[str, str, str, dict[str, str]]] = {
    # The packages of chronicle#472 and chronicle#473, carried fenced at the
    # re-pin to Chronicle 00151520 (microcosm#1760): their 2024 record sets
    # are in the feed, and no target is built from them.
    "usda_fns.wic": (
        "input_side",
        "USDA FNS WIC Program Participation and Costs, the national annual "
        "summary that the retired pipeline calibrated "
        "(WIC_NATIONAL_ANNUAL_SUMMARY_SOURCE): average monthly participation "
        "and food, NSA and total costs, fiscal year 2024 in the feed. WIC "
        "receipt is set on the input side by the takes_up_wic_if_eligible "
        "take-up input, so no target is built from it.",
        "Chronicle package usda-fns-wic-program-participation-costs "
        "(chronicle#472; record sets usda_fns.wic.fy2024.participation and "
        "usda_fns.wic.fy2024.costs); retired us-data pipeline (archived) "
        "db/etl_national_targets.py WIC_NATIONAL_ANNUAL_SUMMARY_SOURCE",
        _fence(
            origin=(
                "us-data db/etl_national_targets.py WIC_NATIONAL_ANNUAL_SUMMARY_SOURCE"
            ),
            purpose="anchor WIC participation to the USDA national summary.",
            verdict_basis=(
                "input-side: WIC receipt is modeled by the takes_up_wic_if_eligible "
                "take-up input, not a target here. The feed carries the summary, "
                "fenced, so a later check of that input can read it."
            ),
        ),
    ),
    "usda_fns.school_food": (
        "deferred",
        "USDA FNS school food program costs (the national child nutrition "
        "programs' federal costs), fiscal year 2024 in the feed. No target is "
        "built from it until a ruling says which modeled school meal benefit "
        "it would bind.",
        "Chronicle package usda-fns-school-food-program-costs (chronicle#472; "
        "record set usda_fns.school_food.fy2024.costs)",
        _fence(
            origin="Chronicle usda-fns-school-food-program-costs (chronicle#472)",
            purpose="a national cost total for the modeled school meal benefits.",
            verdict_basis=(
                "deferred, not dropped: carried fenced; a target needs a ruling on "
                "the modeled benefit and the cost lines it matches."
            ),
        ),
    ),
    "ssa_supplement.oasdi_estimated_benefits_paid": (
        "deferred",
        "SSA OASDI Table 5.J1, estimated benefits paid by state, calendar year "
        "2024. Before any state row binds, microcosm#2003 must be answered: the "
        "national Social Security target includes benefits that SSA paid "
        "outside the 50 states and DC.",
        "Chronicle package ssa-oasdi-table-5j1-2024 (chronicle#472; record set "
        "ssa_supplement.cy2024.oasdi_estimated_benefits_paid.by_area)",
        _fence(
            origin="Chronicle ssa-oasdi-table-5j1-2024 (chronicle#472)",
            purpose="state shares of the national Social Security benefits.",
            verdict_basis=(
                "deferred, not dropped: no state row binds until microcosm#2003 "
                "rules on the benefits paid outside the 50 states and DC."
            ),
        ),
    ),
    "hud.psh2024": (
        "deferred",
        "HUD Picture of Subsidized Households 2024 (December 2024, 2020 Census "
        "geographies): units, households and people by HUD program, for the "
        "US and each state. The retired pipeline calibrated HUD "
        "housing-assistance aggregates (db/etl_housing_assistance.py). No "
        "target is built from it yet.",
        "Chronicle packages hud-picture-subsidized-households-2024-us "
        "(chronicle#472) and hud-picture-subsidized-households-2024-state "
        "(chronicle#473); record sets hud.psh2024.us.* and hud.psh2024.state.*; "
        "retired us-data pipeline (archived) db/etl_housing_assistance.py",
        _fence(
            origin="us-data db/etl_housing_assistance.py",
            purpose="anchor modeled housing assistance to HUD admin totals.",
            verdict_basis=(
                "deferred, not dropped: Chronicle now holds HUD's data and the "
                "feed carries it, fenced. A target needs a ruling on which HUD "
                "count the modeled housing assistance matches."
            ),
        ),
    ),
    "bea_nipa.private_group_health_insurance": _ESI_BEA_ANCHOR_EXCLUSION,
    "cms_nhe.esi_employer_contribution_premiums": _ESI_NHE_EXCLUSION,
    "cms_nhe.esi_private_employer_contribution_premiums": (
        _ESI_PRIVATE_EMPLOYER_EXCLUSION
    ),
    "jct.obbba_title_vii": _JCT_OBBBA_NO_TAX_ANCHOR_EXCLUSION,
    "bea_nipa.personal_interest_income": (
        "macro_control_total",
        "BEA NIPA personal interest income. Briefly a direct target (PR #994), "
        "then explicitly declined (PR #1059): the NIPA total includes imputed "
        "interest and trust flows that are not a close microdata concept.",
        "irs_soi.historic_table_2 (compiled) carries the tax-return interest; "
        "sample fact bea_nipa.cy2023.personal_interest_income.a064rc.amount",
        _fence(
            origin="us-data PR #994 (added) -> PR #1059 (removed)",
            purpose=(
                '"BEA personal interest/dividends include imputed interest, '
                "pension-plan dividends, and trust flows, so those macro totals "
                "should not directly calibrate tax/CPS interest and dividend "
                'variables" (utils/loss.py:67-70 at '
                "42ed5d45c56df80d754fbe24cce21cfeb8d05cbe, added by PR #1059)"
            ),
            verdict_basis=(
                "us-data itself declined it as a direct target (PR #1059): a "
                "macro benchmark, not a close microdata concept. Tax-return "
                "interest is calibrated from IRS SOI + CBO (compiled)."
            ),
        ),
    ),
    "bea_nipa.personal_dividend_income": (
        "macro_control_total",
        "BEA NIPA personal dividend income. Briefly a direct target (PR #994), "
        "then explicitly declined (PR #1059): the NIPA total includes dividends "
        "received through pension funds and private trusts.",
        "cbo.revenue_projection (qualified dividends) + irs_soi (compiled); "
        "sample fact bea_nipa.cy2023.personal_dividend_income.b703rc.amount",
        _fence(
            origin="us-data PR #994 (added) -> PR #1059 (removed)",
            purpose=(
                '"NIPA includes dividends received through pension funds and '
                "private trusts, so this is a macro benchmark rather than a pure "
                'tax concept" (deleted etl_national_targets.py note, PR #1059; '
                "FRED B703RC1A027NBEA)"
            ),
            verdict_basis=(
                "us-data itself declined it (PR #1059) as non-comparable; "
                "dividends are calibrated from the CBO qualified-dividend series "
                "(cbo.revenue_projection) and SOI (compiled)."
            ),
        ),
    ),
    "bea_regional.state_wages_salaries": (
        "deferred",
        "BEA regional state wages — a real us-data target (PR #1034), but us-data "
        "residence-adjusts SAINC4 line-50 place-of-work wages and scales them to "
        "the national total, an adjustment the feed's raw place-of-work facts "
        "cannot reproduce. The national wage aggregate is compiled.",
        "compiled national aggregate bea_nipa.total_wages_salaries; feed fact "
        "bea_regional.cy2023.state_wages_salaries.dc.amount = $96.8B is "
        "place-of-work, far above DC residence wages",
        _fence(
            origin="us-data PR #1034 (Fixes #1033)",
            purpose=(
                '"residence-adjust state wages using SAINC4 line 42 before '
                "scaling to the national NIPA wages target ... so the national "
                'and state wage controls bind" (PR #1034); the state distribution '
                "of the nonfiler-inclusive wage universe"
            ),
            verdict_basis=(
                "deferred: the feed carries raw place-of-work SAINC4 line-50 state "
                "wages, but us-data applies a place-of-work -> residence "
                "adjustment (line 42 apportioned by wage share) plus national "
                "scaling in bea_regional.py that is not reproducible from the "
                "feed. The national wage aggregate (bea_nipa.total_wages_salaries) "
                "is compiled; the state distribution is deferred pending "
                "residence-adjusted state wages in the ledger feed."
            ),
        ),
    ),
    "cbo.revenues": (
        "macro_control_total",
        "CBO total federal revenue line (fiscal-year budget aggregate) us-data "
        "did not calibrate to. The household-linear CBO surface it used is the "
        "income-by-source projection (cbo.revenue_projection, compiled).",
        "compiled sibling cbo.revenue_projection; sample fact "
        "cbo.fy2023.revenues.individual_income_taxes.actual_amount",
        _fence(
            origin=(
                "not a us-data calibration target: us-data calibrates the CBO "
                "income-by-source projections (CBO_INCOME_BY_SOURCE_TARGETS), not "
                "the total-revenue outturn."
            ),
            purpose="n/a — an aggregate outturn, never a per-record target.",
            verdict_basis=(
                "no fence to rebuild; component income is compiled via "
                "cbo.revenue_projection."
            ),
        ),
    ),
    "census.popproj2023": (
        "superseded",
        "Census Bureau population PROJECTIONS (forward vintage). us-data "
        "calibrated the OBSERVED resident population, compiled via census_pep.",
        "compiled sibling census_pep.v2024; sample fact "
        "census.popproj2023.cy2023.national_population.age_0.population",
        _fence(
            origin=(
                "not a us-data calibration target: us-data calibrates observed "
                "Census population (census_pep), not the projection series."
            ),
            purpose="n/a — a forward projection, never the observed control.",
            verdict_basis=(
                "superseded by compiled census_pep.v2024 / "
                "national_resident_population_age (observed resident population)."
            ),
        ),
    ),
    "census_acs.acs1_2023": (
        "survey_derived",
        "American Community Survey 1-year estimates — a household SAMPLE SURVEY, "
        "not an administrative universe. The compiler admits ACS population-age "
        "facts only at congressional-district geography, while every acs1_2023 "
        "fact in this pinned feed is state-grain.",
        "fiscal_targets._reference_from_ledger_fact accepts ACS population-age "
        "facts only when geography_level == congressional_district; its separate "
        "2024 household-type branch does not admit these 2023 state-age facts; "
        "sample fact "
        "census_acs.acs1_2023.b01001.female_age.01.age_15_to_17.female_population",
        _fence(
            origin=(
                "ACS feeds regional/CD detail in us-data, but the pinned family "
                "contains state-grain sample-survey facts rather than the "
                "compiler's CD population-age facts."
            ),
            purpose="survey-derived geographic detail, not an administrative control.",
            verdict_basis=(
                "survey_derived and mechanically inert: every acs1_2023 fact in "
                "the feed is state-grain (468/468 verified), so the CD-only ACS "
                "population-age branch compiles none of them. The separate "
                "2024 household-type branch does not admit this family."
            ),
        ),
    ),
    # microcosm#297: the ACS S1501 state attainment package (chronicle#347)
    # enters the feed at the re-pin that adds its record sets. Its cells bind
    # only in a --cps-educational-attainment build, so the default compile
    # turns none into a target; this entry lets that re-pin regenerate the
    # manifest without a hand edit.
    "census_acs.acs1_2024": (
        "off_by_default",
        "American Community Survey 2024 1-year tables. The S1501 state "
        "attainment cells (chronicle#347, packages/census/acs_s1501_state_2024) "
        "bind only in a build that carries the auxiliary "
        "cps_educational_attainment person column (microcosm#297: "
        "attainment_targets=True, set by the release tool's "
        "--cps-educational-attainment); the default compile, which this "
        "manifest describes, turns none of them into a target. Any other "
        "state-grain acs1_2024 table stays inert, as acs1_2023's does: the "
        "compiler admits other ACS facts only at congressional-district "
        "geography.",
        "compile_us_fiscal_target_registry(age_targets=True) leaves out every "
        "census_educational_attainment reference unless attainment_targets=True; "
        "sample fact "
        "census_acs.acs1_2024.s1501.state_attainment_25_plus.06.bachelors_degree."
        "population",
        _fence(
            origin=(
                "microcosm#297 (chronicle#347's S1501 package): a source new to "
                "the feed, bound as an opt-in family. Written before the re-pin "
                "that adds it, as the jct.obbba_title_vii entry was."
            ),
            purpose=(
                "a default build has no attainment column, so it cannot "
                "materialize these targets; the opt-in keeps a default build "
                "and a --cps-educational-attainment build from failing each "
                "other on the one-surface contract."
            ),
            verdict_basis=(
                "off by default until a default build carries the attainment "
                "column. The family id also collects any other 2024 ACS table, "
                "so a --cps-educational-attainment compile checks the S1501 "
                "cells themselves: none, or exactly the reviewed 357 "
                "(require_complete_us_s1501_attainment_cells)."
            ),
        ),
    ),
    "cms_nhe.medicaid_title_xix_expenditures": (
        "non_linear",
        "CMS NHE Medicaid Title XIX spending — a real us-data target (PR #292) "
        "whose linear-target assumption PolicyEngine-US retired: medicaid cost is "
        "now a person_weight-dependent allocation, so this is not a linear "
        "calibration row. Kept as calibration_role=validation_only.",
        "DIRECT_LEDGER_TARGETS ('cms_nhe','expenditure_amount','medicaid_title_"
        "xix') metadata calibration_role=validation_only",
        _fence(
            origin="us-data PR #292 (medicaid spending target)",
            purpose=(
                "keep weighted Medicaid outlays aligned to the CMS national total "
                "(nation/hhs/medicaid_spending). No discoverable prose rationale "
                "in PR #292 (only a value/source note); the mechanical purpose is "
                "the aggregate-spending control."
            ),
            verdict_basis=(
                "architecture retires it: PolicyEngine-US PR #1138 made "
                "medicaid_cost_if_enrolled an SLCSP allocation from state totals "
                "normalized against enrollees — person_weight-dependent, so "
                "reweighting recomputes per-person costs and it is not a linear "
                "calibration row. microcosm keeps it calibration_role="
                "validation_only in DIRECT_LEDGER_TARGETS."
            ),
        ),
    ),
    "hhs_acf_tanf.average_monthly_families": (
        "deferred",
        "HHS ACF TANF average-monthly family caseload. TANF is calibrated on "
        "BENEFIT DOLLARS (compiled); the caseload COUNT has no wired TANF-receipt "
        "indicator yet.",
        "compiled sibling hhs_acf_tanf.cash_assistance; sample fact "
        "hhs_acf_tanf.fy2024.average_monthly_families.us.us_total.total_families",
        _fence(
            origin=(
                "not a us-data calibration target: us-data calibrates TANF dollars "
                '(HARD_CODED_TOTALS "tanf"), compiled via cash_assistance; the '
                "caseload count is not a us-data target."
            ),
            purpose="n/a — TANF dollars are the target, not the caseload count.",
            verdict_basis=(
                "deferred: no TANF-receipt indicator is wired (unlike the SNAP / "
                "LIHEAP household caseloads); the dollar target is compiled."
            ),
        ),
    ),
    "hhs_acf_tanf.average_monthly_recipients": (
        "deferred",
        "HHS ACF TANF average-monthly recipient caseload. As with families, TANF "
        "is calibrated on benefit dollars (compiled); the recipient COUNT has no "
        "wired TANF-receipt indicator.",
        "compiled sibling hhs_acf_tanf.cash_assistance; sample fact "
        "hhs_acf_tanf.fy2024.average_monthly_recipients.us.us_total."
        "total_recipients",
        _fence(
            origin=(
                "not a us-data calibration target: us-data calibrates TANF "
                "dollars (compiled); the recipient count is not a us-data target."
            ),
            purpose="n/a — TANF dollars are the target, not the recipient count.",
            verdict_basis=(
                "deferred: no TANF-receipt indicator wired; the dollar target is "
                "compiled via cash_assistance."
            ),
        ),
    ),
    "irs_soi.form_w2_401k_elective_deferrals": _RETIREMENT_CONTRIBUTION_EXCLUSION,
    "irs_soi.form_w2_designated_roth_401k_contributions": (
        _RETIREMENT_CONTRIBUTION_EXCLUSION
    ),
    "irs_soi.roth_ira_contributions": _RETIREMENT_CONTRIBUTION_EXCLUSION,
    "irs_soi.traditional_ira_contributions": _RETIREMENT_CONTRIBUTION_EXCLUSION,
    # irs_soi.form_w2_social_security_tips was a reviewed exclusion while
    # tip_income was a structural zero. The SIPP tips source stage now
    # populates it and #465/#474 wired the amount target (named role,
    # wages-series aging), so the family compiles and the gate promotes it.
    # The return_count sub-row alone remains a support exclusion
    # (US_FISCAL_TARGET_SUPPORT_EXCLUSIONS: tip support is under 1% of the
    # 6.04M-return Box 7 class; the count target waits for support widening,
    # microcosm#451 item 3), at every vintage since decision d179
    # (US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS, microcosm#956).
    # Fix 3 of microcosm#1760: the packaged register partial_year_record_sets
    # (us/fiscal_target_registers.json) names the filing-season record sets,
    # so their facts compile to no target at any level.
    # Table 4.3 binds nothing since the re-pin to Chronicle 00151520
    # (microcosm#1760): Table 1.4 gives taxable interest over all returns.
    "irs_soi.table_4_3": (
        "superseded",
        "IRS SOI Table 4.3: returns excluding dependents, a universe that the "
        "slice cannot mask. Fix 1 of microcosm#1760 retires each of its rows "
        "beside a national row over all returns. Its taxable interest rows were "
        "the control of the state rows through a universe bridge (microcosm#489) "
        "until Table 1.4 gave taxable interest over all returns (chronicle#463), "
        "so since the re-pin to Chronicle 00151520 none of its rows binds.",
        "compiled sibling irs_soi.table_1_4 (taxable interest, ordinary "
        "dividends and taxable-income returns over all returns, tax year 2023); "
        "sample fact irs_soi.ty2023.table_4_3.all_returns_excluding_dependents."
        "all.taxable_interest_amount",
        _fence(
            origin=(
                "microcosm#1760, fix 1 of the quantities bound twice (ruled 4 "
                "December 2026), and row 2 (the taxable interest control)."
            ),
            purpose=(
                "n/a: the national totals of the returns excluding dependents, "
                "which the model's returns do not separate."
            ),
            verdict_basis=(
                "superseded by compiled irs_soi.table_1_4, the decision-2 control "
                "of the state rows of each of these measures over all returns."
            ),
        ),
    ),
    "irs_soi.filing_season_week47": (
        "superseded",
        "IRS SOI filing-season statistics through week 47: running counts of "
        "the returns processed so far in one filing season, a part of a year. "
        "The full-year Table 2.5 total of tax year 2023 holds the national level "
        "of the earned income credit.",
        "compiled sibling irs_soi.table_2_5; sample fact "
        "irs_soi.ty2024.filing_season_week47.eitc_all_returns.earned_income_credit."
        "total_earned_income_credit_amount",
        _fence(
            origin=(
                "microcosm#1760, fix 3 of the quantities bound twice (ruled 4 "
                "December 2026): a filing-season count is no newer total."
            ),
            purpose=(
                "n/a: a running count through one week of a filing season, not "
                "the returns of a full tax year."
            ),
            verdict_basis=(
                "superseded by compiled irs_soi.table_2_5 (the full-year EITC "
                "amount and claims of tax year 2023, the decision-2 control of "
                "the state EITC rows); the register partial_year_record_sets "
                "drops the record sets at every week and vintage."
            ),
        ),
    ),
    # The four US rows of the tax-year 2023 state file (23in54us.xlsx). None
    # binds since one national row holds each column (microcosm#1760).
    "irs_soi.state_2023": (
        "superseded",
        "IRS SOI's tax-year 2023 state file gives four US rows. Each measures a "
        "national quantity that a full-year national table holds: the return "
        "count and adjusted gross income (Table 1.1), and the earned income "
        "credit of returns with three or more qualifying children (Table 2.5).",
        "compiled siblings irs_soi.table_1_1 and irs_soi.table_2_5; sample fact "
        "irs_soi.ty2023.state_2023.us.return_count.all_returns.return_count",
        _fence(
            origin=(
                "microcosm#1760: one national row for each column (fixes 1, 3 "
                "and 4, ruled 4 December 2026)."
            ),
            purpose="n/a: a second file's copy of national totals.",
            verdict_basis=(
                "superseded: the return count retires beside its Table 1.1 "
                "control (retire_also of its pair in "
                "us/cross_grain_declarations.json); the returns with three or "
                "more children leave beside the Table 2.5 row of the same "
                "column (fix 3); the adjusted gross income and the credit "
                "amount carry the generic measure id amount, which no SOI "
                "measure map routes."
            ),
        ),
    ),
    # microcosm#1528: Census Vintage 2025 state population by age group
    # (chronicle#417) is in the feed's scope at e24e290e. The ACS local-area
    # release's compile always holds it (state_age_band_targets=True), and its
    # default ``age`` family binds it; the default compile drops those facts
    # before it selects references.
    "census_pep.v2025": (
        "off_by_default",
        "Census Vintage 2025 state resident population by age group "
        "(chronicle#417): single years 0 to 5, then 6 to 11, 12 to 17, 18 to "
        "24, ten-year groups to 64, 65 to 74, and 75 and over, for every state "
        "and DC at July 1, 2024, beside each state's all-ages total. The ACS "
        "local-area release's compile always holds the age groups "
        "(compile_us_fiscal_target_registry(state_age_band_targets=True)), its "
        "default age family binds them, and its population tier makes each "
        "state's population target their sum (decision 4 of microcosm#1760); "
        "the default compile, which this manifest describes, turns none of "
        "them into a target.",
        "compile_us_fiscal_target_registry(age_targets=True) + "
        "apply_us_medicaid_enrollment_substitutions on the e24e290e feed: "
        "27,340 targets, none from the feed's 816 census_pep.v2025 facts; "
        "with state_age_band_targets=True the same compile adds 765 "
        "targets, one per age-group fact, and changes no other (27,340 to "
        "28,105); sample fact "
        "census_pep.v2025.cy2024.state_resident_population_age_bands.18."
        "age_0.population",
        _fence(
            origin=(
                "microcosm#1528 (the scope takes chronicle#417's package): a Census "
                "vintage new to the feed, bound by the ACS local-area release "
                "to hold each state's age mix to Census. This re-pin did not "
                "search the retired us-data pipeline for a state single-year "
                "age target."
            ),
            purpose=(
                "the opt-in leaves the default registry every other US release "
                "compiles exactly as it was (the same 27,340 targets) while "
                "the ACS local-area release binds the new groups."
            ),
            verdict_basis=(
                "off by default; the ACS local-area release "
                "(tools/build_us_acs_local_release.py, family age) binds all "
                "765 age-group facts. Promote the family to compiled if the "
                "default compile ever binds it."
            ),
        ),
    ),
    "kff.marketplace_effectuated_enrollment": (
        "superseded",
        "Kaiser Family Foundation state marketplace enrollment — a secondary "
        "aggregator of the CMS data us-data calibrated. ACA enrollment is fit "
        "from the primary CMS source, compiled.",
        "compiled sibling cms_aca.oep2024; sample fact "
        "kff.marketplace_effectuated_enrollment.2024.state.us."
        "total_effectuated_marketplace_enrollment",
        _fence(
            origin=(
                "not a us-data calibration target: us-data calibrates ACA "
                "enrollment from CMS (nation/gov/aca_enrollment), not KFF."
            ),
            purpose="n/a — a secondary compilation of the same CMS data.",
            verdict_basis=(
                "superseded by compiled cms_aca.oep2024 (the primary CMS "
                "administrative source); avoids a duplicate target."
            ),
        ),
    ),
}

#: Keyed by vintage-free family id, so a repin to the next IRS
#: congressional-district release keeps its note.
_COMPILED_FAMILY_NOTES = {
    "census_acs.acs1_2024": (
        "ACS 2024 B11001/B11003 national household-type estimates bind by "
        "default (microcosm#880). The cell review records all eight bound "
        "estimates and every reviewed exclusion: state estimates, Puerto Rico, "
        "margins of error, redundant totals and deferred child-age splits. "
        "B11001 001 binds the housing-unit household total with free solve mass. "
        "The family id also collects the ACS S1501 state attainment cells "
        "(microcosm#297), which bind only in a --cps-educational-attainment "
        "build; the pinned scope carries no S1501 record set, so the cell review "
        "lists only the B11001/B11003 cells, and family presence alone cannot "
        "show whether S1501 targets compiled."
    ),
    "irs_soi.table_1_3": (
        "Four filing statuses times returns, adjusted gross income, "
        "nonrefundable child and other dependent credit returns, and credit "
        "amount bind by default (microcosm#880), in the existing SOI tax-unit "
        "universe without a filer mask. The all-status returns and AGI cells "
        "repeat the Table 1.1 totals that bind; the all-status credit cells "
        "sum the four bound statuses within publisher rounding. All four "
        "totals receive reviewed exclusions in the cell review."
    ),
    "irs_soi.historic_table_2": (
        "Table 1.3's TY2023 filing-status CTC counts and amounts replace the "
        "two national all-AGI CTC aggregates. The cell review records "
        "these superseded totals; the remaining Historic Table 2 cells bind."
    ),
    "irs_soi.congressional_district": (
        "One US target surface: national, state, and congressional-district "
        "facts compile for every calibrated artifact. Geography is a constraint; "
        "artifact record count changes only L0, never target membership. "
        "There is no local-versus-national surface. "
        "Congressional-district rows inform shape while national and state "
        "actuals retain control ownership. Its capital-gains rows ship as shares "
        "of its own US row scaled to the national Table 1.4 control, and that US "
        "row retires (microcosm#1038); facts it reads from the wrong IRS column "
        "are excluded (US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS)."
    ),
}

# us-data targets the pinned feed carries NO ledger fact for. (reason, evidence,
# fence) with classification source_absent.
_SOURCE_ABSENT_US_DATA_FAMILIES: dict[str, tuple[str, str, dict[str, str]]] = {
    "bls.consumer_expenditure": (
        "BLS Consumer Expenditure childcare-expense target the retired pipeline "
        "calibrated (loss.py BLS_CE_TOTALS childcare_expenses = $63.09B). The "
        "pinned feed carries no BLS source fact.",
        "retired us-data pipeline (archived) loss.py BLS_CE_TOTALS + "
        "nation/bls/ce; feed source families carry no 'bls' source",
        _fence(
            origin="us-data loss.py BLS_CE_TOTALS (BLS CE LABSTAT)",
            purpose=(
                "anchor modeled childcare expenses to the BLS Consumer "
                "Expenditure aggregate ($63.09B, 2024)."
            ),
            verdict_basis=(
                "source-absent: the pinned feed carries no BLS CE ledger fact, so "
                "there is nothing to compile; deferred pending a Ledger BLS CE "
                "ingest."
            ),
        ),
    ),
}


def _load_feed(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    facts = [
        json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()
    ]
    return facts, sha256


def _feed_family_counts(facts: list[dict]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for fact in facts:
        source_record_id = (fact.get("lineage") or {}).get("source_record_id", "")
        family = us_target_family_id(str(source_record_id))
        if family:
            counts[family] += 1
    return counts


def _dimension_value_label_variants(
    facts: list[dict],
) -> dict[str, dict[str, list[str]]]:
    """Every (dimension, value id) the feed labels more than one way.

    Labels come from each row's ``dimension_value_labels`` and, for the row's
    group-by value, ``layout.groupby_value_label``, stripped as the ledger
    compiler strips them. Returned as {dimension: {value id: sorted labels}}.
    """
    labels_by_value: dict[tuple[str, str], set[str]] = {}

    def record(dimension_id: object, value_id: object, label: object) -> None:
        text = str(label).strip() if label is not None else ""
        if dimension_id and value_id is not None and text:
            key = (str(dimension_id), str(value_id))
            labels_by_value.setdefault(key, set()).add(text)

    for fact in facts:
        for dimension_id, value_labels in (
            fact.get("dimension_value_labels") or {}
        ).items():
            for value_id, label in (value_labels or {}).items():
                record(dimension_id, value_id, label)
        layout = fact.get("layout") or {}
        record(
            layout.get("groupby_dimension"),
            layout.get("groupby_value_id"),
            layout.get("groupby_value_label"),
        )

    variants: dict[str, dict[str, list[str]]] = {}
    for (dimension_id, value_id), labels in sorted(labels_by_value.items()):
        if len(labels) > 1:
            variants.setdefault(dimension_id, {})[value_id] = sorted(labels)
    return variants


def _compiled_families(facts: list[dict]) -> set[str]:
    # Parity is declared against the one registry every calibrated artifact
    # compiles, using the canonical source-to-current CD vintage translation.
    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=TARGET_PERIOD,
        age_targets=True,
        congressional_district_vintage_crosswalk=load_congressional_district_vintage_crosswalk(
            default_congressional_district_vintage_crosswalk_path()
        ),
    )
    registry, _ = apply_us_medicaid_enrollment_substitutions(registry)
    families = {
        us_target_family_id(spec.name)
        for spec in registry.specs
        if us_target_family_id(spec.name)
    }
    return families


def _household_filing_cell_review(facts: list[dict]) -> dict[str, dict]:
    """Account for every new household/filing-status fact, within its family.

    The existing parity gate checks family presence. These finer dispositions
    make the intentionally narrow binding surface reviewable without treating
    an ACS margin of error or a duplicate SOI total as another target family.
    The compiler owns each exclusion reason, so generation cannot diverge from
    the release compile's cell selection.
    """
    reviews: dict[str, dict] = {}
    for fact in facts:
        source_record_id = (fact.get("lineage") or {}).get("source_record_id", "")
        record_set = (fact.get("layout") or {}).get("record_set_id", "")
        if source_record_id in US_SOI_SUPERSEDED_CTC_TOTAL_EXCLUSIONS:
            reason = US_SOI_SUPERSEDED_CTC_TOTAL_EXCLUSIONS[source_record_id]
        elif record_set in {
            f"census_acs.acs1_2024.{table}.{geography}"
            for table in ("b11001", "b11003")
            for geography in ("national", "state")
        }:
            reason = household_type_fact_exclusion_reason(fact)
        elif record_set.startswith("irs_soi.ty2023.table_1_3.filing_status_"):
            reason = soi_filing_status_fact_exclusion_reason(fact)
        else:
            continue
        family = us_target_family_id(source_record_id)
        entry = {
            "source_record_id": source_record_id,
            "status": REVIEWED_EXCLUSION_STATUS if reason else COMPILED_STATUS,
        }
        if reason:
            entry["reason"] = reason
        reviews.setdefault(family, {})[source_record_id] = entry
    return {
        family: {key: rows[key] for key in sorted(rows)}
        for family, rows in sorted(reviews.items())
    }


def _exclusion_for(family: str) -> tuple[str, str, str, dict[str, str]]:
    if family in _FAMILY_EXCLUSIONS:
        return _FAMILY_EXCLUSIONS[family]
    namespace = family.split(".", 1)[0]
    if namespace in _NAMESPACE_EXCLUSIONS:
        return _NAMESPACE_EXCLUSIONS[namespace]
    raise SystemExit(
        f"Feed family {family!r} neither compiles nor has a declared, fenced "
        "reviewed exclusion. Add an entry to _FAMILY_EXCLUSIONS or "
        "_NAMESPACE_EXCLUSIONS in tools/build_us_target_parity_manifest.py with a "
        "fence {origin, purpose, verdict_basis} — a category label alone is not a "
        "sufficient reason to drop a us-data-era calibration target."
    )


def build_manifest(
    facts: list[dict], feed_sha256: str, feed_name: str
) -> tuple[dict, dict]:
    feed_counts = _feed_family_counts(facts)
    compiled = _compiled_families(facts)

    families: dict[str, dict] = {}
    for family in sorted(feed_counts):
        if family in compiled:
            families[family] = {"status": COMPILED_STATUS}
            note = _COMPILED_FAMILY_NOTES.get(us_target_family_vintage_free_id(family))
            if note is not None:
                families[family]["note"] = note
        else:
            classification, reason, evidence, fence = _exclusion_for(family)
            families[family] = {
                "status": REVIEWED_EXCLUSION_STATUS,
                "classification": classification,
                "reason": reason,
                "evidence": evidence,
                "fence": fence,
            }

    for family, review in _household_filing_cell_review(facts).items():
        families[family]["cell_review"] = list(review.values())

    invented = sorted(compiled - set(feed_counts))
    if invented:
        raise SystemExit(
            f"Registry compiles family(ies) with no feed fact: {invented}. "
            "The family-id derivation or the wiring is inconsistent."
        )

    for family, (reason, evidence, fence) in sorted(
        _SOURCE_ABSENT_US_DATA_FAMILIES.items()
    ):
        families[family] = {
            "status": REVIEWED_EXCLUSION_STATUS,
            "classification": SOURCE_ABSENT_CLASSIFICATION,
            "reason": reason,
            "evidence": evidence,
            "fence": fence,
        }

    n_compiled = sum(1 for e in families.values() if e["status"] == COMPILED_STATUS)
    n_reviewed = len(families) - n_compiled
    manifest = {
        "schema_version": 1,
        "reference": {
            "feed": feed_name,
            "feed_sha256": feed_sha256,
            "target_period": str(TARGET_PERIOD),
            "registry_compile": (
                "compile_us_fiscal_target_registry(age_targets=True, canonical "
                "CD vintage crosswalk) + apply_us_medicaid_enrollment_substitutions; "
                "one national + state + congressional-district surface for every "
                "artifact (microcosm#449)"
            ),
            "us_data_source": (
                "retired us-data pipeline (archived): utils/loss.py (eCPS loss "
                "matrix), db/etl_national_targets.py, db/etl_*.py, "
                "utils/national_target_parity.py"
            ),
            "family_granularity": (
                "namespace.concept of the ledger source_record_id (us_target_family_id)"
            ),
            "governing_rule": (
                "us-data-targeted => compiled unless source-absent; every "
                "reviewed exclusion carries a Chesterton's-fence "
                "{origin, purpose, verdict_basis}"
            ),
            "compiled_families": str(n_compiled),
            "reviewed_exclusions": str(n_reviewed),
        },
        "families": dict(sorted(families.items())),
    }

    feed_families = {
        "feed": feed_name,
        "feed_sha256": feed_sha256,
        "families": dict(sorted(feed_counts.items())),
        "dimension_value_label_variants": _dimension_value_label_variants(facts),
    }
    return manifest, feed_families


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger-facts",
        type=Path,
        default=DEFAULT_FEED_PATH,
        help="Path to the pinned consumer feed JSONL.",
    )
    parser.add_argument(
        "--feed-name",
        default=DEFAULT_FEED_NAME,
        help="Feed filename recorded in the manifest/inventory.",
    )
    args = parser.parse_args()

    facts, feed_sha256 = _load_feed(args.ledger_facts)
    if feed_sha256 != EXPECTED_FEED_SHA256:
        raise SystemExit(
            f"Feed sha256 {feed_sha256} does not match the pinned feed "
            f"{EXPECTED_FEED_SHA256}; refusing to regenerate against an "
            "unexpected feed."
        )
    # The digest says these are the committed feed's rows; their own
    # schema_version values must also be exactly the pin's declared row
    # contracts, as the release tool requires.
    require_us_chronicle_feed_row_contracts(
        consumer_fact_schema_versions_of(facts),
        facts_sha256=feed_sha256,
        pin=load_us_chronicle_feed(),
    )

    manifest, feed_families = build_manifest(facts, feed_sha256, args.feed_name)

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    FEED_FAMILIES_PATH.write_text(
        json.dumps(feed_families, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {MANIFEST_PATH.name}: "
        f"{manifest['reference']['compiled_families']} compiled, "
        f"{manifest['reference']['reviewed_exclusions']} reviewed exclusions "
        f"({len(feed_families['families'])} feed families)."
    )


if __name__ == "__main__":
    main()
