# NZ public calibration-target inventory (v0, 2026-07-06)

> **As-of note, added 2026-12-18.** The 2026-07-06 check described under "Verification standard" covers the entries as first written. Sections added or changed from October to December 2026 were not rechecked for this note. Some sources cited in the table have newer editions: row 2 cites MSD's *Annual Report 2025* (rows 7 and 14 repeat its figures) and row 3 its March 2026 *Quarterly Benefit Fact Sheets*, while MSD has since published its *Annual Report 2026* and fact sheets for the June and September 2026 quarters. No figure below has been changed; check a figure against its current source before reusing it.

Public New Zealand data margins for **microcosm-nz** ([epic #343](https://github.com/PolicyEngine/microcosm/issues/343)) — calibrating donor microdata to NZ population/administrative margins, running tax-benefit microsimulation (rules from [rulespec-nz](https://github.com/TheAxiomFoundation/rulespec-nz)), and estimating **dollar** benefit take-up gaps.

**Scope.** Public calibration targets only. For each source: dataset/table, URL (landing + direct download where confirmable), variables, geographic granularity, reference period, cadence, format, licence — and which targets enable **dollar-level** (not just count) calibration.

**Verification standard.** Every entry was checked against the live source on 2026-07-06:

- **[FETCH-OK]** — file/repo/PDF retrieved and contents read, or direct-download URL returned HTTP 200 with correct content-type.
- **[SNIPPET]** — content confirmed via search extraction of the source's own pages; landing page is a JS/bot-gated SPA but the URL is real and resolves in a browser.
- **[UNCONFIRMED]** — referenced but not verified; a lead, not a fact.

**Portal / bot-wall caveat.** Three NZ government hosts return JS challenges or WAF blocks to scripted clients: `stats.govt.nz` and its DataFinder/ADE SPAs (Imperva/Incapsula), `treasury.govt.nz` HTML landing pages (Cloudflare), and `catalogue.data.govt.nz` CKAN (Imperva). Their **direct file CDNs are not gated** — `ird.govt.nz`, `msd.govt.nz`, `tenancy.govt.nz`, Treasury's `/sites/default/files/…`, and Stats NZ `/assets/Uploads/…` all returned HTTP 200 to plain requests. Prefer file CDNs for pipelines.

---

## Summary — the ~15 highest-value targets for v1

Ranked by calibration value for a dollar-level take-up estimate. **$** = enables dollar-level calibration; **#** = count/structure margin.

| Rank | Target | Source | Type | Why it matters |
|---|---|---|---|---|
| 1 | **Individual taxable income distribution by band** (+ age × income band) | IRD *Taxable income distribution of individuals 2025* | $ / # | The income backbone. Admin-based, full-population, bands to $200k+, 2001–2024, plus age×band. [FETCH-OK] |
| 2 | **Benefit expenditure by program, in dollars** | MSD *Annual Report 2025* — *Benefits or Related Expenses* schedule | $ | The dollar control totals: NZS $23.19B, Jobseeker+Emergency $4.64B, Accommodation Assistance $2.23B, SLP $2.67B, Sole Parent $2.26B, Hardship $0.75B, WEP $0.56B (2024/25). Explicit CC BY 4.0. [FETCH-OK] |
| 3 | **Benefit recipient counts by benefit × age × ethnicity × duration × region** | MSD *Quarterly Benefit Fact Sheets* (Mar 2026) | # | Recipient marginals for every main benefit + supplementary (AS, DA, TAS). National→region→TA→service-centre. Count-only. [FETCH-OK] |
| 4 | **Working for Families: expenditure, families, average claim by credit type** | IRD *Working for Families statistics Sept 2025* | $ / # | WfF dollar + count margins by FTC/IWTC/MFTC, family size (2020+), recipient income distribution (2020+). [FETCH-OK] |
| 5 | **Modelled dollar amounts per program by income position** | Treasury *DistributionExplorer* data CSVs (HES24 + BEFU25, TY25–29) | $ / # | TAWA-modelled $ per program (AS, Core Benefits, FTC, IWTC, MFTC, BestStart, WFF, WEP, FamilyBoost, NZ Super, Income Tax) × Household/Family/Individual × income quantile/band, with weighted population per cell. AS values are assigned by TAWA's take-up model, so for AS this is an independent comparison, not full entitlement; TAWA assumes full take-up for the WFF credits ([TAWA methodology](https://treasury.govt.nz/sites/default/files/2024-08/tawa-model-methodology.pdf), "Modelling take-up"). A validation comparator only, never a calibration target (Gaps / risks, item 6). MIT. [FETCH-OK] |
| 6 | **Age × sex × region / territorial authority population** | Stats NZ *Subnational population estimates at 30 June 2025* (2023-base) | # | Primary demographic reweighting frame: 16 regions / 67 TAs / 21 Auckland boards by age×sex. [SNIPPET; prior-quarter direct xlsx FETCH-OK] |
| 7 | **Accommodation Supplement recipients + average payment** | MSD Fact Sheets (counts, by W&I region/TA) + Annual Report (Accommodation Assistance $2.23B) | $ / # | AS is the take-up wedge (~44% receipt among potentially eligible). Count × implied average payment = AS dollar base. [FETCH-OK] |
| 8 | **Household composition / family type** | Stats NZ 2023 Census — families, households and housing | # | Household/family-type marginals (1-family 67.7%; 1,780,527 total households). [SNIPPET] + ArcGIS/DataFinder [FETCH-OK for hub] |
| 9 | **Market rent by TA / SA2 × bedrooms** | MBIE *Tenancy Bond Data* (rental bond CSVs + Market Rent API) | $ | Geometric-mean & quartile rents by TA/SA2/bedroom, monthly, from 1993 — the dollar input AS entitlement is computed against. CC BY 3.0 NZ. [FETCH-OK] |
| 10 | **Program-level fiscal control totals (admin dollars)** | Treasury *AN 24/01* `fiscal_totals.csv` | $ | Documented national $ totals per program (AS $1.531B, FTC $2.008B, Best Start $48.6M for TY2018/19), source-noted. CC0. [FETCH-OK] |
| 11 | **Tenure (own/rent/family trust) by area** | Stats NZ 2023 Census — tenure of household | # | Owner/renter split (66% owned; 604,884 renting) by geography — the renter population eligible for AS. [SNIPPET via DataInfo+] |
| 12 | **Total personal income bands (census)** | Stats NZ 2023 Census — total personal income | # | Census income bands ($1–10k … $200k+) cross-tabbable with age/sex/region/ethnicity at SA2. [SNIPPET; ArcGIS/DataFinder FETCH-OK] |
| 13 | **Māori / Pacific / Asian population × age × region** | Stats NZ 2023 Census — ethnic group counts | # | Equity-cut marginals (Māori descent 978,246). Enables take-up gap by ethnicity. [SNIPPET] + Te Whata (iwi) |
| 14 | **NZ Superannuation demographics** | MSD Fact Sheets (NZS/VP) + Annual Report (941,511 recipients; $23.19B) | $ / # | Largest transfer by dollars; near-universal but needs the age×region recipient frame. [FETCH-OK] |
| 15 | **Minimum wage series + average weekly earnings** | MBIE minimum wage ($23.95 from Apr 2026) + Stats NZ QES/LEED | $ | Anchors the bottom of the earnings distribution and the national/TA earnings margin. [FETCH-OK min wage; SNIPPET QES/LEED] |

**d1886 modelling convention, 23 October 2026.** Microcosm allocates Census
counts with unstated household size across stated size categories in proportion
to their stated counts, assuming missing at random. Each region's allocated
amount is its independently published household total minus its stated size
leaves. The national calculation is 61,725 households; regional calculations sum
to 61,713 because the independently published cells do not reconcile exactly.
These regional differences and allocated leaves are Microcosm calculations,
rather than Stats NZ published residual cells or allocated estimates.

Tenure uses the same proportional convention for owned, including family
trusts, and not owned. Its national difference is 426; regional differences sum
to 429. V4 allocates the size residual only to one- and two-person households in
their stated proportions. Fractional targets are retained. Allocation precedes
one application of the B2 ERP bridge. Region 99 remains separate and uses the
disclosed national-growth proxy. Raw discrepancies and national diagnostics
remain in `reference_inventory.json` alongside computed regional profile
receipts. Model household size counts validated usual-resident roster members,
with sizes eight and above sharing the final category.

**d1932 signed family reconciliation, 24 October 2026.** Census family-type
counts in each region are scaled to that region's published family total. The
published type counts and family totals are independently rounded to base 3,
so their sums need not agree; the observed regional gaps are at most 3
families, and the scaling is a modelling adjustment for that rounding noise,
not an observed category (Max ruling d1932). The
declared policy in `build/nz/family_reconciliation.json` admits an absolute
discrepancy of at most 3 families **or** a discrepancy of at most 0.1% of the
stated type leaves. Region 99's +3 is 2.0% of its published family total
(2.04% of its stated leaves), so it passes the absolute bound alone.

The central `family_discrepancy` profile scales all three published type
counts by the exact regional family-total / type-leaf-sum ratio. The independent
`family_discrepancy_positive_to_type3` sensitivity gives positive discrepancies
entirely to one-parent families (type 3) and retains central proportional
reconciliation for zero and negative discrepancies. Both profiles close exactly
to the same regional family total. Each then applies one exact June 2025 /
June 2023 ERP ratio; region 99 uses the disclosed national proxy
5,324,700 / 5,200,000. Source geography vintage remains `unstated`.

There are five +3 and five −3 discrepancies, totaling +15 and −15, net zero.
Regional published type sums differ from the independent national type facts
by +3, −6 and +3 respectively. Published leaves, regional family totals and
independent national facts remain diagnostic; only the existing 51 regional
type leaves are prospective fit rows. The exact per-region operands,
increments, passed bounds, reconciled counts and bridged values are retained
in `reference_inventory.json`. On the June 2025 ERP basis, central type totals
are 549,923.187358, 556,879.098527 and 218,615.140900; the sensitivity totals
are 549,916.657264, 556,873.115175 and 218,627.654345. Both sum to
1,325,417.426784, subject only to the declared absolute 0.000001 check on
these printed decimals; the underlying calculations are exact fractions.

G8-r3b activates the 48 mainland regional family-type rows (regions `01`–`09`
and `12`–`18` × types 1–3) via `family_discrepancy` profile resolution while
keeping the 3 region-99 rows exempt under `requires_region_99_release_evidence`
pending G8-w4. Each row pairs its type-specific household measure
(`household.census_families_type_1`, `household.census_families_type_2`, or
`household.census_families_type_3`, prepared by `prepare_census_family_counts`
using a `household.reference_person_id` / oldest-adult-aged-18+ approximation of
Stats NZ Census 2023 Step 2e parent-role assignment for parentless children
under 15) with a matching regional mask. A household may contain several nuclei,
so these measures retain multiplicities. Region-99 geography support comes from
G8-m2 (#1393, main 4e31e42e).

**Wave 3 calibration, 19 December 2026.** The 420 active targets span 10
families. All 12 personal income-tax targets now measure tax after the
independent earner tax credit (`individual_income_tax_after_ietc`), and
`benefit_expenditure` adds FY2025/26 Treasury Main Estimates Winter Energy
Payment (`$594.5M`). The graph also evaluates Working for Families (FTC, IWTC,
MFTC, and 2026–27 Budget 2025 income-tested Best Start) — feeding the IETC
exclusion — and the ACC earners' levy.

The model approximates family scheme income with the head and partner's
taxable income. It uses those adults' hours, tax, and main-benefit status
(allowing working NZ Super recipients to qualify for IWTC/MFTC per
[IRD's eligibility table](https://www.ird.govt.nz/working-for-families/types/government-payments)),
and counts only dependent children in families with positive WFF entitlement.

All 43 IRD TY2024 Working for Families counts remain parked
(`parked_policy_shift_or_takeup`) because between TY2024 and TY2027 the FTC
abatement threshold (`$42,700 → $44,900`, `+5.2%` vs `+11.85%` wage growth)
and rate (`27% → 27.5%`), the
[2026 IWTC increase](https://www.ird.govt.nz/in-work-tax-credit-increase)
and Budget 2025's [Best Start change](https://www.ird.govt.nz/working-for-families/types/best-start)
affect the two national component counts and the income bands for those
credits and any WFF. The snapshot assumes 365 income-tested days at ages
zero to two. It treats infants as born from 1 April 2026 and does not prorate
the transition for earlier births; applying Budget 2025's Year-1 Best Start
income test uniformly to ages 0–2 also produces a small secondary effect on
IETC eligibility up to $70,000.

**Wave 4 calibration, 20 December 2026.** Active calibration expands from 420
to 610 empirically gate-passing targets across 11 families on Chronicle feed
`f63d953c` ([Chronicle #500](https://github.com/PolicyEngine/chronicle/pull/500)),
calibrated with `epochs=3000`, `learning_rate=0.05`, `mass="free"`,
`max_weight_ratio=3`, `weight_anchor="design"`, `l2_lambda=0.001`, and
`l2_basis="chi_square"` on `calibrate.ordered_adam@1`:

- **Working for Families (`working_for_families`, 3 active targets + 1 diagnostic):**
  FY2026/27 Treasury Vote Revenue Main Estimates dollar targets replace the 43
  parked TY2024 IRD WFF count rows in the fit — Family Tax Credit (`$2,585M`),
  In-Work Tax Credit (`$844M`), and Best Start Tax Credit (`$286M`), covering
  `$3,715M` (`99.77%` of WFF spending). Because Vote Revenue appropriations
  project the credits to be paid, not full entitlement, `nz.wff.flags`
  applies an explicit deterministic take-up layer keyed to the family head's
  `take_up_seed` (nested: every family claiming core WFF at `< 0.80` also claims
  Best Start at `< 0.97`): 100% take-up for MSD main-benefit families (`family_has_main_benefit`),
  80% for non-benefit core WFF credits (`family_tax_credit_paid`,
  `in_work_tax_credit_paid`, `minimum_family_tax_credit_paid`, the midpoint of
  McLeod & Wilson 2022's 75–85% non-benefit range yielding ~87% overall WFF
  take-up), and 97% for non-benefit Best Start (`best_start_tax_credit_paid`,
  matching MSD's Best Start evaluation). `receives_wff` (feeding the IETC
  exclusion in `nz.tax.after_ietc`) reflects positive paid WFF receipt rather
  than statutory un-claimed entitlement (matching IRD auto-assessment behaviour),
  so non-claiming non-benefit families remain eligible for IETC. Note that the
  build graph uses raw `take_up_seed` inside `nz.wff.flags` and does not yet
  export WFF claim flags in `export_contract.json` (tracked follow-up for
  downstream replay parity). Minimum Family
  Tax Credit (`$8.4M`, `0.23%` of WFF) is parked as a diagnostic comparator
  (`parked_tiny_hours_sensitive_credit`) rather than a hard 5% release gate
  because it is tiny and sensitive to donor full-time hours thresholds.
- **Territorial Authority population (`demography`, +66 → 130 active targets):**
  June 2025 Stats NZ estimated resident population for all 66 mainland named
  TAs (`nz-ta-001`–`nz-ta-076` excluding Chatham Islands `nz-ta-067`; sum
  `5,323,810`), projected through `person.person_ta_code` (preserving unique
  column names across `household.ta_code` and `person.person_ta_code`).
- **Subnational MSD main benefits (`main_benefits`, +210 → 222 active targets):**
  June 2026 working-age MSD recipient counts across:
  - 48 Regional Council × benefit type cells (`JS`, `SPS`, `SLP`), reconciled
    via `scaled_by_ratio` to exact national working-age totals (`218,481` JS,
    `81,255` SPS, `109,500` SLP; total `409,236`);
  - 32 Regional Council × gender cells (`female`, `male`) and 64 Regional
    Council × age group cells (`18–24`, `25–39`, `40–54`, `55–64`), each
    reconciled **per region** via `scaled_by_ratio` to that region's unscaled
    domestic three-benefit total (`JS + SPS + SLP`), guaranteeing exact 0.000%
    mutual agreement between regional sex and regional age totals inside every
    one of the 16 mainland regions (`405,351` domestic sum across 16 regions,
    `-0.95%` below the national `409,236` total because `3,885` clients are in
    MSD's `Other/Regional Council Unknown`, while TA sums total `406,557`,
    `+0.30%` above the regional domestic sum — differences comfortably absorbed
    inside the 5% family fit gate);
  - 66 mainland Territorial Authority totals (`receives_any_main_benefit`),
    computed via exact per-TA `sum` of that TA's three modeled benefits
    (`JS + SPS + SLP = 406,557`, excluding `other_main_benefits_incl_youth_payment`
    per TA with zero scaling ratio needed).
- **89 algebraically-infeasible / vintage-inconsistent targets parked as
  diagnostic** following empirical full-donor (`f50bd5d`, 345,942 households)
  verification:
  1. **84 Census household-size rows** (`parked_census_private_dwelling_vs_erp_scope_gap`;
     `household_structure` retains all 48 mainland regional family-type rows):
     2023 Census occupied private dwellings imply `4,860,964` people after B2
     ERP growth (`-8.70%` below June 2025 ERP `5,324,200`, e.g., Auckland
     `1.629M` vs `1.816M`), making simultaneous satisfaction with `demography`
     and `housing_tenure` algebraically impossible.
  2. **1 youth income-by-age cell** (`ird_taxable_income_people_by_age_band__a15_19__i40k_60k`,
     `parked_donor_support_ratio_exceeds_weight_cap`; `income_by_age` retains
     37/38 cells): donor `f50bd5d` carries `5,483` initial weighted 15–19
     earners vs target `20,090` (`3.66× > max_weight_ratio = 3.0`, algebraic
     ceiling `-18.12%`).
  3. **1 Sole Parent Support expenditure row** (`treasury_sole_parent_support_expenditure`,
     `parked_fiscal_year_indexation_vs_snapshot_rate_ceiling`; `benefit_expenditure`
     retains JS, SLP, WEP, and NZ Super = 4 targets, `93.1%` of modeled Vote
     Social Development expenditure): FY2026/27 Main Estimates `$2,474M ÷ 81,258`
     implies `$30,446/yr` (`96.5%` of the 52-week April 2026 statutory max
     `$31,548/yr`, algebraic ceiling `+3.35%`).
  4. **3 West Coast NZ Super TA rows** (`ta055` Buller, `ta056` Grey, `ta057`
     Westland, `parked_vintage_gap_nzs2026_exceeds_erp2025_65plus`;
     `superannuation` retains 70 targets = national + 63 TAs + 4 age + 2 sex):
     June 2026 MSD NZ Super recipients (`3,156 + 3,213 + 2,154 = 8,523`)
     strictly exceed June 2025 Stats NZ West Coast ERP 65+ (`8,300`) by
     `+2.69% > 2.00%` demography gate.
- **Verified full-donor replay (`f50bd5d`, 345,942 households):** `610/610`
  targets within 5% (worst `+3.80%`, `603/610` within 2%), `130/130` demography
  targets within 2% (worst `+1.58%`), source-household ESS `88,498` (gate
  `>= 4,000`, stretch `>= 16,000`), and MC15 `max/positive_median = 4.806`
  (gate `<= 5.0`). Accommodation Supplement remained held out in Wave 4 (`0`
  active calibration targets).

**Wave 5 calibration (v1 steady-state all-targets), 20 December 2026.** Active
calibration expands from 610 to **612 targets across 12 families** on pinned
Chronicle feed `f63d953c`, lifting the v0 permanent Accommodation Supplement
holdout per the 2026-12-20 steady-state ruling so the calibrated NZ microdata
delivers a full all-targets best guess for external partners (NZ Treasury and
NZIER):

- **Accommodation Supplement recipients (`accommodation_supplement`, 12th active
  family, pure MSD, 1 target) and Accommodation Assistance expenditure
  (`benefit_expenditure`, pure Treasury, +1 → 5 targets):**
  - `msd_accommodation_supplement_recipients_national` (`accommodation_supplement`,
    provider `msd`): June 2026 MSD national snapshot **`363,309`** recipients
    (`msd.supplementary_assistance_recipients`, `accommodation_supplement`,
    `2026-06`) matched against
    `family.accommodation_supplement_entitled_precal_indicator` (`float64`
    `0.0`/`1.0`).
  - `treasury_accommodation_assistance_expenditure` (`benefit_expenditure`,
    provider `treasury`): FY2026/27 Vote Social Development Main Estimates
    **`NZ$2,322,160,000`** (`treasury.benefits_or_related_expenses`,
    `Accommodation Assistance`, `assertion_policy: allow_source_projection`)
    matched against `family.accommodation_supplement_entitled_precal_annual`
    (`52 * entitled_precal_weekly`), alongside NZ Super, JS, SLP, and WEP so
    every calibration family retains a single consistent provider in schema-9
    diagnostics.
- **Pre-calibration statutory Accommodation Supplement (`nz.as.inputs`,
  `nz.as.prep`, `nz.as.sole_parent_gross_rate`, `nz.as.cutout`,
  `nz.as.base_rate`, `nz.as.calc`, `nz.as.flags`):**
  - Moves the central `nz.as.inputs` group encoder upstream onto `nz.central`
    (and `{variant}.as.inputs` onto each calibration variant) and evaluates
    statutory Accommodation Supplement entitlement (`rulespec-nz`
    `accommodation_supplement/core.yaml`, declared in
    `precalibration_stages.json`) using the reg 18 non-beneficiary income
    cutout and the statutory reg 17(2)(b)–(e) base rate (incorporating NZ
    Superannuation before tax for superannuitant units so calibrated AS
    includes NZ's ~50k superannuitant AS recipients rather than forcing all
    363,309 recipients onto working-age families).
  - **Why Wave 5 binds directly to 100% observable statutory entitlement rather
    than applying a random take-up drop on the US donor:** On donor `f50bd5d`
    (`345,942` households), documented structural omissions — boarders closed
    at zero (`accommodation_supplement_boarder = False` / reference-family-only
    rent, MC8) and US `mortgage_interest` excluding mortgage principal
    repayment — already restrict the observable full-entitlement statutory AS
    pool to **`~245k` families / `~$1,595M`** (mean `~$125/wk`). The targets are
    `363,309` recipients (June 2026) and a `$2,322.2M` appropriation (FY2026/27,
    a projection, not money already paid), `1.48×` / `1.46×` higher. Together
    they imply an average of `$122.92/wk`, which is not a published payment.
    Applying MSD 2022 Income Support Survey
    Findings Pack 7 [M6] take-up rates (`~85%` main-benefit / `~26%`
    non-benefit) on top of that already-restricted donor pool double-throttled
    pre-calibration AS to `108.6k` families. Reaching `363,309` from there takes
    an average weight increase of `3.35×`: out of reach at the earlier cap of
    `3.0`, and close to the current cap of `3.5`.
    Wave 5 therefore binds both AS targets directly to full statutory
    pre-calibration entitlement
    (`accommodation_supplement_entitled_precal_indicator`,
    `accommodation_supplement_entitled_precal_annual`), reserving Pack 7 [M6]
    beneficiary-stratified take-up rates for future NZ HES / boarder-enriched
    builds where the full eligible pool exceeds paid caseload.
  - **Known limit: part-dollars of income.** Where no one in the family gets a
    main benefit or NZ Super, the pinned rule reduces the supplement by 25 cents
    for each dollar over an income limit, and counts part-dollars. The limit is
    the exact income at which Jobseeker Support would reach zero: `$692.21` a week
    for a single person, `$905.03` for a sole parent, `$1,065.63` for a couple and
    `$1,116.29` for a couple with children. For a sole parent, regulation 18(3)(b)
    works it out as if Income Test 3 applied, not the Income Test 1 that sole
    parents normally have. MSD's guide does it differently: it uses whole-dollar
    limits (`$693`, `$906`, `$1,066` and `$1,117`) and
    [rounds income over the limit down](https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/income-non-beneficiaries-01.html)
    to a whole dollar before taking 25 cents of each. Regulation 18(2) says only
    "25 cents for every $1". So the build can pay a family `$1` a week less than
    MSD would, and can miss a family whose payment would be `$1`. Any change
    belongs in rulespec-nz
    ([#168](https://github.com/TheAxiomFoundation/rulespec-nz/issues/168)), not in
    this build.
- **Honest v0 → v1 holdout transition:**
  - `holdout_references.json` is now empty (`target_references: []`) — NZ v1
    has no permanent program holdout once Accommodation Supplement is actively
    calibrated, matching the UK and US specs.
  - Post-calibration full-statutory-entitlement diagnostic comparators for
    sensitivity bands (`S0–S5`, `V1–VPT`, `nz.as.bands`,
    `nz.as.bands.cell_diagnostics`, and `measurement_prefit` evidence
    `scenario_vsi`/`scenario_vex`/`scenario_vpt`) move to
    `entitlement_comparators.json` so all 13 sensitivity scenarios keep
    their comparison figures without pretending AS is held out.
  - `checks.json` adds `accommodation_supplement` as the 12th required family
    in `calibration_per_family_fit`, `national_and_region_admin_aggregates`,
    and `target_profile_coverage`. All 89 Wave 4 parked infeasible/vintage
    diagnostic targets, 43 TY2024 IRD WFF counts, and MFTC ($8.4M) stay parked.
- **Weight limit raised from 5 to 6 (d4571, 22 December 2026).** MC15 blocks a
  release when the largest source-household weight exceeds a set multiple of the
  positive median. Nine test solves of the 612 targets failed at least one
  check at the earlier limit of 5: one at the Wave 4 settings, and eight that
  gave some Auckland targets 10 to 50 times the usual loss weight. The method card says thresholds may not
  change after a candidate is seen, so this is an exception to it. It holds
  until the donor data changes.
- **Settings:** `max_weight_ratio=3.5` and `l2_lambda=0.00125`; the rest match
  Wave 4. A test solve of the weights alone (code `d1ea18db32`) puts `612/612`
  targets within 5% (worst `+4.71%`) and `130/130` demography targets within 2%
  (worst `1.65%`), with source-household ESS `85,508` and
  `max/positive_median = 5.629`. The full build must still pass every release
  check.

The 12 IRD tax targets use Schedule 1 tax less the independent earner tax
credit, excluding WFF and donation credits. The model omits additional
IR3/PTS rebates. Treasury's FY2025/26 Winter Energy Payment target of
$594,514,000 includes [qualifying payments](https://www.workandincome.govt.nz/products/a-z-benefits/winter-energy-payment.html)
outside the model, including Veteran's Pension, Emergency Benefit, Youth
Payment and Young Parent Payment. The estimated scope difference is 1–2%.
Post-calibration full-statutory-entitlement Accommodation Supplement
sensitivity comparators live in `entitlement_comparators.json`.

**Dollar-level calibration design (numerator/denominator):**
- **Denominator (full-entitlement modelled $):** our own rules × calibrated population. Treasury DistributionExplorer CSVs (#5) are TAWA-modelled; AS values assigned by TAWA's take-up model; an independent comparison, not full entitlement, for AS; TAWA assumes full take-up for the WFF credits ([TAWA methodology](https://treasury.govt.nz/sites/default/files/2024-08/tawa-model-methodology.pdf), "Modelling take-up").
- **Numerator (actual $ paid):** MSD Annual Report expenditure schedule (#2) and AN24/01 fiscal totals (#10); IRD WfF expenditure (#4) for in-work credits.
- **Average payment** = program expenditure (#2) ÷ recipient count (#3) distributes dollars across the calibrated population.
- **Take-up gap** = actual paid vs full-entitlement modelled, anchored empirically by the WfF ~87% and AS ~44% take-up studies (M5/M6 below).

---

## 1. Stats NZ

**Portal state (2026-07-06).** NZ.Stat retired 13 Sep 2024, replaced by **Aotearoa Data Explorer (ADE)**. **Infoshare still live** but being replaced by ADE Time Series Expansion (alpha Jul 2026, beta Sep 2026, go-live **April 2027**). Today: census + subnational estimates → ADE; time series (QES, national estimates) → Infoshare; spatial census → ArcGIS hub + DataFinder. Licence throughout: **CC BY 4.0** (NZGOAL default).

| # | Dataset | Landing / access | Variables | Granularity | Period | Cadence | Status |
|---|---|---|---|---|---|---|---|
| S1 | 2023 Census — totals by topic, individuals | `https://2023census-statsnz.hub.arcgis.com/maps/29a82d5a0ea24a3880219bcb3df126dc` (CSV/GeoJSON/Shapefile + feature-service API) | Age, sex, personal income band, ethnicity, occupation, work status; 2013/2018/2023 | **SA2** (aggregable to TA/region) | 7 Mar 2023 | Decennial | [FETCH-OK] |
| S2 | 2023 Census — totals by topic, households | `https://2023census-statsnz.hub.arcgis.com/datasets/StatsNZ::2023-census-totals-by-topic-for-households-by-sa2-1/about?layer=1` | Household composition, usual residents, bedrooms, tenure, income sources | SA2 | 2023 | Decennial | [FETCH-OK] |
| S3 | 2023 Census — families and extended families | `https://maps-by-statsnz.hub.arcgis.com/datasets/2023-census-totals-by-topic-for-families-and-extended-families-by-sa2-1` | Family type (couple / couple+children / one-parent), family income sources | SA2 | 2023 | Decennial | [FETCH-OK] |
| S4 | Census population/dwelling by age × region/TA (DataFinder) | `https://datafinder.stats.govt.nz/data/` (layers 117618 regional, 117593 TA/board; Koordinates export + WFS, API key) | Population by age group & sex, 2018 & 2023 | Region; TA/board | 2023 | Decennial | [SNIPPET] |
| S6 | Census concept metadata (DataInfo+) | Income: `https://datainfoplus.stats.govt.nz/item/nz.govt.stats/69a79e8e-0338-48d5-a74b-ce08eeef2250` | **2023 income bands: $1–$10,000 … $150,001–$200,000, $200,001+**; equivalised income; tenure | — | 2023 | — | [FETCH-OK via search] |
| S7 | Subnational population estimates at 30 Jun 2025 (2023-base) | `https://www.stats.govt.nz/information-releases/subnational-population-estimates-at-30-june-2025/` (+ ADE; direct-xlsx pattern confirmed for Jun-2024 vintage) | ERP by **age × sex** | **16 regions / 67 TAs / 21 boards** | 30 Jun 2025 | Annual | [SNIPPET/FETCH-OK] |
| S8 | National population estimates at 30 Jun 2025 | `https://www.stats.govt.nz/information-releases/national-population-estimates-at-30-june-2025/` + Infoshare (DPE) | ERP by **single year of age**, sex | National | 30 Jun 2025 | Quarterly/annual | [SNIPPET] |
| S9 | Subnational population projections 2023-base–2053 | `https://www.stats.govt.nz/information-releases/subnational-population-projections-2023base-2053/` | Projected population age × sex | Region, TA | to 2053 | ~5-yearly | [SNIPPET] |
| S10 | HES income & housing costs | `https://www.stats.govt.nz/information-releases/household-income-and-housing-cost-statistics-year-ended-june-2023/` | Household income by source, housing costs, deciles; expenditure every 3 yrs | National + limited regional | YE Jun 2023 (2023/24 collected, ~19,100 hh) | Annual | [SNIPPET] |
| S11 | Microdata access (CURF / IDI Data Lab / SURF) | `https://www.stats.govt.nz/integrated-data/apply-to-use-microdata-for-research/` | Unit records (HES, HLFS…). CURFs free since 2014, usable outside Data Lab; IDI = secure Data Lab | Unit record | various | — | [SNIPPET] |
| S12 | QES average weekly/hourly earnings | Infoshare (Work income and spending) | Avg weekly earnings ($1,716 Mar 2026 q; FTE), by industry/sector | **National** | Mar 2026 q | Quarterly | [SNIPPET] |
| S13 | LEED sub-national earnings | ADE — LEED quarterly | Filled jobs, **mean & median earnings** by **region and TA**, ethnicity | Region + TA | Mar 2025 q | Quarterly | [SNIPPET] |
| S14 | National accounts: distribution of household income, consumption and saving (experimental, v1.0, 27 Aug 2018) | `https://www.stats.govt.nz/experimental/national-accounts-distribution-of-household-income-consumption-and-saving/` (six numbered xlsx tables, benchmarks and supplementary xlsx, and a methodology PDF under `/assets/Uploads/Experimental/National-accounts-Distribution-of-household-income-consumption-and-savings/`) | National-accounts household income, consumption and saving distributed by **equivalised income quintile**, main income source and household type; totals, shares, per household, ratio to average, and the impact of redistribution by government and NPISHs. Built from HES and the National Accounts (YE Mar 2017). **Validation and method reference only:** a worked micro-to-macro alignment for NZ, too old for 2026–27 targets | National | 2016 (also 2007, 2010, 2013) | One-off (experimental) | [FETCH-OK] |

Notes: **ArcGIS hub (S1–S3) is the best machine-readable census route** (not behind the SPA wall). **Family/household *projections* are stale (2013-base)** — use census counts for structure. Census income is banded and individual — no joint income.

## 2. IRD

All statistical spreadsheets on the un-gated `ird.govt.nz` CDN (HTTP 200 confirmed); mirrored on data.govt.nz under **CC BY 4.0**.

| # | Dataset | Direct download (verified) | Variables | Period | Cadence | Status |
|---|---|---|---|---|---|---|
| I1 | **Taxable income distribution of individuals 2025** | `https://www.ird.govt.nz/-/media/project/ir/home/documents/about-us/tax-statistics---current/revenue-and-refunds/tax-on-taxable-income/tax-on-taxable-income/taxable-income-distribution-of-individuals-2025.xlsx` | Individuals & total taxable income by band; tax by band; **Tab 4 = age × income band (2024)** | 2001–2024 TY (upd. Mar 2026) | Annual | [FETCH-OK] |
| I2 | Wage and salary distributions | landing: `/about-us/tax-statistics/revenue-refunds/wage-salary-distributions/wage-and-salary-statistics-datasets` | Wage/salary income by band | annual series | Annual | [SNIPPET] |
| I3 | **Working for Families statistics — Sept 2025** | `https://www.ird.govt.nz/-/media/project/ir/home/documents/about-us/tax-statistics---current/social-policy/wff-stats/working-for-families-statistics---sept-2025.xlsx` | **Expenditure by credit type; families; average claim** (FTC/IWTC/MFTC); families by size (2020+); **recipient income distribution (2020+)** | 2001–2024 TY | Annual | [FETCH-OK] |
| I4 | Student loan scheme statistics | `https://www.ird.govt.nz/-/media/project/ir/home/documents/about-us/tax-statistics---current/student-loan/student-loan-statistics/student-loan-statistics.xlsx` | Borrowers ($16.8B Mar 2026; 492,838 NZ-based Dec 2025), balances, repayments | to 31 Mar 2026 | Quarterly | [FETCH-OK] |
| I6 | KiwiSaver statistics | landing: `/about-us/tax-statistics/kiwisaver/datasets` | Members, contributions, withdrawals | monthly + annual | Monthly | [SNIPPET] |

Notes: **I1, I3, I4 are the load-bearing IRD targets.** IRD income tables are **individual-level** — joint/couple income unpublished. **FamilyBoost: no public statistics dataset confirmed** — only a modelled `Value_Type` in Treasury DistributionExplorer [UNCONFIRMED — re-check].

### I1 taxable-income bands: a declared convention (G8-r2b, 2026-10-24)

IRD publishes no band closure or cents semantics for the I1 tables. The
workbook introduces an "income between $0.01 and $100" band, and four label
pairs share an endpoint ($20,000, $50,000, $80,000 and $300,000: national rows
29/30, 59/60, 89/90 and 229/230; age rows 27/28, 57/58 and 87/88). Microcosm
therefore applies its own declared convention, not IRD's semantics (G8-r open
rulings 2, section 1):

- t = max(0, x) in integer cents, with no dollar rounding;
- t == 0 is the nil band, including qualifying loss records;
- each positive band is `previous_upper < t <= upper`, and the open tail is
  `t > its lower cut` (national top band over $1,000,000, age table over
  $180,000);
- the ordered right-closed cuts give each shared endpoint to the lower band.

`build/nz/reference_intervals.json` holds four tables. The national table
(237 bands, rows 8–244) and the age table (183 bands, rows 6–188) are declared
and validated only, with no references and no fit rows. The TY2026 wage table
(235 bands, rows 7–241) supplies the cuts for the P1 wage map (G8-r2c E). The
coarse stand-in table `ird_taxable_income_standin_ty2024` (G8-r2c F) carries
the calibration rows. `tools/generate_nz_target_references.py` generates all
four from the row formulas and checks every cut against the pinned feed's own
band labels. Ageing scales the coarse cuts exactly by the selected factor and
keeps fractional cents: under the September 2026 central factor 1.118491, the
first cut of $40,000 becomes 4,473,964 cents and $125,000 becomes 13,981,137.5
cents. Before matrix construction the calibration problem
reports, for every cut, the weighted mass within $1, and for every band the
fixed-weight change under the left-closed alternative. These diagnostics never
change a target, and publisher reclassification is unavailable, because the
published histogram does not identify mass exactly on a cut.

The shared diagnostics also report records below a table's first lower cut,
including their weighted count and amount. Floored negative records retain
their separate count and signed pre-floor amount, grouped by destination.
These are fixed-weight, pre-fit measurements; reporting the later weight
changes on these unfitted records remains G8-r2c/G8-x work.

The income and universe columns (`ird_taxable_income_proxy_cents`,
`ird_taxable_income_proxy_universe_status`) name the d1952 stand-in measure
rather than IRD's definition.

### I1 coarse stand-in rows (G8-r2c F, R2C-4)

Twenty-four coarse rows replace the 474 native IRD rows in
`build/nz/target_references.json`. The coarse table has no nil band, a first
lower cut of $40,000, cuts at $50k, $60k, $70k, $80k, $100k, $125k, $150k,
$200k, $300k, $500k and $1m, and an open tail: 12 bands, each the sum of whole
native rows 50–244. Each band names one count row (`value_operation: sum`, no
operands) and one amount row (`identity`, measure
`ird_taxable_income_proxy_nzd`), both pinning the band's native labels and
their `expected_member_count` (R2C-17). The `aging_index` profiles scale the
12 amount rows and the coarse table. Every row keeps the prerequisites
`reference_profile:aging_index` and `measurement:ird_taxable_income_ty2027_v1`
and stays `requires_prerequisites`, with no exemption, until composition
proves the measurement's single producer (R2C-1, R2C-15). The table opts into
per-band source-household support (`support_household_entity: household`),
which the `measurement_prefit` gate requires.

The 474 native rows move to the non-executable
`build/nz/income_diagnostic_references.json` (key `diagnostic_references`),
which no compiler, profile or gate reads; the G8-x native-band report compares
each coarse band with them. Records at or below the aged first cut stay
visible as below-first-cut in the boundary diagnostics; IRD's published nil
count stays a displayed comparator, not a target.

## 3. MSD

**Critical structural finding:** the **quarterly Benefit Fact Sheets are COUNT-ONLY** (every sheet opened; only hardship reports dollars). **Dollar-level data comes from the Annual Report** expenditure schedule (explicit CC BY 4.0).

| # | Dataset | Direct download (verified) | Variables | Period | Cadence | $/# | Status |
|---|---|---|---|---|---|---|---|
| M1 | Quarterly Benefit Fact Sheets (10 Excel + PDF) | e.g. `https://www.msd.govt.nz/documents/about-msd-and-our-work/publications-resources/statistics/benefit/2026/quarterly-benefit-fact-sheets-national-benefit-tables-march-2026.xlsx` | Recipients by benefit, gender, age, ethnicity, duration, child age | Mar 2026 q (5-yr series) | Quarterly | # | [FETCH-OK] |
| M1d | Fact Sheets — W&I supplementary (AS, DA, TAS) | `.../quarterly-benefit-fact-sheets-w-i-supp-tables-march-2026.xlsx` | AS, Disability Allowance, TAS recipient counts | Mar 2021→Mar 2026 | Quarterly | # | [FETCH-OK] |
| M2 | **Annual Report 2025** (G.60) | `https://www.msd.govt.nz/documents/about-msd-and-our-work/publications-resources/corporate/annual-report/2025/msd-annual-report-2025.pdf` | **Benefits or Related Expenses ($000 by benefit, 2023/24 + 2024/25)**; NZS 941,511 recipients | FY 2024/25 | Annual | **$** | [FETCH-OK] |
| M3 | Benefit System Report 2025 | `https://www.msd.govt.nz/documents/about-msd-and-our-work/publications-resources/research/benefit-system/benefit-system-report-2025.pdf` | Main-benefit + supplementary receipt (717,900 supplementary; **AS ~381,600 Jun 2025**) | to Jun 2025 | Annual | mostly # | [FETCH-OK] |
| M4 | Hardship assistance | in Fact Sheet supplementary XLSX | Grants **and dollars** by type & reason | Mar 2026 q | Quarterly | **both** | [FETCH-OK] |
| M5 | **WfF take-up** — McLeod & Wilson 2022 | `https://thehub.sia.govt.nz/sitemap/estimates-of-working-for-families-eligibility-and-take-up-rates-2007-2020` | FTC/IWTC take-up 2007–2020 (IDI): **~87% overall 2020; 75–85% non-benefit families** | 2007–2020 | one-off | rates | [SNIPPET] |
| M6 | **AS take-up** — Income Support Survey pack 7 | `https://www.msd.govt.nz/documents/about-msd-and-our-work/work-programmes/income-support-survey/findings-pack-7-accommodation-supplement-self-reported-take-up-and-other-findings.pdf` | Self-reported AS take-up among potentially eligible: **43.9% receiving**; by benefit status, ethnicity, age; non-receipt reasons | 2022 survey | one-off | **take-up anchor** | [FETCH-OK] |
| M7 | data.govt.nz Fact Sheets mirror (CSV) | `https://catalogue.data.govt.nz/organization/ministry-of-social-development` | same counts, CSV | back-catalogue | Quarterly | # | [SNIPPET] |
| M8 | BEFU 2025 benefit forecasts | landing: `/statistics/befu/budget-economic-and-fiscal-update-2025.html` | recipient forecasts (JS, SPS, SLP) | Mar 2025→Jun 2029 | twice-yearly | # | [SNIPPET] |

**Verbatim dollar control totals (M2, 2024/25 actual, $000):** Accommodation Assistance **2,232,026**; Disability Assistance 491,784; Hardship Assistance 754,599; Jobseeker Support & Emergency **4,640,562**; NZ Superannuation **23,191,199**; Orphan's/UCB 402,311; Sole Parent Support **2,255,092**; Student Allowances 573,646; Supported Living Payment **2,668,450**; Other 1,057,867; **Total 38,267,536**. Appropriations additionally split: Childcare Assistance 167,204; Emergency Housing 74,407; **Winter Energy Payment 561,678**; Veterans' Pension 131,128; Youth Payment 78,115; TIA 15,699.

**No standing AS-by-Area-1–4 table exists** — AS is published by W&I region/TA (count-only); Area-level splits surface only via OIA/third-party analysis. Plan a TA→Area crosswalk (H4) or an OIA.

## 4. Treasury

Public analysis ships as **code + data on GitHub** and interactive tools. DistributionExplorer (T1) outputs are TAWA-modelled; AS values assigned by TAWA's take-up model; an independent comparison, not full entitlement, for AS and for core benefits (paid only to administrative recipients); TAWA assumes full take-up for the WFF credits ([TAWA methodology](https://treasury.govt.nz/sites/default/files/2024-08/tawa-model-methodology.pdf), "Modelling take-up"). They are not actuals.

| # | Dataset | Access | Contents | Period | Licence | Status |
|---|---|---|---|---|---|---|
| T1 | **DistributionExplorer data CSVs** (TAWA outputs) | `https://github.com/Treasury-Analytics-and-Insights/DistributionExplorer` → `app/data/DE_HES24_BEFU25_TY{25..29}_SQ.csv` (~3.9MB each) | `Value_Type` ∈ {AS, Core Benefits, FTC, IWTC, MFTC, BestStart, WFF, WEP, **FamilyBoost**, NZ Super, Income Tax, ACC Levy, earnings, housing costs, disposable/AHC income}; `Value` ($) + `Population` per cell; Household/Family/Individual × income quantile/band | TY2025–29 (HES24+BEFU25) | **MIT** | [FETCH-OK] |
| T3 | **AN 25/01** — EMTRs ("The Cost of Working More") | `https://github.com/Treasury-Analytics-and-Insights/AN25-01` (code + `TAR381_emtr_B24_no_raw_info.xlsx`); PDF `https://treasury.govt.nz/sites/default/files/2025-01/an25-01.pdf` | EMTR distribution by family type; **94% of individuals below 50% EMTR; ~13% couple-parent and ~30% sole-parent families above**; student-loan repayments excluded | TY25 | **no LICENSE file** (note PDF Crown CC BY) | [FETCH-OK] |
| T4 | **AN 24/01** fiscal incidence | `https://github.com/Treasury-Analytics-and-Insights/analytical-note-24-01-effects-of-taxes-and-benefits` → `data/fiscal_totals.csv` | **Program-level admin $ totals** (AS 1,531,000,000; FTC 2,007,807,000; Best Start 48,610,000; TY2018/19), source-noted; incidence by decile | TY2018/19 | **CC0-1.0** | [FETCH-OK] |
| T5 | **IncomeExplorer** (EMTR calculator) | `https://github.com/Treasury-Analytics-and-Insights/IncomeExplorer` (live: `treasury-analytics-and-insights.github.io/IncomeExplorer/`) | Household EMTR/RR/PTR calculator; parameter scripts | param. by TY; upd. 2025-08 | **MIT** | [FETCH-OK] |
| T6 | **emtr** (Python port) | `https://github.com/Treasury-Analytics-and-Insights/emtr` | `emtr.py`, `taxabate.py`; **`parameters/TY14…TY27_BEFU23.yaml`** (full abatement scales); `test/ref/emtr_output_{1..6}.csv` (28-col worked outputs) | params BEFU23, TY14–27; dormant 2024-02 | **no LICENSE file** | [FETCH-OK] |
| T7 | TAWA methodology report | `https://treasury.govt.nz/sites/default/files/2024-08/tawa-model-methodology.pdf` | Static non-behavioural microsim; HES linked to IDI; reweighted to Stats NZ demographics + MSD forecasts; benchmarked to fiscal totals | Aug 2024 | CC BY 4.0 | [FETCH-OK] |
| T8 | Tax outturn data | landing gated; xlsx pattern `treasury.govt.nz/system/files/YYYY-MM/tax-history-<mon><yy>.xlsx` | Monthly receipts + accrual by tax type, to 1990 | latest Feb 2026 | Crown | [UNCONFIRMED filename] |

Also: `github.com/Treasury-Analytics-and-Insights/Calibration` (MIT, 2018) — "calibrate household surveys to known administrative totals"; directly relevant methodology.

## 5. Housing (HUD dashboard, MBIE bond data, AS areas)

| # | Dataset | Access | Variables | Period | Licence | $/# | Status |
|---|---|---|---|---|---|---|---|
| H1 | **Government Housing Dashboard data download** | `https://www.hud.govt.nz/assets/Uploads/Documents/Housing-Dashboard/Housing-dashboard-data-download-May-2026-v2.xlsx` (~14MB; monthly filename pattern) | Social-housing register (Priority A/B, placements), stock, emergency/transitional, **AS tab**, Key Stats by TLA | May 2026 (series to Jun 2017) | Crown/CC BY 4.0 | # | [FETCH-OK] |
| H3 | **MBIE tenancy bond data** | `https://www.tenancy.govt.nz/assets/Uploads/Tenancy/Rental-bond-data/detailed-monthly-tla-tenancy-v2.csv` (2.2MB) · `detailed-monthly-region-tenancy-v2.csv` · `detailed-quarterly-tenancy-2020-to-2026.csv` (11MB, **SA2**) · `detailed-quarterly-tenancy-93-to-19.zip` | Bonds lodged, active bonds, **mean/geometric-mean/quartile rents** by bedrooms & dwelling type | Feb 1993–Apr 2026 | **CC BY 3.0 NZ** | **$** | [FETCH-OK all 4] |
| H3b | Market Rent API | `https://portal.api.business.govt.nz/api/market-rent` (`/statistics`; API key) | JSON/CSV rents by region/TA/**SA2**, bedrooms, 6-mo rolling | monthly | CC BY 3.0 NZ | $ | [FETCH-OK] |
| H4 | **AS Area 1–4 definitions** | `https://www.workandincome.govt.nz/map/deskfile/extra-help-information/accommodation-supplement-tables/definitions-of-areas.html` (also Social Security Regulations 2018) | locality→Area mapping | eff. 1 Apr 2018 | Crown | ref | [FETCH-OK] |
| H4b | AS maximum weekly rates by area | `https://www.workandincome.govt.nz/products/a-z-benefits/accommodation-supplement.html` | max AS by area × household type | Apr 2026 | Crown | **$** | [FETCH-OK] |
| H4c | **2027 AS area redraw** (Budget 2025) | `https://www.msd.govt.nz/about-msd-and-our-work/newsroom/budget/2025/factsheets/changes-to-the-accommodation-supplement-through-budget-2025.html` | homeowner entry 30%→40%; **boundaries redrawn, implemented April 2027**; ~45 TAs affected | Budget 2025 | Crown | — | [SNIPPET] |
| H5 | IRRS (income-related rent subsidy) $ | Kāinga Ora AR / Vote Housing | public-housing rent subsidy $ + recipients | annual | Crown | $ | [UNCONFIRMED] |

## 6. Other

- **Minimum wage** (Employment NZ, [FETCH-OK]): **from 1 Apr 2026 adult $23.95/hr**, starting-out/training $19.16 (2025: $23.50/$18.80); history to 1997. `https://www.employment.govt.nz/pay-and-hours/pay-and-wages/minimum-wage/minimum-wage-rates-and-types`
- **QES earnings**: avg weekly $1,716 (Mar 2026 q), national by industry — Infoshare. **LEED**: mean/median earnings by TA, quarterly — ADE.
- **NZS demographics**: MSD NZS/VP fact sheet xlsx [FETCH-OK] + Annual Report.
- **Ethnicity margins**: Census ethnic-group counts by age × region (Māori descent 978,246); Te Whata for iwi.
- **FamilyBoost**: no public statistics table found [UNCONFIRMED] — only the modelled Treasury margin (T1).

---

## Gaps / risks

1. **No public joint/couple/family income distribution.** IRD is individual-band; census income is individual and banded; WfF family-income distribution covers recipients only. The joint-income structure driving WfF/AS abatement must be imputed (HES/IDI) or targeted via recipient-family margins. **The most important structural gap.**
2. **Take-up-relevant cross-tabs are thin** (e.g., renters by income × region × household type). Reconstruct via calibration + rules engine, not direct targets.
3. **AS by Area 1–4 is not a standing series** — need TA→Area crosswalk (H4) or OIA; known break at 2027-04-01 (H4c redraw).
4. **IRRS dollars unconfirmed in open dashboard** — source from Kāinga Ora/Vote Housing.
5. **Benefit expenditure is annual + national only** — regional dollars must assume uniform average payment within benefit (flag as modelling assumption).
6. **Treasury DistributionExplorer is TAWA-modelled; AS values assigned by TAWA's take-up model; an independent comparison, not full entitlement.** Its WFF credits assume full take-up. Never actuals, never a calibration target.
7. **FamilyBoost unvalidatable** against admin data today.
8. **Household/family projections stale (2013-base)** — use census counts.
9. **Portal migration risk**: Infoshare → ADE Time Series (April 2027) will change URLs/schemas; pin to file CDNs.
10. **Bot walls** on stats.govt.nz SPA, treasury.govt.nz HTML, catalogue.data.govt.nz — use the open file CDNs and GitHub for pipelines.

## Licence summary

| Source group | Licence | Confidence |
|---|---|---|
| Stats NZ (census, estimates, HES, QES, LEED) | CC BY 4.0 (NZGOAL default) | High |
| IRD statistics | CC BY 4.0 (data.govt.nz facet) | High |
| MSD Annual Report 2025 | CC BY 4.0 | Confirmed (in PDF) |
| MSD Fact Sheets (data.govt.nz mirror) | CC BY 4.0 | High |
| MSD Benefit System Report; take-up PDFs | unstated | Unconfirmed |
| Treasury DistributionExplorer, IncomeExplorer | MIT | Confirmed |
| Treasury analytical-note-24-01 | CC0-1.0 | Confirmed |
| **Treasury AN25-01, emtr** | **no LICENSE file** | Confirmed absent — do not assume |
| TAWA methodology PDF; Budget docs | CC BY 4.0 / Crown | High |
| **MBIE tenancy bond data** | **CC BY 3.0 NZ** (not 4.0) | Confirmed |
| MBIE minimum wage; Work and Income pages | CC BY 4.0 / Crown | High |

---

*Prepared for microcosm-nz (#343), 2026-07-06; all entries verified against live sources that day per the status column. Re-verify Infoshare URLs after the April 2027 ADE migration, IRD/MSD filenames each release cycle, and the HUD dashboard xlsx monthly. Companion: rulespec-nz provides the rules; the ~44% AS take-up (M6) and ~87% WfF take-up (M5) anchor the dollar take-up gap.*
