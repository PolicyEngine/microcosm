# US: turning a Ledger fact into a calibration target

Ledger's side of the boundary is documented in its facts-only ADR: Ledger
stores what a source asserted, with provenance and a `concept_alignment`
*claim* about the matching PolicyEngine-US concept. Everything operative —
which variable a fact binds, in what mode, over which universe, whether it
binds at all — is a consumer decision and lives here. This is the procedure
for the US pipeline, in the order that avoids the known failure modes.

## What may never become a target

Before minting anything, apply the rule (doctrine, Max 2026-08-02):

**We may not calibrate against tax-benefit quantities from a survey —
reported or computed, any of them — or anything derived from such.** The
four quadrants:

| | administrative source | survey source |
|---|---|---|
| **tax-benefit quantity** | ✅ target (SOI claims, FNS counts, SSA payments, ACF dollars) | ❌ never (e.g. total SNAP from the CPS) |
| **raw quantity** | ✅ target | ✅ target (ACS population, demographics, income margins by geography) |

…and the "derived from such" clause extends the prohibition to everything
downstream of survey tax-benefit measurement: **SPM/OPM poverty rates above
all** (SPM resources embed survey-measured benefits and calculated
taxes), and other models' survey-based tax-benefit estimates
(TRIM3/ATTIS/DYNASIM outputs — comparators or seeds, never targets).

Rationale: microcosm replaces the survey's tax-benefit measurement with
imputed, computed, and admin-calibrated values — that is the product.
Fitting a survey-derived tax-benefit quantity launders the
measured-with-error version back in and destroys the held-out validation
signal (the scorecard's win column is held-out-only for the same reason).
Release gates may *fail* a certification on a held-out poverty regression;
*fitting* the statistic is categorically different and prohibited.

For raw survey margins, prefer an administrative source when one covers the
same cell and concept — e.g. congressional-district income binds from
`irs_soi.congressional_district_2023`, while ACS (the
`census_acs` source) supplies CD population and structure. Every US calibrated
artifact compiles the same national + state + congressional-district target
registry (`us_runtime/fiscal_targets.py::compile_us_fiscal_target_registry`);
artifact record count changes L0, not target membership. Each product then
calibrates to the subset that `us/spec/target_sets.yaml` declares for its mode
([US target sets](us-target-sets.md)). The national build's `national_state`
mode and the local build's `state` mode are not the same set today
(microcosm#1728). The pinned
`census_acs.acs1_2023` family remains a reviewed `survey_derived` exclusion
because all of its facts are state-grain, while the compiler admits ACS only at
congressional-district geography
(`tools/build_us_target_parity_manifest.py::_FAMILY_EXCLUSIONS`).

**Corollary: deviations from official poverty metrics are never inherently
problematic.** A model that corrects benefit underreporting should, all
else equal, sit below survey-based poverty rates; divergence from Census
numbers is expected by construction. Treat official statistics as
comparators — direction and composition anomalies are investigation flags,
not "misses".

## 0. Mint the fact (ledger repo)

Author the measure in the owning source package
(`ledger/packages/<source>/<table>/source_package.yaml`), commit the raw
workbook + manifest under `ledger/db/data/...`, and verify the export against
an oracle you read from the source yourself — the exported
`consumer_facts.jsonl` row must reproduce the published number exactly.
Include the `concept_alignment` evidence block (source concept, relation,
evidence URL/notes, `legal_vintage`): without it the fact cannot state which
engine concept it anchors. See ledger's `agent-source-package-harness.md`.

## 1. Splice the feed

The build consumes one sha-pinned `consumer_facts_*.jsonl`. A new feed
version is the previous feed plus the new rows, **deduplicated on
`lineage.source_record_id`** — re-exporting an id supersedes the old row
(record any deliberate supersession, e.g. a vintage-mislabeled legacy row, in
the release PROGRESS notes). Re-pin the sha everywhere it is enforced: the
launch scripts' `FACTS_SHA` guards, `--ledger-facts-sha256`, and the PROGRESS
doc. The builder refuses to start on a mismatch.

## 2. Run the support oracle BEFORE wiring anything

A target with no model support cannot bind; a target with thin support binds
by concentrating weight on the few carriers (the #445 keogh-crush class).
Before touching the maps, measure on the current certified artifact:

- **Input variables**: carrier count and weighted mass from the export
  (variables live in each entity's PyTables `table` dataset, e.g.
  `person/table` field `tip_income`).
- **Computed variables** (ALDs, credits): compute with the engine —
  `Microsimulation(dataset=...)` then `calculate(var, period)`; the export
  does not carry them.

Decision rule from the certified-M oracles: a ~3× mass stretch on real
carriers is bindable with a selection-mass protection; a ~34× stretch
(keogh ALD: $0.92B modeled vs $30.13B SOI) or a count target demanding
hundreds-fold weight concentration (tips returns: 549 carriers vs 6.04M) is
not — those wait for source-stage widening and are recorded honestly in the
exclusion register instead.

## 3. Wire the binding (`us_runtime/fiscal_targets.py`)

- Facts with **real measure ids** route through
  `SOI_AMOUNT_MEASURE_VARIABLES` / `SOI_RETURN_MEASURE_VARIABLES` (measure id
  → concept) and `SOI_VARIABLE_MAP` (concept → engine variable).
- Bind each SOI column to the engine quantity that matches SOI's own
  definition (the column's line in SOI's guide), not to the engine variable
  with the nearest name. When no single engine variable carries it, list the
  concept in `SOI_DIFFERENCE_CONCEPTS` (`soi_difference_concepts` in
  `us/fiscal_target_registers.json`: concept → minuend and subtrahend)
  instead of `SOI_VARIABLE_MAP`. Each tax unit's value is the minuend less
  the subtrahend, floored at zero and rounded to whole dollars, as Form 1040
  computes a line that subtracts one amount from another. SOI's income tax
  after credits (A06500, N06500) works this way: Form 1040 line 22 is line
  18, `income_tax_before_credits`, less line 21, the nonrefundable credits
  `income_tax_non_refundable_credits` (microcosm#1539). Read the uncapped
  credits, not `income_tax_capped_non_refundable_credits`: the engine
  computes that cap in float32, so the tax less the capped credits lands
  slightly above zero for some units whose credits exceed their tax, and a
  returns row would count them. The rounding clears the float32 residue that
  credits the engine limits one by one to the tax can leave.
- Name the gaps between the engine quantity and SOI's column. For line 22
  they run both ways: the engine has no excess advance premium tax credit
  repayment (A05780, $7.57B in TY2023, 0.36% of A06500), which SOI's line 18
  includes, and its nonrefundable credits leave out the general business,
  prior-year minimum tax, adoption and mortgage interest credits, which SOI's
  line 21 includes (at most $12.90B in TY2023, 0.61% of A06500: A07100 less
  the seven credits Historic Table 2 itemizes). The engine's `income_tax` also subtracts the refundable credits
  and adds the net investment income tax, so it matches no Historic Table 2
  income tax column. The out-of-sample benchmark `soi_income_tax_net`
  (`us/soi_baseline_levels.json`) compares it with Publication 1304 Table
  3.3's total income tax less refundable credits instead.
- Facts with **generic measure ids** (`amount`, `return_count` — the W-2
  item tables) route by layout in `_soi_layout_variable_override`, which
  runs before the unmapped early-return precisely so layout-only ids can
  bind. Keep override patterns narrow (exact groupby dimension + value
  frozensets) so no unintended fact matches.
- Universe restrictions (e.g. itemized-only) derive from the record set via
  `_soi_return_universe_from_record_set_id`; check the auto-stamp is right
  for the new record set.
- An unmapped fact adds no target.

### National Schedule 1 deductions

For 2024 the national build requires the IRS Table 1.4 amount for
self-employed pensions on Schedule 1, line 16. The 25% certification
check doesn't cover this row yet, so read its fit in the diagnostics. The
target uses
`irs_soi.ty2023.table_1_4.all.self_employed_pension_contribution_ald`.
An earlier year or an income band cannot replace this total. The compiler
ages it by the ratio of 2024 to 2023 CBO projected adjusted gross income.
This is the default for dollar amounts without a matching CBO series.
The estimate sums `self_employed_pension_contribution_ald` over filers
after the engine applies contribution limits.

The self-employed health insurance amount and return count bind too, from
the same table and tax year. The copies carry the tax records' own
deductions, so enough records hold one. See
[self-employed health premiums](us-self-employed-health.md). The estimate sums
`self_employed_health_insurance_ald` over filers, and the count takes filers
with a positive deduction. The 25% check doesn't cover this amount either.

For 2024, the traditional IRA amount will bind when the feed carries the 2023
`ira_deduction_amount` of Table 1.4 for all returns. It will sum
`traditional_ira_deduction` over filers. A return count waits until a build
shows how well the survey rows' joint IRA and workplace-plan draw fits.
[Chronicle #504](https://github.com/PolicyEngine/chronicle/issues/504)
requests both IRA rows and the national pension return count.
District rows supply none of these targets.

### National education credits

The 2024 build uses only the all-returns rows in
`irs_soi.ty2023.historic_table_2.us`. It skips income bands, states and
districts. The exclusion receipt lists any missing totals under
`missing_education_credit_totals`. The build continues with the rows it has.

| Historic Table 2 measure | 2023 total | What each filer contributes |
|---|---:|---|
| `nonrefundable_education_credit_amount` | $7,517,401,000 | `education_tax_credits` used against tax |
| `nonrefundable_education_credit_returns` | 7,188,150 | One if the amount used is positive |
| `refundable_education_credit_amount` | $5,030,108,000 | `refundable_american_opportunity_credit` |
| `refundable_education_credit_returns` | 5,788,640 | One if the refundable amount is positive |

The engine limits the nonrefundable American Opportunity credit to tax left
after earlier credits. It then limits the Lifetime Learning credit to the
balance. The target also caps their sum at `income_tax_before_credits` on
each return, as the baseline check does. The target applies no tax cap to
the refundable amount. Each row has its own loss budget. A return can count
in both rows, so the counts are never added.

The dollar targets grow with CBO projected adjusted gross income from 2023
to 2024 even though the credits are not indexed. Both counts stay at their
2023 levels. Publication 1304 Table 3.3 gives slightly higher totals because
it uses another tabulation, so the build never mixes the two tables.

### National itemized deductions by income

For 2024, the national targets include AGI bands for medical expenses,
charity, real estate taxes, and limited state and local taxes. Each has
an amount and a count of returns. For total itemized deductions, only
return counts bind by income band. National and state dollar totals
still bind. Table 1.2 supplies the national dollar total. It includes
gambling losses and other miscellaneous deductions that the data lacks.
Dollar bands would push other deductions up to fill that gap. The
materializer applies both the filer and itemizer masks. A filer who
itemizes can contribute below the state AGI floor.

The build takes the 2023 charity shares from
`irs_soi.ty2023.table_2_1.itemized_charitable_by_agi`. It groups the
22 classes for both `charitable_amount` and `charitable_returns`.
The first class crosses the $1 cut in Historic Table 2. The first two
classes therefore form one band below $10,000. The next cuts match
Historic Table 2 at $25,000, $50,000, $75,000, $100,000, $200,000,
$500,000 and $1 million. Four classes form the band from $1 million to
under $10 million. The last class stands alone. It accounts for
$49,940,901,000 of deductions and 25,658 returns.

The classes must cover the full AGI range once. The compiler checks both
sums against their own Table 2.1 `itemized_all_returns` rows. A gap,
overlap, missing control or difference over 0.5% leaves both charity
distributions out. Only a feed without Table 2.1 classes uses Historic
Table 2 for charity shares. All other measures keep their Historic
Table 2 bands and checks against that table's US totals.

Each band takes its share of the national target after aging. The
denominator includes every published band, even a skipped one. This
absorbs rounding differences. Table 2.1 supplies the number of itemizers
and the charity, real estate and limited state and local tax totals.
Historic Table 2 supplies the medical totals. An amount passes at 2% of
the published national amount. A count can bind only where the amount
passes. For total itemized deductions only the counts bind by band.
The medical exclusions still apply from $500,000 up. Each total shares
one loss budget and any multiplier with its bands.

The national release records the source, member rows, shares, targets
and reasons for skipping bands or using the fallback in
`fiscal_target_exclusion_receipt.national_itemized_agi_bands` in
`us_source_coverage.json`. For the $10 million deduction row,
`top_charity_support` reports how many contributing household records
have positive final weight. It also reports their effective count,
`sum(w) ** 2 / sum(w ** 2)`. The calculation uses weights alone. These
counts are diagnostic and set no release threshold.

### Cash and noncash gifts

Eight Table 2.1 comparisons have the `scored_only` role and zero loss
weight. They cover all itemizers and those with AGI of at least
$10 million. The engine sums `charitable_cash_donations` and
`charitable_non_cash_donations` separately within each filing tax unit
that itemizes. A positive sum counts once for that type of gift. The
dollar comparisons age with projected AGI. Counts stay at source.

These inputs measure the year's gifts before percentage limits and before
carryovers. Cash and noncash gifts plus carryovers exceeded the deduction
by 30% in 2023. Never add these rows to compare with the deduction.

The build leaves out a row that is missing, repeated, faulty or covered by
a reviewed exclusion, and `national_gift_comparisons` in the exclusion
receipt says why. The zero-support check below covers the rest. So does the
count of rows past the loss cap.

### JCT comparisons

The national release measures all eleven tax expenditure reforms.
Four rows have the `scored_only` role and zero loss weight. JCT includes
account growth for self-employed pensions and traditional IRAs. Its child
care figure includes the employer exclusion. Taxpayers deducted $6.3 billion
in all for health savings accounts on 2023 returns (SOI Table 1.4). Repealing
a deduction can't raise more tax than the amount deducted, and JCT's figure
for fiscal 2024 is $12.2 billion. So JCT's line counts more than this reform
removes. The IRA reform removes
`traditional_ira_deduction` so contributions still enter the saver's
credit. Each comparison keeps the estimate, JCT figure and scope note
in the calibration diagnostics.

The zero-support check covers scored-only rows and income bands. A
positive target with zero estimates before and after calibration can
signal a missing input and stops release. The fit reports show the share
within 10% and counts of closer estimates separately for training rows
and rows with zero weight.

The separate `soi_cdcc` check compares the child care credit used against
tax with Table 3.3. It has no calibration weight.

### State AGI bands bind as shares of the state total (microcosm#940)

A state's total return count and AGI leave its top tail free, and the top
tail is what progressive state rate schedules tax: #940 measured Build P's
ACS-local release within 0.12% of Colorado's SOI returns and AGI while
holding 24% of Colorado's SOI AGI above $1M. IRS SOI Historic Table 2
publishes each state's returns and AGI in ten AGI classes, including
$500k–$1M and $1M+ separately. `_soi_reference_from_fact` rescues those
bands from the cross-period refusal. Since microcosm#1760 they are the
members of a declared partition of the state total,
`historic_table_2_state_agi_bands` in `us/cross_grain_declarations.json`,
which the one call over the SOI levels runs (`_state_agi_band_partitions`;
[US target nesting](us-target-nesting.md), "Rows 1 to 3 in the one call"):

- **Which rows.** `return_count` and `adjusted_gross_income` from the
  per-state HT2 AGI record sets (`irs_soi.<ty>.historic_table_2.state_agi.<st>`),
  all filing statuses, bands from
  `US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND` ($100,000) up. SOI counts and
  amounts use `files_return_for_aca_ptc` (microcosm#1644). This includes
  units that file only to claim a positive ACA premium tax credit. Taking
  up coverage with a zero credit does not by itself count as filing.
  The read-only tools `score_us_fiscal_targets.py`,
  `score_us_release_head_to_head.py` and `audit_us_ctc_line19_proxies.py`
  default to `--soi-population filers`, which requires the voluntary filing
  flag and the ACA take-up flag. For filer scoring only, these tools require
  all four ACA price-response inputs or none for the scoring year.
  With none, the engine uses the stored take-up flag. An unreadable input
  in a legacy flat H5 still prevents filer scoring. With
  `--soi-population all-tax-units`, the tools include nonfilers in SOI
  counts and amounts and skip these checks. This also applies when
  `score_us_fiscal_targets.py` reads a file with `--legacy-pe-flat-h5`.
  Reports record the choice. Head-to-head scoring applies it to both
  artifacts. Release builds always use filers.
  The state floor and the national size-of-AGI floor
  (microcosm#958) stay in place until we measure a build with the filer mask.
  The HT2 `us` rows stay outside this state rule. By default only the
  all-returns totals from the previous year's Table 1.1 bind nationally.
  With `--national-agi-class-targets`, return counts and AGI also bind
  from $100,000 up for all filing statuses combined. The compiler uses the
  latest complete tax year through the build year for both measures. A gap
  or suppressed value sends both back to an earlier year. The compiler
  rejects overlaps and conflicting AGI bounds in a year it examines.
  Once it finds a complete year, it stops checking older classes.
  Each class takes its share of the bound national total and its period.
  The denominator includes lower classes and returns without income, and
  excludes published subtotals. Counts stay fixed and AGI ages with its
  parent. The itemized measures above use their own US bands.

  Run `python tools/report_us_national_agi_classes.py FILE.h5 --facts FACTS
  --out report.json` to compare a finished release with the aged targets
  at its stored weights. Use `--batch-size` to limit households per batch.
  The signed miss is 100 times (estimate minus target) divided by target.
  Only positive-weight filing units count toward the 100-record threshold.
  The report pools the five national classes starting at $1 million for
  comparison with the open-ended state class. These comparisons use
  published targets only and list any missing states in place of a partial sum.

  Release coverage requires a national IRS AGI total for all returns.
  Enabling the classes adds all eight national bands for both measures.
  For wages, business income, partnership and S-corporation income, capital
  gains, dividends, pensions and Social Security, each measure needs its own
  national IRS total and one IRS total per state including DC. For taxable
  interest the release checks counts and amounts in each of ten national
  classes and in each state's total. A missing state is named in the failure.
- **The value.** `control x band / partition`. The partition is the sum of
  the state's published bands of the same vintage, measure and record set
  over the whole AGI line, negative AGI under $1 included; HT2 publishes
  amounts that add exactly and counts rounded to tens. The control is the
  state's HT2 all-returns total
  (`irs_soi.<ty>.historic_table_2.state_broad.<st>.all.<measure>`) as the
  registry binds it: the row latest-vintage selection kept and the
  exclusions let through, after it took its national control in the same
  call. It is read from the compiled registry, not from the facts. A band's
  share of the total it calibrates beside is therefore the share it
  records. A state whose total is excluded has no control and binds
  no bands of that measure; two bound totals for one state and measure
  raise. Congressional-district `<st>_total` rows never anchor a state.
- **Periods.** A band takes its state total's period keys
  (`target_nesting.members_take_parent_periods`), so the value lands at the
  control's period and ages with the state total: AGI on the CBO AGI series,
  counts never. The bands therefore
  stay the same share of the state total they bind beside, at every stage.
  The control may be older than the bands (TY2023 bands on the TY2022 state
  total): the newest published shares scale onto the level the state total
  binds at, rather than binding a second, differently aged level.
- **One vintage.** State bands are the one family selected by vintage, not
  per row. Every eligible vintage (not after the build period) of a binding
  band stays a candidate through latest-vintage selection, and
  `_with_one_state_agi_band_vintage` then keeps, per state and measure, the
  newest vintage whose published partition is complete. The TY2022 package's summed `500k_plus` row never binds beside
  TY2023's split rows, and a gapped newest vintage falls back to the last
  complete one. The choice is made inside selection, so the exclusion vintage
  guard and the exclusion receipt see only the band ids that can bind.
- **Malformed partitions.** In a vintage that is examined, overlapping
  bands, a NaN bound, a value that is infinite, NaN or does not parse, or one
  source record id with two different rows raise; an identical re-emission of a sub-floor band counts once. A
  binding band's own fact is a target fact: like every other family, the
  compile refuses two facts for one source record id, identical or not.
  Vintages older than the one chosen are not examined.
- **The floor holds at every period.** A state band below $100k, or for a
  single filing status, is refused even in its own tax year, so a same-year
  vintage can never bind raw sub-floor levels.
- **Receipts.** Every band carries the operator's keys: `cross_grain_parent`
  (its state total), `cross_grain_control`
  (`historic_table_2_state_agi_bands#<n>`), `cross_grain_factor` and
  `cross_grain_value_before`. It also carries its factor as
  `uprating_factor`, and the index keys of its state total. Where the state
  total took a national control, those are the control's
  (`national_control_<measure>` and its record id); otherwise the index is
  the partition and the record id is the state total's. The key
  `state_agi_band_share` went in microcosm#1760: a band's share is its value
  over its parent's.
- **Release gate.** `US_FISCAL_TARGET_COVERAGE_REQUIREMENTS` carries one
  requirement per state and measure,
  `irs_state_agi_top_tail_<st>_<measure>` (102 in all), each matching that
  state's `[$1M, inf)` row by `state_fips` and both AGI bounds. A feed
  without the split bands, or a state whose partition or bound total is
  missing for either measure, fails the release and names the state, rather
  than shipping without the constraint; a second row for another state
  cannot stand in. Together the two rows pin each state's AGI above $1M.
- **Period contract.** Without aging, a band rebased onto an older state
  total holds that total's period's dollars; `find_period_contract_violations`
  reads `uprating_to_period` for rebased rows, the same period target aging
  ages them from.
- **Agreement with Table 1.1.** On the pinned feed the states' $500k–$1M and
  $1M+ rows sum to 98–99% of Table 1.1's TY2023 classes aged the same way;
  Table 1.1 also counts returns filed from other areas and Puerto Rico
  (`test_pinned_feed_state_top_tail_agrees_with_table_1_1`).
- **Support.** The rows can bind only where the pool has records in the
  band. `experiments/940-state-agi-bands/` measures pre-calibration support
  per state and band on the #982 fix's offline outputs.

### Federal Student Aid's portfolio binds the student loan balances (microcosm#1074)

Federal Student Aid publishes its federal student loan portfolio quarterly.
Chronicle stores each table as published (PolicyEngine/chronicle#310); the
alignment across tables is Microcosm's, in
`us_runtime/fsa_student_loan_targets.py`. The targets bind the person columns
the SCF education-debt stage writes (microcosm#1073):
`federal_student_loan_balance` (own loans) and
`federal_parent_plus_loan_balance`. A person's federal balance is the sum, and a
borrower is a person whose federal balance is positive.

- **Which rows.** The borrower-based tables: by location (the 50 states and DC,
  balance and borrowers), by age (five bands on the person's age) and by debt
  size (nine bands on the person's federal balance, lower edge inclusive):
  130 targets, 65 on balances and 65 on borrower counts. Each fact's
  disposition, bound or not, is in `fsa_student_loan_target_receipt` and in a
  release's `us_source_coverage.json` (`fsa_student_loan_target_receipt`).
- **Diagnostic only.** Repayment plans: the SCF records only an income-driven
  yes/no, the build has no plan column, and FSA counts plan recipients loan by
  loan. The portfolio summary: recipient totals by loan program, which the
  balances do not record. The loan-type table's dollar rows, Parent PLUS
  included (below). Loan-type recipient counts: loan-level, so a person with
  two loan types counts twice. Stafford (Combined): a subtotal.
- **Parent PLUS.** Under
  [34 CFR 685.220(f)](https://www.law.cornell.edu/cfr/text/34/685.220), the
  Secretary pays off each loan that a Direct Consolidation Loan consolidates.
  FSA's notes don't say where a consolidated Parent PLUS loan goes, and the
  stage's draw does not read consolidation status. Since the Parent PLUS loan
  is paid off, FSA likely files the new loan under "Consolidation"; if so, its
  Parent PLUS row ($117.9B, 6.8% of the loan-type dollar rows) is a lower
  bound on the stage's `federal_parent_plus_loan_balance`, which holds the
  balances the stage classifies as Parent PLUS, consolidated or not. That is
  an inference, not FSA's statement. Every other family pins the total, so a
  target on either side of FSA's split (Parent PLUS, or every other loan type)
  would still constrain the split. Both rows stay diagnostic, and the receipt
  compares the host's Parent PLUS share with FSA's.
- **The reference date.** The latest quarter every bound table publishes, FY2026
  Q2 (31 March 2026) in the chronicle#347 packages: the location workbook
  publishes only that date, so the age and debt-size tables bind at it too
  (the loan-type table's rows at it stay in the receipt), and every family
  describes one portfolio on one day. The facts are stocks the build carries
  as they stand at that date, unaged at the 2024 build period
  (`period_alignment = stock_at_source_reference_date`, factor policy 5 in
  `target_aging`): no income-growth series describes a loan stock, and the
  analysis reads the columns in 2026.
- **Age at the reference date.** The materializer groups the stored, unaged
  `age` into FSA's March 2026 bands. The stage's draw and the student-debt
  analysis's age table read the same column with no shift, so a shift in the
  materializer alone would set calibration and the analysis apart. Between
  March 2024 and March 2026, FSA's largest change in a band's share, at ages
  25 to 34, is about 1.4 points for borrowers and 2.6 for balances. A person
  with no numeric age counts in the youngest band (`FSA_MISSING_AGE`), so the
  age bands still partition every borrower.
- **Not Reported, Puerto Rico and Other.** The location table has no total row.
  Its "Not Reported" row ($52.2B, 1.95M borrowers) has no state; FSA says it
  includes FFEL and Perkins loans whose commercial lenders need not report an
  address. It is allocated to every
  reported location in proportion to that location's reported balance (or
  borrowers, for the count). Puerto Rico and "Other" (an address outside the
  listed states and territories) are outside the host universe, the 50 states
  and DC the CPS samples, and leave with their share. The 51 allocated state
  levels sum to the **in-scope control**: $1,679.1B and 44.31M borrowers at the
  chronicle#347 packages, against $1,696.3B and 44.76M in the table.
- **One control.** FSA's tables disagree slightly: the borrower tables total
  $1,696.3B, and the loan-type table's dollar rows $1,723.8B (only its counts
  measure recipients). The age and debt-size bands bind as their table's share
  of the in-scope control, `control x row / partition`, the state AGI band
  pattern. A table's own "not reported" age row is in no partition, which
  allocates it across the reported bands. So the state, age and debt-size
  families each sum to the same total.
- **Reviewed rows.** The plan refuses a location, age or debt-size table whose
  rows at the reference quarter differ from the set FSA publishes, a missing,
  new or repeated row included (`_require_reviewed_rows`), since each row sets
  a share or the control.
- **Opt-in.** `compile_us_fiscal_target_registry(student_loan_targets=True)`
  binds the facts; the release tool sets it with `--scf-education-debt`, the
  only builds that carry the columns. The tool refuses a
  `--scf-education-debt` build on a feed with no `ed_fsa` facts, before the
  compile, since it would bind no FSA target
  (`_check_us_feed_carries_fsa_facts`). The release materializes the rows from
  the stored person columns (`fsa_student_loan_household_values`), because the
  pinned policyengine-us does not define them yet. The release's
  restated-filter guard accepts the age and balance bands only on that
  materializer. While the stage is opt-in the family stays off the one-surface
  target-parity contract (`_without_opt_in_student_loan_targets`).
- **The release's own fit table.** A `--scf-education-debt` build writes the
  stage's fit table (`us_scf_education_debt_fit_table`) twice in its release
  directory: at the staged frame's pre-calibration weights
  (`us_scf_education_debt_fit.json`), and at the weights it ships, on the
  frame it exports, before any post-export scoring or terminal gate
  (`us_scf_education_debt_calibrated_fit.json`). The second reports the share
  of households with debt, by age, race and income quintile, at the weights
  the release ships. The release manifest lists both as `diagnostics`
  artifacts (`us_scf_education_debt_fit` and
  `us_scf_education_debt_calibrated_fit`), so `microcosm-publish-release-build`
  publishes them into the build's folder, `releases/<release>/<build>/`,
  without `--extra-file`. A build without the flag writes neither and lists
  neither.
- **Known limits, measured.** The receipt
  (`experiments/1074-fsa-calibration-receipts.md`) refits the published
  default with and without the family. The stage gives balances to reference
  persons, spouses and co-resident adult children (a loan for a child's
  education is the adult child's own unless only a parent could have borrowed
  it), and Parent PLUS to the reference person. The SCF asks about the loans
  of its primary economic unit, so the stage misses a financially independent
  adult in someone else's household unless the family reports the loan as one
  for a child's education; an adult who lives alone is the household's
  reference person and draws. The host holds about half of FSA's borrowers
  ($858.4B and 21.10M at the published weights, against $1,679.1B and
  44.31M), and these receipts don't separate the causes of that shortfall.
  Calibration closes it by reweighting, so the share of households with debt
  about doubles: from 16.4% to 33.9% when the 130 targets bind with no
  penalty, 32.4% with the record concentration penalty and 28.0% with the
  chi-square one, against 18.2% of SCF families (receipt run
  `20261106T142002Z-8a9d335a7`). Routing child loans to adult children moved
  balances between people in the same households, not into new ones, so it
  did not shrink that doubling; it did give the host young borrowers (1,262
  borrower records under 25). The Parent PLUS share is diagnostic: 10.7% of
  the host's balance at the published weights and 10.2% after the unpenalized
  fit, against FSA's 6.8%, a likely lower bound (above).
- **The pin.** microcosm#1506 moved the US pin to Chronicle `41b2fb2b`
  (40,642 rows, sha256 `1d45a89c…`), which carries the six `packages/ed_fsa`
  packages. Their (record set, period) pairs are in
  `us/chronicle_feed_scope.json` (build year 2026), and the two parity
  resources declare the FSA families reviewed exclusions that bind only with
  `--scf-education-debt`. The fixture
  `tests/fixtures/us_fsa_portfolio_chronicle_347_facts.jsonl.gz` holds 244 of
  the 461 FSA rows of the feed microcosm#1506 pins (Chronicle `41b2fb2b`),
  byte for byte, stamped `chronicle.consumer_fact.v3` like every row of that
  feed. chronicle#347's own export at its merge commit (`acbedb5`) differs from
  them only in its `chronicle.consumer_fact.v4` stamp. Refresh the fixture if
  a later pin restates the facts.

### ACS S1501 state attainment cells bind on an auxiliary column (microcosm#297)

ACS population margins are raw survey quantities, so the doctrine above
admits them. The compiler still admits `census_acs` only at
congressional-district geography, with one exception:
`_acs_attainment_reference_from_fact` binds the ACS 1-year S1501 state
attainment record sets
(`census_acs.acs1_<year>.s1501.state_attainment_25_plus.<st>`, Chronicle
package `census/acs_s1501_state_2024`).

- **Which rows.** The population-25-and-over detail rows, one per state and
  class, for the 50 states and DC. The universe totals stay unbound, because
  Census PEP binds population by state and age. The 18-to-24 universe stays
  unbound too: the ACS counts dormitory residents in the state of their
  college, and the CPS counts them in their parents' household. Puerto Rico
  is outside the model. A row whose state, record kind, category, age band or
  measure is not the reviewed one raises: the geography's state must be the
  record set's, a row without an attainment constraint must be an explicit
  total (`table_record_kind` `total`, group-by value `all`), and the
  25-and-over universe binds only the seven single classes, not the 18-to-24
  universe's merged ones. A row whose group-by value and attainment
  constraint name different classes raises too. Each cell binds one vintage,
  the latest not after the build period, keyed on the class the binder checks
  (the constraint's).
- **The column.** Each row counts persons in its age band whose auxiliary
  `cps_educational_attainment` class is the row's
  (`microcosm.build.us_runtime.educational_attainment`; family
  `census_educational_attainment`, materializer `population_attainment`).
  The fiscal-refresh build writes the column with
  `--cps-educational-attainment`. A frame without it refuses to materialize
  the rows.
- **Levels.** The rows bind as levels. ACS 1-year weights are controlled to
  the Census population estimates, so their 25-and-over totals sit close to
  the PEP totals the release already binds. The receipt measures the gap per
  state (`experiments/297-cps-educational-attainment-receipt.md`). If it
  grows, rebase the rows onto the bound state population, as the AGI bands
  are.
- **Class differences.** The CPS and the ACS split some college from
  associate's degrees differently: on the published default the release
  has fewer people with some college and more with an associate's degree
  than S1501 in almost every state, and their sum is off by less than the
  some-college cell alone. Binding the two cells separately would move weight
  to settle a definition. The
  `less_than_9th_grade` cells are also thin in small states. The receipt
  measures both. The compiler binds the seven published classes separately
  today. Whether to merge either pair (the two classes below a diploma, or
  some college with associate's) is still open. Settle it, and record it here,
  before the first build that uses these targets.
- **Opt-in.** Only a build with `--cps-educational-attainment` compiles the
  rows (`compile_us_fiscal_target_registry(attainment_targets=True)`), as only
  a `--scf-education-debt` build compiles the FSA portfolio, whatever the base
  carries. A build without the flag skips every S1501 fact before building
  references, in the compile and the exclusion receipt alike, so a malformed
  S1501 row can stop only a build that opts in. Such a compile binds all 357
  reviewed cells, or none only when the feed carries no 25-and-over state
  S1501 record set (`require_complete_us_s1501_attainment_cells`, which takes
  the facts). The family stays off the one-surface target-parity contract,
  like FSA's.
- **Feed.** The [pinned feed](us-chronicle-feed-repin.md) carries the S1501
  totals and detail rows for people aged 25 and over in the 50 states and DC.
  The parity manifest keeps `census_acs.acs1_2024` as an `off_by_default`
  reviewed exclusion.

## 4. Keep the exclusion register honest

`US_FISCAL_TARGET_SUPPORT_EXCLUSIONS` is keyed by `source_record_id` and its
reasons are read by humans deciding what to trust. When support reality
changes (a source stage lands, carriers appear), update the reason in the
same PR — a stale "no support exists" claim over real-but-thin support is a
data-integrity bug of its own.

An entry excludes one vintage. Latest-vintage selection would hand its key
to any other vintage of the same cell the feed carries, so the compile
refuses such a fallback (microcosm#956). When a feed adds a vintage of an
excluded cell, decide which of two things it is. If the reason holds at
every vintage, as #564's concept mismatch does, add the key to
`US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS`. If the other vintage
should calibrate, add its id to `US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES`
with a reason. `us_source_coverage.json`'s `fiscal_target_exclusion_receipt`
lists the ids each rule dropped or allowed in a release.

A fact whose package reads the wrong IRS column for its measure id is a
different defect: every fact read from that column is wrong, at every
geography and vintage, while the same measure read from the right column is
fine. `US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS` is keyed by (measure id,
`layout.source_column_id`) for these, so a package corrected to read the
right column passes untouched; its receipt rule is
`source_column_concept_exclusion` (microcosm#1038). Check the column against
the IRS documentation guide before adding an entry, and list a column there
only when it carries another concept. A column that is a component or a
superset of the measure's concept (the district file's line 8a mortgage
interest under `interest_paid_deduction_*`, its line 7 capital gains) needs a
share-or-drop decision instead.

## 5. Add a reform-coverage probe

Probes are **generated data**: author them in
`tools/build_us_release_input_coverage_manifest.py` and regenerate the
manifest with that tool — never hand-edit the JSON (a byte-sync test
enforces this). Probe discipline:

- **Measure the effect first** on the certified artifact; set
  `min_abs_effect` well under it (~25%). Never guess floors.
- **Probe the law year where the channel exists.** Attribution-only columns
  (tips, FLSA overtime premium) are contained in W-2 wages; their only tax
  channel is the OBBBA deductions, so a 2024-law probe measures exactly $0
  and the correct probe runs at 2026 law with a negative expected sign.
- State the measured value, the external anchor, and what a structural zero
  would mean in the `reason`.
- **Declare list edits; never pin a list.** A probe that changes a
  list-valued parameter (an `adds` source list, a deduction list) puts
  `"parameter_changes": {}` and
  `"list_edits": {"<path>": {"period": "2024-01-01.2024-12-31", "remove": ["<item>"]}}`
  (or `"add"` to reactivate an item). The list resolves against the
  installed PolicyEngine-US baseline when the reform is built. Resolution
  fails loudly if a removed item is gone, an added item is already there,
  the baseline changes inside the period, or the period starts on or before
  the list's first breakpoint at the engine's first reform pass (the
  constructor backdates that first value after applying reforms, so the edit
  would leak into earlier years; QBI's income definition starts 2018-01-01). The loader refuses a whole list
  pinned in `parameter_changes`: pinned copies silently revert later engine
  changes. On 2026-09-28 the pinned SNAP source lists re-added TANF after
  PolicyEngine-US 2.2.1 moved it to `unearned_spm_unit`.

## 6. Prove it end to end

Add a discriminating registry test (`test_us_fiscal_targets.py` pattern:
compile `compile_us_fiscal_target_registry` with a synthetic fact carrying
the new id/layout and assert the spec's variable, mode, and metadata — the
test must fail without the wiring). Run the fiscal-targets,
release-input-coverage, ledger-targets, and builder suites, then
`tools/preflight_us_release_gates.py` against the new feed before any
release launch. Log the registry version-hash / spec-count delta in the
release PROGRESS notes.

## 7. Launch pairing

Thin-support dollar targets ship with a matching
`--selection-mass-protection <variable>` on the launch script (the #446
pattern) so the pre-solve selection cannot crush the carriers the new target
needs.

Worked examples of the whole arc: microcosm#451 (anchors → support oracles →
ledger#105 facts → PR #465 wiring/probes), and the exclusion-register
corrections in that PR.
