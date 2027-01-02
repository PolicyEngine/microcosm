# US medical spending by payer, from MEPS

Code: `microcosm.build.us_runtime.meps_medical_spending`. Tools:
`tools/build_us_calculated_health_coverage.py`, which runs PolicyEngine-US, then
`tools/build_us_meps_medical_spending.py`. Results, the holdout and the comparison
with the earlier match: `experiments/us-meps-medical-spending/`.

The stage gives every person in a built US dataset one respondent from the
Medical Expenditure Panel Survey's household component (MEPS-HC) and copies what
each payer paid for that respondent's care in 2024. People are matched on the
coverage PolicyEngine-US calculates for them, so that a person takes the spending of
someone with the coverage they have in the model. That does not tie every dollar to
that coverage: MEPS records payments from programs a respondent did not report having.
The stage writes a companion file keyed by `person_id`. It does not change the dataset,
and no release tool runs it.

## Who reads each output

Checked on 1 January 2027 against policyengine-us `b11f969ac55`.

| Output | Reader in PolicyEngine-US |
|---|---|
| `meps_medicaid_paid_medical_spending` | None. `medicaid_cost_if_enrolled` prices Medicaid by formula from MACPAC averages by state and cost group, so that moving a person between eligibility pathways does not change their cost (policyengine-us #8497). Medicare and employer coverage do change it. |
| `meps_private_paid_medical_spending` | None. |
| `meps_medicare_paid_medical_spending` | None. |
| `meps_other_paid_medical_spending` | None. |
| `meps_medical_spending` (the total) | None. |
| `meps_out_of_pocket_medical_spending` | None under this name. The engine reads out-of-pocket spending from `other_medical_expenses` and `over_the_counter_health_expenses`, which the build already takes from the CPS (`PMED_VAL`, `POTC_VAL`). |

That is why the output is a companion file. The release contract refuses a
stored column the engine does not define unless the reviewed register lists it
(`microcosm.data.stored_inputs`), and no reader justifies an entry yet. The file
serves analysis outside the engine: spending by payer for a group the engine
identifies, such as people who would gain or lose coverage under a reform.

Two things it does not do:

- **It does not feed charts of example families.** Those simulate a household
  from a description, not from a person record, so they need spending by age
  and coverage directly from MEPS.
- **It does not give the cost of covering someone under a reform.** The amounts
  reflect the coverage the model gives each person under 2024 law.

## Donors

The donor file is HC-256, the 2024 full-year consolidated file: 19,140 rows, of
which 18,683 carry a 2024 person weight and stand for 339.8 million people. The
archive and its Stata member are pinned by SHA-256. HC-256 covers the civilian
noninstitutional population, so it leaves out nursing home residents. It
records payments for care received, not premiums, and leaves out
over-the-counter drugs.

- MEPS counts the Children's Health Insurance Program (CHIP) as Medicaid, and so
  does the output.
- "Other" adds TRICARE, the Department of Veterans Affairs, other federal, state
  and local sources, workers' compensation and other sources.
- The total is the sum of the payers. The public file rounds each amount to whole
  dollars, so MEPS's own total differs by up to $3 a person.
- Source: Agency for Healthcare Research and Quality (AHRQ), MEPS HC-256. Its terms
  of use are in [the file's
  documentation](https://meps.ahrq.gov/data_stats/download_data/pufs/h256/h256doc.shtml)
  and on [AHRQ's data use page](https://meps.ahrq.gov/data_stats/data_use.jsp).
- The stage matches respondents by group, on the traits below, to public-use CPS
  records. No step uses names or tries to identify a respondent.

## Predictors

A person and a donor match on coverage, age, disability, SSI and health. The donor's
side is always the value in MEPS's public file, which AHRQ has edited and in part
imputed. The person's side depends on whether PolicyEngine-US calculates the trait:

- **What PolicyEngine-US calculates is taken from PolicyEngine-US.** The match does not
  read the person's own CPS answer about such a program. In the build, those answers
  help set the take-up flags for Medicaid, Medicare, SSI and the Marketplace. CHIP has
  no flag in the December build, so the model enrolls everyone who qualifies.
- **What it takes as given comes from the CPS**, because the model reads the same
  kind of answer.

| Trait | MEPS | Person in the dataset | Source |
|---|---|---|---|
| Medicaid or CHIP in the year | `MCDEV24` | `medicaid_enrolled`, `chip_enrolled`, `basic_health_program_enrolled` or `or_healthier_oregon_eligible` | calculated |
| Medicare in the year | `MCREV24` | `medicare_enrolled` | calculated |
| Private coverage: Marketplace | `PRVEV24` | `person_receives_aca`: a plan held by someone eligible for the premium tax credit. `aca_enrollee_without_premium` adds children beyond the three oldest, who are in the plan but cost nothing extra | calculated |
| Private coverage: Colorado's OmniSalud | `PRVEV24` | `co_omnisalud_eligible` | calculated |
| Private coverage: full-price Marketplace | `PRVEV24` | `MRKUN`, or the calculated enrollment if the build has a take-up flag for it | CPS |
| Private coverage: employer, or bought off the Marketplace | `PRVEV24` | `GRP`, `NONM` | CPS |
| TRICARE, CHAMPVA or VA care, with none of the above | `TRIEV24`, `VAEV24` | `MIL`, `CHAMPVA`, `VACARE` | CPS |
| Another public program, with none of the above | `GVAEV24` | `OTHMT` | CPS |
| SSI, from age 15 | `SSIP24X` | `ssi` above $0 | calculated |
| Age, in 12 bands | `AGELAST` | `A_AGE` | CPS |
| Any of six difficulties, from age 15 | `DF*42` | `PEDIS*` | CPS |
| Fair or poor health | `RTHLTH53`, or an earlier round | `HEA` | CPS |

`tools/build_us_calculated_health_coverage.py` runs the engine on the dataset for its
own year and writes the calculated columns with a receipt. **Use the PolicyEngine-US
version the build was calibrated with**, which the release manifest names: the
weights were fitted to that version's enrollment. The stage refuses a table made for
another dataset or year.

**CPS answers also reach the calculated values in two other ways,** and the match
inherits both:

- PolicyEngine-US 2.145.3 reads some answers about coverage at interview when it
  decides who can get CHIP or the premium tax credit. Its main branch no longer reads
  the Medicaid and CHIP answers there.
- The build marks people under 65 who report SSI as meeting SSI's disability criteria
  (`meets_ssi_disability_criteria`), which the SSI rules read. It does so on the
  person's own CPS row, not on a copy with incomes from tax records.

The CPS values come from the pinned Census ASEC files by exact `PERIDNUM`, and
the join checks household, person, line number and age. The release itself lacks
health status and calendar-year employer, direct-purchase, VA and other public
coverage. A person with none of the coverage listed is in the no-coverage class. In
MEPS that class is exactly the people whom the survey's own flag calls uninsured all
year (`UNINS24`).

- The Basic Health Program (New York's Essential Plan, MinnesotaCare) and Healthier
  Oregon count as Medicaid. This is an approximation: MEPS does the same with other
  public managed care, but only where the member pays nothing, and some MinnesotaCare
  members have owed a premium again since July 2024.
- The model has no take-up flag for OmniSalud or Healthier Oregon, so everyone eligible
  counts as covered.
- A child born after the calendar year has no CPS answer for that year and takes
  coverage at interview for the CPS items.
- Among people with none of private coverage, Medicare or Medicaid, military
  coverage comes before other public programs: someone with both is in the
  TRICARE, CHAMPVA or VA class.
- Under 19, Medicare does not define a class: 24 MEPS children report it.
  Alone it counts as Medicaid; beside any other coverage it is ignored.
- The CPS asks about difficulties only from age 15, so MEPS's answers for younger
  children are not used. SSI counts from 15 too: MEPS has 42 younger respondents with
  SSI, spread over three age bands.
- Region and income relative to poverty are shared too, and are left out. The
  stage has not been tested on spending by income or region.
- Reported out-of-pocket spending is left out on purpose. It would help only if
  CPS and MEPS reports rank people alike, which neither survey can show. In the
  holdout it improves the score for total spending from 0.978 to 0.889 if they
  agree perfectly and to 0.954 if their ranks correlate at 0.7 (on a normal
  scale), and worsens it to 1.012 at 0.4.

## Draw

A person draws from the donors in the same cell, in proportion to MEPS weights.
The draw is keyed on `(source_year, PERIDNUM)`, so row order does not matter and
copies of one CPS respondent agree when their traits do. In the December build 30% of
CPS respondents have more than one row, with different incomes. The model can give the
copies different coverage, and then they draw from different cells.

Cells with fewer than 20 donors are handled in two passes:

1. **Small cells pool with each other**, first across age bands, then across
   disability and SSI, then across health. The full cells beside them stay out,
   because small cells hold mostly sick people whose spending a larger healthy
   group would dilute.
2. **Anyone still short of 20 donors falls back to the full cells**, which are
   healthier on average, loosening the same traits in the same order. The last
   step takes everyone with the same coverage, whatever their age.

Coverage never gives way. In the release, 92.7% of people match on every trait,
5.7% draw from pooled small cells and 1.6% fall back to full cells.

Matching MEPS to itself shows what this costs. The first pass keeps each payer's
total for the people it serves, so the whole difference comes from the fallback:
total spending comes back 0.5% low and Medicaid 0.2% high. Both passes also move
spending between ages. Totals by age group come back within 3% below age 85 and
10% low above it, and single payers move more: at 85 and over, Medicaid comes back
at 62% of its MEPS total and private insurance at 78%.
`meps_medical_spending_tables.md` has every payer by age.

The other-public-program class is one of the smallest, with 83 donors, and few of
them are children. Its children always reach the last step, where most donors are
adults, so **do not use its amounts by age.**

## Holdout

Five folds hold out a fifth of MEPS's 264 sampling units at a time. The cells
built on the rest predict the held-out respondents. Values are predicted over
actual spending. Standard errors follow the survey's strata and sampling units and
take the predictions as given, so they leave out uncertainty in the cells
themselves.

| | Coverage, age, sex | Coverage, age, disability, SSI | + health (the stage) | Forest |
|---|---:|---:|---:|---:|
| Out of pocket | 1.00 (0.03) | 0.99 (0.03) | 0.99 (0.03) | 1.00 (0.03) |
| Private insurance | 1.00 (0.04) | 0.99 (0.04) | 0.99 (0.04) | 0.99 (0.05) |
| Medicare | 1.00 (0.03) | 1.00 (0.03) | 1.00 (0.03) | 1.00 (0.03) |
| Medicaid and CHIP | 0.99 (0.11) | 0.99 (0.11) | 0.98 (0.10) | 1.01 (0.11) |
| Other payers | 0.98 (0.08) | 1.00 (0.08) | 0.98 (0.08) | 1.05 (0.11) |
| Total | 1.00 (0.03) | 0.99 (0.02) | 0.99 (0.02) | 1.00 (0.03) |
| Total, fair or poor health | 0.50 (0.03) | 0.58 (0.03) | 0.98 (0.05) | 0.97 (0.06) |
| Total, disabled | 0.64 (0.03) | 0.99 (0.04) | 0.98 (0.04) | 1.01 (0.05) |
| Total, SSI | 0.72 (0.07) | 0.92 (0.08) | 0.94 (0.08) | 1.01 (0.11) |
| Total, 85 and over | 0.90 (0.08) | 0.91 (0.08) | 0.87 (0.08) | 0.94 (0.09) |
| Total, no coverage | 0.99 (0.11) | 0.99 (0.11) | 0.98 (0.11) | 1.02 (0.13) |
| Total, TRICARE, CHAMPVA or VA | 0.91 (0.16) | 1.03 (0.17) | 0.91 (0.15) | 1.02 (0.18) |
| Total, other public program | 1.07 (0.34)* | 0.74 (0.24)* | 0.66 (0.21)* | 0.93 (0.22) |
| Medicaid, enrolled under 19 | 0.97 (0.28) | 0.96 (0.27) | 0.96 (0.27) | 0.96 (0.29) |
| Score for total spending (lower is better) | 1 | 0.987 (0.003) | 0.978 (0.004) | 1.120 (0.009) |

\* The standard error is 30% to 50% of the value; see "Least sample and
precision".

The score is the continuous ranked probability score relative to the first
column. The forest also predicts within coverage. It gets averages right, but it
usually gives a person far fewer donors (a median of 31, against 354 for the stage),
and its score is worse. The chosen cells beat coverage, age and sex by only 2% on
that score: **use the output for groups, not for individuals.**

The holdout stays inside MEPS, so it cannot show whether the calculated coverage or
the CPS answers mean the same as the MEPS answers. MEPS asks whether someone had
coverage at any time in 2024; the model gives one status for the year. The two sides
disagree on how many people have several of them,
and each difference moves the imputed totals. The table counts millions of people
by matching class, which is not each survey's own coverage count: the rules under
"Predictors" decide the class. The two small groups under "Private" change little: 0.08 of
their 0.21 million people have other private coverage too, and counting both groups raises
total spending by $0.4 billion.

| | MEPS | Release, CPS answers | Release, calculated |
|---|---:|---:|---:|
| All | 339.8 | 343.1 | 343.1 |
| Medicaid or CHIP | 78.2 | 68.3 | 78.8 |
| Medicare | 69.7 | 64.8 | 58.3 |
| Private | 213.8 | 210.1 | 206.2 |
| of which children on a Marketplace plan at no extra premium | – | – | 0.165 |
| of which Colorado's OmniSalud | – | – | 0.041 |
| TRICARE, CHAMPVA or VA | 4.2 | 6.8 | 5.8 |
| Other public program | 1.3 | 0.7 | 0.2 |
| No coverage | 22.0 | 27.8 | 39.7 |
| Fair or poor health | 37.4 | 40.5 | 40.5 |
| Disabled, 15 and over | 46.5 | 39.5 | 39.5 |
| SSI | 6.6 | 8.2 | 7.8 |

**The release has too many people with no coverage: 39.7 million, against 22.0 million
in MEPS.** They draw the low spending of people uninsured all year. By the CPS answers
the earlier match used, 17.0 million of them have Medicaid or CHIP: in the year or, for a
child born after it, at interview. The answer about coverage at interview also keeps
people from CHIP and from the premium tax credit in policyengine-us 2.145.3. Main has not
read it there since 2 January 2027 (policyengine-us#15445, policyengine-us#15462).

The number of people with Medicaid or CHIP is close to MEPS's, but many are not the
people who report it. Of the 68.0 million with it by those CPS answers, 44.4 million have
it in the model. And 20 million have it beside private coverage, against 14 million in
MEPS and 7 million by the CPS answers.

## Imputed totals against published totals

Dataset build `populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z`, coverage
calculated with policyengine-us 2.145.3, microcosm `b04eb02a6f80`, run 2 January 2027
(UTC). Billions of dollars, 2024.

| | MEPS | MEPS matched to itself | Imputed, mean | Imputed, drawn | Accounts in MEPS scope | Accounts as published | Drawn / in scope | Drawn / published |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Out of pocket | 379.6 | 378.8 | 366.6 | 370.9 | 366.8 | 556.0 | 1.01 | 0.67 |
| Private insurance | 1,216.3 | 1,202.9 | 1,150.6 | 1,121.9 | 1,327.6 | 1,457.0 | 0.85 | 0.77 |
| Medicare | 740.4 | 740.0 | 604.2 | 618.0 | 835.3 | 1,053.2 | 0.74 | 0.59 |
| Medicaid and CHIP | 363.4 | 364.0 | 390.1 | 393.8 | 498.4 | 879.3 | 0.79 | 0.45 |
| Other payers | 136.4 | 135.5 | 132.6 | 134.5 | 228.6 | 596.1 | 0.59 | 0.23 |
| Total | 2,836.1 | 2,821.4 | 2,644.1 | 2,639.1 | 3,256.8 | 4,541.7 | 0.81 | 0.58 |

Reading across separates four steps:

- **MEPS to MEPS matched to itself** is the cost of falling back to full cells,
  described under "Draw".
- **That to the imputed mean** is the difference between the two populations, shown
  above: MEPS's as its respondents describe it, the release's as the model covers it.
- **Mean to drawn** is chance from drawing one donor per person. Over 100 seeds
  each payer's draws average within $2.2 billion of the mean. Their standard
  deviation is $25 billion for the total, $16 billion for private insurance and
  $14 billion for Medicaid (`seeds.json`). The draw shown is the default seed, 0.
- **MEPS to the accounts in its scope** is the survey's shortfall. For the total it
  is $421 billion, the largest of the four. Out of pocket is the one payer where
  MEPS is above the accounts.

"Accounts" are CMS's National Health Expenditure Accounts, personal health care,
December 2026 release. "In MEPS scope" takes out institutional and other care
that MEPS does not cover, using the share AHRQ found for each payer in 2012
(Working Paper 17003). That is the latest reconciliation, and it assumes the
shares have not moved.

### By payer and age

Each cell is imputed / accounts (ratio). The accounts side is constructed: CMS last
published spending by age for 2020, so each published 2024 payer total is spread by
its 2020 age shares, with all of CHIP in ages 0-18. It is not adjusted to MEPS
scope, so it includes nursing home and other care that MEPS leaves out. These
ratios cannot separate that from MEPS's undercount.

| | 0-18 | 19-44 | 45-64 | 65-84 | 85+ |
|---|---:|---:|---:|---:|---:|
| Out of pocket | 34.6 / 43.2 (0.80) | 99.7 / 110.5 (0.90) | 112.9 / 169.1 (0.67) | 104.3 / 175.2 (0.60) | 19.4 / 58.1 (0.33) |
| Private insurance | 98.0 / 158.5 (0.62) | 364.6 / 432.3 (0.84) | 491.2 / 629.0 (0.78) | 156.2 / 200.6 (0.78) | 11.8 / 36.7 (0.32) |
| Medicare | too few / 0.1 | 2.7 / 32.6 (0.08) | 10.4 / 155.4 (0.07) | 516.2 / 716.3 (0.72) | 88.2 / 148.8 (0.59) |
| Medicaid and CHIP | 133.6 / 191.9 (0.70) | 117.2 / 270.2 (0.43) | 112.7 / 238.9 (0.47) | 26.6 / 128.0 (0.21) | 3.7 / 50.2 (0.07) |
| Other payers | 8.0 / 44.1 (0.18) | 27.5 / 174.2 (0.16) | 39.9 / 210.9 (0.19) | 47.0 / 135.9 (0.35) | 12.0 / 31.0 (0.39) |
| Total | 274.7 / 437.9 (0.63) | 611.8 / 1,019.9 (0.60) | 767.1 / 1,403.2 (0.55) | 850.4 / 1,356.1 (0.63) | 135.2 / 324.8 (0.42) |

### Against the match on CPS answers

The stage first matched people on the coverage and SSI they reported to the CPS
(microcosm#2470). `reported_coverage.py` runs both matches and first checks that the
earlier one still gives its merged totals. Each cell is that match → this one: the mean
over donors, in billions of dollars, so chance in the draw plays no part.

| | 0-18 | 19-44 | 45-64 | 65-84 | 85+ | All |
|---|---:|---:|---:|---:|---:|---:|
| Out of pocket | 39.7 → 35.5 | 99.7 → 96.3 | 116.1 → 111.2 | 108.7 → 106.7 | 17.8 → 16.9 | 381.9 → 366.6 |
| Private insurance | 105.7 → 95.3 | 380.2 → 376.2 | 518.2 → 505.0 | 161.6 → 159.8 | 14.5 → 14.3 | 1,180.3 → 1,150.6 |
| Medicare | too few | 27.3 → 2.5 | 79.5 → 11.5 | 500.2 → 499.4 | 90.8 → 90.5 | 698.1 → 604.2 |
| Medicaid and CHIP | 119.1 → 131.1 | 112.2 → 116.8 | 116.6 → 113.1 | 19.4 → 24.6 | 2.9 → 4.5 | 370.2 → 390.1 |
| Other payers | 10.1 → 7.3 | 29.5 → 26.8 | 41.8 → 40.3 | 47.6 → 47.5 | 11.1 → 10.6 | 140.1 → 132.6 |
| Total | 275.0 → 269.5 | 648.8 → 618.6 | 872.2 → 781.1 | 837.4 → 838.0 | 137.1 → 137.0 | 2,770.5 → 2,644.1 |

Switching one program at a time, in this order, shows where the change comes from:

| | CPS answers | + Medicaid and CHIP | + Medicare | + Marketplace | + SSI |
|---|---:|---:|---:|---:|---:|
| Out of pocket | 381.9 | 372.7 | 369.0 | 366.9 | 366.6 |
| Private insurance | 1,180.3 | 1,164.8 | 1,171.3 | 1,148.1 | 1,150.6 |
| Medicare | 698.1 | 693.6 | 604.8 | 604.5 | 604.2 |
| Medicaid and CHIP | 370.2 | 357.9 | 380.0 | 385.8 | 390.1 |
| Other payers | 140.1 | 137.0 | 133.2 | 133.1 | 132.6 |
| Total | 2,770.5 | 2,726.1 | 2,658.4 | 2,638.5 | 2,644.1 |

- **Medicare under 65 almost disappears. Do not use it from this build.** Medicare
  through disability needs the number of months on SSDI, which the file lacks
  (policyengine-us#10457), so nobody under 65 has Medicare in the model. In MEPS 7.7
  million do. The $14 billion left at ages 19 to 64 comes from MEPS respondents who
  have Medicare payments but no Medicare coverage recorded.
- **That is most of the change.** Switching Medicare alone lowers Medicare spending by
  $89 billion and, because Medicaid then pays more, total spending by $68 billion. Over
  all the switches Medicare falls by $94 billion and the total by $126 billion.
- **Having more people with Medicaid does not raise Medicaid spending here.** That step
  alone lowers it by $12 billion. It adds 15 million people who also have private
  coverage and takes 5 million out of Medicaid without private coverage. In MEPS,
  Medicaid pays about $2,600 a year for someone with both and $5,000 for someone with
  Medicaid alone.
- **Losing Medicare under 65 raises it by $22 billion,** as people who had both are
  left with Medicaid.

`reported_coverage.md` also has one draw by payer and age, and how many people moved
from each kind of coverage to each other.

Match again once a build carries the SSDI months (microcosm#2245) and has its weights
and take-up flags fitted to the new CHIP and credit rules (microcosm#2241). Running a
newer policyengine-us on this build would not do: it would put too many people on CHIP,
and tax units that newly qualify for the credit are not flagged to take it up.

### Least sample and precision

AHRQ sets [standards for publishing MEPS
estimates](https://meps.ahrq.gov/survey_comp/precision_guidelines.shtml). The tool
and the holdout enforce the first rule. The second is checked here, because the
tool's tables carry no standard errors:

- **At least 60 sample persons.** The count here is of respondents with a positive
  amount, which is stricter. A table cell with fewer says "too few" but still
  counts in the totals around it, and the holdout refuses such a group. Medicare at
  ages 0-18 is the only cell hidden.
- **No estimate whose standard error is above 50% of it, and a warning from 30%.**
  None of the MEPS totals shown, nor any holdout ratio, is above 50%. Among the
  MEPS totals the warning applies at 85 and over to private insurance (40%),
  Medicaid (38%) and other payers (31%), and to Medicaid for the child eligibility
  group (31%). The imputed figures at 85 and over rest mostly on the same
  respondents, so they need the same caution. `holdout.json` has the figure for
  the MEPS totals by payer and age and for Medicaid by eligibility group only.

### Medicaid by eligibility group

MACPAC's groups follow the eligibility pathway, which neither survey records. Here
aged is 65 and over, disabled is under 65 with SSI or a reported difficulty, and
child is under 19. MACPAC's totals leave out CHIP-funded Medicaid expansion and
include long-term care; people who used long-term services account for $374.6
billion of the $888.6 billion.

| | MEPS | Imputed, drawn | MACPAC, fiscal 2024 | Drawn / MACPAC |
|---|---:|---:|---:|---:|
| Child | 108.6* | 124.2 | 135.0 | 0.92 |
| Adult | 94.3 | 92.9 | 284.4 | 0.33 |
| Disabled | 126.3 | 146.5 | 265.3 | 0.55 |
| Aged | 34.2 | 30.3 | 203.9 | 0.15 |
| All | 363.4 | 393.8 | 888.6 | 0.44 |

\* The standard error is 31% of the value.

## Using the amounts

- **They are at MEPS level, unscaled.** Scaling to the published accounts would
  spread nursing home spending over people living in households. An analysis that
  needs program totals should pick a factor and say so; the Medicaid level for
  adults and for people 65 and over is too low to use without one.
- **On this build, Medicare under 65 is missing and too many people have no
  coverage.** See "Against the match on CPS answers" and the count of people under
  "Holdout".
- **They do not agree with the person's own CPS out-of-pocket report.** Do not
  combine `meps_out_of_pocket_medical_spending` with `other_medical_expenses`.
- **They are for 2024.** The tool refuses a dataset for another year.
- **Keep the companion file private.** Each row holds one MEPS respondent's amounts,
  so it must not go into a public repository, release or pull request. Publish
  group results only.
- **Never join National Health Interview Survey records** to HC-256 or to the
  companion file.

Other HC-256 items, such as spending by type of service, can be joined on
`meps_person_id` without drawing again.

## Running it

First calculate coverage, in an environment with the PolicyEngine-US version that the
release's `release_manifest.json` names under `built_with_model_package`. It can be
older than microcosm's own pin. The engine runs in batches of whole households and
saves each one, so a run that is stopped takes up where it ended.

```bash
python tools/build_us_calculated_health_coverage.py \
  --dataset microcosm_us_2024.h5 --engine-version VERSION --out COVERAGE
```

Then match, in microcosm's own environment:

```bash
uv run python tools/build_us_meps_medical_spending.py \
  --dataset microcosm_us_2024.h5 --build-id BUILD_ID \
  --asec-source 2023=asecpub24csv.zip \
  --asec-source 2024=asecpub25csv.zip \
  --asec-source 2025=asecpub26csv.zip \
  --coverage COVERAGE --out DIRECTORY
```

`DIRECTORY` must be outside any git working copy, or the tool refuses it. Copy only
the receipt and the tables from there.

## Open decisions

1. **Should MEPS replace the CPS for out-of-pocket spending?** The release's
   `other_medical_expenses` totals $307.9 billion, all from the CPS; the same
   people get $370.9 billion here. Replacing it would move the Supplemental
   Poverty Measure, the itemized medical deduction and SNAP, so it needs its own
   proposal and impact run.
2. **Should a release carry these columns?** Only once something reads them, and only
   with separate approval, because it would publish person rows. That change would
   add them to the stored-column register and run the stage behind a release-tool
   flag that is off by default.
