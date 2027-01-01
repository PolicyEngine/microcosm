# US medical spending by payer, from MEPS

Code: `microcosm.build.us_runtime.meps_medical_spending`. Tool:
`tools/build_us_meps_medical_spending.py`. Results and the holdout script:
`experiments/us-meps-medical-spending/`.

The stage gives every person in a built US dataset one respondent from the
Medical Expenditure Panel Survey's household component (MEPS-HC) and copies what
each payer paid for that respondent's care in 2024. It writes a companion file
keyed by `person_id`. It does not change the dataset, and no release tool runs
it.

## Who reads each output

Checked on 1 January 2027 against policyengine-us `b11f969ac55`.

| Output | Reader in PolicyEngine-US |
|---|---|
| `meps_medicaid_paid_medical_spending` | None. `medicaid_cost_if_enrolled` prices Medicaid by formula from MACPAC averages by state and cost group, so that a reform cannot change a person's expected cost (policyengine-us #8497). |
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
  reflect the coverage each person had in 2024.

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
- HC-256's terms allow statistical use only and bar linking it with individually
  identifiable records. The stage matches groups of respondents to public-use
  CPS records on shared traits; it identifies no one. Cite AHRQ and MEPS when
  publishing from it.

## Predictors

A person and a donor match on five traits that both surveys measure.

| Trait | MEPS | CPS ASEC |
|---|---|---|
| Private coverage in the year | `PRVEV24` | `GRP` or `DIR` |
| Medicare in the year | `MCREV24` | `MCARE` |
| Medicaid or CHIP in the year | `MCDEV24` | `CAID` or `PCHIP` |
| TRICARE, CHAMPVA or VA care, with none of the above | `TRIEV24`, `VAEV24` | `MIL`, `CHAMPVA`, `VACARE` |
| Age, in 12 bands | `AGELAST` | `A_AGE` |
| Any of six difficulties, from age 15 | `DF*42` | `PEDIS*` |
| SSI, from age 15 | `SSIP24X` | `SSI_YN` |
| Fair or poor health | `RTHLTH53`, or an earlier round | `HEA` |

The CPS values come from the pinned Census ASEC files by exact `PERIDNUM`, and
the join checks household, person, line number and age. The release itself has
no health status, employer, direct-purchase, CHIP or VA coverage for the calendar
year.

- A child born after the calendar year has no answer for that year and takes
  coverage at interview.
- Under 19, Medicare does not define a class: 24 MEPS children report it.
  Alone it counts as Medicaid; beside other coverage it is ignored.
- Region and income relative to poverty are shared too, and are left out. The
  stage has not been tested on spending by income or region.
- Reported out-of-pocket spending is left out on purpose. It would help only if
  CPS and MEPS reports rank people alike, which neither survey can show. In the
  holdout it improves the score for total spending from 0.978 to 0.888 if they
  agree perfectly and to 0.954 at a rank correlation of 0.7, and worsens it to
  1.005 at 0.4.

## Draw

A person draws from the donors in the same cell, in proportion to MEPS weights.
The draw is keyed on `(source_year, PERIDNUM)`, so copies of one CPS respondent
agree and row order does not matter.

A cell with fewer than 20 donors pools with other small cells, first across age
bands, then across disability and SSI, then across health. Small cells pool with
each other and not with the full cells beside them, because they hold mostly sick
people whose spending a larger healthy group would dilute. With donors matched to
themselves, this keeps MEPS's total within 0.4% and its Medicaid total within
0.2%. Coverage never gives way, and 92.7% of the release's population matches on
every trait.

## Holdout

Five folds hold out a fifth of MEPS's 264 sampling units at a time. The cells
built on the rest predict the held-out respondents. Values are predicted over
actual spending, with standard errors from resampling sampling units.

| | Coverage, age, sex | + disability, SSI | + health (the stage) | Forest |
|---|---:|---:|---:|---:|
| Out of pocket | 1.00 (0.03) | 0.99 (0.03) | 0.99 (0.03) | 1.00 (0.04) |
| Private insurance | 1.00 (0.04) | 0.99 (0.04) | 0.99 (0.04) | 1.00 (0.05) |
| Medicare | 1.00 (0.03) | 1.00 (0.03) | 1.00 (0.03) | 1.00 (0.03) |
| Medicaid and CHIP | 0.99 (0.11) | 0.99 (0.11) | 0.98 (0.11) | 1.01 (0.12) |
| Total | 1.00 (0.03) | 0.99 (0.02) | 0.99 (0.03) | 1.00 (0.03) |
| Total, fair or poor health | 0.50 (0.03) | 0.58 (0.03) | 0.98 (0.05) | 0.98 (0.06) |
| Total, disabled | 0.64 (0.02) | 0.99 (0.04) | 0.98 (0.03) | 1.02 (0.04) |
| Total, SSI | 0.72 (0.07) | 0.92 (0.08) | 0.94 (0.08) | 1.02 (0.11) |
| Total, 85 and over | 0.90 (0.08) | 0.91 (0.08) | 0.87 (0.08) | 0.94 (0.09) |
| Medicaid, enrolled under 19 | 0.97 (0.29) | 0.96 (0.28) | 0.96 (0.28) | 0.96 (0.30) |
| Score for total spending (lower is better) | 1 | 0.987 (0.003) | 0.978 (0.004) | 1.122 (0.010) |

The score is the continuous ranked probability score relative to the first
column. The forest gets averages right but gives each person a narrower set of
donors, and its score is worse. The chosen cells beat coverage, age and sex by
only 2% on that score: **use the output for groups, not for individuals.**

## Imputed totals against published totals

Dataset build `populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z`, microcosm
`0e2798aff25c`, run 1 January 2027. Billions of dollars, 2024.

| | MEPS | Imputed, mean | Imputed, drawn | Accounts in MEPS scope | Accounts as published | Drawn / in scope | Drawn / published |
|---|---:|---:|---:|---:|---:|---:|---:|
| Out of pocket | 379.6 | 382.1 | 386.5 | 366.8 | 556.0 | 1.05 | 0.70 |
| Private insurance | 1,216.3 | 1,184.0 | 1,151.5 | 1,327.6 | 1,457.0 | 0.87 | 0.79 |
| Medicare | 740.4 | 698.2 | 699.3 | 835.3 | 1,053.2 | 0.84 | 0.66 |
| Medicaid and CHIP | 363.4 | 370.3 | 376.9 | 498.4 | 879.3 | 0.76 | 0.43 |
| Other payers | 136.4 | 141.0 | 143.6 | 228.6 | 596.1 | 0.63 | 0.24 |
| Total | 2,836.1 | 2,775.6 | 2,757.8 | 3,256.8 | 4,541.7 | 0.85 | 0.61 |

Reading across separates three gaps:

- **MEPS to imputed mean** is the difference between the two populations. The
  release has 68.3 million people with Medicaid or CHIP in the year where MEPS
  has 78.2 million, and 8.2 million on SSI where MEPS has 6.6 million.
- **Mean to drawn** is chance from drawing one donor per person.
- **MEPS to the accounts** is the survey's shortfall, and the largest of the three.

"Accounts" are CMS's National Health Expenditure Accounts, personal health care,
December 2026 release. "In MEPS scope" takes out institutional and other care
that MEPS does not cover, using the share AHRQ found for each payer in 2012
(Working Paper 17003). That is the latest reconciliation, and it assumes the
shares have not moved.

### By payer and age

Each cell is imputed / published (ratio). CMS last published spending by age for
2020, so the published side spreads each 2024 payer total by its 2020 age shares
and puts all of CHIP in ages 0-18. It is not adjusted to MEPS scope, and nursing
home care explains much of the gap at older ages.

| | 0-18 | 19-44 | 45-64 | 65-84 | 85+ |
|---|---:|---:|---:|---:|---:|
| Out of pocket | 39.1 / 43.2 (0.91) | 101.1 / 110.5 (0.91) | 118.2 / 169.1 (0.70) | 107.5 / 175.2 (0.61) | 20.7 / 58.1 (0.36) |
| Private insurance | 107.3 / 158.5 (0.68) | 367.5 / 432.3 (0.85) | 506.1 / 629.0 (0.80) | 156.8 / 200.6 (0.78) | 13.7 / 36.7 (0.37) |
| Medicare | 0.3 / 0.1 (2.26) | 28.4 / 32.6 (0.87) | 70.5 / 155.4 (0.45) | 510.7 / 716.3 (0.71) | 89.4 / 148.8 (0.60) |
| Medicaid and CHIP | 118.1 / 191.9 (0.62) | 112.9 / 270.2 (0.42) | 122.1 / 238.9 (0.51) | 21.5 / 128.0 (0.17) | 2.3 / 50.2 (0.05) |
| Other payers | 11.0 / 44.1 (0.25) | 31.0 / 174.2 (0.18) | 41.1 / 210.9 (0.19) | 47.7 / 135.9 (0.35) | 12.8 / 31.0 (0.41) |
| Total | 275.8 / 437.9 (0.63) | 640.9 / 1,019.9 (0.63) | 858.0 / 1,403.2 (0.61) | 844.2 / 1,356.1 (0.62) | 138.8 / 324.8 (0.43) |

### Medicaid by eligibility group

MACPAC's groups follow the eligibility pathway, which neither survey records. Here
aged is 65 and over, disabled is under 65 with SSI or a reported difficulty, and
child is under 19. MACPAC's totals leave out CHIP-funded Medicaid expansion and
include long-term care; people who used long-term services account for $374.6
billion of the $888.6 billion.

| | MEPS | Imputed, drawn | MACPAC, fiscal 2024 | Drawn / MACPAC |
|---|---:|---:|---:|---:|
| Child | 108.6 | 108.1 | 135.0 | 0.80 |
| Adult | 94.3 | 89.8 | 284.4 | 0.32 |
| Disabled | 126.3 | 155.2 | 265.3 | 0.59 |
| Aged | 34.2 | 23.8 | 203.9 | 0.12 |
| All | 363.4 | 376.9 | 888.6 | 0.42 |

## Using the amounts

- **They are at MEPS level, unscaled.** Scaling to the published accounts would
  spread nursing home spending over people living in households. An analysis that
  needs program totals should pick a factor and say so; the Medicaid level for
  adults and for people 65 and over is too low to use without one.
- **They do not agree with the person's own CPS out-of-pocket report.** Do not
  combine `meps_out_of_pocket_medical_spending` with `other_medical_expenses`.
- **They are for 2024.** The tool refuses a dataset for another year.
- **Keep the companion file local.** It holds person-level rows.

Other HC-256 items, such as spending by type of service, can be joined on
`meps_person_id` without drawing again.

## Running it

```bash
uv run python tools/build_us_meps_medical_spending.py \
  --dataset microcosm_us_2024.h5 --build-id BUILD_ID \
  --asec-source 2023=asecpub24csv.zip \
  --asec-source 2024=asecpub25csv.zip \
  --asec-source 2025=asecpub26csv.zip \
  --out DIRECTORY
```

## Open decisions

1. **Should MEPS replace the CPS for out-of-pocket spending?** The release's
   `other_medical_expenses` totals $307.9 billion, all from the CPS; the same
   people get $386.5 billion here. Replacing it would move the Supplemental
   Poverty Measure, the itemized medical deduction and SNAP, so it needs its own
   proposal and impact run.
2. **Should a release carry these columns?** Only once something reads them. That
   change would add them to the stored-column register and run the stage behind a
   release-tool flag that is off by default.
