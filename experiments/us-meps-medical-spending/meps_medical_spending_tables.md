Dataset build `populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z`; donors MEPS HC-256; microcosm `96988b9c0b15`; run 2027-01-02T02:19:18+00:00.

"Too few" marks a cell resting on fewer than 60 MEPS respondents with a positive amount. AHRQ asks for at least that many sample persons behind a published MEPS estimate. Totals include the cell. The mean over donors is hidden wherever the draw is, even if enough respondents stand behind the mean itself.

AHRQ also asks for a warning where a standard error is 30% to 50% of the estimate. These tables carry no standard errors, so they mark no such figure. `holdout.json` has the relative standard errors of the MEPS totals by payer and age and of Medicaid by eligibility group, not of the all-age totals, the imputed figures or the ratios. `docs/us-meps-medical-spending.md` lists those that need the warning.

## By payer, $ billions, 2024

| | MEPS respondents | MEPS matched to itself | Imputed, mean over donors | Imputed, drawn | National accounts, MEPS scope | National accounts, published | Drawn / accounts in scope | Drawn / accounts published |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Out of pocket | 379.6 | 378.8 | 381.9 | 386.7 | 366.8 | 556.0 | 1.05 | 0.70 |
| Private insurance | 1,216.3 | 1,202.9 | 1,180.3 | 1,146.9 | 1,327.6 | 1,457.0 | 0.86 | 0.79 |
| Medicare | 740.4 | 740.0 | 698.1 | 698.8 | 835.3 | 1,053.2 | 0.84 | 0.66 |
| Medicaid and CHIP | 363.4 | 364.0 | 370.2 | 376.7 | 498.4 | 879.3 | 0.76 | 0.43 |
| Other payers | 136.4 | 135.5 | 140.1 | 143.8 | 228.6 | 596.1 | 0.63 | 0.24 |
| Total | 2,836.1 | 2,821.4 | 2,770.5 | 2,752.8 | 3,256.8 | 4,541.7 | 0.85 | 0.61 |

## By payer and age, $ billions, 2024: imputed / accounts (ratio)

The accounts side is constructed: each payer's published 2024 total, spread by its published 2020 age shares, with all of CHIP in ages 0-18. It includes care outside MEPS's scope.

| | 0-18 | 19-44 | 45-64 | 65-84 | 85+ | all |
|---|---:|---:|---:|---:|---:|---:|
| Out of pocket | 39.4 / 43.2 (0.91) | 100.6 / 110.5 (0.91) | 118.5 / 169.1 (0.70) | 107.5 / 175.2 (0.61) | 20.7 / 58.1 (0.36) | 386.7 / 556.0 (0.70) |
| Private insurance | 108.2 / 158.5 (0.68) | 366.6 / 432.3 (0.85) | 501.4 / 629.0 (0.80) | 156.9 / 200.6 (0.78) | 13.7 / 36.7 (0.37) | 1,146.9 / 1,457.0 (0.79) |
| Medicare | too few / 0.1 | 27.9 / 32.6 (0.86) | 70.5 / 155.4 (0.45) | 510.7 / 716.3 (0.71) | 89.4 / 148.8 (0.60) | 698.8 / 1,053.2 (0.66) |
| Medicaid and CHIP | 118.2 / 191.9 (0.62) | 112.9 / 270.2 (0.42) | 121.9 / 238.9 (0.51) | 21.5 / 128.0 (0.17) | 2.3 / 50.2 (0.05) | 376.7 / 879.3 (0.43) |
| Other payers | 11.5 / 44.1 (0.26) | 30.8 / 174.2 (0.18) | 41.0 / 210.9 (0.19) | 47.6 / 135.9 (0.35) | 12.8 / 31.0 (0.41) | 143.8 / 596.1 (0.24) |
| Total | 277.6 / 437.9 (0.63) | 638.9 / 1,019.9 (0.63) | 853.3 / 1,403.2 (0.61) | 844.2 / 1,356.1 (0.62) | 138.8 / 324.8 (0.43) | 2,752.8 / 4,541.7 (0.61) |

## By payer and age, $ billions, 2024: MEPS matched to itself / MEPS (ratio)

| | 0-18 | 19-44 | 45-64 | 65-84 | 85+ | all |
|---|---:|---:|---:|---:|---:|---:|
| Out of pocket | 38.4 / 38.4 (1.00) | 97.9 / 98.8 (0.99) | 117.6 / 117.7 (1.00) | 111.0 / 110.9 (1.00) | 13.9 / 13.8 (1.01) | 378.8 / 379.6 (1.00) |
| Private insurance | 115.4 / 116.1 (0.99) | 394.7 / 389.4 (1.01) | 527.5 / 542.1 (0.97) | 155.2 / 155.5 (1.00) | 10.2 / 13.1 (0.78) | 1,202.9 / 1,216.3 (0.99) |
| Medicare | too few / too few | 27.0 / 25.4 (1.07) | 97.4 / 100.6 (0.97) | 534.2 / 525.2 (1.02) | 81.1 / 88.9 (0.91) | 740.0 / 740.4 (1.00) |
| Medicaid and CHIP | 117.9 / 115.8 (1.02) | 115.8 / 112.3 (1.03) | 97.1 / 101.1 (0.96) | 29.0 / 27.3 (1.06) | 4.3 / 6.9 (0.62) | 364.0 / 363.4 (1.00) |
| Other payers | 7.9 / 8.1 (0.97) | 26.1 / 22.3 (1.17) | 40.8 / 45.4 (0.90) | 51.2 / 51.0 (1.00) | 9.6 / 9.5 (1.00) | 135.5 / 136.4 (0.99) |
| Total | 280.0 / 278.8 (1.00) | 661.5 / 648.2 (1.02) | 880.3 / 907.0 (0.97) | 880.5 / 869.9 (1.01) | 119.0 / 132.2 (0.90) | 2,821.4 / 2,836.1 (0.99) |

## Medicaid by approximate eligibility group, $ billions

| | MEPS respondents | Imputed, drawn | MACPAC, fiscal 2024 | Drawn / MACPAC |
|---|---:|---:|---:|---:|
| Child | 108.6 | 108.1 | 135.0 | 0.80 |
| Adult | 94.3 | 89.8 | 284.4 | 0.32 |
| Disabled | 126.3 | 155.0 | 265.3 | 0.58 |
| Aged | 34.2 | 23.8 | 203.9 | 0.12 |
| All | 363.4 | 376.7 | 888.6 | 0.42 |

## People by matching class, millions

These are the classes the stage matches on, not each survey's own coverage counts. Under 19, Medicare alone counts as Medicaid and beside other coverage is ignored. The last three coverage rows hold people with none of the coverage above them, each in the first row that applies. A newborn with no answer for the year is classed by coverage at interview.

| | MEPS respondents | Dataset |
|---|---:|---:|
| All | 339.8 | 343.1 |
| Medicaid or CHIP | 78.2 | 68.3 |
| Medicare | 69.7 | 64.8 |
| Private | 213.8 | 210.1 |
| TRICARE, CHAMPVA or VA | 4.2 | 6.8 |
| Other public program | 1.3 | 0.7 |
| No coverage | 22.0 | 27.8 |
| Fair or poor health | 37.4 | 40.5 |
| Disabled, 15 and over | 46.5 | 39.5 |
| SSI | 6.6 | 8.2 |
