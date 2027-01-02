Dataset build `populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z`; coverage calculated with policyengine-us 2.145.3; donors MEPS HC-256; microcosm `b04eb02a6f80`; run 2027-01-02T16:16:20+00:00.

"Too few" marks a cell resting on fewer than 60 MEPS respondents with a positive amount. AHRQ asks for at least that many sample persons behind a published MEPS estimate. Totals include the cell. The mean over donors is hidden wherever the draw is, even if enough respondents stand behind the mean itself.

AHRQ also asks for a warning where a standard error is 30% to 50% of the estimate. These tables carry no standard errors, so they mark no such figure. `holdout.json` has the relative standard errors of the MEPS totals by payer and age and of Medicaid by eligibility group, not of the all-age totals, the imputed figures or the ratios. `docs/us-meps-medical-spending.md` lists those that need the warning.

## By payer, $ billions, 2024

| | MEPS respondents | MEPS matched to itself | Imputed, mean over donors | Imputed, drawn | National accounts, MEPS scope | National accounts, published | Drawn / accounts in scope | Drawn / accounts published |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Out of pocket | 379.6 | 378.8 | 366.6 | 370.9 | 366.8 | 556.0 | 1.01 | 0.67 |
| Private insurance | 1,216.3 | 1,202.9 | 1,150.6 | 1,121.9 | 1,327.6 | 1,457.0 | 0.85 | 0.77 |
| Medicare | 740.4 | 740.0 | 604.2 | 618.0 | 835.3 | 1,053.2 | 0.74 | 0.59 |
| Medicaid and CHIP | 363.4 | 364.0 | 390.1 | 393.8 | 498.4 | 879.3 | 0.79 | 0.45 |
| Other payers | 136.4 | 135.5 | 132.6 | 134.5 | 228.6 | 596.1 | 0.59 | 0.23 |
| Total | 2,836.1 | 2,821.4 | 2,644.1 | 2,639.1 | 3,256.8 | 4,541.7 | 0.81 | 0.58 |

## By payer and age, $ billions, 2024: imputed / accounts (ratio)

The accounts side is constructed: each payer's published 2024 total, spread by its published 2020 age shares, with all of CHIP in ages 0-18. It includes care outside MEPS's scope.

| | 0-18 | 19-44 | 45-64 | 65-84 | 85+ | all |
|---|---:|---:|---:|---:|---:|---:|
| Out of pocket | 34.6 / 43.2 (0.80) | 99.7 / 110.5 (0.90) | 112.9 / 169.1 (0.67) | 104.3 / 175.2 (0.60) | 19.4 / 58.1 (0.33) | 370.9 / 556.0 (0.67) |
| Private insurance | 98.0 / 158.5 (0.62) | 364.6 / 432.3 (0.84) | 491.2 / 629.0 (0.78) | 156.2 / 200.6 (0.78) | 11.8 / 36.7 (0.32) | 1,121.9 / 1,457.0 (0.77) |
| Medicare | too few / 0.1 | 2.7 / 32.6 (0.08) | 10.4 / 155.4 (0.07) | 516.2 / 716.3 (0.72) | 88.2 / 148.8 (0.59) | 618.0 / 1,053.2 (0.59) |
| Medicaid and CHIP | 133.6 / 191.9 (0.70) | 117.2 / 270.2 (0.43) | 112.7 / 238.9 (0.47) | 26.6 / 128.0 (0.21) | 3.7 / 50.2 (0.07) | 393.8 / 879.3 (0.45) |
| Other payers | 8.0 / 44.1 (0.18) | 27.5 / 174.2 (0.16) | 39.9 / 210.9 (0.19) | 47.0 / 135.9 (0.35) | 12.0 / 31.0 (0.39) | 134.5 / 596.1 (0.23) |
| Total | 274.7 / 437.9 (0.63) | 611.8 / 1,019.9 (0.60) | 767.1 / 1,403.2 (0.55) | 850.4 / 1,356.1 (0.63) | 135.2 / 324.8 (0.42) | 2,639.1 / 4,541.7 (0.58) |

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
| Child | 108.6 | 124.2 | 135.0 | 0.92 |
| Adult | 94.3 | 92.9 | 284.4 | 0.33 |
| Disabled | 126.3 | 146.5 | 265.3 | 0.55 |
| Aged | 34.2 | 30.3 | 203.9 | 0.15 |
| All | 363.4 | 393.8 | 888.6 | 0.44 |

## People by matching class, millions

These are the classes the stage matches on, not each survey's own coverage counts. Under 19, Medicare alone counts as Medicaid and beside other coverage is ignored. The last three coverage rows hold people with none of the coverage above them, each in the first row that applies. In the dataset, Medicaid, CHIP, Medicare, Marketplace coverage and SSI are what PolicyEngine-US calculates, not what people reported. Full-price Marketplace plans stay as reported where the dataset has no take-up flag for them.

| | MEPS respondents | Dataset |
|---|---:|---:|
| All | 339.8 | 343.1 |
| Medicaid or CHIP | 78.2 | 78.8 |
| Medicare | 69.7 | 58.3 |
| Private | 213.8 | 206.2 |
| TRICARE, CHAMPVA or VA | 4.2 | 5.8 |
| Other public program | 1.3 | 0.2 |
| No coverage | 22.0 | 39.7 |
| Fair or poor health | 37.4 | 40.5 |
| Disabled, 15 and over | 46.5 | 39.5 |
| SSI | 6.6 | 7.8 |
