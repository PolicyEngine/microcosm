# SOI income tax after credits on a Microcosm US release (microcosm#1539)

This run scores the Microcosm US release `populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z`, whose H5 SHA-256 begins `67a2ed1c0f55` (calibration diagnostics `e3b3b6a0d070`), with policyengine-us 2.180.7 and policyengine-core 3.43.0, the installed versions (policyengine-us 2.145.3 and policyengine-core 3.36.1 built the release), over 345,942 households and 458,008 tax units for 2024. **Before** is the old row definition, `max(income_tax, 0)` per tax unit (`income_tax > 0` for return rows). **After** is Form 1040 line 22 as the release tool now builds it: `income_tax_before_credits` less `income_tax_non_refundable_credits`, floored at zero and rounded to whole dollars, so a return row counts units with $1 or more. **After, filers** counts line 22 over the filers of `files_return_for_aca_ptc` only, as the release tool on main counts every SOI row (microcosm#1644). **First head** is the first definition of microcosm#1539, `max(income_tax_before_credits - income_tax_capped_non_refundable_credits, 0)`, which its review found counting float32 residues. **Target** is the release's 2024 target for the row, which the build makes from SOI's TY2022 Historic Table 2. **Final** is the release's calibrated household weight in the H5; the release folder holds no calibration npz, so the run has no initial weights. The release fit its weights to the old definition, so the other definitions are read at weights that were never fit to them. All figures are weighted sums; no record leaves the run.

## Reconstruction check

On the release H5, the old definition comes within 0.04% of every final estimate the release's diagnostics record (national amount +0.00%, national returns +0.00% at final weights). The diagnostics come from the engine that built the release, so these gaps also hold what changed between the two engines. Every definition below comes from the same H5 run, so their differences compare like with like.

## National rows

| Row | Target | Weights | Before | Error | First head | Error | After | Error | After, filers | Error | After / before |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A06500 amount ($B) | 2,358.72 | final | 2,400.52 | +1.77% | 2,335.80 | -0.97% | 2,335.80 | -0.97% | 2,335.80 | -0.97% | -2.70% |
| N06500 returns (M) | 113.56 | final | 113.23 | -0.29% | 116.25 | +2.37% | 115.04 | +1.30% | 115.04 | +1.30% | +1.60% |

At final weights 163.53M weighted tax units are filers; 0 tax units (0.000M weighted) owe line 22 tax outside them, with $0.00B of it. The H5's tax unit table holds `would_file_taxes_voluntarily`.

## Float32 residues

policyengine-us computes these variables in float32. At final weights the first head counts 323,551 tax units (116.249M weighted) as returns with income tax after credits, and line 22 counts 321,238 tax units (115.042M weighted). The first head's extra returns fall in two groups. 989 tax units (0.533M weighted) have credits that reach their tax, yet their tax less the capped credits comes out above zero, by at most 0.50 of a float32 step of their credits: the cap's float32 residue. 1,324 tax units (0.673M weighted) have tax that exceeds their credits by less than 50 cents, which rounding clears. Of these, 71 tax units (0.022M weighted) exceed their credits by a cent or more and may owe real tax under 50 cents; the rest fall within 3 float32 steps of their tax, the size of a float32 residue. Together the two groups make 1.04% of the first head's weighted returns. Line 22 adds 0 units the first head left out. Rounding raises 8 tax units (0.004M weighted) from 50 to 99 cents above their credits to $1. No unit with more than $2.09M of tax falls within $1 of its credits. Below $2.09M, 50 cents is at least three float32 steps of the tax.

## Engine totals at final weights ($B)

| Variable | Total |
|---|---:|
| `income_tax` | 2,296.94 |
| `income_tax_before_credits` | 2,428.42 |
| `income_tax_before_refundable_credits` | 2,401.86 |
| `income_tax_capped_non_refundable_credits` | 92.62 |
| `income_tax_non_refundable_credits` | 114.49 |
| `income_tax_refundable_credits` | 104.92 |
| `net_investment_income_tax` | 66.06 |

Line 22 is `income_tax_before_credits` less `income_tax_non_refundable_credits`, floored at zero and rounded to whole dollars. Up to rounding and float32 residues it equals the tax before credits less `income_tax_capped_non_refundable_credits`; `income_tax_before_refundable_credits` adds the net investment income tax and three other Schedule 2 Part II taxes (the recapture of investment credit, unreported payroll tax and the qualified retirement penalty) to that, and `income_tax` subtracts the refundable credits.

## States at final weights

| State | Amount target ($B) | Before | After | Returns target (M) | Before | After |
|---|---:|---:|---:|---:|---:|---:|
| AK | 4.31 | +3.26% | +1.23% | 0.277 | -0.08% | +0.94% |
| AL | 20.94 | +5.41% | +3.32% | 1.429 | +0.06% | +2.75% |
| AR | 12.54 | +5.02% | +2.26% | 0.850 | +0.02% | +1.48% |
| AZ | 42.17 | +5.26% | +1.89% | 2.398 | -0.01% | +2.27% |
| CA | 350.43 | +2.61% | -0.40% | 13.528 | +0.05% | +1.74% |
| CO | 47.70 | +1.73% | -1.07% | 2.261 | +0.03% | +1.31% |
| CT | 40.92 | +2.75% | -0.14% | 1.370 | -0.00% | +1.21% |
| DC | 9.45 | -0.01% | -3.09% | 0.273 | -0.09% | +0.88% |
| DE | 6.06 | +3.49% | +1.62% | 0.368 | -0.06% | +1.26% |
| FL | 197.13 | +0.79% | -4.00% | 7.710 | +0.01% | +1.76% |
| GA | 61.13 | +1.53% | -0.70% | 3.286 | +0.07% | +2.02% |
| HI | 8.05 | +0.34% | -2.23% | 0.502 | -0.01% | +1.59% |
| IA | 16.19 | +2.80% | +0.86% | 1.103 | +0.06% | +2.41% |
| ID | 9.83 | +1.24% | -1.77% | 0.620 | +0.00% | +1.18% |
| IL | 94.66 | +4.09% | +1.96% | 4.459 | +0.01% | +2.30% |
| IN | 33.13 | +1.89% | +0.01% | 2.259 | -0.00% | +1.49% |
| KS | 15.76 | +2.95% | +0.55% | 0.975 | -0.07% | +1.48% |
| KY | 17.73 | +2.62% | +0.83% | 1.346 | +0.01% | +2.25% |
| LA | 19.57 | +1.19% | -0.46% | 1.249 | -0.07% | +2.59% |
| MA | 77.04 | +1.37% | -1.11% | 2.735 | +0.07% | +1.33% |
| MD | 46.36 | +3.19% | +1.37% | 2.268 | +0.03% | +1.87% |
| ME | 7.24 | +4.22% | +1.97% | 0.521 | -0.03% | +1.12% |
| MI | 53.07 | +2.72% | +0.98% | 3.365 | +0.06% | +1.75% |
| MN | 39.37 | +2.38% | +0.56% | 2.169 | +0.10% | +1.55% |
| MO | 31.39 | +3.82% | +1.39% | 2.023 | +0.02% | +1.94% |
| MS | 9.62 | +0.52% | -1.54% | 0.770 | +0.03% | +3.18% |
| MT | 6.85 | +0.86% | -2.77% | 0.395 | +0.01% | +1.53% |
| NC | 60.21 | +0.65% | -1.45% | 3.475 | +0.04% | +1.49% |
| ND | 4.91 | +3.47% | +1.36% | 0.283 | -0.06% | +1.31% |
| NE | 11.17 | +2.27% | +0.15% | 0.690 | +0.06% | +0.96% |
| NH | 12.36 | +2.24% | -0.54% | 0.580 | +0.03% | +1.10% |
| NJ | 88.58 | +0.71% | -1.52% | 3.434 | -0.00% | +2.02% |
| NM | 8.19 | +4.42% | +1.88% | 0.645 | +0.10% | +2.90% |
| NV | 23.61 | +5.19% | +0.66% | 1.107 | +0.14% | +2.03% |
| NY | 188.90 | +2.84% | -0.11% | 6.942 | +0.01% | +1.25% |
| OH | 60.74 | +2.74% | +1.03% | 4.130 | +0.00% | +1.16% |
| OK | 16.54 | +4.19% | +1.50% | 1.140 | -0.04% | +2.23% |
| OR | 24.79 | +4.59% | +2.30% | 1.514 | -0.04% | +0.70% |
| PA | 82.93 | +3.64% | +1.86% | 4.552 | -0.00% | +0.93% |
| RI | 7.12 | +1.87% | -0.03% | 0.418 | +0.15% | +1.97% |
| SC | 26.70 | +2.81% | +0.66% | 1.706 | +0.03% | +1.93% |
| SD | 5.55 | +2.77% | -0.15% | 0.323 | +0.03% | +1.12% |
| TN | 39.33 | +4.16% | +1.38% | 2.274 | +0.02% | +1.50% |
| TX | 203.38 | +0.68% | -2.63% | 9.180 | -0.04% | +1.46% |
| UT | 20.19 | +1.26% | -2.03% | 1.108 | +0.04% | +1.27% |
| VA | 64.87 | +1.57% | -0.72% | 3.078 | +0.05% | +1.72% |
| VT | 3.75 | +2.96% | +0.75% | 0.247 | -0.07% | +1.50% |
| WA | 68.88 | +2.15% | -0.72% | 2.937 | +0.08% | +1.10% |
| WI | 34.67 | +3.40% | +2.06% | 2.200 | +0.11% | +0.59% |
| WV | 6.08 | +0.77% | -0.76% | 0.530 | -0.02% | +1.79% |
| WY | 4.86 | -9.84% | -13.05% | 0.207 | +0.05% | +1.18% |

## Historic Table 2

Form 1040 line 22 is line 18 (A05800) less line 21 (A07100), floored at zero, so in each cell of SOI's Historic Table 2 A05800 less A07100 should fall short of A06500 or match it. **Shortfall** is how far it falls short; **cells above** count the state and AGI-class cells where it exceeds A06500, and **beyond rounding** those where it does so by more than the file's rounding ($1,500). A05780 is the excess advance premium tax credit repayment, which line 18 includes and the engine has no variable for. **A07100 less itemized** is total tax credits less the credits the file itemizes, an upper bound on the credits line 21 holds and the engine's nonrefundable credits leave out.

| Tax year | A06500 ($B) | N06500 (M) | US shortfall ($M) | Largest shortfall, AGI class ($M) | Largest shortfall, state or area ($M) | Cells above | Beyond rounding | A05780 ($B) | A07100 less itemized ($B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TY2022 | 2,105.35 | 113.56 | 1.75 | 0.38 | 0.33 | 37 of 594 | 0 | 6.93 (0.33%) | 11.71 (0.56%) |
| TY2023 | 2,115.09 | 114.49 | 1.48 | 0.40 | 0.31 | 58 of 594 | 9 | 7.57 (0.36%) | 12.90 (0.61%) |

TY2022 (`22in55cmcsv.csv`, SHA-256 `f72f83339c36`, https://www.irs.gov/pub/irs-soi/22in55cmcsv.csv): the itemized credits are A07300, A07180, A07230, A07240, A07225, A07260. No cell exceeds A06500 beyond rounding.

TY2023 (`23in55cmcsv.csv`, SHA-256 `d1f7c8901fce`, https://www.irs.gov/pub/irs-soi/23in55cmcsv.csv): the itemized credits are A07300, A07180, A07230, A07240, A07225, A07262, A07265. A05800 less A07100 exceeds A06500 beyond rounding in 9 cells, the largest in AZ AGI_STUB 9 ($211K), AZ AGI_STUB 0 ($202K), WA AGI_STUB 9 ($162K), WA AGI_STUB 0 ($155K), US AGI_STUB 9 ($110K).
