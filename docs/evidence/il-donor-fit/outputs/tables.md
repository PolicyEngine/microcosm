<!-- Written by scripts/report.py. -->

## Gates

|  | `nz` | `no_cap` | `cap_10` | `thinned` |
|---|---:|---:|---:|---:|
| Source households used | 165,357 | 165,357 | 165,357 | 38,653 |
| Effective source households (at least 4,000) | 102,432 pass | 104,802 pass | 105,080 pass | 30,777 pass |
| Largest over median weight (at most 5) | 4.88 pass | 17.73 **fail** | 15.44 **fail** | 3.68 pass |
| Fitted totals within 5% | 56 of 58 **fail** | 58 of 58 pass | 58 of 58 pass | 58 of 58 pass |
| Fitted age cells within 2% | 31 of 31 | 31 of 31 | 31 of 31 | 31 of 31 |

## Held-out totals, error after the fit

| Total | Target | `nz` | `no_cap` | `cap_10` | `thinned` |
|---|---:|---:|---:|---:|---:|
| `people.men.10-14` | 440,000 | -48.7% | -11.0% | -10.8% | -12.0% |
| `people.men.45-49` | 272,400 | -13.4% | -19.7% | -19.1% | -19.3% |
| `people.men.80-84` | 58,700 | +25.0% | +3.7% | +2.8% | +2.2% |
| `people.women.30-34` | 307,100 | +35.5% | +30.2% | +29.3% | +30.4% |
| `people.women.65-69` | 194,900 | +28.8% | +12.6% | +11.8% | +14.6% |
| `families.children.6` | 27,828 | -49.8% | +39.7% | +38.3% | +37.0% |
| `families.children.7+` | 31,047 | -78.1% | -35.5% | -36.3% | -34.4% |
| `families.children_total` | 3,133,834 | -10.2% | -0.8% | -0.8% | -0.7% |
| `families.type.lone_parent_youngest_0_17` | 142,420 | +102.0% | +108.7% | +108.9% | +109.1% |
| `families.type.couple_youngest_0_17` | 1,130,511 | -16.4% | -13.4% | -13.2% | -13.2% |
| `families.type.couple_no_children` | 628,748 | +1.1% | +0.8% | +0.3% | +1.1% |
| `employees.men.75pct-to-100pct-avg` | 247,429 | -10.2% | -11.3% | -11.8% | -11.3% |
| `employees.women.2-to-3x-avg` | 84,919 | -35.4% | -36.5% | -35.9% | -36.6% |
| `median_wage.total` | 8,551 | -0.8% | -0.8% | -0.9% | -1.0% |
| `median_wage.men` | 10,323 | -1.4% | -1.4% | -1.7% | -1.4% |
| `median_wage.women` | 7,278 | -0.4% | -0.4% | -0.7% | -0.5% |
| `workers.self_employed` | 639,235 | -15.0% | -16.8% | -17.0% | -17.5% |
| `workers.all_workers` | 4,842,635 | -4.3% | -5.0% | -5.0% | -4.9% |

## Fitted totals, error after the fit

| Total | Target | `nz` | `no_cap` | `cap_10` | `thinned` |
|---|---:|---:|---:|---:|---:|
| `people.men.0-4` | 465,500 | +0.1% | +0.1% | -0.5% | +0.3% |
| `people.men.5-9` | 470,600 | +0.1% | +0.0% | +0.0% | -0.3% |
| `people.men.15-19` | 398,500 | +0.0% | +0.0% | +0.1% | +0.2% |
| `people.men.20-24` | 365,200 | +0.8% | -0.1% | -0.4% | -0.2% |
| `people.men.25-29` | 330,300 | -0.2% | +0.0% | -0.2% | -0.5% |
| `people.men.30-34` | 310,100 | -0.2% | +0.4% | +0.1% | +0.5% |
| `people.men.35-39` | 298,200 | -0.2% | -0.0% | +0.1% | -0.2% |
| `people.men.40-44` | 280,400 | +0.4% | -0.1% | -0.1% | +0.2% |
| `people.men.50-54` | 248,200 | -0.1% | -0.1% | -0.9% | +0.2% |
| `people.men.55-59` | 207,200 | +0.5% | +0.4% | +0.1% | -0.1% |
| `people.men.60-64` | 186,500 | +0.2% | +0.4% | -0.4% | -0.2% |
| `people.men.65-69` | 171,200 | -0.4% | -0.9% | +1.2% | -0.0% |
| `people.men.70-74` | 155,400 | +0.1% | -0.8% | -0.4% | +0.3% |
| `people.men.75-79` | 116,800 | +0.1% | +1.3% | -0.8% | -0.8% |
| `people.men.85+` | 62,200 | -0.6% | +0.7% | -0.1% | -0.1% |
| `people.women.0-4` | 440,200 | +0.1% | -0.3% | +0.1% | -0.1% |
| `people.women.5-9` | 446,000 | -0.1% | -0.1% | +0.1% | +0.1% |
| `people.women.10-14` | 418,400 | +0.2% | -0.3% | -0.2% | -0.2% |
| `people.women.15-19` | 379,200 | -0.0% | -0.1% | -0.1% | +0.1% |
| `people.women.20-24` | 352,500 | +0.5% | -0.2% | -0.9% | -0.1% |
| `people.women.25-29` | 323,100 | +0.8% | -0.2% | +0.0% | -0.3% |
| `people.women.35-39` | 298,700 | +0.1% | -0.7% | -0.2% | -0.2% |
| `people.women.40-44` | 285,200 | +0.3% | -0.3% | +0.4% | +0.0% |
| `people.women.45-49` | 280,800 | +0.0% | -0.1% | -0.3% | +0.0% |
| `people.women.50-54` | 258,000 | +0.7% | -0.3% | -0.2% | +0.1% |
| `people.women.55-59` | 217,600 | +0.4% | -0.2% | -0.6% | -0.0% |
| `people.women.60-64` | 204,400 | +0.5% | -0.5% | -0.2% | -0.5% |
| `people.women.70-74` | 182,600 | +0.6% | -0.6% | -0.0% | +0.5% |
| `people.women.75-79` | 144,500 | +0.2% | +0.8% | -0.3% | -1.0% |
| `people.women.80-84` | 79,500 | +0.9% | -0.7% | -0.4% | +0.7% |
| `people.women.85+` | 99,600 | -0.3% | +1.3% | +1.1% | -0.0% |
| `households.size.1` | 652,433 | +0.3% | +0.3% | -0.0% | +0.1% |
| `households.size.2` | 774,764 | +0.2% | +0.2% | -0.3% | -0.2% |
| `households.size.3` | 423,407 | +0.3% | -0.2% | -0.1% | +0.1% |
| `households.size.4` | 464,797 | -0.0% | -0.1% | -0.3% | -0.0% |
| `households.size.5` | 399,492 | +0.3% | -0.2% | -0.3% | +0.3% |
| `households.size.6` | 186,409 | -0.0% | +0.2% | +0.6% | -0.2% |
| `households.size.7+` | 164,028 | -2.7% | -0.4% | -0.0% | -0.4% |
| `families.children.1` | 382,889 | -0.0% | -0.5% | -0.1% | +0.0% |
| `families.children.2` | 393,128 | +0.0% | -0.3% | -0.1% | -0.1% |
| `families.children.3` | 276,205 | +0.2% | +0.2% | -0.2% | +0.2% |
| `families.children.4` | 115,980 | -0.1% | -0.1% | +0.3% | -0.4% |
| `families.children.5` | 52,406 | -17.7% | -0.7% | +1.4% | -0.1% |
| `families.children.6+` | 58,875 | -64.7% | +0.1% | -1.1% | -0.7% |
| `employees.men.up-to-min-wage` | 684,195 | +0.6% | -0.1% | -0.0% | +0.1% |
| `employees.men.min-wage-to-75pct-avg` | 376,522 | -0.2% | -0.3% | +0.0% | +0.1% |
| `employees.men.1-to-2x-avg` | 507,767 | -0.3% | -0.2% | -0.1% | -0.1% |
| `employees.men.2-to-3x-avg` | 187,185 | +0.8% | -0.3% | -0.4% | +0.2% |
| `employees.men.3-to-4x-avg` | 81,759 | -0.3% | +0.3% | -0.1% | +0.2% |
| `employees.men.over-4x-avg` | 68,850 | -0.2% | -0.8% | -0.7% | +0.1% |
| `wages.men` | 393,585,829,584 | +0.0% | -0.2% | -0.2% | +0.0% |
| `employees.women.up-to-min-wage` | 927,401 | +0.3% | -0.3% | -0.1% | +0.1% |
| `employees.women.min-wage-to-75pct-avg` | 502,808 | +0.4% | +0.2% | -0.2% | -0.1% |
| `employees.women.75pct-to-100pct-avg` | 268,164 | +0.6% | +0.3% | -0.9% | -0.4% |
| `employees.women.1-to-2x-avg` | 411,185 | +0.4% | -0.3% | -0.1% | +0.2% |
| `employees.women.3-to-4x-avg` | 22,347 | +0.5% | +0.2% | -0.1% | -0.7% |
| `employees.women.over-4x-avg` | 15,643 | -0.7% | +0.7% | -1.0% | -0.2% |
| `wages.women` | 264,895,604,352 | +0.3% | -0.1% | -0.3% | -0.0% |

## Support before any fit

| Total | Target | Source households | Effective source households | Target over start |
|---|---:|---:|---:|---:|
| `people.men.0-4` | 465,500 | 10,456 | 9,408 | 1.68 |
| `people.men.5-9` | 470,600 | 12,760 | 11,460 | 1.39 |
| `people.men.10-14` | 440,000 | 13,660 | 12,252 | 1.21 |
| `people.men.15-19` | 398,500 | 13,383 | 12,115 | 1.13 |
| `people.men.20-24` | 365,200 | 10,293 | 9,043 | 1.36 |
| `people.men.25-29` | 330,300 | 11,147 | 10,371 | 1.20 |
| `people.men.30-34` | 310,100 | 13,052 | 12,639 | 1.00 |
| `people.men.35-39` | 298,200 | 14,041 | 13,723 | 0.90 |
| `people.men.40-44` | 280,400 | 13,873 | 13,685 | 0.86 |
| `people.men.45-49` | 272,400 | 12,888 | 12,774 | 0.91 |
| `people.men.50-54` | 248,200 | 11,844 | 11,740 | 0.90 |
| `people.men.55-59` | 207,200 | 11,310 | 11,212 | 0.78 |
| `people.men.60-64` | 186,500 | 11,675 | 11,566 | 0.68 |
| `people.men.65-69` | 171,200 | 11,140 | 11,062 | 0.66 |
| `people.men.70-74` | 155,400 | 9,430 | 9,391 | 0.71 |
| `people.men.75-79` | 116,800 | 7,056 | 7,027 | 0.71 |
| `people.men.80-84` | 58,700 | 4,148 | 4,143 | 0.61 |
| `people.men.85+` | 62,200 | 3,010 | 3,002 | 0.89 |
| `people.women.0-4` | 440,200 | 9,854 | 8,930 | 1.70 |
| `people.women.5-9` | 446,000 | 12,096 | 10,926 | 1.40 |
| `people.women.10-14` | 418,400 | 12,757 | 11,545 | 1.25 |
| `people.women.15-19` | 379,200 | 12,623 | 11,484 | 1.15 |
| `people.women.20-24` | 352,500 | 9,878 | 8,847 | 1.40 |
| `people.women.25-29` | 323,100 | 11,421 | 10,898 | 1.17 |
| `people.women.30-34` | 307,100 | 14,042 | 13,787 | 0.93 |
| `people.women.35-39` | 298,700 | 15,149 | 14,976 | 0.84 |
| `people.women.40-44` | 285,200 | 15,162 | 15,048 | 0.81 |
| `people.women.45-49` | 280,800 | 13,769 | 13,683 | 0.88 |
| `people.women.50-54` | 258,000 | 12,651 | 12,544 | 0.88 |
| `people.women.55-59` | 217,600 | 12,038 | 11,936 | 0.77 |
| `people.women.60-64` | 204,400 | 13,023 | 12,904 | 0.67 |
| `people.women.65-69` | 194,900 | 12,686 | 12,575 | 0.66 |
| `people.women.70-74` | 182,600 | 10,924 | 10,858 | 0.72 |
| `people.women.75-79` | 144,500 | 8,452 | 8,418 | 0.74 |
| `people.women.80-84` | 79,500 | 5,306 | 5,291 | 0.65 |
| `people.women.85+` | 99,600 | 4,512 | 4,494 | 0.95 |
| `households.size.1` | 652,433 | 44,519 | 44,519 | 0.63 |
| `households.size.2` | 774,764 | 53,900 | 53,900 | 0.62 |
| `households.size.3` | 423,407 | 26,452 | 26,452 | 0.69 |
| `households.size.4` | 464,797 | 23,380 | 23,380 | 0.86 |
| `households.size.5` | 399,492 | 10,668 | 10,668 | 1.62 |
| `households.size.6` | 186,409 | 4,141 | 4,141 | 1.94 |
| `households.size.7+` | 164,028 | 2,297 | 2,297 | 3.08 |
| `families.children.1` | 382,889 | 24,025 | 23,692 | 0.68 |
| `families.children.2` | 393,128 | 19,729 | 19,690 | 0.86 |
| `families.children.3` | 276,205 | 7,311 | 7,305 | 1.63 |
| `families.children.4` | 115,980 | 2,351 | 2,350 | 2.13 |
| `families.children.5` | 52,406 | 621 | 621 | 3.65 |
| `families.children.6+` | 58,875 | 299 | 299 | 8.50 |
| `families.children.6` | 27,828 | 201 | 201 | 5.98 |
| `families.children.7+` | 31,047 | 98 | 98 | 13.68 |
| `families.children_total` | 3,133,834 | 53,976 | 42,126 | 1.35 |
| `families.type.lone_parent_youngest_0_17` | 142,420 | 15,092 | 14,740 | 0.40 |
| `families.type.couple_youngest_0_17` | 1,130,511 | 39,162 | 39,068 | 1.24 |
| `families.type.couple_no_children` | 628,748 | 41,082 | 40,980 | 0.66 |
| `employees.men.up-to-min-wage` | 684,195 | 34,249 | 27,689 | 0.93 |
| `employees.men.min-wage-to-75pct-avg` | 376,522 | 28,014 | 23,516 | 0.82 |
| `employees.men.75pct-to-100pct-avg` | 247,429 | 22,508 | 20,833 | 0.86 |
| `employees.men.1-to-2x-avg` | 507,767 | 34,516 | 30,088 | 0.88 |
| `employees.men.2-to-3x-avg` | 187,185 | 13,205 | 11,476 | 1.01 |
| `employees.men.3-to-4x-avg` | 81,759 | 5,924 | 5,057 | 1.04 |
| `employees.men.over-4x-avg` | 68,850 | 3,836 | 3,227 | 1.10 |
| `wages.men` | 393,585,829,584 | 92,531 | 36,565 | 0.89 |
| `employees.women.up-to-min-wage` | 927,401 | 43,264 | 36,259 | 0.97 |
| `employees.women.min-wage-to-75pct-avg` | 502,808 | 28,979 | 24,769 | 1.08 |
| `employees.women.75pct-to-100pct-avg` | 268,164 | 19,775 | 18,122 | 1.06 |
| `employees.women.1-to-2x-avg` | 411,185 | 23,895 | 20,707 | 1.05 |
| `employees.women.2-to-3x-avg` | 84,919 | 6,985 | 6,042 | 0.87 |
| `employees.women.3-to-4x-avg` | 22,347 | 2,682 | 2,272 | 0.64 |
| `employees.women.over-4x-avg` | 15,643 | 1,564 | 1,336 | 0.62 |
| `wages.women` | 264,895,604,352 | 87,175 | 33,321 | 0.90 |
| `workers.self_employed` | 639,235 | 43,984 | 38,414 | 1.07 |
| `workers.all_workers` | 4,842,635 | 129,303 | 105,422 | 0.98 |

## Large families after the `no_cap` fit

| Children | Source households | Effective, counted by families | Weight held by top 10 | Weight held by top 50 | Source households holding half | Mean families each stands for |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 2,351 | 2,203 | 0.9% | 3.6% | 942 | 49 |
| 5 | 621 | 609 | 2.2% | 10.0% | 279 | 84 |
| 6+ | 299 | 296 | 4.0% | 18.9% | 139 | 197 |
| 6 | 201 | 199 | 5.8% | 27.6% | 94 | 193 |
| 7+ | 98 | 97 | 11.7% | 54.1% | 46 | 204 |

| Children and cell | Source households | Effective households | Share of these families | Mean parents' wages, NIS a month | Cell limits |
|---|---:|---:|---:|---:|---:|
| 4: All | 2,351 | 2,211 | 100.0% | 17,529 | meets |
| 4: No parent has wages | 444 | 375 | 12.9% | 0 | no wages: suppressed |
| 4: One parent has wages | 1,256 | 1,130 | 48.1% | 15,158 | meets |
| 4: Both parents have wages | 934 | 855 | 39.0% | 26,231 | meets |
| 4: Parents' wages up to the average wage | 1,134 | 981 | 40.0% | 6,775 | meets |
| 4: Parents' wages 1 to 2 average wages | 843 | 714 | 25.3% | 20,129 | meets |
| 4: Parents' wages above 2 average wages | 687 | 569 | 21.8% | 44,569 | meets |
| 4: Lone parent | 489 | 463 | 20.2% | 5,056 | meets |
| 5: All | 621 | 609 | 100.0% | 15,624 | meets |
| 5: No parent has wages | 144 | 126 | 16.2% | 0 | no wages: suppressed |
| 5: One parent has wages | 371 | 348 | 54.2% | 15,507 | meets |
| 5: Both parents have wages | 195 | 184 | 29.6% | 24,410 | meets |
| 5: Parents' wages up to the average wage | 321 | 290 | 42.8% | 6,561 | meets |
| 5: Parents' wages 1 to 2 average wages | 209 | 185 | 23.4% | 20,613 | meets |
| 5: Parents' wages above 2 average wages | 149 | 127 | 17.6% | 45,442 | meets |
| 5: Lone parent | 142 | 140 | 23.5% | 3,830 | meets |
| 6+: All | 299 | 296 | 100.0% | 13,726 | meets |
| 6+: No parent has wages | 70 | 63 | 18.0% | 0 | no wages: suppressed |
| 6+: One parent has wages | 204 | 194 | 62.4% | 14,871 | meets |
| 6+: Both parents have wages | 61 | 58 | 19.6% | 22,696 | misses |
| 6+: Parents' wages up to the average wage | 167 | 153 | 47.2% | 6,729 | meets |
| 6+: Parents' wages 1 to 2 average wages | 87 | 77 | 20.4% | 20,685 | misses |
| 6+: Parents' wages above 2 average wages | 58 | 50 | 14.3% | 44,134 | misses |
| 6+: Lone parent | 57 | 57 | 19.0% | 3,942 | misses |
| 7+: All | 98 | 97 | 100.0% | 11,216 | misses |
| 7+: No parent has wages | 30 | 27 | 24.1% | 0 | no wages: suppressed |
| 7+: One parent has wages | 66 | 63 | 60.6% | 13,300 | misses |
| 7+: Both parents have wages | 15 | 15 | 15.3% | 20,659 | misses |
| 7+: Parents' wages up to the average wage | 54 | 49 | 45.5% | 5,932 | misses |
| 7+: Parents' wages 1 to 2 average wages | 25 | 23 | 20.8% | 21,338 | misses |
| 7+: Parents' wages above 2 average wages | 11 | 10 | 9.6% | 42,632 | misses |
| 7+: Lone parent | 23 | 23 | 22.8% | 2,281 | misses |

## Large families after the `thinned` fit

| Children | Source households | Effective, counted by families | Weight held by top 10 | Weight held by top 50 | Source households holding half | Mean families each stands for |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1,482 | 1,222 | 1.8% | 7.9% | 480 | 78 |
| 5 | 621 | 584 | 2.9% | 12.4% | 250 | 84 |
| 6+ | 299 | 292 | 4.4% | 20.5% | 132 | 196 |
| 6 | 201 | 196 | 6.5% | 29.8% | 89 | 190 |
| 7+ | 98 | 96 | 12.4% | 56.2% | 44 | 208 |

| Children and cell | Source households | Effective households | Share of these families | Mean parents' wages, NIS a month | Cell limits |
|---|---:|---:|---:|---:|---:|
| 4: All | 1,482 | 1,224 | 100.0% | 18,567 | meets |
| 4: No parent has wages | 277 | 196 | 11.4% | 0 | no wages: suppressed |
| 4: One parent has wages | 788 | 610 | 47.5% | 15,415 | meets |
| 4: Both parents have wages | 597 | 489 | 41.1% | 27,368 | meets |
| 4: Parents' wages up to the average wage | 745 | 544 | 40.3% | 6,727 | meets |
| 4: Parents' wages 1 to 2 average wages | 541 | 395 | 24.6% | 19,891 | meets |
| 4: Parents' wages above 2 average wages | 411 | 312 | 23.7% | 46,254 | meets |
| 4: Lone parent | 312 | 253 | 20.2% | 5,334 | meets |
| 5: All | 621 | 584 | 100.0% | 16,341 | meets |
| 5: No parent has wages | 144 | 119 | 15.9% | 0 | no wages: suppressed |
| 5: One parent has wages | 371 | 330 | 53.9% | 15,611 | meets |
| 5: Both parents have wages | 195 | 176 | 30.2% | 26,266 | meets |
| 5: Parents' wages up to the average wage | 322 | 275 | 42.6% | 6,532 | meets |
| 5: Parents' wages 1 to 2 average wages | 209 | 176 | 22.5% | 20,524 | meets |
| 5: Parents' wages above 2 average wages | 148 | 120 | 19.0% | 47,060 | meets |
| 5: Lone parent | 142 | 136 | 23.6% | 3,976 | meets |
| 6+: All | 299 | 292 | 100.0% | 13,740 | meets |
| 6+: No parent has wages | 70 | 62 | 18.1% | 0 | no wages: suppressed |
| 6+: One parent has wages | 204 | 192 | 61.9% | 14,795 | meets |
| 6+: Both parents have wages | 61 | 58 | 20.0% | 22,894 | misses |
| 6+: Parents' wages up to the average wage | 167 | 150 | 46.8% | 6,689 | meets |
| 6+: Parents' wages 1 to 2 average wages | 87 | 76 | 20.6% | 20,636 | misses |
| 6+: Parents' wages above 2 average wages | 57 | 48 | 14.5% | 43,792 | misses |
| 6+: Lone parent | 57 | 56 | 19.0% | 4,021 | misses |
| 7+: All | 98 | 96 | 100.0% | 11,239 | misses |
| 7+: No parent has wages | 30 | 27 | 24.3% | 0 | no wages: suppressed |
| 7+: One parent has wages | 66 | 62 | 60.1% | 13,352 | misses |
| 7+: Both parents have wages | 15 | 15 | 15.7% | 20,544 | misses |
| 7+: Parents' wages up to the average wage | 54 | 49 | 45.0% | 5,943 | misses |
| 7+: Parents' wages 1 to 2 average wages | 25 | 23 | 20.9% | 21,241 | misses |
| 7+: Parents' wages above 2 average wages | 11 | 10 | 9.8% | 41,945 | misses |
| 7+: Lone parent | 23 | 23 | 22.6% | 2,318 | misses |
