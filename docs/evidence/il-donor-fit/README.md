# Can the US donor stand in for Israel's households?

**Not at New Zealand's settings.** The donor meets 56 of 58 Israeli totals, but families with five children end 17.7% short and families with six or more end 64.7% short. New Zealand's cap on weights stops the solver there. The effective sample and the weight ratio both pass.

**A thinned donor passes the three limits tested here.** It keeps every household with a family of five or more children and a random share of the rest. That removes the obstacle for the fitted totals, but it adds no large families, and it doesn't fix the totals we held out:

- Lone parents come out at about twice the published number.
- Women aged 30-34 come out 30% too high.
- Women earning two to three times the average wage come out 37% too low. Our wage map causes that miss, not the donor.

So the donor can match the totals it is fitted to. It isn't ready for an Israeli build. Results for families with six or more children rest on 299 US source households, and those with seven or more on 98. Some of those are the same household interviewed twice. We estimate 272 and 88 distinct households.

This is a test, not a country build. It uses no tax or benefit rules and supports no policy result.

## Result

| | `nz` | `no_cap` | `cap_10` | `thinned` |
|---|---:|---:|---:|---:|
| Source households used | 165,357 | 165,357 | 165,357 | 38,653 |
| Effective source households (at least 4,000) | 102,432 pass | 104,802 pass | 105,080 pass | 30,777 pass |
| Largest over median weight (at most 5) | 4.88 pass | 17.73 **fail** | 15.44 **fail** | 3.68 pass |
| Fitted totals within 5% | 56 of 58 **fail** | 58 of 58 pass | 58 of 58 pass | 58 of 58 pass |
| Fitted age cells within 2% | 31 of 31 | 31 of 31 | 31 of 31 | 31 of 31 |

The limits are three of New Zealand's release checks, from `nz/checks.json`. A build would face the others too. [`plan.json`](outputs/plan.json) records them. The 2% row is New Zealand's stricter age limit, shown for reference.

- `nz` uses New Zealand's settings unchanged: 3,000 epochs, learning rate 0.05, a cap of 3 times the start weight and the same penalty.
- `no_cap` removes the cap.
- `cap_10` sets the cap to 10.
- `thinned` uses New Zealand's settings on the thinned donor.

We declared all four in [`runs.json`](outputs/runs.json) after measuring support and before running any fit. The support file lists every total at its start weight, the held-out ones included, so we had seen those starting values when we declared `no_cap`, `cap_10` and `thinned`. None of the three targets a held-out total. After declaring the runs and before the full fits, we ran `nz` and `thinned` on a 10% sample of the donor to check the code. We didn't change the declared runs afterwards.

## Does support or the cap bind?

The cap binds first. Families with six or more children need 8.5 times their start weight on average, and families with five need 3.6 times. The cap allows 3. In the `nz` run, 99.9% of households with five or more children sit at it.

Without the cap, every total fits. The largest weight is then 17.7 times the median, against a limit of 5. The cause is the mix of families. Families with six or more children are 0.5% of the donor's families with children and 4.6% of Israel's, so each needs far more weight than the median household. The number of source households isn't the cause: `thinned` has the same 299 and passes. Without those 299, `no_cap` still reaches 8.4 times the median. [`explanations.json`](outputs/explanations.json) holds these figures.

The 299 matter for something else. They limit how much detail anyone can report about large families.

No handful of households dominates. In the `no_cap` run:

| Children | Source households | Effective | Weight held by top 10 | Weight held by top 50 | Families each stands for |
|---|---:|---:|---:|---:|---:|
| 4 | 2,351 | 2,203 | 0.9% | 3.6% | 49 |
| 5 | 621 | 609 | 2.2% | 10.0% | 84 |
| 6 or more | 299 | 296 | 4.0% | 18.9% | 197 |
| 7 or more | 98 | 97 | 11.7% | 54.1% | 204 |

Thinning passes the weight ratio by raising the weight of ordinary households, not by adding large families. Each source household with six or more children still stands for about 196 families.

New Zealand suppresses a reported cell with fewer than 100 effective source households. Under that floor, families with seven or more children are too few to report at all. Families with six or more can be reported in total, but most splits by parents' wages are too thin. [`tables.md`](outputs/tables.md) lists each cell.

## Held-out totals

We chose 18 totals to hold out before measuring support or fitting. None was a target of its own, but fitted inputs bear on eight of them:

- **Families with 6 and with 7 or more children** add up to the fitted total for 6 or more. Only the split is held out.
- **Children in families** is nearly fixed by the fitted family counts.
- **The two wage bands** sit inside the fitted wage total for each sex. Both bands' national shares also set the wage map.
- **The three median wages** follow from the same survey's bands, which set the wage map.

Errors after the fit:

| Total | Target | `nz` | `no_cap` | `cap_10` | `thinned` |
|---|---:|---:|---:|---:|---:|
| Men 10-14 | 440,000 | -48.7% | -11.0% | -10.8% | -12.0% |
| Men 45-49 | 272,400 | -13.4% | -19.7% | -19.1% | -19.3% |
| Men 80-84 | 58,700 | +25.0% | +3.7% | +2.8% | +2.2% |
| Women 30-34 | 307,100 | +35.5% | +30.2% | +29.3% | +30.4% |
| Women 65-69 | 194,900 | +28.8% | +12.6% | +11.8% | +14.6% |
| Families with 6 children | 27,828 | -49.8% | +39.7% | +38.3% | +37.0% |
| Families with 7 or more children | 31,047 | -78.1% | -35.5% | -36.3% | -34.4% |
| Children in families | 3,133,834 | -10.2% | -0.8% | -0.8% | -0.7% |
| Lone parents, youngest child 0-17 (raised) | 142,420 | +102.0% | +108.7% | +108.9% | +109.1% |
| Couples, youngest child 0-17 (raised) | 1,130,511 | -16.4% | -13.4% | -13.2% | -13.2% |
| Couples with no children at home (raised) | 628,748 | +2.7% | +2.7% | +2.2% | +3.1% |
| Male employees, 75% to 100% of the average wage (share times count) | 247,429 | -10.2% | -11.3% | -11.8% | -11.3% |
| Female employees, 2 to 3 times the average wage (share times count) | 84,919 | -35.4% | -36.5% | -35.9% | -36.6% |
| Median wage, all | 8,551 | -0.8% | -0.8% | -0.9% | -1.0% |
| Median wage, men | 10,323 | -1.4% | -1.4% | -1.7% | -1.4% |
| Median wage, women | 7,278 | -0.4% | -0.4% | -0.7% | -0.5% |
| Self-employed people, National Insurance definition | 639,235 | -15.0% | -16.8% | -17.0% | -17.5% |
| All workers | 4,842,635 | -4.3% | -5.0% | -5.0% | -4.9% |

The bureau didn't publish the three rows marked "raised". It prints 138,400, 1,098,600 and 611,000. We raise them by 1.029 to cover people outside its survey. The two rows marked "share times count" are a printed share times a printed count. Median wages are in NIS a month.

The self-employed row compares two definitions. National Insurance counts people who pass its hours and income tests. The donor count takes in anyone with self-employment income, losses included.

**The wage-band misses come from our wage map.** The map spreads wages evenly inside each band below the top one, so its mean is 13,324 NIS a month where the survey prints 12,511. The fit has to meet the published wage total, and the six other bands are pinned near their counts, so the solver cuts the seventh. That alone forces errors of -12.0% for men and -36.0% for women in `no_cap`. The run gives -11.3% and -36.5%. Fitting all seven bands with the same map would leave women's wages 4.6% too high, close to the 5% limit. An Israeli build should correct the map's means inside each band and then fit every band.

Under `thinned`, four of the five age cells left out of the fit miss by 12% to 30%. A build should fit every age cell it reports, and family type.

## Totals and year

All totals are for 2024. It is the latest year with published figures for every fitted family of totals, including wages by band and sex. No figure is moved between years.

| Fitted totals | Cells | Publisher |
|---|---:|---|
| Israelis by sex and five-year age band | 31 | Central Bureau of Statistics, Statistical Abstract of Israel 2025 (no. 76), table 2.3 |
| Households by size, 1 to 7 or more | 7 | Central Bureau of Statistics, Statistical Abstract of Israel 2025 (no. 76), table 2.43 |
| Families by children under 18, 1 to 6 or more | 6 | National Insurance Institute, table 6.2.1 |
| Employees by sex and wage band | 12 | National Insurance Institute, survey 326, tables 33 and 42 |
| Total wages by sex | 2 | National Insurance Institute, survey 326, table 33 |

[`plan.json`](outputs/plan.json) gives each figure as printed, with its link, location, file hash and retrieval date.

## How US records map to Israeli concepts

- **People.** Everyone in the donor stands for an Israeli resident. Foreign residents are left out. The donor's ages stop at 85, so the top band is 85 or over.
- **Households.** The survey's households hold 2.8% fewer people than the population table. We raise the household counts and the held-out family types by 1.029 to cover everyone. This assumes that people outside the survey live in households of the same size mix.
- **Families.** An adult, their co-resident partner and their children under 18, built by the shared benefit-unit code. A child with no parent at home joins the household head's family.
- **Wages.** Each earner aged 17 or over takes the Israeli wage at the same rank. The bands come from survey 326, and a Pareto tail fitted to the top three bands covers the open top. This is New Zealand's method. One map covers both sexes, so the fit has to reproduce the gap between men and women.
- **Minimum wage.** The survey doesn't print the yearly minimum wage behind its lowest band. We use 5,802.95 NIS a month, the average of 2024's two rates weighted by months.
- **Start weights.** Each source household starts equal, and its copies share that weight, as in New Zealand's build. Support counts merge the copies.

## What this doesn't show

- **Israel's population groups.** The donor can't identify Arab or Haredi households, so the test doesn't show whether the fit holds within either group.
- **Wages of large families.** We had no published Israeli wages by number of children, so nothing checks them. In the `thinned` run, parents with six or more children average 13,740 NIS a month between them, and 18% have no wages.
- **Lone parents.** The US share starts above Israel's 11% in every survey year. The 2023 records also carry no line for cohabiting partners, so some couples there read as lone parents: 33% of families with children in 2023, against 25% to 26% in 2024 and 2025.
- **Independent households.** Source households are counted by survey year, as in New Zealand's gate. A household interviewed in two years counts twice. Matching households across years by sex and age suggests that 27 of the 299 with six or more children are repeats, and 10 of the 98 with seven or more. That leaves about 272 and 88 distinct households. The match misses households whose members changed.
- **Other random draws.** `thinned` uses one draw with a fixed seed. We didn't test others.

## Files and reproduction

| | |
|---|---|
| Donor | `microcosm_us_2024.h5`, sha256 `e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864`, New Zealand's pin |
| Fits run | 23 December 2026, at commit `ee34d092a8` |
| Calibrator | `microcosm.calibrate.calibrate`, unmodified |

Each `outputs/fit-<run>.json` carries its own stamp: commit, script and input hashes, package versions, time and settings. [`tables.md`](outputs/tables.md) holds the full tables. Every output is an aggregate. The cache of donor records must stay outside the repository.

`make_plan.py` reads two files of extracted figures that aren't in this repository. `plan.json` holds everything it took from them, so the later steps don't need them.

```bash
cd docs/evidence/il-donor-fit/scripts
python donor.py --donor <microcosm_us_2024.h5> --cache <folder outside the repository>
python support.py --cache <folder>
python fit.py --cache <folder> --run nz    # then no_cap, cap_10 and thinned
python explain.py --cache <folder>
python report.py
```
