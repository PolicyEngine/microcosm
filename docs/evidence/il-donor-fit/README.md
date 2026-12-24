# Can US records stand in for Israeli households?

**For the totals we fit, yes. For mothers' employment, who lone parents are, and the income of lone parents and large families, no.**

We reweighted the US household file that New Zealand's build uses until it matched Israeli totals for 2024. We ran two rounds. In round two it matched all 75 totals within 2%, in each of ten random draws, and passed the three limits tested here.

We then compared it with 33 figures of other kinds, on six topics. The fitted totals don't fix any of them. The plan we committed before the fit set a rule: "US records can stand in for a topic if every held-out total in it passes." A figure has to pass in every draw. **One topic of six passes**, and it has only one figure. Over all topics, 13 of the 33 figures pass.

| Topic | Figures that pass | Result |
|---|---:|---:|
| Earners in the family | 1 of 5 | **fail** |
| Income by kind of family | 0 of 4 | **fail** |
| Older people living alone | 1 of 1 | pass |
| Mothers' employment | 2 of 9 | **fail** |
| Employment in the household | 8 of 10 | **fail** |
| Who lone parents are | 1 of 4 | **fail** |

† marks our division of two printed figures.

- **Mothers of large families work far too little.** In the file 51% of women with four or more children under 15 are employed. In Israel 73%† are.
- **Lone parents are the wrong people.** In the file 37% are under 35, against 14%† in Israel. They have 2.4 children each, against 1.7†. Their income, compared with that of all families with children, is too low.
- **Large families' income is too high.** Compared with that of families with one to three children, it is 10% too high for families with four or more children and 17% for families with five or more.
- **Employment in the household fails the rule, but narrowly.** Eight of 10 figures pass. One that misses, the share of working households with one employed person, passes in 9 of 10 draws. The other, the average number of children in households with children and three or more employed people, is 18% too high. In the file 5.1% of children live in a household with no employed person. Israel's figure is 5.2%. We think the number of employed people in a household is still usable. That is our reading of the results, not the rule's.
- **Very large families are too few to report.** Only 98 US source households have seven or more children.

This is a test, not a country build. It uses no tax or benefit rules and supports no policy result. It checks nothing beyond the figures listed here.

## What an Israeli build could and couldn't report

A build on this population alone could report:

- the totals it is fitted to: people by age and sex, households by size, families by type and by number of children, and employees by sex and wage band
- the number of families with five children, and with six or more
- the share of people aged 65 or over who live alone, the one topic that passes the rule. The poverty report may count some who live with grown children
- how many employed people households have, to within about 3 points, with a note that this topic fails the rule

It couldn't report:

- mothers' employment by number of children or by the youngest child's age
- anything that depends on lone parents' age, number of children or income
- the income of large families, which comes out about 10% to 17% too high against small ones on average
- families with seven or more children, or most splits of families with six or more by parents' wages
- Arab or Haredi households, which US records can't identify

A build could also fit mothers' employment by number of children, and lone parents by age and number of children. We haven't tested whether that works. It would then need other figures to hold out.

## Round two

### What changed from round one

- **Every published cell is fitted.** Round one left out 18 totals. Round two fits every age band by sex, every wage band by sex, families with six and with seven or more children apart, five family types, and self-employed people and all workers by sex. It fits 75 totals.
- **The wage map has the right mean.** Round one's map ran 6.5% above the published mean wage. The new one keeps the published share of each band and passes through the published median. It bends wages inside each band until the mean equals the published 12,511 NIS a month. If every band fits, its wage total lands within 1% of the published one for each sex.
- **The file is thinned a little more.** It keeps every household with a family of five or more children and a random share of the rest, about 24,000 of 165,357 source households. Round one's rate would have left families with seven or more children needing about 4 times their start weight, above New Zealand's cap of 3.
- **Ten draws, not one.** We declared the ten random seeds in advance.

The solver settings are New Zealand's, unchanged. We committed [`retest-plan.json`](outputs/retest-plan.json) before any round-two fit and before computing any of its 33 held-out measures on the file. It gives the wage map, the fit list, the held-out list and the pass marks. It also lists what we had already seen, including all of round one's results. That list leaves one thing out. It names our count of people by current employment status, but a script had also cross-tabulated current employment against yearly wages for people aged 15 or over. Neither is a held-out figure.

### The fit

| | Limit | Ten draws |
|---|---:|---:|
| Effective source households | at least 4,000 | 16,834 to 17,236 |
| Largest over median weight | at most 5 | 3.77 to 3.93 |
| Fitted totals within 5% | all 75 | 75 in every draw |
| Largest error in any fitted total | | 1.8% |
| Fitted age cells within 2% | | 36 of 36 in every draw |

The limits are three of New Zealand's release checks. A build would face the others too.

### The held-out figures

A percentage passes if it is within 3 points and within a quarter of the published figure. A ratio or average passes if it is within 10%. Every draw has to pass. A topic passes if all its figures do. The marks and the rule are our choice, made before the fit. New Zealand has none of this kind.

Sixteen of the 33 figures are printed. The 17 marked † are our division of two printed figures.

The last column answers whether a fitted total bears on the figure. It is the share of the figure's variation across households that the fitted columns explain. At 100% the fitted totals would fix it. The highest here is 74%. The plan says in words, for each figure, which fitted totals bear on it.

| Figure | Israel | Before the fit | After, mean | After, range | Mark | Pinned |
|---|---:|---:|---:|---:|---:|---:|
| No earner, head aged 25-64 | 8.5% | 12.0% | 7.9% | 7.7% to 8.4% | pass | 31% |
| One earner, head aged 25-64 | 39.9% | 54.2% | 48.8% | 48.4% to 49.5% | **fail** | 31% |
| Two or more earners, head aged 25-64 | 51.6% | 33.8% | 43.3% | 42.7% to 43.8% | **fail** | 58% |
| One earner, all families | 38.7% | 49.0% | 49.1% | 48.6% to 49.5% | **fail** | 31% |
| Two or more earners, all families | 39.3% | 23.6% | 28.0% | 27.8% to 28.2% | **fail** | 74% |
| 4 or more children, over 1 to 3 children | 0.75† | 0.85 | 0.82 | 0.77 to 0.90 | **fail** (6 of 10 draws pass) | 12% |
| 5 or more children, over 1 to 3 children | 0.63† | 0.79 | 0.74 | 0.71 to 0.82 | **fail** | 8% |
| Lone parents, over all families with children | 0.58† | 0.35 | 0.32 | 0.30 to 0.34 | **fail** | 3% |
| One earner, over two or more earners | 0.39† | 0.37 | 0.34 | 0.34 to 0.35 | **fail** | 21% |
| People aged 65 or over living alone | 38.2% | 41.9% | 39.8% | 39.3% to 40.5% | pass | 49% |
| Women with no child under 15 | 50.0%† | 47.9% | 56.4% | 55.8% to 56.8% | **fail** | 56% |
| Mothers of 1 child under 15 | 78.6%† | 73.9% | 77.9% | 76.5% to 79.0% | pass | 6% |
| Mothers of 2 | 80.0%† | 72.8% | 77.3% | 76.3% to 78.2% | **fail** (7 of 10 draws pass) | 6% |
| Mothers of 3 | 78.5%† | 64.7% | 69.9% | 68.4% to 71.1% | **fail** | 5% |
| Mothers of 4 or more | 72.6%† | 49.3% | 51.4% | 50.5% to 53.4% | **fail** | 8% |
| Mothers, youngest child 0-1 | 74.9%† | 56.9% | 62.1% | 60.3% to 63.0% | **fail** | 7% |
| Mothers, youngest child 2-4 | 76.9%† | 64.3% | 69.8% | 68.0% to 71.4% | **fail** | 7% |
| Mothers, youngest child 5-9 | 80.7%† | 71.5% | 76.8% | 75.6% to 78.5% | **fail** (3 of 10 draws pass) | 6% |
| Mothers, youngest child 10-14 | 80.0%† | 76.5% | 80.8% | 79.2% to 81.7% | pass | 4% |
| Households with an employed person | 79.4% | 75.2% | 79.6% | 79.3% to 79.9% | pass | 52% |
| One employed, of those | 41.0% | 46.8% | 38.4% | 37.9% to 38.9% | **fail** (9 of 10 draws pass) | 30% |
| Two employed, of those | 43.2% | 42.4% | 45.1% | 44.6% to 45.6% | pass | 19% |
| Three or more employed, of those | 15.7% | 10.8% | 16.5% | 15.9% to 16.9% | pass | 44% |
| Households with children, with an employed person | 95.5% | 93.0% | 95.9% | 95.7% to 96.1% | pass | 8% |
| Children in households with no employed person | 5.2% | 7.4% | 5.1% | 4.8% to 5.3% | pass | 8% |
| Children with one employed person, of those with any | 31.5% | 41.0% | 32.9% | 32.3% to 33.8% | pass | 19% |
| Children per household, one employed person | 2.64 | 2.58 | 2.84 | 2.82 to 2.87 | pass | 39% |
| Children per household, two employed persons | 2.51 | 2.32 | 2.35 | 2.33 to 2.36 | pass | 42% |
| Children per household, three or more | 1.78 | 2.38 | 2.10 | 2.08 to 2.15 | **fail** | 29% |
| Lone parents who are women | 82.0%† | 82.7% | 83.0% | 80.7% to 84.3% | pass | 7% |
| Lone parents aged up to 34 | 13.9%† | 32.9% | 36.6% | 34.8% to 38.0% | **fail** | 8% |
| Lone parents aged 55 or over | 7.4%† | 9.0% | 10.6% | 9.7% to 11.5% | **fail** | 3% |
| Children under 18 per lone-parent family | 1.74† | 2.16 | 2.41 | 2.37 to 2.43 | **fail** | 22% |

Three points help to read the score of 13:

- **Some passes were there before the fit.** Seven figures pass at the start weights in every draw. Five of them still pass, so the fit added eight. The other two fail after it: women with no child under 15, and one-earner income.
- **The 33 figures are not independent.** The three shares by earners for heads aged 25 to 64 add up to 100%. So do the shares of households with one, two, and three or more employed people. Mothers are counted twice, by number of children and by age of the youngest.
- **Nothing on large families passes.** All three held-out figures on families or mothers with four or more children fail.

[`retest-tables.md`](outputs/retest-tables.md) has every fitted total, the support for each family cell and both follow-ups below.

### What the misses mean

**Mothers' employment.** This is the clearest failure. Both sources count a woman's own children under 15 and her current employment. The gap grows with the number of children: under 1 point for one child, 3 for two, 9 for three and 21 for four or more. The fit fixes how many women had wages in the year. It says nothing about which of them are mothers. Women without a child under 15 come out 6 points too high, which offsets the mothers.

**Lone parents.** The fit brings their number down to Israel's. No fitted total describes who they are. They were too young before the fit and stay so, and the fit raises their number of children further from Israel's.

The 2023 records carry no line for cohabiting partners, so some couples read as lone parents. After seeing the misses, we checked whether that explains them. We dropped the 2023 records and kept the saved weights of the rest, without a new fit. Lone parents under 35 are then 34% (Israel 14%†), with 2.5 children each (1.7†), and 50% of mothers of four or more are employed (73%†). The misses stay.

**Earners in the family, and one-earner income.** Here the family unit differs, so the five figures on earners and the one-earner ratio don't test the US records fairly. We found this after seeing the results. The poverty report implies about 3.58 million families. The fitted file has 4.55 million, because it counts a grown child who lives with a parent as a separate family. We joined such children to their parents and measured again:

| Figure | Israel | As declared | Grown children joined | Joined, draws within the mark |
|---|---:|---:|---:|---:|
| Families, millions | 3.58† | 4.55 | 3.61 | no mark |
| No earner, head aged 25-64 | 8.5% | 7.9% | 5.5% | 0 of 10 |
| One earner, head aged 25-64 | 39.9% | 48.8% | 40.4% | 10 of 10 |
| Two or more earners, head aged 25-64 | 51.6% | 43.3% | 54.2% | 7 of 10 |
| One earner, all families | 38.7% | 49.1% | 40.9% | 10 of 10 |
| Two or more earners, all families | 39.3% | 28.0% | 40.2% | 10 of 10 |
| 4 or more children, over 1 to 3 children | 0.75† | 0.82 | 0.81 | 7 of 10 |
| 5 or more children, over 1 to 3 children | 0.63† | 0.74 | 0.73 | 0 of 10 |
| Lone parents, over all families with children | 0.58† | 0.32 | 0.34 | 0 of 10 |
| One earner, over two or more earners | 0.39† | 0.34 | 0.41 | 10 of 10 |
| People aged 65 or over living alone | 38.2% | 39.8% | 36.0% | 10 of 10 |

The family unit explains most of the misses on earners, but not all. Joined, three of the five earner figures pass in every draw and a fourth in 7 of 10. The no-earner share, which passed as declared, falls to 5.5% against 8.5% and misses in every draw. So that pass isn't firm. The family unit doesn't explain the income of lone parents or large families. This check came after the fact, so the declared score stays at 13 of 33. The 3.58 million is our division. The report prints 1,234.2 thousand families that are poor on income before transfers and taxes, and says they are 34.5% of all families (appendix table 13, page 73).

**Income by kind of family.** The published income covers work, occupational pensions and capital. Ours covers work only, because we have no Israeli map for the rest. Part of the gap may come from that.

## Round one

Round one asked whether New Zealand's settings work as they stand. They don't. Families with five children end 17.7% short and families with six or more end 64.7% short, because the cap stops the solver at 3 times the start weight.

| | `nz` | `no_cap` | `cap_10` | `thinned` |
|---|---:|---:|---:|---:|
| Source households used | 165,357 | 165,357 | 165,357 | 38,653 |
| Effective source households (at least 4,000) | 102,432 pass | 104,802 pass | 105,080 pass | 30,777 pass |
| Largest over median weight (at most 5) | 4.88 pass | 17.73 **fail** | 15.44 **fail** | 3.68 pass |
| Fitted totals within 5% | 56 of 58 **fail** | 58 of 58 pass | 58 of 58 pass | 58 of 58 pass |
| Fitted age cells within 2% | 31 of 31 | 31 of 31 | 31 of 31 | 31 of 31 |

- `nz` uses New Zealand's settings unchanged: 3,000 epochs, learning rate 0.05, a cap of 3 times the start weight and the same penalty.
- `no_cap` removes the cap, and `cap_10` sets it to 10.
- `thinned` uses New Zealand's settings on a file that keeps every household with five or more children in a family and a random share of the rest.

**Why the cap binds.** Families with six or more children are 0.5% of the file's families with children and 4.6%† of Israel's. Each needs 8.5 times its start weight on average, far more than the median household. The number of source households isn't the cause: `thinned` has the same 299 with six or more children and passes. Without those 299, `no_cap` still reaches 8.4 times the median.

**What the 299 do limit is detail.** Some are the same household interviewed twice. Matching across survey years by sex and age suggests 27 repeats among the 299 with six or more children and 10 among the 98 with seven or more. That leaves about 272 and 88 distinct households. The match misses households whose members changed. New Zealand suppresses a cell with fewer than 100 effective source households. Thinning raises the weight of ordinary households. It adds no large families.

### Round one's held-out totals

We chose 18 totals to hold out before measuring support or fitting. None was a target of its own, but fitted inputs bear on ten of them:

- **Families with 6 and with 7 or more children** add up to the fitted total for 6 or more. Only the split is held out.
- **Couples and lone parents with a child under 18** add up to 1,272,931. The fitted counts by number of children add up to 1,279,483, almost the same. So only the split between them is held out. In `no_cap`, +109% for lone parents and -13% for couples are one miss, not two.
- **Children in families** is nearly fixed by the fitted family counts.
- **The two wage bands** sit inside the fitted wage total for each sex. Both bands' national shares also set the wage map.
- **The three median wages** follow from the same survey's bands, which set the wage map.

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

Three rows are marked "raised". The bureau prints 138,400, 1,098,600 and 611,000. We raise them by 1.029 to cover people outside its survey. The two rows marked "share times count" are a printed share times a printed count. Median wages are in NIS a month. The self-employed row compares two definitions: National Insurance counts people who pass its hours and income tests, and the file counts anyone with self-employment income, losses included. Round two fits that total too, so the same mismatch sits inside its fit.

**The wage-band misses came from our wage map, not the US records.** The map spread wages evenly inside each band below the top one, so its mean was 13,324 NIS a month where the survey prints 12,511. The fit has to meet the published wage total, and the six other bands are pinned near their counts, so the solver cut the seventh. That alone forces errors of -12.0% for men and -36.0% for women in `no_cap`. The run gave -11.3% and -36.5%. Round two corrects the map, and all 14 bands fit.

### What we had seen when we declared the runs

We declared the four runs in [`runs.json`](outputs/runs.json) after measuring support and before running any fit. The support file lists every total at its start weight, the held-out ones included, so we had seen those starting values when we declared `no_cap`, `cap_10` and `thinned`. None of the three targets a held-out total. Before the full fits, we ran `nz` and `thinned` on a 10% sample to check the code. We didn't change the declared runs afterwards.

## Totals and year

All fitted totals are for 2024. It is the latest year with published figures for every fitted family of totals. No figure is moved between years. In round two, 45 of the 75 are as printed. We work out the other 30 from printed figures: household counts, family types, wage bands, total wages and the two oldest age bands.

| Fitted totals | Round one | Round two | Publisher |
|---|---:|---:|---|
| Israelis by sex and five-year age band | 31 | 36 | Central Bureau of Statistics, Statistical Abstract of Israel 2025 (no. 76), table 2.3 |
| Households by size, 1 to 7 or more | 7 | 7 | the same abstract, table 2.43 |
| Families by type | held out | 5 | the same abstract, table 2.46 |
| Families by children under 18 | 6 | 7 | National Insurance Institute, table 6.2.1 |
| Employees by sex and wage band | 12 | 14 | National Insurance Institute, survey 326, tables 33 and 42 |
| Total wages by sex | 2 | 2 | National Insurance Institute, survey 326, table 33 |
| Self-employed people and all workers, by sex | held out | 4 | National Insurance Institute, survey 326, tables 1 and 81 |

Round two's held-out figures come from four publications:

- National Insurance Institute, poverty report 2024: earners, income, and older people living alone
- Central Bureau of Statistics, Labour Force Survey 2024, table 6.1: women's and mothers' employment. The table leaves out women in kibbutzim, in institutions, and living outside localities (Bedouin in the south). We don't make the same cut in the US file
- Central Bureau of Statistics, publication 1963, from the Labour Force Survey 2023: employment in the household. This is the only source for a year other than 2024
- Statistical Abstract of Israel 2025 (no. 76), table 2.47: lone parents

[`plan.json`](outputs/plan.json) and [`retest-plan.json`](outputs/retest-plan.json) give each figure as printed, with its link, location, file hash and retrieval date.

## How US records map to Israeli concepts

- **People.** Everyone in the file stands for an Israeli resident. Foreign residents are left out. The file's ages stop at 85, so the top band is 85 or over.
- **Households.** The survey's households hold 2.8% fewer people than the population table. We raise the household counts and the family types by 1.029 to cover everyone. This assumes that people outside the survey live in households of the same size mix.
- **Families.** An adult, their co-resident partner and their children under 18, built by the shared benefit-unit code. A child with no parent at home joins the household head's family. We leave out the bureau's 20,200 "other" families, such as siblings living alone, because the builder doesn't form them.
- **Wages.** Each earner aged 17 or over takes the Israeli wage at the same rank. The bands come from survey 326, and a Pareto tail fitted to the top three bands covers the open top. One map covers both sexes, so the fit has to reproduce the gap between men and women.
- **Minimum wage.** The survey doesn't print the yearly minimum wage behind its lowest band. We use 5,802.95 NIS a month, the average of 2024's two rates weighted by months.
- **Work.** The fit counts people with earnings at any time in the year, as National Insurance does. The held-out employment figures use current employment, as the Labour Force Survey does. The US survey asks once, in spring. The Israeli figures are yearly averages.
- **Start weights.** Each source household starts equal, and its copies share that weight, as in New Zealand's build. Support counts merge the copies.

## What this doesn't show

- **Israel's population groups.** The test doesn't show whether the fit holds among Arab or Haredi households.
- **Which count of lone parents is right.** The bureau's survey makes them 11.2%† of families with children. The poverty report's records make them 15.4%†. We fit the bureau's.
- **Cohabiting couples in the 2023 records.** Those records carry no line for cohabiting partners, so some couples read as lone parents: 33% of families with children in 2023, against 25% to 26% in 2024 and 2025. Dropping them after the fit doesn't remove round two's misses. We didn't test a fit without them.
- **Independent households.** Source households are counted by survey year, as in New Zealand's check, so a household interviewed twice counts twice.
- **Another donor.** We tested one US file. We compared it with no other source of records.

## Files and reproduction

| | |
|---|---|
| Donor | `microcosm_us_2024.h5`, sha256 `e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864`, New Zealand's pin |
| Round one | run 23 December 2026 at commit `ee34d092a8` |
| Round two | declared at commit `560a689f10`, run 23 December 2026 at commit `aa6aec6cf7` |
| Calibrator | `microcosm.calibrate.calibrate`, unmodified |

We first ran round two at its declaring commit. We ran it again after adding code to save the weights for the follow-up. Every result was identical. We later ran the follow-up again to add the check without the 2023 records and a better source for the number of families. Its earlier figures from the US file were unchanged. Before the first run we checked the code on one undeclared draw from a tenth of the file, and it printed no held-out figure.

Each fit file carries its own stamp: commit, script and input hashes, package versions and time. The hashes are of the scripts at that commit. The fit scripts write more than the tables use, so `trim_outputs.py` drops the rest from the committed files. It changes no number. [`tables.md`](outputs/tables.md), [`retest-tables.md`](outputs/retest-tables.md), [`explanations.json`](outputs/explanations.json) and [`retest-followup.json`](outputs/retest-followup.json) hold the figures quoted here. Every output is an aggregate. The cache of donor records and the saved weights must stay outside the repository.

`make_plan.py` and `retest_plan.py` read two files of extracted figures that aren't in this repository. The two plan files hold everything taken from them, so the later steps don't need them.

```bash
cd docs/evidence/il-donor-fit/scripts
python donor.py --donor <microcosm_us_2024.h5> --cache <folder outside the repository>
python support.py --cache <folder>
python fit.py --cache <folder> --run nz    # then no_cap, cap_10 and thinned
python explain.py --cache <folder>

python retest_donor.py --donor <microcosm_us_2024.h5> --cache <folder>
python retest_fit.py --cache <folder>
python retest_followup.py --cache <folder>

python trim_outputs.py
python report.py
python retest_report.py
```
