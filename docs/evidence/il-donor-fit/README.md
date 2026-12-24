# Can US records stand in for Israeli households?

**For the totals we fit, yes. For mothers' employment, who lone parents are, and the income of lone parents and large families, no.**

We reweighted the US household file that New Zealand's build uses until it matched Israeli totals for 2024. We ran two rounds. In round two it matched all 75 totals within 2%, in each of ten random draws. It passed New Zealand's limits on effective source households, on the largest weight and on the size of errors.

We then compared it with 33 figures of other kinds, on six topics. The fitted totals don't fix any of them. The plan we committed before the fit set a rule: "US records can stand in for a topic if every held-out total in it passes." A figure has to pass in every draw. **One topic of six passes**, and it has only one figure. Over all topics, 13 of the 33 figures pass.

| Topic | Figures that pass | Result |
|---|---:|---:|
| Earners in the family | 1 of 5 | **fail** |
| Income by kind of family | 0 of 4 | **fail** |
| Older people in one-person families | 1 of 1 | pass |
| Mothers' employment | 2 of 9 | **fail** |
| Employment in the household | 8 of 10 | **fail** |
| Who lone parents are | 1 of 4 | **fail** |

† marks our division of two printed figures.

- **Mothers of large families work far too little.** In the file 52% of women with four or more children under 15 are employed. In Israel 73%† are.
- **Lone parents are the wrong people.** In the file 38% are under 35, against 14%† in Israel. They have 2.4 children each, against 1.7†. Their income, compared with that of all families with children, is too low. Ours is income from work only, and the published figure also covers pensions and capital.
- **Large families' income is too high.** The same difference in definition applies here. Compared with the income of families with one to three children, theirs is 10% too high in families with four or more children and 17% too high in families with five or more.
- **Employment in the household fails the rule, but narrowly.** Eight of 10 figures pass. One that misses, the share of working households with one employed person, passes in 9 of 10 draws. The other, the average number of children in households with children and three or more employed people, is 18% too high. In the file 5.1% of children live in a household with no employed person. Israel's figure is 5.2%. We think the number of employed people in a household is still usable. That is our reading of the results, not the rule's.
- **Very large families are too few to report.** Only 98 US source households have seven or more children.

This is a test, not a country build. It uses no tax or benefit rules and supports no policy result. It checks nothing beyond the figures listed here.

## What an Israeli build could and couldn't report

A build on this population alone could report:

- the totals it is fitted to: people by age and sex, households by size, families by type, families by number of children up to a top group of six or more, and employees by sex and wage band
- how many employed people households have, to within about 3 points, with a note that this topic fails the rule

It couldn't report:

- how many older people live alone. The one topic that passes counts something else: people aged 65 or over with no partner and no child under 18 in their family. They can share a home with grown children, other relatives or roommates. We didn't test the number who live alone in a household. The pass isn't firm either: with grown children joined to their parents, the figure passes in 8 of 10 draws
- mothers' employment by number of children or by the youngest child's age
- anything that depends on lone parents' age, number of children or income
- the income of large families, which comes out about 10% to 17% too high against small ones on average
- parents' average wages by number of children. Families with two, three, four, five, and seven or more children each miss at least one of New Zealand's cell limits in at least one draw. [Parents' wages by family size](#parents-wages-by-family-size) has the detail
- families with seven or more children on their own
- Arab or Haredi households, which US records can't identify

A build could also fit mothers' employment by number of children, and lone parents by age and number of children. We haven't tested whether that works. It would then need other figures to hold out.

## Round two

### What changed from round one

- **It fits all 75 totals it declares.** Round one fitted 58 and left out 18. Round two fits every age band by sex, every wage band by sex, families with six and with seven or more children apart, five family types, and self-employed people and all workers by sex. It doesn't fit every published figure:
  - The three median wages aren't targets. In the ten draws the women's median comes out 3.9% to 5.3% below the published 7,278 NIS a month, and the men's 1.1% to 1.5% below 10,323. The overall median, which the wage map uses, comes out between 0.7% below 8,551 and 0.04% above it.
  - The total number of children in families isn't a target. The plan says it follows from the fitted family counts. The results don't give its error.
  - Families with six or more children, self-employed people and all workers are fitted through their parts.
  - The bureau's 20,200 "other" families are left out, because [the family builder doesn't form them](#how-us-records-map-to-israeli-concepts).
- **The wage map has the right mean.** In round one the file's earners had a mean wage of 13,324 NIS a month, 6.5% above the published 12,511. The map itself implies 13,329. The new map keeps the published share of each band and passes through the published median. It bends wages inside each band below the open top one until the mean it implies equals the published 12,511. At their start weights the ten draws have means of 12,497 to 12,501. We also fit the wage total of each sex. After the fit, men's is between 0.4% below and 0.1% above the published total, and women's between 0.1% below and 0.2% above.
- **The file is thinned a little more.** It keeps every household with a family of five or more children and a random share of the rest, about 24,000 of 165,357 source households. Round one's rate would have left families with seven or more children needing about 4 times their start weight, above New Zealand's cap of 3.
- **Ten draws, not one.** We declared the ten random seeds in advance.

The solver settings are New Zealand's, unchanged. We committed [`retest-plan.json`](outputs/retest-plan.json) before any round-two fit and before computing any of its 33 held-out measures on the file. It gives the wage map, the fit list, the held-out list and the pass marks. It also lists what we had already seen, including all of round one's results. That list leaves one thing out. It names our count of people by current employment status, but a script had also cross-tabulated current employment against yearly wages for people aged 15 or over. Neither is a held-out figure.

The plan has six other slips. We leave it as committed and correct them here:

- It says we fit the bureau's count of lone parents "as in round one". Round one held that count out.
- Its field `round_one_mean_nis_a_month`, 13,316.89, isn't round one's mean. It is the mean of evenly spread bands after round two's cut at the median.
- Its field `wage_total_if_every_band_fits_over_printed` gives 1.006 for men and 0.992 for women. That assumes men and women have the same mean wage inside each band. The plan doesn't say so, and the fit doesn't ensure it.
- It names one topic "Older people living alone". The figure counts older people in one-person families, and we use that name here.
- It says the women's median wage "follows closely from the fitted wage bands". It comes out 3.9% to 5.3% below the published one.
- It says the wage map "bends every band by one power". The open top band is unchanged.

### A correction made after the results

A review found a fault in how our code gave families a type. It came after every result was known. The code combined two facts that don't fit together: the children under 18 in a family, and whether anyone at home, of any age, named its head or partner as a parent. So it got three groups of families wrong:

- 1,498 couples raising a child under 18 also counted as childless.
- 1,978 families counted as having a youngest child of 18 or over. The child who named the parent was in fact under 18, and either belonged to another family or had a partner or child of their own.
- 284 families counted a grown child whom another family already counted.

That is 3,760 of the file's 474,054 families. They come from 1,864 of its 165,357 source households, or 1.1%. Each family now has one type, and each child counts once.

We ran every fit and follow-up again. The plans, pass marks, seeds and solver settings didn't change. Neither did the score: 13 of 33 figures and one topic of six pass, and they are the same ones. The largest move in a held-out percentage is 1.7 points, for lone parents aged up to 34 (36.6% before, 38.3% now). In round one a single total moved: couples with no children at home. The table "Before and after the family-type correction" in [`retest-tables.md`](outputs/retest-tables.md) sets the two versions side by side. [`family-fault.json`](outputs/family-fault.json) has the counts. With grown children joined to their parents, a [follow-up](#what-the-misses-mean) we also ran before, the older-people figure passes in 8 of 10 draws. It passed in all 10 before. The rest of this report gives only corrected figures.

### A second correction, to the cell check

A second review found two faults in how we checked the [cells of parents' wages](#parents-wages-by-family-size). We said we applied New Zealand's limits, but:

- We counted a source household once for each of its families in a cell. New Zealand counts it once. The effective size of some cells moves a little, but no cell's verdict changes for this reason. No cell crosses the limit of 100 in any draw of round two, or in the two runs of round one that report cells.
- We let cells with no wages pass limits on wages. New Zealand suppresses them. Families where no parent has wages now have their own label. Before, four of the seven such cells in round two read "meets". So did two of the four in each of those runs of round one.

The check now calls New Zealand's own code and reads its limits from its own file. We measured the cells again on the saved weights, with no new fit. Nothing outside the cells changed.

### The fit

| | Limit | Ten draws |
|---|---:|---:|
| Effective source households | at least 4,000 | 16,960 to 17,337 |
| Largest over median weight | at most 5 | 3.76 to 3.93 |
| Fitted totals within 5% | all 75 | 75 in every draw |
| Largest error in any fitted total | | 1.8% |
| Fitted age cells within 2% | all 36 | 36 in every draw |

These limits come from New Zealand's release checks. A build would face the others too, among them the [cell limits](#parents-wages-by-family-size), which many cells here miss.

### The held-out figures

A percentage passes if it is within 3 points and within a quarter of the published figure. A ratio or average passes if it is within 10%. Every draw has to pass. A topic passes if all its figures do. The marks and the rule are our choice, made before the fit. New Zealand has none of this kind.

Sixteen of the 33 figures are printed. The 17 marked † are our division of two printed figures.

The last column measures how closely a small change in the figure tracks the fitted totals. We take the figure's first-order response to each household's weight, at the fitted weights. The column is the share of its variation that the fitted columns explain. It is a local measure. A high value doesn't mean the fitted totals fix the figure. The highest here is 75%. The plan says in words, for each figure, which fitted totals bear on it.

| Figure | Israel | Before the fit | After, mean | After, range | Mark | Local link |
|---|---:|---:|---:|---:|---:|---:|
| No earner, head aged 25-64 | 8.5% | 12.0% | 7.9% | 7.6% to 8.4% | pass | 31% |
| One earner, head aged 25-64 | 39.9% | 54.2% | 48.5% | 48.1% to 49.3% | **fail** | 32% |
| Two or more earners, head aged 25-64 | 51.6% | 33.8% | 43.6% | 43.1% to 44.1% | **fail** | 59% |
| One earner, all families | 38.7% | 49.0% | 48.9% | 48.4% to 49.3% | **fail** | 31% |
| Two or more earners, all families | 39.3% | 23.6% | 28.2% | 28.0% to 28.5% | **fail** | 75% |
| 4 or more children, over 1 to 3 children | 0.75† | 0.85 | 0.82 | 0.77 to 0.90 | **fail** (6 of 10 draws pass) | 12% |
| 5 or more children, over 1 to 3 children | 0.63† | 0.79 | 0.74 | 0.70 to 0.83 | **fail** | 8% |
| Lone parents, over all families with children | 0.58† | 0.35 | 0.32 | 0.30 to 0.34 | **fail** | 3% |
| One earner, over two or more earners | 0.39† | 0.37 | 0.34 | 0.34 to 0.35 | **fail** | 21% |
| People aged 65 or over who are a one-person family | 38.2% | 41.9% | 39.4% | 38.7% to 40.2% | pass | 50% |
| Women with no child under 15 | 50.0%† | 47.9% | 56.4% | 55.8% to 56.9% | **fail** | 56% |
| Mothers of 1 child under 15 | 78.6%† | 73.9% | 77.9% | 76.4% to 78.9% | pass | 6% |
| Mothers of 2 | 80.0%† | 72.8% | 77.3% | 76.2% to 78.2% | **fail** (7 of 10 draws pass) | 6% |
| Mothers of 3 | 78.5%† | 64.7% | 69.9% | 68.5% to 71.2% | **fail** | 5% |
| Mothers of 4 or more | 72.6%† | 49.3% | 51.5% | 50.4% to 53.5% | **fail** | 8% |
| Mothers, youngest child 0-1 | 74.9%† | 56.9% | 62.1% | 60.1% to 63.0% | **fail** | 7% |
| Mothers, youngest child 2-4 | 76.9%† | 64.3% | 69.8% | 67.8% to 71.5% | **fail** | 7% |
| Mothers, youngest child 5-9 | 80.7%† | 71.5% | 76.9% | 75.8% to 78.6% | **fail** (3 of 10 draws pass) | 6% |
| Mothers, youngest child 10-14 | 80.0%† | 76.5% | 80.8% | 79.2% to 81.7% | pass | 4% |
| Households with an employed person | 79.4% | 75.2% | 79.7% | 79.3% to 80.0% | pass | 52% |
| One employed, of those | 41.0% | 46.8% | 38.4% | 38.0% to 38.8% | **fail** (9 of 10 draws pass) | 30% |
| Two employed, of those | 43.2% | 42.4% | 45.2% | 44.6% to 45.6% | pass | 19% |
| Three or more employed, of those | 15.7% | 10.8% | 16.4% | 15.9% to 16.8% | pass | 44% |
| Households with children, with an employed person | 95.5% | 93.0% | 95.9% | 95.6% to 96.2% | pass | 7% |
| Children in households with no employed person | 5.2% | 7.4% | 5.1% | 4.7% to 5.3% | pass | 8% |
| Children with one employed person, of those with any | 31.5% | 41.0% | 32.8% | 32.2% to 33.6% | pass | 18% |
| Children per household, one employed person | 2.64 | 2.58 | 2.84 | 2.82 to 2.87 | pass | 38% |
| Children per household, two employed persons | 2.51 | 2.32 | 2.35 | 2.34 to 2.36 | pass | 42% |
| Children per household, three or more | 1.78 | 2.38 | 2.11 | 2.08 to 2.15 | **fail** | 29% |
| Lone parents who are women | 82.0%† | 82.7% | 83.7% | 81.4% to 85.0% | pass | 7% |
| Lone parents aged up to 34 | 13.9%† | 32.9% | 38.3% | 36.0% to 40.1% | **fail** | 7% |
| Lone parents aged 55 or over | 7.4%† | 9.0% | 10.0% | 9.1% to 10.8% | **fail** (2 of 10 draws pass) | 3% |
| Children under 18 per lone-parent family | 1.74† | 2.16 | 2.42 | 2.38 to 2.44 | **fail** | 22% |

Three points help to read the score of 13:

- **Some passes were there before the fit.** Seven figures pass at the start weights in every draw. Five of them still pass, so the fit added eight. The other two fail after it: women with no child under 15, and one-earner income.
- **The 33 figures are not independent.** The three shares by earners for heads aged 25 to 64 add up to 100%. So do the shares of households with one, two, and three or more employed people. Mothers are counted twice, by number of children and by age of the youngest.
- **Nothing on large families passes.** All three held-out figures on families or mothers with four or more children fail.

[`retest-tables.md`](outputs/retest-tables.md) has every fitted total, the support for each family cell, and both follow-ups below.

### What the misses mean

**Mothers' employment.** This is the clearest failure. Both sources count a woman's own children under 15 and her current employment. The gap grows with the number of children: under 1 point for one child, 3 for two, 9 for three and 21 for four or more. The fit fixes how many women had wages in the year. It says nothing about which of them are mothers. Women without a child under 15 come out 6 points too high, which offsets the mothers.

**Lone parents.** The fit brings their number down to Israel's. No fitted total describes who they are. They were too young before the fit and stay so, and the fit raises their number of children further from Israel's.

The 2023 records carry no line for cohabiting partners, so some couples read as lone parents. After seeing the misses, we checked whether that explains them. We dropped the 2023 records and kept the saved weights of the rest, without a new fit. Lone parents under 35 are then 35% (Israel 14%†), with 2.5 children each (1.7†), and 50% of mothers of four or more are employed (73%†). The misses stay.

**Earners in the family, and one-earner income.** Here the family unit differs, so the five figures on earners and the one-earner ratio don't test the US records fairly. We found this after seeing the results. The poverty report implies about 3.58 million families. The fitted file has 4.54 million, because it counts a grown child who lives with a parent as a separate family. We joined those with no partner or child under 18 of their own to their parents and measured again:

| Figure | Israel | As declared | Grown children joined | Joined, draws within the mark |
|---|---:|---:|---:|---:|
| Families, millions | 3.58† | 4.54 | 3.60 | no mark |
| No earner, head aged 25-64 | 8.5% | 7.9% | 5.4% | 0 of 10 |
| One earner, head aged 25-64 | 39.9% | 48.5% | 40.0% | 10 of 10 |
| Two or more earners, head aged 25-64 | 51.6% | 43.6% | 54.6% | 6 of 10 |
| One earner, all families | 38.7% | 48.9% | 40.6% | 10 of 10 |
| Two or more earners, all families | 39.3% | 28.2% | 40.6% | 10 of 10 |
| 4 or more children, over 1 to 3 children | 0.75† | 0.82 | 0.81 | 7 of 10 |
| 5 or more children, over 1 to 3 children | 0.63† | 0.74 | 0.73 | 0 of 10 |
| Lone parents, over all families with children | 0.58† | 0.32 | 0.34 | 0 of 10 |
| One earner, over two or more earners | 0.39† | 0.34 | 0.41 | 10 of 10 |
| People aged 65 or over who are a one-person family | 38.2% | 39.4% | 35.5% | 8 of 10 |

The family unit explains most of the misses on earners, but not all. Joined, three of the five earner figures pass in every draw and a fourth in 6 of 10. The no-earner share, which passed as declared, falls to 5.4% against 8.5% and misses in every draw. Older people in one-person families, which also passed as declared, passes in 8 of 10. So neither pass is firm. The family unit doesn't explain the income of lone parents or large families. This check came after the fact, so the declared score stays at 13 of 33. The 3.58 million is our division. The report prints 1,234.2 thousand families that are poor on income before transfers and taxes, and says they are 34.5% of all families (appendix table 13, page 73).

**Income by kind of family.** The published income covers work, occupational pensions and capital. Ours covers work only, because we have no Israeli map for the rest. Part of the gap may come from that.

### Parents' wages by family size

New Zealand suppresses a reported cell with fewer than 100 effective source households, with more than a tenth of its money from one source household, or with a contribution coefficient of variation above 2. It also suppresses a cell with no money in it. We apply that rule to parents' wages. We add a limit of our own: no more than a tenth of a cell's families from one source household. A cell has to meet every limit in every draw.

| Families by children under 18 | 1 | 2 | 3 | 4 | 5 | 6 or more | 7 or more |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | meets | **misses** | **misses** | **misses** | **misses** | meets | **misses** |
| No parent has wages | no wages: suppressed | no wages: suppressed | no wages: suppressed | no wages: suppressed | no wages: suppressed | no wages: suppressed | no wages: suppressed |
| One parent has wages | **misses** | **misses** | **misses** | meets | meets | meets | **misses** |
| Both parents have wages | meets | **misses** | **misses** | **misses** | **misses** | **misses** | **misses** |
| Parents' wages up to the average wage | meets | meets | meets | meets | meets | meets | **misses** |
| Parents' wages 1 to 2 average wages | meets | meets | meets | meets | meets | **misses** | **misses** |
| Parents' wages above 2 average wages | meets | **misses** | **misses** | **misses** | **misses** | **misses** | **misses** |
| Lone parent | **misses** | **misses** | **misses** | **misses** | meets | **misses** | **misses** |

- **Where no parent has wages,** there are no wages to report, so New Zealand's rule suppresses the cell. That says nothing about how many such families there are. For one to four children these cells have more than 100 effective source households in every draw. For five they have 97 in one draw. For six or more they have 53 or 54.
- **By family size as a whole,** only families with one child and the group with six or more meet the limits. But the held-out figures show that income in families with five or more children is too high against that of families with one to three.
- **For families with one to four children, the number of source households isn't the reason.** Every cell has more than 100 effective ones in every draw. The cells that miss have wages that vary too much between source households, or one source household with more than a tenth of the wages.
- **For families with five children,** one source household holds more than a tenth of all parents' wages in 8 of 10 draws, and up to 27%. Those wages also vary too much between source households in every draw. In the cell for both parents with wages and the one for wages above twice the average, one source household holds more than a tenth of the wages in every draw. The cell for wages above twice the average also has fewer than 100 effective source households in 7 of 10.
- **For families with six or more,** the cells that miss have fewer than 100 effective source households in every draw. So does every cell for seven or more.
- **The two lower wage groups** meet the limits for families with one to five children. The group above twice the average wage meets them only for families with one child.

The limits test support, not accuracy. A cell that meets them can still be wrong.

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

**What the 299 do limit is detail.** Some are the same household interviewed twice. Matching across survey years by sex and age suggests 27 repeats among the 299 with six or more children and 10 among the 98 with seven or more. That leaves about 272 and 88 distinct households. The match misses households whose members changed. In `no_cap` and `thinned`, every cell with wages for families with four and with five children meets the cell limits that [round two](#parents-wages-by-family-size) uses. Families with six or more meet them as a whole and in two of the six splits that have wages. Families with seven or more meet them in none. Thinning raises the weight of ordinary households. It adds no large families.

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
| Couples with no children at home (raised) | 628,748 | +1.1% | +0.8% | +0.3% | +1.1% |
| Male employees, 75% to 100% of the average wage (share times count) | 247,429 | -10.2% | -11.3% | -11.8% | -11.3% |
| Female employees, 2 to 3 times the average wage (share times count) | 84,919 | -35.4% | -36.5% | -35.9% | -36.6% |
| Median wage, all | 8,551 | -0.8% | -0.8% | -0.9% | -1.0% |
| Median wage, men | 10,323 | -1.4% | -1.4% | -1.7% | -1.4% |
| Median wage, women | 7,278 | -0.4% | -0.4% | -0.7% | -0.5% |
| Self-employed people, National Insurance definition | 639,235 | -15.0% | -16.8% | -17.0% | -17.5% |
| All workers | 4,842,635 | -4.3% | -5.0% | -5.0% | -4.9% |

Three rows are marked "raised". The bureau prints 138,400, 1,098,600 and 611,000. We raise them by 1.029 to cover people outside its survey. The two rows marked "share times count" are a printed share times a printed count. Median wages are in NIS a month. The self-employed row compares two definitions: National Insurance counts people who pass its hours and income tests, and the file counts anyone aged 17 or over with self-employment income, losses included. Round two fits that total too, so the same mismatch sits inside its fit.

**The wage-band misses fit with round one's wage map, but we haven't shown the map caused them.** The map spread wages evenly inside each band below the top one, and its mean ran 6.5% too high. A decomposition of the finished `no_cap` fit shows how that could matter. Take each band's mean wage from that fit and put the six fitted bands at their published counts. Then only a held-out band 12.0% too small for men, and 36.0% for women, meets the wage totals. The run gave -11.3% and -36.5%. That holds the band means fixed, and other weights could have changed them. In round two all 14 bands fit, but it changed the map and also fitted both held-out bands, so it doesn't separate the two.

### What we had seen when we declared the runs

We declared the four runs in [`runs.json`](outputs/runs.json) after measuring support and before running any fit. The support file lists 73 of the 76 totals at their start weights, 15 of the 18 held-out ones among them. It leaves out the three median wages. So we had seen those 15 starting values when we declared `no_cap`, `cap_10` and `thinned`. None of the three targets a held-out total. Before the full fits, we ran `nz` and `thinned` on a 10% sample to check the code. We didn't change the declared runs afterwards.

## Totals and year

All fitted totals are for 2024. It is the latest year with published figures for every fitted family of totals. No figure is moved between years. In round two, 45 of the 75 are as printed. We work out the other 30 from printed figures: household counts, family types, wage bands, total wages, and people aged 85 or over by sex.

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

- National Insurance Institute, poverty report 2024: earners, income, and older people in one-person families. Its family is a single person or a couple, with or without children, not a household
- Central Bureau of Statistics, Labour Force Survey 2024, table 6.1: women's and mothers' employment. The table leaves out women in kibbutzim, in institutions, and living outside localities (Bedouin in the south). We don't make the same cut in the US file
- Central Bureau of Statistics, publication 1963, from the Labour Force Survey 2023: employment in the household. This is the only source for a year other than 2024
- Statistical Abstract of Israel 2025 (no. 76), table 2.47: lone parents

[`plan.json`](outputs/plan.json) and [`retest-plan.json`](outputs/retest-plan.json) give each figure as printed, with its link, location, file hash and retrieval date.

## How US records map to Israeli concepts

- **People.** Everyone in the file stands for an Israeli resident. Foreign residents are left out. The file's ages stop at 85, so the top band is 85 or over.
- **Households.** The survey's households hold 2.8% fewer people than the population table. We raise the household counts and the family types by 1.029 to cover everyone. This assumes that people outside the survey live in households of the same size mix.
- **Families.** An adult, their co-resident partner and their children under 18, built by the shared benefit-unit code. A child with no parent at home joins the household head's family. Each family has one type. Its children under 18 set the type first, then any grown child at home. A grown child counts for the first parent they live with. That includes grown children who have a partner or child of their own at home. The bureau's table doesn't say how it counts them, and 9,786 families in the file get their type only from such children. We leave out the bureau's 20,200 "other" families, such as siblings living alone, because the builder doesn't form them.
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
| Round one | declared at commit `1836f170d5`, run at commit `9e3e4496a7` |
| Round two | declared at commit `560a689f10`, run at commit `9e3e4496a7` |
| Family cells | measured again at commit `4713d03bd0`, on the weights saved by those runs |
| Run date | 23 December 2026, New York time. The stamps are in UTC and say 24 December |
| First version | results at commit `67c6db83f8` |
| Calibrator | `microcosm.calibrate.calibrate`, unmodified |

Before the first run of round two, and again before this one, we checked the code on one undeclared draw from a tenth of the file. The check printed no held-out figure.

Each fit file carries its own stamp: commit, script and input hashes, package versions and time. The hashes are of the scripts at that commit. The rows on family cells are newer. `recompute_cells.py` measured them again after the second review, from the cached donor arrays and the saved weights. It took each file as it stood at commit `b2fd101382`, checked that the cell figures the faults don't touch came out exactly the same, and replaced the cells alone. In `fit-no_cap.json`, `fit-thinned.json` and `retest-fit.json`, `cells_recomputed` gives that step's own commit, hashes and time. `donor.py` and `retest_donor.py` check the donor's SHA-256 each time they read it. They record it beside the SHA-256 of each cached file. Every later step checks both before it uses the cache or the saved weights.

The fit scripts write more than the tables use, so `trim_outputs.py` drops the rest from the committed files. It changes no number. [`tables.md`](outputs/tables.md), [`retest-tables.md`](outputs/retest-tables.md), [`explanations.json`](outputs/explanations.json), [`retest-followup.json`](outputs/retest-followup.json), [`family-fault.json`](outputs/family-fault.json), [`retest-fit.json`](outputs/retest-fit.json) and [`support.json`](outputs/support.json) hold the figures quoted here. Every output is an aggregate. The cache of donor records and the saved weights must stay outside the repository. The scripts that write to the cache refuse a folder inside it.

`make_plan.py`, `declare_runs.py` and `retest_plan.py` wrote the plans and the list of runs, and aren't in the commands below. `make_plan.py` and `retest_plan.py` read two files of extracted figures that aren't in this repository. The two plan files hold everything taken from them, so the later steps don't need them. `family_fault.py` reads the first version's results from git, so it needs commit `67c6db83f8` in your clone. `recompute_cells.py` needs commit `b2fd101382` for the same reason. The fit scripts now write the corrected cells themselves, so you don't need it after a new fit.

```bash
cd docs/evidence/il-donor-fit/scripts
python -m pytest -q test_families.py

python donor.py --donor <microcosm_us_2024.h5> --cache <folder outside the repository>
python support.py --cache <folder>
python fit.py --cache <folder> --run nz    # then no_cap, cap_10 and thinned
python explain.py --cache <folder>

python retest_donor.py --donor <microcosm_us_2024.h5> --cache <folder>
python retest_fit.py --cache <folder>
python retest_followup.py --cache <folder>
python family_fault.py --cache <folder>

# only to rebuild the committed cells from the saved weights, with no fit
python recompute_cells.py --cache <folder>

python trim_outputs.py
python report.py
python retest_report.py
```
