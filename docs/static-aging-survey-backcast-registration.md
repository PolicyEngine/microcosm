# Survey-to-survey backcast: registration (draft)

This document registers the test that gates any change to the default
future-year projection method. It is a draft for review. The scored run, the
one that scores methods for the gate, has not run, and it starts only after
the review, the pass rule and the compute are approved (see "Before the scored
run"). No method's score has been compared with a gate tolerance or an
approved pass rule: no tolerance value is set, and the pass rule below is
proposed. Two checking runs on 2026-12-11 used the pinned files for income
years 2022, 2023 and 2025:

- The reader run read each file once with `read_asec_year_frame`, refused
  none, measured the inputs and actuals for 2022 → 2025 and 2022 → 2023, and
  projected each pair with uniform growth per capita to compare its factors
  with step 0b's. It scored nothing.
- Step 0b (microcosm#1949) computed both candidates' scores, static aging and
  uniform growth per capita, on 2022 → 2025, this registration's pair for the
  other rows, and on 2022 → 2023, as an arithmetic check before registration,
  while this document was a draft. It compared the harness's floating-point
  scores with reference scores built from exact ratios and aggregates. Its
  summary reported the gaps between the two, the largest 1.78e-15, and the
  arithmetic check's results, but no score. Its full output kept the scores,
  which are sealed until the pass rule is approved, in a file with SHA-256
  `aa8e5f63eb923cfa36dca62ffe8b701471545e8954f3e5084afc1a550633ae60`.

AI agents in three runs saw scores before they were sealed. The run drafting
pull request text printed all of them, in its main agent and two of its
sub-agents. The session that wrote this registration saw the scores of three
rows on 2022 → 2025: uniform growth per capita's on Social Security
dependents' count and average, and static aging's on the total population. A
checking agent saw static aging's total population score again. No other
session or agent log we checked shows a score. Every section that defines the
test (years, frames, quantities, candidates, statistic, tolerances and pass
rule) had its current text before any agent saw a score; since then only this
opening and the wording that names the scored run have changed.

The test projects one CPS ASEC income year to a later one with each candidate
method and scores each projection against the later year, measured the same
way. It tests the projection method alone: the PUF channel, engine programs
and certified weights are not in it.

## Years

| Rows | Base income year | Target income year | Files |
| --- | ---: | ---: | --- |
| Social Security | 2018 | 2023 | 2023 is pinned; 2018 needs a new pin |
| Other rows | 2022 | 2025 | both pinned (`docs/us-asec-source-pins.md`) |

The Social Security span ends before the Social Security Fairness Act,
which applies to benefits from January 2024. Social Security rows on 2022 to
2025 are reported too, labelled as affected by the Act; they do not count
toward the pass rule. `survey_backcast.REGISTERED_PAIRS` holds these pairs.

## Frames and inputs

`microcosm.build.us_runtime.survey_backcast` reads each year:

- `read_asec_year_frame(path, income_year)` builds the US units from one
  processed ASEC file, weights them by `HSUP_WGT`, carries the raw values onto
  input leaves (`cps_carried.derive_us_cps_carried_inputs`, which splits
  Social Security into retirement, disability, survivors and dependents by
  `RESNSS1` and `RESNSS2`), and adds the SSA age cells. Without a pinned
  `census_person_source`, taxable interest defaults to zero. The registered
  quantities do not use interest, and `INT_VAL` includes retirement interest.
- `survey_backcast_inputs(base, target)` measures the target year's inputs on
  the later frame: person counts by SSA age cell and sex, the population, and
  the Social Security total. They are realized and carry one series,
  `ASEC_SERIES`.
- `survey_backcast_actuals(base, target, source=...)` measures the registered
  quantities on both frames as one series.

## Quantities

| Quantity | Metrics | Role |
| --- | --- | --- |
| Population total and six age-by-sex groups | count | the total is fitted under uniform growth. Under static aging each sums several fitted cells, so it is held out; `constituents_fitted` is set when static aging fits each cell's growth (the frame anchor, static aging's default), the cells carry the actual's series and kind, and every person the row counts, in both frames, is in a fitted cell. Here each cell's input is measured on the same two survey frames as the actuals, so static aging's target for each cell is the later survey's own count: the group's error is the calibration's residual (static aging's default, Adam, fits weights by gradient descent), not evidence of composition. In the synthetic test each absolute log growth error is under 1e-3, the test's bound. Whether these rows enter the score is for the registration review |
| Social Security payments, all types | amount | fitted by any method that factors Social Security to the later total; not evidence |
| Retirement, disability, survivors and dependents | count, amount, average | **held out under every method: the test** |
| Beneficiaries, all types | count | held out |

The four rows by type are constructed estimates, and mutually exclusive. The
ASEC holds one Social Security amount per person (`SS_VAL`) and up to two
reasons (`RESNSS1`, `RESNSS2`). The carried inputs give the whole amount, and
the one recipient, to a single type, in this order: retirement (reason 1),
disability (2), survivors (3 or 5), dependents (4, 6 or 7). A person with an
amount and neither of those reasons counts as retirement at 62 or over and as
disability under 62 (`_fill_social_security_leaves` in `cps_carried.py`). A
person who reports retirement and survivors, say, counts once, as
retirement, with the whole amount. So the four types sum to the all-types
amount, and each row measures this construction, not SSA's own
classification.

Every type column follows the one Social Security total, so uniform growth
per capita and static aging both predict each type's amount at the total's
growth: the amounts by type are the same under the two, and only the counts
and averages by type tell them apart. A type whose actual amount grows as
the total too (log growths within 1e-9) scores an error of about zero under
both and is flagged `same_growth_part_of_total` (microcosm#1949) for the total's
statistic to be checked; here the total is the sum of the four types, so the
row stays held out and in the score. No count is targeted through the cells
a method fits (microcosm#1949): every registered age-by-sex group sums several SSA age
cells, held out with `constituents_fitted` set, and a test enumerates them.

Counts are persons with receipt in the income year, amounts are annual
dollars, and averages are amount per recipient. The harness tags each row
`targeted` or `held_out` from the series identities; only held-out rows
enter a method's score, and each summary counts the held-out rows whose
cells the method fits (`n_constituents_fitted`).

## Candidates

- `uniform_per_capita`: uniform growth per capita, the projection
  policyengine-us 2.145.3 applies. It keeps the age structure. **It is the
  known-wrong control and must fail.** If it passes, the test cannot tell
  methods apart, and no default changes until the test is redesigned.
- `static_aging`: the annual builder's settings.
- Each further variant is registered before the run, or not scored. A
  scalar setting (a bounded count-form or mean-form distance) is registered
  by its `--static-aging-variant` text. A margin set (the marital margin) is
  a different demographic projection, which the command line does not take:
  it is registered as the `static_aging_method(demographics=...)` call that
  builds it, with the projection's source.

## Statistic

For each method and held-out row, the absolute log growth error:
`|log(predicted growth) − log(actual growth)|`. The comparison between
methods uses `common_summary()`: the mean and maximum by metric over the rows
every method holds out. A method with an unscorable held-out row (a zero
prediction) is incomplete and fails.

## Tolerances

Each held-out row's tolerance comes from the ASEC's own sampling error in
that row's log growth, estimated with Census's replicate weights for both
years. This needs the replicate-weight files pinned beside the two income
years. The variance formula, the multiple of the standard error and the file
pins are fixed in the registration review; no tolerance value is set here.

## Pass rule (proposed; Max approves it before the scored run)

A candidate replaces the default only if it beats the default on the
registered Social Security count and average rows, by more than the
tolerance. The known-wrong control must miss at least one of those rows by
more than its tolerance; if it does not, the test has no power and the change
stops.

## Before the scored run

1. Pin income year 2018 (ASEC 2019) the way the other years are pinned,
   with its pension source amounts (`PEN_VAL1`, `PEN_VAL2`): main pins
   those for income years 2022 to 2025, and the carried inputs refuse a
   person with a public and a private pension without them
   (microcosm#1068).
2. Pin the replicate weights for 2018, 2023, 2022 and 2025.
3. Review this registration (an independent reviewer), then fix the
   tolerance rule.
4. Max approves the pass rule.
5. Compute is authorized; the scored run is a backcast and runs nowhere until
   then.

## Limits

- ASEC receipt in a year is not SSA's December stock, and the ASEC
  underreports Social Security. Both years share the concept and the
  underreport's direction, so growth compares like with like; a change in
  underreporting between the years shows up as a miss for every method.
- Every input comes from the later survey. A method fitted to these inputs
  is fitted to the same survey it is scored against, which is the point: the
  test asks how well each method moves the base's composition, given true
  margins.
- The reader's four refusals (id storage, the household weight's range,
  carried columns already in the pooled frame, and a filter column of NumPy
  variable-width strings) have run on no 2018 file: the 2018 pin must pass
  them before the Social Security pair runs.
- The synthetic tests (`test_us_survey_backcast.py`) show the pattern on two
  made-up years in which people 63 and over gain weight: static aging
  recovers recipient growth, and per-capita uniform growth does not.
