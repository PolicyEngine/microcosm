# Survey-to-survey backcast: registration

This document registers the test that gates any change to the default
future-year projection method. Its rules are fixed: an agent drafted them,
a second reviewed the draft, the owner revised it, and fresh agents checked
the owner's changes, none of them having seen a score. The scored run, the one
that scores methods for the gate, has not run. It starts only once the
steps in "Before the scored run" are done. No method's score has been
compared with a gate tolerance or the pass rule. Two checking runs on
2026-12-11 used the pinned files for income years 2022, 2023 and 2025:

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
  which stay sealed until the scored run is finished and its outputs and
  verdict are saved, in a file with SHA-256
  `aa8e5f63eb923cfa36dca62ffe8b701471545e8954f3e5084afc1a550633ae60`.

AI agents in three runs saw scores before they were sealed. The run drafting
pull request text printed all of them, in its main agent and two of its
sub-agents. The session that wrote this registration saw the scores of three
rows on 2022 → 2025: uniform growth per capita's on Social Security
dependents' count and average, and static aging's on the total population. A
checking agent saw static aging's total population score again. No other
session or agent log we checked shows a score.

**2026-12-16.** After the exposure above, an agent that saw no backcast
score drafted changes to the rules in this document, and a second agent
that saw none reviewed the draft. The owner, who saw none either, revised
the draft the same day. Besides the review's fixes, the owner added the
household replicate rule that follows Census's `PPPOS = 41` merge, the
reading of each file with its own year's SAS layout, the candidates'
pinned commit, the rule that one scored run decides, and the amendment
rule below. Fresh agents that saw no score checked the owner's changes
before the owner fixed the rules. This date and disclosure cover the
roles of the two pairs and all rows, the candidate settings, the
statistic, the weight pins and checks, the tolerances, the pass rule and
the corresponding requirements before the run. From now on the rules change only by a dated amendment, made before
the scored run by someone who has seen no score.

**Amendment, 2026-12-16.** After the rules were fixed, the owner, still
having seen no score, made two wording changes that the final check
suggested. The Limits section now says a later-year reporting change can
move total payments, since a change of reported reason alone leaves the
total alone. The pin record now names the numbers of households with
zero, one, and two or more reference persons. Neither changes a stop,
the statistic, a threshold or the pass rule.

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
which applies to benefits from January 2024. Report Social Security rows on
2022 to 2025 too and label them as affected by the Act.
`survey_backcast.REGISTERED_PAIRS` holds these pairs. Only 2018 to 2023
decides. Nothing on 2022 to 2025 can pass, fail or disqualify a method, and
its scores are not blind.

## Frames and inputs

`microcosm.build.us_runtime.survey_backcast` reads each year:

- `read_asec_year_frame(path, income_year)` builds the US units from one
  processed ASEC file, weights them by `HSUP_WGT`, carries the raw values onto
  input leaves (`cps_carried.derive_us_cps_carried_inputs`, which splits
  Social Security into retirement, disability, survivors and dependents by
  `RESNSS1` and `RESNSS2`), and adds the SSA age cells. Without a pinned
  `census_person_source`, it leaves taxable interest at zero. The registered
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
| Population total and six age-by-sex groups | count | the total is fitted under uniform growth. Under static aging each sums several fitted cells, so it is held out; `constituents_fitted` is set when static aging fits each cell's growth (the frame anchor, static aging's default), the cells carry the actual's series and kind, and every person the row counts, in both frames, is in a fitted cell. Here each cell's input is measured on the same two survey frames as the actuals, so static aging's target for each cell is the later survey's own count: the group's error is the calibration's residual (static aging's default, Adam, fits weights by gradient descent), not evidence of composition. In the synthetic test each absolute log growth error is under 1e-3, the test's bound. Exclude all seven rows from the verdict |
| Social Security payments, all types | amount | fitted by any method that factors Social Security to the later total; not evidence |
| Retirement, disability, survivors and dependents | count, amount, average | both methods hold these out. Only counts and averages on 2018 to 2023 decide |
| Beneficiaries, all types | count | both methods hold this out. Report only. This count sums the four type counts |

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
row stays held out for reporting only. No count is targeted through the cells
a method fits (microcosm#1949): every registered age-by-sex group sums several SSA age
cells, held out with `constituents_fitted` set, and a test enumerates them.

Counts are persons with receipt in the income year, amounts are annual
dollars, and averages are amount per recipient. The harness tags each row
`targeted` or `held_out` from the series identities. The summaries' error
means and maxima cover held-out rows only, and each summary counts the
held-out rows whose cells the method fits (`n_constituents_fitted`). Their
counts of targeted and unscorable rows, and their completeness flags, cover
the whole table: uniform growth's population total, for one, counts in its
`n_targeted`.

## Candidates

- `uniform_per_capita`: uniform growth per capita, the projection
  policyengine-us 2.145.3 applies. It keeps the age structure. **It is the
  known-wrong control: the test must show that it misses.** If it misses no
  deciding row, the result is `no_control_miss`, and no default changes
  until the test is redesigned and registered again.
- `static_aging` is the sole candidate. Use the survey age-by-sex cells,
  frame anchor and default Adam fit.

Use `uniform_growth(per_capita=True)` and `static_aging_method()` from
microcosm commit `f7fcec43c110e29c9de0791cb8ab25b4dcd450b2`, main on
2026-12-16. Its `microcosm/calibrate/backcast.py` and
`microcosm/build/us_runtime/survey_backcast.py` are the files the rules'
writer and reviewer read. Static aging's defaults at that commit are fixed
values, its Adam seed included. The run records every setting static aging
resolves and the version of every package in its environment. Fixed
defaults don't by themselves make the fit reproducible, so one scored run
decides: its verdict stands, whatever a later run returns. A run that
stops before it computes any score doesn't count. Record every attempt
and why each one stopped. The run may use a later
commit that adds what "Before the scored run" item 4 lists. In that
commit, `microcosm/calibrate/static_aging.py` and the bodies of
`uniform_growth` and `static_aging_method` must be unchanged. Any other
change to code these calls run needs a check, by a reviewer who has seen
no score, that both methods' predictions on the synthetic tests are
unchanged. Score no other variants and make no overrides.

## Statistic

Use only `count` and `average` for `ssa_retirement`, `ssa_disability`,
`ssa_survivors` and `ssa_dependents` on 2018 to 2023. Use each method's
signed `log_growth_error` from the harness. It equals predicted log growth
minus actual log growth, with growth measured from base to target using
natural logs.

Uniform growth moves every recipient count with the population. Static
aging sums the fitted weights of the base recipients. Each method predicts
a type's log average growth as log growth in total Social Security payments
minus its predicted log count growth. Thus the two signed errors for a
type sum to the same amount error under both methods, up to rounding.

Define a type's split error as (count error − average error) / 2. A method's
loss is the mean of the four squared split errors. This gives each type
equal weight. The mean of the two squared row errors for a type equals
its squared split error plus one quarter of its squared amount error in
exact arithmetic. The split measures the part the methods can change.

For each type, let u and s be the split errors of uniform growth and static
aging. The gain G is control loss minus candidate loss. Compute it as
`G = sum((u − s) × (u + s)) / 4`, summing over types. Use this formula
even if rounding breaks the amount identity.

Report the other rows separately. A missing or unscorable row outside the
deciding set cannot affect either method or the verdict. The projections
and standard errors still need the underlying population and payment
totals. A missing input to a deciding row makes that row unavailable.
The means, maxima and completeness flags in `common_summary()` and the
other harness summaries are descriptive only.

## Tolerances

Use eight standard errors for the **signed control errors**, one per row,
and one for **G**, the paired difference in losses. Keep both methods'
fitted changes relative to the common margins fixed. This measures how
survey uncertainty affects the comparison of these fitted predictions.
It does not estimate how much the methods would vary if fitted again.

### Estimates within a year

For one survey year, let P be the weighted population, T total weighted
Social Security payments, N a type's weighted recipient count and A its
weighted payments. Compute a level x for each row.

- For counts, `x = log(N) − log(P)`.
- For averages, `x = (log(A) − log(N)) − (log(T) − log(P))`.

Use the full frame weights for the point estimates. For each replicate
from 1 through 160, replace those weights in just that year as specified
below. Keep people, household membership, receipt, type and per-person
dollar values fixed. Recompute P, T, all N and A, and both x values for
every type together. Do not refit the age cells or rerun the projections.
This updates the population and payment growth common to both methods
and holds each method's departure from uniform growth fixed.

For each row let b equal replicate x minus full x in the base year, or
full x minus replicate x in the target year. This is the change in each
method's signed error on that row. For each type, call these changes
b_count and b_average. The change in G is
`sum((u − s) × (b_count − b_average)) / 4` over the four types. Use the
full-sample u and s. This calculation retains the covariance across
methods, rows and types.

### Combining years

Let D be the replicate change above for the statistic in question, either
a single b or the change in G. Compute each year's variance contribution
as `(4 / 160) × sum(D × D)` over all 160 replicates, centered on the full
sample. Take the square root of the sum of the two contributions. Never
pair replicate numbers across years.

This uses the Census ASEC replicate weight usage instructions, Part I,
and the Source and Accuracy statements (2024 formula 1, 2026 formula 2).
Use the 2024 difference formula (4) with zero correlation for
nonconsecutive survey years. The notes to 2019 table 20, 2023 and 2024
table 17 and 2026 table 11 give that assumption. We extend it to these
log contrasts. For 2022 to 2025 report the same errors, gain and standard
errors separately.

Use binary64 for estimates and comparisons. After the decimal file checks,
convert each replicate weight to its nearest binary64 value. Sum weighted
levels exactly on the stored values and round once, as in the harness.
Compute T over people before rounding the type totals. Use Python
`math.log`, `math.fsum` for the sums over types and replicates, and
`math.sqrt`. Keep full precision through the comparisons. If any required
level in a logarithm is nonpositive or nonfinite, or any replicate is
missing or undefined, mark the affected standard errors unavailable.
Never omit a replicate, substitute a value or adjust the denominator.

## Pass rule

Apply these steps in order to the harness row records and the nine
standard errors for 2018 to 2023. Identify each row standard error by
the year pair, quantity and metric, and the gain standard error by the
year pair and `gain`. Only `pass` selects static aging. In every other
case keep the default.

1. Require exactly one row per method, type and metric in the deciding set.
   Match on `base_year`, `target_year`, `method`, `quantity` and `metric`
   before checking values. Require `role = held_out`, `actual_kind = outturn`,
   `vintage = realized` and a finite signed error on all 16 rows. Require
   all nine standard errors to be finite and strictly positive. Require
   finite G and thresholds. Use unrounded numeric values from the harness
   and variance calculation. Reject booleans, text and nulls. Any failure
   gives `incomplete`, including a zero standard error on a tie. Report
   the failed checks.
2. The control must miss at least one deciding row. A miss means its
   absolute error strictly exceeds 2.75 times that row's standard error.
   List all misses. If there are none, return `no_control_miss` and stop
   for redesign.
3. Return `pass` if G strictly exceeds 3.081 times its own standard error.
   Otherwise return `fail`. Report G and its threshold. Individual rows
   and even whole types may tie or worsen. No row has a separate veto.
   Equality clears neither threshold.

The control cutoff allows for eight two-sided checks. The gain cutoff
allows the fitted changes to depend on the surveys. Under a joint normal
approximation with known covariance, 3.081 standard errors cover the
sampling noise in all linear combinations of the four control split
errors simultaneously at about 95%. These are separate safeguards.
Neither gives an exact error rate for the verdict.

## Before the scored run

1. Pin income year 2018 (ASEC 2019) the way the other years are pinned,
   with its pension source amounts (`PEN_VAL1`, `PEN_VAL2`): main pins
   those for income years 2022 to 2025, and the carried inputs refuse a
   person with a public and a private pension without them
   (microcosm#1068).
2. Pin and check the replicate weights for 2018 and 2023. Pin and check
   those for 2022 and 2025 separately before reporting on that pair.
3. Done on 2026-12-16: an independent reviewer reviewed the draft rules,
   the owner revised and fixed them after an independent check of the
   revision, and they are committed with this document before the scored
   run.
4. Build what the run needs that the harness lacks, each piece with a
   synthetic test, and merge it before the run:
   - Keep each person's original keys (`PH_SEQ`, `PPPOS`) from the
     processed file through to the frame, or build a mapping back to
     them. Either qualifies once the trace checks below pass on the
     pinned files. Today the reader accepts a frame without `PPPOS`.
   - Read the replicate files and compute the nine standard errors as
     "Tolerances" specifies, outside the point-estimate path: signed
     sums, with negative weights kept. Test a household whose members
     have different person weights, where each member still gets the
     household's replicates; a negative household replicate weight,
     kept and summed; the two-year combination against a hand
     calculation; and the change in G against G recomputed directly
     under replicate weights.
   - Keep a diagnostic row's failure from stopping the deciding rows.
     Today `backcast()` rejects the whole request on one nonpositive
     actual or base level.
   - Apply the verdict function committed with this registration to
     `backcast_report`'s rows and the nine standard errors, and save the
     checks, losses, thresholds, verdict and reasons. Its tests must fail
     if the split statistic is replaced, by the count error alone for
     one, or if G is computed other than by the formula in "Statistic".
     The function implements this text. Where they differ, the text
     governs, and the function is corrected before the run.
5. Compute is authorized; the scored run is a backcast and runs nowhere until
   then.

### Replicate files and checks

Before scoring either pair, pin and verify its own files. Use these Census
ASEC releases. For survey year Y use the directory
`https://www2.census.gov/programs-surveys/cps/datasets/Y/march/`.
Select the gzip file named `CPS_ASEC_ASCII_REPWGT_Y.dat.gz` ignoring case
and the matching `CPS_ASEC_ASCII_REPWGT_Y.SAS` program.

| Income year | Survey year | Replicate file stem |
| ---: | ---: | --- |
| 2018 | 2019 | `CPS_ASEC_ASCII_REPWGT_2019` |
| 2023 | 2024 | `CPS_ASEC_ASCII_REPWGT_2024` |
| 2022 | 2023 | `CPS_ASEC_ASCII_REPWGT_2023` |
| 2025 | 2026 | `CPS_ASEC_ASCII_REPWGT_2026` |

Record the income year, survey year, release, exact case-sensitive
filenames, source URLs and retrieval dates. Record byte counts and full
SHA-256 digests for the archive, uncompressed data and SAS program.
Pin the corresponding Census person
and household inputs used for the checks the same way, including any
archive member names. Record the layout, record count, all published SAS
weight totals with their printed precision, computed totals, join counts,
the numbers of households with zero, one, and two or more reference
persons, and count of mismatches for each check. Verify the pins against
the bytes used, check gzip integrity and repeat all checks before scoring.

- Read each year's file with the layout in that year's pinned SAS
  program. `census/SOURCES.md` records the same layout in all four
  programs: 1,456 ASCII bytes per record excluding the line ending;
  `PWWGTj`, for j from 0 through 160, as signed `F9.4` starting at
  column `1 + 9 × j` (one-based); `H_SEQ` as a five-column integer at
  1450; and `PPPOS` as two characters at 1455. Where a pinned program
  differs, the program governs; record the difference. Don't use the
  1,617-column layout in the usage instructions. Require every record to
  have the program's length. Honor an explicit decimal point in a
  weight; otherwise divide the signed integer by 10,000. Reject missing
  or malformed fields. Sum each weight over the whole file in exact
  decimal arithmetic. Require the program's published total for
  `PWWGT0`, and agreement with every published total to within half a
  unit of its last printed digit, inclusive.
- Within year, match replicate `(H_SEQ, PPPOS)` to person
  `(PH_SEQ, PPPOS)` one to one. Use integer household keys and two-digit
  person codes, padding numeric codes on the left with zeros. Require
  nonmissing unique keys and identical sets. Follow the technical
  documentation's field definitions and examples for the survey files.
  Both raw `MARSUPWT` and `HSUP_WGT` have two implied decimals. Use
  this scale even for 2026, where Source and Accuracy footnote 21 gives
  a different divisor. Apply the four-place scale only to the replicate
  file, including `PWWGT0`. For every person require nonnegative full
  weights and
  `abs(PWWGT0 − MARSUPWT / 100) < 0.01` in decimal units.
- Require one household per `H_SEQ`. Match the households with
  `H_HHTYPE = 1` exactly to the distinct person household keys. Require
  each to have exactly one person with original person-file `A_EXPRRP`
  equal to 1 or 2, its reference person; none or two or more stops the
  pair. Follow Part I, “Merging the ASEC Replicate Weight File with the
  Household File”: it joins a file of these reference persons to the
  households, then joins the replicate records with `PPPOS = 41` to that
  file one to one on `H_SEQ`. So a household's replicate weights are
  those of its replicate record with `PPPOS = 41`. Require exactly one
  such record in each household, and require
  `abs(PWWGT0 − HSUP_WGT / 100) < 0.01` in decimal units, with the raw
  household `HSUP_WGT`. Replicate 0 then reproduces the weight the point
  estimates use, to that tolerance. The Census glossary entry “Household
  Weight” gives that weight as the householder's. Report, without
  stopping the pair, the number of households whose reference person is
  not at `PPPOS = 41`, and the number whose reference person's raw
  `MARSUPWT` differs from raw `HSUP_WGT`. For 2019 use the 2018
  instructions linked for that release.
- Trace every person through to the frame by the same keys. Require
  identical person sets, household membership and raw household weights.
  Verify each resolved person weight equals the reader's binary64
  `HSUP_WGT × 0.01`. Use pinned original fields for the checks, never
  row order or a derived relationship. Give every member the household's
  `PWWGT1` through `PWWGT160`, from its `PPPOS = 41` record, as household
  weights in the corresponding replicates. Keep the full frame weights
  for scoring. Use the replicate weights only for variance calculations.
  Retain zero and negative weights as supplied, as in the 2026 Source
  and Accuracy statement, page 14.

A missing or ambiguous file, pin mismatch or failed check stops that
pair. Record the reason. For 2018 to 2023 return `incomplete` on any such
failure or if the required inputs, projections or scores are unavailable.
Run diagnostics separately so a failure there only leaves a gap in the
report.
For 2022 to 2025 report unavailable results and reasons without issuing
a verdict or delaying the deciding pair.

## Limits

- ASEC receipt in a year is not SSA's December stock, and the ASEC
  underreports Social Security. Both years share the concept and the
  underreport's direction, so growth compares like with like. A change in
  reporting in the later year can move the actual growths and the later
  year's total payments, which both methods take as an input. A change of
  reported reason alone moves payments between types and leaves the total
  alone. Either way it leaves the base year's receipt and the demographic
  fit alone, and so shifts both methods' errors on a row by the same
  amount. It says nothing about
  either method, but it can create or hide a control miss and can change
  the gain. A change in which base-year people report receipt is
  different: it can move static aging's predictions and leave uniform
  growth's alone, because static aging weights base households unequally.
  A change that scales every payment in a year by one factor, with receipt
  and type unchanged, cancels from the average rows' errors and from the
  average levels x in "Tolerances", and leaves the counts alone.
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
