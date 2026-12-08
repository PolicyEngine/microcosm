# Static aging backcast

A backcast picks a future-year projection method by testing it on years whose
outturns are already known. Project an older base frame to a later year with
each method, then score each projection against that year's actuals.
`microcosm.calibrate.backcast` runs the comparison on any frame: a Microcosm
release or a survey year. `microcosm.build.us_runtime.static_aging_backcast`
and `tools/report_us_static_aging_backcast.py` supply the US quantities, the
published actuals and a command line.

## Methods

| Name | What moves | Source |
|---|---|---|
| `uniform_per_capita` | Every weight × total population growth; a column on a national total × (total growth ÷ population growth); a column on an index × the index ratio | policyengine-us `data/economic_assumptions.py`, `tools/per_capita_uprating.py` |
| `uniform_aggregate` | As above, but a column on a total × the total's full growth | policyengine-us before per-capita uprating |
| `static_aging` | Weights recalibrated to demographic cells, then one factor per column against the reweighted total | `microcosm.calibrate.static_aging`, with the annual builder's settings |
| variants | Static aging with other settings or another margin set | `static_aging_method(name, **settings)`; on the command line `--static-aging-variant NAME:key=value,...` |

A method is a `ProjectionMethod`: a name, a `project(frame, base_year,
target_year, inputs)` function and a declaration of what it fits. New methods,
such as bounded raking or added margins, plug in the same way.

## Scoring rules

- **Growth, not levels.** Each row compares predicted growth from the base
  year to the target year with actual growth over the same years, from the same
  series and period type. The base frame misses some actuals before any
  projection runs (microcosm#1213), and a level comparison would mostly score
  that. Level ratios appear beside the growth, or "not comparable" when the
  published concept differs from the frame's.
- **Counts and averages separately.** A method that reweights only to
  demographics leaves recipient growth to the amount factor. The factor
  spreads that growth over every recipient, so the total is right, the count is
  low and the average is high (PWBM 2020 p.8; Immervoll et al. 2005). A
  program quantity is scored as count, amount and average where its source
  publishes both a count and an amount; the table below lists each
  quantity's metrics.
- **Fitted rows are not evidence.** Every actual names its statistical series
  (`Actual.series`, a stable identifier, never a URL), and so does every
  input: the demographic cells, the population and each national total. A row
  is `targeted` when the method fits it by construction and fits the series
  the row scores:
  - a person count whose cells decide it (its `count_margin`), under a method
    that reweights to cells from the same series;
  - an unfiltered amount over every frame column that follows one national
    total, on the entity whose weights preserve it, under a method that
    preserves that total, scored against that total's series;
  - the total person count under uniform growth, scored against the
    population's series.

  The same quantity from another series is evidence. Social Security uprated
  by SSA's calendar-year payments fits those payments and no other series.
  `--series-from-engine` names an engine total by an outturn's series when,
  over the pair of years, the total grows exactly as that outturn (relative
  tolerance 1e-9) and grows every column the outturn sums. In
  policyengine-us 2.145.3 the Social Security total grows as SSA Table 4.A3
  calendar-year payments for pairs within 2021 to 2023, so the payments row
  is targeted there. The check reads the installed engine's values, not a
  list of years.
  Census estimates scored under SSA Trustees projections, or under the
  engine's own population, are held out the same way. When several columns
  follow one total, as the four Social Security columns do, only their sum can
  be targeted; each type's amount grows at the total's rate by construction,
  not by a fit to its own actual, so each type is held out.
- **Equal evidence.** Methods fit different rows, so their own summaries can
  cover different quantities. `common_summary()` scores every method on the
  rows all of them hold out.
- **Failures count.** A method that predicts zero for a held-out row has no
  growth error there. Its summary is then `complete: false`, with no mean or
  maximum, rather than a mean over the rows it got right.
- **Vintage.** `realized` inputs (the target year's actual demographics and
  series) score the method alone. `forecast` inputs (projections made by the
  base year) score the method and the forecast together. `mixed` inputs
  (outturns beside projections made later) do neither cleanly; the engine's
  parameters are mixed.

The harness fails closed. It refuses a missing or non-positive actual, a
period type or series that changes between the two years, a frame for the
wrong year, inputs that do not cover both years or leave a total's series
unnamed, a quantity whose column the frame lacks, a filter column with
missing values, a count margin that does not decide its count, and a person a
reweighting method cannot place in a cell with a positive base-year count.

## US actuals

Actuals come from unmodified captures of public US government publications,
committed in `us_runtime/data/static_aging_backcast/` with URL, retrieval date
and sha256 in `captures.json`. Values are parsed from the bytes at run time,
after a digest check; tests re-parse them and compare with figures transcribed
from the publications.

| Quantities | Source | Period | Years |
|---|---|---|---|
| `census_population_*`: total, and under 18, 18 to 64, 65 and over by sex | Census Vintage 2025 national estimates by age and sex | July 1 | 2020 to 2025 |
| `ssa_retirement`, `ssa_disability`, `ssa_survivors`, `ssa_dependents`: count, amount, average | SSA Monthly Statistical Snapshot, Table 2 | December | 2022 to 2025 |
| `ssa_beneficiaries`: count | Same table, total row | December | 2022 to 2025 |
| `ssa_oasdi_benefit_payments`: amount | SSA OACT Table 4.A3 | Calendar year | 1957 to 2025 |
| `cbo_retirement`, `cbo_disability`, `cbo_survivors`, `cbo_dependents`: count, amount, average; `cbo_beneficiaries`: count | CBO February 2026 baseline projections: OASI (51308) and DI (51307) | December | 2025 to 2036; survivors and the total to 2032 |
| `fns_snap_households`: count, amount, average; `fns_snap_persons`: count | FNS SNAP national summary, fiscal-year files | Fiscal year | 2022 to 2025 |
| `soi_wages`: count, amount, average | IRS SOI Table 1.4, from the pinned Chronicle feed | Tax year | 2020 to 2023 |

Notes:

- Census quantities and cells use the annual builder's SSA age cells (80 to
  84 at 80, 85 and over at 85) in a cell column beside the raw `age`, so a
  person aged 82 or 90 falls in a fitted cell. The Census parser refuses a
  file that lacks a year, sex or single age, or whose ages and sexes do not
  sum to its totals.
- SSA types follow the release's payment components, as in
  `population_structure_holdout`. Snapshot amounts are December monthly
  benefits × 12, so their levels are not comparable with annual amounts; their
  growth is.
- SNAP quantities read the frame's spm_unit `snap` column, which is an engine
  output. A frame of survey inputs alone lacks it, and the default run then
  lists the SNAP quantities as skipped. Carrying a base-year `snap` column
  through a projection measures only the weight change. Eligibility response
  needs policyengine-us on the projected frame. The FNS files exclude P-EBT
  and other non-SNAP issuance ("P-EBT/Other Excluded" in each title).
- SOI wages need `--chronicle-facts` with the feed's `consumer_facts.jsonl`.
  Its sha256 must equal `facts_sha256` in `us/chronicle_feed.json`, and a file
  with no Table 1.4 wage rows for the two years is refused. The pinned feed
  carries Table 1.4 for tax years 2020 to 2023, so no SOI row scores a
  2024-to-2025 backcast.
- Social Security is scored like for like: totals against SSA's
  calendar-year payments, counts and averages by type against SSA's December
  stocks, so each type's amount is its count × average × 12. CBO's outlays
  are not scored: SSA has an outturn for every year these captures cover, and
  a calendar-year total is never scored against fiscal-year outlays. CBO's
  outlays by type are never a comparator for a type's count × average.
- CBO's December beneficiaries and average benefits by type stand in only
  for a pair of years that SSA's December snapshots do not both cover, such
  as a 2025-to-2029 projection, and then for both years, so one series gives
  the growth. They are projections, not outturns, and each row says so. The
  types group CBO's rows as the snapshot's rows are grouped. CBO publishes the
  tables as PDFs; each PDF is committed with its `pdftotext -layout`
  rendering, which the parser reads, and both digests are checked. A type
  with a row published as "fewer than 500 people" (parents of deceased
  workers from 2033) stops the year before.
- `cbo_di_benefit_outlays` reads CBO's DI benefit outlays as regular plus
  retroactive benefits, by fiscal year (FY2025: 141.9 plus 15.5, $157.4
  billion), the line to compare with DI dollars. No row scores it yet: the
  frame's years are calendar years, and the frame's dependents column mixes
  DI and OASI dependents.
- policyengine-us `calibration/gov/cbo/social_security.yaml` holds SSA's
  calendar-year 2023 payments (1,379,268M) but not SSA's 2024 figure: it has
  1,454,424M for 2024, against 1,471,373M in Table 4.A3. Its 2023 to 2024
  growth is 1.0545 (1,454,424 / 1,379,268), against 1.0668 on the calendar
  year (1,471,373 / 1,379,268), a gap of about 1.2% (inferred from those two
  ratios). The SOI Social Security series that uprates the four columns is
  extended by it. `--series-from-engine` therefore refuses a base before 2024
  with a target from 2024 on; pass `--series` with calendar-year totals.
- 2025 Social Security payments may include retroactive amounts under the
  Social Security Fairness Act (H.R. 82, enacted January 2025), which applies
  to benefits from January 2024. No committed capture separates them, so this
  is inferred, not measured.
- What is not covered: SSA Annual Statistical Supplement Table 5.A1 carries
  the same December counts and benefits by type as the snapshot, so the
  snapshot stands in for it. SOI covers wages only; another Table 1.4 measure
  needs a quantity and a frame column for it.
- The Chronicle SOI facts are not committed captures: the run reads the
  pinned feed file and checks its digest.

## Running it

```bash
uv run python tools/report_us_static_aging_backcast.py --base-h5 BASE.h5 --base-year 2024 --target-year 2025 --vintage mixed --series-from-engine --output-dir backcast-2024-2025
```

- `--demographics census` (the default) uses the committed Census estimates;
  a path uses an SSA Trustees population file instead.
- `--series FILE` reads `totals`, `indices`, `column_series`, `series_ids`
  (one series identifier per total), `source`, and an optional `population`
  by year with its `population_series`, from JSON. `--series-from-engine`
  reads the series and the population from policyengine-us, so the uniform
  methods grow weights by the engine's own population parameter (CBO's
  Demographic Outlook in policyengine-us 2.145.3), not by the Census
  estimates they are scored against. `--no-series` moves weights only.
- `--vintage` is checked where the inputs settle it: Census demographics are
  outturns and refuse `forecast`, and engine series require `mixed`. Other
  declarations are the caller's.
- With no `--quantities`, every scorable quantity is scored, and the rest are
  listed in the report with the reason. Named quantities must all score.
- The tool writes `backcast.json` (rows, both summaries, input series,
  actuals with provenance, base digest, captures) and `backcast.md`.

The tests run the command line on a small synthetic base. A release H5 is a
full-size job.

## Choosing the method: a survey-to-survey backcast

Choosing the projection method needs no Microcosm base before 2024. Project
one CPS ASEC year to a later CPS ASEC year with each method, and score each
projection against the later year measured the same way. The harness takes
any frame:

- `actuals_from_frame(frame, quantities, year=..., period=..., series=...,
  source=...)` measures the quantities on an observed frame. Measure the base
  year and the later year with one `series` identifier, so growth compares
  like with like.
- `with_age_cells(frame)` adds the SSA age cells the Census quantities and
  static aging read.
- Cells, population and series totals measured on the later survey are
  realized inputs from the same series as the actuals, so the rows they fit
  are tagged `targeted`, as they should be.

The planned gate:

- Social Security rows on income years 2018 to 2023, which needs one new CPS
  ASEC pin (income year 2018). That span avoids the Social Security Fairness
  Act and the engine's 2023-to-2024 series break, provided totals use SSA's
  calendar-year payments. Other rows also run on 2022 to 2025 with existing
  pins, where Social Security rows are labelled as affected by the Act.
- A method known to be wrong for these rows must fail: per-capita uniform
  growth (policyengine-us 2.145.3, `policyengine_us/tools/per_capita_uprating.py`),
  which ignores the shift in age structure. If it passes, the
  test cannot tell methods apart. The synthetic tests show the pattern.
- Cells, statistic, pass rule and tolerances are registered and reviewed
  before the first scored run. Tolerances come from the survey's own sampling
  error.

Not built yet: a CPS ASEC frame reader for those years, a rate metric, and
the registered statistic, tolerances and negative-control check. The harness
reports mean and maximum absolute log growth error by metric, per method and
on common rows; the registration chooses among them before any run.

## Older Microcosm bases

The full pipeline (PUF channel, engine programs, certified weights) needs a
Microcosm base for an older year to be backcast end to end. At this commit
the release tool fixes `PERIOD = 2024`
(`tools/build_us_fiscal_refresh_release.py`), so the releases it builds
describe 2024. The archived us-data files for
2023 come from a different pipeline, so they would score the methods on a
different frame.

- **2024 to 2025 on an existing release** is an unscored smoke run of the
  command line, never a gate. On a release H5 the held-out evidence is thin:
  SNAP rows skip (no `snap` column, no engine step), SOI rows cannot score
  (the feed ends at tax year 2023), and Census cells are targeted under static
  aging. Under `--series-from-engine` the rows that stay held out are SSA's
  counts, amounts and averages by type and in total, the OASDI payments total
  (the engine's 2025 value is CBO's fiscal-year figure from its February 2026
  baseline, not SSA's calendar-year payments), and the Census population
  total (the engine grows weights by its own population). One year of growth
  separates the methods only weakly (inferred).
  Use a base whose CPS ASEC pool leaves out income year 2025; the 2025 file was
  pinned on 2026-09-27 (`docs/us-asec-source-pins.md`).
- **2022 or 2023 to 2024 on a new base** needs these changes:
  - make `PERIOD` a release-tool parameter;
  - compile the target registry at that period;
  - repin the Chronicle feed with 2022 and 2023 SSA, SNAP and Census record
    sets (the pinned feed has SSA and SNAP for 2024 only);
  - pass explicit ASEC pool years with no look-ahead;
  - run the full base build.

  Per-stage list prices in `docs/us-modal-stage-runbook.md` sum to about
  $2.73 at locally measured wall time (materialize 1.71, calibrate 0.14, qa
  to package 0.04, PUF-support base 0.84). At the runbook's 3.3 to 7.6 times
  Modal slowdown, that is about $9 to $21 (2.73 × 3.3 to 7.6; inferred). The
  sum leaves out ACS multispine staging, whose output the materialize stage
  reads. If a new-period base reruns it, add about $2.79 at local wall time,
  or $27.67 to $63.72 non-preemptible at the runbook's slowdown range. The
  engineering costs more than the compute.
