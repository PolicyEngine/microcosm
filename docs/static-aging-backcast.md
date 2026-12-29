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
| `static_aging` | Weights recalibrated to demographic cells, then one factor per column against the reweighted total (one for each sign in a column of both signs) | `microcosm.calibrate.static_aging`, with the annual builder's settings for its default method, Adam |
| variants | Static aging with other settings or another margin set | `static_aging_method(name, **settings)`; on the command line `--static-aging-variant NAME:key=value,...`, which starts from the Adam settings (a raking variant sets `epochs`, `learning_rate`, `l2_lambda` and `seed` to `null`, and `max_weight_ratio` too under `ratio_bounds="ladder"`). Settings are scalars: static aging's `nested` margins and ladder `pooling` are refused, so a ladder variant runs without the pooling step the annual builder adds |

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
- **Counts and averages separately.** Under a method that reweights only to
  demographics, the reweighting alone sets a program's recipient-count
  growth: a positive amount factor keeps every recipient a recipient, so it
  closes the total by changing the average. When the total is right the
  split between count and average is wrong: where recipients grow faster
  than the demographic cells imply, the count's predicted growth is too low
  and the average's too high (PWBM 2020 p.8; Immervoll et al. 2005), and
  where they grow slower, the reverse. A
  program quantity is scored as count, amount and average where its source
  publishes both a count and an amount; the table below lists each
  quantity's metrics.
- **Fitted rows are not evidence.** Every actual names its statistical series
  (`Actual.series`, a stable identifier, never a URL) and its kind
  (`Actual.kind`: an `outturn` or a `projection`). Every input but an
  index names its series too, and every input says whether its target-year
  value is a projection: the demographic cells, the population, each
  national total and each index, by slot in
  `ProjectionInputs.projected_inputs`. Each national total also
  declares its statistic: the columns whose sum it measures
  (`ProjectionInputs.total_columns`), by default every column that follows
  it. A series identifier names a table, which can hold several statistics
  (every Social Security type and the total), so the identifier alone does
  not say which statistic an input is. A method that brings its own cells
  says the same of them (`static_aging_method(demographics=...,
  demographics_series=..., demographics_projected=...)`). A row is `targeted`
  when the method fits it by construction, and fits the series and kind the
  row scores:
  - an unfiltered amount over exactly the columns one national total
    measures (a positive total: the amount and its actuals are positive, so
    a negative total measures another statistic, however it grows), on the
    entity whose weights preserve it, under a method that
    preserves that total, scored against that total's series. When other
    columns follow the total too, in the base frame or the projected one
    (in 2.145.3, 24 variables, from tips to
    retirement contributions, follow SOI's wage total: 22 by their own
    uprating and two by the engine's dataset overrides; it measures
    `employment_income_before_lsr` alone), the method must also grow each
    column by the total's growth, as uniform growth per capita and
    static aging (one factor per column, or one for each sign) do. Aggregated to another entity,
    a column keeps its growth when the weights fix the multiplier: a person
    amount summed to groups whose persons carry the group's weight, or a
    group amount broadcast to persons when, in both frames, each group's
    summed person weights are one constant multiple of its group weight.
    Otherwise it keeps it only under a method that scales every weight by
    one factor and every column by one factor on every record (uniform
    growth): equal weight growth alone lets a method move amounts between
    groups of different sizes and keep their group total. A method that
    keeps only the total's combined growth needs one multiplier across all
    the quantity's columns;
  - the unfiltered count of persons (the person entity of both frames)
    under a method that grows persons by the population, such as uniform
    growth, scored against the population's series.

  No count of cells is targeted, and no average: an average's count, of
  units with a positive amount, is not the population.

  The frames show a total's identity only approximately: weights that nest
  to a relative 1e-9 or scale by one factor within 1e-9 in log (ratios are
  read as differences of logs, never divided, and the greatest and least
  must lie within 1e-9 of each other, so ratios more than 1e-9 apart in log
  never pass for one merely because dividing would round them alike),
  amounts of both signs that cancel, a column
  the method creates, a column whose own total is zero. The population's
  rests on the method's `targets_population` declaration, which no frame
  check reads. So a population or amount row is targeted only when,
  further, the method's own predicted growth for it is the input's growth
  (log growths within 1e-9). Otherwise it is held out and its error scored.
  Each such comparison reads floats, so it passes only when the computed
  difference plus a bound on its rounding (2e-11 for two log growths, which
  allows for the rounding of up to eight levels and of their logs; about
  1.1e-12 for each log of a ratio of weights or values) is within 1e-9: a
  pass holds in exact arithmetic. A flag below is raised whenever its
  growth difference could be within 1e-9; the structural checks that
  decide whether a row can carry it (that the method keeps a sum's
  growth, say) are decided strictly.
  The check compares the prediction with the input, never with the actual,
  and a prediction that matches never targets a row by itself. A
  structurally matched row whose input and actual are of one kind is
  checked before the prediction is: unless they are shown to grow alike,
  the run is refused
  (below). A targeted row therefore scores an absolute log growth error of
  at most 2e-9, give or take rounding: its
  predicted log growth is within 1e-9 of its input's, which is within 1e-9
  of its actual's. Growth is compared and scored as a difference of logs of
  the levels, `log(target) - log(base)`, not as a ratio of factors, so a
  growth factor that would underflow or overflow a float keeps its
  precision. A frame's average grows as its amount less its count, each
  read this way, so an amount per count that rounds below a float's full
  precision keeps its growth; an actual's average derived from its amount
  and count is refused below that precision. A frame's count is the sum of
  its weights and its amount the sum of each weight times each value, each
  exact and then rounded once to the nearest float (`math.fsum`, with each
  product's rounding error added back by `math.fma`; products too small or
  too large for that are summed exactly as integers), so values of both
  signs that cancel keep their precision. A column must hold values a float
  holds exactly (floats, booleans, and integers a float holds: every one up
  to 2**53 in magnitude and some past it); one
  that does not is refused. Rounding once moves a level by at most one part
  in 2**53 of it, except an amount below a float's normal range: one that
  rounding moves by more than 1e-12 of it (`MEASUREMENT_RTOL`) is not
  measured at full precision. A base or survey frame with one is refused,
  and a prediction with one is unscorable. Actual levels are finite and
  positive, so a targeted row is always scorable.

  Where a caller's values enter the harness (the constructors of its
  classes, `backcast`, `actuals_from_frame`, `measure_quantity`,
  `require_cell_coverage`, `uniform_growth` and `static_aging_method`), it
  reads a number only when its type is exactly a Python `bool`, `int`,
  `float`, `Fraction` or `Decimal`, or one of NumPy's own boolean, integer
  or float scalar types, matched by identity. A subclass of any of them is
  refused, since its own operations could give another value on each read. A
  Fraction is read as the number its parts hold, in lowest terms. A year is
  read only as an integer of those types. A string of any `str` type
  (NumPy's `str_` among them) is read as its characters, through `str`'s own
  method, before it is checked, compared or tested for emptiness; a method's
  `cell_series` that is both a string and a mapping is read as one name.
  Each input mapping or collection is read once and stored as read; a series
  value the harness cannot read is kept only as a description of it, which
  no method can read as a number. `static_aging_method` collects every
  keyword before binding any, each name read as its characters, and reads
  each setting once, as the value both the fit and the description use: a
  string as its characters; None, True or False; an integer of a Python or
  NumPy integer type; or another real number of a type the harness reads, as
  the nearest float (an infinity or NaN as itself, for the fitter to judge;
  a value no float holds to one part in 2**53, or a signalling decimal NaN,
  is refused). A setting of any other type, a subclass of a number type
  included, is refused. Before static aging runs, each column the inputs map
  to a series is read as floats, and a value that is not finite, or that a
  float does not hold exactly, is refused, whatever its factor: static aging
  scales each such column as floats, at a factor of 1 too, where uniform
  growth leaves a column at factor 1 as stored. Static aging matches every
  person row to each cell by NumPy's equality; where that match differs
  from the exact one (integers past 2**53 that collide when compared as
  floats, against a float cell or in a sparse uint64 column pandas converts
  to floats), or raises (a pandas NA in an object or nullable boolean
  column, a decimal signalling NaN), the frame is refused before the fit,
  as is a projection cell holding a missing value. A nullable numeric
  column's NA reaches static aging as NaN and, like NaN, matches no cell.
  After the fit, a column whose factor
  would take a value past a float's range, or round a nonzero one below its
  normal range, is refused, each sign of a signed factor checked, as
  uniform growth refuses one. So is a factor for a column mapped to a total
  whose computation left a float's normal range, where a float rounds by an
  absolute amount: a base or aged weight times a value, or the growth times
  the base total, below 2**-1022, or the factor itself not above it. The projection must carry the target year,
  and under `anchor="frame"` the base year too; under `anchor="projection"`
  a method's own `demographics` may carry the target year alone. The
  harness's own classes
  (`Actual`, `ActualSet`, `Quantity`, `Filter`, `Source`,
  `ProjectionInputs`, `ProjectionMethod`, `MethodOutput`) and the
  demographic and series projection classes are read only as themselves: a
  subclass is refused, except an `ActualSet` subclass, which `backcast`,
  `run_us_backcast` and `engine_outturn_identities` read once, through its
  iteration, into an `ActualSet`. A method's output is read once. A
  column of a pandas type NumPy does not store (sparse, nullable,
  categorical, Arrow) is read value by value, as iterating it gives them, so
  a sparse column of dates or durations is read as dates or durations, which
  every reader refuses, not as the integer counts of their ticks. A frame's
  ids and group memberships must be integers: a NumPy integer column, or a
  column of another type whose every value is a Python or NumPy integer. A
  float id (a whole one included), a boolean, a decimal, a date, a duration,
  a string or a missing value is refused by name where members are matched
  to their groups, and counts as another row where a projected frame's rows
  are checked against the base frame's (a person id is read only there, so
  an amount whose fit only that check could show is held out).
  microcosm-frame's unit builders store int64 ids, accepting integer
  inputs within int64's range.
  Ids are compared exactly, whatever their integer
  types or pandas column types (sparse, nullable, categorical, Arrow): as
  NumPy stores them when it does, otherwise value by value, each as a
  Python integer, both where the harness matches members to their groups and
  where it checks a projected frame's rows against the base frame's. The
  frame's own weights are placed by microcosm-frame, which matches ids as
  NumPy compares them: an int64 with a uint64, or a pandas column converted
  to floats, through floats. A frame whose match differs from the exact one
  for any of its groups (ids past 2**53 that round together) is refused
  wherever the harness reads its weights (measurement, cell coverage, the
  nesting checks, the cell filter and static aging's fit), stored weights
  and another group's included: the frame's own operations, static aging's
  reads of each mapped column's entity among them, go through that match,
  and the harness refuses the frame rather than track which read goes
  through which group. Each
  margin is reported as the list of its columns. The US entry points read
  their years the same way, and read every name, identifier, version, digest
  and file path that selects a statistic, its role or the file read as its
  characters (a path-like object through its `__fspath__`, once): quantity
  names (`us_quantity`, `run_us_backcast`), the paths of the base H5, the
  Chronicle facts, the series file and the SSA population file, the
  Chronicle digest, a captures mapping (`us_actuals`, read once as the
  manifest is), the series inputs `engine_outturn_identities` reads (once,
  as their class, before any lookup), the engine version, the command-line
  arguments `main` is given, and each number in a static-aging variant (read
  as the decimal it writes). Past those entry points the harness reads
  values it has already checked: a direct call to a query method
  (`ActualSet.years`, `ProjectionInputs.input_series` and the like) or to a
  US file parser takes its arguments as given. These rules cover values of
  Python's built-in types and of NumPy's and pandas': where the harness
  reads a number, a year or one of its own classes, a type outside the set
  it allows is refused, by the value's exact type, and a string of any `str`
  type is read through `str`'s own method. Outside them are objects whose
  own methods misreport their value (string subclasses that are mappings, a
  `__str__` with side effects, values that print as one number and multiply
  as another, a lying `__hash__`), keyword aliasing through a key's `__eq__`
  (Python binds a keyword to a named parameter by the keyword's own
  equality, before any harness code runs), and a harness object built around
  its constructor. The harness trusts the code and containers it is given
  (method callables and what they report, collections and mappings, the
  frame with its tables, labels, schema and weights, the projection classes,
  which convert what they store) and checks the values they hold. It does
  not guard a value changed after it was given. A file read more than once
  (the base frame, a Trustees population file) is hashed before the first
  read and again after the last, and refused if it changed. Filters and
  cells compare a unit's value with an allowed or cell value alike: a string
  only with a string, a number by its exact value, an infinity by its sign.
  A missing value (a signalling decimal NaN included) is refused in a
  filter, as an allowed value or in its column, and as a weighted person's
  cell value in the coverage check; elsewhere it matches no cell. Anything
  else, on either side, is refused by column.

  A count of cells the method fits, one or several, is held out. When the
  method fits each cell's growth (`fits_cell_growth`), every person it
  counts, in both frames, is in a selected cell and the cells are of the
  actual's series and kind, its row is marked `constituents_fitted`; a
  method that fits target-year levels instead marks none. Static aging
  fits each cell to the frame's base count times the cell's published
  growth, so a sum of cells grows by the frame's base composition, while
  the published total grows by the published one, and the two can differ
  when the compositions do. A count of one cell is sure to grow as the
  cell's fit only when the method keeps each person, their cell values and
  the weights the fit set, which the frames cannot show. Moving persons
  between cells, as an uprating factor on a cell column can, removes that
  guarantee: the method can fit the count of one set of persons and predict
  another's, though a swap of equal weights can leave the count as fitted.
  Either way the error is evidence, though not
  independent of the fit: each summary counts such rows in
  `n_constituents_fitted`, and the mark never moves a row out of a
  summary. Every US count of persons by age and sex sums many Census
  cells; a test enumerates them.

  Part of a total's statistic is held out whatever its growth. Under a
  method that grows each column by the total, and aggregated where the
  method keeps each column's growth, a part whose predicted growth and
  actual growth are both the total's (log growths that could be within
  1e-9 after allowing for rounding, same kind) scores an error of about
  zero by the method's algebra. That is evidence if the total measures
  every column, and a fit if it measures that part alone and its statistic
  was not declared, so the row is flagged (`same_growth_part_of_total`, and a
  section of the Markdown) for the declaration to be checked. The role and
  the summaries do not change.

  The same quantity from another series is evidence. Social Security uprated
  by SSA's calendar-year payments fits those payments and no other series.
  A projected input never fits the outturn of its own series, and an outturn
  input never fits a projection. Roles come from these declarations, never
  from the actuals' growth. Growth only corroborates them: when a row would
  be targeted, the input must be shown to grow as the actual does (log
  growths within 1e-9, after allowing for rounding), or the run is refused:
  an input and an actual that claim one statistic but grow apart contradict
  that claim (two vintages, say, or a misread value), and a pair within
  2e-11 of the tolerance cannot be told either way. When the input a
  method grows a row by is of one kind and grows as an actual of the other
  (log growths that could be within 1e-9, allowing for rounding), the row
  stays held out and is flagged (`same_growth_other_kind`, and a section
  of the Markdown): an independent forecast can be right, and an outturn
  mislabelled as a forecast looks the same, so the flag asks the reader to
  check its provenance. A quantity's actuals must be of one kind in both
  years.

  `--series-from-engine` names engine totals from `ENGINE_OUTTURNS`, a
  registry by policyengine-us version of which parameter holds which outturn
  over which years, read from that version's parameter files. It lists
  2.145.3 and 2.180.7, whose three registered files are the same, and
  2.239.23 and 2.247.2, which also share theirs: their two SOI files run to
  tax year 2023 where the earlier ones stop at 2021. In all four,
  `calibration.gov.cbo.social_security` holds SSA Table 4.A3 calendar-year
  payments through 2023. In 2.145.3 and 2.180.7 the SOI Social Security total
  that uprates the four Social Security columns grows as those payments from
  2021 to 2023, so the payments row is targeted for pairs within those years.
  From 2.239.23 that total holds SOI's own values through 2023, which are
  another series, so the payments row is held out for the same pairs. SOI's
  wage total is an outturn through 2023 there, so the wage row can be targeted
  for every pair of tax years the feed carries. A registry entry can name the
  columns its series measures: SOI's wage total measures
  `employment_income_before_lsr` alone, and SOI's Social Security total the
  four types, though the engine also uprates `social_security` and
  `employment_income` by them. A total that does not drive every named
  column, because one is missing from the frame or follows another total,
  keeps the engine's name, so no row is scored against it, but it is
  still an outturn over the pair, not a projected input. The captured
  payments corroborate the registry and never extend it: if they grow
  otherwise the run is refused, and an engine total the registry does not
  list stays a projection however closely it matches an actual. A version
  not in the registry is refused.
  Census estimates scored under SSA Trustees projections, or under the
  engine's own population, are held out the same way. When several columns
  follow one total, as the four Social Security columns do, only the
  statistic the total declares can be targeted, by default their sum.
  Under a method that grows each column by the total (uniform growth per
  capita, static aging), each type's amount grows at the total's rate by
  construction, not by a fit to its own actual, so each type is held out,
  even when its actual happens to grow exactly at that rate. Uniform
  aggregate growth predicts each type at the total's growth times
  population growth, and targets none of these rows.
- **Projections are compared apart.** Rows scored against a projection, such
  as CBO's baseline, carry `actual_kind: projection`. `summary()` and
  `common_summary()` cover rows scored against outturns only;
  `projection_summary()` and the report's "Comparisons with projections"
  section cover the rest, so a run on projected years alone never reads as a
  backcast.
- **Equal evidence.** Methods fit different rows, so their own summaries can
  cover different quantities. `common_summary()` scores every method on the
  rows all of them hold out.
- **Failures count.** A method whose predicted target-year level for a row
  (for an average, its amount or count) is zero, negative, not finite or not
  measured at full precision (above) has no growth error there (the base
  frame's levels and the actuals are checked finite and positive first).
  Its summaries for that metric, including the common summary, are then
  `complete: false`, with no mean or maximum. The report lists each such
  row under "Unscorable rows". A targeted row cannot be one: its predicted
  log growth is within 1e-9 of its input's.
- **Vintage.** `realized` inputs (the target year's actual demographics and
  series) score the method alone. `forecast` inputs (projections made by the
  base year) score the method and the forecast together; every input is
  then a projection, and inputs that name some as projected and leave others
  out are refused, not relabelled. `mixed` inputs (outturns beside
  projections, or projections made after the base year, every input then
  projected) do neither cleanly; the engine's parameters are mixed.

The harness fails closed. It refuses a missing or non-positive actual, or
one whose amount per count a float cannot hold at full precision, a base or
survey frame whose amount it cannot measure at full precision, a period
type or series that changes between the two years, a frame for the wrong
year, inputs that do not cover both years, leave a total's series unnamed
or map a column to a total or index that grows by a factor that is not a
finite number above the least normal float, 2**-1022 (uniform growth refuses
such a population growth, weights it would scale past a float's range or
below its normal range, amounts it would scale past its range or round below
its normal range, and a column to scale with a value a float does not hold
exactly; static aging, which does not read the population, runs, and refuses
a column whose fitted factor would scale a value past its range or round one
below its normal range, or whose factor for a total it computed through a
value below 2**-1022 or that is not above it; called on its own, either
method refuses such a series growth too), a series mapped to a column of the frame's ids or
group memberships, a demographic projection whose years do not carry
exactly the same cells in the same order, an input and an actual of one statistic and kind not
shown to grow alike, a series value, population or actual value that is not a real
number a float holds to one part in 2**53 (a decimal 3e-324, which a float
holds only as 5e-324, say), a series value that is not finite, a column of
dates, durations or strings, a column value a float does not hold exactly, a
NumPy array subclass, structured array, date or duration given as a filter
column or written to a report, a
filter bound a float does not hold exactly, a quantity whose column the
frame lacks, a filter
column with missing values, a count margin that does not decide its count,
a person a reweighting method cannot place: one in no cell the
projection carries, or, under static aging's default `anchor="frame"`, in a
cell with a zero base-year count (under `anchor="projection"` static aging
fits that cell to the projection's target-year count), and a frame whose
cell columns static aging would match to the cells other than exactly. It
refuses group ids and memberships that are not integers.

## The arithmetic contract

**A prediction is the method's float64 output, and every quantity is measured
on the stored values.**

**What the harness scores.** The harness scores each candidate method as the
method computes it: the weights it fits, the factors it computes and the
values it scales, each rounded as that method rounds it.
- `static_aging_method` is scored as `microcosm.calibrate.static_aging`'s
  `static_aging` and `frame_for` compute it, factors included.
- `uniform_growth`, which `microcosm.calibrate.backcast` implements, computes
  each factor it applies from the levels the harness holds, and rounds it
  once:
  - P_t/P_b for every weight;
  - I_t/I_b for an index;
  - for a total, T_t·P_b/(T_b·P_t) per capita (`uniform_per_capita`), or
    T_t/T_b in aggregate (`uniform_aggregate`).
- In both methods, applying a factor to a weight or a value is the method's
  output. The harness composes no other factor.

**Rounding inside a method is the method's answer.** The harness does not
compare a method with an exact-arithmetic version of itself, so rounding
inside a method's output is not a harness error. That includes:
- a scaled value that rounding moves across a filter's cutoff;
- a unit whose net a method's per-value rounding moves across zero;
- a signed total that per-value rounding moves.

**How the harness measures** (`measure_quantity`, `Filter.mask`,
`_measured_log_growth`, `_LOG_ERROR`):
- A filter compares each stored value exactly, or refuses its column by name.
- A unit is a recipient when the exact sum of its stored values is positive.
  The harness decides that sign exactly.
- A count is the exact sum of the stored weights of the units the filters
  keep. For a quantity with amount columns, it counts only the kept units that
  are recipients.
- An amount is the exact sum, over every unit the filters keep, recipient or
  not, of its stored weight times each of its stored values.
- Each count and amount is rounded once to float64. An amount below the
  float's normal range that this rounding moves by more than
  `MEASUREMENT_RTOL` (1e-12 of it) is refused on a base or survey frame where
  the quantity scores its amount or average, and unscored (NaN), with the
  average read from it, on a prediction.
- A measured average is its amount over its count, rounded once, and NaN when
  the count is 0. A growth is log|target| − log|base| in float64 when both
  levels are finite, nonzero and of one sign, and NaN otherwise.
- A measured average's growth, from the base frame to a prediction, is its
  amount's growth less its count's. An actual's average, given or derived as
  the exact quotient of its amount and count rounded once (`Actual`,
  `actuals_from_frame`), grows as the log ratio of that level.
- Each log is the platform's `math.log`, taken to be within four units of
  2**−43, the last place of a log near its largest magnitude (`_LOG_ERROR`).
  The tolerance tests allow for that (`_LOG_ERROR`, `_GROWTH_ERROR`).
- The survey reader stores each raw household weight w as w ×
  `ASEC_WEIGHT_SCALE` (the float nearest 0.01), times a pool scale that is
  exactly 1 for one year, rounded once. That is within 1.19 parts in 2**53 of
  w/100. The frame stores that weight.

**What the harness refuses.** A method's arithmetic that leaves the float's
range is refused by name, as before:
- static aging's factor for a total whose arithmetic passes below the least
  normal float (2**−1022), or that is not above it
  (`_require_normal_factors`);
- a series growth that is not a finite factor above 2**−1022
  (`_require_full_growths`, and `ProjectionInputs.require_years` on a run),
  and, in uniform growth, a population growth or a column's factor that is not
  one;
- in both methods, a value scaled past a float's range or rounded below its
  normal range (`_scaling_loses`);
- in uniform growth, a weight scaled past a float's range or below its normal
  range, or a weight total past its range.

An infinite level that a growth reads is refused on a base frame or an actual,
and unscored (NaN) on a prediction. A measured average's growth reads its
amount and count, so a measured average outside a float's range still has its
growth scored.

**In scope for review:**
- a measurement that differs from this description;
- a factor, growth or scaled value outside the float's range that is neither
  refused nor unscored;
- a false refusal;
- a math or documentation error;
- a wrong answer from any other cause.

**Out of scope:** rounding within a method's output, however a filter cutoff,
a recipient test or a cancelling net amplifies it.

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
| `cbo_retirement`, `cbo_disability`, `cbo_survivors`, `cbo_dependents`: count, amount, average; `cbo_beneficiaries`: count | CBO February 2026 baseline projections: OASI (51308) and DI (51307) | December | 2025 to 2036; survivors to 2032 |
| `fns_snap_households`: count, amount, average; `fns_snap_persons`: count | FNS SNAP national summary, fiscal-year files | Fiscal year | 2022 to 2025 |
| `soi_wages`: count, amount, average | IRS SOI Table 1.4, from the pinned Chronicle feed | Tax year | 2020 to 2023 |

Notes:

- Census quantities and cells use the annual builder's SSA age cells (80 to
  84 at 80, 85 and over at 85) in a cell column beside the raw `age`, so a
  person aged 82 or 90 falls in a fitted cell. The Census parser refuses a
  file that lacks a year, sex or single age, has a non-integer code or a row
  outside the published sexes and ages, or whose ages and sexes do not sum to
  its totals.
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
  current-pay stocks, so each type's amount is its count × average × 12. A
  December stock counts those paid in December; it stands in for the
  frame's count of those who received a payment in the year, which it is
  not. The
  all-beneficiaries rows (`ssa_beneficiaries`, `cbo_beneficiaries`) score the
  count only; the amount is scored separately, against the calendar-year
  payments (`ssa_oasdi_benefit_payments`). CBO's outlays
  are not scored. They are fiscal-year totals, and the payments row is a
  calendar-year total, so the two are not comparable. SSA's payments
  capture (Table 4.A3) ends in 2025 and CBO's tables run from 2025 to 2036,
  but no CBO outlay stands in for a later year. CBO's outlays by type are
  never a comparator for a type's count × average.
- CBO's December beneficiaries and average benefits by type stand in only
  for a pair of years that SSA's December snapshots do not both cover, such
  as a 2025-to-2029 projection, and then for both years, so one series gives
  the growth. They are projections, not outturns: each actual has
  `kind: projection`, and their rows are compared apart from the backcast.
  The types group CBO's rows as the snapshot's rows are grouped (the
  grouping `population_structure_holdout` holds). CBO publishes the tables
  as PDFs; each PDF is committed with its `pdftotext -layout` rendering,
  which the parser reads, and both digests are checked. A type with a row
  published as "fewer than 500 people" (parents of deceased workers from
  2033) stops the year before. `cbo_beneficiaries` adds the two published
  Total Beneficiaries rows, so it runs to 2036 (2025: OASI 62,461 plus DI
  8,245 thousand); its rows cite the OASI table as source and the DI table,
  with its digest, in the locator.
- `cbo_di_benefit_outlays` reads CBO's DI benefit outlays as regular plus
  retroactive benefits, by fiscal year (FY2025: 141.9 plus 15.5, $157.4
  billion), the line to compare with DI dollars. No row scores it yet: the
  frame's years are calendar years, and the frame's dependents column mixes
  DI and OASI dependents.
- policyengine-us `calibration/gov/cbo/social_security.yaml` holds SSA's
  calendar-year 2023 payments (1,379,268M) but not SSA's 2024 figure: it has
  1,454,424M for 2024, against 1,471,373M in Table 4.A3. Its 2023 to 2024
  growth is 1.0545 (1,454,424 / 1,379,268), against 1.0668 on the calendar
  year (1,471,373 / 1,379,268): annual growth rates 1.23 percentage points
  apart (inferred from those two ratios). From policyengine-us 2.239.23 the
  file says that its 2024 and 2025 values are CBO's fiscal-year actuals. The
  SOI Social Security series that uprates the four columns is extended by it.
  `--series-from-engine` therefore refuses a base before 2024 with a target
  from 2024 on when a frame column follows an engine Social Security total;
  pass `--series` with calendar-year totals.
- 2025 Social Security payments may include retroactive amounts under the
  Social Security Fairness Act
  ([H.R. 82](https://www.congress.gov/bill/118th-congress/house-bill/82),
  Public Law 118-273, signed January 5, 2025), which repealed the Windfall
  Elimination Provision and Government Pension Offset for benefits payable
  after December 2023 ([SSA](https://www.ssa.gov/benefits/retirement/social-security-fairness-act.html)).
  No committed capture separates those amounts, so their presence in the
  2025 figures is inferred, not measured.
- What is not covered: SSA's Annual Statistical Supplement (Table 5.A1,
  [2025 edition](https://www.ssa.gov/policy/docs/statcomps/supplement/2025/5a.html))
  publishes December beneficiaries and average benefits by type. Its Table
  5.A1.1 (retired workers by single age) is captured for the engine-free G
  test (`docs/static-aging-social-security-rows.md`); no backcast row reads
  the supplement, and the snapshot stands in for its by-type totals. One
  test checks that the two agree for retired workers in December 2024: the
  count at the snapshot's published precision (thousands) and the average
  benefit exactly (`test_table_5a11_reads_all_retired_workers_by_single_age`).
  For every other type and month, that they agree is inferred, not checked.
  SOI covers wages only; another Table 1.4 measure needs a quantity and a
  frame column for it.
- The Chronicle SOI facts are not committed captures: the run reads the
  pinned feed file and checks its digest.

## Running it

```bash
uv run python tools/report_us_static_aging_backcast.py --base-h5 BASE.h5 --base-year 2024 --target-year 2025 --vintage mixed --series-from-engine --output-dir backcast-2024-2025
```

- `--demographics census` (the default) uses the committed Census estimates;
  a path uses an SSA Trustees population file instead. The file's sha256 must
  be listed in `TRUSTEES_POPULATION_FILES`, which gives its report year and
  coverage (now the 2024 report's `SSPopJul_TR2024.csv`, 1941 to 2100, ages
  0 to 100); the file's name settles nothing. Its cells and, unless the
  series file gives a population, its population are projections.
- `--series FILE` reads `totals`, `indices`, `column_series`, `series_ids`
  (exactly one series identifier per total), `source`, an optional
  `total_columns` (the columns a total measures, when fewer than follow it),
  an optional `population` by year with its `population_series`, and an
  optional `projected_inputs`, from JSON. `projected_inputs` lists the
  inputs whose target-year values are projections: total and index names,
  and `"population"` for the population. The file is read strictly: a
  repeated key at any level, an identifier that is not a non-empty string
  with no surrounding spaces, a year that is not four ASCII digits, or a
  `series_ids` entry for no total is refused. Numbers are read as the
  decimals the file writes: one a float holds only past its range, or
  below its normal range to more than one part in 2**53 of it (3e-324 and
  7e-324 would both read as 5e-324), is refused by name and year. In this
  example the four types follow the payments total, which therefore
  measures their sum (no `total_columns` needed), so
  `ssa_oasdi_benefit_payments` is its statistic:

  ```json
  {
    "source": "SSA OACT Table 4.A3; CBO Demographic Outlook population",
    "totals": {"oasdi": {"2024": 1471373e6, "2025": 1596519e6}},
    "column_series": {
      "social_security_retirement": "oasdi",
      "social_security_disability": "oasdi",
      "social_security_survivors": "oasdi",
      "social_security_dependents": "oasdi"
    },
    "series_ids": {"oasdi": "ssa.oact.table_4a3.oasdi_benefit_payments.calendar_year"},
    "population": {"2024": 346588000, "2025": 349806000},
    "population_series": "cbo.demographic_outlook.population",
    "projected_inputs": ["population"]
  }
  ```

  `--series-from-engine`
  reads the series and the population from policyengine-us, so the uniform
  methods grow weights by the engine's own population parameter (CBO's
  Demographic Outlook in policyengine-us 2.145.3), not by the Census
  estimates they are scored against. `--no-series` moves weights only.
- `--vintage` is checked where the inputs settle it: Census demographics are
  outturns and refuse `forecast`, engine series require `mixed`, a Trustees
  population refuses `realized`, and a `forecast` needs a Trustees report
  published by the base year. Under `forecast`, a series file must list
  every total and index, and its population when it gives one, in
  `projected_inputs`; one it leaves out would be an outturn, and the run is
  refused. `mixed` needs some input named a projection. The engine's
  indices, like its totals, count as projections.
- With no `--quantities`, every scorable quantity is scored, and the rest are
  listed in the report with the reason. Named quantities must all score.
- The tool writes `backcast.json` (rows, the three summaries `summary`,
  `common_summary` and `projection_summary`, input series,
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
  static aging read. Each age is read by its exact value and must be a
  whole, nonnegative number (a boolean, a missing value or a decimal just
  under a whole number is refused); it is capped at 85 before the builder's
  `age_cells` reads it as a float, so an age no float holds exactly is not
  rounded into a cell.
- Cells, population and series totals measured on the later survey are
  realized inputs from the same series as the actuals, so the population
  and amount rows they fit are tagged `targeted`, as they should be. A
  count of cells, one or several, such as people 65 and over by sex, stays
  held out with `constituents_fitted` set. Social
  Security by type, when every type column follows the one total, is held
  out under every method: the total measures the sum of the types, so each
  type is another statistic, whatever its growth. Uniform growth per
  capita and static aging both predict each type at the total's growth, so
  the amounts by type cannot tell those two apart; their counts and
  averages can. Uniform aggregate growth, which also grows every weight by
  population growth, predicts each at the total's growth times population
  growth.
- A targeted row scores an absolute log growth error of at most 2e-9, give
  or take rounding, so the gate needs no
  tolerance of its own on targeted rows. Under Adam, the default, a cell
  static aging could not reach within its weight bounds shows in the
  held-out counts of its cells; raking refuses the year instead.

The planned gate:

- Social Security rows from income year 2018 to 2023, which needs one new
  CPS ASEC pin (income year 2018). With the existing pins that gives one
  endpoint comparison, a single five-year growth from 2018 to 2023, not the
  years between; each intermediate year needs its own pin. That span avoids
  the Social Security Fairness
  Act and the engine's 2023-to-2024 series break, provided totals use SSA's
  calendar-year payments. Other rows also run on 2022 to 2025 with existing
  pins, where Social Security rows are labelled as affected by the Act.
- A method known to be wrong for these rows must fail: per-capita uniform
  growth (policyengine-us 2.145.3, `policyengine_us/tools/per_capita_uprating.py`),
  which ignores the shift in age structure. If it passes, the
  test cannot tell methods apart. The synthetic tests show the pattern.
- Cells, statistic, pass rule and tolerances are registered and reviewed
  before the scored run that gates a method. Tolerances come from the
  survey's own sampling error.

The draft registration specifies the statistic, absolute log growth error,
and compares methods with the harness's `common_summary()`: the mean and
maximum by metric over the rows every method holds out. Not built yet: the
tolerances, the negative-control check, a rate metric, and the scored run that
gates a method. The reader for one CPS ASEC year (`read_asec_year_frame` in
`us_runtime/survey_backcast.py`) and the inputs and actuals it measures are
tested on synthetic files. Two checking runs also read the pinned files for
income years 2022, 2023 and 2025 and refused none; the registration's opening
says what each did.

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
  (the feed ends at tax year 2023), and each Census age-sex group under static
  aging sums cells the method fits (held out, with `constituents_fitted`
  set). Under `--series-from-engine` the rows that stay held out are SSA's
  counts, amounts and averages by type, its count of all beneficiaries, the
  OASDI payments total
  (the engine's 2025 value is CBO's February 2026 baseline figure, which the
  parameter file cites to Table 3-1, row 11, of CBO's fiscal-year budget
  projections, not SSA's calendar-year payments), and the Census population
  total (the engine grows weights by its own population).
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
  $8.53 at locally measured wall time (materialize 7.51, calibrate 0.14, qa
  to package 0.04, PUF-support base 0.84; inferred, 7.51 + 0.14 + 0.04 +
  0.84). The runbook measured Modal 3.3 to 7.6 times slower per chunk, and
  3.93 times over chunks 1 to 29. Applied to the whole run, that is about $28
  to $65 at the per-chunk range (8.53 × 3.3 = 28.1 and 8.53 × 7.6 = 64.8;
  inferred), or about $33.52 at the 3.93 figure (8.53 × 3.93; inferred). The sum leaves
  out ACS multispine staging, whose output the materialize stage reads. If a
  new-period base reruns it, add the runbook's $2.79 at local wall time, or
  about $9 to $21 at the same slowdown (2.79 × 3.3 = 9.2 and 2.79 × 7.6 =
  21.2; inferred, since the slowdown was measured on materialize, not on
  staging). Those are standard prices, like the figures above other than
  materialize's, which is always non-preemptible, at three times the standard
  price; the runbook lists staging at $8.38 non-preemptible at local wall time.
