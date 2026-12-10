# Static aging

`microcosm.calibrate.static_aging` projects a base-year frame to later years.
It reweights a fixed cross-section independently for each year and supplies
annual budget-window estimates. Dynamics remains the separate path for
individual trajectories. See the design decision in
[#333](https://github.com/PolicyEngine/microcosm/issues/333).

## The split

Two things change between years, and the step keeps them apart.

**Weights carry who exists.** For each projection year the operator recalibrates
the weight entity's weights to that year's projected population by demographic
cell. The US reader supplies age and sex from SSA's Trustees Report; the package
does not yet include a UK projection reader. It targets demographics only. A program count
or an income total is an output of rules, take-up and demographics; a weight vector forced to match
one can no longer be wrong about it, so it can no longer be checked. Filers
by income bin has the same problem in income form.

**Factors carry how much.** A column that follows a national total (an IRS
SOI series, a CBO projection) gets the factor that makes its weighted total
under the year's weights grow, from the base year, by exactly the total's
projected growth, so the factor absorbs only what demographics did not
explain. The series' level is never imposed: a column may follow a series
for a broader concept than its own, as every dollar input on the default AGI
series does. A column that follows a per-person rate or a price index (CMS
per-capita spending, CPI-U) gets the index ratio. Columns in a column group
share one factor over their sum instead ([column groups](#column-groups)).
Unmapped columns carry over unchanged.

**Program counts are predictions.** `score_predictions` compares the
projected frame's counts and totals with an external projection and reports
the ratio. Nothing feeds back.

## Anchoring

By default each cell's target is the frame's own base-year weighted count
times the projection's growth for that cell (`anchor="frame"`), so the
base-year calibration is kept and only projected change is applied. The
population concepts differ (SSA's area population runs above the frame's
Census-calibrated total), and forcing the level would move the base year.
`anchor="projection"` targets absolute counts for a frame that should adopt
the projection's level.

A cell is *supported* when a person with a positive base weight holds it.
Weights move multiplicatively from their base values, so records with zero
base weight cannot carry a target, however many of them a cell holds.
Support is decided once, before any pooling or rescaling, for demographic
and nested cells alike. An unsupported cell's target under
`anchor="frame"` is 0, and it never takes a growth.

Under `anchor="frame"` a supported cell's growth is the projection's count
in the year over its count in the base year, which needs a positive
base-year count:

- A supported cell that the projection counts zero in the base year and
  positive in the year raises `ValueError`, naming the cell and the year:
  growth from zero is undefined, and taking it as 1 would keep the frame's
  count while the projection says the cell grew from nothing. Pool such
  cells in the projection.
- A supported cell that the projection counts zero in both years keeps the
  frame's count (growth 1). The year lists it in `zero_source_cells`, with
  its margin (`"demographic"` or `"nested[i]"`), its label, its parent group
  (nested cells only) and its base-year count.
- A supported cell whose target is not finite in float64, as when a
  subnormal base-year count gives a growth and a target past float64's
  largest value, raises `ValueError` naming the cell and the year.
- The target is the frame's count times the growth, `b * (p / q)`, taken
  directly wherever the growth and the target are normal numbers. Either step
  can over- or underflow though the target itself is a normal number: a
  frame count of `1e100` and a projection from `1e200` to `1e-150` is a
  growth of `1e-350`, which float64 rounds to 0, and a target of `1e-250`.
  Such a target is taken again from the three counts' mantissas and powers
  of two, with no intermediate rounding. That 0 used to reach Adam as the
  cell's target, and the ladder's pooling as a zero to pool away.
- A supported cell whose frame count and both projection counts are
  positive, but whose target, taken that way, is 0 or below float64's
  smallest normal value (about `2.2e-308`), raises `ValueError` naming the
  cell, its counts and the year, before any pooling: a target rounded to 0
  or to a subnormal value would be met as another count, or pooled away,
  though the projection gives the cell people. Nested cells' counts before
  scaling follow the same rules.

Under `anchor="projection"`, raking refuses an unsupported demographic cell
with a positive target: it raises
`RakingInfeasibleError` naming the year and the cells, before any pooling,
which would otherwise hand that target to the cells pooled with it. Pool
such cells in the projection.

Match the projection cells to the survey's age codes before fitting. Census
CPS ASEC codes age 80 for ages 80–84 and age 85 for ages 85 and above
([2024 data dictionary, page 35](https://www2.census.gov/programs-surveys/cps/techdocs/cpsmar24.pdf#page=35)).
For such a frame, call `ssa_population_projection(..., age_top=85,
age_bands={80: 84})`. The reader sums SSA counts within each band before
calculating growth; it leaves the frame's stored age values unchanged.
Applying single-age-80 growth to the entire 80–84 group would misstate its
projected population.

`cbo_population_projection` reads CBO's Social Security area population
projection (`ss_area_population_2026-01.csv` in US-CBO/cbo-data for the
January 2026 baseline) into the same cells. CBO's file gives persons by
year, single year of age to 99 and an open `100+`, sex and marital status;
the reader sums out marital status and pools ages with the same `age_top`
and `age_bands` arguments. Both readers refuse an `age_top` or band edge
above the file's top age (SSA's highest `Age`; CBO's open `100+`), since that
age holds everyone that age and older.

The readers check every row before they sum rows into cells, because a bad
row would change a cell's count without failing. Each check that compares a
number runs on the parsed float, before any integer cast, which would
truncate `40.5` to 40 or wrap a huge value into a plausible one. Each reader
checks its arguments first (`label` for a buffer, then `age_top` and
`age_bands` or the band edges), and a file pandas cannot parse at all (an
empty one, say) raises pandas' own error. Then:

- SSA (`ssa_population_projection`, `ssa_marital_projection`): a file
  missing a column the reader reads (`Year`, `Age`, and `M Tot` and `F Tot`
  or the eight marital columns) is refused, and so is one with a header but
  no data rows. The reader reads `Year` and `Age` as text. Years must be
  whole numbers from 1900 to 2300 and ages whole numbers from 0 to 150, and
  each label, stripped of spaces, must be written in digits as CBO's must
  (`15`, or `15.0`): `15.00000000000000001`, `2024.0000000000000001`, `1e1`
  and `-0`, which a float parse reads as whole numbers, are refused, naming
  the first bad row. Each (`Year`, `Age`) may appear once; and every
  year must hold the same ages
  (they need not be contiguous). A missing pair is refused, naming it and
  the number of rows missing. Every count the reader sums (`M Tot` and
  `F Tot`; or the eight marital columns, `M Sin` to `F Div`) must be a
  finite, non-negative number on every row, ages below the first marital
  band included, checked before any cast or sum: the sum would skip a blank
  count, shrinking its cell, and a negative count could cancel another
  row's in a pooled cell. The first blank, non-numeric, non-finite (`inf`,
  or `1e400`, which overflows float64) or negative count is refused, naming
  its (`Year`, `Age`, column) and value, and so is a column pandas reads as
  Booleans, which a float cast would turn into 1 and 0. pandas reads `NA`,
  `null` and its other missing-value markers as blank, so they are reported
  as blank counts.
- CBO (`cbo_population_projection`, `cbo_marital_projection`): a file
  missing a column the reader reads (`year`, `age`, `marital`, `sex`,
  `number_of_people`) is refused. Every year
  and numeric age label must be a whole number written in digits (`15`, or
  `15.0`), and the open top label digits and `+`. A float parse would read
  `15.00000000000000001`, `2024.0000000000000001`, `1e1` and `-0` as the
  whole numbers 15, 2024, 10 and 0, so each is refused, naming the first
  bad row (counted from 1 after the header); an age label of digits too
  long for float64 is refused as unreadable. Years must run from 1900 to
  2300; there must be exactly one open top label `N+` (`N` at most 150; a
  file with a header but no data rows has none, and is refused here)
  and no numeric age at or above `N`; sex and marital codes must be CBO's;
  and each (year, age, sex, marital) key may appear once. The panel must be
  complete: every year holds every age from 0 to the open top age, for both
  sexes and all four marital codes. A missing row is refused, naming the
  first missing (year, age, sex, marital) and the number of rows missing.
  Then every `number_of_people` is checked on its row, before any cast or
  sum, as SSA's counts are: the first blank (`NA` and `null` included),
  non-numeric (`12x`, which a float cast refused without naming its row),
  non-finite or negative count is refused, naming its (year, age, sex,
  marital) and value, and so is a column of Booleans (which a float cast
  read as 1 and 0).
- `DemographicProjection` refuses years that are not whole numbers from 1900
  to 2300 (`2025.5` is refused, never truncated to 2025), and `static_aging`
  refuses requested `years` by the same rule, naming them: `2025.0` is year
  2025, and `2025.9` is refused, never truncated to 2025.

Each of the four readers takes a path or an open binary buffer of the
file's bytes. A buffer needs `label`, the file name the projection's
`source` gives, so a caller can parse the very bytes it checked against a
pinned digest.

The US annual builder can compare each year's weight growth with CBO's
January 2026 file, pinned by its SHA-256, and does so only when the build is
given that file: from a PolicyEngine/chronicle checkout (`--chronicle-root`,
the guide's standard build), as `--vintage-cbo-csv`, or under the CBO source
as a `--cbo-csv` with that digest. A build given none of them makes no
comparison: each receipt records `compared: false`, with the reason. See
[the annual guide](us-annual-static-aging.md).

## Bounds

The frame must store weights only for `weight_entity`. Other entities derive
their weights from it, so explicit stale person or tax-unit weights cannot
override the projected weights. The operator supports person-level weights
as well as group weights, and preserves the frame's link tables.

`max_weight_ratio` (default 5) caps each record's weight at that multiple of
its base-year weight. It imposes no reciprocal lower bound. The operator fits
each year from the base-year weights.

No solver can move a cell without support (see [Anchoring](#anchoring)).
Raking leaves every such cell out, or refuses the year when
`anchor="projection"` gives one a positive target. Adam leaves out a cell no
record holds and targets a cell that only zero-weight records hold at 0,
except a demographic cell under `anchor="projection"`, which it targets at
its projected count. Adam cannot meet that count when it is positive, since
those records keep their zero weights; a zero count it meets. Under either
method every unsupported cell is listed in the
year's `skipped_cells` (see [Receipts](#receipts)), and an unsupported
demographic cell appears in `demographic_fit` with a zero base.

## Weight method

`method` picks how each year's weights are found. Both methods start every
year from the base-year weights.

- `method="adam"` (the default) minimizes the cells' relative error with
  `calibrate`'s Adam solver for `epochs` steps. It returns its best weights
  even when some cells stay off, and it has no explicit distance objective:
  `l2_lambda` with `l2_basis="chi_square"` adds one as a penalty.
- `method="raking"` returns the weights nearest the base-year weights, in
  Kullback-Leibler distance `sum(w log(w / d) - w + d)`, that meet every
  cell to `margin_tolerance` (default `1e-9`) with each record's ratio
  `w / d` in `[min_weight_ratio, max_weight_ratio]`. This is bounded
  generalized raking (Deville and Särndal 1992; Deville, Särndal and Sautory
  1993), solved by a damped Newton method on its convex dual in
  `microcosm.calibrate.raking`. The answer does not depend on epochs,
  learning rates or seeds. A household's weight carries all of its persons,
  so each household's column counts its persons in each cell.

Raking fails closed. It raises `RakingInfeasibleError` only on a proof that
no weights within the bounds meet the cells: a cell no record with a
positive base weight holds (read from which records hold it, not from a
weighted sum that can underflow), multipliers that prove the cells
infeasible, or, with a positive lower bound, a zero target on a cell a
positive-weight record holds. Multipliers `z`, one per cell, prove it when
every ratio within the bounds gives `sum_k z_k X'_k w` below what any
weights meeting the cells to the tolerance would give (a Farkas
certificate). That inequality is checked in exact rational arithmetic on
the original rows, starting weights, targets and bounds, with the bounds and
the tolerance loosened, never tightened, to every weight vector raking could
return and accept, including a ratio that rounds in float64's subnormals (at
`L = 2 ** -1074` and `d = 1.25`, `d L` rounds to `2 ** -1074`, whose exact
ratio is `0.8 L`). Float64 arithmetic and HiGHS only propose multipliers: a
cell whose needed average ratio lies outside the bounds (or is not a normal
float64 number) proposes that cell alone, and the duals of a linear program
that minimizes the cells' total violation propose the rest, as given and
shifted down by one amount. HiGHS meets the dual constraints only to its
tolerance, so a household the program keeps above its lower bound can get a
slightly positive term, which voids the certificate when the ratios have no
upper bound; the shift makes every term negative. The linear
program works in the ratios `w / d`, with each cell's row divided by its
target and each record's column scaled by a power of two halfway between its
largest and smallest share of a cell's target, so a household whose weight
is tiny beside its cells' targets (`1e-10` against a target of 1) keeps its
coefficients near 1. Neither a float64 comparison nor a solver status is a
verdict: a support sum that rounds (`2 ** 19` entries of `2 ** -53` beside
an entry of 1 sum to 1 in float64), HiGHS calling a feasible program
infeasible after presolve, a model error, any other status, or a record
whose shares spread over more than about `1.4e17` (`2 ** 57`), which leaves
a coefficient HiGHS would drop or refuse, gives no verdict unless the exact
check confirms one. A problem not proven infeasible that stops before
meeting the tolerance raises `RakingConvergenceError`. A numerical failure
raises a plain `RakingError` that says the cells are not proven infeasible:
an overflow in the scaled problem or the damping, float64 rounding that
moves a returned weight outside its bounds or to zero, or a zero target
under a lower bound of 0 (the solver's weights stay positive, but a weight
of 0 lies inside those bounds). Fine cells held only by households that
also hold other cells may have no exact solution; Adam misses them without
raising (the year's `demographic_fit` shows by how much), and raking
refuses them.

What one raking solve enforces: it never loosens its own bounds and never
drops a cell it was given. Every weight it returns has a ratio `w / d`
inside `[L, U]` (to a relative `1e-12`, for float64 rounding of `d r`,
and, where `w / d` is subnormal, to about `2 ** -1074`) and,
for a positive base weight, is positive, and every cell it was given is met
to `margin_tolerance`; otherwise it raises.
With `ratio_bounds="fixed"` those bounds are
`[min_weight_ratio, max_weight_ratio]` and the cells are every supported
demographic and nested cell of the year. The bounds ladder (below) is the
only path that widens the bounds or pools cells, through its declared rungs,
each recorded in the year's `bounds`. Raking never targets an unsupported
cell (see [Bounds](#bounds)).

The solver does not trust its own arithmetic for the answer:

- A start that already meets every cell within the tolerance, checked on
  the original matrix with every ratio 1 inside the bounds, is returned
  unchanged, with no iteration. The arguments are checked first (shapes,
  finite values, the bounds themselves), but of the feasibility checks only
  the one that every cell has a supporting record runs before this return:
  the check that each cell alone needs an average ratio inside the bounds
  (which allows a relative `1e-12`, tighter than the tolerance) runs after
  it, and so does any scaled problem. Neither
  a `distance_scale` nor a bound at 1 can refuse a start that needs no
  step: with `X = [[1]]`, `d = 1`, `T = 1 + 5e-10` and `U = 1`, the start
  comes back.
- It refuses, with a `RakingError` naming the records, a `distance_scale`
  whose scaled rows `x / c`, their squares (which its damping sums) or
  scaled starting weights `c d` are not finite in float64, that makes a
  `c d` zero, or that turns a positive entry of `x / c` into zero. Static
  aging's mean form uses scales of at least 1.
- Each cell's damping sums its records' squared entries times their
  current weights `d r`, which can overflow though each square is finite:
  at the start (`x = 1e154`, `d = 2`), or at a later iterate whose ratios
  have grown (`x = 1e150`, `d = 1`, `T = 1e160`: the start's damping is
  `1e300`, but the ratio the cell needs, `1e10`, takes it past float64's
  largest value). Such a cell's multiplier could not move, and the solve
  would stall and end in an error naming the wrong cause (on the first
  case, an infeasibility the margin does not have). The damping is checked
  each time a step is formed from it, and at the last iterate when the
  solve runs out of iterations: no step is formed there, but a non-finite
  damping means no further step could move the cell, so more iterations
  would not help, which the linear program's verdict would not say. A
  non-finite damping is refused with a `RakingError` naming the cells and
  the iterate, with or without a scale.
- The line search's second-order remainder is computed with float64
  overflow warnings off: a trial step can overflow it (`expm1` of a large
  step), and the infinite remainder is its value, not an error. A trial step
  is taken only when its remainder and its Armijo bound are both finite, so
  an infinite remainder rejects the step even against an infinite bound,
  and a direction whose slope overflows is refused before the line search.
  So a caller running with `RuntimeWarning` as an error no longer gets that
  overflow warning from the remainder in place of the solve's own result or
  `RakingError`. The cells' relative errors are computed the same way: an
  error past float64's range is infinite, which every check reads as a
  miss (at a lower bound of `2 ** -1074`, a `2 ** 500` entry at a starting
  weight of 1.25 overshoots a `2 ** -574` target that far).
- The checks before the solve cannot be misled by float64's ends. Whether
  a record holds a cell is read from the matrix's entries, so entries of
  `1e-200` at weights of `1e-200`, whose weighted sum underflows to 0, still
  support the cell. A cell's needed average ratio is formed from mantissas
  and powers of two, so a weighted sum that overflows (two weights of
  `1e308`, target `1.5e308`: the ratio is 0.75, not 0) gives no verdict;
  a ratio float64 cannot hold as a normal number gives none either, and the
  solver and the linear program decide that cell.
- It stops on any non-finite iterate, and its tolerance tests are written so
  that a `NaN` error never counts as within tolerance.
- Before returning, it refuses a weight that rounds to 0 though its base
  weight is positive (`d = 5e-324` at the ratio `0.2`), recomputes every
  cell's total from the original matrix and the weights it returns, and
  every ratio from the original starting weights. A missed cell raises
  `RakingConvergenceError` (or `RakingInfeasibleError` if the linear
  program's duals prove the cells infeasible in exact arithmetic), and a
  ratio outside the bounds, or a
  weight rounded to 0, raises `RakingError`: float64 rounding of `d r`, not
  infeasibility. `RakingResult.estimates` and `max_relative_error` come
  from that recompute. The linear program that tells an infeasible problem
  from a stalled one also reads the original rows and starting weights,
  each row divided by its target (`x = 1e16`, `d = 1`, `T = 2e16` gives
  the coefficient 0.5, where the raw row was a model error that SciPy
  reported as infeasibility) and each record's column scaled by a power of
  two (`d = 1e-10` against targets of 1 and 2 gives coefficients of about
  1.7 and 0.86, where the shares `1e-10` and `5e-11` alone are values
  HiGHS drops as zero). A scaled bound float64 or HiGHS cannot hold as
  given is loosened, never tightened; the exact check reads the bounds as
  given, and weights the loosened program finds prove nothing.

### Distance form

Raking measures distance over records by default (`distance_form="count"`):
the solution is `w_h = d_h exp(x_h' lambda)`, so a household moves on the
sum of its members' cell multipliers in logs. If a cell must grow by 75
percent and half its people live in couples, couples grow by more than singles
and the couple share of the cell rises.

`distance_form="mean"` sums the distance over persons instead: each record's
term is weighted by its persons `c_h`, so `w_h = d_h exp(x_h' lambda / c_h)`
and a household moves on its members' mean multiplier. When every cell grows
by the same `g` and every person holds one demographic cell, every
household's ratio is `g` (`c_h` counts all of a household's persons, so a
household with a person in no cell moves on a smaller mean, and the ratios
then differ). The mean form is raking with
rows `x_h / c_h` and starting weights `c_h d_h` (`bounded_raking`'s
`distance_scale`), so the solver is the same. Neither form is neutral to
household composition when cells grow at different rates; compare the two
on the untargeted composition before choosing one.

### Bounds ladder

`ratio_bounds="ladder"` (raking only; pass `max_weight_ratio=None`) sets each
year's bounds from that year's cell growth range `[g_min, g_max]` (target over
base, over targetable cells), in rungs:

1. Solve with no bounds.
2. Keep that solve if every ratio lies in the box `[0.8 g_min, 1.25 g_max]`,
   widened if needed to contain 1.
3. Otherwise solve within the box. The bounds sit inside the dual, so every
   cell is still met; the unbounded weights are never clipped afterwards.
4. If the box cannot meet the cells, solve within the envelope of the box
   and `[1/3, 3]`: `[min(1/3, box lower), max(3, box upper)]`. This rung is
   skipped when the envelope equals the box.
5. If that fails, pool cells one `CellPooling` step at a time, retrying rungs
   1 to 4 at each step. `five_year_age_pooling` pools single ages into
   five-year bands, oldest first, within each sex.
6. Otherwise raise, listing every attempt: `RakingInfeasibleError` when the
   last pooling step's unbounded solve or widest rung was proven infeasible
   (its cells are sums of the year's cells, so no weights within those
   bounds meet the year's cells), and `RakingConvergenceError`, saying the
   cells are not proven infeasible, otherwise.

A rung fails on any `RakingError` (`RakingInfeasibleError`,
`RakingConvergenceError`, or a numerical failure such as a refused
`distance_scale` or a returned weight that rounding moves outside its
bounds); only an unbounded solve proven infeasible skips its step's bounded
solves.
`YearProjection.bounds` (`BoundsRung`) records the rung, the kept bounds, the
box, the growth range, the pooled cells and every attempt with its outcome.
At rung 5 the pooled cells are met; the single cells inside them are not
targeted, and `demographic_fit` shows how far each one landed.

The growth range and the box must be 0 or normal numbers in float64. Before
any solve or pooling, the year raises `ValueError`, naming the cells and the
year, when a cell with a positive target has a growth past float64's
largest value (a target over a subnormal base count), or a box end past it
(`1.25 g_max`), or a growth, or `0.8 g_min`, below float64's smallest normal
value: a target of `1e-250` over a base count of `1e100` is a growth of
`1e-350`, which rounds to 0, and the box would be built on that fabricated
zero. A zero target makes `g_min` exactly 0, so a rounded growth that is
then neither end of the range is not refused, unless every positive growth
rounded and `g_max` would be 0. A pooled cell whose targets sum past
float64's largest value raises `ValueError`, naming the pooling step, the
pooled cell and the year, rather than handing the solver an infinite
target.

The ladder builds a pooling step only when it reaches it: once the step
before has failed (every rung failed, or its unbounded solve was proven
infeasible, which skips its bounded rungs), it releases that step, and any
unbounded solve it rejected for leaving the box, before building the next.
Within a
year's ladder, then, one step's pooled arrays are alive at a time, and once
a year is recorded static aging releases its kept step before the next
year's ladder begins. An
unpooled cell reuses the year's own count and person-mask arrays, which are
read-only (a write raises instead of changing every step and year); only a
pooled cell gets new arrays. Step 0 copies nothing. The sizes that follow
are arithmetic, not a measurement. The standard US ladder has 164 cells at
step 0 (82 age cells by 2 sexes) and steps 0 to 16, each step pooling one
more five-year band below 80 for both sexes (8 fewer cells), so the steps
hold `164 + 156 + ... + 36 = 1,700` cells. Building every step up front held
a count and mask pair for each: at 100,000 households and 200,000 persons a
pair is an 8-byte count per household (800,000 bytes) and a 1-byte mask
entry per person (200,000 bytes), so about 1.7 GB in all. Built on demand,
the largest step adds 32 pooled pairs (16 bands by 2 sexes, about 32 MB at
that size) to the 164 shared ones. A year kept at a pooled step keeps that
step's pooled count vectors in its result (its targets measure them), but
not its pooled person masks. Weights, rungs and receipts are the same either
way.

### Receipts

Under either method, each year reports:

- `shift` (`WeightShift`): the KL and chi-square distances over records; the
  minimum, 1st percentile, median, 99th percentile and maximum weight ratio;
  Kish's effective sample size before and after and their ratio; the share
  of records whose weight changed; the largest cell error; and
  `unavailable`, the reason for each distance, effective sample size, ratio
  statistic or cell error withheld as `None` (see
  [Distances in float64](#distances-in-float64)).
- `person_distance` (`PersonDistance`): the KL and chi-square distances over
  persons, each person carrying their record's weight, beside a lower bound
  on each. See [Person-level bounds](#person-level-bounds).
- `skipped_cells`: one row for every cell that no record with a positive
  base weight holds, under either method and anchor (see
  [Bounds](#bounds)). Each row has the demographic cell columns (`None` on a
  nested row); `projected`, the projection's count; `share`, of its margin's
  projected total that year (0 when that total is 0); `reason` ("no record
  holds the cell" or "only zero-weight records hold the cell");
  `solver_target`, the value the solver's own target for the cell asks for,
  or `None` when the solver leaves the cell out; `margin` (`"demographic"`
  or `"nested[i]"` for the `i`-th `NestedMargin`); and `cell`, its label. A
  nested row also names its `parent` group, its `parent_share` of that
  group's projected count, the group's `parent_target` and the supported
  cells that carry that target (`carried_by`); those four are `None` on a
  demographic row. Each share is the direct quotient on ordinary counts.
  When a projected total is past float64's largest value, each sum is
  scaled by its own power of two first: two cells projected at `1e308`
  each are half each, where the overflowed total made both 0. A share
  that is positive but below float64's smallest normal value is `None`,
  and the row's `unavailable` maps its name (`share` or `parent_share`) to
  the reason; `unavailable` is empty otherwise, and the `share` column is
  float64 unless a share is withheld. Raking's rows all have
  `solver_target` `None`. An Adam
  row has `None` for a cell no record holds; for a cell only zero-weight
  records hold it has 0, or, for a demographic cell under
  `anchor="projection"`, the projected count, which Adam leaves unmet when
  it is positive. A demographic row's `solver_target` describes pooling
  step 0, the unpooled cells: a year the raking ladder keeps at a pooled
  step targets its pooled cells instead (`bounds.pooled`), and a skipped
  cell pooled into one adds a zero target to it.
- `zero_source_cells`: the supported cells the projection counts zero in
  both years, under `anchor="frame"` (see [Anchoring](#anchoring)).
- `uncovered` (`UncoveredPersons`): the persons in no demographic cell.
  `persons` counts those with a positive base weight; `base_count` and
  `count` are their weighted counts at the base and the year's person
  weights, and `base_share` and `share` those counts' shares of the
  weighted person total at the same weights (0 when no person has a
  positive weight). A count past float64's largest value is `None`, with
  its reason in `unavailable`; the shares are taken as the skipped cells'
  are, so they stay available then, and a share below float64's smallest
  normal value is `None`, with its reason. Weights that are not all
  finite and non-negative, which neither method returns, make every count
  and share `None`, with the reason. A projection that names every
  cell the frame's persons hold leaves no one out, and every value is 0.
- Under the ladder, `bounds`.
- With column groups, `column_groups` (`ColumnGroupFactor`, one per group):
  each group's growth, factor, borrowers and pooled totals (see
  [Column groups](#column-groups)).

No target reaches a person in no demographic cell, so a partial
projection's fit covers only the persons in its cells: `demographic_fit`,
the largest cell error and `skipped_cells` say nothing about the rest, whom
the weights move only through their households. With two one-person
households of weight 100, aged 40 and 65, and a projection of age 40 alone
growing from 100 to 200, raking returns weights of 200 and 100 (to its
tolerance), meets its one cell and skips no cell; `uncovered` records one
person, half the
base population and a third of the year's. Static aging does not refuse
such a projection: a caller that ages only some persons (or, like the US
annual builder, refuses any person outside the projection's cells itself)
reads `uncovered`.

### Distances in float64

The KL and chi-square distances in both receipts are computed with the
year's weights and the base weights scaled by the one power of two that
brings the base weights' sum into `[0.5, 1)`, and each Kish effective sample
size with its own weights scaled the same way. Both distances are unchanged
when the two weight vectors are scaled by one factor, and an effective
sample size when its vector is, so the scaling changes nothing in exact
arithmetic. It is exact in float64 unless a scaled weight overflows or falls
below the normal range, so on ordinary weights, where neither the scaled nor
the unscaled computation leaves the normal range, the chi-square distance
and the effective sample sizes are the unscaled values bit for bit.
Unscaled, their squares underflowed to 0 for base weights of a few times
`2 ** -1074` and overflowed to `inf` near `1e308`.

The KL distance sums a term with `|w / d - 1| <= 1 / 2` by its Taylor
series, `(w - d) u P(u)` with `u = w / d - 1`, rather than the direct form
`w log(w / d) - w + d`. Near ratio one the direct form subtracts two numbers
of about `d u` to get about `d u ** 2 / 2`, keeping an absolute rounding
error of a few eps per unit of base weight: a year whose weights barely
moved could come out negative, or below its person-level bound. The series
is good to a few units in the last place of each term. Other terms keep the
direct form, bit for bit, except a positive weight whose ratio `w / d`
float64 cannot hold as a normal number. Past float64's largest value the
ratio, and the direct term, are `inf`, though the term is finite: base
weights `[0.75, 1e-309]` moved to `[0.75, 1]` have a KL distance of about
947.33, the second term being `1 (log 1 - log 1e-309) - 1`, about 710.5.
Below the smallest normal value the ratio rounds to 0, a `-inf` term, or
loses digits. Those terms are `w (log w - log d) - w + d`, each logarithm
of a float64 value good to an ulp. The KL distance therefore differs from
`raking.kl_distance` by that function's own rounding, under about `1e-15`
when the year's weights sum to about the base's.

The ratio statistics read order statistics of `w / d` over the records with
a positive base weight: the minimum and maximum one each, and each
percentile the two numpy's linear interpolation reads (ranks `floor(v)` and
`floor(v) + 1` for `v = (n - 1) q`, or the last alone). A statistic is
`None`, with its reason, when a ratio it reads is past float64's largest
value (a weight more than about `2 ** 1024` times its base weight, which
made the maximum `inf` and the percentiles that interpolate toward it `inf`
or `NaN`) or is a positive weight's ratio below its smallest normal value
(which would report a weight that fell to nothing). A zero weight's ratio
is exactly 0 and ranks below a rounded one, so the minimum then stays 0.
The base example above keeps its minimum, 1, and withholds the other four.
The largest cell error is `None`, with its reason, when it is past
float64's largest value (a cell achieved at `1e10` against a target of
`1e-300`).

A distance or effective sample size float64 cannot hold is `None`, with its
reason in `WeightShift.unavailable` or `PersonDistance.unavailable_distances`,
keyed by its field name, never 0, `inf` or `NaN`. The reasons are: a record
with a zero base weight has a positive weight, so the distance is infinite
by definition; a weight above about `2 ** 1023` times the base weights' sum,
so the distance is above float64's range too; a weight that would fall below
the normal range when scaled, because the weights span more than one power
of two can hold, so the scaling would round; a weight that differs from its
base weight by less than `2 ** -511` once scaled, whose difference squares
below the normal range and loses its digits (chi-square, and KL when that
weight is positive, since a zero weight's KL term is its base weight
exactly); or a computation still not finite. An effective sample size ratio
is `None` when either size is withheld or the base year's is 0. The mappings
are read-only and written to the receipt as plain objects; on ordinary
weights they are empty.

### Person-level bounds

Each bound is the Lagrange dual of the person-level problem (each person
free to move alone), evaluated at the solver's multipliers: unbounded
person-level raking for KL, and linear calibration for chi-square. So
`microcosm.calibrate.raking` runs on the Adam path too, for the KL bound
only; it does not touch an Adam year's weights. The dual is taken over every
weight vector that meets each cell to within relative tolerance
`bound_tolerance` (`tau`), less twice a bound on its float64 rounding error,
and floored at 0. By weak duality, no such weights sit closer to the base
than the bound, however inexactly the multipliers were solved for.

- A raking year's `tau` is its `margin_tolerance`, so its own weights are
  among those the bound covers: its distances sit at or above its bounds,
  up to the float64 rounding of the distances and of the cell check.
  Household weights move every member together, and reach the bounds only
  when every member's best ratio agrees, so the gap measures what keeping
  households whole costs.
- An Adam year's `tau` is raking's default, `1e-9`. Adam's weights can miss
  the cells by more than that, so an Adam year's distances can sit below its
  bounds.

The bound is computed with the base weights and targets scaled by the power
of two that brings the base weights' sum into `[0.5, 1)` (found from the
largest base weight first, so a sum that overflows still scales). That
changes nothing in exact arithmetic, since the bound is unchanged when both
are scaled by one factor, and it keeps the sums away from overflow and from
the subnormals, where rounding stops being relative.

The chi-square bound's linear-calibration normal equations,
`(X' D X) mu = T - X' d`, are formed from the same scaled base weights and
targets, so no Gram entry overflows (unscaled, two base weights near `1e308`
in one cell made it infinite); on ordinary weights the scaled system is the
unscaled one times a power of two, entry for entry. They are solved by least
squares. That solve drops singular values below `eps` times the largest, so
a cell whose base total is that much smaller than another's can lose its
multiplier: for the Gram matrix `diag(1e12, 1e-6)` it returned no solution.
When the solve misses the normal equations, they are solved again with the
Gram matrix scaled to a unit diagonal, which measures each cell against its
own base total. When neither solve meets them, each finite multiplier found
still gives a valid, weaker bound by weak duality, and the bound is the
largest of those. A solve that raises or gives a non-finite multiplier
gives none.

A bound is `None` when it is unavailable:

- the year targets no cell;
- a cell's target is zero (KL only): the diagnostic solver behind the KL
  bound, unbounded person-level raking, requires strictly positive
  targets. The KL distance itself can be finite there (a base weight of 1
  moved to 0 meets a target of 0 at a KL of 1), so the bound is withheld,
  not infinite;
- person-level raking fails (KL);
- a cell with a positive target is held only by persons with a zero base
  weight, and `tau < 1` (chi-square): the reason says "proven infeasible",
  since any weights meeting that cell weight one of those persons, at an
  infinite distance from the base;
- no finite linear-calibration multiplier is found (chi-square): the reason
  says "numerically unavailable", which shows nothing about whether weights
  meet the cells;
- the rescaling itself overflows, as for a target more than about
  `2 ** 1023` times the base weights' sum; or
- the bound is not finite in float64 even after the rescaling.

`unavailable_bounds` gives the reason for each `None` bound, keyed by its
field name, and `unavailable_distances` the reason for each `None` distance
(see [Distances in float64](#distances-in-float64)); both are read-only
mappings, written to the receipt as plain objects. Because they are
read-only, `dataclasses.asdict` raises `TypeError` on a `PersonDistance` or a
`YearProjection` holding one (it deep-copies the mappings);
`PersonDistance.to_dict()` gives the plain form. A bound never refuses a
year. The receipt's `person_distance` holds `kl_distance`,
`chi_square_distance`, `kl_lower_bound`, `chi_square_lower_bound`,
`bound_tolerance`, `unavailable_bounds` and `unavailable_distances`.

## Nested margins

`nested` takes `NestedMargin`s: cells that split groups of the demographic
cells further. `ssa_marital_projection` reads SSA's split of each age band
(15–24 up to 85 and over) and sex into never married, married, widowed and
divorced. Within each age band and sex, static aging scales the margin's
targets to the group's demographic target, so the age and sex cells keep
setting each group's size and the margin moves only the split within it.
Under `anchor="frame"` a cell's target before scaling is the frame's own
base-year count times SSA's growth for that cell. A base-year error in the
frame's split, such as too many married persons aged 65 and over, therefore
carries forward unchanged rather than growing or being corrected.
`cbo_marital_projection` reads the same margin from CBO's SS-area file,
whose `single` is never married.

Every person in a parent group must fall in a demographic cell and in one of
the margin's cells. The margin's targets split the whole group's target, so a
person in neither (a marital status the projection does not carry, say)
would be pushed towards zero weight; static aging raises instead.

A nested cell without support (see [Anchoring](#anchoring)) cannot carry a
target, so its parent group's target is split across the group's supported
cells. If the projection splits women aged 65 to 74 into 60% married and 40%
widowed and no widowed woman of that age has a positive base weight, the
married cell carries the whole group's target. The year's `skipped_cells`
lists the widowed cell under either method and anchor, with its parent
group, its 0.4 share of the group, the group's target and the cells that
carry it, so the changed split is on the receipt. Under `anchor="frame"` a
nested cell's growth follows the same zero-count rules as a demographic
cell's.

Each parent group's target is the sum of its demographic cells' targets
(each demographic cell falls in one group), rounded once, and its cells'
shares come from their targets before that scaling. The sum is taken
directly, never through each cell's target per base-year person: a target
of `1e-250` over a base-year count of `1e100` is `1e-350` per person, which
float64 rounds to 0, and that route gave the group a zero target that no
check caught (and a subnormal base-year count overflowed it). Static aging
raises, naming the year and the parent groups, when either sum is past
float64's largest value, rather than scaling the group into infinite or
zero targets: each demographic target is finite, but a group's targets can
sum past that value, and so can a group's unscaled cell targets when a tiny
base-year projection count gives a cell a huge growth. It also raises,
naming the
year, the margin, the group and the cell, when a supported cell with a
positive count, in a group with a positive target, gets a target of 0 or
below float64's smallest normal value (about `2.2e-308`). A subnormal
group target does that, and so does a count whose share of its group
makes the target that small: under `anchor="projection"` a count of
`1e-322` in a group of about `3e4` is a share of 0. A share or product
that merely rounds on the way to a normal target (a group target of `1e10`
and a share of `1e-310`, which keeps only a few digits) is taken again
from the mantissas and powers of two instead. Under `anchor="frame"` a
cell's count before scaling that is itself 0 or subnormal from positive
counts (`1e-322` over a base-year count of 500) is refused earlier, where
it is taken ([Anchoring](#anchoring)). The count read is the projected
count, or under `anchor="frame"` the frame's count kept from zero to zero,
never the share or the scaled count. Without the check, Adam would target
such a cell at 0 or at the subnormal value without a word. Raking would
refuse a target of exactly 0 as a zero target, and the subnormal targets
tested ran it to its iteration cap, ending in `RakingConvergenceError`;
neither said the target had been rounded away. A group whose target is 0
gives its cells zero targets, and a cell the projection counts 0 in the
year a zero target (CBO counts nobody aged 15 to 24 widowed), unless
`anchor="frame"` keeps the frame's count of a cell counted 0 in both
years; neither is refused here.

`anchor="projection"` would impose the projection's split on the frame's
level, which is only right once the frame's own split is calibrated. Both
marital readers set `projection_anchor_requires="marital_levels_calibrated"`,
so the projection anchor raises unless the frame's metadata holds the
Boolean `True` under that key. Any other value is refused and named in the
error: a string such as `"true"` or `"false"`, or the number 1, attests
nothing. A base sets the flag once its marital levels are calibrated
(microcosm#1212); `anchor="frame"` needs no flag, since it applies growth
only.

## Income and losses

For a national-total column with both positive and negative values, the operator
applies the series' growth to each gross component separately. If `g` is the
series growth ratio, `B+` and `B-` are the base weighted positive and negative
totals, and `A+` and `A-` are those totals under the projected weights before
scaling, the factors are `g * B+ / A+` and `g * B- / A-`.

Both factors remain positive. Each record keeps its sign, each gross component
grows by `g`, and their sum preserves the projected net growth, including when
the base net is zero or reweighting changes its sign. This assumes that positive
amounts and losses share the same growth rate; a net projection alone does not
identify their separate growth rates. `YearProjection.factors` represents these
pairs with `microcosm.frame.SignedScale`. Index columns retain one common ratio.

An all-zero column stays zero. A component has weighted support in a year
when some record holds a nonzero value of its sign and a positive weight in
that year. Support is read from the values and the weights, not from the
weighted totals, which can underflow to zero although a record has support.
A component with no weighted support in either year uses an identity factor.
If only one year has weighted support, the operator raises an error: positive
factors cannot create or remove support. When both weighted totals are normal
float64 numbers, the factor is `g * B / A` computed from them directly. When
a total underflowed, is subnormal or overflowed, the supported records'
weights are all rescaled by one power of two and their values by another, and
the factor is `g` times the rescaled totals' ratio. The rescale is exact only
while the rescaled weights and values stay normal float64 numbers: a weight or
value about `2 ** 1022` times smaller than the largest lands in the subnormal
range and rounds, by at most `2 ** -1075`. If the rescaled totals are not
normal float64 numbers either, the year raises, naming the column and the
year. When they are (at least `2 ** -1022`), that rounding moves each by at
most about `3 * n * 2 ** -53` of its value for `n` supported records, so their
ratio is `B / A` up to that and the sums' own rounding. Both `frame_for` and
the US dataset exporter apply factors in float64.

Two refusals are known; both fail closed. The rescale shifts every weight by
one power of two and every value by another, so when the largest weight and
the largest value sit on different records near float64's limits, every
rescaled product can stay subnormal and the year raises although a factor
exists: values `[1e-310, 1.0]` on weights `[1.0, 1e-310]`, then
`[2.0, 2e-310]`, have true totals `2e-310` and `4e-310`, so the factor is
`g * 0.5`, yet the year raises. And with normal totals the factor is
evaluated as `(g * B) / A`, as it always was, so for `g` above 1 and `B`
within a factor `g` of float64's largest value (about `1.8e308`), `g * B`
overflows and the year raises, although `g * (B / A)` may be finite.

## Column groups

A column's own factor makes its own weighted total grow by its series' growth.
When several columns are parts of one total, such as the types of Social
Security benefit, that rule spreads the reweighting's effect unevenly: a type
whose weighted benefit dollars the new weights raise gets a factor below `g`,
and a type whose weighted dollars they lower gets one above it, although the
series says nothing about the split. Weighted dollars, not weighted
recipients, decide it: with benefits `[100, 1]` and weights moving from
`[1, 1]` to `[0.5, 2]`, weighted recipients rise from 2 to 2.5 while weighted
dollars fall from 101 to 52, so the type's own factor rises to about `1.94g`.

`static_aging(column_groups={"name": (column, ...)})` gives a group's members
one shared factor instead: `g * B / A`, where `B` and `A` are the members'
summed weighted totals under the base and projected weights. Each member keeps
the base year's amount per record times that factor, so the members' sum grows
by `g`. Members may sit on different entities; each uses its own entity's
weights. A group whose members have both signs pools positive amounts and
losses separately, as a single mixed-sign column does: each sign has its own
`B`, `A` and factor, and each sign's sum grows by `g`.

Each member's own total grows by `g` times its own weighted-total ratio over
the group's (`A_m / B_m` over `A / B`; no such ratio is defined when its
base-year weighted total `B_m` is zero), so a member the reweighting raised by
more than the group grows faster than the series, and one it raised by less
grows more slowly. In a mixed-sign group this holds separately for each sign
in which the member has base-year weighted support, with that sign's totals:
its positive amounts grow by `g` times `A_m+ / B_m+` over `A+ / B+`, and its
losses likewise. A member's net total then has no single growth ratio of
this form, and none is defined when its base-year net total is zero.

Some columns follow a total without being one of its parts: an index borrowed
from it, a lagged amount, or a stored sum of the members. List them as the
group's borrowers, `column_groups={"name": ColumnGroup(columns, borrowers)}`:
each takes the members' factor and adds nothing to the pooled totals. Static
aging checks only that a borrower's values are finite; that the members'
factor suits a borrower is the caller's claim. A borrower's own total grows
by `g` times its own weighted-total ratio over the members' (`A_b / B_b` over
`A / B`), as a member's does; no such ratio is defined when its base-year
weighted total `B_b` is zero. A stored sum that holds exactly the members'
sum, record by record, therefore grows by `g`. A sum that also holds parts no
member stores takes a factor solved without them, so it misses `g`, up or
down, unless its ratio happens to equal the members'. With a member
`[100, 0]` beside a sum `[100, 100]` and `g` 1.2, weights moving from
`[1, 1]` to `[2, 1]` give the factor 0.6 and take the sum's total from 200 to
180, not 240; weights moving to `[1, 2]` give 1.2 and take it to 360.
The US annual builder checks its `social_security` sum before calibration
([annual candidates](us-annual-static-aging.md)). Microcosm declares each
group's members and borrowers itself; it never reads them from an engine's
uprating map.

A group with borrowers needs members of one sign, since a mixed-sign group's
factor has two scales and a borrower can take only one. Whenever a borrower
holds a value, the group also needs members with weighted support (a nonzero
value on a record whose base-year or year weight is positive): without it the
members' factor is the identity, not a solved factor, and no borrower may take
it. The sign check reads raw values, so it can refuse a group whose second
sign sits only on zero weights, but it never lends a factor. Either failure
fails the year, naming the group and the year. A group's recorded totals are
float64 sums, and each sign's total must be a normal float64 number in every
year in which that sign has weighted support: one that overflows, or
underflows to 0 or a subnormal, fails the year, naming the group and the year,
since `g * B / A` recomputed from the record would divide by zero or lose
digits. Each sign's factor must also carry the members, as they will hold
them, to `g * B`, within a relative `1e-9`, checked in exact arithmetic: its
product with `A` must lie there (a quotient rounded into float64's
subnormals, at growth `5e-324`, misses by half), and so must the members'
amounts scaled by it and summed under the year's weights (an amount of
`2 ** -1022` scaled by `2 ** -53` rounds to 0). Either miss fails the year,
naming the group, the sign and the year; the group is refused rather than
given a rescaled quotient. A sign without weighted support in a year records 0, its
exact total.
An ungrouped column has no recorded totals, so its factor survives such totals
through the rescale in [income and losses](#income-and-losses), within the
limits stated there.

Every member and borrower must follow the group's one national total, a column
may sit in one group only, a series has one group, and index columns cannot be
grouped. Every other mapped column on a grouped series is refused, so a
series' columns never mix the group's factor with factors of their own.
`YearProjection.column_groups` records each group's growth, factor, borrowers
and pooled totals. Groups change factors only, never weights.

## What it is not

Static aging reweights the base cross-section once per year. Each output keeps
the source record IDs and memberships, but those IDs do not track individual
lives across years. The operator leaves employment status and other
demographic columns unchanged; weights change their representation. Monetary
factors change income amounts without simulating employment transitions.
Dynamics will model those transitions and individual trajectories.

## Country adapters

`microcosm.frame.adapters.policyengine_us.uprating_series` reads the engine's
dataset-extension overrides before each variable's declared uprating series.
It evaluates those series at the projection years. CBO and IRS SOI calibration
series, including the source totals behind derived `_per_capita` parameters,
come back as totals; other series come back as indices.
`series_provenance` follows each total through the parameters it is uprated
by, reading each `uprating` as policyengine-core does, and through the total a
derived `_per_capita` series comes from. It lists the references in each
parameter's metadata block, with the population series that grows the engine's
weights; references attached to single values are not collected. One
parameter's list can name several vintages.
`multi_year_dataset` exports a base-year bundle plus its projected years as a
`USMultiYearDataset`, which the engine treats as already extended.

## Annual release integration

The publication layout uses one H5 per year with the existing single-year
entity-table format. The in-memory multi-year container can supply each
year's `USSingleYearDataset`; consumers do not need a combined on-disk file.
Each annual file keeps the base tables, columns, row counts, IDs, and
memberships. The year, household weights, and mapped monetary values change.
Floating-point precision and compression can change the file's byte size.

Annual projections run downstream of an explicitly pinned accepted base.
A new graph build must pass its own release gates before it can supply that
base. Projection evidence records the parent release and H5 hash, source year,
projection year, model and projection-input identities, and annual checks.
The base's calibration receipt does not certify its projected years.

Producer release metadata maps a dataset family to its annual artifact keys:

```json
{
  "dataset_years": {
    "microcosm_us_2024": {
      "2024": "microcosm_us_2024",
      "2030": "microcosm_us_2030",
      "2035": "microcosm_us_2035"
    }
  }
}
```

This example abbreviates the mapping; a build through 2035 lists every
supported year. Each value is the key of an artifact in the same release
manifest, pinned by its SHA-256. In the US repository an annual build
publishes into `microcosm-us-2024-annual`
([the annual guide](us-annual-static-aging.md)). policyengine.py validates
the mapping during certification, checks the
file's stored year, and refuses unavailable years. Cache identities include
the actual artifact and relevant runtime versions.

Local annual candidates are build evidence. Publication and wrapper
certification follow their separate acceptance checks.
