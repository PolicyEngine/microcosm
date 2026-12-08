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
per-capita spending, CPI-U) gets the index ratio. Unmapped columns carry
over unchanged.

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

Match the projection cells to the survey's age codes before fitting. Census
CPS ASEC codes age 80 for ages 80–84 and age 85 for ages 85 and above
([2024 data dictionary, page 35](https://www2.census.gov/programs-surveys/cps/techdocs/cpsmar24.pdf#page=35)).
For such a frame, call `ssa_population_projection(..., age_top=85,
age_bands={80: 84})`. The reader sums SSA counts within each band before
calculating growth; it leaves the frame's stored age values unchanged.
Applying single-age-80 growth to the entire 80–84 group would misstate its
projected population.

## Bounds

The frame must store weights only for `weight_entity`. Other entities derive
their weights from it, so explicit stale person or tax-unit weights cannot
override the projected weights. The operator supports person-level weights
as well as group weights, and preserves the frame's link tables.

`max_weight_ratio` (default 5) caps each record's weight at that multiple of
its base-year weight. It imposes no reciprocal lower bound. The operator fits
each year from the base-year weights. It skips cells that no record supports;
they appear in the year's
`demographic_fit` with a zero base.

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

Raking fails closed. A cell that needs an average ratio outside the bounds
raises `RakingInfeasibleError` naming the cell; cells that no weights within
the bounds meet together raise it after a linear program confirms it; a
feasible problem that stops before meeting the tolerance raises
`RakingConvergenceError`. Raking never loosens the bounds or drops a cell.
Fine cells held only by households that also hold other cells may have no
exact solution; Adam misses them silently, and raking refuses them.

`YearProjection.shift` reports how far a year's weights moved from the
base-year weights, under either method: the KL and chi-square distances, the
smallest and largest weight ratio, the effective sample size before and
after, the share of records whose weight changed, and the largest cell error.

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

An all-zero column stays zero. A component with zero weighted support in both
years uses an identity factor. If only one year has weighted support, the
operator raises an error: positive factors cannot create or remove support.
Both `frame_for` and the US dataset exporter apply factors in float64.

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
by and lists the references each one's metadata cites, with the population
series that grows the engine's weights. A reference list holds every source a
parameter has cited, so it can name several vintages.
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
