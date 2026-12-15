# A land value for each household's main home: the overlay (microcosm#1521)

Workstream 4 of the land value tax plan (PolicyEngine/microcosm#1521) gives
each owner household in England and Wales a land value for its main home,
read from the stock cell table of [microcosm#1524](uk-stock-cells-land-1524.md).
`uk_runtime.household_land_overlay` does the lookup. The final section lists
the steps to connect it to the dense build.

The lookup runs last, on a frame whose weights are already solved. No land row
enters the weight solve, so a change to the land model (the cost level, the
costs, depreciation) reruns the structure block and this lookup, and reuses
the solve.

## The lookup

An owner household's cell is its assigned MSOA × its own council tax band.
The overlay follows the proposed G8 home-value lookup. It uses the cell
when `council_tax_band_observed` is true and the cell contains owner-occupied
homes (private homes × owner share above zero). Other owners in England and
Wales with a positive home value take their [regional share](#who-gets-land).
`overlay_cells` turns the value and structure blocks into land shares.
`main_residence_land` returns these columns for each household.

| Column | Holds |
|---|---|
| `main_residence_land_value` | Central land share × home value |
| `main_residence_land_value_at_rank` | Land share at the household's value decile × home value, with the same regional fallback as the central estimate |
| `main_residence_land_source` | `cell`, `region_band_not_observed`, `region_cell_missing`, `region_cell_without_owner_homes`, `not_owner`, `no_home_value` or `outside_england_wales` |
| `main_residence_land_share` | Central share applied (0 where no land is given) |
| `main_residence_land_rank_bin` | The decile read, or -1 |

### Central

A cell's land share is its land per home over its mean value,
`λ = max(0, mean value − κ × unit cost) ÷ mean value`, so its land per home
scales to each household's own value. The share is a ratio, so it applies at
whatever price basis the frame's home values carry, with no uprating of its
own. Since λ lies in [0, 1], the land never exceeds the home's value and no
cap binds.

The plan describes a flat amount per home capped at a share of the
home's value. `flat_land_above_value` counts only the households for
which the flat amount exceeds the entire home value. This comparison
requires home values at the table's calendar-2024 prices.

### Land at the rank

The stock cell table also takes the residual along the value rank: each cell's
ten value deciles carry a mean value and a mean unit cost. The variant reads
the household's decile, `floor(10 × rank)`, and applies that decile's land
share, `max(0, decile value − κ × decile cost) ÷ decile value`, to its home
value.

G8 supplies `main_residence_value_slice_point`, the keyed point it used
to read the home value. The overlay requires this column and never ranks
households itself. It uses the point only on `cell` rows. A rank of 1 reads
the last decile. For an empty decile the overlay uses the nearest filled
decile in the same cell, choosing the lower one on a tie. For a cell with
no filled decile it uses the central share. The summary counts both cases.

The builder pools sales over a wider area when a cell has too few sales.
The deciles use the pool for the cell's means (`means_level`). G8 reads
the home value from the pool for its knots (`knots_level`). The minimum
sales counts differ, so the same rank can refer to two different pools.
`rank_pool_differs` counts the cell rows where this happens.

### The cost level

`overlay_cells(..., kappa=1.0)` uses Tax Policy Associates' own costs.
Changing κ recalculates the cell, decile and regional shares. By default
the overlay takes central land per home directly from the structure block.

## Who gets land

Owners in England and Wales who own outright or with a mortgage and have
a positive home value qualify. When G8 reads the cell, the overlay marks
the row `cell`. Otherwise it records the first applicable reason in order.

1. The household did not report its band (`region_band_not_observed`).
2. The table has no cell for this MSOA and band (`region_cell_missing`).
3. The cell contains no owner-occupied homes (`region_cell_without_owner_homes`).

For these three cases G8 supplies a constituency point. The overlay leaves
the rank bin at -1 and uses the regional share for both estimates. It
divides total land under owner-occupied homes by their total value in the
MSOA's region. For an unknown MSOA it uses the household's own region.

Private renters, social tenants and owners without a positive home value get
zero. The overlay marks rows outside England and Wales `outside_england_wales`
and excludes them from `COVERED_SOURCES` so the engine keeps its own fallback.

## The invariants

`test_uk_household_land_overlay.py` uses synthetic cells and households,
including Hypothesis examples.

- Land is never negative and never exceeds the home's value, under both
  variants.
- The tests check G8's key rule independently. Only cell rows need a valid
  rank. Missing or out-of-range points elsewhere have no effect.
- At a common price basis, weighted central land equals the cell's
  owner-occupied land when the owners' weights reproduce the owner count
  and their weighted mean home value matches the cell mean. Any gap in
  total home value translates into a land gap of λ times that amount.
- In a cell with all deciles filled, the overlay reproduces the builder's
  `residual_land.residual_along_rank` when each decile carries a tenth of
  the owner count and its weighted mean home value matches the decile mean.
  With partly empty deciles the totals can differ. The builder weights only
  filled deciles equally, while the overlay uses the nearest filled decile
  for each gap. With all deciles empty the builder gives zero and the
  overlay uses the central share.
- The result does not depend on the row order.
- The fallback takes the MSOA's region over the household's own, and under a
  cost-level override the regional shares move with the cells' land.
- With PolicyEngine/policyengine-uk#2688's `household_land_value` (a stand-in
  of its open head, 329f05cd), the overlay's input replaces only the main
  home's part, and each home's land enters the total once. The test awaits
  #2688 and should be pointed at the engine's formula once both land.

Two tests in `test_uk_stock_cells_tool.py` compare the overlay with the
builder on the same synthetic stock. For each authority they check the
`land_at_rank` total using mean residuals over filled deciles and the
`kappa_1` total using κ = 1.

## Wiring it into the dense build

In order. The dense build's leaf ([below](#the-dense-builds-leaf)) wires steps 2, 3, 5 and 6; step 1 is G8's key change and step 4 is policyengine-uk's.

1. **The home-value key.** Connect the rank variant only after G8 reads
   owner home values at (MSOA, band). G8 then supplies a cell rank on
   matched rows and a constituency point on fallback rows. The current
   dense line supplies constituency points throughout. The overlay cannot
   distinguish the two from the numbers alone, so a provisional caller on
   that line must use only the central result. Once the key change lands,
   compare the overlay's `cell` rows with G8's `home_value_keys` in a test,
   or share the key function.
2. **The columns the leaf reads.** The overlay reads
   `council_tax_band_observed` and `main_residence_value_slice_point`, and
   the release boundary drops both today
   (`national_frame.UK_RELEASE_EXPORT_DROPPED_COLUMNS`). The leaf runs before
   the boundary, or the boundary keeps them until it has run.
3. **The leaf.** After the solve and the regional property uprating, and
   before the export: load the value and structure blocks
   (`stock_cells.load_uk_stock_cells_value` and
   `load_uk_stock_cells_structure`), call `overlay_cells` and
   `main_residence_land` on the household frame, write
   `main_residence_land_value` as an engine input, and write the variants
   (land at the rank, κ = 1, the source and the share) to a sidecar keyed by
   household id. The plan's third sidecar variant, MHCLG's pattern, is not
   built here. It would scale each owner's home value by its authority's land
   share under MHCLG's pattern, from the authority dataset's MHCLG comparison
   (`stock_cells.load_uk_la_land_shares().mhclg_land` over the authority's
   stock value), with a stated rule for authorities MHCLG leaves blank. The
   structure block is a post-solve resource, so the leaf joins
   `_REVIEWED_POST_SOLVE_READERS` in `test_uk_solve_scope.py` and stays out of
   every solve module.
4. **The engine input.** policyengine-uk adds `main_residence_land_value`
   after #2688. `household_land_value` reads it where the overlay covers the
   household (`COVERED_SOURCES`) and keeps the regional intensity elsewhere,
   and a test there checks the two count each home's land once.
5. **The gate, report-only.** Owners' home land by seat against the stock
   table's owner-occupied land by constituency (the value block's seat
   shares × private homes × owner share × land per home), by rank correlation
   and largest ratio, with thresholds fixed before the run.
6. **The receipts.** The build's evidence records the summary's counts (rows
   by source, the rank counts and `rank_pool_differs`), and any seat figure
   passes the disclosure check (at least 3 distinct survey households) before
   it is quoted.

### The dense build's leaf

`uk_runtime.household_land_leaf` is the leaf of step 3, node
`uk.full.household_land`. The dense build composes it after the calibrated
gates and before the export, wherever the population carries G8's keyed point
(`main_residence_value_slice_point`). The national line does not compose it.

- **Before any node runs**, it refuses a population without a column it
  reads, a band flag that is not boolean, and blocks that `overlay_cells`
  refuses at the block's cost level or at κ = 1.
- **The column.** It writes the overlay's central value as
  `main_residence_land_value`. The release keeps it as an allowed extra column
  (`terminal_gates.UK_ALLOWED_EXTRA_EXPORT_COLUMNS`) until policyengine-uk
  reads it. A household the overlay does not cover (`outside_england_wales`)
  takes -1, apart from a covered zero. -1 is policyengine-uk#3099's proposal,
  not a decision.
- **The sidecar.** Land at the rank, land at κ = 1, the source, the share and
  the rank bin, keyed by household id, go to
  `uk.full.household_land.sidecar.json` in the build's run folder. It holds one
  row per household, as the dataset does. Neither the staged bundle nor the
  release assembler carries it.
- **The report.** `uk.full.household_land.report.json` counts households by
  source in distinct source households (`receipt_counts`, floor 3, "3-9"). It
  holds the seat comparison of step 5 by rank correlation and largest share
  ratio, over seats that 3 or more distinct source households carry, through
  the shared `microcosm.build.area_comparison`. The comparison compares shares,
  so the price basis does not matter. Its thresholds
  (`SEAT_COMPARISON_THRESHOLDS`) are None until María sets them before the
  run. It never blocks the build. The overlay summary's rank counts count
  rows, so the report leaves them out until they are counted in distinct
  source households.

The leaf holds no land rule, cap or key rule of its own, so a change to the
overlay's central value or key changes the leaf's output and nothing in the
leaf.

The overlay's figures on today's dense line are provisional: today's line
redraws owners' bands from their LSOA's mix, and the bill is not yet rescaled
to the assigned authority.
