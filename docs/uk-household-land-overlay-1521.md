# A land value for each household's main home: the overlay (microcosm#1521)

Workstream 4 of the land value tax plan (PolicyEngine/microcosm#1521) gives
each owner household in England and Wales a land value for its main home,
read from the stock cell table of [microcosm#1524](uk-stock-cells-land-1524.md).
`uk_runtime.household_land_overlay` does the lookup. The final section lists
the steps to connect it to the dense build.

The lookup runs as a leaf inside the dense build, after the solve and before
the release boundary. No land row enters the weight solve, so a change to the
land model (the cost level, the costs, depreciation) reruns the structure
block and this lookup, and reuses the solve.

## The lookup

An owner household's cell is its assigned MSOA × its council tax band. The
overlay takes its key from the area home values (G8,
[uk-home-value-key-1521.md](uk-home-value-key-1521.md)): it calls
`area_home_values.home_value_keys` with `home_value_band_available`. So it
reads the cell exactly where G8 read the home's value: where the band is
available (observed on an FRS row, drawn by the housing shell on an SPI copy,
whatever flag the copy took from its parent) and the cell contains
owner-occupied homes (private homes × owner share above zero). Other owners in
England and Wales with a positive home value take their
[regional share](#who-gets-land). `overlay_cells` turns the value and
structure blocks into land shares. `main_residence_land` returns these
columns for each household.

| Column | Holds |
|---|---|
| `main_residence_land_value` | Central: the cell's land per home, capped at `land_cap_share` × home value |
| `main_residence_land_value_before_cap` | The central land before the cap: the cell's land per home, or the region's share × home value on a fallback row (0 where no land is given) |
| `main_residence_land_value_at_share` | The cell's land share × home value |
| `main_residence_land_value_at_rank` | Land share at the household's value decile × home value |
| `main_residence_land_source` | `cell`, `region_band_not_observed`, `region_cell_missing`, `region_cell_without_owner_homes`, `not_owner`, `no_home_value` or `outside_england_wales` |
| `main_residence_land_share` | The land share that land at the share applies (0 where no land is given) |
| `main_residence_land_rank_bin` | The decile read, or -1 |

A fallback row takes its region's share × its home value in all three land
columns, capped in the central one.

### Central

Workstream 4 of #1521 gives every owner of a cell the cell's land per home,
`max(0, mean value − κ × unit cost)`, capped at a stated share of its home's
value. The share is `land_cap_share`, 0.9 by default, so the building is at
least a tenth of every home's value. Under this rule the uncapped owners of
one cell all get the same land, so their land value tax differs only where
the cap binds. Their weighted land is the cell's owner-occupied land, less
what the cap removes, whenever their weights reproduce the cell's owner
count.

The land per home is at the value block's prices, calendar 2024. G8 reads a
cell reader's home off its cell's knots at the same prices. It divides the
value by the regional uprating's factor, and that stage multiplies it back,
so the frame's home value is the knot value. The cap therefore compares two
amounts on one price basis.

The summary counts the source households the cap binds on and gives the
share of the land before the cap that the cap removes (see
[the receipts](#wiring-it-into-the-dense-build)).

### Land at the share

A cell's land share is its land per home over its mean value,
`λ = max(0, mean value − κ × unit cost) ÷ mean value`. Land at the share is
λ × the household's own value. The share is a ratio, so it applies at
whatever price basis the frame's home values carry, and since λ lies in
[0, 1] it never exceeds the home's value. Land at the share makes the land
value tax rise with the home value G8 reads, so it is a sidecar variant, not
the central value.

### Land at the rank

The stock cell table also takes the residual along the value rank: each cell's
ten value deciles carry a mean value and a mean unit cost. The variant reads
the household's decile, `floor(10 × rank)`, and applies that decile's land
share, `max(0, decile value − κ × decile cost) ÷ decile value`, to its home
value.

G8 supplies `main_residence_value_slice_point`, the keyed point at which it
read the home value off its cell's knots. Land at the rank requires this
column. The overlay never ranks households itself. With `at_rank=False` it
does not read the column and writes neither rank column, so the central value
and land at the share do not need it. It uses the point only on `cell` rows.
A rank of 1 reads the last decile. For an empty decile the overlay uses the
nearest filled decile in the same cell, choosing the lower one on a tie. For
a cell with no filled decile it uses the cell's land share. The summary
counts both cases.

The builder pools sales over a wider area when a cell has too few sales.
The deciles use the pool for the cell's means (`means_level`). G8 reads
the home value from the pool for its knots (`knots_level`). The minimum
sales counts differ, so the same rank can refer to two different pools.
`sources_rank_pool_differs` counts the source households of the cell rows
where this happens.

### The cost level

`overlay_cells(..., kappa=1.0)` uses Tax Policy Associates' own costs.
Changing κ recalculates the cell, decile and regional shares. By default
the overlay takes each cell's land per home directly from the structure
block.

## Who gets land

Owners in England and Wales who own outright or with a mortgage and have
a positive home value qualify. When G8 reads the cell, the overlay marks
the row `cell`. Otherwise it records the first applicable reason in order.

1. The band is not available: the survey did not give it on an FRS row, and
   the row is not an SPI copy with a drawn band (`region_band_not_observed`).
2. The table has no cell for this MSOA and band (`region_cell_missing`).
3. The cell contains no owner-occupied homes (`region_cell_without_owner_homes`).

For these three cases G8 supplies a constituency point. The overlay leaves
the rank bin at -1 and uses the regional share for every land column. It
divides total land under owner-occupied homes by their total value in the
MSOA's region. For an unknown MSOA it uses the household's own region.

Private renters, social tenants and owners without a positive home value get
zero. The overlay marks rows outside England and Wales `outside_england_wales`
and excludes them from `COVERED_SOURCES` so the engine keeps its own fallback.

## The invariants

`test_uk_household_land_overlay.py` uses synthetic cells and households,
including Hypothesis examples.

- Land is never negative and never exceeds the home's value, and the
  central land never exceeds `land_cap_share` × the home's value.
- The central land is the cell's land per home, or the region's share × the
  value on a fallback row, capped at `land_cap_share` × the value.
- The source of every row is G8's own key (`home_value_keys` with
  `home_value_band_available`), so an SPI copy reads its drawn band. Only
  cell rows need a valid rank. Missing or out-of-range points elsewhere have
  no effect.
- Weighted central land equals the cell's owner-occupied land, less what the
  cap removes, when the owners' weights reproduce the owner count. At a
  common price basis, weighted land at the share equals the cell's
  owner-occupied land when the weights reproduce the owner count and the
  weighted mean home value matches the cell mean. Any gap in total home
  value translates into a gap in land at the share of λ times that amount.
- The summary counts distinct source households among geographic clone 0's
  rows of positive weight, rounded or banded through `receipt_counts`.
- In a cell with all deciles filled, the overlay reproduces the builder's
  `residual_land.residual_along_rank` when each decile carries a tenth of
  the owner count and its weighted mean home value matches the decile mean.
  With partly empty deciles the totals can differ. The builder weights only
  filled deciles equally, while the overlay uses the nearest filled decile
  for each gap. With all deciles empty the builder gives zero and the
  overlay uses the cell's land share.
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

In order:

1. **The home-value key.** Done: the overlay takes G8's key
   (`home_value_keys` with `home_value_band_available`, microcosm#2117), so
   its `cell` rows are G8's cell readers, and G8's point on those rows is a
   point in the cell's knots.
2. **The columns the leaf reads.** The leaf runs inside the dense build,
   after the solve and before the release boundary. Every column G8 writes is
   present there, `council_tax_band_observed` and
   `main_residence_value_slice_point` included, so the release boundary need
   not keep a column for it. The overlay also reads the support channel, the
   source household and the clone index (`OverlayColumns`).
3. **The leaf.** After the solve and the regional property uprating, and
   before the export: load the value and structure blocks
   (`stock_cells.load_uk_stock_cells_value` and
   `load_uk_stock_cells_structure`), call `overlay_cells` and
   `main_residence_land` on the household frame with the solved weights,
   write `main_residence_land_value` as an engine input, and write the
   variants (land at the share, land at the rank, κ = 1, the source and the
   share) to a sidecar keyed by household id. Draft microcosm#2126 builds it.
   The plan's third sidecar variant, MHCLG's pattern, is not built here. It
   would scale each owner's home value by its authority's land share under
   MHCLG's pattern, from the authority dataset's MHCLG comparison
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
6. **The receipts.** The build's evidence records the summary
   (`LandOverlaySummary`). Each count is of the distinct source households
   behind geographic clone 0's rows of positive weight, through
   `receipt_counts`: zero exact, "<3" below the floor of 3, "3-9", then
   rounded. The fields are `sources_by_land_source`, `sources_capped` (in the
   bands of a tail count), `capped_land_share` (the weighted share of the land
   before the cap that the cap removes, "<3" where one or two source
   households carry it), `sources_rank_bin_moved`,
   `sources_rank_cell_unbinned` and `sources_rank_pool_differs`, with
   `land_cap_share`, `kappa` and `counted_among`. Any seat figure passes the
   disclosure check (at least 3 distinct source households) before it is
   quoted.

The overlay's figures on today's dense line are provisional: today's line
redraws owners' bands from their LSOA's mix, and the bill is not yet rescaled
to the assigned authority. They also stay provisional until a dense build
checks them against the stock table's constituency totals (step 5).
