# A land value for each household's main home: the overlay (microcosm#1521)

Workstream 4 of the land value tax plan (PolicyEngine/microcosm#1521) gives
each owner household in England and Wales a land value for its main home,
read from the stock cell table of [microcosm#1524](uk-stock-cells-land-1524.md).
`uk_runtime.household_land_overlay` does the lookup. It is not yet wired into
any build; the steps that would wire it are at the end.

The lookup runs last, on a frame whose weights are already solved. No land row
enters the weight solve, so a change to the land model (the cost level, the
costs, depreciation) reruns the structure block and this lookup, and reuses
the solve.

## The lookup

An owner household's cell is its assigned MSOA × its council tax band, the
same key the area home values use to read its home value (G8, moving to
(MSOA, band) from the constituency knots). `overlay_cells` turns the value and
structure blocks into land shares, and `main_residence_land` reads them for
each household:

| Column | Holds |
|---|---|
| `main_residence_land_value` | Central: the cell's land share × the household's home value |
| `main_residence_land_value_at_rank` | The variant "land at the rank": the land share at the household's value decile in its cell × its home value |
| `main_residence_land_source` | `cell`, `region_fallback`, `not_owner`, `no_home_value` or `outside_england_wales` |
| `main_residence_land_share` | The share applied (0 where no land is given) |
| `main_residence_land_rank_bin` | The decile read, or -1 |

### Central

A cell's land share is its land per home over its mean value,
`λ = max(0, mean value − κ × unit cost) ÷ mean value`, so its land per home
scales to each household's own value. The share is a ratio, so it applies at
whatever price basis the frame's home values carry, with no uprating of its
own. Since λ lies in [0, 1], the land never exceeds the home's value and no
cap binds.

The plan describes the cell's land per home itself, capped at a stated
share of the home's value. Scaling by the share needs no cap. The overlay
records how many households the flat lookup would have capped
(`flat_land_above_value`), as a count only; the comparison holds when the
frame's values are at the table's calendar-2024 prices.

### Land at the rank

The stock cell table also takes the residual along the value rank: each cell's
ten value deciles carry a mean value and a mean unit cost. The variant reads
the household's decile, `floor(10 × rank)`, and applies that decile's land
share, `max(0, decile value − κ × decile cost) ÷ decile value`, to its home
value.

The rank is not the overlay's own. It is the keyed point inside the
household's weighted slice of its cell that the area home values computed
(`main_residence_value_slice_point`), so the home value and its land are read
at the same point. A decile with no sold home reads the nearest filled decile
of the same cell, the lower on a tie; a cell with no filled decile reads its
central share. The summary counts both.

### The cost level

`overlay_cells(..., kappa=1.0)` gives the land at Tax Policy Associates' own
costs, κ = 1, one of the plan's sidecar variants; any other κ works the same
way. At the block's own level the central land per home is the block's.

## Who gets land

- **England and Wales owners** (owned outright or with a mortgage) with a
  positive home value, by their FRS region.
- **Owners whose (MSOA, band) has no cell** take their region's land share
  from the same table: the owner-occupied stock's land over its value across
  the region's cells, by the MSOA's region, or the household's own region
  when the MSOA is unknown. They are flagged `region_fallback`. The plan names
  the regional share, regenerated from the stock table, as the fallback for
  the inputs Microcosm does not build, and the same share serves here.
- **No main-home land from the overlay:** private renters and social tenants
  (their landlords' land is workstream 8's), owners without a home value, and
  every household outside England and Wales. Scotland is workstream 7, and
  Northern Ireland follows scoping D11. Rows outside England and Wales are
  marked `outside_england_wales`, which is not among `COVERED_SOURCES`, so the
  engine keeps its own fallback for them rather than reading a zero.

## The invariants

`test_uk_household_land_overlay.py` holds them on synthetic cells and invented
households, with Hypothesis where it fits:

- Land is never negative and never exceeds the home's value, under both
  variants.
- Each cell's weighted land is its land, count × land per home, when the
  owners' weights reproduce the cell's owner-occupied count and their values
  its mean value. In general weighted land is λ × weighted value, so its gap
  from the cell's land is the home values' gap from the cell's value, which
  the area home values' own checks bound.
- Owners spread evenly over a cell's deciles carry the builder's land at the
  rank (`residual_land.residual_along_rank`).
- The result does not depend on the row order.
- With PolicyEngine/policyengine-uk#2688's `household_land_value` (a stand-in
  of its open head, 329f05cd), the overlay's input replaces only the main
  home's part, and each home's land enters the total once. The test awaits
  #2688 and should be pointed at the engine's formula once both land.

Two tests read the committed resources and check identities between them: the
overlay's decile shares, averaged over each cell's filled deciles, give the
committed `land_at_rank` land of every authority, and the overlay at κ = 1
gives the committed `kappa_1` land.

## Wiring it into the dense build

Left to the maintainers. In order:

1. **The home-value key.** Read owners' home values at (MSOA, band) from the
   value block at a keyed point in the cell, the change microcosm#1521 asks
   for before dense build 2. Until then, `main_residence_value_slice_point` is a
   point within the constituency, and land at the rank would read a point
   other than the home value's.
2. **The columns the leaf reads.** The release boundary drops
   `main_residence_value_slice_point` and `council_tax_band_observed`
   (`national_frame.UK_RELEASE_EXPORT_DROPPED_COLUMNS`). The leaf runs before
   the boundary, or the boundary keeps them until it has run.
3. **The leaf.** After the solve and the regional property uprating, and
   before the export: load the value and structure blocks
   (`stock_cells.load_uk_stock_cells_value` and
   `load_uk_stock_cells_structure`), call `overlay_cells` and
   `main_residence_land` on the household frame, write
   `main_residence_land_value` as an engine input, and write the variants
   (land at the rank, κ = 1, the source and the share) to a sidecar keyed by
   household id. The structure block is a post-solve resource, so the leaf
   joins `_REVIEWED_POST_SOLVE_READERS` in `test_uk_solve_scope.py` and stays
   out of every solve module.
4. **The engine input.** policyengine-uk adds `main_residence_land_value`
   after #2688. `household_land_value` reads it where the overlay covers the
   household (`COVERED_SOURCES`) and keeps the regional intensity elsewhere,
   and a test there checks the two count each home's land once.
5. **The gate, report-only.** Owners' home land by seat against the stock
   table's owner-occupied land by constituency (the value block's seat
   shares × private homes × owner share × land per home), by rank correlation
   and largest ratio, with thresholds fixed before the run.
6. **The receipts.** The build's evidence records the summary's counts, and
   any seat figure passes the disclosure check (at least 3 distinct survey
   households) before it is quoted.

The overlay's figures on today's dense line are provisional: today's line
redraws owners' bands from their LSOA's mix, and the bill is not yet rescaled
to the assigned authority.
