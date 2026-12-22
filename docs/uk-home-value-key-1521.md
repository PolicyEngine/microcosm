# How the UK spine assigns home values (microcosm#1521)

After segment 2 of the WAS wealth chain, G8 assigns a local value to each
owner-occupied home in England and Wales with a positive draw.
`uk-spine-area-home-values-v3` reads the calendar-2024 value knots for
the household's `(msoa_code, council_tax_band)` in
[`stock_cells_value.json`](uk-stock-cells-land-1524.md).

## Which band and which cell

The key uses the same band as the area draw. For an FRS household, the
survey must have supplied a band its region uses. For an SPI copy,
`spi_housing_shell` draws the band before the area assignment. G8 uses
that draw regardless of the FRS parent's observation flag.

The value block can supply pooled knots for a thin cell. G8 uses those
knots whenever the cell has owner-occupied homes. Otherwise it falls back
to the constituency knots in `high_value_home_value_knots.json`. The
stage checks that both resources use the same price year.

The WAS receipt records the value block's digest and counts distinct
positive-weight source households in clone 0 under
`sources_by_home_value_source`. It rounds or bands each count. A source
can occur in more than one category when its copies read different keys.
The release carries no row-level lookup result.

| Evidence category | Knots used |
|---|---|
| `msoa_band_cell` | The cell holds owner-occupied homes. |
| `constituency_band_not_observed` | The FRS band is a placeholder or invalid for the region. |
| `constituency_cell_missing` | The value block has no matching cell. |
| `constituency_cell_without_owner_homes` | The private count or owner share is zero. |

The last three categories use the constituency. The ranking gate checks
the cell level and rank basis, requires evidence of a cell lookup, and
retains the existing limit on source households at the cap. A full build
must check that limit and report the counts for each category.

## Ranks and copies

G8 ranks the owners that read a cell by their segment-2 draw within their
region, IMD decile and council tax band, and their geographic clone. That
is the cell in which the area draw draws the household's area
(`atomic_area_conditioning.uk_draw_inputs`). So an owner's point does not
depend on the MSOA it drew, and its draw sets its point even when no other
owner reads its cell. As in the area draw, an SPI copy and an FRS household
without an observed decile rank within their region and band. Each owner's
slice has width proportional to its weight. The household ID keys both the
tie-break and the point within the slice, using the existing
`uk-spine-area-home-values-v1` stream. A fallback owner ranks among **all**
eligible owners of its constituency and clone, including those who read
cells. This preserves its method v2 value.

The WAS receipt keeps the cell rank's counts under `cell_rank`, among
clone 0's cell readers of positive weight:

| Field | Count |
|---|---|
| `groups` | The rank groups the cell readers form. |
| `ranked_sources` | The distinct source households the cell rank ranks. |
| `sources_alone_in_group` | The source households with a row alone in its group. The keyed slice uniform sets that row's point, whatever its draw. |
| `share_alone_in_group` | Their share, floored to the hundredth. It prints only where neither the households alone nor the households that share a group print in a band. Otherwise the field repeats `sources_alone_in_group`. |

Each count is rounded or banded as `receipt_counts` rounds counts.

G8 interpolates at that point and divides by the regional factor computed
on clone 0. Regional property uprating returns the value to rounding.
At the cap, G8 adjusts the quotient if needed so the product cannot
exceed the cap. Other rows keep their draws bit for bit, including all
households in Scotland and Northern Ireland.

A high-value support copy keeps its parent's band and slice point. If
its lookup key changes after placement, the copy reads its new knots at
that point and adjusts its property total. The copy agreement gate uses
the same reader.

## Mean tolerance

The synthetic property test sets the sum of owner weights to the cell's
private count times its owner share. Its owners are the only owners in
their rank group. The illustrative homes follow the
piecewise-linear quantile curve, so its integral equals the cell's stored
`mean_value`. Sampling once in each slice gives a weighted mean within
the largest weight share times the knot range, plus a relative rounding
allowance of `1e-9`. Each slice contributes at most its weight share
times the rise of the curve across that slice.

A rank group usually holds the owners of many cells. The area draw places
those owners in cells independently of their points. So the owners of one
cell read its knots at points spread over the unit interval, and the
cell's mean holds on average over the draw, not to the slice error.

In the stock table the exact mean and the integral of the knots can
differ because of pooling, capping and interpolation. The bound against
the stored mean then also includes that difference. G8 preserves the
knots and does not rescale the values to force agreement.

## Release columns

Both export paths keep `council_tax_band_observed`. They preserve FRS
flags and set the flag to false for SPI draws, including draws that
match the parent's band. The IMD decile, segment-2 rank basis and slice
point remain internal.
