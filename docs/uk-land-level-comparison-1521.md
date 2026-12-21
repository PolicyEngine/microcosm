# Comparing the national level of land under homes (microcosm#1521, D5)

The stock cell table (microcosm#1524, [its note](uk-stock-cells-land-1524.md))
sets land under England and Wales's homes as their value less their
depreciated rebuilding cost. Which route sets the £ level is scoping D5 on
PolicyEngine/uk-land-value-tax#20, and the note's comparison with ONS mixes
dates and coverage: ONS's land under dwellings is an end-2021 figure from a
2022 article, carried to 2024 prices by the UK HPI, beside end-2024
dwellings from the 2025 balance sheet and homes counted at 31 March 2026.

`uk_runtime.land_level_comparison` sets the routes side by side on one
stated stock date and price year, and says where the inputs disagree. It
reads no feed or survey file, and the caller passes every figure. Only
`stock_table_land_from_cells` reads the stock cell resources, for their
stock date and price year.

## What it compares

`compare_land_levels(stock, accounts, index, target, tolerance=…)` returns,
in England and Wales on the target's basis:

- **Route (a), the buildings route:** the stock table's land under any
  variant, with the buildings it implies (value less land) beside ONS's
  dwellings.
- **Route (b), the consistent ratio:** the stock table's value × ONS's land
  under dwellings ÷ (that land + ONS's dwellings), both moved to the same
  basis first. It is applied after the residual as one stated factor, so
  the tenure pattern stays the stock table's.
- **ONS's land under dwellings**, carried to England and Wales by its split.
- **(c) The household sector:** owner-occupied land plus household
  landlords' share of privately rented land. It is set against ONS's
  households sector: its land under dwellings where one is given, E44N as
  an upper bound, and its dwellings (E46V) plus E44N against the same
  homes' value, which needs no cost level. A lower reference, where the
  caller gives one, is its floor.

The result includes the ratios of each route to ONS, of (a) to (b), and
of the implied buildings to ONS's dwellings. The direct value check needs
both households' dwellings (`S.14`) and E44N. If either is absent,
`household_comparison_missing` lists the missing inputs and the other checks
still run. A separate `S.14` land-under-dwellings figure is optional.

### Route (b) cell by cell

Route (b) multiplies every cell's land by one factor, so it can put a
cell's land above its value while each tenure's total stays below its
value. Take two owner-occupied cells with land shares of 0.9 and 0.3 and a
factor of 1.3: the first cell's land becomes 1.17 times its value, and the
second's 0.39 times.

With the stock table's cells (`StockCells`: each cell's land share, value
per home and homes by tenure, kept by `stock_table_land_from_cells`), the
comparison multiplies each cell's share by the factor. The cells must sum
to the stock table's land and value by tenure, or the comparison refuses
them. `rescaled_cell_land_above_value` lists the cells above 1.
`rescaled_cell_land_above_cap` lists the cells above `land_cap_share`, the
land overlay's cap on a home's land share. Its default is
`household_land_overlay.DEFAULT_LAND_CAP_SHARE`, 0.9. Each flag gives the
factor, the limit, the number of cells, their homes by tenure and the
cells' names. The stock cells come from published counts and prices, so
the record names them. A stock table without cells gets
`route_b_cells_unchecked`: the factor was checked on the tenure totals only.

### The household check's floor

Without ONS's households' land under dwellings (`S.14`), the household
check has ceilings only: E44N, and households' dwellings plus E44N. The
ceilings hold, because E44N also covers farmland and the land under
households' other buildings. But a route whose land is too low passes both,
so the check cannot choose between routes whose levels differ. The result
then flags `household_check_one_sided` and lists the ceiling checks that
ran.

A `LowerReference(figure, provenance)` gives the check a floor.
`below_lower_bound` flags a route whose household land is below it, and
`household_{route}_land_over_lower_reference` reports the ratio. Like the
ceilings' ratios, it stays out of the tolerance check. The figure
states its basis like an ONS input, on the accounts' reference date unless
adjusted.

`check_ledger(blocks, edition=…, …)` applies the same basis rules to any
set of ledger blocks, sums the included ones and sets the total beside a
comparator (E44R, say). `edition` is required: it names the one balance
sheet edition the ledger reads. `compare_land_levels` takes the same blocks
through `ledger_blocks`, holds them to the accounts' edition and reference
date, and adds the household sector's own block.

Both functions compare amounts in common prices before applying the final
index change to the reported amounts. Changing the target price year
leaves the ratios and decisions unchanged. The interval from
`1 - tolerance` to `1 + tolerance` includes both endpoints. The checks use
`UK_FLOAT_RELATIVE_TOLERANCE` for rounding at those endpoints and at upper
bounds. They compare amounts directly against each bound, including zero.

## Inputs

| Input | Type | Holds |
|---|---|---|
| The stock table | `StockTableLand` | land and value by tenure (owner-occupied, privately rented, social) under one variant, and optionally its cells (`StockCells`) |
| ONS's sector accounts | `SectorAccounts` | one balance sheet edition and its reference date; land under dwellings and dwellings (AN.111) by sector, with the total economy (`S.1`) required; households' land (E44N) |
| A price index | `PriceIndex` | its name, edition, area (UK or England and Wales) and a positive level for each price year used |
| The basis | `ComparisonBasis` | the stock date and price year every figure is set on; optionally the stock table build it must read |
| Landlord coverage | `LandlordCoverage` | the share of privately rented land and value the households sector holds, its source and the homes it covers |
| Ledger blocks | `LandBlock` | a figure, the segments of land it holds (`SEGMENTS`) and whether the total includes it |
| A lower reference | `LowerReference` | optional: a floor for the household sector's land, with its provenance |
| The land cap | `land_cap_share` | the cap on a home's land share that route (b)'s cells are checked against; 0.9 by default, the land overlay's |

Every figure carries a `Basis`: its geography (England and Wales or the
UK), stock date, price year (a key of the index: `"2024"` for the calendar
mean, `"2024-12"` for end-2024), edition and `UkSplit`, the share of a UK
figure in England and Wales and how it is measured. A figure that already
covers England and Wales takes `UkSplit.native()`. A figure's `series`
labels it for the record and plays no part in the checks: every included
ledger block and comparator must come from the ledger's edition, so a block
from another source, such as the stock table or a build, comes in only by
an edition adjustment with its reason.

The result records the landlord share, source (`basis`), declared rental
segments (`covers`) and segments used for overlap checks (`effective_covers`)
under `basis["landlord_coverage"]`, even without a ledger. Both lists are
sorted. A zero share adds no rental segments. A full share includes both
`household_let_homes` and `company_let_homes` alongside any other declared
segments. A partial share uses the declared segments. The household block
always includes owner-occupied homes.

## Refusals and adjustments

The comparison raises `ComparisonRefusedError`, naming the input and the
field, when a field is missing or does not match. Empty or whitespace text
counts as missing, for a split's basis and an adjustment's reason too.
The target price year must be a nonblank index key. A blank source price
year needs a recorded carry even if the index contains that key.

- geography: neither England and Wales nor the UK;
- split: a UK figure with a share of 1, or an England and Wales figure with
  a share below 1;
- stock date: another date than the basis's, or, for an ONS figure, a
  ledger block or the comparator, another date than the accounts'
  reference date (one adjustment answers both);
- price year: a year the index has no level for (any other year is moved by
  the index, and the record says by how much);
- edition: an ONS figure, an included ledger block or the comparator from
  another edition than the accounts' (in `check_ledger`, than its
  `edition`), or a stock table other than the one the basis pins.

An `Adjustment(input, field, factor, reason)` lets such an input in. For
geography and split its factor carries the figure to England and Wales; for
price year it replaces the index's carry; for stock date and edition it
multiplies the figure, and 1.0 accepts it as it is. The result records each
adjustment and each input's split, price carry and factor. An adjustment
that answers no gap is refused, so the record holds only what the
comparison needed.

To use an index from another named area as a proxy, pass
`Adjustment(PRICE_INDEX, "geography", 1.0, reason)`. The comparison applies
the index changes as supplied and records the original area and reason.

## Flags

Each check returns a `Flag(code, subject, detail)`, never prose.

| Code | When |
|---|---|
| `mixed_vintages` | an input came in with another stock date or edition, by adjustment |
| `uk_splits_differ` | UK figures use different effective shares or bases, including splits supplied by adjustment and their reasons |
| `landlord_coverage_absent` | no landlord coverage was given, so the household sector counts owner-occupied land alone |
| `household_comparison_missing` | the direct household value check lacks E44N, `S.14` dwellings or both |
| `land_counted_twice` | two included ledger blocks hold the same segment, such as household land that covers company-let homes beside corporate land (E43B) that holds them too |
| `ratio_undefined` | a supplied denominator is zero, so the named ratio is absent from `ratios` or the standalone ledger's `ratio` is `None` |
| `ratio_outside_tolerance` | a ratio of like figures is further from 1 than the tolerance the caller gives |
| `above_upper_bound` | household land exceeds E44N or household value exceeds households' dwellings plus E44N. The detail gives the amount, limit, splits and ratio (`None` for a zero limit). A positive amount over zero also triggers `ratio_undefined` |
| `below_lower_bound` | a route's household land is below the lower reference. The detail gives the amount, limit, ratio, provenance and split |
| `household_check_one_sided` | neither `S.14` land under dwellings nor a lower reference was given, so the household check ran on ceilings only. The detail lists the ceiling checks that ran |
| `rescaled_land_above_value` | route (b)'s factor would put a tenure's land above its value |
| `rescaled_cell_land_above_value` | route (b)'s factor would put cells' land above their value. The detail gives the factor, the number of cells, their homes by tenure and their names |
| `rescaled_cell_land_above_cap` | the same, above `land_cap_share` |
| `route_b_cells_unchecked` | the stock table has no cells, so route (b)'s factor was checked on the tenure totals only |

## What a real run needs

None of this is run here; the run is listed on the pull request.

- **The stock table.** The central case's land and value by tenure, and
  its cells, come from `stock_table_land_from_cells(load_uk_stock_cells_value(),
  load_uk_stock_cells_structure(value=…))`. Its stock date and price year
  are the committed resources' top-level `stock_date` and `basis_year`:
  homes counted at VOA's 31 March 2026, values at calendar-2024 prices. The
  loaders drop those two fields, so the function reads them from the
  resources again, ties each resource to its block by digest and refuses
  resources that disagree. A caller's `stock_date` or `price_year` is a
  check, and a label that differs is refused. Blocks loaded from other
  bytes need those bytes too (`value_payload`, `structure_payload`). The
  structure block holds the central case's land only. Other variants need
  their land and value by tenure from a build; the provenance records land
  by tenure for targets (a) and (b), not value.
- **One ONS edition.** The 2025 balance sheet (end-2024) carries E46Y and
  E46V, dwellings in the whole economy and in households
  (PolicyEngine/chronicle#438), and E44N, E44R and E43B, land. Its
  successor replaces them together if D5's re-pin happens. The
  `SectorAccounts` reference date is that edition's balance sheet date,
  which each of its figures must state.
- **Land under dwellings.** The pinned feed's only figure is the 2022
  article's end-2021 UK total, another edition and date. The comparison refuses it until the
  caller adjusts both fields, then flags mixed vintages. A same-edition
  figure needs the request to ONS that D5 records.
- **The index.** The UK HPI for the United Kingdom, all dwellings, from the
  pinned full file, with levels for `"2021-12"`, `"2024"` and `"2024-12"`.
- **The split.** England and Wales's share of UK dwellings, as the stock
  table's provenance states it (`level.uk_split`), unless a land-based
  split is preferred; each input states its own.
- **Adjustments.** At least the stock table's stock date (counted in March
  2026 against end-2024 accounts) and land under dwellings' stock date and
  edition, each with its reason.
- **A lower reference for the household check.** Until ONS's households'
  land under dwellings comes, E44N less an estimate of households' land
  other than under dwellings gives the floor. Defra's farmland values or
  ONS's natural capital accounts can estimate most of that land. Where ONS
  has published households' land by use, that split checks the estimate. Its inputs come through Chronicle like the others.
  Without it, the record says the household check was one-sided and could
  not choose between the routes.
- **Landlord coverage.** The share comes from the build: the build's
  weighted value of households' let property, on the stock table's stock
  date and price year, over the stock table's privately rented value. The household value check
  (check (ii) on PolicyEngine/uk-land-value-tax#20) then rests on a
  measured value, not an assumption about landlords. The build's
  `other_residential_property_value` is WAS's other houses plus its
  buy-to-let property, so it holds second homes as well as let homes. The
  build writes the buy-to-let part alone as `buy_to_let_property_value`
  (microcosm#2161), and the release carries it. Its price basis is its
  total's, and depends on the build. From microcosm#2179 on, it is
  calendar-2024 prices on every row. The WAS donor is aged to calendar 2024
  before the chain draws, on the engine's house-price index with round 8 at
  its centre ([UK donor aging](uk-donor-aging.md)), and owner rows (a
  positive `main_residence_value`) then take their region's factor in the
  regional property uprating, which sets the region's owners on the
  calendar-2024 reference. So bring the build's weighted value, with the
  release's final weights, to the stock table's price year with a
  house-price index. Builds before microcosm#2179, dense build 2
  (microcosm#2123) among them, mix two bases. Owner rows outside Northern
  Ireland sit at calendar-2024 prices, through their region's factor, while
  other rows and every Northern Ireland row keep the round-8 levels the
  chain drew (April 2020 to March 2022). On those builds, split the weighted
  value into those two parts, with the release's final weights, and bring
  each to the stock table's price year from its own basis; a landlord share
  read without the split carries that caveat. Read the column at the dataset's own year only: policyengine-uk
  2.180.0 moves `other_residential_property_value` into later years on its
  OBR house-price index and carries `buy_to_let_property_value` unchanged.
- **The tolerance and the landlord share**, each stated with its source and
  fixed before the run.
