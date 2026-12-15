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
reads no resource, feed or survey file: the caller passes every figure.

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
  homes' value, which needs no cost level.

The result includes the ratios of each route to ONS, of (a) to (b), and
of the implied buildings to ONS's dwellings. The direct value check needs
both households' dwellings (`S.14`) and E44N. If either is absent,
`household_comparison_missing` lists the missing inputs and the other checks
still run. A separate `S.14` land-under-dwellings figure is optional.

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
| The stock table | `StockTableLand` | land and value by tenure (owner-occupied, privately rented, social) under one variant |
| ONS's sector accounts | `SectorAccounts` | one balance sheet edition and its reference date; land under dwellings and dwellings (AN.111) by sector, with the total economy (`S.1`) required; households' land (E44N) |
| A price index | `PriceIndex` | its name, edition, area (UK or England and Wales) and a positive level for each price year used |
| The basis | `ComparisonBasis` | the stock date and price year every figure is set on; optionally the stock table build it must read |
| Landlord coverage | `LandlordCoverage` | the share of privately rented land and value the households sector holds, its source and the homes it covers |
| Ledger blocks | `LandBlock` | a figure, the segments of land it holds (`SEGMENTS`) and whether the total includes it |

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
| `rescaled_land_above_value` | route (b)'s factor would put a tenure's land above its value |

## What a real run needs

None of this is run here; the run is listed on the pull request.

- **The stock table.** The central case's land and value by tenure come
  from `stock_table_land_from_cells(load_uk_stock_cells_value(),
  load_uk_stock_cells_structure(value=…), stock_date="2026-03-31",
  price_year="2024")`: homes counted at VOA's 31 March 2026, values at
  calendar-2024 prices. The loaders drop the resources' top-level
  `stock_date` and `basis_year`, so the caller copies them into these two
  arguments. The structure block holds the central case's land only. Other variants need their land and value by tenure from a build;
  the provenance records land by tenure for targets (a) and (b), not value.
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
- **Landlord coverage and the tolerance**, each stated with its source and
  fixed before the run.
