# Council tax by authority, checked against published totals (microcosm#1521)

Workstream 3 of microcosm#1521 checks council tax bills after
`council_tax_localise` applies each household's own band and its assigned
authority's Band D (microcosm#931). The diagnostic in
`uk_runtime.council_tax_collection_check` compares weighted bills with
published totals. It has no effect on the weight solve. No build runs it yet.

## What it compares

The check pairs each authority measure from PolicyEngine/chronicle#415
with the bill after reduction or with the reduction itself.

| Nation | Published measure (Chronicle concept) | Record sets | Basis |
|---|---|---|---|
| England | MHCLG collection rates 2025-26, Table 6a, net collectable debit, QRC4 line 1 (`mhclg.council_tax.net_collectable_debit`) | `mhclg.ct_collection_by_authority_2025_26.table_6a.billing_authorities.fy2024`, `...fy2025` | after reduction |
| Wales | Welsh Government collection rates, Table 2, net collectable debit (`welshgov.council_tax.net_collectable_debit`) | `welshgov.ct_collection_2024_25.table_2.billing_authorities`, `welshgov.ct_collection_2025_26.table_2.billing_authorities` | after reduction |
| Scotland | SLGFS 2024-25, Table 2.8, council tax income after council tax reduction (`scotgov.council_tax.income_after_ctr`) | `scotgov.slgfs_2024_25.table_2_8.council_tax_income_after_ctr.councils` | after reduction |
| Scotland | SLGFS 2024-25, Table 2.11, reduction in liability (`scotgov.council_tax_reduction.reduction_in_liability`) | `scotgov.slgfs_2024_25.table_2_11.ctr_reduction_in_liability.councils` | reduction |

`with_council_tax_after_reduction` calculates the net bill as
`max(council_tax - council_tax_rebate, 0)`. Subtracting that bill from
`council_tax` gives the reduction. These record sets lack authority totals
before reduction. Only Scotland has a separate reduction measure.

England follows `england_council_tax_net` in `uk/local_validation_levels.json`.
MHCLG Table 9a repeats Table 6a's debit for 2025-26. Chronicle registers that
line once, in Table 6a. Table 9a's other lines cover receipts and arrears.
Welsh publisher note 3 confirms that the debit accounts for reductions.

Scotland's Table 2.8 records income received during the year. Receipts can
include earlier bills and exclude current bills still unpaid, so the total
can differ from the year's net collectable debit in either direction.
In all three nations published totals can include charges and premiums on
second and empty homes that have no resident household in the model (D8).

**Second homes and empty homes.** Given each nation's dwelling counts
(`load_council_tax_dwelling_counts`), every authority row carries, beside its
ratio, its chargeable dwellings, its second homes and empty homes, and
`second_or_empty_share`, the share of its chargeable dwellings that are
either. The counts are the ones councils set the year's tax on, counted in
the autumn before the year opens.

| Nation | Chargeable dwellings | Second homes | Empty homes | Count read for bills of year Y |
|---|---|---|---|---|
| England | MHCLG Council Taxbase, line 4 (`mhclg.council_taxbase.chargeable_dwellings`) | line 11 (`mhclg.council_taxbase.second_homes`) | line 15, dwellings classed as empty (`mhclg.council_taxbase.empty_dwellings`) | October of Y-1 |
| Wales | Welsh Government CT1, line A1 (`welshgov.council_tax_dwellings.all_chargeable_dwellings`) | line H8 (`welshgov.council_tax_dwellings.total_chargeable_second_homes`) | line H7 (`welshgov.council_tax_dwellings.total_chargeable_empty_properties`) | the return for Y |
| Scotland | CTAXBASE chargeable dwellings (`scotgov.chargeable_dwellings_total`) | Second homes and empty properties (`scotgov.council_tax.second_homes`) | the same table: empty for more than six months and liable (`scotgov.council_tax.empty_properties`) | September of Y-1 |

The nations define empty homes differently, so compare shares within a
nation. The nation rows and the summary carry each nation's share, worked
from its published counts alone. Following the review's D8 option (b), no
threshold reads the share yet: the first reading decides whether one is
needed. Scotland's second homes table starts in September 2024, so bills for
2024-25 have no Scottish share.

## How it reports

For each compared nation and basis the check lists every authority that has
household rows or a published total. Each row carries the modelled total
(the weighted sum of its households' amounts), the published total, their
ratio, the fold gap `max(ratio, 1 / ratio) - 1` and one of six statuses.

| Status | Meaning |
|---|---|
| `within` | fold gap at most `review_gap` |
| `review` | above `review_gap`, at most `flag_gap` |
| `flagged` | above `flag_gap` |
| `published_only` | a published total and no household row |
| `modelled_only` | household rows and no published total |
| `published_zero` | a published total of zero, so no ratio |

The fold gap treats a total twice the other the same whichever side is larger.
The plan leaves the thresholds open, so they are parameters
(`CollectionCheckThresholds`). The defaults, 0.1 and 0.25, are provisional,
and the report says so until they are fixed before a run. A larger threshold
never flags more authorities.

An absent total appears as `NaN`. The check computes nation totals directly
from input rows so they can be checked against the sums over authorities.
It lists Northern Ireland as excluded because it uses domestic rates.

**Codes.** Every household needs an authority code. Great Britain rows must
use a billing-authority prefix (`E06`, `E07`, `E08`, `E09`, `W06` or `S12`).
This prevents a country total from counting twice. Table 6a uses the April
2023 roster codes for Barnsley and Sheffield (E08000016 and E08000019).
Table 9a uses the codes ONS assigned in 2025 (E08000038 and E08000039).
`code_changes` maps both inputs to the roster codes by default. Each authority row
names the codes it merges and sums their values. The check rejects a table
that prints both codes of one change for the same measure and year.

**Years.** Pass the bills' fiscal year as `fiscal_year`, by its opening year.
Each measure is compared on its rows for that year. A measure published for
other years only is not compared: `not_compared` lists it with the years it
is published for, and the gate fails unless `allow_uncompared_measures`.
To compare it anyway, pass a `YearCarry` in `carries`: the measure, the
published year it reads, a factor and the reason. The factor is one number
for the nation, or one per authority under the codes the check compares
(after `code_changes`). The authority rows print the published year, the
factor and the total before the carry. The nation rows and the summary print
the published year and the reason. England and Wales have 2024-25 and
2025-26. Scotland has only 2024-25 in these record sets, so bills for a later
year need a carry. `uk_council_tax_year_carries` builds one for every
measure that needs it, from each authority's Band D and tax base (see
"Carrying a total to the bills' year" below).

**Disclosure.** Keep `.authorities` and `.nations` in the run directory.
With `household_id` and `source_household_id`, the check counts each distinct
source household with positive weight once per group, including across clones.
For authorities supported by one or two sources, `.summary` lists codes only
under `below_floor` and omits their statuses from counts and gate decisions.
It withholds the matched ratio when the matched group falls below
`UK_DISCLOSURE_FLOOR`. It withholds the national modelled total when the
nation or the unmatched remainder falls below the floor, so subtracting the
matched total cannot reveal a small remainder.

The summary and the gate result stay in the run directory too, whether or
not the count ran (`summary_scope`). They name authorities by status beside
nation totals read from survey households. Only workstream 10's disclosure
pass, through `policyengine.disclosure`, checks all the tables a run
publishes together for differencing (`summary_release_check`). If the count
did not run, `disclosure_checked` is false, and the gate also omits authority
codes and withholds the ratio. The dwelling counts and shares are published
figures.

## The published totals

`load_published_council_tax_totals(path)` reads one local file. It checks
`expected_sha256` if supplied and refuses files with no registered totals.

- For vendored `.json` it verifies the recorded feed identity against the
  committed UK pin before reading the rows.
- For consumer-facts `.jsonl` it normalises each selected fact with
  `vendor_row`. To verify the complete feed, pass its `facts_sha256` as
  `expected_sha256`.
- For `.csv` supply `authority_code`, `measure`, `value`, `source` and `year`.

Both Chronicle formats select local-authority fiscal-year sums of the
registered concepts. The feed already applies the publisher's scale.

`load_council_tax_dwelling_counts(path)` reads the dwelling counts in the
same three forms. It keeps each authority's count of all its dwellings (not
a band's) of the registered concepts, as a count summed over dwellings. A
`.csv` supplies `authority_code`, `measure`, `value`, `source` and `period`.

The pinned UK feed (`uk/chronicle_feed.json`) is built from Chronicle
`5eae9a7b`, the merge of PolicyEngine/chronicle#498. It descends from
PolicyEngine/chronicle#415's merge, and its UK bundle lists all four packages.
It also holds the nine dwelling counts for
every authority: England's for October 2023 to 2025, Wales's returns for
2023-24 to 2026-27, Scotland's chargeable dwellings for September 2023 to 2025
and its second and empty homes for September 2024 and 2025. None of these
record sets is vendored into the country package yet.

## Carrying a total to the bills' year

`uk_council_tax_year_carries(carry_facts, published, fiscal_year=...)` builds
the carries the check needs. A measure gets one when it has published rows
but none for the bills' year. The carry reads the published year nearest
the bills' year (the later one on a tie), or the year that
`published_years` names. Each authority the check compares the measure on
gets the factor

    band_d(t) * base(t) / (band_d(p) * base(p))

from the published year `p` to the bills' year `t`. Band D times the tax base
is what the councils set each year's tax to raise. Each year reads the tax
base its councils set that year's tax on, the same rule as the dwelling
counts. `UK_COUNCIL_TAX_CARRY_BASES` registers the bases:

| Measure | Band D | Tax base |
| --- | --- | --- |
| England, net collectable debit | MHCLG levels, Table 10 line 17: average Band D for the area of the billing authority | MHCLG levels, Table 10 line 4: council tax base after the council tax reduction scheme, for the year |
| Wales, net collectable debit | Band D composition: total for the billing authority area | CT1 line E1, total Band D equivalent dwellings, for the year |
| Scotland, income after CTR | CTAS: average Band D | CTAXBASE: Band D equivalents after CTR, September before the year |
| Scotland, CTR | CTAS: average Band D | CTAXBASE: Band D equivalents before less after CTR, September before the year |

Read the factors this way:

- **The carry follows rates and bases, not collection.** England's line 4
  and Wales's line E1 both come before the estimated collection rate, so a
  change in that rate does not move the factor. England's line 7, the base
  for tax-setting purposes, is line 4 times the collection rate plus
  contributions in lieu of class O exempt dwellings
  (PolicyEngine/chronicle#498). Scotland's income measure records receipts
  in the year, and the carry does not adjust their timing.
- **Wales crosses a basis.** CT1 deducts no council tax reduction, and the
  published debit is net of it, so the carry holds the reduction's share at
  its published-year level. The carry's reason says so. The notes of
  PolicyEngine/chronicle#494 found the Welsh debit at 0.881 of E1 times the
  average Band D in both 2024-25 and 2025-26.
- **Code changes.** The facts take the same `code_changes` as the check.
  MHCLG's levels table prints Barnsley and Sheffield under their 2025 codes,
  and the carry names the code the check compares. When a change merges two
  authorities, their yields add. Band D, a mean, does not.

`load_council_tax_carry_facts(path)` reads the Band D and tax base facts in
the loaders' three forms. A `.csv` supplies `authority_code`, `measure`,
`value`, `source` and `period`, the year the fact is stamped by. When two
record sets restate a figure, the loader keeps it once if the two agree to
one part in a million, and refuses it otherwise. Wales's 2026-27 Band D is
such a figure: the levels table keeps full precision, and the series prints
six decimals.

Refused, all at once: an authority missing a Band D or base it needs, a
yield that is not positive, a fact its basis cannot read (a Band D that is not
a mean in GBP, or a base that is not a count stamped as its basis says), and
a chosen published year that is not published or not needed. The pinned
feed holds every fact the bases read for bills of 2025-26 and 2026-27:
England's lines 17 and 4 for 2025-26 and 2026-27 (line 4 and the 2025-26
line 17 come from PolicyEngine/chronicle#498), Wales's Band D series to 2026-27 and CT1 lines for 2023-24 to 2026-27
(PolicyEngine/chronicle#494), and Scotland's Band D series to 2026-27 and
September counts to 2025.

## Wiring it into the dense build's reports

The following steps remain for build integration.

1. **Vendor the totals and the dwelling counts.** Add a resource to
   `uk/ledger_fact_vendor_selections.json` with one selection per concept in
   the two tables above and the carry bases, at
   `geography_level: local_authority`. Select
   `period_type: fiscal_year` for the totals and the Welsh counts and
   `month` for the English and Scottish counts, for the years listed above.
   Check the expected row counts against the source record sets and
   regenerate with `tools/vendor_uk_ledger_facts.py` against the pinned
   artifact.
2. **Keep it out of the solve.** Name the resource in
   `solve_scope.UK_POST_SOLVE_RESOURCES`, so a change to the totals does not
   re-key the solve. Run `test_uk_solve_scope.py` to verify this.
3. **Compute the evidence once, on the calibrated pool.** In
   `graph_terminal.py`, beside the high-value home evidence, use
   `published_totals_from_rows(vendored_rows(resource_name))` so the packaged
   reader checks the feed pin, and `dwelling_counts_from_rows` the same way.
   Run `with_council_tax_after_reduction`, then
   `uk_council_tax_collection_check` with the bills' fiscal year, the carries
   `uk_council_tax_year_carries` builds from `carry_facts_from_rows`, the
   dwelling counts and `count_source_households=True`. Put only the
   checked summary in `supporting["uk_council_tax_collection_evidence"]`; it
   stays in the run directory until workstream 10's pass.
4. **Register the gate.** Bind `council_tax_collection_gate` in
   `battery_bindings.UK_CHECK_BINDINGS`, under a check name that starts with
   `uk_` (artifact `uk_council_tax_collection_evidence`, no frame). Add a `uk/checks.json`
   entry with criticality `diagnostic` at the `.end` stage of the part whose
   step computes the evidence. The gate checks
   `maximum_flagged_share` and fails on unmatched authorities or missing
   registered measures unless `allow_unmatched` or
   `allow_uncompared_measures`, respectively, is set. An empty comparison
   or a comparison without any reportable match always fails.
5. **Fix the thresholds before the run.** Set the review and flag gaps and the
   flagged share, and pass `provisional=False`, before the first run whose
   reading counts.
6. **Read it on a line with #931's move.** The move is on main (#1538,
   merged 30 November 2026). The dense line's localise stage applies each
   household's own band and its assigned authority's Band D, and the national
   H5 now carries each household's authority as `la_code_oa`. What stays
   provisional: the thresholds (step 5), what each carry assumes (above), the
   timing of Scotland's income measure, and what the dwelling shares mean for
   D8.

CT-C (`tools/compare_uk_council_tax_liability.py`) separately measures what
the engine's council tax formula leaves out.

## Tests

`tests/engine_free/uk/test_uk_council_tax_collection_check.py` uses synthetic
totals and illustrative codes such as E06900001. It uses real codes to check
the default changes and rejection of aggregate geographies. Hypothesis checks
ratio invariance under common scaling, missing authorities, monotone flags,
nation sums and disclosure across groups of authorities. It also checks the
year rule, that a carry scales each total by its factor, that the dwelling
shares move no status or gate decision, and that the summary always stays in
the run directory. Fixed examples cover the review's Scotland case (2024-25
totals, 2026-27 bills) and a second homes authority. Unit tests cover the
measures, the dwelling counts, code changes, the gate and all three file
types for both loaders.

`tests/engine_free/uk/test_uk_council_tax_year_carries.py` tests the
carries on synthetic Band D and base facts. Hypothesis checks that each
factor is the change in Band D times the base, and that the check compares
each carried total at it. It also checks that carries chain through a
middle year and reverse, and that a factor moves with its own years' Band D
and base only, and that the builder carries only measures with no rows for
the bills' year, from the nearest year. Fixed examples cover the review's
case (2026-27
bills, Scotland published for 2024-25) with decoy counts, Barnsley's two
codes, a merger, restated figures, the refusals and the three file forms.
A feed-gated test carries every measure in the pinned feed to 2026-27.
