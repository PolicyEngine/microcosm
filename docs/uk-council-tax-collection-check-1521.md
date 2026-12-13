# Council tax by authority, checked against published totals (microcosm#1521)

Workstream 3 of microcosm#1521 prices each household's council tax at its own
band and its assigned authority's Band D (`council_tax_localise`,
microcosm#931), then compares the bills with each authority's published
totals. `uk_runtime.council_tax_collection_check` holds the comparison, a
loader for the published totals, and a report-only gate. It is a diagnostic:
it never feeds the weight solve, and this change wires it into no build.

## What it compares

The published totals are the per-authority record sets that
PolicyEngine/chronicle#415 registered. Each one has a basis, and a nation's
published measure is compared only with the modelled amount on the same basis.

| Nation | Published measure (Chronicle concept) | Record sets | Basis |
|---|---|---|---|
| England | MHCLG collection rates 2025-26, Table 6a, net collectable debit, QRC4 line 1 (`mhclg.council_tax.net_collectable_debit`) | `mhclg.ct_collection_by_authority_2025_26.table_6a.billing_authorities.fy2024`, `...fy2025` | after reduction |
| Wales | Welsh Government collection rates, Table 2, net collectable debit (`welshgov.council_tax.net_collectable_debit`) | `welshgov.ct_collection_2024_25.table_2.billing_authorities`, `welshgov.ct_collection_2025_26.table_2.billing_authorities` | after reduction |
| Scotland | SLGFS 2024-25, Table 2.8, council tax income after council tax reduction (`scotgov.council_tax.income_after_ctr`) | `scotgov.slgfs_2024_25.table_2_8.council_tax_income_after_ctr.councils` | after reduction |
| Scotland | SLGFS 2024-25, Table 2.11, reduction in liability (`scotgov.council_tax_reduction.reduction_in_liability`) | `scotgov.slgfs_2024_25.table_2_11.ctr_reduction_in_liability.councils` | reduction |

The bases are the bill before reduction, the bill after reduction, and the
reduction itself. A household's three modelled amounts are its `council_tax`,
its bill after reduction (`with_council_tax_after_reduction`:
`max(council_tax - council_tax_rebate, 0)`, the expression
`council_tax_localise` keeps the FRS bill by), and their difference.

- Wales's publisher note 3 states the net collectable debit net of the
  council tax reduction scheme.
- England's net collectable debit is read as net of council tax support, as
  the `england_council_tax_net` row of `uk/local_validation_levels.json`
  reads it.
- No nation publishes a per-authority bill before reduction in these record
  sets, so that basis is listed as not compared. England and Wales publish no
  per-authority reduction here either.
- MHCLG's Table 9a restates line 1 for 2025-26, and Chronicle does not port it
  again, so England's totals come from Table 6a. Table 9a's other lines are
  receipts and arrears, not liabilities, and are not compared.

## How it reports

For each compared nation and basis the check lists every authority that has
household rows or a published total. Each row carries the modelled total
(the weighted sum of its households' amounts), the published total, their
ratio, the fold gap `max(ratio, 1 / ratio) - 1` and a status:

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

Each nation's totals are computed from its household rows and its published
rows directly, so they equal the sums of its authorities only when no row is
lost on the way. Northern Ireland levies domestic rates, not council tax: its
rows are left out and the report says so.

**Missing codes and code changes.** A household row without an authority code
is refused, never dropped: a frame whose households carry no area cannot be
checked by authority. Chronicle's Table 6a package prints Barnsley and
Sheffield under E08000016 and E08000019, the April 2023 roster's codes, and
its Table 9a package under E08000038 and E08000039, the codes ONS gave them in
2025. `code_changes` maps a code to the code it is compared under, on both
sides. The default maps the 2025 codes to the roster's. Codes that merge are
summed, each row names the codes it merges, and the summary lists every
change applied. A table that prints both codes of one change for the same
measure and year is refused, since it would count one authority twice.

**Years.** In these record sets England and Wales have 2024-25 and 2025-26,
and Scotland 2024-25 only. `years` picks the year compared: one for all, one per nation, or none,
in which case a measure published for two years is refused. The summary
records each comparison's year.

**Disclosure.** When the household table carries `household_id` and
`source_household_id`, each authority's distinct source households are
counted by the receipts' rule, and authorities below `UK_DISCLOSURE_FLOOR`
(three) are marked `support_below_floor` and listed. The per-authority table
stays in the run directory, as the high-value home support table and CT-C's
cells do, until a disclosure check clears it. The summary carries nation
totals, counts and authority codes.

## The published totals

`load_published_council_tax_totals(path)` reads a local file and fetches
nothing:

- `.json`: a vendored Chronicle facts resource, as
  `tools/vendor_uk_ledger_facts.py` writes one;
- `.jsonl`: Chronicle consumer facts, one per line, such as the pinned feed's
  artifact or an extract of it, each normalised by `vendor_row`;
- `.csv`: the table the check reads, with columns `authority_code`,
  `measure`, `value`, `source` and `year`.

It keeps the local-authority rows of the registered concepts and leaves out
the nation and class rows. Each must be a fiscal-year sum in GBP; the feed's
values already carry their publisher's scale. `expected_sha256` checks the
file before it is read.

The pinned UK feed (`uk/chronicle_feed.json`) is built from Chronicle
`e4d46c93`, which descends from PolicyEngine/chronicle#415's merge and whose
UK bundle lists all four packages. The record sets are not yet vendored into
the country package.

## Wiring it into the dense build's reports

This change adds the module and its tests only. The steps below would make
the check part of a build's reports; each changes a committed resource or a
registration, so each is its own reviewed change.

1. **Vendor the totals.** Add a resource to
   `uk/ledger_fact_vendor_selections.json` with three selections, each at
   `period_type: fiscal_year` and `geography_level: local_authority`:
   MHCLG's `mhclg.council_tax.net_collectable_debit` for 2024 and 2025 (296
   authorities a year), the Welsh Government's
   `welshgov.council_tax.net_collectable_debit` for 2024 and 2025 (22 a year),
   and the Scottish Government's `scotgov.council_tax.income_after_ctr` and
   `scotgov.council_tax_reduction.reduction_in_liability` for 2024 (32 each).
   Regenerate with `tools/vendor_uk_ledger_facts.py` against the pinned
   artifact, and carry each source's licence block as the other vendored
   resources do.
2. **Keep it out of the solve.** Name the resource in
   `solve_scope.UK_POST_SOLVE_RESOURCES`, so a change to the totals does not
   re-key the solve; `test_uk_solve_scope.py` checks that no solve module
   reads it.
3. **Compute the evidence once, on the calibrated pool.** In
   `graph_terminal.py`, beside the high-value home evidence, read the
   resource through `vendored_rows` (which refuses a copy taken from another
   feed), run `with_council_tax_after_reduction` and
   `uk_council_tax_collection_check` with the bills' fiscal year, put the
   summary in `supporting["uk_council_tax_collection_evidence"]`, and write the
   per-authority table as a candidate artifact that stays in the run
   directory.
4. **Register the gate.** Bind `council_tax_collection_gate` in
   `battery_bindings.UK_GATE_REGISTRY` (artifact
   `uk_council_tax_collection_evidence`, parameters `maximum_flagged_share`
   and `allow_unmatched`, no frame), and add a `gates.json` row at phase
   `terminal` with criticality `diagnostic`, so it reports and never blocks.
5. **Fix the thresholds before the run.** Set the review and flag gaps and the
   flagged share, and pass `provisional=False`, before the first run whose
   reading counts.
6. **Read it after #931's move.** Until the move lands, today's dense line
   redraws owners' bands and does not rescale the bill to the assigned
   authority, so a reading there is provisional. The national line carries no
   area yet, and the check refuses rows without an authority code.

CT-C (`tools/compare_uk_council_tax_liability.py`) is the companion: it sizes
what the engine's council tax formula leaves out, while this check compares
the build's bills with what authorities collect.

## Tests

`tests/engine_free/uk/test_uk_council_tax_collection_check.py` uses synthetic
authorities in unassigned code blocks (E99000001 and so on) and synthetic
totals, except where a test needs the real Barnsley and Sheffield codes of the
default code changes. Hypothesis checks that:

- ratios do not change when weights and published totals are scaled together
  (exactly for powers of two, to rounding for any factor);
- every authority with household rows or a published total is listed, with
  the ones missing from either side under `published_only` or
  `modelled_only`;
- raising either threshold never flags more authorities or raises a status;
- each nation's totals equal the sums of its authorities and its households'
  weighted bills.

Unit tests cover the like-for-like pairing, the refusals, code changes, year
choice, the support floor, the gate and the three loader forms.
