# The dense build's household land leaf (microcosm#1521)

`uk_runtime.household_land_leaf` puts the
[household land overlay](uk-household-land-overlay-1521.md) into the dense UK
build. It does steps 2, 3, 5 and 6 of the overlay's
[wiring list](uk-household-land-overlay-1521.md#wiring-it-into-the-dense-build);
step 1 is G8's key change and step 4 is policyengine-uk's.

## Where it runs

The node is `uk.full.household_land`. The dense build composes it after the
calibrated gates and before the export, on a population that carries G8's
keyed point (`main_residence_value_slice_point`, which the WAS stage writes).
The national line does not compose it: its graph has no export-preparation
node, and it exports from a frame.

A population without the keyed point has no main-home land to look up. Its
export would carry no land columns and still pass every gate, because the
columns are allowed extra ones. So the dense line refuses such a population
when the graph is composed, before any node runs (María's ruling of
16 December 2026). Only a request with `--allow-no-household-land` builds it
without the leaf, and the request's bindings then record
`allow_no_household_land`. The national role refuses the flag. The test
stand-ins, whose spines have no WAS stage, pass it. A population with the
keyed point composes the leaf either way.

`test_the_packaged_dense_line_composes_the_leaves_that_read_the_home` (in
`tests/engine_free/uk/test_uk_full_build_preparation.py`) prepares the dense
line on the packaged spine and fails if the leaf is not in its graph, so a
spine change that drops the keyed point fails CI before it reaches a build.
In a dense build's sign-off, `uk.full.household_land.report.json` in the run
directory shows that the leaf ran.

The node is no ancestor of `uk.full.gates.calibrated`. So a change to the
overlay, or to the stock cells' land side (`UK_POST_SOLVE_RESOURCES`), reruns
the leaf and the export and reuses the solve. No solve or target-compile
module reaches the leaf or the overlay through any chain of imports
(`test_no_solve_module_reaches_a_post_solve_leaf` in
`tests/engine_free/uk/test_uk_solve_scope.py`).

## What it refuses, before any node runs

When the graph is composed, the leaf refuses:

- a population without a column it needs: every column the overlay's
  `OverlayColumns` names but the clone index, the seat (`constituency_code`)
  and the source household id. A one-clone spine has no clone index, and the
  overlay then counts every row as clone 0's, so the leaf reads it only where
  the population carries it (`OPTIONAL_OVERLAY_FIELDS`). A test holds this
  split to the overlay's own: the overlay runs without each optional column
  and refuses without any other;
- a band flag that is not boolean;
- blocks that `overlay_cells` refuses, at the block's cost level or at κ = 1.

The node binds both blocks' digests, and the kernel refuses blocks with other
digests.

## What it writes

- **The columns.** The overlay's central value, as
  `household.main_residence_land_value`, and a boolean,
  `household.main_residence_land_value_supplied`. A household the overlay
  does not cover (`outside_england_wales`) takes 0, and its flag is False.
  Every covered household's flag is True, so a covered zero (a renter, or an
  owner with no home value) stays apart from a household with no value
  (María's ruling of 16 December 2026, on Vahid's review). A sum of the land
  column is then the covered households' land, and an uprating keeps a zero
  at zero. The release keeps both as allowed extra columns
  (`terminal_gates.UK_ALLOWED_EXTRA_EXPORT_COLUMNS`) until policyengine-uk
  reads them (policyengine-uk#3099).
- **The sidecar.** Land at the share (the overlay's
  `main_residence_land_value_at_share`), land at the rank, land at κ = 1, the
  source, the share and the rank bin, keyed by household id, in
  `uk.full.household_land.sidecar.json` in the build's run directory. Neither
  the staged bundle nor the release assembler carries it, and no Orrery
  summary reads it. **Disclosure.** Keep the sidecar in the run directory: it
  holds one row per household, as the dataset does. That is the rule
  microcosm#2116 states for its per-authority table.
- **The report.** `uk.full.household_land.report.json` carries the overlay's
  summary whole (`overlay_summary`): households by land source, households
  the cap binds on and the share of land the cap removes, and the rank
  counts. Its own counts are households covered, households with land and
  households with land but no seat. Every count is of distinct source
  households among geographic clone 0's rows (`counted_among: clone_0`),
  through `receipt_counts` (floor 3, "3-9"), so a count does not grow with
  the clone count. The report holds no household's value, no minimum and no
  maximum.
- **The readings** (the second review of microcosm#2115), in the report
  under `readings`, report-only. `cap` reads the overlay at the cap shares
  0.8, 0.9 and 1.0 (`CAP_SWEEP_SHARES`). At each it gives the households the
  cap binds on and the share of land it removes, as the overlay's summary
  gives them at that share, and the weighted share of the removed land in
  council tax bands A and B (`LOW_BANDS`). That part tells whether the stock
  table or the cap sets a cheap home's land. `fallback` gives, among the
  owners the overlay gives land, the weighted share of their land and of
  them on rows read at their region's share. A share split in two is "<3"
  where one or two distinct source households carry either side
  (`receipt_counts.split_share`), since the other side's share is its
  complement. Both readings count among clone 0's rows, as the summary
  does. The cap reading reads the overlay's land before the cap
  (`main_residence_land_value_before_cap`), which neither the sidecar nor
  the release carries.
- **The seat comparison** (step 5), in the report: owners' main-home land by
  2024 constituency against the stock table's owner-occupied land, by rank
  correlation and largest share ratio, through the shared
  `microcosm.build.area_comparison`. It reads the seats that 3 or more
  distinct source households carry, counted over every row in the seat, as
  the seat's total sums them. Its thresholds (`SEAT_COMPARISON_THRESHOLDS`)
  are None until María sets them before the run, and it never blocks the
  build.

  Both sides are at the value block's prices (`price_basis` in the report).
  `was_wealth` divides each England and Wales owner's knot value by the
  region's factor, and `regional_property_uprating` multiplies it back, so the
  home value the leaf reads is the knot it was read off (microcosm#931).
  `high_value_home_support` reads a moved copy's value again in the same way.
  An owner read at a cell takes the stock table's land per home, and the cap
  and a region's land share scale a home value at the same prices. So no
  regional price factor stands between the two sides. If a later stage let
  home values move off their knots, the comparison would have to divide that
  factor out first.

## What it holds

The leaf holds no land rule, cap or key rule of its own. A change to the
overlay's central value or key changes the leaf's output and nothing in the
leaf.
