# The dense build's household land leaf (microcosm#1521)

`uk_runtime.household_land_leaf` puts the
[household land overlay](uk-household-land-overlay-1521.md) into the dense UK
build. It does steps 2, 3, 5 and 6 of the overlay's
[wiring list](uk-household-land-overlay-1521.md#wiring-it-into-the-dense-build);
step 1 is G8's key change and step 4 is policyengine-uk's.

## Where it runs

The node is `uk.full.household_land`. The dense build composes it after the
calibrated gates and before the export, wherever the population carries G8's
keyed point (`main_residence_value_slice_point`). The national line does not
compose it: its graph has no export-preparation node, and it exports from a
frame.

The node is no ancestor of `uk.full.gates.calibrated`. So a change to the
overlay, or to the stock cells' land side (`UK_POST_SOLVE_RESOURCES`), reruns
the leaf and the export and reuses the solve. No solve or target-compile
module reaches the leaf or the overlay through any chain of imports
(`test_no_solve_module_reaches_a_post_solve_leaf` in
`tests/engine_free/uk/test_uk_solve_scope.py`).

## What it refuses, before any node runs

When the graph is composed, the leaf refuses:

- a population without a column it reads: every column the overlay's
  `OverlayColumns` names, the seat (`constituency_code`) and the source
  household id;
- a band flag that is not boolean;
- blocks that `overlay_cells` refuses, at the block's cost level or at κ = 1.

The node binds both blocks' digests, and the kernel refuses blocks with other
digests.

## What it writes

- **The column.** The overlay's central value, as
  `household.main_residence_land_value`. The release keeps it as an allowed
  extra column (`terminal_gates.UK_ALLOWED_EXTRA_EXPORT_COLUMNS`) until
  policyengine-uk reads it (policyengine-uk#3099). A household the overlay
  does not cover (`outside_england_wales`) takes -1, apart from a covered
  zero. The -1 is policyengine-uk#3099's proposal, not a decision.
- **The sidecar.** Land at the rank, land at κ = 1, the source, the share and
  the rank bin, keyed by household id, in
  `uk.full.household_land.sidecar.json` in the build's run folder. It holds
  one row per household, as the dataset does. Neither the staged bundle nor
  the release assembler carries it, and no Orrery summary reads it.
- **The report.** `uk.full.household_land.report.json` counts households by
  source, households covered, households with land and households with land
  but no seat, in distinct source households (`receipt_counts`, floor 3,
  "3-9"). It holds no household's value, no minimum and no maximum. It also
  holds the seat comparison of step 5: owners' main-home land by 2024
  constituency against the stock table's owner-occupied land, by rank
  correlation and largest share ratio, over seats that 3 or more distinct
  source households carry, through the shared
  `microcosm.build.area_comparison`. The comparison reads shares, so the price
  basis of either side does not matter. Its thresholds
  (`SEAT_COMPARISON_THRESHOLDS`) are None until María sets them before the
  run, and it never blocks the build. The overlay summary's rank counts count
  rows, so the report leaves them out until they are counted in distinct
  source households.

## What it holds

The leaf holds no land rule, cap or key rule of its own. A change to the
overlay's central value or key changes the leaf's output and nothing in the
leaf.
