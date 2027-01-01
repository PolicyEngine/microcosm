# US target nesting across geography levels

A target for a small area must agree with the target of the area that
contains it. This page says how the US build makes the rows of a lower
geography level from a control at a higher level, and where each choice is
declared. The tracking issue is microcosm#1760. Since the feed re-pin to
Chronicle 13294b93 (30 Nov 2026) the ruled changes of the targets apply.

## What is decided, and what the code applies

- **Ruled, 27 Nov 2026.** The Historic Table 2 state row is the state parent
  of a district row on every surface, and a parent that it does not contain
  is not removed. The nine decisions of
  [US target nesting rule: design and rulings](us-target-nesting-rule-design.md)
  are accepted. The declaration is one general model in the shared operator,
  with no construct for one country only.
- **In the code.** The US nests its rows on that model: one operator, one
  declaration in the UK's key names, one set of metadata keys, one receipt
  format. Since the feed re-pin, the ruled target changes too: the Historic
  Table 2 state row is the parent of every district row, on `state_cd` and on
  `full`; the operator's own rule divides every control; row 4 is retired.
  Decision 2 is in the code too: the state rows of twenty-five SOI
  quantities take the level of the newer national row (see "National to state" below).
  Since the follow-up PR to microcosm#1791, the compile reconciles the SOI
  country, state and district rows in one call of the operator, before any
  mode selects its targets, so national `full` binds no district row raw
  (see "One call over the SOI levels" below). Rows 1 to 3 of the issue run
  in that call too: capital gains and taxable interest are four more pairs
  of the national-to-state pass, and the state AGI bands are a partition of
  their state row (see "Rows 1 to 3 in the one call" below). A county run
  passes the county facts to the compile, and the same call then makes the
  county SOI rows and the ACS households rows (see "The county tier in the
  one call" below). Decision 4 is in the code too: a run that passes the
  PUMA ladder gets its population rows from the same call. Each state's row
  is the sum of its Census PEP age rows of the newest estimate that the
  compile holds. Each district's row is the sum of its ACS 2024 age bands
  as they nest in its state's age groups (the ruling of 15 December 2026 on
  microcosm#2036), and the ladder gives only the shares of a state's
  counties (see "The population tier in the one call" below).
- **Not in the code yet.** Decision 7. See "Not done yet" below.

## One operator, one declaration

The US uses the cross-grain operator that the UK uses,
`microcosm.build.cross_grain`. The operator groups the rows of one quantity,
finds the control of each lower leg, divides the control among the leg's rows,
checks that the rows sum to the control, and writes a receipt. It changes
target values only, never loss weights.

| Part | Where | What it holds |
|---|---|---|
| The operator | `microcosm.build.cross_grain` | Grouping, the control of each leg, bridges and bridge selectors, the bound of a bridge, the members of a leg, the division, the sum check, the receipt, and the metadata keys of a reconciled row. Shared with the UK |
| The row-level pass | `microcosm.build.cross_grain_controls` | `reconcile_rows` runs the operator on target rows, then the declared partitions on its result, and says what it did with each row. It refuses three shapes for which that answer would be wrong: a row under two controls, a leg id that holds `+`, and a partition member under a second control or a partition under a member. `sum_of_lower_rows` and `scaled_control` are the arithmetic of a derived control. No country in it |
| The US declaration | `us/cross_grain_declarations.json` | The US choices, under the key names of `uk/cross_grain_declarations.json` |
| The reader | `us_runtime/cross_grain_declarations.py` | Typed views of the declaration, and the coverage check |
| The US adapter | `us_runtime/target_nesting.py` | Which specs or facts are the rows of each pass, the checks that are US rules, and the specs made from the operator's answer |

The US levels are the feed's own geography levels: `country`, `state`,
`congressional_district`, `county`. Districts and counties both divide a
state. They do not nest in each other, and only `country` and `state` hold
controls.

## The model

The model has six things, and each one is general: no construct is for one
country only. The shared operator runs the first five. The sixth, the pairs
that are not reconciled, scales nothing: the invariant check at the end of
the compile reads it to tie a row to the level above it, and so does the
coverage check (a test and a receipt).

| Thing | What it is | In the US declaration |
|---|---|---|
| Measurement | Two targets with the same measurement at two levels are one quantity. Nothing else is declared | `same_measurement`: the Historic Table 2 state rows under the US row of their own file (`historic_table_2_states_under_their_us_row`); the invariant check reads it, and no pass scales by it. Its old entry, the ladder population of a state and of its counties, became the county population bridge (decision 4) |
| Bridge | Two targets with different measurements that measure one quantity. A bridge names its sides by id, or by a selector that makes one bridge for each pair of targets | `bridge_selectors`: Historic Table 2 state rows over district-file rows; state SOI rows over county-file rows; the Census PEP state totals over the districts' sums of their nested ACS age bands (microcosm#2036), and over the ladder's county populations |
| Derived control | A control that no source publishes as one row. Two kinds: the `sum` of the lower rows, and `scaled`, a value times the lower rows' share of their own source's total | `derived_controls`: a state's households are the sum of its county estimates (`sum_of_lower_rows`); the national level of the state rows of twenty-six SOI quantities (`scaled`): two of them through a concept bridge, two through a universe bridge, and two of one concept that Chronicle names with two ids (`concept_bridge: false`, fix 3) |
| Bound | The limits on the factor of a bridge, around one or around the median factor across the legs, and the action out of bound: `refuse` the pass or `unbind` the leg | The two SOI selectors: +0.25 and -0.20 around the median, `unbind`. The county population selector and the district age bands: the same shift around one, `refuse`. The district population selector: the closure tolerance (1e-9) around one, `refuse` (microcosm#2036) |
| Members | The members that each leg must hold. A member can stand for two geographies | `members`: the districts of the current plan; the counties of the ACS households table of the county facts, with one combined cell |
| Not reconciled | A pair of levels that is not scaled, with a reason | `relations` (eleven `subset` pairs) and `local_routes` (three families with rows that have no higher control) |

`bridges` (by id) is empty in the US file. The two entries in `partitions`
divide all-returns rows by AGI. Historic Table 2 divides each state's row
and the optional Table 1.1 classes divide the national row.

### What the bound of a bridge does

The district bridge and the county bridge declare the same bound.

The factor of a leg is its control over the sum of its rows. A factor mixes a
part that every state shares (coverage, aging) with a part of one state. The
median across states takes the shared part out. A state whose factor is more
than 1.25 times the median, or less than 0.8 times it, is one where the two
publications disagree about that state. The operator unbinds that leg: its
district or county rows leave the surface, the receipt names the leg, and its
state row stays. On the pinned inputs that is five district legs and no
county leg.

## The passes

Every build runs the national-to-state pass (see "National to state" below),
the state AGI partition and the district pass in one call of the operator.
With `--national-agi-class-targets`, the same call also partitions national
return counts and AGI by income class. Each state keeps its own class shares.
Table 1.1 includes Puerto Rico and other areas, so the compiler does not
scale the sum of the states in a class to its national total. Two county
passes join the same call when a county run passes the county facts: the
county SOI pass and the ACS households pass. The population passes join it
when a run passes the PUMA ladder: the district population pass, and the
county population pass when the run passes county populations too.

| Row of the issue | Declared pass | Function | The control | The rows |
|---|---|---|---|---|
| 1, 2 | `newer_national_soi_control_vs_historic_table_2_states` (four of its pairs) | `target_nesting.nest_soi_levels`, in the compile | The Publication 1304 row: Table 1.4 (capital gains, and taxable interest since the re-pin to Chronicle `00151520`; Table 4.3 before it) | The Historic Table 2 state rows of the quantity, and its US rows other than the total |
| 3 | `historic_table_2_state_agi_bands` (a partition) | `target_nesting.nest_soi_levels`, in the compile | The state's all-returns row, after it took its national control | The state's Historic Table 2 AGI bands of one vintage. The bands from $100k up bind; the others are in the denominator only |
| Optional | `pub_1304_national_agi_classes` (a partition) | `target_nesting.nest_soi_levels`, with `--national-agi-class-targets` | The national Table 1.1 all-returns row for each measure | Eight classes from $100k up for returns and AGI. All classes of the same complete tax year enter the denominator |
| 5 | `historic_table_2_state_vs_district_file` | `target_nesting.nest_soi_levels`, in the compile | The Historic Table 2 state row | District-file rows of the state |
| 6 | `state_soi_vs_county_file` | `target_nesting.nest_soi_levels`, in the compile, when a run passes the county facts | The broad state SOI row that exists, after it took its national control | County facts of the state. One declared combined cell covers a county with no IRS row |
| 7 | `acs_households_state_is_the_county_sum` | `target_nesting.nest_soi_levels`, in the compile, when a run passes the county facts | The sum of the county estimates. It is a new state target | The county estimates |
| 8 | `pep_state_total_vs_acs_districts`, `pep_state_total_vs_ladder_counties` | `target_nesting.nest_soi_levels`, in the compile, when a run passes the ladder | The sum of the state's Census PEP age rows of the newest estimate in the compile (Vintage 2025 in a local run). It is a new state target | Each district's sum of its nested ACS age bands (microcosm#2036); the ladder's county overlaps, summed by county |

The county population function of the tool keeps its name and signature. It
now gives the compile the ladder's own county counts and runs no pass. Each
pass calls one function, `run_pass`, which builds the rule from the
declaration and runs the row-level pass.

Every pass divides a control by the operator's own rule, and every pass
runs in one call, in the compile before aging.

### What the operator checks

- **Members.** A leg must hold each of its declared members one time: the
  districts of the current plan, or the counties of the ACS households table
  of the county facts (less a county that a combined cell covers). A member that is absent, a row of another
  area, and a member that two rows hold are refused. A declared leg with no
  row is refused in the same way.
- **The bound** of a bridge, as above. A band of 2.0 or more cannot be
  declared: the highest shift of a bound is below one.
- **Arithmetic.** A total that is not finite, a lower sum below `1e-9` of the
  control, a control and rows of opposite sign, and rows that do not sum to
  the control within `1e-9` are refused.

### What the adapter checks

These are US rules, with US texts.

- **District SOI.**
  - The registers of unparented and excluded district measures
    (`registers` in the declaration).
  - A state with one district on the source plan has no district rows,
    whichever file gives them: there a district row copies a state row.
  - A district row is of the district file, outside those states, and a
    compile with district rows has a crosswalk, which names the districts of
    each state. Otherwise the compile refuses.
  - The rows of a block and their parent must materialize in the same way.
  - A concept takes its state parent from one source in every state. A
    concept that Historic Table 2 lacks in every state keeps the district
    file's own state row as its parent; none does on the pinned feed.
  - The selector pairs a Historic Table 2 row with district rows on the
    fields of the concept identity (`pair_on`). Where the two files name one
    IRS column differently, `paired_values` maps the Historic Table 2 id to
    the district file's: the QBI deduction (`qbi_amount` and `qbi_claims`).
  - A district-file target that the selector pairs with no Historic Table 2
    target, and that no state row of its own measurement controls, is
    refused.
  - The surface is checked again after the pass: each district block must add
    up to a bound state parent (`closure_rtol`).
- **Population.** Every state's total is of the newest Census PEP estimate
  that the compile holds, of those that `PEP_STATE_AGE_ESTIMATES` declares
  by record set, and an age row of another record set is refused. The age
  rows of a state of that estimate cover every age once,
  from zero with no upper bound, in one period: the period that the county
  bridge declares for the state rows (`year_relation`). A compile with the
  ladder compiles the district age bands (`district_age_band_targets`), and
  no district row falls back on the ladder: the bands are of the S0101
  record set, nested in their state's groups, of the state rows' period,
  finite and not negative, and a district's bands cover every age once; the
  districts with bands are the districts of the current plan. The ladder's
  districts are the districts of the current plan too, and its states are
  the states of the age rows. With the county facts, its counties are the
  counties of the ACS households table (see "County households"). A compile
  with the ladder has a crosswalk. A state code with no Census name is
  refused. The operator refuses a state with no positive lower total and a
  factor outside the declared shift. The surface is checked again at the
  end of the compile: each block must add up to its state row
  (`closure_rtol`).
- **County SOI.** Each fact is an all-return fact of a tax year, finite and
  not negative, with the unit of its parent. Return count and adjusted gross
  income need a state parent in every state. A block needs a positive sum.
  A combined cell joins two counties of one state. A county that no row
  covers is refused, unless its leg is unbound and the receipt names it.
  The surface is checked again at the end of the compile: each county block
  must add up to a bound state parent (`closure_rtol`).
- **County households.** The counties are those of the ACS households table
  (B11001_001E) of the county facts. Each state needs a Census name and a
  positive sum. The rows are counts at the build period, so the compile
  needs that period. The compile refuses a run whose ladder counties are
  not these counties, with the text of the code before ("Incomplete ACS
  county inventory for B11001_001E"). The local tool made that check before
  the engine pass; since decision 4 the population tier makes it at target
  compile.

### One target for each calibration cell

The compile ends with a shared rule, for any country and any level
(`microcosm.build.ledger_cells`). A cell is one quantity at one geography for
one target period: the concept, unit, entity, aggregation and period type of
the fact, its universe, each filter that restricts it, the geography level
and id, and the target's entity and period. The source is not part of a
cell. Two publishers of one quantity, one district file read on two plans or
at two tax years, and a row that the crosswalk makes from a state total beside
a row of another source can all bind one cell. The rule gives each cell one
target:

- **Two values refuse.** The calibration would take two levels for one
  quantity and could meet neither.
- **One value is one target.** A pass that divides a parent among its
  members needs each member one time, and a cell bound twice weighs one
  quantity twice in the loss. The target that stays is one that the solve
  filters of the declared target sets keep: `national_state` drops a row of
  the district file, so a Historic Table 2 row stays before an equal row of
  the district file. Among the rest, the
  target of the smallest fact id stays, so feed order does not choose. Its
  metadata `ledger_cell_also_given_by` names the other facts; the
  concept-budget key of the target-loss weights leaves that key out, since it
  is provenance, and the US spec bundle lists it with the other keys that
  the concept key leaves out (`us/spec/calibration.yaml`).

Two spellings of one population are one cell. A filter whose value restricts
nothing (`all`, or empty) is not part of a cell: a fact that states
`income_range=all` and a fact that leaves the dimension out are one cell, as
the US compile reads them. A universe of a domain alone is that domain,
whether or not the fact also carries the publisher's universe key; a
universe with constraint rows is its key. The rule reads only the metadata
that the shared Ledger compile writes. It runs on the compiled registry,
after every pass, so it sees what the calibration reads.

The steps before the rule compare facts in the same way, through one shared
function (`restricting` of `microcosm.build.ledger_cells`). If one step
compared the dimensions as written, it would split a quantity that the next
step joins, and a part of the quantity would drop:

- **The district crosswalk** adds the rows of a quantity that it sends to
  one current district, whichever way each source row writes the dimension.
- **The latest-vintage selection** replaces the older year of a file with
  its newer year, whichever way each year writes the dimension. The period
  is the only thing that it chooses by. Facts of one target shape at its
  latest period that give different values refuse the compile
  (`ConflictingLatestFactsError`); facts that give one value are one fact,
  the one of the smallest id. Before, the selection kept the first such fact
  in feed order. The pinned feed has no such facts.
- **The fill of one-seat states** matches a state total to the district rows
  of its quantity.

Those steps read rows before a target exists, and the same rule holds for
their rows, through one shared function (`one_row_per_cell` of
`microcosm.build.ledger_cells`). A step that adds rows, or that keeps one of
them, says which rows are one row for it: one quantity at one source place
and period, from one source. Rows that give one value are copies of one row.
They count one time, and the row of the smallest fact id stands for them.
Rows that give different values refuse the compile
(`LedgerRowConflictError`). The result is the same with and without a
crosswalk, and with and without a published total of the file:

- **The district crosswalk** reads the rows of one quantity at one source
  district as one row before it adds them, and the translated fact names the
  copies in its lineage. Before, it added each of them: a copy of a row
  under a second fact id gave its current districts two times the value, and
  a file with a published total takes no check of its district rows that
  could see it.
- **The latest-vintage selection** held to the rule already
  (`ConflictingLatestFactsError` is a `LedgerRowConflictError`).
- **A sum of a district file's rows** reads the rows of one district as one
  row. Before, it refused a district with two rows, also when they gave one
  value.

On the pinned feed the rule finds no cell of two values. Table 1.2 gives the
TY2023 national return count and adjusted gross income with the values of
Table 1.1, so the Table 1.1 targets stay and the Table 1.2 copies stop
binding: the compile has 28,099 targets, and `national_state` 6,197.

A limit: when two district files give the districts of one state, their
targets carry two share totals and two uprating factors, so the group check
of the ACS local loss refuses that state. It refuses; it does not bind a
wrong value. A pinned feed has one district file.

## What changed at the feed re-pin

The feed re-pin to Chronicle 13294b93 (30 Nov 2026, after
PolicyEngine/chronicle#451) brought the ruled target changes. The district
file there has no state or US row of its own, and Historic Table 2 carries
every concept that the district file's bound rows measure.

- **The allocators went.** Until the re-pin each pass named an allocator
  that kept the values of the code before bit for bit
  (`CrossGrainRule.allocator`, and three allocators in
  `cross_grain_controls`). The operator's own rule,
  `row x control / numpy sum of the rows`, now divides every control, as in
  the UK. District and county values moved in the last bits. No reader needs
  rows that sum to their control exactly: every closure check has a
  tolerance.
- **The level bridges went.** Six concepts (charitable contributions, the
  interest paid deduction, the QBI deduction; amount and returns) had their
  parent in the district file's own state row, lifted by a sibling concept's
  ratio of the two files. Historic Table 2 holds their state rows now. The
  QBI deduction pairs through `paired_values`. The district file's mortgage
  interest has a new id (`mortgage_interest_paid_*`, column A19300) that binds
  no variable, so its district rows are deferred (below).
- **`full` nests its district rows** in the Historic Table 2 state row, with
  the rule of `state_cd`. The two modes now give the same SOI rows; they
  differ in the hold-out draw only. Since the one call below, the compile
  nests them for every mode, the national modes included.
- **District capital gains** keep their share of the district file's US
  total times the Table 1.4 control (row 1). A district row divides within its
  own file only: by the file's own US row, or, when the file has none (as on
  the pinned feed), by the sum of the file's own district rows. One file's
  total is never the denominator of another file's rows. Where two sources
  give one district two values (two district files of one quantity, or a
  file's row beside a row that the crosswalk made from another source's state
  total), the shared rule of one target for each calibration cell refuses the
  compile ([above](#one-target-for-each-calibration-cell)). In a one-seat
  state the state and its district are one area. The crosswalk fills the seat
  for each source that gives no district row there, so one source's rows do
  not hide another source's gap. A state total never fills the seat where its
  own file gives the seat's row: that would be a second copy of the file's
  row. The state rows stay and bind at their own level. One file at
  two tax years is one source: selection keeps its latest year. The rows of
  one district are one row
  ([above](#one-target-for-each-calibration-cell)): copies count one time,
  and two values refuse the compile. A sum must hold each district of the
  plan, or the compile refuses. When
  the compile translates the district facts onto the current plan, the check
  runs on both plans. Before the crosswalk, the rows hold each source district
  of the crosswalk, the state-total proxies included, as the lineage
  of each translated row records them. After it, they hold each district of
  the current plan. The crosswalk adds the source rows of one current
  district into one row, so a missing source row whose current
  districts also take other source districts cannot be seen after it. The
  nesting then divides the Historic Table 2 state row among the district rows.
  The one call of the follow-up PR replaced this rule (see "One call over
  the SOI levels" below): a district row of capital gains nests in its
  Historic Table 2 state row, as every district row does, and no row divides
  by a file's own total. The check that a file's sum holds each source
  district one time went with that division. The members check of the
  district pass still holds each current district one time, but a source
  row that a file gives twice is added into its district by the crosswalk
  before a check sees it, for every district measure. That is an open item.
- **Row 4 is retired.** It scaled the district rows to the district file's
  own state row, which is gone. Its completeness check is the members check
  of the district pass.
- **The defective-column register went** from the declaration. The district
  file reads SALT and the premium tax credit from the right IRS columns at
  13294b93. Their district rows would be new targets, so the compile defers
  them (`deferred_district_measures` in `us/fiscal_target_registers.json`),
  with the other district measures that are new in the file; microcosm#1731
  binds new district families. Since microcosm#1731 the district rows of
  SALT compile and nest, with those of wages, taxable income, the child tax
  credit and real estate taxes. The premium tax credit's stay deferred: the
  CMS ACA rows supersede its state rows, so they have no parent.
- **What stayed in the compile** was declared under `compile_rules`: rows 1
  and 2 (capital gains, taxable interest: each row multiplied by one factor,
  `control / published national total`) and row 3 (state AGI bands, a
  partition inside one area). The follow-up PR to microcosm#1791 runs the
  three in the one call, and `compile_rules` is gone (see "Rows 1 to 3 in
  the one call" below). The known gaps (`known_gaps`) are the state age
  rows against state totals (microcosm#1528, #1526, #1531) and, since the
  invariant check, the state rows of the earned income credit by number of
  qualifying children (see "The invariant check at the end of the compile").

## One call over the SOI levels

Ruled on 4 December 2026 for the follow-up PR to microcosm#1791: the compile
reconciles every level once, and a mode only selects which targets bind. The
compile reconciles the IRS SOI rows of the country, state and district
levels in one call of the operator (`target_nesting.nest_soi_levels`, which
`fiscal_targets._nest_soi_levels` runs), before aging and before any mode
selects its targets. The operator runs the tiers top down, so a state row
takes its national control before it controls its districts.

- **Country to state.** Thirty-two pairs: the twenty-five of "National to
  state" below, rows 1 and 2 (see "Rows 1 to 3 in the one call" below), the
  two of the earned income credit (see "The earned income credit under
  Table 2.5 (fix 3)" below), and the returns with itemized deductions (see
  "Returns with itemized deductions under Table 2.1" below).
- **State to AGI bands.** The AGI bands of a state divide its all-returns
  row, as the tiers leave it (row 3).
- **State to district.** Each district row of the district file takes its
  share of its state's district rows times its Historic Table 2 state row.
  A state whose factor is outside the bridge's bound is unbound: its
  district rows leave, the state row stays, and the receipt names the leg.
- **Missing legs.** A state with no row of a pair's quantity, and a state
  row with no district rows (a state that a register keeps off, or that the
  district file does not give), are licensed empty legs of the operator.
- **Periods.** A district row holds a share of its state row's value, so it
  takes the state row's period keys and its own factor as
  `uprating_factor`, and it ages by the state row's aging factor
  (`target_nesting.children_take_parent_periods`). A district row whose
  period is not its state row's data year is refused.
- **What went.** A district row of a pair no longer takes the pair's factor
  beside its state row (the follower rule). Row 1 no longer divides the
  district rows of capital gains by their file's own total. The local
  tool's `state_cd_district_shares` rule is gone: the local modes select the
  compile's nested rows and read its district receipt.

The compile records the operator's receipt (`irs_soi_levels`) and one
receipt for each tier and partition
(`newer_national_soi_control_vs_historic_table_2_states`,
`historic_table_2_state_vs_district_file`, `historic_table_2_state_agi_bands`
and, when present, `pub_1304_national_agi_classes`) where a stage keeps the nesting
receipts. At its end, it checks again that each district block adds up to
its state row, after the passes that run later (the restamps and aging).

On the feed of tax year 2022 the compile held 27,653 targets (28,095 before)
and `national_state` 6,347 (6,295 before). National `full` bound the 21,306
district rows of local `state_cd`, so 494 of the district file's 21,800 rows
left it: 450 in the eight states that are at-large on the source plan (nine
seats for each of 50 measures), which copied their state rows, and 44 rows
of states whose factor was outside the band (charitable amount 10, ordinary
dividends 2, qualified dividends 2, rental and royalty income 26, tax-exempt
interest 4). When the one call came, the 20,879 district rows of the other
49 measures had the values of the local rule before, to a relative
difference of 7.0e-16 at most, and the aging factor of their state row.
Their metadata moved: `cross_grain_value_before` and `cross_grain_factor`
are read before aging and before any pair's factor, the 854
taxable-interest district rows take their state row's rebase and period
keys, and the keys of the retired rules left
(`soi_share_total_source_record_id`, and the two concept keys of the
capital-gains rows). So the versions of local `full` and `state_cd` moved.

Since the move of the SOI rows to tax year 2023 (8 December 2026,
[the re-pin page](us-chronicle-feed-repin.md)) the compile held 27,436
targets and `national_state` 6,449; since the merge of microcosm#1905, which
replaces the 104 SOI premium tax credit rows with 53 CMS Marketplace rows,
27,385 and 6,398; since fix 3 (below), 27,349 and 6,362; since one
national row holds each column (below), 27,340 and 6,353; and since ten
district measures left the deferred register (microcosm#1731), 31,630 and
6,353; on the district feed, with the district file's AGI classes from
$100,000 up (microcosm#1731), 34,204 and 6,353; and with the returns with
itemized deductions (microcosm#1731), 34,685 and 6,405; and with the SNAP
persons rows of microcosm#1850 (see "The invariant check at the end of
the compile"), 34,737 and 6,457; and since the re-pin to Chronicle
`b3e7b412` (microcosm#2147), with the tax-exempt interest pair and the age 0
population row, 34,738 and 6,458; with the 87 national rows of 23 December
2026 ([US target sets](us-target-sets.md)), 34,825 and 6,545; and since
policyengine-us 2.239.23, without Oregon's CHIP enrollment row, 34,824 and
6,544. The district file
of tax year 2023 is on the 118th Congress's plan,
and the compile binds 60 of its measures (no EITC amount; 49 before
microcosm#1731, and 59 before the returns with itemized deductions).
National `full` binds 25,706 district rows, so 454 of the file's 26,160
rows leave it: 420 in the seven states that are at large on that plan (one
seat for each measure; Montana has two districts there, and they nest), and
34 rows of states whose factor is outside the band (the capital-gains amount
of Arkansas and Iowa 8, New York's rental and royalty income 26). Before
the returns with itemized deductions it bound 25,277, and 447 of 25,724
left (413 at large); before microcosm#1731 it bound 20,987, and 377 of
21,364 left (343 at large). The file's AGI classes from $100,000 up add
2,574 district rows of their 2,616: the 42 rows of the at-large states leave
with the others, so the district receipt counts 462 at-large rows (28,280
district rows in all; 455 and 27,851 before the returns with itemized
deductions).

**The matrix rows of the district rows.** The local tool does not
materialize a district row that names one parent. After the engine pass,
such a row's matrix row is its state parent's stored row, restricted to the
district's households, as for a county SOI row
(`cd_surface.split_district_rows`, on the shared
`target_matrix.split_parent_rows`). The compile refuses a block whose parent
materializes differently from its district rows, so the split equals the
direct materialization; the first chunk of every run checks one district row
of each concept against it. A row of the top AGI class names two parents,
and no stored row is its own, so the engine pass materializes it directly:
858 rows on the district feed (429 districts, returns and AGI). The
geography-free carrier columns of the code before are gone. See
[the local SOI surface page](us-acs-local-soi-target-surface.md), "Target
matrix storage".

**The filer count at every level** (ruled 7 December 2026). The district
file's `tax_filer_individual_count` is the number of individuals on returns
(IRS column N2: filers, spouses and dependents). The first district targets
(#187, 26 June 2026) compiled it at district geography only, and that commit
gives no reason. So the compile dropped the 51 Historic Table 2 state rows
and the 11 US rows (all returns and ten AGI classes) that the feed has.
National `full` bound its 436 district rows raw, and local
`state_cd` kept them off through the register of district measures with no
state parent. Now the compile keeps the filer count at every level, like
every other SOI measure:

- its 51 state rows bind in every mode that binds state rows, and its US row
  of all returns binds in the national modes. Its ten US AGI classes do not:
  the compile drops an AGI slice whose year is not the build year, unless a
  pass uprates it;
- its 429 district rows outside the at-large states nest in their state
  rows. Their factors are 0.99992 to 1.0075 of the median, 1.0001: the
  district file of tax year 2023 counts about as many individuals as
  Historic Table 2. Each block closes to 2.2e-16. On the files of tax year
  2022 there were 427 district rows, and the district file counted about
  1.6% fewer individuals than Historic Table 2 (the median factor was 1.016);
- the register of district measures with no state parent is empty, so a
  district measure with no state parent stops the compile;
- it is a count, so aging leaves it at its tax year 2023 value, as it leaves
  every SOI count. Its loss basis is a count too: a ledger row's
  `ledger_measure_unit` now gives its basis under the national mapping, as
  under the local one (`target_loss_weights.fiscal_target_value_basis`). The
  name rules filed it as an amount, because it is in `sum` mode and its id
  has no "return". On the pinned feed the unit and the name rules agree on
  every other row, so no other row's basis moves.

When this rule came, on the feed of tax year 2022, the compile gained 479
rows, and every other target kept its value
(`tools/compare_us_target_registries.py`). Like the return counts, this
count depends on who the model treats as a filer (microcosm#1644).

**The district file's AGI classes** (microcosm#1731). The district file
gives its measures for nine AGI classes too. The compile binds three of
them, for all filing statuses: $100,000 to $200,000, $200,000 to $500,000,
and $500,000 or more, each with its returns and its AGI
(`fiscal_targets._soi_district_agi_class_status`). That is the floor from
which it binds the state bands of Historic Table 2, kept until a build with
the filer mask of microcosm#1644 is measured, so the classes below the floor
leave the compile, as the state bands below it do.

- **The parent.** Each district row of a class keeps its share of its
  state. Its parent is the state's Historic Table 2 band of the class, at
  the value that the partition of the state's all-returns row leaves it. A
  partition runs after the tiers of the call, so this is a second call of
  the operator, on the bands' values after the first
  (`target_nesting._nest_district_agi_classes`, the pass
  `irs_soi_district_agi_classes`).
- **The top class.** Historic Table 2 splits it at $1,000,000, and the
  district file does not. So the control of a district row of $500,000 or
  more is the sum of its state's two bands above $500,000: one bridge with
  two higher targets. Such a row names both bands, lowest first, in
  `cross_grain_parents`, and no single `cross_grain_parent`. It takes the
  period keys of its parents, which must agree
  (`children_take_parent_periods`).
- **The bound.** The bridge and its bound are the district bridge's. A
  state whose factor is outside the bound around the median is unbound,
  and its rows of the class leave (`agi_class_out_of_band`). A class that
  no band of its state makes up leaves too (`no_state_band`).
- **The receipt.** The district receipt gives the pass under
  `agi_classes`: the rule, the bridge with the legs that its bound
  unbound, each class and measure with its parents, its states and a
  summary of its factors, and the rows nested. Its `dropped` counts the
  rows that left. The invariant check at the end of the compile closes
  each class block on its band, or on the sum of its two bands.

On the district feed (Chronicle `00151520` with the district AGI classes in
its scope; [the re-pin page](us-chronicle-feed-repin.md)) the compile binds
2,574 class rows: 429 districts for each class and measure, the 436
districts less the seven at-large states, as for the all-income rows. No
state is unbound, and no class lacks its band. Every other target keeps its
value (`tools/compare_us_target_registries.py`). The factors are:

- returns: 1.0039 to 1.0118 in each class, with medians of 1.0041;
- AGI: 1.0034 to 1.0095 in the two classes under $500,000 (medians
  1.0035), and 1.0034 to 1.2043 in the top class (median 1.0054).

The two largest are the top-class AGI factors of Arkansas (1.2043) and Iowa
(1.1215), the two states whose capital-gains amount blocks are outside the
band.

## National to state: twenty-five SOI quantities (microcosm#1243)

Decision 2 of the design page, ruled 27 Nov 2026 and built on 1 Dec 2026.

**The defect.** For fourteen SOI quantities the national surface bound two
national rows of two tax years: the Historic Table 2 US row (tax year 2022),
which is the total of the state rows' own file, and a newer row of
Publication 1304 (Table 1.1, 1.2 or 1.4, tax year 2023). No weight vector
meets both. For two of them the state rows summed to more than the smaller
national row. Six more, of three Schedule A items, joined at the re-pin of 7
December 2026 (see "Three Schedule A items under Table 2.1" below). Since the
move of the SOI rows to tax year 2023 (8 December 2026), the two national
rows of a pair are of one tax year. They still differ, by up to 1.9%, so the
rule below still applies. Five more joined at the re-pin to Chronicle
`00151520` (10 December 2026): Table 1.4 now gives ordinary and qualified
dividends, the returns with each, and the returns with taxable income over
all returns (chronicle#463), so the rule gives their state rows the Table
1.4 level. Before it, the Historic Table 2 US row held that level. The
taxable income amount stays under Table 1.2, whose row has the value of the
Table 1.4 row (fix 4 keeps one target).

**The rule.** The Publication 1304 row is the national control, and it is
not older than the state rows' own file. Each state row takes one factor, the
control's value over the Historic Table 2 US total. So a state row keeps its
share of the total of its own file. The state rows are not scaled to sum to
the national row: the Historic Table 2 US total also counts returns of other
areas, so the states sum to 99.3% to 99.9% of the control. The Historic
Table 2 US row stops binding. The return count has a second copy of that
total (`state_2023`), which stops binding too.

**In the model.** The pass is a derived control of the kind `scaled`
(`newer_national_soi_control_vs_historic_table_2_states`): the control's
value times the state rows' share of their own file's total. The shared
`cross_grain_controls.scaled_control` holds the arithmetic, and the operator
divides the control among the state rows. A state is a control level too (it
controls its districts), so each state is a leg of its own and the country
covers them all. Each quantity is a pass of its own on the operator: a state
with no row of one quantity takes no share there, and the other quantities do
not need it.

**Where it runs.** In the compile, in the one call over the SOI levels
(`fiscal_targets._nest_soi_levels`), with rows 1 and 2 as four more pairs
of the same pass, so that every build has it and the rows that depend on a
state total follow it:

- a state AGI band is a share of the state total that binds, so the
  partition of the bands runs after the tiers;
- a state row lands at the control's period, and aging completes the
  remaining links from there. A state row and its control then age by one
  factor;
- the district pass of the same call divides each state row, after it took
  its control, among its district rows, which take its period; the county
  SOI pass of the same call does the same for the county rows, when a run
  passes the county facts. The county pass pairs a state row with the county
  file by the tax year of the row's own data (`uprating_from_period`), not by
  the period its value sits at.

**The keys.** A state row of a paired quantity carries the operator's keys:
`cross_grain_parent` is the national control row, `cross_grain_control` is
`<pass id>:<measure>` (for a slice of the own file, its concept identity
joined by `|`; for a US row of the own file other than its total,
`<measure>|country`), and `cross_grain_factor` and
`cross_grain_value_before` are those of the pass, before aging. So a parent
key is not only on district and county rows. A reader that wants the rows
under a state parent must also read the level, and the readers in the tree
do (the hold-out rules, the loss weights, the closure check).

**The guard.** A pair is on the declared list only after its concept match
is checked, and the compile holds each pair to it: the control row, the US
total and the state rows must bind one quantity and each carry the declared
publisher concept (`ledger_source_concept`), or the compile refuses. A row
with no concept is refused too. The pass has no bound on its factor: when the
control is of a newer tax year than the state rows, the factor holds the
change of the quantity between the two years, which can be large in a real
year. It refuses a factor that is zero or negative.

**What the pass leaves, and what it refuses.** The pass plans each pair into
one shape, then applies the plans
(`fiscal_targets._plan_national_soi_pair`, `_NationalSoiShape`):

| Shape | What the registry holds for the pair | What the pass does |
|---|---|---|
| Absent | No row | Nothing |
| No control | Rows of the pair, and no national control row | Leaves them, and records it |
| Control only | The control row, and no state row or US total of the own file | Leaves it, and records it |
| Older control | A control older than the state rows' own file | Leaves the rows, and records it |
| Scale | The control row and the US total of the own file | The US total stops binding. Each state row takes the pair's factor; the district pass of the same call then divides it among its district rows |

Where the control row binds beside state rows, the pass needs the US total
of the state rows' own file and tax year. Without one the compile refuses:
those rows would keep the level of their own year under a control of
another. A district row takes the level of its state row in the district
pass, so a district row of a pair no longer takes the pair's factor beside
its state row: the follow-up PR to microcosm#1791 retired that rule.

**The record.** Each state row names the total it is a share of
(`soi_share_total_source_record_id`) and its control
(`uprating_index_source_record_id`), so the registry itself says which US
total stopped binding. The pass also writes a receipt of its own where a
stage keeps the nesting receipts (the local tool's `target_nesting.json`):
the factor of each pair, the rows that stopped binding, and the pairs it
left with the reason. The national tool
keeps no nesting receipts, so a national build has the metadata only.

| Quantity (Historic Table 2 measure) | Control | Factor | Historic Table 2 US over the control's table, tax year 2022 | The same, tax year 2023 | States over the control, after |
|---|---|---:|---:|---:|---:|
| `adjusted_gross_income` | Table 1.1 | 1.0034 | 0.9965 | 0.9966 | 0.9938 |
| `return_count` | Table 1.1 | 1.0041 | 0.9896 | 0.9959 | 0.9942 |
| `wages_salaries_amount` | Table 1.4 | 1.0032 | 0.9969 | 0.9968 | 0.9926 |
| `wages_salaries_returns` | Table 1.4 | 1.0043 | 0.9947 | 0.9957 | 0.9948 |
| `taxable_ira_distributions_amount` | Table 1.4 | 1.0082 | 0.9929 | 0.9919 | 0.9967 |
| `taxable_ira_distributions_returns` | Table 1.4 | 1.0013 | 1.0091 | 0.9987 | 0.9974 |
| `taxable_pension_income_amount` | Table 1.4 | 1.0036 | 0.9857 | 0.9964 | 0.9952 |
| `taxable_pension_income_returns` | Table 1.4 | 0.9955 | 0.9977 | 1.0045 | 0.9957 |
| `taxable_social_security_amount` | Table 1.4 | 1.0069 | 0.9943 | 0.9931 | 0.9979 |
| `taxable_social_security_returns` | Table 1.4 | 1.0042 | 0.9922 | 0.9958 | 0.9969 |
| `unemployment_compensation_amount` | Table 1.4 | 1.0159 | 0.9898 | 0.9844 | 0.9977 |
| `unemployment_compensation_returns` | Table 1.4 | 0.9982 | 0.9829 | 1.0018 | 0.9984 |
| `itemized_deductions_amount` | Table 1.2 | 1.0189 | 0.9738 | 0.9815 | 0.9972 |
| `taxable_income_amount` | Table 1.2 | 1.0033 | 0.9970 | 0.9967 | 0.9931 |
| `taxable_income_returns` | Table 1.4 | 1.0045 | 0.9943 | 0.9955 | 0.9957 |
| `ordinary_dividends_amount` | Table 1.4 | 1.0129 | 0.9902 | 0.9873 | 0.9854 |
| `ordinary_dividends_returns` | Table 1.4 | 1.0069 | 0.9951 | 0.9932 | 0.9914 |
| `qualified_dividends_amount` | Table 1.4 | 1.0168 | 0.9876 | 0.9835 | 0.9860 |
| `qualified_dividends_returns` | Table 1.4 | 1.0089 | 0.9959 | 0.9912 | 0.9923 |
| `tax_exempt_interest_amount` | Table 1.4 | 1.0251 | 0.9914 | 0.9755 | 0.9956 |
| `tax_exempt_interest_returns` | Table 1.4 | 1.0222 | 0.9919 | 0.9783 | 0.9949 |
| `charitable_amount` | Table 2.1 | 1.0050 | 0.9937 | 0.9950 | 0.9966 |
| `charitable_returns` | Table 2.1 | 1.0161 | 0.9931 | 0.9842 | 0.9988 |
| `limited_state_local_taxes_amount` | Table 2.1 | 1.0035 | 1.0079 | 0.9966 | 0.9990 |
| `limited_state_local_taxes_returns` | Table 2.1 | 1.0133 | 0.9957 | 0.9869 | 0.9989 |
| `real_estate_taxes_amount` | Table 2.1 | 1.0083 | 0.9936 | 0.9917 | 0.9989 |
| `real_estate_taxes_claims` | Table 2.1 | 1.0157 | 0.9986 | 0.9845 | 0.9992 |

The factor is on the published values of one tax year: the control's value
over the Historic Table 2 US total, both of tax year 2023. So the fifth
column is one over the factor, and each factor is within 2.6% of 1 (0.9955 to
1.0251). On the feed of tax year 2022 the state rows were of tax year 2022,
so the factor also held the change between the two tax years (0.959 to
1.156). At the move to tax year 2023, a paired state row moved at the build
year by its state's change from tax year 2022 to 2023, over the change of the
Historic Table 2 US total. The amounts of the first fourteen moved by 0.592
(Florida's unemployment compensation) to 1.530 (Utah's), and their counts by
0.736 (Alabama's unemployment compensation returns) to 1.317 (Utah's). The
amounts of the three Schedule A items moved by 0.655 (Wyoming's charitable
deduction) to 1.590 (North Dakota's), and their counts by 0.937 (Iowa's real
estate taxes claims) to 1.092 (Tennessee's).

**The concept check of each pair** (the fourth and fifth columns):

- on the pinned feed, the Historic Table 2 US row and the control row of
  each pair carry the same publisher concept and the same return universe,
  with no other filter. The three Schedule A items are the exception:
  Table 2.1 counts itemized returns, and both rows carry the itemizer mask
  (see "Three Schedule A items under Table 2.1" below);
- in one tax year the two tables agree within 2.7% for every pair in tax
  year 2022, and within 2.5% in tax year 2023. The rows of tax year 2023 are
  all in the pinned feed. Of tax year 2022, twelve pairs came from the feed
  before the move (Historic Table 2, and Tables 1.1 and 1.4). The two
  Table 1.2 pairs come from the IRS file `22in12ms.xls` as Chronicle pins it
  at `13294b93` (sha256 `ffc483e1…`), which the feed's scope does not hold.
  This is the range that microcosm#1243 gives (0.974 to 1.009). The six
  Table 2.1 pairs come from the IRS file `22in21id.xls` as Chronicle pins it
  at `e24e290e` (sha256 `0ebe5254…`): they agree within 0.8%, and within
  1.6% in tax year 2023. The five Table 1.4 pairs of the re-pin to
  Chronicle `00151520` (the last five rows of the table) agree within 1.3%
  in tax year 2022 and within 1.7% in tax year 2023. Their Table 1.4 rows
  of both years are in the pinned feed (the IRS files `22in14ar.xls` and
  `23in14ar.xls`); the Historic Table 2 US rows of tax year 2022 come from
  the feed of the re-pin to `e24e290e`. The tax-exempt interest pair of the
  re-pin to Chronicle `b3e7b412` (microcosm#2147) agrees within 0.9% in tax
  year 2022 and within 2.5% in tax year 2023, from the same files and feeds.

**On the feed of the re-pin to `b3e7b412`** (tax year 2023; the re-pin to
`54378082` moves no target): the
tax-exempt interest pair of microcosm#2147 joins the pass. Its 102 state
rows take a factor (1,734 all-returns state rows of 34 quantities take one,
1,632 of 32 before); its 2 Historic Table 2 US rows stop binding beside the
2 Table 1.4 rows; and its 858 district rows nest in the state rows after
them. With the age 0 population row of chronicle#464, a new national
target, the compile held 34,738 targets and `national_state` 6,458. Since the
87 national rows of 23 December 2026 joined, and without Oregon's CHIP
enrollment row, it holds 34,824 and 6,544.

**On the feed of the re-pin to `00151520`** (tax year 2023): 1,275 state
rows took a factor (25 quantities, 51 states); the 25 Historic Table 2 US
rows of the pairs and the second copy of the US return count stopped
binding; 408 state AGI band rows followed; and 7,293 district-file rows of
17 measures nested in the state rows after them (429 of each measure). The
compile held 27,340 targets and `national_state` 6,353, as on `e24e290e`:
the 7 Table 1.4 rows of the re-pin bound in place of 5 Historic Table 2 US
rows and the 2 Table 4.3 rows of taxable interest. Since the SNAP persons
rows of microcosm#1850 it held 27,392 and 6,405, and with the rows of
microcosm#1731 on the district feed 34,737 and 6,457.

**On the feed of the re-pin to `e24e290e`** (tax year 2023): 1,020 state
rows took a factor (20 quantities, 51 states); the 20 Historic Table 2 US
rows of the pairs and the second copy of the US return count stopped
binding; 408 state AGI band rows followed; and 5,577 district-file rows of
13 measures nested in the state rows after them (429 of each measure). The
compile held 27,340 targets and `national_state` 6,353 (27,436 and 6,449 before the merge
of microcosm#1905, 27,385 and 6,398 before fix 3, and 27,349 and 6,362
before one national row held each column). On the feed of tax year 2022,
5,541 district-file rows nested (427 of each measure, and 417 of the
charitable amount, whose Washington districts were out of the band), and the
compile held 27,653 targets and `national_state` 6,347. Before the one call,
5,668 district-file rows (436 of each) took the factor of their quantity
beside their state rows, and the compile held 28,095. With the first
fourteen pairs on the earlier feed (`13294b93`), the compile went from
28,116 to 28,101 targets and `national_state` from 6,316 to 6,301.

## Three Schedule A items under Table 2.1

The defect of microcosm#1243 was also in three quantities outside its list of
fourteen: the charitable deduction, and the SALT and real estate taxes
deductions. A second review of this work found them (1 December 2026). Until
the re-pin of 7 December 2026 they were two declared known gaps, and
`national_state` held the 102 charitable state rows out. Since that re-pin
they are six pairs of the pass, under the Publication 1304 Table 2.1 rows of
tax year 2023 (returns with itemized deductions):

- **The charitable deduction has its US row.** Chronicle's package of the
  Historic Table 2 US row did not read the column. chronicle#461 (merged as
  `e24e290e`) reads it for tax years 2022 and 2023. The re-pin brought the
  22 rows of tax year 2022 (two measures, 11 AGI classes), and the pinned
  feed holds those of tax year 2023 since the move of 8 December 2026.
- **The return universe counts through its mask.** Table 2.1 counts returns
  with itemized deductions, and Historic Table 2 all returns. Only itemizers
  claim these Schedule A items (lines 5b, 5e and 14), so a row of either
  table measures one quantity: the item on itemized returns. The compile
  reads a universe through the mask it implies (`_SOI_UNIVERSE_MASKS` in
  `us_runtime/fiscal_targets.py`): `all_returns` implies no mask, and
  `itemized_returns` the itemizer mask. A Historic Table 2 row of a Schedule A
  item carries the itemizer mask by its variable, so the two rows carry one
  mask and pair. A row of a universe that implies no mask the model can apply
  (returns excluding dependents), or that lacks the mask its universe implies,
  is no total of the pass.
- **The concept check.** Chronicle gives both rows of each pair one concept.
  In one tax year the two tables agree within 0.8% (2022) and 1.6% (2023).
  The reason of each pair in the declaration gives its two ratios and the
  sha256 of the IRS file.

On the earlier feed the state rows of the charitable deduction summed to
1.069 of the national row (amount) and to 1.028 (returns): the 2022 state sum
was 3.7% above the 2023 national value, and the state rows were aged one
year more. The SALT and real estate taxes rows bound two national rows that
differ by 4.4% and 0.8%. Now the states of each of the six sum to 0.997 to
0.999 of the Table 2.1 row (the table above). The hold-out went with the
gaps: the known gap's rows (`held_out_of_national_solve`), the predicate
`held_out_known_gap` and the receipt's `held_out_known_gap_targets`. The
selection still refuses a dropped row that its exclusion does not name.

The district file binds the charitable deduction, SALT and real estate taxes,
so their district rows nest in the state rows of the pair, after those took
the Table 2.1 level, as the other paired measures do. The district rows of
SALT and real estate taxes compile since microcosm#1731; until then the
compile deferred them (`deferred_district_measures`).

## National itemized income bands

The 2024 compile also divides four national itemized deductions, their
counts and the number of itemizers by income. Like the state AGI rule,
it uses every band to calculate the shares. It takes the national
control after aging, so no band needs its own growth factor. The
[itemized band
rules](us-fact-to-target.md#national-itemized-deductions-by-income) give
the sources and the checks on each amount and return count. These rows
leave the state and district targets unchanged.

## Returns with itemized deductions under Table 2.1 (microcosm#1731)

Historic Table 2 and the district file give the returns with itemized
deductions (column N04470), over all returns, and Publication 1304 Table 2.1
gives its number of returns, all of them with itemized deductions. Until
microcosm#1731 no register mapped either measure, so none of their rows
compiled. The SOI return-measure map (`soi_return_measure_variables`) maps
both to `itemized_taxable_income_deductions`, so a row counts the tax units
that itemize with positive itemized deductions. The variable is
itemizer-only, so a Historic Table 2 row carries the itemizer mask, and the
Table 2.1 universe implies the same mask: the two rows measure one quantity
and pair, as the Schedule A items above do.

- **The national control.** The Table 2.1 row, 15,106,257 returns in tax year
  2023. Chronicle gives both rows the concept
  `irs_soi.returns_with_itemized_deductions`, and the Historic Table 2 US row
  is 0.9890 of the Table 2.1 row in the same tax year. That US row stops
  binding, as for every pair. The Table 4.3 row of the returns excluding
  dependents binds nothing: its universe implies a mask the slice cannot
  apply.
- **The state rows.** The 51 Historic Table 2 state rows take the factor
  1.0111 and sum to 0.9982 of the control on the pinned feed.
- **The district rows.** The 429 district rows (436 less the seven at-large)
  nest in their state rows, after those took the Table 2.1 level. In
  `state_cd` they train, as the district file's four Schedule A counts do:
  the scored-only register does not list the measure.
- **At materialize.** The rows are columns of the SOI slice materializer: the
  tax units with positive `itemized_taxable_income_deductions` among those
  with `tax_unit_itemizes`. The amount rows read both engine variables
  already.
- **What does not compile.** No AGI band of the measure: national `full`
  gains 481 rows (the national control, 51 state rows and 429 district
  rows), and no other target moves.

## Rows 1 to 3 in the one call

Ruled on 4 December 2026 for the follow-up PR to microcosm#1791: rows 1 to
3 of microcosm#1760 fold into the one call, and values may move in the last
bits. Until then three functions of the compile ran them, each with its own
control lookup, metadata and refusals:
`_rebase_stale_soi_capital_gains_distributions` (row 1),
`_rebase_stale_soi_taxable_interest_distributions` (row 2) and
`_rebase_soi_state_agi_bands` (row 3). The three functions and their helpers
are gone. The declaration holds each row, and the one call runs it as it
runs the other pairs. The control and the own total of a pair are rows of
the registry, after latest-vintage selection; the functions read them from
the facts.

- **Row 1, capital gains, is a pair with a concept bridge.** Historic Table
  2 and the district file give the net gain or loss of Form 1040 line 7
  (`irs_soi.form_1040_capital_gain_or_loss`). Table 1.4 gives the Schedule D
  taxable net gain (`irs_soi.taxable_net_capital_gains`), which is what the
  model measures. The pair declares the control's concept
  (`control_concept`), so a line-7 row binds only as its share of the
  Historic Table 2 US row, at the Table 1.4 level, and every other national
  row of the line-7 concept stops binding. The pair also declares
  `without_control: drop` ("no control, no target"): where no Table 1.4 row
  of the state rows' tax year or later binds, every row of the line-7
  concept leaves, at every level. The rows leave by their publisher concept
  (`ledger_source_concept`).
- **Row 2, taxable interest, was a pair with a universe bridge** until the
  re-pin to Chronicle `00151520`. Table 4.3 counts the returns excluding
  dependents, a universe that the slice cannot mask, so it was the control
  only through the declaration (`control_universe:
  returns_excluding_dependents`). Table 1.4 gives taxable interest over all
  returns from Chronicle `f8c125dd` (chronicle#463). At the re-pin to
  `00151520` the pair moved to the Table 1.4 row after its concept check:
  both rows carry `irs_soi.taxable_interest` (and
  `irs_soi.returns_with_taxable_interest`) over all individual income tax
  returns, and in one tax year the two tables agree within 0.8% (0.9964 and
  0.9945 in tax year 2022, 0.9925 and 0.9956 in tax year 2023). The pair
  declares no universe bridge now; the compile still reads one, and
  `test_us_national_soi_nesting.py` declares the Table 4.3 bridge to hold
  its rule (`_universe_bridge_nesting`).
- **Every row of the own file takes the pair's factor.** A state slice of
  the own file (an AGI band or a filing status) takes the factor of its
  leg, with one leg for each concept identity. A US row of the own file
  other than its total (an AGI band of the US row) is a part: a member of an
  exhaustive partition of the derived control, so it takes the same factor.
  Until now only row 2 did this. On the pinned feed only taxable interest
  has such rows: 507 state slices and the 10 AGI bands of the US row, for
  each measure.
- **Row 3, the state AGI bands, is a partition.** The declared partition
  `historic_table_2_state_agi_bands` divides a state's all-returns row of
  the return count and of adjusted gross income. The parent is that row as
  the tiers leave it, after it took its national control. The members are
  the state's published bands of one vintage over the whole AGI line. The
  bands from the $100k floor up bind, and the others are in the denominator
  only. A band takes its parent's period keys
  (`target_nesting.members_take_parent_periods`): when the parent took a
  national control, the band copies the parent's index, periods and control
  record id. A state with no bound parent, or whose bands do not tile the
  AGI line, has no binding band.

**On the feed of the re-pin to `e24e290e`** (tax year 2023) the same
27,436 targets bound, and `national_state` held the same 6,449 (27,385 and
6,398 since the merge of microcosm#1905, 27,349 and 6,362 since fix 3,
27,340 and 6,353 since one national row holds each column, and 27,392 and
6,405 since the SNAP persons rows of microcosm#1850). On the pinned
feed (Chronicle `00151520`) taxable interest is under its Table 1.4 row:

| Pair | Control | Factor | States over the control, after |
|---|---|---:|---:|
| `net_capital_gains_amount` | Table 1.4 | 1.0240 | 0.9866 |
| `net_capital_gains_returns` | Table 1.4 | 0.4203 | 0.9919 |
| `taxable_interest_amount` | Table 1.4 | 1.0075 | 0.9884 |
| `taxable_interest_returns` | Table 1.4 | 1.0044 | 0.9927 |

A line-7 count also counts the returns with a loss or with capital gain
distributions only, so the factor of the returns is far from one. On
`e24e290e` the control of taxable interest was the Table 4.3 row, with the
factors 1.0053 (amount) and 0.9846 (returns). The share of each state row
did not change at the re-pin, so the last column did not either.

- **Values.** 476 values move, by 5.6e-16 relative at most: the
  taxable-interest slices of the state rows (467) and of the US row (9), 356
  amounts and 120 return counts. The operator now divides their control. No
  other value moves (`tools/compare_us_target_registries.py`).
- **Metadata.** 3,354 rows change their metadata:
  - 1,646 state and US rows take the operator's keys (`cross_grain_parent`,
    `cross_grain_control`, `cross_grain_factor`, `cross_grain_value_before`):
    the 102 state rows of capital gains, the 1,136 state and US rows of
    taxable interest and the 408 bands;
  - the rows of taxable interest name the total they are a share of
    (`soi_share_total_source_record_id`), as the rows of the other pairs do;
  - the keys of the retired functions leave: `soi_return_universe_bridge`
    (1,136 rows), `soi_source_concept` and `soi_control_concept` (102 rows),
    and `state_agi_band_share` (408 rows);
  - the index of those 1,646 rows, and of the 1,708 district rows of
    capital gains and taxable interest, which take their state row's keys,
    has the name of the national pass, `national_control_<measure>`. It was
    `total_<measure>` (rows 1 and 2) and `state_total_<measure>` (row 3). A
    band's index source record and factor are now its parent's.
- **Receipts.** The receipt of the national pass counts the pairs that it
  scaled (`pairs`), its legs (one for each concept identity) and its parts,
  and it lists the concepts that left for want of a control
  (`dropped_without_control`). The bands have the receipt of their
  partition (`historic_table_2_state_agi_bands`).

**What the call refuses** that the three functions did not:

- a pair that drops its rows for want of a control, with a row of the own
  file that carries another concept or none. That row would stay at its own
  level;
- a row of the line-7 concept that took no factor in the call;
- a newer Table 1.4 row beside line-7 rows, with no US total of their own
  file and tax year. The function dropped those rows;
- a national total of a quantity over the state rows' own universe,
  outside their own file, beside a control that a universe bridge declares
  (the Table 4.3 control of taxable interest until the re-pin to
  `00151520`): a district-file US row, or a Table 1.4 row over all returns.
  The function kept the district-file row bound, and it took the Table 1.4
  row as the control in place of Table 4.3. Now each pair has one control,
  by declaration. The re-pin to Chronicle `00151520` met this refusal, and
  the pair now declares the Table 1.4 row as its control;
- a factor that is zero or negative, a row that another rule rebased, and
  rows that bind another quantity or carry another concept than the
  declared one, as for every pair.

## The earned income credit under Table 2.5 (fix 3)

Fix 3 of the quantities bound twice (ruled by María on 4 December 2026):
Table 2.5 of tax year 2023 holds the national level of the earned income
credit. Before, three national rows bound the credit, and three bound the
count of returns with it: the filing-season count of tax year 2024 (week
47), the Historic Table 2 US row and the Table 2.5 total, both of tax year
2023. They differ by up to 4.4%.

- **The filing-season rows bind no target.** Filing Season Statistics
  Table 1 counts the returns that the IRS processed through one week of a
  filing season, which is a part of a year. The register
  `partial_year_record_sets` (`us/fiscal_target_registers.json`) drops each
  SOI family whose name starts with a listed prefix (`filing_season_week`),
  at every week and vintage. The exclusion receipt lists the facts
  (`partial_year_record_set`).
- **The Table 2.5 total is the active total of the decomposition.** The
  cells of Table 2.5 by AGI and number of qualifying children rebase to the
  active total of their kind. Between two totals of one period, the active
  total is the total of the table whose cells they are
  (`_is_eitc_decomposition_table_total`). Before, the order of the registry
  chose. The cells add up to their total, so the factor is 1 (1 + 1.5e-8 for
  the amount, from rounding).
- **The state rows are a pair under Table 2.5.** `eitc_amount` and
  `eitc_claims` are pairs of the national pass (26 pairs now). Historic
  Table 2 (A59660 and N59660) and Table 2.5 give one concept, the total
  credit, and Chronicle names it with two ids. The pair declares the
  control's id (`control_concept`) and `concept_bridge: false`: the control
  names the same concept, so the pair is a plain pair. A plain pair keeps
  its rows where no control binds. A concept bridge, such as the one of
  capital gains, says that the model measures only the control's concept,
  so its rows leave without a control.
- **The state rows by number of qualifying children stay as they are.**
  Historic Table 2 gives them for each state. The feed has no US total of
  them for zero, one or two children, and the Historic Table 2 US
  spreadsheet gives the one for three or more. They are other measures, so
  no pair takes them. Their US totals wait for a ruling (see "Not done
  yet").

**On the pinned feed** (Chronicle `e24e290e`, tax year 2023; the rows are
the same on `00151520`):

| Pair | Control | Factor | States over the control, after |
|---|---|---:|---:|
| `eitc_amount` | Table 2.5 | 1.0194 | 0.9996 |
| `eitc_claims` | Table 2.5 | 1.0216 | 0.9995 |

The rest of each control is the part of the Historic Table 2 US row that is
in no state (other areas).

- **Targets.** The national compile goes from 27,384 targets to 27,348
  (national `full` from 27,385 to 27,349, and `national_state` from 6,398 to
  6,362): the 34 filing-season rows and the 2 Historic Table 2 US rows leave.
- **Values.** 749 values move:
  - the 102 state rows take the pair factor, and the 429 district counts of
    returns under them take it through their state row;
  - 218 cells of Table 2.5 by AGI and number of children move by 0.63 to
    1.28. Before, each cell took the factor of its filing-season AGI bucket
    of tax year 2024 (0.81 to 1.74), which gave the decomposition the shape
    of tax year 2024. Now the cells keep the shape of Table 2.5 and age with
    their total (1.0872 for an amount; a count does not age). The other 14
    cells are zero.

## One national row for each column (fixes 1, 3 and 4)

A target binds the column that its materializer builds on the household
table. `us_target_quantity` (`us_runtime/ledger_filter_rules.py`) gives that
column: what the materializer reads, where and when (review of
microcosm#1791, step 5).

- **What it reads.** For the SOI slice: the variable, the mode, the AGI
  band, the filing status, the masks (taxable only, child count, positive
  credit, itemized only) and any filter that it does not act on. For the
  variable materializer: the variables, the mode, the indicator settings and
  the age band. For the population rows: the age band. For the ACS
  households: the measure.
- **Where and when.** The state, district and county that the materializer
  masks, and the period.
- **What it does not read.** The source, the table, the tax year, the
  concept id and the role. Two targets of one column bind one column,
  whatever each one names.

Three rules make two spellings of one column one column:

- **A universe counts only through its mask.** The slice reads
  `itemized_only` and no universe name. A Table 4.3 row over the returns
  excluding dependents, a universe that the slice cannot apply, binds the
  column of all returns.
- **A mask that the measure implies is dropped.** A row of the returns with
  the earned income credit that measures the credit restricts nothing more.
- **A child count is the id of the mask it selects**
  (`eitc_child_count_mask_id`, the table that the slice reads): `3plus` and
  `three_or_more_qualifying_children` are one count. A filter that names
  every group (`all`, `all_qualifying_children`) restricts nothing, for the
  slice and for the column alike.

The rulings of 4 December 2026 decide which national SOI row of one column
holds its level (`_one_national_soi_row_per_quantity`, after the one call):

- **Fix 1.** A row over a universe that the slice cannot apply leaves
  beside a row over one that it applies. The 7 Table 4.3 rows of adjusted
  gross income, the return count, taxable income and the returns with it,
  itemized deductions, and ordinary dividends and the returns with them
  leave. Since the re-pin to Chronicle `00151520` the 2 Table 4.3 rows of
  taxable interest leave too, beside their Table 1.4 rows.
- **Fix 3.** A row of the earned income credit leaves beside the Table 2.5
  row: the Historic Table 2 US count of returns with the credit and three or
  more qualifying children leaves.
- **A control stays.** A row that a declared pair names as its control
  never leaves. Until the re-pin to Chronicle `00151520` these were the 2
  Table 4.3 rows of taxable interest; now no declared control is a Table 4.3
  row.
- **A record.** Each row that stays names the rows that left, with the fix
  (`superseded_national_soi_rows`).

**Fix 4.** The rule of one target for each calibration cell runs a second
time, over the column (`one_target_per_ledger_cell(cell=us_target_quantity)`).
Rows of one column with one value are one target: the itemized deductions
of Table 2.1 fold into the Table 1.2 row (`ledger_cell_also_given_by`).
Rows of one column with two values refuse the compile. Of rows with one
value, a row that another row names as its parent is the one that stays.

**Fix 2 needs no rule of its own.** The ordinary dividends and the returns
with them, and the returns with taxable income, were bound by Table 4.3 and
by the Historic Table 2 US row of an older tax year (fix 2, which María
deferred). Since the re-pin to Chronicle `e24e290e` both were of tax year
2023, so fix 1 decided them: the Historic Table 2 US rows bound. The re-pin
to Chronicle `00151520` (chronicle#463: Table 1.4 over all returns) gives
these quantities a newer control, by a declaration of each pair (see
"National to state" above): the Table 1.4 rows bind, and the Historic Table
2 US rows stop binding.

**Targets.** National `full` goes from 27,349 to 27,340 and
`national_state` from 6,362 to 6,353: the 9 US rows leave both. No value
moves. No local mode binds a country row, so no local count or version
moves.

**The release target parity.** Two IRS SOI families of the feed now compile
no target, so the parity manifest
(`us/target_parity_manifest.json`, written by
`tools/build_us_target_parity_manifest.py`) lists them as reviewed
exclusions (`superseded`), each with its fence:
`irs_soi.filing_season_week47` (fix 3: a part of a year) and
`irs_soi.state_2023` (the four US rows of the tax-year 2023 state file:
the return count retires beside its Table 1.1 control, the count of
returns with three or more children leaves beside its Table 2.5 cell, and
the two rows of the generic measure id `amount` route to no variable). The
manifest has 30 compiled families and 66 reviewed exclusions. Since the
re-pin to Chronicle `00151520`, `irs_soi.table_4_3` compiles no target
either and is a `superseded` exclusion, and the four families of
chronicle#472 and chronicle#473 are fenced exclusions (see [US Chronicle
feed re-pin](us-chronicle-feed-repin.md)): 29 compiled families and 70
reviewed exclusions.

## The invariant check at the end of the compile

The compile ends with one shared check (`microcosm.build.target_invariants`,
review of microcosm#1791, step 5). It reports every violation in one error,
counted by invariant:

| Invariant | What holds | What the US passes |
|---|---|---|
| I1, the record | Each typed target's value is its source value times the factors of its rescales | Nothing: the check reads the typed targets |
| I2, the blocks | Each nested district, county (SOI and ACS households) and population block adds up to its state row, within its declared tolerance | The closure reports of the nesting passes |
| I2, the levels | A row of a column that a level above it binds is tied to the nearest such level: its control is a row of that level, or a declared relation names it | The column (`us_target_quantity` without the place), the level of a row, and `us_level_relation` |
| I3, one value | Each column, and each ledger cell, has one target | `us_target_quantity` |

The check replaces the two block checks of the compile
(`_require_soi_blocks_close` and `_require_population_blocks_close`). It
refuses at target compile, so a build stops before it loads a frame or runs
the engine.

**The relations that I2 reads** (`us/cross_grain_declarations.json`):

- a `relations` entry that names the row's family and role and those of a
  row above it: the SNAP, Medicaid, CHIP, TANF and premium tax credit rows,
  and the SSI payments of the states under the US SSI total (new: the 51
  state rows sum to 0.9998 of the national row, cells of one publication);
- a `same_measurement` entry: one file at two levels. Its one entry,
  `historic_table_2_states_under_their_us_row`, ties the Historic Table 2
  state rows to the US row of their own file, where no newer national table
  gives the quantity (26 measures, 1,326 state rows on the pinned feed);
- a `known_gaps` entry of the family, the levels, the role and, where it
  names them, the measures. A gap may give a date by which it is reviewed
  (`review_by`): a test fails after that date, and the compile does not;
- an `independent_of` entry on a partition: with
  `--national-agi-class-targets`, a member of `historic_table_2_state_agi_bands`
  under a member of `pub_1304_national_agi_classes`. Each takes its level from
  the all-returns row of its own file, so neither controls the other. A row
  that is no member of its partition is refused as before.

A local route says that no row above binds, so it ties no row that has
one. The route of the SSA state rows said so of the SSI payments, which bind
the column of the US SSI total; they now have their relation.

**On the pinned feed** the national compile and the local compile with the
county facts and the ladder pass, and no target or version moves. I1 reads
every target (34,684 national on the district feed); I2 reads 2,901 district
blocks (and 102 SOI county, 51 ACS households and 102 population blocks with
the optional inputs). The households blocks joined the check after the
review of microcosm#2014: the state row is the sum of its counties, so a
later pass that moved one side went unseen. Of the rows below the top level
of their column, 2,646 state rows and 27,422 district rows took a control;
the rest are tied by a declared relation. A row of the top AGI class,
$500,000 or more, is the top level of its column, since no state or US row
covers the class; its block closes on the sum of its two state bands. The
national counts were measured again for microcosm#1731: its ten district
measures add 4,290 district rows and 440 blocks (27,339 targets, 2,153
blocks and 20,987 district rows before), and the district file's AGI classes
2,574 district rows and 264 blocks (31,629 targets, 2,593 blocks and 25,277
district rows before), and the returns with itemized deductions 481
targets, 44 blocks, and 51 state rows and 429 district rows that take a
control (34,203 targets, 2,857 blocks, 2,595 state rows and 26,993 district
rows before). This page gave 2,340 state rows before: the 255 state
rows of the five pairs that take their Table 1.4 control since the re-pin to
`00151520` were not counted. The local compile with the county facts and the
ladder was not measured again for microcosm#1731.

**Since microcosm#1850** the compile also holds the FNS FY2024 average
monthly SNAP persons: 51 state rows and a US row (I1 reads 34,736 national
targets on the pinned feed, 34,684 before). The state rows bind the column
of the US row, so I2 refused each of them until a `relations` entry declared
them a subset of it, as the household rows are. On the pinned feed they sum
to 0.999 of it, and they are not scaled to it.

**A control ties a row only when it names a row of the level above** (review
of microcosm#2014). Before, any control tied its row. On the pinned feed the
stricter rule refuses no row: of the 27,872 rows that took a control in the
national compile, 26,858 name a row of the nearest level above that binds
their column (23,327 and 22,313 before, as above). The other 1,014 are
state AGI-band rows whose control is a national row of another column (the
all-band row); the declared relation
`newer_national_soi_control_vs_historic_table_2_states` ties them to the
Historic Table 2 US band rows. Before microcosm#1731 the local compile with
the county facts and the ladder gave 35,323 and the same 1,014.

**Known gaps on the pinned feed:**

- `state_age_rows_and_national_age_rows` (as before);
- `state_eitc_rows_by_qualifying_children`: the 408 Historic Table 2 state
  rows of the credit by number of qualifying children, under the Table 2.5
  cells (fix 3), until their US totals are ruled. Its review date, 31
  January 2027, is a placeholder for that ruling.

## Generated feeds

One property (`test_generated_district_feeds_hold_the_invariants_or_refuse_by_name`
in `test_us_fiscal_targets.py`, review of microcosm#1791, step 6) compiles
small generated feeds: one or two district files, at one or two tax years,
with the capital gains returns or amount; Hawaii's two seats with none, one
or two rows; the D.C. seat as a district row, a state total, both or
nothing; a US row or none; `income_range=all` stated or left out; Historic
Table 2's Hawaii rows and a D.C. state total or not; and no crosswalk or one
of two, read from a list or a one-shot iterator. The compile gives a
registry that holds the invariants, read from outside the compile (one
target per column; each district row under a state row of its column, at
its period and aging factor; the blocks add up; one factor per block; each
value is its value before the pass times that factor; the loss of the local
release takes each block), or it refuses with one of a list of named
reasons. The cases of the six review rounds of microcosm#1791 are its fixed
examples, with the one-to-one crosswalk where a case names none.

It found two feeds that the compile took and the loss of the local release
refused after the engine pass: the districts of one state row from two
files (round 1, C1, under a crosswalk), and the two seats of one file with
`income_range` written two ways. The loss keeps the file and the spelling of
each ledger filter in its concept (`district_concept_identity`), so it put
each block in two concept groups. The compile now refuses such a block
(`_require_one_loss_concept` in `us_runtime/target_nesting.py`). The pinned
feed has one district file, written one way, so no target moves.

No narrow test goes: each one checks what the property does not (the
values after the rebase and aging, the period refusal with the restamp
register, the rows dropped without a control, and the share values that
`test_congressional_district_capital_gains_shares_conserve_the_control`
checks).

## Not a gap: partnership and S corporation income

The re-pin of 30 November 2026 also brought the 8 Table 1.4 rows of partnership and S corporation net income and
net loss (tax year 2023), beside the Historic Table 2 combined row (tax year
2022). The combined row is 7.4% above the income rows less the loss rows.
That is no conflict: a row binds the positive part of its variable on each
return, so the combined row binds the positive part of each return's sum of
the two. The four parts hold that quantity between their net ($1,078bn) and
the sum of the two income rows ($1,358bn), and the combined target ($1,158bn)
is inside that range. Every one of these rows binds.

## The county tier in the one call

Ruling 5 of 4 December 2026: the county facts file is read only when a mode
selects county rows. It stays a pinned file of its own
(`us/chronicle_county_facts.json`, 922 MB). Its ACS tables carry
margin-of-error rows, and in the main feed they raised the compile's peak
memory from 2.8 GB to 6.7 GB (13 November 2026).

So the compile takes the county facts as an optional input
(`compile_us_fiscal_target_registry(..., county_facts=...)`). Only a local
`state_county` run passes them. The run loads the file before the compile,
and the loader checks its digest before it parses a row, as before. With the
county facts, the one call adds two tiers below the state rows:

- **County SOI** (`state_soi_vs_county_file`). The return count and the
  adjusted gross income of a county are its share of its state's county
  facts times the broad Historic Table 2 state row, after that row took its
  national control. The bound of the district bridge applies.
- **ACS households** (`acs_households_state_is_the_county_sum`). The row of
  a county is its estimate, and the row of a state is the sum of its
  counties' estimates (decision 5).

A county row is a child, so it moves no row that the call makes without the
county facts. A property test holds this on generated registries
(`test_us_national_soi_nesting.py`). The `state_county` test of
`test_us_target_sets.py` holds it on the pinned inputs: the first 4,737
targets of the mode are the targets of `state`.

**The counties.** The counties of a leg are those of the ACS households
table (B11001_001E) of the county facts: each of its 3,144
county-equivalents once (the loader drops Puerto Rico). Before, they were
the counties of the ladder's county column. That column depends on a flag
(`--county-column`: the 2020 counties or the 2023 county-equivalents). The
run passes the ladder's county populations on that column to the compile,
and the population tier refuses a run whose counties are not the county
facts' counties, with the text of the code before. The households pass of
the code before refused such a run too.

**Periods.** A county SOI row takes its state row's period keys and ages by
its state row's aging factor, as a district row does
(`target_nesting.children_take_parent_periods`). Its `uprating_factor` is
its own `cross_grain_factor`. A households row is a count at the build
period, so the compile needs the build period to make it.

**What the local tool still does.** After the engine pass it gives each
county row its matrix row. The matrix row of a county SOI row is its parent's
stored row, restricted to the county's households. A households row counts
the households of its state or county. The hold-out records of the county
rows take `county_population` and `state_population` from the compiled
population rows: a county's population is its ladder share of its state's
Census total (see "The population tier in the one call").

**What moved.** On the pinned inputs `state_county` selects 14,218 targets:
the 4,737 targets of `state`, then 6,286 county SOI rows and 3,195 ACS
households rows (51 state rows and 3,144 county rows). Before, the mode
selected the 4,737 targets of `state`, and the tool made the county rows
after the selection. The county values move in the last bits: the compile
divides a state row before aging and ages the shares, and the tool divided
the aged state row. Their metadata moves:

- `cross_grain_value_before` and `cross_grain_factor` are read before aging;
- a county SOI row has no `soi_share_total_source_record_id`, and its
  `uprating_factor` is its own factor;
- the households rows carry the aging keys of the compile (`basis`,
  `aged_to`, `aging_factor` and `aging_factor_source`);
- the compiled rows carry no populations. The hold-out records carry them.

The block totals (`target_sum`) of the county SOI receipt are read before
aging. The other modes read no county facts, so none of their targets moves.

## The population tier in the one call

Decision 4 of microcosm#1760: the current Census estimate holds the state
level, and the ladder gave the shares below it. Since the ruling of 15
December 2026 on microcosm#2036 the ladder gives only the shares of the
counties, and each district's row is the sum of its ACS age bands. Before
decision 4, a local run
took each state's population from the 2020 PUMA ladder, and the national
build bound the Census PEP age rows of the same state, so the two products
bound two different state populations. Now both bind a Census estimate for
July 1, 2024, of the newest vintage that each compile holds. The local
compile holds the Vintage 2025 age groups (microcosm#1528), and the
national compile only the Vintage 2024 groups, so a state's total differs
between the two by -1.56% (District of Columbia) to +0.68% (New York), and
the US total by -0.03%.

A local run passes the ladder to the compile
(`compile_us_fiscal_target_registry(..., population_ladder=...)`): the
populations of the current plan's districts, those of the counties when the
run has the county geography, the ladder's count year and its sha256. The
national build passes no ladder, and none of its targets moves. With the
ladder, the one call adds these rows:

- **The state row** (`pop_state_SS`): the sum of the state's Census PEP
  age rows of the newest estimate that the compile holds
  (`pep_state_totals`): in a local run, which always compiles the Vintage
  2025 age groups, the sum of its fifteen groups; in a compile without them,
  the sum of its eighteen Vintage 2024 five-year groups. A compile with the
  ladder always holds the Vintage 2025 groups, since the district age bands
  that its district rows sum need them. It is a new state
  target (`new_state_target`), and every local mode selects it in place of
  the ladder's state total. The state rows of the run's sources name the
  estimate.
- **The district rows** (`pop_cd_SSDD`, by
  `pep_state_total_vs_acs_districts`): the sum of the district's ACS 2024
  1-year age bands (S0101) as the district age tier nests them in its
  state's age groups (see "The district age bands" below; the ruling of 15
  December 2026 on microcosm#2036). So a district's row and its age rows
  agree, which the district's ACS share of the state row would not: the age
  tier gives each interval of a state its own factor. The compile nests the
  bands before the one call
  (`fiscal_targets._nest_district_age_bands`), and a run that passes the
  ladder without the bands is refused.
- **The county rows** (`pop_county_SSCCC`, by
  `pep_state_total_vs_ladder_counties`): the state row times each county's
  share of the state's ladder counties, when the run passes them.

The county bridge declares its years (`year_relation`): the state rows are
of 2024, and the ladder's counts of 2020 give only shares. Its factor is
the state row over the sum of the ladder's counties of the state. The bound
is a shift of +0.25 and -0.20 around one, and a state outside it refuses
the compile: a factor that far from one means that the two sources no
longer count one population. On the pinned feed and ladder the Vintage
2025 states hold 340,003,797 people and the ladder 331,449,281. The county
factors of the 51 states are from 0.9853 (West Virginia) to 1.0880 (Idaho),
with a median of 1.0183, for both county columns.

The district bridge declares no year relation: its lower rows are levels of
the state rows' year, not shares of another year. A state's district rows
sum to its total by construction, since the district age tier divides the
state's age groups among the bands, so the factor is one; the bound is the
closure tolerance, a shift of 1e-9, and a factor off one means bands that
were not nested in that state's groups. On the pinned feed the factors are
0.9999999999999998 to 1.0000000000000002, and each district row is the sum
of its eighteen bands to the last bits (a relative 4e-16 at most). Against
the ladder's shares of the same state totals, the median district row moves
by 1.49% (1.51% over the 429 districts of states with more than one), 37
districts move by more than 5%, two by more than 10%, and the largest by
14.8%. The rows that rise gain 3,570,181 people, and those that fall lose
as many. A district's ACS total carries the survey's sampling error, which
the ladder's 2020 census counts did not; a household's district within its
PUMA still comes from the ladder.

The rows are children, so they move no row that the call makes without the
ladder. A property test holds this, with the sums and the shares, on
generated registries (`test_us_national_soi_nesting.py`), and refusal tests
hold the district rows to their nested bands. On the pinned
inputs the county rows are those of the code before, to the last bits, when
that code divides the same Census state totals
(`test_us_target_nesting_county.py`).

Each mode selects the population rows of the run's geographies, with one
declared clause for each level (`population_state`, `population_cd` and
`population_county` in `us/spec/target_sets.yaml`). The `built` clauses of
the population rows are gone, so no mode builds rows of its own. The local
tool takes the rows and their values from the compile, and makes each row's
matrix row from the households, as before. The ladder's levels are held to
the declared clauses and to the levels of the two bridges when the
construction file loads
(`local_target_construction.require_declared_population_levels`).

No count moves. The values of the population rows of a local run move, and
so do the registry and role digests of every local mode. Which age bands a
local build binds stays with microcosm#1531: that is selection. At
microcosm#2036 no count moves either: the values and sources of the 436
district rows move, and with them the registry and role digests of `full`,
`state` and `state_cd` and the versions of `state` with its population rows
([US target sets](us-target-sets.md)). No other compiled row moves.

## The district age bands (microcosm#1731)

The local compile holds the ACS 2024 1-year age bands of each
119th-Congress district (table S0101) as shares of its state's Census
Vintage 2025 age groups for July 1, 2024 (`district_age_band_targets`,
which needs `state_age_band_targets`; the ACS local release sets both, and
the national build neither). The two sets of bands do not share all their
edges. S0101 has eighteen five-year bands, from 0 to 4 up to 85 and over;
the Vintage 2025 groups are fifteen: single years to 4, then 5, 6 to 11,
12 to 17, 18 to 24, ten-year groups from 25 to 64, 65 to 74, and 75 and
over. They meet at eight intervals, the edges that both have: 0 to 4, 5 to
24, 25 to 34, 35 to 44, 45 to 54, 55 to 64, 65 to 74, and 75 and over.

For each state and interval, the district bands in it divide the sum of the
state's groups in it (`target_nesting.nest_district_age_bands`, the declared
pass `pep_state_age_groups_vs_acs_district_age_bands`): one bridge for each
interval, with the state's groups of the interval as its higher targets. So
each band takes the factor of its state and interval, and names its state's
groups of the interval, youngest first, in `cross_grain_parents`. The
compile runs this pass before the one call, since a district's population
row is the sum of its nested bands (microcosm#2036; see "The population
tier in the one call"). The pass refuses:

- bands or groups of a state that do not run from 0 without a gap or an
  overlap;
- bands of a state with no groups;
- a district of the plan with no band;
- a factor outside the declared bound, a shift of +0.25 and -0.20 around
  one: a factor that far from one means that the two sources no longer
  count one population.

At the end of the compile, each block of a state and interval adds up to its
groups (`district_age_block_closure`, to 1e-9).

On the district feed (Chronicle `00151520` with S0101 in its scope; [the
re-pin page](us-chronicle-feed-repin.md)) the local compile holds 7,848
bands: eighteen in each of the 435 districts and DC's seat, which the
Census Bureau numbers 98 and the households carry at 00. Puerto Rico's 18
rows leave, since it has no state row. The 408 blocks (51 states times 8
intervals) close. The factors are 0.9349 to 1.1172. Their medians by
interval are 1.0104 (0 to 4), 1.0008 (5 to 24 and 25 to 34), 0.9715 (35 to
44), 0.9837 (45 to 54), 0.9936 (55 to 64), 1.0151 (65 to 74) and 1.0461 (75
and over).

The modes `full` and `state_cd` keep the bands in the clause `age_cd`, which
`--families age` turns on with the state groups; the other local modes leave
them out on purpose ([US target sets](us-target-sets.md)). A band is a
direct engine row: it counts, in each household of its district, the
persons of its ages. A known gap of the declarations records that no
surface selects both the bands and the Vintage 2024 state rows
(`district_acs_age_bands_and_state_vintage_2024_age_rows`, microcosm#1531).

## Metadata keys and receipts

A row that the operator reconciles keeps the operator's keys. A UK row and a
US row have the same ones.

| Key | What it holds | The key before |
|---|---|---|
| `cross_grain_parent` | The name of the control row | `state_cd_parent_target_name`, `state_county_parent_target_name` |
| `cross_grain_value_before` | The row's value before the pass | `state_cd_cd_file_value`, `state_county_source_value` |
| `cross_grain_factor` | The factor of the row's leg | `state_cd_rebase_factor`, `state_cd_level_bridge_factor` |
| `cross_grain_control` | What reconciled the row: a bridge id, or `exact_signature` | `state_cd_parent_basis`, `state_cd_level_bridge_sibling` |
| `cross_grain_members` | The counties that a combined cell stands for | `state_county_cell_members` |
| `cross_grain_parents` | The names of the control rows of a row whose control is their sum, lowest band first; such a row has no `cross_grain_parent` (microcosm#1731) | none |

These old keys have no new one, because another place holds the value: the
parent's value and the sum of the rows (the parent row, and the operator's
receipt), the share of a county row (its value over its parent's), the
vintage rule and the basis of a combined cell (the declaration and the
receipt).

The readers of the keys read the new ones: the loss weights
(`us_runtime/target_loss_weights.py`), the hold-outs and their pro-rata
baselines, and the county reports. The dated runs under `experiments/` read
registries of their own date and are not changed.

Receipts:

- **The surface receipts** (`soi_surface` in `materialize_rss.json`, and
  `county_surface.json`) keep their counts, drops and summaries. Each one
  names its bridge under `bridge`, with the bound and the legs that the
  bound unbound. The district receipt also gives the factors under
  `factor_by_measure` and the paired ids under `paired_measure_ids`. Since
  the one call over the SOI levels the district receipt is the compile's
  (`historic_table_2_state_vs_district_file`); the local tool copies it and
  counts the rows of its own mode. The two county receipts are the
  compile's too (`state_soi_vs_county_file` and
  `acs_households_state_is_the_county_sum`), and the tool writes them to
  `county_surface.json`.
- **The operator's receipt** goes to `target_nesting.json`, which the
  materialize stage writes beside its other files. It holds one entry for
  each pass: the pass id and the operator's receipt (each
  group and each leg with its control, its old and new totals and its
  factor). No stage reads the file, and it is not in the run identity.

## A target's adjustments, as typed data

In the compile, each target holds its source value and its rescales, in
order (`microcosm.build.target_adjustments`, step 3 of the review of
microcosm#1791). A rescale (`Rescale`) has:

- its rule: the bridge, partition, uprating index or aging model that gave
  the factor;
- its factor;
- its control: the row that it rescaled the target to, or the series of an
  aging factor;
- its denominator, where the rule has one: `PublishedTotal` for the own
  total of a national leg, `SumOfRows` for the rows of a block or of a
  partition cell;
- the period at which it leaves the value, or none.

The rules:

- **One control, then aging.** A target takes at most one control and then
  at most one aging. "A row takes one control" is one check of the typed
  record (`adjust`, `with_period`). The plan of a national pair and the
  period steps of the bands and of the district and county rows no longer
  check it themselves.
- **The record.** A pass gives each rescale the metadata that records it:
  the keys of the table above, the `uprating_*` keys and the aging keys.
  `adjust`, `made` and `with_period` write it when the pass applies the
  rescale, so every registry and receipt keeps its bytes. At the end of the
  compile, `saved` gives the plain targets that a registry saves.
- **The period of a value.** Aging, the period contract, the period steps
  and the restamps read it from the typed control
  (`target_aging.rebased_period`). A restamp corrects the control's period
  with `with_period(..., correct=True)`. A plain target, from a saved
  registry or one that a test writes, has only its keys, and these readers
  read its `uprating_*` keys.
- **New rows.** A county, population or ACS households row and a derived
  CHIP or APTC row hold their own source value. A row made from another
  target (`replace(parent, ...)`) takes none of that target's record. The
  FSA plan's values are the sources of its rows.

The keys are written when a pass applies the rescale, not only when a
registry is saved: readers outside the compile read them from targets in
memory (the loss weights, the monetary binding, the local surface tools),
and tests read them from the output of one pass.

On the pinned feed, the registries and the nesting receipts of four
compiles keep their bytes: national, unaged with the waiver, with the FSA
student loan targets, and local with the county facts and the ladder.

## What differs from the code before

This section is about the move to the operator (Stage A, steps 1 and 2),
which kept every value. The feed re-pin then changed values by design: see
"What changed at the feed re-pin". On valid data the rows of the move and
their values were the same. These things differ.

1. **Keys and receipt fields**, as above. So the bytes of the `state_cd`
   registry, roles and receipts moved, and their pins were measured again.
   `test_us_target_nesting_district.py` holds each row of that surface on the
   pinned feed to the bits of its old value.
2. **Refusal texts.** A refusal that the operator makes has the operator's
   text: a leg that does not hold its members, a sum of zero under a control,
   opposite signs, a county with no state.
3. **One check is gone:** that the district file's own state row is the sum
   of its district rows within `1e-6`. Row 4 of the compile scales the
   district rows to that state row before this pass runs, so the sum holds.
   What this leaves open: for the six concepts that only the district file
   has, the district file's state row is the control (2,562 district rows on
   the pinned feed). This pass does not check that row 4 ran. If it did not,
   district rows that do not sum to their state row would be divided from it
   without a refusal. On the pinned feed 22,236 district-file district rows
   carry row 4's marker; the 436 that do not are a measure that is never
   bound. After the feed re-pin those six concepts take a Historic Table 2
   parent, and the bound of the bridge then guards them.
4. **One refusal is new:** a concept that takes its state parent from
   Historic Table 2 in some states and from the district file in others. The
   old code accepted that. It does not occur on the pinned feed.
5. **With the bound turned off** (only tests do that), a concept whose
   Historic Table 2 level is zero in every state keeps district rows of
   zero. The old code dropped them, because such a concept has no median
   factor.
6. **One rule is new for the county SOI rows:** the bound of the county
   bridge. The code before had none. It unbinds no leg on the pinned inputs.
7. **Three cases that the oldest code computed are refused**, as since the
   first move to the operator: a block whose rows sum to a value that is not
   zero but is below `1e-9` of its control, a county SOI block under a
   negative state row, and a control of `-0.0`. None occurs on the pinned
   feed.
8. **A band of 2.0 or more is refused.** The old code accepted any band.
   No command-line flag sets the band, so only a test or a direct caller can
   meet this.

Two refusals of the old code were lost when the passes moved, and came back
with the operator's text: a district block that lacked a district while its
level bridge was distrusted, and a district row that appears two times. The
first went with the level bridges at the feed re-pin; the second stays.

## A run that is resumed across this change

A materialize stage of older code wrote targets with the old keys. A later
stage of this code would read no parent, no value before and no factor from
them, without an error. So a later stage refuses such files and names the
cure: run `--stage materialize` again.

- The checkpoint loader refuses a `target_registry.json` or a
  `target_roles.json` that holds a key with the prefix `state_cd_` or
  `state_county_`.
- The finalize stage refuses a district receipt in `materialize_rss.json`
  that holds `rebase_factor_by_measure`, `factor_band` or
  `internal_consistency`.

## What runs in CI, and what does not

The Tests workflow has no feed, no ladder and no county facts file. So these
proofs skip there. They run where `MICROCOSM_US_CHRONICLE_FACTS`,
`MICROCOSM_US_PUMA_LADDER_ARTIFACT` and `MICROCOSM_US_CHRONICLE_COUNTY_FACTS`
name the pinned files:

- the pinned bytes of the three surfaces without county rows, `full`, `state`
  and `state_cd` (`test_us_acs_local_surface_bytes.py`);
- the district rows of the pinned feed against the rule, with their counts
  (`test_us_target_nesting_district.py`), and the ACS district age bands of
  the local compile against theirs (`test_us_target_nesting_district_age.py`);
- the county rows of the pinned inputs against the old code, to the last
  bits, the compiled county rows against them, and their pins
  (`test_us_target_nesting_county.py`);
- the coverage of the pinned feed's compiled registry
  (`test_us_cross_grain_coverage.py`);
- the thirty-four pairs of the national-to-state pass on the pinned feed, with
  their factors (`test_us_national_soi_nesting.py`);
- the counts and the versions of the compiled registry and of each target set
  (`test_us_fiscal_targets.py`, `test_us_fiscal_target_registers.py`,
  `test_us_target_sets.py`), and the state bands of the pinned feed
  (`test_us_soi_state_agi_bands.py`).

The US facts feed workflow (`.github/workflows/us-chronicle-feed.yml`)
rebuilds both facts files and runs these tests on them. It does so only for a
pull request that changes a pin, a scope, the feed builder or the workflow.
It has no ladder, so these tests skip even there:

- `test_pinned_feed_local_surface_bytes_are_unchanged`
  (`test_us_acs_local_surface_bytes.py`);
- `test_the_pinned_county_rows_are_the_old_rows`,
  `test_the_compiled_county_rows_are_the_tier_rows` and
  `test_the_pinned_county_rows_have_their_pinned_bytes`
  (`test_us_target_nesting_county.py`);
- `test_pinned_feed_local_state_mode_with_ladder_population`
  (`test_us_target_sets.py`).

So CI stays green when a pull request breaks one of the ladder tests. It also
stays green when one breaks another of these proofs without changing a pin, a
scope, the feed builder or the workflow. Run these ten files with the three
variables set before a merge. CI does run the old code against the
new code on seeded random county inputs, the district rule on seeded random
district inputs, the bit-for-bit tests of the operator, and the
national-to-state pass on small registries: the pass alone, the pass in the
whole compile with a band and aging, and a county block under a state row
that took a newer national level.

## The county rows on the pinned inputs

`test_us_target_nesting_county.py` reads the real inputs when three
environment variables name them: `MICROCOSM_US_CHRONICLE_FACTS` (the pinned
feed), `MICROCOSM_US_PUMA_LADDER_ARTIFACT` (the pinned PUMA ladder) and
`MICROCOSM_US_CHRONICLE_COUNTY_FACTS` (the pinned county facts file of
`us/chronicle_county_facts.json`, 922 MB). Without them the three tests skip.

On those inputs the county passes give the rows of the code before, with
the same values to the last bits (the operator's own rule replaced the
allocators at the feed re-pin). The county population rows are the
population tier's: the code before gives the same rows when it divides the
same Census state totals.

| Pass | Rows |
|---|---|
| County population, 2020 counties | 3,143 |
| County population, 2023 county-equivalents | 3,144 |
| County SOI (return count, adjusted gross income) | 6,286: two for each of 3,143 cells. One cell stands for Kalawao and Maui |
| County households | 51 state rows and 3,144 county rows |

The compile makes the county SOI rows and the households rows of a county
run (see "The county tier in the one call"). Its rows are those of the
passes above on the aged state rows, with the same parent, value before,
members and receipts, and values within a relative 4.5e-16 (the test holds
1e-12). The same test file pins the bytes of the compiled rows and of their
receipts.

The county SOI bridge declares the bound of the district bridge (ruled 27 Nov
2026). Its factors (the state row over the sum of the county facts) were
measured on those inputs:

| Measure | Legs | Median factor | Lowest and highest, as a ratio to the median | Legs outside 0.8 to 1.25 |
|---|---:|---:|---|---:|
| `adjusted_gross_income` | 51 | 1.0911 | 0.997 to 1.038 | 0 |
| `return_count` | 51 | 1.0041 | 0.9995 to 1.0002 | 0 |

The medians are gaps that every state has. A state row carries the factor of
the national-to-state pass (1.0034 for adjusted gross income and 1.0041 for
the return count), and an amount is then aged from tax year 2023 to the
target year (1.0872); a count is not aged. Without the pass and the aging,
the medians are 1.0001 and 1.0000: the county file and Historic Table 2 of
tax year 2023 give about the same state totals. The states farthest from the
median are Arkansas (1.038) for adjusted gross income and South Dakota
(0.9995) for the return count. So the bound unbinds no county leg on these
inputs, and it changes no county value.

These are the inputs of tax year 2023 (microcosm#1760). On those of tax year
2022 the medians were 1.1246 and 1.0059, the states farthest from the median
were Montana (1.052) and Wyoming (1.038), and the bound unbound no leg there
either.

## The coverage test

`test_us_cross_grain_coverage.py` reads the declaration. With the pinned feed
it compiles the registry and checks these things:

- each family at a level below `country` is covered by a selector, a derived
  control, a same-measurement entry, a partition, a relation, a local route
  or a known gap;
- each role that the top level and a lower level both hold is named: by a
  relation of its own, or by a derived control or a known gap that lists the
  role. A family is covered as a whole, so without this a new
  role in a covered family would pass unseen. On the pinned feed twelve roles
  are at two levels: ten have a relation (SNAP, Medicaid, CHIP, TANF, the
  two premium tax credit roles of Historic Table 2 and the two roles of the
  CMS Marketplace file), the national-to-state pass lists one (the general
  SOI role), and a known gap lists one (the Census age rows). The two
  CMS Marketplace roles came with microcosm#1905, which makes a US row as
  the sum of the 51 state rows: this test found them as roles with no
  relation, and the declaration now names them;
- no declaration names rows that are gone;
- each active partition has a member among the rows of its family and grain
  (a row whose `cross_grain_control` is `<partition id>#<n>`). The check
  ignores `pub_1304_national_agi_classes` when national classes are off.
  When they bind, the state AGI partition must also have members;
- no `subset` part is larger than its whole beyond the declared
  `max_excess`, and each whole is one positive row.

What it does not prove: that a partition holds every row it should (it
asks for one member), and anything about a row with no ledger level in
its metadata. The rows that a pass makes are such rows, and their pass
declares them.

The test reads one compile: that of the ACS local release, which keeps the
premium tax credit rows of Historic Table 2. The national compile drops those
rows where the CMS Marketplace rows replace them (microcosm#1905). So in the
national compile the two Historic Table 2 relations have no rows, and this
test does not read that compile.

It is a test of the declaration. It refuses nothing in a build and it is not
a release gate.

## The UK

The UK graph hashes `cross_grain.py`. The edits to that file make the UK
target nodes, and every node after them, compute again on the next UK run.
The outputs are the same: `test_cross_grain_reference.py` compares the
operator with the file on main, bit for bit, on 400 seeded surfaces and on
every call of the operator's own tests, and it pins the list of definitions
that the branch changed or added. The UK declares none of the new options. No UK kernel
reads `cross_grain_controls`.

One UK node is keyed more widely: the gate battery. Its implementation hash
covers every module that its bindings reach by an import statement, and that
closure already holds the US compile (`us_runtime.fiscal_targets`) through the
package's imports. Since decision 2 the US compile imports the operator, its
row-level pass, the US declaration reader and the US adapter, so the closure
holds those four modules too (243 to 247 modules). An edit of one of them makes
the gate battery compute again on the next UK run, as an edit of the US compile
already does. Its outputs do not change.
`test_the_batterys_binding_identity_adds_only_the_leaf_and_its_imports` lists
the four. Since decision 4 the US adapter makes the population rows with the
shared ladder population specs (`ladder_population_targets`) of the declared
US ladder (`us_runtime.local_target_construction`, which imports the shared
hold-out declarations of `target_holdouts`), so the closure holds those
three modules too, and the same test lists them. Since the typed
adjustments (step 3 of the review of microcosm#1791) and the invariant check
(step 5), the US compile imports the shared `target_adjustments` and
`target_invariants`, so the closure holds those two modules too, and the same
test lists them. Since the generated feeds (step 6), the district tier reads
the concept identity of the local loss (`us_runtime.target_loss_weights`,
which imports the shared `calibrate.target_loss_rules`), so the closure holds
those two modules too, and the same test lists them. No UK value moves.

## Not done yet

- a source row that a district file gives twice: the crosswalk adds it into
  its district before any check sees it, for every district measure;
- the district mortgage interest rows: which variable column A19300 binds;
- the ACS district households (B11001): the feed has them since the
  district re-pin, and they compile to no target yet (microcosm#1731). The
  ACS district age bands are in (see "The district age bands");
- the US totals of the Historic Table 2 state rows of the earned income
  credit by number of qualifying children (fix 3). The feed has the US count
  for three or more children (the Historic Table 2 US spreadsheet), which
  leaves beside its Table 2.5 cell, and none for zero, one or two. The
  choices: a Chronicle read of the US spreadsheet's
  cells, the sum of the states, or the rows as they are with a known gap.
  Until the choice, a known gap with a review date holds them
  (`state_eitc_rows_by_qualifying_children`);
- the loss of the local release reads `income_range=all` and an absent
  `income_range` as two concepts, where the compile reads them as one. The
  compile refuses a district block written both ways (see "Generated
  feeds"); a loss that read a filter that restricts nothing as no filter
  would take it.
