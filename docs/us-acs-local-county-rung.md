# ACS local county calibration rung

This implements microcosm#922 item 1: an optional county rung on the US
ACS local release line. County logic lives in
`tools/us_acs_local_county_surface.py`; the release driver and district helper
only call its hooks. The production surface (`--geographies state,cd,county
--soi-mode state_county`) trains on county population, public IRS SOI county
shares and ACS county households, scores four held-out ACS county families,
gives every county a reliability grade, and moves a few same-PUMA households
into any county the staging frame leaves empty.

Since microcosm#1760 the three share mechanisms of the rung (county
population, county SOI shares, county households) run on the shared
cross-grain operator, through `us_runtime.target_nesting`, with their choices
declared in `us/cross_grain_declarations.json`. The metadata keys and the
receipts changed with microcosm#1760: the rows carry the operator's
`cross_grain_*` keys. Since the follow-up PR to microcosm#1791, the county
SOI shares and the county households are compiled targets. A `state_county`
run passes the county facts to the target compile, which makes those rows
in its one call over the SOI levels, before the mode selects its targets.
The compile divides a state row before aging, so the county values moved in
the last bits. Since decision 4 of microcosm#1760 the county population rows
are compiled targets too: the run passes the PUMA ladder to the compile,
and each county row is the ladder's share of its state's Census total. The
tool gives the county rows their matrix rows after the engine pass. See
[US target nesting](us-target-nesting.md), "The county tier in the one
call" and "The population tier in the one call".

## Plan and invariants

- Population measures are household size times county membership. The
  ladder's county populations give only shares: the compile divides each
  state's Census PEP total by them.
- County SOI targets use within-state county fact shares of an already
  materialized state concept. County measures split that state's stored sparse
  row, so they require no additional rules-engine columns.
- Every household belongs to exactly one county within its state for each
  concept; county rows reconstruct the state row. County population targets
  and each SOI concept's targets sum to their state target.
- Missing counties, facts, or household support are reported and refused.
  Only an explicitly capped smoke may continue with missing support.
- Holdout roles are deterministic given their salt. Scoring compares held-out
  county targets with state target times county population share.
- ACS household county rows sum to new ACS state household targets. The four
  ACS validation families never enter the loss, the target registry, the
  matrix or the weights.
- Minimum support never moves a household into a county that already has
  one, except to give a county's SOI rows support (below), never changes a
  household's state or PUMA, rewrites only the county columns, moves exactly
  the configured number of households into each county it fills (or none),
  never leaves a donor county without a household whose AGI is nonzero, and
  is deterministic.
- Kalawao (`15005`) shares one declared SOI cell with Maui (`15009`) for the
  SOI families only; any other county missing from SOI is refused.
- Reliability reports show supporting rows, distinct source households, Kish
  ESS, training and holdout error. At fixed error, increasing ESS cannot worsen
  the grade. Missing holdout evidence is explicit.

Engine-free fixture and Hypothesis tests cover these invariants. No full
materialization, release build, publication, or annual projection is performed
as part of this implementation. The county rung applies to the base-year
ACS local calibration; 2026/2027 outputs still need the separate annual
projection and acceptance path.

## Surface and evidence

`--geographies state,cd,county` adds county population constraints; `cd` is
optional. `--soi-mode state_county` keeps the existing `state` administrative
surface and adds the county SOI children and the ACS households rows that the
compile makes from the county facts. It requires both `state` and `county`
geographies and `soi` in `--families`. It does not add district SOI constraints.
The county column is configurable with `--county-column`; its default is
`county_fips`. Household codes must be integer five-digit county FIPS and must
agree with each household's `state_fips`.

The population measure is `household_size * 1[county]`. The tool sums the
ladder's `county_overlap_population` by `county_overlap_county` and passes
those county populations to the compile. The compile scales each state's
counties to that state's Census PEP total, the sum of its age rows of the
newest estimate that the compile holds (in a local run, the Vintage 2025 age
groups of microcosm#1528): each county takes its ladder population times the state total over the
sum of its state's ladder populations (the shared cross-grain operator's
rule; decision 4 of microcosm#1760). A state whose factor is outside a shift
of +0.25 and -0.20 around one refuses the compile. Census PEP county facts
are useful future evidence, but do not replace the ladder's shares.

County SOI shares use the same measure and source period as an unsliced,
all-return state parent:

```text
county share = county source value / sum(county source values in its state)
county target = existing state target * county share
county measure row = existing state CSR measure row * 1[county]
```

The source package currently carries two eligible concepts. Both already have
state parents, so the additional engine-column count is zero. `state_county`
requires both concepts, complete county facts and matching state parents for
every state, even when an entire concept or parent block is absent:

| Source measure ID | Concept | Unit |
|---|---|---|
| `return_count` | `irs_soi.individual_income_tax_returns` | count |
| `adjusted_gross_income` | `us:statutes/26/62#adjusted_gross_income`, source concept `irs_soi.adjusted_gross_income` | USD |

Chronicle has already converted the AGI publisher values from thousands of USD
to USD in the county facts file; the county rung does not apply another scale factor. It refuses
duplicate facts, negative or nonfinite shares, zero share denominators,
incomplete county inventories, incompatible boundaries, and missing or
ambiguous state parents. No unsupported concept receives a new engine measure.
A state whose factor (its state target over the sum of its county source
values) is more than 1.25 times its measure's median across states, or less
than 0.8 times it, loses its county rows of that measure: the receipt names
it under `bridge.unbound`, and its state target stays. This is the declared
bound of the county bridge in `us/cross_grain_declarations.json`, the same as
the district bridge's (see [US target nesting](us-target-nesting.md)). On the
pinned county facts no state is outside it.
Full runs also require the ladder to declare all 3,144 county-equivalents;
matching omissions from both ladder and SOI cannot pass as a complete release.
The counties of each block are those of the ACS households table
(B11001_001E) of the county facts. The compile refuses a run whose ladder
counties are not these counties.
An ACS county family can later provide child targets with the same state-parent
metadata and reuse the row splitting, roles, and diagnostics interfaces. That
extension must declare its own measure semantics and complete county inventory.

Holdout assignment hashes whole `state × concept family` blocks with the salt,
so sibling county targets in a state never reveal a held-out county share
through their sum. Population rows remain training constraints. The defaults
are `--county-holdout-fraction 0.1` and
`--county-holdout-salt acs-local-county-v1`. The report compares calibrated and
design-weight estimates against held-out county targets, alongside the
pro-rata baseline `state target * county population / state population`.

A state keeps at most one held family: the county pass in
`us/local_target_construction.json` declares `held_unit_cap` (one held unit
for each `state_fips`). When more of a state's blocks draw below the fraction,
the block with the lowest draw stays held and the others train. Each block
draws from its own salted hash, so without the cap one state can lose every
family: on 5 December 2026 the draw held all three of New York's families and
two of Washington's, and New York's 62 counties trained on their population
rows alone. With the cap the same draw holds 15 blocks and 889 rows instead
of 18 blocks and 1,052 rows. Keeping the lowest draw keeps the holdout nested:
a block held at one fraction stays held at any larger one. The cap counts only
the blocks the pass draws, so county rows the pass skips never count. The run
identity's `county_holdout` records the cap under `held_unit_cap`, with the
blocks it returned to training and their rows. The district holdout has no
cap.

`county_support.json` names unsupported counties before materialization.
`county_surface.json` records the SOI reconciliation or its refusal reason.
A county with no household support is refused unless both
`--allow-partial-geography` and a development `--sample-fraction` below 1 are
explicitly supplied. Positive SOI targets with no nonzero household measure
are also reported and refused outside that smoke exception. The exception
does not excuse missing source facts or mismatched county boundaries, and
development samples cannot be packaged as releases.

A county IRS SOI row can be empty although the county has households: every
household's measure is 0 (for example AGI), and the state row stores no zero.
Such a row is refused as above. Minimum support gives every county's SOI rows
support (below), and `tools/check_us_acs_county_agi_support.py` lists, before
R2, the counties whose AGI row would still be empty. The County Files proof of
concept (microcosm#1647) dropped such rows with `--county-drop-empty-soi-rows`.
That flag is removed (microcosm#1661): calibrate, finalize and package refuse a
run identity that records it, and the checkpoint must be materialized again.

Calibration writes schema-3 `county_reliability.json` and a flat
`county_reliability.csv` next to its calibration outputs, and packaging
publishes both (the CSV is refused unless it is the flattening of the bound
JSON report). Each county reports its
supporting household rows, distinct `(household_spine, household_source_id)`
pairs when available, and training/holdout target counts and mean/maximum
absolute relative errors. `kish_ess` aggregates final weights by those source pairs within each
county before calculating ESS; grades use this source ESS. `kish_ess_rows`
separately labels physical-row ESS, including clones. For example, 200 equal
donors each split into two clones have source ESS 200 (grade B at adequate fit)
and row ESS 400; cloning cannot earn grade A. Missing or null source provenance
makes source ESS unavailable and the grade U. The report binds the run identity,
calibrated weights, and configured county column. Unsupported smoke counties
remain explicit with zero support and grade `U`. ACS group-quarters records
count toward neither household support nor household ESS; a county with only
those records remains `no_support` and grade `U` in a smoke run.

For each target, relative error is
`abs(estimate - target) / max(abs(target), 1)`. The grade uses the maximum error
across all of the county's training and holdout targets and, in a
`state_county` run, its four ACS validation errors (see below), so every
county with households has holdout evidence. Each cell records the
validation errors beside the pro-rata baseline errors, the error that set the
grade (`grade_error`, `grade_driver`) and a `status`: `supported`,
`minimum_support` (a county filled by the support step, graded normally) or
`no_support`. The A/B/C/D thresholds are **provisional** and recorded as such
in the report.

| Grade | Minimum source Kish ESS | Maximum error |
|---|---:|---:|
| A | 400 | 0.10 |
| B | 100 | 0.20 |
| C | 30 | 0.50 |
| D | otherwise, with holdout evidence | otherwise |
| U | any | no county holdout or source-identity evidence |

Rules are evaluated from A through C, then D; a county without holdout evidence
receives U even if its training fit is good, as does a county without source
identity. Without `--soi-mode state_county` there are no validation families,
so a 10% block holdout can leave many counties ungraded. With it and complete
source identity, only a county with no supporting household can be U. At
fixed error, raising ESS cannot worsen a grade.
These are report-only evidence grades;
Kish ESS is not a county standard error or a guarantee of unbiased estimates.

## New York City place shares (microcosm#1995)

Add `ny_place_shares` to `--families` to split six New York Historic Table 2
state targets sourced from tax year 2023 into New York City and the rest of
the state. The family
requires `--soi-mode state_county`, `soi` in `--families`, and the separate
pinned DTF file at `--ny-place-share-facts` during materialization. The
family is off by default. The County Files January builds need a measured
run with this family before they can enable it.

The shared cross-grain operator allocates each existing state target using
tax year 2024 shares from the New York Department of Taxation and Finance
(DTF), Personal Income Tax Filers Summary Dataset 2 for full-year residents.
The state join uses geography ID `0400000US36`. The sources use different
geography vintage labels. DTF bands on New York AGI and Historic Table 2
bands on federal AGI, so the mapping is approximate.

| Historic Table 2 federal AGI band | DTF New York AGI ranges |
| --- | --- |
| $200,000–$500,000 | $200,000–$249,999 plus $250,000–$499,999 |
| $500,000–$1,000,000 | $500,000–$999,999 |
| $1,000,000 and over | $1,000,000 and over |

For each band, the city takes the five boroughs' sum divided by the
published All Places total, separately for return count and federal AGI.
The remainder includes DTF's Other Places and suppressed non-borough
cells. The facts file also holds New York AGI amounts and taxable income.
No target and no check reads them.

The two children are county-rung cells. Their `cross_grain_members` list
contains the five borough FIPS codes (36005, 36047, 36061, 36081, 36085) or
all other New York county codes from the ladder. The matrix splits the
existing state rows using these lists, so it needs no additional engine
columns. Under the default loss rule the two cells share a loss budget per
band and measure in their own family. Both train and stay out of the county
holdout draw and cap.
`county_surface.json` records the shares and `run_identity.json` records
the selected families and the DTF pin receipt when enabled.

### The place-share facts file

`--ny-place-share-facts` takes a facts file built with the feed builder and
the place-share scope, `us/chronicle_ny_place_share_facts_scope.json` (scope
name `us_ny_place_share_facts`):

```bash
uv run python tools/build_us_chronicle_feed.py --scope packages/microcosm-build/src/microcosm/build/us/chronicle_ny_place_share_facts_scope.json --chronicle-root <clean Chronicle checkout at the scope's commit> --chronicle-command "uv run --frozen --python 3.13 chronicle" --out <dir> --skip-artifact
```

The build writes `<dir>/consumer_facts.jsonl`: 992 rows, SHA256
`cea379f20753d901c29001795d618cc3377bece6ae1bb97ae5e553852591b4e6`. The pin
beside the scope, `us/chronicle_ny_place_share_facts.json`, names those
bytes, the row count and the Chronicle commit. The tool takes no digest flag
for this file: `load_ny_place_share_facts` refuses a file whose digest or row
count is not the pin's before it parses a row, then refuses a row outside the
scope's four (record set, period) pairs or on a row contract the pin does not
name.
[The re-pin notes](us-chronicle-feed-repin.md#the-new-york-place-share-facts-pin-microcosm1995)
say why the file is separate and how it relates to the main feed pin.

### What the family changes in a run that turns it on

- **Later stages.** Only materialize reads `--ny-place-share-facts`. It
  writes the families and the facts receipt to the run identity and the
  twelve rows to the checkpoint. Calibrate solves the checkpoint's rows and
  records the identity's families, whatever `--families` it is passed.
  Calibrate, qa, finalize and package refuse `ny_place_shares` in
  `--families` on a checkpoint materialized without the family. The refresh
  recipe carries `--ny-place-share-facts <ny-place-share-facts.jsonl>`, a
  placeholder like `<county-facts.jsonl>`.
- **Loss weights.** Under the default `--target-weight-rule concept_budget`,
  each band and measure has one budget, shared by its two cells. Under
  `level_family_equal_sqrt_count` the twelve rows are a fourth county-level
  family beside `irs_soi`, `acs_households` and `census_population`. That
  rule gives every family of a level the same share of the loss, so each of
  the three existing county families loses a quarter of its share and the
  twelve rows together take a share equal to each of theirs. No run has
  measured that combination.
- **Loss cap.** Under the default `--county-target-loss-cap-scope run` every
  row has the same cap. Under `county_rows` the twelve rows take the county
  rows' cap, while the state band rows they split keep `--target-loss-cap`.
- **Holdout.** The twelve rows train under every salt. Under the default
  salt and holdout fraction New York's held block is `acs_households`, with
  or without this family. A salt that holds New York's `return` or
  `adjusted_gross_income` block scores those held county rows against
  weights that trained on the city split of the same measure's state band
  rows from $200,000 up. Those band rows are part of the state total that
  the held rows divide.
- **Reliability grades.** A cell covers five counties or 57, so its
  training error says nothing about one county. The reliability report
  leaves the twelve rows out of each county's graded rows.

## ACS county families (microcosm#922)

A `state_county` run reads the ACS 2020-2024 5-year county tables from the
county facts rows already loaded for SOI (`surface.county_facts.rows`); it
never reopens `--feed` or the county facts file. Every family trains or scores
on estimates (`..._E`, `dimensions.statistic = "estimate"`) only. A margin of
error row (`..._M`) is carried beside its estimate in receipts when it exists
and is never required: B01003 has 3,014 counties with estimates only in record
set `group_0` and 130 counties with estimates and margins in `group_1`. Each
table must name every county exactly once; duplicates, negative or nonfinite
estimates, a statistic that does not match the measure ID, a layout county
that differs from the row geography, a Puerto Rico row (state `72`) and
incomplete or unexpected county inventories are refused by name. Every
B19001 estimate and margin row must carry the expected income-bracket label,
including rows after the first county.

**Trained: `acs_households`.** Each state gets a new households target equal
to the sum of its counties' B11001_001E estimates, and each county a child
target that splits it by its public share. The shared cross-grain operator
gives each county its estimate times the state total over the sum of the
state's county estimates, with no rounding, so the children sum to the parent
within the operator's closure tolerance (microcosm#1760). These state rows are new state
targets: they move state household counts to ACS 5-year levels (the county
pilot, microcosm#1377, found the release 6.0% under ACS B11001 nationally).
The receipt records this as `new_state_targets`. The measure is 1 per
household in ACS's household universe, so ACS group-quarters records
(`TYPEHUGQ` 2 or 3) count as no household, as in the pilot
(`experiments/us-county-pilot-20261024/county_targets.py`,
`GROUP_QUARTERS_TYPES`). An ACS household without `TYPEHUGQ` 1, 2 or 3 is
refused, and so is a donor household that carries one. State rows each have
their own loss budget; county rows share one budget per state, as the SOI
county rows do (loss mapping `us_acs_local_county.v2`).

**Held out: four validation families.** These are scored after calibration
and never enter the loss, the target registry, its digest, the matrix or the
weights:

| Family | ACS estimates | Household measure |
|---|---|---|
| `acs_earnings` | B19061_001E | wages plus all self-employment, summed over the household's people |
| `acs_earning_households` | B19051_002E | households with nonzero earnings |
| `acs_household_income` (approximate) | B19025_001E | earnings plus the stored income inputs |
| `acs_household_income_distribution` (approximate) | B19001_002E-017E | households by approximate income bracket |

Earnings sum `employment_income_before_lsr`,
`self_employment_income_before_lsr`, `sstb_self_employment_income_before_lsr`
and `farm_operations_income` on every record. The pilot zeroed the last two
on ACS records because staging then stacked donor draws on SEMP
(microcosm#1380); materialize now refuses such staging, and the gate it runs
lets an ACS row's SEMP sit wholly on the SSTB leaf, so summing all four counts
SEMP once. Donor records also add `partnership_self_employment_net_earnings`,
which ACS SEMP counts (the gate keeps it zero on ACS rows). The income
approximation starts from the four leaves, not from earnings, and adds the
pilot's 22 other income inputs that staging stores plus `partnership_income`
and `s_corp_income` on donor records only, so donor partnership earnings,
mostly inside `partnership_income`, are not counted twice. The receipt lists
any input staging lacks. B19013 (median
household income) is a diagnostic only, never a target or a share; De Baca
County (`35011`) has no B19013 row and is listed as missing.

Each county is scored as a within-state share:

```text
target(c)   = M_s * public(c) / sum of public over the state's counties
pro_rata(c) = M_s * ladder population(c) / state population
```

where `M_s` is the state's total of the household measure under the final
weights. The design-weight diagnostic uses its own state total, so it also
measures within-state shares. The report gives each county's calibrated,
design-weight and pro-rata errors per family; the bracket family's graded
error is the L1 error over its 16 brackets divided by the county's bracket target total (at
least 1). Materialize
writes the public values (`county_validation.json`) and the household
measures (`county_validation_measures.npz`), and the run identity binds their
SHA256 under `county_validation`, so calibration scores exactly what
materialize saw.

## Minimum county support (microcosm#922)

A sampled staging frame can leave a small county with no household, or with
ACS group-quarters records only, which support no households-family target.
Only households in the household universe count as support. Before
calibration, `--county-min-support K` (default 3, 0 turns it off, at most 50)
fills each such county with exactly K households from the same PUMA, or with
none if K eligible households are not available (status
`insufficient_eligible_donors`, which the support check then refuses as
before). PUMAs are tried in order of their population overlap with the county.
Within a PUMA, households are ranked by the SHA256 of the key
`acs-local-county-support-v1`, the county and the household ID, so the
choice does not depend on row order. An eligible household is in the household
universe, carries no `tract_geoid` or `block_geoid` (finalize gates compare
those with the county), has agreeing `county_fips` and `county_fips_2023`
values, and comes from a county that keeps at least K households in the
household universe after the move. The step rewrites `county_fips` and `county_fips_2023` (whichever are
present) and nothing else: state, PUMA, congressional district, weights and
every other column stay as they were. Every move is recorded in
`county_support.json` under `minimum_support`, and the run identity binds the
moves' SHA256; the export stage re-applies the recorded moves to the reloaded
staging frame and refuses moves that no longer match. Filled counties are
graded normally with status `minimum_support`.

On a county SOI surface (`--soi-mode state_county` with county geography and
`--county-min-support` above 0) the step also gives every county's SOI rows
support (microcosm#1661). A county whose households all store an AGI of 0
gets an empty county AGI row, which `attach_surface` refuses after the engine
pass. So materialize first computes each household's AGI as the state SOI AGI
row stores it, with the engine pass's own input projection and reviewed-null
fill, one 100,000-household chunk at a time (in the build's year the AGI reads
no county column, so the moves leave it unchanged). In the first pass, when
none of a county's K picks has a positive AGI, the K-th gives way to the next
eligible household in rank order that has one (its move carries
`"reason": "positive_agi"`), so the other picks keep their PUMA's AGI mix.
`minimum_support.soi_support.first_pass` reports the first-pass movers' share
with a positive AGI beside the share among their PUMAs' eligible households,
and names the counties where the swap happened. A second pass moves K more same-PUMA
households with a positive AGI, chosen and ranked as above, into each county
that has supporting households but none with a nonzero AGI. These moves carry
`"reason": "soi_support"`, and `county_support.json` records the pass under
`minimum_support.soi_support`. No move leaves a donor county without a
household whose AGI is nonzero. A county still without one is refused here,
before the engine pass. The moves replay in calibrate and export as the first
pass's do.

The step is for legacy-location staging. Under `--location-rule block_v1`
([US household location](us-location-v1.md)) every household carries a
`block_geoid` and `tract_geoid`, so no household is eligible: an empty county
stays unsupported (status `insufficient_eligible_donors`) and a full build
refuses as before. Filling counties there needs a block redrawn inside the
PUMA and county, with every block-derived geography (tract, both county
columns, place, legislative districts, CBSA and congressional districts)
looked up again; that is not implemented. The receipt's
`location_columns_present` names the columns that made households
ineligible.

## County facts input (microcosm#922)

County facts do not come from `--feed`. They have their own pin,
`packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts.json`,
with scope `chronicle_county_facts_scope.json` (scope name `us_county_facts`),
built at Chronicle commit `e24e290e131a067b82c04b591c5d1378b341dcad` on the
`chronicle.consumer_fact.v5` row contract. The file holds 180,326 rows
(922 MB, SHA256
`d5c7b63e57b2ad7d8f2da84b1ccc9703f641052aa4e6eb766b7d08cd2a10abfa`): IRS SOI
county TY2023 (the tax year of the SOI state rows that the county rows nest
in, since 8 December 2026, microcosm#1760; TY2022 before, SHA256
`67b0998a…`), Census PEP county vintage 2024, and the ACS 2020-2024 5-year county tables B01003, B11001, B19001,
B19013, B19025, B19051 and B19061. The main feed, its scope and the target
parity resources are unchanged; [the re-pin notes](us-chronicle-feed-repin.md#the-county-facts-pin-microcosm922)
say why the county facts are a separate file.

A `--soi-mode state_county` materialize must pass
`--county-facts <file> --county-facts-sha256 <the county pin's facts_sha256>`
and `--feed-sha256`. `--feed-sha256` is the operator's digest of the `--feed`
file: materialize refuses a `--feed` file that does not match it, but nothing
binds it to the main pin, because local runs also use other feeds. The parser refuses a county facts digest
other than the pin's, county facts without county geography or
`--soi-mode state_county`, and a county facts path that is the `--feed` file.
The tool loads the file before the target compile (`load_run_county_facts`),
with `microcosm.build.us_runtime.county_facts.load_us_county_facts`. The loader
first hashes the file and refuses it unless its digest and row count are the
pin's. A second pass hashes it again and parses it. That pass refuses a row
that is not a JSON object, is on another row contract, is not a county row or
is outside the scope, and refuses a file whose bytes changed between the
passes; it reads to the end before refusing, so a file swapped between the
passes is named as changed whatever its rows hold. It drops the 78 Puerto Rico municipios (4,136 ACS rows) with a count
and keeps only the fields county targets read. A refusal, or a file that
cannot be read, is recorded in `county_surface.json` before the target
compile, the load of the staging frame and the materialization of any target
row. On the build machine the loader reads the pinned file in about 5 s and
holds about 0.9 GB of rows, measured apart from importing the US runtime. The
rows stay on the surface for the rest of the materialize stage. The target
compile reads them for the county SOI rows and the ACS households rows, and
`prepare_run` for the validation design. No county step reads `--feed`, and
nothing reopens the county facts file after the load. If the compile read no
county facts, `attach_surface` records a refusal in `county_surface.json` and
stops, even when derived parts are cached. The
run identity and `materialize_rss.json` record the county facts receipt under
`county_facts`. The refresh recipe carries both flags. It names placeholder files
(`<county-facts.jsonl>`, like `--feed`'s) and never the build machine's path;
the county digest it carries is the pinned one, while `--feed-sha256` stays a
`<sha>` placeholder. A run without county
facts records nothing new, so its run identity keeps its pre-county bytes.

The inspected Chronicle publisher inputs have two concrete issues:

- **Kalawao:** the SOI CSV has 3,143 counties and omits `15005` Kalawao County,
  in tax year 2023 as in tax year 2022.
  PEP and five ACS tables carry all 3,144. B19013 has 3,143 (it has no De Baca
  County, `35011`), and B01003 reaches 3,144 only across its two record sets.
  The [IRS 2022 county users guide](https://www.irs.gov/pub/irs-soi/22incydocguide.docx)
  says items with fewer than 20 returns for a county were excluded, so
  Kalawao's SOI value is missing, not zero. (This page has not read the
  guide of tax year 2023.) The guide does not say whether
  Kalawao's returns are counted in another county's row. The rung therefore
  declares one combined SOI cell, {15005, 15009} with Maui as host
  (`DECLARED_SOI_COMBINED_CELLS`), for the SOI families only. The cell's
  share is Maui's published value over the state's published county sum, and
  its households are those in either county. Kalawao keeps its own
  population row (its ladder share, like every county's) and ACS rows. The SOI receipt records the merge under
  `combined_cells`, and each Maui row carries `cross_grain_members`
  `15005,15009`. Any other county missing from SOI, a declared cell whose
  host is missing too, or a declaration across states is refused.
- **Connecticut:** both packages use the nine planning-region codes `09110`
  through `09190`. The household county column and the ladder's county
  populations must use those same boundaries, so a full run selects
  `--county-column county_fips_2023`. The PUMA ladder's own county overlaps are
  2020 counties (Connecticut's eight legacy counties, 3,143 in all). Under
  `county_fips_2023` the rung therefore takes its county populations, and the
  PUMA overlaps the minimum support step draws from, from the ladder's tract
  overlaps instead: each tract's 2023 county-equivalent
  (`county_fips_2023_from_tracts`) is its planning region in Connecticut and
  its own county elsewhere, so every PUMA's population is conserved and every
  county outside Connecticut keeps its 2020 overlaps
  (`ladder_county_overlaps`). A ladder without tract overlaps is refused under
  that column. Read against a national ladder that
  `tools/build_us_puma_ladder_artifact.py` built on 2026-11-16, this gives 3,144
  county-equivalents with the nine regions and the same national total; set
  `MICROCOSM_US_PUMA_LADDER_ARTIFACT` to rerun that check. Any other county
  column reads the 2020 overlaps unchanged.

SOI facts carry `geography.level = "county"` and Census-style IDs such as
`0500000US01001`; the row geography is authoritative even though the record
set itself groups all counties. SOI geography metadata says vintage `2023`,
PEP says `2024`; actual county-code inventories must agree across the county facts,
ladder, and households. The raw publisher artifact hashes are
`f5cfc2b9bd4ed26e1e07d3405e2f167842b8463fb2201c652aa70c47847f4374`
for `23incyallnoagi.csv` (Chronicle's `irs_soi/county_2023` package, as the
facts' source metadata gives it; the audited
`2c04ff235bcbacb990b316bf79c7c628089a9a4c1dd9593ac51f74a109b13343` for
`22incyallnoagi.csv` before 8 December 2026) and
`abcc8720d669e793bbfdcd440eeec37a78db3b452adbe4ccd1eadf7c72b522b9`
for `co-est2024-alldata.csv`.

## Checks between staging and R2 (microcosm#922)

Two checks read the staging output in minutes and say whether R2 would refuse
it hours later. Run both after the staging (R1) and before R2:

- `tools/check_us_acs_local_reviewed_fills.py --staging-summary <summary>
  --out <report>` reads the summary's `reviewed_engine_input_nulls` (names and
  counts only), builds the fill records R2 writes with the installed engine's
  defaults, and runs R2's own finalize gate on them, in seconds. Exit 0: R2's
  fill rules pass. Exit 2: R2 would refuse; the report says why. A missing
  register entry is a reviewed ruling, committed before R2's calibrate stage.
- `tools/check_us_acs_county_agi_support.py --h5 <staging> --county-column
  county_fips_2023 --puma-ladder <ladder> --out <report>` computes each
  household's AGI as R2 stores it, with R2's own load, fill and engine
  functions, and applies R2's minimum-support moves, its SOI support moves
  included. Exit 0: every county's SOI rows have support. Exit 2: a county
  that still has households but none with a nonzero AGI, which R2 refuses.
  Exit 3 (precedence over 2): a county outside the ladder or without a
  household-universe record, which R2's `check_support` refuses before its
  engine pass. It needs memory for the full staging frame (40.7 GiB on the
  17 November proof-of-concept staging, in 3.6 minutes).

## Full-run requirements and command

The final County Files build's operator steps, from the national donor to
the preflight, are in [the final build runbook](us-county-files-final-build.md).

A full run needs the pinned main feed and its SHA256, the pinned county facts
file and its SHA256,
a staging H5 and summary with household support in every county (after the
minimum support step), and the PUMA ladder the staging was built with (its
tract overlaps supply the 2023 county populations; see Connecticut above). The
historical staging file was approximately 10.7 GB. The historical ladder was
446,791 bytes with SHA256
`39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8`;
that old digest is reference evidence only.

At 3,144 counties, the county increment is 3,144 population rows, 3,143 rows
for each of the two SOI concepts (Kalawao shares Maui's cell), 3,144 ACS
household rows and 51 new ACS state household rows: **12,625 rows**. With the
pinned 4,380 state administrative rows, 51 state population rows and 436
district population rows, this is approximately **17,492 rows** including
holdouts. The validation families add no row. The exact
count depends on the pinned county facts and the ladder; an incomplete SOI county block
is refused rather than reducing that count silently.

For the historical 1,588,854-household staging population, each household can
contribute to at most four added county rows and one added state households
row. That gives at most **7,944,270 added nnz**, approximately **63.6 MB** of
raw float32/int32 CSR data and indices, plus about 50 KB of row pointers. The
validation measures file holds four 64-bit arrays per household (the
household ID and three float64 measures), about 51 MB. Zero measures reduce
nnz. Temporary matrix
copies and Python overhead add memory, and existing state rows and the
engine/frame dominate the total. Historical full materialization peaked at
75.6–93.9 GB; calibration was about 67.6 GB. Allocate **128 GiB** and start with
`--hh-chunk 20000` pending a measured county run. These are planning estimates,
not a county-build benchmark. The implementation does not allocate a dense
households-by-county-target matrix.

County materialize runs are local. The Modal stage plan
(`tools/modal_us_stage_plan.py`) has no way to pass `--county-facts`, so its
check (`check_stage`) refuses a `state_county` materialize before any compute.
A `--run` that skips that check stages its inputs first and is then refused by
the release tool's own argument check.

Once a staging frame and ladder on the county facts' boundaries (see
Connecticut above) are available, set these paths and the two pinned
digests in the execution environment. This example uses the planning-region
column; use `county_fips` only with a ladder matching that column.
The following is documentation only and has not been executed:

County rows activate a separate solver profile: `--county-target-loss-cap 10`
and `--county-max-weight-ratio 5` by default. The calibrator accepts a scalar
loss cap, so the override applies to the joint run, including tax targets.
Without county geographies or `--soi-mode state_county`, the historical loss
cap of 1 and per-record weight cap of 5 (or their explicit overrides) remain
unchanged. Later calibration stages resolve the profile from the checkpoint's
recorded surface. Effective values and the run-level scope are stamped into
the calibration summary, resume settings, build manifest and refresh recipe.

Start with loss cap **10** and weight cap **5**, then compare a weight cap of
**20**. The [county pilot (microcosm#1377)](https://github.com/PolicyEngine/microcosm/pull/1377),
[`experiments/us-county-pilot-20261024/README.md` on `lwi-county-pilot`](https://github.com/PolicyEngine/microcosm/blob/lwi-county-pilot/experiments/us-county-pilot-20261024/README.md),
found that 297 counties (9.4%) started more than 100% off and received no
corrective gradient under cap 1. Cap 10 left only one such county. The 5×
weight cap bound; with loss cap 10 and weight cap 20, 98–99% of counties were
within 10% on the trained families. The pilot omitted the release's tax
families, and 57,240 donor households carried 68% of the starting weight.
The **tax-target cost is unmeasured until the joint solve runs**; these are
starting settings, not evidence that the production tradeoff is acceptable.

```bash
export COUNTY_FEED=/path/to/pinned/consumer_facts_us.jsonl
export COUNTY_FEED_SHA256='<the main pin facts_sha256>'
export COUNTY_FACTS=/path/to/consumer_facts_us_county_e24e290.jsonl
export COUNTY_FACTS_SHA256='d5c7b63e57b2ad7d8f2da84b1ccc9703f641052aa4e6eb766b7d08cd2a10abfa'
export COUNTY_STAGING_H5=/path/to/acs_multispine_staging.h5
export COUNTY_STAGING_SUMMARY=/path/to/acs_multispine_staging.summary.json
export COUNTY_LADDER=/path/to/matching_us_puma_ladder.npz
export COUNTY_RUN=/path/to/new/county-run
export COUNTY_COLUMN=county_fips_2023

uv run python tools/build_us_acs_local_release.py \
  --stage all \
  --staging-h5 "$COUNTY_STAGING_H5" \
  --staging-summary "$COUNTY_STAGING_SUMMARY" \
  --feed "$COUNTY_FEED" --feed-sha256 "$COUNTY_FEED_SHA256" \
  --county-facts "$COUNTY_FACTS" --county-facts-sha256 "$COUNTY_FACTS_SHA256" \
  --ladder "$COUNTY_LADDER" \
  --families snap,medicaid,soi --geographies state,cd,county \
  --soi-mode state_county --county-column "$COUNTY_COLUMN" \
  --county-holdout-fraction 0.1 --county-holdout-salt acs-local-county-v1 \
  --county-min-support 3 \
  --county-target-loss-cap 10 --county-max-weight-ratio 5 \
  --sample-fraction 1.0 --hh-chunk 20000 \
  --checkpoint-dir "$COUNTY_RUN/checkpoints" \
  --out-h5 "$COUNTY_RUN/populace_us_2024_acs_local.h5" \
  --out "$COUNTY_RUN/release"
```

`--stage all` runs materialize, calibrate, QA, finalize, and local packaging.
It does not publish. The command deliberately omits the partial-geography
escape hatch. Run setup first with `uv sync --all-packages --extra us` in the
intended numerical environment. The recorded refresh recipe preserves the
geographies, county column, holdout fraction and salt, and the minimum
support count (0 for a run that recorded no support receipt). The holdout cap
is declared, not a flag: a replay takes it from the code it runs.

The driver fixes `PERIOD = 2024` and has no `--year` switch. The command builds
a **2024 base candidate**, not the contracted 2026/2027 files. Those years need
the separate [annual projection and acceptance path](us-annual-static-aging.md)
with year-specific target evidence and renewed county consistency,
support/ESS, training/holdout, and reliability checks. Annual projection changes
weights, so the base county fit does not establish future-year county fit.

Engine-free fixture and Hypothesis coverage belongs in the existing
`packages/microcosm-build/tests/engine_free/us/` layout. Run the focused county
tests with at most two workers, the related release/district tests, the test
layout verifier, `uv run ruff check .`, and `uv run ruff format --check` on
touched Python files; report actual results in the PR.
No release build, full materialization, annual projection, publication, or
county facts rebuild is part of this implementation's validation.

## Validation record

Validated in a separate `.venv-engine-free` environment with no country engine
installed, after the requested US setup completed:

- County fixture suite: **36 passed**, including five Hypothesis properties
  with up to 60 generated examples each. The materialization smoke uses three
  fixture households, a fake engine pass, and real sparse checkpoint/H5 I/O.
- Existing release, sparse district, district property, geography-label, and
  loss-weight suites: **125 passed, 2 skipped**, using `-n 2 --dist loadfile`.
  The skips are optional checks requiring an explicitly configured pinned
  Chronicle feed. This record predates the county facts pin; the county
  inventory is in the county facts section above.
- `uv run ruff check .`: clean.
- `uv run --no-sync python tools/ci_test_plan.py verify`: clean, 772 test files
  in registered directories.

The tests cover county/state conservation, exact household partitioning and
parent-row reuse, complete source blocks and support refusal, deterministic
holdout without training leakage, monotone grades, custom county-column
persistence, state/concept loss budgets, and current-versus-stale report
packaging. No production materialization, release build, annual projection,
feed rebuild, or publication was run.

### Review remediation validation (2026-10-23)

Validation used an engine-free environment outside the checkout:
`UV_PROJECT_ENVIRONMENT=/private/tmp/lwi-county-rung-fixes-engine-free`, with
`TMPDIR=/private/tmp/claude-501/pytest-tmp`. Two-worker attempts stalled before
collection and were interrupted; completed runs used `pytest -n 0`, with at
most two serial test processes active together.

- County solver-profile, fixture and Hypothesis suites: **69 passed**. The
  first combined run then stopped on **one new regression-fixture failure**
  (unsorted household IDs). After correcting the fixture, the separate
  no-county regression recheck passed **all 16 configurations**. The county
  checks include real autograd and a conserved-mass solve of a 200% initial
  miss, source-ESS clone invariance, both missing SOI concepts and parents,
  and the existing Kalawao refusal.
- Existing release-tool, sparse-district, district-property, target-loss-weight
  and geography-label suites: **125 passed, 2 skipped**. The optional skips
  require an explicitly configured pinned Chronicle feed. This includes the
  legacy resume caller that omits geography arguments; its settings stay
  historical. Across the completed runs, **210 distinct tests passed** and
  **2 skipped**.
- `ruff check .`: passed. `ruff format --check` passed for all **6 changed
  Python files**. The repository-wide `ruff format --check .` reported **46
  pre-existing unformatted files**, none overlapping these changes; they
  were left untouched.
- `python tools/ci_test_plan.py verify`: passed, **774 test files** in
  registered directories. `git diff --check`: passed.

No production joint solve or release build was run. The effect on tax targets
remains unmeasured. No push or publication was performed.
