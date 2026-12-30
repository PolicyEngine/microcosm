# US ACS local-area SOI target surface

`tools/build_us_acs_local_release.py --stage materialize` calibrates the ACS
local-area artifact to an administrative surface: USDA SNAP, CMS Medicaid
enrollment and IRS SOI, plus state and district population marginals and,
with the default `age` family, Census Vintage 2025 state age groups (see
[the state age groups note](us-acs-local-state-age.md)). `--soi-mode`
decides which SOI specs it keeps.

| `--soi-mode` | What it keeps | Status |
|---|---|---|
| `state` | State-level `irs_soi` specs at `ledger_geography_level == "state"` whose `ledger_layout_record_set_spec_id` is not a congressional-district file, of any `target_role` | Default |
| `full` | Every state-level `irs_soi` spec; since microcosm#1760 the congressional-district file's district rows nest in the Historic Table 2 state row, as in `state_cd` | Explicit opt-in |
| `state_cd` | `state`, plus the congressional-district file's district rows, each nested in its Historic Table 2 state row so that every state concept has one vintage (see [The `state_cd` surface](#the-state_cd-surface)) | Explicit opt-in |

Every mode now materializes into a sparse target matrix (see
[Target matrix storage](#target-matrix-storage)), so the surface size is no
longer bounded by a dense households x targets matrix.

There is no `totals` mode since microcosm#1994. It kept the state-level
`irs_soi` specs whose `target_role` is not `soi_fiscal_distribution`, and
after microcosm#1720 none was left (see [What `totals`
contained](#what-totals-contained)). The tool refuses `--soi-mode totals`,
and packaging refuses a checkpoint whose materialize stage recorded it. The
measurements below keep its column as a record.

"State-level" means the spec's metadata carries `state_fips`, which the
congressional-district SOI rows also carry. The rule lives in
`soi_surface_predicate`; `state_admin_specs` applies it after the production
compile (`compile_us_fiscal_target_registry(age_targets=True)` and the RI
Medicaid substitution). `state` does not select a spec that lacks either
`ledger_geography_level` or `ledger_layout_record_set_spec_id`, since it cannot
tell which contract such a spec belongs to. An unknown mode is refused before
the feed is read. The national release does not use this switch:
`tools/build_us_fiscal_refresh_release.py` has no SOI mode and does not call
`state_admin_specs`.

## Why `state` is the default

`state` is the SOI contract every earlier ACS local-area release was calibrated
to. Build O (`populace-us-2024-buildo-acs-local-77e2061-20260724T110908Z`)
selected it as `full` while `state_admin_specs` compiled with
`include_congressional_district_targets=False` (microcosm `77e2061`,
`tools/build_us_acs_local_release.py:151-154`). Build P's ACS local release
(`populace-us-2024-buildp-acs-local-592ae5d6-20260819T020303Z`) calibrated to
the same 4,459 targets. Commit `b7922b089` (2026-08-21, "compile one target
surface unconditionally") removed that switch, so `full` grew to include the
TY2023 congressional-district SOI file and no mode reproduced the historical
contract until `state`.

Max chose `state` as the default on 2026-09-22, after the measurements below
showed that `totals` carried no state AGI, income-tax or EITC total and that
`full` does not fit one 128 GB machine. It is the only surface that keeps the
state income targets and fits, and it lets a new local build be scored against
the published Build O on the same targets. Before that day the default was
`full`; for part of 2026-09-22, on this branch only, it was `totals`.

`state` depends on the restated-filter support of #969 (merged 2026-09-22):
without it the materializer's Ledger-filter guard refuses 1,014 of the
surface's specs.

## The surfaces on the pinned feed

Measured on 2026-09-22 by calling `state_admin_specs(feed, ["snap",
"medicaid", "soi"], soi_mode=...)` on the pinned
`consumer_facts_us_c5e5bf8.jsonl` (sha256 `b8543739…`, the `facts_sha256` in
`packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json`). The
Chronicle `b571381` consumer artifact gives the same counts.

| Family | `state` | `totals` | `full` |
|---|---:|---:|---:|
| `usda_snap` | 102 | 102 | 102 |
| `cms_medicaid` (enrollment) | 51 | 51 | 51 |
| `irs_soi` | 3,819 | 607 | 30,913 |
| **Admin specs** | **3,972** | **760** | **31,066** |

**Re-measured 2026-10-04 on `consumer_facts_us_51aa40f.jsonl`** (sha256
`965a29ac…`, the #940 re-pin: the c5e5bf8 feed plus the TY2023 Historic
Table 2 state AGI-band facts). The 408 state AGI-band rows (51 states x the
four bands from $100k up x returns and AGI; `docs/us-fact-to-target.md`,
"State AGI bands bind as shares of the state total") join `state` and `full`;
their role is `soi_fiscal_distribution`, so `totals` is unchanged:

| Family | `state` | `totals` | `full` |
|---|---:|---:|---:|
| `irs_soi` | 4,227 | 607 | 31,321 |
| **Admin specs** | **4,380** | **760** | **31,474** |

With the 487 population marginals `state` now calibrates to 4,867 targets.

**Since microcosm#1038** the compiler drops the district file's facts read
from the wrong IRS column (`US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS` in
`us_runtime/fiscal_targets.py`): the SALT rows read from N18425/A18425
(state and local income taxes) and the premium-tax-credit rows read from
N85530/A85530 (additional Medicare tax). `state` and `state_cd` keep their
counts. `totals` loses the 487 district-file premium-tax-credit return rows,
and `full` loses those and the 974 district-file SALT rows. Both also lose
the Historic Table 2 rows of those measures that the crosswalk had copied to
the nine at-large districts (18 in `totals`, 36 in `full`): the crosswalk
copies a state row to an at-large district only for a measure that the
district file carries. Measured on the `41b2fb2` feed on 25 November 2026:

| Family | `state` | `totals` | `full` |
|---|---:|---:|---:|
| `irs_soi` | 4,227 | 102 | 29,824 |
| **Admin specs** | **4,380** | **255** | **29,977** |

**Re-measured 30 November 2026 on `consumer_facts_us_13294b9.jsonl`**
(sha256 `2e880fd3…`, the Chronicle `13294b93` re-pin of microcosm#1760; see
[US Chronicle feed re-pin](us-chronicle-feed-repin.md)). `state` gains the 204
Historic Table 2 state rows of charitable contributions and the QBI deduction
(51 states x returns and amounts of each). The district file now carries
district rows only, and `full` nests them in the Historic Table 2 state row,
as `state_cd` does, so `full` and `state_cd` compile the same targets. The
district rows of 14 measures are held out of the compile
(`deferred_district_measures`; see [What stays off the
surface](#what-stays-off-the-surface)):

| Family | `state` | `totals` | `full` |
|---|---:|---:|---:|
| `irs_soi` | 4,431 | 102 | 25,310 |
| **Admin specs** | **4,584** | **255** | **25,463** |

**Re-measured 9 December 2026 on the same feed** (sha256 `2e880fd3…`),
after microcosm#1720: the ACS local compile no longer passes
`supersede_stale_soi_ptc_with_cms_aca=False` (microcosm#1994 then removed
the argument), so the CMS 2024 ACA rows
supersede the 102 state premium tax credit rows (TY2022, returns and
amounts), as in the national build (decision d3800, microcosm#1905). The
stage that draws ACA take-up meets the CMS 2024 APTC recipients, and the
TY2022 return counts, which are never aged, would pull the takers' weights
back toward 2022 enrollment. The local families then had no `cms_aca`, so
no mode fit a state ACA row (microcosm#1994 added the `aca` family, below),
and `totals` kept no SOI row:

| Family | `state` | `totals` | `full` |
|---|---:|---:|---:|
| `irs_soi` | 4,329 | 0 | 25,208 |
| **Admin specs** | **4,482** | **153** | **25,361** |

**Since microcosm#1731** ten of the fourteen deferred district measures
compile: wages, taxable income, the child tax credit, real estate taxes and
limited state and local taxes, returns and amounts. Their state rows were
targets already, and their district rows nest in them in `full` and
`state_cd`, as every district row does. The district rows of wages are scored
only, in `state_cd` ([Scored-only district
measures](#scored-only-district-measures)). The premium tax credit and the
district file's mortgage interest stay deferred ([What stays off the
surface](#what-stays-off-the-surface)).

**Since microcosm#1731** the returns with itemized deductions (IRS column
N04470) compile too: their 51 Historic Table 2 state rows join every mode
with state rows, under the Table 2.1 count of the returns with itemized
deductions, and their 429 district rows nest in them in `full` and
`state_cd`, where they train ([US target nesting](us-target-nesting.md),
"Returns with itemized deductions under Table 2.1").

**Since microcosm#1528** the `age` family is in `--families` by default, and
the pinned feed's scope lists the Census Vintage 2025 state age rows (816
rows, at the same Chronicle commit). With the family `state` calibrates to
5,989 targets on the pinned feed: the 765 Census Vintage 2025 state age
groups join the 4,737 admin specs and the 487 population marginals, which are
at Census Vintage 2025 levels with or without the family (decision 4 of
microcosm#1760; [the state age groups note](us-acs-local-state-age.md)). On
the 4,482 admin specs of the last table that was 5,734. The 255 rows since
are the filer count's 51 state rows, the 102 that tax year 2023 adds by
splitting the top band of taxable interest at $1 million (both
microcosm#1760), and the 51 state rows each of the SNAP persons
(microcosm#1850) and of the returns with itemized deductions
(microcosm#1731). With `--families snap,medicaid,soi` the counts above are
unchanged.

**Since microcosm#1994** the `aca` family is in `--families` by default too.
Its clause keeps the 51 state CMS 2024 Marketplace APTC recipient rows
(`cms_aca.oep2024.state_marketplace.<state>.aptc_recipients`): the counts
that the ACS ACA take-up stage (`acs_local_aca_take_up`) aims at before the
solve, so the solve targets them too instead of being free to move the
takers' weights away from them. The rows come after the age groups:
before the population rows, and in `state_county` before the county rows. On the pinned feed (Chronicle `00151520`), with the SNAP
persons rows of microcosm#1850 (below), the default families give `state`
6,040 targets (5,553 compiled and the 487 population marginals), and
`full` and `state_cd` 41,681 compiled (measured 11 December 2026). The
compile's derived state outlays and the Marketplace
enrollment rows stay with the national build. With
`--families snap,medicaid,soi,age` the counts of the paragraph above are
unchanged. The same change removed `totals`: with no SOI row it fitted SNAP,
Medicaid, the age groups and the ACA rows, the rows of `state` with
`--families snap,medicaid,age,aca`.

The rest of this section describes the 2026-09-22 measurement.

The 487 population marginals (51 states and 436 congressional districts) are
added on top in every mode, so `state` calibrates to 4,459 targets: Build P's
set, and Build O's 4,461 minus the Vermont under-$1 taxable-interest pair the
compiler now excludes as unsupported (`US_FISCAL_TARGET_SUPPORT_EXCLUSIONS` in
`us_runtime/fiscal_targets.py`).

### What `state` contains

All 3,819 SOI specs sit at state geography and come from the three TY2022
Historic Table 2 state tables:

| Record set spec | Specs | Content |
|---|---:|---|
| `irs_soi.historic_table_2.state_broad_totals.v1` | 2,397 | 47 all-income-range measures x 51 states, including AGI, income tax, and ACA premium tax credit returns and amounts |
| `irs_soi.historic_table_2.state_agi_counts_and_amounts.v1` | 912 | taxable interest by AGI band (1,320 on the #940 feed: plus 408 TY2023 return-count and AGI bands) |
| `irs_soi.historic_table_2.state_eitc.v1` | 510 | EITC returns and amounts by number of qualifying children |

It holds no congressional-district SOI row and no row from the TY2023
congressional-district file. The feed-gated test
`test_pinned_feed_soi_surfaces_match_their_contracts` pins these counts.

### What `totals` contained

All 607 SOI specs that `totals` kept on 2026-09-22 were ACA premium tax credit
measures (547 returns, 60 amounts), 454 of them at congressional-district
geography. After microcosm#1038 it kept 120 (60 returns and 60 amounts,
all Historic Table 2: the 51 states and the 9 at-large district copies), 18
of them at district geography: the 487 district-file return rows read
N85530, additional Medicare tax, not the premium tax credit.
`_soi_target_role` in `us_runtime/fiscal_targets.py` gives named roles only to
country-level all-income-range facts, the all-income-range PTC measures and
the W-2 tip items; every other SOI fact gets `soi_fiscal_distribution`,
whether or not it is an AGI band. **`totals` therefore carried no state or
district AGI, income-tax or EITC total.** After microcosm#1720 it carried no
SOI row at all, and microcosm#1994 removed it.

### What `full` adds

`full`'s 30,306 `soi_fiscal_distribution` specs split by
`ledger_geography_level` and by whether an AGI bound is finite:

| Geography | Income range | Geographies | SOI variables | Specs |
|---|---|---:|---:|---:|
| Congressional district | All | 436 | 25 | 23,886 |
| State | All | 51 | 28 | 5,508 |
| State | AGI band | 51 | 1 (`taxable_interest_income`) | 912 |

Its state all-income-range rows include the same state concepts twice, once
from the TY2022 Historic Table 2 and once from the TY2023 congressional-district
file (`<st>_total` rows); the two copies disagree by a few percent after both
are aged to 2024. Its district rows reconcile to their state parents in the
same file. Using them needs one vintage per state concept and a sparse target
matrix.

### Matrix size before the sparse checkpoint

Until 2026-09-27 `materialize_chunked` allocated one float32 column per admin
spec for every household (`np.memmap(..., dtype=np.float32,
shape=(n_households, len(names)))`), and `write_lean_checkpoint` copied that
memmap into memory. At 1,588,854 households, 4 bytes x households x specs
gave (arithmetic from the code):

| Surface | Admin specs | Dense float32 admin matrix |
|---|---:|---:|
| `totals` | 760 | 4.5 GiB |
| `state` (default) | 3,972 | 23.5 GiB |
| `full` | 31,066 | 183.9 GiB |

Measured peaks for comparison: Build P's ACS local release, on the `state`
surface, recorded a 93.9 GB materialize peak (`build_manifest.json` →
`materialize.peak_rss_gb`); the 2026-09-23 `state` run peaked at 77.9 GB, of
which the checkpoint write was the jump from 55.4 GB; the 2026-09-22 hours
rebuild on `totals` peaked at 75.6 GB. [Target matrix
storage](#target-matrix-storage) replaces this.

## The `state_cd` surface

`state_cd` binds district-level SOI targets. It is the `state` surface plus
the district rows of the TY2023 SOI congressional-district file (`23incd.csv`,
record set `irs_soi.ty2023.congressional_district_2023.all_returns`, on the
118th Congress's plan; the TY2022 file `22incd.csv` until 8 December 2026),
each nested in its Historic Table 2 state row, so that every state concept has one
vintage. The compile nests the district rows before any mode selects
(`us_runtime.target_nesting.nest_soi_levels`, microcosm#1760): in one call
with the national-to-state pass, the shared cross-grain operator divides each
state row among its district rows, with the choices below declared in
`us/cross_grain_declarations.json`. `state_cd` and `full` select those rows,
and national `full` binds the same district rows. Until that change the
local tool ran the district tier at selection
(`us_acs_local_cd_surface.state_cd_soi_surface`), and national `full` bound
the district rows as the file gave them. See [US target
nesting](us-target-nesting.md).

### One vintage per state concept

Since the 2026-11-30 re-pin (Chronicle `13294b93`, PolicyEngine/chronicle#451)
the district file carries district rows only: it has no `<st>_total` row.
Historic Table 2 carries the state row of each of the 60 district measures
that the surface binds (49 before microcosm#1731, and 59 before the returns
with itemized deductions). `state_cd` keeps
**Historic Table 2 as the single vintage of every state concept**, and uses
the district file only for each district's **share** of its state:

```
district target = Historic Table 2 state total
                  x district-file district value / sum of the district file's districts in that state
```

Why Historic Table 2:

- **It is the level `state` already calibrates to** (Build O, Build P and the
  2026-09-23 run), so a `state_cd` build is comparable to them state by state.
- **The district file's level in a state is off in ways the shares are not.**
  Its taxable-interest rows are not rebased to Table 4.3 (Historic Table 2's
  are). A within-state share is unaffected by a level factor common to the
  state.
- **Two vintages of one concept are contradictory constraints**; the solve can
  only split the difference.

Since 1 December 2026 the Historic Table 2 state rows of fourteen quantities,
and since 7 December 2026 those of six more (the charitable, SALT and real
estate taxes deductions), are at the level of a newer national row (decision 2 of microcosm#1760: one
factor for each quantity, [US target nesting](us-target-nesting.md),
"National to state"). Since 8 December 2026 the state rows of capital
gains (under Table 1.4) and taxable interest (under Table 4.3) are four more
pairs of that pass; they took the same factors before, from functions of
their own. The district rows are shares of those state rows, so they move
with them.

The factor of a (state, concept) block is the Historic Table 2 state row over
the sum of the state's district rows. Since the one call over the SOI levels
(microcosm#1760) the compile reads it before aging, on the district file's
own values, after the state row took its national control. So the factor of
a paired quantity also holds the pair's factor, which is the same in every
state. The band compares each factor with its quantity's median, so the
pair's factor does not change which blocks the band drops. On the pinned
feed, by measure across the 44 states with district rows, every measure but
the capital-gains returns has a median factor from 0.985 to 1.063 over the
blocks that the band keeps.

- **Counts and amounts cluster near 1.00.** Both files are tax year 2023, so
  a factor is the level difference between the two publications, times the
  pair's factor for a paired quantity. The median `return_count` factor is
  1.0042, the pair's 1.0041 times 1.0001: the district file counts about as
  many returns as Historic Table 2. The median AGI factor is 1.0035, the
  pair's 1.0034 times 1.0001. On the files of tax year 2022 these medians
  were 1.023 and 1.054 (the district file counted about 1.7% fewer returns),
  and the pairs' factors held the change between two tax years. Before the
  re-pin to `13294b93` the district file was stamped tax year 2023 (PR #1040,
  #1030), so it was aged one year less, and the amount factors clustered
  near 1.05.
- **Taxable interest** (amounts 1.005 to 1.223, median 1.023; returns median
  0.985). The Table 4.3 rebase of the Historic Table 2 state rows is 1.0053:
  both are of tax year 2023. On the files of tax year 2022 the amounts were
  2.35 to 2.70, median 2.47, because the rebase (2.352) also held the change
  between the two tax years: Historic Table 2's US total of taxable interest
  is $133.1 billion in tax year 2022 and $311.5 billion in tax year 2023, and
  Table 4.3 of tax year 2023 gives $313.1 billion.
- **Capital gains reflect a concept difference** (amounts 1.03 to 1.31 where
  the band keeps them, median 1.06; returns 0.420 to 0.423, median 0.420).
  The Historic Table 2 state row is a share of the Table 1.4 Schedule D
  control, and the district file's rows count the returns with a line-7 gain
  or loss. A district keeps its share of its state's line-7 rows, the
  assumption that the share step of the state rows also makes ([US SOI
  capital-gains concepts](us-soi-capital-gains-concepts.md)). On the files of
  tax year 2022 the amounts were 0.77 to 1.00, median 0.82, and the returns
  median 0.41. Before the one call the district rows were shares of the same
  control, and the factors sat near 1 (amounts 0.93 to 1.20, median 0.98;
  returns 0.98 to 1.00).
- **The largest single-state gaps** are on the capital-gains amount
  (Arkansas, 1.80, and Iowa, 1.48, against a median of 1.06) and on rental
  and royalty income (New York, 1.92, against 1.01), where the two tables
  disagree about one state's level. The factor band below drops those
  blocks.

`materialize_rss.json` records the table of the blocks the band keeps under
`soi_surface.factor_by_measure`.

Historic Table 2 names the QBI deduction `qbi_amount` and `qbi_claims`; the
district file names it `qualified_business_income_deduction_amount` and
`..._returns`. The declaration pairs the two by measure id (`paired_values`
on the district selector), and the receipt records the pairs under
`paired_measure_ids`.

### The factor band

A factor mixes a part common to every state (the level gap between the two
publications, or a measure-wide rebase such as taxable interest's Table 4.3
factor) with a part specific to one state. The median across states absorbs
the common part. A state whose factor sits more than 1.25x from its concept's
median (either direction: the declared shift is +25% and -20% around the
median) is one where the two publications disagree about that state, so the
district file's shares are not trusted there. The block loses its district
rows (`rebase_out_of_band:<measure>`); its Historic Table 2 state row stays.

The band is the declared bound of the bridge between the two files
(`historic_table_2_state_vs_district_file` in
`us/cross_grain_declarations.json`), and the shared cross-grain operator
applies it (see [US target nesting](us-target-nesting.md)). The median is
over every state's block of the concept, out-of-band blocks included. The
receipt records each block that the bound takes off under `bridge.unbound`,
with its factor.

On the pinned feed the band drops three blocks (the median is over all 44
blocks of the measure):

| State | Measure | Factor | Median | Relative |
|---|---|---:|---:|---:|
| Arkansas | `net_capital_gains_amount` | 1.80 | 1.06 | 1.69 |
| Iowa | `net_capital_gains_amount` | 1.48 | 1.06 | 1.39 |
| New York | `rental_royalty_income_amount` | 1.92 | 1.01 | 1.91 |

That removes 34 district rows (Arkansas 4, Iowa 4, New York 26). The largest
gaps the band keeps are 1.226x (West Virginia capital gains), 1.217x
(Arkansas charitable amount, and New Jersey rental and royalty income at
0.822) and 1.195x (Pennsylvania taxable interest). So on this feed any
tolerance above the largest kept gap (1.226) and below Iowa's (1.386) drops
the same three. The band is a reviewed tolerance, not an estimate; changing
it moves the contract counts below, which a feed-gated test pins.

On the files of tax year 2022 the band dropped five other blocks, 44 rows:
Hawaii's qualified and ordinary dividends (relative 2.37 and 2.03),
Washington's charitable amount (1.32), Utah's tax-exempt interest (1.32)
and New York's rental and royalty income (0.68). The largest gap it kept
was 1.22x. New York's rental and royalty income is out of the band on both
files, below the median in tax year 2022 and above it in tax year 2023.

Before the re-pin, the compile had no Historic Table 2 state target for
charitable contributions, the QBI deduction or the interest-paid deduction.
Their district rows nested in the district file's own state row, lifted onto the
Historic Table 2 basis by a sibling concept (the level bridges), and the band
judged the bridges too. The re-pin removed the district file's state rows and
gave charitable contributions and the QBI deduction Historic Table 2 state
targets, so microcosm#1760 removed the level bridges. Until microcosm#1760
this stage also refused a district file whose own state row was not the sum
of its district rows; that state row is gone too.

Every district row records its parent (`cross_grain_parent`), what
reconciled it (`cross_grain_control`), the district file's own value
(`cross_grain_value_before`) and the factor (`cross_grain_factor`). These are
the keys of every row that the shared cross-grain operator reconciles.

### What stays off the surface

| Rows | Rows on the pinned feed | Why |
|---|---:|---|
| District rows of the 4 measures in the `deferred_district_measures` register | 1,744 | The compiler drops them (`us/fiscal_target_registers.json`, one reason per measure). The premium tax credit's district rows have no state parent: the CMS 2024 ACA rows supersede its state rows, and the local `aca` family (microcosm#1994) binds only the CMS APTC recipients by state, which no declared relation makes their parent. The district file's mortgage interest (`mortgage_interest_paid_*`, column A19300) is one part of the interest-paid deduction and binds no variable under that id; which variable it binds is a decision of its own (microcosm#1731). Until microcosm#1731 the register held 14 measures (6,104 rows); the other ten compile now |
| District rows of states with one district on the 118th plan (AK, DE, DC, ND, SD, VT, WY) | 462 | The district row is the whole state, so it carries no district information. Through the crosswalk it is 7 districts on the 119th plan x 60 measures and the six AGI-class rows (343 with the 49 measures before microcosm#1731). Montana has two districts on the 118th plan, so its rows nest. On the 117th plan, the plan of the file of tax year 2022, Montana had one district, and these rows were 9 districts x 50 measures, 450 rows |
| District rows of the three out-of-band blocks | 34 | The factor band (above) |

The district file of tax year 2023 has no EITC amount: Chronicle leaves out
IRS column A59660, whose units are mixed (chronicle#449). So the 427 district
rows of that measure on the file of tax year 2022 have no successor. The
district surface binds 60 measures: the 49 it bound before microcosm#1731,
the ten that left the deferred register then (wages, taxable income, the
child tax credit, real estate taxes and limited state and local taxes,
returns and amounts), and the returns with itemized deductions.

North Carolina's district rows are bound. Before #1043 the packaged
117th→119th crosswalk was built from NC's 2016 plan rather than the 2019 plan
the 117th Congress used, and 37.0% of NC's population mapped to a different
119th district than the block plan registry (#1041) puts it in. #1043 rebuilt
the crosswalk from the registry. `STATE_CD_EXCLUDED_CD_STATES` is empty, and a
test pins the crosswalk digest it was reviewed against, so a later crosswalk
change forces the same review. Since the move to the district file of tax
year 2023, that digest is the 118th→119th crosswalk's (`e3b65d94…`), which is
built from the Census block equivalency files of the two plans (see District
plans below).

### Counts on the pinned feed

| Family | `state_cd` |
|---|---:|
| `usda_snap` | 153 |
| `cms_medicaid` (enrollment) | 51 |
| `irs_soi` state, Historic Table 2 | 4,533 |
| `irs_soi` district (429 districts x 60 measures, less 34 banded) | 25,706 |
| `irs_soi` district AGI classes (429 districts x 3 classes x 2 measures) | 2,574 |
| **Admin specs** | **33,017** |

Every district row nests in a Historic Table 2 parent: its state row, or, for
an AGI class, its state's bands of the class. The 2,901 (state, concept)
district blocks each sum to their parent within 1e-9. Adding the 487
population marginals gives 33,504 targets, before the holdout. Since
microcosm#1731 the ten measures that left the deferred register add 429
district rows each and 44 blocks each (20,987 district rows, 25,622 admin
specs, 2,153 blocks and 26,109 targets before), and the district file's AGI
classes from $100,000 up add 2,574 district rows and 264 blocks (29,912 admin
specs, 2,593 blocks and 30,399 targets before), and the returns with
itemized deductions 51 state rows, 429 district rows and 44 blocks (32,486
admin specs, 2,857 blocks and 32,973 targets before). Since
microcosm#1850 the `snap` family keeps the 51 state rows of the FNS
average monthly SNAP persons beside the household and benefit rows (32,966
admin specs and 33,453 targets before). The Historic
Table 2 state count includes the 408 state AGI-band rows of #940 and, since
the 2026-11-30 re-pin, the 204 state rows of charitable contributions and the
QBI deduction, since 7 December 2026 the 51 state rows of the filer count
(individuals on returns), which the compile dropped before, and since 8
December 2026 the 102 state rows of the top taxable-interest band, which the
band package of tax year 2023 splits at $1 million. Since microcosm#1720 it
leaves out the 102 state premium tax credit rows, which the CMS 2024 ACA rows
supersede (4,584 state rows, 25,724 admin specs and 26,211 targets before).
Since microcosm#1731 it includes the 51 state rows of the returns with
itemized deductions (4,482 before).
On the files of tax year 2022 the surface had 25,941 admin specs (4,482
Historic Table 2 state rows and 21,306 district rows: 427 districts x 50
measures, less 44 banded). On the previous pin (Chronicle `41b2fb2`) the
surface had 26,425 admin specs: 4,227 Historic Table 2 state rows, 302
district-file state rows under the level bridges and 21,743 district rows (51
measures, less 34 banded). The feed-gated test
`test_pinned_feed_state_cd_surface_matches_its_contract` pins these counts
and the reconciliation.

### District plans

The SOI district file of tax year 2023 is tabulated on the 118th-Congress
plan, and the households carry 119th-plan districts (drawn within their PUMA
from the ladder). The compiler maps the 118th rows onto the 119th plan with
the packaged 2020-block population crosswalk of that plan
(`congressional_district_vintage_crosswalk_118_to_119.csv`, sha256
`e3b65d94…`), built from the Census block equivalency files of the two plans
([the crosswalk notes](../packages/microcosm-build/src/microcosm/build/us_runtime/data/CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK.md)).
The two plans differ only in the five states that were redrawn for the 119th
Congress (Alabama, Georgia, Louisiana, New York and North Carolina). The
compile reads the source plan from the crosswalk, and `state_cd` uses that
mapping as is and records the crosswalk's sha256. The file of tax year 2022
was on the 117th plan, and the compile mapped it with the 117th→119th
crosswalk, which #1043 builds from the block plan registry (#1041); the
location draw still names that one. The mapping assumes returns spread with
population inside each intersection of the two plans. A household column on
the file's plan (`congressional_district_geoid__118th_congress`, which the
location v1 block draw writes when that plan of the registry is attached to
its ladder) would let these targets bind as exact block sums with no
crosswalk; the district rows are materialized against one named household
column, so that change is a parameter, not a rewrite.

### Sigma

No fact in the pinned feed carries an uncertainty field, and IRS SOI tables
are administrative. `target_roles.json` records `sigma` for every target (`null`,
`sigma_basis: "not_provided_by_feed"`), so a feed that supplies standard
errors surfaces them. The calibration loss is unchanged: fixed-scale capped
relative error.

## CD holdout and the pro-rata baseline

`state_cd` holds a hash-assigned subset of its district targets out of
calibration and scores it afterwards (`--cd-holdout-fraction`, default 0.1 in
`state_cd`, 0 elsewhere).

**The held unit is a (state, SOI concept family) block** of district targets,
not a single district or target. With a state total and its sibling districts
trained, one held district is pinned by adding up, so it would score
perfectly for free. A concept family also groups measures that add up to each
other: every EITC measure is one family, because the per-child rows sum to
the EITC total. The state totals stay trained; the question a held block
answers is how well the calibrated file splits a known state total across
districts.

**Assignment** is `microcosm.build.holdout.hash_holdout_unit`: SHA-256 of a
salt and the unit key `"<state_fips>|<family>"`, read as a uniform on
[0, 1), held iff below the fraction. It is deterministic, does not depend on
which other units exist or their order, and is nested in the fraction. Held
targets are never built into the calibrator's `TargetSet`
(`calibration_target_set`); a property test spies on the solve to check it.

**The baseline** allocates each held target's state parent by population:
`parent x district population / state population`, both from the PUMA
ladder's 119th-plan district overlap populations, so a held block's baseline
sums to its parent exactly. `calibration_summary.json` → `cd_holdout`
scores the held targets under the design weights, the calibrated weights and
the baseline (mean, median and p90 absolute relative error, share within 10%,
the capped loss the solve minimizes, per family, and the share of targets
where the calibration beats the baseline). It is report-only.

## Scored-only district measures

A district row trains unless an open issue or pull request says that the row
and the household measure count different things. Otherwise it is compiled
and scored in every run, and never trained. State rows train in every case
(ruled on 10 December 2026, microcosm#1731). The `scored_only_district_measures`
register in `us/fiscal_target_registers.json` lists these measures, each with
its reason and the issues, pull requests or documents that hold the question:

| Measures | References | What the row and the household measure count |
|---|---|---|
| `net_capital_gains_returns` | microcosm#2136, [the capital gains concepts](us-soi-capital-gains-concepts.md) | The returns with a line-7 gain or loss. The state row is a share of the Table 1.4 control of gain returns (factor 0.4203), so a district row assumes its share of line-7 returns is its share of gain returns. The amount trains |
| `wages_salaries_*` (amount and returns) | microcosm#1191 | The wages of Form 1040 line 1z (A00200, from W-2 box 1), which leave out traditional 401(k) and 403(b) elective deferrals, against the gross `employment_income`; the wage the engine taxes is `irs_employment_income`, net of `pre_tax_contributions`. The returns are those with a line-1z wage, the row the tax units with a positive gross wage |

The Schedule C, partnership and S corporation, and rental and royalty
amounts and returns left the register when microcosm#1230 bound their rows
to the signed concepts that the IRS columns count (microcosm#1228). The
return count and the individuals on returns left it when microcosm#2098
masked every SOI row to the tax units that file (microcosm#1644). The
income tax liability amount and returns (`income_tax_liability_*`) left it
when microcosm#2121 bound their rows to Form 1040 line 22, SOI's income tax
after credits (A06500 and N06500, microcosm#1539). Their district rows
train. Who files is still open for refundable credits
(microcosm#1133), and it bears on how many tax units the model counts, not
on what the rows count.

**The role.** In materialize, before the draw, `assign_scored_only_roles`
(`tools/us_acs_local_cd_surface.py`) gives each district row of a listed
measure its (state, concept family) unit and the role `scored_only`. The draw
never sees such a row and `calibration_target_set` never builds it, as for a
held row. A district row of a listed measure with no state parent is refused,
because the baseline could not score it. The draw does not depend on which
other units exist, so these rows leave it without moving any other unit.
Only `state_cd` reads the register: `full` in this tool and the national
build bind the same district rows and train them.

**The score.** `calibration_summary.json` → `cd_scored_only` scores these
rows in the form of `cd_holdout`, against the same pro-rata baseline, with
the register's measures, reasons and references at its head. It is
report-only, and it stays apart from the random holdout's score.

## Effective sample size and weight by origin

`calibration_summary.json` → `weight_origin` records, at the design and at
the calibrated weights:

- Kish ESS over rows: nationally, per spine, per state and per district
  (each with its distribution);
- Kish ESS over **distinct households**: rows summed by (`household_spine`,
  `household_source_id`). ACS source ids are pre-offset and collide with donor
  ids, so the spine is part of the key; a donor household's native row and its
  PUF-detail clone count once. `rows_without_source_id` counts the rows that
  have no source id and so belong to no distinct household;
- the share of total weight on the heaviest 1% of records;
- household-weight share by spine.

By congressional district it records what the weights do to each district,
each map with its distribution across districts beside it
(`<map>_distribution`):

- `rows_by_district`;
- `effective_sample_size_distinct_households_by_district`: Kish ESS over the
  district's distinct source households. Copies of one household in a
  district count once, with their weights summed; a household copied into two
  districts counts in each;
- `top_5_rows_weight_share_by_district` and
  `top_1pct_weight_share_by_district`: the share of the district's weight on
  its 5 heaviest rows and on its heaviest 1% of rows, rounded up to a whole
  row;
- `rows_holding_half_weight_by_district`: the fewest rows, heaviest first,
  that hold half the district's weight;
- `donor_weight_share_by_district`: the share of the district's weight on
  rows of the donor spine (`donor_spine`, `asec_puf`).

`district_effective_sample_size_summary` gives the lowest, the 10th
percentile, the median, the 90th percentile and the highest district ESS,
over rows and over distinct households, and how many districts are under
100, 150 and 200. These thresholds are for reading the evidence: no gate
reads them.

All of it is report-only. The measures are functions of the lean frame's
household columns (`congressional_district_geoid`, `household_spine`,
`household_source_id`) and a weight vector
(`cd_surface.district_weight_measures`, called by
`cd_surface.weight_origin_summary`), so an engine-free harness computes the
same figures from a stored checkpoint and its `weights_latest.npz`.

The weight cap and `l2_lambda` are unchanged; the concentration they allow is
a known issue (`low_effective_sample_size_lambda_zero`) under review. This
reports it rather than tuning it.

## Fit by family, level and role

`calibration_summary.json` → `fit_by_family_level_role` scores every target
row on the surface, trained or not, at the design and at the calibrated
weights. A cell is the rows with one `family`, one `geography_level` and one
`role`. The cells are whatever roles `target_roles.json` carries, so a new
role makes new cells; `rows_by_role` counts the rows of each. Each cell gives
its row count and, for each weight vector, the held-out scoring's error
summary (`microcosm.build.target_holdouts.error_summary`): the absolute
relative error `|estimate - target| / max(|target|, 1)` (mean, median, 90th
percentile and largest), the share of rows within 10% (an error of at most
0.10), and the capped loss with every row at `--target-loss-cap`. An estimate
is the target matrix's row times the weights in float64, a block of rows at a
time (`cd_surface.row_estimates`). It is report-only; a harness computes the
same table from a stored checkpoint with `cd_surface.fit_by_family_level_role`.

## Development rungs

`--sample-fraction` draws a development rung, one of the stacked pool's
f001, f004, f010 or f025 (`tools/build_us_multispine_pool.py`; DESIGN.md
"Production US stacked spine" names f001, f010 and f100).

- **The draw.** It samples whole households with
  `microcosm.build.frame_sampling.sample_frame_households`, taking
  `floor(fraction x n_h)` in every (spine, district) stratum `h`.
- **The weights.** Each drawn household's weight is scaled by its stratum's
  inverse sampling rate `n_h / k_h`, so a drawn stratum keeps its household
  mass in expectation (exactly, when a stratum's weights are equal). Each
  spine is then scaled to its full household mass.
- **Strata that draw nothing.** A stratum that floors to zero draws loses its
  households, and its weight is spread over the rest of its spine. The
  receipt records how many strata that is and their weight share. At f001
  this is material for the donor spine, whose district strata are small, so
  read district-level evidence from f010 or above.
- **Refusals.** `run_identity.json` records the rung, seed and selected-id
  digest. The calibrate stage re-draws the same households before attaching
  weights and refuses a mismatch, and `--stage package` refuses any rung but
  f100. It also records the staging H5's SHA-256 (`staging_sha256`), hashed
  before materialize reads the file. Every read of the staging H5 by
  materialize, at every rung including f100, and calibrate's read for the
  calibrated H5 refuse a file whose bytes, when the read opens it, are not
  that digest, so a staging file replaced after it was hashed is refused
  before any table is read for the run (the check against refused pool
  files, which comes first, reads the stored household weights).
- **Memory.** Materialize never holds every column of every household, at
  any rung, full size included (tracker tasks 3.1 · 7 and 3.1 · 8). It
  loads the staging H5's household table whole and, of the other tables,
  the columns its steps read in the frame (`_materialize_columns`), for
  every row, so the hours and self-employment refusals, ACS take-up, the
  draw and the take-up steps run on every household as at full size. The
  take-up steps' first engine run reads every column of the rung's
  households, a batch at a time, into household batch files (below). Then
  the county income pass, on a county SOI surface, and the engine pass read
  every other column of the rung's households from the file a chunk at a
  time: the income pass into each chunk it computes, the engine pass into
  chunk files ("Chunks in the worker pool"). Part of its memory does not
  shrink with the rung: the loaded columns for every row, and, while the
  file is open for the batch files, the income pass and the chunk files,
  every string column, object column and nullable-Boolean column holding a
  missing value, for every row (they can only be decoded whole). The rest
  grows with the rung; read time does not. The take-up steps' batch files
  and the chunk files each need free disk about the size of the rung's
  households with every column: before each set of files is written, the
  checkpoint directory's disk must have one and a half times its estimated
  size free, or the stage stops. The calibrate stage re-draws the rung from
  its own read of the staging H5: the person columns its steps read and the
  other tables whole, for every row.

## Target matrix storage

The materialize stage writes four files:

- `target_frame_lean.h5`: structure only (household id, geography, spine,
  source id, design weight; person memberships; group ids).
- `target_registry.json`: every target as a `TargetSpec` with its
  calibration hierarchy, held-out targets included. Its spec count and
  digest therefore identify the materialized surface, not the trained set;
  the trained count is `calibration_summary.json`'s `n_targets`, and the
  roles file says which rows trained.
- `target_matrix.npz`: a (targets x households) CSR matrix with float32
  values, row *i* of which is registry spec *i*.
- `target_roles.json`, row-aligned with both: role (train or holdout),
  holdout unit, geography, sigma, and for district rows their state parent
  and pro-rata populations.

No dense households x targets matrix exists at any point. Each engine chunk's
columns go straight into the CSR. District SOI rows are not materialized: the
compile nests every district row in a state parent (microcosm#1760), and each
district row is its parent's stored row restricted to the district's
households (`cd_surface.split_district_rows`, on the shared
`target_matrix.split_parent_rows` that also splits the county rows). The
engine pass therefore materializes no column for a district row that names
one parent. A row of the district file's top AGI class, $500,000 or more,
names the two state bands whose sum is its control, so the engine pass
materializes it directly (microcosm#1731). On the district feed, the
`state_cd` and `full` modes split 27,422 district rows from
2,813 state parents and materialize the 858 rows of the top class
directly (26,993 rows split from 2,769 parents before the returns with
itemized deductions, 25,277 from 2,593 before the AGI classes, and 20,987
from 2,153 before the ten measures of microcosm#1731).

The split equals the direct materialization for two reasons:

- The compile refuses a block whose parent materializes differently from its
  district rows (`soi_materializer_semantics`).
- The SOI slice masks a tax unit by its household's state and district.

The split refuses a stored household of a parent whose district has no row
in the parent's block, and names it: its congressional district is not one of
its state's current-plan districts, or the block is missing that district's
row. Before any engine work, the plan refuses a district row whose parent is
not a target of the run, is not a state row, or is in another state. A
district row that names no parent is materialized directly, as any other
target.

The first chunk of every run also materializes one district row of each
concept directly and compares it, bit for bit, with the row split from its
parent. That is the evidence that the engine's district mask is the
households' district code, and that the parent measures what its district
rows measure. The concept key (`soi_materializer_semantics`) chooses these
rows, so a field the materializer reads that the key omits would be checked
for one row of the merged concepts only.

`materialize_rss.json` → `district_split_check` records the district rows
split, their parents, the district rows materialized directly, and the rows
the first chunk checked with the nonzero households they covered.

The calibrate stage builds each training target from its registry spec
(value, metadata, hierarchy) with a callable measure that reads its CSR row,
so the calibrate kernel's own `build_constraint_matrix` compiles them one row
at a time, unchanged, and the schema-8 `calibration_diagnostics.json` names
each measure by its matrix row (`target_matrix_row[i]`).

A differential test materializes the fixture both ways: dense float32
columns compiled by the kernel from frame columns, and the CSR whose district
rows are split from their parents, through the checkpoint. It requires the
identical constraint matrix and the identical calibrated weights.

### Chunks in the worker pool

The engine pass runs its household chunks (`--hh-chunk`, each in engine
batches of `--batch` households) in worker processes of the shared pool
(`microcosm.build.worker_pool`, tracker task 2.5 · 1), unless the chunks'
plan runs them in the materialize process (below). Either way each chunk is
read from a file of its own:

- **Chunk files.** The frame holds only the columns materialize loads
  ("Development rungs", above), so once the take-up steps are done the
  materialize process opens the staging H5 once more, refusing bytes other
  than the run identity's `staging_sha256`, for the county income pass and
  the chunks (tracker task 3.1 · 8). `held_back_columns.json` names the
  columns policyengine-us computes among those the file stores and those
  the frame holds. When the stage enters its chunks, it writes each chunk's
  households, persons and groups, with every stored column, the frame's
  columns taking the frame's cells, and without the columns policyengine-us
  computes, to a household batch file of its own (`_StagingBatchFiles`, the
  take-up runs' writer, with `HouseholdBatchFiles` in
  `microcosm.build.us_runtime.household_batch_files`, the file store the
  national release's pooled stages use; tracker task 3.1 · 4a), in a new
  directory in the checkpoint directory whose name starts with
  `materialize_chunks`, recording each file's SHA-256. Every run writes
  them, `MICROCOSM_LOCAL_MATERIALIZE_WORKERS=serial` included. Each chunk is
  pickled straight into its file, so its whole pickle is never held in
  memory, and before the first file the store asks for one and a half times
  the files' estimated size free on the checkpoint directory's disk. For
  several chunks, the nesting checks run on the frame before the first file
  is written, and a failure is kept, not raised, until the fills are
  decided, so that a fill refusal comes first, as when the whole frame was
  filled before the checks; a frame that fails a nesting check therefore has
  every chunk file written before it is refused. The same read counts each
  chunk's nulls in every column, the take-up columns included, and tries
  each registered column's fill on it. The reviewed-null fills are then
  decided from the summed counts, with the whole-frame fill's refusals and
  `reviewed_null_fills.json` (`decide_reviewed_fills`): a registered column
  whose fill fails in any chunk stops the stage, the first in fill order,
  before `reviewed_null_fills.json` is written and before any chunk runs.
  Then a kept nesting failure stops it. Next the stage keeps only what the
  steps after the engine pass read (`frame_for_later_steps`): the household
  table, each person's id and memberships, the county validation's person
  earnings and income inputs (`county_surface.VALIDATION_PERSON_COLUMNS`)
  and each group's id, the person and group columns copied into new arrays
  so that no array of a dropped column stays in memory. It then refuses a
  staging H5 whose bytes changed while it was read, closes it and drops
  every reference to it, so that its decoded text columns leave memory
  before the chunks' pool is planned. The chunk files' directory is removed
  when the stage leaves the chunks, also when it fails, a refusal above
  included. Before its first step, `do_materialize` removes
  every directory in the checkpoint directory whose name starts with
  `materialize_chunks`, `take_up_batches`, `ssi_medicaid_take_up_batches` or
  `snap_take_up_batches` (those a killed run left, the fixed directories of
  runs before tracker task 3.1 · 4a, and the take-up directories of runs
  before tracker task 3.1 · 5), and prints each.
- **Workers.** Each worker loads policyengine-us and the release tools itself,
  with the release tools' shared worker loader (`start_release_tool_worker`
  in `microcosm.build.us_runtime.target_compilation_pool`, which refuses a
  local-area release tool whose bytes differ from the materialize process's),
  reads only its chunk's file (refusing one whose bytes do not hash to the
  recorded digest, or that holds another chunk), fills its reviewed nulls
  with the decided fills (`apply_reviewed_fills`), runs the engine over it,
  and runs both district-row checks on it: the comparison with the state
  parents, and in chunk 0 the direct row per carrier. It returns the chunk's
  nonzero matrix entries and the check counts. A run whose plan keeps the
  chunks in the materialize process reads and runs the same chunk files
  there with the same worker class (`_LocalMaterializeWorker`), one chunk
  after another.
- **Assembly.** The materialize process adds the results in chunk order, as a
  serial run does, so `target_matrix.npz`, the lean checkpoint, the roles,
  the registry and `run_identity.json` are the serial run's, byte for byte,
  apart from run metadata: the take-up steps' wall times and peaks, and
  their `engine_runs` (below).
  A chunk that compiled a different target set is refused when its result
  comes back. The first error to reach the materialize process from any
  running chunk stops the run, so where a serial run reports an earlier
  chunk's error, a pooled run can report a later chunk's; neither writes
  outputs.
- **How many workers.** The pooled-stage planner plans the chunks' pool
  once the chunk files are written and the staging H5 is closed, with its
  `materialize_chunks` stage (`LOCAL_AREA_STAGES` in
  `microcosm.build.pool_planner`, tracker task 3.1 · 2), as the release
  build plans its input runs: one unit per chunk, and W, one worker's
  planned peak, for the largest engine batch (`--batch` households, or the
  largest chunk when smaller). Until a build measures the stage, W is
  post-export scoring's interim figure: 6 GiB for batches of 2,000 or fewer
  households, 8 GiB above. The room is the budget (`--memory-budget`, 75% of
  memory by default) less the materialize process's footprint at that
  moment and 1 GiB for the chunks' results. Unset, blank or `auto` gives
  min(cores − 1, ⌊room ÷ W⌋, chunks) workers; a number of workers set in
  `MICROCOSM_LOCAL_MATERIALIZE_WORKERS` is used as given, at most one per
  chunk; `serial` runs the chunks in the materialize process. One chunk, no
  room for one worker, or a footprint that cannot be read also runs them
  there, and the plan says why. A setting that is not one stops the stage
  before the staging inputs are hashed. Each worker is capped at
  max(W, room ÷ workers) of memory footprint, with the worker count after
  it is lowered to the number of chunks, so a run of few chunks gives each
  worker a larger share of the room; each is replaced after 2 chunks, and
  inherits the materialize process's thread variables. New
  chunks and worker starts, first starts and replacements, wait while the
  machine's free memory, less what busy workers may still grow by to reach
  W each, is below W, as in the build's other pools (tracker task 2.6 · 3);
  when no worker is starting or running a chunk, the next one goes out
  anyway, so at worst the chunks run one at a time. A worker replaced after
  its second chunk may then still be exiting, and holding its memory, when
  its replacement starts.
- **Records.** The stage prints the chunks' plan when it is made, and one
  line when the pool starts holding chunks for lack of free memory and one
  when it stops.
  `materialize_rss.json` → `materialize_workers` records the plan and, for a
  pooled run, the chunk count, the materialize process's footprint when the
  pool started and the pool's report; a pooled run's `chunk_stats` entries
  record each chunk's wall time in its worker, the worker's process id and its
  footprint when the chunk ended. The pool's report includes the holds for
  free memory, the seconds held, the lowest free-memory reading and the chunks
  sent while held. Both are run metadata.
  `materialize_peak_rss_gb` is the materialize process's own peak; in a
  pooled run it leaves out the workers, whose footprints are in
  `chunk_stats` and the pool's report.
  The plan records the most households of one engine batch as
  `maximum_batch_size`. The chunks' pool and the take-up runs' pools also
  send their plan, and once closed their report, to
  telemetry as progress of the `materialize` stage under `pool_records`, by
  their stage's name, which the per-stage cost model reads
  (`docs/stage-cost-model.md`, tracker task 3.1 · 2).

### Take-up runs in the worker pool

Before the chunks, materialize assigns take-up on the ACS rows. Its three
default steps run policyengine-us eight times. Adding `tanf` to `--families`
adds two runs between ACA and SNAP. All steps share one context
(`_TakeUpEngineRuns`, tracker task 3.1 · 5):

- the SSI and Medicaid step, four runs: December `uncapped_ssi` and
  `is_medicaid_eligible` over the donor households, then over the ACS
  households, the Medicaid run with the SSI take-up the step has just
  assigned;
- the ACA step, two runs: the national release tool's ACA source-input run
  over the donor households, then over the ACS households, each with its
  target tables (the full tables, then what the donor rows leave of them);
- the optional TANF step runs the state programs on donors and then ACS.
  It reads each program's period from the engine. Positive yearly payments
  count for twelve months and monthly payments count only in paid months.
  Each participating donor contributes its pooled weight times that share.
  ACS units with a positive share fill the remaining FY2024 state count,
  floored at zero. Any member's positive PAP puts a unit first. Other units
  follow in ascending order of adjusted wages plus net self-employment
  income per member. Only reviewed zero defaults fill income blanks.
  A fixed random draw per unit, keyed on SERIALNO and the lowest SPORDER,
  breaks ties, so reporters come in random order. Include the crossing unit only
  if it brings the total closer. A short state takes every eligible unit and
  records its deficit. For future eligibility expansions, other units draw
  at the official count divided by the full donor and ACS domain, capped at
  one (zero for an empty domain). PAP includes general assistance and leaves
  `receives_tanf` unchanged. The checkpoint binds `acs_local_tanf_take_up.npz`
  and its replay by digest. Without this family the seeded TANF flags stand.
- the SNAP step, two runs: `snap_benefit_month_share`, each SPM unit's share
  of 2024's twelve months with a positive `snap_if_takes_up`, over the donor
  households, then over the ACS households.

Each step hands the context the frame it was given, which holds only the
columns the steps read; each run builds its view of the masked persons'
households from that frame and computes them in batches of up to
`--hh-chunk` households, read from household batch files that hold every
column (tracker task 3.1 · 7). Unless a run's plan runs them in the
materialize process (below), each run's batches run in worker processes of
the shared pool (tracker tasks 2.5 · 2 and 3.1 · 5). The county AGI
pre-check (`tools/check_us_acs_county_agi_support.py`) runs the first two
steps in a context with no request to plan a pool, so their six runs compute
their batches in its own process, from batch files in a new directory beside
the staging H5 whose name starts with `county_agi_take_up_batches`, removed
when the steps are done; it first removes such directories a killed
pre-check left (two pre-checks beside one staging H5 at once are not
supported: each would remove the other's).

- **Batch files.** The steps' first run, December SSI amounts over the donor
  households, reads the staging H5 once more (refusing bytes other than the
  run identity's `staging_sha256`) and writes two sets of household batch
  files (`_StagingBatchFiles`, `HouseholdBatchFiles` as the national input
  runs write theirs; tracker task 3.1 · 4a): the donor households and the ACS
  households, each in a new directory in the checkpoint directory whose name
  starts with `take_up_batches`, each file with its SHA-256. Each batch holds
  the households the whole view's batch plan gives it, in the same order,
  with every stored column, the frame's columns taking the frame's cells,
  and without the columns policyengine-us computes. The file is closed
  before any engine run starts, and every run of the three steps reads the
  set of its households. Each run prepares its view as the engine-pass
  contract prepared the whole view (`_prepass_view_contract`): an ACA input
  still null reads its engine default, and the reviewed-null fills are
  decided from the batches' null counts and the view's take-up columns,
  with the same refusals. Each unit carries the batch's cells of the take-up
  columns as the frame holds them when the run starts, so the ACA runs see
  the SSI and Medicaid take-up and the SNAP runs the ACA take-up too
  (`InputRunUnit.columns`), and its worker sets them on the batch and then
  fills the batch's reviewed nulls (`_StagingBatchWorker`). Before a set's
  first file the store asks for one and a half times the set's estimated
  size free on the checkpoint directory's disk (the first batch's file size,
  counted as it is pickled, per household) and refuses with
  `HouseholdBatchFileError` if it is not. Leaving the steps, also when one fails, removes both directories;
  `do_materialize` removes the directories a killed run left before its
  first step (above).
- **Workers.** Each run's batches run in the national release tool's pooled
  runner (`_run_input_batches_in_pool` in
  `tools/build_us_fiscal_refresh_release.py`), as the national input run of
  the same pass, December SSI amounts, Medicaid eligibility, ACA source
  inputs or SNAP eligibility, in workers of the local-area tool
  (`_StagingBatchWorker`) that each hold that run's national worker
  (`_InputRunWorker`). Each worker loads policyengine-us, the local-area tool
  and the national release tool with the release tools' shared worker
  loader, refusing either tool if its bytes differ from the materialize
  process's, reads only its batches' files (refusing changed bytes), sets
  the cells the unit carries on the batch, fills its reviewed nulls, and
  runs the national release tool's per-batch
  function, which the tool's own batch loops call too: `_december_ssi_batch`,
  `_medicaid_eligibility_batch`, `_aca_source_input_batch` (with the run's
  target tables) or `_snap_eligibility_batch` (with `benefit_month_share`).
  The materialize process places each batch's results by ID, person values by
  person, ACA columns by tax unit and month shares by SPM unit, as the batch
  loops do, so `acs_local_ssi_medicaid_take_up.npz`,
  `acs_local_aca_take_up.npz`, `acs_local_snap_take_up.npz`, their
  `assigned_sha256` and the take-up columns are the serial steps', byte for
  byte. A run whose plan keeps it in the materialize process reads and runs
  the same batch files there with the same worker class, one batch after
  another; there a batch's exception is raised as it is.
- **Errors.** An exception a batch raises in a worker comes back as the
  batch's failure; the materialize process raises it, with its own class and
  message, when it reaches that batch in batch order, as the national input
  runs do. So a batch the engine refuses with `ValueError` (an engine that
  computed a population-wide sum, for example) ends the step with the serial
  step's message, and an engine crash ends it with the serial step's error.
  A changed batch file stops the run with `HouseholdBatchFileError`. Only a
  batch whose worker exits (a crash, the memory cap) or raises `MemoryError`
  runs again, once, in a fresh worker; a batch that fails so a second time
  stops the run as the pool's `WorkerPoolUnitError`. Neither writes outputs.
- **How many workers.** The pooled-stage planner plans each run's pool once
  its view is prepared, after the steps' batch files are written, with its
  local-area stage of the run's pass (`december_ssi_amounts`,
  `medicaid_eligibility`, `aca_source_inputs` or `snap_eligibility` in
  `LOCAL_AREA_STAGES`, tracker tasks 3.1 · 2 and 3.1 · 5): one unit per batch,
  and W, one worker's planned peak, for the largest batch's households. Until
  a build measures the stage, W is 6 GiB for batches of 2,000 or fewer
  households and 16 GiB above. The 16 GiB is a planning figure, not a
  measurement: no run has measured one worker at the default 40,000
  households. A pooled batch that needs more than its worker's cap stops the
  stage after its second attempt; a run in the materialize process has no
  cap. The room is the budget less the materialize process's
  footprint at that moment (which holds the steps' columns and the view) and
  1 GiB for the run's results. `MICROCOSM_LOCAL_MATERIALIZE_WORKERS` sets the
  workers as for the chunks: min(cores − 1, ⌊room ÷ W⌋, batches) for `auto`,
  a number as given (at most one per batch), or `serial`. One batch, no room
  for one worker, or a footprint that cannot be read runs the run's batches
  in the materialize process, as a serial run does. Each worker is capped at
  max(W, room ÷ workers), with the worker count after it is lowered to the
  number of batches, and replaced after 2 batches. New batches and
  worker starts, first starts and replacements, wait while the machine's
  free memory, less what busy workers may still grow by to reach W each, is
  below W, as in materialize's pool and the build's other pools (tracker
  task 2.6 · 3; Anthony, 11 December 2026); when no worker is starting or
  running a batch, the next one goes out anyway, so at worst a run's batches
  run one at a time.
- **Records.** Each run prints its plan, saying how much of the budget the
  materialize process's footprint and the run's results leave (an
  operator's count of workers can plan above it), the national runner's line
  with its batch and worker counts, and one line naming the national run
  ("The December SSI run", "The Medicaid eligibility run", "The ACA
  source-input run", "The SNAP eligibility run") when its pool starts holding
  batches for lack of free memory and one when it stops. Each step's
  receipt's `engine_prepass` (`run_identity.json` →
  `acs_local_ssi_medicaid_take_up`, `acs_local_aca_take_up` and
  `acs_local_snap_take_up`) records, under `engine_runs`, each of the step's
  runs: its name (the planner's stage name), household and person counts,
  for an ACA or SNAP run its tax-unit or SPM-unit count, plan, batch count,
  whether the run wrote the batch files or reused them, and wall time. For a
  run that uses the pool it also records the pool's worker count and the
  pool's report: run metadata. Since tracker task 3.1 · 4a it records no figures of
  its own for each batch or worker. The pool's report includes the holds for
  free memory, the seconds held, the lowest free-memory reading and the
  batches sent while held; it counts a worker stopped over its memory cap
  (`workers_stopped_over_cap`), holds its reading in `failed_attempts`, and
  records in `peak_worker_memory_bytes` the largest footprint of any worker,
  from which a full-size run measures W. Each run's plan, and once its pool
  has closed the pool's report, goes to telemetry under `pool_records`
  (above). `engine_prepass.peak_rss_gb` is the materialize process's own
  peak; in a pooled run it leaves out the workers.

## Where the chosen mode is recorded

- `materialize_rss.json` in the checkpoint directory (`soi_mode`), written by
  `--stage materialize`. Later stages never re-select targets; they read this
  file, whatever `--soi-mode` they are given.
- `gate_summary.json`, under `gates.calibration.calibrated_surface.soi_mode`
  (finalize), which `build_manifest.json` also embeds under `gates`.
- `build_manifest.json`, under `materialize.soi_mode` (package).
- The `refresh_recipe.release` command in `build_manifest.json` and
  `release_manifest.json`. A recipe written since microcosm#1528 names
  `--families` and `--soi-mode <mode>`, so re-running it reproduces the recorded
  surface even if a default changes again. An older recipe may name neither, so
  pass the recorded values, as this note's last section does for #974.

`--stage package` refuses a checkpoint whose `materialize_rss.json` does not
record one of the four modes, before any release directory exists.

`run_identity.json` names the policyengine-us version materialize ran on
(`engine_versions`). Calibrate, qa, finalize and package refuse a checkpoint of
another version, or one that names none, because its target matrix and take-up
are that engine's answers. Materialize reads the version it records when it
starts. Each worker that computes take-up batches or household chunks, in a pool
or in materialize's own process, compares that version with the one installed
when the worker is made and again after each batch or chunk, and stops the run
if they differ. Materialize compares them again before it writes the identity. A
process that has already loaded the engine also compares the version it loaded.

`state_cd` runs also record:

- `run_identity.json`: the sha256 of `target_registry.json`,
  `target_roles.json`, `target_matrix.npz` (with its shape and nnz) and the
  lean H5; the CD holdout (unit, salt, fraction, held units and targets); the
  scored-only receipt (`cd_scored_only`: each measure's rows, units, reason and
  references); the sampling rung. Calibrate and finalize refuse any of the
  four files whose bytes changed, and a `state_cd` identity without
  `cd_scored_only`, which older code materialized with those rows trained.
- `weights_latest.npz` and `calibration_summary.json` carry the digest of
  that run identity (`run_identity_sha256`) and the solver settings (weight
  cap, loss cap, `l2_lambda`, seed, epoch batch). `--resume` and the
  calibrate stage's "already complete" shortcut refuse weights or a summary
  from another materialization (another staging file, surface, holdout or
  sample) or other settings; finalize and package refuse a summary from
  another materialization.
- `consumer_export.json` (written with the calibrated H5) records the H5's
  sha256, the run-identity digest, the solver settings and a digest of the
  calibrated weights, which `calibration_summary.json` also records;
  `spine_qa.json` records the run-identity digest and the sha256 of the bytes
  it loaded, and the sha256 of each SNAP report QA writes beside it
  (`us_snap_caseload_composition_holdout.json` and `us_snap_state_fit.json`,
  microcosm#1712). QA before it opens the H5, and finalize and package before
  any release directory exists, refuse an export from another materialization,
  an H5 whose bytes are not the export's, and an export and summary that
  describe different weights (a recalibration that stopped part way). Finalize
  and package also refuse QA evidence from another materialization or of other
  bytes, and package refuses a recorded SNAP report whose bytes changed. The
  H5's path is not compared; its sha binds the bytes wherever they are reached
  from.
- A new materialize deletes the previous calibration outputs, consumer
  export, spine QA with its SNAP reports, and gate report. A solve deletes
  the previous summary, diagnostics, consumer export, null-fill manifest and
  spine QA with its SNAP reports (keeping the resume weights) before it
  starts; a calibrated H5 or gate report left from before fails the sha
  checks above. The "already complete" shortcut also
  requires the summary to record the saved weights' digest.
- Materialize refuses a district row without a positive ladder district and
  state population, since the pro-rata baseline could not score it.
- `calibration_summary.json`: `cd_holdout`, `cd_scored_only`, `weight_origin`
  (ESS nationally, per spine, per state and per district, over distinct
  households, and the top-1% weight share; by district, ESS over distinct
  households, the weight on the heaviest rows, the rows holding half the
  weight and the donor share; at the design and the calibrated weights),
  `fit_by_family_level_role`, `n_holdout_targets`, `n_scored_only_targets`
  and the checkpoint matrix's shape and nnz, beside the fit summary. The
  "already complete" shortcut recomputes this evidence from the checkpoint
  and the saved weights, and refuses a summary that records other evidence,
  such as one written before a field was added.
- `materialize_rss.json`: the full SOI surface receipt (`soi_surface`: counts,
  every drop reason, rebase factors, crosswalk digest, sigma), the holdout
  receipt with every held unit, the scored-only receipt, and the carrier
  check.
- `gate_summary.json`: `cd_holdout`, `cd_scored_only` and `weight_origin`
  (report-only), `district_ess_collapse` (report-only unless
  `--district-ess-gate-blocking`; its `distinct_households` block checks the
  same floors on district ESS over distinct source households and is always
  report-only), and the calibrated surface's trained, held-out and
  scored-only counts.
- `build_manifest.json`, under `materialize.cd_scored_only` (package).
- The release refresh recipe, which names `--cd-holdout-fraction`, and the
  district ESS gate's flags when they differ from the defaults.

## Operating notes

- The default command calibrates to `state`. The dense admin matrix is gone.
  The materialize process holds the loaded columns of every household and,
  while the staging H5 is open for the take-up batch files, the county
  income pass and the chunk files, its decoded text columns ("Development
  rungs"). While the chunks run it holds the kept frame, beside one engine
  chunk when they run in the materialize process, or one engine chunk in
  each worker when they are pooled (the default; "Chunks in the worker
  pool"). The calibrate stage's peak is the artifact write.
- A checkpoint written before the sparse matrix (measures as dense H5
  columns) is refused by `--stage calibrate`; re-run `--stage materialize`.
- To reproduce the 2026-09-22 hours rebuild (#974), pass
  `--families snap,medicaid,soi --soi-mode totals` on a compiler from before
  microcosm#1038; after it, `totals` no longer carried the 487 district-file
  premium-tax-credit return rows that run calibrated to, and microcosm#1994
  removed the mode.
  To rerun a build that ran as `full` after `b7922b089` with its families
  and mode, pass `--families snap,medicaid,soi --soi-mode full`. Both builds
  predate the `age` family, which `--families` now includes by default. On
  the current compiler the second command keeps the Census Vintage 2025
  population targets, not that build's 2020 ladder totals, whatever the
  families ([the state age groups note](us-acs-local-state-age.md)).
- A checkpoint materialized under an earlier default records its own mode and
  packages as that mode.
- `--soi-mode` only matters when `soi` is in `--families`. `state_cd` is
  meant to run with `cd` in `--geographies` (the default), so district
  population marginals are bound too; `--cd-holdout-fraction` above 0 is
  refused without `state_cd`.
