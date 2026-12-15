# US target sets

Every US release compiles the same target registry
(`us_runtime/fiscal_targets.py::compile_us_fiscal_target_registry`). Each
release then calibrates to a subset of it. Since microcosm#1728, that subset is
declared as data, for each product and mode, in
[`packages/microcosm-build/src/microcosm/build/us/spec/target_sets.yaml`](../packages/microcosm-build/src/microcosm/build/us/spec/target_sets.yaml).
The file is a typed resource of the US spec bundle (see "A typed resource of
the spec bundle" below).

- The shared reader and selector are in
  [`microcosm.calibrate.target_sets`](../packages/microcosm-calibrate/src/microcosm/calibrate/target_sets.py).
  They hold no country code.
- The US names (file, products, predicate, rule) are in
  [`microcosm.build.us_runtime.target_sets`](../packages/microcosm-build/src/microcosm/build/us_runtime/target_sets.py).
- The national tool (`tools/build_us_fiscal_refresh_release.py`,
  `_select_target_surface`) and the ACS local tool
  (`tools/build_us_acs_local_release.py`, `state_admin_surface` and
  `soi_surface_predicate`) select by the declarations.

The declarations replaced the selection code without a change to any target
surface (see "What the declarations select" below). The UK declares its target
sets the same way, with the same shared reader and selector
([UK target sets](uk-target-sets.md), microcosm#1759).

## The declaration

The file has one entry for each product:

| Product | Tool | Option | Default mode | Modes |
|---|---|---|---|---|
| `national` | `tools/build_us_fiscal_refresh_release.py` | `--target-surface` | `full` | `full`, `national_state` |
| `local` | `tools/build_us_acs_local_release.py` | `--soi-mode` | `state` | `state`, `full`, `state_cd`, `state_county` |

Each mode states three things:

1. **Compiled clauses.** Each clause keeps the compiled targets of some
   families at some levels that pass its tests:
   - `families` and `levels`: lists of names, or `"*"` for any;
   - `left_out_levels`: the levels of the clause's families that the clause
     leaves out on purpose, each with a `rationale` (see "Rows left out by
     level");
   - `metadata`: tests on metadata keys (`present`, `equals`, `not_equals`,
     `not_prefix`);
   - `exclude`: named predicates that drop a target (the national
     `congressional_district` classifier);
   - `rule`: a named rule that takes the clause's targets and returns the
     targets it keeps. No US clause names one: the local
     `state_cd_district_shares` rule went when the compile began to nest
     every district row in one call (microcosm#1760).

   The selection is each clause's targets in declaration order, and the
   compile order inside a clause. The local `--families` option turns
   clauses on by id: `snap`, `medicaid`, `soi`, `age` and `aca` by default,
   and `ssa` when asked for. The tool refuses an id that no family clause of
   the mode has, before it compiles. The two county clauses of `state_county`
   (`county_soi` and `acs_households`) are always on. They select the county
   rows that the compile makes from the county facts, which only this mode
   passes (microcosm#1760). The three population clauses of each local mode
   (`population_state`, `population_cd` and `population_county`) select the
   population rows that the compile makes from the PUMA ladder (decision 4 of
   microcosm#1760). `--geographies` turns on the clause of each level that it
   names.
2. **Built rows.** The rows a tool makes outside the compile. The selector
   does not make them, and the declaration names their family and levels so
   that it states the whole target set. No US mode has built rows since the
   compile makes the population rows (microcosm#1760). A state's total is
   the sum of its age rows of the newest Census estimate that the compile
   holds: in a local run, the Census Vintage 2025 age groups
   ([the state age groups note](us-acs-local-state-age.md)).
3. **Rationale.** Each clause and built entry says why the product keeps
   those rows, as the UK membership files
   (`uk/target_reference_membership.json`,
   `uk/local_target_reference_membership.json`) give a signed rationale for
   each exclusion.

A target's family is its `TargetSpec.family`. Its level comes from the level
rule that the file declares, in the form the UK file uses:

```yaml
level_rule:
  keys: [ledger_geography_level, geography_level]
  values: [country, state, congressional_district, county]
  conflict: refuse
```

- The level is the first of the two keys that has a value. A compiled target
  names its level in `ledger_geography_level`. A row that the compile makes
  from the PUMA ladder or the county facts names it in `geography_level`.
- The rule is closed: a compiled target has one of the four levels. A target
  at another level, a target with no level, and a target whose two keys
  disagree are refused.
- With a closed rule, the loader also holds the declarations to the four
  names: a clause or a built entry that names another level (for example a
  misspelled one) stops the load.

### Where the level check runs

The check runs once, where the targets are compiled. It is the last step of
`compile_us_fiscal_target_registry`
(`us_runtime.target_sets.require_declared_us_target_levels`), after the
period contract. Both release tools compile before they load a frame or run
the engine, so a new level in a feed stops a build before the build spends
any compute. One error lists every family and level that the rule does not
accept, with a count and some target names.

No later step refuses a target for its level. The target-loss rows
(`us_runtime.target_loss_weights.target_geography_level`, microcosm#1729)
read the level with the keys of the same rule and with no check, so a target
has one family and one level everywhere, and the solve is never the first
step to stop. A row that a tool makes for the solve alone has no level and
reads as `unspecified` there (the selection-mass protection rows of the
national tool).

On the pinned feed every compiled target sets `ledger_geography_level` only,
at `country`, `state` or `congressional_district`, so the check accepts the
feed; `test_us_target_sets.py` holds that with the pinned feed. The compile
has one derived row, the CHIP enrollment that it computes as combined
enrollment minus Medicaid enrollment when a feed has no direct CHIP fact.
That row had no level, and it now takes the level of the two rows it comes
from. The pinned feed has the direct fact, so it has no such row.

## What the declarations select

On the pinned `00151520` feed (10 December 2026, microcosm#1760), with the
SOI rows of tax year 2023, the national-to-state pass of decision 2 of
microcosm#1760 (twenty-five pairs, the four of rows 1 and 2, and the two of
the earned income credit) and the one call over the SOI levels, which nests
every district row in the compile and runs the state AGI bands as a
partition of their state row. The `TargetRegistry` version is an
order-sensitive content hash. The counts were those on `e24e290e` with the
SOI rows of tax year 2023 until the SNAP persons rows of microcosm#1850
(below). The last three columns give the counts on
`e24e290e` with the SOI rows of tax year 2022 (the re-pin of 7 December
2026), and on the two pins before it: `13294b93` (30 November 2026), and
`41b2fb2`, where the counts and versions were the same as on main
`0f963ac77`, before the declarations. The local rows are those of
`--families snap,medicaid,soi`, the default until microcosm#1528:

| Product | Mode | Targets | Registry version | With the SOI rows of tax year 2022 | On `13294b93` | On `41b2fb2` |
|---|---|---:|---|---:|---:|---:|
| `national` | `full` | 27,392 | `6e33ee1745a4` | 27,653 | 28,099 | 31,748 |
| `national` | `national_state` | 6,405 | `f99aec47ad30` | 6,347 | 6,197 | 6,102 |
| `local` | `state` | 4,686 compiled + 487 population = **5,173** | `33c321d9b3f8` (without population), `c62222dd1acb` (with population) | 5,122 | 5,071 | 4,380 + 487 = 4,867 |
| `local` | `full` | 25,673 compiled | `a6a428f4eb44` | 25,941 | 25,463 | 29,977 |
| `local` | `state_cd` | 25,673 compiled | `a6a428f4eb44` | 25,941 | 25,463 | 26,425 |
| `local` | `state_county` | 4,686 + 9,481 county rows = 14,167 compiled | `6a2cfca873c9` | 4,635 | 4,584 | 4,380 |

At the re-pin `full` began to nest its district rows in the Historic Table 2
state row, as `state_cd` does, and the district file lost its own state rows,
so the two modes now give the same rows. See [US Chronicle feed
re-pin](us-chronicle-feed-repin.md) for what moved. At the re-pin alone the
national counts were 28,116 and 6,316: the national-to-state pass then took 15
national SOI rows off (14 Historic Table 2 US rows and the second copy of the
US return count), and gave the state rows of those quantities the level of
the newer national row ([US target nesting](us-target-nesting.md)). A known
gap then holds 102 rows out of `national_state`, which had 6,301 targets
with them: the state rows of the charitable deduction. They cannot be met
together with the only national row of that quantity ([US target
nesting](us-target-nesting.md), "Three Schedule A items under Table 2.1").
`full` keeps them. Then the shared rule of one target for each calibration
cell (review of microcosm#1791) keeps one target for each of two national
cells that Table 1.1 and Table 1.2 both give with one value: the TY2023
return count and adjusted gross income. That takes `full` from 28,101 to
28,099 and `national_state` from 6,199 to 6,197.

At the re-pin to `e24e290e` (chronicle#461) the pass took six more pairs
under Table 2.1: the charitable deduction, and the SALT and real estate taxes
deductions. Their Historic Table 2 US rows stop binding: four on the earlier
feed, and the two charitable rows that this feed brings. The known gap and
its hold-out are retired, so the 102 charitable state rows bind in
`national_state` again: `full` goes from 28,099 to 28,095 and
`national_state` from 6,197 to 6,295. The local counts do not move. Their
versions move because 306 state values and 872 district values take the
level of the Table 2.1 rows.

The one call over the SOI levels (the follow-up PR to microcosm#1791) nests
every district row in its state row in the compile, before any mode selects
([US target nesting](us-target-nesting.md), "One call over the SOI levels").
So national `full` binds the district rows of local `state_cd`, and 921
district rows leave it: 441 in the eight states that are at-large on the
source plan, the 436 rows of the filer count, whose state and US rows the
compile then dropped, and 44 rows of the five blocks outside the bridge's
band. `full` went from 28,095 (`c5fab741c9b2`) to 27,174 (`e7d30aa39523`),
and `national_state` kept its rows and its version. The local counts did not
move. The versions of local `full` and `state_cd` moved (`4b25bbad85bf`
before) because the district rows' metadata moved; their values moved in the
last bits only.

Then the compile kept the filer count (individuals on returns) at every
level, like every other SOI measure (ruled 7 December 2026; [US target
nesting](us-target-nesting.md), "The filer count at every level"). Its 51
Historic Table 2 state rows bind in every mode with state rows, its US row of
all returns in the national modes, and its 427 district rows outside the
at-large states nest in the state rows. National `full` goes to 27,653 and
`national_state` to 6,347. Local `state` and `state_county` go from 4,584 to
4,635 compiled rows, and local `full` and `state_cd` from 25,463 to 25,941.
Every other target keeps its value.

Then the SOI state, US, district and county rows moved from tax year 2022 to
tax year 2023 (8 December 2026; [US Chronicle feed
re-pin](us-chronicle-feed-repin.md)). The state AGI-band package of tax year
2023 splits the top band of taxable interest at $1 million, so every mode
with state rows gains 102 state rows. The district file of tax year 2023 is
on the 118th Congress's plan and has no EITC amount: its 427 district rows
leave, Montana's two districts nest (98 rows more), and 34 district rows are
outside the bridge's band, not 44 (10 more). National `full` goes to 27,436
and `national_state` to 6,449. Local `state` and `state_county` go to 4,737
compiled rows, and local `full` and `state_cd` to 25,724. The values move
too, those of `totals` included.

Then rows 1 to 3 of microcosm#1760 joined the one call ([US target
nesting](us-target-nesting.md), "Rows 1 to 3 in the one call"): capital gains
and taxable interest are pairs of the national-to-state pass, and the state
AGI bands a partition of their state row. No count moves. The versions move
(national `full` from `bdd8f541c79e`, `national_state` from `4c88dc9efc48`,
local `state` from `bb83bc2d3fb4`, local `full` and `state_cd` from
`97a516117559`), because 476 taxable-interest values move in the last bits
and the metadata of the capital-gains, taxable-interest and band rows moves.
`totals` keeps its version.

Then the county SOI rows and the ACS households rows joined the one call
([US target nesting](us-target-nesting.md), "The county tier in the one
call"). A `state_county` run passes the county facts to the compile, and
the mode selects the compile's county rows. Before, the tool made them after
the selection. So the mode's selection goes from the 4,737 rows of `state`
to 14,218: the 4,737 rows of `state`, with their values and their order,
then 6,286 county SOI rows and 3,195 ACS households rows (51 state rows and
3,144 county rows). The county values move in the last bits. The other
modes read no county facts, and no count or version of theirs moves.

Then the merge of main brought microcosm#1905: the compile makes 53 CMS
Marketplace advance premium tax credit rows (51 state rows of annual outlays,
and two US rows: the sum of the state outlays and the sum of the state
recipients), and it drops the SOI premium tax credit rows that those newer
rows replace (102 state rows and 2 US rows). National
`full` goes from 27,436 (`3597bda1b526`) to 27,385 (`cb3e4f39156e`) and
`national_state` from 6,449 (`a23a596c09e5`) to 6,398 (`05a49010dfa4`). The
local modes keep their SOI premium tax credit rows (the local tool turns the
step off, because it selects no `cms_aca` row), so no local count or version
moves.

Then the population rows joined the one call (decision 4 of microcosm#1760;
[US target nesting](us-target-nesting.md), "The population tier in the one
call"). A local run passes the PUMA ladder to the compile, and each mode
selects the compile's population rows of the run's geographies. A state's
row is the sum of its Census PEP Vintage 2024 age rows, where it was the
ladder's 2020 total, so the local and the national products bind one state
population. No count moves. The version of local `state` with its
population rows goes from `567361a8f309` to `476d012a5fef`. No version
without population rows moves.

Then the earned income credit took the level of Table 2.5 (fix 3 of
microcosm#1760; [US target nesting](us-target-nesting.md), "The earned
income credit under Table 2.5 (fix 3)"). The 34 filing-season rows count a
part of a year and bind no target, and the 2 Historic Table 2 US rows of the
credit stop binding beside their Table 2.5 control. National `full` goes
from 27,385 (`cb3e4f39156e`) to 27,349 (`b6966485f127`) and
`national_state` from 6,398 (`05a49010dfa4`) to 6,362 (`a8805987b7ec`). The
102 state rows of the credit take the factors of their Table 2.5 pairs, and
the 429 district counts of the credit take them through their state rows,
so the versions of local `state` (`c8306bbabe8d` to `80e1c035bea8`; with
its population rows `476d012a5fef` to `83b363058bcf`), `full` and
`state_cd` (`0812d5616e6b` to `fcb7c83626a1`) and `state_county`
(`2bae0c9f6c4b` to `ada448ae1163`) move. No local count moves, and `totals`
keeps its version.

Then one national row came to hold each column (fixes 1, 3 and 4 of
microcosm#1760; [US target nesting](us-target-nesting.md), "One national row
for each column (fixes 1, 3 and 4)"). Nine US rows stop binding: the 7
Table 4.3 rows of the returns excluding dependents, the US count of returns
with the credit and three or more children beside its Table 2.5 cell, and
the Table 2.1 itemized total, which has the value of the Table 1.2 row.
National `full` goes from 27,349 (`b6966485f127`) to 27,340
(`0556df040b7f`) and `national_state` from 6,362 (`a8805987b7ec`) to 6,353
(`13c14c2ccffd`). No value moves. No local mode binds a country row, so no
local count or version moves.


Then the merge of main brought microcosm#1720 and microcosm#1528 (10
December 2026). The local compile drops the 102 state SOI premium tax credit
rows too, as the national compile does since microcosm#1905, so `totals`
keeps no SOI row. No local family took `cms_aca` then, so the local solve
fit no state ACA row: the ACS stage that draws ACA take-up met the CMS 2024
APTC recipients by itself, until the `aca` clause (below). The local
compile also holds
the 765 Census Vintage 2025 state age groups (`state_age_band_targets`),
which only the `age` clause selects, and each state's population total is
the sum of the age rows of the newest Census estimate that the compile
holds. In a local run that is the sum of the state's Vintage 2025 age
groups, so the local and the national state populations differ again, by
-0.03% in the US (both for July 1, 2024). Without the age groups the local
compile is the national compile, row for row. Local `state` goes from 4,737
(`80e1c035bea8`) to 4,635 (`3521d2a44213`), and with its population rows
from 5,224 (`83b363058bcf`) to 5,122 (`d115b3bb9006`). `totals` goes from
255 (`f22a85a75c13`) to 153 (`b36bca3f10f8`), `full` and `state_cd` from
25,724 (`fcb7c83626a1`) to 25,622 (`733b82385714`), and `state_county` from
14,218 (`ada448ae1163`) to 14,116 (`dcba94268b1e`). No national count or
version moves.

Then the feed was re-pinned to Chronicle `00151520` (10 December 2026; [US
Chronicle feed re-pin](us-chronicle-feed-repin.md)). Table 1.4 gives taxable
interest, ordinary and qualified dividends and taxable income over all
returns (chronicle#463). Taxable interest takes its national level from its
Table 1.4 row, in place of the Table 4.3 row over the returns excluding
dependents, and five more pairs take theirs from Table 1.4: ordinary and
qualified dividends (amount and returns) and the returns with taxable
income ([US target nesting](us-target-nesting.md)). Seven Table 1.4 rows
bind in place of the 2 Table 4.3 rows and 5 Historic Table 2 US rows, so no
count moves. The state rows of the seven quantities, their AGI-band rows,
and the district rows of taxable interest and the four dividend measures
take the level of their Table 1.4 rows: 3,965 values move by 0.2% to 2%.
The packages of chronicle#472 and chronicle#473 join the feed fenced, so no
target comes from them. National `full` goes from `0556df040b7f` to
`af4c8262dad1` and `national_state` from `13c14c2ccffd` to `2d3b382a0cdd`.
Local `state` goes from `3521d2a44213` to `00ca78db03e7`, and with its
population rows from `d115b3bb9006` to `8cb56576e3ee`. `full` and
`state_cd` go from `733b82385714` to `8c1c9532369d`, and `state_county`
from `dcba94268b1e` to `e4a55cd33508`. `totals` keeps its version.

Then microcosm#1994 added the `aca` clause to the local modes (below) and
retired `totals`. The 102 state SOI premium tax credit rows had been the
last SOI rows of `totals`, which kept the SOI rows of a named role; with
none left it fitted the rows of `state` without the SOI family. The
surfaces of `--families snap,medicaid,soi` leave the `aca` clause off, so
no count or version in the table above moves.

Then microcosm#1850 compiled the FNS FY2024 average monthly SNAP persons
(11 December 2026): 51 state rows and a US row, beside the household rows.
As for those, `us/cross_grain_declarations.json` declares the state rows a
subset of the US row: they sum to 0.999 of it on the pinned feed, and are
not scaled to it. Without that relation the compile refuses the feed,
since each state row binds the column of the US row with no control and
no declared relation (invariant I2). National `full` goes from 27,340
(`af4c8262dad1`) to 27,392 (`30585d8d26ed`) and `national_state` from
6,353 (`2d3b382a0cdd`) to 6,405 (`d6c696d8162c`). The `snap` clause keeps
the 51 state rows in every local mode and leaves out the US row by level.
Local `state` goes from 4,635 (`00ca78db03e7`) to 4,686 (`aa036d13e8f6`),
and with its population rows from 5,122 (`8cb56576e3ee`) to 5,173
(`1a03d4ea6c4a`). `full` and `state_cd` go from 25,622 (`8c1c9532369d`) to
25,673 (`a580291fa873`). `state_county` goes from 14,116 (`e4a55cd33508`)
to 14,167 (`7ca419e3b2e9`), measured with the pinned county facts on 12
December 2026.

Then microcosm#1230 bound each of the six signed SOI net income measures
to one source concept (merged 13 December 2026). The bindings and labels
of their Historic Table 2 and district rows move, and no target name,
value or count moves. Measured on 14 December 2026: national `full` goes from
`30585d8d26ed` to `c473fea63762` and `national_state` from `d6c696d8162c` to
`660a176b4ddf`. Local `state` goes from `aa036d13e8f6` to `1f20a0ed1bcf`, and
with its population rows from `1a03d4ea6c4a` to `0440a3bf3856`. `full` and
`state_cd` go from `a580291fa873` to `da588f083cb8`, and `state_county` from
`7ca419e3b2e9` to `344f9f158676`.

Then microcosm#1539 bound SOI's income tax after credits rows (A06500
and N06500) to Form 1040 line 22 (merged 15 December 2026). Their
bindings move, and no target name, value or count moves. Measured on
15 December 2026: national `full` goes from `c473fea63762` to `6e33ee1745a4`
and `national_state` from `660a176b4ddf` to `f99aec47ad30`. Local `state`
goes from `1f20a0ed1bcf` to `33c321d9b3f8`, and with its population rows
from `0440a3bf3856` to `c62222dd1acb`. `full` and `state_cd` go from
`da588f083cb8` to `a6a428f4eb44`, and `state_county` from `344f9f158676`
to `6a2cfca873c9`.

Then microcosm#1973 added the `ssa` clause to the local modes (see "SSA's
state SSI rows" below). It is off by default, so no count or version in the
table above moves. With `--families` naming it, each local mode gains SSA's
102 state SSI rows.

The 487 population rows are the compile's: 51 state totals, each the sum of
the state's age rows of the newest Census estimate in the compile (in a
local run, the Vintage 2025 age groups), and 436 district rows, the shares
of those totals of the ladder with SHA256 `39a2ab2a…` (`--geographies
state,cd`).
`packages/microcosm-build/tests/engine_free/us/test_us_target_sets.py` pins
all of these. The pinned-feed tests run when `MICROCOSM_US_CHRONICLE_FACTS`
names the feed. The population test also needs
`MICROCOSM_US_PUMA_LADDER_ARTIFACT`, and the `state_county` test
`MICROCOSM_US_CHRONICLE_COUNTY_FACTS` (the pinned county facts, 922 MB).

### With the `age` clause (microcosm#1528)

The pinned feed's scope also lists the Census Vintage 2025 state age rows,
816 rows at the same Chronicle commit
([the re-pin note](us-chronicle-feed-repin.md)). The local compile holds
their 765 age groups (51 × 15), and each state's population total is their
sum. No clause above selects an age group, so every local surface of
`--families snap,medicaid,soi` has the count and version of the table above.
The `age` clause, on by default, adds the 765 age groups to each local mode,
after the rows of the other three clauses:

| Mode | Targets with `age` | Registry version |
|---|---:|---|
| `state` | 5,451 compiled + 487 population = **5,938** | `adf6b5bf947c` (without population), `f9da523120ca` (with population) |
| `full` | 26,438 compiled | `0cb1b8098f3f` |
| `state_cd` | 26,438 compiled | `0cb1b8098f3f` |
| `state_county` | 5,451 + 9,481 county rows = 14,932 compiled | `12bc4c3feb24` |

Measured on 10 December 2026, at the merge of main, and again at the
re-pin to Chronicle `00151520` (`d2e5028aedc9`, `2f7f840fdae4`,
`29fff010c508` and `80acb104fc40` before; `totals` keeps its version), and
again on 11 December 2026 for the SNAP persons rows of microcosm#1850
(`c08a7f6ff7b2`, `9b05e4bf4816` and `d8a34bce28ac` before), and
`state_county` on 12 December 2026 (`d82bfb76ea45` before), and again
on 14 December 2026 for microcosm#1230 (`b324084cafb9`, `23632378682b`,
`0dc288d7b841` and `06a9a6dd1249` before), and on 15 December 2026 for
microcosm#1539 (`cd0f1fce296f`, `e8ea4867f2d3`, `623b52d5c055` and
`7972e4a0e3bf` before).
`test_us_target_sets.py` pins the four surfaces, and that the first rows of
each are the surface without the clause, in the same order. Each mode also
leaves out the compile's 18 country rows of `census_population`. The 487
population rows are the same with and without the clause: the compile makes
each state's total from the age groups that it holds in both cases.

### With the `aca` clause (microcosm#1994)

The `aca` clause, on by default, adds the 51 state CMS 2024 Marketplace APTC
recipient rows to each local mode, after the rows of the other four clauses
(in `state_county`, before the county rows):

| Mode | Targets with `age` and `aca` |
|---|---:|
| `state` | 5,502 compiled + 487 population = **5,989** |
| `full` | 26,489 compiled |
| `state_cd` | 26,489 compiled |
| `state_county` | 5,502 + 9,481 county rows = 14,983 compiled |

They are the rows of the ACS ACA take-up stage's table
(`cms_aca_aptc_recipients_by_state`), name for name and value for value: the
stage aims at each state's count before the solve, and the solve then
targets it too, also where the stage's receipt reports a shortfall or an
excess.
The clause tests `target_role` `aca_ptc_recipients`, so the compile's other
state rows of `cms_aca`, the derived annualized outlays (`aca_spending`) and
the Marketplace enrollment (`aca_enrollment`), stay with the national build
with no level record. Each mode leaves out the compile's 2 US rows of
`cms_aca` by level. The counts were measured on the pinned feed on 11
December 2026, with the SNAP persons rows of microcosm#1850, and
`state_county`'s on 12 December 2026 with the pinned county facts. The
registry versions are
not pinned: each surface is the surface with the `age` clause, then the 51
rows. `test_us_target_sets.py` pins the counts, and that each surface
without the 51 rows is the surface with the `age` clause, row for row
(feed-gated), and an engine-free test runs the clause through the tool's own
compile on 51 synthetic states.

### The state rows of the two production surfaces

The production national builds use `national_state`. The production local
builds use `state`. Their state rows, by family:

| Family | `national` `national_state` | `local` `state` |
|---|---:|---:|
| `irs_soi` | 4,482 | 4,482 |
| `usda_snap` | 153 | 153 |
| `cms_medicaid` | 132 | 51 (enrollment only) |
| `census_population` | 918 (51 states × 18 age bands, Vintage 2024) | 51 (the sums of the Vintage 2025 age groups) |
| `cms_aca` | 153 | 51 (APTC recipients only, microcosm#1994) |
| `ssa` | 102 | — (102 with `--families ssa`) |
| `state_income_tax` | 44 | — |
| `hhs_acf_tanf` | 29 | — |
| **State rows** | **6,013** | **4,788** |

The two modes have the same IRS SOI state rows, with the same values.
Neither keeps the SOI premium tax credit rows: the national build fits the
CMS ACA rows in their place, and the local build fits the 51 APTC recipient
rows of them (4,737 state rows without the `aca` clause). The state populations
differ: the national build fits the Census Vintage 2024 age rows, and the
local build the sums of the Vintage 2025 age groups, both for July 1, 2024
(-0.03% in the US). `national_state` also has 392 country rows (335 of them
IRS SOI). `local` `state` has none, and it has 436 district population
rows. Whether the local build fits the national
rows and the full state set is decision 1 of microcosm#1728.

The table is the local surface without the `age` clause, and with the `aca`
clause. With the `age` clause too, `local`
`state` has 816 `census_population` state rows: the 765 Vintage 2025 age
groups (51 states × 15) and the 51 state totals, which are their sums. The
compile makes both. Its state rows are then 5,553 (5,502 before the `aca`
clause of microcosm#1994). The two products bind
different age rows: `national_state` the Vintage 2024 groups in 18 five-year
bands, and `local` the Vintage 2025 groups in 15 bands (single years to age
5, then 6 to 11, 12 to 17, 18 to 24, ten-year groups to 74, and 75 and over).

### SSA's state SSI rows

Each local mode has an `ssa` clause, off by default. `--families` with `ssa`
turns it on, as the County Files runbook does (microcosm#1973). It keeps
SSA's state SSI rows, the ones the national build calibrates to: 51
recipient counts (role `ssi_recipients`) and 51 federal payment totals
(role `ssi_state_payments`). Its `base_variable` test keeps the rows bound to
engine `ssi` alone, so an SSA state row bound to another variable, such as an
OASDI row, stays out. It leaves out the country rows: the six OASDI
and SSI payment totals, and SSI recipients in three December age bands
(role `ssa_ssi_age_band_recipients`). Its `target_role` test keeps the age
bands out at any level. The ACS take-up stage assigns SSI receipt by those
bands before calibration, and the national build, which binds them, ends
ages 18 to 64 above SSA and under 18 well short of it, because it has too
few candidates under 18. The clause is in every local mode because
`--families` is one option for all of them. The local loss weights classify
the rows as the national ones are: recipients as counts, payments as
amounts, each state row its own concept budget.

## A typed resource of the spec bundle

`spec/target_sets.yaml` is a typed resource of the country's spec bundle: kind
`target_sets`, schema
[`target_sets.schema.json`](../packages/microcosm-build/src/microcosm/build/spec_engine/schema/target_sets.schema.json)
([spec engine](spec-engine.md)). The UK file has the same kind and schema.

- **One read.** The spec engine reads the file with its strict YAML 1.2
  reader (a repeated key and a non-finite number are refused) and checks it
  against the schema, which is closed: an unknown field is refused. The
  country modules read the same object through
  `country_spec.load_country_target_sets`, which loads this one resource as
  the bundle loader does.
- **Content and documentation are apart.** The schema marks each `description`
  and `rationale` as documentation. Every other field is normative. Most
  normative fields are what a selection reads. Five are normative though no
  selection reads them: `tool`, `option`, `default_mode`, `source` and the
  `built` list. So an edit of one of them, for example a renamed tool file,
  moves the hash with no change of a selection. The bundle's `spec_sha256`
  covers the normative content, so a changed clause changes the spec hash
  that a US build records, and a reworded rationale does not.
- **Order.** The products, the modes, the clauses and the built rows are
  lists, so their declared order is content. The order of the fields of an
  object is not content. Four lists are sets, so their order is not content
  either: the names in a list of families or levels, the exclusions of a
  clause (`exclude`) and the levels that a clause leaves out
  (`left_out_levels`).
- **A compared value is one scalar.** `equals` and `not_equals` take a
  string, a number, a boolean or null. The schema and the shared reader
  refuse a list or an object: one with no member has no place in the
  canonical content, so the test would change a selection and no hash.
- **What the schema cannot state.** The shared reader refuses a repeated
  product, mode, clause or built id, a default mode that is not declared,
  `"*"` inside a list of names, a level that a clause both keeps and leaves
  out, a level left out twice, and a level name outside the values of a
  closed level rule.
- **Written by hand.** The other US typed files are generated from the
  constants-era code (`tools/generate_us_bundle_from_constants.py`). The
  constants-era code never held the target sets, so this file is the
  authority and the generator only declares its manifest row
  (`AUTHORED_DOMAIN_KINDS`).
- **The F0 field ledger.** Every normative field of the US bundle has a
  reviewed claim in `spec_engine/field_usage.py`. The `target_sets` claim is
  a front-end validation: the release tools read the typed domain themselves,
  so it does not pass through the constants adapter. Its verifier checks the
  domain against the schema and the shared reader.

## How to change a target set

1. Change the mode's clauses or built entries in `spec/target_sets.yaml`. The
   tools read the file at run time.
2. Re-pin the US spec-engine contracts, because the file's content is in the
   bundle's `spec_sha256` and in the field ledger:
   `tools/repin_us_spec_engine_contracts.py`, then
   `tools/spec_engine_coverage.py`. A change to a description or a rationale
   alone leaves `spec_sha256` and the field ledger as they are, but it moves
   `documentation_sha256` in `docs/evidence/spec-engine/us-f0-coverage.json`.
   Run `tools/spec_engine_coverage.py` again after it, or the engine-us job
   fails on `test_committed_report_is_current`.
3. Run `test_us_target_sets.py` with the pinned feed. A change that moves a
   surface changes its pinned count and version: update them, and say which
   rows moved in the pull request.
4. A change that moves a surface changes what the calibration fits, so a
   build must measure it (`docs/us-release-build-rule.md`).

A family or level that a feed re-pin adds enters a mode only if a clause names
it:

- The national modes use `"*"` for families and levels. `full` keeps every
  compiled target. `national_state` keeps every compiled target that the
  congressional-district classifier does not drop.
- The local clauses name their families and levels. The SNAP, Medicaid and
  SSA clauses keep state rows. The SOI clause keeps state rows in `state` and
  `state_county`, and state and district rows in `full` and `state_cd`.
  The age clause keeps the state rows of one record set, the
  Census Vintage 2025 state age groups, so the compile's other
  `census_population` state rows (the Vintage 2024 groups) stay out of the
  local modes. The ACA clause keeps the state rows of one target role, the
  CMS 2024 APTC recipients, so a new `cms_aca` role in a later feed stays out
  until a clause names it.

Before the declarations, the local SNAP, Medicaid, `totals`, `full` and
`state_cd` filters did not test the level: they kept every row that carries
`state_fips`. On the pinned feed every such row is at a declared level, so no
surface changes. On a feed with such rows at another level (for example county
rows in the main feed), the declarations keep them out until a clause names
the level.

### Rows left out by level

A clause that lists levels drops the rows of its families at every other
level. The selection counts those rows by family and level
(`TargetSetSelection.left_out_by_level`), and the local tool writes the counts
in `materialize_rss.json`, under `target_levels_left_out`, beside the SOI
receipt. So a row that a mode does not keep because of its level leaves a
record.

A level must be left out on purpose. Each local clause lists the levels that
it leaves out, with a reason:

```yaml
- id: soi
  families: [irs_soi]
  levels: [state]
  left_out_levels:
  - level: country
    rationale: A country row has no state. ...
  - level: congressional_district
    rationale: The default mode keeps the SOI state rows only. ...
```

The selection refuses a row that it leaves out because of its level, unless a
clause of the mode that names the row's family keeps the level or lists it in
`left_out_levels`. A clause that `--families` turned off still counts: the
declaration states the level, and the run chose not to keep it. The error
lists every such family and level, with a count and some target names. The
local tool selects right after the compile, at the start of its materialize
stage and before it loads the staging frame, so this refusal also comes
before the compute. The level is part of the file's content (and of the
bundle's `spec_sha256`); its reason is documentation.

On the pinned feed:

| Family | Level | Rows | Left out by |
|---|---|---:|---|
| `usda_snap` | `country` | 3 | every local mode |
| `cms_medicaid` | `country` | 3 | every local mode |
| `irs_soi` | `country` | 335 | every local mode |
| `irs_soi` | `congressional_district` | 20,987 | `state` and `state_county` |
| `census_population` | `country` | 18 | every local mode, with the `age` clause on |
| `ssa` | `country` | 9 | every local mode, with `--families ssa` |

The SSA rows are counted only when `--families` turns the `ssa` clause on.
The district rows are the rows that the compile nests (microcosm#1760): 49
measures x 436 districts of the 119th Congress, less the 343 rows of the
seven states that are at large on the district file's plan (the 118th), and
the 34 rows of the three blocks outside the bridge's band. Before the one
call over the SOI levels they were 21,800, the district file's 50 bound
measures x 436 districts, as the file gives them. They were 20,879 while the
compile dropped the filer count's state rows, so that its district rows had
no state row to nest in, and 21,306 on the district file of tax year 2022
(50 measures, less 450 rows of eight at-large states and 44 rows of five
blocks outside the band). The country count was
387 before the rule of one target for each calibration cell, 385 before the
re-pin to `e24e290e`, 381 before the filer count's US row, 382 before the
earned income credit took the level of Table 2.5 and one national row came
to hold each column (fixes 1, 3 and 4 of microcosm#1760), and 337 before
the merge of main, where the CMS ACA rows supersede the two US SOI premium
tax credit rows in the local compile too (microcosm#1720). On the
previous pin, `41b2fb2`, the two SOI counts were 441 and 22,996, and at the
re-pin to `13294b93` the country count was 402.

`test_us_target_sets.py` pins these counts for each mode with the pinned
feed. It also holds, with no feed, that the declared `left_out_levels` are
these levels and no other. After a feed re-pin, a row of one of the local
families at a new level (for example a county SNAP row, or a district age
row) stops the local build at the selection, with its family and level in
the error. A clause that `--families` turned off refuses nothing: a run of
`--families snap,medicaid,soi` names no `census_population` row. The answer is
a reviewed edit of the file: add the level to the clause's `levels`, or to
its `left_out_levels` with a reason. The national modes list no level, so
they leave no row out by level.

The SOI clause of `state` and `state_county` reads a row's level as every
clause does: `ledger_geography_level`, else `geography_level`. The filter it
replaced read only `ledger_geography_level`. So a state SOI row that carries
only `geography_level` now enters these two modes. Every compiled row carries
`ledger_geography_level`, so no compiled registry changes.

The file is read strictly and checked against its schema (see "A typed
resource of the spec bundle" above).

## Rows the local tool builds, and its hold-outs

`us/local_target_construction.json` declares how the ACS local release builds
the targets that the compile does not give it. Shared, country-free modules
read each section (microcosm#1728):

| Section | Shared module | What the section declares |
|---|---|---|
| `holdouts` | `microcosm.build.target_holdouts` | The district pass (`--soi-mode state_cd`) and the county pass (`state_county`): which records each pass writes (`scope`), which get a held unit (`eligible`), the unit key (`unit_fields`, with the concept-family rule), the salt, the default and largest fraction, an optional cap on the held units of one field's value (`held_unit_cap`: the county pass holds at most one family of each state, microcosm#1982), the receipt keys, and how the held rows are scored against the pro-rata baseline. |
| `ladder_population` | `microcosm.build.ladder_population_targets` | The PUMA ladder's state and district levels: the target names, the household column of each level, the code fields of each record, the geography ids and the label lookup of each level. |

The tool functions keep their names (`assign_target_roles`,
`calibration_target_set`, `score_cd_holdout`, `population_rows`,
`population_target_specs` and others) and call the shared modules. A record
has at least `name`, `value`, `family` and `geography_level`. The role pass
adds `holdout_unit` and `role`, and the training target set holds the
training rows only.

The compile writes the level of a state or district population row from
this file (`ladder_population.levels[].level`). `us_ladder_population` holds
each ladder level to three declarations when the file loads
(`require_declared_population_levels`): the level is a value of the level
rule, each local mode keeps it in a population clause, and it is the level
at which the population bridges divide that geography's rows
(`us/cross_grain_declarations.json`). It reads the packaged declarations
only, never a build's rows.

### Refusals

The targets, roles and receipts are the same as before the move, but for
the county pass's cap (microcosm#1982): where a state draws more than one
family, the cap returns all but the lowest draw to training, and the
receipt records it. `test_us_target_holdouts.py` applies the cap to the
replaced code's roles and receipt (`county_cap_held_units`). A refusal is
still a `ValueError`: the shared modules raise `TargetHoldoutError` and
`LadderPopulationError`, which are subclasses. The texts are the replaced
ones, and a declaration gives the words that name a level (`child_label` and
`parent_label` of a pass's scoring, `code_name` of a ladder level). One shared
check now serves both passes, so three cases differ from the replaced code:

- The county pass's fraction refusal also names the value, as the district
  pass's always did (`..., got 0.51.`).
- The district pass checks its salt before it reads a record, as the county
  pass always did, and refuses with `CD holdout salt must be a non-empty
  string.` The replaced district code left the salt to the hash of the first
  eligible unit.
- The county scorer reads `role` on every record, as the district scorer
  always did. The replaced county scorer skipped a record with no role.

The command line checks the fractions and the salts before any of these, and
the district pass gives every record a role, so no run of the tool reaches a
changed case. `fraction=None` and `salt=None` are refused: only an omitted
argument draws with the declared value. `test_us_target_holdouts.py` and
`test_us_ladder_population.py` compare each refusal's text with the replaced
code and pin the three differences.

The district SOI shares of `state_cd`, the county SOI shares and ACS
households rows of `state_county`, and the population rows of every local
mode moved into the compile, which nests them in one call before any mode
selects (`target_nesting.nest_soi_levels`, microcosm#1760). The county rung
(`tools/us_acs_local_county_surface.py`) only sums the ladder's county
overlaps for the compile. The district rows of microcosm#1731 are to join
the same call.

## The compile registers

`us/fiscal_target_registers.json` holds the reviewed registers of the US
fiscal target compile (`us_runtime/fiscal_targets.py` and
`us_runtime/source_vintage.py`). The shared
`microcosm.build.declared_registers` reads them. Each register keeps the
comments that stood beside it in the code, as its `description` and as the
`note` of an entry.

| Register | What it holds |
|---|---|
| `support_exclusions`, `all_vintage_support_exclusions`, `exclusion_vintage_bypasses` | The facts the compile drops, with the reason for each, and their vintage scope. |
| `source_column_exclusions` | The IRS columns a package reads under a measure whose concept they do not carry (microcosm#1038). |
| `restamped_source_packages`, `later_period_observation_exemptions` | The source packages whose period stamp is wrong (microcosm#1030). |
| `soi_amount_measure_variables`, `soi_return_measure_variables`, `soi_variables`, `soi_base_variable_overrides` | The model variable of each IRS SOI measure and concept. |
| `direct_targets`, `indicator_targets` | The model variable, family and metadata of each direct and indicator Ledger target. |
| `m_chip_state_fips` | The M-CHIP states whose CHIP rows never calibrate (microcosm#321). |

A section has a `key` (one field, or a list of fields for a tuple key), a
`value` (one field, a list of fields for a tuple value, or `null` for a set)
and its `entries` in order. JSON arrays read back as tuples.

To change a register:

1. Edit its entries. Give each new entry its reason or note.
2. Run `test_us_fiscal_target_registers.py`. It pins each register's digest
   and, with the pinned feed, the compile under four flag sets and the
   exclusion receipt. An intended change moves these pins: update them and
   say which targets moved.
3. A change that moves the compile changes what the calibration fits, so a
   build must measure it.
