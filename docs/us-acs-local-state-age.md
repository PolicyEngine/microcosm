# US ACS local-area state age groups (microcosm#1528)

Without age targets, and with state population targets from the 2020 Census
PUMA ladder, the ACS local-area release misses Census's age distribution in
nearly every state. Against the Census Vintage 2025 estimates for July 1,
2024, Build P's state slices count 10.2% more children than Census and 6.0%
fewer adults, and in 49 of the 50 states and DC the under-18 count exceeds
Census's by more than 5% (microcosm#1528 has the table). The `age` family, in
`--families` by default, binds each state's population by age group. The
state population targets are the sums of the same groups, with or without
the family (decision 4 of microcosm#1760).

## What the family binds

PolicyEngine/chronicle#417 adds the Chronicle package
`census-pep-2025-state-age-bands`. It reads Census's `sc-est2025-alldata6.csv`
and emits the resident population of each state and DC on July 1, 2024: one
record set per state (`census_pep.v2025.cy2024.state_resident_population_age_bands.<ff>`,
record set spec `census_pep.v2025.state_resident_population_age_bands.v1`),
each with sixteen values, the fifteen age groups below and the all-ages total.

| Value id | Ages |
|---|---|
| `age_0` to `age_5` | each single year from 0 to 5 |
| `6_to_11` | 6 to 11 |
| `12_to_17` | 12 to 17 |
| `18_to_24` | 18 to 24 |
| `25_to_34`, `35_to_44`, `45_to_54`, `55_to_64` | ten-year groups |
| `65_to_74` | 65 to 74 |
| `75_plus` | 75 and over |
| `all` | every age |

The single years let a reform that starts or stops at any age under 6 read
Census counts directly, and the 12-to-17 and 18-to-24 groups split at 18.

`compile_us_fiscal_target_registry(..., state_age_band_targets=True)` compiles
one `census_population` target per age-group fact and none for the all-ages
rows. Without the flag, the default, the compile drops every Vintage 2025
age-group fact before it builds targets, so every other build keeps its
targets. On the pinned feed, the district feed of microcosm#1731 (measured
again on 10 December 2026, at the re-pin to Chronicle `00151520`; again for
microcosm#1731, whose ten district measures add 4,290 district rows to both
compiles; again on the district feed, whose AGI classes add 2,574; again
for the returns with itemized deductions, which add 481; and again for the
merge of main with the SNAP households counted by average month,
microcosm#1713, which moves the versions and no count):

- the national release's compile gives 34,685 targets (`a22ca07e5e19`;
  `9da04c4e9ef7` before microcosm#1713, 34,204 `00b5b3e501cc` before the
  returns with itemized deductions, 31,630
  `4b31698a34db` before the AGI classes, and 27,340 `af4c8262dad1` before
  the ten measures) and its `national_state` surface 6,405 (`499c0d22b30a`;
  `a4f42948d4ad` before microcosm#1713, 6,353 `2d3b382a0cdd` before the
  returns with itemized deductions), the
  same counts as on the feed without the Vintage 2025 rows;
- the ACS local release's compile always sets the flag, and the flag of the
  district age bands, and gives 43,298 targets (`a1724c322b3c`;
  `366462980a7a` before microcosm#1713, 42,817
  `ef9bb8e98dc0` before the returns with itemized deductions, 32,395
  `443173538317` before the district feed, and 28,105 `671c85b95284` before
  the ten measures): the national compile's 34,685, row for row and in
  order, the 765 age groups (51 x 15) and the 7,848 district bands.

Since the SNAP persons rows of microcosm#1850, 51 state rows and a US row,
merged in with microcosm#1994, the national compile gives 34,737 targets
(`ef276eab3bd5`) and `national_state` 6,457 (`62682ebfc88f`), and the local
compile 43,350 (`6c1fb30ebd5e`), still the national compile's targets, then
the 765 age groups and the 7,848 district bands (measured on 11 December
2026). The merge of main with the signed net-income rows of
microcosm#1228 moved the three versions and no count: `36bc9233a7d7`,
`3e4b17120342` and `154d6789c1f1` (15 December 2026). The merge of main
with microcosm#2121, whose income tax after credits rows take Form 1040
line 22, moved them again and no count: `9e4ba7540017`, `76f12da6ac4f` and
`47f9dcb2cb30` (15 December 2026). Aging model 1.3.0 of microcosm#1248,
which ages the four tax year 2023 Table 1.4 partnership and S corporation
rows on CBO net business income, moved them again and no count:
`f849da149439`, `cd15957e187c` and `df4f724ee930` (16 December 2026).

`test_us_target_sets.py` holds both with the pinned feed. Only the ACS local
release opens the fence. The target-parity manifest declares the
`census_pep.v2025` family an `off_by_default` reviewed exclusion.

## The declared clause

Each mode of the `local` product in `us/spec/target_sets.yaml` declares the
family as the compiled clause `age`, after `snap`, `medicaid` and `soi`
([US target sets](us-target-sets.md), microcosm#1728):

- it keeps the `census_population` targets at state level whose record set
  spec is `census_pep.v2025.state_resident_population_age_bands.v1`. The
  compile's other `census_population` state rows, the 918 Vintage 2024
  five-year groups that the national build calibrates to, are not of that
  record set and stay out;
- it leaves out the compile's 19 national age rows on purpose (level
  `country`; 18 before the age 0 row of microcosm#2147), and `materialize_rss.json` counts them under
  `target_levels_left_out`;
- in `state`, `totals` and `state_county` it also leaves out the ACS
  district age bands on purpose (level `congressional_district`), which the
  local compile holds as shares of these groups (microcosm#1731). In `full`
  and `state_cd` the clause `age_cd` keeps them (see "The district age bands"
  below);
- it states no county level. A later feed with county age rows stops the
  build at the selection, before the staging frame is read, until the clause
  keeps the level or leaves it out.

`--families` turns the clause on by its id, and `age_cd` with it
(`FAMILY_OF_CLAUSE`). `state_age_predicate` in
`tools/build_us_acs_local_release.py` is the clause `age` as a test on one
target, and `state_age_surface` uses it to take the groups, so the district
bands are not in the age receipt.

### The district age bands

The local compile holds the ACS 2024 1-year age bands of each
119th-Congress district (table S0101: eighteen five-year bands, from 0 to 4
up to 85 and over) in each of the 435 districts and DC's seat, 7,848 rows
(microcosm#1731). Puerto Rico's district has no state row, and the compile
leaves it. Each band is a share of its state's Vintage 2025 groups: the two
sets of bands meet at eight intervals (0 to 4, 5 to 24, the ten-year groups
from 25 to 74, and 75 and over), and for each state and interval the bands
divide the sum of the groups (`target_nesting.nest_district_age_bands`, the
declared pass `pep_state_age_groups_vs_acs_district_age_bands`). Each band
names its state's groups of its interval in `cross_grain_parents`. See [US
target nesting](us-target-nesting.md), "The district age bands". The clause
`age_cd` keeps them in `full` and `state_cd`:

- the `census_population` targets at district level with a state, the role
  `population_age` and the record set spec
  `census_acs.s0101.congressional_district_age.v1`;
- the rows are direct engine rows: each band counts, in each household of
  its district, the persons of its ages, as a state group does in its state.

No mode declares built rows. The compile makes the population rows, which
the clauses `population_state`, `population_cd` and `population_county`
select, and each state's total is the sum of its age groups with or without
the `age` clause.

Each age-group target counts, in each household of the target's state, the
persons at least as old as the group's lower bound and younger than its upper
bound (`_population_age_household_values` in
`tools/build_us_fiscal_refresh_release.py`).

## State totals and district shares

The compile's population tier (decision 4 of microcosm#1760,
[US target nesting](us-target-nesting.md)) takes each state's total from the
newest Census PEP estimate that the compile holds (`pep_state_totals` in
`us_runtime/target_nesting.py`). The ACS local release's compile always holds
the Vintage 2025 groups, so there a state's total is the sum of its fifteen
groups. The national compile holds none, so there it is the sum of the
state's eighteen Vintage 2024 five-year groups. Each of a state's
congressional districts is the sum of its ACS 2024 1-year age bands (S0101)
as they nest in the state's groups (the ruling of 15 December 2026 on
microcosm#2036), so a district's row and its age rows agree and the
districts sum to the state's total. On the county rung a state's counties
are the 2020 PUMA ladder's shares of its total: the cross-grain operator
gives each the same factor, so each keeps its 2020 share of its state and
they sum to the state's total.

With the family, `state_age_surface` also reads each state's all-ages row
(`us_state_age_band_population_totals` in `us_runtime/fiscal_targets.py`) and
refuses groups that do not sum to it, so each state's total is the feed's
all-ages row.

Measured on the 2020 ladder (`us_puma_ladder_2020.npz`, CAS `39a2ab2a…`) and
the feed's Vintage 2025 rows:

| | 2020 ladder | Vintage 2025, July 1, 2024 |
|---|---:|---:|
| 50 states and DC | 331,449,281 | 340,003,797 (+2.58%) |
| Indiana | 6,785,528 | 6,934,754 (+2.20%) |

The state ratios run from 0.9853 (West Virginia) to 1.0880 (Idaho), median
1.018: the factors of the county rows. Each state's districts (436 in all)
sum to its total. Against the ladder's shares of the same totals, the
median district row moves by 1.49%, and 37 districts move by more than 5%
([US target nesting](us-target-nesting.md), "The population tier in the one
call"). Against the national build's totals, the sums of the Vintage 2024
groups for the same day, a state's total moves by -1.56% (District of
Columbia) to +0.68% (New York), and the US total by -0.03% (340,110,988 to
340,003,797).

## The surface

In `--soi-mode state`, the default, on the pinned feed:

| | Without `age` | With `age` |
|---|---:|---:|
| `usda_snap` | 153 | 153 |
| `cms_medicaid` | 51 | 51 |
| `irs_soi` | 4,533 | 4,533 |
| `census_population` age groups | 0 | 765 |
| **Admin specs** | **4,737** | **5,502** |
| Population marginals (51 states, 436 districts) | 487 | 487 |
| **Targets** | **5,224** | **5,989** |

The age family changes neither the number nor the levels of the population
marginals: the compile makes them from the age groups in both cases.
Nationally the 765 groups sum to 340,003,797, the 51 state totals, and the
under-18 groups sum to 72,548,879.

The other modes gain the same 765 targets. The `state_county` surface, the
rows of `state` and then the county rows, goes from 14,218 to 14,983
(measured on the pinned county facts on 15 December 2026; from 14,116 to
14,881 before the returns with itemized deductions, microcosm#1731, and
the SNAP persons rows, microcosm#1850). `full`
and `state_cd`, which give the same rows, gain the 7,848 district bands of
the clause `age_cd` too: from 33,017 to 41,630 on the district feed (from
32,966 to 41,579 before the SNAP persons rows, from 32,486 to 41,099 before
the returns with itemized deductions, from 29,912 to 30,677 before the
district AGI classes and bands, and from 25,622 to 26,387 before the ten
district measures of microcosm#1731).
`test_us_target_sets.py` pins the count and the registry version of each,
and that each starts with the surface without the family, row for row.

These counts follow microcosm#1720, which takes the 102 stale state SOI
premium tax credit rows out of every local mode (`state` had 5,349 compiled
targets with the family and 5,836 in all before it), and microcosm#1760, which
keeps the filer count's 51 state rows and moves the SOI rows to tax year 2023
(102 more state rows of taxable interest), and microcosm#1731 and
microcosm#1850, which add the 51 state rows of the returns with itemized
deductions and the 51 state rows of the FNS average monthly SNAP persons
(4,635 and 5,400 admin specs before both).

## Loss weights

The calibration weighs each target's miss by the release's target weight rule
(`--target-weight-rule`, [local-area machinery](calibration-local-area-machinery.md)).
The rows of the rule (`us_runtime/target_loss_weights.py`) read an age group as
they read any compiled state row:

- **Basis.** A count: its ledger unit is `count` and its measure mode
  `indicator_sum`.
- **Concept group.** One group for each age group of each state, as for each
  state row of the other families, and as the national release's Census age
  rows have. No age group shares a budget with its state's total or with a
  district.

Under `concept_budget`, the default, counts and amounts each carry half of the
loss, and a count row's part of its half grows with the square root of its
value. So the age groups take their weight from the other count rows, and
from no amount row. On the default surface (`--soi-mode state`, pinned
feed, 9 December 2026, before microcosm#1760 added 153 SOI state rows), by
family, level and basis:

| Rows | Targets | Share of the loss without `age` | With `age` |
|---|---:|---:|---:|
| State age groups | 765 | — | 11.3% |
| State population totals | 51 | 4.2% | 3.2% |
| District population totals | 436 | 1.6% | 1.2% |
| `irs_soi` state counts | 2,139 | 41.3% | 32.0% |
| `cms_medicaid` state enrollment | 51 | 1.9% | 1.5% |
| `usda_snap` state counts | 51 | 1.0% | 0.8% |
| `irs_soi` state amounts | 2,190 | 49.6% | 49.6% |
| `usda_snap` state amounts | 51 | 0.4% | 0.4% |

The compiled rows are the pinned feed's. The 487 population totals come from
the PUMA ladder, and this measurement had no ladder: each state total is the
Vintage 2025 total in both columns, and each district has an equal share of
its state. A state's district rows share one budget, the largest district's
value weight, and a state's districts have nearly equal populations, so the
stand-in moves the shares above very little.

Under `level_family_equal_sqrt_count` the age groups join the cell of the
state population totals (level `state`, family `census_population`). The
cell's share of the loss is the same with them as without, 12.5% on the same
surface, and inside it the age groups take 9.7 points and the 51 totals 2.8.

`test_us_acs_local_state_age.py` holds the basis, the groups and the cell
budget on compiled age groups.

## Gates

The family adds no gate and changes none. The district ESS gate
(`us_local_district_ess_collapse`, [local-area machinery](calibration-local-area-machinery.md))
reads each district's Kish ESS at the design and the calibrated weights,
whatever families the calibration bound: a relative floor of 0.25 and an
absolute floor of 15. It reports only, unless a build passes
`--district-ess-gate-blocking`. What 765 more state rows do to a district's
ESS is a build's measurement.

## Refusals

The materialize stage stops with "The ledger feed's Census Vintage 2025 state
totals are unusable (microcosm#1528)" when a state's all-ages row names no
state, holds no positive number, or repeats. It stops with "The ledger feed
cannot supply the Census Vintage 2025 state age surface (microcosm#1528)" and
lists each problem when the feed:

- has other than 51 state totals;
- names a state's age groups without its total;
- gives a state other than fifteen age groups;
- dates a state's age groups to a period other than 2024;
- gives age groups that do not tile ages 0 and over;
- gives age groups that do not sum exactly to the state's total.

The compile's population tier refuses a state whose age rows leave a gap,
overlap or are of two periods, an age row of a record set that no declared
estimate names, and a ladder whose share factor for a state is more than 25%
above one or 20% below one.

These refusals read the feed, so they come at a build. A feed re-pin whose
scope drops a state's record set fails earlier: while `age` is a default
family, `test_us_target_sets.py` holds, with no feed, that
`us/chronicle_feed_scope.json` lists the record set of each state and DC at
2024.

## Receipts

`run_identity.json` and `materialize_rss.json` record `state_population`:
`source` and `district_source` name where the state and district levels come
from, and with the family the age surface's record set spec, period, 51
states, 15 groups per state, 765 targets and their population, 340,003,797.
The population targets' `source` fields carry the same names, with or
without the family:

| Target | `source` |
|---|---|
| State | `US Census Bureau Vintage 2025 population estimates (PEP), state: the sum of its age rows` |
| Congressional district | `US Census Bureau 2024 ACS 1-year age bands (S0101), district: the sum of its age rows, nested in the state's Vintage 2025 age groups` |

The reviewed limitation `cd_population_marginal_vintage_2020` keeps its id
and says that each district's marginal is the sum of its ACS age bands,
nested in its state's Census age groups, which it names from the receipt
(microcosm#2036).

## Group quarters

Census resident population counts people in group quarters. The staging frame
keeps each group-quarters person as a one-person household weighted by PWGTP,
except children under 15: the staging builder drops 1,946 of them (51,806
weighted, 0.037% of the raw ACS household weight before removal) and records
the reviewed limitation `acs_group_quarters_children_outside_spm_universe` (see
[the ACS SPM role note](us-acs-spm-role.md)). Census's 0-to-5, 6-to-11 and
12-to-17 counts include those children, so calibration spreads their weight
over household children of the same state and age group. Nationally they make
up 0.07% of the 72,548,879 children under 18 that Census counts.

Adults in group quarters stay in the frame, and the age groups count them: an
age group's value counts the persons of its ages in every household of its
state, group-quarters records included. So the frame holds the students in
college housing and the nursing-home residents that Census counts in the
18-to-24 and 75-and-over groups, and no household member has to stand in for
them.

## Runs without the age family

`--families snap,medicaid,soi` leaves out the families that came after it:
the 765 state age groups and, in `full` and `state_cd`, the 7,848 district
age bands of the clause `age_cd`, which go with `age` (microcosm#1731), and
the 51 CMS APTC recipient rows of `aca` (microcosm#1994). It does not build
the surface from before microcosm#1528. The compile holds the age groups
whatever the families (decision 4 of microcosm#1760): each state's
population target is the sum of its age groups, and each district's and
county's is the PUMA ladder's share of it, so the population targets are the
same with or without the family. No option rebuilds the 2020 ladder's
totals. For the same reason materialize, which always passes the ladder to
the compile, refuses a feed without the age groups, whatever its families.
`materialize_rss.json` records each checkpoint's families, and the package
stage's refresh recipe names them with `--families`; a record that names no
families reads as `snap,medicaid,soi`, the default until microcosm#1528.
Command lines stored before microcosm#1528, such as the release recipes in
`experiments/us-acs-local-hours-rebuild-20260922/`, name no `--families`, so
they take the new default. Adding `--families snap,medicaid,soi` gives such
a command its families but not its population targets, which are those
above. That experiment's recipes name no `--soi-mode` either, and its
manifest records `totals`, a mode that microcosm#1994 removed; [the SOI
surface note](us-acs-local-soi-target-surface.md) gives the command for the
compiler of its day.

## What the family leaves out

The family adds no sex, race or Hispanic-origin dimension and no age targets
for counties, and the release still has no household-count target
(microcosm#880). The ACS district households (B11001) are in the feed and
compile to no target yet (microcosm#1731).

As of 2026-11-06 no release has fit this surface. PolicyEngine/microcosm#1531
reports the current slices' age fit and a projection of this family onto them,
from the state audit in PolicyEngine/child-poverty-impact-dashboard#129. A
rebuild needs a national donor that passes the staging build's donor checks,
which the default donor `populace-us-2024-spm-20260915` and its child
`populace-us-2024-spm-receipts-20260923` both fail.
