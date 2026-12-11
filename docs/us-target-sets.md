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
| `local` | `tools/build_us_acs_local_release.py` | `--soi-mode` | `state` | `state`, `totals`, `full`, `state_cd`, `state_county` |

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
     `congressional_district` classifier, and `held_out_known_gap`: a row
     that a known gap of `us/cross_grain_declarations.json` holds out of the
     national solve);
   - `rule`: a named rule that takes the clause's targets and returns the
     targets it keeps (the local `state_cd_district_shares` reconciliation).

   The selection is each clause's targets in declaration order, and the
   compile order inside a clause. The local `--families` option turns
   clauses on by id: `snap`, `medicaid`, `soi` and `age` by default, and
   `ssa` when asked for. The tool refuses an id that no clause of the mode
   has, before it compiles.
2. **Built rows.** The rows a tool makes outside the compile: the population
   totals from the PUMA ladder (`--geographies`), and in `state_county` the
   county SOI shares and the ACS household rows from the county facts. With
   the `age` clause on, the state totals are the feed's Census Vintage 2025
   all-ages rows (`state_population`), and the district and county totals
   keep their ladder shares of them
   ([the state age groups note](us-acs-local-state-age.md)). The selector
   does not make them. The declaration names their family and levels, so
   that it states the whole target set.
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
  names its level in `ledger_geography_level`. A row that a tool builds from
  the PUMA ladder or the county facts names it in `geography_level`.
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

On the pinned `13294b93` feed (the re-pin of 30 November 2026,
microcosm#1760), with the national-to-state pass of 1 December 2026 (decision
2 of microcosm#1760). The `TargetRegistry` version is an order-sensitive
content hash. The last column gives the counts on the previous pin,
`41b2fb2`, where the counts and versions were the same as on main
`0f963ac77`, before the declarations. The local rows are those of
`--families snap,medicaid,soi`, the default until microcosm#1528:

| Product | Mode | Targets | Registry version | On `41b2fb2` |
|---|---|---:|---|---:|
| `national` | `full` | 28,048 | `129b1df58dee` | 31,748 |
| `national` | `national_state` | 6,146 | `5d9b9a958936` | 6,102 |
| `local` | `state` | 4,482 compiled + 487 population = **4,969** | `ae41a53d3d68` (compiled), `33fd4adc0f92` (with population) | 4,380 + 487 = 4,867 |
| `local` | `totals` | 153 compiled | `b36bca3f10f8` | 255 |
| `local` | `full` | 25,361 compiled | `980d84cc391c` | 29,977 |
| `local` | `state_cd` | 25,361 compiled | `980d84cc391c` | 26,425 |
| `local` | `state_county` | 4,482 compiled, then the county rows | `ae41a53d3d68` (compiled) | 4,380 |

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
nesting](us-target-nesting.md), "Known gaps at the national level"). `full`
keeps them. Last, the shared rule of one target for each calibration cell
(review of microcosm#1791) keeps one target for each of two national cells
that Table 1.1 and Table 1.2 both give with one value: the TY2023 return
count and adjusted gross income. That takes `full` from 28,101 to 28,099
and `national_state` from 6,199 to 6,197.

Since microcosm#1905 (decision d3800) the compile lets the newer CMS 2024
ACA rows supersede the stale TY2022 SOI premium tax credit rows: 53 CMS rows
come in (51 state, 2 US) and 104 SOI rows go out (102 state, 2 US). That
takes `full` to 28,048 and `national_state` to 6,146. Since microcosm#1720
the local compile does the same: the 102 state rows go out of every local
mode, and `totals` keeps no SOI row. No local family takes `cms_aca` yet
(microcosm#1994), so the local solve fits no state ACA row: the ACS stage
that draws ACA take-up meets the CMS 2024 APTC recipients by itself.

`ssa` adds SSA's 102 state SSI rows to each local mode (see "SSA's state SSI
rows" below). The 487 population rows are 51 state and 436 district totals
from the ladder with SHA256 `39a2ab2a…` (`--geographies state,cd`).
`packages/microcosm-build/tests/engine_free/us/test_us_target_sets.py` pins
all of these. The pinned-feed tests run when `MICROCOSM_US_CHRONICLE_FACTS`
names the feed, and the population test also needs
`MICROCOSM_US_PUMA_LADDER_ARTIFACT`.

### With the `age` clause (microcosm#1528)

The pinned feed's scope also lists the Census Vintage 2025 state age rows,
816 rows at the same Chronicle commit
([the re-pin note](us-chronicle-feed-repin.md)). No clause above reads the
new rows, so every local surface of `--families snap,medicaid,soi` keeps the
count and version of the table above. The `age` clause, on by default, adds
the 765 state age groups (51 × 15) to each local mode, after the rows of the
other three clauses:

| Mode | Targets with `age` | Registry version |
|---|---:|---|
| `state` | 5,247 compiled + 487 population = **5,734** | `411494cb221c` (compiled) |
| `totals` | 918 compiled | `dfdfec16f1cc` |
| `full` | 26,126 compiled | `404fd7443099` |
| `state_cd` | 26,126 compiled | `404fd7443099` |
| `state_county` | 5,247 compiled, then the county rows | `411494cb221c` (compiled) |

Measured on 9 December 2026, after microcosm#1720 took the 102 state SOI
premium tax credit rows out of every local mode (5,349, 1,020 and 26,228
compiled before). `test_us_target_sets.py` pins the five
surfaces, and that the first rows of each are the surface without the clause,
in the same order. Each mode also leaves out the compile's 18 country rows of
`census_population`. With the clause the 487 population rows keep their names
and take the Vintage 2025 levels, so the version of the 5,734 differs from
the 4,969's beyond the added rows. It is not pinned: it has not been measured
on the pinned ladder.

### The state rows of the two production surfaces

The production national builds use `national_state`. The production local
builds use `state`. Their state rows, by family:

| Family | `national` `national_state` | `local` `state` |
|---|---:|---:|
| `irs_soi` | 4,227 | 4,329 |
| `usda_snap` | 102 | 102 |
| `cms_medicaid` | 132 | 51 (enrollment only) |
| `census_population` | 918 (51 states × 18 age bands) | 51 (ladder totals, built) |
| `cms_aca` | 153 | — (microcosm#1994) |
| `ssa` | 102 | — (102 with `--families ssa`) |
| `state_income_tax` | 44 | — |
| `hhs_acf_tanf` | 29 | — |
| **State rows** | **5,707** | **4,533** |

The two modes differ by 102 IRS SOI state rows: the state rows of the
charitable deduction, which a known gap holds out of the national solve.
Neither keeps the SOI premium tax credit rows: the national build fits the
CMS ACA rows in their place, and the local build fits no ACA row yet.
`national_state` also has 439 country rows. `local` `state` has none, and it
has 436 district population rows. Whether the local build fits the national
rows and the full state set is decision 1 of microcosm#1728.

The table is the local surface without the `age` clause. With it, `local`
`state` has 816 `census_population` state rows: the 765 Vintage 2025 age
groups (51 states × 15, compiled) and the 51 state totals of the same
estimates (built). Its state rows are then 5,298. The two products bind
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

### New York City place shares

`ny_place_shares` is an opt-in clause and built family in local mode
`state_county`. It requires `soi` in `--families` and a separate pinned
`--ny-place-share-facts` file at materialization. It adds twelve county-rung
rows, two cells for each combination of three New York Historic Table 2
AGI bands and two measures (return count and federal AGI). The existing
state rows control the children. The band mapping is approximate because
DTF uses New York AGI to group returns and Historic Table 2 uses federal
AGI. The family has its own loss budgets and stays out of the county
holdout draw. See [ACS local county calibration rung](us-acs-local-county-rung.md).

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
  congressional-district classifier does not drop and that no known gap
  holds out.
- The local clauses name their families and levels. The SNAP, Medicaid and
  SSA clauses keep state rows. The SOI clause keeps state rows in `state`
  and `state_county`, and state and district rows in `totals`, `full` and
  `state_cd`. The age clause keeps the state rows of one record set, the
  Census Vintage 2025 state age groups, so the compile's other
  `census_population` state rows (the Vintage 2024 groups) stay out of the
  local modes.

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
| `usda_snap` | `country` | 2 | every local mode |
| `cms_medicaid` | `country` | 3 | every local mode |
| `irs_soi` | `country` | 387 | every local mode |
| `irs_soi` | `congressional_district` | 21,800 | `state` and `state_county` |
| `census_population` | `country` | 18 | every local mode, with the `age` clause on |
| `ssa` | `country` | 9 | every local mode, with `--families ssa` |

The district rows are the district file's 50 bound measures x 436 districts.
The SSA rows are counted only when `--families` turns the `ssa` clause on.
On the previous pin, `41b2fb2`, the two SOI counts were 441 and 22,996, and at the re-pin the country count was 402.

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

The level of a built population row comes from this file
(`ladder_population.levels[].level`), not from the compile, so the level
check of the compile does not read it. `us_ladder_population` holds each
ladder level to the declared target sets when the file loads, which is when
the local tool starts (`require_declared_built_levels`): the level is a value
of the level rule, and each local mode that declares built rows of the
ladder's family declares that geography at that level. A mode's built entries
of the family are read together (microcosm#1528): the local modes declare the
ladder's rows in `population` and the feed's state totals in
`state_population`, which names no ladder geography. One entry declares each
ladder geography, and none gives it another level. It reads the two
packaged declarations only, never a build's rows.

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

Two parts of the local surface are still tool code. The district SOI shares
of `state_cd` (`tools/us_acs_local_cd_surface.py`) and the county rung
(`tools/us_acs_local_county_surface.py`) make child rows as shares of parent
rows. One nesting rule across all levels will replace them, together with the
district rows of microcosm#1731.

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
