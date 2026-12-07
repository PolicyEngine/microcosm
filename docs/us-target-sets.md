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
     `congressional_district` classifier);
   - `rule`: a named rule that takes the clause's targets and returns the
     targets it keeps (the local `state_cd_district_shares` reconciliation).

   The selection is each clause's targets in declaration order, and the
   compile order inside a clause. The local `--families` option turns
   clauses on by id (`snap`, `medicaid`, `soi`, `age`); its default names
   all four.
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

On the `41b2fb2` feed, the pin when the declarations replaced the selection
code. The counts and the `TargetRegistry` versions (an order-sensitive content
hash) are the same as on main `0f963ac77`, before the declarations. The local
rows are those of `--families snap,medicaid,soi`, the default until
microcosm#1528:

| Product | Mode | Targets | Registry version |
|---|---|---:|---|
| `national` | `full` | 31,748 | `4cc4cfb7a147` |
| `national` | `national_state` | 6,102 | `4dfe25b1238a` |
| `local` | `state` | 4,380 compiled + 487 population = **4,867** | `0ee16ca42be5` (compiled), `69b952ef181f` (with population) |
| `local` | `totals` | 255 compiled | `c6a0f757c0bc` |
| `local` | `full` | 29,977 compiled | `b6c71f2e8505` |
| `local` | `state_cd` | 26,425 compiled | `e0bb302e3add` |
| `local` | `state_county` | 4,380 compiled, then the county rows | `0ee16ca42be5` (compiled) |

The 487 population rows are 51 state and 436 district totals from the
ladder with SHA256 `39a2ab2a…` (`--geographies state,cd`).
`packages/microcosm-build/tests/engine_free/us/test_us_target_sets.py` pins
all of these. The pinned-feed tests run when `MICROCOSM_US_CHRONICLE_FACTS`
names the feed, and the population test also needs
`MICROCOSM_US_PUMA_LADDER_ARTIFACT`.

### With the `age` clause (microcosm#1528)

The pin moved to the `e86a83b` feed, which is the `41b2fb2` feed plus the
Census Vintage 2025 state age rows
([the re-pin note](us-chronicle-feed-repin.md)). No clause above reads the
new rows, so every local surface of `--families snap,medicaid,soi` keeps the
count and version of the table above on the new feed. The `age` clause, on by
default, adds the 765 state age groups (51 × 15) to each local mode, after the
rows of the other three clauses:

| Mode | Targets with `age` | Registry version |
|---|---:|---|
| `state` | 5,145 compiled + 487 population = **5,632** | `5fadfd722041` (compiled) |
| `totals` | 1,020 compiled | `342e942b484f` |
| `full` | 30,742 compiled | `5473ed12a23d` |
| `state_cd` | 27,190 compiled | `2c8ebc722f14` |
| `state_county` | 5,145 compiled, then the county rows | `5fadfd722041` (compiled) |

Measured on main `1aecd41eb` with the clause, on 7 December 2026.
`test_us_target_sets.py` pins the five surfaces, and that the first rows of
each are the surface without the clause, in the same order. With the clause
the 487 population rows keep their names and take the Vintage 2025 levels,
so the version of the 5,632 differs from the 4,867's beyond the added rows.
It is not pinned: it has not been measured on the pinned ladder.

### The state rows of the two production surfaces

The production national builds use `national_state`. The production local
builds use `state`. Their state rows, by family:

| Family | `national` `national_state` | `local` `state` |
|---|---:|---:|
| `irs_soi` | 4,227 | 4,227 |
| `usda_snap` | 102 | 102 |
| `cms_medicaid` | 132 | 51 (enrollment only) |
| `census_population` | 918 (51 states × 18 age bands) | 51 (ladder totals, built) |
| `cms_aca` | 102 | — |
| `ssa` | 102 | — |
| `state_income_tax` | 44 | — |
| `hhs_acf_tanf` | 29 | — |
| **State rows** | **5,656** | **4,431** |

`national_state` also has 446 country rows. `local` `state` has none, and it
has 436 district population rows. Whether the local build fits the national
rows and the full state set is decision 1 of microcosm#1728.

The table is the local surface without the `age` clause. With it, `local`
`state` has 816 `census_population` state rows: the 765 Vintage 2025 age
groups (51 states × 15, compiled) and the 51 state totals of the same
estimates (built). Its state rows are then 5,196. The two products bind
different age rows: `national_state` the Vintage 2024 groups in 18 five-year
bands, and `local` the Vintage 2025 groups in 15 bands (single years to age
5, then 6 to 11, 12 to 17, 18 to 24, ten-year groups to 74, and 75 and over).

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
  and `rationale` as documentation. Every other field is normative: it is what
  a selection reads. The bundle's `spec_sha256` covers the normative content,
  so a changed clause changes the spec hash that a US build records, and a
  reworded rationale does not.
- **Order.** The products, the modes, the clauses and the built rows are
  lists, so their declared order is content. The order of the fields of an
  object is not content, and neither is the order of the names in a list of
  families or levels.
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
   alone moves no pin.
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
- The local clauses name their families and levels. The SNAP and Medicaid
  clauses keep state rows. The SOI clause keeps state rows in `state` and
  `state_county`, and state and district rows in `totals`, `full` and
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
| `irs_soi` | `country` | 441 | every local mode |
| `irs_soi` | `congressional_district` | 22,996 | `state` and `state_county` |
| `census_population` | `country` | 18 | every local mode, with the `age` clause on |

`test_us_target_sets.py` pins these counts for each mode with the pinned
feed. It also holds, with no feed, that the declared `left_out_levels` are
these levels and no other. After a feed re-pin, a row of one of the four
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
| `holdouts` | `microcosm.build.target_holdouts` | The district pass (`--soi-mode state_cd`) and the county pass (`state_county`): which records each pass writes (`scope`), which get a held unit (`eligible`), the unit key (`unit_fields`, with the concept-family rule), the salt, the default and largest fraction, the receipt keys, and how the held rows are scored against the pro-rata baseline. |
| `ladder_population` | `microcosm.build.ladder_population_targets` | The PUMA ladder's state and district levels: the target names, the household column of each level, the code fields of each record, the geography ids and the label lookup of each level. |

The tool functions keep their names (`assign_target_roles`,
`calibration_target_set`, `score_cd_holdout`, `population_rows`,
`population_target_specs` and others) and call the shared modules. A record
has at least `name`, `value`, `family` and `geography_level`. The role pass
adds `holdout_unit` and `role`, and the training target set holds the
training rows only.

### Refusals

The targets, roles and receipts are the same as before the move. A refusal is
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
