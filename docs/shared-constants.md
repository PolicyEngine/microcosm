# Shared constants

This guidance applies to human contributors and AI assistants editing
Microcosm.

Before adding a module-local literal mapping, enumeration, identifier, or
display label, search the repository for an existing definition. Use `rg` with
the proposed constant name, representative keys, and representative values.

When the same static data is needed by more than one module:

1. Define it once in a domain-specific constants module located in the lowest
   existing package dependency shared by all consumers.
2. Import that definition directly everywhere it is used. Do not preserve a
   second copy under a local alias.
3. If consumers require different representations, derive those views beside
   the canonical definition. Do not rebuild inverse or integer-keyed mappings
   independently in each consumer.
4. Prefer immutable mappings so runtime code cannot modify process-wide
   reference data.
5. Add a unit test confirming that derived views remain consistent with the
   canonical definition.

Static code-system data belongs in a constants module. Values supplied by a
country specification, Chronicle fact, build artifact, or other runtime input
must continue to come from that input; do not copy runtime data into Python
constants.

## Geography constants

[`microcosm.calibrate.geography_constants`](../packages/microcosm-calibrate/src/microcosm/calibrate/geography_constants.py)
is the shared source for geography code mappings used by both the calibration
and build packages. It currently defines:

- `UK_GEOGRAPHY_ID_TO_LABEL`
- `UK_REGION_TIER`, `UK_REGION_TIER_ENUM` and `UK_LADDER_NATION_REGION_CODES` (the
  twelve-area region tier UK national references fan out over, its spine
  `region` enum names, and the ladder's nation pseudo-codes; microcosm#905)
- `UK_WIDE_GEOGRAPHY_IDS` (the K-prefixed UK-wide aggregates among
  `UK_GEOGRAPHY_ID_TO_LABEL`, which the nation grain of the UK target-weight
  rules splits on; microcosm#1124)
- `US_STATE_FIPS_TO_NAME` (each state's Census name, "District of Columbia"
  included: the names Chronicle's state facts carry, so a target Microcosm
  labels itself gives a state the same label as the ledger targets;
  microcosm#1335)
- `US_STATE_FIPS_TO_POSTAL`
- `US_STATE_NUMERIC_FIPS_TO_POSTAL`
- `US_STATE_POSTAL_TO_NUMERIC_FIPS`

Import the representation required by the caller:

```python
from microcosm.calibrate.geography_constants import (
    US_STATE_FIPS_TO_POSTAL,
)
```

Do not add another state FIPS/postal or FIPS/name mapping to a country runtime
or diagnostics module. Extend the shared definition and its consistency test
when supported geographies change. The block ladder's `US_STATES` table derives
its P.L. 94-171 directory names from `US_STATE_FIPS_TO_NAME`. A congressional
district's label is the Census Bureau's district name, from
`congressional_district_label` in
`microcosm.build.us_runtime.congressional_district_vintage`; it spells the
state with `US_STATE_FIPS_TO_NAME`.

The engine's `local_authority` member names are not a constants table: the 361
April 2023 authority names are published ONS data, held in the sha-pinned
resource `microcosm/build/uk/local_authority_names.json` (regenerate with
`tools/generate_uk_local_authority_names.py`). Only the mechanical key rule and
its declared aliases are code, in
[`microcosm.build.uk_runtime.local_authority_input`](../packages/microcosm-build/src/microcosm/build/uk_runtime/local_authority_input.py);
derive an engine key through `local_authority_engine_key` rather than
re-implementing the rule, and resolve codes through
`resolve_local_authority_engine_keys`, which fails closed (microcosm#953).

## UK spine names

Three modules of `microcosm.build.uk_runtime` hold names that several stages
and gates read. Each holds names and numbers alone, nothing that computes, so
a reader keys on the definition without keying on a stage's module
(microcosm#1815):

- `support_channel_names`: the SPI support channel's copy-id field and
  ordinals, the two copy kinds, the band donor stage's columns and its seating
  forms (`SPI_INCOME_BAND_SEATINGS`).
- `weekly_annualisation`: `WEEKS_IN_YEAR`, the factor every weekly FRS amount
  is annualised by.
- `float_tolerance`: `UK_FLOAT_RELATIVE_TOLERANCE`, the relative tolerance an
  exact float identity is held to.

The source household column is `SOURCE_HOUSEHOLD_ID_COLUMN` of
`microcosm.frame.concepts`, and the geographic copy field is
`geographic_clones.GEOGRAPHIC_COPY_ID_FIELD`. Import these; do not spell the
value again in a stage or a gate. A module added to this list must be bound in
the hash of each stage and gate that reads it (`graph_kernels`,
`gate_phase_codes`, `battery_bindings.UK_GATE_REGISTRY_MODULES`); the rule's
tests in `test_uk_graph.py` name a missing binding.

## CPS code constants

[`microcosm.build.cps_constants`](../packages/microcosm-build/src/microcosm/build/cps_constants.py)
holds CPS ASEC code tables that more than one US build module reads. It
imports only the standard library, so a module outside
`microcosm.build.us_runtime` can read them without running that package's
initializer. It currently defines:

- `A_MARITL_STATUS` (CPS `A_MARITL` codes 1 to 7 to the ACS B12002 status
  rows: married, widowed, divorced, separated, never married), which the
  population-structure holdout reads; it stays importable from
  `microcosm.build.us_runtime.population_structure_holdout`
- `A_MARITL_SS_AREA_STATUS` (the same codes in the Social Security area
  projections' four statuses, separated counted as married), derived from
  `A_MARITL_STATUS` beside it, which the annual static-aging builder's
  marital margin and composition receipts read

Add another view of these codes there, derived from its canonical table,
rather than in a consumer.

## Check constants

[`microcosm.diagnostics.check_constants`](../packages/microcosm-diagnostics/src/microcosm/diagnostics/check_constants.py)
holds the values a check outcome and a check results file carry. Each is a
`Literal` type, which the check results and verification report models use,
with a tuple in order and a `frozenset` derived from it beside it:

- the five outcome statuses (`CHECK_OUTCOME_STATUSES`), which are the values of
  the runner's `GateStatus` in order, and which the release contract and the UK
  Orrery gate summary read
- the four stage statuses (`CHECK_STAGE_STATUSES`), the outcome statuses a
  stage can reach plus `pending`
- the two criticalities (`CHECK_CRITICALITIES`), which the check file parser
  reads
- the two size-dependence classes (`SIZE_DEPENDENCE_CLASSIFICATIONS`), which the
  check file parser reads
- the three modes a group of checks can run in (`CHECK_GROUP_MODES`), from the
  strictest to the least strict, which the check results and verification report
  models read. `least_strict_check_group_mode` gives a group's mode from its
  parts' modes, the one that comes last in that order; the release contract
  calls it
- the part whose run decides whether each release's build is a release
  candidate (`RELEASE_CANDIDACY_PARTS`, keyed by the release and its release
  manifest's `release_type`, which `release_candidacy_part` looks up), and
  `report_release_candidate`, which gives a verification report's
  `release_candidate` from the release, its `release_type` and its check
  results' parts
- the four detail keys the runner writes only when a check could not measure
  (`CHECK_FAIL_CLOSED_DETAIL_KEYS`), which the runner and the release contract
  read to tell a measured failure from one the runner failed closed

`microcosm-diagnostics` is the lowest package the runner, the parser and the
contract share, so the data package reads them without importing the build
package. A graph kernel that hashes the runner or the contract also hashes this
module. The kernels that hash the parser only because they compile targets
don't, because target compilation reads none of these values
(`EXCLUDED_DIRECT_IMPORTS` in `transport/compile_modules.py` records that).
`test_check_constants_consistency.py` fails if `GateStatus`
drifts from the outcome statuses, or if any other module in a package's `src` or
in `tools/` spells out one of these sets.
