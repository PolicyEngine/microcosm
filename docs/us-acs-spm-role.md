# The SPM independence role on the ACS spine

`is_spm_independent_minor_role` is the one dataset source input the engine
declares (`policyengine_us.spm.DATASET_SOURCE_INPUTS`). spm-calculator counts a
15-to-17-year-old as an SPM adult only when it is true, and a single SPM unit
with no classified adult refuses the whole population's SPM measurement
(`SPM_COMPOSITION_REQUIRED`). The engine's declaration "permits source delivery;
it does not permit synthesizing a default value when data are absent".

ASEC rows get the role from the Census SPM fields
([`docs/us-spm-role-stage.md`](us-spm-role-stage.md)). This page covers the
ACS rows of the local-release staging (`tools/build_us_acs_multispine_base.py`).

## What failed, and why a default was the wrong fix

Since the adapter began classifying declared source inputs as input leaves
(2026-09-18), `PolicyEngineUSEngine.variables()` lists the role. The donor
transfer never gives it to ACS rows, so a staging H5 carries it on donor rows
and leaves it null on every `acs_2024_1yr` person. The local release's
`--stage materialize` then refused every existing staging artifact in
`fill_reviewed_nulls` (`UnregisteredNullError`).

Registering the null would have been worse than the refusal. The staging
builder's `_engine_input_null_audit` registers every null engine input, so a
rebuilt staging would have listed the role, and `fill_reviewed_nulls` fills a
registered column with the raw engine default, `False`. That default is
exactly what the engine forbids. It also strips the only classified adult from
the ACS housing units whose oldest member is a 15-to-17-year-old reference
person (117 in the 2024 PUMS), so any SPM measurement of the
population would fail. A Modal smoke run on 2026-09-30 reached this state: its
staging summary registered the role, and the engine pass filled it `False` on
ACS rows. It was a smoke run, not a release.

## The rule

The ACS has no SPM fields, but it has no SPM partition either: PUMS carries no
`SPM_ID`, so `assign_us_unit_structure` makes each household one SPM unit. On
that partition the ASEC rule
`SPM_HEAD == 1 OR (A_FAMTYP in {1,4} AND A_FAMREL in {1,2})` reads off
`RELSHIPP`:

| ASEC branch | On the ACS household partition | `RELSHIPP` |
| --- | --- | --- |
| `SPM_HEAD == 1` | the unit's head: the reference person, or a group-quarters record's only person | 20; 37, 38 |
| primary family, `A_FAMREL` 1 | the reference person of a family household | 20 |
| primary family, `A_FAMREL` 2 | the reference person's spouse | 21, 23 |
| unrelated subfamily (`A_FAMTYP` 4) | not identified by ACS PUMS | none |

An unmarried partner of the reference person (22, 24) is not a family member
(`A_FAMREL` 0), so holds no role, as in the ASEC. The rule never reads age:
like the ASEC role it holds before the adult rule
`age >= 18 OR (age >= 15 AND role)` is applied.

### On the split partition

The local staging then gives each ACS roommate or housemate (`RELSHIPP` 34)
aged 15 or over an SPM unit of their own. Each other nonrelative (36) aged 15
or over gets one too, unless an unmarried partner is present and the two are at
least 15 years apart
(`acs_local_spm_units.split_acs_adult_nonrelative_spm_units`, microcosm#1023).
The role reads that partition as well:

- The reference person's unit keeps the household rule above.
- A split-off unit holds one person, who heads it and holds the role
  (`SPM_HEAD == 1`). So a split-off 15-to-17-year-old is an independent minor,
  as a 15-to-17-year-old who heads a Census SPM unit is.
- A 36 the split leaves in the reference unit holds no role, as on the
  household partition.

The check reads the structure, not the split's rule. In a household of several
units, exactly one unit holds the reference person, and every other unit is one
person aged 15 or over with `RELSHIPP` 34 or 36. Whether a 36 should have moved
is the split gate's question (`acs_local_spm_unit_signal_gate`), not the role's.
`acs_inputs` keeps its own copy of the split's codes and minimum age, so the
stacked pool, which maps ACS rows through it, reaches no split code. A test
keeps the copies equal.

On the split partition the receipt names the split partition and rule, adds
the branch `split_off_sole_person`, and counts `split_off_spm_units` and
`split_off_persons_aged_15_to_17`. `housing_units_classified_only_by_role`
counts SPM units, so there it includes each split-off teen's unit. On the
household partition the receipt is as before.

`microcosm.build.us_runtime.acs_inputs.with_acs_spm_independence_role` applies
the rule and refuses when:

- the frame already carries the role;
- `RELSHIPP` is missing, blank or outside the ACS codes 20 to 38;
- `age` is missing or not a finite number (the function checks no other age
  range);
- an SPM unit spans households;
- a household of several SPM units holds its reference person in other than
  exactly one of them;
- a split-off unit holds more than one person, a person under 15, or a person
  other than an ACS roommate or other nonrelative (34, 36);
- a unit has other than exactly one head, more than one spouse, or a
  group-quarters person beside anyone else;
- `TYPEHUGQ` disagrees with `RELSHIPP` about group quarters;
- a housing unit is left without a classified adult.

A refusal about units names up to five example unit ids; the others give
counts.

## Evidence

`experiments/acs_spm_role_asec_validation.py` measures both arms on pinned
public files and records aggregate counts only
([receipt](../experiments/acs-spm-role-asec-validation-receipt.json),
[write-up](../experiments/acs-spm-role-asec-validation.md)).

- **ASEC.** In households that are one SPM unit, the SPM head is the reference
  person in every household of every pinned vintage, and "reference person or
  spouse" (`A_EXPRRP` 1-4, the CPS encoding of the rule above) reproduces
  Census's own `SPM_NUMADULTS` and `SPM_NUMKIDS` in 215,342 of 215,343 units
  across the four pinned vintages (income years 2022 to 2025). It is never
  true where the ASEC rule is false. The cases it misses are reference persons
  and spouses of unrelated subfamilies, almost all adults.
- **One-person units, for the split partition.**
  `experiments/acs_spm_role_split_heads.py` tests the split partition's premise
  on the same pinned ASEC person files: the only person of a one-person SPM
  unit is its head
  ([receipt](../experiments/acs-spm-role-split-heads-receipt.json)). It read
  three vintages (income years 2022 to 2024); the receipt lists the pinned
  vintage it did not read. Each of the 55,258 one-person SPM units is headed by
  its person, and the ASEC rule holds for each. Census counts each of the 114
  aged 15 to 17 among them as one adult and no child. The split's analog gives
  the same answer. It is a one-person unit whose person is not the reference
  person of a household of several SPM units. Each of the 6,835 such units is
  headed by its person, and each of the 107 aged 15 to 17 is one adult.
- **ACS.** The derivation run on the full pinned 2024 1-year PUMS (3,422,888
  persons in 1,531,614 one-household SPM units, 183,206 of them
  group-quarters records) gives the role to 2,216,180 persons:
  - 1,348,408 reference persons;
  - 684,566 spouses of the reference person;
  - 183,206 group-quarters sole persons.

  3,570 of the 122,658 persons aged 15 to 17 hold it. The role is the only
  classified adult in 117 housing units, and no housing unit is left without
  one. The 1,946 units left without a classified adult are all
  group-quarters children under 15, and the independent composition check
  counts the same 1,946.

## What the ACS spine cannot see

- **Unrelated subfamilies.** The ASEC rule's `A_FAMTYP 4` branch has no ACS
  counterpart. Among teens it moves at most one person per ASEC vintage in
  one-SPM-unit households.
- **Teens who would head their own Census SPM unit.** In the ASEC a
  15-to-17-year-old roommate or other nonrelative can head a separate SPM unit
  inside someone else's household. The ACS household partition places them in
  the household's unit as a child. The local staging's split gives each 34 and
  36 aged 15 or over a unit of their own, and the role makes them its head (see
  "On the split partition"). A 36 the split keeps with an unmarried partner
  stays a child of the reference unit. Any other reconstructed ACS SPM
  partition (the development work in microcosm#962) would have to supply its
  own role, and this derivation refuses one rather than guess.
- **Split-off teens whose parent also lives there as a nonrelative.** Census
  keeps such a teen in the parent's unit, as a child. The split moves a 34 or
  36 aged 15 to 17 into a unit of their own as it moves an adult (only a 36 a
  generation from an unmarried partner stays), and the role makes them its
  head, an independent minor. `RELSHIPP` relates each person to the reference
  person only, so neither the split nor the role can link a teen to a parent
  who is not the reference person. The split's receipt counts these teens
  instead of guessing (`movers_aged_15_to_17`). It counts the movers aged 15
  to 17, and those sharing a household with a 34 or 36 at least 15 years
  older: an upper bound on the teens who may be such a parent's child. The
  ASEC receipts under "Evidence" support the role on Census's own partition,
  not on these units, which only the split creates. Changing the rule waits
  for evidence of its own (microcosm#2122 review, item 3).
- **Group-quarters children.** A group-quarters person under 15 is a
  one-person unit with no classified adult under any role
  (1,946 units in the 2024 PUMS). The source places ACS group quarters outside the SPM
  universe ([`docs/us-spm-measurement-universe.md`](us-spm-measurement-universe.md)).
  The derivation counts these units in its receipt instead of refusing the
  spine, because they are not a housing-unit defect. An engine that does not
  scope SPM by universe still measures them, so the release gate below refuses
  any release that keeps them under such an engine. Until the engine scopes,
  the staging removes them; see "The interim drop" below.

## The interim drop of group-quarters children

Max ruled on 2026-10-15 (decision d1484, microcosm#1263) that the one-person
ACS group-quarters records of children under 15 leave the ACS local population
for now. The end state keeps them, declared outside the SPM universe, once the
engine scopes SPM by that declaration (policyengine-us#9462).

- **The rule.** `acs_inputs.without_acs_group_quarters_children` removes every
  ACS household with `TYPEHUGQ` in {2, 3} whose only person is under 15,
  pruning that person's units and weight with it. It refuses a frame without
  `TYPEHUGQ`, an off-domain `TYPEHUGQ`, a missing or non-finite age, and a
  group-quarters record of more than one person. It never touches a housing
  unit.
- **Where it runs.** `build_optional_acs_multispine` applies it to the raw
  PUMS frame (reading `AGEP`), before the native mapping. Every receipt after
  it covers exactly the staged rows: the SPM-unit split, the native-input
  coverage, the under-15 hours completion and the role. The staging builder's coverage audit
  requires the first two to agree.
- **When it runs.** The staging builder drops these records exactly while the
  installed policyengine-us does not define `spm_unit_spm_universe_status`
  (`_drop_acs_group_quarters_children`). That is the ruling's flip condition,
  in code.
- **The cost.** The records leave every fiscal total, not only SPM
  measurement: 1,946 households and persons in the 2024 PUMS, with 51,806
  weighted, 0.037% of the raw ACS household weight before removal. Calibration
  to the state and district population marginals re-spreads their weight. Every
  other group-quarters record stays.
- **The disclosure.** The receipt rides the staging provenance as
  `acs_group_quarters_children`, and the summary's `reviewed_limitations`
  carries `acs_group_quarters_children_outside_spm_universe` with its counts,
  authority and flip condition.

## Where it runs, and where it does not

`build_optional_acs_multispine` derives the role for the ACS spine exactly when
the base it joins carries one, before the transfer, so the pooled column is
complete on both spines and a structural refusal costs no fits. The staging
builder requires it end to end:

- `_require_donor_spm_independence_role` refuses a donor without a complete
  Boolean role before any source is fetched.
- `_require_pooled_spm_independence_role` refuses a staged frame whose role is
  missing, null on any row, non-Boolean, or not covered by the ACS receipt.
- `_engine_input_null_audit` refuses, rather than registers, a null declared
  source input.
- The summary's `reviewed_limitations` carries the role's limitation with the
  receipt's counts: `acs_spm_independence_role_split_partition` on the split
  partition the staging builder stages, or
  `acs_spm_independence_role_household_partition` on the household one.

The engine pass refuses too. `fill_reviewed_nulls` raises
`DeclaredSourceInputNullError` (a subclass of `UnregisteredNullError`) when a
register names a declared source input or a declared source input is null, and
names the staging rebuild as the remedy. Staging artifacts built before this
change carry the role only on donor rows and must be rebuilt.

The role is deliberately not part of `map_acs_native_inputs`. That mapping
also feeds the stacked pool (`tools/build_us_multispine_pool.py`), whose ASEC
arm carries no role and whose ACS-row rule is the open question Q1 in
[`docs/us-spm-role-stage.md`](us-spm-role-stage.md) §7. A test pins that the
shared mapping never emits it.

## The release gate

The derivation checks the ACS spine before the transfer. The package stage of
`tools/build_us_acs_local_release.py` checks the bytes it ships:
`microcosm.build.us_runtime.spm_measurement_gate.check_release_spm_measurement`
grades the calibrated H5 against the installed policyengine-us, the engine the
release records as built-with.

- **What the engine measures.** An engine that does not define
  `spm_unit_spm_universe_status` (policyengine-us 2.2.1, and every release
  before policyengine-us#9462) measures every SPM unit. One that defines it
  measures the units a release declares `INCLUDED`, and cannot measure a
  release that declares nothing.
- **Which engines scope.** The gate reads scoping from the engine's variables.
  The publisher reads JSON only, so it takes scoping from a reviewed register,
  `microcosm.data.contract.US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS`, which is
  empty until a policyengine-us release that scopes has been read and added.
  The package stage refuses an engine whose variables disagree with the
  register.
- **What fails the release.** The release fails when:
  - any unit that engine measures has no classified adult under
    `age >= 18 OR (age >= 15 AND is_spm_independent_minor_role)`;
  - the stored role is missing, null, or anything but a Boolean or a number
    equal to 0 or 1 (text and bytes cast to `True` whatever they spell, so
    they are refused, and the composition is graded on the validated
    vector);
  - the source universe cannot be declared
    (`spm_universe_source.classify_spm_universe`);
  - a stored declaration differs from the source's.
- **Every engine.** The measured set always contains every unit the source
  places inside the SPM universe. So a housing-unit SPM unit with no
  classified adult fails under every engine.
- **What it records.** The gate records counts only, split by source universe,
  under `gate_summary.json` gate `spm_measurement_composition`, bound to the
  packaged bytes and the engine. On a pass or a failure it records no unit id
  and no age; a universe refusal is recorded by its code alone.
- **The publisher.** The publisher's contract
  (`microcosm.data.contract._check_us_local_area_spm_measurement_gate`) requires
  the gate of every US local-area release. It holds the record's counts to one
  another and its measured scope to the register, so a record cannot excuse
  units by claiming its engine scopes.

## Invariants and tests

For every valid ACS spine
(`packages/microcosm-build/tests/engine_free/us/test_us_acs_spm_role_properties.py`):

- the role is a complete numpy Boolean equal to the `RELSHIPP` rule, under any
  row order;
- on the split partition, the role is the `RELSHIPP` rule in the reference
  unit and true for each split-off unit's only person, under any row order;
  each unit has one or two role holders, and the receipt counts the split-off
  heads and the 15-to-17-year-olds among them;
- changing any age never changes the role (on the split partition, keeping
  split-off persons 15 or over);
- only group-quarters persons under 15 lack a classified adult, and the
  independent composition checker agrees;
- the role equals the loader's own CPS relationship encoding (`A_EXPRRP` 1-4,
  or a group-quarters record's sole person), the analog the ASEC validation
  measured.

For every frame and register
(`test_us_acs_local_reviewed_nulls_properties.py`), the engine-pass fill never
defaults the role and never changes a role value.

For every release-shaped frame
(`packages/microcosm-build/tests/engine_free/us/test_us_spm_measurement_gate_properties.py`),
the release gate:

- passes exactly when every unit the engine measures has a classified adult,
  restated independently of the implementation;
- splits its counts exactly into the two universes;
- measures, under a scoping engine, a subset that contains every in-universe
  unit;
- does not depend on the order of person rows;
- ignores a role carried by anyone under 15;
- agrees with the preflight composition check.

`tests/engine_scenario/us/test_us_spm_measurement_gate_engine.py` requires the
gate to fail exactly when the installed engine's SPM threshold raises
`SPM_COMPOSITION_REQUIRED`. The example and refusal
tests sit beside them, and
`tests/engine_contract/us/test_us_declared_dataset_source_inputs.py` pins the
refused set to the installed engine's declaration.
