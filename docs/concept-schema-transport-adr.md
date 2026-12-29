# Engine-neutral concepts and transport (ADR)

**Status:** accepted for the concept schema, the per-engine mappings and their
coverage reports. `microcosm.frame.transport` adds a reader for local
Microcosm US donor files pinned by size and SHA-256, source-ID seeds, a
currency bridge and weighted quantile mapping. The reader selects the donor's
`is_household_head` as the reference person and repairs two-person parent
cycles under the age rule below, following the NZ hub's 2026-10-07 defaults
recorded for D1 method card d1043. The full reader smoke test returns a valid
bank from its pinned donor: 166,321 persons, 57,240 households, 57,240 heads,
74,572 partner pointers, 62,096 `parent_1_person_id` pointers and 43,731
`parent_2_person_id` pointers, after dropping two parent edges. Concept
validation reports no violations. Benefit-unit construction from the concept
pointers, which step 6 below relies on, is built for New Zealand. The composed
transport pipeline remains a design, and no build has migrated.
**Date:** 2026-09-28. **Source:** Max's 27 September rulings on
international populations and law-anchored concepts. **Amended 2026-10-07:**
schema version 2 adds `liquid_financial_assets`, the first stock concept, for
New Zealand's Accommodation Supplement cash-asset test. Only the Axiom New
Zealand mapping binds it, as a `Family` binding that `encode_groups` executes
on built benefit units; the other three mappings list it as unmapped with a
reason. A scale, sum, scaled sum, signed part, share or fraction now computes
from annual flows only (invariant 11), so none of them can rescale the stock,
add it to a year's income, or split it.
**Amended 2026-10-10:** schema version 3 adds original
`household.source_household_id` lineage for donor support diagnostics. The
reader scopes explicit raw household identifiers by source year and carries
the same key across support clones and their benefit units. Rules mappings
leave this provenance concept unmapped.
**Amended 2026-11-11:** a product multiplies one usual rate by one annual flow
counted in weeks, and every annual flow has period `year` (invariant 11 states
both).

## Context

Microcosm's content columns are PolicyEngine input names: policyengine-us
names for US builds (`employment_income_before_lsr`,
`takes_up_snap_if_eligible`), policyengine-uk names for UK builds. That ties
each population to one rules engine. It blocks the second way the design has to work
internationally, *transport*: a public, shareable donor file (US ACS and CPS
public-use households, no licensed records) recalibrated to another country's
public targets, with that country's own rules engine computing its taxes and
benefits. Belgium and New Zealand are the first two. A transported file holds no
real resident of the target country and no licensed record, so it can be
published. The first way, a country's own microdata (the UK FRS), must keep
working through the same layer.

## Decision

### 1. Primitive facts are the neutral layer

`microcosm.frame.concepts` declares the record-level facts a household survey
observes and that keep their meaning across countries. There are 34, on two
entities. Engine group entities (tax units, benefit units, SPM units,
families) are engine constructs built from relationships. Today the US unit
operator builds them from raw CPS roster columns, and the UK adapter requires
them already present. `microcosm.frame.unit_construction` builds benefit units
from the concept pointers under a declared rule; tax units and SPM units are
not yet built from them.

| Topic | Concepts |
|---|---|
| Source lineage | household `source_household_id` |
| Demography | `age`, `sex`, `legal_marital_status` |
| Relationships | `partner_person_id`, `parent_1_person_id`, `parent_2_person_id`, household `reference_person_id` |
| Labour income | `employment_income`, `nonfarm_self_employment_income`, `farm_self_employment_income` |
| Capital income | `interest_income`, `dividend_income`, `rental_income`, `realized_capital_gains` |
| Financial wealth | `liquid_financial_assets` |
| Pensions | `private_pension_income`, `public_pension_income`, `us_pension_record`, `us_pension_rank` |
| Work intensity | `usual_weekly_hours`, `weeks_worked` |
| Job search | `weeks_looking_for_work`, `labour_force_status` |
| Disability and education | `has_disability`, `educational_attainment`, `education_enrollment`, `enrolled_full_time` |
| Take-up | `take_up_seed` |
| Housing | household `tenure`, `rent`, `mortgage_interest`, `mortgage_principal`, `property_tax` |

Each concept declares:

- **Unit.** Years, base currency, hours per week, weeks, category, boolean,
  person id, source id or unit interval.
- **Period semantics.** The kernel's `year`, `month` or `point`, plus what the
  value measures over it: an annual flow, a state at the reference date, a usual
  rate over the weeks worked, or persistent state. An annual flow's period is
  `year`.
- **Currency and price level.** Every amount is nominal, in whole units of the
  frame's single declared currency (`ConceptFrameDeclaration.currency`, ISO
  4217), at the prices of its own period. Each amount names the index family
  that moves it across years (earnings, mixed income, capital income, pensions,
  rents, owner housing costs, consumer prices). Amounts say whether they may be
  negative.
- **Provenance class.** `observed` (the survey asks), `derived` (a neutral
  function of observed items, such as pointers from a roster) or `generated`
  (Microcosm's own randomness, such as the take-up seed).
- **Transport rule.** `carry`, `quantile_map`, `drop` or `rank_only`. A
  `rank_only` column is kept only to choose and order people.

Definitions follow international standards where they exist: the Canberra
Group Handbook for income components and ISCED 2011 for education. Disability
is a functional limitation as each source's difficulty items record it (the
ACS/CPS six questions, the Washington Group short set, the FRS limiting
long-standing illness question); the instruments differ, so producers document
theirs. Categories are closed and neutral:
tenure splits social renting by landlord type (public authority or non-profit),
a split UK and NZ rules both use.

A concept frame is a `person` and a `household` table in the kernel's id
conventions, with each concept column named by its short name.
`validate_concept_tables` checks dtype, domain, bounds and nullability. It
checks every relationship pointer for integrity: the target exists, lives in the
same household and is not the person; partners point at each other; parents are
distinct and are not the partner; the parent graph is acyclic; and the reference
person is a member. It also checks the consistency rules the definitions state,
such as that only renters pay rent.

### 2. Two kinds of canonical concept, one alignment record

Primitive facts have ids of the form `fact:<entity>.<name>`. Legal concepts,
which a jurisdiction's law derives from primitives, carry Axiom RuleSpec ids of
the form `<jurisdiction>:<citation path>#<name>`. Chronicle's statistical ids
(`census_pep.resident_population`) are a third, syntactically distinct kind.
`canonical_concept_kind` tells them apart.

`ConceptAlignment` is Chronicle's `concept_alignment` record: the fields of
`chronicle.concepts.ConceptAlignment` (`canonical_concept`, `source_concept`,
`relation`, `fact_key`, `source_record_id`, `authority`, `evidence_url`,
`evidence_notes`, `legal_vintage`) plus the `concept_alignment_key` that
Chronicle's feeds carry, with Chronicle's relation vocabulary verbatim:
`exact`, `broad_match`, `narrow_match`, `approximate` and `source_label`. It
accepts every record Chronicle writes. Loaded through `ConceptAlignment.from_dict`
on 28 September 2026, all 4,969 alignments in the pinned US consumer-fact feed
and all 2,405 distinct alignments in Chronicle's source packages (origin/main)
loaded, none rejected. The design note's "approximate" and "proxy" are both
`approximate` here, with the difference stated in the evidence, because
Chronicle has no `proxy`.

A concept carries the alignments from itself to legal (or statistical)
concepts, one or more per jurisdiction, under stricter rules than Chronicle's:
each names its authority, carries evidence, asserts a semantic relation (not
`source_label`), and states the legal vintage of a legal target. Every
concept's alignments are empty today. Two routes are ready for the follow-on
that ties each primitive to the provisions that define it:

- attach alignments to concepts, which never moves the schema digest (the
  digest leaves alignments out);
- read them off the Axiom mappings: `ConceptMapping.legal_alignments(authority=...,
  legal_vintage=...)` turns every single-concept Axiom binding into a
  Chronicle-shaped alignment from the concept to the engine's canonical legal
  input id (`nz:statutes/income_tax/core/taxable_income#input.income_tax_employment_income`),
  with the binding's relation and evidence.

### 3. Each engine maps concepts explicitly

Each adapter exposes `concept_mapping()`, through a protocol separate from
`RulesEngine` so existing adapters and test doubles keep working. A mapping
binds engine inputs to concepts. Each binding states:

- the transform: identity, recode, a share pair, a fraction of an amount
  another input holds whole, a fixed scale (annual to weekly or monthly), a
  positivity test, sum, a sum then a fixed scale, product, allocation to the
  reference person, a predicate, a relationship role, a co-resident child
  count, a take-up threshold, or a test of a built unit's composition. A scale,
  sum, scaled sum, signed part, share or fraction computes from annual flows
  only, and a product multiplies one usual rate by one annual flow counted in
  weeks;
- the relation, in the same vocabulary;
- the evidence, quoting the engine's own definition or how builds populate the
  input.

No name is matched. Every concept is either bound or listed as unmapped with a
reason, so each gap is a stated decision: policyengine-uk computes the State
Pension from a formula-owned variable, for example, and rulespec-nz has no
input that reads sex. A binding's `reads` also counts the pointers it uses to
place values, such as the household reference person that allocation reads.
Bindings on engine group entities declare how member values collapse onto the
unit: summed, any member, the head's value, the household's value on every
unit, or a household amount allocated to the unit holding the reference person.
`encode` reports these bindings as deferred, since a concept frame carries no
units; `encode_groups` executes them once a unit-construction step has built
the units (step 6).

Inputs differ in what the engine declares about them. PolicyEngine inputs are
typed: the engine declares their entity, dtype and period. It has no structured,
required field for the provision of law that defines an input, though many
variables carry optional free-form reference URLs. Axiom RuleSpec leaf inputs are untyped: a name is an
input only because some compiled rule references it without deriving it
(TheAxiomFoundation/axiom-rules-engine#62). The Axiom mappings record that gap
(`input_declaration = usage_inferred`). Each Axiom binding names its RuleSpec
module and the engine's canonical request name. It does not claim a defining
provision that the engine has not declared.

Coverage reports (readable in `docs/concept-coverage/`, with JSON goldens in
`packages/microcosm-frame/tests/golden/concept-coverage/`) list, per engine, the inputs each
concept feeds, the concepts no input takes, and the inputs no concept covers.
Most uncovered inputs are expected: program receipts, legal intermediate
quantities, geography and state-specific switches are not primitive facts.

## How transport uses the schema

The steps below are the order of operations. Each names the piece of the schema
it relies on.

1. **Load the donor as concepts.** The donor bank stores concept frames, not
   engine columns. A transport build declares `content_basis = transport`, the
   target country and the donor country (`ConceptFrameDeclaration` refuses
   transport without a different donor).
2. **Drop the donor country's program receipts.** `split_for_transport` keeps
   id columns and every concept whose transport rule is not `drop`. It removes
   `drop` concepts (today `public_pension_income`: US Social Security is not NZ
   Superannuation). It also removes every extension column, whose meaning is tied
   to the donor country: reported SNAP receipt, donor geography, US-only legal
   splits. The target country's own rules then compute its own programs from the
   primitives.
3. **Transform income before reweighting.** Weights can only reweight the
   support the donor has, so each `quantile_map` amount is moved onto the target
   country's distribution first:
   - convert the currency with a declared bridge, never an implicit rescale;
   - map donor ranks onto the target's published distribution for that
     component where one exists, such as an earnings distribution for
     employment income, or the target's rent distribution for rent.
     Total-income distributions, such as IRD's taxable-income bands for New
     Zealand, mix components; they are calibration targets applied after the
     per-component mapping, not a per-component distribution;
   - keep zeros as zeros, and map positive and negative amounts separately, so
     participation stays a margin that calibration controls.
     A donor profile can still set a participation margin before any map:
     version 3's rent fill (see Consequences) gives a rent to rented-tenure
     households the donor left at zero, at CREATE. New Zealand's calibration
     has no rent-participation target, so nothing downstream corrects that
     margin.

   Mapping by rank within a component preserves the donor's dependence between
   components (its copula); the joint distribution follows the donor except
   along the mapped and calibrated margins. Where the donor lacks a target
   structure, the build flags it rather than imputing it silently. For example,
   US renters report no property tax, but UK occupiers pay council tax.
   Where a donor profile does impute, as version 3's rent fill does, the flag
   is CREATE's receipt: the `payer_zeros` block under `donor_profile`, with
   its counts and `fill_map_sha256`. No per-row flag survives CREATE, so a
   frame cannot show which rows were filled, and a release candidate may not
   carry filled values; a country that selects the fill keeps its release
   candidate off with a test.
4. **Carry take-up seeds.** `take_up_seed` is generated, persistent state, so it
   is carried. Each target program derives its own draw with
   `derive_take_up_draws(seed, "<country>.<program>")`, keyed by country and
   program so no two programs share draws. A record is taken up when its draw
   falls below the program's rate, and calibration aligns that rate to the
   target country's caseloads. A program whose rate is not sourced can be left
   unseeded (a `None` rate), so the engine's own default applies. Today's
   builds draw take-up differently: they hash a build seed, the program name
   and each record's source identity directly (`stable_identity_uniforms` and
   the US take-up stages) and store only the flags. Deriving draws from a
   stored seed is what makes them persist across countries; no build uses it
   yet.
5. **Calibrate to the target's public targets.** For New Zealand the inventory
   is [`nz-calibration-targets.md`](nz-calibration-targets.md): IRD income
   bands, MSD caseloads, Working for Families, Stats NZ age by sex by region,
   and tenure and rents.
6. **Encode for the target engine.** The target adapter's mapping turns the
   calibrated concept frame into its inputs (`ConceptMapping.encode`), for
   example `axiom:nz` for rulespec-nz. Bindings on group entities run through
   `ConceptMapping.encode_groups` on units built from the concept pointers:
   `microcosm.frame.unit_construction` builds benefit units (an adult, their
   partner and their dependent children; every other adult is their own unit)
   under a rule the country pack declares, since who counts as a dependent
   child is law. `encode_groups` also executes declared state bindings, which
   feed a group input from model state (a receipt flag the take-up step
   assigned, an area the geography step assigned) rather than from a concept,
   and takes the scenario knobs (where a household's rent goes, whether an
   asset test applies, which area assignment, a rent factor). An Axiom engine
   fails a request that reaches an input it was not given, so an Axiom
   country pack also closes every root input of each module it binds
   (`microcosm.frame.input_closure`): each is encoded or defaulted with its
   reason, and the closure is checked against the committed input surface.
7. **Label the tier.** Every release carries a `ContentBasis`: `own_data`,
   `transport` or `aggregates_only`. The code calls it content basis, not tier,
   because the repository already has evidence-tier releases, target
   criticality tiers and UK region tiers. A transport release is scored on
   held-out target-country administrative targets. It discloses that joint
   distributions follow the donor except along calibrated margins. The design
   note's fourth tier, licensed microdata synthesized inside a secure zone, is
   not defined yet.

Own-data countries use the same layer without steps 2 and 3. The UK FRS
supplies the concepts directly, and the policyengine-uk mapping encodes them.

## Invariants

These hold for every input and are tested (Hypothesis properties unless noted):

1. **Totality.** Every mapping binds or explicitly excludes every concept, and
   no engine input is bound twice. This is enforced at construction.
2. **Round trip.** For every valid concept frame and every share parameter on
   [0, 1], `decode(encode(frame))` returns each invertible concept unchanged.
   Shares and scaled amounts hold to float rounding; identities, recodes,
   allocations and roles hold exactly. This is
   tested for every mapping: 17 invertible concepts for policyengine-us, 13 for
   policyengine-uk, 4 for Axiom New Zealand and 9 for Axiom Belgium. For the
   two PolicyEngine engines it is also tested through the real engine: the
   encoded inputs load into an actual Microsimulation and decode back. Both
   engines store amounts as float32, so amounts survive through the engine to
   about seven significant digits. The invertible sets themselves are pinned,
   so a decoder that stops inverting a transform fails a test instead of
   silently shrinking the round trip.
3. **Idempotence and determinism.** `encode(decode(encode(frame)))` equals
   `encode(frame)` on every input the decoded frame determines (inputs built
   from concepts that do not decode cannot be re-encoded), and encoding is
   deterministic and row-aligned.
4. **Conservation.** Allocation to the reference person preserves every
   household amount, and each share pair sums back to its concept. On built
   units, allocation to the reference unit puts each household amount on
   exactly the unit holding the reference person, its per-adult alternative
   spreads it over the household's units, and both preserve it; a sum over
   members preserves the members' total, and a household value is constant
   within its household.
5. **Monotone take-up.** A higher rate never takes a record out of a program.
   Rate 0 takes up nobody and rate 1 takes up everybody. Draws lie on [0, 1),
   are deterministic, do not depend on other records, and differ by program key.
6. **Coverage partition.** Each engine's input surface splits exactly into
   covered, structural and uncovered inputs, whose counts sum to the surface
   size; a mapping may not bind a structural input. A mapped input that the
   engine lacks, or that sits on the wrong entity, is reported and fails the
   engine tests.
7. **Transport split.** `split_for_transport` never keeps a `drop` concept or an
   extension column, never alters a kept column, keeps a valid frame valid, and
   is idempotent.
8. **Engine reality** (engine test jobs). Every mapped PolicyEngine input is a
   pure input on the stated entity, with a dtype its transform can produce.
   Every recode lands in the engine's enum. Every variable a note calls
   formula-owned is formula-owned. The committed coverage report matches the
   installed engine, and each mapping names the engine version it was reviewed
   against, so an engine bump fails until the mapping is reviewed.
9. **Axiom reality** (engine-free). Every Axiom binding exists in the committed
   input surface for its module and engine entity, and its canonical request
   name matches the engine's. That surface was generated by the real engine at
   pinned rulespec and engine commits.
10. **Serialization.** Every mapping, transform, alignment and coverage report
    round-trips through JSON. Malformed input raises `ValueError` and never
    another exception, whatever is corrupted; a missing, unexpected or
    wrongly typed field is named. So do unit rules, state bindings and input
    closures.
11. **Arithmetic reads annual flows, and a product multiplies a usual rate by
    weeks.** A scale, sum, scaled sum, signed part, share or fraction binding
    computes only from concepts whose declared temporal basis is
    `annual_flow`: every concept in its `concepts`. A stock such as
    `liquid_financial_assets` has no weekly value and cannot be added to a
    year's income. The rule also refuses a scale of a usual rate or a
    persistent draw. The household reference person that a binding allocated
    to the reference unit also reads, to place its value, is not an operand,
    and the rule does not check it. The rule is enforced at construction. Any
    such binding that computes from another basis is refused, and the same
    binding with an annual flow in its place validates. In every mapping, an
    edit that feeds a concept that is not an annual flow to one of these
    transforms is refused, though the edit would validate if that concept
    were an annual flow. Two checks are exhaustive rather than sampled.
    Redeclaring any operand of a committed arithmetic binding under another
    basis refuses that binding, while redeclaring its placement pointer
    leaves it valid. Redeclaring anything any other committed binding (other
    than a product) reads, under any basis, leaves that binding valid. Every
    committed mapping validates.

    A product has a rule of its own. It reads exactly two concepts, in either
    order: one usual rate held as a float, and one annual flow counted in weeks
    (unit `weeks`, an int or a float). A usual rate holds over the reference
    year's weeks of activity, so only a number of weeks multiplies it to a
    year's total. The one committed product is policyengine-uk's hours input,
    usual weekly hours times weeks worked. The rule refuses a product of any
    number of concepts but two, and one that reads a concept of any other basis
    (a stock or a persistent draw, for example), two usual rates, two annual
    flows, a usual rate that is not a float, or an annual flow that is not a
    number of weeks, such as a year's income. The rule leaves the usual rate's
    unit unchecked. A refusal of two concepts names only operands at fault. A Hypothesis property
    swaps either operand of the committed product for any other concept and redeclares
    its basis, and, for a numeric quantity that is neither an amount nor a
    pointer, its dtype and unit. In either order, the binding validates exactly
    when this rule says it should. Each way to break the rule is also refused by
    name. Three checks are exhaustive: of all ordered pairs of committed
    concepts, only usual weekly hours and weeks worked multiply; redeclaring
    either operand of the committed product under any other basis refuses it;
    and in policyengine-uk's JSON form, putting any other person concept in
    either operand's place is refused.

    Every annual flow has period `year`. A concept declared an annual flow
    with another period is refused at construction. The tie runs one way:
    other bases take any period, and usual weekly hours, a usual rate, has
    period `year`. Every committed annual flow already had period `year`, so
    the schema digest does not move. The test is exhaustive over every
    committed concept, basis and period.

    Other transforms are outside both rules. The New Zealand binding reads
    the stock through an identity whose group rule sums it over a family's
    members.
12. **Units.** Benefit units partition persons: every person is in exactly
    one unit, every unit has a head and at most one partner, partners share a
    unit and the partner role goes to the head's partner alone, every
    dependent child shares a unit with a co-resident parent (or, with none,
    with the household reference person), and units nest in households,
    whatever unique integer ids the persons carry, negative ones included.
    Units carry no weights; each takes its household's, so the sum of unit
    weights is the sum over households of household weight times
    units in the household. Unit ids are deterministic and independent of
    row order. Group encoding agrees with a row-by-row reference, and its
    unit-composition flags agree with the unit attributes computed
    separately.
13. **Input closure** (engine-free). An Axiom country pack's closure puts
    every root input of every module it binds, as the committed surface
    lists them, in exactly one class (encoded or defaulted), and an input is
    concept-encoded exactly when the mapping binds it.

## Consequences

- No build changes in this step. Builds keep writing policyengine-us and
  policyengine-uk names. Migrating a build means producing a concept frame and
  encoding it through the adapter's mapping, one build at a time.
- The spec engine's `imputation.yaml` `concepts:` block is unrelated. It groups
  predictor columns for imputation, and its names are not concept ids.
- `microcosm.frame.transport` supplies a reader for pinned local donor files
  and the income transformation operators (step 3). The reader's bank
  declares US donor provenance and source-currency amounts; it does not
  declare destination residents. Each household must have exactly one person
  whose boolean `is_household_head` flag is true; this supplies its
  `reference_person_id`. `A_EXPRRP` is not used to select it. On the pinned
  donor, `is_household_head` equals `P_SEQ == 1` on every row and is the US
  engine's own head. It agrees with the Census `A_EXPRRP` reference person in
  all 19,753 households from 2024, including 222 where that person is not
  line 1. The 2022/2023 `A_EXPRRP` values instead come from the build's line-1
  derivation.
- If two people name each other as parents, the reader drops the edge whose
  named parent is younger than the child and keeps the other edge. If their
  ages are equal or the donor has no age column, it drops both edges. A
  present age column must satisfy the existing concept contract: whole,
  nonmissing ages in completed years, from 0 through 130.
  `DonorBank.dropped_parent_cycle_edges` exposes the number of dropped edges.
  Longer cycles and other inconsistent relationships still fail validation.
- A graph selects a donor-decoding profile through CREATE's optional
  `donor_profile` parameter. The value is a canonical JSON document with the
  fields `format` (`microcosm.donor-profile/1`), `profile`, `version`,
  `donor_sha256` and `choices`. `parse_donor_profile` refuses an unknown or
  missing field and any choice outside the closed sets in
  `DONOR_PROFILE_CHOICES`, and a profile has no defaults: the document states
  every choice. The profile `populace-us-cps-asec` version 1 stages
  household `tenure` from `tenure_type`, `H_TENURE` and the SPM units'
  tenure and housing assistance, person `legal_marital_status` from
  `A_MARITL`, and person `enrolled_full_time` from `A_ENRLW` and `A_FTPT`.
  Version 2 stages the same and also person `education_enrollment` from
  `A_HSCOL` and age, with three more closed choices: the level codes 2 and 1
  stage, and the value for persons under 16, whose codes it replaces (an
  assumed universal-schooling band by age, or `not_enrolled`). From age 16,
  code 0 stages `not_enrolled`. A choice maps every person aged 16 or over
  who has its code, so staging one code two ways would need a new choice.
  Its record adds the counts by value, the persons under 16 and the under-16
  codes 1 and 2 the age rule replaced. Version 1's frame and record are
  unchanged. Adding version 2
  edited only the reader's module, so it moved six of the seven refs listed
  below, all but `transport.boundary@1`.
  The reader refuses a document whose `donor_sha256` names other bytes
  before it opens the file. It checks the raw codes, in their own integer or
  float storage, and the SPM joins before decoding. It checks each rent and
  mortgage cost against its own concept's contract, then reconciles the
  costs with the staged tenure, and then validates the whole frame. CREATE's
  receipt records the document's digest, its choices and the staging counts
  under `donor_profile`. A graph that sets no profile reads what it read
  before (the person and household tables and the `_time_period` series)
  and never the `spm_unit` table, and its CREATE frame and receipt keep the
  bytes captured at the commit before this change. No graph selects a
  profile when the parameter lands. The parameter still moves seven kernel
  refs once, because it edits the reader's module and CREATE's module:
  `transport.create@1` and `@2`, `transport.currency@1`,
  `transport.quantile_map@1` and `@2`, `transport.support_bounds@1` and
  `transport.boundary@1`. The node records of these kernels and of every node
  downstream of them re-key. A stored CREATE inventory stops matching,
  because its store key includes CREATE's implementation hash. The battery
  refuses support-bounds evidence that records the old implementation hash
  when that evidence is supplied to it. An ordinary graph run does not
  supply it: the producer's node key includes the new hash, so the executor
  misses its cache and runs the producer again. `gates.battery@1` does not
  move, and no committed digest moves. A choice value the closed sets do not
  offer needs a further edit to the reader's module, which moves every one
  of these refs again except `transport.boundary@1`, whose hash reads
  CREATE's module but not the reader's.
- Version 3 of `populace-us-cps-asec` declares version 1's three choices and
  one more, `zero_rent_in_rented_tenure`. It is built on version 1, not
  version 2, so it stages no education enrollment; a profile that wants
  both takes a later version. `keep_zero` keeps every zero rent and only
  counts it. `draw_from_paying_renters` reads an exact zero `rent` on a
  household staged in a rented tenure, after
  `housing_cost_contradicting_tenure` has run, as missing: the CPS ASEC
  carries no rent amount, so such a zero on a household that answered that
  it rents is a build artefact, not a reported zero. A rent of `-0.0`
  equals `0.0`, as it does under `tenure_wins`, so it counts as a zero and
  the fill fills it; `keep_zero` keeps its sign bit. When the fill changes a
  rent, it writes the column as float64, as `tenure_wins` does when it zeroes
  one. A renter whose SPM unit
  says owner keeps its zero under either value and is counted as excluded,
  because its answers conflict on whether it rents. The pool is every
  rented-tenure household with a positive rent (conflicting renters
  included), one entry per row, unweighted, ordered by amount and then
  structural household id. Each eligible household's draw is
  `k = derive_transport_seed([id], "donor-profile.payer-zero-fill:rent")`
  times `2**53`, an exact integer, and it copies the rent of the pool member
  at `(k * n) >> 53`, where `n` is the pool size. The index is computed on
  Python integers, because `k * n` overflows int64 once `n` passes 1,024 and
  uint64 once it passes 2,048. No arithmetic touches an amount, so a filled
  value is a bitwise copy of a pool member's.

  The draw keys on an identity, so it ignores row order and design weights,
  and adding a zero-rent household changes no other household's value. It
  does not keep support copies of one source household on one value; that
  would need a lineage column, which the key does not read. Adding or
  removing one pool member can re-pair many recipients, and the fill map
  changes, but each filled value stays within one pool rank of its old
  pick: `floor(u * (n + 1))` and `floor(u * (n - 1))` differ from
  `floor(u * n)` by at most one, and amount is the first sort key, so in
  the larger of the two pools the new value lies between the neighbours of
  the old one. After a removal that is the old pool; after an addition it
  is the new pool, so an added amount above the old maximum, or below the
  old minimum, can be drawn.

  CREATE's receipt carries a `payer_zeros` block under `donor_profile`, only
  under version 3, with one entry per reconciled cost: the households and
  weight in its paying tenures, their zeros by tenure, the excluded
  renters, the pool, what the fill changed and the donors it used, the
  totals after, the draw rule and `fill_map_sha256`. That digest is the
  SHA-256 of the UTF-8 bytes of
  `json.dumps(["microcosm.donor-profile.payer-zero-fill-map/1", pairs],
  separators=(",", ":"))`, where `pairs` is the list of
  `[recipient id, donor id]` integer pairs sorted by recipient id; it is
  `null` when nothing was filled. The `draw` rule is `null` unless the
  choice is `draw_from_paying_renters`, so a `keep_zero` or `not_offered`
  entry names no draw it did not make. Every value is a count, a sum or a
  digest, so the receipt stays aggregate, and anyone holding the donor,
  the document and this code can recompute the map and check it against
  the digest. Mortgage interest and principal are `not_offered`: counted,
  never filled. Under the fill, the reader refuses when the donor has no
  rent column, when eligible zeros meet an empty pool, and when eligible
  zeros exceed four per pool member, each time naming the counts. A
  document that pairs the fill with `housing_cost_contradicting_tenure:
  refuse` refuses on any contradiction before the fill runs. Final
  validation still runs on the filled frame.

  The fill is a bridge for one donor. The document names that donor's
  SHA-256, so a new donor needs a new document and a fresh choice. A
  country retires the fill by moving to a donor whose build gives its
  renters a rent, selecting `keep_zero`, and reading any residual renter
  zeros in the receipt.

  Versions 1 and 2 keep their frames and records byte for byte, and the
  no-profile path is unchanged; the profiled baseline under
  `packages/microcosm-build/tests/fixtures/transport_create_profiled_baseline/`
  pins both versions under both CREATE versions. Their one visible change is refusal text: the
  unknown-profile refusal lists every declared (name, version) pair, so it
  now names version 3, and a version 3 document carrying version 1 or 2
  choices refuses for its choice fields, not as an unknown version.

  Adding version 3 edited only the reader's module. A kernel's hash moves
  when its hash list names any object whose defining module is the reader's
  module: the module itself, its dotted name, or a function or class
  defined in it. `source_hash` finds each object's defining module with
  `inspect.getmodule` and follows no imports. The map below covers every
  `source_hash(` call in `packages/microcosm-frame/src`,
  `microcosm/build/transport`, `microcosm/build/us_runtime` and `tools`
  (none in `tools`), with the dynamic lists resolved: `self._modules` in
  the column kernels, `INCOME_EVIDENCE_KERNEL_MODULES`, `_COMPILE_MODULES`,
  `_MATRIX_MODULES`, the adapter classes and the engine types. Five sites
  name the reader's module, and they move six refs: `transport.create@1`
  and `@2`, `transport.currency@1`, `transport.quantile_map@1` and `@2`,
  and `transport.support_bounds@1`. `transport.boundary@1` does not move.
  Outside those folders, the transport registry imports two kernel modules,
  `build/graph_atomic_geography.py` and `calibrate/ordered_kernels.py`, and
  neither hash list names the reader's module. New Zealand's and Belgium's
  graphs use kernels only from that registry. Of the six, New Zealand's graph runs `create@1`,
  `quantile_map@1`, `quantile_map@2` and `support_bounds@1`, and Belgium's
  runs `create@2` and `support_bounds@1`; their nodes and descendants
  re-key, and no committed digest moves. Call sites below are under
  `packages/microcosm-frame/src/microcosm/` (`frame/`) and
  `packages/microcosm-build/src/microcosm/build/` (`transport/`,
  `us_runtime/`).

  | # | Call site | Kernel refs | Names the reader's module or an object defined in it |
  |---|---|---|---|
  | 1 | `frame/kernels.py`:124 | the simulate kernel | no |
  | 2 | `frame/rules_kernels.py`:135 | rules kernels | no |
  | 3 | `frame/rules_kernels.py`:253 | rules kernels | no |
  | 4 | `transport/column_kernels.py`:332 | column kernels, through `*self._modules` | no |
  | 5 | `transport/column_kernels.py`:790 | `takeup.assign@1` | no |
  | 6 | `transport/evidence_contract.py`:264 | evidence kernels, by module name | **yes**, for `transport.support_bounds@1` only (`"microcosm.frame.transport"` at :210) |
  | 7 | `transport/gate_kernels.py`:790 | `gates.battery@1` | no |
  | 8 | `transport/geography_kernels.py`:281 | geography kernels | no |
  | 9 | `transport/income_evidence_kernels.py`:255 | income evidence kernels, through `INCOME_EVIDENCE_KERNEL_MODULES` | no |
  | 10 | `transport/measure_kernels.py`:289 | `measure.combine@1` | no |
  | 11 | `transport/money_kernels.py`:187 | money kernels | no |
  | 12 | `transport/money_kernels.py`:421 | money kernels | no |
  | 13 | `transport/money_kernels.py`:517 | money kernels | no |
  | 14 | `transport/person_location_kernels.py`:102 | person location | no |
  | 15 | `transport/population_kernels.py`:182 | `transport.create@1`, and `@2` by inheritance | **yes**, the module at :187 |
  | 16 | `transport/population_kernels.py`:413 | `transport.boundary@1` | no: `type(self)`, `_whole_rows`, `graph_inputs` |
  | 17 | `transport/population_kernels.py`:446 | `transport.currency@1` | **yes**, the module at :451 |
  | 18 | `transport/population_kernels.py`:577 | `transport.quantile_map@1` | **yes**, the module at :584 |
  | 19 | `transport/quantile_kernels.py`:122 | `transport.quantile_map@2` | **yes**, the module at :128 |
  | 20 | `transport/reporting_kernels.py`:184 | reporting | no |
  | 21 | `transport/takeup_kernels.py`:623 | take-up kernels, through `_COMPILE_MODULES` and `_MATRIX_MODULES` | no |
  | 22 | `transport/takeup_kernels.py`:884 | take-up kernels | no |
  | 23 | `transport/takeup_kernels.py`:1010 | take-up kernels | no |
  | 24 | `transport/target_kernels.py`:611 | target kernels, through `_COMPILE_MODULES` (`TRANSPORT_COMPILE_MODULE_NAMES`) and `_MATRIX_MODULES` | no |
  | 25 | `transport/target_kernels.py`:932 | target kernels | no |
  | 26 | `transport/target_kernels.py`:977 | target kernels | no |
  | 27 | `transport/target_kernels.py`:1093 | target kernels | no |
  | 28 | `transport/terminal_kernels.py`:215 | terminal kernels | no |
  | 29 | `transport/terminal_kernels.py`:568 | terminal kernels | no |
  | 30 | `transport/terminal_kernels.py`:661 | terminal kernels | no |
  | 31 | `transport/terminal_kernels.py`:717 | terminal kernels | no |
  | 32 | `us_runtime/graph_kernels.py`:272 | US kernels | no |
  | 33 | `us_runtime/graph_kernels.py`:323 | US kernels | no |
  | 34 | `us_runtime/graph_kernels.py`:343 | US kernels | no |
  | 35 | `us_runtime/graph_kernels.py`:402 | US kernels | no |
  | 36 | `us_runtime/graph_kernels.py`:441 | US kernels | no |
- Version 4 of `populace-us-cps-asec` declares version 2's six choices and one
  more, `weeks_looking_not_asked`. It is built on version 2, not version 3, so
  it has no rent fill; a profile that wants both takes a later version. It
  stages what version 2 stages, and two more person concepts:

  - `weeks_looking_for_work` from raw `LKWEEKS`: whole weeks, 0 to 52. The
    survey asks this only of people who worked part of the year. So a staged
    zero means "none, or not asked".
  - `labour_force_status` from raw `PEMLR`, the status at the interview:
    1 and 2 `employed`, 3 and 4 `unemployed`, 5 `retired`, 6 `disabled`,
    7 `other_inactive`, 0 `not_classified`.

  `LKWEEKS` -1 is the "not asked" code. But a donor can hold 0 for people who
  were not asked, and the real donor does: its `LKWEEKS` runs from 0 to 51 and
  never holds -1. The column then cannot tell "looked for no weeks" from "was
  not asked". So the choice covers 0 as well as -1:

  - `read_zero` stages both as 0. A country that picks it accepts that 0 means
    "none, or not asked".
  - `refuse` refuses a donor that has any -1 or any 0. The message says why and
    gives the counts of each by source year. So `refuse` refuses the real donor.

  Under either value the reader refuses a blank, any other negative, a value
  over 52, a fraction, and a `PEMLR` code outside 0 to 7.

  Versions 4 and 5 both write two job-search entries under `donor_profile`
  in CREATE's receipt, by source year. `weeks_looking_for_work` counts the raw
  codes -1, 0 and above 0 separately, and the persons with positive weeks and
  zero usual hours. `labour_force_status` counts each status. The usual hours
  are raw `HRSWK`, which feeds two counts and never refuses a donor. One is
  that count of zero usual hours. The other is
  `unusable_usual_hours_by_source_year`: persons whose `HRSWK` is blank or not
  a whole number from 0 to 99. They are left out of the first. Without the
  column both counts read `not_measured`.

  Neither new concept uses a US benefit column or `weeks_unemployed`. Both come
  from the raw survey columns. The US build predicts `weeks_unemployed` on part
  of the donor from US unemployment compensation. For the same reason the US
  mapping lists `weeks_looking_for_work` as unmapped, so `decode` cannot fill
  it from `weeks_unemployed`.

  A mapping's product multiplies usual hours by weeks. It now refuses
  `weeks_looking_for_work`, because nobody works their usual hours in weeks
  they spent looking for work.

  A donor must carry `LKWEEKS` and `PEMLR`, or version 4 refuses it.
  Older US builds do not carry `PEMLR`.

  Versions 1 to 3 keep their frames and records byte for byte. New Zealand's
  CREATE, under its own packaged parameters on a synthetic donor, is frozen in
  `packages/microcosm-build/tests/fixtures/transport_create_nz_baseline/`.
  Refusal text changes in one place: the unknown-profile refusal now lists
  version 4. No graph selects version 4.

  This change edits the reader's module, the concept schema and the mappings,
  so more moves than when version 3 landed. The schema goes to version 4 and
  its digest changes. Both transport graphs carry the new digest as CREATE's
  `concept_schema_sha256`. So CREATE and every node after it re-key, and a
  stored CREATE inventory stops matching. The implementation hashes of 18
  shared kernels move: `transport.create@1` and `@2`,
  `transport.currency@1`, `transport.quantile_map@1`, `@2` and `@3`,
  `transport.support_bounds@1`, `transport.native_band_report@1`,
  `transport.scenario_override@1`, `transport.unit_attributes@1`,
  `concepts.encode@1`, `concepts.encode_groups@1`, `money.normalize@1`,
  `takeup.assign@1`, `takeup.assign_ordered@1`, `targets.problem@1`,
  `gates.battery@1` and `transport.input_closure@1`. No US or UK kernel
  hashes an edited module.
- Version 5 of `populace-us-cps-asec` declares version 4's seven choices and no
  other. It stages what version 4 stages, and two more person concepts from raw
  `SS_VAL`, `RESNSS1` and `RESNSS2`. They help a country whose state pensions
  aren't a mapped US amount to choose and order the people who have one:

  - `us_pension_record`: why the person received US Social Security. The first
    that either reason gives: 1 `retirement`; 3 and 5 `survivor`; 4, 6 and 7
    `dependent`; 8 `no_reason`. Code 2, disability, is skipped, so a person with
    only that code is `none`, like a person without a reason.
  - `us_pension_rank`: the weighted mid-rank of `SS_VAL` within source year, sex
    and five-year age band, among `retirement`, `survivor` and `no_reason`
    records of people aged 60 or over. 85 and over is one band. Everyone else
    has 0. Equal amounts share a rank. The weights are the donor's design
    weights, read before CREATE scales them or spreads them evenly over source
    households.

  Both concepts have the new transport rule `rank_only`. Transport keeps the
  column, the concept can't hold money, and no rules input may be bound to it. A
  concept mapping refuses such a binding, and so do a state binding, a knob that
  puts one state column in another's place, and a closure that lists such a
  column as a knob's value. All four engine mappings list both concepts as
  unmapped, with a reason.

  A counterfactual's override or mask, an output coefficient or a relation
  could also bring a rank to a rule, a target or a gate. Composition checks
  every mention of either concept in the spec and composed graph, including
  JSON text. It reports the path of each mention outside the following uses.

  - CREATE declares the two outputs.
  - The country's own nodes may slice the columns for group expressions
    (`transport.group_columns@1`) and ordered predicates and their input
    domains (`takeup.assign_ordered@1`). A quantile map may read and rewrite
    the rank. Belgium's `pensions.boundary@1` reads the record in `record`.
  - The concept mapping lists both under `unmapped`. Composition may list
    them as sources in the support roster.

  Composition also follows the rank through group expressions. Each output
  whose expression reads the rank or a copy is itself a rank column, even a
  boolean flag. Composition checks slices and resolved parameters against the
  writer in the reader's population. It names the reader, column and writer
  when it refuses a copy. The country's own group expressions, ordered
  choices and `transport.quantile_map@1`, `@2` and `@3` may read copies.
  The one other reader is Belgium's amount boundary, which reads the flag
  `pension_order_is_us` in `order_is_us`. An extension cannot read the rank
  or its copies.

  An ordered choice writes the class it reads, for people it doesn't choose
  too. So its class is a copy if the class column is one. Its flag and its
  draw carry no rank. Belgium's map rewrites `pension_standin_order` with euros,
  so the amount boundary can read those euros. A branch without the map
  still sees a rank under that name. Composition deliberately leaves copies
  of `us_pension_record` to the country builder because a rule may read a
  flag for having a pension by record. The check cannot see names constructed
  inside kernel code or values in runtime sources and artifacts.

  No producer gives evidence for a rank-only column yet. So the support roster
  classes both concepts `uncovered` and never `copied`, and a column derived from
  one fails the support gate.
  The roster and the gate still refuse every declaration of the evidence class
  `rank_only`.

  The reader refuses a blank, a negative amount and a reason outside 0 to 8. It
  also refuses a reason without an amount, and an amount without a reason. It
  checks everybody, at any age. A group to be ranked that has no weight at all
  refuses. Copies of one source person, by source year, household and person,
  must agree on sex and on age band if their record is ranked, and must get one
  record and one rank. One donor person whose copies differ refuses the whole
  donor. The US build's four split columns (`social_security_retirement` and the
  others) are taken out before the US mapping decodes the donor. So under version
  5 `public_pension_income` isn't in the donor tables, and CREATE's receipt
  doesn't list it as dropped.

  CREATE's receipt gains two entries under `donor_profile`, only under version 5.
  `us_pension_record` counts each value by source year. `us_pension_rank` gives
  the first age, the ranked persons by source year, the number of groups and the
  size of the smallest. No amount reaches a column, a message or the receipt.

  A donor must carry the three raw columns, `is_female`, `source_year`,
  `source_household_id` and `source_person_id`, or version 5 refuses it.

  Versions 1 to 4 keep their frames and records byte for byte. The unknown-profile
  refusal now lists version 5. No graph selects version 5. A test compares New
  Zealand's two quantile maps, on a made-up frame, with a capture from the base
  commit. `test_support/microcosm_build/transport_nz_maps_baseline.py` writes the
  values and their provenance file together, and refuses to run where version 5
  exists. The test fails without both files.

  The schema goes to version 5 and its digest changes, so both transport graphs
  carry a new `concept_schema_sha256`, and CREATE and every node after it re-key.
  The implementation hashes of 19 shared kernels move. The 18 listed for
  version 4 hash the reader, schema, mapping, closure or US mapping modules.
  `takeup.draw@1` also hashes the schema module. No US or UK kernel hashes
  one of the five. Other US digests move, including the primary-QRF worker's
  import digest, the environment code digest and the worker identity that
  contain it, the frame sources that the static aging build records, and
  `builder_code_identity`, which hashes every source and JSON file of all
  packages. So a US support build can't resume across this change. No kernel
  hashes `transport/compose.py`.
- The consuming builder supplies the destination frame declaration after
  transport. New Zealand's group bindings now execute on benefit units built
  from the concept pointers. Belgium's 39 `person_role` bindings on `Child`
  need no units: `encode` runs them on the person table
  (`ConceptMapping.is_executable`). Belgium's 11 other group bindings (of
  its 109 module bindings), and the take-up and housing bindings on US and UK
  group entities, still wait for a step that builds those engines' units from
  the pointers, so they stay deferred. Transport also still needs a country
  pack with geography, targets and an engine adapter. The schema was the one
  piece that belongs in the core from the start.
- Open questions this does not settle: whether take-up propensities persist or
  are chosen at simulation time (#360), and how the Belgian population-input
  boundary treats `takes_up_*` names (#824). The Axiom concept-coverage
  diagnostic in draft #822 overlaps the coverage reports here and can build on
  them.
