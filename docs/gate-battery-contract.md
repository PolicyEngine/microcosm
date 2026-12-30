# The gate-battery contract

How a country runs the country-agnostic gate battery
(`microcosm.build.gate_battery`): what it declares, what its build
supplies, and what comes back. The audience is anyone adding or
maintaining a country's release gates. After reading this document alone,
you should be able to list every input a country needs — that list is the
[onboarding checklist](#the-onboarding-checklist-every-input-a-country-supplies)
at the end.

The battery exists so that gate *policy* is data and gate *execution* is
shared. Countries differ in which gates they select, at which build
stages, with which thresholds, against which references — never in how
gates are batched, reported, or enforced. Three disciplines carry that
split:

- **Batched within a phase, fail-closed at the phase boundary.** Every
  gate bound to a phase evaluates — a raising evaluator becomes a failed
  result, never a crash that masks the remaining gates — and the build
  decides at the boundary, not per gate. A build that gates stage by stage
  decides at the stage, by the same rule (see
  [outcomes and blocking](#outcomes-and-blocking)).
- **Write-then-block.** The full report, including the block itself, is on
  disk before `enforce` raises. A blocked build always leaves evidence.
- **Every declared gate has exactly one outcome.** Nothing is omitted:
  evidence that does not exist is a named gap (`evidence_absent`), a
  reviewed non-selection is a receipt (`not_applicable`), and entries a
  block left behind are `unreached`. Silence is not in the vocabulary.

## Declaring checks: `checks.json`

A country's gate policy is one JSON resource, `<cc>/checks.json`, inside
its spec-only country package. It must be listed in
`<cc>/country_package.json` `resources` — `load_country_spec` refuses
undeclared files on disk and missing declared ones — and it is parsed and
validated by canonical filename into `CountrySpec.gates`. A tool that needs
only its gate policy reads it with `load_gates_manifest("<cc>")`, which
parses and validates `checks.json` alone, with no bundle load or file-closure
check, and returns the manifest `load_country_spec("<cc>").gates` returns.

The header:

| key | meaning |
| --- | --- |
| `country` | Must equal the package directory name. |
| `version` | Integer ≥ 1; the country's own manifest revision counter. |
| `policy` | Prose stating the selection's intent — why these gates, and what is deliberately not selected. |
| `stages` | The country's stages, first to last: a list of objects, each holding `name` and, optionally, `group`, which is `build` (when left out) or `promotion`. A name is `part.step`, two lowercase snake_case words (`national.preflight`, `build.end`), and names are unique. The part names what runs the stage's entries (a build tool, or a step of a build graph); the step names the point in that part where they run. Order is country data, never a global constant; `unreached` is only computable because the report knows this order. A stage may hold no entries. |

Each entry in `checks`:

| key | meaning |
| --- | --- |
| `id` | Unique, country-flavored (`uk_weight_ratio`). One gate function may be selected more than once under different ids and parameters. |
| `check` | The check's name, unique across countries: `us_<name>` for a US check, `uk_<name>` for a UK check (`uk_stage_<check>` for a stage receipt check), and the plain shared name (`weight_ratio`, `tail_concentration`, ...) for a check Belgium, New Zealand, Armenia and Canada share. Each name has exactly one binding, which `microcosm.build.check_registry.check_bindings("<cc>")` returns. The name alone says what runs: no entry has a `check` parameter that chooses a function. The executor fails a check closed if the evaluated result's name disagrees with this — one check cannot impersonate another. |
| `stage` | One of the manifest's declared `stages`. |
| `criticality` | `release_blocking` or `diagnostic`. At least one entry must be release-blocking — a country whose every gate is diagnostic has no release contract. |
| `parameters` | Declarative gate inputs: tolerances, surfaces, exclusion registers, reference pins. Pure data, recursively frozen at load (mappings become read-only proxies, lists become tuples). Thresholds live *here*, covered by the policy hash — never in runner code. |
| `not_applicable` | Reviewed reason this gate deliberately does not run for this country. Mutually exclusive with a non-empty `parameters`; the entry appears in every report as `not_applicable` and never evaluates. |
| `applies_when` | `{"condition": "<name>", "otherwise": "<reason>"}`: the entry applies only on a run whose named condition is true. On a run where it is false, the entry is `not_applicable` with the `otherwise` reason and never evaluates. Names are lowercase snake case. Mutually exclusive with `not_applicable`; it combines with `parameters` and `evidence_absent_blocks`, which hold on a run where the entry applies (see [run conditions and waivers](#run-conditions-and-waivers)). |
| `evidence_absent_blocks` | `true` makes an `evidence_absent` outcome block every posture, not only release candidates (see [outcomes and blocking](#outcomes-and-blocking)). Mutually exclusive with `not_applicable`. |
| `waivable` | `true` lets a build waive the entry: a failure its gate measured is recorded and does not block (see [run conditions and waivers](#run-conditions-and-waivers)). Mutually exclusive with `not_applicable`. |
| `population_fact_check` | `true` marks a gate that checks the frame against published population statistics. A synthetic smoke build records its failure without blocking on it; every other posture blocks. |
| `size_dependent` | `{"classification": "size_dependent" or "unclear", "reason": "<reason>"}`: the gate's result can change with the number of households a build holds (`size_dependent`), or may, because the build does not record the full-size value that decides it (`unclear`). On a reduced build, a failure the gate measured is recorded with this class and reason and does not block (see [outcomes and blocking](#outcomes-and-blocking)). Every measured failure of the entry is let through, so a check of which only some failures depend on size is declared as separate entries. Mutually exclusive with `not_applicable`. |
| `notes` | Free-text rationale and provenance. |

Entry validation is closed-world: an unknown key is refused, not ignored,
because a silently dropped key (a typo'd `parameters`) would run the gate
on defaults while the declared intent vanished from the policy hash — an
unattested threshold. A file in the earlier `gates.json` form is refused:
its header has `phases` and `gates` in place of `stages` and `checks`, and
an entry's `phase` and `gate` are unknown keys.

The loaded manifest keeps its Python names. `GatesManifest.phases` holds
the stage names in declared order and `GatesManifest.gates` the entries;
an entry's `GateSelectionSpec.phase` holds its stage and `.gate` its gate
function. The runner's API and its reports call a stage a phase too
(`run_phase`, `blocked_at_phase`, `phases_evaluated`, each outcome's
`phase`), and the value is always the stage's full name.

**Parts.** `GatesManifest.parts` lists the parts the stages name, in the
order they first appear. A build tool or graph node that evaluates one part
runs `part_manifest(gates, part)` (`microcosm.build.gate_battery`): the
part's stages in declared order and the entries naming them in file order,
with `; part <part>` added to `policy`, so each part has its own
`gates_manifest_sha256`, `policy_sha256` and `spec_fingerprint` to pin. No
code holds a table of a part's entry ids; the file records them. An entry
belongs to one part, so a check two parts both run is declared once in
each, under two ids.

**Promotion parts.** A stage with `"group": "promotion"` holds entries
that decide whether a finished build may become its release's current
build, not whether the build itself passes. Every stage of a part is in
the same group, so promotion entries form parts of their own
(`national_promotion`, `local_promotion` in both check files) and a build
tool's check run, which records each stage it never reached as missing
evidence, never holds them. `GatesManifest.promotion_phases` lists those
stages, and the manifest digests include that list only when a file has a
promotion stage, so a file without one keeps its digests. No build tool
runs a promotion part: the build verification command,
`microcosm-verify-release-build` ([build-verification.md](build-verification.md)),
runs the release's promotion part after the build and records it in the
build's `check_results.json`. Each promotion part first runs
`<part>.provenance`: `<country>_<scope>_build_commit_on_main` fails when the
build's commit is not in `origin/main`'s history, and, in
`national_promotion`, `<country>_national_reference_is_current_build` fails
when the build's certification compared it with a build named by
`--reference-build`. Then `<part>.current_build` compares the build with
the release's current build: `us_current_build_comparison` and
`uk_current_build_comparison` both call
`microcosm.build.current_build_comparison.current_build_comparison`, which
reads both builds' stored per-target rows through the release's reader
and passes when the build's total loss on the release's declared targets
is at most `1 + tolerance` times the current build's (`tolerance` 0.02 in
each check file). `strictly_lower` and `same_target_rows` make it require a
strictly lower loss on the same target rows, as the US exact-k entry
`us_national_exact_k_frozen_register_fit` does with `tolerance` 0. A pair
of builds with no comparable target row has no evidence, and the entries
declare `evidence_absent_blocks`, so that blocks.

The same rule holds one level down, inside `parameters`. Every binding
declares its parameter vocabulary (`parameter_keys` — the set of keys it
can route into the gate), and `validate_gate_parameters` checks every
declared entry against it when the battery is armed, before any gate
runs. A key outside the vocabulary is refused with the entry named: left
alone it would sit inside `policy_sha256` while governing nothing. A
binding that declares no vocabulary accepts no parameters.

Reviewed registers appear in `parameters` in one of two forms, by one
rule: a register that an existing runtime loader owns — with its own
schema, validation, and rot mechanics — is a separate package resource
named by a `*_resource` parameter; a plain reviewed list or mapping with
no loader of its own lives inline, where editing it moves the policy
hash directly.

Country packages are spec-only. The package tests reject any JSON key
that looks executable (tokens like `function`, `module`, `handler`, at
any nesting depth including inside `parameters`) and any string value
shaped like a dotted entry point. Name parameters accordingly.

Three digests pin the declaration, all carried in every report:

- `policy_sha256` — over each entry's `id`, gate function and stage (under
  the payload keys `gate` and `phase`), `criticality`,
  `parameters` and `not_applicable`, with `applies_when` and
  `size_dependent` when declared and `evidence_absent_blocks` and `waivable`
  when true, sorted by id. **Excludes `notes`**: editing rationale does not
  move gate policy. An entry that declares none of the four keeps the digest
  it had before they existed.
- `gates_manifest_sha256` — over the full manifest including `notes` and
  the stage order.
- `spec_fingerprint` — the composition fingerprint of `checks.json` only.
  Adding or editing a gate entry moves this value; unrelated country-package
  resources do not. Anything pinning it must be regenerated in the same
  change.

`population_fact_check` is in neither digest. It changes only the synthetic
smoke posture, which can never be a release candidate.

`size_dependent` is in all three digests when declared, and in the manifest
a graph gate node carries as a parameter, as `waivable` is. It decides which
failures stop a reduced build, whose report may be checked and kept, so the
declaration that decided the result is attested with it. A manifest in which
no entry declares it keeps every digest.

## Supplying evidence: `EvidenceContext` and bindings

Gates read evidence through an `EvidenceContext`, built by the country's
build tool at each phase boundary:

- `frame` — the phase's `microcosm.frame.Frame` carrier, when the phase
  has one. Preflight-style phases may run frameless.
- `artifacts` — named runtime evidence the build supplies: objects not
  derivable from the frame. A gate whose declared artifact keys are
  absent resolves to `evidence_absent` with the missing keys named —
  before evaluation, never as a crash or a pass.
- `spec` — the loaded country spec; reserved for bindings that derive
  surfaces from declared manifests.

A **binding** connects an allowlisted gate name to evidence extraction
and evaluation: it declares `required_artifacts` and `requires_frame`
(both may depend on the entry's parameters), runs the gate, and
optionally produces an evidence payload whose canonical sha256 lands in
the report (`evidence_sha256` per entry). Unattestable evidence fails the
entry closed: a pass becomes a failure, and a failure keeps its own
failures and details and records `evidence_error` beside them. Every
runner call takes its bindings as a required argument, `registry=`, and
every caller gets them from the one check registry:
`microcosm.build.check_registry.check_bindings(country, *, checks=None,
tool=None)`, which returns a new read-only mapping from check name to
binding for `us`, `uk` or one of the countries that share their checks
(`nz`, `be`, `am`, `ca`; `shared_check_bindings()` returns the same 18).
`all_check_bindings()` merges all three and refuses a name bound twice. A
declared check with no binding in the mapping a run is given is a named
`evidence_absent` gap — an incomplete mapping cannot manufacture a pass.

Two binding classes are shared. `FunctionBinding` routes declared parameters
into a pure gate function's keyword arguments. `EvaluatorBinding` hands a
country evaluator the whole `(context, parameters)` pair, may choose its
artifacts and its need for a frame from the parameters, and re-mints a gate
written before the battery: the executor fails any result whose name differs
from the declared check, so `legacy_names` names the other names the
evaluator may return, and such a result is re-minted under the declared name.
The UK's `UKGateBinding` is an alias of it. A binding reads the packaged
registers its declared `*_resource` parameters name with
`country_resource("<cc>", name)`.

Canonical artifact keys:

| key | supplied by | consumed by |
| --- | --- | --- |
| `fit_weight_records` | any build with production fits | `weights_audit`, `us_weights_audit`, `uk_weights_audit` (the UK check fails the audit when the record set is empty — a fit stage that emitted nothing is not vacuously passing) |
| `candidate_input_mass_totals`, `reference_input_mass_totals` | data-only builds | `input_mass_parity` (shared binding) |
| `tail_concentration_values`, `tail_concentration_weights` | data-only builds | `tail_concentration` (shared binding) |
| `coverage_engine`, `coverage_manifest` (optional override) | the UK national build | `uk_release_input_coverage_manifest_current` in the preflight (the engine only) and `uk_release_input_coverage` in the terminal phase |
| `build_stage_names` | the UK national build preflight | `uk_source_coverage` |
| `parity_evidence` | the UK national build and the UK local-area (dense) build | `uk_export_surface`, `uk_target_surface`, `uk_target_fit`, `uk_named_target_fit` (UK binding; the named targets' rows, with no reviewed exclusion, microcosm#1876) |
| `reference_surface` | the UK release cut (`--reference-surface`), and the dense build when given one | `uk_export_surface` (the reference's exported columns), `uk_release_input_coverage` (the inputs it carries), microcosm#1095 |
| `input_mass_reference` | the UK release cut and the dense build: the current build's totals and carriers, from the cut's reference step | `uk_input_mass_parity` (UK override) |
| `reviewed_input_mass_exclusions` (optional override) | the UK national build | `uk_input_mass_parity` (UK override) |
| `uk_area_support_summary`, `exclusions_evaluated_on` | the UK local rowwise build | `uk_area_support` (UK binding; reviewed exclusions state the area's figures beside the floors it misses, and stale entries fail; they are gate-only and defer none of the area's cells, microcosm#1301) |
| `local_target_diagnostics`, `exclusions_evaluated_on` | the UK local rowwise build | `uk_per_family_fit` (the diagnostics only); `uk_target_fit` on `surface: local_candidate` (UK binding; the local cells stand on `local_target_fit_reviewed_exclusions.json`, keyed `family/area_code/metric`, which lifts the fence only and is evaluated on the build's review date, microcosm#1301) |
| `cgt_projection` | the UK calibration seam: read from the installed engine's growth path and exempt amounts, or stated from the manifest pins when no engine is installed (the receipt's `projection_engine` names the source, and the release certifier refuses a seam part whose fence read the pins) | `uk_cgt_projection_entrants` (UK binding; the count is a cumulative stock by year, the bound is the vendored HMRC thin-band taxpayer count as a plausibility ceiling, and the growth path and exempt amount are pinned in the manifest and drift-checked, microcosm#970) |

The UK bindings
(`microcosm.build.uk_runtime.battery_bindings.UK_CHECK_BINDINGS`, handed to
a run by `check_bindings("uk")`) are the reference implementation of a
country's bindings. They adapt the
`Frame` onto the evidence surface the UK gate modules read, construct
reviewed policy objects from the frozen declared parameters, hold
runtime-supplied references to the spec-declared pins, declare the
parameter vocabulary each evaluator can route (so a stray key is refused
at arm time, not discovered mid-battery), and re-mint the
UK-flavored result names of the legacy evaluators onto the shared
vocabulary. Every verdict
is computed by the existing UK gate functions — a binding adapts
evidence; it never re-implements a comparison. The differential test
(`packages/microcosm-build/tests/engine_free/uk/test_uk_battery_bindings.py`)
holds the battery's verdicts equal to the incumbent UK battery's, failure
line for failure line, over identical evidence.

## Outcomes and blocking

Five statuses, one per declared entry per report:

| status | meaning |
| --- | --- |
| `passed` | Evaluated, passed. |
| `failed` | Evaluated and failed — including evaluator crashes, wrong-name results, and unattestable evidence, all failed closed. |
| `evidence_absent` | Declared, but a required artifact, frame, or binding was missing; the gap is named. |
| `not_applicable` | Declared with a reviewed reason not to run, or an `applies_when` entry whose condition is false on this run. Reported even if its phase never ran. |
| `unreached` | Its phase never ran because an earlier phase blocked, or, in a phase evaluated stage by stage, an earlier stage of the same phase blocked before this entry's stage ran. Its reason then names the entry that blocked, and `blocked_at_phase` is that phase. An entry whose stage ran, in the run itself or in another process whose outcomes the run carries, is never `unreached`. |

`passed` and `not_applicable` are the only shippable statuses, with one
exception: a `failed` entry the run waives ships when its gate measured the
failure (see [run conditions and waivers](#run-conditions-and-waivers)).

Blocking is a two-axis decision at each phase boundary:

- Only `release_blocking` entries can block; `diagnostic` entries never
  do.
- `failed` always blocks. By default, `evidence_absent` blocks **release
  candidates only**: a dev build without, say, an incumbent parity snapshot
  gets an honest non-shippable report instead of a crash, while a release
  build cannot excuse missing evidence. Entries may opt into
  `evidence_absent_blocks: true` when absence is itself a failed audit in
  every posture; the `uk_weights_audit` entry does this. The
  `uk_input_mass_parity` entry deliberately does not: missing licensed
  reference totals record `evidence_absent`, and that gap blocks release
  candidates through the normal posture rule.
- A synthetic smoke build (`synthetic_smoke=True`) runs on a fixture, not
  the population. It can never be a release candidate, its report and
  attestation say so, and a failed entry declaring `population_fact_check`
  does not block it.
- A waived entry (the run's `waivers`) does not block on a failure its
  gate measured. A failure the battery failed closed still blocks: the
  evaluator raised, returned no `GateResult` or one under another name, or
  the gate's evidence could not be attested, whether it passed or failed.
  A waiver never excuses absent evidence.
- A reduced build holds fewer households than a full build: a sample
  fraction of them, a cap on them, or both
  (`GateBatteryRun(reduced_build=ReducedBuild(sample_fraction=0.05))`; the
  fraction is above 0 and at most 1, the cap 1 or more). The tool that
  states the cap decides what it applies to: the US base's cap applies to
  each raw ASEC source. It can never be a
  release candidate. On it, a failed entry declaring `size_dependent` does
  not block when its gate measured the failure, whatever its result's
  details say: every measured failure of the entry is let through. A
  failure the battery failed closed, absent evidence and every other
  entry's failure block as on a full-size run. The report and its
  attestation carry `reduced_build` (`{"sample_fraction": ...,
  "household_cap": ...}`, both keys always present), and the row of each
  failed entry the reduction lets through, whatever its criticality and
  whether the run waives it, carries `reduced_build_record`: the class and
  reason the entry declares. The outcome digest covers the records. A report
  of a run that is not reduced carries neither key, and the schema versions
  stay 5 and 7. The run passes its reduction to `blocking_outcomes`
  (`reduced_build`), `enforce` and `record_phase`, and
  `assemble_phase_report` takes the same `reduced_build`.

The battery run (`GateBatteryRun`) executes phases in declared order:
`run_phase` evaluates the batch and persists the full report atomically
*before* returning; `enforce` then either raises
`GateBatteryBlockedError` (`BLOCKS_ARTIFACT` — publications: nothing is
written downstream of a block) or returns the verdict while the artifact
is written and marked (`MARKS_ARTIFACT` — intermediates: an artifact with
a failed gate can be worth keeping; it just is not ready). Once a phase
blocks, later phases refuse to run and their entries stay `unreached` —
which is the truth — except an entry the run had already evaluated at its
stage, which keeps that outcome (below).

A phase evaluated somewhere else is recorded, not re-run.
`gate_phase_report_payload` turns a phase report into plain data bound to the
manifest digest, `gate_phase_report_from_payload` checks it against the
current manifest, and `record_phase` persists it through the same
write-then-block boundary as `run_phase` without running an evaluator. The UK
graph replays its stored phase reports this way, and the transport graph's
`gates.battery@1` kernel (`microcosm.build.transport.gate_kernels`) runs one
stage of any country's `checks.json` (its `phase` parameter holds the stage
name, such as `build.end`) as a graph gate node, whose report artifact
carries that payload.

A build may also evaluate a phase's gates where each one's evidence appears
instead of in one batch at the boundary, which keeps it failing fast and gives
each gate its own stage's evidence. The run's `evaluate_entries` resolves
named entries exactly as the batch would, once each and with the run's
registry (the module-level `evaluate_entries` takes the registry explicitly
and has no default), `blocking_outcomes` says whether they stop the build
under its posture, and `assemble_phase_report` gathers the phase's outcomes
into its report in manifest order, refusing a missing or duplicate entry. A
build that stopped at a blocking stage names that entry in `blocked_by`, with
the run's posture (`release_candidate`, `synthetic_smoke`), since the posture
decides which outcomes block; the named entry must be among
`blocking_outcomes` under it. It also names in `unreached` the entries whose
stages never ran. Those become `unreached`, with a reason naming the blocker,
and any other entry without an outcome is still refused. `record_phase` takes
such a phase only if the named entry blocks under the run's own posture,
recording `blocked_at_phase` in the same write. The run keeps the outcome of
each entry it evaluates at a stage, and refuses a second `evaluate_entries`
for that entry and a `run_phase` for its phase. Until that entry's phase is
recorded, the report carries the outcome in place of `unreached`, so a block
in an earlier phase cannot record the gate as never reached; the outcome counts
toward `shippable` only once its phase is recorded. `record_phase` refuses a
phase that marks one of those entries `unreached` or carries another outcome
for it. Outcomes are compared by content, so the same outcomes carried
through a phase payload and back still record. A build whose stages run as
separate processes carries each earlier process's outcomes into the run
that goes on (`carry_outcomes`), which holds them as its own stages'
outcomes, with the same refusals and the same place in the report: an
entry another process measured keeps its status even when a later process
stops the build in an earlier phase. The run refuses an outcome for an
entry its manifest does not declare as it stands, for one it already holds
or whose phase it has recorded, an `unreached` one, and one that disagrees
with its conditions, and checks them all before it holds any. These checks
see only the outcomes of stages: for an entry of a whole phase carried in
from another process, the run has no outcome of its own to compare. The
report can then be assembled at the end, from phases carried between stages
or processes. Stage-assembled phases are for `GateBatteryRun` only for now.
The transport kernel evaluates each phase in one batch, so there
`unreached` still means only that an earlier phase blocked, and its report
check refuses a phase that stopped part way.

A posture that must keep going past failed gates, such as an evidence build
or a dry run, runs every phase and never calls `enforce`. Every phase is
recorded, nothing is marked blocked, and the report stays unshippable while a
release-blocking entry has not passed, unless the run waives a failure its
gate measured.

The report carries no signature, and writing it needs no key. Its
attestation (schema 7) records the SHA-256 digests of the gates manifest,
the policy, each gate's evidence and the gate outcomes, and the report is
written for failed runs too, so a blocked build's evidence is still kept. A
UK report is tied to its build by its SHA-256: the release manifest lists
it with that digest, a national release's certification records it, and the
release contract compares both with the file's bytes.

## Run conditions and waivers

Some gates run only when a build uses an optional stage or input: an
optional calibration arm, an optional reference file. On a build that
leaves it out, the gate never runs, and that is not missing evidence. An
entry says so with `applies_when`, naming the condition and the reviewed
reason it does not apply otherwise. The run states each condition its
manifest uses, as a bool: `GateBatteryRun(conditions={"exact_k": False})`.
`run_conditions` checks them. A condition the manifest uses but the run
leaves out is refused, because a forgotten condition must neither excuse an
entry nor apply it silently. A condition no entry uses is refused too,
since it would govern nothing.

On a run where an entry's condition is false, the entry resolves
`not_applicable` with the `otherwise` reason. It never evaluates, it is
reported even if its phase never ran, and it counts as shippable, like a
declared exemption. Where the condition is true, the entry is evaluated as
any other, so a build that uses the stage without its evidence records
`evidence_absent`, which blocks a release candidate. The module-level
`evaluate_phase`, `evaluate_entries` and `assemble_phase_report` take the
same `conditions`. An outcome for an `applies_when` entry that comes from
elsewhere, a stage or another process, must agree with the run's
conditions: `assemble_phase_report` and `record_phase` refuse an evaluated
outcome for an entry whose condition is false, and a `not_applicable` one
for an entry whose condition is true. The transport graph's
`gates.battery@1` kernel states no conditions, so it refuses a manifest
that uses `applies_when`.

A build may also continue past a named gate on purpose, as with an allow
flag. The entry is declared `waivable`, and the run names the entries it
waives with the flags or reasons that waive them:
`GateBatteryRun(waivers={"xx_ledger_feed_pin": ["--allow-unpinned-feed"]})`.
The run refuses an entry that is not declared waivable. An entry is declared
`waivable` only where a setting the tool still takes waives it; a diagnostic
build that should go on past any other failure runs its checks in `report`
mode instead (`--checks report`, below). A waiver of an
entry that does not apply on the run, because its condition is false,
would excuse nothing: the run checks it like any other, then drops it, so
it neither acts nor appears in the report. The run passes its waivers to
`blocking_outcomes` (`waived`), `enforce` and `record_phase`; its own
`blocking_outcomes(outcomes)` applies them, with its posture, to the
outcomes of a stage. A waived failure stays `failed` in the report, with
the waiver beside it, and it does not keep the report from shipping, as an
allow flag lets a build go on today. A failure the battery failed closed,
and absent evidence, still block, and the report does not ship.

The report and its attestation carry `conditions` when the manifest uses
any, and `waivers` when one the run kept is in force. A report of a run
with neither keeps its shape. The report's schema is 5, the first whose
phase values are stage names, and the attestation's stays 7.

The UK release contract (`microcosm.data.contract`) reads both keys. Its
exact-k check accepts them beside the report's and the attestation's
schema fields and still refuses any other extra field. Its exact-k and
dense checks require `conditions` to map non-empty names to booleans,
`waivers` to map entry ids among the report's gates to non-empty lists of
non-empty flags or reasons, and the attestation to carry each key exactly
as the report does. Where the contract recomputes shippability from the
entries, a `failed` entry the run waives ships unless its details carry a
key the battery writes when it fails a gate closed (`evaluation_error`,
`evidence_error`, `returned_type`, `returned_gate`). The contract does not
import the battery, so it keeps its own copy of those keys, and a
build-shard test holds the copy equal to the battery's.

## The worked example

`packages/microcosm-build/tests/engine_free/shared/test_gate_battery_contract_example.py` is
this document's runnable companion: a minimal country (`xx`) declares
three checks at its one stage, `build.end`, and runs them on its own
bindings: the shared `input_mass_parity` and `tail_concentration` bindings
(`shared_check_bindings()`) and a `weights_audit` binding over the shared
check function (`test_support/microcosm_build/xx_check_bindings.py`). CI
keeps it honest; change it and this section together.

The declaration inlines the `checks.json` shape: three entries —
`input_mass_parity` with a declared 10% tolerance, `tail_concentration`
with declared `top_k`/`max_top_share`/`min_nonzero_records`, and
`weights_audit` with no parameters. The build supplies totals and tail
columns under the canonical artifact keys and deliberately omits
`fit_weight_records`. One `run_phase("build.end", context)` resolves:

- `xx_input_mass_parity` → `passed` (5% drift inside the declared 10%);
- `xx_tail_concentration` → `failed` (one record carries ~98% of weighted
  mass against a declared 50% ceiling);
- `xx_weights_audit` → `evidence_absent` (the missing key is named).

The same phase report answers both blocking questions: as a dev build the
failure alone blocks; as a release candidate the evidence gap would block
too. `enforce(..., BLOCKS_ARTIFACT)` raises only after the report — with
`blocked_at_phase`, `shippable: false`, the policy and manifest hashes,
and the schema-versioned body and attestation — is on disk.

The other two statuses are exercised in
`packages/microcosm-build/tests/engine_free/shared/test_gate_battery.py::TestOutcomeTaxonomy`,
which reaches all five in one report.

## Two postures, one executor

AM, BE, CA and NZ declare one stage, `build.end`. Two of the country specs in
the tree show how far the same executor stretches on declaration alone:

| | BE | UK |
| --- | --- | --- |
| stages | `build.end` | `spine.assembled`, `spine.transferred`, `calibration.household_base`, `calibration.end`, `national.preflight`, `national.end`, `national_release.final`, `local.end`, `local_diagnostic.end`, `local_release.final` |
| entries | 16 (1 declared not applicable) | 121 (66 spine, 14 calibration, 21 national, 5 national release, 6 local-candidate, 2 local diagnostics and 7 local-release) |
| incumbent posture | none — incumbent-comparison gates deliberately not selected; external oracles, planned in microcosm#264, are to replace self-parity | full — export surface, input coverage and input mass against the current build of the cut's own line (microcosm#1095; until then the pinned enhanced-FRS incumbent) |
| criticality mix | 15 blocking + 1 diagnostic | 117 blocking + 4 diagnostic |

The differences are entirely in the two country inputs — the spec file
and the registry — which is the point. The UK national build is the
executor's production consumer: it constructs one `GateBatteryRun` per
build and runs its stages under `BLOCKS_ARTIFACT` (`national.preflight`
before the frame loads, the end stages immediately before the staging
writer), while BE remains spec-only.

UK declares six parts: `spine` (the spine build), `calibration` (the
calibration step of a national or local-area build), `national` (the
national release), `national_release` (the release certifier's own checks),
`local` (the local-area candidate), `local_diagnostic` (two local-area
diagnostics) and `local_release` (the local-area candidate's recorded
settings and inputs, which `tools/preflight_uk_local_release_candidate.py
--candidate-dir` decides on the finished build's candidate manifest and
writes to `<candidate dir>/local_release.check_results.json`). The
`calibration` part's first stage, `calibration.household_base`, checks the
household base a build reads before the build composes its graph
(`calibration_run.run_household_base_stage`); on a local-area build it also
holds a release candidate's household base to a release's
(`uk_local_household_base_release_candidate`), and the two checks of a
household-base file apply under the run condition
`uk_household_base_from_file`, which a `--spine-request` build states false;
`national_release.final`
holds the checks the release certifier runs before it checks its commits or
reads the Ledger (`release_certification.run_uk_national_release_part`);
these two and `local_release.final` run outside the build's graph, so the
full build's manifest leaves them out. One `GateBatteryRun` runs one
manifest, each stage once and in order, so each part is a manifest of its own (`part_manifest`), with its own
pinned digests. The spine, calibration and national parts compose the
national release certification. The aggregate-admin check runs in both the
calibration step and the national release, so it is declared once in each
part: `uk_calibration_aggregate_admin` at `calibration.end` and
`uk_aggregate_admin` at `national.end`. The national-release entries are
excluded from that certification, which the certifier writes after it has
run them in their own part file. The local, local-diagnostic and
local-release entries are explicitly excluded from that certification until
the local publication work in #146; the local part is evaluated in its own
`local_candidate` report rather than silently disappearing from union
accounting. The full build's graph evaluates every UK stage except the
spine's and the three that run outside it: its preflight node
`national.preflight`, and its end node `calibration.end`, `national.end`,
`local.end` and `local_diagnostic.end` in declared order, writing one stage
report per stage. The end node runs each stage in a check run of its own and
saves it as its output `check_results_<part>`; the preflight node, whose key
the dense solve's holds, evaluates its stage outside any check run, and the
build saves that stage from the report's outcomes after the graph
(`graph_check_runs.saved_stage_from_outcomes`). The local-area build
finishes its four parts with them and writes one part file each (2.1 · 2). Three local entries, `uk_local_target_fit`,
`uk_local_per_family_fit` and `uk_local_area_support`, apply under the run
condition `uk_local_targets_selected`: a build whose target selection holds
no local targets records them `not_applicable`, and every build evaluates
the same manifest.

US adoption is in progress (microcosm#1585 item 11), in four steps, and
`us/checks.json` now declares 177 entries in eight parts. Five are one for
each US build tool: `base` (Route A's base, 37), `pool` (the multispine pool,
8), `release_check_preflight` (Route A's release-check preflight, 7),
`national` (the national release, 88) and `local` (ACS local, 31). The other
three hold what certification and promotion check (2.1 · 5):
`national_release` (3), `national_promotion` (2) and `local_promotion` (1).
Each entry id starts with `us_<part>`, except the preflight's, which start
with `us_preflight_`, and the two promotion parts', which start with
`us_national_` and `us_local_`. Each part has one stage per place where its
tool hands its checks evidence, listed in the order the build reaches them
(microcosm#2172): 36 `base` stages, 5 `pool` ones, 1 preflight one, 84
`national` ones, 31 `local` ones, which are 30 places and `local.finalize`,
and one for each of the other three parts.
A one-entry stage is usually named for its entry without the
`us_<part>_` prefix, such as `base.relationship_inputs`; `pool.immigration`
is the exception, a shorter name than its entry's
(`us_pool_immigration_composition`). `base.location` holds the block-location
check and the geography ladder, which the block draw evaluates together and
the older location rule's places evaluate alone, and `local.package_frame`
holds the two checks package runs together on the packaged frame.
`local.finalize` holds no entry: its call decides the stages finalize ran
before it. `national.release_checks` holds the four release checks, which
read one solve, and `national.end`, the last one, holds the check of the
written H5. The pool's stages are `pool.location` (the PUMA ladder, and on
`--location-rule block_v1` the block-location check after it, in the
check file's order; the pool's receipt lists the block check first),
`pool.hours_worked` (before the pool's clones are prepared),
`pool.weights_audit` (after imputation), `pool.immigration` and `pool.end`
(completeness and the by-origin comparison on the stacked path, the spine
agreement on the legacy two-spine path), which decides `pool.immigration`
with it. `release_check_preflight.inputs` holds the preflight's seven
checks, which all read the run's inputs. For
`us_national_infant_support`, the builder passes the release year as
`period` so only national PEP age-0 targets with that year in their `cyYYYY`
name or, for metadata-only matches, in `spec.period` count.

Every US tool has switched, and `us/checks.json` **decides** their parts'
gates: Route A's base (`tools/build_us_puf_support_base.py`, the `base`
part), the multispine pool (`tools/build_us_multispine_pool.py`, the `pool`
part), Route A's release-check preflight
(`tools/preflight_us_release_gates.py`, the `release_check_preflight` part),
the national release (`tools/build_us_fiscal_refresh_release.py`, the
`national` part) and the ACS local release
(`tools/build_us_acs_local_release.py`, the `local` part). Each runs its part
through one check run (`microcosm.build.check_run`). Each place calls
`run_stage` with its stage's name and evidence where the check ran before,
and the run stops its tool only where an entry blocks: a `release_blocking`
failure in every posture, and an entry without an outcome on a release
candidate. Moving an entry to `diagnostic` in `us/checks.json` is then the
whole switch for it. The paragraphs on each tool below name any stop it
keeps in its own code beside the run's.

A check run writes one results file, `check_results.json` (`CheckResultsV1`,
`kind` `microcosm_check_results`, one part), when it stops or finishes, and
removes an earlier run's file when it opens. When a stage blocks, the run
decides every stage before it, records the stages after it that no call made
as `unreached`, writes the file, and the tool exits with the run's message.
The part's `run.mode` is the run's mode, which each tool takes from its
`--checks` option (default `enforce`). `enforce` stops the tool where an entry
blocks. `report` records every stage and stops at none: the tool writes its
files, and once the run has finished, `report_block()` names the stop an
enforcing run would have raised, every failed stage's lines with it, so the
tool can still exit with its failure code. `skip` runs no stage: its results
file records the part with no stages, and the run saves and carries no step
file. A dry run records in `report` mode. `--checks` replaced the tools'
options that skipped or relaxed one check (2.1 · 4): each tool's own
paragraph below says what its modes write and how it exits.
A tool whose steps run as separate processes opens one check run per step.
Each step saves the stages it ran to
`<checkpoint dir>/check_results/<step>.json` (`finished: false`) before it
completes, a file without stages when it ran none, and each later step
carries them, so the step that stops or finishes the part records every
stage. The run holds each carried outcome as its own (`carry_outcomes`), and
decides a carried stage again under its own waivers when it closes. A step
notes, rather than loads, a file whose part, check file path, policy digest,
conditions, release-candidate status or reduction differs from its own
run's. A completed step whose file is missing, unreadable or noted leaves
its entries without an outcome: on a release candidate the run stops at the
first stage holding one of them (`evidence_absent`), and the stages after it
are `unreached`. Where a file is missing, a local release runs that step
again, and a base starts again in a new checkpoint directory, because it
skips completed steps. A build resumed from steps that ran before the tools saved
`check_results/<step>.json` files (microcosm#2172) has none of them: a local
release starts again from `materialize`, and a base refuses the older
checkpoint directory.

A full base is a release candidate; a sample base
(`--asec-max-households`, 1 or more) is not. A sample base that reads raw
ASEC sources is also a reduced build, with that household cap; a base read
from `--base-h5` is loaded whole whatever the cap says, so it states no
reduction. No entry of the `base` part declares `size_dependent`, so the
reduction changes no outcome; the sample base's results record it. The
geography ladder applies when the run assigns one (`block_ladder_artifact`)
and the block-location check on `--location-rule block_v1` runs
(`location_rule_block_v1`). Both are declared `waivable`, and the base
tool maps `--allow-geography-ladder-gate-failures` to them: a failure
their check measured is recorded `failed` and waived and the base goes on,
while a check that could not measure still stops it. The results are
`<out>/check_results.json`, written when the base stops or before it writes
the base. A resume after a change to the packaged code is refused before any
step runs: the step run config records a digest of that code
(`builder_code_identity`) and the household cap, and a step refuses a
checkpoint directory locked with other values.

The base keeps no stop of its own for a gate: every gate it runs stops it
only through its check run, at its place. Its other refusals stop it as
before, such as an input whose digest does not match or a stage's own
contract, and one of them checks a measured result that `us/checks.json`
does not declare: the capital-gains tail transfer stops the base when it
does not clear its declared five-times positive-mass target
(`_capital_gains_tail_transfer_stage`).

A full national build is a release candidate; a sample build
(`--sample-receipt`) is not. It is a reduced build with its receipt's
sampled fraction, so a measured failure of one of the 36 entries of the
part that declare `size_dependent` is recorded with its class and reason and
does not stop it; the flag waives nothing. The release checks are four
entries of one stage, evaluated one after another on the same solve
(`_evaluate_release_checks`): `us_national_release_gates`, which fails a
sample build too, and the zero-support, critical-target and SOI Table 1.4
fits, which declare `size_dependent`. A stage before the solve stops the
build at its place. The stages after it wait for `national.end`
(`decide_at="national.end"`): their failures join the failures the build
reports together when their entry blocks. The place that checks the written
H5 runs `national.end`, which decides them all and writes the results, so a
build that stops there keeps its H5 and record and exits 3 with the run's
message, or 1 where the written file failed its own check.
`national.retirement_distributions`, before the solve, waits as well, and so
do `national.degenerate_input` and `national.ecps_parity` when an earlier
failure is on record. With earlier failures on record, a waiting check that
raised is one more failure line, as before (microcosm#547). One entry of the
part is `diagnostic`, `us_national_tribal_status_totals_export`: a miss, a
missing column or a crash of its check is recorded and adds no failure line,
and `calibration_diagnostics.json` carries its verdict under
`build.tribal_status_totals_export` (microcosm#1657). The
frozen-support, exact-k, CPS educational-attainment and SCF education-debt
entries apply when the run's arguments run their stages, and `_NATIONAL_GATE_WAIVERS` maps the
two settings that waive a check to the `waivable` entries they waive:
`--allow-unpinned-feed` waives the committed Chronicle feed pin
(`us_national_ledger_feed_pin`) and the ESI anchor feed
(`us_national_esi_anchor_feed`), and `--allow-unaged-dollar-targets` waives
the dollar-target aging check (`us_national_dollar_target_aging`). The run
measures with the thresholds `us/checks.json` declares. Under
`--checks report` the build runs every stage and writes every file, a
failure decided where it runs joins the failures reported at `national.end`,
and the build exits 3 when any check failed, as one that stops there does,
0 otherwise. A failure it goes on past counts as a failure on record, so a
place that records a crashed check as one more line (microcosm#547) does so
after it. A check that crashes where the build cannot go on without it
stops the build as under `enforce`; the run then finishes, so its results
record the failures it went on past and the crash. Under `--checks skip` it runs no check, writes every file, exits
0 and records `settings.checks: skip` in its build record; certification
refuses such a build. A dry run (`--dry-run-gates-report`) records every
stage without blocking and stops where a build would stop, and refuses
`--checks` other than `enforce`. The results are `<out>/check_results.json`, from a
run opened once the build has refused to reuse a certified build's `--out`,
or, for a dry run, `<report stem>.check_results.json` beside its report. The
dry run's checks at base weights, the post-export probe and the US scorers
evaluate the same gates through the bindings, outside any run
(`_national_gate_verdict`).

The QRF tail check reads the receipts that the committed list
`us/qrf_tail_reviewed_exclusions.json` holds for the build's base dataset
(keyed by its SHA-256): an in-force receipt lets its column stay
concentrated, and an expired or premature one excludes nothing and fails
beside its column. The receipts may name only columns the check finds
concentrated: a receipt for a column it checked and found at or below the
threshold, or did not check, fails the list's own entry
(`us_national_qrf_tail_register_current`, stage
`national.qrf_tail_register`), even where the concentration check's entry
(`us_national_qrf_tail_concentration`) passes. That entry is not waivable,
and no evidence-tier certification may own it. The final Medicaid
measurement's two guard lines are the entries of stage
`national.medicaid_final`: `us_national_medicaid_final_diagnostics` for a
failed final measurement, and
`us_national_medicaid_final_diagnostics_not_evaluated` for a measurement the
SSI take-up quarantine skipped. A sample build lets these three entries'
failures through as their `size_dependent` declarations say, and records
them in the check results like any other entry (2.1 · 5). The release's
other refusals stop it as before, such as an input whose digest does not
match or a stage's own contract, and one of them checks a measured result
that `us/checks.json` does not declare: with `--audit-export-targets`, the
export audit materializes the calibrated targets again from the written H5
and fails the build where one differs from calibration's final estimate by
more than its tolerance (`_assert_export_matches_calibration`). That
failure is the written file's own, so the build exits 1 and no tier
certifies it. Certifying a build (`certify_main`, which
`tools/certify_build.py` runs) decides its own checks as the entries of the
`national_release` part, once their evidence exists, and writes them to
`national_release.check_results.json` in the release directory: the
reform-coverage probes (`us_national_release_reform_coverage_probes`, a
diagnostic, so a probe below its floor is recorded and certification goes
on, microcosm#2088), source coverage
(`us_national_release_source_coverage`) and the count-calibrated take-up
columns (`us_national_release_take_up_not_count_calibrated`). The certified
tier stops on a failure of either of the last two, as before; the evidence
tier records them (mode `report`) and lists them among its failures.

A full ACS local build is a release candidate; a sample build (a
`--sample-fraction` below 1, or staging built with `--max-households`) is
not. A sample build is also a reduced build, with that fraction, that
household cap, or both, and never the number of households drawn, so every
step of one run states the same reduction. No entry of the `local` part
declares `size_dependent`, so the reduction changes no outcome. The
block-location check applies on
`block_v1` staging (`staging_location_rule_block_v1`, from the location
rule the staging summary records). No entry of the part is `waivable`: a
diagnostic build that should go on past a failed check runs with
`--checks report`, which records every failure, stops no step, and leaves
finalize's summary saying `simulation_ready: false` and naming each failed
entry among its blockers, an earlier step's included, each a failed result
in `gate_summary.json`. Package adds a failed result there for each entry
before its own stages that blocks without one, such as an entry of a step
whose saved results never reached the later steps; `--checks skip` runs no check, and the
summary names `checks_skipped` as its blocker. Package then writes the
release folder, but the release contract refuses a build whose checks
failed or did not run, so the folder stays without the record of its checks
and upload refuses it. The tool's steps materialize, calibrate, finalize and
package each open their own check run, whether they run as separate
processes or in one, and each first
removes the stages an earlier run saved for it and every later step, so a
rerun step that stops leaves none of an earlier run's for a later step to
take. Package, the last step, saves none. Finalize runs each of its stages
without deciding it (`decide_at="local.finalize"`), writes its gate summary,
then calls `local.finalize`, which decides them together. Package finishes
the part, which writes `<checkpoint dir>/check_results.json`, before it
writes the release, never inside it.

The ACS local release stops only through its check run, at each entry's
place. The check run records the district ESS entry, which is `diagnostic`,
and never stops on it; its floors are flags (`--district-ess-relative-floor`,
`--district-ess-floor`), and 2.1 · 5 removed `--district-ess-gate-blocking`,
the option that made the tool's own code stop finalize on it. Finalize's
calibration and consumer-readiness decisions are entries since 2.1 · 5,
decided with finalize's other stages and recorded in its gate summary under
their old names. `us_local_calibration` (stage `local.calibration`) fails
unless the solve's final loss is below its target loss cap and its initial
loss, and the calibrated weights keep the design weights' total to within
`mass_tolerance` (0.1%). `us_local_consumer_ready` (stage
`local.consumer_ready`) fails unless calibrate's export applied the
engine-pass contract to the artifact and the QA probe loaded those bytes
plain. The release's other refusals stop it as before, such as a checkpoint
or input whose digest does not match, a sample build at package, a stage's
own contract, or a finalize gate summary that does not vouch for the bytes
package ships (each verdict there bound to those bytes, and passing unless
the run's checks do not enforce).

The multispine pool runs its part through one check run per process, which
is not a release candidate; a sample pool (`--sample-fraction` below 1) is a
reduced build with that fraction. A blocking location, hours-worked or
weights-audit stage stops the pool where it runs, as its own error did
before. A blocking end stage marks the pool not ready, as its end checks'
receipt did: the tool still writes its outputs, records the checks' failures
by their record names (`us_stacked_completeness`, `us_by_origin_battery`,
`immigration_composition`, `us_spine_agreement`) and exits 1. A check that
raises now fails its entry, rather than the exception leaving the tool,
and its stage then stops the pool or marks it not ready as above. The
exception is a stacked completeness or by-origin check that raises: the
pool's manifest accepts their results only as the checks seal them, so the
build ends with a `RuntimeError` naming the check and its error's type and
message, and the results file records the failed entry. All of this is
the pool's default, `--checks enforce` (2.1 · 4). Under `--checks report`
no stage stops it: the hours-worked step and the tool's checks of the
location receipt let a failed verdict through, the receipts record it, and
at the pool's end each failed verdict joins the end checks' in the
manifest's `agreement_gate`, so the pool is written `gate_failed`, which
only a run that doesn't enforce reads, and the tool exits 1. The release
loader admits a failed location verdict, and failed verdicts beside the end
checks, only on a manifest marked `gate_failed`. The pool refuses
`--checks skip`, since its manifest records readiness from its checks'
verdicts. The block-location entry applies only on
`--location-rule block_v1` (`location_rule_block_v1`); the legacy two-spine
path (`legacy_two_spine`) runs the spine agreement, and its weights audit
and hours-worked check, and records its location, immigration, completeness
and by-origin entries `not_applicable` or without an outcome, which a pool
that is not a release candidate does not block on. The results are
`<out dir>/<out stem>.check_results.json`. Before it writes each checkpoint,
the pool saves the stages it ran since its previous checkpoint to
`<checkpoint root>/check_results/<checkpoint stage>.json`, and a pool
resumed from a checkpoint carries the files up to it and removes the later
ones. A checkpoint written before the pool saved its check results has no
file, so a pool resumed from it records the stages it holds without an
outcome; a cold run records them.

Route A's release-check preflight runs its part through one check run that
records every stage without stopping (`report` mode, not a release
candidate), and keeps its exit codes: 1 when a `release_blocking` entry
fails, 2 when only a `diagnostic` one does, 0 otherwise. The selection
carryover entry applies when a selection source is supplied
(`selection_source_supplied`); a new-lineage run records it
`not_applicable`. With `--json-out`, the results are written beside the
report as `<report stem>.check_results.json`.

Every US entry names its own check, `us_<check>`, or `us_local_<check>`
where the local-area part's check calls another function or takes other
arguments. `us_runtime/battery_bindings.py` holds one spec per check
(`US_CHECK_SPECS`), and `USCheckBinding` binds it to the function its site
calls: a `tool:` reference, looked up in the tool's own globals
(`check_bindings("us", checks=..., tool=globals())`), or a function on its
runtime module. A test that patches a `tool:` function in the tool's
globals reaches both verdicts. A function on its runtime module is looked
up there, so a test patches the check on its own module, such as
`microcosm.build.us_runtime.puma_ladder.us_puma_ladder_gate` or
`microcosm.build.gates.weights_audit_gate`. A
threshold the gate takes as a keyword is routed from the entry; one it
reads from a module constant is declared at today's value and pinned equal
to it, so an entry whose constant moves fails closed until the two agree.
The national and ACS local releases' own thresholds, which no other tool's
code reads, have no constant left: the entry is their only source, and the
gates take them as keywords without a default. For ACS local these are the
take-up check's share factors and Medicare floor, those of its SSI and
Medicaid take-up and ACA take-up checks, and the SNAP take-up check's
residual tolerance, and materialize reads the ones its receipts record from
the same entries. `us_declared_thresholds` gives an entry's thresholds to it
and to any other caller outside the battery (a receipt script, a test). A
threshold that other code still reads (the pool tool,
the deprecated ACS staging builder, the release-gate preflight, the bundle
contract, a stage's own helpers), such as the take-up check's TANF share
band, stays pinned until no code reads it.
The verifier and head-to-head certification are the next steps.

## The reference rule

A parity gate is only as honest as its reference: comparing a calibrated
artifact against the wrong baseline flags correct, target-aligned drift
as failure. The contract therefore requires that **a parity gate's
reference, and its reviewed-exclusion registers, are declared per-country
inputs — never implicit module state.** A country picks its reference on
purpose and cannot silently inherit a mis-referenced comparison.

The UK input-mass entry is the worked case. Its `parameters` declare the
active `reference` kind, `current_build` (microcosm#1095): the current build
of the cut's own line, which the cut's reference step resolves from the
Hub's `releases.json` and records, so the spec commits to the rule and the
cut's record to the build. They also declare the numeric thresholds and the
`reviewed_exclusions_resource` for the schema-3 per-reference register, whose
blocks are keyed by the reference's `<release>@<build>` label; an exclusion
suppresses only for the reference it names. The export-surface entry declares
its reviewed comparison registers the same way (the allowed-extra column
list, now only what the current national build does not export, and the
reviewed reference-side exclusions), with the hard-required, never-waivable
columns remaining a code-level guard noted in the entry. The input-coverage
entry requires what the reference carries, less the coverage manifest's
reviewed exclusions. Until microcosm#1095 all three compared with the pinned
enhanced FRS, through a closed registry of named identities with
`totals_sha256` pins.

The US export input-mass entry (`us_national_export_input_mass`) declares the
same parameters on the same shared rule (`microcosm.build.input_mass_policy`,
microcosm#2088): `reference: current_build`, the national line's current
build, which route A resolves at `--resolve`; the numeric thresholds; and the
schema-3 register `us/input_mass_reviewed_exclusions.json`. It also declares
the columns it skips as codes on both sides (`structural_columns`) and the
terms on which it compares columns (`comparison_terms`: a column graded as a
sum, and a column a reference built before a split counts as both). The
binding pins each declared value to the constant the runtime reads, so a
declaration that drifts from the code is refused when the battery arms. The
values come from the UK method on the latest certified pair (María's ruling
of 16 December 2026): `tools/measure_input_mass_drift.py` reads a gate's
drift table and prints the values the method gives, with the receipts each
pair needs. It checks nothing, and the values stay a ruling.

## The onboarding checklist: every input a country supplies

1. **The spec**: `<cc>/checks.json` (header, stage order, entries per the
   anatomy above), listed in `<cc>/country_package.json` `resources`.
   Loaded via `load_country_spec("<cc>").gates`, or alone via
   `load_gates_manifest("<cc>")`; nothing else is needed for the spec to
   reach the battery. A country whose build tools each run part of the
   spec names each tool's stages after its part, and each tool runs its
   part's manifest (`part_manifest`), each pinned separately.
2. **Bindings**, if the shared checks don't already cover every selected
   check: bindings implementing the `GateBinding` protocol
   (`FunctionBinding` over a pure check function, `EvaluatorBinding` over a
   country evaluator), one per check name, added to the check registry
   (`microcosm.build.check_registry`) and passed as
   `GateBatteryRun(..., registry=check_bindings("<cc>"))`. A build
   that gates stage by stage evaluates through the run
   (`run.evaluate_entries`), so its stages use the same registry and the run
   keeps the outcome each one produced. A build whose stages run as separate
   processes carries each one's outcomes into the next (`run.carry_outcomes`).
   Unbound declared gates are named gaps, so a country can land its spec
   before its bindings.
3. **Runtime artifacts**, under the canonical keys each selected gate's
   binding declares (table above). Missing artifacts are named gaps that
   block release candidates only.
4. **A `Frame`** at every stage whose gates read one; preflight-style
   stages may run frameless.
5. **Run identity**: `release_id`, `release_candidate` (and
   `synthetic_smoke` for a build on a fixture), and a `report_path` for the
   atomically-written report.
6. **Regenerated pins** wherever the country's spec shape is asserted:
   adding or editing `checks.json` moves `CountrySpec.fingerprint`,
   `gates_manifest_sha256`, and (unless only `notes` changed)
   `policy_sha256`. Anything that pins them — golden spec files, resource
   tuples in tests, release contracts — is a reviewed diff in the same
   change.
