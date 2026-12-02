# US release: main builds the certified default from raw sources

## The rule

Main must demonstrably build the certified US default from raw sources and pass
its preflight and certification gates (decided 15 September 2026).

The last from-scratch build made the default is Build P (28 July 2026,
policyengine-us 1.764.6). Every later default is a supplied-parent enrichment of
that file. Route A's 30 September and 24 October builds came from raw sources
on main (a fresh base, then a `--base-h5` release) and were published by tag
only, not made the default. A pull request
large enough to change how the dataset is built carries a from-scratch build and
certification receipt from its own tree before it merges. Main carries the same
build as a standing check afterwards.

Since a build and its certification are two steps
([Build, then certify](#build-then-certify)), a receipt and the standing check
need both halves: the build from raw sources, its certification, and the two
preflights on the certified build, the release-gate preflight on its release
manifest and the publisher's `--preflight-only` check. A Route A run without
`--certify` stops at `ROUTE_A_BUILT.json`, before the post-export checks and
those two preflights, so it shows the build half only. The same run continued
with `route_a.sh --certify` on its `RUN_ROOT` makes the receipt.

A dataset earns default status separately, by beating the incumbent. The rule
main enforces is microcosm#578's: the candidate beats the incumbent on the
frozen comparison register, both rescored on it, with strict improvement
(`_exact_k_frozen_register_fit_gate` in
`tools/build_us_fiscal_refresh_release.py`). That gate runs on the `--exact-k`
arm only, and that arm takes a pool manifest, which the release tool refuses
to combine with `--base-h5`. A `--base-h5` release runs no improvement gate.
Main has no held-out test that compares a US national candidate with the
incumbent. Among the packages and tools, only the UK runtime
(`uk_runtime/local_rowwise.py`) runs the rotated folds in
`microcosm.build.holdout`; an ACS local-area experiment
(`experiments/us-acs-local-l2-basis-20260928/prepare.py`) also uses them. US
package and tool code imports only the module's keyed-hash helpers. The ACS
local-area tools (`tools/us_acs_local_cd_surface.py` and
`tools/us_acs_local_county_surface.py`) use them to keep blocks of district and
county SOI targets out of the local-area solve, then score those blocks against
a pro-rata baseline; the scores are marked report-only and refuse nothing.
`us_runtime/support_mix.py` uses them to split targets and to order ACS
households for the support-mix bake-off. The national builder imports neither
helper. Its three
`*_holdout.json` reports compare one build with outside benchmarks and never
refuse a release. So a US national release says it beats the incumbent on the
frozen register, and says it beats it on held-out cells only once a national
holdout exists and has run.

Publication stays a human step. Since the US repository's switch to
`releases.json`, each build is published into its own folder of a release.
The release tool builds into `<out>/build/` and stops; the certification step
below places the build in `<out>/releases/microcosm-us-2024-national/` (or, at
the evidence tier, `microcosm-us-2024-evidence/`), writes the manifests and
prints two commands: `microcosm-publish-release-build` publishes the build
into its own folder of that release without making it current, and the same
command with `--promote` makes it the release's current build. Only that
promotion, in the national release, makes a build the certified default.

## Build, then certify

A US national build and its certification are two steps (microcosm#1585 item
11, PR 4a), as they are for a UK national cut.

- **The build** (`tools/build_us_fiscal_refresh_release.py`) runs every input
  stage and the gate after it, the pre-solve gates, target compilation, the
  solve, the terminal gates and the H5 write, then writes the calibration NPZ
  and, when asked, runs the export audit. It writes `<out>/build_record.json`
  and stops, printing the commands that certify it. Nothing it writes is
  publishable: its own directory, `<out>/build/`, holds the calibration
  diagnostics and the gate evidence, but no manifest, and the H5 and the
  calibration weights are in `<out>/artifacts/`.
- **Certification** (`tools/certify_us_national_build.py <out>`) runs from the
  record: the reform-coverage smoke, reform validation, demographics and the
  holdouts on the written H5, then source coverage and take-up participation,
  then both manifests. It needs the build's directory, a checkout of the
  build's commit (or of a later commit, as below), the packages the build ran
  on and, where the build staged, its staging credential; it needs none of the
  build's raw inputs.
- **The tier** (microcosm#1585 item 11). A build is just a build, with no
  tier: its ID never carries the `-evidence-` segment, and it records every
  release-gate failure and writes its H5 and record. Certification chooses the
  tier after it:
  - **Certified**, the default, copies the build's own files into
    `<out>/releases/microcosm-us-2024-national/` and refuses any recorded
    failure, any failure it finds (the smoke, source coverage, a stale
    count-calibrated take-up column) before it writes either manifest, so
    such a build can still be certified as evidence, and a build whose
    directory holds the #568 weight evidence.
  - **Evidence** (`--evidence-release`, microcosm#506) copies them into
    `<out>/releases/microcosm-us-2024-evidence/`, never the US default, and
    publishes the build under its ID with the `-evidence-` segment after
    `populace-us-2024-`. Every failure, the build's and certification's, must
    match an owner pattern, from `--evidence-failure-owners FILE` first, then
    the standing register
    (`packages/microcosm-build/src/microcosm/build/us_runtime/data/evidence_failure_owners.json`),
    and rides the release manifest's `known_failures`. Since a commit that
    changes only the register may certify, each standing pattern must be one
    gate's failure prefix, at least two words and then ` failed:`, and it
    owns a failure line only when the line starts with it; a per-run
    pattern matches anywhere in the line. The digest certification records
    for each owners file is of the bytes it decided ownership from. At
    least one failure
    must exist, a QRF tail-concentration register mismatch is never owned, and
    an `--exact-k` build, a build of the national release, is never evidence.
    The recorded failures are owner-checked before any scoring, so an unowned
    one is refused in seconds.
  - Copying keeps the record as it was: its digest and its paths, relative to
    `--out`, still name the build's own files. Each copy is checked against
    the record's digest, and the #568 weight evidence is never copied. A build
    certified at either tier is never certified again.
  - A dry run (`--dry-run-gates-report`) still takes `--evidence-release` and
    `--evidence-failure-owners`, to preview what an evidence certification
    would make of its certain failures; a build refuses both.
- **A later commit** (microcosm#1585 item 11, as a UK cut is certified at its
  sign-off's head). Certification may run at a descendant of the build's
  commit whose diff since touches only tests (`packages/*/tests/`,
  `test_support/`, the root `conftest.py`), docs (`docs/`, `LICENSE`, and
  Markdown outside the packages' sources), changelog fragments (`changelog.d/`)
  and the standing evidence owners register, which is the US sign-off: a new
  owner there lets a failed build be certified as evidence without a rebuild.
  Any other change is refused, naming its paths. Both manifests keep the
  build's commit in `code`, which the release contract reads, and gain an
  additive `certification` block beside it: the tier, the certifying commit
  (`certification.code.git_commit`), the paths changed since the build's,
  the build record's ID and digest and, at the evidence tier, the digests of
  the owner registers it read.
- **Why.** On the 30 September and 24 October Route A builds, the work after
  calibration took 28.3 h of 33.0 h and 52.8 h of 56.5 h
  (`timing.elapsed_through_calibration_seconds` against
  `timing.total_build_seconds`). Most of it is the post-export scoring: 41
  smoke and 55 validation reform passes, each over 177 household batches. A
  build made to test a change no longer pays for them, and a build that proves
  itself is certified as it stands, without a rebuild.
- **The record** pins by sha256 every file of the build that certification
  reads: the H5, the calibration weights, the diagnostics, the SSI take-up
  measurement and the gate evidence the build wrote (and, for an
  `--scf-education-debt` build, its fit tables). Its paths are relative to
  itself, so a build directory moved to another machine certifies in place. It
  holds the build's provenance (its commit, the time it finished and the
  packages that built it), which the manifests carry as the build's, the
  options the checks read, the 13 gate verdicts the manifests carry, the
  release gate summary, the calibration losses and in-sample fit, the
  post-export scoring plan, the source-coverage and take-up receipts, and
  where the build staged. It carries a digest of itself (`record_sha256`), so
  an edit after the build is refused; anyone who recomputes the digest can
  still change it, until certification signs (PR 4b). Certification rebuilds
  the scoring plan and refuses one that differs from the recorded plan.
  Schema 3 has no tier: no release, no `evidence_release` setting and no owner
  patterns, and the build's own directory is `layout.build_dir`.
- **Refusals.** Certification refuses a record of another schema, naming the
  commit that built it, whose code can certify it; a record whose files
  changed after the build, or a file it would read that appeared after the
  build; a checkout at a commit that is neither the build's nor a descendant
  changing only what the rule above allows, or with changes outside the build
  directory; packages other than the ones the build was built with (`runtime`
  in the record), since the manifests name those as the build's; and a build
  already certified at either tier. The checkout checked is the tool's own,
  whatever the current directory, and the workspace packages must load from
  it: they all report one version wherever they are installed from, so only
  their location tells checkouts apart. A build counts as certified once both
  manifests name it, the last write certification makes in the release
  directory, so a certification that stopped before then certifies nothing
  and may be rerun. A build refuses an `--out` that holds a build awaiting
  certification or a certified build, and checks for a certified one again
  just before it writes the H5; a failed build's `--out` may be built into
  again, so a failed build meant for an evidence certification should be
  certified before anything else is built there.
- **Staging.** Certification opens a staging run of its own where its build
  staged (the build's run id with `-certify` appended, to the build's staging
  repository), so the post-export verdicts and the manifests reach the staging
  dashboard, and a failed certification marks that run failed. The build
  manifest's `staging` block is certification's, with the build's inside it
  under `build`, and the publisher checks both, so a build whose own uploads
  never arrived is refused however its certification staged. A build that did not stage is
  certified without staging, and `--no-staging` opts certification out where
  the build staged too, as a build may opt out; the block's reason then says
  the build staged. Certification refuses a `--staging-run-id` that names the
  build or its staging run, whose files a reopened run would start afresh.
- **A failed release gate.** A build whose terminal gates fail still writes
  its H5, its calibration weights, its #568 weight evidence and its record,
  so it can be evaluated, and exits with the same "Release gates failed" error
  once its record is written, with exit status 3, so a driver can tell it from
  a refusal or a crash and keep it. Certification at the certified tier
  refuses a record that carries release-gate failures and any build whose
  directory holds the #568 weight evidence, which only a failed build writes;
  the evidence tier certifies it once each failure has an owner. Until then
  no gate judges against it: a later build refuses any file under its
  `--out` as an input-mass reference or as its `--incumbent-diagnostics`, the
  release-gate preflight refuses it as its `--export-input-mass-reference-h5`,
  and the post-export probe refuses its directories as the reference. A
  record that does not read counts as a failed build's, both there and for
  the `--out` refusal. Its files may still start a later build, as its base,
  selection source or warm start, since that build's own gates judge the
  result, and the probe may score its H5. As the base, its H5 needs an
  `--export-input-mass-reference-h5` beside it: without one, the export
  input-mass gate judges the export against the base. Input gates still
  stop the build where they fail.
- **A failed certification.** The gate failures a certification finds (the
  smoke, source coverage, a stale count-calibrated take-up column) are
  added, at either tier, to `certification_failures.json` beside the build
  record, before the certified tier refuses or the evidence tier checks
  owners. A build that passed its own release gates and then failed
  certification's counts as a failed build for every reference check
  above, until a certification ships it.
- **A build that stopped before its record.** The build writes
  `build_incomplete.json` in its `--out` as it creates it, before any file
  there, and removes it once its record is written. A build that stopped in
  between, at a full disk during the calibration NPZ write or the base copy
  for example, leaves diagnostics or an H5 that no record pins, and the file
  makes them no reference either.
- **One build's certification attempts.** Each attempt in
  `certification_failures.json` names the build and its record's digest. A
  later build into the same `--out` writes a new record, so the earlier
  build's attempts no longer count, and the next attempt drops them.
- **What the written file fails.** A written-file stored-input failure or an
  export-audit error after the H5 write is recorded with the release-gate
  failures, on a green build too, so the H5 never stands without a record
  marking it failed, and the record also lists these apart
  (`artifact_integrity_failures`). No tier certifies such a build: the
  evidence tier relaxes gate verdicts, never the written artifact's own
  checks. It exits 1, as a refusal, so a driver does not keep it for
  certification.
- **Timing.** Both manifests' `timing` blocks carry `build_seconds` and
  `certify_seconds`; `total_build_seconds` is their sum.
- **Drivers.** Route A (`tools/route_a/route_a.sh`) stops after the build with
  `ROUTE_A_BUILT.json`; `route_a.sh --certify` on the same `RUN_ROOT` certifies
  that build at the tier `ROUTE_A_CERTIFY_TIER` chooses (`certified` or
  `evidence`, with `ROUTE_A_EVIDENCE_FAILURE_OWNERS`), without hashing its raw
  inputs again, and runs the release-gate and publisher preflights. Its release
  stage accepts a build that failed its release gates (exit 3), which only the
  evidence tier certifies. The exact-k ladder launcher's receipt carries the
  command that certifies its build into the national release.

## What stands between main and that build

A from-scratch attempt ran on main at `51c314382` on 15 and 16 September 2026
and reached no release. The causes below were re-read on main at `d1196af10`.
The engine lock that also blocked it is fixed. Main resolved policyengine-us
2.2.1, policyengine-core 3.32.5 and spm-calculator 1.0.0 from microcosm#936,
and resolves policyengine-us 2.145.3, policyengine-core 3.36.1 and
spm-calculator 1.1.0 for the next national build
([runbook](us-national-build-runbook.md)).

**16 November 2026:** all four causes are answered on the `--base-h5` arm,
which route A (`tools/route_a/route_a.sh`) drives:

1. The labelled feed pin landed in #955 (section 1).
2. The SPM independence role stage is `us_runtime/spm_independence_role.py`,
   and the driver blocks a commit without it (section 2).
3. The preflight has a `--new-lineage` mode (section 3).
4. The three ASEC files are mirrored to `policyengine/microcosm-us-sources`
   and pinned by upload revision in `us_runtime/asec_sources.py`. The base
   refuses a command-line ASEC digest that differs from its year's pin
   (section 4).

The `--exact-k` arm still waits on a reviewed feed re-pin. Chronicle fixed
chronicle#277 in `b571381f` (merged 28 September 2026 in `0ca1c0d6`), but
`us/chronicle_feed.json` pins Chronicle `41b2fb2b`, which does not contain the
fix (a later cherry-pick on an older base). A build from a newer main commit
needs settings beyond the commit; "A build from main" in
`tools/route_a/README.md` lists them.

### 1. No Chronicle feed on the build machine carries dimension labels

`_validate_chronicle_hierarchy_labels`
(`packages/microcosm-build/src/microcosm/build/ledger_targets.py:1025`) requires
exactly one Chronicle-owned label for every dimension a target selects on, and
refuses to substitute the identifier. The pinned US feed
(`consumer_facts_buildn_v9_4.jsonl`, `b3c08356…`, named in
`us/target_parity_manifest.json` and `us/target_parity_feed_families.json`)
predates those labels, so target compilation refuses. The refusal was measured
on the `--base-h5` arm, 49.59 seconds in. The pool arm never reached target
compilation in that attempt, and it cannot take the bare pinned feed at all,
because `--exact-k` needs an artifact directory with a manifest; the compile
call is shared, so the same validator stands in front of it. Every other stage
waits behind this one.

Chronicle main writes the labels (`dimension_labels`, `dimension_value_labels`,
`layout.groupby_dimension_label`), and the UK feed on main is already pinned to
such an export (`uk/chronicle_feed.json`). The re-pin was approved on 18
September 2026. The US needs a fresh export, the two
parity resources regenerated together with
`tools/build_us_target_parity_manifest.py`, and a `us/chronicle_feed.json` that
records the export the way the UK file does. `chronicle build-bundle` takes one
`--year`, and the pinned US feed carries many periods: tax years 2020 to 2026,
fiscal years 2023, 2024 and 2026 to 2029, calendar years 2018, 2023 and 2024,
and the months 2024-12 and 2025-12 (counted from the feed's own rows). One
`--year 2023` export at Chronicle `c5e5bf8` reproduces 555 of the feed's 586
record sets, every row labelled; the rest, including the JCT tax expenditures
and the CBO revenue projections that age dollar targets, sit in other years'
bundles. So the export's scope is settled, and its coverage compared with the
pinned feed record set by record set, before anything is re-pinned.

**22 September 2026:** the labelled pin landed in PR #955:
`us/chronicle_feed.json` (Chronicle `c5e5bf8`, a bare feed) with the two
parity resources regenerated, and `tools/build_us_fiscal_refresh_release.py`
now holds the loaded feed to that pin (`--allow-unpinned-feed` waives it for a
reviewed diagnostic run only). See `docs/us-chronicle-feed-repin.md`. The
`--base-h5` arm can take the pin; the `--exact-k` arm needs a consumer artifact
with a manifest, which Chronicle refuses at `c5e5bf8` (chronicle#277), so it
waits on that fix.

### 2. Nothing in the build emits the SPM independence role

In policyengine-us 2.2.1 one SPM unit with no classified adult (age 18 or over,
or age 15 or over with `is_spm_independent_minor_role`) refuses the SPM
measurement for every unit in the simulation that holds it. The first
simulation of the written release file is the reform-coverage smoke gate
(`us_reform_coverage_smoke_gate` in `tools/build_us_fiscal_refresh_release.py`),
which runs after the export write and before the calibration NPZ; its LIHEAP
probe reaches SPM composition through `spm_unit_benefits` (the probe list in
`tools/build_us_release_input_coverage_manifest.py`), so a population with such
a unit refuses there. The reform-validation diagnostics that follow the NPZ
(`_write_reform_validation`; 104 `in_poverty` rows from
`us/state_spm_poverty_levels.json`) would refuse the same way; they record, they
do not gate. These stages now score the written file in household batches, not
one whole-dataset simulation each (see
[Post-export scoring](#post-export-scoring)); the batch that holds such a unit
refuses, and the refusal still aborts the stage.

The certified default passes because `tools/build_us_spm_role_enrichment.py`
added the role afterwards, and that tool accepts only Build P's exact bytes
(`:117-118`). The pins record what the role does there: 28 SPM units have no
member aged 18 or over, none lacks a classified adult once the role is present
(`packages/microcosm-data/src/microcosm/data/source_enrichment.py`,
`EXPECTED_COUNTS`). A dataset built from raw sources today carries no role.

Decided 17 September 2026:

- A preflight check counts SPM units with no classified adult before the engine
  runs, and names the remedy.
- The role is delivered for a base that is not Build P.
- SPM units are never re-grouped to make the count zero. That changes the
  poverty measurement the 104 rows exist to check.
- No adult is invented where the source delivers none.

Decided 18 September 2026: the role reaches a dataset built from raw sources as
a build-stage input leaf that carries the source role. Build P's enrichment
lane stays pinned to Build P.

### 3. The July selection does not map onto a rebuilt base

`check_selection_carryover` (`us_runtime/release_gate_preflight.py:313`) failed
on the rebuilt base: 15,228 capital-gains own-tail donors sit in households the
frozen July identity list does not name (the list names households, and the
selection mask is household-level, so those donors' tax units are dropped)
(`assert_puf_capital_gains_tail_survives_selection`,
`us_runtime/puf_capital_gains_tail.py:465`). The release tool
(`tools/build_us_fiscal_refresh_release.py`) does not require a selection
source; when the caller passes one, the tool calls `select_frozen_support`
(`us_runtime/warm_start_selection.py`), which cuts the base to the source's
households. Without one, calibration runs on the full base of about 353,000
households.

A dataset built this way is a new lineage, not a replay of Build P: no frozen
support, a different capital-gains tail stratum, a different congressional
district assignment and a different feed identity.

Decided 18 September 2026: the next certified default may be a new lineage. The
`--exact-k` arm refuses a frozen selection source outright, so the July
selection is out of scope there, not merely inconvenient.

**23 September 2026:** the preflight gained an explicit new-lineage mode, so a
`--base-h5` release built without a selection source can be preflighted as this
rule requires. Until then `tools/preflight_us_release_gates.py` required
`--selection-source-manifest` and always ran `check_selection_carryover`.
`--new-lineage` is mutually exclusive with the manifest, which stays required
without it. It records `selection_carryover` as `SKIPPED` with reason
`new_lineage`. It keeps the one refusal in that check that belongs to the base,
not to a selection, as `capital_gains_tail_presence`: the base must carry the
materialized PUF capital-gains own-tail, the same call the release tool makes
on every arm after loading the base. It runs the other checks unchanged on the
whole base. With `--release-manifest`, it also requires that release to record
`selection_source` as `{"enabled": false}`: at the release manifest's top
level for a build in a build folder, or in its `build` object for a build that
keeps only its tag.

**23 September 2026:** without a selection source the release runs its stages
on every support copy the base carries, including the capital-gains own-tail
copy (clone index 2) of each tail household. That copy keeps its source IDs and
the `puf_tax_detail` channel, so the base from `build_us_puf_support_base.py`
holds two PUF-role rows for each tail source person (42,336 on base
`cb1bd1e6…`). SIPP Head Start and voluntary filing identified a copy by source
ID and role on bases without a raw spine ID, so they refused that base. Release
stages now identify a copy by source ID and clone index
(`support_copy_rank_series`), whether or not the base carries a raw spine ID.
A repeated pair is still refused. Source-level decisions fan out to the tail
copy from the lowest surviving clone index. Row-level imputations treat the
tail copy as a PUF-role row, as the base's own post-transfer stages do.
Only a base without a raw spine ID may lack clone indices. An assembled table
(one with a raw spine ID) must carry its support channel, its clone index and
a complete, non-null `<entity>_source_id`. `require_assembled_support_provenance`
refuses one that lacks any of them.
The metadata-presence check includes the raw spine ID, so losing both columns
cannot make an assembled table look historical. `support_role_series` calls
the validator before resolving roles; this covers the prior-year and SSI
summaries before occurrence pairing while preserving their attested source
bytes and the bundle digest. Head Start, voluntary filing and copy ranking
also validate explicitly before their fallbacks. Missing provenance refuses
imputation and fails or raises from the signal gates. With clone indices the
gates compare every copy of a source unit, including repeated
`(source ID, clone index)` copies; imputations refuse repeated pairs.

Temporary source-kernel projections validate assembled provenance before
removing the channel, clone index and raw spine ID together. They retain the
stable source IDs, and their outputs are compared with or merged into the
original assembled table. This lets historical source kernels consume the
projection without treating intentionally removed provenance as corruption.

By 15 November 2026, PolicyEngine had tagged nine calibrations of the US
national file in `policyengine/populace-us` since 1 July: the 1 July release,
Builds I, J, M, N, O and P, and the 30 September and 24 October builds. All
nine came from `--dense-default-dataset`, and each build manifest records
`dataset.default.method: dense_no_l0`. PolicyEngine calibrated 57,240
households in each of the first seven, from 1 July to 28 July 2026. An
unpublished run, the informed-L0 step in microcosm#328, chose the list of
households the 1 July release calibrated. Builds I, J, M, N, O and P matched
later versions of that list onto pools of 337,704 households by source
identity (`calibration.selection_source.mode: frozen_support`). For Builds I
and J, PolicyEngine swapped 100 households in the list for others
(microcosm#359), and for Builds M, N, O and P it swapped 9 more
(microcosm#434). PolicyEngine ran
the 30 September and 24 October builds without a selection source and
calibrated all 352,932 households in their pools. Their build manifests record
calibration stages of 55 and 95 minutes (`timing.calibration_seconds`) and
whole builds of 33 and 57 hours (`timing.total_build_seconds`); the 1 July
release's manifest records 10 minutes and 3.5 hours for 57,240 households.
None of the three manifests records peak memory.

Decided 23 September 2026 (microcosm#956): route A's first certified release,
which is not the default, calibrates the whole base dense
(`--dense-default-dataset`) on the national and state target surface
(`--target-surface national_state`), and sparse L0 tuning is pursued after it.
The standing principle for the graph era is the same target surface for every
dataset size, with L0 the only difference across sizes.

### 4. Three raw inputs exist in one untracked directory

The base stage reads six processed inputs. The licensed IRS public use file pair
already lives in a token-required Hugging Face repository, and the 2022 ACS rent
donor is already on the Hub. The three processed CPS ASEC files
(`census_cps_2022.h5`, `census_cps_2023.h5`, `census_cps_2024.h5`) exist only in
an untracked directory on the build machine. They derive from public Census
files. The base stage records their digests and compares them to nothing.

Decided 18 September 2026: the three files are mirrored, unchanged, to a public
PolicyEngine dataset repository on Hugging Face; microcosm pins revision, digest
and size and fetches them as it fetches the SIPP donor; the base stage verifies
the digest it is given. `us/spec/sources.yaml` is generated from a sealed
six-role receipt and does not change until a real build re-cuts it.

## Post-export scoring

The reform-coverage smoke, reform validation and demographics score the written
release H5 through one household-batched scorer
(`_HouseholdBatchedPostExportScorer` in
`tools/build_us_fiscal_refresh_release.py`, microcosm#956). Each used to build
one Microsimulation over the whole file.

- The scorer loads the written H5 once, binds its SHA-256, and refuses to let
  the release manifest pin different bytes.
- It then writes each household batch to its own file, recording the SHA-256
  of the bytes written, and frees the frames. Each pass reads every batch back
  from its file, frees it before reading the next, and refuses a file that
  changed or cannot be read, so the process that scores holds no frame of the
  written H5 between batches. A batch read back has the same tables, dtypes,
  values and weights, so scored values are unchanged. A refused batch file
  stops certification in every stage, the held-out reports included.
- Certification's scorer keeps the files in a directory of its own inside
  `post_export_batches/` in the build's `--out`: about as much disk as the
  export H5 itself, until the scorer closes. Placing a build for
  certification removes the scorer directories a killed attempt left there
  and keeps anything else, so two certifications of one `--out` must not run
  at once.
- It refuses a file whose group units do not each nest in one household, or
  whose batches do not partition every entity, before any engine exists.
- Batches hold at most `--maximum-microsim-batch-size` households (default
  5,000; route A runs 2,000). Every engine declares the release SPM selection
  (`US_RELEASE_SPM_SELECTION`, county geography) and is released before the
  next batch builds.
- Each stage's baseline requests are learned before export by an engine-free
  dry run. The scorer computes every stage's recorded keys together in one
  pass over the batches, in ascending period order, and gives each stage only
  the keys it recorded (microcosm#1595). Before, each of the five stages (the
  smoke, reform validation, demographics and the two held-out reports) ran a
  pass of its own: five passes over 177 batches on a national export. If the
  shared pass raises, every stage runs its own pass as before, so a key that
  only one held-out report asks for still fails that report alone. A refused
  batch file does not fall back: it stops certification in the shared pass,
  and no stage runs its own. Each
  stage's recorded `baseline_passes` stays 1: the one pass its baseline came
  from, shared unless the shared pass failed. Only the build log tells the two
  apart: it prints `Post-export merged baseline plan failed` on a fallback,
  and the summary that reform validation, demographics and the held-out
  reports print says `baseline served from the merged pass` when the stage was
  served from the shared one.
  One engine refuses a period earlier than one it has already computed.
  The real-engine test probes the MD CCS request-order premise by requesting
  2025 state taxes after 2027 keys. It checks for the
  `md.msde.ccs.payment.informal.rates` error and warns if that error is absent;
  it does not require the upstream bug to persist.
  - The shared pass holds every stage's baseline arrays at once, from the
    first stage's start until each stage has been served. On the
    eight-household fixture that is 12,027 bytes, against 8,418 for reform
    validation's plan, the largest one held before (about 1.4 times). Each of
    its batch engines also computes every stage's keys (97 on the fixture,
    against at most 75 before), so it caches more intermediate values.
  - The shared pass runs when the first stage starts: the smoke, unless
    `--skip-reform-coverage-smoke` is set. The build telemetry's time for that
    stage now includes every stage's baseline work, and the later stages'
    times include none.
  - A shared pass that fails costs the time it ran in addition to every
    stage's own pass. A shared pass stopped by a refused batch file costs a
    rerun of certification instead.
- `_record_post_export_request_descriptors` runs the same dry run and returns
  every request, baseline and reform, as a picklable `PostExportRequest`
  (`microcosm.build.us_runtime.post_export_requests`), which a process started
  with `spawn` can unpickle, and the reform passes the scorer runs for them.
  A `prefetch` of several keys of one reformed simulation is one pass, and its
  keys follow in ascending period order, as the scorer computes them. A reform request holds
  the description its stage builds the reform from: the smoke probe, the
  reform-validation spec, or a cumulative OBBBA state's parameter changes. The
  dry run builds no reform, and refuses a reform it cannot describe or pickle.
  It also refuses a key asked of a reformed simulation after its stage opened
  the next one: the scorer finishes a reformed simulation when the next opens
  and refuses it further keys, so the plan fails before the export instead.
  Nothing records the descriptors in a file; pooled scoring (next item) and
  the guard sweep below rebuild each reform from its descriptor in the worker
  that scores it.
- Certification scores the reform passes in the shared worker pool by
  default (`_PooledPostExportScorer`, `microcosm.build.worker_pool`), after
  running the baseline passes itself, and the stages run afterwards in the
  certifying process, over the results. The worker
  settings are tracker decision 1.4 · 6's, with the memory figures Anthony
  set on 30 November and 1 December, until task 2.6 · 2's planner replaces
  them (`plan_post_export_workers` in
  `microcosm.build.us_runtime.post_export_pool`):
  - `MICROCOSM_POST_EXPORT_WORKERS` unset, blank or `auto`: at most
    min(usable cores − 1, ⌊(0.75 × memory − 6 GiB) ÷ W⌋) workers, at least
    one. W, one worker's planned peak, follows the largest household batch
    the build recorded (`--maximum-microsim-batch-size`, read from its
    scoring plan): 6 GiB for batches of up to 2,000 households, which Route
    A's builds use, and 8 GiB for larger batches, a whole-file batch or a
    size not recorded. At 2,000 that is 3 workers on a 32 GiB machine and 15
    on the 128 GiB build Mac; at the release tool's default 5,000, 2 and 11.
    Usable cores are the CPUs the process may run on, limited by a cgroup
    CPU quota; memory is the machine's, limited by a cgroup memory limit
    (`microcosm.build.host_resources`). 0.75 is decision 1.1 · 2's budget
    and 6 GiB the certifying process's planned peak. A machine under 16 GiB
    (batches of up to 2,000 households) or about 18.7 GiB (larger batches)
    leaves no room for one worker, and certification refuses before it
    places the build or loads the H5.
  - A positive whole number: that many workers (`1` is one worker, a process
    of its own), whatever the formula gives; `serial`: every pass in the
    certifying process, as before. Anything else stops certification at the
    same point.
  - Each worker is replaced after 2 units and capped at
    max(W, (0.75 × memory − 6 GiB) ÷ workers) of memory footprint; a
    worker over its cap is killed and its unit runs again in a fresh worker.
    No more workers start than a pool run has units.
  - Certification prints the plan: the workers, the batch size and W, the
    planned peak beside the budget, and each worker's cap; the manifests'
    `execution` record holds the same. `tools/probe_us_post_export.py` reads
    the same setting the same way, with W for its `--batch-size`.
  - Every baseline pass runs in the certifying process, with the serial
    scorer's own code, when the first stage opens and before any worker
    starts (Anthony's decision of 27 November). First the shared baseline
    pass. If it raises (`MemoryError` included), every stage's own baseline
    pass runs next, in the order the stages run, where the serial scorer runs
    each one when its stage opens; a stage whose own pass raised gets that
    error when it opens, with the original traceback as a note, and the
    exceptions it was raised from or while handling, so the build's run
    outcome still reads them (out of memory). A changed batch file, or an
    error raised while the build is being interrupted or terminated, in the
    shared pass or a stage's own, stops scoring at once. Each batch engine is released before
    the next is built, so no baseline engine is held in the certifying
    process while workers run.
  - After a failed shared pass this differs from the serial scorer in time
    and memory, not in values: every stage's own pass runs when the first
    stage opens (the export probe's held-out reports' too, which it never
    opens), so the build telemetry and the probe count them all under that
    stage, and a stage whose own pass failed gets its error only after the
    other stages' own passes have run. Every stage's own values are held
    until that stage opens or the scorer closes; a key several stages plan
    is held once per stage.
  - The pool then runs one unit per reformed simulation, holding all of that
    simulation's recorded passes over every batch, in the order the stages
    run: a worker builds the reform's rules once per unit, as the serial
    scorer builds them once per reformed simulation. A build whose stages
    open no reform starts no pool.
  - Why: the worker cap is sized for reform passes. In the pooled export
    probe on a 5% sample of a published file (27 November), a baseline pass
    over one batch of 2,000 households went over the 5.25 GiB cap that
    machine then had on every attempt, the shared pass at 5.37 and 5.38 GiB and the smoke's own pass
    at 5.43 and 5.34 GiB, while the reform passes peaked at 1.35 to 2.00
    GiB. The release tool's default batches are up to 5,000 households;
    Route A's builds set 2,000 (`--maximum-microsim-batch-size 2000`), and
    certification scores at the size the build recorded.
  - A worker reads each batch from the scorer's batch file, refusing one that
    changed, and scores it with the serial scorer's own code
    (`_score_post_export_batches`): one engine per batch, keys in ascending
    period order, the population-aggregate refusal in a pass over more than
    one batch, and the baseline-branch refusal and the behavioral-response
    check of a reform pass.
  - A failure in a worker comes back with the unit's results. The certifying
    process raises it when the stage asks for that pass, where the serial
    scorer would have raised, as an error with the worker's exception's class
    name and message, so a held-out report that records the error records the
    same text. A changed batch file raises `PostExportBatchFileError`. A unit
    that failed on every attempt (its worker ran out of memory, went over its
    cap or died) raises `WorkerPoolUnitError` in the stage that asks for it,
    even when it failed while workers were still running an earlier stage's
    units, and the pool goes on with the other units in fresh workers. The
    shared pool stops a run at such a failure, so the units then in flight,
    the one due among them, start again in the fresh pool. When the pool's
    workers cannot start, the first request that needs them raises the
    pool's `WorkerPoolError` and every later one `PostExportPoolStoppedError`;
    a stage's baseline values, scored in the certifying process, are still
    served. When the pool cannot be built at all, the first stage's opening
    raises that error and every later stage is refused with
    `PostExportPoolStoppedError`, as after a changed batch file. Each of
    these stops certification, the held-out reports included, where the
    serial scorer, which has no memory cap, may have finished: the first
    stage's error is the pool's or the batch file's own, and every later one
    is a `WorkerPoolError`.
  - The smoke's reform units are the first units the pool runs, after every
    baseline pass has run in the certifying process, so its result is known
    before reform validation's units are due. Workers still run ahead of the
    stages, by up to twice the worker count of units: with two or more
    workers, reform validation's first units start while the smoke's last are
    running, and with one, its first unit is handed out as the smoke's last
    result comes back, before the smoke's result is decided. Any error that
    stops certification during scoring (the smoke's refusal at the certified
    tier, an evidence-tier failure with no owner, a stage's own error, a
    SIGTERM) closes the scorer before the error leaves certification: workers
    still running a unit are killed at once, idle workers are told to exit
    and killed if they have not within 10 seconds, and the batch files are
    removed. The batch files are removed even when closing fails partway,
    before any error is raised, so a kill after that leaves none behind. An
    ordinary error from closing or from that removal is printed and the first
    error raised; an interrupt while closing (Ctrl-C, or a first SIGTERM) is
    raised instead. A failed smoke that certification goes on past (the
    allow option, or an evidence failure with an owner) cancels nothing. The
    serial scorer is closed the same way.
  - Each stage then runs as in the serial path and builds its own reforms (the
    smoke records each list edit's resolved lists from its own). Its baseline
    is served its recorded plan, and each reformed simulation its recorded
    passes in order. Each stage's own builders mark every reform they build
    with the description they built it from, and each reformed simulation
    must be opened with the reform the dry run recorded at that place. A
    stage that asks for anything else is refused, so a stage whose requests
    depended on the values it got back cannot be served values scored for a
    different request or another reform. Each key's per-batch values are
    joined in batch order, so every output, both manifests' consumer records
    and the smoke's scoring record are byte-identical to the serial scorer's.
  - Workers inherit the certifying process's environment, thread variables
    included, unless the pool settings set others, and each is given the
    process's policyengine-us lock-check record
    (`MICROCOSM_ENGINE_ABI_LOCK_CHECK_RECORD`), so its import of the release
    tool skips the lock-file check. A worker spawned from certification runs
    certification's script again as `__mp_main__`, which imports the release
    tool; that is the import the worker needs, so it runs once per worker
    start. A worker refuses to start with a release tool whose bytes differ
    from the certifying process's, so a tool file changed during a run cannot
    mix two versions' results (the microcosm packages are not checked).
  - The manifests' `post_export_scoring` block records how scoring ran under
    `execution`: `{"mode": "serial"}`, or the pool's settings, how the worker
    count was chosen, the plan's memory and core readings, the number of
    reform units, each baseline pass run in the certifying process (its
    label, keys, wall and CPU time, and error if it raised), that process's
    memory footprint when the workers started, why the shared pass fell back
    if it did, and the report of every pool the scorer ran
    (worker starts, failed attempts, peak worker memory). That record is run
    metadata, outside every output comparison (decision 1.1 · 1).
  - Where the figures come from: 1.4 · 6 set 5 GiB per worker and 3 GiB
    for the certifying process from reform passes over 2,000-household
    batches (about 3.5-4.7 GiB over two). In the export probe at the release
    tool's default of 5,000 households per batch (28 November, a 12%
    subsample of a published file), one reform pass, the smoke's
    `state_income_tax@2024` reform, reached 5.93 GiB in a worker, and the
    certifying process's footprint was 4.05 GiB when the workers started;
    Anthony raised the figures to 8 GiB and 6 GiB. That probe measured 24 of
    the 108 reform units; reform validation's did not run, because its
    baseline pass stopped on the file's `SPMInputError`. Review then pointed
    out that Route A's builds use 2,000-household batches, where 8 GiB is
    above anything measured; on 1 December Anthony set 6 GiB per worker for
    batches of up to 2,000 households, about 1.3 GiB above 1.4 · 6's
    largest reading at that size. The reform pass that reached 5.93 GiB at
    5,000 has not been measured alone at 2,000.
  - The certifying process's 6 GiB applies while workers run, after its
    baseline engines are released; its peak during the baseline passes is
    the serial scorer's, with no worker running. Freed memory is not always
    returned to the system. The execution record reports the process's
    footprint when the workers start, so a run shows how it compares with
    the 6 GiB; nothing checks it or changes the plan.
- Each batch engine keeps policyengine-us's projection of the release year to
  its last CPI-U year (2035), because the plans request keys in later years
  (reform validation reaches past 2025). The build's own simulations hold
  `PERIOD` alone instead: the six in-build sites (target frame, JCT reforms,
  ACA source inputs, Medicaid, SNAP and December SSI) ask
  `_dataset_from_frame(..., period_only=True)`. By default it keeps the
  projection, so a new caller that reads a later year gets the engine's own
  projected inputs.
- Each reform builds one tax-benefit system and scores its measures batch by
  batch: one pass per measure, or one pass for the measures a stage asks for
  together (`prefetch`). Reform validation asks the pre-OBBBA state (every
  OBBBA provision reverted) for both OBBBA groups' starting totals, income tax
  and estate tax in 2026, together, so that state costs one pass instead of
  two (microcosm#1595). Each batch engine gets that system alone, without
  `reform=`: given both, policyengine-us creates a baseline branch, which
  clones the system.
- Every statistic reads full-length values with their engine weights.

The totals equal a whole-file simulation's up to floating-point summation order
only if every scored measure is additive across households and never reads the
`baseline` branch that a batch reform engine lacks. The scorer rejects these
known violations at run time:

- In a multi-batch pass, an engine refuses once it has computed a formula that
  aggregates over its whole simulation. In policyengine-us 2.2.1 these are the
  Medicaid SLCSP state sums behind `medicaid_cost` and the weighted household
  and SPM-unit income deciles (`US_POPULATION_AGGREGATE_VARIABLES`, the same
  list batched target materialization guards). Each batch would compute them
  over itself alone.
- A reform engine refuses once it has computed a formula that reads the
  baseline branch (`POST_EXPORT_BASELINE_BRANCH_READERS`). These are the
  Medicaid denominator a reform holds at baseline, and the behavioral-response
  measurements.
- A reform pass refuses a reform that sets the labor-supply or capital-gains
  response parameters off their baseline values. Without a baseline branch,
  those responses score 0. A whole-file engine also scores 0 at the engine's
  zero default elasticities.

Target compilation's JCT tax-expenditure reform batches
(`_reform_household_income_tax`) also give each batch engine the reform's
system alone, built once per reform; unlike the scorer's, they pass no `spm=`
selection. They refuse the same two things: a reform system that moves the
behavioral-response parameters, before its first batch engine, and a batch
engine that computed a baseline-branch reader, at every batch count.

Tests pin the watched lists against the installed engine's formula sources,
exercise each guard on a real engine, and compare the shipped baseline plans
(20 smoke keys, 75 validation keys and 1 demographics key), served from the
shared pass, against whole-file values on a small written H5 in three
batches. On the same H5 another test checks that the shared baseline pass and
the shared pre-OBBBA pass give the same bytes (values, weights and dtypes) as
separate passes.

On 2026-09-24, the sweep below completed on a written fixture containing eight
households across five states, with Medicaid enrollees, under policyengine-us
2.2.1. All 107 reform passes cleared the guards in three batches: 41 smoke
passes and 66 validation passes, covering 52 out-of-sample specs, 12 in-sample
fallbacks and two OBBBA pre-baselines. The 18 OBBBA stacked provision states
were included. All three baseline plans and four selected reform passes
matched whole-file values at `rtol=1e-12, atol=1e-6`; their weights matched
exactly. This is evidence for the fixture's calculation paths.

The complete reform sweep is a separate pre-rerun step:

```bash
uv run --no-sync python tools/sweep_us_post_export_scoring.py \
  --dataset-path /path/to/small-written-export.h5 --batch-size 3 \
  --output /path/to/guard-sweep.json
```

The input must contain enough households for at least two batches. The tool
records the shipped consumers' requests, including every out-of-sample
validation reform and the OBBBA pre-baseline and stacked states. It also
exercises the fallback simulations used when an in-sample estimate is absent.
It scores at most four reform passes per worker, serially, and compares all
baseline values and four reform passes with whole-file engines. Its baseline
worker serves its three plans (the smoke, reform validation recorded without a
calibration fit, and demographics) from one shared pass; the release's shared
pass also holds the two held-out reports' keys. Its reform workers score each
recorded request in a pass of its own, so the pre-OBBBA state's two requests
are two passes there. Workers stop
at a sampled 7 GiB RSS threshold and report their peak RSS, elapsed time,
counts and the scored H5 digest.
Run this fixture sweep before R4's full-export timing steps, and repeat it
after a probe, spec or engine-lock change before starting a release.
R4's existing full-export rehearsal times the smoke and validation
baseline plans plus three selected reform passes; it does not cover every
reform and does not replace this sweep. `tools/probe_us_post_export.py`
registers every stage's baseline plan and the two held-out reports', as
certification does, so its baseline is certification's shared pass.

`calibration_diagnostics.json` records the plan under `build.post_export_scoring`
(method, batch size, batch count, each stage's baseline keys and periods), and
`reform_coverage_smoke.json` records what the smoke scored under
`post_export_scoring`. Poverty rows stay record-only. Before the export write
the build frees the target frame and the calibration result's target tables.
A result frame that `Frame.with_weights` builds from the target frame (the
dense result, an L0 selection) shares every table's memory with it, target
columns included, so the tables are freed only once both the target frame and
those result frames are dropped. Dense and L0 results drop those frames; exact-k
substitutes the clean export frame for its receipt's later household-count
check. The fixture sweep does not measure
memory or wall time of the batched stages at full size.

## Probing an export on a household subsample

The post-export stages run only after a full build: route A's attempt on
build 310842b98 ran 49,304 s before its smoke failed on four stale probe
definitions. Two tools run those stages on a subsample of a written export
in a fraction of that time. Their output is diagnostic: it certifies nothing
and writes no manifest.

```bash
uv run --no-sync python tools/sample_us_export_households.py \
  --export /path/to/artifacts/microcosm_us_2024.h5 \
  --fraction 0.05 --seed 0 --out /path/to/subsample
uv run --no-sync python tools/probe_us_post_export.py \
  --export /path/to/subsample/microcosm_us_2024.h5 --out /path/to/probe \
  --reference-release-dir /path/to/releases/microcosm-us-2024-national
```

A national build made since the US switch writes its export as
`artifacts/microcosm_us_2024.h5`, and certification places it in
`releases/microcosm-us-2024-national/` (or, at the evidence tier,
`releases/microcosm-us-2024-evidence/`); before certification its own files
are in `build/`. An earlier build's export is
`populace_us_2024.h5` and its release directory `releases/<build id>/`; both
tools take either. The sample keeps the export's file name unless
`--dataset-filename` gives another.

**The sample** (`tools/sample_us_export_households.py`) is a seeded draw of
whole households, written through the release's own writer and verified
against the selection (ids, weights, row counts, stored tables, columns and
dtype kinds), with a receipt.

- Strata are support channel by source year. Each stratum draws
  `min(N, max(2, floor(p N)))` of its `N` eligible households.
- Two kinds of household are kept with certainty at their source weight.
  A probe expecting fewer than 30 sampled carriers (`--certainty-threshold`)
  has all of its carrier households kept. And, probe by probe, a household
  whose weighted input mass is at least twice the mass one sampled carrier
  would represent is kept (`--size-certainty-multiplier`).
- A drawn household's weight is scaled so each stratum's weight total is
  conserved exactly (a ratio estimator; the Horvitz-Thompson factor is
  receipted beside it).
- At `--fraction 0.05` the published route A export gives about 7.3% of its
  households.

**The probe** (`tools/probe_us_post_export.py`) runs the stored-input gate,
the QRF tail gate, take-up participation with the stale count-calibrated
check, the reform-coverage smoke, reform validation, demographics and source
coverage through the release tool's own functions and file names, on the
household-batched scorer in at least three batches. A stage that raises is
recorded and the next stage still runs. Its report lists the release steps it
cannot reproduce without build state (the written-H5 stored-input premise,
the calibration NPZ, the Medicaid, SNAP and SSI take-up diagnostics, the
manifests).

Every verdict is `authoritative` or `informational`.

- Authoritative: a stage that raised, a stored column name, a baseline plan,
  anything settled on the source export itself (QRF tail, take-up
  diagnostics and geography counts are re-read from the source column by
  column), a smoke probe whose effect is at least 4 design-based standard
  errors from its floor with a variance estimate that rests on at least 30
  effective households, and a take-all probe whose effect no household
  outside the certainty set carries (its subsample effect is the full
  export's).
- Failures of the probe itself (its receipt, its design check, a fidelity
  check against the reference release) are reported apart from the
  release's failures, as `probe_failures`.
- Informational: everything that depends on the sample's size. That covers
  other smoke probes, the QRF tail on the subsample (its top-k and
  minimum-carrier rules count records), record counts by geography, a take-up
  column that is constant on the subsample, and every weighted estimate.

The thresholds are calibrated, not assumed. On the published route A export,
the design-based standard error of 25 of the 41 probes' input mass missed its
known total by more than 3 standard errors in over 1% of draws under a plain
channel-by-year sample; the worst missed in 58%. The weighted totals are
dominated by a few records, so a sample that misses them underestimates both
the total and its standard error. [The evidence
folder](evidence/us-export-subsample-design/README.md) has the experiment,
the per-probe results for five designs, and the limits of the guard. [Its
first real run](evidence/us-export-subsample-design/route-a-p005/README.md),
at p = 0.05 on the published Route A export, found no authoritative failure;
all 8 authoritative smoke verdicts agree with the full-size build.

`--reference-release-dir` points at a full-size build's release directory:
`releases/microcosm-us-2024-national/` for a build made since the US switch,
or `releases/<build id>/` for an earlier one. A build that has not been
certified works too, given as its own `build/` directory: it has no
manifests, so the probe reads its target surface from the `build_record.json`
in its `--out` directory. The probe reads the target
surface selection from the release manifest's top level in the first case and
from its `build` object in the second, and says which field it read. It
supplies the build's target surface, QRF register and calibration fit (so
reform validation takes its in-sample rows from the fit, as the release
does), compares each smoke effect with the full-size one, and checks two
things that do not depend on the data: the probe's baseline plans and reform
pass counts equal the build manifest's, and the source export's QRF tail
result equals the release's `qrf_tail_concentration.json`.

## Accepting a separate census smoke before a tag-only publish

A build that runs with `--skip-reform-coverage-smoke` writes no
`reform_coverage_smoke.json`, and both of its manifests record
`gate_evidence.reform_coverage_smoke` as `"skipped"`. When a reviewed decision
lets such a build publish as a tag-only release on the strength of a separate
full-population smoke on its own H5, `tools/check_us_census_smoke.py` decides
whether that smoke stands in for the build's. It never publishes, and it
uses only the standard library.

Run every step from a clean worktree at the build commit that serves nothing
else, with the repository root as the working directory. Keep `<out>`,
`<probe>` and `<launch>` outside the worktree. A start record counts every
untracked file as an uncommitted change, and it reads only the repository's
own ignore rules: a file that only your global excludes hide, such as
`.claude/settings.local.json`, still counts.

A start record writes itself, then becomes the stage's command
(`os.execv`), so the build and the smoke run with the environment,
interpreter and working directory the record describes. Give the stage's
command after `--`, and put any launcher the stage needs (a token wrapper,
`env -u`) in front of the whole `launch-record` call.

```bash
# 1. Before the build, write what a faithful smoke of this commit records.
#    The check derives it again; this step only refuses a commit early.
python tools/check_us_census_smoke.py expect --commit <build commit> \
  --out <launch>/expectation.json
# 2. The build, which its start record becomes; then its end record.
python tools/check_us_census_smoke.py launch-record --stage build --phase start \
  --run-id <run> --launch-dir <launch> --python <python> --out-dir <out> \
  -- <python> -B tools/build_us_fiscal_refresh_release.py --out <out> <flags>
python tools/check_us_census_smoke.py launch-record --stage build --phase end \
  --run-id <run> --launch-dir <launch> --python <python> \
  --dataset <out>/artifacts/<national H5> --exit-code <the build's status>
# 3. The smoke, with all six thread-pool variables set to the build's
#    effective values; then its end record.
OMP_NUM_THREADS=<n> OPENBLAS_NUM_THREADS=<n> MKL_NUM_THREADS=<n> \
NUMEXPR_NUM_THREADS=<n> VECLIB_MAXIMUM_THREADS=<n> LOKY_MAX_CPU_COUNT=<n> \
python tools/check_us_census_smoke.py launch-record --stage smoke --phase start \
  --run-id <run> --launch-dir <launch> --python <python> --out-dir <probe> \
  --dataset <out>/artifacts/<national H5> \
  -- <python> -B tools/probe_us_post_export.py --census \
  --stages reform_coverage_smoke --batch-size <the build's maximum batch size> \
  --export <out>/artifacts/<national H5> --out <probe>
python tools/check_us_census_smoke.py launch-record --stage smoke --phase end \
  --run-id <run> --launch-dir <launch> --python <python> \
  --dataset <out>/artifacts/<national H5> --exit-code <the smoke's status>
# 4. Run the check. It writes the attachments only if it accepts.
python tools/check_us_census_smoke.py check \
  --release-dir <out>/releases/<release id> --artifact-root <out>/artifacts \
  --probe-dir <probe> --launch-dir <launch> \
  --authorization "<the decision that allows this publish>" \
  --probe-count <the number of probes the decision requires> \
  --attest-dedicated-worktree
```

`<python>` names the stages' interpreter by its path, such as
`.venv/bin/python`, spelled the same in `--python` and in the command; run
the probe with it, not through `uv run`. The release tool sets each thread
pool with `setdefault` to `min(cpu_count, 16)`, so the build runs each pool
with the environment's setting, or else that default: a build that sets none
runs with 16 on an 18-CPU host.

A start record refuses, writing nothing and launching nothing, when:

- the command differs from the stage's documented launch: another
  interpreter or spelling than `--python`, an interpreter option other than
  `-B` or `-u`, another script, or, for the smoke, any probe argument beyond
  `--census`, `--stages reform_coverage_smoke`, a positive `--batch-size`, and
  an `--export` and `--out` that name `--dataset` and `--out-dir`;
- the interpreter's path names no executable file;
- the tree has uncommitted changes, or the environment sets a variable that
  points git at another repository, index or configuration (`GIT_DIR`,
  `GIT_CONFIG_GLOBAL` and the others `GIT_REDIRECTING_VARIABLES` lists);
- the working directory differs from the repository root or holds a file the
  release tool's loaders would read before the package's own;
- the output directory already holds files;
- for the smoke: the build has no records, did not exit 0 or recorded no H5
  digest; the smoke's run, commit, lockfile, tool, interpreter, runtime, H5 or
  recorded environment differs from the build's; its batch size differs from
  the build manifest's; or a `sample_receipt.json` sits beside the H5, which
  would make the probe score the sample it describes.

An end record needs `--exit-code` and `--dataset` and takes no command or
`--out-dir`. It refuses without its start record or when the start names
another run; otherwise it writes even after the tree changed, because the
check judges it. It measures the runtime with its start's environment, so it
sees a change to the installation rather than to the shell that records it.

`expect` and `check` read the build commit's source with `git cat-file` and
refuse a commit whose probe-manifest loader, smoke gate, scoring plan or probe
departs from the source the check mirrors (`REVIEWED_COMMIT` in the tool).
Review the mirror against the new source before you move that pin.
`test_us_census_smoke_check.py` holds each mirror to the code it mirrors on the
current tree. Its test that the pins match the reviewed commit skips in a
shallow clone, as in CI, where `expect` and `check` still enforce the pins.

The check reports every failure it finds, not only the first, and accepts only
when it finds none:

- **The release.** The directory name, both manifests' build ids and the build
  time agree, and the build manifest names `PolicyEngine/microcosm` with
  `git_dirty` false. The release tool writes false there unconditionally and
  refuses a dirty worktree before it builds, so the launch records carry the
  check's own evidence of a clean tree. The national artifact records
  `microdata` as its kind, the build's dataset filename as its path, the build
  id as its revision, and a repo id. A fresh sha256 of the H5 under
  `--artifact-root` equals the artifact's, the build dataset's and the scoring
  record's. Both manifests record the smoke as skipped and agree on gate
  evidence, scoring and the calibration's thread record. The build scored
  neither the smoke nor reform validation, wrote neither file, and scored in
  three or more batches.
- **The report.** The report records a census run of the smoke stage alone
  that compared no references and completed every stage. It lists no failure
  of any kind and an authoritative pass for every probe. Its scored digest,
  household and batch counts, four package versions and Python match the
  build's. It records the probe's own source as clean, at the build commit and
  unchanged since the probe loaded it.
- **The gate file.** The build commit's manifest lists as many probes as
  `--probe-count` names. The gate passed with no failures, and each probe's
  definition equals the manifest's at the build commit. The check recomputes
  each effect from its recorded totals, and the result must equal the recorded
  effect and reach its floor. The scoring record equals the build's.
- **The pass log.** The log holds one baseline pass, then one pass per probe in
  manifest order, and each pass scored as many batches as the build did.
- **The launch records.** All four name one run, the build commit, a clean
  tree and the repository root as the working directory. Each start names the
  stage's documented command, sets no git-redirecting variable, and measured
  its runtime with its own environment; each end repeats its start's
  interpreter, lockfile, tool and runtime, measured with the start's
  environment. The smoke matches the build's interpreter, runtime and
  installed distributions (by name and version, and the listed packages'
  RECORD digests), and the microcosm packages import from the worktree's
  `packages/*/src`. The smoke ran with the build's effective thread pools,
  whose OMP value equals the one the build's calibration recorded, and with
  the build's `PYTHONPATH`, `PYTHONHASHSEED`, `PYTHONSAFEPATH`,
  `PYTHONNOUSERSITE`, `PYTHONHOME`, `PYTHONOPTIMIZE`, `PYTHONUSERBASE`,
  `PYTHONPLATLIBDIR` and `PYTHON_CPU_COUNT`. Both stages started with an absent
  or empty output directory and exited 0, and the smoke's batch size equals
  the build's. The release directory and artifact root sit inside the build's
  output directory, the smoke wrote to the probe directory, and the report
  names the H5 path the smoke records hold. The H5 hashes the same at the
  build's end, at both smoke records and at the check. The times follow the
  run, from the build's start through the manifests, the build's end, the
  smoke's start and the report to the smoke's end.

On acceptance it writes five files into the release directory, the receipt
last: the probe's report, gate file and pass log under `post_export_smoke_*`
names, a note, and `post_export_smoke_acceptance.json`. It then prints the
publisher's `--preflight-only` command (`--no-latest --tag-only`, with the five
files as `--extra-file`) and, separately, the publish command. The publisher
uploads these files but checks nothing in them, so only those printed flags
keep the publish off latest: run the commands as printed. The manifests keep `"skipped"`. Reform
validation never runs on this path, and nothing in these files certifies it.

## Measured stage times

From the September attempt, on one 128 GiB machine, under policyengine-us
1.819.0:

| Stage | Wall time | Peak memory |
|---|---|---|
| Base from raw sources (`tools/build_us_puf_support_base.py --stage all`), machine mostly free | 46 min 28 s | 72.47 GB |
| The same under contention | 1 h 24 min 18 s | 65.10 GB |
| Preflight on the fresh base | 32.58 s | 9.76 GB |
| Target compilation, to its refusal | 49.59 s | 3.40 GB |
