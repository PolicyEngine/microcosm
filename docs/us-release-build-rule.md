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
manifest and the upload's own checks. Every Route A run whose build mode is
not `skip` makes the receipt: it certifies its build, runs the release-gate
preflight, then verifies, stages and uploads the build (tracker task
3.1 · 6). A run at build mode `skip` stops at `ROUTE_A_BUILT.json`, before
the post-export checks, so it shows the build half only.

A Route A run makes two release builds on one base: the dense build, which
keeps every household and is the run's household file, then the sparse
build of `SPARSE_HOUSEHOLDS` households on the same base and compiled
targets (stages `sparse-release-dry-run` and `sparse-release`, the L0+refit
arm with `--l0-target-records`). The receipt is the sparse build's: the run
probes, certifies and preflights the sparse build, and never certifies the
dense one. `SPARSE_MAX_WEIGHT_RATIO` and `SPARSE_TARGET_LOSS_MULTIPLIERS` set
the sparse build's weight cap and per-target loss weights. Another sparse
build from a finished run is a rerun on the same `RUN_ROOT` with another
`SPARSE_HOUSEHOLDS` in `route_a.env`, which builds only the sparse stages
again; the separate
script that did this before (microcosm#1928) is retired
([tools/route_a/README.md](../tools/route_a/README.md), "The sparse national
build").

A dataset earns default status separately, when it is promoted. No build is
compared with the national release's current build while it builds: an
exact-k build (`--exact-k`) is compared with the current build at promotion,
on both builds' stored per-target results, and the release tool reads no
earlier release's diagnostics file. Every build's critical targets are held
to their own tolerances in the critical-target register, with no allowance
for improving on an earlier release (2.1 · 5). The exact-k arm takes a pool
manifest, which the release tool refuses to combine with `--base-h5`.
Main has no held-out test that compares a US national candidate with the
current build. Among the packages and tools, only the UK runtime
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
helper. Its four
`*_holdout.json` reports compare one build with outside benchmarks and never
refuse a release. So a comparison of a US national build with the current
build is made on the builds' own calibration targets, and says the build is
better on held-out cells only once a national holdout exists and has run.

Publication stays a human step. Since the US repository's switch to
`releases.json`, each build is published into its own folder of a release.
The release tool builds into `<out>/build/` and stops; the certification step
below places the build in `<out>/releases/microcosm-us-2024-national/` (or, at
the evidence tier, `microcosm-us-2024-evidence/`), writes the manifests and
prints two commands: `microcosm-publish-release-build` publishes the build
into its own folder of that release, and makes it the release's current build
in the same commit when its verification report allows it
([automatic promotion](automatic-promotion.md)); otherwise the same command
with `--promote`, given `--forced-reason "<why>"` where the report does not
allow it, makes it current. Only a build made current in the national release
is the certified default.

The SSI take-up delivery gate holds the 18-64 and 65+ recipient bands within
5% of their targets. The dense arm (`--dense-default-dataset`) fences both bands
(microcosm#566/#567); the L0+refit and `--exact-k` arms never do. A fenced
band's miss ships in the SSI scorecard and does not fail the build. The
L0+refit arm had a fence option, `--fence-ssi-adult-bands`, decided on 7
December 2026 for the sparse selection from build 12693b9db (microcosm#1928,
the sparse build Route A now makes in every run), for builds without the child disability stage
(microcosm#453): such a build cannot deliver most under-18 recipients, and a
solve that hits the 51 state SSI recipient totals, which count children, fills
that gap with adult recipients. The option went in 2.1 · 4. An L0+refit run
that should go on past those bands runs with `--checks report`, which records
their failure and leaves the build uncertified. The current default,
`populace-us-2024-spm-20260915`, carries the same child gap; the child
disability stage reached main on 18 December 2026 (microcosm#2166). `--l0-target-records` sets the L0+refit arm's
household count: the L0 penalty is searched, in at most 10 selection solves,
until the selection keeps that many households within 5%. The release takes
the count the search ends at; the 5% band is where the search stops early,
not a gate.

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
- **Its checks** run in the mode `--checks` names (2.1 · 4).
  - `enforce`, the default, stops the build at the first check that blocks,
    or at `national.end` for the checks decided there (exit 1, or 3 with the
    H5 and record written).
  - `report` runs every stage and writes every file, records each failed
    check where an enforcing build would have stopped, and exits 3 when one
    failed. A check that crashes where the build cannot go on stops it, as
    under `enforce`, once its check results are written. The certified tier
    refuses such a build for those failures, as for any recorded failure; the
    evidence tier takes it only with an owner for each failure, those
    included.
  - `skip` runs no check, writes every file, exits 0 and records
    `settings.checks: skip` in the build record. No tier certifies it.

  Two settings waive one check each and keep the build's result:
  `--allow-unpinned-feed` (the committed Chronicle feed pin and the ESI anchor
  feed) and `--allow-unaged-dollar-targets` (dollar targets compiled at a
  build period other than their fact period without aging). Each records its
  check as failed and waived. The QRF tail
  check reads the receipts that the committed list
  `us/qrf_tail_reviewed_exclusions.json` holds for the build's base dataset;
  there is no per-run list. Every other option that skipped or relaxed one
  check went in 2.1 · 4, and the build refuses it.
- **Certification** (`tools/certify_build.py <out>`) runs from the
  record: the reform-coverage smoke, reform validation, demographics and the
  holdouts on the written H5, then source coverage and take-up participation,
  then a comparison with a build of the national release, then both
  manifests. It needs the build's directory, a checkout of the build's commit
  (or of a later commit, as below), the packages the build ran on, the feed
  the build was calibrated with and, where the build staged, its staging
  credential; it needs none of the build's other raw inputs.
- **The comparison.** Certification scores the build and a build of the
  national release on the target registry compiled from the build's feed with
  its target-period options (`age_targets`, `allow_unaged_dollar_targets`),
  with `tools/score_us_release_head_to_head.py`. Every compiled target is
  scored, including any the build's `--target-surface` left out of
  calibration, but not FSA's student loan targets, which only a
  `--scf-education-debt` build compiles: the scoring tool takes no option that
  adds or removes targets. It reports each build's weighted loss and how many
  targets each fits more closely. That loss counts any miss past its 100% cap
  as 100%, so the scorecard also counts the targets each build leaves past the
  cap and lists the ones only one build does, with both builds' uncapped
  misses (`comparison.past_cap_census`, microcosm#492).
  - **Where it runs.** On the shared worker pool with the post-export checks'
    worker count, per-worker memory cap and replacement interval. A worker
    holds one household slice at a time, read from a file in the post-export
    batch directory, never the whole build, and scores the targets of at most
    one JCT tax-expenditure reform at a time, in a branch of the slice's
    simulation (before microcosm#2429 each reform built a reformed
    tax-benefit system, so this kept a worker to one). Workers
    are handed certification's policyengine-us lock check, and certification
    releases each build's frame once its slice files are written. A unit
    over the cap runs once more in a new worker, then stops certification.
    With `MICROCOSM_POST_EXPORT_WORKERS=serial` the scoring tool's own
    command scores it in a separate process, under the tool's 20 GiB check
    of that process's own peak.
  - **Measured worker memory** (2026-12-05, microcosm#1889). The national
    release's current build, `populace-us-2024-spm-20260915` (57,240
    households, so 29 slices of 2,000), was scored on the registry compiled
    from the pinned feed (`chronicle_feed.json`, Chronicle `41b2fb2`: 31,747
    targets in 14 chunks), with policyengine-us 2.145.3, on macOS. For each
    of three chunks, one new worker, handed the lock check, scored the
    build's first two slices, and the pool read its memory as the cap does,
    every 0.1 seconds. Peaks: 2.87 GiB for a chunk of 8,192 targets and no
    reform; 3.68 GiB for 7,161 targets and the SALT deduction reform; 3.53
    GiB for one target and the child and dependent care reform. All are
    under the planned cap at batches of up to 2,000 households, which is never
    below 4.0 GiB: 4.7 GiB on a 32 GiB machine and 5.3 GiB on the 128 GiB
    build Mac. On macOS the
    pool reads the process's physical footprint; on Linux it reads resident
    plus swapped memory, which can be higher (see "Worker counts on Linux"
    under "Post-export scoring"). A candidate
    build with more columns than this build has not been measured.
  - **Running time.** Scoring adds hours to certification. Each chunk runs a
    baseline simulation of every slice of both builds, and a chunk that
    holds a reform's targets also runs that reform. The one-reform rule
    gives the registry above 14 chunks where 4 would hold its targets: 10
    more chunks, each of one reform target, so about 290 more slice units for
    each build. Measured on macOS, a slice unit took 80 to 215 seconds, the
    first in each new worker the longest, since it imports the engine; the
    pool divides the units among its workers.
  - **The build it compares with** is the national release's current build
    when certification starts, or any listed build that is not withdrawn,
    named with `--reference-build <build>`, at either tier; never the build
    being certified. Offline mode (`HF_HUB_OFFLINE`) is refused, since a
    cached `releases.json` can name a build that is no longer current. Where
    its H5 records the congressional-district crosswalk it was built with,
    that must be the build's, checked before the post-export checks.
  - **The feed** is the path the build recorded, or `--ledger-facts <feed>`,
    refused unless its facts have the SHA-256 the build recorded.
  - **What is recorded.** The comparison sets no threshold. The
    certification record, `release_certification.json`, names it in its
    `comparison`: the build compared with and how it was chosen
    (`reference`), and the scorecard (`report`), which is
    `us_certification_comparison.json` in the release directory, with its
    SHA-256. Its US part's `comparison_summary` keeps each build's weighted
    loss and how many targets each fits more closely, and, under
    `input_mass`, the build's export input-mass drift table from its own
    `input_mass_parity.json`: each engine input column's class and drift, as
    ratios, against the national line's current build when the build started
    (microcosm#2088), with `reference_is_comparison_build` saying whether
    that is the build certification compares with. No threshold applies to
    it, and a build that kept no table is recorded as not evaluated. The release manifest
    declares the scorecard, and the release contract then requires the
    record to name it. The scorecard is kept in
    `<out>/certification_comparison/`, and a rerun reuses it when it scored
    the same two builds, feed, crosswalk and target options at the same
    commit.
  - **Failures.** A failure to download, check or score stops certification
    before the manifests, and is not added to `certification_failures.json`.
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
    must exist, a mismatch between the QRF tail list's receipts and the
    concentrated columns is never owned, and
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
  build's commit in `code`, which the release contract reads. The
  certification record beside them, `release_certification.json` (kind
  `microcosm_release_certification`, the record a certified UK build carries
  too), names the tier, the certifying commit (`code.git_commit`), the
  build's commit (`build_commit`), the paths changed since the build's
  (`changed_since_build`), the build's ID and its record's digest and, at the
  evidence tier, the digests of the owner registers it read.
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
  options the checks read, the 14 gate verdicts the manifests carry, the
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
  manifests name it, so a certification that stopped before then certifies
  nothing and may be rerun. Certification then runs the build checks
  (`microcosm.data.build_checks`: the release contract with its data checks)
  and records in the build manifest that they ran. If they refuse the
  build, or the certification is stopped while they run, both manifests stay
  without that record, so the scored build is kept and is not certified
  again: `microcosm-publish-release-build` runs those checks again for it,
  after a fix to the file or the contract at fault, and takes
  `--allow-incomplete-reform-validation` and `--allow-missing-staging`.
  Once they pass, it writes their record into the build manifest before it
  uploads the build, naming itself as the command and listing the overrides
  it was given with the ones certification was given.
  Certification adds that attempt to `certification_failures.json`, so until
  then the kept manifests certify nothing for a later build: its files are
  no reference. If that file cannot be written, certification removes the
  release manifest instead, so the certification is unfinished and may run
  again; if the removal fails too, its warning says to remove the release
  manifest by hand. An unfinished certification's build counts as one
  awaiting certification: at the evidence tier its failed release checks
  still make its files no reference, but at the certified tier its files are
  accepted as references until a certification records an attempt or
  finishes. Removing both manifests by hand is the only way to certify the
  build again, and that scores it again; it works only at the same tier,
  since an evidence certification needs a build whose release checks failed
  and the certified tier refuses such a build. The attempt stays in
  `certification_failures.json` after the build is published, but the
  record of the checks that upload wrote makes the build count as certified,
  so the files in its `--out` are a reference again, as the published copies
  are.
  A build refuses an `--out` that holds a build awaiting
  certification or a certified build, and checks for a certified one again
  just before it writes the H5; a failed build's `--out` may be built into
  again, so a failed build meant for an evidence certification should be
  certified before anything else is built there.
- **Staging.** Certification opens a staging run of its own where its build
  staged (the build's run id with `-certify` appended, to the build's staging
  repository), so the post-export verdicts and the manifests reach the staging
  dashboard, and a failed certification marks that run failed. The build
  manifest's `staging` block is certification's, with the build's inside it
  under `build`. Certification refuses a build whose own uploads never arrived
  before it places it, unless `--allow-missing-staging` says to go on; the
  build manifest records the override. Every build since 2.1 · 4 writes a
  complete reform validation, since no option skips it; the publisher refuses
  an older build made with `--skip-reform-validation` or
  `--skip-out-of-sample-reforms` unless `--allow-incomplete-reform-validation`
  says to go on. The publisher reads both blocks only for a build without the
  record of its checks, and takes the same flags for it.
  A build that did not stage is
  certified without staging, and `--no-staging` opts certification out where
  the build staged too, as a build may opt out; the block's reason then says
  the build staged. Certification refuses a `--staging-run-id` that names the
  build or its staging run, whose files a reopened run would start afresh.
- **A failed release gate.** A build whose terminal gates fail still writes
  its H5, its calibration weights, its #568 weight evidence and its record,
  so it can be evaluated, and exits with the check run's message (each
  blocked entry's id and lines, and the check results' path) followed by
  the "Release gates failed" line, once its record is written, with exit
  status 3, so a driver can tell it from
  a refusal or a crash and keep it. Certification at the certified tier
  refuses a record that carries release-gate failures and any build whose
  directory holds the #568 weight evidence, which only a failed build writes;
  the evidence tier certifies it once each failure has an owner. Until then
  no gate judges against it: the post-export probe refuses its directories
  as the reference. A
  record that does not read counts as a failed build's, both there and for
  the `--out` refusal. Its files may still start a later build, as its base,
  selection source or warm start, since that build's own gates judge the
  result, and the probe may score its H5. The export input-mass check
  compares the export with the national line's current build, which
  `releases.json` names (microcosm#2088), never with the base, so a failed
  build is never its reference. Input gates still stop the build where they
  fail.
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
- **Each stage's memory and CPU time.** The build run and certification each
  record, for every telemetry stage, the memory footprint of the tool's
  process and all its descendants (worker-pool processes, child interpreters
  and the emitter), read every 0.5 seconds: the largest total
  (`tree_peak_footprint_bytes`), the tool's own process's largest
  (`main_process_peak_footprint_bytes`), the largest any one descendant
  reached (`largest_child_peak_footprint_bytes`) and the largest total, at one
  reading, of the tool's own process and its largest descendant at that
  reading (`main_and_largest_child_peak_footprint_bytes`): what the tool and
  one worker held at the same moment, which the per-stage cost model keeps as
  `one_worker_peak` (tracker task 3.1 · 2). They also record the tree's
  CPU time during the stage (`tree_cpu_user_seconds`,
  `tree_cpu_system_seconds`), the number of footprint readings
  (`footprint_readings`) and the stage's elapsed time (`wall_seconds`). Each
  stage's figures also carry `linux_threads_left_out`, always `true`, which
  says that the Linux process list left out the threads that gVisor, which
  runs Modal's containers, lists as children (tracker task 5.2 · 3). The list
  has left them out since commit `ac7dd7c76`; figures recorded before then
  count each such worker once for each of its threads, and figures without
  the key may be such figures. The
  event that ends each stage carries these figures, and a running stage sends
  them so far every 60 seconds. The tool ends each stage itself to attach
  them, so the emitter records every stage end's `stage_span.closed_by` as
  null (the build ended the stage) rather than naming what ended it. The build
  record keeps the build run's stages,
  and both manifests' `stage_resource_use` block lists the build run's stages
  and then certification's. The build run's last stage (`write_calibration_npz`,
  open while the record is written) and certification's `manifests` stage end
  after what they write, so their figures are in telemetry only. The
  local-area tool (`tools/build_us_acs_local_release.py`) records its stages
  the same way, keeps them in its checkpoint's `stage_resource_use.json`, and
  `package` writes them to both manifests. The ACS staging tool
  (`tools/build_us_acs_multispine_base.py`) records its six steps the same
  way, and its summary's `stage_resource_use` block lists the five that end
  before the summary is written. Its last step, `export`, is open while the
  summary is written, so its figures are in telemetry only. The local-area
  tool's `finalize` copies the staging summary into its finalized summary
  (`--out-summary`), so that file holds the staging run's block too; the
  local-area run's own stages are in its manifests. They are run metadata,
  like `timing`: no data output and no digest of one changes with them. The
  staging summary's own bytes and sha256 therefore differ between two runs
  with the same inputs, so compare two staging summaries with
  `stage_resource_use` left out.
  `microcosm.build.stage_resource_use` says how each figure is read on macOS
  and Linux.
- **Drivers.** Route A (`tools/route_a/route_a.sh`) certifies every build
  whose build mode is not `skip` into the national release, runs the
  release-gate preflight, verifies, stages and uploads it, with the builder's
  own token (tracker task 3.1 · 6); a rerun on the same `RUN_ROOT` keeps the
  accepted build and does not hash its raw inputs again. Its release stage
  accepts a build that failed its release gates (exit 3), which it certifies
  with `--checks report`, so the build is staged with a failed verification
  report and not uploaded. It no longer certifies at the evidence tier:
  `--certify`, `ROUTE_A_CERTIFY`, `ROUTE_A_CERTIFY_TIER=evidence` and
  `ROUTE_A_EVIDENCE_FAILURE_OWNERS` are refused. The exact-k ladder launcher's receipt carries the
  command that certifies its build into the national release.

## Infant support (microcosm#1888)

The national release's youngest population target is the PEP 0-4 band, so
calibration can move weight between ages 0 and 4 without missing a target. On
`populace-us-2024-spm-20260909` age 0 weighed 2.751M against PEP V2024's
3,615,598 (0.76), on 1,689 person records with a Kish effective sample size
(ESS) of 232, and a newborn-credit poverty analysis on that file rested on an
effective 35 poor-infant records. The infant-support signal
(`us_runtime/infant_support.py`, entry `us_national_infant_support`) grades
the weighted count before certification and records the support beside it.

The build grades it in the terminal batch, on the export frame at the final
household weights mapped to persons, and records it in the build record
(`infant_support_gate`, schema 7). During certification, `_build_manifests`
writes `gates.infant_support_signal` in `build_manifest.json` (including
failures) and `build.infant_support_signal` in `release_manifest.json`.
The final build-folder layout moves the release manifest's signal to the
top-level key `infant_support_signal`. Both manifests include the following
details.

- the age-0 person records, those with a positive weight and those with a
  weight of at least 1;
- the weighted age-0 persons and, when the calibrated target surface carries
  the national PEP age-0 population target, its name, value and the ratio
  (`age_0_target.status` is `present`), or `absent` when it does not;
- the age-0 persons' ESS, the same ESS on the base frame at its
  pre-calibration weights and their ratio, and the number of records holding
  half the age-0 weight.

The pass rule grades the count alone, with one threshold, which the entry
declares (`age_0_target_relative_tolerance`) and the battery routes to the
gate: only when the target is on the surface, the weighted age-0 persons are
within 2% of it. Without the target the count is
recorded, not graded. The target is the compiled national `census_pep`
resident-population target at ages [0, 1), found by its metadata or by its
name (`census_pep.cy2024.national_resident_population_age.age_0.population`).
The build passes the release year as `period`, so the gate requires a match
on the `cyYYYY` in the name or, for a metadata-only target, on `spec.period`.
The gate fails if a target's metadata or period contradicts its matching
name or if more than one target matches the release year.

The ESS figures are recorded as information and do not fail the signal: the
count check is the one that addresses the weighted count, which is what
microcosm#1888 is about, and that issue's acceptance check (ask 3) is national
age 0 within 2% of PEP, with the age-0 ESS printed beside the count. For
reference, the default release's age-0 ESS is 232 and the 2026-11-27 national
build's (`populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z`, 7,540
age-0 records) is 1,476.

A failure joins the release-gate failures, so only the evidence tier, with an
owner for the line, certifies such a build. A sample build records the failure
and goes on, since it fits the count with about a twentieth of the full file's
age-0 records. The dry run lists it among the gates it cannot preview.

## What stands between main and that build

A from-scratch attempt ran on main at `51c314382` on 15 and 16 September 2026
and reached no release. The causes below were re-read on main at `d1196af10`.
The engine lock that also blocked it is fixed. Main resolved policyengine-us
2.2.1, policyengine-core 3.32.5 and spm-calculator 1.0.0 from microcosm#936,
and resolves policyengine-us 2.145.3, policyengine-core 3.36.1 and
spm-calculator 1.1.0 for the next national build
([runbook](national-build-runbook.md)).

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

The `--exact-k` arm waited on a reviewed feed re-pin. Chronicle fixed
chronicle#277 in `b571381f` (merged 28 September 2026 in `0ca1c0d6`), and
`us/chronicle_feed.json` pinned Chronicle `41b2fb2b`, which does not contain
the fix (a later cherry-pick on an older base). Since 30 November 2026 it pins
Chronicle `13294b93` (microcosm#1760), which contains the fix. The
`--exact-k` arm has not been run on that pin yet. A build from a newer main commit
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

**24 December 2026:** the preflight's check run takes its `--checks` mode
(2.1 · 4). `enforce`, the default, grades every check, then stops its one
stage when a `release_blocking` entry fails; `report` grades every check and
stops at none. Both give the same report and exit code. `skip` grades every
check `SKIPPED`, exits 0, and writes `<report stem>.check_results.json` with
its part finished and no stages.

**22 December 2026:** the preflight's seven checks are entries of
`us/checks.json`, in its `release_check_preflight` part, and the preflight
decides them through a check run that records them without stopping
(microcosm#1585 item 11). Its exit codes, statuses and report are unchanged.
With `--json-out`, it also writes the checks' results beside its report, as
`<report stem>.check_results.json`. The capital-gains own-tail check is graded
on every run, and is listed in the report on a new-lineage run only, as
before; with a selection source its failure also fails the selection
carryover check.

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

## Target compilation in the worker pool

The release build compiles its targets with one policyengine-us simulation
per household batch of the staged frame (`_batch_target_columns`). The
simulation computes one household column per target; then, for each JCT
tax-expenditure reform the reform cache does not hold (11 in a national
build), a temporary branch of it with the reform's variable set to zero
computes household `income_tax` (`_jct_branch_income_tax`, microcosm#2429).
The build, and its export audit (`--audit-export-targets`), run the batches
in the shared worker pool (`microcosm.build.worker_pool`, tracker task
2.3 · 1) when the machine has room; every other caller of
`_materialize_target_frame_and_rows` runs them in its own process, as
before.

- The build process writes each household batch once to its own file, with
  the SHA-256 of its bytes (`microcosm.build.us_runtime.household_batch_files`,
  which post-export scoring uses too), in a directory of its own inside
  `target_compilation_batches/` in the build's `--out`. It removes the
  directory when compilation ends or raises, or when the interpreter exits.
  The next compilation in the same `--out` removes a directory that an
  attempt that was killed left there, and nothing else.
- A unit is one batch, with every reform the cache does not hold
  (`target_compilation_units` in
  `microcosm.build.us_runtime.target_compilation_pool`). A worker reads the
  batch from its file and runs the serial loop's own per-batch code on it.
  It reads policyengine-us's own current-law system, which policyengine-us
  builds when it is imported, and builds no system: each reform's branch
  shares the batch simulation's.
- The build process takes each unit's values in unit order, as the serial
  loop does: it adds the unit's household columns to the target rows,
  keeping only the base `income_tax` for every household (tracker task
  2.4 · 4), and places each reform's `income_tax` at the batch's households'
  positions. Once every unit is placed it writes each reform's values to the
  reform cache, as the serial loop does once its last batch is done, so a
  compilation stopped before then writes no reform to the cache, and the
  next attempt compiles every one again. Reform values the cache holds make
  no branch. The target frame, the target rows, the registry and the
  compilation record are byte-identical to the serial loop's, apart from the
  record's `target_compilation_workers` block, whose `units` is
  `{"batches": n}`.
- An exception in a unit is returned to the build process with the unit's
  result. The build process raises the first one in unit order with the
  serial loop's exception class and message, chained to the worker's
  traceback; a class it cannot rebuild becomes a `RuntimeError` naming it.
  A worker that runs out of memory raises `MemoryError`, and its unit runs
  again in a fresh worker; a unit that fails on every attempt raises
  `WorkerPoolUnitError`.
- Workers inherit the build process's environment, its thread variables
  included; the pool adds the build process's policyengine-us lock-check
  record, as post-export scoring's does. A worker is replaced only when its
  memory footprint goes over its cap.
- `MICROCOSM_BUILD_ENGINE_WORKERS` sets the workers
  (`plan_target_compilation_workers`, Anthony's decisions of 5 December
  2026). Since task 2.6 · 5 (Anthony, 9 December 2026) the pooled-stage
  planner (`microcosm.build.pool_planner`) plans the pool when compilation
  starts, as stage `pooled_target_compilation`, by the formula below. The same
  variable sizes the input runs' pools (next section), each also planned by
  the planner when it starts:
  - Unset, blank or `auto`: when compilation starts, room is the memory
    budget less the build process's memory footprint and what it keeps
    until compilation ends (Anthony, 10 December 2026): the base household
    `income_tax` column and one per requested JCT reform (households × 8
    bytes each, about 34 MB for a national build's 11 reforms), 1 GiB for
    the target rows and 1 GiB for results waiting. The target rows keep only
    nonzero values, so their size is known only when compilation ends; a
    build whose rows outgrow the 1 GiB relies on the pool's wait for free
    memory below. Workers are min(cores − 1, ⌊room ÷ W⌋, the units whose results
    fit in that 1 GiB), at least one, with W the largest worker peak the
    cost model holds for the stage at the run's batch size plus 25% (a
    sample build reads its own fraction's entry first, then the full-size
    one). For batches of up to 2,000 households that is 6.4 GiB, from the
    5.11 GiB measured on 16 December 2026; for larger ones, which no build has
    measured, it is post-export scoring's interim figure, 8 GiB. At 2,000 a
    32 GiB machine runs 1 worker: compilation starts with about 11.9 GiB
    taken by the build process and the columns and rows above, which leaves
    12.1 GiB of the 24 GiB budget.
    A unit's result is (targets + requested JCT reforms) × the batch's
    households × 8 bytes, about 98 MB for 6,102 targets and 11 reforms at
    2,000 households, so at most 10 units run or wait with a result at once
    at that batch size (4 at 5,000), and no more workers start than that.
    The build process frees each unit's result before it asks the pool for
    the next, so the results it holds are only those waiting. A batch whose
    one result is over 1 GiB (above about 22,000 households at 6,102 targets
    and 11 reforms) still runs one unit at a time, and that result is held
    beyond the 1 GiB. With no room for one worker,
    or a footprint that cannot be read, compilation runs in the build
    process, as before, and the build prints why.
  - A positive whole number: up to that many workers, whatever the planner
    would plan. The limit on units at once above still holds, so no more
    workers start than it allows: a count of 12 runs at most 10 workers at
    2,000-household batches. `serial`: every pass in the build process, as
    before. Anything else stops the build as it starts, before it compiles
    any target.
  - Each worker is capped at max(W, room ÷ workers) of memory footprint.
    Cores and the budget are post-export scoring's: the usable cores, at
    most `--max-cores` (`MICROCOSM_MAX_CORES`), and `--memory-budget`
    (`MICROCOSM_MEMORY_BUDGET`), 0.75 of memory by default.
  - New units and worker starts wait while the machine's free memory, less
    what busy workers may still grow by to reach W, is below W, as in
    post-export scoring (below; tracker task 2.6 · 3, Anthony's answer of
    9 December). The build prints one line naming target compilation when
    a hold starts and one when it ends.
- The build prints the plan and sends it to telemetry as the
  `target_compilation` stage's details (the export audit's as
  `post_export_audit`'s), and, once the pool has closed, the plan, the units
  and the pool's report again, from which the stage cost model's reader
  reads the pool's worker peak (tracker task 2.6 · 5).
  `calibration_diagnostics.json` records it under
  `build.target_compilation.target_compilation_workers`, with the units and
  what the pool did: worker starts, units completed, failed attempts, the
  most live workers, the peak worker memory, the workers stopped over their
  cap, and the holds for free memory, the seconds held, the lowest
  free-memory reading and the units sent while held. The build record
  (`manifest.dropped`) and the build manifest (`gates.target_compilation`)
  hold copies of the same record;
  `tools/compare_us_sample_builds.py` ignores the block in all three as run
  metadata.

## Input runs in the worker pool

Before calibration the release build runs policyengine-us over every
household five times, one run after another, each over the frame the run
before it left: December SSI candidate amounts (`uncapped_ssi`), the ACA
source inputs, Medicaid eligibility, SNAP eligibility and the
other-health-insurance premiums. After calibration it measures December SSI
and Medicaid eligibility again, reusing the first runs' values for
households whose inputs did not change; when that reuse is refused or its
check fails, the run goes again over the whole export frame. The build runs
each of these runs, and each whole-frame rerun, in the shared worker pool
(tracker task 2.3 · 2) when the machine has room. Reruns over the
households whose inputs changed, which the reuse hands over at most one
batch at a time, a dry run (`--dry-run-gates-report`, which creates
nothing under `--out`), and every other caller (the local-area build among
them) run the batches in their own process, as before.

- Each run's per-batch work is one function of the batch frame (in the
  release tool, and `modeled_premium_batch` in
  `microcosm.build.us_runtime.other_health_insurance`). It builds a fresh
  engine on the batch, checks it for population-aggregate variables,
  releases it and returns the batch's values with the IDs of its people,
  tax units or SPM units. The run places each batch's values at those IDs
  in its full table, in batch order, so the outputs are byte-identical
  whether the batches ran in the build process or in the pool.
- With the pool, the build process writes the run's household batches once
  to files, with the SHA-256 of their bytes, in a directory of the run's
  own inside `input_run_batches/` in the build's `--out`, and starts one
  pool for the run; each unit is one batch. The directory goes when the run
  ends or raises, or when the interpreter exits; the next run in the same
  `--out` removes a directory that an attempt that was killed left there,
  and nothing else. The other-health-insurance run builds one
  PolicyEngine-US adapter, and each worker keeps its own copy for every
  batch it runs.
- An exception in a batch is returned to the build process, which raises
  the first one in batch order with the class and message the run in the
  build process would have raised, chained to the worker's traceback. A
  worker that runs out of memory raises `MemoryError`, and its batch runs
  again in a fresh worker; a batch that fails on every attempt raises
  `WorkerPoolUnitError`. Workers inherit the build process's environment
  and get its policyengine-us lock-check record, as compilation's do, and
  are replaced only when over their cap.
- `MICROCOSM_BUILD_ENGINE_WORKERS` sets each run's workers
  (`plan_input_run_workers` in `microcosm.build.us_runtime.input_run_pool`,
  Anthony's decisions of 5 and 7 December 2026). Since task 2.6 · 5 the
  pooled-stage planner plans each run's pool when the run starts, as a
  stage named after the run (`december_ssi_amounts`, `aca_source_inputs`,
  `medicaid_eligibility`, `snap_eligibility`,
  `other_health_insurance_premiums`; a rerun after calibration as its run),
  by the formula below:
  - Unset, blank or `auto`: when the run starts, room is the memory budget
    less the build process's memory footprint and 1 GiB for the run's
    results. Workers are min(cores − 1, ⌊room ÷ W⌋, the run's batches), at
    least one, with W the largest worker peak the cost model holds for the
    run at its batch size plus 25%. For batches of up to 2,000 households
    that is 1.6 GiB (December SSI) to 2.9 GiB (the other-health-insurance
    premiums), from the 16 December 2026 release; for larger ones, which no
    build has measured, it is post-export scoring's interim figure, 8 GiB.
    With one batch, no room for one
    worker, or a footprint that cannot be read, the run stays in the build
    process and the build prints why.
  - A positive whole number: up to that many workers, at most one per
    batch. `serial`: every run in the build process, as before. Anything
    else stops the build as it starts.
  - Each worker is capped at max(W, room ÷ workers) of memory footprint,
    with the same cores and budget as compilation.
  - New batches and worker starts wait while the machine's free memory,
    less what busy workers may still grow by to reach W, is below W, as in
    compilation and post-export scoring. The build prints one line naming
    the run when a hold starts and one when it ends, and the run's `"pool"`
    record adds the holds, the seconds held, the lowest free-memory reading
    and the units sent while held.
- The build prints each run's plan and sends it to telemetry in the run's
  stage (`ssi_take_up`, `source_inputs`, `medicaid_take_up`,
  `snap_state_take_up`, `other_health_insurance_inputs`, and
  `take_up_final_diagnostics` and `medicaid_final_diagnostics` for the
  reruns) before any batch runs, and a pooled run's plan and what its pool
  did once the pool has closed. `calibration_diagnostics.json` records
  every run's `{"plan": ..., "pool": ...}` (`"pool"` is `null` for a run in
  the build process) under `build.input_run_workers`, keyed by the run's
  name (a rerun's with `_after_calibration` added).
  `tools/compare_us_sample_builds.py` ignores that block as run metadata.

## Post-export scoring

The reform-coverage smoke, reform validation and demographics score the written
release H5 through one household-batched scorer
(`_HouseholdBatchedPostExportScorer` in
`tools/build_us_fiscal_refresh_release.py`, microcosm#956). Each used to build
one Microsimulation over the whole file. All three record and do not gate: a
smoke probe below its floor is listed in `reform_coverage_smoke.json`, and
certification goes on (microcosm#2088). An error while any of them scores still
stops certification.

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
  export H5 itself, until the scorer closes. The comparison later keeps each
  build's household slice files in a directory of its own there, while that
  build is scored. Placing a build for certification removes the directories
  a killed attempt left there and keeps anything else, so two certifications
  of one `--out` must not run at once.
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
  - The shared pass runs when the first stage starts: the smoke. The build
    telemetry's time for that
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
  certifying process, over the results. The pooled-stage planner
  (`microcosm.build.pool_planner`, tracker task 2.6 · 2) sizes the pool
  when certification starts, from the memory budget and two figures for
  `post_export_scoring` in the per-stage cost model
  ([`docs/stage-cost-model.md`](stage-cost-model.md)): P, the
  certifying process's peak, and W, one worker's peak. Both are read for
  the batch band of the largest household batch the build recorded
  (`--maximum-microsim-batch-size`, read from its scoring plan): batches of
  up to 2,000 households, which Route A's builds use, or larger batches, a
  whole-file batch or a size not recorded. The planner plans a measured
  figure 25% above it (Anthony, 7 December). For batches of up to 2,000
  households, P is 5.4 GiB and W is 4.0 GiB, from the 4.30 GiB and 3.21 GiB
  that the certification of 16 December 2026 of a dense build, of 345,942
  households, measured. A sparse build's certification reads the same
  entry, since the model keeps its entries apart by batch size, not by
  household count, and is planned with them. No full-size
  certification has run larger batches, so those keep the stage's interim
  figures, tracker decision 1.4 · 6's with the memory figures Anthony set on
  30 November and 1 December: P is 6 GiB and W is 8 GiB.
  - `MICROCOSM_POST_EXPORT_WORKERS` unset, blank or `auto`: at most
    min(cores − 1, ⌊(budget − P) ÷ W⌋) workers, held to the room beside the
    comparison's two processes (microcosm#2355):
    ⌊(budget − 10.5 GiB) ÷ W′⌋, where 10.5 GiB is the two processes'
    planned peak and W′ is a comparison worker's 5.3 GiB, or W where W is
    larger; at least one. "Workers for the comparison" below gives the
    figures. At 2,000 that is 2 workers on a 32 GiB machine and 16 on the
    18-core, 128 GiB build Mac; at the release tool's default 5,000, with
    the interim figures, 1 and 10.
    Cores are the CPUs the process may run on, limited by a cgroup CPU
    quota and by `--max-cores` (`MICROCOSM_MAX_CORES`); the budget is
    `--memory-budget` (`MICROCOSM_MEMORY_BUDGET`), 0.75 of memory by
    default (decision 1.1 · 2), and memory is the machine's, limited by a
    cgroup memory limit, or a Modal stage container's request
    (`microcosm.build.host_resources`, tracker task 1.8 · 1). When P and one
    worker do not fit within the budget, certification refuses before it
    places the build or loads the H5. With the default budget, that is a
    machine under about 12.5 GiB (batches of up to 2,000 households) or
    18.7 GiB (larger batches). The smallest machine for certification is
    still 16 GiB. The comparison runs two large processes: the certifying
    process, and the scoring tool's own, which loads each build. On
    16 December the two held 9.2 GiB at the last reading before the
    comparison's workers started. A 12.5 GiB machine's budget is 9.4 GiB, so
    there the first worker would take certification past it, and Route A
    would stop certification hours in.
  - A positive whole number: that many workers (`1` is one worker, a process
    of its own), whatever the planner gives, even when they do not fit
    within the budget; `serial`: every pass in the certifying process, as
    before. Anything else stops certification at the same point, and so,
    whatever the setting, does a cost model entry for post-export scoring
    that is not a pooled stage's or that records a peak of 0 bytes.
  - Each worker is replaced after 2 units and capped at
    max(W′, (budget − the larger of P and 10.5 GiB) ÷ workers) of memory
    footprint, where W′ is the larger of W and 5.3 GiB, for the planner's
    count and for a count set by hand, since the comparison runs on the same
    caps; a worker over its cap is killed and its unit runs again in a fresh
    worker.
    No more workers start than a pool run has units.
  - New units and worker starts wait while the machine's free memory is
    too low (tracker task 2.6 · 3, Anthony's decisions of 7 and 8
    December). Before the pool gives a worker a unit, new or run again,
    and before it starts a worker, first start or replacement, it reads
    free memory (as above: psutil's available memory, limited by a cgroup
    limit or a Modal stage container's request) and takes from it what
    each worker starting or running a unit may still grow by: W less the
    worker's footprint read then, never below zero. While what is left is
    below W, the unit or start waits; the pool checks again when a worker
    sends a result or exits, and at least every half second. When no
    worker is starting or running a unit, the next unit goes out anyway,
    so scoring never stalls: at worst it runs one unit at a time. Units go
    to idle workers before new workers start. Certification prints one
    line when a hold starts and one when it ends (a hold ends when the pool
    next finds room or when the run ends; a moment with nothing to hand out,
    such as every worker busy or the last units running, leaves it on), and
    the `execution`
    record holds `planned_worker_peak_bytes` (W) and, in its `report`, the
    holds, the seconds held, the lowest free-memory reading and the units
    sent while held.
  - Certification prints the plan: the workers, the batch size, P and W and
    where each came from, the planned peak beside the budget, the
    comparison's two figures and its planned peak with the same number of
    workers beside the budget, and each worker's cap. Both manifests
    hold the same in certification's resource plan
    (`resource_plan.certification.post_export_workers`, whose `comparison`
    block holds the comparison's two figures, with the machine,
    the budget and the core limit beside it, tracker task 1.8 · 4), and the
    `execution` record holds what the pool did. `tools/probe_us_post_export.py`
    reads the same setting the same way, with W for its `--batch-size`, and
    its report holds its resource plan.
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
    same text. A changed batch file raises `HouseholdBatchFileError`. A unit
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
    The planner sets no thread variables, so each worker runs the certifying
    process's thread counts. Fewer threads per worker can change scored
    values: in Linux containers on 7 December 2026 (numpy 2.4.6, OpenBLAS
    0.3.31), policyengine-core's tax-scale products gave different bytes at
    different OpenBLAS thread counts on x86_64 (emulated on an arm64 Mac;
    on arm64 every case matched) for vectors of 50,000 entries or more.
  - The manifests' `post_export_scoring` block records how scoring ran under
    `execution`: `{"mode": "serial"}`, or the pool's settings, how the worker
    count was chosen, the plan's memory and core readings, the number of
    reform units, each baseline pass run in the certifying process (its
    label, keys, wall and CPU time, and error if it raised), that process's
    memory footprint when the workers started, why the shared pass fell back
    if it did, and the report of every pool the scorer ran
    (worker starts, failed attempts, peak worker memory). That record is run
    metadata, outside every output comparison (decision 1.1 · 1).
  - Workers for the comparison: once a build's household files are written,
    the comparison runs the post-export workers beside two large processes,
    the certifying process and the scoring tool's. The two held about 8.4 GiB
    together in the certification of 16 December 2026 of a dense build, of
    345,942 households. A comparison worker needs up to 3.7 GiB on a Mac
    (3.68 GiB is the largest measured, scoring two 2,000-household slices of
    the national release's current build, which a sparse build's comparison
    scores as well) and 4.4 GiB on Linux (see the next point). A sparse
    build's two processes have not been measured. The planner plans the two
    processes at 10.5 GiB and a comparison worker at 5.3 GiB, each 25% above
    its measured figure, with the 0.7 GiB for Linux added as it is
    (`POST_EXPORT_SCORING` in `microcosm.build.pool_planner`,
    microcosm#2355), and plans no more workers than fit beside the two
    processes. The count that fits is ⌊(budget − 8.4 GiB) ÷ w⌋, at least
    one, where w is 3.7 GiB on a Mac and 4.4 GiB on Linux. With batches of
    2,000 households and the default budget:

    | Machine | Planned | Fits on a Mac | Fits on Linux |
    |---|---|---|---|
    | 16 GiB | 1 | 1 | 1, which can be 0.8 GiB over |
    | 18 GiB | 1 | 1 | 1 |
    | 24 GiB | 1 | 2 | 2 |
    | 32 GiB | 2 | 4 | 3 |
    | 64 GiB, 16 cores | 7 | 10 | 9 |
    | 128 GiB, 18 cores | 16 | 17 | 17 |
    | 128 GiB, 32 cores | 16 | 22 | 19 |

    A build made before the planner counted the comparison's two processes
    (microcosm#2355) is certified at its own commit, whose planner counts
    only the certifying process beside the workers: set
    `MICROCOSM_POST_EXPORT_WORKERS` as that commit's copy of this rule says.

    The count is cautious: it puts every worker at its largest at the same
    time. In the December comparison, 8 workers and the two processes held at
    most 27.6 GiB, where this sum gives 37.8 GiB. But the 8.4 GiB is a Mac's
    reading, with nothing added for Linux. A 16 GiB machine has little to
    spare: one worker at its largest takes the comparison to about the whole
    12 GiB budget on a Mac, and to 12.8 GiB on Linux. So can loading the
    second build, when the scoring tool reaches 6.2 GiB beside a certifying
    process of up to 5.7 GiB. If a 16 GiB machine runs nothing else, a larger
    `MICROCOSM_MEMORY_BUDGET`, such as 13GiB, leaves room.
  - Worker counts on Linux: the measured figures come from a Mac. On Linux
    a worker's memory is read differently (resident plus swapped memory),
    and may be about 0.7 GiB higher (an estimate). A unit whose worker goes
    over its cap twice stops certification or the build. So on Linux a worker
    needs a cap of its measured figure plus 0.7 GiB. Check a count set by hand
    as well, if it was chosen for a build commit without the December 2026
    figures: there each worker's cap was at least 6 GiB at batches of 2,000
    households, and it now follows the measured figures, such as 5.36 GiB for
    7 certification workers on 64 GiB.
    - Certification needs about 4.4 GiB per worker, because its largest
      measured worker is the comparison's, 3.68 GiB (a reform pass reached
      3.21 GiB in December). The planner caps each certification worker at no
      less than 5.3 GiB, the comparison worker's planned figure.
    - Target compilation's cap is never below 6.4 GiB, above the 5.8 GiB it
      needs.
    - An input run can get too little on a machine with many cores for its
      memory: SNAP eligibility's 8 workers at about 2.0 GiB on 32 GiB with
      16 cores, where each needs about 2.3 GiB. With the default budget this
      starts at about 7 usable cores on 32 GiB, 12 on 48 GiB, 18 on 64 GiB,
      28 on 96 GiB and 30 on 128 GiB. From there, set
      `MICROCOSM_BUILD_ENGINE_WORKERS`. It sets target compilation's workers
      too, and a count set by hand is not held to the budget: 5 workers would
      suit SNAP eligibility on 32 GiB, and would plan target compilation at
      43.8 GiB against a 24 GiB budget. So set the count that target
      compilation gets by itself, at most 10 and about
      ⌊(budget − 11.9 GiB) ÷ 6.4 GiB⌋: 1 on 32 GiB and 5 on 64 GiB. The input
      runs then take longer. The measured figures are in
      [`docs/stage-cost-model.md`](stage-cost-model.md).
    - A base or release build on 24 GiB needs a larger budget than the default
      18 GiB, whatever its worker counts: steps without a pool reached about
      19 GiB in December. On a machine that runs nothing else, set
      `MICROCOSM_MEMORY_BUDGET=20GiB`; the count above is then 1.
  - Where post-export scoring's interim figures come from (of these, only
    those for batches of more than 2,000 households are still used): 1.4 · 6
    set 5 GiB per worker and 3 GiB for the certifying process from reform
    passes over 2,000-household batches in November (about 3.5-4.7 GiB over
    two; the December certification's largest was 3.21 GiB). In the export
    probe at the release tool's default of 5,000 households per batch (28
    November, a 12% subsample of a published file), one reform pass, the
    smoke's `state_income_tax@2024` reform, reached 5.93 GiB in a worker, and the
    certifying process's footprint was 4.05 GiB when the workers started;
    Anthony raised the figures to 8 GiB and 6 GiB. That probe measured 24 of
    the 108 reform units; reform validation's did not run, because its
    baseline pass stopped on the file's `SPMInputError`. Review then pointed
    out that Route A's builds use 2,000-household batches, where 8 GiB is
    above anything measured; on 1 December Anthony set 6 GiB per worker for
    batches of up to 2,000 households, about 1.3 GiB above 1.4 · 6's
    largest reading at that size. The reform pass that reached 5.93 GiB at
    5,000 has not been measured alone at 2,000.
  - The certifying process's interim 6 GiB, for larger batches, applies
    while workers run, after
    its baseline engines are released; its peak during the baseline passes
    is the serial scorer's, with no worker running. Freed memory is not
    always returned to the system. The execution record reports the
    process's footprint when the workers start, so a run shows how it
    compares with the planned figure. A measured P, as for batches of up to
    2,000 households, is that process's largest peak over the
    post-export stages, its baseline passes included, plus 25%. That can be
    above its footprint while the workers run, so the planner may plan fewer
    workers than fit, never more; Anthony kept that figure on 8 December
    2026, and the printed plan and a refusal say what it covers. Reporting
    the process's peak while the workers run is microcosm#1968.
- Each batch engine's dataset holds the release year through the last year
  its pass's keys read (`_score_post_export_batches` passes it as
  `through_year`), at most 2027 in today's plans. Reform validation and the
  reform-coverage check read up to 2027. The holdouts and demographics read
  2024 alone, but the merged baseline pass scores their keys with the other
  consumers', so its datasets run through 2027; their own baseline passes
  (after the merged pass fails, or for a consumer opened again) hold 2024
  alone.
  policyengine-us builds each later year from the year before, so while a
  pass's last year is no later than policyengine-us's last CPI-U year (2036
  in policyengine-us 2.180.7), each year kept holds the same inputs as that
  year of the projection to the last CPI-U year. The scored values are the
  same as long as no formula a pass computes reads a year after its last key
  year: `test_forward_reads_match_the_reviewed_engine_sources` lists the
  policyengine-us formulas that read a later period, and the engine test
  compares the scored bytes with the projection's. The
  build's own simulations hold `PERIOD` alone: the five in-build sites
  (target frame, whose batch simulations' branches score the JCT reforms, ACA
  source inputs, Medicaid, SNAP and December SSI) ask
  `_dataset_from_frame(..., through_year=PERIOD)`. Medicaid is the exception:
  it asks for 2026, because it also reads who passes a state's buy-in for
  workers with disabilities that year. `through_year` has no
  default, so every caller names the last year it reads.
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

Target compilation's JCT tax-expenditure reforms (`_jct_branch_income_tax`,
microcosm#2429) build no reform system: each is a temporary branch of the
batch's current-law simulation, made after the batch's base target columns,
with `set_input` of zeros for the reform's variable. The branch keeps the
values the simulation stored before it first stored that variable, or first
read its default, and calculates the others again, so it scores what a new
simulation given a reform that replaces the variable's formula with zero
scores; the function's
docstring gives the reasons, read from policyengine-core 3.43.0 and
policyengine-us 2.180.7. The branch shares current law's
behavioral-response parameters, and has no `baseline`. It refuses, at every
batch count, a baseline-branch reader it calculated itself; one the batch
simulation calculated before the branch, and the branch kept, is current
law's, as a `baseline` gives it. In the engine tests the branch keeps none:
calculating the Medicaid relative cost index stores `salt_deduction` first,
so a branch for the SALT reform drops the index the batch simulation held,
and is refused when it calculates the index again. The batch refuses to branch for a reform
whose variable the simulation has not calculated, because policyengine-us
2.180.7's IRA formulas count a value set on a branch as supplied: they agree
with the reform only when the simulation calculated
`traditional_ira_contributions` first. The base columns calculate household
`income_tax`, which calculates every reform's variable, so a build never
meets that refusal; the engine tests compare each shipped reform with a
simulation given the zero-formula reform, byte for byte, on a fixture with a
dependent's IRA deduction.

Tests pin the watched lists against the installed engine's formula sources,
exercise each guard on a real engine, and compare the shipped baseline plans
(22 smoke keys, 75 validation keys and 1 demographics key), served from the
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
dense result, an L0 selection) shares every table's memory with it, so the
tables are freed only once both the target frame and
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

## Sampling a base H5 for the 5% national run

The 5% national run runs the national release on a sample of a full base H5
(`tools/build_us_puf_support_base.py`'s output) instead of the whole base, so
a change can be run, and compared with the release before it, in hours.
`tools/sample_us_base_households.py` writes that sample and its receipt:

```bash
uv run --no-sync python tools/sample_us_base_households.py \
  --base /path/to/base-out/base_populace_us_2024_puf_support.h5 \
  --out /path/to/base-sample
```

It defaults to `--fraction 0.05` and `--seed 0`, keeps the base's file name
unless `--dataset-filename` gives another, and writes `sample_receipt.json`
beside the sample (receipt `kind` `us_base_source_household_sample`). It reuses
the export sampler's reader, rules, draw and post-write check, with these
differences:

- A base holds each source household in two or three copies sharing
  `household_source_id`: the ASEC record, its PUF tax-detail copy and, on
  some, the capital-gains copy, told apart by `household_support_clone_index`.
  The draw's unit is the source household, which enters with every copy.
- Source households are grouped by `source_year` and by whether they have a
  capital-gains copy. Every copy of a drawn source household is scaled by its
  group's one factor, so each group's weight total is kept and the weight
  ratios between its copies are unchanged.
- The export sampler's two rules keep source households whole at their source
  weights: every carrier of a probe expecting fewer than 30 sampled carriers,
  and every carrier holding at least twice the weighted amount one sampled
  carrier stands for. A copy's amount counts at that copy's own weight. The
  second rule also checks `long_term_capital_gains_before_response` and
  `short_term_capital_gains` together.
- The base's root attributes are copied onto the sample. The release checks
  the congressional-district crosswalk attributes on every run (against the
  packaged crosswalk unless `--congressional-district-vintage-crosswalk`
  names another) and refuses a base without them, and the writer sets none.
- The receipt keeps the export sampler's layout where the meaning is the
  same: `strata` holds the groups and `certainty` the kept source households.
  A count named `source_households` counts source households, and one named
  `households` counts base households.

The sample is diagnostic input, not a base to publish from.

## Running the release on a base sample

`--sample-receipt` runs the national release on that sample. Pass the
sample as `--base-h5` and its receipt beside it:

```bash
uv run --no-sync python tools/build_us_fiscal_refresh_release.py \
  --base-h5 /path/to/base-sample/base_populace_us_2024_puf_support.h5 \
  --sample-receipt /path/to/base-sample/sample_receipt.json \
  --ledger-facts /path/to/facts.jsonl \
  --out /path/to/sample-build \
  --no-staging
```

The build reads the receipt before it starts and refuses a receipt of another
kind or schema, and an H5 whose SHA-256 is not the receipt's sampled H5.
After loading the H5 it refuses a household count other than the receipt's.
It differs from a full build in these ways:

- Targets. The target surface is `national_state`, and another
  `--target-surface` is refused. After the targets are materialized, a state
  target is kept only when at least 30 sampled source households hold a
  nonzero value of its measure inside its filter. A source household counts
  once, whatever number of its copies hold the value. National targets are
  all kept. `--audit-export-targets` checks the targets the build calibrated,
  so it leaves out the dropped state targets.
- Batch size. `--maximum-microsim-batch-size` defaults to the smaller of the
  full build's default and a third of the sampled households, so every
  batched step runs in at least three batches. An explicit value above that
  third, or `0`, is refused.
- Checks. A measured failure of an entry of `us/checks.json` that declares
  `size_dependent` is recorded and does not fail the build. 33 entries of the
  `national` part do, each with its reason: 23 whose verdict can change with
  about twenty times fewer households, and 10 of class `unclear`, whose
  dependence on the household count the code does not settle (the full-file
  value that decides them is not recorded). Every other entry fails a sample
  build as it fails a full one, and so does a declared entry whose gate
  crashes instead of measuring. The build evaluates every entry, and its
  check results carry the sampled fraction (`run.reduced_build`) and, on each
  failure the build went on past, the entry's class and reason (`reduced_build_record`);
  none joins `terminal_gate_failures`. Two messages the tool writes itself
  follow an entry's declaration: the line that leaves Medicaid unevaluated
  after a failed final SSI take-up check (`us_national_ssi_take_up_final`),
  and the QRF tail list's lines (`us_national_qrf_tail_concentration`).
- Build ID. The default ID is `populace-us-2024-sample-<digest>-<commit>-<time>`,
  and a `--release-id` must contain `-sample-`. No build without the flag may
  use an ID containing `-sample-`. Telemetry run IDs begin
  `populace-us-sample-build-`.
- Dry run. `--dry-run-gates-report`, which
  `tools/dry_run_us_release_gates.py` adds to the release's own arguments,
  runs on a sample build. It grades every check as for a full build, but
  marks each group whose entries all declare `size_dependent` as `SKIPPED`,
  keeping its failure and at-risk text, and its graded status and each
  entry's reason in `details.sample_build`, so its exit code reflects only
  the checks that fail a sample build. Six groups
  (`qrf_tail_register`, `export_input_mass`, `degenerate_input_register`,
  `ecps_parity_register`, `input_coverage_register` and
  `zero_support_preview`) are such groups. The
  reported-coverage vintage result leaves `pre_solve_battery` for
  `pre_solve_battery_recorded_on_sample`, and the
  export re-grade of the reported-coverage vintage leaves
  `export_signal_regrades` for `export_signal_regrades_recorded_on_sample`.
  A check the dry run could not evaluate, or a committed QRF tail list it
  could not read, still fails it, as either fails the build. The report's
  `inputs.sample` names the sample. The failures the build let through
  before the dry run stopped are in its check results, in
  `<report stem>.check_results.json`. Like a full build's dry run, it adds
  `-dry-run` to the telemetry run ID its options give (the release ID, when
  there is one), so that the release that follows has a telemetry run ID of
  its own.
- Options refused. `--sample-receipt` requires `--base-h5` and `--no-staging`
  (the staging contract records full runs only), and refuses
  `--pool-manifest`, `--exact-k` and `--evidence-release` (no tier certifies
  a sample build). A build
  without the flag refuses a `--base-h5` with the base sampler's receipt for
  it in the same directory, so a sample never runs as a full build.

The build record's `sample` section names the receipt (path and SHA-256),
the sampled and full bases' SHA-256, the fraction and seed, the sampled
households and source households, the batch size, the state targets it kept
and dropped (each dropped target with its source-household count). The
Medicaid and QRF tail register failures a sample build lets through are
entries of their own since 2.1 · 5, so the check results record them with
every other entry's verdict. A build without the flag writes no `sample`
key.

No tier certifies a sample build: `tools/certify_build.py`
refuses it with or without `--evidence-release`. Its files start no later
build and are no check's reference, since a later build would otherwise
calibrate a sample under an ID that claims none. The release refuses any
file under its `--out` as `--base-h5`, `--selection-source-h5`,
`--selection-source-manifest`, `--warm-start-calibration-npz` or
`--ssi-take-up-prior-weight-basis`. The export
input-mass check's reference is the national line's current build, which no
sample build is, and the probe (`tools/probe_us_post_export.py`) refuses a
sample build's directories and files as the reference. A sample build that stopped before writing its record is known by
the ID in its `build_incomplete.json`, which is read before any earlier
build's record in the same `--out`. Its `--out` awaits no certification, so a
later build may write into it.

## Measured stage times

From the September attempt, on one 128 GiB machine, under policyengine-us
1.819.0:

| Stage | Wall time | Peak memory |
|---|---|---|
| Base from raw sources (`tools/build_us_puf_support_base.py --stage all`), machine mostly free | 46 min 28 s | 72.47 GB |
| The same under contention | 1 h 24 min 18 s | 65.10 GB |
| Preflight on the fresh base | 32.58 s | 9.76 GB |
| Target compilation, to its refusal | 49.59 s | 3.40 GB |
