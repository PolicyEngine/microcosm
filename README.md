# microcosm

The population stack: one kernel datatype — the **`Frame`**, a weighted
sampling frame of entity tables — and packages as operators on it. One PEP 420
`microcosm` namespace, shipped as shard distributions; a `microcosm` metapackage
will pin the constellation.

| package | import | role | succeeds |
|---|---|---|---|
| `microcosm-frame` | `microcosm.frame` | the kernel: Frame, typed weights, strata, links, weighted accounting, unit structure, rules-engine protocol | microdf, microunit |
| `microcosm-fit` | `microcosm.fit` | conditional models (weight-aware by construction) | ad hoc imputation scripts |
| `microcosm-calibrate` | `microcosm.calibrate` | representation: targets → calibrated weights (Adam; optional L0 pruning or proximal L1 selection) | microcalibrate |
| `microcosm-build` | `microcosm.build` | population build plans, donor graphs, release gates, and country build stages | one-off build drivers |
| `microcosm-data` | `microcosm.data` | published population registry and lazy engine loaders | country-specific data packages |

Firm support is **experimental**. The frame kernel can declare firm entity
tables and validate person-firm `jobs` link tables, but link-aware operators,
firm calibration targets, and firm release pipelines are not production
surfaces yet.

See [DESIGN.md](DESIGN.md) for the charter: why the rebuild, the kernel
semantics, the RulesEngine protocol (policyengine-us today, Axiom rulespec-us
next), longitudinal design (one weight per trajectory), and the process rules
(behavioral contract tests, constellation versioning, environment-carrying
artifacts).

Incumbent comparisons and historical replacement benchmarks live outside this
repo. The live Microcosm repo owns the library, build contracts, published
population registry, and acceptance gates.

## Development

```bash
uv sync --all-packages   # workspace install (all members + dev groups)
uv run pytest            # all packages, incl. behavioral contract tests
uv run ruff check .
```

Packaged country specs load once per process: `load_country_spec("uk")`
returns the same object on every call. In a notebook or other long-lived
session, edits to a country package under
`packages/microcosm-build/src/microcosm/build/<country>/` are not picked up
until you restart the kernel, load it by path with
`load_country_spec(Path(...))` (always re-read), or call
`microcosm.build.country_spec._load_packaged_country_spec.cache_clear()`.

## Build progress and staging run files

UK builds write their graph's Orrery inputs (the compiler schema, the
execution overlay and the upstream files they link) and upload no graph.
Microcosm makes no Orrery document: the staged dataset bundle hands the
inputs to the emitter for the collector, which builds the Orrery graph files,
and staff view them through the run viewer. A build staged only locally has
no Orrery document until its inputs are submitted; see
[UK graph inputs](docs/orrery-publication.md) and
[its status](docs/orrery-publication.md#status).

Supported US and UK build commands start the local emitter as the build's
child process, with its telemetry and Hugging Face hand-over modules.
Microcosm depends only on `microcosm-emitter-interface`,
the typed calls a build makes; the emitter itself is installed on its own,
outside the workspace environment, so an emitter release needs no Microcosm
change:

```bash
uv tool install microcosm-emitter   # once per machine
uv tool upgrade microcosm-emitter   # to take a new release
microcosm-emitter version           # the installed release; builds need 0.25.0 or later
```

The build finds the `microcosm-emitter` command through
`MICROCOSM_EMITTER_COMMAND`, then `PATH`. The emitter inherits the build's
environment variables and user, so it uses the build's Hugging Face
credential (`HF_TOKEN`, then `HUGGINGFACE_TOKEN`, then the `hf auth login`
token). Without the command the build continues with no hosted telemetry and
no remote staging; a UK build given
`--staging-read-back` fails at the read-back, and a UK build asked to stage
its dataset bundle remotely, as it is by default, is refused before it
starts, since the emitter uploads the bundle. Before it starts the emitter,
the build reads its version from `microcosm-emitter version` and does not
start one older than 0.25.0. That release sends the collector each build's
`verification_report.json`, in its `calibration-diagnostics` submission, and
what each change to a release's current build was, and changes the current
build only while it is still the one the command read. 0.24.0 added the
deletion of staged bundles, and 0.23.0 verification reports and forced
reasons in release publications and promotions, and a `releases.json`
submission for a publication that makes its build current. 0.17.0 added
`parent_build_manifest.json` and `reform_validation.json`, which a release
publication hands over when the release has them (some US releases, the UK
national release and BE builds do),
to the build's `calibration-diagnostics` submission to the collector. 0.16.0
added collector provenance
on a promotion or withdrawal, so the emitter submits the `releases.json` the
change wrote once it lands; 0.15.0 accepts that provenance but drops it.
0.15.0 added the setting that switches the Hugging Face module's collector
submissions on, which every emitter a build starts sets, so staged bundles
and release publications that name their build reach the collector;
collector provenance on a release publication; and a `skipped` collector
receipt when the emitter refuses its collector settings. 0.14.0 added the
build machine's
readings: each heartbeat carries the machine's memory, CPU and disk use and
the build's processes, a heartbeat after the machine wakes carries the sleep,
the run's first event describes the machine, each stage's end says how long
the stage was awake and asleep, and progress can carry a counter one level
above its own, such as the reform pass a scoring batch belongs to. 0.13.0
added `microcosm-emitter status`, which the US Modal stage runner runs after
each stage to record how many telemetry events the stage's emitter left
undelivered. The release is
written once, in `packages/microcosm-build/src/microcosm/build/minimum_emitter_version.json`,
which builds read as package data and the install steps of the Modal images
(the US stage runner's and the UK launcher's, `tools/modal_uk_cut.py`) read
from the launching checkout. Releases before 0.10.0 send telemetry to the
collector's Cloud Run address, which changes when the collector moves to
another Google Cloud project; from 0.10.0 on, releases send to the
collector's hostname, which stays the same. 0.13.0, 0.14.0, 0.15.0, 0.16.0
and 0.17.0 were each the newest release when practically no machine ran the
emitter yet, so requiring them cost nothing (see
[UK graph inputs](docs/orrery-publication.md#emitter-dependency)). Build
machines run the emitter now, so 0.25.0 needs one upgrade on each. The
build prints the installed and required versions, what it loses and the
upgrade command, `uv tool install --upgrade 'microcosm-emitter>=0.25.0'`,
and continues as it does without the command. `uv tool upgrade` keeps any
version constraint given at install time, such as `==0.7.0`; that
`uv tool install --upgrade` command replaces it. Microcosm supplies build
metadata, the graph's Orrery inputs, staging run files and staged dataset bundles; the
emitter owns authentication, durable queues and delivery.
The telemetry module reports live progress to the hosted collector when the
operator's Hugging Face login is accepted; otherwise it retains the events
locally and the build continues. This live event path is independent of the
staging run files described below.

A build that must send telemetry runs with `MICROCOSM_TELEMETRY_REQUIRED=1`.
Only builds that start the emitter adapter read it: the UK full build, the
UK spine build, the US fiscal refresh build and the three registered US
Modal programs (`build_us_acs_local_release.py`,
`build_us_puf_support_base.py`, `build_us_acs_multispine_base.py`), which
record each of their stages. Every other build ignores it. A build that
reads it stops with
`TelemetryRequiredError` when it starts its emitter, before doing any work,
if the emitter cannot be prepared or is missing, its
`microcosm-emitter version` times out or fails, it is older than the
minimum, it lists no protocol version 1, its `hello` fails, it exits or
times out before it is ready, or it starts without its telemetry module.
Every emitter a build starts (0.25.0 and later, the minimum) reads a given
collector token, and exits at that point when the collector-token
variables it inherits (`MICROCOSM_COLLECTOR_TOKEN`,
`MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT`, `MICROCOSM_COLLECTOR_ORIGIN`) are set
only in part, cannot be read, or name another collector; with none of them
set, the emitter uses the Hugging Face credential. Whether the collector
later accepts the credential is not visible to the build. For a failure the
interface reports itself, interface 0.7.0 first prints its own line saying
the build will continue; the error that follows says that line does not
apply. Unset or `0`, a build continues without the emitter as above; any
other value stops it with a `ValueError`. Leaving the requirement off
(unset or `0`) exists only for the convenience of people outside
PolicyEngine who run Microcosm without access to the collector;
PolicyEngine's own builds keep telemetry required. The Modal stage runner
sets it to `1` for the stage it runs, unless the plan sets `0`, and passes
that stage a telemetry-only collector token. It also names the stage's
telemetry run, `MICROCOSM_TELEMETRY_RUN_ID=<plan run_id>.<stage>`, so every
attempt of a stage reports under one run; started by hand, the US programs
make their own attempt ID (see
[the Modal stage runbook](docs/us-modal-stage-runbook.md#how-a-run-works),
item 6).

US fiscal refresh builds, exact-count builds among them, and their
certifications also write pre-release staging run files **by default**, in the
same version 2 format as UK builds (microcosm#1135). The build hands its run
files to the emitter, which commits them
to `policyengine/populace-us-staging` when the run starts, when each result
file is produced and when the run ends; the build's hosted telemetry carries
its progress in between. Before the build reports how it ended, the emitter
reads the final commit back (after a SIGTERM or Ctrl-C, only its receipts)
and the build reports the result to its hosted telemetry as a progress event
whose details name the check `staging_final_commit` (best-effort: no
emitter, a missing token, a failed commit or a failed read-back never fails
the build), so every candidate shows up on the staging dashboard before it is
published. A SIGTERM during the build closes the staging run as failed and
the build exits 143; one that arrives while a failing build closes its run, or
during that final check, only ends that step, and the build keeps its own exit
status. A build whose release checks fail once its record is written (exit 3)
closes its run as `blocked`. Disable these files with `--no-staging`, or point
them elsewhere with `--staging-repo-id` / `POPULACE_STAGING_REPO_ID`. An
*empty* `POPULACE_STAGING_REPO_ID` is ignored rather than read as off, and
staging with no destination at all is an argparse error. `--staging-dir` is
the local root (`<out>/staging` by default): the run's files go to
`<dir>/runs/<run_id>/`, and without a repository the run is local-only.
`--no-staging` does not disable the local telemetry emitter service, and a
staging error only warns: it never stops the build or its hosted telemetry.

Each result file the build attaches is one the US build reviewed against
version 2's content rules (`US_STAGING_RESULT_FILES`): it is staged at
`runs/<run_id>/artifacts/<name>.json`, and those that hold rows of aggregates
(per state, age band, program, reform or target) may, within their own size
limit, up to the emitter's 32 MiB for `calibration_diagnostics`. A file the
checks refuse stays in the build directory, with a warning.

The build manifest records the run's version 2 delivery summary: the run id,
the destination, how many files the emitter attempted and committed, and the
last error, or a disabled summary with its reason for a declared opt-out.
The step that finishes a build (US certification, or the UK assemblers)
**refuses** a build that meant to stage and delivered nothing; that step's
`--allow-missing-staging` overrides it, and the build manifest records the
override. `microcosm-publish-release-build` takes the same flag only for a
build without that record: one made before builds recorded their checks, or
a US certification whose final checks refused it after scoring. A declared
`--no-staging` build needs no flag:

```bash
python tools/build_us_fiscal_refresh_release.py \
  --ledger-facts consumer_facts.jsonl \
  --out /tmp/microcosm-build
```

This writes `run_manifest.json`, `progress.json`, `events.ndjson`,
`calibration_progress.json` and the candidate's result files under
`runs/<run_id>/` in the staging repository.
The build stops once its H5 and its own gates' verdicts are written, at
`<out>/build_record.json`, so it can be evaluated first; nothing it writes is
publishable. To publish it, certify it with
`tools/certify_build.py <out>`, which chooses its tier (certified,
or `--evidence-release`), runs the release's post-export checks, scores the
build against the national release's current build (or a listed build named
with `--reference-build`) and writes the manifests
([Build, then certify](docs/us-release-build-rule.md#build-then-certify)).
The same command certifies a UK national build in the folder
`tools/run_uk_cut.py` builds it in, then assembles its release folder.
Nothing is published to `policyengine/populace-us`: the build is published
only by the commands described in [Releasing & alerts](#releasing--alerts).

The UK commands (`tools/build_uk_frs_spine.py`, a shim over the package's
`uk_runtime.spine_build`, and `microcosm-build-uk` / `tools/build_uk_full.py`,
whose `--release-role` builds either the national or the dense line;
`tools/build_uk_rowwise_candidate.py` is a stub over the same driver) stage
version 2 staging run files to `policyengine/populace-uk-staging` under the
same switch. The build command also **stages the finished dataset bundle** it built,
national, dense or exact-count, under `staged/<run_id>/` in the repository
its release's dataset registry entry names (`DatasetSpec.staged_bundle_repo`)
so the team can inspect it without publishing it (the build's emitter uploads
it): `releases/` and `releases.json` are untouched, the
release contract is not consulted, and a `releasable: false` size run stages
like any other. Re-stage a finished run directory with
`tools/stage_uk_rowwise_candidate.py`.
See [docs/uk-staging-operations.md](docs/uk-staging-operations.md).

A verified build folder of any release, as the US national, US local-area
and UK builders write it (`<out>/releases/<release>/`) and
`microcosm-verify-release-build` verifies it, is staged as one bundle with
`microcosm-stage-release-build`:

```bash
uv run microcosm-stage-release-build <out>/releases/<release> \
  [--artifact-root <artifact-root>] [--run-id <run ID>] [--local-only]
```

It hands every file the folder's release manifest lists, with its role, to a
short-lived emitter of its own, under `staged/<run ID>/` in the release's
`staged_bundle_repo`, or the repository `--repo-id` names. A folder whose
release manifest lists no `verification_report.json` is refused. The run ID
is `<build>-v<verified_at>` (the report's verification time as
`YYYYMMDDTHHMMSSZ`) unless `--run-id` names another, and the bundle carries
the report and its `check_results.json`. No check runs, and the build folder
is never written: `staged_manifest.json`, `sha256sums.txt` and the delivery
record `staged_dataset.json` go to `<out>/staged/<run ID>/` (or
`--sidecar-dir`). The emitter uploads with the machine's Hugging Face
credential, which must be able to write the destination; the command checks
that first. Every staged bundle records when it expires, 30 days after it
was staged, and a daily job deletes expired bundles: see
[docs/staged-bundles.md](docs/staged-bundles.md). Fetch a staged bundle of
any release, checking every digest, with
`tools/fetch_staged_bundle.py --release <release> --run-id <run ID>`
(`--repo-id` names the repository directly).

See [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md) for the memory that each
US build needs, which builds fit a 16, 32, 64 or 128 GB machine, and the
setting that changes how much of the machine's memory a build plans to use.

## Release-gate preflight

Several release gates fail on facts that are already determined by the base
pool, the frozen selection, and the target/coverage registry — no calibration
solve needed to see them. `tools/preflight_us_release_gates.py` recovers those
signals in **minutes** so a two-hour release launch is not the first place a
knowable defect surfaces:

```bash
uv run python tools/preflight_us_release_gates.py \
  --base-h5 out/base-m/base_populace_us_2024_puf_support.h5 \
  --selection-source-manifest inputs/buildm_keogh_swap_selection_source.json \
  --export-input-mass-reference-record runs/<run>/reference/input_mass_reference.json
```

It is read-only against the H5 artifacts and reports, per check, `PASS` /
`FAIL` / `AT-RISK` with the measured numbers (exit `1` on any FAIL, `2` on
AT-RISK only, `0` clean):

1. **Selection carryover** — the frozen selection-source manifest maps cleanly
   onto the base pool (the frozen-support recovery contract, run pre-solve).
2. **Zero-support preview** — compiled positive fiscal targets whose
   materialized support is ~0 under the selection at base weights stay a
   structural zero after the solve. Direct-column targets are checked;
   engine-derived measures are marked *not statically checkable* (pass
   `--ledger-facts` to compile the target surface).
3. **Export-mass parity risk** — the release's export input-mass check, run
   with the pool at *base* weights as its candidate, against the run's
   reference record: the national line's current build, which route A
   resolves at `--resolve` (microcosm#2088). It uses the values `us/checks.json`
   pins and the receipts `us/input_mass_reviewed_exclusions.json` holds for
   that build. A column the check fails pre-solve is flagged for review.
   Against a reference where no record holds `s_corp_income`, the pool's
   `partnership_income` counts both columns when a pool record with nonzero
   weight holds it, as the export gate's candidate does, and the check's
   details then name both columns.
4. **Smoke-probe support audit** — every reform-coverage probe leaf's pool vs
   *selected* nonzero support and pool sign-leg decomposition. A leaf with pool
   support but zero selected support **fails** (the input the frozen selection
   cannot express); a thin selection or a signed leaf whose net sign
   contradicts the probe's `expected_sign` is AT-RISK.
5. **SPM measurement composition** — every SPM unit has a classified adult. A
   single unit without one makes spm-calculator refuse the whole population's
   SPM measurement, which the release otherwise hits hours in.

**A new lineage** — a release built on a fresh base with no selection source
([docs/us-release-build-rule.md](docs/us-release-build-rule.md) §3) — has no
frozen selection to carry over. Say so explicitly with `--new-lineage` in place
of `--selection-source-manifest` (the two are refused together; with neither,
the manifest is required as before):

```bash
uv run python tools/preflight_us_release_gates.py \
  --base-h5 out/base/base_populace_us_2024_puf_support.h5 \
  --new-lineage \
  --ledger-facts inputs/consumer_facts.jsonl
```

The report records `selection_carryover` as `SKIPPED` with reason
`new_lineage`. The one refusal inside that check that belongs to the base
rather than to a selection — the base must carry the materialized PUF
capital-gains own-tail, which the release tool also requires on every arm —
still runs, as `capital_gains_tail_presence`. Every other check runs unchanged
on the whole base, which is what a release without a selection calibrates. Given
`--release-manifest`, `--new-lineage` also requires that release to record no
selection source.

**Run it** at base-build exit, before any release launch, and after any change
to the selection-source manifest or the target/coverage registry. The
synthetic-fixture unit tests
(`packages/microcosm-build/tests/engine_free/us/test_us_release_gate_preflight.py`) run in the
normal `uv run pytest` suite; the real-H5 mode above is a local/runbook step.

### Dry-running the release's registers

The QRF tail check uses the receipts for the base dataset's SHA-256 in
`us/qrf_tail_reviewed_exclusions.json`. To try a new receipt, include it in
that file in the commit you run. A saved command with the retired per-run
list option fails to parse and the dry-run wrapper exits `64`.

The checks above read the raw base. The release's waiver registers are graded on
something else: the *staged* frame, after the input stages the release runs
itself. Five QRF stages run inside the release (`scf_wealth`, `org_wages`,
`ssi_disability_criteria`, `sipp_head_start`, `voluntary_filing_input`), and
the release grades those registers only at the end. On 2026-09-26, route A run
`310842b986d7` ran 13,707 s and then failed on its QRF tail-concentration
waiver register alone. After microcosm#1033 changed the QRF draws:

- four columns crossed the 0.75 top-100 share unwaived (`bond_assets`, which
  exists only after the release's SCF stage, `domestic_production_ald`,
  `estate_income` and `w2_wages_from_qualified_business`);
- two entries went stale (`alimony_expense`, `qualified_bdc_income`);
- one went thin (`farm_income`).

That run's own `build.timing` splits it: at most 2,049 s for the base load,
input stages and pre-solve gates, then 9,951 s of target compilation and
1,668 s of calibration. The dry run replaces everything after the first part.

The dry run replays the release itself and stops before the expensive part:

```bash
# The release config a supervisor saved ("argv" holds the full command):
uv run python tools/dry_run_us_release_gates.py \
  --release-config run/release-config.json \
  --json-out run/dry-run-gates.json

# A new base against that same config:
uv run python tools/dry_run_us_release_gates.py \
  --release-config run/release-config.json \
  --base-h5 base-out/base_populace_us_2024_puf_support.h5 \
  --json-out dry-run-gates.json

# Or the release command itself, with one flag added:
uv run python tools/build_us_fiscal_refresh_release.py <release args> \
  --dry-run-gates-report dry-run-gates.json
```

`--dry-run-gates-report` runs the release's own code path: the same argv, base
load, input stages and pre-solve gates. It stops where the staged frame would
go to target materialization. There it grades the staged frame at its base
weights, calling the release tool's own gate functions (none is
re-implemented), and exits `1` on any certain failure, `2` on AT-RISK only,
and `0` when clean. An argparse error also exits `2` but writes no report, so
the wrapper returns `64` whenever no report was written. It writes only its
report: nothing under `--out`, no staging run files, no receipts. The local
telemetry emitter service still reports dry-run progress. A base or
donor that the config does not name locally is still downloaded, into the same
caches the release uses. A refusal before the stop point becomes the report's
certain failure. A crash while grading is reported as the dry run's own error,
never as a release refusal. The checks:

- **`qrf_tail_register`** covers every QRF output and every register entry. It
  reports each one's release class at base weights (`over`, `at_or_under`,
  `thin`, `dense`, `absent`, `non_numeric` or `not_qrf_output`), the verdict
  that class gives (`used`, `stale`, `unused`, `unwaived`, `ok` or, under
  `--evidence-release`, `owned`), and every verdict the solve could still
  reach. A register file that does not load is a certain failure here: the
  release reads it only at its terminal gates. Under `--evidence-release` it
  is AT-RISK when an owner matches the build's degraded-mode line, because
  with other terminal failures on record an evidence certification ships it.
- **`export_input_mass`** runs the export input-mass gate with the staged
  frame standing in for the export, against the run's current-build record
  (`--export-input-mass-reference-record`; without one the check is SKIPPED).
  Each column's verdict comes from the gate's drift table. It classifies the
  receipts `us/input_mass_reviewed_exclusions.json` holds for that build as the
  gate does: `used`, `below_reference_floor` or `unused`. The gate and this
  check read a reference
  where no record holds `s_corp_income` as one from before microcosm#1261 split
  Schedule E line 32: they count `partnership_income` plus `s_corp_income` as
  the candidate's `partnership_income`, and the gate's details name both
  columns. Any reference record that holds `s_corp_income` marks the split, even
  when those amounts cancel, and the gate then compares each column alone.
  Without a record of nonzero weight that holds `partnership_income`, the
  candidate's column counts alone, so S corporation income can't stand in for a
  lost column. A reference without the split can't show a wrong division of the
  income between the columns.
- **`degenerate_input_register`**, **`ecps_parity_register`**,
  **`input_coverage_register`**, **`stored_inputs`**, **`spm_composition`**,
  **`zero_support_preview`** and **`pre_solve_battery`** grade the remaining
  base-computable pre-export gates. `pre_solve_battery` holds the batched early
  failures and every signal gate's lines.
- **`export_signal_regrades`** covers the health-input and
  reported-coverage-vintage gates, which the release grades before the solve
  and again on the export. Neither reads weights, so on the full-pool path the
  re-grade repeats the staged verdict. On the L0 path it can flip, and the
  check flags each signal a selection could empty.
- `--evidence-release` previews an evidence-tier certification: a build has
  no tier, and certification chooses it after the build (microcosm#1585 item
  11), so the flag is a dry run's only. Under it, a certain failure whose
  every release line matches an owner pattern (certification's own matching
  rule) becomes AT-RISK, marked OWNED, because an evidence certification
  ships it as a known failure. Any unowned line still refuses. The exception
  is the input-mass-reference, degenerate-input and eCPS gates when no
  earlier terminal failure is on record: the build raises on them before the
  solve, so no build is left to certify, and they stay certain failures.
- **`not_previewable`** lists every gate that depends on the solve, on target
  materialization or on the written H5, so the report never implies coverage
  it lacks.

The report also records what the run is bound to:

- the base sha256;
- the build commit;
- the staged frame's sha256 and the target-frame materializer identity, which
  the release's own checkpoint will carry;
- whether an existing target-frame checkpoint matches it, in which case the
  release will skip materialization;
- each register's path, sha256 and entry count.

**What is certain.** The solve can change two things: record weights, and on
the L0 path which records ship. The full-pool solve parametrizes each weight as
`exp(log w)`, so on that path carrier counts, nonzero shares and every value
are exact at base weights. A column's top-k share is not exact, and nor is any
weighted mass. For each graded item the dry run lists the release classes that
the stated margins allow. If they all give one verdict, the item is certain (a
FAIL when that verdict fails). If they give several and some fail, the item is
AT-RISK. With every margin at zero, the verdict equals the release gate's
verdict at base weights, which the tests check against the release tool's own
functions.

On the L0 path the solve also picks which households ship and refits their
weights. Nobody has measured how that moves a top-k share, so by default no
share verdict there is certain. A value-only verdict the release re-grades on
the selected export (input coverage, the two signal re-grades, zero support)
stays certain only while every signal it rests on keeps at least one record
under the carrier-retention margin. The default margins:

| Margin | Default | Basis |
| --- | --- | --- |
| `--dry-run-tail-share-rise-margin` | 0.35 | largest measured rise +0.299 (run 310842b986d7, 32 columns); d177 register pairs up to +0.29 |
| `--dry-run-tail-share-fall-margin` | 0.05 | largest measured fall −0.033 |
| `--dry-run-mass-drift-margin` | 0.10 | flags in-band columns near the ±50% edge; measured drift moves reach +0.84, so no nonzero-mass verdict is certain |
| `--dry-run-l0-tail-share-rise-margin`, `--dry-run-l0-tail-share-fall-margin` | 1.0 | L0 path only; unmeasured, so the default admits any share |
| `--dry-run-support-nonzero-share-margin` | 0.02 | L0 path only; a conservative default, not a measurement |
| `--dry-run-support-carrier-retention` | 0.25 | L0 path only; the smallest kept fraction of the records carrying one signal; a conservative default, not a measurement |

The measurements behind them are in
[experiments/us-release-dry-run-margin-evidence.md](experiments/us-release-dry-run-margin-evidence.md).

**Checked on the failed run.** The dry run was replayed on run 310842b986d7's
own release config with its d177 register. The replay ran at commit
`21c1f9ba3`, the first revision of this tool. Later revisions added the
`export_signal_regrades` check, the L0 bounds, evidence-tier ownership and
the unloadable-register handling, none of which changes a full-pool,
non-evidence verdict on a register that loads:

- It exits `1` on `farm_income`, a thin column (469 carriers) whose unused
  entry is certain.
- Every other column that release refused is AT-RISK, and none is PASS. That
  includes `bond_assets`, at 0.520 at base weights against the release's 0.766.
- At the stop point, the staged frame with the release's saved final weights
  attached reproduces the release's recorded tail surface exactly: every
  share, carrier count, refusal and register-mismatch entry.
- Its staged-frame digest matches the identity of the release's own
  target-frame checkpoint.

On a saturated host the replay reached its stop point in at most 17,455 s.
Its report's 17,691 s was taken after grading (236 s) and the replay's own
differential. The whole process got 0.79 CPU-seconds per second, was switched
out 115 million times, and used 14,046 CPU-seconds, grading and differential
included. The original run had used about 11,000 CPU-seconds by the same
point, which it reached in at most 2,049 s.

Exit `0` does not certify export input mass: calibration moves a column's drift
further than the band, so only a structural refusal there is certain (the
report's `not_previewable` check says so).

**Run it** after the base build exits and before launching the release, with
the release config you will launch. Run it again after any change to a waiver
register. The certainty model lives in
`microcosm.build.us_runtime.release_gate_dry_run`; its tests
(`packages/microcosm-build/tests/engine_free/us/test_us_release_gate_dry_run.py`,
including Hypothesis properties) run in the normal `uv run pytest` suite.

## Releasing & alerts

[The release contract](docs/release-contract.md) (C1 to C5) says what the
release validator, the publication commands and the loaders enforce today, and
what version 1 (ARCH-1, cos d1160) asks of every country's releases.

The [native SPM role source-enrichment lane](docs/us-native-spm-role-source-enrichment.md)
creates a new US H5 from the exact reviewed BuildP parent, preserves its original
variables and schema-5 calibration evidence, and requires fresh country/wrapper
compatibility checks. It has a local candidate builder, writes each candidate
as a build of the national release, and is checked by
`microcosm-publish-release-build` with `--parent-h5` and `--preflight-only`.
The same release type publishes the
[reported-receipt child of the national default](docs/us-reported-receipt-source-enrichment.md)
as a donor for the ACS local chain, as a build of
`microcosm-us-2024-receipt-donor`, a release that is never the repository's
default.

Microcosm no longer makes or publishes
[US compatibility recertifications](docs/us-compatibility-recertification.md),
builds that republished a published US calibration build byte for byte with a
measured claim for a newer policyengine-us. policyengine.py's
`scripts/bundle.py check-compatibility` replaces them, and
`microcosm-publish-release-build` refuses one. The one published
recertification still loads by name with `microcosm.data.load("us", build=...)`.

The non-default ACS local-area chain (`tools/build_us_acs_local_release.py`)
calibrates to the SOI `state` surface by default, the 4,459-target contract of
Build O and Build P; `--soi-mode full`, `state_cd` and `state_county` are
explicit opt-ins. See
[the ACS local-area SOI target surface](docs/us-acs-local-soi-target-surface.md)
for what each mode contains and where the build records it. Its default
`--families` also binds the Census Vintage 2025 state age groups and moves
the state population targets to the same estimates (microcosm#1528); see
[the ACS local-area state age groups](docs/us-acs-local-state-age.md). It
also binds the CMS 2024 Marketplace APTC recipients of each state, the counts
that the ACS ACA take-up stage aims at (microcosm#1994). Its
`--l2-basis chi_square` and `--mass-parametrization softmax` options (defaults:
the historical `record` and `projection`) penalize distance from the design
weights; see [penalized calibration toward the design weights](docs/calibration-l2-basis.md)
for the algebra, the evidence and the measured frontier. The chain needs a
donor release that carries `employer_sponsored_insurance_premiums`: its
staging build transfers the column onto the ACS spine, and finalize grades it
on the calibrated artifact with both ESI premium gates. See
[ACS local releases](docs/us-esi-employer-premiums.md#acs-local-releases).

National and ACS local-area builds now use the same typed calibration
diagnostics writer, which publishes schema 9: the schema-8 document builders
assemble, with each hierarchy label declared once in `hierarchy_catalogs`. The local builder adds its Census population marginals to a
versioned `TargetRegistry`, including provider, category, geography, and target
hierarchy, before calibration. Both builders always attempt diagnostics after
the calibrated dataset exists. If construction, validation, serialization, or
writing fails, the release manifest records the failure and publication emits a
warning without discarding the dataset release.

The ACS local-area chain's finalize stage also records a district ESS gate,
`district_ess_collapse`. It reads the calibration summary's Kish ESS by
congressional district at the design and the calibrated weights. It counts the
districts whose calibrated ESS is below a quarter of their design-weight ESS
(`--district-ess-relative-floor`, default 0.25) and those below 15
(`--district-ess-floor`); a floor of 0 turns its check off. At the release's
ACS share of 0.5, the unpenalized release solve leaves 15-24 districts below a
quarter across its full-surface and two holdout solves, and every
chi-square-penalized solve leaves none (microcosm#1078). The gate is
report-only: it passes, and records what it measured in `gate_summary.json`,
the build manifest's `gates`, the reviewed limitation
`district_effective_sample_size_gate` and the check results, whose entry also
carries the effective sample sizes by state and district that the comparison
with the release's current build reads. When the calibration summary records the
districts' Kish ESS over distinct source households, the gate also reports
both floors on it (`distinct_households`) and the limitation says what it
found; that report never changes whether the gate passes.

Current UK national and rowwise builders use that same schema and writer. The
UK extension is fully typed: weight summaries, zero-weight strata,
geography-level pass rates, local fit summaries, and rotated holdout evidence
are validated at construction, including their cross-field reconciliations.
UK release workflows stop when diagnostics are unavailable because their later
release checks require that evidence; historical schema-6 and schema-7 UK
artifacts remain readable through isolated compatibility validation.

Draft 2020-12 JSON Schemas for schema 9 and schema 8, generated from those
models, are committed at
`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/calibration_diagnostics.v9.schema.json`
and `calibration_diagnostics.v8.schema.json` beside it, for consumers that check
the file without importing them, such as the collector. Its description lists the model rules a JSON Schema cannot express;
see the [package README](packages/microcosm-diagnostics/README.md).

Publication runs on the build machine (it needs the freshly built H5), so it
isn't a CI step. The UK and US repositories have both switched to
`releases.json`, so every UK and US release that takes new builds publishes
each build into its own folder, and no release publishes with tags. The US
side of this holds from the US repository's switch commit: Microcosm's US
change (microcosm#1570) merges straight after that commit.

**Each build is published into its own folder.** The UK national and dense
releases, each UK local-area release that the registry names, the US
releases below and BE's two releases, `microcosm-be-2025-national` and
`microcosm-be-2026-national`
(`microcosm.data.contract.publishes_to_build_folder`) hand each build to the
separately installed emitter, whose release writer puts it in
`releases/<release>/<build>/` and records it in the repository's
`releases.json`, the only record of each release's builds and which one is
current, in one commit. A UK build is the calibration attempt id; a US build
keeps its `populace-us-2024-…` build ID; a BE build keeps the ID BE's builder
gives it (`microcosm-be-<year>-chronicle-<commit>-<time>`). Both manifests name the release and
the build as strings; the release manifest records `built_at`,
`built_with_model_package` and `built_with_core_package` at its top level
(a BE build, which runs on the Axiom rules engine and EUROMOD, records its
engines in its build manifest instead) and each file's `role`, and pins no
revision. Nothing is tagged and no pointer
file is written:

```bash
uv run microcosm-publish-release-build releases/<release> \
  --repo-id <repository> --artifact-root <artifact-root> [--make-current]
uv run microcosm-promote-release-build <repository> <release> <build>
```

`<repository>` is `policyengine/populace-uk-private`,
`policyengine/populace-us`, or BE's private release repository, which BE's
`release_contract.json` names. The first command publishes a build, and makes it
current with `--make-current`; the second makes a published build current, as
`microcosm-publish-release-build releases/<release> --promote` also does,
reading only the repository, release and build names from the directory. A
build counts as current only when the emitter's receipt is `published` and
names it as `current`. The emitter changes no current build while any
`latest*.json` pointer file exists; each repository's switch to
`releases.json` deleted them, so the command lists the repository's files and
refuses, before it starts an emitter, while one is there again. It also
refuses when `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` is set, and hands
nothing over unless the emitter's write-access check passes. It waits up to
three hours for a publication to land or be refused, which covers the
emitter's one-hour expiry of a pending change and the upload of a US ACS
local-area build of about 10 GB, and five minutes for a promotion.
`--preflight-only` checks and simulates the build and lists what would be
published, reads nothing from the Hub, and starts no emitter.

For the four releases whose builds are verified (`microcosm-us-2024-national`, `microcosm-us-2024-local`, `microcosm-uk-2024-25-national` and `microcosm-uk-2024-25-dense`), the build's verification report decides instead
([automatic promotion](docs/automatic-promotion.md)). Upload refuses a folder
whose report is missing, no longer matches the folder's files, disagrees with
its check results, is not a release candidate's or failed its build checks.
It makes the build current in
the same change when the report passed, lists no waived outcome, and
compared the build with the release's current build, which `releases.json`
still names; otherwise it uploads the build only and says why
(`not_current_reason`). A promotion names the build's report and makes
current only such a build, unless `--forced-reason "<why>"` is given, which
never passes failed or skipped build checks or a comparison with a pinned
build.

Before an upload or a promotion is handed over, the command runs a baseline
of each of the build's dataset files (each projected year's file for an
annual build) on a sample of 2,000 households chosen with a seed fixed in
`microcosm.build.release_simulation`, with their weights scaled to the
file's total weight, for the year the file stores. It runs in a throwaway
`uv` environment with the model package, policyengine-core and Python
(major and minor) versions the build records (Python from the build manifest's
`runtime.python`, else `code.runtime.python`, else, for a build that records
none, such as a UK dense build, the command's own), and refuses the build when
the simulation fails or when `household_net_income`, `income_tax` or one of the
country's programmes (UK: `universal_credit`, `child_benefit`,
`state_pension`, `pension_credit`, `housing_benefit`; US: `snap`, `ssi`,
`eitc`, `refundable_ctc`, `social_security`) has a missing value or a zero or
negative weighted total. A promotion first refuses a build `releases.json`
does not list or lists as withdrawn, downloads the build's manifests from its
folder on the Hub and refuses a compatibility recertification, then downloads
the build's dataset files, refusing a file whose SHA-256 differs from the
release manifest. A BE build, which runs on the Axiom rules engine and
EUROMOD, is not simulated: the reason is printed, and a promotion downloads
no dataset file. No option skips the simulation of a US or UK build. The
result is the `simulation` block of the printed outcome and a line on stderr.
Once the change has landed, the command checks it (`check_after_hand_over`): an upload compares the SHA-256 values the Hub
reports for the build's files with the files it handed over (a file the
Hub keeps out of LFS by its git blob SHA-1), and a promotion checks that
`microcosm.data.load`, run with no build named in a throwaway environment
with the build's versions, returns the promoted build for the releases the
dataset registry names (`populace-uk-2023` among them is not a release that
publishes into build folders, so it is never promoted), and that
`releases.json` names it as current for every
other release. A failed check exits 1, says what differs and what to
do (withdraw the build, or, if it is at fault, make the previous current build
current again), and undoes nothing. A check that could not run (the Hub could
not be reached or the environment failed) says so, with the environment's
stderr in the JSON, and advises repeating it, never a withdrawal; a load that
ran and refused the promoted build is a difference, with the advice above.

A publication names its build for the
collector: country `UK` with licensed data for the UK releases, `US`
without for the US releases, and the release and build of its folder. The
emitter submits the build's calibration diagnostics, with its build and
release manifests and its verification report, to the collector after the
release commit, so once the
publication has landed the command waits up to ten minutes for the collector
to accept them before it closes the emitter. The printed outcome's
`collector_submission` gives the collector receipt's `status` and
`error_code`. A collector that receives nothing (`skipped`, for example
`COLLECTOR_SETTINGS_REFUSED`) or refuses the submissions at intake, and
submissions not yet accepted when the wait ends, are warnings and never fail
the command. Once the collector has accepted them, its own processing decides
whether it builds a tree from them or rejects them (for example
`provenance_mismatch`); the command doesn't wait for that. A promotion names
its build for the collector in the same way, so once it has landed the
emitter submits `releases.json` at the commit its receipt reports, naming the
build now current, and the command waits for the collector to accept it,
with the same `collector_submission` output and warnings, less the advice
about files on disk (the emitter keeps the `releases.json` it sends). A
change that writes nothing, such as promoting the build already current,
sends the same record as the change that last wrote `releases.json`; when
another Hugging Face user sent that one, the collector refuses the copy and
the command warns `COLLECTOR_REFUSED_403`, although the collector already
holds the record. For a promotion
that has not landed the command says nothing of the collector: a refused one
sends nothing, and a pending one is sent by the emitter that lands it later. The collector then reads `releases.json` at the repository's
head and points the country's latest calibration tree at the current build
of its default release, older or newer, when it has that build's tree.
An upload that makes its build current sends that record too, beside the
build's calibration diagnostics. The calibration diagnostics dashboard posts
these releases' Slack alerts from changes to `releases.json`. The UK
assemblers, the US national builder and the US ACS package stage print the
exact commands; the UK
[national](docs/uk-national-release-assembly-runbook-806.md) and
[dense](docs/uk-dense-release-assembly-runbook-762.md) runbooks describe them.
`microcosm.data.load` reads the current build of such a release from
`releases.json`, or the listed build `build=` names.

**Withdrawing a build.** A published build that should no longer be used is
withdrawn, not deleted:

```bash
uv run microcosm-withdraw-release-build <repository> <release> <build>
```

The command hands the withdrawal to the emitter's release writer, which sets
the build's `withdrawn` flag in `releases.json` and leaves its folder as
published. The writer refuses the release's current build (make another
build current first: `microcosm-promote-release-build <repository> <release>
<that build>`, with `--forced-reason "<why>"` when that build's verification
report does not allow it) and a
build `releases.json` does not list, and never makes a withdrawn build
current: `--promote` is refused, and publishing it again with
`--make-current` reports it published but not current. The command refuses
offline and while a `latest*.json` file exists, before it starts an emitter,
checks the emitter's write access first, waits up to five minutes, prints
the receipt as JSON with `"change": "withdraw"` and `"withdrawn"`, and exits
1 unless the build is withdrawn. Like a promotion, the withdrawal names its
build for the collector: once it has landed, the emitter submits
`releases.json`, naming the release's current build, and the command waits
for the collector to accept it (`collector_submission`). A release left with
no current build sends nothing (`NO_CURRENT_BUILD`), which the command
reports as a warning. The publish and promote commands' JSON
carries `"change"` too, and `"withdrawn": null`: they cannot tell. `microcosm.data.load` loads a withdrawn build only when `build=`
pins it, with a warning. An annual projection whose base is a build-folder
build is refused before anything is handed over when `releases.json` withdrew
or no longer lists that build, and the UK cut reference refuses a withdrawn
build.

**The US releases.** `policyengine/populace-us` has six releases
(`microcosm.data.contract.US_RELEASES`):

| Release | Role in `releases.json` | Builds | Dataset file a new build declares |
| --- | --- | --- | --- |
| `microcosm-us-2024-national` | `national`, the repository's default | calibrated national builds, SPM source enrichments, exact-k builds, and the one compatibility recertification published before Microcosm stopped making them | `microcosm_us_2024.h5` |
| `microcosm-us-2024-local` | `local_area` | ACS local-area builds | `microcosm_us_2024_acs_local.h5` |
| `microcosm-us-2024-receipt-donor` | `national`, never the default | receipt-qualified donors | `microcosm_us_2024_receipt_qualified.h5` |
| `microcosm-us-2024-evidence` | `national`, never the default | evidence-tier builds | `microcosm_us_2024.h5` |
| `microcosm-us-2024-annual` | `national`, never the default | annual projections of a national build: its files, one H5 per later year and the projection receipts ([the annual guide](docs/us-annual-static-aging.md)) | the base build's dataset file, and `microcosm_us_<year>.h5` for each later year |
| `microcosm-us-2024-local-annual` | `local_area` | annual projections of an ACS local-area build (the County Files, microcosm#922): its files, one H5 per projected year and the projection receipts ([the local projection guide](docs/us-local-annual-projection.md)) | the base build's dataset file, and `microcosm_us_<year>_acs_local.h5` for each projected year |

The national builder writes a build's calibration weights as
`microcosm_us_2024_calibration.npz`, for national and evidence-tier builds
alike. The seven builds the switch moved into
folders keep their `populace_us_2024…` file names. `microcosm.data.load("us")`
accepts either dataset name for a build listed in `releases.json`
(`DatasetSpec.build_folder_filename`), while the release contract requires the
new name of every new build. Promoting a national
build makes it the US default, the build `microcosm.data.load("us")` loads.

Every US writer writes its build to `releases/<release>/` under its output
directory, named after the release rather than the build, so each build
needs its own output directory. It builds both manifests and then rewrites
them into the build-folder layout with
`microcosm.data.build_folder_manifests.rewrite_release_dir`. The national
builder (which the exact-k launcher runs) and the ACS package stage print
`publish_command` and `promote_command`, the two commands above for
`policyengine/populace-us`. A source enrichment is certified before it is
published, so its builder prints no commands; its runbook gives them. For a
US build, `microcosm-publish-release-build` also:

- refuses a compatibility recertification before any other check;
- runs the release contract, which checks an ACS local-area build and a source
  enrichment by their own rules, or, for a build of
  `microcosm-us-2024-evidence`, the evidence contract;
- refuses a build whose `dataset_role` gives a different role from its
  release's, so an ACS local-area build can't be published into the national
  release, or a national build into the local-area one;
- takes `--parent-h5` and `--compatibility-wheel` for a source enrichment,
  and refuses them for any other build.

A build that names another build (an SPM enrichment its parent, an ACS build
its donor) names a build in a folder by `repo_id`,
`release` and `build`, with its digests and no `revision`. A tag reference
(`revision` with `build_id` or `release_id`) stays valid for a build that keeps
only its tag, so existing builds' references keep working.
`microcosm.data.build_folder_manifests.referenced_build` says where either is
read: at `main` from `releases/<release>/<build>/`, or at the tag from
`releases/<id>/`.

**No release publishes with tags.** Every release that
`publishes_to_build_folder` names publishes each build into its own folder
with `microcosm-publish-release-build`, and no other release publishes. The
tagged publisher,
`microcosm-publish-release`, which committed, tagged and wrote `latest*.json`
pointer files on the Hub directly, has been removed, with
`tools/publish_release.sh`. The UK repository's switch moved the June 2023
build, which `latest.json` named, into its own folder as the only and current
build of release `populace-uk-2023`; `microcosm.data.load("uk", 2023)` reads it
there, and no new builds publish to that release.
`populace-uk-<year>-<tier>-k<N>` releases have no publication path: the
emitter command takes only the releases above. A US annual-projection build publishes
into `microcosm-us-2024-annual`, carrying its base national build's files
([the annual guide](docs/us-annual-static-aging.md)); its base is a
calibrated national build, not yet a source enrichment. An annual projection
of an ACS local-area build publishes into `microcosm-us-2024-local-annual`,
carrying its base local build's files
([the local projection guide](docs/us-local-annual-projection.md)).

**The switch.** The US, UK and BE repositories each moved once to build
folders, with a one-time tool: the US and UK repositories' builds from tags,
BE's from untagged folders on `main`, and all three from `latest*.json`
pointer files. It copied each build it moved into its folder, then in one
commit wrote `releases.json` and deleted every pointer file, and later
deleted the old layout's files from `main`: the files each tagged build
overwrote directly in
`releases/<release>/`, each release-per-build or untagged folder
`releases/<folder>/`, and the dataset files (`.h5`, `.hdf5`, `.npz`) at the
repository's root. The tool was removed once BE had moved; its last version
is in Git history at `d3b7f4b4a`. Build folders and `releases.json` are now
the only layout on each repository's `main`. Every tagged build stays
readable at its tag, which is where Microcosm's tag references read it, and
every deleted file stays in `main`'s history, with its large (LFS) objects.
A moved build's release manifest names where it came from in
`migrated_from`: its tag, or BE's old untagged folder, with the commit it
was copied from and the SHA-256 of the manifest it was rewritten from. A
moved BE build's folder holds no dataset; its manifest lists the files the
folder holds and keeps its old `artifacts` map as `unpublished_artifacts`
([the release contract](docs/release-contract.md), C1).

`microcosm-publish-release-build` publishes only the two manifests, the
artifacts the release manifest declares and the checksum ledger. The US
fiscal-refresh tool therefore binds the verdicts of the checks it runs after
writing the H5 as manifest artifacts: `input_coverage.json`,
`input_mass_parity.json`, `qrf_tail_concentration.json`,
`reform_coverage_smoke.json` and `stored_inputs.json`. Both manifests also
record the base-specific QRF tail register (`qrf_tail_register`), the export-mass
reference and the stored-input verdict (`stored_inputs`), so a waiver ships
with the release it waives, and a `gate_evidence` block that says of each
verdict whether it is bound, skipped by flag or never evaluated. A
`--scf-education-debt` build also lists its two SCF education-debt fit tables,
`us_scf_education_debt_fit.json` and `us_scf_education_debt_calibrated_fit.json`,
as manifest artifacts (microcosm#1074).

The QRF tail gate checks a sparse QRF output only when it has 500 or more
carriers, the records with positive weighted absolute mass, and reports one
with fewer as thin. It fails a checked column whose top 100 records carry
more than 75% of its weighted absolute mass, unless the committed
`us/qrf_tail_reviewed_exclusions.json` has an in-force receipt for the column
on this base. Stale and unused receipts fail a separate check. The top-100
test cannot see one record carrying a fifth of a column: in #1259's seed-0
rerun of the #1251 chain, one tax unit of weight 644.7 carried 21.7% of line
32's weighted absolute mass at initial weights, while the top 100 of its
16,001 carriers carried 45.1%.
`qrf_tail_concentration.json` therefore also reports, for every numeric QRF
output, dense and thin ones included, the largest single record's share of
the weighted absolute mass and that record's weight, beside the top-100 share
(`surface.single_record_concentration`). These numbers never change the
gate's verdict: the release tool measures after the gate runs and lists an
output it cannot measure under `unmeasured` with the reason. A column with no
mass reports no share. The dry run reports the same two numbers at base weights,
and the post-export probe compares the block, unmeasured reasons included.
`final_weight_report.single_record_concentration` in the same file repeats the
measurements at final weights, and `final_weight_report.above_single_record_share`
lists the outputs where one record carries more than 5%. That list marks outputs
to look at and decides nothing.

A US release may not store a column that looks like a policyengine-us variable
(lowercase snake_case) unless the engine it is certified against defines that
variable or `microcosm.data.stored_inputs.US_STORED_NON_VARIABLE_COLUMNS`
registers the column with a reviewed reason (microcosm#1026: the engine
ignores such a column, which is how a renamed WIC take-up input shipped
unread). Three release seams refuse one, each against the engine the release
records as built-with:

- the fiscal-refresh tool, in its batched pre-export gates, and it grades the
  written H5, which must earn the same verdict (the exact-k ladder lane runs
  this tool);
- the source-enrichment probe, at certification, validation and publication;
- the ACS local-area chain's package stage, before it assembles the release
  directory.

A refusal names each column: rename it to its live input, or add a reviewed
register entry. The published default, its reported-receipt child and the
2026-09-23 ACS local-area release built on that child all store two retired
engine inputs, `would_claim_wic` and `medicare_part_b_premiums` (replaced by
`takes_up_wic_if_eligible` and `medicare_part_b_premiums_reported`), so each
would now be refused.
Check local files from HDF metadata alone with
`uv run python -m microcosm.data.stored_inputs path/to/populace_us_2024.h5`.

The publisher cannot run the check without the engine, so it requires each
lane's verdict as release evidence instead (microcosm#1034), from JSON alone. A
US national calibration release must bind `stored_inputs.json` (a
`gate_evidence` status of `bound` and a manifest artifact) and carry the same
`stored_inputs` block in both manifests, bound to the H5 they pin. The verdict
must name the built-with engine; a certified release must have refused nothing,
and an evidence release must carry each refusal line verbatim in
`known_failures`. A US local-area release must list the package stage's
`stored_inputs` gate, naming the built-with engine and the microdata sha256 the
release ships. No release already on the Hub carries this evidence, and none is
exempt. Nothing re-validates a published release automatically. The two paths
that run the contract on one again are re-certifications: a publish retry of
its local directory, and an annual build, which carries a national base's
files into `microcosm-us-2024-annual`. Every
published US national base already fails the unchanged calibration-diagnostics
schema rule. A local-annual build carries its base local build's gate, which
must certify that build's H5, so its base must have been packaged with the
check. So publishing one again means rebuilding or re-packaging it, which runs
the check. An
evidence-tier certification that ships a stored-input refusal needs a per-run
`--evidence-failure-owners` entry naming its owner; the standing owner register
covers none.

The ACS local-area package stage also grades the calibrated H5's SPM
measurement composition (microcosm#1263;
`microcosm.build.us_runtime.spm_measurement_gate`). spm-calculator refuses a
whole simulation's SPM measurement when one unit it measures has no classified
adult (`age >= 18 or (age >= 15 and is_spm_independent_minor_role)`), and an
engine that does not scope SPM by measurement universe, such as
policyengine-us 2.2.1, measures every unit. The stage refuses an artifact on
which any unit the built-with engine measures has no classified adult, or
whose stored role is missing, null or not Boolean. It records the counts,
split by source SPM universe, as the `spm_measurement_composition` gate,
bound to the microdata sha256. The publisher requires that gate of every US
local-area release. See [the ACS SPM role page](docs/us-acs-spm-role.md#the-release-gate).

Each check grades one engine version, the built-with one. A source-enrichment
bundle certified with a publisher compatibility range admits versions no check
measured, later ones and possibly earlier ones; the bundle records the version
that was measured as `compatibility.claim_measurement`, and the SPM-role
runbook says how to grade a candidate against another released version before
declaring a range.

US exact-k ladder builds are builds of the national release. Run
`tools/build_us_exact_k_ladder_release.py`. Its config records SHA-256
hashes of the current build's target names and of its target values as
`targets.target_names_sha256` and `targets.target_values_sha256`, copied from
`target_surface.names_sha256` and `values_sha256` in that build's
`calibration_diagnostics.json`; the build refuses its own target set when
either hash differs. The full target-set hash is not compared. The launcher
reads no diagnostics file: the build is compared with the current build at
promotion, and a config that still names `targets.incumbent_diagnostics` or
`targets.incumbent_diagnostics_sha256` is refused. The launcher runs the
national builder,
which writes the build's own files to `<out>/build/`, and records in
`package_result.json` the release, the build, its directory, the release
directory certification places it in, `<out>/releases/microcosm-us-2024-national/`,
the command that certifies it, `publish_command`, `promote_command` and
`promotion`, a sentence saying that promoting makes the build the US default. The launcher runs
neither command (`automatic_publish: false`, `makes_current: false`). The
build and its certification stage like any other US build, under the build's
ID; the launcher's `--no-staging` passes the opt-out on.
`publish_command` lists the build in the national release without making it
current; until `promote_command` makes it current, it loads only by name,
with `microcosm.data.load("us", build="<build>")`.

Evidence-tier builds (microcosm#506) are builds of their own release,
`microcosm-us-2024-evidence`: the best available artifact when the release's
validation checks failed. A build has no tier (microcosm#1585 item 11):
`tools/certify_build.py <out> --evidence-release` certifies a
finished build at the evidence tier, recording every failed check with an
owner issue, from `--evidence-failure-owners` or the standing register
(`us_runtime/data/evidence_failure_owners.json`), in the release manifest's
`known_failures` block, or refuses. It places the build in
`<out>/releases/microcosm-us-2024-evidence/`, under its build ID with an
`-evidence-` segment, and prints the same two commands. `microcosm-publish-release-build` checks a build of that release
with the evidence contract, which refuses a build in the certified shape; the
certified contract refuses the evidence shape, so an evidence build can't be
published into the national release. The evidence release is never the
repository's default, so `microcosm.data.load("us")` never loads its builds.
Its current build in `releases.json` took the place of `latest-evidence.json`,
which the US switch deleted with every other `latest*.json` file.

No release command posts a Slack alert: `microcosm-publish-release-build`
sends none, and the calibration diagnostics dashboard posts release alerts
from changes to `releases.json`.

UK builds need no signing key: building, certifying, assembling and
publishing read no key from the environment, and the check reports
(`spine_gates.json`, `terminal_gates.json`, `release_cut_gates.json`, the
dense release's `uk_local_gates.json`) and the national certification
(`release_certification.json`) carry no signature. They are tied to the build
by SHA-256 digests. The certification records the SHA-256 of each national
check report and of the score receipt, and the release manifest lists
`release_certification.json`, `spine_gates.json`, `terminal_gates.json`,
`release_cut_gates.json` and `score_vs_reference.json` with their SHA-256
digests. The dense release's `uk_local_gates.json` is listed in its release
manifest and its SHA-256 is recorded in the candidate manifest's
`outputs.local_gate_report.sha256`. At upload the release contract recomputes
the SHA-256 of every local file the release manifest lists and refuses a
mismatch; it also refuses a national release whose manifest omits one of
those five files, or whose certification's `candidate.sha256` differs from the
SHA-256 the manifest records for the national dataset. Exact-k releases
accept only the schema-5 check report.
