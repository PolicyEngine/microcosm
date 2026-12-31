# Route A release driver

`route_a.sh` builds a US PUF-support base, dry-runs the release's gates on
it, then builds the fiscal-refresh release build of the national dataset from
that base, with every household (the dense build), then a sparse build of
`SPARSE_HOUSEHOLDS` households on the same base and compiled targets (see
"The sparse national build"). The dense build is the run's household file:
it is never probed, and it is certified and uploaded only as the donor of
the US local-area build, after the sparse build. The run goes on with the
sparse build (tracker task 3.1 · 6):

1. certifies the sparse build into `microcosm-us-2024-national` with
   `tools/certify_build.py`, which runs the release's post-export checks on
   the written H5 and writes the manifests verification and the upload read;
2. runs the release-gate preflight on the certified build's release manifest;
3. verifies the build (`microcosm-verify-release-build`), which writes its
   verification report from the check results of every part the run wrote;
4. stages the build folder with that report
   (`microcosm-stage-release-build`), unless `ROUTE_A_STAGING=0`;
5. uploads the build (`microcosm-publish-release-build`) when the report's
   build group passed and the build is a release candidate. The upload makes
   it the release's current build when the report's promotion group passed,
   and notifies the collector either way.

Then, unless `LOCAL_AREA=0`, the run goes on with the dense build and the US
local-area release, `microcosm-us-2024-local` (tracker task 3.1 · 9,
`local_area.sh`; see "The US local-area build"): it certifies, verifies with
its promotion group skipped, stages and uploads the dense build into the
national release without making it current, then builds the local-area
release from the dense build's households and verifies, stages and uploads
it as it does the sparse build.

Every stage after the release runs online with the builder's own Hugging
Face token, and the run checks at its start, before any long step, that the
token can write the repositories it stages and uploads to. A build has no
tier: its own files are in `<release-out>/build`, and certification places
them in the national release's folder, `<release-out>/releases/microcosm-us-2024-national`.
The run exits 0 when the build became the release's current build, 5 when it
was uploaded and not made current, 3 when it was not uploaded, and 4 when the
release-gate preflights were blocked, or 3 when its report does not allow the
upload either (see "Hand-off"). A run that built the
local-area release exits with the worse of the two builds' outcomes, in the
order 3, 4, 5, 0, and a run that stops for a reviewed-fill ruling exits 6.

`route_a.sh --probe` on the same `RUN_ROOT` probes an accepted sparse build on
a 5% household sample with certification's own post-export checks, in about
10 hours for a sample of a 352,932-household export (2 October 2026), where a
dense build's certification took 8.0 hours on the build Mac (16 December
2026); neither has been timed for a sparse build. It certifies nothing.
`route_a.sh --rebuild` sets the accepted builds aside, keeping them on disk,
and builds both releases again on the accepted base, until the sparse build
is certified;
a certified build, which every run that does not skip its checks makes,
builds again under a fresh `RUN_ROOT` with `BASE_FROM_RUN` naming the run.
`route_a.sh --sample` builds no base: it draws a household sample of an
existing base H5 and builds the release on it, as a diagnostic that is never
certified (see "Sample mode").

A rerun on the same `RUN_ROOT` skips the accepted stages. Once both builds
are accepted, the driver does not hash the raw inputs again, since the stages
after them read none of them. `--certify`, which asked for certification
before every run certified, is refused, and so are `ROUTE_A_CERTIFY` at any
value, `ROUTE_A_CERTIFY_TIER` at any value but `certified`, and a non-empty
`ROUTE_A_EVIDENCE_FAILURE_OWNERS`: no run certifies at the evidence tier.

A build whose release gates fail still writes its H5 and its record and exits
3. The release stages accept that exit, so the build is kept, and the sparse
release runs after a dense one that failed its gates. A sparse build that
failed them is certified with `--checks report`, which records each failure
in `certification_failures.json` and the national release part's check
results, verified, and staged with its failed report; it is not uploaded,
and the run exits 3. So is the sparse build of a run whose build mode is
`report`. A run whose build mode is `skip` is not certified, since
certification refuses a build whose checks were skipped: it ends after the
sparse build with `ROUTE_A_BUILT.json` and exits 3. Its base was built with
its checks skipped, and a run builds on a base its `RUN_ROOT` accepted with
relaxed checks only when its own build mode is the same, as with
`BASE_FROM_RUN`; it stops at its start otherwise, since verification would
take the base's mode and fail the build group. `--rebuild` keeps the base,
so a build to ship from such a run is built again under a fresh `RUN_ROOT`,
without `BASE_FROM_RUN`. Certifying at a
later commit, which `tools/certify_build.py` allows when that
commit changes only tests and their helpers (the root `conftest.py`
included), docs (`docs/`, `LICENSE`, and Markdown or reStructuredText outside
the packages' sources), changelog fragments and the standing register, is
done by hand from a checkout of that commit; the driver certifies in the
build's own worktree.

The driver, `local_area.sh` (its dense build and local-area stages, which
it sources), `supervise.py`, `sample_series.py`, `check_flags.py`,
`check_registry_pins.py` and `with_hf_token.sh` live together here. The driver, supervisor and sampler
originated in the off-repository Route A tooling. The release and certify
stages enable staging telemetry by default; `ROUTE_A_STAGING=0` restores
`--no-staging` for both; when the build staged and its certification does not,
the build manifest records the opt-out.

## Configure and run

For a US national build, follow
[the national build runbook](../../docs/national-build-runbook.md): it lists the
host, inputs, steps and times, and the certification and upload that follow.

Copy the example and edit its paths and commit before running:

```bash
cp tools/route_a/route_a.env.example tools/route_a/route_a.env
# Edit tools/route_a/route_a.env, then resolve without launching a stage:
bash tools/route_a/route_a.sh --resolve
# After reviewing inputs.resolved.json and every BLOCKER in resolve.log, build
# the dense build, then the sparse one, and certify, verify, stage and upload
# the sparse build:
bash tools/route_a/route_a.sh
# Or, on the same RUN_ROOT, probe an accepted sparse build:
bash tools/route_a/route_a.sh --probe
# Or make another sparse build from the dense one: set another
# SPARSE_HOUSEHOLDS in route_a.env, then
bash tools/route_a/route_a.sh
```

Each stage keeps its configuration, supervisor records, child log and
resource samples in the run directory, beside the build's own records and
diagnostics, so a run's evidence is collected from `RUN_ROOT` alone; the
runbook's "Sending the evidence" gives the command, which leaves every data
file out.

`ROUTE_A_ENV=<settings-file>` selects another settings file. The local
`route_a.env` is ignored by git. The example uses shell defaults, so a
nonempty environment override wins. `ROUTE_A_STAGING` accepts only `0` or `1`;
an explicitly empty value is refused. Do not put credentials in either file.
`RELEASE_EXTRA_ARGS` and `PREFLIGHT_NEW_LINEAGE_ARGS` retain shell word splitting;
embedded quotes do not quote paths, and paths used there must have no spaces.

All machine locations come from the settings file:

| Setting | Purpose |
| --- | --- |
| `PE`, `MAIN`, `WT_ROOT` | PolicyEngine root, git repository used for fetching refs and creating worktrees, and detached build/preflight worktree parent |
| `RUN_ROOT` | Driver lock, logs, input resolution, terminal hand-offs and `run-<12-character-commit>` directories |
| `CHAIN_ROOT`, `CHAIN_LOG` | Previous overnight chain's supervisor run parent and chain log |
| `DISK_PATH` | Filesystem checked by the driver's free-space wait |
| `UV`, `PYTHON` | uv executable and engine-free interpreter for the static parser check |
| `STORAGE`, `EDU` | Processed ASEC/PUF/ACS inputs and the pooled years' three ASEC Census person archives (see "ASEC pool") |
| `FEED`, `LADDER`, `SSI`, `SCF` | Pinned Ledger feed, block ladder, SSI prior basis and SCF summary extract |
| `AGENT_SECRET` | Credential helper executable the token wrapper (`with_hf_token.sh`) reads the builder's Hugging Face token from (`HUGGING_FACE_TOKEN_MAX`) for the releases and every stage after them. The run checks at its start that the token can write the US staging repository (unless `ROUTE_A_STAGING=0`) and `policyengine/populace-us` (unless the run stops before its upload: `--probe`, `--sample` or build mode `skip`), and stops with the check's own lines when it cannot. |
| `ROUTE_A_CHECKS` | The build mode and the promotion mode: one of `enforce`, `report` or `skip` sets both, and `build=<mode>` and `promotion=<mode>`, separated by one space, set one each, at most once each, the other being `enforce` (the rules `microcosm-verify-release-build` reads its `--checks` by). The build mode is how the base's and the release's checks run, passed to both tools as `--checks`: `enforce`, the default, passes nothing, and a failed check stops the stage; `report` runs every check and records the failures without stopping on them; `skip` runs none. The `release-dry-run` and `sparse-release-dry-run` stages run only at `enforce`. At `report` the `preflight-base` and `preflight-release` stages run with `--checks report` and also accept exit 1, and certification runs with `--checks report`, so a build with failed checks is verified and staged with a failed report and not uploaded; at `skip` no preflight runs and the build is not certified, verified, staged or uploaded. The promotion mode reaches only verification, as `--checks promotion=<mode>`, and decides whether an uploaded build becomes the release's current build. `RELEASE_EXTRA_ARGS` may not carry `--checks`. Any other value is refused. |
| `REFERENCE_BUILD` | Optional: a listed build of the national release for the export input-mass check to compare with, in place of its current build. Certification is then given `--reference-build`, so the build's record says the comparison was pinned, and verification's promotion group fails: the build is uploaded and not made current, and no `promote_command` is printed, since the promotion refuses a forced reason for that entry. |
| `SPARSE_HOUSEHOLDS` | The household count of the sparse build, a whole number above 0, passed to the sparse release as `--l0-target-records`. Required by a run that builds, `--rebuild` and `--resolve` included; `--sample` and `--probe` need none. Without it the driver stops before any stage. `RELEASE_EXTRA_ARGS` may not carry `--l0-target-records`, which would make the first release, the dense build of every household, a sparse one. |
| `SPARSE_MAX_WEIGHT_RATIO` | Optional: a number above 1, passed to the sparse release as `--max-weight-ratio` in place of any `RELEASE_EXTRA_ARGS` gives the dense release. Unset, `RELEASE_EXTRA_ARGS`'s cap holds, or the release tool's default of 5. |
| `SPARSE_TARGET_LOSS_MULTIPLIERS` | Optional: space-separated `NAME@PERIOD=MULTIPLIER` entries, each passed to the sparse release as `--target-loss-multiplier` in place of any `RELEASE_EXTRA_ARGS` gives the dense release. Each multiplier is a positive number, no name twice, and each name a row name of the dense build's calibration diagnostics, checked before the sparse release starts. |
| `LOCAL_AREA` | `1`, the default, or `0`. At `1` a run that builds goes on after its sparse build's upload with the dense build's stages and the US local-area build (see "The US local-area build"); at `0` it ends after its national builds. |
| `LOCAL_PUMA_LADDER` | The PUMA ladder (`us_puma_ladder_2020.npz`) both local-area tools read, an absolute path; required by a run that builds (and `--resolve`) when `LOCAL_AREA=1`, and checked with the run's other inputs at its start (a rerun that only certifies skips that check) and again as the local-area stages start. |
| `LOCAL_COMMIT` | Optional: the pushed commit the reviewed-fill check and the local-area tool's steps run at, in a worktree of their own; the build commit by default. The commit check holds it to the build commit's rule (on an origin branch, and reachable from `origin/main` unless `REQUIRE_ON_MAIN=0`), and requires that it descends from the build commit and that its `uv.lock` locks the same policyengine-us. The run directory stays `run-<build commit>`. Set it after a stop for a reviewed-fill ruling. |
| `LOCAL_STAGING_ARGS` | `tools/build_us_acs_multispine_base.py`'s other options (the runbook's step 1), split into words as `RELEASE_EXTRA_ARGS` is. The driver sets `--base-h5`, `--donor-release-manifest`, `--puma-ladder`, `--out-h5` and `--summary`, and refuses them, any `--allow-` option and `--max-households` here. |
| `LOCAL_RELEASE_ARGS` | `tools/build_us_acs_local_release.py`'s other options (the runbook's step 3), given to each of its steps. The driver sets `--stage`, `--staging-h5`, `--staging-summary`, `--checkpoint-dir`, `--ladder`, `--out-h5`, `--out`, `--feed`, `--feed-sha256`, `--donor-snap-take-up`, `--checks` (the build mode) and `--no-staging`, and refuses them here, with any `--allow-` option, a `--sample-fraction` other than 1, and the donor options (`--donor-h5`, `--donor-release-manifest`, `--donor-build-manifest`, `--donor-calibration-diagnostics`), since staging records the dense build's files. |

Choose a pushed `COMMIT`; the example deliberately leaves it empty, and run
the driver from a checkout of it: the driver loads itself and its helpers
from the directory it runs in, and the commit check refuses a copy that
differs from `tools/route_a/` at `COMMIT`. The export input-mass check
compares the export with the national release's current build, as the Hub's
`releases.json` names it (microcosm#2088). The run resolves that build once,
before the base, with `tools/resolve_us_reference.py` at `COMMIT`, and keeps
it in `$RUN_ROOT/reference`: `input_mass_reference.json`, which the preflight,
the dry run and the release read, and `reference.json`, which names the build
and the record's SHA-256. A Hub failure stops the run in minutes. A rerun,
`--rebuild` included, keeps that reference; the rerun key hashes the record,
and a record changed after resolution stops the run. `REFERENCE_BUILD` names
a listed build instead, recorded as pinned; to change it, use a fresh
`RUN_ROOT`. `--resolve` says which reference the run keeps or will resolve.
`EXPORT_MASS_REF_H5`, which named a file by hand with no pin, is retired: a
settings file that sets it is refused. Two more settings are retired the same
way. `RELEASE_DESPITE_PREFLIGHT_FAIL`, set to `1`, let the run go on after
a base preflight that failed; `ROUTE_A_CHECKS=report` replaces it, and a settings
file that sets it to anything but `0` or empty is refused (settings files
copied from the example set it to `0`, which still starts).
`QRF_TAIL_EXCLUSIONS` named a QRF tail exclusion register the release read;
the release tool now reads its QRF tail exclusions from the committed list
`packages/microcosm-build/src/microcosm/build/us/qrf_tail_reviewed_exclusions.json`,
a settings file that sets `QRF_TAIL_EXCLUSIONS` to anything but empty is
refused, and `QRF_TAIL_EXCLUSIONS_SHA` is not read.
`tools/route_a/sparse_cut.sh`, which made a sparse build from a finished
dense run in a `RUN_ROOT` of its own, is retired: every run that builds now
makes its sparse build itself. Its settings, `SPARSE_CUT_FROM_RUN`,
`SPARSE_CUT_HOUSEHOLDS`, `SPARSE_CUT_MAX_WEIGHT_RATIO`,
`SPARSE_CUT_TARGET_LOSS_MULTIPLIERS` and `SPARSE_CUT_RUN_ROOT`, are refused
when set to anything but empty; `SPARSE_HOUSEHOLDS`,
`SPARSE_MAX_WEIGHT_RATIO` and `SPARSE_TARGET_LOSS_MULTIPLIERS` take their
place. By default
the build commit must be reachable from `origin/main`, carry the SPM role stage,
pin the expected feed and ASEC inputs, carry the expected district crosswalk,
and declare the driver's base and release flags. `PREFLIGHT_COMMIT` defaults to
the build commit; with gate preflights enabled it must be on a remote branch.
The static release flag check
reads `add_argument` declarations without importing the release tool, including
flags in `RELEASE_EXTRA_ARGS`.

## Sample mode

`route_a.sh --sample` builds the release on a household sample of an existing
base H5, within a 32 GB machine's memory, so the release can be compared
between commits on the same sample. It builds no base and certifies nothing.
Its settings:

| Setting | Purpose |
| --- | --- |
| `SAMPLE_BASE_H5`, `SAMPLE_BASE_SHA` | The base H5 to sample and its sha256, both required. The input check hashes it before any stage. |
| `SAMPLE_FRACTION`, `SAMPLE_SEED` | The fraction of source households drawn (default `0.05`) and the draw's seed (default `0`). |
| `SAMPLE_DRAWN_RECEIPT`, `SAMPLE_DRAWN_SHA` | Together, a sample another run drew: its `sample_receipt.json` and the sha256 of the sampled H5 beside it. The run then draws none and builds on that sample (see "Comparing two commits"). |

The run:

- hashes only the base H5 it samples and the release's own inputs (the
  Ledger feed, the SSI prior basis and the SCF extract), not the base stage's
  raw inputs, and resolves its export
  input-mass reference as a full build does;
- needs, at the build commit, `tools/sample_us_base_households.py` declaring
  `--base`, `--fraction`, `--seed` and `--out`, and a release parser that
  declares `--sample-receipt`;
- runs the prefetch, then the `sample` stage, which draws whole source
  households of `SAMPLE_BASE_H5` into `<run>/sample/` beside the sampler's
  `sample_receipt.json`, then the release-gate dry run on the sample (with
  `ROUTE_A_DRY_RUN=1` and `ROUTE_A_CHECKS=enforce`, the defaults), then the
  release with `--base-h5` naming
  the sample and `--sample-receipt` naming its receipt;
- with `SAMPLE_DRAWN_RECEIPT`, runs no `sample` stage: it reads the receipt,
  stops unless the receipt is `tools/sample_us_base_households.py`'s, drawn
  from `SAMPLE_BASE_SHA` with `SAMPLE_FRACTION` and `SAMPLE_SEED`, and naming
  `SAMPLE_DRAWN_SHA`, hashes the sampled H5 beside the receipt and stops
  unless it is `SAMPLE_DRAWN_SHA`, then builds on that H5 with that receipt.
  A run directory that drew a sample of its own stops instead;
- gives the build an ID of the form
  `populace-us-2024-sample-<7 characters of the sample's sha256>-<12-character commit>-<UTC time>`:
  the release requires `-sample-` in a sample build's ID and refuses it in any
  other build's, and the dry run reads the release's own ID;
- runs no base preflight and never stages (it sets `ROUTE_A_STAGING=0`,
  whatever the settings say), so its start check checks no repository;
- stops each stage at the memory budget, as a full build does (24 GiB on a
  32 GiB machine by default), and waits for free memory only before a stage
  that runs a pooled stage, as a full build does (none does in a sample run
  today);
- keeps its stages in `sample-<12-character-commit>` beside the full build's
  `run-<12-character-commit>`, so the two never share an accepted stage;
- stops at the build record with `ROUTE_A_SAMPLED.json`, which names the
  sampled base and its sha256, the fraction and seed, the sample and its
  receipt with their sha256, the build directory and record, whether the
  build failed its release gates, the result of the dry run that checked the
  build, as recorded in `<run>/release-dry-run.result` when its release
  started (or that none did, with `ROUTE_A_DRY_RUN=0` or a
  `ROUTE_A_CHECKS` other than `enforce`), and
  `sample_drawn_by_this_run`, false when the run built on a sample another
  run drew. The build record holds the memory budget the release read. It exits 0, or 3 when the build failed its release
  gates.

The release records the sample in its build record, and certification refuses
a build whose record names a sample, so a sample build is never published. A
rerun keeps a sample already drawn (accepted by a driver, or finished by the
supervisor of a driver that was stopped) only for the sampler command and base
sha256 it was drawn with, and an accepted build only for the release command
and inputs it was built with; with other settings it stops and says to move the
sample run directory aside, since `--rebuild` is a mode of its own. A fresh
draw first moves an earlier attempt's sample directory aside.

```bash
# In route_a.env: SAMPLE_BASE_H5=<path to the base H5>, SAMPLE_BASE_SHA=<its sha256>
bash tools/route_a/route_a.sh --sample
```

## Comparing two commits

A change to the US build should leave the 5% national run's outputs
byte-identical unless it means to change them. `tools/run_us_before_after.py`
runs the 5% national run at two commits on the same sample and reports every
difference in the H5 datasets, the calibrated weights, the target values and
the diagnostic values:

```bash
.venv/bin/python tools/run_us_before_after.py run \
  --settings tools/route_a/route_a.env \
  --before <commit> --after <commit> --out <comparison folder>
```

Each side is a 5% national run, a data build: it reads the inputs the
settings name, uses up to the memory budget (24 GiB on a 32 GiB machine by
default), and takes hours. The command:

- runs the before commit in `<out>/before`: the worktree route_a.sh uses for
  that commit (`$WT_ROOT/microcosm-route-a-<12 digits>`, made if missing),
  and that commit's own `route_a.sh --sample`, with `RUN_ROOT` set to the side
  folder. Its settings, `<side>/route_a.env`, read the `--settings` file and
  then set `COMMIT`, `RUN_ROOT`, an empty `PREFLIGHT_COMMIT` and
  `STOP_BEFORE_RELEASE=0`. A side whose route_a.sh exits without writing
  `ROUTE_A_SAMPLED.json` has not finished;
- then runs the after commit in `<out>/after` on the before side's sample,
  setting `SAMPLE_DRAWN_RECEIPT`, `SAMPLE_DRAWN_SHA` and the sample's base,
  fraction and seed from the before side's `ROUTE_A_SAMPLED.json`, so both
  builds read the same households;
- sets `MICROCOSM_THREADS` and every variable
  `tools/us_build_thread_environment.py` fills to one count on both sides
  (`--threads`, by default the smaller of the CPU count and 16), and records
  the count, the operating system, CPU architecture and CPU model, and
  route_a.sh's exit code in `<side>/before_after_side.json`;
- compares the two builds into `<out>/comparison` with
  `tools/compare_us_sample_builds.py`, and exits with its code.

A commit whose `route_a.sh` has no `--sample` mode, or, for the after side, no
`SAMPLE_DRAWN_RECEIPT` setting, is refused before anything runs: run a branch
of that commit that carries them. A commit that is not on `origin/main` needs
`REQUIRE_ON_MAIN=0` in the settings, as for any route_a.sh run. A side folder
is resumed by running the command again, and refused for another commit or
thread count. Both sides read one `CROSSWALK_SHA`, and with
`LOCATION_RULE=legacy` the driver names another crosswalk since microcosm#2113.
To compare commits on either side of that change, set `LOCATION_RULE=block_v1`
and `CROSSWALK_SHA` to the 117th file's digest, or change `CROSSWALK_SHA` after
the before side has finished and pass `--reuse-before`. A release that was
stopped and resumed reads the target frame
it saved before stopping, and its `calibration_diagnostics.json` records
under `build.target_compilation.target_materialization_batching` that it
simulated nothing, where an uninterrupted run records its simulations; the
comparison reports that field as a difference. `--reuse-before <RUN_ROOT>` compares a
finished run of the before commit instead of running it again; the after
side then uses the thread count that run's calibration recorded, and a run
whose side record names another operating system or CPU architecture is
refused before the after side starts. `side --commit <commit> --side-root
<folder> [--sample-from <RUN_ROOT>]` runs one side alone.

Run the same commit on both sides first. Its comparison should be identical;
if it is not, the build does not give the same bytes run to run on this
machine, and a difference between two commits cannot be put down to the
change.

`tools/compare_us_sample_builds.py <before RUN_ROOT> <after RUN_ROOT> --out
<folder>` compares any two finished sample runs, and the run folders may be
given relative to the current folder. It needs only numpy and h5py.
It compares every file in the two build folders: an H5 file by its groups,
datasets and attributes (a pandas table by column, with the differing rows'
`<table>_id`; an attribute that cannot be read is a difference), `.npy` and
`.npz` arrays element by element (the final household weights with
household IDs, the calibration archive's per-target arrays with its target
names, other rows by position), JSON files value by value, and other files
by their bytes or lines. Values are compared bit for bit: `-0.0` differs
from `0.0`. Each side's sample, build, run and worktree folders and its
release ID are replaced by placeholders before comparing; for a run with no
side record, any path to a worktree route_a.sh made becomes `<worktree>`. A
SHA-256 equal to the digest of a file in the side's build folder becomes
`<sha256 of PATH>`, naming that file, which is compared itself: the release
records digests of files that hold its release ID. The fields that hold run metadata or fingerprints of how
the build works (run IDs, times, commits, code digests, the full target-set
digest, the target caches under `build.target_compilation`, and the
target-frame code versions in a failed build's `final_household_weights.json`)
are named in one place, `IGNORED_FIELDS`, `IGNORED_KEY_NAMES` and `IGNORED_KEY_SUFFIXES` in the
tool, each with a test; they are not differences, and the report lists each
one that differed.

It refuses two runs on different samples, whose calibrations recorded
different thread counts or none, or whose side records show different thread
counts, operating systems or CPU architectures. It warns when the CPU models
differ, when a side has no side record (a run the tool did not start), and
when a build failed its release checks. It writes `comparison.json`, with,
per file and per column or field, the values compared and differing, the
largest absolute and relative differences, both sides' totals and the IDs of
up to 10 differing rows, but no household's values, and the ignored fields
that differed; and `comparison.md`, a summary. It exits 0 when every compared
value is identical, 1 when any differs, and 2 when it refused or stopped on
an error it did not expect.
`--absolute-tolerance` and `--relative-tolerance` are for diagnosis: they split
each differing count into the values within `|after - before| <= absolute +
relative * |before|` and those outside, and never change the exit code.

## ASEC pool

The base pools main's default ASEC years,
`asec_sources.ASEC_DEFAULT_POOL_INCOME_YEARS`: income years 2023-2025 (ASEC
2024-2026), passed newest first. Max moved Route A to this pool from the first
certified build after November 2026 (d2603, 7 November 2026). `STORAGE` holds
`census_cps_2025.h5`, `census_cps_2024.h5` and `census_cps_2023.h5`, and `EDU`
holds `asecpub26csv.zip`, `asecpub25csv.zip` and `asecpub24csv.zip`.
`tools/fetch_us_asec_sources.py` resolves each H5 against its pin and prints
its path; copy or link the file into `STORAGE` under its own name.
`fetch_asec_education_assistance_source(year, cache_dir=EDU)` downloads an
archive into `EDU`, verifies it and extracts its person file there.
`--resolve` hashes them all. The base also reads the LKWEEKS sidecar, the
income-2022 archive `asecpub23csv.zip`, in every mode. The driver passes no
path for it: the prefetch stage fills the fetcher's cache,
`~/.cache/microcosm/cps/asec_2023/`, and the base checks the pin there.

The driver writes each year and pin out. Its build-commit check parses
`ASEC_SOURCE_ARTIFACTS` in `asec_sources.py` and
`ASEC_EDUCATION_ASSISTANCE_ARCHIVES` in `education_assistance_source.py` at
the build commit with `check_registry_pins.py`, and refuses the commit unless
each registry has one entry per pooled year pinning that year's digest. A
digest left in a comment, under another year or outside the registry does not
pass. The checker reads a registry only in the shapes those modules use (a
dict of keyword `ENTRY(...)` calls keyed by literal years, or a comprehension
keyed by each entry's `income_year`, optionally in `MappingProxyType` or
`types.MappingProxyType`), and
it trusts `ENTRY(income_year=Y, FIELD=X)` to store Y and X. It also refuses
the statements it recognizes as able to change the registry: a module-level
statement that rebinds it, a statement that reaches the module's name
(`global`, `:=`, a star import), an augmented assignment to its bare name
anywhere (in a class body it can read the module's registry and change it in
place), and anywhere a store or `del` into an
expression that names the registry, or a call whose callee names it, other
than the five read methods on the registry's bare name and any method of the
new dict `REGISTRY.copy()` returns (`REGISTRY.copy().popitem()` changes only
that dict). Those exemptions hold only where the name is the module's
registry: a name another scope binds may be any object, whose `copy` may
return the registry itself (`def reset(REGISTRY): REGISTRY.copy().clear()`
counts), and so may a class body's own read, which reads the body's namespace
first: a metaclass may have filled it, or the body itself through `locals()`.
A type parameter with the registry's name denies these exemptions
everywhere. A decorator, a class's metaclass and a raised exception or cause
are callees too, since Python calls them. A metaclass is the value of
`metaclass=`, the last `'metaclass'` value of a `**` dict display with string
keys, or all of any other `**` unpacking; a raise of a call whose callee does
not name the registry (`raise ValueError(f"... {sorted(REGISTRY)}")`) counts
only as that call. An attribute with the registry's name
(`sys.modules[__name__].REGISTRY`) names it, and `len(REGISTRY)` does not,
unless the `len` the call finds may be another: a scope the call looks `len`
up in binds or deletes it (its own, an enclosing function's or the module's;
`global len` in a function sends its lookups and bindings, and those of
functions inside it that do not bind `len`, to the module's); the call runs
in a class body's own scope, unless the body declares `global len`: that
scope reads the body's namespace first, which the metaclass may have filled
and the body itself may fill through `locals()`; the module stores or
deletes an attribute named `len` on any object (`builtins.len = ...`, but
also `notes.len = 3`; an annotation with no value stores nothing); a type
parameter is named `len`, since the checker does not model type-parameter
scopes; or the source names `__builtins__`, from which a function takes its
builtins. The index of the item stored into or deleted goes to the target's
`__setitem__` or `__delitem__` as an argument, and an augmented store first
reads the item with `__getitem__`, so the checker trusts the index as any
call's argument (`seen[REGISTRY[2025]] = 1` passes). It does not work out
which expressions yield the registry, so a conditional, a view or an iterator
built from it counts as the registry, and a method call on anything reached
through it counts even when it only reads, such as
`REGISTRY[2025].sha256.upper()`. A read of the registry that may run before
the module binds it (an earlier top-level statement, a class body, decorator,
default or annotation there, the registry's own value, or a target stored
into before the registry's name, as in `seen[len(REGISTRY)] = REGISTRY =
{...}`, but not a function's body) counts too, since importing the module may
stop there. That check is a best effort: its walk is static, so it also
counts a read Python may skip (in a branch that does not run, a `try` that
catches `NameError`, a generator expression's body or a deferred
annotation), which costs an edit. A name a function or comprehension binds
for itself is another variable, and a class body's binding holds only once
it runs; these stores and calls count in every scope. It trusts an entry's class: any use of an entry other than
calling it (reading, iterating, comparing, formatting, an operator, a `with`
statement, a class base, which runs `__mro_entries__`, or assigning it in a
class body, which runs `__set_name__`) runs that class's methods, which the
checker does not read (the pin modules' entry classes are frozen
dataclasses). Its promise, within that trust and the limits below: a source
it accepts, if it imports, runs with each pooled year resolving to the entry
the source shows. Every exemption (the builtin `len`, the read methods, a
bare copy's methods, the index stored into, an annotation with no value) is
one Python cannot use to change the registry, except through code the
checker trusts or does not follow as stated: the index goes to the target's
`__setitem__` or `__delitem__`, and a namespace written through an object can
put another object under a name. A
refusal may be of code that changes
nothing (`notes.len = 3`, a read-only method call through an entry), which
costs an edit, never a wrong pin. Its docstring lists the forms it reads and
what it does not follow: an alias; a name given as a string (`getattr`,
`setattr`); a namespace written through an object rather than bound by a
statement (`globals()`, `locals()`, `vars()`, a frame's `f_locals`, a trace
function, a function rebuilt by `types.FunctionType` with globals of its
own); `exec`; another module; a function that reads the
registry and is called before the module binds it; and code Python hands the
registry or an entry to as an argument, written or implicit: a call whose
callee does not name the registry, the other operand of an operator or
comparison (`REGISTRY == other` and `REGISTRY | other` call `other.__eq__`
or `other.__ror__` with it, or with the dict behind a `MappingProxyType`), a
container's `__contains__`, and a class pattern's `__instancecheck__`
(`match REGISTRY: case Ready():`). The same limits hold for `len`: one
rebound through a string or keyword name or written through a namespace
(`globals()["len"] = f`, `setattr(builtins, "len", f)`,
`vars(builtins).update(len=f)`, `locals().update(len=f)` at module level, a
function rebuilt by `types.FunctionType` with its own globals), through `exec` or in
another module is taken for the builtin. A change made any of these ways
reaches the base, which compares each ASEC CLI digest with the registry's
entry for its year when there is one and refuses an education-archive year
its registry does not pin. It reads the
blob's bytes as Python compiles them, so a byte-order mark and a coding line
count. A registry problem exits 3. A syntax or encoding error under the
running Python exits 4: a broken file, newer syntax, a NUL byte or an unknown
encoding. A resource failure while compiling, such as a parser stack overflow,
is a checker failure (exit 1). Those and any other failure block as "the
check ... failed (exit N)" rather than as the commit's problem. When `git show`
failed too, that message leaves git's error out, since a checker that stops
before reading can make git fail on the closed pipe; a failed read with a
checker exit of 0, 3 or 4 blocks as "could not read" with git's error.
It runs under `PYTHON`, so it keeps to Python 3.9; a `PYTHON` at least as new
as the pin modules' syntax tells a broken file from newer syntax.
`test_route_a_asec_pool.py` fails when the pooled years leave the
default pool or a pin leaves its registry, so the PR that pins a newer year
moves Route A too. Builds through the November 2026 certified build pooled
2022-2024. Each keeps the driver of its own commit, and main keeps their Modal
registrations, so their plans still validate.

## Resolving

`--resolve` (also `--dry-run`) fetches refs, hashes registered inputs, writes
`inputs.resolved.json`, reports commit blockers and launches no stages. It exits
nonzero for failed fetches or input problems; commit blockers are reported in
`resolve.log` and do not alone change that mode's exit status. A real run refuses
both input problems and commit blockers.

### A build from main

The feed and crosswalk defaults are the published run's, so a build from a
newer main commit usually needs settings beyond `COMMIT`. Run `--resolve`
first and set what its blockers name:

- **Feed.** When `us/chronicle_feed.json` at the commit pins another
  `facts_sha256`, the blocker names it. Set `FEED` to that feed's file,
  `FEED_SHA` to the digest and `FEED_BYTES` to the file's size.
- **Crosswalk.** When the packaged congressional-district vintage crosswalk
  changed, the blocker gives the commit's digest. Set `CROSSWALK_SHA` to it
  once the change is reviewed. `LOCATION_RULE` decides which file that is:
  `legacy` passes the 118th-to-119th crosswalk, the plan of the pinned feed's
  district rows since microcosm#2014, and `block_v1` passes the 117th-to-119th
  one. The default digest is the published run's 117th-plan file, so either
  rule needs the setting at a newer commit.
- **Interpreter.** A fresh worktree syncs with
  `uv sync --python "$UV_SYNC_PYTHON"` (default `3.14`). Without it uv takes
  the newest installed CPython, and the lock's torch wheels stop at 3.14. The
  sync marker records the setting, and a resumed chain whose setting changed
  stops rather than keep the old venv silently. A worktree synced before the
  marker recorded it keeps its venv whatever the setting, with a log line
  saying so, so an in-flight chain is not re-synced under it; remove the
  marker to re-sync. The sync drops `UV_FROZEN`: uv refuses `--locked`
  beside `UV_FROZEN=1`, which a profile shell may export.
- **Emitter.** `--resolve` reports the `microcosm-emitter` the release would
  start against the commit's `minimum_emitter_version.json`.
  `check_emitter.py` repeats the release's checks without importing
  microcosm:
  - the command is `MICROCOSM_EMITTER_COMMAND`, else `microcosm-emitter` on
    `PATH`;
  - `version` must exit 0 within 15 s and print a JSON object;
  - the version must be a release at or above the floor;
  - with telemetry required, the protocol list must hold version 1.

  With `MICROCOSM_TELEMETRY_REQUIRED=1` a failed check is a blocker, because
  the release would stop before any work. Otherwise it is a note: the release
  would run without collector telemetry or staging hand-overs. A relative
  command path is refused, because the stages run in the build worktree. A
  `MICROCOSM_TELEMETRY_REQUIRED` other than `1`, `0` or unset is a blocker, and
  so is a floor file without an `X.Y.Z` release, because the release refuses
  both. The driver exports both settings when the settings file sets them.
  Publisher preflight starts no emitter.
- **Location rule.** `LOCATION_RULE` sets how the base locates households
  (microcosm#1047, #696).
  - `legacy`, the default, draws a congressional district from SOI return
    counts, then a block within it. This is the published run's command, except
    that it passes the 118th-to-119th crosswalk (see "A build from main").
  - `block_v1` draws one 2020 census block per household within its CPS ASEC
    source geography, and takes every other geography from that block. The
    base then drops `--assign-congressional-districts` and
    `--congressional-district-seed`, and passes
    `--location-rule block_v1 --location-seed 0`. `--resolve` also checks that
    the base tool at the commit declares those two flags. It keeps
    `--ledger-facts`: under both rules the base ages the PUF donor to the
    target year from the feed (microcosm#1248).
  - The driver refuses any other value. `block_v1` needs a block ladder that
    carries each block's PUMA (see **Block ladder**).
  - A Modal base has the location rule of the tool its plan names: `block_v1`
    from `us-puf-support-base-block-v1`, and `legacy` from the others (see
    "Modal base hand-off").
- **Block ladder.** `LADDER_SHA` and `LADDER_BYTES` default to the published
  run's ladder (d713, rebuilt at microcosm#1072). A build with another ladder
  sets `LADDER`, `LADDER_SHA` and `LADDER_BYTES` together.
  - Under `block_v1`, `verify_inputs` also lists the ladder's arrays with
    `PYTHON`. It refuses a ladder without the per-block `puma` array that
    `load_us_location_ladder` requires, and names a file it cannot read.
  - `tools/build_us_block_ladder_artifact.py` on main writes that array.
    Rebuild the ladder with it and set the three settings to the new file.

The example retains the historical d122 dense whole-base national/state
settings and batch size 2000 from the published run. Those are operator
settings, not a new waiver. The published run's hand-set export-mass
reference is gone: the run resolves its own. It no longer sets the d490 tail
register, and no run passes one: the release reads its QRF tail exclusions
from the committed list (see `QRF_TAIL_EXCLUSIONS` above). The driver permits
`--dense-default-dataset` only with `DENSE_RELEASE_D122=1`, and refuses the
release-defeating, selection, evidence, exact-k, staging and driver-owned
overrides listed in `refuse_bad_release_args`, including `--flag=value` forms.
Use `ROUTE_A_STAGING=0` to opt out; `--no-staging` in extra arguments is refused.

By default the base uses the d713 CT-fixed ladder at
`$PE/_build_artifacts/us-ct-cbsa/us_block_ladder_2020.npz`, verified against
`LADDER_SHA` (default
`6840b990acdfa2003d7723da5595e3cfff7205a4fa3d8d6206ed835c85c3f233`) and
`LADDER_BYTES` (default 18,991,218). Use a fresh `RUN_ROOT` for that attempt: an existing
`base-sup/ACCEPTED` skips the base stage. Merely pointing `LADDER` at new bytes
does not rebuild a previously accepted base.

The driver runs on macOS and Linux (GNU or BSD `stat`, `df -P`) and requires
bash, git, openssl, pgrep, uv and the configured paths. A file openssl cannot read is an input problem or a failed
run, never an empty digest. Under launchd, macOS can refuse the system's own
tools access to an external drive: on 2026-11-17, in a launchd job,
`/usr/bin/openssl`, `/usr/bin/shasum` and `/usr/bin/python3` got "Operation
not permitted" there, while a Homebrew openssl and the worktree's Python
read the same files. Put Homebrew's `bin` before `/usr/bin` on such a job's
`PATH`, or copy the inputs to the internal disk. It creates clean detached worktrees at the chosen commits,
runs `uv sync --all-packages --locked --extra us`, and checks that their Python
can import psutil and policyengine-us. The supervised stages use that worktree's
interpreter.

## Running on Linux

The driver is the same on Linux. Set the machine paths in `route_a.env` for that
host, at least:

- `DISK_PATH` to the filesystem that holds `RUN_ROOT` and the worktrees (the
  example's `/System/Volumes/Data` is the macOS data volume), for example `/`
  or the data disk's mount point;
- `UV` to the uv executable (`command -v uv`) and `PYTHON` to an engine-free
  `python3`;
- `AGENT_SECRET` to an executable that prints the Hugging Face token when it is
  called as `AGENT_SECRET get HUGGING_FACE_TOKEN_MAX` (the release's
  `with_hf_token.sh` wrapper calls it, and only when staging is on).

launchd is macOS only. On Linux, keep the run alive after you log out with tmux
or a systemd user unit:

```bash
tmux new-session -d -s route-a 'bash tools/route_a/route_a.sh 2>&1 | tee -a route-a.console.log'
```

```bash
systemd-run --user --unit route-a --working-directory "$PWD" \
  --setenv=ROUTE_A_ENV="$PWD/tools/route_a/route_a.env" \
  bash tools/route_a/route_a.sh
loginctl enable-linger "$USER"   # keeps user units running after logout
```

The driver holds a lock under `RUN_ROOT`, so a second start refuses while the
first runs. `journalctl --user -u route-a` shows a systemd run's console output;
the driver's own log stays in `RUN_ROOT`.

## Stages and gates

Before launching, the driver verifies every registered input digest and recorded byte
size, checks commit pins, and takes a driver lock. It waits while the old
overnight chain is alive, unless `EARLY_START_AFTER_HEAVY=1` and its log records
`local release preflight passed`. It verifies inputs again after that wait.

| Stage | Command and acceptance |
| --- | --- |
| `prefetch` | Fetches the ASEC unemployment archive, SCF summary/full extracts, SIPP financial-assets/tips donors and ORG donor through the release's fetch helpers. Exit 0 is required before release. An initial failure lets the base proceed; release retries it. |
| `sample` | With `--sample` only, in place of `base` and `preflight-base`: runs `tools/sample_us_base_households.py --base <SAMPLE_BASE_H5> --fraction <SAMPLE_FRACTION> --seed <SAMPLE_SEED> --out <run>/sample` without the HF credential variables. Requires exit 0 and `<run>/sample/sample_receipt.json`; the sample, named as the base H5 is, is then hashed as the base is. Kept on a rerun only for the same command and `SAMPLE_BASE_SHA` (`<run>/sample-base.sha256`). |
| `base` | Runs `build_us_puf_support_base.py --stage all` on the pinned raw inputs, with seed 0, 32 estimators, target year 2024, district assignment/crosswalk and block ladder, and `--checks <mode>` when `ROUTE_A_CHECKS` is not `enforce`. Requires exit 0 and the expected H5, then hashes it. |
| `preflight-base` | Runs `preflight_us_release_gates.py` on that H5 and the pinned feed, with the configured new-lineage mode and the run's export input-mass reference record. Accepts 0 (clean) or 2 (AT-RISK). With `ROUTE_A_CHECKS=report` it runs with `--checks report` and also accepts 1 (a failure, which its report still lists); with `ROUTE_A_CHECKS=skip` it does not run. |
| `release-dry-run` | With `ROUTE_A_DRY_RUN=1` and `ROUTE_A_CHECKS=enforce`, the defaults, and before the release starts: runs `tools/dry_run_us_release_gates.py --release-config <run>/release-config.json`, which replays the release's base load, input stages and pre-solve gates and grades every data-dependent register at base weights, with the release stage's launcher. Accepts 0 (clean) or 2 (AT-RISK only); 1, a certain failure, stops the run before the release. It holds for the release settings it checked: `<run>/release-dry-run.key` is their digest without the build ID, recorded as the dry run starts, and other settings dry-run again, also when the dry run was finished by the supervisor of an earlier, stopped driver. The dry run reports to telemetry under the release ID with `-dry-run` added. |
| `release` | Runs `build_us_fiscal_refresh_release.py --base-h5` with the feed, SSI basis, SCF extract and configured release arguments, and `--checks <mode>` when the build mode is not `enforce`; its `--release-id` is the build ID and its `--out` `<run>/release-out/<build ID>`. Accepts exit 0, or 3 for a build that failed its release gates once its H5 and record were written, and requires `<release-out>/build_record.json`. Staging telemetry is enabled for this stage. This dense build is the run's household file: it is never probed, and only the `dense-` stages certify and upload it. |
| `sparse-release-dry-run` | As `release-dry-run`, on the sparse release's config, `<run>/sparse-release-config.json`, into `<run>/sparse-release-dry-run.json`, with its own settings key, `<run>/sparse-release-dry-run.key`. Accepts 0 or 2; 1 stops the run before the sparse release. |
| `sparse-release` | Runs the release tool as `release` does, with the dense release's command less `--dense-default-dataset`, plus `--l0-target-records <SPARSE_HOUSEHOLDS>` and the optional sparse settings, under a build ID of its own, with `--out <run>/sparse-<households>-out/<build ID>` and `--checkpoint-root <run>/sparse-<households>-checkpoints`. The dense release's compiled target frame is linked into that checkpoint root first. Accepts exit 0 or 3, as `release` does, and requires the sparse build's `build_record.json`. It runs whether or not the dense build passed its release gates. From here on `<release-out>` is the sparse build's folder, which every later stage reads. At build mode `skip` the run ends here with `ROUTE_A_BUILT.json`. |
| `certify` | Unless the build mode is `skip`: runs `tools/certify_build.py <release-out>` on the sparse build, into `microcosm-us-2024-national`, with `--checks report` when the sparse release stage exited 3 or the build mode is `report`, and `--reference-build <build>` when `REFERENCE_BUILD` is set; the commit check, before any stage and on every run, requires `tools/certify_build.py` and the certification parser at the build commit, declaring them. A commit from before `tools/certify_build.py` existed is refused. Certification stages where its build staged, in a run of its own, so with `ROUTE_A_STAGING=1` it gets the release stage's staging credential; with `ROUTE_A_STAGING=0` it runs as the release stage does, online without the HF credential variables, and with `--no-staging`. Requires exit 0 and `<release-out>/releases/microcosm-us-2024-national/release_manifest.json`. |
| `probe-sample`, `probe` | With `--probe` only, on an accepted sparse build: `tools/sample_us_export_households.py` draws a 5% household sample of the written H5 into `<run>/probe/subsample`, and `tools/probe_us_post_export.py` runs certification's post-export checks on it into `<run>/probe/report`, without the QRF tail and stored-input stages. A build that passed its gates is the probe's reference (its build directory). A failed build is none, nor is one whose certification found gates failing (`certification_failures.json`, counting only attempts on its own record), so their fit and target surface come from the record. Both require exit 0, and the run then stops. |
| `preflight-release` | Repeats the release-gate preflight with the candidate's release manifest. Accepts 0 or 2, and 1 too at build mode `report`, when it runs with `--checks report`. A run at build mode `skip` is not certified, so it never runs then. |
| `verify` | Runs `microcosm-verify-release-build <release-out>/releases/microcosm-us-2024-national --artifact-root <release-out>/artifacts`, with `--part-results` for each check results file the run wrote: the base's (`base-out/check_results.json`, or the earlier run's with `BASE_FROM_RUN`), the release's (`<release-out>/check_results.json`), certification's national release part and the release-gate preflight's on the certified build (`<run>/preflight-release.check_results.json`, not when the preflights were blocked), then `--checks promotion=<promotion mode>`. It writes `verification_report.json` into the release folder and lists it in the release manifest. Accepts 0 (passed) and 1 (failed, which is still staged); 2, a refusal, stops the run, and so does an exit 1 that wrote no new report (a failed token lookup exits 1 too), which sets the stage aside. `verify-sup/GIVEN.json` records what the stage gave verification: the promotion mode, each part file's SHA-256 and the report's. A resumed run keeps the accepted stage only while they are unchanged; otherwise it sets `verify-sup` and `stage-bundle-sup` aside (`.superseded-<time>`) and verifies again, as when it is resumed with another promotion mode or once its blocked preflights ran, and stops instead when the build is already uploaded. A build verified again is staged under its own run ID (see `stage-bundle`). |
| `stage-bundle` | Unless `ROUTE_A_STAGING=0`: runs `microcosm-stage-release-build` on the release folder with `--artifact-root`, and `--run-id <the sparse release stage's telemetry run>` when the build record names one (`staging.run_id`), so the staging pages show the bundle with that run; otherwise the command's own run ID, `<build>-v<verified_at>`. When that telemetry run already holds this build with another verification report (the build was verified again on a resumed run), it leaves `--run-id` out, so the bundle is staged under `<build>-v<verified_at>`: the staging pages show it as an entry of its own, beside the run, which still shows the first report, and the run goes on to `upload`. `stage-bundle-sup/STAGED_RUN_ID` records the run ID used, which a resumed run reads back and `ROUTE_A_DONE.json`'s `staged_run_id` names. Requires exit 0; a refusal stops the run with the command's error. |
| `upload` | When the report's build group passed, the build is a release candidate and the preflights were not blocked: runs `microcosm-publish-release-build` on the release folder with `--repo-id policyengine/populace-us` and `--artifact-root`, and the driver's `UV`, since the command simulates a sample of the build in a temporary `uv` environment that installs the build's model and policyengine-core from PyPI. The command checks the build with its release contract, uploads it through the emitter, makes it the release's current build when the report's promotion group passed, and notifies the collector. Requires exit 0; the driver then reads the Hub's `releases.json` for whether the build is listed and current. |
| `dense-certify` | With `LOCAL_AREA=1`, when the dense release stage exited 0 (and the build mode is not `skip`, which ends the run before): `certify` on the dense build, `<run>/release-out/<dense build ID>`, into `microcosm-us-2024-national`, with the same launcher and options. Requires exit 0 and the dense build's release manifest. Planned by the pool planner as `certify` is. |
| `dense-verify` | `verify` on the dense build's release folder, with the base's, the dense release's and its certification's part files, and `--checks promotion=skip`, so its report's verdict is failed and the upload never makes it current. Accepts 0 and 1, as `verify` does, and keeps its verification by `verify`'s rule (`dense-verify-sup/GIVEN.json`). No preflight runs on the dense build. |
| `dense-stage-bundle` | Unless `ROUTE_A_STAGING=0`: `stage-bundle` on the dense build's release folder, under the dense release stage's telemetry run. Runs whatever the dense report says. |
| `dense-upload` | When the dense report's build group passed, it is a release candidate and the preflights were not blocked: `upload` on the dense build's release folder. Never makes it current. |
| `local-staging` | When the sparse build's report passed its build group (whatever its promotion group says) and `dense-upload` uploaded the dense build: `tools/build_us_acs_multispine_base.py --base-h5 <the dense build's H5, from its build record> --donor-release-manifest <the dense build's release manifest> --puma-ladder <LOCAL_PUMA_LADDER> --out-h5 <run>/local/acs_multispine_staging.h5 --summary <run>/local/acs_multispine_staging.summary.json` and `LOCAL_STAGING_ARGS`, at the build commit, online without the HF credential variables (it may fetch public donor files), with the runbook's peak limits (`POPULACE_ACS_POOL_PEAK_LIMIT_BYTES` and `POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES`, 100000000000). Requires exit 0. |
| `local-fills-check` | At `LOCAL_COMMIT`, offline without credentials: `tools/check_us_acs_local_reviewed_fills.py --staging-summary <that summary> --out <run>/local/reviewed_fills_precheck.json`. Exit 0 goes on. Exit 2 with only the register's refusals stops the run for a person's review with exit 6; exit 2 with a refusal of the staging itself stops it with exit 1. Either way the check runs again on the next run. |
| `local-materialize`, `local-calibrate`, `local-qa`, `local-finalize`, `local-package` | At `LOCAL_COMMIT`: `tools/build_us_acs_local_release.py --stage <step> --staging-h5 ... --staging-summary ... --checkpoint-dir <run>/local/checkpoints --ladder <LOCAL_PUMA_LADDER> --out-h5 <run>/local/populace_us_2024_acs_local.h5 --checks <build mode>` and `LOCAL_RELEASE_ARGS`; materialize adds `--feed <FEED> --feed-sha256 <FEED_SHA> --donor-snap-take-up <the dense build's us_snap_state_take_up.json>`, package `--out <run>/local/out`. Every step but package runs offline without credentials. With `ROUTE_A_STAGING=1` package runs with the builder's token and `MICROCOSM_TELEMETRY_RUN_ID=<LOCAL_RUN_ID>`, and stages its run's files under that ID; with `ROUTE_A_STAGING=0` it runs as the others do, with `--no-staging`. Each requires exit 0. A stage that ran at another `LOCAL_COMMIT` runs again. |
| `local-verify` | At `LOCAL_COMMIT`: `microcosm-verify-release-build <run>/local/out/releases/microcosm-us-2024-local --artifact-root <run>/local/out --part-results <run>/local/checkpoints/check_results.json --checks promotion=<promotion mode>`. Accepts 0 and 1, as `verify` does, and keeps its verification by `verify`'s rule (`local-verify-sup/GIVEN.json`). |
| `local-stage-bundle` | Unless `ROUTE_A_STAGING=0`: `microcosm-stage-release-build` on that folder with `--run-id <LOCAL_RUN_ID>`, so the bundle and the package step's run share an ID, unless that run holds the build with another report (the build was verified again): then under the verification's own run ID, `<build>-v<verified_at>`. Requires exit 0. |
| `local-upload` | When the local-area report's build group passed and it is a release candidate: `microcosm-publish-release-build` on that folder with `--repo-id policyengine/populace-us`, as `upload` does. Requires exit 0. |

Both gate preflights remove the HF credential variables and Slack webhook
variables, set `POPULACE_RELEASE_ENV=/dev/null` and `HF_HUB_OFFLINE=1`. The
`verify`, `stage-bundle` and `upload` stages, and their `dense-` and
`local-` stages, run online, as the release stage does, under the token
wrapper with the builder's own token. The base
and prefetch retain their original command and `PYTHONUNBUFFERED=1`
configuration. An empty `PREFLIGHT_NEW_LINEAGE_ARGS` records both gate
preflights as `BLOCKED` and permits the build; the build is certified,
verified and, unless `ROUTE_A_STAGING=0`, staged; it is not uploaded, and
the run ends with
`ROUTE_A_BLOCKED.json` instead of `ROUTE_A_DONE.json` and exit 4, or exit 3
when the build's report does not allow its upload either, whose `next` then
says to fix the report's failures first. The dense
build is then certified, verified and staged, and not uploaded, and no
local-area stage runs.

The release stage compiles its targets in a pool of worker processes sized
when compilation starts (see [the release build
rule](../../docs/us-release-build-rule.md#target-compilation-in-the-worker-pool)),
and runs each of its five population-wide input runs in a pool sized when
the run starts ([the same rule](../../docs/us-release-build-rule.md#input-runs-in-the-worker-pool));
`MICROCOSM_BUILD_ENGINE_WORKERS` in `route_a.env` (a number of workers, or
`serial`) overrides both, and the driver exports it. The supervisor stops
the stage when its processes' footprint, the workers' included, passes the
memory budget (below). The pooled-stage planner keeps the release process's
footprint when compilation starts, the base and JCT reform household
`income_tax` columns it keeps, 1 GiB for the target rows, 1 GiB for results
waiting and the workers' caps within the memory budget, and for an input run
the release process's footprint when the run starts, 1 GiB for the run's
results and the workers' caps. A count set in the variable is not held to the
budget, with each worker capped at W (one worker's planned peak: the cost
model's measured figure plus 25%, at 2,000-household batches 6.4 GiB for
compilation and 1.6 to 2.9 GiB for an input run) or more, so it can plan past
it.
Target compilation starts no more workers than units may run at once (10 at
2,000-household batches), whatever the count; an input run starts as many
workers as the count, up to its number of household batches, so a count above
what the budget fits can take an input run past the budget, and the
supervisor then stops the stage.

Every stage runs through the supervisor's admission check and limits. No
stage has a memory figure of its own (tracker task 2.6 · 4):

- The supervisor reads the memory budget, `MICROCOSM_MEMORY_BUDGET` (75% of
  memory by default; 96 GiB on the 128 GiB build Mac, 24 GiB on a 32 GiB
  machine), from the stage's environment when the stage starts, and stops the
  stage (refusal `MEMORY_BUDGET`) when its processes' memory footprints,
  summed, pass it. Each process's footprint is what the worker pool's own
  caps read (`worker_pool.process_memory_bytes`: on macOS the physical
  footprint, which counts compressed pages; on Linux resident memory plus
  swap), or its resident memory where that cannot be read. The supervisor
  reads both with the modules of the checkout that holds the driver, which
  can be at another commit than the build worktree. A budget that cannot be
  computed, such as a budget setting that is not one, stops the stage before
  it starts (refusal `RESOURCE_BUDGET_ERROR`), and so does a config that still
  sets the resident memory limit `rss_bytes` the supervisor read before
  (`RSS_LIMIT_NOT_READ`).
- A stage whose command runs a pooled stage on the pool planner
  (`microcosm.build.pool_planner`) first waits for free memory for that
  pool's main process and one worker, as the planner plans them, at most the
  budget: today certify and the probe, for post-export scoring. The pool
  starts its other workers as memory frees up. Every other stage starts
  without waiting for memory. `tools/route_a/stage_memory.py` gives the
  figure, from the build worktree's planner and cost model: certification
  is planned at the batch size its build recorded, the probe at its own
  2,000, and both releases and their dry runs at `RELEASE_EXTRA_ARGS`'s
  `--maximum-microsim-batch-size`, which the sparse release passes as the
  dense one does. A pooled stage the planner adds to a
  command's run (by its telemetry pipeline and run kind) makes that stage wait
  with no change to the driver.
- Before its first stage, the driver plans every pooled stage the run will
  start, logs the budget and each plan, and refuses the run with the
  planner's refusal when the planner refuses one. A stage that will not start
  again is not planned: one a driver accepted, one the supervisor of an
  earlier, stopped driver finished, and one such a supervisor is still
  running, which the driver waits for. At their own stages the release,
  certify and the probe do not write the config, which plans the stage, for
  a result an earlier supervisor finished; the other stages, which run no
  pooled stage, still do. Each dry run is planned whenever its release is
  and the build mode is `enforce`. The sparse release is planned whenever
  the dense release builds again, or the sparse build is not kept for the
  sparse settings given now, and certification whenever the build mode is
  not `skip`; a certification on disk of an earlier sparse build runs again.
  Certification of a sparse build already accepted is planned at the batch
  size its build recorded, as at its own stage. `--rebuild` sets the
  accepted builds aside after this check, so the check plans the releases it
  builds again.
- A settings file or an environment that sets `RELEASE_RAM_GIB` or
  `SAMPLE_RAM_GIB`, the free memory earlier drivers waited for, is refused.

| Stage | Disk admission (GiB) | Wall limit (seconds) | CPU limit (seconds) |
| --- | ---: | ---: | ---: |
| prefetch | 26 | 10800 | 20000 |
| base | max(26, 70 − checkpoint GiB) | 21600 | 64800 |
| sample | 10 | 7200 | 14400 |
| gate preflights | 22 | 3600 | 7200 |
| release-dry-run | 22 | 14400 | 50000 |
| release | 45 | `RELEASE_WALL_SECONDS` (example: 345600) | 2000000 |
| sparse-release-dry-run | 22 | 14400 | 50000 |
| sparse-release | 45 | `RELEASE_WALL_SECONDS` (example: 345600) | 2000000 |
| probe-sample | 10 | 7200 | 14400 |
| probe | 10 | 172800 | 800000 |
| certify | 45 | `CERTIFY_WALL_SECONDS` (default: 345600) | 2000000 |
| verify | 22 | 7200 | 14400 |
| stage-bundle | 22 | 14400 | 14400 |
| upload | 22 | 28800 | 14400 |

The certify stage runs the post-export stages' baseline passes itself and
their reform passes in a pool of worker processes, which the pooled-stage
planner (`microcosm.build.pool_planner`) sizes from the machine and the
per-stage cost model; `MICROCOSM_POST_EXPORT_WORKERS` in `route_a.env` (a
number of workers, or `serial`) overrides it, and the driver exports it. The
planner plans a measured peak 25% above it. For the 2,000-household batches
this config sets (`--maximum-microsim-batch-size 2000`) it plans 5.4 GiB for
the certifying process and 4.0 GiB per worker, from the 4.30 GiB and 3.21 GiB
that the certification of 16 December 2026 of a dense build measured.
Certification plans the sparse build with them: no sparse build's
certification has been measured. No full-size certification has run larger
batches, so for those it plans interim figures, 6 GiB and 8 GiB.

At 2,000-household batches and the default memory budget:

- The planner chooses 2 workers on a 32 GiB machine and 16 on the 18-core,
  128 GiB build Mac. The plan's peak is 5.4 GiB plus 4.0 GiB per worker: about
  13 GiB and 70 GiB. The comparison's is 10.5 GiB plus 5.3 GiB per worker:
  about 21 GiB and 95 GiB.
- The stage waits for 9.4 GiB of free memory, the certifying process and one
  worker.
- Certify on a machine with at least 16 GiB. The planner refuses one under
  about 12.5 GiB, and the driver then refuses a run that would certify before
  its first stage. Certification's comparison with the national release runs
  a second large process, the scoring tool's, beside the same workers. The
  planner counts both processes: it plans no more workers than fit beside
  their 10.5 GiB, 25% above the 8.4 GiB they held together on 16 December, at
  5.3 GiB per worker, and at least one. At the last reading before the
  comparison's workers started, the two held 9.2 GiB, and a 12.5 GiB
  machine's budget is 9.4 GiB, so there the supervisor would stop the stage
  hours in.
- "Workers for the comparison" in `docs/us-release-build-rule.md` lists the
  counts at more sizes, and "Worker counts on Linux" there says from how many
  cores the release's own pools need fewer workers on Linux (7 on 32 GiB, 18
  on 64 GiB), and which count of `MICROCOSM_BUILD_ENGINE_WORKERS` suits them
  all.
- On Linux a 16 GiB machine can be 0.8 GiB over its budget with one worker at
  its largest. If it runs nothing else, set `MICROCOSM_MEMORY_BUDGET` higher,
  such as 13GiB.

Each worker's cap is (memory budget − the larger of the certifying process's
planned peak and the comparison's two processes' 10.5 GiB) ÷ workers, at least
the larger of one worker's planned peak and the comparison's 5.3 GiB. Above
that minimum, the comparison's two processes and the workers' caps together
come to no more than the memory budget, the supervisor's limit for the stage.
At the minimum they can come to more: with one worker on a 16 or 18 GiB
machine, 10.5 + 5.3 = 15.8 GiB against budgets of 12 and 13.5 GiB, and the
plan's printed line gives the comparison's planned peak as above the budget.
A count set in `MICROCOSM_POST_EXPORT_WORKERS` above what the budget
fits plans past it, and a certifying process that grows past its planned peak
while the workers near their caps can pass the budget; the supervisor
then stops the stage. The certifying process's measured peak covers its
baseline passes, which it runs before the workers start. Each run's manifests
record what those passes leave resident: the `post_export_scoring`
`execution` record holds the process's footprint when the workers started.

The driver waits up to `RESOURCE_WAIT_HOURS` (example: 12) for the free
memory and disk a stage's config names, and retries a supervisor admission
race every five minutes. Every config includes a 20 GiB disk floor that must
persist for 180 seconds before `DISK_FLOOR` kills the process group. The
supervisor also enforces the memory budget, wall, CPU, a 2 GiB size limit for
its own output directory and a 512 MiB child-log limit. The output
directory limit does not count the build's separate artifacts/checkpoints.

For each local attempt, the driver writes `<stage>-config.json` and the
supervisor records admission, with the memory budget it read. Admitted
launches also record `COMMAND.json`, `PID.json`, heartbeat, result and
child-log files under `<stage>-sup/`; the heartbeat and the result hold the
peak footprint (`peak_footprint_bytes`), the peak resident memory
(`peak_rss_bytes`) and the budget (`memory_budget_bytes`). Refused admission
writes a result without launching the command. The sampler appends the
process tree's resident memory, footprint and CPU, available RAM, swap and
disk to `<stage>.series.csv` every 30 seconds until a result appears or the
supervisor disappears; a series an earlier sampler wrote with other columns
is moved aside first. These resource records stay local.

On restart, accepted stages are skipped; a result with `refusal: null` and an
allowed return code can be accepted without rerunning. A live prior supervisor
is waited for, and failed/refused directories are moved aside. Base stages
resume by completed checkpoint prefix. Failed release attempts get a new
release ID while retaining the shared checkpoint root. A rerun keeps an
accepted build only for the release settings it was built with, so it never
certifies, verifies, stages or uploads a build other settings made: with others, which its
`release-sup/COMMAND.json` tells apart, it stops and names `--rebuild`, or,
for a certified build, a fresh `RUN_ROOT` with `BASE_FROM_RUN`.
It also compares `<run>/release-inputs.key`, the digest of what the
release read by path when it was launched (the base H5, the release's
pinned inputs and the export input-mass reference record), so a file replaced
in place under the same path stops it too. The dry run's settings key
carries the same digest.
`--rebuild` moves the accepted dense and sparse releases, the probe and
`ROUTE_A_BUILT.json` aside (`*.set-aside-<time>`), so both releases build
again on the accepted base under new IDs, and each dry run's settings key
decides whether that dry run runs again; it refuses a certified build, and a
change to the base's inputs needs a fresh `RUN_ROOT`. A rerun with other
sparse settings sets only the sparse build aside (see "The sparse national
build"). With
`PRUNE_BASE_CHECKPOINTS=1`, base `*.frame.h5` files are removed after hashing the
finished H5.

### Hand-off

A run whose build mode is `skip` ends after the sparse build with
`ROUTE_A_BUILT.json`, which records the sparse build (`release_build:
"sparse"`; `sparse_households`, the count asked for, and
`sparse_households_kept`, the count its build record says its H5 holds,
`manifest.default_dataset.n_exported_households`, or `null` when the record
names none), its directory and record, whether its release gates failed, its
dry run and the base preflight's verdict, names the dense build under
`dense_build` (its ID, directory, record, whether its release gates failed
and its dry run), says that the sparse build is never certified, verified,
staged or uploaded, and exits 3. A failed certification is its own stage, so
a rerun repeats only it, never the builds. Once certification is accepted the
driver removes `ROUTE_A_BUILT.json`, and the hand-off file written at the end
(`ROUTE_A_DONE.json`, or `ROUTE_A_BLOCKED.json` when the release-gate
preflights were blocked) records the release and build ID, the candidate
paths and preflight verdicts, the sparse build as the release build
(`release_build`, `sparse_households`, `sparse_households_kept`) and the
dense build under `dense_build`, as `ROUTE_A_BUILT.json` does, the
verification report's verdict, its path
and SHA-256 (`report`), the run it was staged under (`staged_run_id`, null
when staging is off), whether the build was uploaded (`uploaded`) and made
the release's current build (`made_current`; see
[automatic promotion](../../docs/automatic-promotion.md)), and what to do
next (`next`).
A build uploaded and not made current also gets a `promote_command`,
`microcosm-promote-release-build policyengine/populace-us
microcosm-us-2024-national <build> --forced-reason <reason>`, for a person
who accepts the promotion group's failures, unless a pinned `REFERENCE_BUILD`
failed it, which the promotion refuses a forced reason for. The upload also
keeps a build whose promotion group passed from becoming current when
`releases.json` could not be read, when the current build changed after
verification, or when the report lists waived outcomes; that build gets no
`promote_command`, and `next` gives the upload's own `not_current_reason`,
which says what to do. The exit code is
4 when blocked (3 when blocked and the report does not allow the upload
either), 3 when not uploaded, 5 when uploaded and not current, and 0 when the
build is the release's current build.

The hand-off file is written before the dense build's stages and the
local-area build's run, and each stage's results are added to it as they are
known, so a run that stops in them (a failed stage, or the stop for a
reviewed-fill ruling) keeps the national builds' hand-off and what the
stages before the stop found. The `dense_build` entry records its stages'
results: its report's `verdict`, `report` (path and SHA-256),
`staged_run_id`, `uploaded`, `made_current` (false: a dense build its upload
made current stops the run, which `local_area.stopped` then says), each null
or false when its stages did not run, and `not_run`, why its stages did not
run or stopped before its upload, or null. `local_area` records the local-area build:
`build`, `local_commit`, `verdict`, `report`, `staged_run_id`, `uploaded`,
`made_current`, `not_run`, why its stages did not run, or null, and
`stopped`, null once both groups ended, or else which group had not
finished, or the reviewed-fill check's report the run stopped for, and
`next`, what to do about the local-area build once its stages ended (the
hand-off's own `next` and `promote_command` stay the sparse build's). After the
local-area build the exit code is the worse of the national build's and the
local-area build's, each read as above, in the order 3, 4, 5, 0. A stop for
a reviewed-fill ruling exits 6.

## Published run's release argv

The following preserves the argv order and values in the historical
`run-4b57d15a287c/release-config.json`, replacing only machine paths with
variables. `W` is that run's build worktree, `RUN` its run directory,
`QRF_TAIL_EXCLUSIONS` its `qrf_tail_exclusions_routea_d490_20260930.json`, and
`EXPORT_MASS_REF_H5` its `populace_us_2024.h5` reference, both settings since
retired: a run now resolves its reference (microcosm#2088), and the release
reads its QRF tail exclusions from a committed list. Its config
environment was `PYTHONUNBUFFERED=1`.

```bash
RID=populace-us-2024-0fb05b6-4b57d15a287c-20260930T150401Z
"$W/.venv/bin/python" -B tools/build_us_fiscal_refresh_release.py \
  --base-h5 "$RUN/base-out/base_populace_us_2024_puf_support.h5" \
  --ledger-facts "$FEED" \
  --ledger-facts-sha256 b85437390021777e746f507c5890305496baf5fc7f2c78ba08ddb090f4839801 \
  --qrf-tail-concentration-exclusions "$QRF_TAIL_EXCLUSIONS" \
  --ssi-take-up-prior-weight-basis "$SSI" \
  --ssi-take-up-prior-weight-basis-sha256 25fe8af50a99d717f3408b2de7f0849d2307d4f05b1a7d55d2703999002fff0a \
  --scf-summary-extract "$SCF" \
  --out "$RUN/release-out/$RID" \
  --release-id "$RID" \
  --checkpoint-root "$RUN/release-checkpoints" \
  --seed 0 --no-staging \
  --maximum-microsim-batch-size 2000 \
  --target-surface national_state \
  --dense-default-dataset \
  --export-input-mass-reference-h5 "$EXPORT_MASS_REF_H5"
```

That config capped RSS at 110 GiB, admitted at 50 GiB available RAM/45 GiB free
disk, and used wall/CPU limits of 345600/2000000 seconds. This is a historical
receipt of the published `4b57d15a2` run, not the command to launch the next
attempt. This migration does not modify its files or its publication.

## Modal base hand-off

Follow [the Modal runbook](../../docs/us-modal-stage-runbook.md#route-as-base-stage)
to verify a completed base receipt and compare its lineage before copying any
base into the Route A run directory. Its hand-off block refuses existing
`base-out` or `base-sup`, runs `compare-lineage`, copies `base-out`, verifies the
copies with `verify-receipt --prefix base-out --strict`, writes `base.sha256`,
moves old local checkpoints aside, stores the receipt/comparison/run-context
evidence in `base-sup`, and writes `ACCEPTED` last. Set that block's `RUN` to
`$RUN_ROOT/run-<12-character-build-commit>` before rerunning this driver.

Hand a run only a Modal base of its own `LOCATION_RULE`: one built by
`us-puf-support-base-block-v1` for `block_v1`, and one built by
`us-puf-support-base-income-2023-2025` for `legacy`. The driver does not
compare them. It skips a base stage that is already accepted, so the release
would use the base it was given.

The committed Modal example plan and local reference target the historical
`4b57d15a2` base and its `7ba39b95…` ladder. They do not qualify a new CT-fixed
base: its plan and comparison evidence must match the chosen commit and CT
ladder. The existing comparison covers only the first two of 24 outer stages;
it does not prove Mac/Linux equality for the remaining stages. The receipt
identifies produced bytes; it does not certify the base.

## The steps after the base on Modal

The Modal runner also has this driver's `reference`, `preflight-base`,
`release-dry-run`, `release`, `certify` and `preflight-release` steps. Their
tools are `us-national-reference`, `us-national-preflight` (both preflights),
`us-national-dry-run`, `us-national-release` and `us-national-certification`.
See
[A US national build on Modal](../../docs/us-modal-stage-runbook.md#a-us-national-build-on-modal)
and [Certifying a US national build on
Modal](../../docs/us-modal-stage-runbook.md#certifying-a-us-national-build-on-modal).

`test_us_modal_stage_national.py` compares the planned release with the
command `release_command` writes, flag by flag, and the runner's withheld flags
with `refuse_bad_release_args`. A change to either function here changes the
registration in `tools/modal_us_stage_plan.py` too.

## Building on another run's base

`BASE_FROM_RUN` names the run directory (`run-<12-character commit>`) of an
earlier run whose accepted base this run's release builds on. It must be an
absolute path holding `base-sup/ACCEPTED` and `base.sha256`. The run then:

- builds no base and reads none of the base's raw inputs, so the input check
  and `--resolve` list only the release's inputs;
- keeps the base as the earlier run's base stage made it: a base-stage change
  merged since (for example the PUF donor aging and its donor-level pin,
  microcosm#2147) does not reach it, so the release is not what the current
  commit would build from scratch, and nothing refuses such a run;
- checks that the base H5 still hashes to the digest the earlier run recorded
  in `base.sha256`, and stops otherwise;
- reads the mode the base's checks ran in from the base command the earlier
  run's supervisor recorded (`base-sup/COMMAND.json`, its last `--checks`
  wherever it is in the command, or `enforce` when it has none), and refuses
  to start when that mode is `report` or `skip` and the run's build mode is
  not the same, or when that file cannot be read. A base built at `enforce` serves
  a run at any mode;
- links the earlier run's compiled target frame
  (`release-checkpoints/target_frame_checkpoint.h5`) into its own checkpoint
  root before the release starts, or copies it across filesystems. The release
  reuses the frame only when its identity matches: the base H5, the staged
  frame, the engine version, the feed's target registry and the SSI inputs,
  never the commit or the calibration arm. Otherwise it compiles its targets
  again and writes its own frame, which replaces only this run's link;
- writes and prunes nothing in the earlier run's directory;
- names the earlier run in `base_from_run` in `ROUTE_A_BUILT.json` and
  `ROUTE_A_DONE.json`.

Give such a run a `RUN_ROOT` of its own, so its log, lock and hand-offs stay
apart from the earlier run's.

## The sparse national build

Every run that builds makes two release builds on one base (tracker task
3.1 · 5). The dense build, from the `release` stage, keeps every household
(`--dense-default-dataset` in `RELEASE_EXTRA_ARGS`); it is the run's household
file. Then the `sparse-release-dry-run` and `sparse-release` stages make the
sparse build, which the run probes, certifies, verifies, stages, uploads and
hands over: the
release tool's L0 and refit arm keeps `SPARSE_HOUSEHOLDS` households,
`--l0-target-records <SPARSE_HOUSEHOLDS>`. The sparse release runs the dense
release's command less `--dense-default-dataset`, so it reads the same base,
feed, SSI basis, SCF extract and export input-mass reference, under a build
ID of its own, into `<run>/sparse-<households>-out/<build ID>`, with
`<run>/sparse-<households>-checkpoints` as its checkpoint root. Before it
starts, the driver links the dense release's compiled target frame
(`release-checkpoints/target_frame_checkpoint.h5`) into that root, or copies
it across filesystems, so the sparse release reuses the compiled targets when
their identity matches (the base H5, the staged frame, the engine version,
the feed's target registry and the SSI inputs, never the calibration arm);
otherwise it compiles its targets again and writes its own frame, which
replaces only that link. The sparse release runs whether or not the dense
build passed its release gates, and the sparse build's own gates decide
whether it is certified in report mode, and so whether it is uploaded. `--sample` stops at its build record before
the sparse stages, and makes no sparse build.

`SPARSE_MAX_WEIGHT_RATIO` passes `--max-weight-ratio` to the sparse release,
in place of any `RELEASE_EXTRA_ARGS` gives; unset, that cap holds, or the
release tool's default of 5. The L0+refit arm applies it to both stages, and
the refit measures it from the selection's weights, so a final weight can
reach the cap squared times its base weight.
`SPARSE_TARGET_LOSS_MULTIPLIERS` takes space-separated
`NAME@PERIOD=MULTIPLIER` entries, `NAME@PERIOD` a row name of the calibration
diagnostics, and passes each to the sparse release as
`--target-loss-multiplier`, in place of any `RELEASE_EXTRA_ARGS` gives. The
release multiplies that target's loss weight after the standard weighting and
any family multipliers, renormalizes the weights to mean 1, and records the
multipliers in the calibration diagnostics; both stages of the L0+refit arm
calibrate with those weights. The driver checks their form when it reads its
settings and, before the sparse release starts, each name against the dense
build's `calibration_diagnostics.json`. For example,
`SPARSE_TARGET_LOSS_MULTIPLIERS=irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024=4`
weights the critical federal income tax liability target four times as much
as the standard formula does.

The sparse build is kept for the dense build and the sparse settings it was
made with, which the driver records as the sparse release starts
(`<run>/sparse-release.settings`). The settings are compared as numbers: the
driver reads each number in its plain form, so `10` and `10.0` are the same
weight cap, and `=4.0` and `=4` the same loss weight. To make another sparse build from a
finished run, set another `SPARSE_HOUSEHOLDS`, `SPARSE_MAX_WEIGHT_RATIO` or
`SPARSE_TARGET_LOSS_MULTIPLIERS` in `route_a.env`, then rerun the driver on
the same `RUN_ROOT` and commit. Set them in the settings file, not in one
command's environment: a resumed run reads them again, and with the earlier
ones it builds, certifies and uploads that sparse build again. The dense
build stays accepted, and the
earlier sparse build, certified or not, is set aside (`*.set-aside-<time>`)
with every stage that
read it (`probe-sample`, `probe`, `certify`, `preflight-release`, `verify`,
`stage-bundle` and `upload`) and the hand-off files, which stay on disk; its
build directory stays where it is. Only the sparse stages run again, under a
new build ID, then certification and the stages after it. Nothing is set aside until
the sparse release starts, after its dry run: a rerun with
`STOP_BEFORE_RELEASE=1`, which stops before the sparse release with
`sparse-release.STOPPED` once the dense build is accepted, or one whose
sparse dry run finds a certain failure, keeps the earlier sparse build. Whenever the
sparse release starts, those stages are set aside the same way if they are
on disk without a sparse build for these settings, as a run stopped while it
set an earlier sparse build aside leaves them. Only hand-off files of this
run's commit (their `build_commit`) are set aside: one another commit's run
wrote in `RUN_ROOT` stays. The rerun needs the dense
build's release settings and inputs as they were: other ones stop it before
the sparse release, which takes the dense build's. A run on two accepted
builds hashes no raw input at its start, so when it builds the sparse
release again it hashes them first. With the same sparse settings a
rerun keeps the sparse build, as it keeps every accepted stage.

The household count is a search. The L0 penalty starts at the fixed
`--l0-refit-lambda-share` penalty and moves until the selection keeps the
count within 5%, in at most 10 selection solves, or the search ends at the
closest count it reached; the refit then calibrates the households kept. The
release takes the count the search ends at: the 5% band is where the search
stops early, not a gate, and certification judges the fit, not the count.
So the hand-offs and the driver's last log message give both counts, the one
asked for and the one kept.
`default_dataset.l0_budget_search` in the build's `build_record.json` lists
each penalty tried and the households it kept, and its `stopped_on` says why
the search stopped. Under mass conservation and a weight cap of c, the kept
households must carry at least 1/c of the base's weight (a fifth at the
default 5x), so the search can settle above the count when fewer households
cannot carry it.

The L0+refit arm enforces both adult SSI recipient bands (18-64 and 65+), as
the `--exact-k` arm does: the release tool no longer has the
`--fence-ssi-adult-bands` option that let it ship misses of them.

## The US local-area build

With `LOCAL_AREA=1`, the default, a run that builds goes on after its sparse
build's upload (tracker task 3.1 · 9). The stages are in `local_area.sh`,
which `route_a.sh` sources; [the County Files runbook](../../docs/us-county-files-final-build.md)
is the same build run by hand.

1. The dense build, when its release stage exited 0: `dense-certify`,
   `dense-verify` (promotion group skipped), `dense-stage-bundle` and, when
   its report's build group passed as a release candidate's and the
   preflights were not blocked, `dense-upload`, into
   `microcosm-us-2024-national` without making it current. The dense build
   is the local-area build's donor, and the local-area release names it as a
   published build.
2. The local-area build, when the sparse build's report passed its build
   group, whatever its promotion group says, and `dense-upload` exited 0:
   `local-staging` (R1) at the build commit, `local-fills-check`, then the
   local-area tool's five steps, `local-verify`, `local-stage-bundle` and
   `local-upload`, at `LOCAL_COMMIT`, all in `<run>/local`. The donor's
   inherited limitations are measured at materialize, so a new dense build
   needs no review.

A fill the reviewed-fill register has no ruling for stops the run at
`local-fills-check` with exit 6 and a log line, `REVIEW NEEDED`, naming the
check's report (`<run>/local/reviewed_fills_precheck.json`), the register
(`packages/microcosm-build/src/microcosm/build/us_runtime/acs_local_reviewed_fill_consumers.yaml`)
and section 3 of the runbook. Add the ruling, merge it, then rerun the
driver on the same `RUN_ROOT` with `LOCAL_COMMIT` set to that pushed commit
(and `COMMIT` unchanged): every finished stage is kept, and the check and
the stages from `local-materialize` on run in `LOCAL_COMMIT`'s worktree. A
refusal of the staging itself (a null in a never-default column, a staging
made on another engine) fails the stage instead, with exit 1: the staging
runs at the build commit, so only a run at a new `COMMIT` builds it again.

The stages from `local-fills-check` on record the `LOCAL_COMMIT` they ran
at (`<run>/<stage>.local_commit`), so a rerun at another `LOCAL_COMMIT` sets
them aside and runs them again, from the check on; the staging is kept. The
package step's telemetry run, `LOCAL_RUN_ID`
(`us-acs-local-release-<build commit's first 12 characters>-<UTC time>`), is
chosen when it first starts at a `LOCAL_COMMIT` and kept in
`<run>/local-package.run_id`, and an earlier package's `<run>/local/out` is
set aside before package runs again, since package refuses an existing
release folder. A stage kept from an earlier run records the settings it
ran with (`<run>/<stage>.settings`): `LOCAL_STAGING_ARGS` and
`LOCAL_PUMA_LADDER` for `local-staging`, and `LOCAL_RELEASE_ARGS`,
`LOCAL_PUMA_LADDER` and the build mode for the local-area tool's steps. A
rerun with others stops before any stage, as one whose release command
changed does, until the settings are restored or the stage and those after
it are set aside. A package that ran with `ROUTE_A_STAGING=0` staged no run,
so a rerun with staging on stops before `local-stage-bundle` until its
`local-package` stage and the stages after it are set aside.
`dense-verify` and `local-verify` keep their verification by the rule the
sparse build's `verify` stage keeps: each records what it gave verification
(the checks modes and each part file's SHA-256) and the report's SHA-256 in
`<run>/<stage>-sup/GIVEN.json` (`build_verification.verification_record`).
A rerun whose modes or part files differ, or whose folder holds another
report, sets the stage and the bundle stage after it aside
(`*.superseded-<time>`) and verifies again; the package's run then holds the
earlier report's bundle, so `local-stage-bundle` stages the new report under
its verification's own run, `<build>-v<verified_at>`
(`<run>/local-stage-bundle.run_id` names the run). A build uploaded on the
earlier report stops such a rerun, since a listed build never changes: one
whose upload stage finished, or one the release's `releases.json` lists though
the upload stage did not finish, as when its publication landed after its
wait ended. The sparse build is uploaded before these stages start, so a rerun
with another promotion mode stops at its `verify` stage. A verify stage that
exits without writing a new report, as the token wrapper does when it cannot
read the token, is set aside (`*.failed-<time>`) and the run stops, so a
rerun verifies again: a folder verified again holds the earlier report until
the new one is written. When the dense
build is built again under a new ID (`--rebuild` before certification),
every `dense-` and `local-` stage, `<run>/local` and the package's stored
run are set aside (`<run>/dense-build.id`).

The driver refuses, at its start, `LOCAL_STAGING_ARGS` and
`LOCAL_RELEASE_ARGS` that carry an option it sets, or one that keeps the
build from being a release: an `--allow-` option, `--max-households`, a
`--sample-fraction` other than 1, or the donor options, since staging records the
dense build's files. The commit check reads each local-area tool at the
commit it runs at (the staging tool at `COMMIT`, the others at
`LOCAL_COMMIT`) and blocks the run when its parser does not declare an
option the driver or those settings pass, such as an abbreviation argparse
would expand to another option. A `--probe` or `--sample` run ends before
the dense build's stages, so it reads no `LOCAL_COMMIT`.

Route A does not run the runbook's county AGI support check: materialize
applies the same minimum-support moves and refuses the counties that check
would name.

## Staging and the Build progress tab

For a new release with staging enabled, the config contains the wrapper path
and credential-helper path followed by the release argv. The wrapper disables
shell tracing, removes inherited HF credential aliases, calls the configured
`agent-secret get HUGGING_FACE_TOKEN_MAX` at run time, refuses a failed/empty
lookup, exports `HF_TOKEN` and immediately `exec`s the release. It does not put
the returned value into argv, a config or a log. Do not fetch a token before
starting the driver. The certify stage starts the same way. With
`ROUTE_A_STAGING=0`, the release and certification get `--no-staging`,
inherited HF credential variables are removed and the wrapper is not called.

The release parser defaults to `policyengine/populace-us-staging` and reads
`POPULACE_STAGING_REPO_ID` from its environment. Export that variable in the
settings file to override the destination; a blank value uses the default.
The upload storage constructs `HfApi()` with ambient credentials, so the
wrapper's `HF_TOKEN` supplies authentication. Uploads are best-effort and stop
after three consecutive failures; local telemetry continues to be written.

Telemetry starts inside the release after compiling its target registry;
starting the driver or waiting for admission creates no staging run. Once
uploads reach the dashboard's staging repository, the records for its Build
progress tab include the release's run ID and candidate release ID, current status/stage,
timestamps, messages and stage details from `progress.json`, the event history
from `events.ndjson`, and calibration epoch/loss/budget-search information from
`calibration_progress.json`. That file and the hosted telemetry carry each
solve's first and last epoch and every tenth epoch between them, the rule the
UK build follows too (`microcosm.build.calibration_epoch_telemetry`); the
stride grows past ten only when the run's solves total more than 24,000
epochs. Because each solve's rows start at epoch 1, the epoch falls wherever
the refit begins, even when `--epochs` is ten or fewer. The builder emits
stages for loading the base, source enrichments, target compilation,
calibration, export/gates and diagnostics, and uploads attached diagnostics
as they are written. Completion records status `passed`; reported failures
record status `failed`. Certification opens a staging run of its own,
`<release-id>-certify`, where its build staged: its stages are the post-export
checks and the manifests, it attaches their files, and a failed certification
records `failed` there. The release's build manifest names that run as its
staging run and the build's inside it, so the publisher's staging check reads
the run that scored what it publishes.

Telemetry is written locally under
`<release-out>/staging/runs/<run-id>/` and uploaded under `runs/<run-id>/` as
version 2 staging run files (microcosm#1135); the run's folder and its
`run_manifest.json` are how it is found. The base, donor prefetch, offline preflights
and supervisor resource series do not emit these staging records. If uploads
fail, dashboard visibility is not guaranteed. A staging upload does not publish
the build or change `releases.json` in `policyengine/populace-us`.

## 18 October rerun (d1386)

Use [the prepared rerun sequence](../../docs/us-route-a-rerun-20261018.md)
and [its settings template](../../docs/us-route-a-rerun-20261018.env.example).
For a newer committed feed/crosswalk, set `FEED_SHA`, `FEED_BYTES` and
`CROSSWALK_SHA` together with the corresponding paths after checking the chosen
commit. Historical defaults remain unchanged. That rerun kept the old feed for
its base with `BASE_LEDGER_FACTS` and its SHA. At commits with microcosm#2014 a
`legacy` base cannot: it reads only district rows of tax year 2023, which the
old feed does not have, so a run that builds one refuses a digest other than
`FEED_SHA`. A `block_v1` base still can. Since microcosm#1248 the base ages the
PUF donor from that feed, so a feed other than the release's gives the donor
other anchors than the targets. An actual machine-local `route_a.env` must stay
outside Git.
