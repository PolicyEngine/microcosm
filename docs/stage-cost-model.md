# The per-stage cost model

Tracker tasks 2.6 · 1 (microcosm#1897) and 3.2 · 1. The model records what each
stage of the US and UK builds costs, as measured by recent builds. Its figures
come only from telemetry; any margin belongs to the planner that reads them.
The pooled-stage planner (`microcosm.build.pool_planner`, tracker task 2.6 · 2)
plans each measured peak it reads 25% above it.

- The data: `packages/microcosm-build/src/microcosm/build/stage_cost_model.json`,
  shipped in the `microcosm-build` wheel.
- The loader: `microcosm.build.stage_cost_model`. It imports only the standard
  library, so a script can load it from its file before the microcosm packages
  are installed, as `tools/load_host_resources.py` loads `host_resources`.
- The reader of runs: `microcosm.build.stage_cost_readings`.
- The refresh tool: `tools/refresh_stage_cost_model.py`.

## What an entry holds

One entry per telemetry stage, and one per worker pool the pooled-stage
planner plans (below), keyed by:

- the pipeline: the US builds' `us_fiscal_refresh`, `us_puf_support_base`,
  `us_acs_multispine_staging` and `us_acs_local_release`, and the UK builds',
  such as `uk-frs-spine` (the household build), `uk-frs-calibration` (the
  national calibration, which reads a finished household file) and
  `uk-local-candidate` (the dense build, which reads a finished household
  file with `--input-h5` or runs the household build's steps in its own
  graph with `--spine-request`);
- the run kind: the US builds' `release`, `dry_run`, `certification` and
  `build`, and the UK builds' `spine` and `calibration` (a UK `dry_run` runs
  no graph and reports no `nodes_reused`, so it is skipped);
- the stage ID: the telemetry stage's, or the pool's planner stage name
  (`post_export_scoring`, `pooled_target_compilation`, an input run's name,
  or, in the local-area release, `materialize_chunks` and the take-up runs'
  names);
- the sample fraction the run built at (1.0 for a full-size run);
- `survey_years` and `household_copies`: for a UK build, the number of survey
  years and the number of copies of each household its households were made
  from, from its resource plan's `household_recipe`. A build of one year in one copy, of one
  year in five copies, and of three years in five copies has an entry each,
  since steps before the copies are made cost by the survey years and later
  ones by years times copies. A US build records no recipe, and its entries
  hold `null` for both (schema version 2 added the two fields);
- for a pooled stage, the batch band: up to 2,000 households (`up_to_2000`) or
  more (`over_2000`). A whole-file batch, or a batch size not known, counts as
  more.

Each entry keeps the readings of the three newest runs that completed the
stage, newest first. Each reading records the run, when the run started and
when the stage ended, the commit, the machine (operating system,
architecture, CPU model, logical CPUs, total memory), the run's
`MICROCOSM_THREADS`, and these figures:

- `tree_peak`: the largest memory of the run's whole process tree while the
  stage ran;
- `main_process_peak`: the largest memory of the build's own process;
- `worker_peak`: for a pooled stage, the largest memory any one worker reached;
- `one_worker_peak`: the largest total, at one reading of the process tree,
  of the build's own process and its largest child process at that reading:
  what the build process and one worker held at the same moment (tracker task
  3.1 · 2). It is never `main_process_peak` and `worker_peak` added up, which
  may come from different moments. A stage with no child process counts the
  build process alone. Pooled and other stages both have it;
- `cpu_seconds`: user and system CPU time;
- `wall_seconds`: elapsed time.

A figure the run did not measure is `null`. The planner reads each figure as
the largest over the kept readings, with the run it came from
(`StageCost.figure`). Readings from every machine go into the same entry.

The file's `schema_version` is 3: version 2 added `survey_years` and
`household_copies` to each entry's key (tracker task 3.2 · 1), version 3
added `one_worker_peak` to every reading (tracker task 3.1 · 2), and the
loader refuses an earlier version.

An entry that no run has measured keeps no readings. Its `unmeasured` field
says why. A stage the model has no entry for has not been measured either.

## How each figure was measured

Each peak records its measure:

- `footprint`: the memory a process holds whether or not it is in RAM. On macOS
  this is `phys_footprint`, which counts compressed pages; on Linux it is
  `VmRSS + VmSwap`.
- `rss`: resident memory only.

Each peak and each CPU figure also records its source. The reader takes the
first of these that the run sent:

1. `stage_end_figures`: the build's own figures on the event that ends the
   stage (`microcosm.build.stage_resource_use`). Peaks are footprints read
   every half second.
2. `base_step_figures`: the base's figures for a step's own process
   (`microcosm.build.stage_profile`). The peak is resident memory; the CPU time
   covers the step's process and the children it waited for.
3. `heartbeat_readings`: the emitter's heartbeats, about every 30 seconds.
   - Each heartbeat names the stage open when it was taken, and its peak
     covers the interval before it.
   - The peak is the largest of the tree's interval peaks over every
     heartbeat whose interval overlaps the stage. So the heartbeat taken just
     after the stage ended counts: its interval holds the stage's last
     seconds. Where a stage's last seconds and the next stage's first share
     an interval, both stages get its peak, which may belong to either. The
     peak is the footprint on macOS and resident memory elsewhere.
   - CPU time is each heartbeat's cores in use, multiplied by the part of its
     interval that overlaps the stage.
4. `stage_events`: the stage's start and end events.
   - The peak is the larger of the tree's resident memory at the two events.
     It is used for a stage that was not open when any heartbeat was taken,
     however much of a heartbeat's interval it filled (Anthony's decision of
     5 December 2026).
   - CPU time is the difference between the two events' CPU totals. It is
     left out when negative.

One more source is not one of these fallbacks: `pool_report`, a worker
pool's own report of the largest footprint it read from any worker
(`peak_worker_memory_bytes`). It is the only source of the worker peak of
the release build's target compilation and input-run pools and of the
local-area release build's pools (below).

`one_worker_peak` has one source only, `stage_end_figures`: the figure
`main_and_largest_child_peak_footprint_bytes`, which the build sends from
tracker task 3.1 · 2 on. A stage whose figures predate it, or that sent no
stage-end figures, has none. Heartbeats and events record the tree's total
only, so they cannot give it.

The tree holds the build's own process, so when the two peaks have the same
measure the tree's peak is at least the process's. This matters for a base
step shorter than a heartbeat interval: the base sends its events before and
after the step's own process runs, so they hold only the parent's resident
memory, and the step's own peak (`base_step_figures`) is then the tree's.

Heartbeats come before the events for CPU time because on macOS an exited
process's CPU time leaves the events' totals. Each base step runs in a process
of its own, and so does each pool worker. A heartbeat keeps an exited
process's last total. On the 27 November 2026 runs, the two agree within a few
percent wherever no process exits. For the base's `primary_qrf_chain` step,
the heartbeats give 5,402 CPU seconds; the events' difference gives 39.

When a stage runs more than once in a run, its reading takes the largest peak
and adds up the CPU and wall seconds. Only completed stages are read.

### The post-export worker pool

Pooled post-export scoring has its own entry, `post_export_scoring`, under
`us_fiscal_refresh` / `certification`, one per batch band. A certification run
gives it a reading when:

- its resource plan chose the pool (`post_export_workers.mode` is `pooled`);
- the pool started: its scoring progress (stage `post_export_scoring`)
  reports the pool's `workers`. A plan that chose the pool starts none when
  no consumer opens a reform, and the largest child process is then the
  telemetry emitter, not a worker. Runs before this change report no
  workers, so none of them gives a reading;
- it sent stage-end figures for its post-export stages: `reform_coverage_smoke`,
  `reform_validation`, `demographics`, `ssi_social_security_holdout` and
  `medicare_irmaa_holdout`.

Over those stages, the reading takes:

- the certifying process's largest peak;
- the largest peak any one of its child processes reached (a worker);
- the tree's largest peak;
- the CPU and wall seconds added up.

The batch band comes from the plan's `maximum_batch_size`. The pooled-stage
planner (`microcosm.build.pool_planner`, tracker task 2.6 · 2) finds its
figures with the same boundary (`find` with the run's batch size), so the
planned worker peak and the measured one split batches the same way.

### Target compilation's and the input runs' pools

The release build (`us_fiscal_refresh` / `release`) runs target compilation
and its population-wide input runs in worker pools that the pooled-stage
planner plans when each starts (tracker task 2.6 · 5). Each pool has its own
pooled entries, one per batch band: `pooled_target_compilation`, and one per
input run under the run's name (`december_ssi_amounts`, `aca_source_inputs`,
`medicaid_eligibility`, `snap_eligibility`,
`other_health_insurance_premiums`). The release stage's own entries, such as
`target_compilation` and `medicaid_take_up`, stay as they are and are read
as before.

Each pool reports its plan and, once it has closed, its plan, units and the
pool's report, as progress within its telemetry stage, under the detail
`pool_records` by its stage's name in the pooled-stage planner, the one
detail every US pool planned when it starts reports under (tracker task
3.1 · 2): target
compilation as `pooled_target_compilation` (stages `target_compilation`
and, for the export audit's compilation, `post_export_audit`), and each
input run by its record name (stages `ssi_take_up`, `source_inputs`,
`medicaid_take_up`, `snap_state_take_up`, `other_health_insurance_inputs`,
and the reruns after calibration in `take_up_final_diagnostics` and
`medicaid_final_diagnostics`). A rerun after calibration counts as its run.
The keys the release build's pools reported under before,
`target_compilation_workers` and `input_run_workers`, are not read. One
full-size release reported its pools under them, and its readings are in the
packaged model already (see "What the packaged model holds"). The build's
manifests keep their own records under those names. For every pool whose report reached
telemetry and whose telemetry stage completed, the reading takes:

- the largest worker peak the pools' reports read (source `pool_report`);
- the build process's and the tree's largest peaks from the figures those
  telemetry stages sent when they ended (`stage_end_figures`). Those stages
  hold other work besides the pool, so these peaks cover all of it;
- no CPU or wall seconds, for the same reason.

The batch band comes from the plan's `maximum_batch_size`, and the sample
fraction from the build's resource plan, so a sample build's pools have
entries of their own, which the planner reads before the full-size ones
when it plans a sample build at the same fraction. Target compilation's two
pools in one build, and an input run and its rerun, give
one reading per band. A plan that ran in the build process, a pool that
reported no worker peak, a stage that failed or did not end, and a
certification run give none. A pool's report travels in one telemetry event,
whose details the emitter drops above 8 KiB (`MAX_TELEMETRY_DETAILS_BYTES`),
so a pool with many failed attempts listed may give none either.

### The local-area release build's pools

The local-area release build (`us_acs_local_release` / `build`) runs its
`materialize` stage's household chunks and its take-up steps' engine runs in
worker pools (tracker tasks 2.5 · 1, 2.5 · 2 and 3.1 · 5, and microcosm#1712
part B). From tracker task 3.1 · 2 on, the pooled-stage planner plans each of
its pools when the pool starts, from the planner's local-area stages
(`LOCAL_AREA_STAGES` in `microcosm.build.pool_planner`), and each reports as
the release build's pools report:

- `materialize_chunks`: the engine pass over the matrix's household chunks,
  one unit per chunk, whose largest engine batch is `--batch` households (or
  the largest chunk, when smaller). Until a build measures it, one worker is
  planned at post-export scoring's interim figures: 6 GiB for batches of up
  to 2,000 households, 8 GiB above.
- `december_ssi_amounts` and `medicaid_eligibility`: the SSI and Medicaid
  take-up step's engine runs, over the donor households and then the ACS
  households, one unit per batch of up to `--hh-chunk` households, under the
  names the release build gives the run of the same pass. Until a build
  measures them, one worker is planned at 6 GiB for batches of up to 2,000
  households and 16 GiB above.
- `aca_source_inputs`: the ACA take-up step's engine runs (tracker task
  3.1 · 5), the release build's ACA source-input run over the donor
  households and then the ACS households, in batches as the SSI and Medicaid
  runs are, with the same interim figures until a build measures them.
- `snap_eligibility`: the SNAP take-up step's engine runs, each SPM unit's
  share of the year's months with a positive `snap_if_takes_up`, over the
  donor households and then the ACS households, in batches as above, under
  the name the release build gives its SNAP eligibility run, with the
  take-up runs' interim figures.

All of them read `MICROCOSM_LOCAL_MATERIALIZE_WORKERS` (`auto`, a count or
`serial`). Each plans from the build process's footprint when the pool
starts and 1 GiB for the pool's results, as the release build's input runs
do; a worker is replaced after two units. One unit, no room for one worker,
or a footprint that cannot be read runs the pool's units in the build
process, and the plan says why.

Each sends its plan before any batch file is written, and its plan and the
pool's report once the pool has closed, as progress of the `materialize`
stage under `pool_records`, by its stage's name. A plan that ran in the
build process sends its plan only. Each pool gets pooled entries under the
local-area release build, one per batch band, read as the release build's
pools are read: the largest worker peak the pool's reports read, and the
build process's, the tree's and `one_worker_peak` from the figures
`materialize` sent when it ended, which cover all of the stage's work.

A pool's stage name is looked up among the stages planned for the run's own
pipeline and run kind, so the local-area take-up runs and the release
build's input runs of the same name never share an entry.

### Sample runs and household limits

A run that builds on a sample of its households records its sample in its
resource plan:

- The national release's sample build (`--sample-receipt`) records the
  receipt's fraction and household count. A receipt at fraction 1 holds the
  whole base and records no sample.
- The local-area release records the fraction it works at when it is below
  1: `--sample-fraction` for a run that materializes, and otherwise the
  fraction the checkpoint's run identity records, since calibrate, qa,
  finalize and package work on the households materialize drew.

Its readings go into entries of that sample fraction, apart from full-size
runs. A run whose plan records no sample counts as full-size, except a
sample build, whose run ID carries `-sample-`: one whose plan records no
fraction below 1 is skipped. That is a sample build from before this change,
whose size is not known, or one on a receipt of the whole base, which is
still not a full build (a sample build calibrates to national and state
targets only, in smaller batches).

A smoke run capped at a number of households records the cap in its plan
(`household_limit`): the base's `--asec-max-households` and the ACS staging
command's `--max-households`. The local-area release records the cap its
staging file was built with, which the staging summary holds
(`orchestration.max_households`), as `staging --max-households`: every one of
its stages works on households drawn from that file, and only package
refuses a capped one. Such a run is skipped: its figures are not a full
build's, and no fraction says how much smaller it is.

Two capped runs are not detected, and count as full-size:

- a capped run from before this change, which records no cap;
- a national release on a base built with `--asec-max-households`. The base
  H5 does not record the cap; only the base command's run configuration
  does, and the release reads only the H5. Recording it in the H5 would
  change the base's bytes.

None of the seed's runs looks capped: both base runs peaked at 22.3 GiB, as
the base the release was built from did, and the two ACS staging runs at 48
and 57 GiB.

### Partial builds and UK runs

Tracker task 3.2 · 1. A run whose figures are not a whole build's is skipped,
with the reason:

- a run of kind `smoke`, such as the UK household build's `--smoke`, which
  stops after the household file and its checks;
- a run any of whose events reports `nodes_reused` above 0: a step that loads
  its stored result does not compute it, so its figures are not the step's
  cost.

A UK run (its `country_code` is `GB`) is read only when its resource plan
records its `household_recipe` and one of its events reports `nodes_reused`
(0, since a larger count skips it), so that nothing is filed under the wrong
survey years or copies and every step was computed. So these UK runs are
skipped too, a run without its recipe for that reason even when it is also
a smoke run or reused steps:

- a run that sent no resource plan, as every UK build did before tracker
  task 3.2 · 2;
- a run whose plan records no `household_recipe`. A calibration that reads a
  finished household file (`--input-h5`) has its figures read only if its
  plan records the recipe of the households in that file;
- a run none of whose events reports `nodes_reused` as a whole number;
- a run whose recipe does not hold two whole numbers of 1 or more.

A UK run's readings go into the entries of its sample fraction as well as its
recipe. A UK run's ID names no sample, so a UK build on a sample of its
households (the household build's `--sample-fraction`) is filed apart from
full-size builds only when its plan records its `sample` too.

A run from another country whose plan records a `household_recipe` is
skipped as well, since the refresh tool takes an entry with survey years to
hold UK runs.

The calibration reports `nodes_reused` when its graph's steps end, in an event
that ends a step it sent no start for. A step that ends without a start gives
no reading.

### Modal runs whose figures do not say threads were left out

Tracker task 5.2 · 3. A run in a Modal container (its machine's `kind` is
`modal_container`) is skipped, after the checks above, when one of its
completed stages ended with the build's figures but without
`linux_threads_left_out` set to `true`. gVisor, which runs Modal's
containers, lists each worker's threads as children of the build process, and
before commit `ac7dd7c76` the recorder read each of them as a process, so its
memory and CPU totals count each worker once for each of its threads. Every
stage's figures have carried `linux_threads_left_out` only since this task,
so a Modal run at a commit between `ac7dd7c76` and this task, which counts
each process once but sends no key, is skipped too: nothing in its figures
tells it from an earlier run. The four Modal runs of tracker task 4.2 · 4 on
25 December 2026 were recorded before `ac7dd7c76`.
The local-area release's three, `us-steps-sample-local-area-15dab735d` with
`.materialize`, `.calibrate` and `.qa` added, are skipped for this reason
(`materialize` recorded an 802,722,066,432-byte tree peak). The staging run,
`us-steps-sample-staging-15dab735d.all`, is still skipped for its `-sample-`
run ID, since that check comes first. A Modal run that sent only heartbeats
is read, since the emitter reads each process once, and so is a run on a Mac
or on a Linux machine outside Modal, whatever its commit.

## What the packaged model holds

146 entries, all of US builds. Every reading comes from one 18-core, 128 GiB
Mac, from three groups of runs, and none records its thread count or a
`one_worker_peak`: each run's commit predates tracker task 3.1 · 2, which
added that figure.

**The seed** is the refresh tool's output from every US run the collector held
on 5 December 2026. Runs before 27 November 2026 are skipped, because they
record no machine (they predate the emitter's machine readings). Eight runs
gave readings, with emitter 0.17.0:

- the 27 November base (a failed run and a completed one);
- the national release build and its certification;
- two release dry runs;
- two ACS staging runs (a failed one and a completed one).

None of them sent the build's stage-end figures or a resource plan: each
predates tracker tasks 1.8 · 2 and 1.8 · 4, or ran a command 1.8 · 2 does not
cover. So every peak comes from heartbeats or events, and no reading has a
main-process peak.

**Five local-area release runs of 4 and 5 December 2026**, read by tracker task
3.1 · 2 (16 December 2026): one run of each of `materialize`, `calibrate`,
`qa`, `finalize` and `package`, at commit `5e8944bfa`. They sent heartbeats
only, so their peaks are the tree's, and none has a main-process peak. The
same task moved the file to version 3, after tracker task 3.2 · 1 moved it to
version 2.

**Ten runs of 15 to 19 December 2026**, read by tracker task 4.1 · 1 (24
December 2026). Nine of them hold the newest reading of each of the 100
full-size steps that the refresh tool lists, which leaves out dry runs; the
tenth is a dry run. Each ran on code with every change of the US build memory
project's stages 1 and 2 (`4ad327887` is the last of them):

| Run | What it is | Commit | Started (UTC) |
|---|---|---|---|
| `us-puf-support-base-20261216T170234Z-a450d5dd` | Base build | `36d85b031` | 16 December, 17:02 |
| `populace-us-2024-1ed085d-eb4962373c8b-20261215T230936Z` | Release dry run | `eb4962373` | 15 December, 23:09 |
| `populace-us-2024-1ed085d-eb4962373c8b-20261216T000342Z` | National release, its pools with 4 workers | `eb4962373` | 16 December, 00:03 |
| `populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z-certify` | Certification, its pool with 8 workers | `36d85b031` | 16 December, 20:05 |
| `us-acs-multispine-staging-20261217T100857Z-3c31e490` | Local-area staging build | `3ec7eab74` | 17 December, 10:08 |
| `us-acs-local-release-20261218T181840Z-908f759f` | Local-area `materialize` | `15dab735d` | 18 December, 18:18 |
| `us-acs-local-release-20261219T013439Z-d45bee59` | Local-area `calibrate` | `15dab735d` | 19 December, 01:34 |
| `us-acs-local-release-20261219T024715Z-681a3ada` | Local-area `qa` | `15dab735d` | 19 December, 02:47 |
| `us-acs-local-release-20261219T042621Z-c14f4e89` | Local-area `finalize` | `15dab735d` | 19 December, 04:26 |
| `us-acs-local-release-20261219T042804Z-9e4b2596` | Local-area `package` | `15dab735d` | 19 December, 04:28 |

- All but the staging build sent main-process peaks.
- The dry run's status is `failed`, because its report listed checks at risk;
  it ends during target compilation. The steps it completed are read.
- The national release sent its pools' reports under the two keys the reader
  no longer reads. They were read from a saved copy of the run, with
  `input_run_workers` renamed `pool_records` and `target_compilation_workers`
  moved into it as `pooled_target_compilation`. The records themselves have
  the same form under both.

The pools' figures, each from batches of 2,000 households, the size national
builds use. The planner plans each 25% higher:

| Pool | One worker's peak | Planned | Main process's peak |
|---|---|---|---|
| `post_export_scoring` | 3.21 GiB | 4.01 GiB | 4.30 GiB, planned at 5.37 GiB |
| `pooled_target_compilation` | 5.11 GiB | 6.38 GiB | 13.21 GiB |
| `other_health_insurance_premiums` | 2.35 GiB | 2.94 GiB | 12.90 GiB |
| `aca_source_inputs` | 1.71 GiB | 2.14 GiB | 13.75 GiB |
| `medicaid_eligibility` | 1.65 GiB | 2.06 GiB | 13.61 GiB |
| `snap_eligibility` | 1.55 GiB | 1.94 GiB | 6.66 GiB |
| `december_ssi_amounts` | 1.28 GiB | 1.59 GiB | 7.25 GiB |

Only post-export scoring plans its main process from this file. The other
pools plan when they start, from the build process's footprint then.

A figure is the largest of the readings kept, up to three, so for a step that a
change made smaller it can still be an earlier build's: `target_compilation`
keeps its 76.4 GiB of 27 November beside the 31.3 GiB of 16 December.

These entries are unmeasured, with their reasons: the seven pools above for
batches of more than 2,000 households, which no full-size build has run. The
planner plans their workers with interim figures (tracker decision 1.4 · 6).

The model has no entries for:

- UK builds: no UK run the collector held on 24 December 2026 records its
  household recipe. Tracker task 4.3 · 1 measures the household build of three
  survey years at 5 copies;
- 5% runs: no release build on a sample has reported yet, and the sample dry
  runs the collector holds are not read here;
- Route A's steps that send no telemetry (prefetch, the preflight checks, the
  publisher's dry run);
- the QRF targets inside the base's `primary_qrf_chain`;
- the local-area release build's pools: the December runs predate tracker
  task 3.1 · 2, from which on they are reported.

## Refreshing it

The tool reads the collector's read API and merges every completed stage's
reading. Each entry keeps its three newest runs, a run's new reading replaces
its old one, and no entry is ever removed. The tool prints each figure that
moved, then rewrites the model file in place for review and a commit. It only
reads the collector.

After the figures that moved, and in a dry run too, it prints which steps
need more than 28 GiB with one worker, the US build memory project's limit
for a step to fit a 32 GB machine (tracker task 3.1 · 2). For the model as refreshed, it lists
each full-size step whose newest reading is above 28 GiB, largest first,
with how the figure was counted, its run and its commit, and then how many
steps are above 28 GiB, within it and unmeasured. The figure is:

- the reading's `one_worker_peak`, the build process and its largest child
  at one reading;
- for a pooled step's reading without it, its `main_process_peak` plus its
  `worker_peak`, marked as at most that much, since the two peaks may come
  from different moments;
- for any other reading without it, its `tree_peak`, marked as the whole
  process tree.

It judges each step's newest reading, not the largest of the three kept, so
a step that a change brought under 28 GiB counts as within once a run after
the change has measured it. A pooled step's entries for its two batch bands
count as one step, at the larger; a UK step's entries of other survey years
or household copies are steps of their own. Dry runs' entries are left out,
since a dry run runs a release's steps, and so are reduced-size runs'
entries.

A pool planned when it starts has no telemetry stage of its own: its
`one_worker_peak`, like its main-process and tree peaks, is the figure of
the telemetry stage it runs in, which covers all of that stage's work. So
the list can show one measurement more than once, under the stage and
under each pool in it (for the local-area build, `materialize` and its
four pools), and a pool's figure can count another pool's worker as the
largest child.

```bash
export MICROCOSM_TELEMETRY_URL=https://<collector host>
export MICROCOSM_TELEMETRY_READ_TOKEN=<read token>   # never printed
uv run python tools/refresh_stage_cost_model.py --dry-run   # what would change
uv run python tools/refresh_stage_cost_model.py             # rewrite the model
```

After a refresh, update
[`SYSTEM_REQUIREMENTS.md`](../SYSTEM_REQUIREMENTS.md#refreshing-this-page),
which quotes this model, in the same pull request.

The tool lists the US runs and the UK runs apart, with the collector's
`country` filter (`US`, `GB`), since nothing in the repository shows what the
collector lists without one. By default it lists, for each
country, every run that started at or after the newest run of that country
the model has a reading of; a reading in an entry with survey years is a UK
run's. It reads the runs of both countries in order of their start, newest
first, and reads each country's newest run again, since its later stages may
have ended since. A run that was still running when an earlier
refresh read it is read again only while no run of its country the model
holds started after it, or when named, so the tool prints each run the
collector lists as running. Until the model holds a UK reading, each refresh
lists, downloads and skips every UK run the collector holds, and an error
reading any of them leaves the model unchanged, US readings included. Other options:

- `--run-id <run ID>`: read named runs; repeatable.
- `--since <time>`: read the US and UK runs that started at or after an
  ISO 8601 time.
- `--run-file <file>`: read saved run documents (what `GET /v2/runs/{run_id}`
  returns) instead of the collector; repeatable.
- `--model <file>`: refresh another model file.

Exit codes:

- 0: refreshed, or a dry run printed what would change.
- 1: the collector refused a request or answered with a redirect (its HTTP
  status is printed), could not be reached, or closed the connection; a
  request could not be sent; or a run file could not be read. The model is
  unchanged. The tool never follows a redirect, so the read token goes only
  to the collector's address.
- 2: no collector address, or one that is not an `http://` or `https://`
  address naming a host (with a port number, if it gives a port); no read
  token, or one holding a character other than visible ASCII (such as a line
  break copied with it); or a model file that is not a model. Nothing is
  requested, and the token is not printed.

### Runs to leave out

The tool reads every run in the period it lists. It checks neither the code a
run was built from nor how many households a national build kept. So see what
the collector holds first (`--dry-run`), and name the runs to read with `--run-id`
or `--run-file` when one of these is among them:

- **A sparse national build**, and its certification: never read it. Since
  tracker task 3.1 · 5, every Route A run makes, after its dense release, a
  second national release that keeps only the number of households it is
  given (`SPARSE_HOUSEHOLDS`, about 57,000), on the dense build's base, and
  certifies that sparse build, so since then every Route A certification is
  a sparse build's. Its resource plan names no sample, so the reader files it
  as a full-size run. It would then be the newest reading of every step it
  runs, and the steps after calibration would look smaller than a full build's.
  To recognise one:
  - the start event of the release run's `calibrating` stage has
    `default_dataset_method` `l0_refit`, or `exact_k_sampford_refit` for a
    build of an exact number of households, where a full build's has
    `dense_no_l0` or `full_pool_refit`;
  - the release manifest's `default_dataset` record has `"sparse": true`;
  - the certification run has the release's run ID with `-certify` added, and
    its scoring progress counts far fewer batches: a full build of 345,942
    households has 173 batches of 2,000.

  For example, the national release
  `populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z` (`l0_refit`) and
  its certification were left out of the December refresh. They ran before
  that merge, on its branch, and on code without any stage 2 change.
- **A run on older code** than the newest reading: it started later, so it
  becomes the newest reading, and the list of steps above 28 GiB shows memory
  that a later change has already removed. Compare its commit with the change:
  `gh api repos/PolicyEngine/microcosm/compare/<change>...<commit> --jq
  .behind_by` prints 0 when the commit holds it.
- **A check of one change** that nobody used as a build, such as the four
  `cow-check-2-2-6-…` base runs of 14 December 2026.

## Reading it from code

```python
from microcosm.build.stage_cost_model import load_stage_cost_model

model = load_stage_cost_model()  # the packaged model
entry = model.find("us_fiscal_refresh", "target_compilation", run_kind="release")
peak = entry.figure("tree_peak")  # Figure(value, run_id, measure, source) or None

uk_entry = model.find(  # None until a refresh reads a UK build
    "uk-frs-calibration",
    "target_compilation",
    run_kind="calibration",
    survey_years=1,
    household_copies=1,
)

pool = model.find(
    "us_fiscal_refresh",
    "post_export_scoring",
    run_kind="certification",
    maximum_batch_size=2_000,
)
```

`find` returns `None` for a stage with no entry; `entry.measured` is false for
an entry with no readings, and `entry.unmeasured` says why. The loader refuses
a file that is not a model (`StageCostModelError`).
