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
`target_compilation_workers` and `input_run_workers`, are not read: the
packaged model held no reading of those pools when the key changed. The
build's manifests keep their own records under those names. For every pool whose report reached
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

## What the packaged model holds

The seed is the refresh tool's output from every US run the collector held on
5 December 2026. Runs before 27 November 2026 are skipped, because they record
no machine (they predate the emitter's machine readings). Eight runs gave
readings; all ran on the 18-core, 128 GiB build Mac with emitter 0.17.0:

- the 27 November base (a failed run and a completed one);
- the national release build and its certification;
- two release dry runs;
- two ACS staging runs (a failed one and a completed one).

None of them sent the build's stage-end figures or a resource plan: each
predates tracker tasks 1.8 · 2 and 1.8 · 4, or ran a command 1.8 · 2 does not
cover. So every peak comes from heartbeats or events, no reading has a
main-process peak, and no reading records its thread count.

These entries are unmeasured, with their reasons:

- the `post_export_scoring` pool, in both batch bands: the 27 November
  certification scored serially, and no certification has scored in a pool
  and reported it since. Until one does, the pooled-stage planner (tracker
  task 2.6 · 2) plans post-export scoring with its interim figures (tracker
  decision 1.4 · 6).
- target compilation's and the five input runs' pools
  (`pooled_target_compilation` and the runs' names), in both batch bands,
  added with tracker task 2.6 · 5, after the model was last refreshed.
  Builds before tracker task 3.1 · 2 sent these pools' reports under keys
  the reader no longer reads (`target_compilation_workers`,
  `input_run_workers`); from that task on they send them under
  `pool_records`, so the first refresh after a full-size release build at
  that commit or later that ran them in the pool reads them. Until a
  refresh reads one, the pooled-stage planner plans their workers with
  post-export scoring's interim figure (tracker decision 1.4 · 6), and the
  build process from its footprint when the stage starts.

Tracker task 3.1 · 2 (16 December 2026) moved the file to version 3,
after tracker task 3.2 · 1 moved it to version 2, with `one_worker_peak`
`null` in every reading already held, and read the five
local-area release runs of 4 and 5 December 2026, saved from the collector:
one run of each of `materialize`, `calibrate`, `qa`, `finalize` and
`package`, at commit `5e8944bfa`, on the same Mac. They sent heartbeats
only, so their peaks are the tree's, from heartbeats, and none has a
main-process peak or `one_worker_peak`. The collector held no US release or
staging run newer than the seed's.

The model has no entries for:

- UK builds: no UK run has recorded a household recipe yet;
- 5% runs: no sample build has reported yet;
- Route A's steps that send no telemetry (prefetch, the preflight checks, the
  publisher's dry run);
- the QRF targets inside the base's `primary_qrf_chain`;
- the local-area release build's pools: no run has reported them yet.

## Refreshing it

The tool reads the collector's read API and merges every completed stage's
reading. Each entry keeps its three newest runs, a run's new reading replaces
its old one, and no entry is ever removed. The tool prints each figure that
moved, then rewrites the model file in place for review and a commit. It only
reads the collector.

When a refresh moves a step above or below 12, 24, 28, 48 or 96 GiB, or changes
a pool's worker count, update
[`SYSTEM_REQUIREMENTS.md`](../SYSTEM_REQUIREMENTS.md) in the same pull request.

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
