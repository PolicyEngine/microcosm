# System requirements

What a machine needs to run Microcosm's US builds, to work on the library and
to read a published dataset.

The build figures come from real full-size builds, through the
[per-stage cost model](docs/stage-cost-model.md)
(`packages/microcosm-build/src/microcosm/build/stage_cost_model.json`) and the
telemetry of the same runs, which the tables name with their commits and dates.
All were read on one Mac (Apple M5 Max, 18 cores, 128 GB). Memory is counted in
GiB (1,073,741,824 bytes), as the build prints it; a "32 GB machine" has 32 GiB.

**In short:**

- **32 GB** is the smallest machine for US builds, by a [decision of 24 December
  2026](#what-a-16-gb-machine-would-take): no build is planned to fit a smaller
  one. It fits the US national dataset, from the base to the certification, but
  not the local-area dataset, by the December readings.
- **128 GB** is the only size of 16, 32, 64 and 128 GB that fits the US
  local-area dataset, by the readings of 17 and 18 December 2026. They are from
  code before the changes that lower its memory, which no full-size build has
  measured.
- **16 GB** is enough to work on the library and to read the published national
  dataset's stored variables, but not to build a dataset ([What a 16 GB machine
  would take](#what-a-16-gb-machine-would-take)), nor to calculate net income
  for every household in it.

## The US builds

The national dataset takes three builds, in this order:

1. The **base** (`tools/build_us_puf_support_base.py`): survey households with
   tax details added.
2. The **national release** (`tools/build_us_fiscal_refresh_release.py`): adds
   the other inputs and calibrates the weights.
3. Its **certification** (`tools/certify_build.py`): the checks before it is
   published.

The [national build runbook](docs/national-build-runbook.md) says how to run
them. The local-area dataset, for states, districts and counties, starts from a
certified full national build and takes two more:

1. **Staging** (`tools/build_us_acs_multispine_base.py`): joins the national
   dataset and the American Community Survey ([its
   inputs](docs/us-modal-stage-runbook.md#acs-multispine-staging)).
2. The **local-area release** (`tools/build_us_acs_local_release.py`):
   calibrates the joined households to local targets.

The local-area release also needs that national build's
`us_snap_state_take_up.json`, which the published dataset doesn't include. Any
national build can be its donor: `materialize` measures the five limitations a
release inherits from it, and no list in the code names the builds it accepts.
The national build of 27 November 2026 (`12693b9db`) can't be used, because
`materialize` refuses its SNAP file. The [County Files
runbook](docs/us-county-files-final-build.md) gives the conditions and the
commands.

## Which US builds fit which machine

A build plans to use 75% of the machine's memory, its memory budget, and leaves
the rest to the system and other programs ([The memory
setting](#the-memory-setting) changes that share). A build fits a machine here
when each of its steps, run with one worker process, stays within that budget.

| Machine | Budget | Base | National release | Certification | Local-area staging | Local-area release |
|---|---|---|---|---|---|---|
| 16 GB | 12 GiB | No: 19 of 23 steps are recorded above it | No: 16 of 48 steps are above it | Not reliably: with 1 worker, its comparison with a published build takes about the whole budget (12.1 GiB, an estimate). `MICROCOSM_MEMORY_BUDGET=13GiB` leaves room on a Mac that runs nothing else | No | No |
| 32 GB | 24 GiB | Yes | Yes, with 1 worker for target compilation and 5 to 9 for the input runs | Yes, with 2 workers: at most about 15.8 GiB (an estimate) | No, by the December readings | No, by the December readings |
| 64 GB | 48 GiB | Yes | Yes, with 5 workers for target compilation and up to 13 for the input runs | Yes, with 7 workers | Yes | No, by the December reading: `materialize` held 52.4 GiB, before changes that lower it |
| 128 GB | 96 GiB | Yes | Yes, with 10 workers for target compilation and up to 17 for the input runs | Yes, with 16 workers | Yes | Yes. `materialize` chooses its worker count when it starts |

How the table counts:

- **Memory of a step.** No run so far recorded the main process and one worker
  at the same moment. For the national release, certification and the
  local-area release, a figure is the main process's peak plus the largest
  worker's, and never more than all the processes held together, so a step may
  need less. For the base and staging it is all the build's processes
  together, read over about 30 seconds. For some short base steps it is the
  peak of the process that ran them.
- **Certification's comparison.** It runs two large processes, the certifying
  one and one that scores the published build and then the new one, beside the
  workers. The two held about 8.4 GiB in the certification of 16 December 2026
  of a dense build, and the largest worker measured held 3.7. The planner
  counts both processes, and plans the sparse build that Route A certifies
  with these figures of a dense build's certification: no sparse build's has
  been measured. "Workers for the comparison" in the [release build
  rule](docs/us-release-build-rule.md#post-export-scoring) lists the counts,
  and `MICROCOSM_POST_EXPORT_WORKERS` sets the number by hand.
- **Workers.** A worker is a separate process that takes part of a step's work.
  Target compilation computes each household's value for every calibration
  target. The input runs compute SSI, ACA, Medicaid, SNAP and other health
  insurance inputs. The planner that chooses the counts
  (`microcosm.build.pool_planner`) plans each measured figure 25% higher, and
  never starts more workers than the machine's cores less one. The counts above
  are for batches of 2,000 households, which Route A sets, and for 10 cores at
  32 GB, 14 at 64 GB and 18 at 128 GB. With more cores, the input runs start
  more workers at 64 and 128 GB. At 128 GB the room beside the comparison's two
  processes, not the cores, holds certification to 16 workers with 18 cores or
  more. Fewer cores
  or workers make a build slower, but its steps still need the memory given
  here. The local-area release uses larger batches, 20,000 households by default
  (`--hh-chunk`), the size that its own December readings are from.
- **Linux.** The figures come from a Mac. A Linux worker may need about 0.7 GiB
  more (an estimate). A worker that passes its own memory limit is stopped, and
  its work runs again in a new one; if that one passes the limit too, the build
  stops. On Linux, set `MICROCOSM_BUILD_ENGINE_WORKERS`, for target
  compilation and the input runs, to 1 at 32 GB with 7 or more cores, and to 5
  at 64 GB with 18 or more. "Worker counts on Linux" in the same rule gives
  other sizes. No US build that sent telemetry since 7 December 2026 ran on a
  Linux machine with less than 112 GiB.

## The largest steps of each build

| Build | Step | Main process plus one worker |
|---|---|---|
| Base | `source_construction` | 18.9 GiB |
| | the 16 steps from `capital_gains_tail_transfer` to `education_inputs_post_clone`, which share one process | up to 15.7 GiB |
| | `pre_clone_enrichment` | 15.4 GiB |
| National release | `spm_independence_role` | 18.9 GiB |
| | `target_compilation` | 18.3 GiB |
| | `medicaid_take_up` | 15.3 GiB |
| Certification | `comparison` | about 12.1 GiB (estimate) |
| | `reform_coverage_smoke` | 7.5 GiB |
| | `reform_validation` | 6.9 GiB |
| Local-area staging | `build_multispine` | 39.7 GiB |
| | `local_inputs` | 39.7 GiB |
| | `audit_inputs` | 33.5 GiB |
| Local-area release | `materialize` | 52.4 GiB |
| | `calibrate` | 17.8 GiB |
| | `finalize` | 9.5 GiB |

The national release's calibration isn't among them: its solve (`calibrating`)
held 9.0 GiB. Compiling its targets (`target_compilation`) holds more, because
the main process keeps the build's tables and the published facts (13.2 GiB)
beside each worker (5.1 GiB).

The runs these readings come from:

| Build | Run | Commit | Date |
|---|---|---|---|
| Base | `us-puf-support-base-20261216T170234Z-a450d5dd` | `36d85b031` | 16 December 2026 |
| National release | `populace-us-2024-1ed085d-eb4962373c8b-20261216T000342Z` | `eb4962373` | 16 December 2026 |
| Certification | `populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z-certify` | `36d85b031` | 16 December 2026 |
| Local-area staging | `us-acs-multispine-staging-20261217T100857Z-3c31e490` | `3ec7eab74` | 17 December 2026 |
| Local-area `materialize` | `us-acs-local-release-20261218T181840Z-908f759f` | `15dab735d` | 18 December 2026 |
| Local-area `calibrate` | `us-acs-local-release-20261219T013439Z-d45bee59` | `15dab735d` | 19 December 2026 |
| Local-area `finalize` | `us-acs-local-release-20261219T042621Z-c14f4e89` | `15dab735d` | 19 December 2026 |

The local-area commits are on branches, not on `main`.

## The memory setting

`MICROCOSM_MEMORY_BUDGET`, or the option `--memory-budget` of every build
command but `tools/certify_build.py`, sets the memory that a build may plan to
use: a share of the machine's memory, such as `0.75`, or an amount, such as
`28GiB`. The default is `0.75`: 24 GiB on a 32 GB machine and 12 GiB on a 16 GB
one. Route A, the national build's driver, reads it from the environment or
from `tools/route_a/route_a.env`, your copy of `route_a.env.example`.

```bash
export MICROCOSM_MEMORY_BUDGET=28GiB
```

- **No step of the national dataset needs more than the default on a 32 GB
  machine.** The largest needs 18.9 GiB of the 24.
- **A larger budget starts more workers.** On a 32 GB machine, target
  compilation gets 1 worker in 24 GiB and 2 in 28 GiB, and certification 4 and
  5. The rest of the machine then has 4 GiB, so close other programs first.
- **The national build stops at the budget.** Route A
  (`tools/route_a/supervise.py`) ends any stage whose processes together hold
  more than the budget.
- **The local-area commands don't stop at the budget.** They print it and
  record it. For staging it changes nothing else: two limits of its own, 30 GB
  each, refuse the join of the two surveys and the file write when their
  estimated memory is higher (`POPULACE_ACS_POOL_PEAK_LIMIT_BYTES` and
  `POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES`). The County Files runbook raises
  both to 100 GB for a full build. For the release, the budget sets how many
  workers `materialize` starts and each worker's memory limit.

## What a 16 GB machine would take

**Decided by Anthony Volk on 24 December 2026:** 32 GB stays the smallest
machine for US builds. The changes below aren't planned. They are listed for
anyone who takes up the question again.

From any machine, every step of the US builds can also be started on Modal, at
about $72 to $125 for a national build, from its base to its certification ([an
estimate](docs/us-modal-stage-runbook.md#certifying-a-us-national-build-on-modal)).

A 16 GB machine's budget is 12 GiB. By the December 2026 builds, 42 of the 93
steps of the full-size US builds are recorded or estimated above that with one
worker process. Some short steps share a reading with the steps beside them, so
a few may need less. Running fewer workers doesn't help: in most, one process
holds the memory. The table groups the steps by what holds it.

| Steps | How many | Main process plus one worker | Changes needed | Run time with one worker |
|---|---|---|---|---|
| Base: reading the surveys | 2 | 15.4 to 18.9 GiB | Not known, at least 2 | The same: no workers |
| Base: steps that share one process, and the step after them | 17 | 12.1 to 15.7 GiB | 2 | The same: no workers |
| National release: copies of the person table | 13 | 12.9 to 18.9 GiB | 2 | 6 to 8 minutes for each of the three that use workers, against about 2 |
| National release: checking the written file | 2 | 14.9 to 15.2 GiB | 1 | The same: no workers |
| National release: `target_compilation` | 1 | 18.3 GiB | 2 more | About 72 minutes, against 18 |
| Certification: `comparison` | 1 | About 12.1 GiB (estimate) | At least 1 | About 37 hours, against 5. With the scoring before it, about 56 against 8 |
| Local-area staging: the joined surveys | 4 | 28.3 to 39.7 GiB (older) | At least 3 | About 2 hours, against 27 minutes |
| Local-area release: `materialize` | 1 | 52.4 GiB (older) | 0 to 2 | About 10 hours, against 6 |
| Local-area release: `calibrate` | 1 | 17.8 GiB (older) | 2 | The same: no workers |

That is at least 10 changes for the national dataset (base, release and
certification) and at least 5 more for the local-area one.

- **The changes** come from reading the code and from small measurements of
  parts of it, on 24 December 2026. None has been tried in a build.
- **The run times** are estimates: each step's CPU time in its December build,
  on the 18-core Mac, as if one process did it all.
- **"Older"** marks a reading from code before the changes that lower the
  local-area builds' memory. No full-size build has run on the newer code, so
  what it needs is an estimate.

File names below are in `packages/microcosm-build/src/microcosm/build/` unless
they start with `tools/` or `packages/`.

### National dataset

- **Base: reading the surveys** (`source_construction`,
  `pre_clone_enrichment`). What holds the memory isn't known. The tables that
  these steps are known to build held at most 3.6 GiB when built alone. A
  measurement of each function's memory has to come first.
- **Base: steps that share one process** (`capital_gains_tail_transfer`,
  `capital_gain_distributions`, `qbi_reconciliation`, `wic_post_clone`,
  `housing_assistance`, `prior_year_income_post_clone`,
  `child_support_post_clone`, `disability_benefits_post_clone`,
  `workers_compensation_post_clone`, `weeks_unemployed_post_clone`,
  `childcare_post_clone`, `adult_care_post_clone`,
  `energy_subsidy_post_clone`, `retirement_contributions_post_clone`,
  `retirement_distributions_post_clone` and `education_inputs_post_clone`).
  They run one after another in one process (`ONE_PROCESS_STEPS` in
  `tools/build_us_puf_support_base.py`), which keeps memory that earlier steps
  used. The changes: give the steps their own processes again, and copy the
  tables once less in the first one (`_clone_and_transfer` in
  `us_runtime/puf_capital_gains_tail.py`). The group's 17th step,
  `household_location_assignment`, needs no change. Its reading takes in the
  three steps before it, and its own process held at most 4.2 GiB, beside
  2.3 GiB in the build's main process.
- **National release: copies of the person table** (`non_sch_d_cgd_repair`,
  `retirement_contribution_inputs`, `immigration_inputs`, `take_up_inputs`,
  `hours_worked_inputs`, `snap_take_up_inputs`, `relationship_inputs`,
  `spm_independence_role`, `scf_wealth_inputs`, `source_inputs`,
  `medicaid_take_up`, `other_health_insurance_inputs` and `ecps_parity_gate`, a
  check of the input columns against a reference dataset). The person table has
  about 885,000 rows and takes about 2 GiB. Most of these steps copy all of it
  two or three times to use a few columns, and the process keeps part of that
  memory for the steps after them. The changes: stop the whole-table copies in
  `source_runtime.py` (`read_table`, `run_source_stage`), and give each step
  only the columns that it reads and writes.
- **National release: checking the written file** (`export_dataset`,
  `write_calibration_npz`). `export_dataset` reads the whole file back twice
  while it still holds the tables that it wrote (`_write_and_verify` in
  `packages/microcosm-frame/src/microcosm/frame/adapters/policyengine_us.py`),
  and `write_calibration_npz` starts with that memory. The change: read the
  file back once, one table at a time.
- **National release: `target_compilation`.** The main process holds the
  build's tables and the published facts that the targets come from, up to
  13.2 GiB, and one worker needs 5.1. In 12 GiB the planner starts no worker,
  and the main process does the work itself. After the changes for the person
  table, two more might be enough: drop the published facts after their last
  use, and keep the build's tables on disk while the workers run.
- **Certification: `comparison`.** One process scores the published dataset and
  then the new one, beside the certifying process. The certifying process grew
  from 3.9 to 5.8 GiB when it read the new dataset's file for a few columns
  (`population_structure_holdout_from_h5` in
  `us_runtime/population_structure_holdout.py`), and stayed there. The change:
  read that file in parts, which saves about 1.8 GiB. It may not be enough if
  the two processes peak together.

### Local-area dataset

- **Staging** (`build_multispine`, `local_inputs`, `audit_inputs`, `export`).
  The national dataset and the American Community Survey are joined into tables
  that stay in memory until the file is written (`_combined_tables` in
  `us_runtime/base_pool.py`). Changes since the reading should bring this to 21
  to 27 GiB (an estimate). For 12 GiB, each column would go to the file as it
  is joined, the later steps would read only their columns back, and the survey
  would be loaded in parts.
- **Release: `materialize`.** It held every column of the staging file. It no
  longer does, and may need only about 13 GiB (a rough estimate). What is left
  is to build the target matrix without a second copy
  (`tools/us_acs_local_cd_surface.py`) and to stop keeping every row's text
  columns (`us_runtime/h5_io.py`).
- **Release: `calibrate`.** It writes the calibrated file while it still holds
  the solver's data (`do_calibrate` in `tools/build_us_acs_local_release.py`).
  It would release that data first, and write every table one column at a time,
  as it does the person table.

## Disk

| What | Size | Where the figure comes from |
|---|---|---|
| Python environment, without a country engine | 0.9 GB | `uv sync --all-packages`, 24 December 2026 |
| The same with policyengine-us | 1.2 GB | `uv sync --all-packages --extra us`, 24 December 2026 |
| Base build | 70 GiB free to start. It uses about 50 GB: 44 GB of checkpoints, a 2.35 GB dataset and about 2.4 GB of inputs | [Modal runbook](docs/us-modal-stage-runbook.md), and the 16 December build, whose disk lost 48 GB of free space; the free space that Route A waits for |
| National release | 3.8 GB, and 45 GiB free to start | 16 December build; the free space that Route A waits for |
| Certification | 4.0 GB, and 45 GiB free to start | 16 December certification; the free space that Route A waits for |
| Local-area staging | about 14 GB written, and the SIPP 2023 file it reads, 3.73 GB | 17 December build; [Modal runbook](docs/us-modal-stage-runbook.md) |
| Local-area `materialize` | up to 44 GB while it runs | 18 December build, of the older code, the most free space its disk lost. The newer code writes different temporary files, and nobody has measured its disk use |
| Local-area `calibrate` and `package` | 15.8 GB and 13.7 GB | 19 December builds, the most free space the disk lost |
| Published national dataset | 0.8 GB for the current build, 2.6 GB for the newest full build (`populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z`) | [Hugging Face](https://huggingface.co/datasets/policyengine/populace-us), 24 December 2026 |
| Published local-area dataset | 9.8 GB for the current build, 13.7 GB for the newest | The same |

The free space that a disk loses counts every program on the machine, so those
figures are upper bounds. Route A also stops a stage once less than 20 GiB
stays free for three minutes.

## Working on the library and reading a published dataset

- **Tests.** CI runs every test on
  [GitHub's standard Linux runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners),
  which have 4 cores and 16 GB. While you develop, run the tests you changed,
  one by one.
- **Reading the national dataset.** Loading the current file
  (`populace-us-2024-spm-20260915`, 57,240 households) and reading one stored
  variable, employment income, held at most 3.6 GiB and took 84 seconds. The
  newest full build is three times larger on disk and should need more; nobody
  has measured it.
- **Calculating with it.** Calculating `household_net_income` for the whole file
  passed 20 GiB, where the measurement stopped it. A run left to finish took 15
  minutes and reached 92 GiB, most of it compressed or on disk, on a 32 GB Mac
  that was short of memory. Both used policyengine-us 2.2.1, the version that
  the file is certified with, on 24 December 2026. The engine copies the whole
  simulation for some tax credits. Newer versions haven't been measured.
- **The local-area dataset** is about twelve times larger on disk. Its memory
  hasn't been measured for this page.

UK builds aren't covered here: the [cost model](docs/stage-cost-model.md) has
their entries once a build has reported. A full-size UK household build that
makes more than one copy of each household checks the machine's memory when it
starts.

## Refreshing this page

The figures above are copied by hand, from the cost model and, for each step's
largest worker, from the telemetry of the runs named above. After a refresh of
the model, update in the same pull request:

- the runs, commits and dates;
- any step that moved above or below 12, 24, 28, 48 or 96 GiB;
- certification's comparison: read the two processes' memory and the largest
  comparison worker's from the newest certification of a dense build, which is
  certified by hand with `tools/certify_build.py` or on Modal, never from a
  sparse build's ("Runs to leave out" in the [cost
  model](docs/stage-cost-model.md#runs-to-leave-out)). In the comparison
  stage's telemetry, the largest process that the certifying process started
  is the scoring tool's own, not a worker (6,616,308,240 bytes on 16 December),
  so a comparison worker's figure comes from a measurement of a worker, as
  microcosm#1889's did. Update "Workers for the comparison" in the release
  build rule with this page, and the two measured figures in
  `POST_EXPORT_SCORING`
  (`packages/microcosm-build/src/microcosm/build/pool_planner.py`), which the
  planner plans 25% above them, adding 0.7 GiB for Linux to the worker's;
- the worker counts. `microcosm.build.pool_planner` works out certification's
  from the model. For target compilation and the input runs it also needs the
  main process's memory when each starts, which the run's telemetry holds
  (`parent_at_start` in `pool_records`). Target compilation starts no more
  workers than batches whose results fit in 1 GiB (`units_within_results`): 10
  today.

[Refreshing it](docs/stage-cost-model.md#refreshing-it) says how to refresh the
model.
