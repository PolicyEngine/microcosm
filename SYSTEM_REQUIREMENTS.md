# System requirements

What a machine needs to run Microcosm's US builds, to work on the library and
to read a published dataset.

The build figures come from real full-size builds, through the
[per-stage cost model](docs/stage-cost-model.md)
(`packages/microcosm-build/src/microcosm/build/stage_cost_model.json`). Each
figure is a step's newest reading, and the tables name the run, the commit and
the date. Nearly all were read on one Mac (Apple M5 Max, 18 cores, 128 GB).
Memory is counted in GiB (1,073,741,824 bytes), as the build prints it; a
"32 GB machine" has 32 GiB.

**In short:**

- **32 GB** is the smallest machine for the US national dataset, from its base
  to its certification.
- **128 GB** is needed for the US local-area dataset, by the readings of
  17 and 18 December 2026. Changes that lower its memory have merged since, and
  no full build has measured them yet.
- **16 GB** is enough to work on the library and to read the published national
  dataset's stored variables, but not to build a dataset ([What a 16 GB machine
  would take](#what-a-16-gb-machine-would-take)), nor to calculate net income
  for every household in it.

## Which US builds fit which machine

A build plans to use 75% of the machine's memory, its memory budget, and leaves
the rest to the system and other programs ([The memory
setting](#the-memory-setting) changes that share). A build fits a machine here
when each of its steps, run with one worker process, stays within that budget.

| Machine | Budget | Base | National release | Certification | Local-area staging | Local-area release |
|---|---|---|---|---|---|---|
| 16 GB | 12 GiB | No: 19 of 23 steps are recorded above it | No: 16 of 48 steps are above it | No: its comparison with a published build needs about 12.7 to 15.5 GiB | No | No |
| 32 GB | 24 GiB | Yes | Yes, with 1 worker for target compilation and 5 to 9 for the input runs | Yes, with 4 workers | No | No |
| 64 GB | 48 GiB | Yes | Yes, with 5 workers for target compilation and up to 13 for the input runs | Yes, with 10 workers | Yes | No: `materialize` needs 52.4 GiB |
| 128 GB | 96 GiB | Yes | Yes, with 13 workers for target compilation and up to 17 for the input runs | Yes, with 17 workers | Yes | Yes |

How the table counts:

- **Memory of a step.** The most that the build's own process and one worker
  process held at one moment (`one_worker_peak`). Runs from before that figure
  existed give the largest of each, added up, which is at most a little more.
  Runs that recorded neither give the whole process tree, which for those
  steps is one process.
- **Certification's comparison.** It runs two large processes, the certifying
  one and one that scores the published build, and the workers. Its range is an
  estimate: both processes at their peaks (11.8 GiB), or two minutes in
  (10.6 GiB), plus one worker of 2.1 to 3.7 GiB. These peaks may not coincide.
  With both processes loaded and few workers or none, the build held 7.8 to
  9.2 GiB, so with one worker it may need only 11 to 13 GiB. The build's plan
  doesn't count the second process.
- **Workers.** The counts are the pooled-stage planner's, which plans each
  measured figure 25% higher. It never starts more workers than the machine's
  cores less one, so the counts above need 10 cores at 32 GB, 14 at 64 GB and
  18 at 128 GB. Fewer cores or workers make a build slower, not smaller than
  the figures here.
- **Linux.** A Linux worker's memory is read as resident plus swapped memory
  and can be about 0.7 GiB higher (an estimate). No US build has run on a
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
| Certification | `comparison` | about 12.7 to 15.5 GiB (estimate) |
| | `reform_coverage_smoke` | 7.5 GiB |
| | `reform_validation` | 6.9 GiB |
| Local-area staging | `build_multispine` | 39.7 GiB |
| | `local_inputs` | 39.7 GiB |
| | `audit_inputs` | 33.5 GiB |
| Local-area release | `materialize` | 52.4 GiB |
| | `calibrate` | 17.8 GiB |
| | `finalize` | 9.5 GiB |

The model also gives the base's `household_location_assignment` 15.7 GiB. That
reading covers 30 seconds that began in the step before it. The step's own
process held at most 4.2 GiB, beside the 2.3 GiB of the build's main process.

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

## The memory setting

`MICROCOSM_MEMORY_BUDGET`, or a build command's option `--memory-budget`, sets
the memory that a build may plan to use: a share of the machine's memory, such
as `0.75`, or an amount, such as `28GiB`. The default is `0.75`: 24 GiB on a
32 GB machine and 12 GiB on a 16 GB one. The national build's driver reads it
from `tools/route_a/route_a.env`.

```bash
export MICROCOSM_MEMORY_BUDGET=28GiB
```

- **No step of the national dataset needs more than the default on a 32 GB
  machine.** The largest needs 18.9 GiB of the 24.
- **A larger budget starts more workers.** On a 32 GB machine, target
  compilation gets 1 worker in 24 GiB and 2 in 28 GiB, and certification 4 and
  5. The rest of the machine then has 4 GiB, so close other programs first.
- **The national build stops at the budget.** Its driver, Route A
  (`tools/route_a/supervise.py`), ends any stage whose processes together hold
  more than the budget.
- **The local-area commands don't stop at the budget.** They print it and record
  it. For staging it changes nothing else: two limits of its own, 30 GB each,
  refuse the join of the two surveys and the file write when their estimated
  memory is higher (`POPULACE_ACS_POOL_PEAK_LIMIT_BYTES` and
  `POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES`). For the release, the budget sets
  how many workers `materialize` starts and each worker's memory limit.

## What a 16 GB machine would take

A 16 GB machine's budget is 12 GiB. By the December 2026 builds, 42 of the 93
steps of the full-size US builds need more than that with one worker process.
Running fewer workers doesn't help them: in most, one process holds the memory.
The table groups the steps by what holds it.

| Steps | How many | Main process plus one worker | Changes needed | Run time with one worker |
|---|---|---|---|---|
| Base: reading the surveys | 2 | 15.4 to 18.9 GiB | Not known, at least 2 | The same: no workers |
| Base: steps that share one process | 17 | 12.1 to 15.7 GiB | 2 | The same: no workers |
| National release: copies of the person table | 13 | 12.9 to 18.9 GiB | 2 | 6 to 8 minutes for each of the three that use workers, against about 2 |
| National release: checking the written file | 2 | 14.9 to 15.2 GiB | 1 | The same: no workers |
| National release: `target_compilation` | 1 | 18.3 GiB | 2 more | About 72 minutes, against 18 |
| Certification: `comparison` | 1 | About 12.7 to 15.5 GiB (estimate) | 1 | About 37 hours, against 5. With the scoring before it, about 56 against 8 |
| Local-area staging: the joined surveys | 4 | 28.3 to 39.7 GiB (older) | At least 3 | About 2 hours, against 25 minutes |
| Local-area release: `materialize` | 1 | 52.4 GiB (older) | 0 to 2 | About 10 hours, against 6 |
| Local-area release: `calibrate` | 1 | 17.8 GiB (older) | 2 | The same: no workers |

That is at least 10 changes for the national dataset (base, release and
certification) and at least 5 more for the local-area one.

- **The changes** come from reading the code and from small measurements of
  parts of it, on 24 December 2026. None has been tried in a build.
- **The run times** are estimates: each step's CPU time in its December build,
  on the 18-core Mac, as if one process did it all.
- **"Older"** marks a reading from before the December changes that lower the
  local-area builds' memory.
- **Peaks from different moments.** The figures add the main process's peak to
  a worker's, so a step whose peaks don't coincide needs less.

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
  `household_location_assignment`, needs no change: its reading includes the
  end of the step before it.
- **National release: copies of the person table** (`non_sch_d_cgd_repair`,
  `retirement_contribution_inputs`, `immigration_inputs`, `take_up_inputs`,
  `hours_worked_inputs`, `snap_take_up_inputs`, `relationship_inputs`,
  `spm_independence_role`, `scf_wealth_inputs`, `source_inputs`,
  `medicaid_take_up`, `other_health_insurance_inputs` and `ecps_parity_gate`, a
  check of the input columns against a reference dataset).
  The person table has about 885,000 rows and takes about 2 GiB. Most of these
  steps copy all of it two or three times to use a few columns, and the process
  keeps part of that memory for the steps after them. The changes: stop the
  whole-table copies in `source_runtime.py` (`read_table`, `run_source_stage`),
  and give each step only the columns that it reads and writes.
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
- **Certification: `comparison`.** One process scores the published dataset
  while the certifying process still holds the whole new one, which it read for
  a few columns (`population_structure_holdout_from_h5` in
  `us_runtime/population_structure_holdout.py`). The change: read that file in
  parts and keep only those columns.

### Local-area dataset

- **Staging** (`build_multispine`, `local_inputs`, `audit_inputs`, `export`).
  The base dataset and the American Community Survey are joined into tables
  that stay in memory until the file is written (`_combined_tables` in
  `us_runtime/base_pool.py`). Changes since the reading should bring this to 21
  to 27 GiB (an estimate). For 12 GiB, each column would go to the file as it
  is joined, the later steps would read only their columns back, and the survey
  would be loaded in parts.
- **Release: `materialize`.** It held every column of the staging file. It no
  longer does, and may need only about 13 GiB (a rough estimate); the next
  build will show. What is left is to build the target matrix without a second
  copy (`tools/us_acs_local_cd_surface.py`) and to stop keeping every row's
  text columns (`us_runtime/h5_io.py`).
- **Release: `calibrate`.** It writes the calibrated file while it still holds
  the solver's data (`do_calibrate` in `tools/build_us_acs_local_release.py`).
  It would release that data first, and write every table one column at a time,
  as it does the person table.

## Disk

| What | Size | Where the figure comes from |
|---|---|---|
| Python environment, without a country engine | 0.9 GB | `uv sync --all-packages`, 24 December 2026 |
| The same with policyengine-us | 1.2 GB | `uv sync --all-packages --extra us`, 24 December 2026 |
| Base build | about 50 GB: 44 GB of checkpoints, a 2.35 GB dataset and about 2.4 GB of inputs | [Modal runbook](docs/us-modal-stage-runbook.md), and the 16 December build, whose disk lost 48 GB of free space |
| National release | 3.8 GB, and 45 GiB free to start | 16 December build; Route A's admission check |
| Certification | 4.0 GB, and 45 GiB free to start | 16 December certification; Route A's admission check |
| Local-area staging | a file of about 10.7 GB, and the SIPP 2023 file it reads, 3.73 GB | [Modal runbook](docs/us-modal-stage-runbook.md) |
| Local-area `materialize` | up to 44 GB while it runs | 18 December build, the most free space its disk lost |
| Local-area `calibrate` and `package` | 15.8 GB and 13.7 GB | 19 December builds, the most free space the disk lost |
| Published national dataset | 0.8 GB | [Hugging Face](https://huggingface.co/datasets/policyengine/populace-us), 24 December 2026 |
| Published local-area dataset | 9.8 GB for the current build, 13.7 GB for the newest | The same |

The free space that a disk loses counts every program on the machine, so those
figures are upper bounds. Route A also stops a stage once less than 20 GiB
stays free for three minutes.

## Working on the library and reading a published dataset

A 16 GB machine is enough to work on the library and to read the file's stored
variables, but not to calculate net income for every household in it.

- **Tests.** CI runs every test on
  [GitHub's standard Linux runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners),
  which have 4 cores and 16 GB. While you develop, run the tests you changed,
  one by one.
- **Reading the national dataset.** Loading the current file
  (`populace-us-2024-spm-20260915`, 57,240 households) and reading one stored
  variable, employment income, held at most 3.6 GiB and took 84 seconds.
- **Calculating with it.** Calculating `household_net_income` for the whole file
  passed 20 GiB, where the measurement stopped it. A run left to finish took 15
  minutes and reached 92 GiB, most of it compressed or on disk, on a 32 GB Mac
  that was short of memory. Both used policyengine-us 2.2.1, the version that
  the file is certified with, on 24 December 2026. The engine copies the whole
  simulation for some tax credits. Newer versions haven't been measured.
- **The local-area dataset** is about twelve times larger on disk. Its memory
  hasn't been measured for this page.

UK builds aren't covered here: the [cost model](docs/stage-cost-model.md) has
their entries once a build has reported, and a full-size UK household build
compares the machine's memory with what it needs when it starts.

## Refreshing this page

The figures above are copied by hand from the cost model. When a refresh of the
model moves a step above or below 12, 24 or 28 GiB, update the tables here in
the same pull request ([Refreshing it](docs/stage-cost-model.md#refreshing-it)).
