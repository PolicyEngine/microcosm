# National build runbook: the US and the UK

This runbook takes a US or UK national build from a checkout of `main` to a
build that policyengine.py can serve. Any team member or agent session with
the credentials below can follow it. The same three steps apply to both
countries:

| Step | What it does | Command | Owner |
| --- | --- | --- | --- |
| 1. The build and its checks | Builds the dataset, then certifies it: runs every data check and writes the certification record and the release directory | the country's builder, then `tools/certify_build.py <build folder>` | Microcosm |
| 2. Upload and promotion | Checks the release directory against the release contract, runs a basic simulation, hands the build to the emitter, and later makes it the release's current build | `microcosm-publish-release-build`, and `microcosm-promote-release-build` | Microcosm and the emitter |
| 3. .py's certification | Pins a published build in policyengine.py's bundle | policyengine.py's `scripts/bundle.py certify-build`, from a policyengine.py checkout | policyengine.py |

Step 1 runs every data check. For a build it certified, step 2 checks only
that the files are complete and unchanged and that the build loads and
simulates; it repeats no data check. Step 3 checks compatibility with
policyengine.py only.
[The release contract](release-contract.md) states what each step enforces
and which function does it; this runbook says how to run each step.

Nothing in step 1 publishes anything. Each command in step 2 publishes only
when you run it, and step 3 is a pull request in another repository.

- [Before you start](#before-you-start)
- [Step 1: the build and its checks](#step-1-the-build-and-its-checks)
  - [Building a UK national build](#building-a-uk-national-build)
  - [Building a US national build](#building-a-us-national-build)
  - [Certifying the build (both countries)](#certifying-the-build-both-countries)
  - [How the check reports are tied to the build](#how-the-check-reports-are-tied-to-the-build)
- [Step 2: upload and promotion](#step-2-upload-and-promotion)
- [Step 3: .py's certification](#step-3-pys-certification)
- [UK local-area builds](#uk-local-area-builds)
  - [The whole build: `local`](#the-whole-build-local)
- [Builds made before `tools/certify_build.py`](#builds-made-before-toolscertify_buildpy)

## Before you start

| Need | US | UK | Checked by |
| --- | --- | --- | --- |
| A checkout of `main` | at the commit you build, locked at the policyengine-us you want | at the commit you build, locked at the policyengine-uk you want (a "Lock policyengine-uk X" pull request merged to main) | the builder refuses a commit that `origin/main` does not contain |
| Environment | `uv sync --all-packages --locked` with CPython 3.14 (`UV_SYNC_PYTHON=3.14`: the lock's torch wheels stop at cp314) | `uv sync --all-packages --locked --extra uk` | the builder's preflight |
| `HF_TOKEN` | write access to `policyengine/populace-us` (upload), and `policyengine/populace-us-staging` when the build uploads its progress | write access to `policyengine/populace-uk-private` and `policyengine/populace-uk-staging`, and read access to the input repositories ([UK inputs](#uk-inputs)) | the UK preflight starts the emitter to check write access; upload checks it again |
| `microcosm-emitter` | at or above the version `minimum_emitter_version.json` names (`uv tool install microcosm-emitter`), on `PATH` or named by `MICROCOSM_EMITTER_COMMAND` | the same | the builder's preflight, and upload |
| Licensed inputs | the PUF and its derived files stay on the build machine | cover under the UK Data Service licences for the FRS, SPI, WAS, LCFS, NTS, ETB and APS | access to the input repositories |
| Host | see [the US host](#us-host) | about 60 GB of free disk, AC power, a quiet host | the builder's preflight |

`HF_TOKEN` is the only credential any step needs. No step signs anything.
On a shared build machine, read it from that machine's secret store; the US
builder reads it through the executable `AGENT_SECRET` names.

Build outputs derive from licensed data, so they stay outside every
repository: the UK builder writes to `~/microcosm-uk-work`, and the US
builder to the `RUN_ROOT` its settings name.

## Step 1: the build and its checks

Each country has its own builder, because the two populations are built from
different sources. Both builders end with the same kind of folder:

| Path in the build folder | Contents |
| --- | --- |
| `build_record.json` | the build record: what was built, from what, at which commit, and the build's own check results |
| `artifacts/` | the national dataset (H5), and the calibration weights the release directory lists |
| `build/` | every other file the build writes (diagnostics and check reports), and certification's outputs |
| `releases/<release>/` | the release directory certification writes, which step 2 uploads |

Then one command certifies either country's build
([Certifying the build](#certifying-the-build-both-countries)).

### Building a UK national build

```bash
cd <clean checkout of main>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
uv run --no-sync python tools/run_uk_cut.py all --label sat24        # build, certify, verify, stage and upload
# --checks promotion=skip uploads the build without making it current (step 2)
```

`tools/run_uk_cut.py all` runs these steps in order:

1. `fetch`: install and verify the inputs ([UK inputs](#uk-inputs)).
2. `preflight`: check the checkout, the environment, the registers' expiry
   dates, the host and the emitter's write access, with nothing built.
3. `reference`: choose the build this build is compared with
   ([The comparison build](#the-comparison-build)).
4. The spine: one geographic copy of each household, built as a release
   candidate on the three conditioned area supports.
5. A dry run of the national calibration, then the national calibration.
6. A new score against the comparison build, only when the build's
   comparison is missing or names another candidate or comparison build.
7. The reform validation (`tools/validate_uk_reforms.py`): HMRC's tax ready
   reckoner changes listed in
   `packages/microcosm-build/src/microcosm/build/uk/hmrc_ready_reckoner_reforms.json`,
   each simulated on the candidate in the pinned policyengine-uk and written
   to `build/reform_validation.json` beside HMRC's figures for 2026-27. It
   runs again only when that file is missing, incomplete, or scored on
   another candidate or for another release. It loads the national file once
   into one current-law simulation, and scores each reform in turn on a copy
   of that simulation with the reform applied, so while a reform is scored
   the step holds three copies of the file's arrays, one more than scoring.
8. `certify`: `tools/certify_build.py` on the build folder
   ([Certifying the build](#certifying-the-build-both-countries)), which
   certifies the build and then assembles the release directory.
9. The stage-1 comparison: a diagnostic, written to
   `diagnostics/stage1_comparison.json`, that compares the new file's
   weighted totals with the comparison build's
   (`tools/measure_uk_weighted_integrity_baselines.py`; `--previous-h5`
   names another file). It refuses nothing.
10. `verify`: `microcosm-verify-release-build` on the release folder, with
    the run's part files of check results, which writes the build's
    verification report; a report that fails is an outcome of the run, not a
    failed step. `state.json` records what the step gave verification: the
    checks modes, each part file's SHA-256 and the report's. A resumed run
    verifies the folder again when any of them changed, as when it is
    resumed with other `--checks`, and stops instead when the build is
    already uploaded; a verification that wrote no new report stops the run.
11. `stage`: the verified folder staged as one bundle
    (`microcosm-stage-release-build`); `--no-staging` skips it.
12. `upload`: `microcosm-publish-release-build` (step 2), only when the
    report's build group passed and the report names a release candidate.
    It makes the build the release's current build when the report allows.
    `--publish` is refused: every run that verifies a passing build uploads
    it (tracker task 3.1 · 6).

Before any step, the run checks that `HF_TOKEN` can write the UK release
and staging repositories, and stops with a message naming each repository
and what is missing when it cannot.

The national calibration refuses to start until the reviewed exclusion of
`household.atomic_area_basis` in the register of degenerate surfaces applies
to the national release and is in force on the build's review date
(microcosm#931). Certification reads the register again on the day it runs.

Every step first checks whether its outputs already exist and verify, and
skips itself if they do. When a run stops, fix the cause and run the same
command again. Nothing is overwritten:

- An unfinished spine attempt is left for you to inspect. The builder
  deletes a spine's side files when it starts, including the report of an
  attempt its checks stopped, so a retry needs `--retry-spine`, which moves
  the whole attempt to `spine.failed-<time>` first.
- An unfinished national calibration (`artifacts/`, `build/` and
  `build_record.json`) is moved aside, into `national.failed-<time>/`, only
  with `--retry-national`.
- A score, a reform validation, a certification or a stage-1 comparison that
  is redone keeps the earlier file as `<name>.superseded-<time>`.
- An existing release directory is never assembled again. If
  `--re-resolve-reference` changes the comparison build, or the reform
  validation is redone, after the release directory was assembled, the
  certify step stops: move the release directory, `assemble_summary.json`
  and the calibration weights aside, then run again.
  `tools/certify_build.py` also refuses calibration weights left in
  `artifacts/` before it certifies anything.
- The certify step certifies and assembles in one command. If the assembly
  refuses a build that certification passed, the next run repeats the whole
  certification, which adds another certification row to the Logbook (the record of one
  row for each build attempt that ends) and
  keeps the earlier record as `<name>.superseded-<time>`.

Other subcommands:

- `status --label L`: where each step stands.
- `fetch`: install and verify the inputs only. Like `all`, it takes the national
  recipe's FRS year alone (2024-25); `dense-spine` fetches its own three years,
  and `--only` fetches any input it names (microcosm#1765).
- `preflight --label L`: every check, with nothing built.
- `inputs`: the resolved pins.

What it writes, under `~/microcosm-uk-work`:

| Path | Contents |
| --- | --- |
| `inputs/` | the shared, verified inputs |
| `cuts/<label>-<sha9>/` | the build folder, named after the label and the checkout's commit |
| `cuts/<label>-<sha9>/reference/` | the comparison build: its dataset, its record (`reference.json`) and the evidence the checks read from it |
| `cuts/<label>-<sha9>/spine/` | the spine |
| `cuts/<label>-<sha9>/build_record.json`, `artifacts/`, `build/`, `releases/microcosm-uk-2024-25-national/` | the build folder's common layout (above) |
| `cuts/<label>-<sha9>/logs/` | one log per step |
| `cuts/<label>-<sha9>/cut_receipt.json` | commit, engine, input pins, step timings and build |

If the machine runs a disk cleaner, keep it away from the work directory for
the length of a run. On a host booked through a reservation tool, pass
`--reservation-tool <path> --reservation-caller <name>`: the preflight then
asks `<tool> allowed <name>` before anything is built, and fails if the tool
is missing. Without them no reservation is checked.

The builder never makes a build current, never uploads a graph to the public
Orrery, the site that shows a build's computation graph (the build's staged bundle submits the graph's inputs to the
collector, which keeps a licensed build's graph private; see
[orrery-publication.md](orrery-publication.md)), and never opens a pull
request in policyengine.py. It builds only from `main`: it refuses a commit
that is not on `origin/main`, unless you pass
`--allow-off-main "<who agreed and why>"` for a pushed commit.

#### Running the UK build on Modal

`tools/modal_uk_cut.py` runs the same command in a Modal container, for when
the build Mac is busy, short of disk or asleep. `--build national` runs this
build, `run_uk_cut.py all`; `--build local` runs the local-area build
([The UK local-area build on Modal](#the-uk-local-area-build-on-modal)). The
option has no default, so nobody starts the wrong one. The container:

- clones a pushed commit on `main`;
- syncs that commit's own lock with the `uk` extra;
- runs the `microcosm-emitter` its image installs, at or above the version
  `minimum_emitter_version.json` names in the checkout you launch from. The
  build checks the minimum of the commit it clones, so the plan refuses a
  commit whose minimum is higher: launch from a checkout at or after that
  commit. Before it downloads anything, the image drops the eMudhra
  certificate authorities that certifi and Debian distrust (an upgraded CA
  store, a hash-pinned pip, uv 0.13.4 and a certifi floor), as the US image
  does;
- keeps the work directory on the Modal volume `microcosm-uk-cuts`, so a
  rerun resumes: the verified inputs in `inputs/`, the survey archives they
  were taken from in the download cache `cache/`, and every step's outputs in
  the build folder.

All of PolicyEngine is licensed to use the UK survey files, and only
PolicyEngine can sign in to PolicyEngine's Modal workspace, so the build may
run in any of the workspace's environments and needs no restricted one
(Anthony Volk, 2026-12-27). Our terms for these files cover Modal (Anthony
Volk, 2026-12-24).

Without `--env`, `modal run` uses the environment your `modal` command is set
to. Each environment has its own `microcosm-uk-cuts` volume, so launch a build
again in the environment you first launched it in: in another one it would
start from the beginning. If you launch with `--env <name>`, add the same
`--env <name>` to every later launch of that build, right after `modal run`
(Modal refuses it after the file name), and to every `modal volume` command
below.

Three things move to Modal with a run:

- `HF_TOKEN`, as an ephemeral secret attached to that run only. No named
  secret keeps it.
- The licensed inputs, the archives they come from, and every output, on the
  volume.
- The app and its image, built from the pushed commit.

**Time and price.** The national build's container has 8 cores and no more,
96 GiB of memory
and up to 24 hours, on a machine Modal does not interrupt, which Modal bills at
three times its usual price: $3.43 an hour at its list prices, and at most $82
for one launch. Memory above 96 GiB is billed as it is used, at about $0.024 a
GiB an hour. The plan prints these figures. A UK national build took about 3
hours on a 32 GB Mac (2.5 without its score and certification, 19 December
2026), and Modal took 2.2 to 3.9 times a Mac's time on US stages, so expect
about 6.6 to 11.7 hours, about $23 to $40. No UK build has run on Modal yet.

Before the build starts, the container checks that a file on the volume can be
locked, a folder there renamed, a file there replaced by renaming another over
it, and an HDF5 file there written and read back, as the build does there. If
one fails, or the check does not end within 10 minutes, it builds nothing, and
exits 74.

Planning contacts no Modal service and sends nothing. `modal run` creates the
app before its entry point can refuse, so the token is attached only when
`MICROCOSM_UK_CUT_MODAL_RUN=1` is set:

```bash
python tools/modal_uk_cut.py --build national --commit <sha on main> --label sat24   # plan, sends nothing
MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --build national --commit <sha> --label sat24 --run  # paid
```

`--retry-spine`, `--retry-national`, `--re-resolve-reference` and `--checks`
go on to the build, as on a Mac. `--checks` takes its modes in one value, as
in `--checks 'build=enforce promotion=report'`, on the launch and on the plan,
which prints them in the launch. Before anything starts, the launch refuses
`--publish`, since the build uploads every finished build itself, and the
local-area build's options (`--retry-local-build`, `--gate-review-date`). The
container also passes `--require-collector-record`:
the emitter's queue of events the collector hasn't accepted yet goes with the
container, so a build that became current before the collector accepted its
record ends the run with exit 2. The message names the command that sends
the record again from a person's machine.

**When the build reaches its time limit.** The build gets 23.5 of the
container's 24 hours. Then the container sends SIGTERM to the build's process
group, gives its steps up to a minute to record their end, and sends SIGKILL
to what is left. It prints in its own log (`modal app logs <app ID>`) the
launch that goes on, saves the volume, and exits 75. The telemetry emitter
runs in a session of its own and ends by itself once the build has. The launch
it prints keeps the `--checks` this launch was given, then has the option the
step left unfinished needs (`--retry-spine`, `--retry-national` or
`--re-resolve-reference`), or none for a step that starts again by itself. A step an earlier launch left marked running counts
only when this launch was given its option and did not run the step: then that
option is passed on. A stop while the certify step assembles the release
prints first what it had assembled: the release folder
`releases/microcosm-uk-2024-25-national` and the calibration weights in
`artifacts/`, as they exist, each as a path on the volume. Certification
refuses to write over them. The volume is a version 1 volume, on which `modal
volume cp -r` fails, so copy each to a new folder on the Mac, and delete it
from the volume only once the copy has succeeded, with the commands below.
Then launch as printed, with the same `--env <name>` if you gave one.

```bash
mkdir <local folder>
modal volume get microcosm-uk-cuts <printed path> <local folder> \
  && modal volume rm -r microcosm-uk-cuts <printed path>
```

**At the end.** The volume keeps the inputs, the archives in
`cache/` and the build until someone deletes them. Once the build is
certified, verified, staged and, when its report's build group passed,
uploaded:

1. Copy back what upload reads, the release folder and `artifacts/`, and the
   build's record: `build/`, with the checks' results and the certification
   record, `diagnostics/`, with the stage-1 comparison, `logs/`, `state.json`,
   `build_record.json`, `assemble_summary.json` and `cut_receipt.json`. The
   rest of the build folder stays behind: the comparison build in
   `reference/`, the spine with its checkpoints (about 13 GB), and the
   attempts set aside. `modal volume get` names each file after the path
   below the build folder, and writes into the destination only when it is a
   folder that exists; it refuses to write over a file already there, and
   says so for an item the build did not write:

   ```bash
   build=cuts/<label>-<sha9>
   mkdir -p ~/microcosm-uk-work/$build
   for item in releases artifacts build diagnostics logs state.json build_record.json assemble_summary.json cut_receipt.json; do
     modal volume get microcosm-uk-cuts $build/$item ~/microcosm-uk-work/$build
   done
   ```

2. Check the copies: compare the SHA-256 of each file that the release
   folder's `release_manifest.json` lists (`shasum -a 256`) with the one it
   records, then run the upload preflight on the copy (step 2).
3. Only then delete the build folder from the volume:
   `modal volume rm -r microcosm-uk-cuts cuts/<label>-<sha9>`.
   Each launch at another commit or with another label made a build folder of
   its own beside it, with its own spine and comparison build: list them with
   `modal volume ls microcosm-uk-cuts cuts`, and delete each one no longer
   needed the same way. The verified inputs in `inputs/` and the survey
   archives in `cache/` can stay there for the next build.

Read a run's receipt:

```bash
modal volume get microcosm-uk-cuts cuts/<label>-<sha9>/cut_receipt.json -
```

#### UK inputs

`tools/uk_cut_inputs.json` says where each input lives. Every expected digest
is read at run time from the pins the build already checks:
`uk/source_stages.json`, `uk/frs_release.json`, `uk/chronicle_feed.json`,
`uk/checks.json` and the register of conditioned atomic-area supports in
`uk/spec/sources.yaml`. A file is installed only if it is byte-identical to
what the build accepts, and nothing unverified is ever left at an input's
path.

**Who can read them.** `policyengine/microcosm-uk-build-inputs`,
`policyengine/populace-uk-private` and `policyengine/populace-uk-staging` are
private. `policyengine/policyengine-uk-data-private`, which holds the UK Data
Service archives, is a gated model repository: anyone can see its file list,
and its files download only after an access request is approved. That
approval is what admits a builder to the licensed inputs.

| Input | Hosted at | Pinned by |
| --- | --- | --- |
| FRS 2024-25 (14 tabs) | `policyengine/policyengine-uk-data-private` `frs_2024_25.zip` (gated) | each member's digest |
| SPI 2023-24, WAS round 8, ETB 1977-2024 | the same repository's `spi_2023_24.zip`, `was_2006_22.zip`, `etb_1977_24.zip` | each member's digest |
| HMRC personal incomes ODS | the gov.uk address in `source_stages.json` | its digest |
| Chronicle UK consumer artifact (about 8 GB) | `policyengine/microcosm-uk-build-inputs` `chronicle-uk/<the feed's source commit>/` | both digests in `chronicle_feed.json`; each new pin needs its artifact hosted ([Rebuilding the Chronicle artifact](#rebuilding-the-chronicle-artifact)) |
| NTS 2002-2024 (6 tabs) | `policyengine-uk-data-private` `nts_2002_24.zip` | revision and archive digest in `tools/uk_cut_inputs.json` |
| LCFS 2024-25 (2 tabs) | `policyengine-uk-data-private` `lcfs_2024_25.zip`, a repack of the extracted files | the same |
| APS April 2024 to March 2025 (1 tab) | `policyengine-uk-data-private` `aps_2024_25.zip`, a repack of the extracted files | the same |
| Conditioned atomic-area supports (3 files, microcosm#931) | `policyengine/microcosm-uk-build-inputs` `atomic-area-supports/<the SHA-256 of their pins as canonical JSON>/` | the conditioned register in `sources.yaml`, which the spine holds `--atomic-support-ew`, `--atomic-support-scotland` and `--atomic-support-ni` to. `tools/build_uk_conditioned_area_supports.py` writes them from public statistics only; each new pin needs its set hosted at the path `run_uk_cut.py inputs` prints |

The builder finds each tab by name inside its archive and checks it against
its pin, so the folder layout inside an archive does not matter. A tab that
differs from its pin is refused by name: it is a different edition from the
one the build was reviewed against, and a new upload needs its revision and
archive digest pinned in `tools/uk_cut_inputs.json`. To check the archives a
licence holder uploaded, without building anything:

```bash
uv run --no-sync python tools/run_uk_cut.py fetch --only nts_2002_2024 --only lcfs_2024_25 --only aps_2024_25
```

#### Rebuilding the Chronicle artifact

The UK feed is built from the public Chronicle repository. It reads its
committed source files plus two DESNZ workbooks, which it fetches from the
publisher by pinned SHA-256 (`LEDGER_SOURCE_ARTIFACT_FETCH=1`). The bundle
needs tens of gigabytes of memory, so it runs on Modal:

```bash
python tools/modal_rebuild_uk_chronicle_artifact.py                          # plan, sends nothing
HF_TOKEN=… MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD=1 \
  modal run --detach tools/modal_rebuild_uk_chronicle_artifact.py --build --upload   # rebuild and host
```

The artifact is uploaded under `chronicle-uk/<commit>/` only when both of its
digests match `chronicle_feed.json`. Otherwise only the receipt and the
bundle reports go to `diagnostic/`, so the difference can be traced. The
token, which can write to the private repositories, is attached only with
`MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD=1`, as an ephemeral secret for that run.
A rebuild without `--upload` sends no credential.

#### The comparison build

A UK build is checked and certified against the current build of its
release, as `releases.json` in `policyengine/populace-uk-private` names it
(microcosm#1095). The `reference` step resolves that build once per build. It
refuses a build that is withdrawn, whose `release_certification.json` does
not certify it, or that certifies another release or names another file. It
reads the certification by those fields only and ignores any signature
fields, so builds published while certifications carried a signature remain
usable for comparison. It downloads the dataset, checks its SHA-256 and
writes four files to `cuts/<label>-<sha9>/reference/`:

- the dataset;
- `reference.json`, the record every later step reads, so a promotion while
  the build runs does not change what it is compared with;
- `input_mass_reference.json`, the comparison build's input totals and the
  households that carry them, at its own solved weights, for the input-mass
  check;
- `reference_surface.json`, the columns it exports and the loader inputs it
  carries, names and flags only, for the export-surface and input-coverage
  checks.

The totals are aggregates of licensed data and stay in the work directory
like the dataset. The candidate's score against the comparison build
(`score_vs_reference.json`) is a report with no verdict; the certification
record names it.

To see what a build would be compared with now, without downloading
anything:

```bash
uv run --no-sync python tools/resolve_uk_reference.py --release microcosm-uk-2024-25-national --check
```

`--re-resolve-reference` sets a build's comparison build aside (as
`reference.superseded-<time>`) and resolves the current build again; the
score and certification then run again against it. The step refuses to
compare a build with itself, which becomes the current build once promoted.
A comparison build withdrawn after the fetch stops the certify and publish
steps, even once the build is certified, and `status` says so; the build
keeps its record until `--re-resolve-reference` replaces it, which certifies
the build again.

A build can be compared with any listed build of its release instead of the
current one: name it with `--reference-build <build>` here or `--build` on
`tools/resolve_uk_reference.py`. A release with no current build (a new
release, or one whose only current build was withdrawn, `current: null`)
refuses at the `reference` step unless a build is named. A named build passes
the same checks as the current one and is refused if withdrawn; the record
and the certification mark it `pinned`. A build already compared with another build
keeps it unless `--re-resolve-reference` is given too. The release names and
the registry year are constants in the code, so the next FRS year needs a
code change.

Each comparison is with the build before, so the certification also records
the change since a fixed baseline:

- each input column's total as a ratio of the baseline's;
- each column that has left that chain of ratios, with why and its last
  ratio;
- the inputs the baseline carried;
- which of those this build no longer carries.

The chain starts at the build the national release was first compared with
(eeb6093e). Each build continues its comparison build's record, multiplying
in the ratios its own input-mass check measures, so no baseline dataset is
ever loaded. A column leaves the chain when it is absent on one side, when
the comparison build's total is zero, or when one or two source households
carry it on a side (its figures are withheld). It stays listed in every later
certification with the reason and its last ratio. A national chain that
starts at any build but eeb6093e has restarted, and the certification records
`restarted_from`. The record carries no verdict.

### Building a US national build

The US national build runs through `tools/route_a/route_a.sh`, one command
for each step. [tools/route_a/README.md](../tools/route_a/README.md)
describes every stage, setting and record; this section is the order to run
them in.

Every US national build makes two release builds on one base. The dense
build keeps every household and is the run's household file. The sparse
build, of `SPARSE_HOUSEHOLDS` households, is made after it on the same base
and compiled targets by the release tool's L0 and refit arm, and is the
build the run probes, certifies, verifies, stages, uploads and hands over.
To make another sparse build from a finished run, set another
`SPARSE_HOUSEHOLDS` in `route_a.env` and run step 4 again on the same
`RUN_ROOT`: the dense build stays, and only the sparse stages and the stages
after them (certification through the upload) run again. Set it in
`route_a.env`, not in one command's environment, since a resumed run and the
probe read it again. The separate script
that made a sparse build from a finished run in a `RUN_ROOT` of its own
(microcosm#1928) is retired, and its `SPARSE_CUT_*` settings are refused. See
"The sparse national build" in
[tools/route_a/README.md](../tools/route_a/README.md).

#### US host

| Need | Value | Set in |
| --- | --- | --- |
| OS | Linux or macOS | the driver uses GNU or BSD `stat` and `df -P` |
| Tools | bash, git, openssl, pgrep, uv, CPython 3.14 | `UV_SYNC_PYTHON=3.14` |
| Memory | every stage is stopped when its processes' memory footprint passes the memory budget, `MICROCOSM_MEMORY_BUDGET` (75% of memory by default: 96 GiB on the 128 GiB build Mac). Only a stage that runs a pooled stage waits for free memory first: certification and the probe, for the post-export pool's main process and one worker as the pool planner plans them (9.4 GiB at 2,000-household batches: 5.4 GiB and 4.0 GiB, each measured plus 25%) | `tools/route_a/supervise.py`, `tools/route_a/stage_memory.py` |
| Base stage | 6-hour wall-clock cap | `route_a.sh` base configuration |
| Build stages, dense and sparse | each 45 GiB of free disk to start; 96-hour wall-clock cap | `route_a.sh` release and sparse release configurations |
| Dry runs of the builds' checks | about 35 minutes each | `route_a.sh` dry-run configurations |
| Probe | about 21 GiB at peak and 10 hours | `route_a.sh` probe configuration |
| Certification | 45 GiB of free disk to start; `CERTIFY_WALL_SECONDS` sets its wall-clock cap | `route_a.sh` certify configuration |
| Disk | about 50 GiB for the base, plus the build's checkpoints | |

Keep the run alive after logout: launchd on macOS, or tmux or a systemd user
unit on Linux ([tools/route_a/README.md](../tools/route_a/README.md),
"Running on Linux").

#### US inputs and settings

Copy `tools/route_a/route_a.env.example` to `tools/route_a/route_a.env` (not
tracked), set the machine paths and inputs, and set `COMMIT` to the full SHA
of the `main` commit to build, so `main` moving on cannot change what is
built. The example file names every setting and its default; the build
commit pins every input's digest (the ASEC pool and person archives, the
Chronicle feed, the block ladder, the district crosswalk and the SCF summary
extract), and `--resolve` refuses a file whose digest is not the commit's pin.
The export input-mass check's reference is no setting: the run resolves the
national line's current build from the Hub's `releases.json` at its start,
with `tools/resolve_us_reference.py`, and keeps it in `$RUN_ROOT/reference`
for every rerun (microcosm#2088). Set `REFERENCE_BUILD` only to compare with
another listed build.

- Build the Chronicle feed once, at the Chronicle commit
  `us/chronicle_feed.json` names, with
  `tools/build_us_chronicle_feed.py --skip-artifact`, then set `FEED`,
  `FEED_SHA` and `FEED_BYTES`.
- Fetch the SCF summary extract once, from the build worktree at `COMMIT`,
  and set `SCF` to the path it prints. It caches the member in
  `~/.cache/microcosm/scf/<its SHA-256>/`, which must not be a symbolic link:

  ```bash
  .venv/bin/python -c "from microcosm.build.us_runtime.scf_wealth import fetch_scf_2022_summary_extract as f; print(f())"
  ```

- Set `SPARSE_HOUSEHOLDS` to the sparse build's household count, which the
  release's owner chooses, and `SPARSE_MAX_WEIGHT_RATIO` and
  `SPARSE_TARGET_LOSS_MULTIPLIERS` when the owner gives them. Without
  `SPARSE_HOUSEHOLDS`, `--resolve` and a build stop before any stage.
- Set `MICROCOSM_TELEMETRY_REQUIRED=1`: it makes `--resolve` stop on a missing
  or old emitter before any stage. Without it nothing finds that problem
  until the upload itself, days later: the upload preflight starts no
  emitter.
- `ROUTE_A_STAGING` defaults to 1: the build and its certification upload
  their progress and diagnostics to `policyengine/populace-us-staging`, so
  the token `AGENT_SECRET` prints must be able to write it, or certification
  refuses the build for undelivered progress uploads (unless given
  `--allow-missing-staging`). `ROUTE_A_STAGING=0` turns this off. The logs
  are never uploaded, and neither are the files of the base, the
  preflights, the dry run or the probe.

Run every command from the checkout at `COMMIT`. The driver runs from the
checkout it is started in, and step 1 logs a `BLOCKER` for a driver that
differs from the build commit's `tools/route_a/`, or a commit `origin/main`
does not contain; the build then refuses to start.

```bash
git fetch origin && git checkout --detach <the COMMIT SHA>
```

#### US build steps

1. **Resolve** (minutes): `bash tools/route_a/route_a.sh --resolve`. Success:
   `resolve.log` has no `BLOCKER` line, and `inputs.resolved.json` shows every
   input `ok`.
2. **The quick check, then stop** (about 2 hours):
   `STOP_BEFORE_RELEASE=1 bash tools/route_a/route_a.sh`. It runs the base,
   the base preflight, then a dry run of the build's checks on that base
   (`tools/dry_run_us_release_gates.py`), and stops with `release.STOPPED`
   before the build. The base's checks are the ones `us/checks.json`
   declares for its `base` part: a check that blocks stops the base before
   it writes, and their results are in `base-out/check_results.json`. The
   dry run grades every data-dependent
   register at base weights: exit 0 (clean) or 2 (at risk only) passes, and
   exit 1, a certain failure, stops the run with `ROUTE_A_FAILED`. The
   build's checks before the solve are the ones `us/checks.json` declares for
   its `national` part up to the stage `national.ecps_parity`: the dry run
   stops where a build would stop, and records every stage without stopping
   at it in `release-dry-run.check_results.json`. A check whose stage the build doesn't
   run is `not_applicable` where `us/checks.json` names the argument that runs
   it: the CPS educational-attainment entry
   (`us_national_cps_educational_attainment`), for one, without
   `--cps-educational-attainment`.
3. **Read the quick check** (minutes): the dry run's verdict is in
   `run-<12-character commit>/release-dry-run-sup/ACCEPTED`, the base's
   check results in `base-out/check_results.json`, and the dry run's in
   `release-dry-run.check_results.json`.
   Go on when the dry run passed, the base's results are of a finished
   release candidate that stopped at no stage, and the dry run's results
   have an outcome for every check of the stages before the solve (none
   `evidence_absent`); otherwise send the
   evidence (below) to the release's owner and wait. A failure an allow flag
   waived still ships: the base's results record it `failed` with `waived`
   true and its flags under `run.waivers`, and the base goes on. The
   driver passes the base no allow flag, so a base it builds lists none. The
   script in [Reading the quick check](#reading-the-quick-check) applies
   these rules.
4. **Build, certify, verify, stage and upload** (about 7 to 9 hours for the
   dense build, then the sparse build's dry run and build, then
   certification, not yet timed for a sparse build; a dense build of 345,942
   households, `populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z`, took
   8.0 hours to certify on the 128 GiB, 18-core build Mac with 8 workers on
   16 December 2026, not counting 2.3 hours when the Mac was asleep):
   `bash tools/route_a/route_a.sh`, once the release's owner agrees. It
   keeps the accepted base, preflight and dry run, and runs calibration, the
   export and the build's checks, first for the dense build, then for the
   sparse build. It then runs
   `tools/certify_build.py` on the sparse build's folder
   ([Certifying the build](#certifying-the-build-both-countries)) into
   `microcosm-us-2024-national`, the preflight of the build's checks on the
   release manifest, verification, staging of the verified folder, and the
   upload (step 2) when the verification report's build group passed. The
   dense build is the run's household file: it is named beside the sparse
   build as `dense_build` in the hand-off. Unless `LOCAL_AREA=0`, the run
   then certifies, verifies, stages and uploads the dense build without
   making it current, and builds the US local-area release from it
   ("The US local-area build" in
   [tools/route_a/README.md](../tools/route_a/README.md#the-us-local-area-build);
   set `LOCAL_PUMA_LADDER`). That adds the dense build's certification
   (about 48 hours, as the sparse build's), about 2 hours for the staging
   and about 12 hours for the local-area tool's steps. If a
   stage stops, `ROUTE_A_FAILED` in `RUN_ROOT` says which; once the cause is
   fixed, the same command resumes and skips every accepted stage, so a
   failed certification reruns alone and the builds are never rerun. An
   accepted `verify` stage is kept only while the checks modes and part
   files the run gives verification are the ones it was given: a run resumed
   with another promotion mode, or once its blocked preflights ran, verifies
   the build again. The release stage's run already holds the build with
   the first report, so the bundle is staged under its own run ID,
   `<build>-v<verified_at>`, which the staging pages show as an entry of
   its own, and the run goes on to the upload. Once the sparse build's
   stages end, the run writes `ROUTE_A_DONE.json` (or
   `ROUTE_A_BLOCKED.json`), which records the verification report's verdict,
   the staged run, and whether the build was uploaded and made the release's
   current build; the dense and local-area stages then add their results to
   it as each ends, and its `local_area.stopped` is null once they have. Exit 0: the build is
   the release's current build. Exit 5: uploaded and not made current. When
   its report's promotion group did not pass, `promote_command` in the
   hand-off makes it current with a reason (none is printed when
   `REFERENCE_BUILD` pinned the comparison); when the group passed and the
   upload kept it (`releases.json` unreadable, the current build changed
   after verification, or waived outcomes), the hand-off's `next` gives the
   upload's reason and what to do. Exit 3: not uploaded, because the sparse build
   failed one of its checks (it is certified with `--checks report`,
   verified, staged with its failed report unless `ROUTE_A_STAGING=0`, and
   keeps its dataset and record; a dense build that failed its checks does
   not stop the sparse one) or its checks were skipped
   (`ROUTE_A_CHECKS=skip`, which stops after the sparse build with
   `ROUTE_A_BUILT.json`; its base's checks were skipped too, so a build to
   ship is built again under a fresh `RUN_ROOT` without `BASE_FROM_RUN`, and
   a run with stricter checks on the same `RUN_ROOT` stops at its start).
   Exit 4: the release-gate preflight is
   blocked; the build is verified and, unless `ROUTE_A_STAGING=0`, staged;
   it is not uploaded, and no local-area build runs. A blocked run whose
   report does not allow the upload either exits 3. After a local-area
   build the exit code is the worse of the two builds' outcomes, in the order
   3, 4, 5, 0. Exit 6: the local-area build's reviewed-fill check found a
   fill the register has no ruling for; commit the ruling, then rerun with
   `LOCAL_COMMIT` set to that pushed commit, which keeps every finished
   stage. Before any
   stage, the run checks that the builder's token can write the US staging
   and release repositories it stages and uploads to. With changed settings
   at the same commit, a rerun refuses them, except the sparse settings,
   which build only the sparse build again. Before certification is
   accepted, `--rebuild` sets both builds aside and builds again on the same
   base; it refuses a certified build, which builds again under a fresh
   `RUN_ROOT` with `BASE_FROM_RUN` naming this run, on the same base. A
   build that was not uploaded is certified, so it builds again that way
   too. A change to code needs a new build at a new commit.
5. **Probe** (about 10 hours for a 25,827-household sample of a
   352,932-household export, 2 October 2026; a sparse build's probe has not
   been timed; optional): `bash tools/route_a/route_a.sh --probe`
   on an accepted build, for example one whose certification failed,
   samples about 7% of the sparse build's export households and runs certification's own
   checks after export on the sample, certifying nothing
   ([Probing an export on a household subsample](us-release-build-rule.md#probing-an-export-on-a-household-subsample)).
   Success: `ROUTE A PROBED` in `route_a.log`, and
   `run-<12-character commit>/probe/report/probe_report.json` with every stage
   `completed` in `summary.stage_status`.

#### Reading the quick check

Run this from the checkout at `COMMIT`. It
prints `QUICK CHECK CLEAN` or `QUICK CHECK FOUND` with what it found. The base's
check results must be of a finished release candidate that stopped at no
stage. A failure an allow flag waived is recorded `failed`, its flags are
under `run.waivers`, and it still ships, so the script prints each waived
entry with its status and does not count it as a problem. The dry run's
results are of a run that stops on purpose before the solve: no check of the
stages up to `national.ecps_parity`, the last one it reaches, may be without
an outcome.

```bash
( . tools/route_a/route_a.env && C=$(git -C "$MAIN" rev-parse "$COMMIT^{commit}") && cd "$RUN_ROOT/run-${C:0:12}" && "$PYTHON" - <<'EOF'
import json
from pathlib import Path

LAST_BEFORE_SOLVE = "national.ecps_parity"
problems = []


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        problems.append(f"{path} is missing or does not read")
        return {}


def part(path, name):
    found = [part for part in read(path).get("parts", ()) if part["part"] == name]
    if len(found) != 1:
        problems.append(f"{path} holds no results of the {name} part")
        return {"run": {"waivers": {}}, "stages": []}
    return found[0]


accepted = Path("release-dry-run-sup/ACCEPTED")
verdict = accepted.read_text().split()[0] if accepted.exists() else "not accepted"
if verdict not in ("returncode=0", "returncode=2"):
    problems.append(f"the dry run of the build's checks: {verdict}")

base = part("base-out/check_results.json", "base")
if base["stages"] and not (base["finished"] and base["stopped_at"] is None and base["run"]["release_candidate"]):
    problems.append(f"base checks: not a finished release candidate, or stopped (at {base['stopped_at']})")
dry = part("release-dry-run.check_results.json", "national")
names = [stage["stage"] for stage in dry["stages"]]
if names and LAST_BEFORE_SOLVE not in names:
    problems.append(f"dry run checks: no stage {LAST_BEFORE_SOLVE}")
elif names:
    before_solve = dry["stages"][: names.index(LAST_BEFORE_SOLVE) + 1]
    unseen = [row["entry"] for stage in before_solve for row in stage["outcomes"] if row["status"] == "evidence_absent"]
    if unseen:
        problems.append(f"dry run checks, not evaluated before the solve: {unseen}")
print(f"dry run of the build's checks: {verdict}")
statuses = {row["entry"]: row["status"] for stage in base["stages"] for row in stage["outcomes"]}
for entry, flags in sorted(base["run"]["waivers"].items()):
    print(f"base checks: {entry} is {statuses.get(entry)}, waived by {' '.join(flags)}")
if problems:
    print("QUICK CHECK FOUND:\n- " + "\n- ".join(problems))
    print("Send the evidence and wait for the release's owner before the build.")
else:
    print("QUICK CHECK CLEAN: go on to the build.")
EOF
)
```

**Sending the evidence.** This collects the run's logs and records, without
any data file, into one archive and prints its path:

```bash
( . tools/route_a/route_a.env && out="$HOME/route-a-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" && cd "$RUN_ROOT" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.ndjson' -o -name '*.log' -o -name '*.series.csv' -o -name '*.sha256' -o -name '*.key' -o -name '*.settings' -o -name '*.result' -o -name ACCEPTED -o -name 'ROUTE_A_*' -o -name '*.STOPPED' -o -name '*.BLOCKED' \) -not -path '*/artifacts/*' -not -path '*checkpoints*' -print0 | tar -czf "$out" --null -T - && echo "$out" )
```

It takes the driver's log and records, each stage's configuration,
supervisor records, log and resource samples, the comparison files, the dry
run's and the probe's reports, what checked each release's settings as it
started (`*-dry-run.result`), the settings each sparse release started with
(`sparse-release.settings`), and the build's records and diagnostics
(`build_record.json` and the files in `build/`, among them
`calibration_diagnostics.json`). It leaves out the datasets, the calibration
weights, the checkpoints and `artifacts/`; the PUF-derived files stay on the
build machine.

### Certifying the build (both countries)

```bash
uv run --no-sync python tools/certify_build.py <build folder>
uv run --no-sync python tools/certify_build.py <US build folder> \
    --evidence-release --evidence-failure-owners owners.json
```

Each builder runs this for you (the UK `certify` step, Route A's `certify`
stage), and you can run it by hand on any finished build folder. The
command reads `build_record.json` to find the country: a US record's `kind`
is `microcosm_us_national_build_record`, and a UK record names the UK
national pipeline, `uk-frs-calibration`. It refuses anything else.

Every data check the release has runs in step 1: some in the builder, which
records them in `build_record.json` and its reports, and the rest here.
Certification runs its own checks and requires that the builder's passed.
None runs again at upload for a build certified here:

| Check | US | UK |
| --- | --- | --- |
| The build's own checks, run by the builder and recorded in `build_record.json`: certification requires that they passed | yes | yes, including the spine's and the calibration's check reports (`spine_gates.json`, `terminal_gates.json`, the report of the checks after export) and Universal Credit coverage |
| Checks after export, on the written dataset: the reform-coverage smoke test, reform validation and demographics ([Post-export scoring](us-release-build-rule.md#post-export-scoring)) | yes | the release's checks on the finished dataset (`release_cut_gates.json`) |
| Reform validation present, complete and for this build and release | yes (`--allow-incomplete-reform-validation` overrides) | yes |
| Comparison with the release's current build | `tools/score_us_release_head_to_head.py` | `score_vs_reference.json` ([The comparison build](#the-comparison-build)) |
| Progress uploads to the staging repository all arrived | yes (`--allow-missing-staging` overrides) | yes (`--allow-missing-staging` overrides) |
| The data checks the release contract used to run at upload: the critical targets, source coverage, stored inputs | yes | |
| Universal Credit coverage: claimant benefit units and spend in Great Britain within 10% of the figures the build calibrates to (`uk_universal_credit_coverage`, run in the national calibration) | | required passed |
| The spine's geography binding, its area definition recomputed from the three conditioned supports, and its resource and stage artifact pins held to the checkout's | | yes |

The UK certification's first checks (part `national_release` of
`uk/checks.json`) stop it on a reform validation that is missing, incomplete
or for another candidate or release, before it checks its commits or reads
the Ledger. A US build that
fails a check is refused, unless it is certified into the evidence release:
with `--evidence-release`, every failure must have an owner issue, first in
`--evidence-failure-owners` and then in the standing register
`evidence_failure_owners.json`, and the failures go into the release
manifest's `known_failures`. The reform-coverage smoke is a diagnostic, not one
of these checks: a probe below its floor is listed in `reform_coverage_smoke.json`,
and certification goes on, at either tier (microcosm#2088). The evidence release,
`microcosm-us-2024-evidence`, is never the US default. The US-only options (`--evidence-release`,
`--evidence-failure-owners`, `--no-staging`, `--staging-run-id`,
`--staging-dir`, `--allow-incomplete-reform-validation`, `--ledger-facts`,
`--reference-build`) are refused for a UK build. A US build is compared with
the release's current build unless `--reference-build` names another listed
build; `--ledger-facts` names the feed the build was calibrated with.

**What it writes.** The release directory, `releases/<release>/` in the build
folder, holding:

- `release_certification.json`, one record of kind
  `microcosm_release_certification` for both countries: the release, the
  build, the tier (`certified`, or `evidence` for the US evidence release),
  the national dataset's file name, SHA-256 and size, the commit that
  certified and the commit that built, the files changed between them, the
  build record's SHA-256, each check report by file name and SHA-256, the
  reform validation, the comparison and its report, the override options it
  was given (`overrides`), and a part for the country (`us` or `uk`);
- the release manifest and the build manifest, which list the record and
  every check report with its SHA-256;
- the check reports themselves.

The build manifest also records that the build's checks ran
(`build_checks`: the build, the command and the overrides), so upload does
not run them again. A UK build's certification ends by assembling the
release directory (`tools/assemble_uk_release_dir.py`) and printing the
assembly's summary.

**Certifying at a later commit.** Both countries record the files changed
between the build's commit and the certifying commit
(`changed_since_build`). US certification refuses a later commit unless the
commits between change only tests and their helpers (the root `conftest.py`
included), docs (`docs/`, `LICENSE`, and Markdown or reStructuredText outside
the packages' sources), changelog fragments and the standing evidence owners
register; any other change needs a new build. Route A certifies in the
build's own worktree; certifying at a later commit is done by hand from a
checkout of that commit. UK certification refuses no change between the two
commits; it only records them. A UK build that finished before a change to
its parts' checks merged is also certified (a national build) and assembled
from a checkout of its build commit, because the certifier and both
assemblers compare the build's check digests with the checkout's, as upload
does. The UK builder certifies at the build's own commit, since it names
each build folder after the checkout's commit.

**When certification refuses.** A failed check writes the reason and stops.
A US certification that refuses at its final checks, after the manifests
were written, keeps both manifests and records the failure in the build's
`certification_failures.json`, so certification is not rerun; upload then
records the build's checks itself, with the overrides it is given
([Step 2](#step-2-upload-and-promotion)).

### How the check reports are tied to the build

No step signs anything or needs a key. Each check report and the
certification record are tied to the build by SHA-256 digests:

- the certification record names each check report's SHA-256
  (`checks.<name>.sha256`), the comparison report's
  (`comparison.report.sha256`) and the reform validation's
  (`reform_validation.sha256`), by file name;
- the release manifest lists the record and each of those files with its
  SHA-256, and the release contract refuses a release whose manifest omits
  one;
- at upload the release contract compares each listed file's bytes with its
  digest, and the record's `dataset.sha256` with the SHA-256 the release
  manifest records for its national dataset (`default_datasets.national`).

So anyone can resume or certify a build that someone else started. The
digests show that the files are the ones the build wrote and certification
recorded, not who wrote them: policyengine.py and everyone downstream rely on
write access to the Hugging Face repositories. Builds published while UK
reports and certifications carried an HMAC-SHA256 signature keep it and stay
usable for comparison; a UK build finished then but never uploaded must be
built again.

## Step 2: upload and promotion

`microcosm-publish-release-build` uploads a certified build, and
`microcosm-promote-release-build` makes an uploaded build its release's
current build. Both hand the change to the emitter, which writes the build
into its own folder, `releases/<release>/<build>/`, records it in the
repository's `releases.json` in one commit, and submits it to the collector.
For a national build certified by `tools/certify_build.py`, upload runs no
data check: certification ran them, and the build manifest's `build_checks`
record says so. Upload still runs the full release contract, data checks
included, for a build without that record (an older build, or a US build
whose certification refused at its final checks), for a UK dense (local-area) build,
and for a US source enrichment ([the release contract](release-contract.md)).
Upload refuses a US compatibility recertification before any check: Microcosm
no longer publishes them
([the recertification page](us-compatibility-recertification.md)).

```bash
# check the release contract, run the simulation and list what would be
# uploaded; reads nothing from the Hub and starts no emitter
uv run microcosm-publish-release-build <build folder>/releases/<release> \
  --repo-id <repository> --artifact-root <build folder>/artifacts --preflight-only

# upload; a verified build becomes current when its report allows it
uv run microcosm-publish-release-build <build folder>/releases/<release> \
  --repo-id <repository> --artifact-root <build folder>/artifacts

# later, after review: make an uploaded build current; a build whose report
# kept it from becoming current needs --forced-reason "<why>"
uv run microcosm-promote-release-build <repository> <release> <build>
```

A national build is verified: `microcosm-verify-release-build` writes its
verification report into the release folder before upload, and the report
decides whether upload takes the build and whether it becomes current
([automatic promotion](automatic-promotion.md)). Upload refuses a folder
without a report, one whose files changed since, one whose report is not a
release candidate's, and one whose build checks failed or were skipped. It
makes the build current in the same change when the report passed, lists no
waived outcome, and compared the build with the release's current build,
which `releases.json` still names; otherwise it uploads it only, and
`not_current_reason` in its output says why.

The repository is `policyengine/populace-us` for the US and
`policyengine/populace-uk-private` for the UK. Both builders upload the
build themselves at the end of every run whose verification report's build
group passed, with the builder's own token (Route A's `upload` stage and
`tools/run_uk_cut.py`'s `upload` step; tracker task 3.1 · 6), so the
commands above are for a build uploaded by hand. A rerun whose upload
finished uploads nothing again.

Upload a UK build from a checkout at the build's own commit. A UK build
that finished before a change to its parts' checks merged is also certified
(a national build) and assembled from a checkout of its build commit,
because the certifier and both assemblers compare the build's check digests
with the checkout's, as upload does. On every
upload the UK part of the release contract compares the certification
record's check-declaration digests and scopes with the uploading checkout's
pins, and those pins change often on `main`, so an upload from a newer
checkout can be refused with an error that names only scopes and digests.
The UK builder's `upload` step uploads from the build's own commit.

**What upload checks**, before the emitter takes the build (the release
contract lists every refusal in order, in
[Step 2](release-contract.md#step-2-upload-and-promotion)):

1. The build is not a US compatibility recertification; it is not a smoke
   run's output; for a build without a
   `build_checks` record, its reform validation is complete and its
   progress uploads arrived, unless overridden; and neither
   `HF_HUB_OFFLINE` nor `TRANSFORMERS_OFFLINE` is set.
2. No `latest*.json` pointer file is left in the repository.
3. For a US build whose certification refused at its final checks, the
   build's checks, recorded with the overrides given (below).
4. The release contract
   ([C1](release-contract.md#c1-the-release-manifest-and-certification)):
   for a build certified by `tools/certify_build.py`, only the checks that
   are not data checks: the required files are present, the release manifest
   and the build manifest agree, the certification record matches the
   release, the build and the dataset, every listed file's bytes match its
   SHA-256, and the repository is the one the release manifest names.
5. For an annual build, that its base build is published.
6. A basic simulation (`microcosm.build.release_simulation`) of each of the
   build's dataset files (each projected year's file for an annual build):
   a baseline for the year the file stores, on 2,000 households drawn at
   random with a seed fixed in the code, their weights scaled to the file's
   total weight. It runs in a throwaway `uv` environment with the model
   package, policyengine-core and Python (major and minor) versions the
   build records. It computes the weighted totals of
   `household_net_income` and `income_tax`, plus `universal_credit`,
   `child_benefit`, `state_pension`, `pension_credit` and `housing_benefit`
   for the UK, and `snap`, `ssi`, `eitc`, `refundable_ctc` and
   `social_security` for the US. It refuses the build when the simulation
   fails, or when an output has a missing value or a total of zero or less.
   It compares with no target. The result is the `simulation` block of the
   printed outcome and a line on stderr. A BE build is not simulated (BE runs
   on the Axiom rules engine and EUROMOD, not a PolicyEngine model package),
   and the reason is printed. No option skips the simulation for any other
   build. `--preflight-only` runs the simulation too.
7. The emitter's write access to the repository.

Once the emitter reports that the upload landed, the command compares the
SHA-256 values Hugging Face reports for the build's files with the files it
handed over (for a file the Hub keeps out of LFS, its git blob SHA-1). A
failed check after the hand-over exits 1, says what differs and what to do
(withdraw the build, or, for a promotion, make the previous current build
current again), and undoes nothing. A check that could not run, because the
Hub could not be reached or the environment failed, says so and advises
repeating it.

**What promotion checks.** `microcosm-promote-release-build` refuses a build
`releases.json` does not list or lists as withdrawn, downloads the build's
manifests from its folder and refuses a compatibility recertification, then
downloads its dataset files, refusing a file whose SHA-256 differs from the
release manifest, and runs the same basic simulation. For a BE build it
downloads no dataset file. After the promotion lands,
it checks that `microcosm.data.load`, run with no build named in a throwaway
environment with the build's versions, returns the promoted build, for the
releases the dataset registry names (none is a BE release); for every other
release it checks that `releases.json` names the build as current. `microcosm-publish-release-build <release directory> --promote`
does the same, reading only the repository, release and build names from the
directory. For a verified build, promotion names the build's report and,
without `--forced-reason "<why>"`, makes current only a build whose report
passed, lists no waived outcome, and compared it with the release's current
build; no reason passes failed or skipped build checks, or a comparison with
a build pinned with `--reference-build`
([automatic promotion](automatic-promotion.md#forced-promotion)).

**The collector.** Every change to `releases.json` that leaves the release
with a current build tells the collector (a change that leaves none sends
nothing, `NO_CURRENT_BUILD`): an
upload submits the build's calibration diagnostics, its manifests and its
verification report, and an upload that makes the build current submits
`releases.json` too; a promotion, including one that makes an older build
current again (there is no separate rollback command), and a withdrawal
(`microcosm-withdraw-release-build <repository> <release> <build>`, which
refuses the current build and never changes it) submit `releases.json`
naming the release's current build after the change. Each `releases.json`
submission says which kind of change it was, the build current before it,
the verification report's SHA-256 and any forced reason. The
command waits for the collector to accept the submission and prints its
status; a collector that receives nothing or turns it down is a warning and
never fails the change. Upload with `--make-current` makes the build current
without the `load` check a promotion runs after the change, and
in the same commit; use it only when the release's owner has agreed. For a
verified build the report decides instead: an upload that makes the build
current runs the `load` check too, and `--make-current` is refused when the
report does not allow it.

**A build whose certification refused at its final checks.** Its build
manifest has no `build_checks` record, so upload runs the release contract
in full, data checks included, records the checks with the overrides given
(`--allow-missing-staging`, `--allow-incomplete-reform-validation`) plus the
record's own, and only then uploads. For a build whose checks did run at
certification, both options are refused.

## Step 3: .py's certification

policyengine.py serves a build only once its bundle pins it. That pin is a
pull request in PolicyEngine/policyengine.py that certifies the published
build for the bundle's model and core versions. This step belongs to
policyengine.py and checks compatibility only; it does not check the data
again. A build need not be current to be pinned: the certificate pins one
build, read from its folder at the Hugging Face commit that published it
(`hf://dataset/<repository>@<commit>/releases/<release>/<build>/release_manifest.json`).

Both countries are certified the same way, with policyengine.py's
`scripts/bundle.py certify-build`, run from a policyengine.py checkout. It
checks each build not made with the model version it certifies for (by
default the national build's own) against that version, certifies the
national build with its regional route through `certify-data`,
regenerates everything derived from the bundle and, with
`--push --open-pr`, opens a draft pull request; it never merges or
releases:

```bash
python scripts/bundle.py certify-build --country <us|uk> \
  --national-build <national build> \
  --local-area-build <local-area build> \
  --push --open-pr
```

Builds are named as `releases.json` names them. For a new model release
you usually run nothing: policyengine.py's scheduled workflow checks each
country's newest model release twice a week and opens the pull request
itself. The other regional routes and every option are in policyengine.py's
[Certifying a build](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#certifying-a-build),
[Regional routes](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#regional-routes) and
[Microcosm certification runbook](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/runbooks/microcosm-certification.md).

## UK local-area builds

### The whole build: `local`

`local` runs the UK local-area build from its inputs to its upload in one
run folder: it resolves the local-area release's current build as its
reference, builds the output-area ladder and the dense spine below, runs the
local-area build, assembles the release folder, then verifies, stages and
uploads it, as `all` does for the national release. When build 1 fails
checks that a sign-off can exclude, it stops (exit 6) for a person to draft
and merge the sign-off, and the same command run again at the sign-off's head
continues the run folder with build 2:

```bash
cd <clean checkout of the commit to build>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
uv run --no-sync python tools/run_uk_cut.py local --label <label> --review-date <YYYY-MM-DD>
```

It holds the same 58 GiB memory floor and 400 GB of free disk as
`dense-spine`, and needs write access to the release and staging
repositories. Its steps, the sign-off, retries and exit codes are in
[the local-area runbook](uk-dense-release-assembly-runbook-762.md#run-it-with-run_uk_cutpy-local).

### The dense spine

The UK local-area release's spine pools three FRS years, 2022-23, 2023-24
and 2024-25, and carries 5 geographic copies of every household
(microcosm#931, microcosm#1765; `local_doctrine.UK_LOCAL_FRS_YEARS` and
`UK_LOCAL_CLONE_COUNT`), so it needs far more memory than the national
build's one-year, one-copy spine. `dense-spine` builds only that spine, on a machine
large enough for it; the local-area calibration then runs wherever the
spine's files are copied to.

```bash
cd <clean checkout of the commit to build>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
uv run --no-sync python tools/run_uk_cut.py dense-spine --label k5-pooled
# a pushed commit not on main also takes --allow-off-main '<who agreed and why>'
```

It refuses a host that may use less than 58 GiB of memory before it fetches
anything (`--min-memory-gib` lowers that floor). The host's figure is the
machine's physical memory, or a container's or control group's limit where that
is lower, and the check says which. The spine build holds the same floor
itself. The floor is the largest memory that a measured build of the same
recipe recorded, plus 10%, rounded up (`spine_memory_floor.py`). It fetches every input but
the Chronicle artifact, the two older FRS years' UKDS zips among them, and
passes each year's tab directory to the spine (`--frs-years`, one
`--frs-raw-dir VINTAGE=PATH` per older year), then checks the checkout, the environment, the
registers' expiry dates, the memory floor again and 400 GB of free disk
(`--min-free-gb` changes it). It needs no comparison build or upload access.
Its staged run files stay on this machine (`--staging-local-only`), but the
spine build sends its telemetry to the collector when `microcosm-emitter` is
installed. Without a working emitter it builds all the same and sends nothing.
To make it refuse instead, set the variable in the same shell before the
command:

```bash
export MICROCOSM_TELEMETRY_REQUIRED=1
```

The spine build then stops, once the inputs are fetched and before it reads
any, when the emitter is missing, too old or doesn't start
([the setting](orrery-publication.md)). The setting can't tell whether the
collector accepts the emitter's sign-in, for which the emitter uses the Hugging
Face login: look for the build's run in the collector soon after it starts. The
command builds the spine as a release candidate at the local recipe, three FRS
years at 5 copies, and writes:

| Path | Contents |
| --- | --- |
| `cuts/<label>-<sha9>/dense-spine/` | the spine H5 with its `.sha256`, `.build.json`, `.spine_gates.json`, `.spine.check_results.json` (its own check results) and `.hmrc_replay.json` side files, and the checkpoint folder a resumed build reads |
| `cuts/<label>-<sha9>/dense-spine/.uk_frs_spine_2024_25.checkpoints/stage-resource-use/<build ID>.json` | each step's peak memory footprint of the build's processes and its CPU and wall-clock time, written as each step ends, with the running step's figures so far every minute; each build attempt has its own file, in which a step loaded from the checkpoints shows only the cost of loading it |
| `cuts/<label>-<sha9>/dense-spine-handoff/` | hard links to the files a local-area build binds, and to the step figures, as `uk_frs_spine_2024_25.stage_resource_use.json` |

The spine's `.build.json` holds the same step figures in its
`stage_resource_use` block, with the whole build's peak footprint
(`run_tree_peak_footprint_bytes`), which also covers the work between steps,
and its `resource_plan`. The command resumes: a finished spine is not built
again, and an unfinished attempt stays until `--retry-spine` moves it, with
its step figures, aside. Once the
spine is finished, the command prints its upload, a separate call that needs
`HF_TOKEN` to write to `policyengine/microcosm-uk-build-inputs`:

```bash
uv run --no-sync hf upload policyengine/microcosm-uk-build-inputs \
  <work dir>/cuts/<label>-<sha9>/dense-spine-handoff spines/<label>-<sha9> \
  --repo-type dataset --commit-message 'UK dense spine <label>-<sha9> (microcosm#931)'
```

A local-area build binds the uploaded spine with `--input-h5`,
`--input-sha256` (the digest in the `.sha256` file) and, for a release
candidate, `--spine-support-ew`, `--spine-support-scotland` and
`--spine-support-ni`. The release checks hold the bound spine's resource and
stage artifact pins, the digests of its spine check declarations, its list of
checks and its policyengine-uk to the checkout's, so an edit to a spine
check's notes stops the binding. They do not hold the stage code, the stage
declarations or a resource a stage reads without declaring it, so build the
local-area release at the spine's commit
([uk-dense-release-assembly-runbook-762.md](uk-dense-release-assembly-runbook-762.md)).
`local` builds the spine and build 1 at one commit, in one run folder; build
2 runs at the sign-off's head, which differs from it only by the sign-off.

The memory floor comes from the full-sample spine of 9 December 2026, of three
FRS years at 5 copies, built at commit `f86cbdca4`. Its process peaked at 52.2
GiB of resident memory, in `hmrc_spi_income_spine`; its steps took 134 minutes
in all, and its H5 is 6.6 GB. Its record is `stage_profile.json` in
`spines/k5-pooled-f86cbdca4/` of `policyengine/microcosm-uk-build-inputs`.

A machine at the 58 GiB floor has about 6 GiB left for everything else at that
peak, so 96 GiB or more is safer. The peak leaves out memory swapped to disk,
and the code and the SPI file that step reads have changed since. Another
recipe can need more: a spine of one survey year at 15 copies peaked at 68.4
GiB on 24 November 2026, on older code. A spine of more survey years or more
copies than the measured one isn't refused for it, but the build says which
recipe its floor was measured on. The step figures record each build's own.

### The UK local-area build on Modal

`tools/modal_uk_cut.py --build local` runs the whole local-area build,
`tools/run_uk_cut.py local`, in a Modal container: the dense spine, the first
build, a person's review if the first build needs one, the second build, its
checks, the assembly, staging and upload. The container is the national
build's ([Running the UK build on Modal](#running-the-uk-build-on-modal)),
with 128 GiB of memory instead of 96: the same image, the volume
`microcosm-uk-cuts`, `HF_TOKEN` for that run only, and the same check of the
volume before the build. No local-area build has been made on Modal yet, so
the times and prices below are estimates.

```bash
python tools/modal_uk_cut.py --build local --commit <sha on main> --label k5   # plan, sends nothing
MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --build local --commit <sha> --label k5 --run   # paid
```

`--retry-spine`, `--retry-local-build`, `--gate-review-date` and `--checks`
go on to the build. Before anything starts, the launch refuses `--publish`,
`--retry-national` and `--re-resolve-reference`, and a `--gate-review-date`
not written as YYYY-MM-DD. As for the national build, the container passes
`--require-collector-record`, so this build too ends the run with exit 2 when
it became current before the collector accepted its record, naming the command
that sends the record again from a person's machine. A launch that goes on
after that stops again without uploading. Every later launch of a build goes in the Modal
environment of its first launch, with the same `--env <name>` if you gave
one: each environment has its own volume.

**Memory.** On 19 December 2026 the first build peaked at 87.1 GiB on a 32 GB
Mac, and a US step needed up to 24 GB more on Modal than on a Mac, so the
container has 128 GiB, with the national build's 8 cores. Memory above 128
GiB is billed as it is used, at about $0.024 a GiB an hour.

**Time and price.** The build took about 11.6 hours on a Mac: 2 hours 14
minutes for the dense spine (9 December 2026), 8 hours 32 minutes for the
first build and 50 minutes for the second (19 December). Modal took 2.2 to 3.9
times a Mac's time on US stages (microcosm#1645), so expect 26 to 45 hours of
work on Modal. A launch runs the build for at most 23.5 hours. The dense spine
and the first build take 10.8 hours on the Mac, so 23.7 to 42 hours on Modal,
more than one launch even at 2.2 times: expect two launches before the review
and one after it. A launch that goes on reuses the steps the build finished,
which the run folder's graph store keeps, but not a solve that was stopped,
which starts again from its beginning. Above about 2.9 times the Mac's time,
the dense spine and the solve can't both end in the first launch. A solve
stopped when it starts, as the next section says, loses little; one the time
limit cuts off loses up to 15 hours, $62, at 3.9 times. At 3.9 times the
second launch also has only about an hour left after its solve, so the first
build needs a third launch before the review: four launches in all. A run
whose first build needs no review takes one launch fewer. The container costs
$4.20 an hour at Modal's list prices, at most $100.82 for one launch: expect
$107 to $190, about $250 with a solve the time limit cut off, and at most $403
for four whole launches. The plan prints the container's figures.

**The solve has to end within one launch.** The first build's solve is its
longest step: 5 hours 45 minutes on the Mac, so 12.7 to 22.4 hours on Modal.
A solve can't be saved halfway: one that the time limit stops starts again
from its beginning at the next launch. If Modal is more than 4.1 times slower
than the Mac, the solve can't end within a launch's 23.5 hours at all. Check
twice, from the run's record in the telemetry collector, whose forwarded
`calibration_epoch` events give the epoch the solve has reached (`epoch`) of
its total (`epochs`), with each event's time:

1. When the solve starts (its first `calibration_epoch` event), divide the
   dense spine's hours on Modal by its 2.23 hours on the Mac. If 5.75 hours
   times that is more than the hours left in this launch, stop then.
2. About half an hour later, if at the solve's pace it would end after this
   launch's 23.5 hours, stop then.

To stop, stop the app (`modal app stop <app ID>`) and launch again with
`--retry-local-build`, and with this launch's `--checks` and
`--gate-review-date`. The next launch starts the first build again at once,
reusing the steps it finished, so its solve has nearly all of that launch's
23.5 hours. Modal saves the volume every few seconds while the build runs,
and again when the container shuts down (Modal's guide to volumes), so the
stop keeps those steps. No run of this build has shown it yet.

**When a launch reaches its time limit.** The container prints the launch that
goes on, as for the national build. It keeps this launch's `--checks` and
`--gate-review-date`, and has the option the unfinished step needs:
`--retry-spine` for the dense spine, `--retry-local-build` for either build.
The assembly writes into a temporary folder and renames it at the end, so a
stop there needs nothing moved.

**The review in the middle.** When the first build fails only checks a person
may sign ([Sign gate-only failures between
builds](uk-dense-release-assembly-runbook-762.md#sign-gate-only-failures-between-builds-microcosm1301)),
the build stops with exit 6. The container prints what to do next in its own
log and saves the volume, and the launch prints the same text and ends with
exit 6. The
review stays on a person's machine: drafting it needs their GitHub login, the
date and their reasons, and its pull request is the review. Only someone who
may read the UK survey files copies them back: the first build's folder holds
data built from them. The printed commands, with `<run>` for the run folder
`<label>-<first build's sha9>`:

```bash
mkdir -p ~/microcosm-uk-review/<run>
modal volume get microcosm-uk-cuts cuts/<run>/local-build-1 ~/microcosm-uk-review/<run>
uv run --no-sync python tools/draft_uk_dense_signoff.py --run-dir ~/microcosm-uk-review/<run>/local-build-1 \
  --approved-by <login> --approved-on <YYYY-MM-DD> --gate-clock <review date> --out ~/microcosm-uk-review/<run>/local-signoff
modal volume put microcosm-uk-cuts ~/microcosm-uk-review/<run>/local-signoff cuts/<run>/local-signoff
MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --build local --commit <sha> --label <label> --run --gate-review-date <YYYY-MM-DD>
```

Here `<sha>` is the sign-off's head commit (step 3). The build's own message,
earlier in the container's log (`modal app logs <app ID>`), names the checks
that failed and those the sign-off PR signs by hand. After a later launch that
stops again with exit 6, its `not yet:` sentences say why, such as a draft
missing from the volume or one drafted from another first build. Until its
second build starts, the waiting run takes over every later local-area launch
of its label at a descendant of its first build's commit. To give it up
instead, launch the next build with another `--label`. That message's own
drafter command names the container's folders (`/work/cuts/...`): use the
printed one above.

1. Copy the first build to a folder outside every git checkout: the drafter
   refuses to write into one, and nothing built from the survey files may be
   committed. After a later stop, skip this step if you copied this first
   build before and it hasn't run again since. If it has, delete your copy
   first: `modal volume get` refuses to write over files already there.
2. Draft the review in a checkout of the first build's commit, which the
   printed text names: the drafter refuses a checkout whose `uk/checks.json`
   differs from the first build's. Commit its patch on a branch from that
   commit and open its pull request, as
   [The sign-off PR](uk-dense-release-assembly-runbook-762.md#sign-gate-only-failures-between-builds-microcosm1301)
   describes. If the volume already holds a `local-signoff` folder from an
   earlier review, delete it first
   (`modal volume rm -r microcosm-uk-cuts cuts/<run>/local-signoff`), then
   put the new one there.
3. Merge the pull request with a merge commit, which keeps its head commit in
   `main`'s history. Launch at that head commit, the sign-off's head, not at
   the merge commit: the second build reuses the first build's solve, which
   other changes merged since could invalidate. Give the review date you gave
   the drafter or another in the range the draft printed, not later than
   today in UTC, which the build and the launch refuse, and the first
   launch's `--checks`: the printed launch keeps them. The build goes on in
   the first build's run folder: of the label's folders, the one whose name
   ends in its first build's commit, whose first build stopped for the
   review and is at an ancestor of the launch's commit, and whose second
   build hasn't started or runs at the launch's commit.

**At the end.** The volume keeps the inputs, the run folder and its dense
spine until someone deletes them. Before deleting anything, copy back the
release folder, `releases/`, and the final build's folder, `local-build-2/`,
or `local-build-1/` when the first build needed no review, with the run's
`state.json`. Then compare the SHA-256 of each file the release folder's
manifest lists (`shasum -a 256`) with the one it records. Only then delete the
run folder:

```bash
run=cuts/<label>-<first build's sha9>
final=local-build-2   # local-build-1 when the first build needed no review
mkdir -p ~/microcosm-uk-work/$run
for item in releases $final state.json; do
  modal volume get microcosm-uk-cuts $run/$item ~/microcosm-uk-work/$run
done
# once the copies match the manifest:
modal volume rm -r microcosm-uk-cuts $run
```

### When the national build moves to a newer policyengine-uk first

policyengine.py routes constituency and local-authority runs only to a
local-area build that covers the certified policyengine-uk. A local-area
build takes hours, so a national build can move to a newer policyengine-uk
before a local-area build on that version exists. There are four routes:

1. **Ship together.** Build a local-area build on the same version, from a
   spine of the local recipe (three FRS years at 5 copies) built as a release
   candidate ([The dense spine](#the-dense-spine)).
   This is correct but slow.
2. **Keep the older local-area build, recorded as a mismatch.**
   policyengine.py accepts this only with audited evidence
   (policyengine.py#699). Area results are uncertified either way: the
   certificate covers the national dataset only (policyengine.py#685).
   policyengine-uk loads an older file under a newer
   model, skipping stored columns the model no longer defines; inputs added
   since take their defaults in area runs, and the mismatch record lists
   them. National figures are unaffected, but an area breakdown of a reform
   that works through any of those inputs would be wrong. `certify-build`
   with `--keep-regional-release` (the local-area build the bundle routes
   to now) or `--local-area-build <older build>` checks that build against
   the model version first, so a recorded mismatch is needed only when that
   check can't be run. The audit, and the `certify-data` options that record
   the mismatch, are in policyengine.py's
   [An older local-area build, on an accepted mismatch](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#an-older-local-area-build-on-an-accepted-mismatch).
   Certification refuses any stored column the target model drops; there
   is no override.
3. **Drop routing.** The simulation service then cannot serve the UK
   default's constituency and local-authority runs.
4. **An enhanced-FRS release that claims the version.** This needs a new
   uk-data release.

Routes 3 and 4 are not recommended. The release's owner chooses the route.

## Builds made before `tools/certify_build.py`

`tools/certify_build.py` replaced `tools/certify_us_national_build.py` and
`tools/certify_uk_release_cut.py`, and the UK build folder moved to the
common layout at the same time. So:

- A UK build folder from before (the dataset and its reports in `national/`)
  is never resumed at a newer commit, because the builder names each build
  folder after the checkout's commit, and `tools/certify_build.py` refuses
  it. Certify it with the tools of its own commit, from microcosm#1875
  onwards.
- Upload still accepts, until the release's owner says none remain, the
  records those tools wrote: a US release with no `release_certification.json`
  whose two manifests carry a `certification` block, and a UK record of kind
  `uk_release_certification` at schema 4. A UK record older than schema 4
  must be built again.
- Builds already uploaded stay usable for comparison whichever record they
  carry.
