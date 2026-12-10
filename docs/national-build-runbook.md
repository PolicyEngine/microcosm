# National build runbook: the US and the UK

This runbook takes a US or UK national build from a checkout of `main` to a
build that policyengine.py can serve. Any team member or agent session with
the credentials below can follow it. The same three steps apply to both
countries:

| Step | What it does | Command | Owner |
| --- | --- | --- | --- |
| 1. The build and its checks | Builds the dataset, then verifies it: runs every data check and writes the verification report (for a US build, the certification record) and the release directory | the country's builder, then `tools/verify_build.py <build folder>` | Microcosm |
| 2. Upload and promotion | Checks the release directory against the release contract, runs a basic simulation, hands the build to the emitter, and later makes it the release's current build | `microcosm-publish-release-build`, and `microcosm-promote-release-build` | Microcosm and the emitter |
| 3. .py's certification | Pins a published build in policyengine.py's bundle | policyengine.py's `certify-data` (for the UK, through `tools/certify_uk_cut_in_policyengine_py.py`) | policyengine.py |

Step 1 runs every data check. For a build it verified, step 2 checks only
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
  - [Verifying the build (both countries)](#verifying-the-build-both-countries)
  - [How the check reports are tied to the build](#how-the-check-reports-are-tied-to-the-build)
- [Step 2: upload and promotion](#step-2-upload-and-promotion)
- [Step 3: .py's certification](#step-3-pys-certification)
- [UK local-area builds](#uk-local-area-builds)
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
| `build/` | every other file the build writes (diagnostics and check reports), and verification's outputs |
| `releases/<release>/` | the release directory verification writes, which step 2 uploads |

Then one command verifies either country's build
([Verifying the build](#verifying-the-build-both-countries)).

### Building a UK national build

```bash
cd <clean checkout of main>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
uv run --no-sync python tools/run_uk_cut.py all --label sat24        # build and verify
# add --publish to upload the build without making it current (step 2)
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
8. `verify` (named `certify` until tracker task 7b · 10): `tools/verify_build.py` on the build folder
   ([Verifying the build](#verifying-the-build-both-countries)), which runs
   the UK check file's checks with every check group in `enforce` mode,
   writes the verification report, `verification_report.json`, and then
   assembles the release directory. Run the command by hand with
   `--checks report` to see every check's result without stopping at a
   failure; it then assembles nothing.
9. The stage-1 comparison: a diagnostic, written to
   `diagnostics/stage1_comparison.json`, that compares the new file's
   weighted totals with the comparison build's
   (`tools/measure_uk_weighted_integrity_baselines.py`; `--previous-h5`
   names another file). It refuses nothing.
10. The upload preflight (`microcosm-publish-release-build --preflight-only`).
11. The upload, only with `--publish` (step 2).

The national calibration refuses to start until the reviewed exclusion of
`household.atomic_area_basis` in the register of degenerate surfaces applies
to the national release and is in force on the build's review date
(microcosm#931). Verification reads the register again on the day it runs.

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
- A score, a reform validation, a verification report or a stage-1
  comparison that is redone keeps the earlier file as
  `<name>.superseded-<time>`.
- An existing release directory is never assembled again. If
  `--re-resolve-reference` changes the comparison build, or the reform
  validation is redone, after the release directory was assembled, the
  verify step stops: move the release directory, `assemble_summary.json`
  and the calibration weights aside, then run again.
  `tools/verify_build.py` also refuses calibration weights left in
  `artifacts/` before it verifies anything.
- The verify step verifies and assembles in one command. If the assembly
  refuses a build that verification passed, the next run repeats the whole
  verification, which adds another row to the Logbook (the record of one
  row for each build attempt that ends) and keeps the earlier report as
  `<name>.superseded-<time>`.

Other subcommands:

- `status --label L`: where each step stands.
- `fetch`: install and verify the inputs only.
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
the build Mac is busy, short of disk or asleep. The container:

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
- keeps the work directory, with its inputs and every step's outputs, on the
  Modal volume `tools/modal_uk_cut.py` names, so a rerun resumes.

**Processing UK Data Service microdata on Modal needs the data owners'
agreement before first use.** Three things move to Modal with a run:

- `HF_TOKEN`, as an ephemeral secret attached to that run only. No named
  workspace secret keeps it.
- The licensed inputs and every output, on that volume,
  which anyone in the Modal workspace can read. Only a workspace or
  environment restricted to licensed users may hold it.
- The app and its image, built from the pushed commit.

Planning contacts no Modal service and sends nothing. `modal run` creates
the app before its entry point can refuse, so the token is attached only
when `MICROCOSM_UK_CUT_MODAL_RUN=1` is set:

```bash
python tools/modal_uk_cut.py --commit <sha on main> --label sat24                         # plan, sends nothing
MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --commit <sha> --label sat24 --run [--publish]  # paid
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
| SPI 2022-23, WAS round 8, ETB 1977-2024 | the same repository's `spi_2022_23.zip`, `was_2006_22.zip`, `etb_1977_24.zip` | each member's digest |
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

A UK build is checked and verified against the current build of its
release, as `releases.json` in `policyengine/populace-uk-private` names it
(microcosm#1095). The `reference` step resolves that build once per build. It
reads the build's verification report, `verification_report.json`, or, for a
build certified before that report existed, its `release_certification.json`
(tracker task 7b · 10). It refuses a build that is withdrawn, whose
verification report does not show every check group run in `enforce` mode
with none failed, whose certification does not certify it, or whose record
names another release or another file. It reads the record by those fields
only and ignores any signature fields, so builds published while
certifications carried a signature remain usable for comparison. It downloads the dataset, checks its SHA-256 and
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
(`score_vs_reference.json`) is a report with no verdict; the verification
report names it.

To see what a build would be compared with now, without downloading
anything:

```bash
uv run --no-sync python tools/resolve_uk_reference.py --release microcosm-uk-2024-25-national --check
```

`--re-resolve-reference` sets a build's comparison build aside (as
`reference.superseded-<time>`) and resolves the current build again; the
score and verification then run again against it. The step refuses to
compare a build with itself, which becomes the current build once promoted.
A comparison build withdrawn after the fetch stops the verify and publish
steps, even once the build is verified, and `status` says so; the build
keeps its record until `--re-resolve-reference` replaces it, which verifies
the build again.

A build can be compared with any listed build of its release instead of the
current one: name it with `--reference-build <build>` here or `--build` on
`tools/resolve_uk_reference.py`. A release with no current build (a new
release, or one whose only current build was withdrawn, `current: null`)
refuses at the `reference` step unless a build is named. A named build passes
the same checks as the current one and is refused if withdrawn; the record
and the verification report mark it `pinned`. A build already compared with another build
keeps it unless `--re-resolve-reference` is given too. The release names and
the registry year are constants in the code, so the next FRS year needs a
code change.

Each comparison is with the build before, so the verification report also
records the change since a fixed baseline:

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
verification report with the reason and its last ratio. A national chain that
starts at any build but eeb6093e has restarted, and the verification report
records `restarted_from`. That part of the report carries no verdict.

### Building a US national build

The US national build runs through `tools/route_a/route_a.sh`, one command
for each step. [tools/route_a/README.md](../tools/route_a/README.md)
describes every stage, setting and record; this section is the order to run
them in.

#### US host

| Need | Value | Set in |
| --- | --- | --- |
| OS | Linux or macOS | the driver uses GNU or BSD `stat` and `df -P` |
| Tools | bash, git, openssl, pgrep, uv, CPython 3.14 | `UV_SYNC_PYTHON=3.14` |
| Base stage | 80 GiB of free memory to start; memory cap 100 GiB; 6-hour wall-clock cap | `route_a.sh` base configuration |
| Build stage | 50 GiB of free memory and 45 GiB of free disk to start; memory cap 110 GiB; 96-hour wall-clock cap | `route_a.sh` release configuration |
| Dry run of the build's checks | the build stage's memory admission; about 35 minutes | `route_a.sh` dry-run configuration |
| Probe | about 21 GiB at peak and 10 hours; memory cap 64 GiB | `route_a.sh` probe configuration |
| Verification | the build stage's limits (`CERTIFY_WALL_SECONDS` sets its wall-clock cap) | `route_a.sh` verification configuration |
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
Chronicle feed, the block ladder, the district crosswalk, the SCF summary
extract and the export-mass comparison file), and `--resolve` refuses a file
whose digest is not the commit's pin.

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
   before the build. The dry run grades every data-dependent register at
   base weights: exit 0 (clean) or 2 (at risk only) passes, and exit 1, a
   certain failure, stops the run with `ROUTE_A_FAILED`. Beside each check it
   runs the same check from `checks.json` and records every difference in a
   comparison file (`gate_battery_shadow/`); that comparison never stops a
   run.
3. **Read the quick check** (minutes): the dry run's verdict is in
   `run-<12-character commit>/release-dry-run-sup/ACCEPTED`, and the two
   comparisons in `base-out/gate_battery_shadow/us_base.gate_battery_shadow_comparison.json`
   and `release-dry-run.gate_battery_shadow/us_national.gate_battery_shadow_comparison.json`.
   Go on when the dry run passed and neither comparison records a
   difference, an error or (before the solve) an unobserved check; otherwise
   send the evidence (below) to the release's owner and wait. The script in
   [Reading the quick check](#reading-the-quick-check) applies these rules.
4. **Build** (about 7 to 9 hours): `bash tools/route_a/route_a.sh`. It keeps
   the accepted base, preflight and dry run, and runs calibration, the export
   and the build's checks. If a stage stops, `ROUTE_A_FAILED` in `RUN_ROOT`
   says which; once the cause is fixed, the same command resumes and skips
   every accepted stage. Success: `ROUTE A BUILT` in `route_a.log` and
   `ROUTE_A_BUILT.json` in `RUN_ROOT`, whose `build_dir` is the build folder.
   Exit 3 is a build that failed one of its checks: it keeps its dataset and
   record, with `release_gates_failed: true` in `ROUTE_A_BUILT.json`. With
   changed settings at the same commit, `--rebuild` sets the build aside and
   builds again on the same base; a rerun without it refuses changed
   settings. A change to code needs a new build at a new commit.
5. **Probe** (about 10 hours, optional): `bash tools/route_a/route_a.sh --probe`
   samples about 7% of the export's households and runs certification's own
   checks after export on the sample, certifying nothing
   ([Probing an export on a household subsample](us-release-build-rule.md#probing-an-export-on-a-household-subsample)).
   It shows what certification would find before its two days start.
   Success: `ROUTE A PROBED` in `route_a.log`, and
   `run-<12-character commit>/probe/report/probe_report.json` with every stage
   `completed` in `summary.stage_status`.
6. **Verify** (about 48 hours): `bash tools/route_a/route_a.sh --verify`,
   once the release's owner agrees. On the same `RUN_ROOT` the driver skips
   the accepted stages and runs `tools/verify_build.py` on the build folder
   ([Verifying the build](#verifying-the-build-both-countries)), at the
   tier `ROUTE_A_CERTIFY_TIER` names: `certified`, the default, or
   `evidence` with `ROUTE_A_EVIDENCE_FAILURE_OWNERS`. It then runs the
   preflight of the build's checks on the release manifest and the upload
   preflight (`microcosm-publish-release-build --preflight-only`), and writes
   `ROUTE_A_DONE.json` or `ROUTE_A_BLOCKED.json` with `published: false`. A
   failed verification reruns alone with `--verify`; the build is never
   rerun. Success: the release manifest exists, the preflight of the build's
   checks exits 0 or 2, and the upload preflight prints
   `{"valid": true ...}`. `ROUTE_A_DONE.json` prints the upload and promotion commands for
   step 2.

#### Reading the quick check

Run this from the checkout at `COMMIT`. It
prints `QUICK CHECK CLEAN` or `QUICK CHECK FOUND` with what it found. The base's
comparison must be a finished run's: completed, no verdict difference, and no
difference, error or unobserved check. The dry run's is a run that stops on
purpose: no difference or error, `preflight` and `assembled` among its
recorded phases, and no check of those two phases unobserved.

```bash
( . tools/route_a/route_a.env && C=$(git -C "$MAIN" rev-parse "$COMMIT^{commit}") && cd "$RUN_ROOT/run-${C:0:12}" && "$PYTHON" - "$MAIN" "$C" <<'EOF'
import json, subprocess, sys
from pathlib import Path

main, commit = sys.argv[1:]
problems = []


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        problems.append(f"{path} is missing or does not read")
        return {}


accepted = Path("release-dry-run-sup/ACCEPTED")
verdict = accepted.read_text().split()[0] if accepted.exists() else "not accepted"
if verdict not in ("returncode=0", "returncode=2"):
    problems.append(f"the dry run of the build's checks: {verdict}")
base = read("base-out/gate_battery_shadow/us_base.gate_battery_shadow_comparison.json")
if base and (base.get("run_completed") is not True or base.get("verdict_difference")):
    problems.append("base shadow: the run did not complete, or it records a verdict difference")
for key in ("differences", "shadow_errors", "not_observed"):
    if base.get(key):
        problems.append(f"base shadow {key}: {base[key]}")
dry = read("release-dry-run.gate_battery_shadow/us_national.gate_battery_shadow_comparison.json")
for key in ("differences", "shadow_errors"):
    if dry.get(key):
        problems.append(f"dry run shadow {key}: {dry[key]}")
# The US check file: checks.json, listing its checks under "checks"; a commit
# before tracker task 7b · 10 has checks.json, listing them under "gates".
package = "packages/microcosm-build/src/microcosm/build/us"
for name, key in (("checks.json", "checks"), ("checks.json", "gates")):
    shown = subprocess.run(["git", "-C", main, "show", f"{commit}:{package}/{name}"], capture_output=True, text=True)
    if shown.returncode == 0:
        break
else:
    raise SystemExit(f"commit {commit} has no US check file")
phase = {gate["id"]: gate["phase"] for gate in json.loads(shown.stdout)[key]}
before_solve = ("preflight", "assembled")
if dry and not set(before_solve) <= set(dry.get("phases_recorded") or ()):
    problems.append(f"dry run shadow phases_recorded: {dry.get('phases_recorded')}")
unseen = [entry for entry in dry.get("not_observed") or () if phase.get(entry) in before_solve]
if unseen:
    problems.append(f"dry run shadow, not observed before the solve: {unseen}")
print(f"dry run of the build's checks: {verdict}")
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
( . tools/route_a/route_a.env && out="$HOME/route-a-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" && cd "$RUN_ROOT" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.ndjson' -o -name '*.log' -o -name '*.series.csv' -o -name '*.sha256' -o -name '*.key' -o -name ACCEPTED -o -name 'ROUTE_A_*' -o -name '*.STOPPED' -o -name '*.BLOCKED' \) -not -path '*/artifacts/*' -not -path '*checkpoints*' -print0 | tar -czf "$out" --null -T - && echo "$out" )
```

It takes the driver's log and records, each stage's configuration,
supervisor records, log and resource samples, the comparison files, the dry
run's and the probe's reports, and the build's records and diagnostics
(`build_record.json` and the files in `build/`, among them
`calibration_diagnostics.json`). It leaves out the datasets, the calibration
weights, the checkpoints and `artifacts/`; the PUF-derived files stay on the
build machine.

### Verifying the build (both countries)

```bash
uv run --no-sync python tools/verify_build.py <build folder>
uv run --no-sync python tools/verify_build.py <UK build folder> --checks report
uv run --no-sync python tools/verify_build.py <US build folder> \
    --evidence-release --evidence-failure-owners owners.json
```

Each builder runs this for you (the UK `verify` step, Route A's
`--verify`), and you can run it by hand on any finished build folder. The
command reads `build_record.json` to find the country: a US record's `kind`
is `microcosm_us_national_build_record`, and a UK record names the UK
national pipeline, `uk-frs-calibration`. It refuses anything else.

Every data check the release has runs in step 1: some in the builder, which
records them in `build_record.json` and its reports, and the rest here.
Verification runs its own checks and requires that the builder's passed.
None runs again at upload for a build verified here:

| Check | US | UK |
| --- | --- | --- |
| The build's own checks, run by the builder and recorded in `build_record.json`: verification requires that they passed | yes | yes, including the spine's and the calibration's check reports (`spine_gates.json`, `terminal_gates.json`, the report of the checks after export) and Universal Credit coverage |
| Checks after export, on the written dataset: the reform-coverage smoke test, reform validation and demographics ([Post-export scoring](us-release-build-rule.md#post-export-scoring)) | yes | the release's checks on the finished dataset (`release_cut_gates.json`) |
| Reform validation present, complete and for this build and release | yes (`--allow-incomplete-reform-validation` overrides) | yes |
| Comparison with the release's current build | `tools/score_us_release_head_to_head.py` | `score_vs_reference.json` ([The comparison build](#the-comparison-build)) |
| Progress uploads to the staging repository all arrived | yes (`--allow-missing-staging` overrides) | yes (`--allow-missing-staging` overrides) |
| The data checks the release contract used to run at upload: the critical targets, source coverage, stored inputs | yes | |
| Universal Credit coverage: claimant benefit units and spend in Great Britain within 10% of the figures the build calibrates to (`uk_universal_credit_coverage`, run in the national calibration) | | required passed |
| The spine's geography binding, its area definition recomputed from the three conditioned supports, and its resource and stage artifact pins held to the checkout's | | yes |

Before any check runs, the UK verification refuses a reform validation that
is missing, incomplete or for another candidate or release. A US build that
fails a check is refused, unless it is certified into the evidence release:
with `--evidence-release`, every failure must have an owner issue, first in
`--evidence-failure-owners` and then in the standing register
`evidence_failure_owners.json`, and the failures go into the release
manifest's `known_failures`. The evidence release, `microcosm-us-2024-evidence`,
is never the US default. The US-only options (`--evidence-release`,
`--evidence-failure-owners`, `--no-staging`, `--staging-run-id`,
`--staging-dir`, `--allow-incomplete-reform-validation`, `--ledger-facts`,
`--reference-build`) are refused for a UK build. A US build is compared with
the release's current build unless `--reference-build` names another listed
build; `--ledger-facts` names the feed the build was calibrated with.

**The UK's check groups and modes.** Each entry of the UK check file,
`uk/checks.json`, names its check group, `build` or `promotion` (every check
is in `build` today). `--checks enforce`, the default, runs every check and
stops at the phase whose blocking checks failed; `--checks report` runs
every check and records each result without stopping; `--checks skip` runs
none. `--checks build=report` sets one group's mode; a group set twice is
refused. `--checks` is refused for a US build until US builds write the
verification report too (tracker task 7b · 11). In every mode the command
writes the verification report. It assembles the release directory only
when every group ran in `enforce` mode with none failed: a failed enforced
check stops it after the report is written, and a `report` or `skip` run
exits 0 with the report alone.

**What it writes.** The release directory, `releases/<release>/` in the build
folder, holding:

- for a UK build, `verification_report.json`, of kind
  `microcosm_verification_report`: the release, the build, the tier, the
  national dataset's file name, SHA-256 and size, the check file by the
  SHA-256 of its bytes and its two entry digests, the commit that verified
  and the commit that built, the files changed between them, the build
  record's SHA-256, each check report by file name and SHA-256, the reform
  validation, the comparison and its report, the override options it was
  given (`overrides`), each check group's mode and verdict, each check's
  result, and a `uk` part;
- for a US build, `release_certification.json`, of kind
  `microcosm_release_certification`: the same identity, dataset, commits,
  build record, check reports, reform validation, comparison and overrides,
  the tier (`certified`, or `evidence` for the US evidence release) and a
  `us` part;
- the release manifest and the build manifest, which list the report or
  record and every check report with its SHA-256;
- the check reports themselves.

The build manifest also records that the build's checks ran
(`build_checks`: the build, the command and the overrides), so upload does
not run them again. A UK build's verification ends, when every group passed
in `enforce` mode, by assembling the release directory
(`tools/assemble_uk_release_dir.py`) and printing the assembly's summary.

**Verifying at a later commit.** Both countries record the files changed
between the build's commit and the verifying commit
(`changed_since_build`). US certification refuses a later commit unless the
commits between change only tests and their helpers (the root `conftest.py`
included), docs (`docs/`, `LICENSE`, and Markdown or reStructuredText outside
the packages' sources), changelog fragments and the standing evidence owners
register; any other change needs a new build. Route A certifies in the
build's own worktree; certifying at a later commit is done by hand from a
checkout of that commit. UK verification refuses no change between the two
commits; it only records them. The UK builder verifies at the build's own
commit, since it names each build folder after the checkout's commit.

**When verification refuses.** A failed check writes the reason and stops; a
UK build's verification report is written first.
A US certification that refuses at its final checks, after the manifests
were written, keeps both manifests and records the failure in the build's
`certification_failures.json`, so certification is not rerun; upload then
records the build's checks itself, with the overrides it is given
([Step 2](#step-2-upload-and-promotion)).

### How the check reports are tied to the build

No step signs anything or needs a key. Each check report and the
verification report (for a US build, the certification record) are tied to
the build by SHA-256 digests:

- the verification report or the certification record names each check
  report's SHA-256
  (`checks.<name>.sha256`), the comparison report's
  (`comparison.report.sha256`) and the reform validation's
  (`reform_validation.sha256`), by file name;
- the release manifest lists the record and each of those files with its
  SHA-256, and the release contract refuses a release whose manifest omits
  one;
- at upload the release contract compares each listed file's bytes with its
  digest, and the record's `dataset.sha256` with the SHA-256 the release
  manifest records for its national dataset (`default_datasets.national`).

So anyone can resume or verify a build that someone else started. The
digests show that the files are the ones the build wrote and verification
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
For a national build verified by `tools/verify_build.py`, upload runs no
data check: verification ran them, and the build manifest's `build_checks`
record says so. Upload still runs the full release contract, data checks
included, for a build without that record (an older build, or a US build
whose certification refused at its final checks), for a UK dense (local-area) build,
and for a US source enrichment or compatibility recertification
([the release contract](release-contract.md)).

```bash
# check the release contract, run the simulation and list what would be
# uploaded; reads nothing from the Hub and starts no emitter
uv run microcosm-publish-release-build <build folder>/releases/<release> \
  --repo-id <repository> --artifact-root <build folder>/artifacts --preflight-only

# upload, without making the build current
uv run microcosm-publish-release-build <build folder>/releases/<release> \
  --repo-id <repository> --artifact-root <build folder>/artifacts

# later, after review: make the uploaded build current
uv run microcosm-promote-release-build <repository> <release> <build>
```

The repository is `policyengine/populace-us` for the US and
`policyengine/populace-uk-private` for the UK. The builders print the exact
commands: Route A in `ROUTE_A_DONE.json`, and `tools/run_uk_cut.py` at the end
of a run (with `--publish` it uploads the build itself, never making it
current; a rerun uploads nothing once `releases.json` lists the build).

Upload a UK build from a checkout at the build's own commit. On every
upload the UK part of the release contract compares the verification
report's check-declaration digests and scopes with the uploading checkout's
pins, and those pins change often on `main`, so an upload from a newer
checkout can be refused with an error that names only scopes and digests.
The UK builder's `--publish` uploads from the build's own commit.

**What upload checks**, before the emitter takes the build (the release
contract lists every refusal in order, in
[Step 2](release-contract.md#step-2-upload-and-promotion)):

1. The build is not a smoke run's output; for a build without a
   `build_checks` record, its reform validation is complete and its
   progress uploads arrived, unless overridden; and neither
   `HF_HUB_OFFLINE` nor `TRANSFORMERS_OFFLINE` is set.
2. No `latest*.json` pointer file is left in the repository.
3. For a US build whose certification refused at its final checks, the
   build's checks, recorded with the overrides given (below).
4. The release contract
   ([C1](release-contract.md#c1-the-release-manifest-and-certification)):
   for a build verified by `tools/verify_build.py`, only the checks that
   are not data checks: the required files are present, the release manifest
   and the build manifest agree, the verification report or certification
   record matches the
   release, the build and the dataset, every listed file's bytes match its
   SHA-256, and the repository is the one the release manifest names.
5. For a compatibility recertification, that its parent build is published;
   for an annual build, that its base build is published.
6. A basic simulation (`microcosm.build.release_simulation`) of each of the
   build's dataset files (each projected year's file for an annual build):
   a baseline for the year the file stores, on 2,000 households drawn at
   random with a seed fixed in the code, their weights scaled to the file's
   total weight. It runs in a throwaway `uv` environment with the model
   package, policyengine-core and Python (major and minor) versions the
   build records; a compatibility recertification uses the versions its
   loader receipt tested. It computes the weighted totals of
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
directory.

**The collector.** Every change to `releases.json` that leaves the release
with a current build tells the collector (a change that leaves none sends
nothing, `NO_CURRENT_BUILD`): an
upload submits the build's calibration diagnostics and its manifests, which
name the build it made current with `--make-current`; a promotion, including
one that makes an older build current again (there is no separate rollback
command), and a withdrawal
(`microcosm-withdraw-release-build <repository> <release> <build>`, which
refuses the current build and never changes it) submit `releases.json`
naming the release's current build after the change. The
command waits for the collector to accept the submission and prints its
status; a collector that receives nothing or turns it down is a warning and
never fails the change. Upload with `--make-current` makes the build current
without the `load` check a promotion runs after the change, and
in the same commit; use it only when the release's owner has agreed.

**A build whose certification refused at its final checks.** Its build
manifest has no `build_checks` record, so upload runs the release contract
in full, data checks included, records the checks with the overrides given
(`--allow-missing-staging`, `--allow-incomplete-reform-validation`) plus the
record's own, and only then uploads. For a build whose checks did run at
certification, both options are refused.

## Step 3: .py's certification

policyengine.py serves a build only once its bundle pins it. That pin is a
pull request in PolicyEngine/policyengine.py, made by policyengine.py's own
`certify-data`, which checks that the published build loads and runs under
the bundle's model and core versions. This step belongs to policyengine.py
and checks compatibility only; it does not check the data again. A build need
not be current to be pinned: the certificate pins one build, read from its
folder at the Hugging Face commit that published it
(`hf://dataset/<repository>@<commit>/releases/<release>/<build>/release_manifest.json`).

**US.** Run policyengine.py's `certify-data` from a policyengine.py checkout,
as policyengine.py's own docs describe. Microcosm has no helper for it.

**UK.** `tools/certify_uk_cut_in_policyengine_py.py` does the mechanical part
on a new branch from policyengine.py's `main`:

```bash
uv run --no-sync python tools/certify_uk_cut_in_policyengine_py.py \
  --national-build uk-frs-calibration-attempt-<ts>-<id> \
  (--dense-build <local-area build> | --keep-regional-release | --area-coded-national-uri <uri> | --drop-regional-release) \
  --pepy-repo <your clone of PolicyEngine/policyengine.py> \
  [--national-data-commit <commit>] [--dense-data-commit <commit>] \
  [--max-load1 <load>] [--min-free-gb <GB>] [--push --open-pr]
```

Builds are named as `releases.json` names them: the national build in
`microcosm-uk-2024-25-national` and the local-area build in
`microcosm-uk-2024-25-dense`. Each build is certified from its folder at the
commit that published it, which the script asks the Hub for: the last commit
of the build's `release_manifest.json` on `main`, since a build folder never
changes. To pin another commit that holds the folder, such as the `commit`
that `microcosm-publish-release-build` printed, pass `--national-data-commit`
or `--dense-data-commit`: a full 40-character commit in `main`'s history.
`--keep-regional-release` reads the local-area build at the folder and commit
the current bundle pins. `--resume-worktree` continues an earlier attempt's
worktree, and refuses one whose modified bundle pins another national commit
or routes regions elsewhere than this run would (including nowhere), because
the first attempt's rewrite already moved the constants to its own builds.
The policyengine.py base (`--base-ref`) must read
builds in their own folders (`read_build_folder`, policyengine.py#683); a base
without it refuses before anything is downloaded.

Each heavy step first checks the host: 55 GB of free disk by default
(`--min-free-gb`), and no load limit unless `--max-load1` sets one.

Before writing anything, it refuses:

- a build another writer is already certifying: an open pull request that
  names the build, or any open pull request or branch whose name contains
  `certify-uk-<id>`. If it cannot read either listing, it refuses;
- a build that `releases.json` at `main`, downloaded afresh, does not list or
  has withdrawn;
- a manifest that names another release or build;
- a local-area build made with another policyengine-uk, naming the routes
  ([UK local-area builds](#uk-local-area-builds)), and a kept local-area
  release in `populace-uk-private` that is not a build in its own folder.

Then it runs, in order: `certify-data` at the national build's own model,
with each build's folder manifest at its commit (the certificate follows the
bundle's shared core pin, `core_binding: bundle_pin`; `--core-version` binds
it to one core instead); `uv lock` and `release_lock.py`;
`generate --include-tros`; policyengine.py's certified-constant rewrite plus
the local-area build's name and commit; the household snapshots;
`check --published-spm --include-tros --strict-tros`; the Universal Credit
floor; and the tests. It commits, and pushes and opens a draft pull request
only when asked. The pull request body lists what needs a person: the
Universal Credit floor acceptance, any dataset overlays certification
dropped, warnings and failing tests.

The commit and the pull request body credit only the git identity that
commits. An agent session adds its own credit with
`--co-author "Claude Opus 5.5 <noreply@anthropic.com>"` (repeatable) and
`--pr-body-footer "🤖 Generated with [Claude Code](https://claude.com/claude-code)"`.

## UK local-area builds

### The dense spine

The UK local-area release's spine carries 15 geographic copies of every
household (microcosm#931), so it needs far more memory than the national
build's one-copy spine. `dense-spine` builds only that spine, on a machine
large enough for it; the local-area calibration then runs wherever the
spine's files are copied to.

```bash
cd <clean checkout of the commit to build>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
uv run --no-sync python tools/run_uk_cut.py dense-spine --label k15
# a pushed commit not on main also takes --allow-off-main '<who agreed and why>'
```

It refuses a host that may use less than 72 GiB of memory before it fetches
anything (`--min-memory-gib` lowers that floor). The figure is the machine's
physical memory, or a container's or control group's limit where that is
lower, and the check says which. The spine build holds the same floor
itself. It fetches every input but
the Chronicle artifact, then checks the checkout, the environment, the
registers' expiry dates, the memory floor again and 400 GB of free disk
(`--min-free-gb` changes it). It needs no emitter, comparison build or upload
access, and its telemetry stays local. It writes:

| Path | Contents |
| --- | --- |
| `cuts/<label>-<sha9>/dense-spine/` | the spine H5 with its `.sha256`, `.build.json`, `.spine_gates.json` and `.hmrc_replay.json` side files, and the checkpoint store a resumed build reads |
| `cuts/<label>-<sha9>/dense-spine-profile/stage_profile.json` | each graph node's peak memory and wall-clock time, and the failure message of a node that fails |
| `cuts/<label>-<sha9>/dense-spine-handoff/` | hard links to the files a local-area build binds, and to the profile |

The command resumes: a finished spine is not built again, and an unfinished
attempt stays until `--retry-spine` moves it and its profile aside. Once the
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

The first full-sample spine at 15 copies (24 November 2026) peaked at 68.4
GiB of memory, its stage nodes took 2.7 hours in all, and its H5 is 6.9 GB:
build it on a machine with more than 64 GiB of memory, and 96 GiB or more
leaves room for the rest of the system. The profile records each build's own
figures.

### When the national build moves to a newer policyengine-uk first

policyengine.py routes constituency and local-authority runs only to a
local-area build that covers the certified policyengine-uk. A local-area
build takes hours, so a national build can move to a newer policyengine-uk
before a local-area build on that version exists. There are four routes:

1. **Ship together.** Build a local-area build on the same version, from a
   15-copy spine built as a release candidate ([The dense spine](#the-dense-spine)).
   This is correct but slow.
2. **Keep the older local-area build, recorded as a mismatch.**
   policyengine.py accepts this only with audited evidence
   (policyengine.py#699). Area results are uncertified either way: the
   certificate covers the national dataset only (policyengine.py#685).
   policyengine-uk loads an older file under a newer
   model, skipping stored columns the model no longer defines; inputs added
   since take their defaults in area runs, and the mismatch record lists
   them. National figures are unaffected, but an area breakdown of a reform
   that works through any of those inputs would be wrong. Pass
   `--accept-regional-model-mismatch "<who accepted it and why>"`,
   `--audited-by "<who ran the audit>"` (it appears in policyengine.py's
   public bundle) and at least one `--regional-limitation "<text>"` to
   `tools/certify_uk_cut_in_policyengine_py.py`. It then downloads every
   local-area H5 from the build's folder at its commit, checks its SHA-256,
   runs policyengine.py's `scripts/audit_regional_input_surface.py` in the
   certification worktree, and refuses evidence that is not relative to the
   build (schema 2) or that drops a stored column. There is no override for
   a dropped column. The audit and `certify-data` need `uv` and PyPI.
3. **Drop routing.** The simulation service then cannot serve the UK
   default's constituency and local-authority runs.
4. **An enhanced-FRS release that claims the version.** This needs a new
   uk-data release.

Routes 3 and 4 are not recommended. The release's owner chooses the route.

## Builds made before `tools/certify_build.py`

`tools/certify_build.py`, now `tools/verify_build.py`, replaced `tools/certify_us_national_build.py` and
`tools/certify_uk_release_cut.py`, and the UK build folder moved to the
common layout at the same time. So:

- A UK build folder from before (the dataset and its reports in `national/`)
  is never resumed at a newer commit, because the builder names each build
  folder after the checkout's commit, and `tools/verify_build.py` refuses
  it. Certify it with the tools of its own commit, from microcosm#1875
  onwards.
- Upload still accepts, until the release's owner says none remain, the
  records those tools wrote: a US release with no `release_certification.json`
  whose two manifests carry a `certification` block, and a UK record of kind
  `uk_release_certification` at schema 4. A UK record older than schema 4
  must be built again.
- Upload also accepts the certification record, `release_certification.json`,
  that `tools/certify_build.py` wrote for a UK build before tracker task
  7b · 10 renamed it `tools/verify_build.py` and replaced that record with
  the verification report.
- Builds already uploaded stay usable for comparison whichever record they
  carry.
