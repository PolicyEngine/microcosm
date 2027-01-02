# Microcosm agent guide

Agent-operational notes only. The [README](../README.md) covers usage and release
operations; [DESIGN.md](../DESIGN.md) is the architectural authority. On any
conflict, executable configuration (pyproject.toml, `.github/workflows/`,
`tools/`) and DESIGN.md win over this file.

## Layout

uv workspace monorepo. Shards live in `packages/microcosm-<x>/` and import as
the PEP 420 namespace `microcosm.<x>`: `frame`, `fit`, `calibrate`, `build`,
`data`. There is no top-level `microcosm` package directory — never add an
`__init__.py` to the namespace root.

## Check for related work first

Before you start a model change, a source or calibration fix, or an analysis that uses a build,
search PolicyEngine's open and recent issues and PRs for the same program, source or code:

```bash
gh search issues --owner PolicyEngine "<program, source or stage>" --limit 30
gh search prs --owner PolicyEngine "<program, source or stage>" --limit 30
```

Search the program's name, the source (for example SIPP, SCF or ASEC), and the stages and
variables you plan to change. Search the whole organization, not only this repository: an
estimate of the same policy can live in policyengine-us or policyengine-app-v2. Check team
Slack threads and meeting notes where you can reach them.

When a colleague's work estimates the same policy or changes the same stage:

- Tell the person you work for before you start.
- Agree with the colleague, on their PR or in Slack, who owns which piece.
- Use the same Microcosm build and policyengine-us version before either estimate goes out.

Avoiding a merge conflict is not enough. Two PolicyEngine numbers for one policy confuse
readers, even when the code merges cleanly.

## Commands

UK builds write and stage their graph's Orrery inputs (the compiler schema,
the execution overlay and linked upstream files); Microcosm makes no Orrery
document and no build uploads its graph. The staged bundle submits the inputs
to the collector, which builds the Orrery graph files, through the separately
installed `microcosm-emitter`, which the build starts through
`microcosm-emitter-interface`; see [UK graph inputs](orrery-publication.md).
Staging run files and staged dataset bundles go through the same emitter. No
new producer secret is required. Keep graph-input and staging tests
independent of the run viewer and the collector; use synthetic files and
fake HTTP.

```bash
uv sync --all-packages   # set up the whole workspace
uv sync --all-packages --locked --extra us  # US engine environment
uv sync --all-packages --locked --extra uk  # UK engine environment
bash tools/run_engine_free_tests.sh  # complete engine-free test category
bash tools/run_engine_free_tests.sh 2  # the files of engine-free's CI shard 2
uv run pytest <path>     # focused test while developing
uv run ruff check .      # lint
```

Each country keeps its own policyengine-core pin (#1086). The extras that
install policyengine-us pin the engine and core the next certified US build is
built with (policyengine-us 2.145.3 on core 3.36.1), and the extras that install
policyengine-uk pin core 3.34.10, the core the UK builds run on; without that
pin uv would lock both sides to the US side's core. No environment can hold both
engines: uv refuses any sync that asks for an extra that installs
policyengine-us (`microcosm-build[us]`, `microcosm-data[us]` or
`microcosm-frame[policyengine]`) together with one that installs
policyengine-uk, such as `uv sync --all-packages --extra us --extra uk`
or `uv sync --all-packages --all-extras`. To keep both countries set up, point
`UV_PROJECT_ENVIRONMENT` at a separate directory outside the checkout for each.

PR CI (`.github/workflows/test.yml`) has `lint`, `engine-free`, `engine-us`,
`engine-uk`, `integration-uk`, `wheels`, and `installed-emitter` jobs, plus the
`select-countries` orchestration job and the `ci` job. The same workflow's
`engine-uk-after-merge` job runs on pushes to `main` only, after merge.
A second workflow, `.github/workflows/us-chronicle-feed.yml`, rebuilds the US
facts feed when a pull request changes its pin, scope or build tool. A third,
`.github/workflows/staged-bundle-cleanup.yml`, runs every day from `main` and
deletes expired staged bundles from the US, UK and BE staging repositories
([staged bundles](staged-bundles.md)).

`ci` gives the `main` ruleset one check that covers the country jobs. It fails
unless every other job passed, or skipped because `select-countries` succeeded
and reported `false` for its country, or skipped because it runs after merge
and the run's event (`GITHUB_EVENT_NAME`) is not a push. A skipped matrix job
reports under its unexpanded name, so a ruleset cannot require `engine-us` or
`engine-uk` by name. The ruleset also names `lint`, `wheels`,
`select-countries` and `installed-emitter`, and the two legs of `engine-free`
shard 1, `engine-free (3.13, 1)` and `engine-free (3.14, 1)`, which run the
plan's own tests. It leaves the other `engine-free` shards to `ci`. When `engine-free`'s matrix changes, change the
ruleset too, because a leg's check name holds its Python version and shard.

The workflow runs on a pull request only when it targets `main`. Retargeting a
pull request to `main` starts no run, because GitHub reports a base change as
an `edited` event, which the workflow doesn't run on. After a stacked pull
request retargets, push a commit or close and reopen it, then merge once its
checks pass.

The plan names the jobs the selection may leave out: each job whose test
groups all need the same country's engine. It also names the jobs that run
after merge: each job whose test groups are all marked `after_merge`. Such a
job's `if` is `github.event_name == 'push'` and it needs no selection; `ci`
needs it, so a push must run it, and `require-results` passes its skip on any
other event. The lint job runs
`tools/ci_test_plan.py verify-workflow`, which parses the workflow with PyYAML
and refuses:

- two keys that PyYAML reads as one, a merge key (`<<`), and U+0085, U+2028
  or U+2029, which YAML 1.1 reads as line breaks and YAML 1.2 doesn't;
- a job outside the plan, a plan job the workflow lacks, and a job whose `if`
  differs from the one the plan gives it;
- a job the selection may leave out that doesn't need `select-countries`, and
  a job that needs one the selection may leave out, unless both follow the
  same country's selection;
- a job that needs an after-merge job, unless it runs after merge too;
- a `ci` job that lacks `if: always()`, omits a job from `needs`, or does
  anything but check out the repository and run `require-results` on its
  `needs` context;
- a `select-countries` job that doesn't publish the outputs its `plan` step
  writes;
- a sharded job whose matrix `shard` list is not 1 to its shard count;
- `continue-on-error` on any job or step, a step `if` other than `always()`,
  `success()` or `!cancelled()`, and a job-level `name`;
- a workflow `defaults` other than `run: shell: bash`, a job-level `defaults`
  and a step `shell`. GitHub runs an explicit `shell: bash` as
  `bash -eo pipefail`, so a pipe cannot hide a failed command.

The plan's tests in `test_ci_test_plan.py` run the same checks and test the
code `ci` runs. The ruleset reads `engine-free`'s
shard 1 legs without `ci`, so those tests stay in that job, where the split
always puts them in shard 1, and `tools/ci_test_plan.py verify` refuses a plan
that moves them out. After editing the workflow, run
`uv run python tools/ci_test_plan.py verify-workflow`. A pull request's run
takes the workflow and the plan from the pull request's own merge with `main`,
so a pull request that rewrites them can pass itself, and review has to catch
that.

`tools/ci_test_plan.py` is the only authority for test-directory ownership, CI
job assignment, country ownership, US timing-report categories, and
changed-path country selection. Its `TEST_GROUPS` registry defines every valid
test directory and its job, country, engine dependency, integration status, and
optional timing category. Shell scripts, Python executors, and pytest collection
must query that module; they must not maintain another directory, job, category,
or country mapping.

`engine-free`, `engine-us` and `engine-uk` split their test files across
shards: 6, 8 and 3 legs for each Python version (`SHARD_COUNTS` in
`tools/ci_test_plan.py`). The leg with matrix value `shard: <i>` runs the files
`tools/ci_test_plan.py list-job <job> --shard <i>` prints. Each file goes whole
to one shard: files go in order of their recorded seconds, the most first, each
to the shard whose files have the fewest seconds so far. The seconds come from
`tools/ci_test_file_seconds.json`, and a file the table lacks counts as its
job's median recorded file, or as one second when the table records none of the
job's files. `test_ci_test_plan.py` always goes to shard 1. Before it lists a
shard's files, `list-job` refuses unless the shards together run each of the
job's files exactly once and no other file (`shard_assignment_errors`, which
`verify` also runs), so every leg checks the whole split, as policyengine-us's
`check_plan` does. No job reads the legs' results beyond their pass or fail:
`ci` fails unless every leg passed, and each leg's pytest exit code covers its
tests. Each leg's runner passes pytest `--junitxml`, which writes below
`test-reports/` each test's seconds, and the leg uploads that directory, even
when a test failed. To refresh the table from a run's reports:

```bash
gh run download <run id> --pattern '*-shard-*-python-*' --dir shard-reports
python3 tools/ci_test_plan.py record-file-seconds shard-reports
```

`record-file-seconds` finds each test case's file from the class name pytest
writes, the node ID's path with dots for slashes, as policyengine-us's
`file_of` does.

Each ordinary behavioral job has a Python 3.13/3.14 matrix and reports the 25
slowest tests. The engine-free job installs no country extra, runs every
engine-free test across its shards, and distributes each shard's files across
four pytest workers (the
runner's four vCPUs) with `--dist loadfile`. It passes
`--freeze-objects-between-files` (`test_support.freeze_objects_between_files`,
which the root `conftest.py` registers): each test file starts by collecting
garbage and freezing every object still alive (`gc.freeze()`), so a full
`gc.collect()` during the file scans only what the file created rather than the
roughly 2.7 million objects a worker holds after collecting the tests, mostly
packaged country specs. While the option is on, `gc.get_referrers()` and
`gc.get_objects()` unfreeze every object before they list, so a test that asks
what still refers to an object also sees caches created before its file.
Changed-file selection only controls the more resource-intensive country jobs.
A documentation-only pull request selects neither country; a US-only or UK-only
pull request selects that country; shared, mixed, unknown, or empty changed-path
sets select both. Below `tools/`, the rules for documentation, test groups and
the country runtime packages run first. A file there that none of them claims
belongs to a country when its file name holds that country as a whole word and
the other country's letters appear nowhere in its lower-cased path, and takes
the `shared` scope otherwise. Main pushes select both without querying the
pull-request API.
The UK integration job follows the same UK selection as the ordinary UK engine
job.

The US engine job runs contract and scenario categories in small pytest
processes and each complete workflow module in its own fresh pytest process,
with at most two processes active at once. Its runner
(`tools/run_engine_test_categories.py`) starts them in order of their expected
seconds (`expected_file_seconds` in `tools/ci_test_plan.py`), the longest
first, so a long workflow file runs beside the rest rather than after them;
after a process fails it starts no other. A workflow module of many slow tests
sets a floor under its shard's time, so split one that takes much longer than
the others into files a shard can run side by side, as
`test_us_post_export_scoring*.py`, `test_us_acs_local_materialize*_chunks.py`
and `test_us_jct_reform_batches_part_*.py` are. Process exit releases country-engine state after every workflow
file rather than retaining it across the suite. The UK engine job and UK
integration job remain serial. Shell orchestration lives in versioned scripts
under `tools/`; the workflow invokes those scripts directly. Country jobs
install only their own extra and run only their registered directories. Native
numerical libraries receive one thread per process. The US runner writes JSON
and Markdown timing reports with overall, category, process, file, and
individual-test timings; CI publishes the Markdown report in the job summary
and uploads both files as artifacts. The wheels job builds each wheel once and
compares its archive with its source tree; it does not repeat behavioral tests.
Ordinary behavioral jobs pass `-v --tb=short --maxfail=1 --durations=25`, so each job log
names tests as they run, prints a concise first-failure traceback, and reports
its 25 slowest tests.

Every behavioral or cross-language compatibility assertion must be a pytest
test in a directory registered by `TEST_GROUPS` and must run through that
category's existing workflow job. Supporting programs and data may live under
`tools/`, but they do not receive separate workflow jobs.
`tools/ci_test_plan.py verify-workflow` allows only registered test jobs and
the explicitly declared orchestration, lint, wheel-building, and
aggregate-result jobs. Add a test category to `TEST_GROUPS` before its
executor; do not create a separate selection system, test workflow, or
single-purpose behavioral test job.

Microcosm makes no Orrery document, so no test runs Orrery's parser and the
engine-free job installs no JavaScript dependencies; the collector validates
the documents it projects.
`packages/microcosm-graph/tests/engine_free/shared/test_graph_no_orrery_projection.py`
checks that the graph package keeps no projection module or export, and
`packages/microcosm-build/tests/engine_free/uk/test_uk_orrery_inputs.py`
checks the files a UK build registers and hands to the collector.

Workspace tests use an in-memory emitter client by default
(`test_support/microcosm_build/emitter.py`), and the shared fixture refuses to
start the installed command. It also isolates Hugging Face credentials and cache
paths. Build tests inspect `fake_telemetry_emitters`: their events follow the
emitter's documented request-to-event rules, and the run files they were handed
are in `client.hub_files`. Staged dataset bundles are in `client.bundle_requests`;
the fake copies their small files as the emitter does and commits them through
the fake Hub `share_fake_hub` gives it (`bundle_receipts` scripts other answers,
`never_copy` leaves named files uncopied). Its bundles are jobs in a
`FakeHandoverQueue`, which clients standing for emitters on one machine can
share: an identical hand-over returns the queued receipt, and a delivering
client attempts the jobs that are due, the earliest due first, with a wait
that doubles after each failed attempt, as the emitter claims them
(`deliver=False` and `answer_receipts=False` stand for an emitter that took a
hand-over and stopped). Emitter process, persistence and
HTTP-delivery tests belong in microcosm-emitter; do not copy them into
Microcosm.

The `installed-emitter` job is the one place that starts the real emitter.
`tools/run_installed_emitter_tests.sh` installs `microcosm-emitter` at each
release `tools/installed_emitter_releases.py` names (`MINIMUM_EMITTER_VERSION`,
then the newest release pinned in `tools/installed-emitter/requirements.txt`),
each into its own uv tool directory, and runs `installed_emitter/shared/` once
for each; it tests every release even when an earlier one fails. Those tests
start the installed command with `start_bundle_emitter()`, as the UK re-stage
command does (the Hugging Face module only), and send its Hugging Face Hub
requests through `HF_ENDPOINT` to a loopback stand-in server
(`test_support/microcosm_build/stand_in_hub.py`), so the job needs no secret.
Builds switch the emitter's collector submissions on, so the tests' fixture
sends them to a closed loopback port: nothing reaches a collector, and a
build's wait for the collector ends at the first failed attempt.
With Xet turned off, the stand-in takes the dataset through the LFS upload a
real Hub requires for it, with the single-part `basic` transfer. It does not
model Xet, which machines with `hf_xet` use, or the multipart transfer a real
Hub can choose for a large object, so the tested path is that of machines
without `hf_xet`, or with it turned off, for files sent in one part. A request
it has no route for, or that its handler fails on, fails the test. The tests check
what builds rely on in the hand-over (one commit per bundle on the head it
names, `copied_files`, `already_staged`, the recorded error codes and the
version check), not the emitter's own queue or delivery.
`test_installed_emitter_status.py` runs a stage through the US Modal runner's
`_run_stage` against local directories, with the installed command at the
image's emitter path: its tool starts the emitter's telemetry module through
the interface, with no credential, no collector token and a closed loopback
collector address, so the emitter keeps its events and sends nothing, and the
test checks what the runner records from the emitter's `status`, and that the
emitter host has exited before the runner runs it. The runner warns when
the package index has a newer release than the pin; raise the pin in a pull
request then. `tools/installed-emitter/constraints.txt` pins the
`huggingface_hub` release whose requests the stand-in answers; the runner also
warns when a newer 1.x release, which a new emitter install takes, is
published. Change the constraint only together with the stand-in. Run the job's tests locally with
`bash tools/run_installed_emitter_tests.sh <directory for the tool installs>`.

The UK full-build caller sets `close_service_on_finish=False`: reporting an outcome
leaves the emitter running for graph and staging hand-overs, and that caller's
existing `finally` cleanup closes it. Other callers close automatically when they
finish, so they hand over their staging run's final state first.
Keep validation-refused outcomes and structured
failure codes intact when changing the adapter.

New commits to a PR cancel older unfinished CI runs for that same PR.
Each main-push run has a unique concurrency group, so all main-push runs
remain independent and can finish validating their merged changes.
Every workflow job sets `timeout-minutes` (at least 1.5 times its slowest
observed successful run) so a hung job releases its runner from the
organization's shared pool; raise a job's cap when its suite legitimately
grows past it. A job with no observed run yet, such as a newly sharded job,
starts at about 1.5 times its expected leg, and the workflow's comment says how
that was estimated.
Every workflow job runs on `ubuntu-24.04`, and the workflow sets
`UV_MANAGED_PYTHON=1`, so uv downloads its own Python and never takes the
image's. Move every job to a newer image in one pull request.

`load_country_spec("<code>")` loads each packaged country spec once per
process and hands every caller the same immutable object; a `Path` argument is
re-read on every call. A test that patches something the loader itself runs and
then loads a packaged spec by code must call
`country_spec._load_packaged_country_spec.cache_clear()` before and after that
load, or it silently receives the spec an earlier test cached.
`spec_engine.load_bundle` has no such cache and takes about a minute for the
US bundle, so a test that only reads a packaged bundle takes it from
`test_support.microcosm_build.packaged_bundles.packaged_bundle("<code>")`,
which loads each one once per pytest process. Tests about loading, or that
need an independently loaded object, call `load_bundle` directly.

Git exports an absolute `GIT_DIR` to the hooks, `rebase --exec` commands and
shell aliases it runs in a linked worktree, and `GIT_DIR` outranks `-C` and the
working directory. The root `conftest.py` therefore removes, before any test
runs, the variables `git rev-parse --local-env-vars` lists as local to one
repository, less the two that carry `git -c` options, plus the
`GIT_QUARANTINE_PATH` git gives a `pre-receive` hook
(`test_support.git_isolation`), so a fixture's `git init` or `commit` in a
temporary directory stays there. A test that needs one of those variables sets
it itself. New code that runs git against a repository other than its own
should not rely on that, because it also runs outside the suite: drop the
variables from the child environment, as the Modal stage runner does
(`modal_us_stage_plan.git_environment`). Two policies exist for the `git -c`
carriers. The runner and the suite keep them, because git keeps them when it
runs a command in another repository and
`test_support.git_repositories.NO_BACKGROUND_MAINTENANCE_ENV` reaches git
through them. The Axiom adapter's `_git_environment`
(`microcosm.frame.adapters.axiom`) drops the carriers as well, as variables
that carry configuration into the repository git reads. Several older call
sites still run git with the inherited environment.

**Adding or moving tests.** Every `test_*.py` module must live directly in one
of these directories below its package's `tests/` directory:

- `engine_free/shared/`: does not import a country engine and is country-neutral.
- `engine_free/us/` or `engine_free/uk/`: does not import a country engine but
  tests country-specific code or data.
- `engine_contract/us/`: imports the US engine to validate variable, parameter,
  schema, graph, or package contracts without running a representative household
  calculation or a complete data workflow.
- `engine_scenario/us/`: runs one or more small household or entity-level US
  engine calculations without reading or writing a representative-population H5
  file.
- `engine_workflow/us/`: performs H5 I/O, population-scale adaptation, static
  aging, fiscal refresh, release preparation, scoring, or another complete data
  workflow. Every module in this category runs in a fresh pytest process.
- `engine/uk/`: imports or executes the UK engine.
- `engine_after_merge/uk/`: imports or executes the UK engine but is too slow for
  every pull request; runs through the `engine-uk-after-merge` job on pushes to
  main only, after merge.
- `integration/uk/`: runs serially through the `integration-uk` job with the
  explicit `--run-integration` option.
- `installed_emitter/shared/`: starts the separately installed
  `microcosm-emitter`; runs through the `installed-emitter` job, once per
  installed release, with the explicit `--run-integration` option.

Classify a mixed US module by its most resource-intensive test, or split it when
the tests already have cleanly separable helpers. The directory is the execution
authority. Do not create `both/`, `engine/shared/`, another category, or a
module-local country-engine
`importorskip`, `find_spec`, skip alias, or `requires_*` decorator. Pytest
excludes unavailable engine directories before module import and adds the
registered `requires_us`, `requires_uk`, and `integration` markers from paths.
If one source module contains tests for different environments, split its test
functions between files with the same basename in the appropriate directories.
Move fixtures and helper functions shared by those files to
`test_support/<shard>/`; do not copy their implementations. Use
`test_support.paths.paths_for()` for repository, package, and fixture locations
instead of deriving them from a test module's `__file__`. Keep fixture data in
the package's root `tests/fixtures/` or `tests/golden/` directory.

A test that commits to or fetches into a throwaway git repository keeps git's
background maintenance out of it with the settings in
`test_support.git_repositories`: `["git", *NO_BACKGROUND_MAINTENANCE, ...]` for
git the test runs, or `NO_BACKGROUND_MAINTENANCE_ENV` in the environment for
git the code under test runs (a fetch, say). A helper whose environment
already carries the variables needs no options. Code that strips git's
repository-local variables (`git rev-parse --local-env-vars`, as the Axiom
checkout check does) drops the variables. Without these settings, `git commit`
and `git fetch` can leave a detached maintenance process that removes the
repository's `objects/maintenance.lock` after the command has returned, and a
test that lists or hashes `.git` then fails now and then.

`tools/ci_test_plan.py` recursively enumerates and validates this layout. Run
`python3 tools/ci_test_plan.py verify` after adding, moving, or splitting tests,
and use `python3 tools/ci_test_plan.py describe` to inspect the generated group,
directory, job, country, engine-dependency, integration, and timing-category
table. `--import-mode=importlib`
permits the same basename in more than one
category. Spec identities
(`spec_sha256` pins, seed digests) attest kernel source and locked
RNG-library versions, so they legitimately move when main changes an attested
module or dependency. CI tests the merge ref, so merge main and re-pin rather
than hunting for an environment leak. Editable installs hide packaging breaks;
if you touch packaging, build wheels locally before pushing.

For an intentional US source-stage change, regenerate the release input
coverage manifest with `tools/build_us_release_input_coverage_manifest.py`,
then follow the bundle/pin/coverage sequence documented in
`tools/repin_us_spec_engine_contracts.py`. The repinner derives frozen source
hashes, compiler field inventories and their test expectations; its `--check`
mode refuses drift. Full bundle generation needs the US engine environment.
These commands do not rebuild survey data or certify a release.

The `integration-uk` job in `.github/workflows/test.yml` runs the
`integration/uk/` directory serially on Python 3.13 whenever the unified
changed-path selection includes the UK, and on every push to `main`. It skips
documentation-only and US-only pull requests. Integration tests do not run in
the ordinary UK job; they require the explicit `--run-integration` option. The
current test runs the real spine command against the complete committed
synthetic fixture with seed 42, uses `--smoke --staging-local-only`, and writes
only below the runner's temporary directory. The job has
`contents: read`, does not persist checkout credentials, does not reference a
protected GitHub environment, and receives no external writer credential. Fork
pull requests run the synthetic test without secrets. An optional
repository-level `HF_STAGING_READ_TOKEN` permits a separate private-repository
access check. The job invokes `tools/run_integration_tests.sh`, so its shell
logic remains locally executable. Run it locally without the optional
repository access check with:

```bash
HF_STAGING_READ_TOKEN= bash tools/run_integration_tests.sh
```

## The PR-CI / certification boundary

[The release contract](release-contract.md) (C1 to C5) states what the release
validator, the publication commands and the loaders enforce today, and what
version 1 (ARCH-1, cos d1160) asks of every country's releases. Change it, its
golden fixtures (`tools/generate_release_contract_fixtures.py`) and the code
that enforces it in the same pull request. The US national golden freezes the
manifests that the US fiscal-refresh tool's `_build_manifests` writes when the
generator replaces four of the builder's globals and passes only the required
arguments and a staging block: an empty `timing`, a null `ledger_artifact` and
only the four gate entries that the function always writes. A real build adds
its own timing, its ledger provenance, the optional gate blocks and the other
optional blocks its run passes (`base_pool` and `post_export_scoring`, for
example), and the blocks that its gate-evidence files bind, and the golden
freezes none of them. A pull request that changes what
`_build_manifests` always writes, such as `US_RELEASE_GATE_EVIDENCE_FILES` or
`US_DOCUMENTED_ABSENT_INPUTS`, or the layout that `rewrite_release_dir` gives
it, regenerates the fixtures too.

PR CI never receives external writer credentials or touches restricted
microdata. Same-repository runs may receive the optional read-only
`HF_STAGING_READ_TOKEN` in the `integration-uk` job; fork pull requests receive
no secret. Green PR checks mean the code contracts hold — they do **not**
certify data artifacts.
Builds, calibrations, and releases run outside PR CI, need gated Hugging Face
data and credentials, and cannot run from forks. Release publication is a
deliberate human step. The UK national and dense releases, each UK local-area
release that the dataset registry names, the US releases
(`microcosm-us-2024-national`, the US default, `-local`,
`-receipt-donor`, `-evidence`, `-annual` and `-local-annual`) and BE's
releases (`microcosm-be-2025-national` and `microcosm-be-2026-national`)
publish each build into its own folder
through the emitter (`microcosm-publish-release-build`, from
`microcosm.build.release_publication`), which records it in the repository's
`releases.json`; making a published build current is a separate deliberate
call to the same command with `--promote`, except that for the six releases
whose builds are verified (`microcosm-us-2024-national`, `microcosm-us-2024-local`, `microcosm-uk-2024-25-national`, `microcosm-uk-2024-25-dense`, `microcosm-be-2025-national` and `microcosm-be-2026-national`) the build's verification report decides at
upload whether the build becomes current, and a promotion needs
`--forced-reason` where the report does not allow it
([automatic promotion](automatic-promotion.md)); withdrawing one is
`microcosm-withdraw-release-build <repository> <release> <build>`, which sets
its `withdrawn` flag through the same release writer. Each US builder writes its build to
`releases/<release>/`, except the national builder, whose build has no tier:
it builds into `<out>/build/` and stops at `<out>/build_record.json`, printing
the commands that certify the build. `tools/certify_build.py`
chooses the tier (certified, or `--evidence-release`), runs the release's
post-export checks, places the build in that tier's release directory, writes
the manifests and prints both commands (microcosm#1585 item 11). On a UK
national build, in the folder `tools/run_uk_cut.py` builds it in, the same
command runs the UK certification and then assembles the release directory.
Both countries' release directories carry the same `release_certification.json`
(kind `microcosm_release_certification`). The ACS
package stage prints both commands itself.
A spec country's transport build (BE's releases) goes through
`tools/assemble_spec_release_dir.py`, which reads the build's `--out` folder,
writes the release directory with the files the country's release contract
lists (microcosm#1800), and then verifies it, stages it and uploads it, which
makes the build current when its verification report passes. Its checks run in
three parts: `build` is the stage the build's check node (`gates.battery@1`)
evaluated and stored, `national_release` checks the release's source coverage
as the directory is assembled, and `national_promotion` runs in verification.
The command prints one JSON record; when a step fails it exits 1 and names the
command for each step not done, to be run as printed. `--checks
promotion=report` or `promotion=skip` changes the promotion part's mode, never
the build's, and `--no-staging` leaves out the staged bundle only. A build
made before the check node stored its results is refused: build it again. The
builds both BE releases have had since August 2026 came from an earlier
builder, whose diagnostics can't be compared with a new build's, so each
release's first new build is uploaded without becoming current, and a person
makes it current with `microcosm-promote-release-build <repository> <release>
<build> --forced-reason "<why>"`.
`tools/preflight_us_release_gates.py` runs the US national release checks that
need no calibration on the base before a build, and again with the finished
build's `--release-manifest`. The emitter changes
no current build while any `latest*.json` pointer file exists; each
repository's switch to `releases.json` deleted them, and Microcosm neither
reads nor writes them. No release publishes with tags: the tagged publisher
(`microcosm-publish-release`) has been removed, and
`microcosm-publish-release-build` takes only the releases that
`publishes_to_build_folder` names. The UK repository's switch moved the June
2023 UK build into release `populace-uk-2023`, which takes no new builds, and
`populace-uk-<year>-<tier>-k<N>` releases have no publication path. Tests hand release changes to the
in-memory client (`client.release_requests`), which applies them to
`hub_files` with the interface's shared `releases.json` checks. See README
"Releasing & alerts". Before launching a US
release, dry-run it with `tools/dry_run_us_release_gates.py` (or the release
tool's `--dry-run-gates-report`). It replays the release's own input stages and
grades every waiver register on the staged frame before the solve; see README
"Dry-running the release's registers". The step that finishes a build
(US certification, or the UK assemblers) refuses a build that recorded staging
telemetry that never reached its repo (that step's `--allow-missing-staging`
overrides, and the build manifest records it); a build that declared
`--no-staging` needs no flag. Upload takes `--allow-missing-staging` and
`--allow-incomplete-reform-validation` only for a build without that record
(one made before builds recorded their checks, or a US certification whose
final checks refused it after scoring, which keeps its manifests).
`tools/run_uk_cut.py`
([national-build-runbook.md](national-build-runbook.md)) runs a UK national cut's steps in
order from one checkout, each skipped once its outputs exist and verify.
After the comparison with the reference it scores HMRC's ready-reckoner
changes on the candidate (`tools/validate_uk_reforms.py`, reforms in
`microcosm/build/uk/hmrc_ready_reckoner_reforms.json`) into
`reform_validation.json`, which certification schema 4 requires complete and
the assembled release carries. It
fetches each input by its pin; the three conditioned atomic-area supports
come from `policyengine/microcosm-uk-build-inputs`, under the sha256 of their
`sources.yaml` pins. Its `dense-spine` command builds only the local-area
build's spine, three FRS years at 5 copies of each household, records each
step's memory and CPU figures, and prints the upload that hands the spine to
a local-area build elsewhere.
It needs no signing key, checks at its start that `HF_TOKEN` can write the
UK release and staging repositories, and ends every run in verification,
staging and upload (`microcosm-publish-release-build`, which makes the build
current when its verification report allows,
[automatic promotion](automatic-promotion.md)); `--publish` is refused
(tracker task 3.1 · 6). It does not complete a cut today: the national step refuses until the degenerate-surface
register's `household.atomic_area_basis` exclusion applies on the national
line. Never publish or promote artifacts as a side effect of another task. A
UK rowwise run's **staged** bundle
(`staged/<run_id>/` in the UK staging repository, written by the build itself)
is inspection evidence, not a release: it never changes `releases/` or
`releases.json` and is not loadable through the certified loader. The build's
default is to upload that bundle (hundreds of megabytes of licensed microdata)
to the private repository; when you run `microcosm-build-uk`
(`tools/build_uk_full.py`, or its stub `tools/build_uk_rowwise_candidate.py`)
yourself, pass `--staging-local-only` unless the operator asked for a staged
upload.

The versioned Route A driver is `tools/route_a/route_a.sh`; see its
[runbook](../tools/route_a/README.md) for configuration, preserved admission
and release gates, and the Modal-base hand-off. Its release stage enables
staging telemetry by default, obtains the HF credential only in a runtime
wrapper, and accepts `ROUTE_A_STAGING=0` as the opt-out. Every run whose
build mode is not `skip` certifies the build into the national release's
`releases/microcosm-us-2024-national/`, then verifies, stages and uploads it
with the builder's own token, which the run checks at its start can write the
repositories it stages and uploads to (tracker task 3.1 · 6).
`route_a.sh --sample` builds no base: it draws a household sample of the base
H5 `SAMPLE_BASE_H5` names (`SAMPLE_BASE_SHA` pins it) and builds the release
on it with `--sample-receipt`, without staging and with every stage stopped
at the memory budget (24 GiB on a 32 GiB machine by default), then stops at
the build record with
`ROUTE_A_SAMPLED.json`. The build's ID begins `populace-us-2024-sample-`, as
the release requires of a sample build. Certification refuses such a build.
To check that a change leaves the 5% national run's outputs byte-identical,
run `tools/run_us_before_after.py run` at the commits before and after it:
it runs both on one sample with one thread count and compares their builds
with `tools/compare_us_sample_builds.py`. Running it starts two data builds,
so it needs the operator's go-ahead; see the runbook's "Comparing two
commits".

The US fiscal-refresh builder compiles its targets, and its export audit
the export's, and runs its five population-wide input runs in the shared
worker pool when the machine has room, unless
`MICROCOSM_BUILD_ENGINE_WORKERS=serial` (see [the release build
rule](us-release-build-rule.md#target-compilation-in-the-worker-pool) and
[its input runs](us-release-build-rule.md#input-runs-in-the-worker-pool)).
It scores its written H5 in household batches,
with the reform passes in the shared worker pool unless
`MICROCOSM_POST_EXPORT_WORKERS=serial`
(see [the release build rule](us-release-build-rule.md#post-export-scoring)).
Alongside its out-of-sample reports, it writes
`us_ssi_social_security_holdout.json`: the household-weighted share of SSI
recipients also receiving Social Security at ages 18–64 and 65+, compared with
SSA's SSI Annual Statistical Report 2024, Table 9. This held-out diagnostic
never feeds calibration or refuses a release; unavailable measurements are
reported explicitly. The report records the difference between SSA's December
2024 recipient snapshot and the model's positive annual benefits.
It also writes `us_medicare_irmaa_holdout.json`: weighted Medicare Part B and
Part D income-related premium (IRMAA) payers and annual amounts, compared with
the 2026 Medicare Trustees Report's calendar-year rows in Tables V.E3 and V.E4
(microcosm#1206). Both Parts count `medicare_enrolled` people only (Part A
and/or Part B). Part B is
`gross_medicare_part_b_premium_if_enrolled - base_part_b_premium`, because the
base premium is defined for every eligible person. Part D is
`income_adjusted_part_d_premium_surcharge`, which policyengine-us charges every
Medicare enrollee above the thresholds until PolicyEngine/policyengine-us#10115
gates it on Part D enrollment. IRMAA rests on income from two years before
the period. policyengine-us 2.2.1 read that year's inputs, and a single-year
release H5 has none, so a 2024 release on that engine reported
`status: no_payers` (the batched scorer gave exactly that on the certified
`populace-us-2024-spm-20260915` file). The locked policyengine-us 2.145.3
includes PolicyEngine/policyengine-us#10106, which falls back to the earliest
input year, so the holdout now reports payers. A Part with no weighted payer
never reports a Trustees comparison. It is held out the same way: no
calibration row, no release refusal.
It also writes `us_snap_caseload_composition_holdout.json`: the SPM units
receiving SNAP, split by whether they pass the federal gross and net income
tests and the federal resource test, and take-up among eligible units,
nationally and by state at the release's weights (microcosm#647). A unit is
eligible on its December `is_snap_eligible` and receives when its annual
`snap` is also positive: policyengine-core reports a monthly true-or-false
variable for a year as its December value. A unit failing an income test and
the resource test counts under income, as in USDA's shares. Persons are the
unit's `snap_unit_size`, which leaves out the members SNAP excludes. Each
unit's state and weight are the engine's own for the unit
(`spm_unit_state_fips` and the weights on the result), never a household
value mapped to its units, which shares the value out by head count. Units
with `receives_snap`, the survey report the take-up stage anchors on, are
split into those receiving, those eligible with no benefit and those the
engine finds not eligible. The report lists
the states where the share of eligible units carrying
`takes_up_snap_if_eligible`, or receiving, reaches 0.999; the take-up stage's
own diagnostic measures saturation at pre-calibration weights. The national
shares sit beside USDA's estimates in its 2026 proposed rule on categorical
eligibility (91 FR 72454, at 72457 and 72459): 5.4% of participating
households above an income limit and 11.5% above the resource limit alone. It
is held out the same way: no calibration row, no take-up input, no release
refusal. The ACS local release's QA stage writes the same report over every
row of the local file and for each spine apart (`by_spine`), and beside it
`us_snap_state_fit.json`, the calibration's state SNAP rows, target against
fitted (microcosm#1712).
It also writes `us_population_structure_holdout.json` from the written H5
alone (no engine): marital status of people 65+ by sex (ACS 2024 B12002),
people 65+ living alone (ACS 2024 B09021), people receiving Social Security in
total, 65+ and under 65 (SSA Monthly Statistical Snapshot, December 2024,
Table 1), beneficiaries per component against Table 2's benefit types, and the
number of people carrying more than one positive component. It also reports
the share of adults aged 18–59 who worked zero weeks last year in one-person
and multi-person SPM units. The shares exclude adults with unknown work
status and the report counts them separately.
`tools/benchmark_us_zero_weeks.py --person <income-year> <person.csv>`
tabulates the comparison from a complete local CPS ASEC person file.
The release calibrates to none of these, and when the step cannot make a
measurement it records the report as unavailable instead of refusing the release.
`tools/report_us_population_structure.py <h5>` writes the same report for an
already published release.
Before a release rerun, run the small-H5 guard sweep described in
[the release build rule](us-release-build-rule.md#post-export-scoring).
That fixture check is separate from full-export timing and release
certification.
A US national build stops before its post-export checks; certify it with
`tools/certify_build.py <out>` only when it is to be published
(the release build rule's
[Build, then certify](us-release-build-rule.md#build-then-certify)). A build
has no tier: certification chooses it, and `--evidence-release` with an owner
for every failure certifies a build whose release gates failed. It may run at
a later commit than the build's only when that commit changes nothing but
tests and their helpers (the root `conftest.py` included), docs (`docs/`,
`LICENSE`, and Markdown or reStructuredText outside the packages' sources),
changelog fragments and the standing evidence owners register
(`us_runtime/data/evidence_failure_owners.json`). To check
the post-export stages on a written export without certifying it,
subsample it and probe it as
[the release build rule](us-release-build-rule.md#probing-an-export-on-a-household-subsample)
describes (`tools/sample_us_export_households.py`,
`tools/probe_us_post_export.py`). The probe's verdicts are diagnostics, not
certification. To run the release on a 5% sample of a base H5 instead, sample
the base with `tools/sample_us_base_households.py`
([Sampling a base H5](us-release-build-rule.md#sampling-a-base-h5-for-the-5-national-run))
and run the release with `--sample-receipt`
([Running the release on a base sample](us-release-build-rule.md#running-the-release-on-a-base-sample)).
No tier certifies such a build.
Both samplers' tests must stay off `microcosm.build.us_runtime`:
importing that package builds the policyengine-us tax-benefit system wherever
the engine is installed.

The US PUF donor ages to the build year by one declared plan,
`us/puf_donor_aging.json`, before any step reads its levels. A new donor
output needs an entry there (an anchor, an index, a follow rule, or unaged
with a reason), or the donor build refuses the donor. The base and pool tools
read the release's feed with `--ledger-facts` to age it. See
[the PUF donor aging page](us-puf-donor-aging.md).

The UK survey donors (WAS, LCFS, ETB) age to calendar 2024 on the same kernel,
by plans in `uk/donor_aging.json` that each stage names with an
`age_donor_columns` operation and lists as an artifact. A new donor column
needs a group there, or an unaged entry with its reason, or the stage refuses
the donor. See [the UK donor aging page](uk-donor-aging.md).

The US native-SPM-role source-enrichment lane is a separate release type:
`tools/build_us_spm_role_enrichment.py` creates a local candidate from the exact
reviewed BuildP parent, preserving original variables and inherited schema-5
calibration evidence. It does not run calibration or relax schema 6 for ordinary
releases. Each candidate is a build of `microcosm-us-2024-national`, written
to `releases/microcosm-us-2024-national/` with its H5 as
`microcosm_us_2024.h5`. `microcosm.data.source_enrichment` validates candidates
and records actual native-loader compatibility in a separate bundle.
`microcosm-publish-release-build` requires `--parent-h5` and the four tested
country/Core/wrapper/calculator wheels; `--preflight-only` runs the same
contract and lists the files it would publish, with their roles and digests,
without starting an emitter or publishing. Supplying `--parent-h5` or
`--compatibility-wheel` for a build that is not a source enrichment is an
error, preflight included. See
[the source-enrichment runbook](us-native-spm-role-source-enrichment.md).
Root's canonical-model acceptance and publication authorization remain separate
from this producer-native-input receipt. The same release type has a second
reviewed operation, `add_reported_receipt_inputs`. It packages the donor
receipt qualification's child of the pinned national default
(`populace-us-2024-spm-20260915`) with the qualification receipt as its source
evidence. `tools/build_us_receipt_enrichment_release.py` builds the local
candidate, and `source_enrichment.json`'s `operation` selects the lineage. The
contract replays the shared verifier in `microcosm.data.h5_boolean_append`
against both H5 files. The child is a build of its own release,
`microcosm-us-2024-receipt-donor`, which is never the repository's default,
with its H5 as `microcosm_us_2024_receipt_qualified.h5`; the contract refuses
it as a build of the national release. See
[the reported-receipt runbook](us-reported-receipt-source-enrichment.md).

Microcosm no longer makes or publishes US compatibility recertifications
(release type `compatibility_recertification`: a published US calibration
build republished byte for byte with a measured claim for a newer
policyengine-us). policyengine.py's `scripts/bundle.py check-compatibility`
replaces them. `microcosm-publish-release-build` and the release contract
refuse one, and `microcosm.data.compatibility_recertification` keeps only
what recognises one. The one published recertification still loads by name.
See [the recertification page](us-compatibility-recertification.md).

Three US release seams refuse a stored column that is lowercase snake_case,
not a variable of the engine the release is certified against, and not in the
reviewed register `microcosm.data.stored_inputs.US_STORED_NON_VARIABLE_COLUMNS`
(microcosm#1026): the fiscal-refresh tool in its batched pre-export gates
(the exact-k ladder lane runs through it), the source-enrichment probe at
certification and on every replay, and the ACS local-area chain's package
stage (`tools/build_us_acs_local_release.py`). A new provenance column needs a
register entry with its reason, bound to its producer in
`test_us_stored_input_register.py`; a renamed engine input needs its live
name. A new US lane that writes a release H5 must run the check where it records
`built_with_model_package` (the release manifest's top level in a build
folder), and bind the verdict into the release: the
publisher runs no engine for a calibration release, so it requires the
fiscal-refresh tool's `stored_inputs.json` and manifest `stored_inputs` block,
and the ACS local-area `stored_inputs` gate, each naming the built-with engine
(microcosm#1034). The ACS local-area package stage also refuses a calibrated H5
on which an SPM unit the built-with engine measures has no classified adult,
and binds the `spm_measurement_composition` gate the publisher requires
(microcosm#1263; `microcosm.build.us_runtime.spm_measurement_gate`).
The same package stage requires complete occupation, industry and
worked-last-year inputs on every final person row and binds that verdict to
the H5 hash. ACS staging checks its preserved ASEC donor before acquisition;
historical donors and staging files missing these inputs must be rebuilt
through the exact ASEC restoration/fiscal carry and native ACS mapping.
The staging builder's `--allow-default-donor-column COLUMN=REASON` accepts
named all-default donor columns and records each one in the staging summary;
it changes no default. It is temporary, from the County Files proof of concept
(microcosm#1647; removal tracked in microcosm#1661): do not use it for the
final County Files build, whose donor is a new national build.
US household ladders carry both `county_fips` (2020 counties for the locked
policyengine-us rules) and `county_fips_2023` (3,144 county-equivalents for
calibration, including Connecticut's nine planning regions). The latter is
registered non-engine metadata. Geography gates require both columns; older
artifacts need the new mapping before they pass. County target joins must
choose the 2023 column explicitly. See [the vintage investigation](us-county-2023-geography.md).
A source-enrichment publisher claim widens the range
consumers accept, not what was checked: the bundle's
`compatibility.claim_measurement` names the one version the probe measured.

The ACS local-area chain produces `employer_sponsored_insurance_premiums` on
its ACS spine itself (microcosm#454): the staging build
(`tools/build_us_acs_multispine_base.py`) transfers it from the donor
release's ASEC observations and holds it to the donor rows' premium per unit
of household mass, and both ESI premium gates run on the staging frame and
again in finalize on the calibrated artifact. A donor built before the
`meps_esi_premiums` stage is refused. Two settings are for diagnostic builds
only: `--allow-esi-premium-gaps` on the staging tool, which records a red
verdict in the staging summary instead of failing, and `--checks report` on the
local-area release tool, which records every failed check in its check results
and goes on (`--checks skip` runs none). Modal staging plans pass neither. The
lane's calls to the ESI gates pass
`allow_transferred_rows=True`; the base build and the fiscal-refresh release
tool keep the default, which refuses any row without the raw ASEC coverage
fields, so do not pass it on those paths. See
[the ESI premium note](us-esi-employer-premiums.md#acs-local-releases).

A US release or release-gate preflight that receives a multispine pool through
`--base-h5` must authenticate its sibling manifest. A current stacked pool
whose own checks failed (manifest status `gate_failed`) is refused by a run
that enforces its checks (`--checks enforce`, the default). A run with
`--checks report` (or `skip`) reads it and carries its full failed verdict into
`release_manifest.json`; such a release is not certified, and nothing it
writes authorizes publication. The exact-k `--pool-manifest` path always
requires a simulation-ready pool. A sealed deny-list in
`microcosm.build.us_runtime.h5_io` refuses known-excluded publications in
every mode while preserving their scoring-only diagnostic path.

`tools/build_us_acs_donor_receipt_qualification.py` is a third local,
non-publishing lane. It takes one of two exact pinned Build P lineage parents
and appends the three reported-receipt inputs current main's ACS transfer
families require (`person.receives_wic`, `spm_unit.receives_snap`,
`spm_unit.receives_tanf`), derived only through the maintained
`us_runtime.cps_carried` producers and the pinned `PAW_TYP` restore. It
replaces `person/table` and `spm_unit/table` with wider record types that keep
every existing field's bytes, adds five attributes per new column, and
rewrites the four pandas column-registration attributes on those two groups;
every other HDF object and attribute is proven exact. It writes a local H5 and
an aggregate receipt and cannot publish, stage or calibrate; its receipt is
build evidence, not certification. Its byte-preservation verifier lives in
`microcosm.data.h5_boolean_append`, so the reported-receipt release contract
can replay it. See
[the qualification note](us-acs-donor-receipt-qualification.md).

The ACS local-area release can build its fresh staging H5 on Modal with
`us-acs-multispine-staging`, then consume its verified H5 and summary through
`us-acs-local-release`; see [the Modal stage runbook](us-modal-stage-runbook.md#acs-multispine-staging).
Its materialize also reads the donor's `us_snap_state_take_up.json`
(`--donor-snap-take-up`, microcosm#1712), which a Modal plan must give as
`donor_snap_take_up`. Modal plans take the settings of a county or district
build; see [County and district builds](us-modal-stage-runbook.md#county-and-district-builds).
Its optional [county calibration rung](us-acs-local-county-rung.md) uses
`--geographies state,cd,county --soi-mode state_county`, the separately
pinned county facts (`--county-facts` and `--county-facts-sha256`;
`us/chronicle_county_facts.json`, microcosm#922) beside the main feed, and
matching county boundaries. On Modal the county facts are the plan's
`county_facts` input. Full runs require all 3,144
county-equivalents and write `county_reliability.json`; the base year is 2024.
County solves use a run-level loss cap of 10 and a per-record weight cap of 5,
configurable with `--county-target-loss-cap` and `--county-max-weight-ratio`
(the pilot also tested 20). Later calibration stages resolve this profile from
the checkpoint's recorded county surface. Ordinary runs retain their historical
solver settings. County grades use source-household ESS; row ESS is diagnostic.
Each delivered County Files year also gets a household measures sidecar
(`tools/us_household_measures.py`) and a schema manifest
(`tools/us_release_schema_manifest.py`); see
[the County Files schema note](us-county-files-schema.md).
`tools/report_us_district_income_poverty.py <h5>` compares a US file's 436
districts with ACS 2024 1-year median household income (B19013) and poverty
(B17001), overall and for each household spine (microcosm#1673). It is a check
outside the loss, with no threshold. No build stage runs it: run it on a local
or published H5, with the engine installed. The H5's root attributes have to
name the 119th Congress's plan; for a file that names none, state it with
`--district-plan 119th_congress` once you know it.

The independent US annual static-aging candidate builder lives in
`microcosm.build.us_annual_static_aging`; it consumes a pinned published parent
and writes local annual H5 files without running the base graph or publishing.
See [the annual candidate guide](us-annual-static-aging.md). Its completion
manifest is build evidence, not release certification.
Optional annual release metadata invokes additional artifact, identity, and
acceptance checks alongside the normal release checks. An annual build of the
tagged layout pins every file to one
`<base_release>-annual-<YYYYMMDDTHHMMSSZ>-<hex8>` tag, so it has no publication
path: a build folder pins no revision, and the tagged publisher, which took
such builds, has been removed. A new annual build is a build of
`microcosm-us-2024-annual` in its own folder, pins no revision and publishes
with `microcosm-publish-release-build`. Qualify source-enrichment bases before
adding annual metadata, in the candidate guide's qualification order.

## Concept schema and engine mappings

`microcosm.frame.concepts` is the engine-neutral content layer; each adapter's
`concept_mapping()` maps it onto that engine's inputs (see
[the ADR](concept-schema-transport-adr.md)). Builds do not use it yet.
Each PolicyEngine mapping (`adapters/policyengine_{us,uk}_concepts.py`) names
the engine version it was reviewed against, and the engine tests compare it
with the committed coverage golden in
`packages/microcosm-frame/tests/golden/concept-coverage/`. After bumping
policyengine-us or policyengine-uk, review the mapping against the new engine,
update its `engine_version`, and regenerate the golden and the readable report
(`docs/concept-coverage/`) in that engine's environment with
`uv run --no-sync python tools/refresh_concept_coverage.py --engine <engine>`.
Axiom mappings are data (`adapters/axiom_concept_mappings/<country>.json`),
checked against the engine-generated input surfaces in
`packages/microcosm-frame/tests/fixtures/axiom_input_surfaces/` (regenerate with
`tools/refresh_axiom_input_surface.py`; it needs a real Axiom engine build).
Group bindings run through `ConceptMapping.encode_groups` on units from
`microcosm.frame.unit_construction`; `encode` still reports them as deferred.
The Axiom engine fails a request that reaches an input it was not given, so a
country pack that binds Axiom modules closes every root input in an input
closure (`build/<cc>/axiom_input_closure.json`, read by
`microcosm.frame.input_closure`), and its test checks the closure against the
committed surface. A change that binds, unbinds or moves a mapping input
updates its closure entry too; the closure test fails until the two agree.

## Root journals are history, not state

The root `PROGRESS*.md`, `FINAL_REPORT.md`, `*_COVERAGE_PROGRESS.md`, and
similar files are session-handoff journals: accurate when written, historical
afterward. Do not treat their "State"/"Next" sections as current truth —
check git/GitHub instead. When a branch carrying such a journal merges,
historicize any currency claims in it ("nothing was pushed", "do not merge",
"in progress") in place with a dated note, so the file cannot mislead later
readers. Adjudicated verdicts belong in `experiments/` or the tracking issue,
with the journal pointing to them.

## Shared constants

Before adding a module-local mapping, enumeration, identifier, or display
label, search for an existing definition and follow
[`docs/shared-constants.md`](shared-constants.md). Human contributors and
AI assistants must import shared static data from its domain-specific constants
module instead of copying it or reconstructing alternate views in consumers.

## Calibration diagnostics JSON Schema

`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/calibration_diagnostics.v9.schema.json`
(what builds publish) and `calibration_diagnostics.v8.schema.json` beside it
(documents published before schema 9) are generated from the models in
`microcosm.diagnostics.schema`. After changing one, regenerate both with
`uv run --no-sync python tools/generate_calibration_diagnostics_json_schema.py`.
A new model validator also needs an entry in
`CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_GAPS` (or the schema-8 list) and a
document in `test_json_schema_v9.py` (or `test_json_schema.py`) that the schema
accepts and the models refuse; the diagnostics tests fail until both exist.

## Check results and verification report JSON Schemas

`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/check_results.v1.schema.json`
and `verification_report.v1.schema.json` beside it are generated from
`CheckResultsV1` and `VerificationReportV1` in `microcosm.diagnostics`. After
changing either model, regenerate both with
`uv run --no-sync python tools/generate_check_results_json_schemas.py`. A new
model validator also needs an entry in `CHECK_RESULTS_V1_JSON_SCHEMA_GAPS` (or
`VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS`) and a document in
`test_check_results_schema.py` (or `test_verification_report_schema.py`) that
the schema accepts and the models refuse. The check values both files carry
are defined once, in `microcosm.diagnostics.check_constants`; import them
rather than spelling them again.

## Review this guide

Update this guide in the same PR whenever the workspace layout, test
commands, or release flow change. If you find it contradicting the repo,
trust the repo and fix this file.

The transport build driver (`tools/build_transport.py`, a shim over
`microcosm.build.transport.cli`) composes a country's graph from its
`transport_graph.json` spec resource and runs it locally: every file it
writes, including its `.graph-store`, lies under `--out`, and it has no
upload or staging path. Its `build-status.json` records the Microcosm
commit, whether a tracked file differed from it, the Python and package
versions and the digest of each JSON spec resource the build ran on, which the
release step reads. Before it opens the store it refuses any link in an
existing store tree (the root, `objects`, `tmp` or a shard), because the
store creates those directories by following links; it does not guard
against links planted while a build is running. Activation checks run before
registry preparation, CREATE or any graph source read. Resource selections
must name a present resource; value and JSON selections must have an
existing path and a non-null selected value. Skeleton JSON selections require
objects; entitlement JSON selections also accept lists. Value selections
reject objects, using the same checks as parameter resolution. Selected JSON
may retain optional null fields. Entitlement resource checks use the factory's
common and selected scenario rows; explicit scenario `nodes` replaces the tier
template, so unused templates contribute no selections. The preflight also
checks the dependent-child age limit, mandatory and selected reference activation
rows, required engine commit and wheel pin presence, and every null scenario
knob. The receipt kernel's shared validator checks the executable receipt
contract's fields, required text, program and exclusion structure, and declared
rates before preparation; checks needing person data, weights or target surfaces
run during receipt assignment.
Tests for it run on the engine-free toy package in
`test_support/microcosm_build/transport_composed.py`. The rules registry checks
module hashes and binds the RuleSpec tree digest. Engine commit and wheel
SHA-256 pins, and the RuleSpec commit for exported trees, are format-checked
caller declarations; installed engine provenance is not checked.
Fresh driver runs write identical HDF5 bytes with object timestamps disabled;
readback keys continue to include the complete container bytes. CREATE's column
inventory is cached by implementation, parameters and source bytes. A cold
build runs CREATE twice (inventory probe and graph execution); warm inventory
lookups hash the inputs without running the probe. Cold `--resume require`
refuses before preparation. Output directories must also be disjoint from a
local `--spec-dir`.
Extensions can wrap a factory in `TransportExtension` to declare additional
sources and ordered checkpoints. Source names must be new; skeleton predecessor
sets must stay identical except for explicit `package_inputs` artifact edges
from extension nodes to a terminal `transport.package@1` receipt and the
battery evidence edges described below. Checkpoints run after calibration and before export,
and must not depend on the exported dataset. Explicit `gate_inputs` artifact
edges may attach required extension diagnostics to a skeleton
`gates.battery@1` node; its existing report edge governs export permission.
Only package receipts and battery nodes may gain these declared artifact
predecessors. `transport_rules_node` supplies
the prepared engine reference and period from the binding, so extensions do
not repeat period values.
An optional `entitlement_graph.json` legacy resource installs the entitlement
extension in both composition and the local driver. Its scenario templates,
bridge parameters, comparison references and receipt connections are described
in [the entitlement declaration contract](transport-entitlement.md).
An optional `precalibration_stages.json` legacy resource lists the rules
bindings whose declared outputs may feed calibration; see
[pre-calibration stages](transport-precalibration-stages.md).
The zero solver requires independent, non-increasing row residuals and verifies
the returned answers after its fixed iterations. Its receipt counts the final
verification. The local differential driver validates call and output identities
before execution and uses canonical RFC 6901 oracle pointers. The golden-08
differential case
(`packages/microcosm-build/tests/golden/nz_golden08_differential_case.json`)
declares the packaged reg 17 base rate, reg 18 cutout, sole-parent gross rate
and S0 Accommodation Supplement calls for one synthetic family. The pinned
Axiom engine matched all five oracle amounts within tolerance, including the
exact NZ$303 weekly payment (see #1606). To run all eight engine cases in
`test_nz_golden08_case.py`, use `axiom_rules_engine` with its dense extension
and set `POPULACE_RULESPEC_NZ` to the pinned RuleSpec tree. After a change
to the NZ spec or the generator, regenerate the case with
`uv run --no-sync python tools/generate_nz_golden08_case.py` and review the
diff. The extract changes only with its pinned oracle files or the extractor:
rebuild it with `uv run --no-sync python tools/extract_nz_golden08_oracle.py
--requests <requests.json> --full-responses <full-responses.json>` from local
copies of the two pinned files, then regenerate the case. For calibration changes,
regenerate the [NZ target inventory](nz-calibration-targets.md) with
`python tools/generate_nz_target_references.py --artifact <pinned Chronicle NZ artifact>`,
then run `python tools/build_nz_transport_graph.py` and
`python tools/build_nz_entitlement_graph.py`. Working for Families counts use
calculated positive entitlement. Keep Accommodation Supplement strictly held
out of calibration. The golden case covers the AS bridge and provides no
certification of the WFF calculations.

UK size experiments use `microcosm-build-uk --release-role dense --dataset-households`
(`tools/build_uk_full.py`; `tools/build_uk_rowwise_candidate.py` is a stub over it)
with the same pool inputs as the dense candidate. The flag changes exported
support, not clone K. Sizes remain candidate-only until their matched comparison
and promotion scorecard are adjudicated; see
[the size plan](uk-dataset-size-plan-355.md).
