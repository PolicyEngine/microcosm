# Running a US build stage on Modal

Epic #956 acceleration item E: heavy US stages should not have to queue on
the one 128 GiB build machine. This runbook covers the smallest working path:
a registered tool run on Modal from a pinned commit, with inputs fetched by
digest and outputs listed with sha256 receipts. Seven tools are registered
(`TOOLS` in the plan module): `tools/build_us_acs_local_release.py` (tool
`us-acs-local-release`, stages `materialize`, `calibrate`, `qa`,
`finalize`, `package`, or `all`), Route A's PUF-support base,
`tools/build_us_puf_support_base.py` (tool `us-puf-support-base`, stage
`all`; see "Route A's base stage"), its current-main rerun registration
`us-puf-support-base-rerun` (same script and stage, with the reviewed current
district crosswalk; see [the 18 October rerun](us-route-a-rerun-20261018.md)),
its default-pool registration `us-puf-support-base-income-2023-2025` (the
rerun's command on income years 2023-2025; see "The default-pool template"),
the ACS multispine staging builder,
`tools/build_us_acs_multispine_base.py` (tool `us-acs-multispine-staging`,
stage `all`; see "ACS multispine staging"), the US head-to-head scorer,
`tools/score_us_release_head_to_head.py` (tool `us-release-head-to-head`,
stage `score`; see "Route A head-to-head (d844)"), and `runner-smoke` (stage
`smoke`), an inline script that proves the run path on any pushed commit (see
"Commands").

Two files do the work:

- `tools/modal_us_stage.py` is the Modal app. It builds the image, stages the
  inputs, runs the tool and writes the receipt.
- `tools/modal_us_stage_plan.py` is its pure half, standard library only.
  It validates plans, builds the argv, sizes resources, hashes and mirrors
  files, and writes and verifies receipts. Unit tests (engine-free):
  `packages/microcosm-build/tests/engine_free/us/test_us_modal_stage_plan_tool.py`
  and, for the base,
  `packages/microcosm-build/tests/engine_free/us/test_us_modal_stage_puf_support_base.py`.
  Staging tests are in
  `packages/microcosm-build/tests/engine_free/us/test_us_modal_stage_acs_multispine_staging.py`,
  and the scorer's in
  `packages/microcosm-build/tests/engine_free/us/test_us_modal_stage_release_head_to_head.py`.

The actual subprocess parser probe is covered by
`packages/microcosm-build/tests/engine_contract/us/test_us_modal_stage_release_head_to_head.py`
in `tools/ci_test_plan.py`'s `engine-contract-us` group. Importing the scorer
loads the US engine through a sibling tool, so this regression runs in US
engine CI.

Nothing here uploads to the Hugging Face Hub, changes `releases.json` or
notifies anyone. The furthest a stage goes is `package`, which writes the
release directory `releases/microcosm-us-2024-local/` onto the runs volume.
Publication stays a human step: the two `microcosm-publish-release-build`
commands that the stage's `package_result.json` records, one that publishes
the build into its folder of the local-area release and one that makes it
that release's current build.

## How a run works

1. **A plan pins everything.** A plan is a JSON file
   (`microcosm-modal-us-stage-plan/1`; example:
   `docs/us-modal-stage-example-plan.json`). It names the tool, the stage, a
   `run_id`, a full 40-hex commit and the branch it was pushed on, and every
   input as `{uri, sha256}`. Options (`soi_mode`, `hh_chunk`, `epochs` and
   so on) and environment overrides (`MICROCOSM_*`, `POPULACE_*`, the
   thread counts `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and `BLIS_NUM_THREADS`, and
   `PYTHONUNBUFFERED`, so a plan can match a local run that set it) come
   from allowlists; an environment variable whose name
   looks like a credential (`KEY`, `TOKEN`, `SECRET`, `PASSW`, `SIGNING`,
   `CREDENTIAL`) is refused even under an allowed prefix. `PYTHONHASHSEED`
   is outside the allowlist, so no plan can set it (see "Route A's base
   stage", Environment). A plan may set `MICROCOSM_TELEMETRY_REQUIRED` only
   to `0` (see item 6), an opt-out that exists only for people outside
   PolicyEngine who run Microcosm without access to the collector;
   PolicyEngine's own plans keep telemetry required. A plan may set none
   of the collector-token variables
   (`MICROCOSM_COLLECTOR_TOKEN`, `MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT`,
   `MICROCOSM_COLLECTOR_ORIGIN`) or the runner's own names for them
   (`MICROCOSM_MODAL_TELEMETRY_*`). Nor may it set
   `MICROCOSM_EMITTER_COMMAND`: the build always starts the image's emitter,
   whose version and collector origin the check and the run verify. Nor may
   it set `MICROCOSM_TELEMETRY_RUN_ID` or `MICROCOSM_TELEMETRY_PARENT_PID`,
   which name the stage's telemetry run, or `MICROCOSM_MODAL_RESOURCES`,
   which names the container's resource class (both in item 6). The runner
   sets the flags for input paths,
   checkpoints and outputs, and a plan cannot pass them. It also cannot pass
   `--allow-dirty`: every run builds from a clean clone. A registered
   option's flag must be a plain long flag with no `=` in it that is neither
   a runner-owned flag nor a prefix of one: the tools parse with argparse,
   whose `allow_abbrev` (on by default) reads a unique prefix such as
   `--allow-geography` as the flag it begins, and `--flag=value` as the flag
   and a value. The plan and the argv refuse any other registration.
   `"nonpreemptible": true` asks for Modal's non-preemptible placement at
   three times the list price (see "Preemption and restarts").
2. **The image is the commit.** It starts from `debian_slim` with Python
   3.14, the minor version the local US builds record (`runtime.python`
   3.14.4 in the #974 build manifest; Modal served 3.14.2). It adds git,
   upgrades `ca-certificates` to Debian's current release, replaces the
   base's pip 25.3 with pip 26.2.2 pinned by its wheel's sha256, and
   installs uv 0.13.4 and, for the runner, `huggingface_hub` with certifi
   2026.10.19 or later: the first releases whose CA lists drop the
   compromised eMudhra roots (https://emudhra.we-have-a-problem.com).
   pip 25.3's bundled certifi still trusts emSign ECC Root CA - G3, and
   `--cert` or `PIP_CERT` would only add to that trust. It then makes a shallow
   clone of the plan's commit from GitHub, checks out the plan's branch name,
   and asserts `HEAD` equals the commit. It then runs
   `uv sync --all-packages --extra us --frozen` against that tree's own
   `uv.lock` into `/opt/venv`, installs the newest `microcosm-emitter`
   release (0.17.0 or later, the oldest a build starts) on its own with
   `uv tool install` into `/usr/local/bin`, checks that
   `microcosm-emitter version` runs, and asserts `git status --porcelain` is
   empty. Emitter releases from 0.10.0 on send telemetry to the collector's
   hostname by default, which stays the same when the collector moves to
   another Google Cloud project. The image sets
   `MICROCOSM_EMITTER_COMMAND` to that command, so a build that starts its
   emitter finds it; the check reports the version and the receipt's runner
   identity records it. An image built for a commit keeps the emitter it was
   built with. The release is written once, in microcosm-build's package
   data (`packages/microcosm-build/src/microcosm/build/minimum_emitter_version.json`):
   the build adapter reads it as `MINIMUM_EMITTER_VERSION`, and the runner
   reads the same file by its path in the checkout. The container has no
   checkout around the plan module's copy (`/root/modal_us_stage_plan.py`),
   so the image adds the launching checkout's file beside it
   (`/root/minimum_emitter_version.json`), and the copy reads that one: the
   check, which runs there, reports the install step the image was built
   with. The install step and its
   `>=0.17.0` floor come from the checkout that launches the app
   (`image_build_commands`, `image_emitter_requirement`), while the minimum
   the build enforces comes from the commit the plan pins, so a launch can
   combine an older checkout's floor with a newer commit's minimum, or the
   reverse. Neither floor has an upper bound, so an image built now installs
   the newest release, which every commit's minimum so far accepts. A test
   checks that both read the one file in one checkout. The
   tool's environment withholds credentials and sets
   `HF_HUB_OFFLINE=1`, so an emitter started there keeps its Hub
   hand-overs local; it sends telemetry with the collector token the launch
   passes (item 6).
   A build that sees `HF_HUB_OFFLINE` hands no staged dataset bundle to its
   emitter at all: it records the bundle as local, and the bundle is staged
   from the workstation once the outputs are copied back.
   A commit that is not on GitHub fails the build. `checkout -B` would put
   any branch name on any commit, so each container also proves the name
   before it runs anything: it fetches the plan's branch from the remote
   (commits only, into a scratch repository) and requires
   `git merge-base --is-ancestor <commit> <branch tip>`. The runner's git
   commands run without `GIT_DIR` and the other variables
   `modal_us_stage_plan.GIT_REPOSITORY_ENV` lists, so they reach the clone
   and the scratch repository alone. The check and the run both refuse a
   plan whose branch is missing or does not contain the commit, and the
   receipt records the tip it was checked against. The
   release tool's `_repo_code_identity` therefore records the real sha and a
   branch that contained it when the stage ran. The runner
   code comes from your checkout, not from the pinned commit, so any pushed
   commit whose tree has the tool can run, including commits older than the
   runner. The receipt records the sha256 of both runner files.
3. **Inputs are verified before the tool starts.** A `volume://` input is a
   path on the `microcosm-us-stage-inputs` volume. Local files go there
   content-addressed, at `cas/sha256/<digest>/<name>`, and the plan refuses a
   CAS path whose digest is not the input's own. An `hf://` input is a Hub
   file at an explicit revision:
   `hf://datasets/<org>/<repo>@<revision>/<path>`. Public repos need no
   token. Each input is copied or downloaded to a stable local path,
   `/work/inputs/<name>/<file>`, and refused on a digest mismatch before the
   tool starts: a volume input is hashed while it is copied, a Hub input
   after it downloads. A Hub revision may be a branch name; the sha256 still
   pins the bytes, so a branch that has moved fails verification.
4. **State lives on the runs volume.** Each `run_id` keeps
   `runs/<run_id>/state/` on `microcosm-us-stage-runs`. That directory holds
   the checkpoints, the calibrated H5, the release root for `package` and
   the stage logs. A stage pulls the state to local disk and runs the tool
   there, since materialize writes a memory-mapped matrix. Each file is
   hashed while it is pulled, and before anything uses the pulled state it
   is verified against the run's latest receipt (by `finished_at`): every
   file the receipt lists, with its bytes and sha256, and nothing else.
   With no receipt the state must be empty. A mismatch means a stage was
   cut short after changing the state, and the stage refuses; start a new
   `run_id`. When the tool exits the state is mirrored back: each changed
   file is hashed while it is copied under a temporary name in its own
   directory and renamed over the old one, and files the tool deleted are
   removed, so a mirror cut short never leaves a half-written file. A file
   the tool did not touch is neither copied nor read again; its digest is
   the one verified when it was pulled. Each file of the state is read at
   most once on the way in and at most once on the way out. A stage may
   name paths the push copies first (the base's output and evidence), and
   may declare that the rest of its state only serves a resume; after a
   clean exit such a stage copies only those paths and hashes the rest
   into the receipt (see "What the push copies" under Route A's base).
   Later stages of the same run pick up from that state. Before
   paying for inputs, a stage after materialize checks that the run's
   `checkpoints/run_identity.json` exists and pins the same staging and
   ladder digests. The tool re-verifies the staging digest itself
   (`_verify_run_identity`).
5. **Every output has a receipt.** `runs/<run_id>/receipts/<stage>-<utc>.json`
   (`microcosm-modal-us-stage-receipt/1`) records:
   - the plan and its sha256;
   - the commit, the clone's `HEAD`, clean state, and the branch with the
     remote tip it was verified against;
   - the sha256 of the runner files and of `uv.lock`;
   - the resource class (with its CPU limit, if any) and placement, the
     exact argv, the return code and wall seconds;
   - peak child RSS and the list-price cost estimate, for this container and
     for every earlier unfinished attempt of the plan;
   - the attempt id and this attempt's share of `max_wall_seconds`;
   - every verified input;
   - the names, never the values, of environment variables withheld from
     the tool (credentials, the container's `PYTHONHASHSEED` if it had
     one, and any git variable `modal_us_stage_plan.GIT_REPOSITORY_ENV`
     lists, such as `GIT_DIR`);
   - `runner.python_hash_seed`: the container's `PYTHONHASHSEED`, what the
     tool's environment carried (always none or `0`; the runner refuses
     anything else before staging), and the value the tool's stage
     interpreters ran with (`0` for the base, whose pinned tool gives its
     stages `0` when it has none; none for a tool that sets no default);
   - the sha256 of the earlier receipts in the run, and the receipt the
     pulled state matched;
   - every file in the state tree with its bytes and sha256, and which of
     them were hashed but not copied to the volume
     (`outputs_not_mirrored`, empty unless the stage's rest is resume
     state).

   - `runner.telemetry`: whether the build had to send telemetry, the
     collector token's expiry and origin (never its value), the collector
     origin the image's emitter reported, and the time the token had to
     last until (`token_needed_until`), and `undelivered_events`: what the
     image emitter's read-only `microcosm-emitter status` (0.13.0 and
     later) reported after the tool. The runner runs it once the tool has
     exited and its output has ended, which happens only after the
     emitter the build started has delivered what it could and stopped. It
     runs without `--event-queue-file`, in the tool's environment without
     credentials or the token, so it reads the file the build's emitter
     kept, and gets at most 60 s (`EMITTER_STATUS_TIMEOUT_SECONDS`). The
     runner never reads the emitter's event queue file itself.
     - `{"runs": [...], "problem": null}`: `runs` is `status`'s list as it
       printed it, one entry per run and producer, with `upload_state`,
       `reason` (the run's `local_only_reason`, or `null`) and
       `undelivered_events`, the events the file still holds. The emitter
       also prunes undelivered events older than 7 days or beyond 100 MiB,
       so 0 means none are held, not that every event was delivered.
     - `{"runs": [], "problem": null}`: no event queue file (exit 8), so no
       emitter kept one in the container, for example a tool that failed
       before it started one.
     - `{"runs": null, "problem": "<one line>"}`: any other exit code, with
       the last line `status` wrote on standard error (exit 2 is an emitter
       without `status`, older than 0.13.0); a timeout; a command that
       could not run; output that is not its list of runs; or runs with a
       field nested more than 32 levels deep
       (`EMITTER_STATUS_MAX_FIELD_NESTING`; `status` prints flat fields,
       and the receipt's indented JSON needs memory that grows with the
       square of the depth). The line has at most 300 characters.

     A `status` failure is recorded only: it never changes the stage's
     status or outcome. The plan's summary and the check have
     `undelivered_events: null`, since no tool has run. A receipt written
     before this change has `null` too.

   A failed stage still mirrors its state, so `calibrate` can resume from
   `weights_latest.npz`, and its receipt says `FAILED`.
6. **Telemetry uses a token made at launch.** The build on Modal has no
   Hugging Face credential, so it cannot exchange one for a collector
   session. Instead, the launch command passes it a collector token that
   only writes telemetry. Nothing is run by hand for it.
   - **At launch, with `--run`.** Before it spawns or calls the stage,
     `tools/modal_us_stage.py` runs this machine's emitter:
     `microcosm-emitter telemetry-token --lifetime-seconds <class timeout + 3600>`.
     It finds the command through `MICROCOSM_EMITTER_COMMAND`, then `PATH`,
     so the launching machine needs `microcosm-emitter` 0.11.0 or later
     (`uv tool install microcosm-emitter`) and a Hugging Face login
     (`HF_TOKEN`, `HUGGINGFACE_TOKEN`, or `hf auth login`) that the
     collector accepts. The launch refuses, launching nothing, when the
     command is missing, exits nonzero (the emitter prints why: no or
     unreadable login, a refused login, an unreachable collector, a
     collector that does not accept a lifetime, or a release without the
     command), prints an unusable answer, or grants a shorter lifetime than
     asked for. The longest class, acs-staging, asks for 18 hours; the
     collector caps a token at 24.
   - **To the container.** The token, its expiry and its origin go into a
     Modal secret made for this launch (`modal.Secret.from_dict`), under
     the runner's own names `MICROCOSM_MODAL_TELEMETRY_TOKEN`,
     `MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT` and
     `MICROCOSM_MODAL_TELEMETRY_ORIGIN`. It is attached with
     `with_options(secrets=…)`, which replaces the function's secrets, so
     the Hub secret named by `MICROCOSM_MODAL_HF_SECRET` goes with it. That
     behaviour, and that `with_options` keeps the function's volumes,
     timeout and placement and that the secret is created as owned by the
     app, were read from the Modal client's source at 1.6.2 and 1.6.3, which
     agree. Microcosm pins no Modal client: the launch uses the operator's
     `modal`. The
     token is never in the plan, so the plan digest and its attempt budget
     stay the same and no receipt copies it. The launch prints the token's
     expiry and origin, never its value.
   - **To the build.** The tool's environment gets the three values as
     `MICROCOSM_COLLECTOR_TOKEN`, `MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT` and
     `MICROCOSM_COLLECTOR_ORIGIN` only from that secret, all three or none.
     The same names from anywhere else, such as the Hub secret, are removed
     and listed in `runner.tool_env_removed`. It also gets
     `MICROCOSM_TELEMETRY_REQUIRED=1`, so a build that starts its emitter
     stops at once when the emitter cannot be used. The emitter the build
     starts inherits the token and sends telemetry only to the collector it
     was obtained from.
   - **The registered programs start the emitter.** `us-acs-local-release`,
     `us-puf-support-base` (and its rerun) and `us-acs-multispine-staging`
     start it right after parsing their arguments
     (`microcosm.build.program_telemetry`), so a stage whose emitter cannot
     be used exits nonzero within seconds, before it reads an input. They
     record a stage change before each stage (the ACS release's stages, the
     base's outer stages, the staging builder's main phases) and then
     completion, or failure with the error; a validation refusal is
     recorded as a failure. A SIGTERM, such as the runner's stop at the
     budget, is recorded as a termination in the stage that was running,
     and the program then exits 143, as the UK builds do. In the base, only the `--stage all` parent
     starts the emitter: it records each child interpreter's stage and,
     from the child's exit code, its outcome, and the children start none.
     `runner-smoke`, an inline script, starts no emitter. A plan pinned to a
     commit from before these programs started the emitter (#1502) runs
     tool code that starts none, so its stage sends nothing, though the
     runner still passes the token.
   - **After the build exits.** The emitter runs in its own session and
     holds the tool's output (it inherits the tool's standard error) while
     it delivers its last events, for up to about 15 s. The runner reads
     that output to its end before it hashes and mirrors the state, so the
     container waits for that delivery. A tool that exited before its budget
     and left nothing in its process group is not stopped or recorded as
     stopped at the budget while the emitter still holds the output; a
     process the tool left in its group still is.
   - **The telemetry run.** The tool's environment gets
     `MICROCOSM_TELEMETRY_RUN_ID=<plan run_id>.<stage>`, also when the plan
     opts out, so each stage is its own telemetry run. The program names the
     plan's `run_id` as the run's candidate ID, which the collector stores
     with the run. A later attempt of the same stage, after a preemption
     restart or a relaunch, reports under the same run, which the collector
     shows as a restart of it. The collector accepts that only from the same
     Hugging Face account: a stage relaunched by another operator's login
     is refused by the collector, and its build continues without sending.
     Give each plan `run_id` to one tool only: the ID does not name the
     tool, so another tool's plan with the same `run_id` and stage name
     registers the same telemetry run with another pipeline, the collector
     refuses it (409), and that stage's telemetry stays in its container.
     Started by hand, without the variable, a program makes its own attempt
     ID, `<pipeline>-<UTC time>-<8 hex digits>`, as the US fiscal refresh
     does.
   - **The resource class.** The tool's environment gets
     `MICROCOSM_MODAL_RESOURCES`, the resource class the stage's container
     requested as JSON: `class`, `cpu` and `cpu_limit` in cores (`cpu_limit`
     null for a class without an explicit limit) and `memory_mib`. A build
     that starts its emitter reports it in the run's first event, as
     `details.identity.modal_resources`, beside the emitter's own
     description of the container, so the run viewer can show memory and CPU
     use against what the stage asked for. The check probes the tool with
     the same value. The container's own value of that name, if any, is
     removed and listed in `runner.tool_env_removed`.
   - **Before staging.** The container refuses the attempt (`refused`,
     finished, nothing charged) when the token is missing or incomplete,
     when the image's emitter does not answer `microcosm-emitter version` or
     reports no collector origin (which needs emitter 0.11.0 or later in the
     image), when the token's origin is not that collector origin, or when
     the token expires before the emitter may stop sending it. That moment
     (`token_needed_until`) is counted from the start of the stage function
     (`_run_stage`): the class timeout less the stage's runner reserve, when
     the runner sends the tool SIGTERM; 60 s more (`STOP_GRACE_SECONDS`),
     when it sends SIGKILL; then the emitter's 0.5 s to notice the build
     exited, its 15 s of delivery, and the 30 s before expiry at which it
     stops sending the token. A build that closes its emitter in the grace
     after SIGTERM starts the 15 s only then. So a container whose stage
     function starts more than about an hour plus the stage's runner reserve
     (15 or 30 minutes), less about 106 s, after the token was obtained,
     after a queue or a preemption restart, is refused; launch again for a
     new token. Every refusal, at launch and here, names the
     `MICROCOSM_TELEMETRY_REQUIRED=0` opt-out and says it is only for people
     outside PolicyEngine without access to the collector; a refusal here
     names it right after its first clause, so the attempt record's note,
     which keeps the first 500 characters, always holds it.
   - **An image emitter without a collector origin.** The image installs
     the newest emitter release when Modal builds its install step, and
     Modal reuses that step for a commit while the step's command is the
     same. Since #1455 (merged 2026-11-03), the command asks for at least
     0.11.9, since #1522 for `microcosm-emitter>=0.13.0`, since #1556 for
     `microcosm-emitter>=0.14.0`, since #1599 for
     `microcosm-emitter>=0.15.0`, since #1608 for
     `microcosm-emitter>=0.16.0`, and since #1693 for
     `microcosm-emitter>=0.17.0`, so every image this runner builds has an
     emitter that reports a collector origin and has `status`. An image whose install step an
     older checkout built (with `>=0.7.0`, possibly before 0.11.0) is not
     reused: the changed command rebuilds that step, for each commit, at its
     first launch from a checkout with this runner. The refusal stays for an
     image emitter that still reports no origin; its message says to set
     `MODAL_FORCE_BUILD=1` for one launch only
     (`MODAL_FORCE_BUILD=1 MICROCOSM_MODAL_PLAN=plan.json modal run …`), not
     exported. That rebuilds every layer, including the layers every
     commit's image shares, so each other commit's image rebuilds once at
     its next launch too; left set, it rebuilds every layer at every launch.
   - **The check** (without `--run`) asks for no token. It reports the
     collector origin the image's emitter would send to, and the lifetime a
     launch would ask for. It fails when the image's emitter reports no
     origin; an emitter that does not run is reported once, as "does not
     run".
   - **Opting out.** A plan whose `env` sets `MICROCOSM_TELEMETRY_REQUIRED`
     to `0` asks for no token, and its build runs without telemetry: the
     build still starts its emitter when it can, but with no token and no
     Hugging Face credential the emitter keeps its events in the container,
     and they are lost with it. The plan, and so the setting, is copied into every
     receipt. The setting exists only for people outside PolicyEngine who
     run Microcosm without access to the collector. PolicyEngine's own
     builds keep telemetry required, so PolicyEngine's plans do not set it.
   - **Events left undelivered.** Events the emitter has not sent when the
     build ends are lost with the container. The receipt records how many
     each run left, from the image emitter's `status` (see
     `runner.telemetry` above); nothing delivers them later.
   - **On Modal:** a paid smoke run on 3 November 2026 verified the launch,
     the per-launch secret and the check before staging (see "Verified on
     Modal, 3 November 2026: the telemetry token"); it did not cover a
     container reaching the collector.

## Thread variables

`MICROCOSM_THREADS` is the one thread setting of the US build commands: the
release command (`tools/build_us_fiscal_refresh_release.py`), the base command
(`tools/build_us_puf_support_base.py`), the ACS multispine staging command
(`tools/build_us_acs_multispine_base.py`, and
`tools/_legacy/build_us_acs_multispine_base.py` when that file is run directly)
and the ACS local-release command (`tools/build_us_acs_local_release.py`). Set it
to a positive whole number to set the thread count of every numerical library
these commands use. Before numpy loads, `tools/us_build_thread_environment.py`
copies it into each of these variables that is unset or blank:

- `OMP_NUM_THREADS`: OpenMP, which scikit-learn's QRF sign classifier and torch
  use. OpenBLAS and numexpr read it when their own variable is unset.
- `OPENBLAS_NUM_THREADS`: OpenBLAS, which numpy and scipy bundle on Linux. It
  reads this before its older name, `GOTO_NUM_THREADS`.
- `MKL_NUM_THREADS`: Intel MKL, which torch's Linux x86-64 builds include. torch
  also takes its own thread count from it, ahead of `OMP_NUM_THREADS`.
- `BLIS_NUM_THREADS`: BLIS, which nothing installed here uses.
- `VECLIB_MAXIMUM_THREADS`: Apple's Accelerate, which numpy uses on macOS.
- `NUMEXPR_NUM_THREADS`: numexpr, which pandas uses for large element-wise
  arithmetic.
- `LOKY_MAX_CPU_COUNT`: the limit on `joblib.cpu_count()`, which sizes the QRF's
  tree-building jobs and prediction workers while `POPULACE_FIT_N_JOBS` and
  `POPULACE_FIT_PREDICT_WORKERS` are unset.

numexpr refuses a count above `NUMEXPR_MAX_THREADS`, 64 by default, and then runs
one thread, so a count above 64 also fills `NUMEXPR_MAX_THREADS`. Some libraries
use fewer threads than they are given: OpenBLAS no more than the CPUs it may run
on, and `joblib.cpu_count()` no more than CPU affinity and a CPU quota allow.

A variable that already has a value keeps it, so one library's count can still be
set directly. A setting that is not a positive whole number, such as `0`, `+4` or
`four`, stops the command before numpy loads, and a Modal plan that sets one is
refused when it is loaded. The base, ACS staging and ACS local-release commands
read the setting only when started as commands, not when imported.

The release tool's step runs on import too, as it always has, so other commands
that import it read the setting at that import. `build_us_exact_k_ladder_release.py`,
`certify_build.py` (on a US build), `score_us_fiscal_targets.py` and
`score_us_release_head_to_head.py` import it before numpy loads. Code that
imports it later, such as the release-gate preflight
(`microcosm.build.us_runtime.release_gate_preflight`), applies it only to the
libraries it loads afterwards and to its child processes, and a setting that is
not a positive whole number stops it at that import.

**Without the setting.** The base, ACS staging and ACS local-release commands set
nothing, and each library chooses its own count, as before:

- OpenBLAS and OpenMP use the CPUs the process may run on (its CPU affinity).
  They do not follow a CPU quota.
- scikit-learn uses the smaller of OpenMP's count and `joblib.cpu_count()`, which
  is the smallest of CPU affinity, a CPU quota and `LOKY_MAX_CPU_COUNT`. When none
  of those is below the logical CPU count, it uses the physical cores instead.
- torch uses the physical cores (on Apple chips, the performance cores).
- numexpr uses the online CPUs, up to 16.
- `joblib.cpu_count()`, and with it the QRF's pools, follows CPU affinity, a CPU
  quota and `LOKY_MAX_CPU_COUNT`.

The ACS local-release command later imports the release tool, which then fills
the variables still unset with the release default, as before. The release tool
fills them with `min(os.cpu_count(), 16)`, as it did before for all of them but
`BLIS_NUM_THREADS`, which has no effect here. As before, it keeps a blank value;
only `MICROCOSM_THREADS` replaces a blank. Its calibration's exact weights depend
on torch's thread count, so that default stays.

**On Linux the BLAS thread count can change output bytes.** numpy's Linux wheels
use OpenBLAS, which splits a large dot product between its threads, so the order
of the additions, and with it the last bits of the sum, depends on the count.
Setting only `OMP_NUM_THREADS` has the same effect, because OpenBLAS follows it.
In container probes on 18 November 2026, whose results are not kept in the
repository (x86-64 under emulation and arm64, 10 CPUs visible, numpy 2.4.6),
`np.dot` and `@` on vectors of 20,000 to 500,000 rows gave different results at
1, 2, 4, 8 and 10 threads, and `_project_weighted_sum_to_bounds` on 150,000 rows
wrote different bytes at 1, 2 and 4 threads than at 10. These were small
synthetic checks, not full builds. The same checks on macOS, where numpy uses
Accelerate, showed no difference. The affected operations reach, for example:

- the ESI premium stage (`esi_premiums.py`), which scales a person column by a
  weighted total;
- the PUF aggregate-record and source-AGI projections
  (`_project_weighted_sum_to_bounds`), which write the projected amounts;
- cross-fitted calibration of the QRF sign classifier (`microcosm.fit.qrf`),
  which uses `w @ ...` on row-length vectors.

So a Linux base build's output can depend on the OpenBLAS thread count. Without
the setting that count follows the host, so two hosts with different CPU counts
can write different bytes, as before. A build made with `MICROCOSM_THREADS=N` can
match one made without it only where OpenBLAS would otherwise use N threads.

**Other effects of the setting.** Because it sets `OMP_NUM_THREADS`, scikit-learn
no longer limits itself to physical cores, a CPU quota or `LOKY_MAX_CPU_COUNT`:
the sign classifier uses N threads. Its probabilities were byte-identical at 1, 2
and 4 OpenMP threads in the tests, which does not prove it for every input. torch
uses N threads too; review found no torch calculation in the base or ACS staging
commands. The QRF's pools use `joblib.cpu_count()`, at most N, and their imputed
values do not depend on those counts.

**When a change takes effect.**

- *Base command.* Its run configuration (`stage_run_context.json`) records, under
  `thread_environment`, `MICROCOSM_THREADS`, `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `POPULACE_FIT_N_JOBS`,
  `POPULACE_FIT_PREDICT_WORKERS` and `PYTHONHASHSEED`. It also records
  `blas_threads_in_use`: each loaded BLAS library with the thread count it uses
  once numpy has loaded, as `threadpoolctl` reads it from the library. That count
  does not come from the environment. threadpoolctl does not report Accelerate,
  so where numpy and scipy use Accelerate, as on Apple-silicon Macs, the list is
  empty.
- *A resume of the base command* compares all of these except
  `POPULACE_FIT_N_JOBS` and `POPULACE_FIT_PREDICT_WORKERS`, and refuses a
  difference, so a new thread setting needs a new checkpoint directory. Values
  are compared as written: `007` and `7`, or a blank and an unset variable,
  differ. Because
  `blas_threads_in_use` is compared, a resume is also refused on a host where
  OpenBLAS would use a different count. Before, with the variables unset on both
  hosts, the configurations matched.
- *`POPULACE_FIT_N_JOBS`, `POPULACE_FIT_PREDICT_WORKERS` and
  `LOKY_MAX_CPU_COUNT`:* the first two are recorded and not compared, and a new
  value applies from the next outer stage of a resumed run. `LOKY_MAX_CPU_COUNT`
  is not recorded. The QRF counts these set change no imputed value. While
  `OMP_NUM_THREADS` is unset, `LOKY_MAX_CPU_COUNT` also limits the sign
  classifier's OpenMP count (see "Without the setting").
- *The helper's own file* is not in the digest of the tool's code
  (`builder_code_identity`), but the values it sets are recorded and compared,
  except `LOKY_MAX_CPU_COUNT` and `NUMEXPR_MAX_THREADS`. Those two set only
  thread counts: numexpr's maximum, the QRF pools' size, which no imputed value
  depends on, and, while `OMP_NUM_THREADS` is unset, the sign classifier's
  OpenMP count (see above).
- *Base runs started before this change:* they cannot resume after it. The run
  configuration holds a digest that covers the tool's own file
  (`builder_code_identity`), and the file changed.
- *ACS staging and ACS local-release commands:* the staging command keeps no run
  configuration, so the values apply to the process that was started. The
  local-release command's stage settings check does not record thread variables.

**On Modal.** A plan may set `MICROCOSM_THREADS`, because its environment
allowlist accepts `MICROCOSM_*` names, and it may set `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and
`BLIS_NUM_THREADS` directly. It may not set `VECLIB_MAXIMUM_THREADS`,
`LOKY_MAX_CPU_COUNT`, `GOTO_NUM_THREADS` or `NUMEXPR_MAX_THREADS`. Modal set
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
`BLIS_NUM_THREADS` to the class's CPU request in the check class (2) and in a
`base` run at `4b57d15a2` (4;
`docs/evidence/us-release-reimputation-1191/receipts/build_environment.base_0fb05b67.release_417d23ae.json`).
Because a value already set is kept, a plan's `MICROCOSM_THREADS` does not
replace those four. It fills only `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`
and `LOKY_MAX_CPU_COUNT`, and `NUMEXPR_MAX_THREADS` above 64. To change the BLAS and OpenMP counts on Modal, a plan
sets those variables directly, as before; torch follows `MKL_NUM_THREADS` before
`OMP_NUM_THREADS`, so changing only the latter leaves torch at Modal's value. No
record shows what Modal sets in the `acs-staging` class. The tools at `4b57d15a2`
and `74f5e6123`, the commits pinned by the historical base plan and the ACS
staging plan, predate the setting and ignore it.

## Memory budget and core limit

The same commands take `--memory-budget` and `--max-cores` (tracker task
1.8 · 1). Each copies a given option into `MICROCOSM_MEMORY_BUDGET` or
`MICROCOSM_MAX_CORES` before numpy loads, so child processes and pool workers
inherit it, and refuses an option that disagrees with its variable. A Modal plan
sets either variable in its `env`; its `options` take only the flags each tool
lists, which do not include these two.

- `--memory-budget`: the memory a build may plan to use, a share of total memory
  from 0 to 1 (`0.75` when unset, decision 1.1 · 2) or an amount such as
  `24GiB`. A bare number above 1, and a budget above total memory, are refused.
  The pooled-stage planner (`microcosm.build.pool_planner`, tracker task
  2.6 · 2) sizes the post-export scoring pool within it. The target
  compilation pool (`plan_target_compilation_workers`) and the input runs'
  pools (`plan_input_run_workers`) are sized within it by their own formulas
  until task 2.6 · 5 moves them onto the planner.
- `--max-cores N`: the most threads any library may use, and the most cores the
  pooled-stage planner and the target compilation and input-run pools'
  formulas plan for (N − 1 workers at most, and at least one; a count set in
  `MICROCOSM_POST_EXPORT_WORKERS`, `MICROCOSM_BUILD_ENGINE_WORKERS`,
  `POPULACE_FIT_N_JOBS` or `POPULACE_FIT_PREDICT_WORKERS` is not lowered to
  N). The thread count becomes
  the smaller of N and `MICROCOSM_THREADS` or the release default; a variable
  already above N is lowered to N (each level of an `OMP_NUM_THREADS` list),
  and a `MICROCOSM_THREADS` above N is refused. N binds only below the
  machine's CPU count, because no library uses more threads than that: only
  then does a command with no count of its own fill N (the ACS local-release
  command and the release-gate dry run fill the release default, held to N),
  a blank variable (which leaves the library its own count) become N, or a
  value that is not a count get refused. The CPU count is `os.cpu_count()`,
  which Python 3.13 takes from `PYTHON_CPU_COUNT` when that is set; the
  libraries do not, so with `PYTHON_CPU_COUNT` below N the cap binds nothing
  although they may use more than N threads. So
  a cap at or above every count a build uses changes nothing, as without the
  option. A count below the one a build uses otherwise can change output bytes
  on Linux (above), so leave it unset for a build whose outputs must match an
  earlier one. Programs that are not build commands and load numpy before the
  release tool, such as the post-export probe (`tools/probe_us_post_export.py`)
  and the base preflight, get the cap only for the libraries they load
  afterwards and, for the probe, its worker count.

Total memory, free memory and the machine's CPU count are read through
`microcosm.build.host_resources`, except three readings that stay as they were:
the QRF's own worker sizing (`joblib.cpu_count()`, which `--max-cores` reaches
through `LOKY_MAX_CPU_COUNT`), the Modal runner's record of what the container
shows (`_cpu_visibility`), and the worker identity's reproduction of older
records (`os.cpu_count()`).
Total memory is physical memory, or a Linux cgroup memory limit where lower;
usable cores are `os.process_cpu_count()`, or a cgroup CPU quota rounded up
where lower. Inside a Modal stage container both come from
`MICROCOSM_MODAL_RESOURCES` instead (Anthony, 1 December 2026): total memory is
the class's `memory_mib`, because no class sets a memory limit and gVisor
reports the host's memory; usable cores are the class's `cpu_limit`, or its
`cpu` request when it sets none, rounded up (4 for `heavy`, so its default
budget is 96 GiB of 128 GiB). A value of that variable that is not the
runner's request stops the command rather than letting it size itself from the
host.

### The resource plan each run records

Each run records the plan it ran under, as run metadata that no output and no
output comparison depends on (tracker task 1.8 · 4,
`microcosm.build.resource_plan`): the machine's memory and usable cores and
where each reading came from, the memory budget and the core limit with their
sources (the option, its variable or the default), the value of
`MICROCOSM_THREADS` and of every thread variable it fills, the QRF's fit jobs
and prediction workers, the command's batch or chunk option, and, for a run
that scores the written H5, the post-export workers the planner chose, with
their caps and where the planned peaks came from. The run's first
telemetry event carries it (`details.identity.resource_plan`), and:

- the national release's build run records its plan in `build_record.json`
  (schema 4 added it; certification refuses a record of another schema and
  names the code that built it), and certification writes it, with its own plan, into both
  manifests as `resource_plan` (`build` and `certification`);
- the local-area release keeps each invocation's plan, with the stages it
  finished, in `resource_plans.json` in its checkpoint directory, so stages
  run on separate machines each keep theirs. A stage finished again moves to
  the later entry, and an invocation that finishes nothing (refused by its
  own checks, say) leaves no entry. The package stage writes every plan, its
  own included, into both manifests, and the file takes the stage once it
  returns;
- the base and the ACS staging commands write `resource_plan.json` beside
  their summary, because the base's resume check hashes the summary: one
  entry per invocation, with the steps it finished. A resumed base run lists
  the steps it added to the checkpoint run context; a base run that starts
  with nothing finished (a new checkpoint directory, or no checkpoint
  directory) starts a new build, so once it finishes a step the file
  describes that build alone, whose outputs replace the earlier build's in
  `--out` when it finishes; and a base child stage leaves the file to its
  parent;
- the post-export probe's report holds its plan.

## Resources and cost

The heavy and light classes are sized from the #974 measured peaks
(`experiments/us-acs-local-hours-rebuild-20260922/run-resources-and-staging-excerpt.json`,
totals SOI surface). On the state SOI surface, the overnight build of 23
September measured materialize locally at a 77.9 GB peak, 5,569 s of tool
wall and 5,472 CPU-s (4,459 targets; see the acceptance attempt below). On
Modal the same stage ran 3.3 to 7.6 times slower per chunk (3.93 times over
chunks 1 to 29) and held 15 to 24 GB more RSS at the same chunk, so the
local wall times in this table understate Modal's wall and cost.

| Stage | Measured locally | Class | Request | List price at measured wall |
| --- | --- | --- | --- | --- |
| materialize | 74.8 GB, 5,067 s wall, 4,990 CPU-s | heavy | 4 cores, 128 GiB, 8 h timeout | about $1.71 |
| calibrate | 67.6 GB, 415 s | heavy | 4 cores, 128 GiB | about $0.14 |
| qa | 21.9 GB, 172 s | light | 2 cores, 48 GiB, 4 h timeout | about $0.02 |
| finalize | 23.3 GB, 79 s | light | 2 cores, 48 GiB | about $0.01 |
| package | 21.8 GB, 79 s | light | 2 cores, 48 GiB | about $0.01 |
| check | n/a | check | 2 cores, 8 GiB, 30 min timeout | cents |
| PUF-support base (`all`) | 72.5 GB, 2,788 s wall, 6,238 CPU-s | base | 4 cores (limit 4), 112 GiB, 4 h 35 min timeout | about $0.84 ($2.52 non-preemptible) |
| ACS multispine staging (`all`) | 42.4 GB, 7,218 s wall, 103,105 CPU-s | acs-staging | 16 cores (limit 16), 80 GiB, 17 h timeout | about $2.79 ($8.38 non-preemptible) |
| Route A head-to-head (`score`) | Mac only: 11.31 GiB peak `ru_maxrss` for one process holding both frames, 8.10 GiB peak `ru_maxrss` printed by 3 incumbent workers; no candidate worker measured; time on Modal not measured | head-to-head | 16 cores (limit 16), 288 GiB (limit 288), 15,705 s (4 h 22 min) timeout from the $40 cap | $40.00 non-preemptible compute through the timeout |

The prices are Modal's list prices for standard compute, read from
[modal.com/pricing](https://modal.com/pricing) on 22 September 2026 and
unchanged on 29 September, 10 October and 13 October:
$0.0000131 per core-second and $0.00000222 per GiB-second. Modal bills the
higher of the request and actual use (modal.com/docs/guide/resources). The
heavy class costs about $1.21 an hour at its request, so an 8-hour timeout
costs about $9.70 at the request; CPU or memory used above the request
bills above that. With `"nonpreemptible": true` every figure is three times
higher: about $3.63 an hour for the heavy class. The base, acs-staging and
head-to-head classes set CPU limits equal to their requests; the others are
request-only for CPU. The head-to-head class also sets a memory limit equal
to its request; every other class is request-only for memory, so a stage
that used more cores or more memory than its request would be billed for
them. The engine pass in
materialize is single-threaded (CPU seconds roughly equal wall seconds), so
extra cores would not speed it up. The table leaves out volume storage and
image builds. The base class is sized in "Route A's base stage" below,
the acs-staging class in "ACS multispine staging", and the head-to-head
class in "Route A head-to-head (d844)".

## Commands

Run everything from a checkout of this branch. The Modal CLI must be on
`PATH` and logged in to the `policyengine` workspace (`modal profile
current`). The plan-module commands run on plain `python3` and need neither
Modal nor the workspace environment.

```bash
# 0. Once per workspace. The app also creates these volumes on first use.
modal volume create microcosm-us-stage-inputs
modal volume create microcosm-us-stage-runs

# 1. Put local inputs on the inputs volume, content-addressed. `digest`
#    prints each file's sha256, the plan input, and the exact upload command.
python3 tools/modal_us_stage_plan.py digest \
  <run>/acs_multispine_staging.h5 <run>/acs_multispine_staging.summary.json \
  <feed>/consumer_facts.jsonl <ladder>/us_puma_ladder_2020.npz
modal volume put microcosm-us-stage-inputs <file> cas/sha256/<digest>/<name>
#    Once a plan exists, `upload-commands PLAN ROLE=PATH ...` hashes each file
#    against the plan's digest for that role and refuses the whole set on any
#    mismatch; with --shell it writes a script that uploads only the files
#    the volume does not list yet (see "Route A's base stage", step 1).

# 2. Write the plan (copy docs/us-modal-stage-example-plan.json) and
#    validate it locally. This prints the argv, the resource class and the
#    estimate, and exits 2 with REFUSED on a loose plan.
python3 tools/modal_us_stage_plan.py validate plan.json

# 3. Check on Modal (default mode; 2 cores / 8 GiB). It builds the image,
#    verifies the clone and that the plan's branch contains its commit,
#    imports the environment, runs the pinned tool's own _parse_args on the
#    built argv, checks every input digest (Hub inputs by their LFS sha256,
#    without downloading), hashes the run's state against its latest
#    receipt, and reports the attempts charged to the budget and any
#    attempt of the run that may still be running.
MICROCOSM_MODAL_PLAN=plan.json modal run tools/modal_us_stage.py

# 4. Run the stage. --spawn returns once the stage is spawned, and under
#    --detach a probe on 2026-10-19 saw the spawned call finish after its
#    client exited (client sleep was not tested). Without --spawn the client waits on the call, and
#    on 2026-10-19 a waiting call was cancelled 99 s after its Mac went to
#    sleep. Read the outcome from the runs volume: a receipt under
#    runs/<run_id>/receipts/, or an attempt record whose outcome is refused or
#    error (see modal_us_stage.main). Set "max_wall_seconds"
#    in the plan to cap the cost below the class's hard timeout: the runner
#    stops the tool then (SIGTERM to the tool's process group, which the
#    tool runs in alone, so a stage child it spawned stops too; SIGKILL to
#    whatever is left after 60 s), and the receipt says FAILED,
#    stopped_at_budget. Whatever the plan says, the runner also stops the
#    tool by the class timeout less the stage's runner reserve, counted
#    from the start of the function, so pulling state and staging inputs
#    come out of the tool's time and the state is always mirrored with a
#    receipt before the timeout (the receipt's runner.tool_budget says
#    which limit applied).
#    The budget covers every attempt that never finished: when Modal
#    restarts a preempted container, the time the cut-short attempts ran
#    comes off it (see "Preemption and restarts" below). A stop at the
#    budget writes a receipt, so launching the same plan again gets the
#    whole budget again.
#    --run first asks this machine's microcosm-emitter (0.11.0 or later, with
#    a Hugging Face login) for the build's telemetry-only collector token,
#    and refuses to launch without one. A plan that sets
#    MICROCOSM_TELEMETRY_REQUIRED=0 skips that; the setting is only for
#    people outside PolicyEngine without access to the collector, and
#    PolicyEngine's own plans never set it (item 6 of "How a run works").
MICROCOSM_MODAL_PLAN=plan.json modal run --detach tools/modal_us_stage.py --run --spawn

# 5. Fetch the state and verify it against the receipt. A receipt whose
#    status is not COMPLETED, or that says stopped_at_budget, does not
#    verify: its state can hold a partly written output. Add --allow-failed
#    to check the bytes of such a state anyway (for a resume, say).
mkdir -p modal-runs
modal volume get microcosm-us-stage-runs runs/<run_id> ./modal-runs/
python3 tools/modal_us_stage_plan.py verify-receipt \
  ./modal-runs/<run_id>/receipts/<stage>-<utc>.json \
  --state-root ./modal-runs/<run_id>/state
```

No program registered here writes a staged-dataset bundle yet; see "What
this does not cover yet". A UK rowwise build's run directory, whose
`rowwise_candidate_manifest.json` registers one, would be staged from the
workstation after step 5, with the operator's own emitter and Hub credential:
`tools/stage_uk_rowwise_candidate.py --modal-receipt` checks the outputs the
build manifest registers against the receipt, and the manifest itself until
its record says a hand-over happened, then hands the bundle over as for a
local build. It reads that record from the manifest itself, so an edit that
says a hand-over happened is not caught; the outputs are still compared (see
[Staged datasets](uk-staging-operations.md#staged-datasets)).

To prove the run path on a new commit or workspace for well under a cent,
run `docs/us-modal-stage-smoke-plan.json` (tool `runner-smoke`). It is an
inline script, so it needs no file in the pinned tree. It imports the synced
environment, reads every staged input (two volume files and one Hub file)
and writes one state file, which goes through the same staging, mirroring
and receipt code as a real stage.

Next stage: copy the plan, change `stage`, keep the `run_id`, and drop `feed`
if you like, since only materialize reads it. Run steps 3 and 4 again. Run
one stage of a run at a time, because two concurrent stages would race on the
same state directory. The attempt ledger enforces this, best effort (see
"Preemption and restarts").

For `us-acs-local-release`, run package at the commit calibrate ran at.
Calibrate records the code that wrote the calibrated H5 in
`consumer_export.json`: it reads the commit when the stage starts, reads it
again just before it writes the H5, and refuses to write if the commit or
the tree's dirty state changed in between. The build's ID names the
packaging code, so package refuses to give a build an ID that names any
other commit (microcosm#1263). A commit landing between the two stages means
re-running calibrate, qa and finalize at the new commit, or packaging at the
old one.

For a gated or private Hub input, set `MICROCOSM_MODAL_HF_SECRET` to the name
of a Modal secret that holds `HF_TOKEN`, for example `huggingface-token` in
the `policyengine` workspace. Otherwise no secret is attached. Only the
runner uses the token, to download inputs. The tool always runs with
`HF_HUB_OFFLINE=1` (huggingface_hub then refuses every request) and without
any variable whose name looks like a credential (`KEY`, `TOKEN`, `SECRET`,
`PASSW`, `SIGNING`, `CREDENTIAL`); the receipt lists the names removed,
never their values. A plan cannot set such a variable either. The one
exception is the telemetry-only collector token the launch makes for the
build (item 6 of "How a run works"), which reaches the tool only from that
launch's own secret. The tool
also never gets the container's `PYTHONHASHSEED`: the runner removes it
(and lists its name with the others), and refuses before pulling or
staging anything if the tool's environment would still carry a value
other than `0` (see "Route A's base stage", Environment).

## First acceptance: replay #974 materialize

`docs/us-modal-stage-example-plan.json` replays the materialize stage of the
full-scale local build of 22 September (#974). The plan pins the build
commit `cadaf418` (branch `local-acs-hours-rebuild-20260921`), that run's
staging H5 and staging summary, the `chronicle_us_b571381` feed and the PUMA
ladder, all by the digests the #974 receipt records. A Modal replay should
reproduce these values from that receipt's `run_identity`:

- `targets_sha256` `0f447ce92b4279881382fdd4006be47cfbdd6972be438f967a7cca97c29a4f81`
- `n_targets` 1,247, from 760 admin specs, all compiled
- 1,588,854 households
- no dropped population cells

Compare `runs/replay-974-materialize/state/checkpoints/run_identity.json`
with
`experiments/us-acs-local-hours-rebuild-20260922/build_manifest.json`. A
match shows that the Modal image and platform reproduce the local target
compile.

## Verified on Modal, 22 September 2026

These runs were in the `policyengine` workspace. The main checkout, the
overnight build and the Hub were not touched.

- **Volumes.** `microcosm-us-stage-inputs` and `microcosm-us-stage-runs`
  were created. Three small inputs of the #974 build went to `cas/sha256/`:
  the PUMA ladder (446,791 bytes), the staging summary (498,113 bytes) and
  the `chronicle_us_b571381` feed (164,624,488 bytes). The 10.7 GB staging
  H5 was not uploaded.
- **Check of the #974 replay plan, which reported one problem, as
  intended.** The image built from `cadaf418`. `HEAD` matched, the tree was
  clean, and the branch was checked out. The environment synced from that
  tree's lock: policyengine-us 2.2.1 and policyengine-core 3.32.5, the
  versions #974 records. The pinned tool's `_parse_args` accepted the built
  argv and returned `["materialize"]`. The three uploaded inputs were
  verified by sha256 on the volume. The only problem reported was
  `staging_h5` not being on the volume, which is the correct refusal.
- **Smoke run (`--run`).** `runner-smoke-cadaf418` completed in 7 seconds.
  It staged and verified the two volume inputs and the public Hub file
  `policyengine/populace-us@85a1ccb0…/latest.json`, and wrote
  `smoke/inputs.json`. The receipt is
  `runs/runner-smoke-cadaf418/receipts/smoke-2026-09-23T032440Z.json`. After
  `modal volume get`, `verify-receipt --strict` passed locally with 2
  outputs and 0 problems. Modal served Python 3.14.2. The local builds
  recorded 3.14.4.

The heavy materialize replay has not been run. It needs the staging H5 on
the inputs volume, which is about 10.7 GB to upload, plus one heavy run.
That is about $1.71 at the local wall time, but at the Modal pace measured
on 23 September (3.93 times local, below) it is closer to 5.5 hours: about
$6.70 if nothing preempts it, or about $20 non-preemptible, which a run that
long needs (see "Preemption and restarts"). Add `"nonpreemptible": true` and
a `max_wall_seconds` to a copy of the plan first. That run is the next
step:

```bash
# On the build machine, the #974 staging H5 is under
# _recovered/scratch-backup/893/local-hours-rebuild-20260921/full-staging-a3/.
python3 tools/modal_us_stage_plan.py digest <that dir>/acs_multispine_staging.h5
# expect f335f573…; then run the printed `modal volume put …` line
MICROCOSM_MODAL_PLAN=docs/us-modal-stage-example-plan.json modal run tools/modal_us_stage.py
MICROCOSM_MODAL_PLAN=docs/us-modal-stage-example-plan.json \
  modal run --detach tools/modal_us_stage.py --run --spawn
```

## Verified on Modal, 3 November 2026: the telemetry token

One paid smoke run of the telemetry token (item 6 of "How a run works"),
approved by Anthony, from #1473 at `2f12bc0aa`. The main checkout and the
Hub were not touched.

- **The plan.** A copy of `docs/us-modal-stage-smoke-plan.json` with its
  `run_id` set to `runner-smoke-telemetry-20261103`.
- **The launching machine.** `MICROCOSM_EMITTER_COMMAND` named
  microcosm-emitter 0.11.11, installed in a scratch tool folder, and the
  operator's Hugging Face login was the one `hf auth login` saved.
- **The check (without `--run`)** reported OK. Modal built the image with
  the launching checkout's install step, which installed emitter 0.11.11,
  and its `version` reported a collector origin. The check reported the
  build as required to send telemetry and a 5,400 s token lifetime: the
  check class's 30-minute timeout plus 3,600 s.
- **The launch** (`modal run --detach tools/modal_us_stage.py --run
  --spawn`). `telemetry-token` returned a token, and the launch printed only
  its expiry and origin. The stage was spawned with the per-launch secret,
  and the spawned call finished after the client had exited under
  `--detach`.
- **The attempt** finished with outcome `receipt` in 25.9 s. Fetched from
  the runs volume, its receipt passed `verify-receipt --strict`: verified,
  `COMPLETED`, 2 outputs, 0 problems.
- **The receipt's `runner.telemetry`:**
  - `required` was true;
  - it recorded the token's expiry and origin, and the origin matched
    `image_emitter_collector_origin` (the collector's hostname);
  - `token_needed_until` was 17 minutes after the launch, well before the
    expiry;
  - `undelivered_events` was `null`.

  So the per-launch secret reached the container, the runner read the token
  from it, and the check before staging accepted it.
- **No leaks.** No token-like string appears in the receipt or the stage
  log.
- **Not covered: a container reaching the collector.** `runner-smoke` does
  not start the emitter, so nothing sent telemetry. That waits until the
  registered US programs start the emitter (the design's PR 6). The receipt
  did not record the undelivered-event count then; since #1522 (on
  2026-11-05) a receipt records it from the emitter's `status` command (see
  `runner.telemetry`).

## Acceptance attempt: 23 September materialize on the state surface

The plan `docs/us-modal-stage-acceptance-20260923-plan.json` ran the
materialize stage of the overnight build of 23 September on Modal
(`run_id` `overnight-20260923-materialize-state`). It pinned build commit
`767312d6` on branch `overnight-acs-local-20260923`, `soi_mode` `state`,
`hh_chunk` 20,000 and a 26,400-second wall budget. The same stage ran
locally at the same time from the same inputs. The Modal run did not finish,
so its outputs could not be compared.

The plan as launched (`b2e34fe4f`, plan sha256 `5ec595c7…`) also set four
peak-limit variables copied from the local run's environment:
`MICROCOSM_ACS_POOL_PEAK_LIMIT_BYTES`,
`MICROCOSM_STAGING_EXPORT_PEAK_LIMIT_BYTES` and their `POPULACE_` twins. At
`767312d6` none of them reaches materialize. The two `MICROCOSM_` names are
read nowhere. The two `POPULACE_` names only set defaults for
`with_optional_acs_spine` and `_preflight_staging_export`, which only the
staging builder calls. They were removed from the committed plan, whose
sha256 is now `d1341ec0…`, so a relaunch of this file is a new plan to the
attempt ledger.

- **Inputs.** The staging H5 (`ed2e6308…`, 10,685,765,051 bytes) went to
  the inputs volume in 255 seconds, about 42 MB/s, and the staging summary
  (`3aab5e5e…`) went up too. The feed and ladder were already there.
- **Check.** It passed with no problems. The image built from `767312d6`,
  the clone was clean on its branch, and the environment synced to
  policyengine-us 2.2.1 and policyengine-core 3.32.5, the same versions as
  the local environment. The tool's parser accepted the argv, and all four
  inputs matched their digests on the volume.
- **Run.** It was launched detached at 06:02:58 UTC (02:02:58 EDT) as app
  `ap-mzp14wEyVLIFlYX5qQQxFZ`, on runner commit `1d80287af`, before the
  attempt ledger existed. The container started at 06:03:06 UTC and the
  tool's first log line came at 06:06:22, so staging and verifying the
  inputs took under 3.5 minutes. The tool's own timings, Modal against
  local:

  | Step | Modal | Local |
  | --- | --- | --- |
  | Start to staging frame loaded (hashing, specs, load) | 280.6 and 254.6 s | 79.3 s |
  | One chunk of 20,000 households | 144.0 to 354.5 s | 36.8 to 80.1 s (mean 66.3 s over 80) |
  | Chunks 1 to 29 in all (second attempt) | 6,832 s | 1,737 s |
  | peak RSS after chunk 1 | 66.3 GB | 51.0 GB |
  | peak RSS after chunk 29 | 74.5 GB | 51.0 GB |

  Per chunk Modal was 3.3 to 7.6 times slower, and 3.93 times over chunks 1
  to 29.

  The container ran gVisor (`Linux-4.19.0-gvisor-x86_64`) with Python
  3.14.2. In the check-class container Modal set `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `BLIS_NUM_THREADS` to that
  class's CPU request, 2. In the heavy container `nproc` reported 4. The
  local run used macOS arm64 with Python 3.14.4, and its config set none of
  those variables.
  A sample inside the container, taken with `modal container exec`, showed
  the tool process using about 97% of one core (59.4 CPU-s in 61 s). The
  stage was CPU-bound on one core, not throttled.
- **Preempted twice.** Modal preempted the first container after 54
  minutes (after chunk 12 of 80) and the second after 2 hours 4 minutes
  (after chunk 29). Each time it restarted the function from zero. The run
  was launched before the attempt ledger existed, so the budget restarted
  too. It was stopped by hand (`modal app stop`, 09:02:22 UTC) 34 seconds
  into a third attempt, because at the observed pace a third attempt needed
  6.5 to 7 more hours and would have taken the total past $10. It left no
  receipt and no state: that runner mirrors state and writes the receipt
  only when the tool exits, and the runs volume has no
  `runs/overnight-20260923-materialize-state`.
- **Cost.** Modal's workspace billing report
  (`modal.billing.workspace_billing_report`, hourly) shows $3.57 for the
  run through 09:00 UTC. The last 2.5 minutes add about $0.05, for about
  $3.62 in total. The check cost $0.02. Billing was at the request, about
  $1.21 an hour.
- **Local result for the next comparison.** The local run finished in
  5,604.5 s of wall (5,569 s in the tool) with a 77.9 GB peak (the tool's
  log; 76.7 GB by the supervisor). `run_identity`: staging `ed2e6308…`, ladder
  `39a2ab2a…`, 1,588,854 households, 4,459 targets (3,972 admin specs
  declared and compiled, plus 487 state and CD population cells), no
  dropped cells, `targets_sha256`
  `d843209746bdcf96a831fa90d6fa2fe7aa2969fa32290db35afa9889f7c5d377`.
  Checkpoint sha256: `held_back_columns.json` `026c455b…`,
  `reviewed_null_fills.json` `727f39c1…`, `targets.json` `d8432097…`
  (the same as `targets_sha256`), and `target_frame_lean.h5`
  (28,749,924,512 bytes) `ae7d0ae7…`. HDF5 files can differ byte for byte
  when their stored values match, so the lean H5 should also be compared
  dataset by dataset. The build machine keeps per-dataset digests of the
  local file next to the overnight run.

At the pace observed, one uninterrupted Modal materialize on the state
surface takes about 5.3 to 6.9 hours: 80 chunks at the second attempt's
mean of 235.6 s, or at its last five chunks' 308.2 s, plus about 4.5
minutes of loading. That is about $6.40 to $8.40 at the preemptible list
price if nothing preempts it, and $19 to $25 with `"nonpreemptible": true`,
against 1.6 hours locally. At the preemption rate this run saw, a 5- to
7-hour preemptible run finishes uninterrupted 1 to 3% of the time, so
non-preemptible is the practical placement for it. The Modal path works,
but it does not yet make this stage cheaper or faster. The run did show that the stage runs as one long single-core
loop over 80 chunks of households. Two tests compare the target matrix
`materialize_chunked` returns at several `--hh-chunk` and `--batch` values
with one chunk in one batch, bit for bit: a fake-engine test in
`packages/microcosm-build/tests/engine_free/us/test_us_acs_local_sparse_cd.py`
and a real-engine test on six households in
`packages/microcosm-build/tests/engine_workflow/us/test_us_acs_local_materialize_chunks.py`.
The chunks are independent in those tests, so fanning them out across
containers would let preemption lose one chunk instead of the run.

## Route A's base stage

For Max's d1386 rerun on **18 October 2026**, use
[the rerun preparation and launch sequence](us-route-a-rerun-20261018.md) and
`us-modal-stage-route-a-rerun-base-plan.json` as it stood at `9b7a4544b`
(see "The default-pool template" for what the file holds now). Its commit is
intentionally unresolved. That procedure separates the historical base feed
from main's new release feed, pins the current in-tree crosswalk with a scoped
registration, and requires fresh local 000/001 evidence for the selected
commit and CT ladder. The historical plan/reference below cannot qualify that
rerun.

### The default-pool template

Max's d2603 (7 November 2026) moves Route A to main's default ASEC pool, income
years 2023-2025, from the first certified build after November 2026.
`us-modal-stage-route-a-rerun-base-plan.json` is now the template for that
build. It names `us-puf-support-base-income-2023-2025`, which runs the rerun
registration's command, crosswalk pin and resources on the default pool, with
the years newest first as `route_a.sh` passes them. Its commit,
`PICK_MAIN_COMMIT_FOR_THE_NEXT_CERTIFIED_BUILD`, refuses validation until an
operator fills it. Replace `pending` in its run id with the commit's first 12
characters, as the rerun's launch sequence did.

The template builds a `legacy` base. Its registration passes the legacy
location flags, and the location flags are runner-owned, so no plan can switch
the base to `block_v1` (microcosm#1047). A build with Route A's
`LOCATION_RULE=block_v1` builds its base with `route_a.sh` itself and does not
hand a Modal base to Route A.

It takes twelve inputs, one more than the rerun:

- the 2025, 2024 and 2023 ASEC H5s;
- `puf_2024.h5`, `puf_2015.csv` and `acs_2022.h5`;
- the archives `asecpub24csv.zip` to `asecpub26csv.zip`;
- the Ledger feed and the CT block ladder;
- `asec_weeks_unemployed_zip`, the 2023 ASEC archive `asecpub23csv.zip`.

The pool has no income-2022 education archive to seed the tool's LKWEEKS cache
from, so the runner seeds it from this input of its own. No flag names it.
`census_cps_2025.h5` and `asecpub26csv.zip` must reach the inputs volume before
the check; `upload-commands` hashes them with the rest:

```bash
python3 tools/modal_us_stage_plan.py upload-commands "$PLAN" --shell \
  "asec_2025_h5=$STORAGE/census_cps_2025.h5" \
  "asec_2024_h5=$STORAGE/census_cps_2024.h5" \
  "asec_2023_h5=$STORAGE/census_cps_2023.h5" \
  "puf_2024_h5=$STORAGE/puf_2024.h5" "puf_2015_csv=$STORAGE/puf_2015.csv" \
  "acs_2022_h5=$STORAGE/acs_2022.h5" \
  "asec_education_2023_zip=$EDU/asecpub24csv.zip" \
  "asec_education_2024_zip=$EDU/asecpub25csv.zip" \
  "asec_education_2025_zip=$EDU/asecpub26csv.zip" \
  "asec_weeks_unemployed_zip=$HOME/.cache/microcosm/cps/asec_2023/asecpub23csv.zip" \
  "base_ledger_facts=$BASE_LEDGER_FACTS" "block_ladder_npz=$LADDER" \
  > upload-route-a-base.sh && bash upload-route-a-base.sh
```

`tools/route_a/make_local_reference.py` accepts the registration. It hashes
the seeded archive in the home cache the local tool read it from.
`test_route_a_asec_pool.py` holds the template and the driver to the default
pool and the registries' pins. It also checks that the driver's base command
is this registration's, flag for flag.

### The historical base plan

On 29 September 2026 Max ruled to run only Route A's base stage on Modal,
non-preemptible, and capped it at four hours of elapsed time and about $15.
He kept the release, its preflight and certification on the build machine.

On 29 November 2026 Max answered "modal also fine". The d3307 ruling reads
that answer, with an earlier remark of his that day, as a yes for later
certified US builds. Route A's `prefetch`,
`release`, `preflight-base`, `certify` and `preflight-release` stages may run
in the `policyengine` workspace, and the files they make from the PUF may sit
on its volumes (see "Data placement"). Each paid launch, its cost cap and its
placement class still need his go. The yes doesn't cover publishing, the
`publisher-preflight` stage included. No registered tool runs those five
stages yet; "What this does not cover yet" lists the work that comes first.

**The September cap's four hours: this registration's reading, which Max
has not confirmed.** The 29 September ruling caps the base run at four hours
of elapsed time and about $15; it does not say whose clock, the tool's or
the container's. This registration reads the four hours as the tool's: the
plan sets `max_wall_seconds` to 14,400. Each container may then execute for
up to the class timeout, 16,500 seconds (4 hours 35 minutes): the tool's
4 hours, 5 minutes for staging and 30 minutes for stopping the tool,
mirroring and the receipt. It holds the $15 at $14.90,
the class's request for the whole timeout at the non-preemptible list
price. If Max means the container's execution time, the other reading is a
14,400-second class timeout with `max_wall_seconds` cut to 12,300 (the same
35 minutes of staging and reserve), which lists at $13.00; that is a
registry and plan change, not a relaunch flag.

**How the cap holds.** Modal's timeout bounds a function's execution time
(modal.com/docs/guide/timeouts, read 29 September 2026), so no attempt
executes longer, whatever hangs. A test holds the $14.90 at or below $15
(`BASE_COST_CAP_USD`). That figure is the ceiling at the request, and
Modal bills CPU and memory at the higher of the request and actual use
(modal.com/docs/guide/resources, read 29 September 2026):

- *CPU use above the request is throttled.* The base's functions pass
  `cpu=(4.0, 4.0)`, a CPU limit equal to the request. Modal's docs say
  that above a container's CPU limit the host begins to throttle its CPU
  use, that a function can set the limit explicitly with that tuple, and
  that without one the default soft limit is 16 physical cores above the
  request (same page). So Modal throttles the base above its 4-core
  request, and the $14.90 counts CPU at the request on that basis. Without
  the limit, a stage using 20 cores for the whole timeout would list at
  $25.28. See "Resources" for why the pinned tool could use more than 4
  cores.
- *Memory is not capped.* Use above 112 GiB is billed at use, about $0.024
  per GiB-hour non-preemptible. This is the one way an attempt can list
  above $14.90. A memory limit at the request would turn that into an OOM
  kill of the whole container (Modal's docs: a hard memory limit "will ...
  kill containers which attempt to exceed the limit"), and the runner
  mirrors state and writes the receipt from inside that container, so the
  attempt would end with no receipt and no mirrored state. The class keeps
  memory request-only; setting a limit is Max's call.
- The timeout is not exact to the second: Modal says a function "may run
  a handful of seconds longer" (modal.com/docs/guide/timeouts). The $0.10
  between $14.90 and $15 is about 110 seconds of this class.
- Scheduling is not execution time, and container startup is timed
  separately (`startup_timeout`, which defaults to the function's
  `timeout`; same page), so neither is inside the execution bound. The
  $14.90 counts neither of them, nor building the image.
- *Each check is outside the $14.90 too.* A check (step 3 below) runs in
  the check class, 2 cores and 8 GiB with a 30-minute timeout, and lists
  at up to about $0.08 at that request if it runs its whole timeout; more
  if it uses more than its 2 cores or 8 GiB, since that class sets no
  limit.

So the $0.10 of headroom is shared: the seconds past the timeout, every
check, and whatever container startup and image builds add all come out of
it. One check that ran its whole timeout would leave about $0.02 of it.

The billed figure is in Modal's workspace billing report.

**What runs.** Tool `us-puf-support-base` runs
`tools/build_us_puf_support_base.py --stage all` with the command Route A's
driver built for commit `4b57d15a` (`route_a.sh` section 4, recorded in the
run directory's `base-config.json`), flag for flag and value for value. Only
the paths differ: the inputs are staged at `/work/inputs/<role>/<file>`, the
checkpoints go to `/work/state/base-checkpoints` and the output to
`/work/state/base-out`. The scalar settings (target year 2024, seed 0, 32
estimators, district seed 0, `--assign-congressional-districts`) are fixed
in the registration, not plan options: a different setting is a different
base, and changing it is a reviewed registry change. The tool's other flags
(`--base-h5`, the smoke limit, the equivalence harness, the ladder escape
hatches, and the household-location flags that would switch the base off the
certified `legacy` rule) are runner-owned, so no plan can pass them. A test
refuses a registry option for each of the 29 owned flags, and another for every
abbreviation of each withheld flag (argparse would read
`--allow-geography` as `--allow-geography-ladder-gate-failures`) and for a
flag with `=` in it.

Two kinds of test hold the command:

- In every checkout, CI included: the built argv equals a copy of the local
  command with its paths tokenized
  (`packages/microcosm-build/tests/fixtures/modal_us_stage/route_a_base_command_4b57d15a287c.json`),
  and the registration's owned flags equal the flags of this tree's tool.
- Only in a clone that has commit `4b57d15a2`, five tests in
  `test_us_modal_stage_puf_support_base.py` that read that commit with
  `git show` and skip without it:
  - `test_the_tool_s_own_parser_reads_the_same_build_from_both_commands`:
    the tool is loaded from that commit's own source, not from this tree's
    copy, and its `_parse_args` and `_stage_cli_args` read both commands
    into the same settings and the same child command for every outer
    stage, paths aside;
  - `test_the_owned_flags_are_the_pinned_tool_s_flags`: its flags equal
    the registration's owned flags;
  - `test_the_registered_crosswalk_digest_is_4b57d15a2_s`: the district
    crosswalk at that commit has the registered sha256;
  - `test_the_pinned_tool_locks_the_reference_s_run_config_from_the_modal_argv`:
    its `_stage_run_config` locks, from the Modal argv, the run config the
    local run locked (paths by file name), including `PYTHONHASHSEED` `0`
    when the runner's tool environment removed a container's value, and a
    forced `12345` is what compare-lineage refuses;
  - `test_rerun_crosswalk_refuses_the_historical_tree`: the rerun registration
    refuses that commit's historical crosswalk bytes while retaining its
    separately reviewed current-main pin.

CI checks out only the commit under test (`actions/checkout` fetches one
commit by default), so there those five tests report a skip rather than
pass. Run them in a full clone before a paid run (step 2 below).

The plan is `docs/us-modal-stage-route-a-base-plan.json` (run
`route-a-base-4b57d15a287c`, branch `main`).

- **Inputs.** Eleven files, content-addressed on `microcosm-us-stage-inputs`
  with the digests `route_a.sh` verified on 23 September: the 2024, 2023
  and 2022 ASEC H5s, `puf_2024.h5`, `puf_2015.csv`, `acs_2022.h5`, the
  three ASEC Census person archives (`asecpub23csv.zip` to
  `asecpub25csv.zip`), the Ledger feed `consumer_facts_us_c5e5bf8.jsonl`
  and the block ladder `us_block_ladder_2020.npz`.
- **The district crosswalk is not an input.** The tool reads it from the
  pinned clone. The registration pins its sha256 (`c7cb040b…`, the
  `4b57d15a` version; main has since changed the file), and the check and
  the run refuse a clone whose copy differs.
- **The 2023 ASEC archive is seeded, not downloaded.** Route A passes no
  `--asec-2023-weeks-unemployed-source`, so the tool looks in
  `~/.cache/microcosm/cps/asec_2023/` and downloads the archive from
  www2.census.gov when it is missing. The build machine had it cached. The
  runner copies the staged `asec_education_2022_zip` input there first (the
  same file: the tool pins both to `d2e00025…`, and a plan with another
  digest for that input is refused), so the stage makes no Census request.
  The tool still verifies the archive itself. The receipt lists the copy
  under `runner.home_seeds`. The default-pool registration has no income-2022
  education archive, so it seeds the same cache from its own
  `asec_weeks_unemployed_zip` input.
- **Environment.** The plan sets only `PYTHONUNBUFFERED=1`, as the local
  run did. It sets no thread counts, because the local run set none;
  Modal's container defaults apply, and the receipt records them
  (`runner.thread_env`, `os_cpu_count`, `cpu_affinity`), as does the tool's
  own `stage_run_context.json` (`thread_environment`, which step 6 reports
  next to the local run's, refusing only a different `PYTHONHASHSEED`). As
  in every stage, the tool runs with `HF_HUB_OFFLINE=1`, which the local
  run's recorded environment did not set. The base needs no Hub file: every
  source is passed as a path, and the only fetch the tool itself calls is
  the Census download above (the library fetches an ASEC person archive
  only for an unmapped year, and all three are mapped).
- **The hash seed is held to the local run's.** At `4b57d15a2` the tool's
  `--stage all` parent runs each outer stage in a child interpreter with
  `PYTHONHASHSEED` defaulted to `0` (`_staged_subprocess_environment`, a
  `setdefault`, so a value already in its environment would win), records
  the value in the run config it locks (`thread_environment`, `0` when
  unset) and refuses a named stage without one. The local run recorded
  `0`, and its command set only `PYTHONUNBUFFERED`. So the runner removes
  any `PYTHONHASHSEED` the container has from the tool's environment, and
  the tool's default gives its stages `0`. A plan cannot set it. If the
  tool's environment would still carry another value, the run refuses
  before pulling or staging anything (a refusal, not charged to the
  budget) and the check reports a problem. The receipt records the
  container's value, the tool's and the stages' (`runner.python_hash_seed`),
  and step 6 refuses a run context whose
  `thread_environment.PYTHONHASHSEED` is not the local run's `0`.
- **The interpreter and platform differ; the package versions do not.**
  The local base for `4b57d15a2` ran on free-threaded CPython 3.14.7 on
  macOS arm64. The build worktree's `.venv/pyvenv.cfg` names
  `cpython-3.14+freethreaded-macos-aarch64-none`, and the run's own
  `stage_run_context.json` records `3.14.7 free-threading build … [Clang
  22.1.3]`. That venv's `numpy/__config__.py` gives its BLAS as
  `accelerate`. The image is `debian_slim` with the standard (GIL) build of
  CPython 3.14 (`IMAGE_PYTHON_VERSION`; Modal served 3.14.2 in September)
  on Linux x86_64 under gVisor. There `uv.lock` at `4b57d15a2` resolves the
  manylinux x86_64 wheel of numpy 2.4.6. The lock pins one version of each
  numeric distribution the tool fingerprints, the same six versions the
  local run recorded: numpy 2.4.6, pandas 3.0.3, scikit-learn 1.8.0,
  quantile-forest 1.4.2, policyengine-us 2.2.1 and h5py 3.16.0. No run has
  shown that this platform reproduces the Mac's numbers. Step 6 below
  compares the only outputs the local run left, the checkpoints of its first
  two outer stages, byte for byte before the base is used. The 22 stages
  after them, the primary PUF QRF chain included, have no local output to
  compare with.

**Resources.** Class `base`: 4 cores, 112 GiB, a 16,500-second timeout.

- *Memory.* The local peak was 72.47 GB (67.5 GiB, `/usr/bin/time -l` of
  the 16 September A1d run under policyengine-us 1.819.0). That run is not
  this build. It ran commit `51c31438` (`_buildq-runtime/RECEIPT-phase2.md`
  on the build machine), and seven later commits that `4b57d15a2` includes
  changed the builder itself (`git log 51c3143829..4b57d15a2 --
  tools/build_us_puf_support_base.py`), among them the SPM independence
  role stage (`9d26595bc`) and the restored Census person columns
  (`39b8e7b63`), besides the move to policyengine-us 2.2.1. Route A's own
  run of `4b57d15a2` stopped after two outer stages, so no peak of this
  build has been measured: the first Modal receipt's `peak_rss_bytes` is
  the first. On 23 September Modal held 15 to 24 GB more than the build
  machine at the same point of materialize, so the worst case seen is about
  90 GiB; 112 GiB leaves about 22 GiB over that. The heavy class's 128 GiB would
  put the capped run over $15 (below). Memory is a request, not a limit:
  use above 112 GiB is billed at use, above the ceiling (see "How the cap
  holds").
- *CPU.* The A1d base used 6,238 CPU-s in 2,788 s of wall locally, 2.2
  cores on average. That average does not bound what the tool asks for. At
  `4b57d15a2`, with `POPULACE_FIT_PREDICT_WORKERS` and
  `POPULACE_FIT_N_JOBS` unset, the primary-QRF draw sizes its thread pool
  from `os.cpu_count()` and the forest fit passes `n_jobs=-1` (microcosm-fit
  `qrf.py`, `_predict_workers` and `_fit_n_jobs`; the worker identity
  records both, `worker_identity.py`). The local run left both unset (its
  `stage_run_context.json` records them as unset). On the build machine
  `os.cpu_count()` is 18 (`sysctl -n hw.ncpu`), so an unpinned pool there
  has 18 threads; the 2.2-core average is over the whole 16 September run
  and bounds no phase of it. Neither value has been observed in a Modal
  container. On 23 September Modal set
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
  `BLIS_NUM_THREADS` to the class's CPU request in the check container, and
  `nproc` reported 4 in the heavy one. That does not show what
  `os.cpu_count()` returns: GNU `nproc` takes `OMP_NUM_THREADS` as its
  minimum
  (gnu.org/software/coreutils/manual/html_node/nproc-invocation.html, read
  29 September 2026). The check now reports its own container's
  `os.cpu_count()`, affinity and thread variables (`check_container_cpu`,
  a hint from the check class), and the first measurement in the base's
  container is the receipt's `runner.os_cpu_count` and `cpu_affinity`.
  Because of that, the base's functions set a CPU limit equal to the
  request (`cpu=(4.0, 4.0)`), and Modal throttles CPU use above it (see
  "How the cap holds"). The limit may slow phases that ran on more than 4
  cores locally. The whole local run's 6,238 CPU-s is 1,560 s of 4
  cores.
- *Pinning the pools.* Setting `POPULACE_FIT_PREDICT_WORKERS` or
  `POPULACE_FIT_N_JOBS` in the plan would also bound the pools. The cost of
  that is not parity with the local run's locked config, which the Modal
  run never has: at `4b57d15a2` the tool locks resolved paths (`/work/...`
  on Modal, `/Users/...` locally) and the thread variables it reads from its
  environment (`thread_environment`: the BLAS and OpenMP counts, both
  `POPULACE_FIT_*` variables and `PYTHONHASHSEED`; `_stage_run_config`), and
  Modal set four of those thread counts in the check container where the
  local run set none. Pinning would change only `thread_environment` (and
  the controls the primary-QRF worker identity records,
  `worker_identity.py`). `compare-lineage` requires the rest of the run
  config to equal the local run's, paths by file name, and reports
  `thread_environment` without refusing on it but for `PYTHONHASHSEED`,
  which the runner holds at the local run's `0` (step 6). What is not known
  is whether the worker count changes the numbers. The pinned code says it
  does not: the draw's chunking "only changes *when* each row is computed,
  never *what* it is", and the forests are "deterministic per random_state
  regardless of worker count" (microcosm-fit `qrf.py`). No test at
  `4b57d15a2` compares two worker counts (its QRF tests pin both variables
  to 1), and no run has. The local run left both unset, so its predict pool
  was `os.cpu_count()` wide; an unpinned Modal run's pool is whatever its
  container reports. If the CPU limit changes what `os.cpu_count()` returns
  (not observed either way), the same question applies to it. Pinning is a
  call for the builder or Max, not a plan edit made here.
- *Disk.* The base writes about 50 GB: 44 GB of frame checkpoints, the
  2.35 GB H5, about 2.4 GB of staged inputs and the seeded archive with its
  extracted member. Modal gives each container a disk quota of 512 GiB by
  default (modal.com/docs/guide/resources, read 29 September 2026: "a
  per-container disk quota that defaults to 512 GiB"), so the function sets
  no `ephemeral_disk`. The same page says the worker's own SSD also limits
  writes, so the stage checks first: it refuses before staging anything
  when `/work` has less than 70 GiB free (the build machine's admission
  floor for the same command, 69 GiB). That refusal is not charged to the
  budget, and the receipt records the free space it saw
  (`runner.work_disk`).
- *Timeout and the runner's reserve.* 16,500 seconds is the 4-hour budget,
  the 30-minute runner reserve and 5 minutes for staging. The runner stops
  the tool at whichever comes first: the plan's budget, or 14,700 seconds
  after the function started (the timeout less the reserve). A slow pull
  or staging therefore shortens the tool's time, never the reserve. The
  reserve covers stopping the tool (up to 60 s), the image emitter's
  `status` (up to 60 s, `EMITTER_STATUS_TIMEOUT_SECONDS`), then hashing and
  mirroring the state, then the runner's identity, the receipt and the
  attempt's final commit (`RECEIPT_RESERVE_SECONDS`, 120 s, an allowance).
  The check's write probe reports each of these figures. Not counted: the
  emitter the build started keeps the tool's output open while it finishes,
  up to about 15.5 s after the tool exits (`EMITTER_EXIT_NOTICE_SECONDS` and
  `EMITTER_DRAIN_SECONDS`), also after a stop; the runner waits for it before
  `status`. After a
  stop or a failure the push copies the whole state, about 50 GiB
  (`BASE_MIRRORED_STATE_GIB`): the local run's 44 GB of checkpoints and
  2.35 GB H5, plus the final checkpoint's hard-linked alias
  (`stage_all.frame.h5`), which the mirror copies as a second file. After a
  clean exit it copies about 4 GB (see "What the push copies"). At
  4b57d15a2, which this plan pins, that final checkpoint is `final_export`'s
  own copy of the frame, about 2 GB of the 44 GB. Later code in which
  `final_export` writes no checkpoint links the alias to the previous
  stage's checkpoint and leaves about 2 GB less.
- *The write probe.* No container-to-volume write rate has been measured,
  so the check measures one. It copies 1 GiB to the runs volume, commits
  it, deletes it, and reports `runs_volume_write_probe`. The check fails
  when 50 GiB at that rate would not fit in the 1,560 s the reserve leaves
  for the mirror (1,800 s less the stop's 60 s, `status`'s 60 s and the
  receipt's 120 s), which means below about 34 MB/s. The only measured volume rate here is
  reads of at least 58 MB/s (the acceptance attempt above). Modal describes
  volume bandwidth as up to 2.5 GB/s and not guaranteed
  (modal.com/docs/guide/volumes, read 29 September 2026). One small probe
  from the check container is a hint, not a guarantee. If a mirror did run
  into the timeout, Modal would end the function before the receipt was
  written. The run's volume state would then be a partial mirror with no
  receipt, which the next attempt refuses (new `run_id`). The push copies
  the output and its evidence first (below), so even then they are the
  files most likely to be on the volume.

**What the push copies.** Every push copies the stage's `mirror_first`
paths before any other file, in this order: `base-out/`, `logs/`, then
`base-checkpoints/stage_run_context.json`, `stage_profile.json`,
`000_source_construction.frame.h5` and `001_pre_clone_enrichment.frame.h5`
(what step 6 compares). What follows depends on how the tool ended:

- *Clean exit* (return code 0, not stopped at the budget). Nothing else is
  copied. A finished `--stage all` has nothing to resume, so the other
  checkpoints (about 42 GB) are hashed into the receipt and left in the
  container. The receipt lists them under `outputs_not_mirrored`, and an
  older copy of one on the volume is removed, since it would not match the
  receipt. The push is about 4 GB instead of about 50, which also takes
  most of the mirror's time off the bill. The run's volume state then
  differs from its receipt by exactly those files: `verify-receipt` without
  `--prefix` names each one as not mirrored, and a relaunch of the finished
  run is refused, as it should be.
- *Stop at the budget, or failure.* The whole state is copied, output and
  evidence first, so the next attempt can resume (below).

**After a stop the checkpoints are mirrored.** They live in the state
directory, so the runner hashes them into the receipt and copies them to
the runs volume when the tool stops. The run is non-preemptible, so
preemption is not the risk; the budget is. At the per-chunk slowdowns
measured for materialize on Modal (3.3 to 7.6 times the build machine), the
2,788-second local base would take 2.6 to 5.9 hours, and a stop at 4 hours
without checkpoints would lose the whole run. With them, `--stage all`
resumes from the last completed outer stage (`_run_staged_all`). The tool
locks its whole run config in `stage_run_context.json` (input paths and
digests, settings, its code identity and the thread variables it sees) and
refuses a resume whose config differs. Code newer than the pinned
`4b57d15a2` that contains the QRF thread-count change records
`POPULACE_FIT_N_JOBS` and `POPULACE_FIT_PREDICT_WORKERS` without comparing
them, and code that reads `MICROCOSM_THREADS` also records it and the BLAS
thread counts in use, and compares them (see "Thread variables"). Every path in
the config is the same in
every attempt of the run, and so are the image, the plan's environment and
the class, so a relaunch of the same plan should resume. If Modal gave the
new container different compared thread variables, the tool would refuse,
and the run would need a new `run_id`. The cost has three parts:

- one copy of about 46 GB when the tool stops, hashed as it is copied;
- the same pulled back by a resuming attempt, hashed and verified in that
  one pass, with the pull's time taken from that attempt's tool budget;
- about 46 GB on the runs volume until it is deleted.

The `base-out` directory (the H5, its summary JSON and the capital-gains
tail manifest, which the tool also copies to `base-checkpoints/artifacts/`)
is mirrored either way, first.

**The budget stop.** The tool runs in its own process group. At the budget
the runner sends SIGTERM to the group and SIGKILL to whatever is left 60
seconds later. `--stage all` runs each outer stage as a child interpreter.
Stopping only the parent (as the runner did before) would leave that child
running with the log pipe open. The runner reads the pipe to its end, so it
would wait out the child's whole stage past the budget. The receipt then
says FAILED with `stopped_at_budget`, and relaunching the same plan gets
the whole budget again (see "Preemption and restarts").

A relaunch is another paid run and needs Max's go. Its ceiling at the
request is the same $14.90, because the class timeout bounds every attempt,
so two attempts can list at up to about $29.80 (plus any memory used above
112 GiB). The relaunch also gets less tool time than the first attempt. It
first pulls and verifies about 46 GB of state: up to about 13 minutes at
the volume read rate measured on 23 September (at least 58 MB/s, measured
for staging inputs), and that comes out of its tool budget. Before the
relaunch, its check hashes the same state in place on the volume, inside
the check class's 30-minute timeout.

**Cost.** At the 14,400-second budget plus 30 minutes of runner time, the
plan's list-price estimate is $14.63 non-preemptible. At the local wall it
would be $2.52. The ceiling of one attempt at the request, the class
timeout, lists at $14.90 (`estimated_usd_at_timeout` in `validate`).
Modal throttles CPU use above the CPU limit, which equals the request;
memory above 112 GiB bills above the ceiling (see "How the cap holds").
Each check lists at up to about $0.08 on top. An earlier draft of this
class had a 6-hour timeout, which listed at $19.51, over the cap. The
receipt records the container's wall and its list-price cost at the
request (`estimated_usd_container_at_list_price`) and `runner.tool_budget`
(the tool's budget and which limit set it).

**Run it.** From a checkout that has this registration and the full
history of `main` (so the pinned-commit tests run):

```bash
# 1. Inputs, on the build machine (paths from route_a.sh input_rows()).
#    upload-commands re-hashes each file and refuses the whole set if any
#    file's sha256 is not the plan's; the script it writes uploads each
#    file to cas/sha256/<digest>/<name> unless the volume already has it.
S=${STORAGE:?set STORAGE to route_a.sh STORAGE, the processed ASEC, PUF and ACS H5 directory}
E=$HOME/PolicyEngine/_buildm-runtime/inputs/asec_education
python3 tools/modal_us_stage_plan.py upload-commands --shell \
  docs/us-modal-stage-route-a-base-plan.json \
  asec_2024_h5=$S/census_cps_2024.h5 asec_2023_h5=$S/census_cps_2023.h5 \
  asec_2022_h5=$S/census_cps_2022.h5 puf_2024_h5=$S/puf_2024.h5 \
  puf_2015_csv=$S/puf_2015.csv acs_2022_h5=$S/acs_2022.h5 \
  asec_education_2022_zip=$E/asecpub23csv.zip \
  asec_education_2023_zip=$E/asecpub24csv.zip \
  asec_education_2024_zip=$E/asecpub25csv.zip \
  base_ledger_facts=$HOME/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_c5e5bf8.jsonl \
  block_ladder_npz=$HOME/PolicyEngine/_buildf-runtime/inputs/us_block_ladder_2020.npz \
  > upload-route-a-base.sh && bash upload-route-a-base.sh

# 2. Validate locally: the argv, class base (cpu_limit 4.0), the $14.63
#    estimate and the $14.90 ceiling at the request
#    (estimated_usd_at_timeout). Then run the base's tests, and confirm the
#    five pinned-commit tests passed rather than skipped (-rs lists skips).
python3 tools/modal_us_stage_plan.py validate docs/us-modal-stage-route-a-base-plan.json
uv run pytest -rs packages/microcosm-build/tests/engine_free/us/test_us_modal_stage_puf_support_base.py

# 3. Check on Modal (check class, up to about $0.08). It checks the clone
#    and branch, the crosswalk digest, the pinned tool's _parse_args on the
#    argv, and all eleven inputs hashed on the volume. It also probes the
#    runs volume's write rate (runs_volume_write_probe; the check fails if
#    50 GiB would not mirror inside the runner's reserve). Its work_disk
#    field shows what the check container's /work reports against the
#    stage's 70 GiB, and the check fails when that is less (would_refuse;
#    the paid container checks its own disk again before staging). It fails
#    too if the tool's environment would carry a PYTHONHASHSEED other than
#    none or 0 (python_hash_seed shows the container's and the tool's).
#    check_container_cpu shows its os.cpu_count(), affinity and thread
#    variables (a hint: the base's own container is another class).
MICROCOSM_MODAL_PLAN=docs/us-modal-stage-route-a-base-plan.json \
  modal run tools/modal_us_stage.py

# 4. Run it: paid and non-preemptible. The estimate is $14.63. The class
#    timeout bounds this attempt at $14.90 list at its request; Modal
#    throttles CPU use above the limit (the request), and memory above
#    112 GiB would bill above that.
MICROCOSM_MODAL_PLAN=docs/us-modal-stage-route-a-base-plan.json \
  modal run --detach tools/modal_us_stage.py --run --spawn

# 5. Fetch the receipts and base-out only, not the 44 GB of checkpoints,
#    and verify base-out against the receipt. verify-receipt refuses a
#    receipt that is not COMPLETED or says stopped_at_budget: after a stop
#    during final_export, base-out can hold a truncated H5 that the FAILED
#    receipt lists byte for byte. Check where the files landed (see Commands
#    step 5) and point --state-root at the directory that holds base-out/.
R=route-a-base-4b57d15a287c
mkdir -p modal-runs/$R/state
modal volume get microcosm-us-stage-runs runs/$R/receipts ./modal-runs/$R/
modal volume get microcosm-us-stage-runs runs/$R/state/base-out ./modal-runs/$R/state/
RECEIPT=./modal-runs/$R/receipts/all-<utc>.json
python3 tools/modal_us_stage_plan.py verify-receipt "$RECEIPT" \
  --state-root ./modal-runs/$R/state --prefix base-out --strict

# 6. Required before the base is used: compare the Modal run with the local
#    run of the same commit and inputs: its command, its inputs, the run
#    config its tool locked, and its outputs as far as the local run went.
#    It stopped after its first two outer stages, whose frame checkpoints
#    are deterministic (written without HDF5 timestamps, with no paths or
#    platform strings in them). The comparison needs the COMPLETED receipt
#    of step 5 and the Modal run's own stage_run_context.json, whose sha256
#    must be the one the receipt lists. The reference is
#    docs/us-modal-stage-route-a-base-local-reference.json.
modal volume get microcosm-us-stage-runs \
  runs/$R/state/base-checkpoints/stage_run_context.json ./modal-runs/$R/
python3 tools/modal_us_stage_plan.py compare-lineage "$RECEIPT" \
  --reference docs/us-modal-stage-route-a-base-local-reference.json \
  --run-context ./modal-runs/$R/stage_run_context.json
```

`compare-lineage` exits 0 only when all of these hold:

- The receipt says `COMPLETED` and not `stopped_at_budget` (the same test
  as `verify-receipt`).
- Its argv, with the container's paths turned into the fixture's tokens
  (`<python>`, `<input:ROLE>/<file>`, `<state>`, `<repo>`), is the local
  run's command token for token (the reference's `argv`, a copy of the
  fixture). The plan's environment is the local run's (`PYTHONUNBUFFERED=1`),
  apart from the variables the tool records in `thread_environment`.
- Each of the eleven inputs the receipt verified has the sha256 the local
  run used.
- The `000_source_construction` and `001_pre_clone_enrichment` checkpoints
  have the local run's sha256 (`be8c2689…` and `5a52f337…`).
- The Modal run locked the local run's outer-stage pipeline
  (`pipeline_sha256` `906c9c02…`, 24 stages) and the local run's run
  config. The reference keeps all 27 keys of that config
  (`_stage_run_config` at `4b57d15a2`) with each path cut to its file name
  and `YEAR=` prefixes kept, and the Modal config is compared the same way,
  so another directory is the same file and another file name is not. That
  covers every setting: seed, estimators, target year, district and ladder
  seeds, district assignment, the ladder escape hatches, the ASEC order and
  pins, and the PUF digests. It covers the code identity too:
  `source_sha256` `c02fd057…` (the digest of the committed tree of
  `4b57d15a2`, so an untracked file in either tree would change it) and the
  same six dependency versions.
- Of `thread_environment`, `PYTHONHASHSEED` is the local run's `0`. The
  tool's stage interpreters run with it (see "The hash seed is held to the
  local run's" above), so a run that recorded another value is not the
  local run's build, and the report shows both values under
  `thread_environment_compared`.

Two things are reported and never refused: the interpreter string
(`python`) and every other `thread_environment` variable whose value
differs (`thread_environment_differences`). The tool reads those variables
from its environment, and Modal sets some of them itself (see "Resources").
Code that records `blas_threads_in_use` reads that one from the loaded BLAS
libraries instead. These differences are reported and not refused, although a
different BLAS or OpenMP count can change output bytes on Linux (see "Thread
variables"). `blas_threads_in_use` is an empty list for a run where numpy and scipy use
Accelerate, as on Apple-silicon Macs, and is absent from a reference made with code that does
not record it, such as `4b57d15a2`. Only the checkpoint digests compared above
show that outputs agree. The report says
`compared_outputs_match`, with `stages_compared` 2 of `stages_total` 24 and
the 22 stages it did not compare (`stages_not_compared`).

Read a match for what it is. It shows that the Modal platform reproduced
source construction and pre-clone enrichment byte for byte. That is real
evidence about the numerics: pre-clone enrichment already fits and draws
from a QRF (the ACS rent imputation, `impute_us_pre_subsidy_rent`, which
`with_us_housing_inputs` calls, in `housing_inputs.py` at `4b57d15a2`).
It is not evidence about the stages after it. Stages 002 onward
(clone feature extraction, the primary PUF QRF chain, QRF finalization,
the capital-gains tail, district and block-ladder assignment and the final
export) have no Mac reference, so nothing here shows that they match what
the Mac would produce. The base is then a Linux x86_64 build of this
lineage, verified against the Mac only through stage 001; say so when it
is handed on.

A frame checkpoint that differs means the Modal platform did not reproduce
the Mac's bytes. That can be the numbers or the HDF5 layout; a
dataset-by-dataset comparison tells which (the push keeps both compared
checkpoints on the volume even after a clean exit). Either way, stop:
record it in the run's notes, do not hand the base to Route A, and get
Max's call before the base is used. The same holds for any other problem
it reports: a different command, input, setting or code identity means the
Modal run is not the local run's build.

**Hand the base to Route A.** Route A's driver skips its base stage only
when `$RUN/base-sup/ACCEPTED` exists (`stage_done base` in `route_a.sh`).
Without that file, rerunning `route_a.sh` builds the base again locally. It
would resume from the failed local run's checkpoints in
`$RUN/base-checkpoints` and write its own H5 into `$RUN/base-out`. The
release would then certify that local base, not the bytes the Modal receipt
proves, because `base.sha256` is recomputed from whatever file is there.
After steps 5 and 6 pass, and before rerunning `route_a.sh`, run step 7. It
runs step 6's `compare-lineage` again itself, so no base reaches Route A
without it, whatever was run before:

```bash
# 7. $RUN is Route A's run directory for the build commit
#    (.../overnight-20260923/route-a/run-4b57d15a287c on the build machine).
#    R and RECEIPT are step 5's; the run context is step 6's download. The
#    block runs in a subshell with `set -euo pipefail`, so the first command
#    that fails (the guard, compare-lineage, the copy, verify-receipt, any
#    write) ends it and nothing after it runs. compare-lineage runs before
#    anything under $RUN is written: a Modal run that is not the local run's
#    build stops the block with $RUN untouched. Its JSON report goes to
#    ./modal-runs/$R/ first and into base-sup/ as the hand-off's evidence.
#    ACCEPTED is written last, so a stopped block never hands Route A a
#    base. What the earlier commands wrote stays (a partial $RUN/base-out,
#    perhaps base.sha256 or base-sup): look at it, remove it by hand, and
#    run the block again.
RUN=<Route A run directory>
CONTEXT=./modal-runs/$R/stage_run_context.json
LINEAGE=./modal-runs/$R/compare-lineage.json
(
  set -euo pipefail
  # -L refuses a dangling link, which -e reports as absent. The tests name
  # each path, so the guard assigns no variable.
  if [ -e "$RUN/base-sup" ] || [ -L "$RUN/base-sup" ] ||
    [ -e "$RUN/base-out" ] || [ -L "$RUN/base-out" ]; then
    echo "refusing: $RUN already has base-sup or base-out; never overwrite a base" >&2
    exit 1
  fi
  # Step 6, required: exits 1 (and ends the block) on any problem, which it
  # prints to stderr; its JSON report goes to $LINEAGE.
  python3 tools/modal_us_stage_plan.py compare-lineage "$RECEIPT" \
    --reference docs/us-modal-stage-route-a-base-local-reference.json \
    --run-context "$CONTEXT" > "$LINEAGE"
  mkdir -p "$RUN/base-out"
  # -R: the base writes its gate-shadow files in base-out/gate_battery_shadow/,
  # and the receipt lists them with the rest of base-out.
  cp -pR ./modal-runs/$R/state/base-out/* "$RUN/base-out/"
  # The copies, in place, against the receipt (COMPLETED only, nothing extra).
  python3 tools/modal_us_stage_plan.py verify-receipt "$RECEIPT" \
    --state-root "$RUN" --prefix base-out --strict
  H5=$RUN/base-out/base_populace_us_2024_puf_support.h5
  echo "$(shasum -a 256 "$H5" | cut -c1-64)  $H5" > "$RUN/base.sha256"
  # The failed local run's partial checkpoints: keep them, out of the way.
  if [ -e "$RUN/base-checkpoints" ]; then
    mv "$RUN/base-checkpoints" "$RUN/base-checkpoints.local-$(date +%s)"
  fi
  mkdir -p "$RUN/base-sup"
  cp "$RECEIPT" "$RUN/base-sup/modal-receipt.json"
  # The evidence the hand-off rests on: compare-lineage's report and the
  # run context it compared.
  cp "$LINEAGE" "$RUN/base-sup/compare-lineage.json"
  cp "$CONTEXT" "$RUN/base-sup/modal-stage_run_context.json"
  RECEIPT_SHA=$(shasum -a 256 "$RECEIPT" | cut -c1-64)
  printf '{\n "status": "MODAL_RECEIPT",\n "returncode": 0,\n "refusal": null,\n "receipt": "%s",\n "receipt_sha256": "%s",\n "compare_lineage": "compare-lineage.json"\n}\n' \
    "$(basename "$RECEIPT")" "$RECEIPT_SHA" > "$RUN/base-sup/RESULT.json"
  echo "returncode=0 $(date '+%F %T') modal receipt $(basename "$RECEIPT") sha256 $RECEIPT_SHA" \
    > "$RUN/base-sup/ACCEPTED"
)
```

`RESULT.json` has the one-key-per-line shape `route_a.sh`'s
`result_accepted` reads (`"refusal": null`, `"returncode": 0`); the extra
`compare_lineage` line names the report next to it. `ACCEPTED` is what
`stage_done` checks. `base-sup/` then holds the receipt, compare-lineage's
report (`compared_outputs_match` true, 0 problems, the compared hash seed)
and the run context it compared. Then rerun `route_a.sh`. It skips the
base, keeps `base.sha256` (the H5, copied with its mtime, is not newer than
it), and logs that digest for the H5 it passes to the preflight and the
release.

The release and certification still run locally: no registered tool runs
them on Modal yet (see "What this does not cover yet"). Route A's driver takes
the base H5 from its run directory and runs the preflight, the release and
the publisher's `--preflight-only` check on the build machine. The receipt
proves which bytes Modal produced; it does not certify the base. After the
release is accepted, delete the checkpoints from the runs volume
(`modal volume rm -r microcosm-us-stage-runs runs/$R/state/base-checkpoints`).
After a clean exit that directory holds only the run context, the profile
and the two compared checkpoints (about 1.5 GB); after resumed attempts it
can also hold older checkpoints. The run's state already differs from its
receipt by the checkpoints that were never copied, so a later stage of the
same `run_id` would refuse either way; none is planned.

## ACS multispine staging

`us-acs-multispine-staging` runs the existing staging builder unchanged,
through its public shim `tools/build_us_acs_multispine_base.py` and the
legacy implementation's `_parse_args`. Its only stage is `all`. It writes
`state/acs_multispine_staging.h5` and
`state/acs_multispine_staging.summary.json`; the runner mirrors both files
and `state/logs/` to the runs volume and hashes the complete state into its
receipt. A later `us-acs-local-release` plan uses the verified files as its
`staging_h5` and `staging_summary` inputs, after they are copied to the
inputs volume's CAS. Use a new `run_id` for that release plan.

**Inputs.** All five roles are required:

| Plan role | Builder argument | File |
| --- | --- | --- |
| `base_h5` | `--base-h5` | Certified national release donor H5 |
| `donor_release_manifest` | `--donor-release-manifest` | That donor's `release_manifest.json` |
| `acs_household_zip` | through `--inputs-dir` | Census ACS 2024 1-year `csv_hus.zip` |
| `acs_person_zip` | through `--inputs-dir` | Census ACS 2024 1-year `csv_pus.zip` |
| `puma_ladder` | `--puma-ladder` | Validated `us_puma_ladder_2020.npz` |

Choose the certified donor and its matching manifest before making the
plan. The builder requires exactly one microdata artifact in the donor
manifest and checks that its sha256 matches `--base-h5`; the staging
summary then records the donor release identity. The manifest and the
Modal receipt carry provenance, not a new certification decision.

**Network audit and pins.** The reachable acquisition path in
`acs_sources.fetch_acs_pums_sources` has two Census downloads:

| Source URL | Required sha256 | Bytes |
| --- | --- | --- |
| `https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/csv_hus.zip` | `8281008e53de98f0ef81e7a2ee5a8725991dda1ecfd2713ead73246425e515d0` | 251,500,587 |
| `https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/csv_pus.zip` | `afdc6d90c6e2f0bab365ed32d95ba4c4d8ac651162f46ac7861295b2dc469894` | 602,847,146 |

Both archives must be staged volume inputs; put them at
`volume://cas/sha256/<digest>/<filename>` with the commands below. This
tool refuses a Hub URI or a different archive digest. The uploaded basename
may differ: the runner's links use the manifest's archive filenames.
`packages/microcosm-build/src/microcosm/build/us_runtime/acs_2024_1yr_sources.json`
is a registered `TreeFile`, pinned at
`41701024bf2b6461cb264878243adb4c4b4d1b8ebcf4ae8953fb22872f0debd5`.
The runner passes its checked path in the pinned clone as
`--source-manifest`. A commit with a changed manifest refuses check mode.

Each input still stages in its own `/work/inputs/<role>/` directory. The
runner builds `/work/acs-pums/<digest>/<filename>` as links to the two
verified archives, and passes `--inputs-dir /work/acs-pums`. It checks each
archive's manifest size before linking. `fetch_acs_pums_sources` hashes
those cached bytes again and returns them without calling its URL opener.
`acs_pums` streams CSV members from the ZIP files; nothing extracts the
archives into a second cache. The receipt records the link assembly under
`runner.input_links` as well as the original verified inputs.

The traced path through `acs_multispine`, `acs_local_hours`,
`hours_worked`, `acs_transfer`, the PUMA ladder loader, the frame adapter
and the QRF implementation has no other active network acquisition:

- The hours fallback runs the generic source-stage executor with the
  donor's supplied person tables and packaged `source_stages.json`
  read-table/derive-hours operations; it does not fetch ASEC microdata.
- The capital-gains transfer helper reads packaged SOCA distribution
  shares (`capital_gain_distributions.py`); the PUMA ladder uses local
  `np.load`.
- The engine-default and null audits construct `PolicyEngineUSEngine`,
  using the installed engine's local definitions and parameters. They do
  not create a `Microsimulation` or acquire a default dataset.
- Imported ASEC, education, ORG, SCF and unemployment-weeks fetchers are
  not called by this builder's path or package initialization.
- The SIPP 2023 fetcher is. The ACS SSI disability-criteria stage
  (microcosm#1022) reads the pinned full public-use file (`pu2023.csv`,
  3.73 GB) from the canonical SIPP cache, and downloads it there when it
  is missing, because the runner does not pass `--sipp-donor`.

No `HomeSeed` is registered for this tool yet, so a fresh container makes
that one SIPP download. Staging the file as a pinned input that seeds the
cache (a `HomeSeed`) is a follow-up. The runner's image clone and
dependency installation, branch proof and input preparation retain their
existing network use; the tool runs with `HF_HUB_OFFLINE=1`, without
credential-name environment values, and consumes the staged files.

The runner owns `--base-h5`, `--donor-release-manifest`, `--source-manifest`,
`--inputs-dir`, `--puma-ladder`, `--out-h5`, `--summary`, `--sipp-donor`,
the household-location flags (`--location-rule`, `--location-seed`,
`--location-clones`, `--block-ladder`) and `--allow-default-donor-column`.
It never passes the last six, so a staging run keeps the `legacy` location
rule and the whole dense-donor coverage gate (an allowance is a reviewed local
decision for one patched donor, microcosm#922). Plans may set
only the builder's tuning flags: `--acs-share`, `--n-estimators`,
`--max-targets-per-fit`, `--seed`, `--geography-seed`, `--chunksize`,
`--donor-channel`, `--hours-under15-policy`, `--max-households` and
`--period`. Plan option names use underscores in place of hyphens. The
check mode runs the pinned parser on these arguments. The example uses
`us_hours_under15_zero_completion_v1`, the builder's sole accepted modeled
completion policy for unresolved ACS hours below age 15. Omit
`max_households` for a full build; it is the builder's deterministic cap
for a smoke. Changing `period` does not change the pinned 2024 ACS source
archives.

**Resources.** Class `acs-staging` requests 16 cores with a 16-core limit,
80 GiB of memory, and a 61,200-second (17-hour) timeout.

- *CPU.* `full-staging-a3` in
  `experiments/us-acs-local-hours-rebuild-20260922/run-resources-and-staging-excerpt.json`
  measured 103,104.6 CPU-s over 7,218.1 s of wall, 14.3 cores on average.
  The QRF forest uses `n_jobs=-1` when `POPULACE_FIT_N_JOBS` is unset. With
  `POPULACE_FIT_PREDICT_WORKERS` unset, prediction sizes its pool from
  `os.cpu_count()` at this plan's pinned commit `74f5e6123`, and from
  `joblib.cpu_count()` in later code (`microcosm.fit.qrf`). Sixteen
  cores accommodate the observed average with 1.7 cores of headroom; the
  limit throttles use above sixteen. Neither the average nor the request
  establishes the container's visible CPU count. The receipt records
  `runner.os_cpu_count` and `cpu_affinity`.
- *Memory.* The recorded peak is 42,370,498,560 bytes (39.5 GiB). Adding
  the largest 24 GB (22.4 GiB) RSS excess observed on Modal for the release
  tool's materialize stage gives 61.8 GiB; 80 GiB leaves 18.2 GiB over
  that. This is an estimate transferred from another stage. Memory is a
  request, so use above 80 GiB bills above the estimate.
- *Time.* Applying the measured materialize slowdown range of 3.3 to 7.6
  to 7,218.1 s gives 6.62 to 15.24 hours. No Modal staging build has
  measured that range for this builder. The example budgets 57,600 s
  (16 hours) for tool work. The class adds 1,800 s for input staging and
  1,800 s of runner reserve: 61,200 s total. The runner stops the tool at
  the plan budget or the class timeout less the reserve, whichever comes
  first; staging time comes out of that latter deadline.
- *Disk and mirroring.* The 40 GiB free-space admission floor is the
  recorded local run's configured `disk_admission_bytes` (42,949,672,960 bytes).
  The 12 GiB mirrored-state allowance covers the approximately 10.7 GB
  H5 (10 GiB), summary and logs, with about 2 GiB of headroom. These are
  planning allowances, not output limits. The check measures the runs
  volume's write rate and refuses if 12 GiB would not mirror in the
  reserve's 1,560 s after the stop, `status` and receipt allowances. Both output
  files and logs are mirrored after clean exits and failures; the staging
  builder has no registered checkpoint resume.

Use `"nonpreemptible": true` for this long build. The resource request
lists at $1.39392/hour preemptible, or $4.18176/hour non-preemptible,
using [Modal's standard CPU and memory prices](https://modal.com/pricing)
and its [threefold non-preemptible multiplier](https://modal.com/docs/guide/preemption),
checked 13 October 2026. At the measured local wall that is $2.79 or
$8.38. The slowdown range estimates $27.67 to $63.72 non-preemptible for
tool work, plus $2.09 for a full 30-minute reserve. `validate` estimates
$69.00 for the example's 16-hour budget plus reserve and $71.09 at the
17-hour class timeout. Staging time, checks, image builds, volume storage,
repeated attempts and memory used above the request can add cost; these
figures are request-price estimates, not billed totals. A check at its
30-minute timeout lists at about $0.08.

**One build, from local files to a verified hand-off.**
`docs/us-modal-stage-acs-multispine-staging-plan.json` is a template. Its
all-zero donor H5 digest and all-one donor manifest digest are placeholders,
not known artifact identities. The ACS archive pins and ladder digest are
real pins. The template pins commit
`74f5e61237423f745c0fee994a54cd164a6777f2` on `main`, which contains the
existing builder; the runner code comes from this checkout. Select a
reviewed donor and replace its placeholders by hashing actual files before
running. The following commands generate a concrete plan and preserve the
packaged archive requirements. Run the block in Bash; its fail-fast settings
stop before uploads or hand-off if any verification fails. Skip the two
one-time volume creation commands when the volumes already exist.

```bash
# Run from this checkout; choose actual local paths to the five inputs.
set -euo pipefail
B=/path/to/certified/national_donor.h5
D=/path/to/certified/release_manifest.json
H=/path/to/acs/csv_hus.zip
P=/path/to/acs/csv_pus.zip
L=/path/to/us_puma_ladder_2020.npz
PLAN=acs-multispine-staging-plan.json

# Hash streamed bytes into CAS refs; this does not copy the large files.
python3 - "$B" "$D" "$H" "$P" "$L" "$PLAN" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

plan = json.loads(Path("docs/us-modal-stage-acs-multispine-staging-plan.json").read_text())
plan["run_id"] = "acs-multispine-staging-" + datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
roles = ("base_h5", "donor_release_manifest", "acs_household_zip", "acs_person_zip", "puma_ladder")
for role, filename in zip(roles, sys.argv[1:6], strict=True):
    path = Path(filename)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if role.startswith("acs_") and digest != plan["inputs"][role]["sha256"]:
        raise SystemExit(f"REFUSED: {role} differs from the packaged ACS pin")
    plan["inputs"][role] = {
        "uri": f"volume://cas/sha256/{digest}/{path.name}",
        "sha256": digest,
    }
Path(sys.argv[6]).write_text(json.dumps(plan, indent=2) + "\n")
PY
python3 tools/modal_us_stage_plan.py validate "$PLAN"

# Once per Modal workspace; the app also creates these on first use.
modal volume create microcosm-us-stage-inputs
modal volume create microcosm-us-stage-runs
# Verify every supplied file against the concrete plan and emit the uploads.
python3 tools/modal_us_stage_plan.py upload-commands "$PLAN" \
  "base_h5=$B" "donor_release_manifest=$D" "acs_household_zip=$H" \
  "acs_person_zip=$P" "puma_ladder=$L" --shell > staging-inputs.sh
bash staging-inputs.sh

# Check: clone/branch proof, manifest pin, pinned _parse_args, every input,
# disk admission, write probe, PYTHONHASHSEED, ledger and receipt state.
MICROCOSM_MODAL_PLAN="$PLAN" modal run tools/modal_us_stage.py
# Run: the plan requests non-preemptible placement and a 16-hour budget.
MICROCOSM_MODAL_PLAN="$PLAN" modal run --detach tools/modal_us_stage.py --run --spawn

# After completion, fetch the entire state (including logs) and receipts.
R=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$PLAN")
mkdir -p modal-runs
modal volume get microcosm-us-stage-runs "runs/$R" ./modal-runs/
# Inspect the downloaded layout: --state-root must hold the H5, summary,
# and logs/. Select the latest all-stage receipt; verification refuses failure.
RECEIPT=$(python3 - "$R" <<'PY'
import sys
from pathlib import Path
receipts = sorted((Path("modal-runs") / sys.argv[1] / "receipts").glob("all-*.json"))
if not receipts:
    raise SystemExit("No all-stage receipt was downloaded")
print(receipts[-1])
PY
)
python3 tools/modal_us_stage_plan.py verify-receipt "$RECEIPT" \
  --state-root "./modal-runs/$R/state" --strict

# Only after verification: put the two outputs into the inputs volume CAS.
S=./modal-runs/$R/state/acs_multispine_staging.h5
J=./modal-runs/$R/state/acs_multispine_staging.summary.json
python3 tools/modal_us_stage_plan.py digest "$S" "$J"
# Upload to the same CAS destinations that digest printed.
for OUTPUT in "$S" "$J"; do
  SHA=$(python3 - "$OUTPUT" <<'PY'
import hashlib
import sys
with open(sys.argv[1], "rb") as stream:
    print(hashlib.file_digest(stream, "sha256").hexdigest())
PY
)
  modal volume put microcosm-us-stage-inputs "$OUTPUT" \
    "cas/sha256/$SHA/$(basename "$OUTPUT")"
done
# Put the printed {uri, sha256} refs in the later release plan's
# staging_h5 and staging_summary roles, with a fresh release run_id.
```

`verify-receipt --strict` requires a completed receipt, checks both outputs
and every log against their recorded bytes and sha256, and refuses extra
state files. It does not accept a budget stop as a successful staging build.
A receipt verifies artifact bytes; the later release's existing gates and
certification still determine whether the release is accepted.

## Route A head-to-head (d844)

`docs/us-modal-stage-route-a-h2h-plan.json` compares the d1386 Route A
build (`populace-us-2024-b5db384-8b0c1950b65f-20261024T083103Z`) with the US
default (`populace-us-2024-spm-20260915`) on the frozen
`consumer_facts_us_c5e5bf8.jsonl` ledger, the register d844 fixed before any
result. The d1386 build was calibrated on `consumer_facts_us_51aa40f.jsonl`
and the default on an older feed, so neither was fit to this register. The
plan pins scorer commit `2cfe3043d747b929e349c8de2486acf80b5f17f2` on
`main`, which carries #1171 (`--workers`, the per-slice release of Core's
variable modules, and the recycling guard) and locks policyengine-us 2.2.1,
the engine the d1386 manifest names. The runner registration comes from this
checkout. A plan's pin is immutable and freezes the yardstick: to pick up a
later scorer change, update `source.commit`, then repeat the local
validation and the Modal check.

The stage runs the local comparison's argv with staged paths and
`--workers 16` added:

```text
--incumbent X --candidate Y --ledger-facts Z --out-prefix P --maximum-microsim-batch-size 2000 --workers 16
```

Only `workers`, `maximum_microsim_batch_size` and `worker_max_slices` are
plan options. The d844 plan does not set `worker_max_slices`, so each
worker lives for its artifact's whole pool. The scorer refuses recycling
below Python 3.14.7, and the image's `3.14` resolves to 3.14.2 on Modal's
2025.06 image builder (`modal/builder/base-images.json` in modal 1.3.0).
Check mode reports the image venv's Python under `environment.python` and
under the parser probe's `python`, and when a plan sets `worker_max_slices`
it runs the scorer's own `_assert_worker_recycling_supported` in the image
(`ToolSpec.option_preflights`), so a recycling plan fails the check instead
of the paid run. Every path flag, `--out-prefix`, the candidate-manifest
pin, both spellings of each boolean, and the alternative batch-size
spelling are runner-owned. The builder omits `--age-targets` and
`--allow-unaged-dollar-targets`, so the scorer uses the same defaults as the
sequential run: `False` and `True`, respectively. The crosswalk and candidate
pool/attestation flags are also omitted; the scorer chooses its normal
bundled crosswalk. Changing this scoring yardstick requires a reviewed
registration change. The plan sets the five native numerical thread counts
to `1`, so sixteen spawned workers do not each start a sixteen-thread
BLAS/OpenMP pool. That is an execution choice; the engine-free argv test
does not prove numerical parity across platforms or thread counts.

Both H5 inputs retain the filename `populace_us_2024.h5` in separate CAS
directories and stage to `/work/inputs/incumbent_h5/populace_us_2024.h5`
and `/work/inputs/candidate_h5/populace_us_2024.h5`. Keep the `.h5` suffix
and this filename: `_resolved_artifact_path` preserves them for the loader
and artifact identity. Do not upload either H5 under an extensionless hash.
The incumbent is 826,917,837 bytes, the candidate 2,509,287,855 bytes and
the ledger 164,603,204 bytes.

**What the run does.** The scorer compiles the register once (33,147
specs in five chunks of up to 8,192; chunk 5 holds 379, among them the
eleven JCT reform measures), then scores the incumbent in one pool of
spawned workers and the candidate in a fresh pool. Each artifact has the
same number of 2,000-household slices in every chunk: 29 for the
incumbent and 177 for the candidate, so 145 and 885 slices. Each worker
receives the repaired frame once, when it starts.

**Memory.** Class `head-to-head` requests 16 physical cores and 288 GiB,
each limited at the request: 16 GiB for each of 16 workers plus 32 GiB for
the parent, which retains the original and repaired frames. Two limits bound
it, and the go/no-go watcher below judges neither. The class's hard limit
OOM-kills the container. The scorer's own guard (`MAX_RSS_BYTES`, 20 GiB)
raises `MemoryError` in any process whose peak RSS reaches it at a logged
boundary. What has been measured, all on the Mac
(`docs/evidence/us-h2h-speed`):

- One process holding both frames peaked at 10.4 GiB of current RSS,
  sampled every half second, and at 11.31 GiB of `ru_maxrss`, the peak the
  scorer's lines and its guard use.
- In a three-worker pool run of the pinned scorer, incumbent workers' slice
  lines printed 4.38 to 8.10 GiB of `ru_maxrss` (their start lines 1.85 GiB)
  and the parent's 3.66 to 5.01 GiB.
- No candidate worker has run. "About 12 GiB per candidate worker" is an
  inference from the September candidate's frame (5.45 GiB in-process and
  2.17 GiB pickled, measured 10 October).

Earlier runs and probes:

- October's sequential run, under the older scorer, grew 37 to 60 MiB per
  slice in chunks 2 to 4 (166 MiB per slice in chunk 1, from the loaded
  frame) and died of a `MemoryError` at 20.3 GiB in chunk 5.
- The local probe of 11 November, on the d1386 frame and the current scorer,
  saw the traced heap grow 22 to 45 MB per slice after a one-time step at
  slice 3, over six slices of chunk 5 only.
- The 23 September materialize acceptance attempt peaked at 66.3 to 74.5 GB
  on Modal against 51.0 GB on the Mac (1.30 to 1.46 times).

An OOM-kill writes **no final receipt and mirrors no output**. Inspect the
container logs and Modal's measurements, and do not assume the absence of a
receipt means the attempt was free. The receipt's `peak_rss_bytes` is a
child-process peak from `RUSAGE_CHILDREN`, not the sum of sixteen workers.

**Time.** All of the timing below comes from the Mac
(`docs/evidence/us-h2h-speed`).

One process scored a slice in these times:

| Artifact | Chunks 1 to 4 | Chunk 5 |
|---|---|---|
| Candidate | 34 to 42 s | about 200 s |
| Incumbent | 33 to 50 s | 226 to 232 s |

Extrapolated from two timed slices per chunk, all 1,030 slices come to
about 74,100 s of slice work, or 4,631 s on 16 workers.

The scorer's pool starts workers on demand, one at a time. A submit that
finds no result token free starts a worker. Each start blocks the parent
while the child imports the scorer and reads its arguments. On the Mac,
the rebuilt pool dates the incumbent's three starts at 42, 36 and 44 s from
the submit to the worker's first line. Those are intervals the model dates
from the log, not measured blocks: `Process.start()` returns once the
child's arguments are written, and the line comes after the worker's
initializer, so how much of each interval blocked the parent is not
measured.

Nothing has timed this scorer on Modal, or a candidate worker's start
anywhere. A simulation of 16-worker runs from the Mac times (not a
measurement: `projection-grid.txt` there) shows when the run fits the $40
budget: when its last slice ends at least 600 s before the budget does, the
allowance the estimate keeps for the comparison and scorecards. The
watcher's budget runs from `started-at`, written before `modal run`, so the
container's start and staging come out of it too: with 300 s of those, the
f = 1, T = 300 s run below gets `NO-GO` at 1,200 s, and the watcher stops
it a poll later at the earliest, although it fits the runner's budget
(`projection-grid-pre-tool-300.txt`). Let f be Modal's time
per slice over the Mac's:

- at f up to 1, if a worker starts in 300 s or less;
- at f up to 1.5, if a worker starts in 175 s or less;
- at f up to 2, if a worker starts in 100 s or less;
- at f of 3 or more, never.

The runbook's measured Modal slowdown for single-core materialize work, 3.3
to 7.6 times per chunk, would not fit. October's sequential run, under an
older scorer on free-threaded CPython, took 5 to 10 minutes per slice. That
is 6 to 9 times the Mac times above in chunks 1 to 4, for reasons not
tested.

**Placement and the cap.** The plan runs non-preemptible. The scorer has no
resume. At the preemption rate measured in "Preemption and restarts" (about
0.67 per hour), a preemptible attempt of two to four hours, the span of
the simulated runs that fit, would finish only 26% to 7% of the time.

`HEAD_TO_HEAD_COST_CAP_USD` sets the class timeout: the cap divided by the
class's non-preemptible list price,
`(16 × $0.0000131 + 288 × $0.00000222) × 3 = $0.00254688` per second
($9.17 an hour). At Max's $40 cap (10 October) that is 15,705 seconds
(4.4 hours). The plan's `max_wall_seconds` of 14,505 leaves the runner's
900-second reserve and 300 seconds for staging. Whether $40 is enough
depends on Modal's speed for this scorer, which only a run can measure. The
watcher below stops a run that will not fit.

Raising the cap changes `HEAD_TO_HEAD_COST_CAP_USD`, the plan's
`max_wall_seconds` (the new timeout less 1,200) and the figures the plan
tests pin. The CPU and
memory limits equal their requests, so the timeout bounds one attempt's
compute bill. This ceiling is not a cap on total Modal account spend. These
stay outside it:

- startup and image work outside the timeout;
- the check;
- storage;
- timeout-enforcement overshoot.

A changed plan is a new plan sha256 with a fresh runner budget. Record every
attempt's spend for this comparison in the run folder, and keep the total
inside Max's cap yourself.

Stage the inputs in the `policyengine` workspace. Set these variables to
the existing local files; the ledger path is the one used by Route A's
base. `upload-commands` only hashes files and prints commands: it performs
no upload. Run it first to refuse a digest mismatch before uploading.
If a CAS file already exists (the base may have staged the ledger), skip
that `put` and let check mode verify its digest; do not overwrite it. Both
H5s are in the `policyengine/populace-us` Hugging Face dataset under the
revisions named for their releases. A download of each, or the local
Hugging Face cache's copy, serves as the local file: `upload-commands`
rehashes whatever it is given.

```bash
# Pin the workspace for every Modal command here (see below).
export MODAL_PROFILE=policyengine MODAL_ENVIRONMENT=main
INCUMBENT_H5=/path/to/populace-us-2024-spm-20260915/populace_us_2024.h5
CANDIDATE_H5=/path/to/populace-us-2024-b5db384-8b0c1950b65f-20261024T083103Z/populace_us_2024.h5
LEDGER_FACTS=/path/to/consumer_facts_us_c5e5bf8.jsonl
python3 tools/modal_us_stage_plan.py upload-commands \
  docs/us-modal-stage-route-a-h2h-plan.json \
  incumbent_h5="$INCUMBENT_H5" candidate_h5="$CANDIDATE_H5" ledger_facts="$LEDGER_FACTS"

modal volume put microcosm-us-stage-inputs "$INCUMBENT_H5" \
  cas/sha256/6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84/populace_us_2024.h5
modal volume put microcosm-us-stage-inputs "$CANDIDATE_H5" \
  cas/sha256/2d9c8586c45c32e5ca27357317f4de93b526cc51dd28b15b71ed43e47e142e79/populace_us_2024.h5
modal volume put microcosm-us-stage-inputs "$LEDGER_FACTS" \
  cas/sha256/b85437390021777e746f507c5890305496baf5fc7f2c78ba08ddb090f4839801/consumer_facts_us_c5e5bf8.jsonl

# Validate locally, then check on Modal.
python3 tools/modal_us_stage_plan.py validate docs/us-modal-stage-route-a-h2h-plan.json
MICROCOSM_MODAL_PLAN=docs/us-modal-stage-route-a-h2h-plan.json \
  modal run tools/modal_us_stage.py
```

Require `CHECK OK`, including the pinned parser and all three volume
digests, before the paid run. Launch the paid run under launchd, never from a
session shell: a restart of the launching session kills a session-owned
client, and Modal then cancels the paid input (this happened to Route A's
base on 2026-09-29). Launch it with `--run --spawn`, which returns once the
stage is spawned (see "Commands"), and record the launch time, the app id
(`ap-…`) and the printed `function_call_id`. From the checkout that holds
this plan:

Each attempt gets its own local folder, `modal-runs/$R/attempt-N`: the
plan's run id, and so `runs/$R` on the volume, stays the same across
attempts, but the watcher must not read an earlier attempt's streams. It
refuses a folder whose streams hold scorer lines from before `started-at`.

Pin the Modal workspace and environment for every Modal command of the
attempt: the uploads and the check above, the launch, the watcher and the
fetch below. Another session can switch the active profile (`modal profile activate`,
`modal token new` or `modal token set`) or environment (`modal config
set-environment`) mid-run; the app list and the stop would then read
another workspace, and uploads would land where the pinned launch cannot
read them, using up the attempt on a failed start. `~/.modal.toml` on the
build Mac sets no environment
(checked 2026-11-16), so the workspace's default, `main`, is inferred:
confirm it with `modal environment list` before the launch. The watcher
refuses to start unless both are set.

```bash
R=route-a-h2h-d844-d1386-r1
A="modal-runs/$R/attempt-1"   # attempt-2 for a second attempt, and so on
mkdir -p "$A"
cat > "$A/launch.sh" <<SH
#!/bin/bash
set -euo pipefail
cd "$PWD"
export PATH="\$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin"
export MODAL_PROFILE=policyengine MODAL_ENVIRONMENT=main
export MICROCOSM_MODAL_PLAN=docs/us-modal-stage-route-a-h2h-plan.json
date -u +%Y-%m-%dT%H:%M:%SZ > $A/started-at
exec modal run --detach tools/modal_us_stage.py --run --spawn
SH
chmod +x "$A/launch.sh"
```

Submit that script as a transient launchd job. On the build Mac the helper
is `lsubmit.sh <label> <log> <cwd> /bin/bash <path to launch.sh>`; any
launchd submission whose parent is launchd works. Do not run `launch.sh`
directly in a session shell. Read the app id (`ap-…`) from this attempt's
launch log, where `modal run` prints it in its "View run at" line. Do not
take it from `modal app list`: every stage is the app `microcosm-us-stage`,
so another session's running stage is listed beside this one with the same
name, and the watcher would stop it on a `NO-GO`. The watcher refuses an app
created more than `WATCH_CREATED_SLACK` seconds (60) before `started-at`, or
one whose creation time it cannot read, but it cannot tell this attempt's
app from another session's launched after `started-at`.

**Go/no-go.** As soon as the app id is known, start
`tools/us_head_to_head_watch.sh` as a second launchd job, from the same
checkout:

```bash
lsubmit.sh <label> <log> "$PWD" /usr/bin/env \
  PYTHON="$(command -v python3.14)" MODAL="$HOME/.local/bin/modal" \
  MODAL_PROFILE=policyengine MODAL_ENVIRONMENT=main \
  /bin/bash tools/us_head_to_head_watch.sh \
  <ap-id> modal-runs/route-a-h2h-d844-d1386-r1/attempt-1 \
  docs/us-modal-stage-route-a-h2h-plan.json \
  docs/evidence/us-h2h-speed/chunk-weights.json
```

Write the attempt folder literally, as here, rather than `"$A"`: this line
may run in a fresh shell, where `$A` is empty and the watcher refuses to
start (exit 2), leaving the run unwatched though still bounded by the
runner's budget.

Pin `PYTHON` and `MODAL` too: launchd's `PATH` is short, and macOS's `/usr/bin/python3` (3.9)
cannot run the projection, which needs CPython 3.11 or later and only its
standard library. The watcher gives the projection a trial run before it
watches, and refuses to start (exit 2) if it does not answer.

The watcher streams `modal app logs` into `$A/app-N.log`, one
file per stream. A stream that ends while the app runs is restarted within
`WATCH_STEP` seconds the first time between two polls; a second end before
the next poll waits for that poll, up to ten minutes. Each poll also
restarts a stream that has ended before it reads the files, so a dead
stream is never read as a quiet scorer: the new file starts empty, which
holds the estimate until it delivers. Whether a fresh stream
replays what the app printed before it is not known (it has not been tried
against a live app), so start the watcher as soon as the app id is known,
before the runner has pulled and staged its inputs. Slice lines a restart
misses show up as `log_gap` once the
parent's later lines arrive; a lost pool-opening line shows up as `log_gap`
as soon as that pool's other lines do; a lost worker-start line, which the
parent's later lines cannot reveal, shows up as `log_gap` once the rebuild
no longer fits the log: it starts a slice after it ends, meets a submit
that took no token and started no worker it can see, or counts starts it
cannot explain (no intact simulated log does any of these). A stream
restarted after the last one ended, if it does not replay, leaves a
stretch no stream covers (unless it loses only part of one second's lines,
below), which the projection reports as `stream_holes` and the watcher
alarms on, once. The restart before acting on a `NO-GO` keeps the old
stream running until the next poll, so a restart of a stream that had not
hung leaves no such stretch (below). A slice line lost in a hole reads as
a straggler before any `log_gap` shows, so after a hole the projection
gives `WAIT` while a slice that began before the hole ended has no line
(`hole_suspects`); a slice still running clears it when its line arrives,
a lost one becomes `log_gap` when the parent takes its result. A
restart that loses only some of one second's lines, while lines on both
sides of the loss share that second, leaves no such stretch: the
projection marks a hole only where a stream's first record comes after the
second the earlier streams reached. No hold then applies, and a lost slice
line reads as a straggler until the parent's receive line shows the gap;
until then the estimate can give a false `NO-GO` with no damage flag
(`docs/evidence/us-h2h-speed/README.md`, lost lines, gives a simulated
case). A start line lost in a hole leaves the rebuild a worker short and
its start cost off, which makes the estimate read late, the false-stop
direction, until the rebuild needs the missing worker and shows `log_gap`.
In a pool with fewer slices than two per worker it may never need it, and
it places that worker's slices on another, so the pool's measured slice
times read long too (in a simulated pool, a lost 34 s start read 62 s
slices as 127 s). No later line tells that from a restart that lost
nothing, but each worker prints its start line once, so a pool that has
logged a start for every worker has lost none. Until then, after a hole
that could hold the pool's start lines (one ending once the pool opened
and beginning before its release line), a time `NO-GO` is held as `WAIT`
(`starts_unconfirmed`): for the incumbent, past its release, for as long as
the candidate's estimate reads its timing (its start cost, pace or
first-slice extra, or its departures from the prior for a chunk the
candidate has not measured). The hold leaves a stall's `NO-GO` as it is,
and the watcher raises `ALARM` on it rather than stopping the run (below).
A newest stream with nothing in it yet beside an earlier one with records
may be a hole that has not ended: the estimate and
the stall check wait for its first record (`newest_stream_empty`). The
projection reports a stream that begins in the very second the earlier
ones reached and repeats records from it as `restart_overlaps`, and counts
each record there once, so that second may come up short. It does not
report one that repeats none, having lost lines from that second (above).
It reads `app-2.log` before `app-10.log`. `log_gap` raises a separate
alarm, once, so the watcher still reports a lost line found after a hole.
The runner prints its `BUDGET:` line just
before it starts the tool, every time, so streams with scorer lines but no
`BUDGET:` line began late or lost it and may have missed a shorter budget:
that is `log_gap` too (`"runner"`). An `ATTEMPTS:` line, printed before
staging, does not stand in for it: its budget can be longer, since
`BUDGET:` cuts it to the time left before the class timeout. Every
ten minutes the watcher runs `tools/us_head_to_head_projection.py` on those
files, the plan, `started-at` and the chunk weights. The projection:

- rebuilds both pools from the scorer's lines, under the on-demand model
  above;
- measures each chunk's seconds per slice, the start cost and the extra
  cost of a worker's first slice;
- replays the rest of the run: the incumbent's remainder, the candidate's
  whole pool, then 600 s for the comparison and scorecards.

It answers one of three verdicts:

- `WAIT` until a chunk has three measured slices. In the simulated grid,
  that is 600 to 3,000 s in. Also `WAIT` while the streams have lost lines
  (the report's `log_gap`: the parent took a result whose slice line is
  missing, a pool's lines came without its opening line, or the rebuild
  does not fit the log), because the rebuilt pool is then wrong in an
  unknown direction; after a hole while a slice from before it has no
  line, or in place of a time `NO-GO` while a pool the hole could reach has
  not logged a start for every worker (for the incumbent past its release,
  only while the candidate's estimate reads its timing); and while the
  streams began late (no `BUDGET:` line), when it is `GO` only once the candidate has scored every slice
  (stopping then would throw the scores away) but a `NO-GO` against the
  shortest budget seen still holds. The watcher raises `ALARM` once when
  either happens, or on `stream_holes`; once `log_gap` shows lost slice or
  opening lines, and after lost worker-start lines while the
  `starts_unconfirmed` hold applies, nothing ends the run before the
  runner's budget, and a stall raises `ALARM`. A lost incumbent start can
  leave no `log_gap`, so once its hold lifts a time `NO-GO` can end the run
  again.
  The simulated search (`docs/evidence/us-h2h-speed/lost-lines.txt`)
  removes whole seconds of the log, and its restarts inside one second lose
  no lines, so it does not cover a restart that loses part of one second's
  lines, which can give a false `NO-GO` to a run that fits (above). At the
  polls it judged after lost stretches (up to 1,200 s after the last) and
  after restarts inside one second (the next three 600 s polls), no lost
  stretch gave `NO-GO` where the intact log gave none for runs with 265 s
  to spare, and none moved the estimate later at polls that hold did not
  cover; a hold can last past those polls. A restart that split one
  second's lines between streams, losing nothing, did move it up to 24 s
  later, the largest seen and not a bound. Otherwise the restarts searched
  cost the early stop, not a wrong one: one that lost nothing while the
  incumbent's workers were still starting delayed a `NO-GO` by up to
  8,400 s ($21.39); logs with lost stretches gave `WAIT` at many polls
  where the intact log gave `NO-GO` (the search did not measure how long
  that delays a stop), and at some polls read early enough to give `GO`
  where the intact log gave `NO-GO`.
- `NO-GO` when the estimated end is past the tool's budget, or the log has
  stalled. The budget is the plan's 14,505 s from `started-at`, or less
  when the runner's `BUDGET:` line (or an `ATTEMPTS:` line) says so. A
  stall is no scorer line for an hour, or for four times the slowest slice
  if that is longer, counted from `started-at` until the first line
  arrives. The watcher stops a run only on the first kind: a stall comes
  with no line printed after a restart, so the watcher raises `ALARM` on
  it instead (below).
- `GO` otherwise.

How the estimate has done so far (the estimate gives `NO-GO` at the times
below; the watcher stops the app a poll later at the earliest):

- On the one real pool log (three workers, Mac), it came 0.4% to 10% early.
  The worst poll came while chunk 5 slowed within itself (slices 1 to 12 at
  227 s, 13 to 29 at 288 s, cause unknown): a chunk in progress is paced by
  the slices that have ended.
- In the simulated grid, every run that does not fit got `NO-GO` by
  3,000 s ($7.64). When chunk 5 ran 1.5 times slower than the weights say
  for both artifacts, that took up to 5,400 s ($13.75). When only the
  candidate's chunk 5 ran slower, which nothing shows until the candidate
  reaches it, last, runs that did not fit got `NO-GO` at 7,800 to 12,000 s
  ($19.87 to $30.56).
- Whole-second stamps bias the first chunks slow: on the toy pool in the
  tests, ties misdate three slices with no note and chunk 1 reads 6.3% slow
  (chunk 2 5.5%); on simulated 16-worker pools chunk 1 read more than 5%
  slow in 29 of 200. A run that fits with less spare than that can be
  stopped.
- When the incumbent's measured chunk 5 departs from the weights, the
  estimate carries that departure onto the candidate whether or not the
  candidate shares it: 300 to 600 s late on the grid (f = 1 to 1.75), and
  about 800 s late in review r4's chunk-by-chunk scenario even with the
  pooled ratio.
- "Fits" keeps the 600 s allowance after the last slice. That allowance is
  unmeasured for the candidate (the measured 12 s tail is the
  incumbent's), so the watcher stops a run whose last slice ends less than
  600 s before the budget, though it would very likely complete: f = 2,
  T = 175 s (last slice at 13,941 s) gets `NO-GO` at 1,200 s ($3.06).
- No simulated run that fits got a `NO-GO` in the grid that starts the
  tool at `started-at`. With 300 s before the tool starts, the f = 1,
  T = 300 s run, which fits, got one at 1,200 s (above). The grid scales
  every chunk by one factor, though. When the prior is off on the one
  chunk the first estimate measures, that estimate is off by the
  departure's share of the scoring still ahead: with chunk 1 at 1.1 times
  the prior, late by up to a tenth of it. A run that fits with less spare
  than that can be stopped, and a stop cannot be taken back.
- The grid also gives every worker start one cost, and with uneven start
  costs the estimate can give `NO-GO` to a run that fits, with no line
  lost. In the simulated d844 shape with a 320 s first start and 200 s for
  each of the rest, the last slice plus the 600 s allowance ends at
  11,309 s (`docs/evidence/us-h2h-speed/lost-lines.txt`). With an 11,574 s
  budget (265 s to spare), the whole log, polled every 5 s, gives `NO-GO`
  from +670 to +1,780 s (11,839 s at +1,200 s) and again from +3,975 to
  +4,770 s, with no damage flag. So the watcher stops the run at most of
  its poll phases (inferred from its rule): one that polls at +900 and
  +1,500 s stops it, and one that polls at +1,200 and +1,800 s does not
  (`docs/evidence/us-h2h-speed/README.md`, lost lines, gives the count).
  Nothing has measured how much worker start-up varies on Modal.

Memory is reported in each verdict but never judged; the class limit and
the scorer's 20 GiB guard bound it. The estimate is not a bound either: the
class timeout and the runner's budget bound the spend.

On a `NO-GO` that comes through a restart of the stream, with a scorer
record printed after that restart (below), the watcher runs
`modal app stop`, confirms the stop in `modal app list`, and retries up to
`WATCH_STOP_TRIES` times (default 5).
Every poll and action goes to `go-no-go.log`. Its exit codes:

- 0: the app is no longer running and the watcher did not stop it: it
  finished, or the runner's budget, the class timeout, a crash or a stop by
  hand ended it.
- 3: stopped on `NO-GO`.
- 4: stopped because the projection gave no usable verdict for three polls
  in a row. A `WAIT` more than `WATCH_WAIT_GRACE` seconds past the budget's
  deadline counts as no verdict. That escalation acts only after the class
  timeout, so it cleans up rather than saves spend.
- 5: a stop it could not confirm. It has written `$A/ALARM`;
  stop the app by hand.
- 2: bad arguments, or a refused start: `MODAL_PROFILE` or
  `MODAL_ENVIRONMENT` is unset, the folder holds an earlier attempt's
  streams, the app is not running, it was created more than
  `WATCH_CREATED_SLACK` seconds before `started-at` or its creation time
  cannot be read, `modal app list` could not be read or
  did not list the app in three tries, or the projection did not answer
  its trial run. A refused start is written to `go-no-go.log` and `ALARM`.

An app list that cannot be read, that does not have the shape the watcher
expects, or that does not list the app (as a list from another workspace
would not), never counts as stopped: a stop is retried until confirmed
or `WATCH_STOP_TRIES` run out (exit 5), and a log stream that ends while the
list cannot be read is restarted, not taken as the app's end. Settings
(environment):
`WATCH_INTERVAL` (seconds between polls, 600), `WATCH_STEP` (seconds
between checks that the stream is alive, 10), `WATCH_MAX_FAILURES` (3),
`WATCH_WAIT_GRACE` (1800), `WATCH_STOP_TRIES` (5), `WATCH_STOP_WAIT`
(seconds after each stop request, 30), `WATCH_START_TRIES` (3),
`WATCH_START_WAIT` (10), `WATCH_CREATED_SLACK` (60), `WATCH_SETTLE`
(120), `WATCH_READY` (30), `WATCH_RECONNECTS` (2), `WATCH_KILL_GRACE` (5),
`MODAL`, `PYTHON`, and the required
`MODAL_PROFILE` and `MODAL_ENVIRONMENT`.

`ALARM` is only a file. Nothing notices it, or a watcher that has died, and
a launchd job does not survive a reboot. Whoever launches the run checks
`go-no-go.log` and `ALARM` while it runs.

A `modal app logs` stream can hang while its process lives on: the
modal 1.3 client sets no deadline or keepalive on it (read from its source;
not seen to happen). A hung stream reads as a scorer that has gone quiet,
which the time rule or the stall check turns into `NO-GO`. It can hang
after its file grew earlier in the same poll interval, so growth since the
last poll does not show that the stream still delivers: in the simulated
d844 shape at f = 1, T = 300 s, a stream that grows after the +11,400 s poll
and hangs at +11,580 s gives `NO-GO` at +12,000 s, estimating 14,925 s,
where the whole log gives `GO` at 14,240 s. So the watcher never acts on
the first `NO-GO` after a `GO` or `WAIT`, or after the watcher starts: it
starts a new stream, whether or not the file grew, and leaves the verdict
to the next poll. The old stream runs on beside the new one until the next
poll has projected both, and the watcher then ends it. So a restart of a
stream that had not hung leaves no hole, even when the new stream does not
replay what the app printed before it. The watcher also does not act on a
`NO-GO` read from a stream that started less than `WATCH_SETTLE` seconds
(120) earlier, which may still be replaying an old stretch.

A later `NO-GO` stops the app only when a stream started at or after the
last restart holds a scorer record stamped after both the poll before (the
restart's own, or a later one) and the stream's own start, counted from
`WATCH_READY` seconds (30) after its launch on the projection's clock. What
a stream replays covers the log only up to its connection, which a client
makes within those seconds (inferred), so a replay alone never passes,
whichever restart, reconnect or replacement started the stream; and a
stream that delivered after the restart but has since ended or hung cannot
vouch for a later poll (review r9). A
restart that could not create its file, or a new stream that replays only
what the hung one had, shows no such record, and the frozen log gives
`NO-GO` again (16,125 s at +12,600 s in the case above; review r9). A
scorer that has gone quiet shows none either, and the log cannot tell it
from those, so the watcher no longer stops a stall, or a run with no scorer
record an hour after the launch. Without such a record it raises `ALARM`,
once per run of `NO-GO`s, starts another stream up to `WATCH_RECONNECTS`
(2) more times, and otherwise leaves the run to the runner's budget (before
the tool starts, to the class timeout); whoever launched the run then
checks the app by hand. The next `GO` or `WAIT` re-arms the restarts; a
poll with no verdict does not, and nor does a `WAIT` that only waits for an
empty newest stream (`newest_stream_empty`), since a second reader left
connected but silent would otherwise re-arm them at every `NO-GO` (review
r9). The record shows that a new connection
delivered a line printed after the last poll, not that it still delivers at
the poll that reads it: a new stream that does so and then hangs, or a delay
that every stream shares, can still give a stale `NO-GO` (inferred; nobody
has seen either).

Every stop on a `NO-GO` therefore comes at least a poll after the first
`NO-GO`, about $1.53 more than the grid's times above, and later when a
`GO` or `WAIT` falls between `NO-GO`s, since each one re-arms the restart
(a `WAIT` on an empty newest stream does not). The stop after three polls
with no usable verdict (exit 4) needs no `NO-GO`. In a model of
the watcher's poll loop over the projection (simulated, in PR #1190's
review record), the restart moved the stop by at most 600 s in 44 d844
runs that overrun (16 against the plan's 14,505 s, 14 against budgets
600 s short of the true end and 14 against 1,800 s short) and by
up to 2,400 s ($6.11) in 78 runs of seed 3's random pools against budgets
600 s short; in two of those the runner's budget ended the run less than a
poll after the first `NO-GO`. With 265 s to spare, the modelled watcher
stopped 3 of 92 runs that fit, where one that acts on the first `NO-GO`
stopped 11. The model stops on every `NO-GO` that comes through a restart;
the watcher also needs a line printed after the last poll by a stream
started since the restart, which a run still scoring prints within a poll
(inferred), so the figures assume that.

When the old stream had hung, only a new stream that replays carries what
the app printed after the hang. One that does not leaves a hole from the
hang to its first record, and the holds above can keep a time `NO-GO` as
`WAIT`: in the lossless search, a restart that lost nothing while the
incumbent's workers were still starting delayed a `NO-GO` by up to
8,400 s ($21.39). A new stream that does not replay also holds the
estimate and the stall check until it delivers a record.

Nobody has run two `modal app logs` streams of one app at once, as each
restart does for one poll interval. A new stream gets `WATCH_READY`
seconds (30) to show it works: by then it has delivered a scorer record,
or it still runs. One that ends with no record while the old one runs, as
a refused second reader would, makes the watcher end the old one and
reconnect one stream at a time, up to `WATCH_RECONNECTS` tries, and raise
`ALARM` if none works. That gives up the overlap, so a reconnect that does
not replay leaves a hole. If Modal both refuses a second reader and does
not replay, every restart becomes such a reconnect, the hole's holds give a
`WAIT` that re-arms the restart, and each run of `NO-GO`s can end in
another such `WAIT`, so only the runner's budget may end a run that
overruns (inferred; the hole alarm goes out once). A stream
that runs but delivers nothing leaves the newest file empty, which holds
the estimate and the stall check (`newest_stream_empty`). After two such
polls in a row the watcher replaces that stream, once a poll, up to
`WATCH_RECONNECTS` times, then raises `ALARM` and leaves the run to the
runner's budget. A replacement started alone gets the app to itself, so if
Modal serves one reader at a time it delivers, and the next `NO-GO` stops
the run once that stream shows a line printed after its own start and the
last poll (inferred). Each stream the
watcher ends gets TERM, then KILL after `WATCH_KILL_GRACE` seconds (5), and
the watcher reaps it, so a client that ignores TERM cannot hold the loop;
a replaced stream still running when the watcher exits ends the same way.
The watcher signals only a pid that is still its own running child, so a
pid that a stream which already ended has freed gets nothing.
Only the tests' fake `modal` has exercised these paths (Modal's behaviour
is inferred). The watcher's other Modal calls (`app list`, `app stop`) and
the projection have no timeouts, so a hung one would freeze its loop,
leaving only the runner's budget to end the run; nobody has seen one hang.

It detects and uses Modal CLI 1.4's `--follow` and 1.4.2's `--yes`. Its
tests run it against a fake `modal` only: never test its stop on a live
app.

If the watcher dies, start it again on the same attempt folder. It numbers
new streams after the files it finds, and the projection counts each record
once across streams. A relaunch gets a new attempt folder. An attempt
ended from outside the runner (the watcher's or a hand `modal app stop`,
the class timeout or a container crash) writes no receipt;
record its spend in the run folder. One the runner ends itself (a scorer
failure, or its own budget stop) still pushes its state and writes a
receipt, which `verify-receipt` rejects as not completed but which holds
its logs. Another attempt is a new spend against Max's cap and needs his
go.

Once the stage ends, read its receipt name from the runs volume
(`runs/$R/receipts/`) and fetch that `score-<utc>.json` and the two
scorecards. The receipt's `outputs` lists their relative paths, byte counts
and sha256s. Fetch the tiny complete state, including the logs, so strict
verification covers everything:

```bash
export MODAL_PROFILE=policyengine MODAL_ENVIRONMENT=main
R=route-a-h2h-d844-d1386-r1
mkdir -p "modal-runs/$R"
modal volume get microcosm-us-stage-runs "runs/$R/receipts" "./modal-runs/$R/"
modal volume get microcosm-us-stage-runs "runs/$R/state" "./modal-runs/$R/"
RECEIPT="./modal-runs/$R/receipts/score-<utc>.json"
python3 tools/modal_us_stage_plan.py verify-receipt "$RECEIPT" \
  --state-root "./modal-runs/$R/state" --strict
ls -l "./modal-runs/$R/state/h2h.json" "./modal-runs/$R/state/h2h.md"
```

Use the actual receipt name and confirm the downloaded directory layout
(Modal CLI versions can add a level; see "Commands"). Verification requires
`COMPLETED` and no budget stop, and rehashes both scorecards and every
other state file. Inspect `h2h.json` and `h2h.md` only after it passes. A
stage the watcher stopped writes no receipt; its attempt record under
`runs/$R/attempts/` stops advancing. A successful receipt proves those
bytes; Max's d844 decision remains separate from running this comparison.

## Preemption and restarts

Functions run on Modal's preemptible placement unless the plan sets
`"nonpreemptible": true`. When Modal preempts a container it restarts the
function on the same input, from zero, whatever `retries` says
(modal.com/docs/guide/preemption). The 23 September acceptance run was
preempted twice. The state is mirrored and the receipt written only when
the tool exits, so a preempted attempt's tool work is lost, but it is
billed.

**The attempt ledger.** Each attempt writes
`runs/<run_id>/attempts/<stage>-<attempt id>.json` when it starts and
rewrites it every 120 seconds until it ends: through the lock wait, input
staging, the tool, hashing and mirroring. The record ends with one outcome.

| Outcome | When | Charged to the budget |
| --- | --- | --- |
| `receipt` | the tool ran and a receipt was written, COMPLETED or FAILED | no |
| `refused` | the lock or the budget stopped it before it staged anything | no |
| `error` | any exception after its first record: a digest mismatch, a failed pull or mirror, a pulled-state mismatch, a runner bug | yes |
| none | preempted (or still running) | yes |

**The budget.** A new attempt charges every unfinished attempt of the same
plan (same `run_id`, stage and plan sha256) to `max_wall_seconds`. Its tool
gets what is left, and it refuses to start with less than 60 seconds. A
preempted attempt is charged from the start of `_run_stage` to its last
record, so the charge leaves out the container's cold start and image load,
up to 120 seconds after the last record (more if a heartbeat write failed),
and the preemption grace period. A stop at the budget is not a preemption:
the tool is stopped, the state mirrored and a FAILED receipt with
`stopped_at_budget` written, so that attempt is finished and launching the
same plan again gets the whole budget again. To launch past a spent budget,
raise `max_wall_seconds` or use a new `run_id`. Any change to the plan,
`nonpreemptible` included, is a new plan sha256 and a fresh budget.

**The lock.** Two attempts of one run would race on its state directory,
so the ledger is also the run's lock. An attempt refuses to start while an
earlier attempt of the same run, of any stage or plan, is still writing its
record. A record less than 300 seconds old is ambiguous, because Modal
restarts a preempted input within moments. The new attempt waits 270
seconds (two heartbeats) and reads again. A record that moved belongs to a
running attempt, and the new one refuses; a record that did not move
belongs to a dead one, and the new attempt starts. A restart after
preemption can therefore spend up to 4.5 more minutes. There is no
override: a dead attempt stops blocking after one wait, and a running one
must not be raced. Modal volumes have no atomic lock, so two attempts that
start within one volume commit of each other can both pass; run one stage
of a run at a time. The check reports recent records without waiting.

**The state after a cut.** The mirror writes each file under a temporary
name and renames it, so it never leaves a half-written file. A preemption
during mirroring can still leave some files new and some old. The next
attempt verifies the pulled state against the run's latest receipt and
refuses that mix; start a new `run_id`.

**When to set `"nonpreemptible": true`.** Non-preemptible placement costs
three times the list price for CPU and memory (modal.com/docs/guide/preemption
and modal.com/pricing, read 23 September 2026): about $3.63 an hour for the
heavy class instead of $1.21. Set it for heavy stages expected to run
longer than about an hour. The acceptance run was preempted twice in about
2.97 hours of running (after 54 minutes and after 2 hours 4 minutes), a
rate λ of about 0.67 an hour. Each preemption restarts the stage from zero,
so at that rate a stage of T hours on preemptible placement takes
(e^(λT) − 1)/λ hours in expectation:

| Stage length | Uninterrupted on preemptible | Expected preemptible hours and cost | Non-preemptible cost |
| --- | --- | --- | --- |
| 1 h | 51% | 1.4 h, $1.73 | $3.63 |
| 2 h | 26% | 4.2 h, $5.12 | $7.27 |
| 3 h | 13% | 9.7 h, $11.78 | $10.90 |
| 6 h | 2% | 83 h, $101 | $21.81 |

Past about an hour a preemptible attempt is more likely than not to be cut
short. Non-preemptible placement pays for itself in expected cost from
about 2.8 hours. Before that it costs up to three times as much for a
result that arrives on time. A `max_wall_seconds` budget also usually stops
a long preemptible run before it finishes. Two preemptions in one run is a
small sample: a 95% interval for the rate runs from about 0.08 to 2.4 an
hour, so read the table as an order of magnitude. Light stages and short
heavy stages (calibrate took 7 minutes locally) are cheaper preemptible.

## Data placement

Inputs go to the `policyengine` Modal workspace. Upload only files that are
allowed there. On 29 September 2026 Max ruled that the IRS PUF files may sit
on the `policyengine` Modal volumes for Route A's base ("puf there is
fine"): the processed PUF (`puf_2024.h5`, `--puf-h5`) and the restricted
TY2015 IRS PUF CSV (`puf_2015.csv`, `--puf-source-year-csv`), both on
`microcosm-us-stage-inputs` under `cas/sha256/`. On 29 November 2026 he
answered "modal also fine". The d3486 ruling keeps `puf_2015.csv` and
`puf_2024.h5` there. The d3307 ruling reads his answer, with an earlier
remark of his that day, as a yes for licensed and PUF-derived files on the
workspace's volumes. That yes covers the base's checkpoints and
output on `microcosm-us-stage-runs` and, for later certified builds, the
release's checkpoints, weights and artifacts, the national H5 and the
certification files. Neither ruling puts the PUF files anywhere else (the
Hub, logs, receipts), and neither covers publishing. Logs hold only
what the tool prints. Receipts hold digests, sizes and paths, never file
contents.

## What this does not cover yet

- **The graph-native line (#893).** The DAG executor lives on #893's branch,
  not on main. Registering it means one more `ToolSpec` with its CLI, inputs
  and state layout. The executor runs nodes one after another, and the 1/15
  run peaked at 46.7 GB (#956). A full-source run needs the byte-transport
  and parallel-executor work first, plus a resource class sized from a
  measured full-scale peak.
- **The base stage on Modal is unmeasured.** It is registered (see
  "Route A's base stage") and sized from an older local run (A1d, seven
  builder commits before `4b57d15a2`); its Modal wall, peak, CPU visibility
  (`os.cpu_count()` in its container) and the runner's hashing and
  mirroring time are estimates until the first receipt, whose
  `peak_rss_bytes` is the first peak measured for this build. The
  check's write probe is the only measurement of the runs volume's write
  rate before then. Step 6 shows whether the platform reproduces the local
  bytes of the first two outer stages only. The local run left no output
  for the other 22, so whether Modal reproduces the Mac there is not known
  and cannot be checked against this reference.
- **Work lost to preemption, and memory kills.** A preempted attempt's
  tool work is lost: the state is mirrored only when the tool exits, and
  materialize has no resume point inside its chunk loop. (The base resumes
  from its last completed outer stage, but only from state an earlier
  attempt mirrored, that is, after the tool exited.) Non-preemptible
  placement avoids preemption (see "Preemption and restarts"). The heavy
  class sets a memory request but no hard limit. What Modal does with a
  container killed for memory has not been observed here.
- **Staging a US build's datasets.** Only UK builds write a staged-dataset
  bundle (their manifest's `outputs`, staged under `staged/<run_id>/` on a
  private repository), and the copied-back staging command reads only their
  manifest. The `package` stage writes a release directory with its own
  `release_manifest.json` (an `artifacts` mapping) and `sha256sums.txt`, which is
  also the name of the bundle's checksum file. A US bundle needs a private
  repository, a manifest that registers its outputs, and a command that reads
  it; none exists yet.
- **Certification.** A receipt proves which bytes a stage produced. It does
  not certify a release. Preflight (`tools/preflight_us_release_gates.py`)
  and certification still run on the output as before, on the build machine.
- **`prefetch`, the release, its two release-gate preflights
  (`preflight-base`, `preflight-release`) and certification on Modal.** They
  may run there under d3307 (see "The historical base plan"); publishing,
  the publisher's preflight included, stays outside it. No registered tool
  runs `build_us_fiscal_refresh_release.py` or `certify_build.py`
  yet. Four pieces of work come first:
  - register the stages;
  - measure the build's wall time since the build/certify split;
  - pin, as inputs, the run-time donors that `prefetch` fetches today: the
    ASEC unemployment archive, the SCF extracts, the SIPP donors and the ORG
    donor;
  - split certification so that each piece's class timeout, plus the hour
    the launch adds (`TELEMETRY_TOKEN_EXTRA_SECONDS`), fits the collector's
    24-hour token cap (`COLLECTOR_TOKEN_LIFETIME_CAP_SECONDS` in
    `tools/modal_us_stage_plan.py`). On the 24 October Route A build, the
    work after calibration, most of which certification now runs, took 52.8
    of 56.5 hours ([the release build rule](us-release-build-rule.md)).
