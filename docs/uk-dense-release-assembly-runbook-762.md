# UK dense line release assembly runbook (#762)

The dense line `microcosm-uk-2024-25-dense` is built on a spine of 15
geographic clones of every FRS household, each clone drawing its own small
area in the spine's own stages (microcosm#931), and calibrated to the national
and local target surfaces in one solve (`microcosm-build-uk --release-role dense`, the
graph driver `tools/build_uk_full.py`; `tools/build_uk_rowwise_candidate.py`
is a stub over it). It ships
as its own release, never the default one: a constant release id,
`dataset_role: non_default_local_area` (the role `local_area` in
`releases.json`) and an empty `default_datasets` map. Each build is published
once into its own folder, `releases/microcosm-uk-2024-25-dense/<build>/`,
through the emitter, and becomes the dense release's current build when its
verification report allows it, at upload or by a later promotion
(see [§5](#5-verify-stage-and-upload) and
[automatic promotion](automatic-promotion.md)); `releases.json` keeps the
national release as the repository's default. It
is registered as `("uk", 2025, "dense")` in the private repo
`policyengine/populace-uk-private`. One command,
[`tools/run_uk_cut.py local`](#run-it-with-run_uk_cutpy-local), runs every
step below in order, from the inputs to the upload; the numbered sections
describe what each step's tool checks.
Since microcosm#1124 (ruling of 2026-10-13, amended for microcosm#1301) the
line may ship the 150,000-household exact-k selection from that pool instead
of the whole pool, under the same requirements; see
[Sized release](#sized-release-microcosm1124).

The R16/R17 release verdicts recorded in the historical receipts used the
previous gate policy. They do not satisfy the current contract: four quality
gates now block release. No historical run was re-signed or recalibrated by the
PR #870 review fixes.

Since microcosm#1301 the rotated holdout and the incumbent-surface comparison
are opt-in diagnostics, not publication requirements. A release that skips
them says so: its manifest carries the `no_out_of_sample_claim` and
`no_incumbent_comparison` limitations, beside `engine_measurement` (how the
engine measured the file) and the names and reasons of the reviewed exclusions
the gates stood on. See [Optional diagnostics](#optional-diagnostics-microcosm1301).

## Run it with `run_uk_cut.py local`

```bash
uv run --no-sync python tools/run_uk_cut.py local --label <label> --review-date <YYYY-MM-DD>
```

`tools/modal_uk_cut.py --build local` runs this command in a Modal container,
with the review between the two builds on a person's machine
([The UK local-area build on Modal](national-build-runbook.md#the-uk-local-area-build-on-modal)).

`local` fetches the local recipe's inputs (the three FRS years, the other
survey files, the conditioned atomic-area supports and the Chronicle
artifact), runs the national `all`'s start checks (a clean checkout on
`origin/main`, the environment, write access to the release and staging
repositories through the installed emitter, register expiries, disk and
memory, the contract pins and the target surfaces), and then runs these
steps in one run folder, `<work dir>/cuts/<label>-<commit9>/`. Each step is
skipped when its outputs are already there and check out, so the same
command resumes a stopped run:

| Step | What runs | Done when |
|---|---|---|
| `local-reference` | resolves the local-area release's current build into `local-reference/`, with its input-mass and surface evidence | its record, dataset and evidence check out; a promotion later in the run changes nothing |
| `ladder` | `tools/build_uk_oa_ladder_artifact.py`, into `oa-ladder/` (downloads cached in `<work dir>/cache/uk-geography/`) | the ladder matches its summary's `output_sha256` |
| `dense-spine` | the spine of the local recipe, as `dense-spine` builds it | as for `dense-spine` |
| `local-env-preflight` | [§1](#1-pre-flight-the-environment), on `local-pins.txt` (the spine's and the ladder's digests from their own sidecars, the Chronicle artifact's from `tools/uk_cut_inputs.json`) | it passed on the same pins |
| `local-build-1` | [§2](#2-run-the-release-candidate), into `local-build-1/`, with `--review-date` and `--graph-store local-graph-store/` | one Logbook row and the report of its calibrated checks; if it failed no release check, its manifest and dataset |
| `local-build-2` | only after a sign-off: build 1's arguments with `--gate-review-date` and `--require-solve-reuse`, into `local-build-2/`, chained on build 1's row | as build 1, and it failed no release check |
| `local-signoff-verify` | only after build 2: [Verify build 2](#verify-build-2), into `local-signoff-verify/` | its result is `ok` and names build 2 |
| `local-candidate-preflight` | [§3](#3-pre-flight-the-finished-run) on the final build (build 2 after a sign-off, else build 1) | it passed on the same folder and results |
| `local-assembly` | [§4](#4-assemble-the-release-directory), into `releases/microcosm-uk-2024-25-dense/`, its summary saved as `local-assembly.json` | the folder and the summary of the final build |
| `verify`, `stage`, `upload` | [§5](#5-verify-stage-and-upload) | the folder lists the verification report this run's verification wrote, for the `--checks` modes and part files the run gives; the staged bundle holds it; `releases.json` lists the build and the upload step finished with an accepted code |

Build 1's review date, graph store and Logbook predecessor are recorded in
`state.json` when it starts. `--review-date` defaults to the day of the first
run, and a later run with another date is refused, so a retry and build 2
repeat build 1's.

**The sign-off.** When build 1 fails release checks, `local` reads which
from the report's `enforcement` block. If any of them is outside the three
whose registers [a sign-off](#sign-gate-only-failures-between-builds-microcosm1301)
drafts (`uk_target_fit`, `uk_local_target_fit`, `uk_local_area_support`) and
`uk_input_mass_parity`, whose entries the sign-off PR signs by hand with the
contract's `_UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256` re-pin, it names
them and exits 1: the solve has to change, and a new run builds again.
Otherwise it prints the drafter's command for build 1, with
`--out <run folder>/local-signoff`, names each hand-signed check the PR must
sign, and exits 6. For `uk_input_mass_parity` it records the input-mass
register's SHA-256 the first time it stops, and a rerun stops again with exit
6 while the checkout's register is unchanged, since the drafter's receipt
drafts none of its entries. A person drafts and reviews
the sign-off and merges its PR (branched from build 1's commit and merged
with a merge commit, as "The sign-off PR" says). Then, from a checkout of the
sign-off's head (the PR's last commit, which the merge keeps in main's
history), run the same `local` command. That commit differs from build 1's
only by the sign-off, so build 2 can reuse build 1's solve, and it descends
from build 1's, so `local` continues build 1's run folder, and says so. That
folder is the one of the label whose `state.json` records that build 1
stopped for a sign-off at a commit the checkout descends from; once its
build 2 has started, only at the commit build 2 runs at. Two such folders
are refused. A later commit than a finished build 2's starts its own run
folder. If build 2 started at another commit and didn't finish, `local`
refuses, naming the run folder and build 2's commit: rerun from that
commit, or pass `--retry-local-build` to retry build 2 at this checkout.

`local` runs build 2 only once the draft receipt is in `local-signoff/`, says
the failures are signable, was drafted from this build 1's report, and the
checkout's registers hold every drafted entry (the drafter's own check,
`draft_receipt_problems`); otherwise it prints what is missing and exits 6
again. Once build 2 is done, it no longer checks the receipt. Build 2's
`--gate-review-date`, the date its checks compare the registers' approval
windows with, is the one the draft receipt planned, or `--gate-review-date`.

To give up a run that waits for a sign-off (the sign-off is declined, say),
start the next build with another `--label`, or move the run folder aside;
otherwise every later commit of the label continues it, or refuses to start,
until its build 2 finishes.

**Retries.** A build stopped part-way leaves its folder; `local` refuses to
build over it, and `--retry-local-build` moves it aside as
`local-build-<n>.failed-<time>/`. Each attempt chains on the run's last
Logbook row: the stopped attempt's row, if it wrote one into its
`logbook-spool/`; else the predecessor the last attempt of that build was
given; else, for build 2, build 1's row. `--logbook-prev-row-digest` names
build 1's first predecessor; a rerun that repeats a value any attempt of
the run was started with changes nothing, since that attempt may have chained
a row on it. A folder holding two rows is
refused before anything moves: move it aside by hand and pass the last row
as `--logbook-prev-row-digest`, which then names the next attempt's
predecessor and joins the values later reruns of the same command may
repeat. `--retry-spine` does the same for the spine.

**Exit codes.**

| Code | Meaning |
|---|---|
| 0 | uploaded and made current |
| 5 | uploaded, not made current (see `logs/upload.log`) |
| 3 | verified and staged, not uploaded: the verification report's build group failed or it names no release candidate |
| 6 | stopped for the sign-off of build 1's failures |
| 1 | a failed start check, a build 1 without its report, or a failure no sign-off can exclude |
| 2 | refused (`REFUSED:` names why), for example a stopped attempt without `--retry-local-build`, or with `--require-collector-record` a current build the collector has no record of |

`--checks` sets the verification's check modes (the build mode is always
`enforce`; `--checks promotion=skip` uploads the build without making it
current), and `--no-staging` skips the `stage` step. The `verify`, `stage`
and `upload` steps are the national build's (steps 10 to 12 of
[Building a UK national build](national-build-runbook.md#building-a-uk-national-build)): `state.json` records
the checks modes, each part file's SHA-256 and the report's, and a rerun
reuses the release folder's verification report only while it is the
report this run's verification wrote, for the `--checks` modes and part
files the rerun gives. Otherwise it verifies again, so the upload carries
the report of what the rerun gives; once `releases.json` lists the build,
even after an upload step that failed, the rerun is refused (exit 2), since
verifying again would leave the folder holding a report the uploaded build
doesn't have. A verification that wrote no new report stops the run
(exit 2). With
`--require-collector-record`, for a run on Modal, whose emitter's event queue
file goes with its container, the run stops (exit 2) when the upload made
the build current and the collector hasn't accepted its releases-record
submission, and names the `microcosm-promote-release-build` command that
sends it again from a build machine. `local` refuses
`--publish`, `--re-resolve-reference`, `--reference-build`,
`--retry-national`, `--previous-h5` and `--spine-telemetry`, and a run
folder that holds a national run's steps (`all` with the same label at the
same commit).

## Prerequisites

- The four pins the run stood on (`spine`, `ladder`, `facts`, `manifest`).
  No signing key is needed: the local gate report carries no signature. It is
  tied to the build by its SHA-256, which the candidate manifest records in
  `outputs.local_gate_report.sha256` and the release manifest lists for
  `uk_local_gates.json`, and by its `release_id`, which must equal the
  build's attempt id. A build that no Logbook attempt bound writes the
  report with release id `unbound-uk-dense-attempt`, which is never
  shippable.
- For publication: `HF_TOKEN` (or `HUGGINGFACE_TOKEN`, or a token saved by
  `hf auth login`) with write access to `policyengine/populace-uk-private`,
  and the separately installed `microcosm-emitter` 0.25.0 or later, which the
  publication command starts as its child process and which uses the token it
  inherits, for the release commit and for submitting the build's calibration
  diagnostics to the collector. These come from your shell.
- The Ledger consumer artifact, the OA ladder, and the spine H5 with its
  sidecars: a geography-first spine of the doctrine's local recipe, the three
  pooled FRS years 2022-23, 2023-24 and 2024-25 at 5 geographic clones,
  unsampled, built as a release candidate on the three conditioned atomic-area
  supports `sources.yaml` registers (`tools/build_uk_frs_spine.py
  --release-candidate --n-clones 5 --frs-years 2022_23 2023_24 2024_25
  --frs-raw-dir 2022_23=<dir> --frs-raw-dir 2023_24=<dir>
  --atomic-support-ew <file> --atomic-support-scotland <file>
  --atomic-support-ni <file>`, with the licensed inputs; `tools/run_uk_cut.py
  dense-spine` writes this command). The build refuses any other spine before
  it solves (microcosm#931, microcosm#1765).
- Optionally, the incumbent extraction
  (`tools/extract_uk_local_incumbent_surface.py`), only for the opt-in
  incumbent comparison.
- The reference: the current build of the dense line, as `releases.json` in
  `policyengine/populace-uk-private` names it (microcosm#1095). Resolve it
  once, into a directory the run keeps:

  ```bash
  uv run --no-sync python tools/resolve_uk_reference.py \
    --release microcosm-uk-2024-25-dense --output-dir <reference-dir>
  ```

  This refuses a build that is withdrawn or has a failed gate in its
  `gate_summary.json`, and writes the dataset, its record (`reference.json`),
  `input_mass_reference.json` (its input-mass totals and carriers at its own
  solved weights, licensed-data aggregates that stay with the run) and
  `reference_surface.json` (the columns it exports and the inputs it carries,
  names and flags only). The build takes the last two
  (`--input-mass-reference`, `--reference-surface`): `uk_input_mass_parity`,
  `uk_export_surface` and `uk_release_input_coverage` are release-blocking on
  this line too and record `evidence_absent` without them, and the build
  refuses the two files if they name different builds. Until microcosm#1095
  the dense line was held to the enhanced FRS's input totals and inputs.

## 1. Pre-flight the environment

```bash
uv run --no-sync python tools/preflight_uk_local_release_candidate.py --env \
  --pins <pins.txt> --spine-h5 <spine.h5> --ladder build/uk/uk_oa_ladder_2021.npz \
  --ledger-facts <chronicle-uk-artifact-dir>
```

Fails closed and by name on a missing pin, a digest mismatch, or doctrine
constants that are not the ruled ones (the parameters of the
`uk_local_doctrine` and `uk_local_size_doctrine` entries in `uk/checks.json`).

## 2. Run the release candidate

```bash
uv run --no-sync python tools/build_uk_full.py --release-role dense \
  --release-candidate --input-h5 <spine.h5> --input-sha256 <spine> \
  --ladder build/uk/uk_oa_ladder_2021.npz --ladder-sha256 <ladder> \
  --ledger-facts <chronicle-uk-artifact-dir> --ledger-facts-sha256 <facts> \
  --ledger-manifest-sha256 <manifest> --seed 42 \
  --input-mass-reference <reference-dir>/input_mass_reference.json \
  --reference-surface <reference-dir>/reference_surface.json \
  --review-date <YYYY-MM-DD> --graph-store <graph-store-dir> \
  --spine-support-ew <file> --spine-support-scotland <file> \
  --spine-support-ni <file> \
  --logbook-prev-row-digest <previous row> --out <candidate-dir>
```

The three `--spine-support-*` files are the conditioned supports the spine
was built on, which the spine took as `--atomic-support-*` (microcosm#931).
They bind nothing: the build draws no area from them. Before it pins an
input, the build holds each to `sources.yaml`'s conditioned register. It then
recomputes the spine's area definition from them, and refuses a spine whose
`definition_sha256` is another. It also refuses a spine whose sidecar's
`resource_pins` or `stage_artifact_pins` are not this checkout's package's
for the stages it ran, as for a spine built at another commit whose resources
have changed since. A build that is not a release candidate on a bound spine
refuses the three flags, since nothing reads them, and so does the national
role.

Pass `--review-date` and `--graph-store` explicitly, even though both have
defaults. If this build's gate-only failures are signed (below), a second
build must repeat both to reuse this build's solve, and neither default
carries over: `--review-date` defaults to the day the command runs, which keys
a different solve on a later day, and `--graph-store` defaults to
`<out>/.graph-store`, which is empty under the second build's new `--out`.

**Retrying build 1.** `local` does this with `--retry-local-build`, as
described [above](#run-it-with-run_uk_cutpy-local). By hand: if build 1 fails
or is stopped, run it again into a new `--out`, never the failed attempt's. Each attempt writes its own Logbook row
under `<out>/logbook-spool/`, and nothing refuses an occupied `--out` for
build 1 (only build 2's `--require-solve-reuse` does), so a retry into the
same directory leaves two attempts' rows there. The drafter and `--verify`
refuse a run directory whose spool names two attempts, and the assembler reads
the last row by file name, which need not be the retry's, and then refuses
the mismatch with the gate report. Do not clear the failed attempt's row or
`failure.json` to reuse its directory either: the row is that attempt's
Logbook record. Repeat every other argument, with the same `--review-date`
and `--graph-store`, so that the retry reuses the nodes the failed attempt
finished; a failed attempt that took the default store is reused with
`--graph-store <failed-out>/.graph-store`. If the failed attempt spooled a
row, `--logbook-prev-row-digest` names that row's digest (its `row_digest`,
which is also its file name), the new tail of the `uk/local` chain, as for
build 2 below.

`--release-role dense` is required (microcosm#823): the role supplies the
solve defaults (seed 42, 2,000 epochs, learning rate 0.15,
`nation_nested_loss_family_sized_sqrt_count`), names the outputs `microcosm_uk_2024_25_local.h5` and
`microcosm_uk_2024_25_local.local_gates.json`, records itself in the
manifest, and refuses the national role's flags. The clone count K is the
bound spine's; `--n-clones` only asserts it. `--release-candidate` pins
the doctrine (bound 10, `nation_nested_loss_family_sized_sqrt_count`, 2000
epochs) and builds only on an unsampled spine of the local recipe (three FRS
years at 5 clones), built as a release candidate, whose geography binding is
a release's (microcosm#931, microcosm#1765): entry
`uk_local_household_base_release_candidate` of stage
`calibration.household_base` decides it, and the build stops with the
`calibration` part file written.
The rotated holdout runs only with `--rotated-holdout` (an opt-in,
report-only diagnostic; `--skip-holdout` no longer exists, and the national
role refuses `--rotated-holdout`). The engine may resolve in a single block or
per clone (`--engine-blocks K`, K the spine's clone count; any other count is
refused). Per clone, each block's engine weights are
scaled to the pool's mass, and in every simulation the block builds,
policyengine-uk's share formulas (`shareholding` and
`consumption_shareholding`, which `corporate_land_value` reads) are corrected
to the pool's denominator. A guard
judges every whole-population formula the block ran against the UK
declaration. Nothing a block computes may fall in the Universal Credit
rebalancing years (2026 on), where policyengine-uk draws new-claimant status
by benefit-unit position (microcosm#931). The measures receipt records the
representation exact only when every block applied the correction, its checks
of the engine's key totals and growth held, and its guard verdict was clean;
`exact_basis` (`pool_share_injection_with_population_guard`) names that basis.
Exact then means equal to one engine over the pool to float32 rounding, not
bitwise. A receipt without `exact_basis` predates the correction, when exact
meant identical copies. A per-block run is releasable only when it is exact.
While policyengine-uk draws new-claimant status by position, a calibration
year of 2026 or later therefore leaves every per-clone run inexact, and so
not releasable, and refuses every batched spine call. A block's scratch
engine holds no year after the calibration year (microcosm#1615): a measure
dated later is refused, and the block computes at no such year.
Best-effort staging telemetry uploads every 300 s by default on this
driver (the Hub allows about 128 commits per hour per repository).
For scale: at K=25 with `--engine-blocks 25` the graph driver's dense solve took
about 3 hours (2,000 epochs over 1.6 million households, M1 Max), each of three
size-search probes about as long, and the build peaked at 24.7 GiB (the
2026-10-11 100,000-household candidate). At K=15 the pool is 60 % of that size,
and the rowwise tool measured about 3.5 hours and 10 GB for an unsized build.
The pooled spine at K=5 holds about a fifth more FRS household rows than
K=15 on one FRS year (microcosm#1765). The spine of 9 December 2026 (commit
`f86cbdca4`) peaked at 52.2 GiB, its steps took 134 minutes in all, and its H5
is 6.6 GB.
A run with `--rotated-holdout` also runs the holdout, which repeats the dense
solve in each of its five folds, and in a sized build the size search and
refit too. Since microcosm#901 the
dense role runs through the [full-build graph](uk-full-build-graph.md): the
candidate directory also holds `candidate.json`,
`operations.json` and the `build.json` completion marker, the graph store sits
at `<candidate-dir>/.graph-store` unless `--graph-store` says otherwise, and
`--input-h5` must be a spine whose gate manifest matches the branch's gate
declarations and that is geography-first: stage `calibration.household_base`
stops the build on any other spine before it composes the build's graph, with
the `calibration` part file written (microcosm#931; 2.1 · 2).

**Every row's figures ship (María's ruling of 2026-10-26).** The build no
longer withholds the model figures of rows resting on fewer than ten source
households, nor of the rows that would give them back by difference
(microcosm#1262, #1383). Every row is judged by the fit gates and carries its
figures in the diagnostics, the targets table and the gate reports, so a
release goes only to the licensed private repository. The graph's evidence
summaries do not: if a summary carries a row's estimates or a failure line,
the build's graph step hands the collector no Orrery inputs. No build
publishes its graph to the public Orrery; its staged bundle submits the
graph's inputs to the collector, which keeps a licensed build's graph private
([UK graph inputs](orrery-publication.md)).

### Sized release (microcosm#1124)

A release candidate may add `--dataset-households 150000` to ship the exact-k
selection instead of the whole pool. It must carry the local size doctrine
(`local_doctrine.uk_local_size_doctrine`): 150,000 households, an exact-count
draw at π_hi 0.5, the refit baseline floored at 0.5 and a chi-square refit L2
penalty toward uniform weights at λ 0.0216, drawn with the solve seed. The role
fills those values when the request leaves them unset and refuses any other.
The microcosm#1301 amendment moved the size from 100,000, which K=15 could not
reach under the solver's L0 floor of 1e-7 (the search's open mass there was
about 94,500).

The size search runs in its own L0 bracket, from
`local_doctrine.UK_LOCAL_L0_SEARCH_FLOOR` (1e-10) up to the solver's ceiling
of 10; the solver's default bracket, [1e-7, 10], is unchanged for every other
caller. `--selection-initial-lambda` warm-starts the search and must lie in
that bracket: a value outside it, or one given without `--dataset-households`,
is refused when the command is parsed, never clamped. The microcosm#1301
release builds warm-start at 2.5e-8, and a second build repeats the first
build's warm start, not its selected penalty: the warm start keys the search,
draw, refit and holdout nodes. The search never probes a
penalty twice, and it stops with a named reason
(`search_floor_reached`, `search_ceiling_reached` or `bracket_exhausted`) when
a probe on a bound of the bracket asks to go past it; the size receipt records
the bracket as `selection_search_bracket` and every probe under
`selection_budget_search`. Every holdout fold's search (when
`--rotated-holdout` asks for one) starts from the same warm start in the same
bracket. The requirements are the dense line's (no matched-size scorecard):
every release-blocking gate passed and the pre-flight, which also checks the
size receipt and its search bracket. The release records the size, the
selected penalty and the bracket in its coverage (`size`) and a
`size_doctrine` limitation. The release identity is unchanged.

## Sign gate-only failures between builds (microcosm#1301)

A release candidate blocked only by failures that can be signed without
touching the solve is released by a second build at the sign-off's head.
Three gate-only registers take those sign-offs:

- national target rows (`uk_target_fit`, keys `name@2025`) in
  `target_fit_reviewed_exclusions.json`;
- local target cells (`uk_local_target_fit`, keys `family/area_code/metric`) in
  `local_target_fit_reviewed_exclusions.json`;
- areas below the support floor (`uk_local_area_support`) in the `exclusions`
  block of `local_area_support_exclusions.json`.

Any other release-blocking failure needs a solve change and a third build.
That covers per-family fit, the weight gates and the geography ladder.
Input-mass entries are the exception: they are signed by hand in the same PR,
with the contract's `_UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256` re-pin.

Draft the sign-off from build 1's run directory. Use a checkout whose
`uk/checks.json` matches build 1, because the tool decodes the full gate report
against it and refuses one that moved:

```bash
uv run --no-sync python tools/draft_uk_dense_signoff.py --run-dir <build-1> \
  --approved-by <reviewer> --approved-on <YYYY-MM-DD> \
  --gate-clock <planned build-2 gate clock> --out <outside-every-git-work-tree>/signoff
```

**What the tool checks.** It reads the full gate report, the `local` part's
file (the one the candidate manifest lists in `outputs.local_check_results`,
whose SHA-256 must match, or `*.local.check_results.json` for a build that
stopped before export), the `*.local_gates.json` (for the Logbook
attempt it is bound to), `*.targets.csv`, `*.area_support.csv`, the Logbook
row and the measure exclusions build 1's solve ran under. The local entries'
outcomes and the development-build test come from the part file. Those come from
`rowwise_candidate_manifest.json`, or, when build 1's gates stopped it before
the export, from `uk.full.target_compilation.surface.json`, which every build
that reached the calibrated gates leaves. It refuses any of these:

- inputs that disagree with one another;
- a report bound to no attempt;
- a development build (`--allow-dev-build` makes a dry run that signs nothing);
- a signable gate that failed closed;
- a window that leaves an entry premature or expired at the gate clock, or is
  longer than 92 days;
- a gate clock earlier than build 1's;
- a gate clock later than the earliest expiry among those measure exclusions
  and the local line's degenerate-register entries, which no sign-off can
  renew without changing the solve;
- national entries that break the national graph test's review invariant.

**What it drafts.** Every drafted entry carries `release_lines: ["local"]`:

- an entry for every signable failure;
- a renewal for a failing row whose entry is out of its window at the gate
  clock;
- the removal of every entry build 2 would fail as stale, unknown or out of
  its window, and of local entries that no row earns.

The national target-fit register is shared with the national line, which may
still stand on its entries, so an entry there that applies on every line is
never removed or replaced. When build 2 would fail it on the local line
(stale, premature or expired at the gate clock), it is rescoped to
`release_lines: ["national"]` and otherwise left as it is:

- An expired one also goes to review, because only the national line can
  renew or retire it. Kept beside approvals made after its expiry, it breaks
  the national graph test's review invariant, so the draft is then unsignable
  until the national line renews or retires it by hand and the draft is redone.
- A row build 1 still breaches keeps such an entry for the national line too.
  A register key holds one entry, so no local-only entry can be drafted beside
  it, and the row needs a hand sign-off. For a premature entry, a gate clock
  on or after its approval also works, since the entry is then in force.

Fit entries expire after 28 days and area entries after 3 months. Each reason
is templated: it names the key, the gate's bound or the floors the area
missed (policy constants), the build-1 attempt id and the full gate report's
sha256, plus any `--class-note` sentence and, for an area, its name. What the
tool cannot template it checks in three ways, and only these three:

- `--approved-by` must be a GitHub login (letters, digits and hyphens, at most
  39 characters) that starts with a letter. Only a login on the tool's
  `KNOWN_DIGIT_LOGINS` (`juaristi22`) may hold digits, since no rule on their
  shape tells a login from `ess7` or `rows-7`; a reviewer whose login has
  digits is added there by a reviewed change. `4521`, `rows-7` and `w312` are
  refused.
- `--class-note` text, `--area-name` names and `--adjudication` may carry
  digits only inside a citation of a repository on the tool's
  `KNOWN_REPOSITORIES` (this project's repositories and those it cites, in any
  case) and in an ISO date within 366 days of the day the tool runs, and never
  a percent sign in any form. A citation is an issue reference
  (`microcosm#1301`, `chronicle#359`, `uk-data#521` or `PolicyEngine/<repo>#N`),
  a GitHub URL of an issue or pull request
  (`https://github.com/PolicyEngine/<repo>/issues/<N>` or `.../pull/<N>`,
  optionally anchored `#issuecomment-`, `#pullrequestreview-` or
  `#discussion_r` with the comment's ten-digit id) or a GitHub URL of a file
  (`.../blob/<ref>/<path>`, whose path may hold digits). A citation right next
  to a noun a figure counts or belongs to (`uk-data#7 rows`, `household
  microcosm#4521`) is refused, as are a bare `#N`, an anchor outside a URL
  (cite the comment by its URL), another repository (`PolicyEngine/rows#7`) or
  another repository's short form (write `PolicyEngine/policyengine.py#553`), a
  comment cited as "issue comment <id>", a date far from today (`2045-12-31`)
  and any other number (`K=15`, `150,000 households`, a plan code such as
  `c9`, a bare year), before the build is read.
- The drafted entries then go through the contract's disclosure walk, and a
  finding refuses the draft: the entries go into a public pull request, though
  a release directory itself ships per-area support figures since María's
  ruling of 2026-10-26. On text, the walk catches only an area's support
  worded with its measured value, such as `rows 7 < 50`.

None of these checks catches a figure written in words, so scan the outputs as
described under "The sign-off PR" below. The degenerate register is never
touched.

The local reference generator keeps its own support-floor constants,
lockstep-tested against the area register. So the tool never edits the
`bound_despite_support_floor` block, and it never retires or renews the
exclusions of the areas whose cells the generator defers
(`SUPPORT_FLOOR_DEFERRED_AREA_IDS`: the Isles of Scilly and the City of
London). If build 2 would fail one of those entries, the area-support gate is
unsignable:

- a stale entry needs the generator to move, which changes the solve;
- an entry out of its window, or a `bound_despite_support_floor` approval out
  of its window, is renewed by hand, keeping its reviewed wording and lines.
  Then draft again.

Likewise, an input-mass entry on the local line that is out of its window at
the gate clock makes the draft unsignable: the tool never drafts input-mass
entries, so renew it by hand and draft again.

**Outputs**, in `--out`, which must lie outside every git work tree (the tool
refuses one inside this checkout or any other, and `.gitignore` also covers
`PRIVATE_review.csv` and `signoff-draft/`):

- `signoff.patch`: the registers, their key-set pins (the two target-fit
  registers' in `test_uk_terminal_gates.py`, the area exclusions' in
  `test_uk_weighted_integrity.py`) and a changelog fragment;
- `signoff_draft.json`: the receipt;
- `PR_BODY.md`: gate ids, build 1's attempt id and report digest, register
  entry counts, the national register's stale-risk and near-bound counts, the
  national entries for review, the reviewer, the adjudication, policy dates,
  the names of the entries that set the assembly deadline and the tests to
  run;
- `PRIVATE_review.csv`: mode 0600, holding per-row errors, every fit row's
  stale-risk and near-bound flags and per-area support figures. Never commit
  or post it.

The draft also counts stale-risk rows (signed rows within one point above the
25% bound, which build 2 fails as stale unless it reproduces build 1 exactly)
and near-bound rows (unsigned rows within one point below it). Only the
national register's counts reach `PR_BODY.md` and the receipt. A local cell's
key is in the patch, so a public count of signed cells next to the bound would
bracket a named sub-GOR estimate: the local registers' counts are printed on
the tool's standard output and kept as flags in `PRIVATE_review.csv`.

The tool also prints the range of gate clocks build 2 may use, and the receipt
and `PR_BODY.md` give the **assembly deadline**, where that range ends: the
earliest expiry among the measure exclusions build 1's solve ran under, the
local line's degenerate-register entries and every gate-only entry build 2's
gates hold to its window after the sign-off: those on the local line, every
`bound_despite_support_floor` family whatever its line, and the local line's
input-mass entries. The range starts at the latest of build 1's clock and
those entries' approvals, and build 2 refuses a `--gate-review-date` outside
it before anything runs. Build 2, its verification and the release
assembly must all run by that date. Assembly and upload check the measure
exclusions on the day they run, and renewing a measure exclusion or a
degenerate-register entry changes the solve, so it would need a third build.

**The sign-off PR.** Branch from build 1's commit and `git apply` the patch.
Run the tests `PR_BODY.md` lists. Before committing the patch or posting the
body, scan both `signoff.patch` (every drafted reason, the adjudication and
the reviewer) and `PR_BODY.md` for disclosure: no estimate, error, weight or
support figure, in digits or in words. Merge with a merge commit, so that
build 2's commit stays in main's history.

### Second build: reuse the first build's solve (microcosm#1301)

When build 1 is blocked only by failures signed in gate-only registers, build
2 runs at the sign-off's head. It repeats build 1's command with every
argument, the sized-release ones included, and the same `--review-date` and
`--graph-store`. It changes only the output directory and the Logbook
predecessor, and adds two flags:

```bash
uv run --no-sync python tools/build_uk_full.py <build 1's other arguments> \
  --review-date <build 1's review date> --graph-store <build 1's graph store> \
  --logbook-prev-row-digest <build 1's row digest> --out <new-candidate-dir> \
  --gate-review-date <inside the range the draft printed> --require-solve-reuse
```

- `--out` must be a new directory: one holding `build.json`, `failure.json` or
  any `logbook-spool/*.json` row is refused before the attempt opens, so a
  retry after a failed build 2 also needs a new `--out`. Build 1's would lose
  its bundle, which `--verify` and the draft receipt still need; a failed
  attempt's would end up with two Logbook rows, which `--verify` refuses.
- `--logbook-prev-row-digest` must name the tail of the `uk/local` Logbook
  chain when build 2 starts. That is build 1's row digest (the `row_digest` of
  the one row in `<build-1>/logbook-spool/`, which is also the file's name),
  unless another dense attempt has been recorded since, in which case it is
  that attempt's. Build 1's own value would fork the chain, and leaving both
  the flag and `POPULACE_LOGBOOK_PREV_ROW_DIGEST` unset would start a second
  genesis. The Logbook store refuses either row and the archive export refuses
  the chain, but the build itself does not check: the remote insert is
  best-effort and the digest keys no graph node, so it never affects solve
  reuse.

The calibrated gates evaluate their reviewed exclusions on the gate clock,
which may not precede `--review-date` or be later than today. With
`--require-solve-reuse` it must also lie in the range the draft printed:
before anything runs, the build refuses a gate clock before the approval of an
in-line gate-only or degenerate-register entry, or after the expiry of one of
them or of a measure exclusion the solve applied, and names those entries and
the usable range. An expired gate-only entry is renewed by a new sign-off;
renewing an expired degenerate-register entry or measure exclusion changes the
solve and needs a third build. Every node
before the calibrated gates is required from the store, and a miss stops the
build with `SolveReuseError` naming the missing nodes before anything
computes. A miss means something that keys the solve changed between the
builds; [the graph doc](uk-full-build-graph.md#a-second-build-that-reuses-the-solve)
lists what. Expect about 1–2 hours instead of a full build. Without those two
flags, build 1 must run with `--review-date` set to the planned approval date,
and build 2 re-solves.

### Verify build 2

Verify build 2 from a checkout at the sign-off's head:

```bash
uv run --no-sync python tools/draft_uk_dense_signoff.py --verify <build-2> \
  --build-1 <build-1> \
  --draft-receipt <outside-every-git-work-tree>/signoff/signoff_draft.json
```

Verification fails unless all of these hold:

- build 2 stood on every in-line entry at the checkout;
- no entry was stale, premature, expired or unknown, and no local-only entry
  was dormant;
- every receipt matches its register entry;
- no release-blocking gate failed;
- the local report passes the dense release contract;
- with `--draft-receipt`, every drafted entry is committed, no retired one is,
  and every rescoped one is committed for the national line only and otherwise
  unchanged (the receipt keeps it as committed before the sign-off);
- the assembly deadline, computed as the draft computes it from build 2's
  measure exclusions and the checkout's registers (every bound family and the
  local line's input-mass entries included), has not passed.

It warns when build 2 did not reuse build 1's solve, when its per-row errors
differ, and when the assembly deadline is two days away or less. The entries
expire: retire or renew them before `expires_on`, because
engine-free tests evaluate the committed registers at today's date.

## 3. Pre-flight the finished run

```bash
uv run --no-sync python tools/preflight_uk_local_release_candidate.py --candidate-dir <candidate-dir>
```

The pre-flight decides the `local_release` part of `uk/checks.json` on the
manifest and writes `<candidate-dir>/local_release.check_results.json`; each
failure names its entry. It reads the build's part files for `calibration`,
`national`, `local` and `local_diagnostic`, which the manifest lists with
their SHA-256 and size (`outputs.<part>_check_results`), and requires each to have
finished as a release candidate with every stage passed. Between them, the
pre-flight checks the manifest and the gate report for everything
the contract will demand: release posture attested, shippable, every
release-blocking gate passed, an exact engine population (a single block, or
one block per clone that the build recorded exact), the doctrine values (for a
sized run, the size doctrine, a realized count equal to the request and the
size search's L0 bracket), the spine's geography binding (`geography.assignment`:
the atomic law on exactly the conditioned supports `sources.yaml` registers,
on the spine's area stream, at the doctrine's 5 clones, the run's `n_clones`),
the doctrine's three FRS years (`doctrine.frs_vintages`; microcosm#1765),
the A15 census household uprating and A17 tenure
application, the measure exclusions and their windows, the holdout (recorded
as not requested, or, when `--rotated-holdout` asked for it, measured with
five folds and a finite mean, and in agreement with the request), the Logbook
row, the artifact digest. A build now records one block per clone exact only
when every block was corrected to the pool's share denominator with a clean
guard. The pre-flight does not require `exact_basis`, so a receipt from before
the correction, when exact meant identical copies, passes too; whether it
should is open for Max's review.

`--incumbent-manifest <incumbent-dir>/incumbent_local_surface_manifest.json`
checks that the extraction manifest you will attach exists. The pre-flight no
longer walks the shipped files for per-area support figures: a release ships
them since María's ruling of 2026-10-26 (microcosm#1301).

## Optional diagnostics (microcosm#1301)

Neither of these is needed to assemble or publish. Run them when there is
time; attach the incumbent comparison only when its result should ship with
the release.

**Rotated holdout.** `--rotated-holdout` on the build. The release then
records a `rotated_holdout` limitation with `claim: report_only` and the
coverage's `holdout` block (`run: true`); without it, `no_out_of_sample_claim`
and `holdout: {run: false, claim: none}`.

**Incumbent comparison.** This local score still compares with the uk-data incumbent's area weights: it is a different comparison from the gates' reference build (microcosm#1095), and that change leaves it as it was. Score the candidate, then measure the pinned
incumbent surface:

```bash
uv run --no-sync python tools/score_uk_local_candidate.py ... --output-json <candidate-dir>/score_vs_incumbent.json
```

The scorer's `--registry-json` is the candidate's target selection,
`<candidate-dir>/microcosm_uk_2024_25_local.target_selection.json` (the
manifest's `outputs.target_registry`); it scores that selection's local rows,
which must be the committed active local references (the count is read from
`uk/local_target_reference_membership.json`, `active_reference_count`) and
must all appear in the candidate's diagnostics, so scoring needs the full rung.
A candidate that did not request the holdout scores with no holdout
(`holdout_basis: none_requested`).

```bash
uv run --no-sync python tools/evaluate_uk_incumbent_surface.py \
  --candidate-h5 <candidate-dir>/microcosm_uk_2024_25_local.h5 \
  --candidate-manifest <candidate-dir>/rowwise_candidate_manifest.json \
  --ledger-facts <chronicle-uk-artifact-dir> --ledger-facts-sha256 <facts> \
  --ledger-manifest-sha256 <manifest> --engine-blocks 1 \
  --incumbent-manifest <incumbent-dir>/incumbent_local_surface_manifest.json \
  --incumbent-metrics-csv <incumbent-dir>/household_metrics.csv \
  --incumbent-weights-csv <incumbent-dir>/wide_weights.csv \
  --out-json <candidate-dir>/incumbent_surface_evaluation.json \
  --out-md <candidate-dir>/incumbent_surface_evaluation.md
```

`tools/evaluate_uk_dataset_size.py` runs both as its steps 30 and 40 only
with `--incumbent-diagnostic` (or when `--steps` names them).

The build's release-blocking fit gates read the measures it resolved, per
clone when `--engine-blocks K`. `engine_population_representation.exact_scope`
says what the representation's `exact` covers. When `exact` holds, the blocks
were corrected to the pool's share denominator with a clean guard, and nothing
they computed fell in the Universal Credit rebalancing years (2026 on), where
policyengine-uk draws new-claimant status by benefit-unit position. The
measures then equal one engine over the pool to float32 rounding, at the
measure step's starting weights. The release states this in its
`engine_measurement` limitation; nothing re-measures the released file on one
engine unless this evaluation is run. Its assessment marks any national or
local row more than 25% from its target, or any family of five or more rows
with fewer than half within 25%. Signed deferrals and measure exclusions do
not exempt a row.

Use the actual metrics and weights filenames from the extraction manifest.
Only one engine block is accepted. The evaluation records the pinned row
inventory check (`inventory_failures`) beside its summary. Attached at
assembly (`--incumbent-manifest`), the score, the evaluation and the
extraction manifest ship together or not at all: their identities (the
candidate and extraction bytes, the pinned row inventory, the recomputed
summary) refuse, while the measured limits and the single-block check are
recorded in the `incumbent_surface_diagnostic` limitation (`passed`,
`failure_count`) rather than enforced. National comparisons use the pinned
incumbent targets; they do not claim realized incumbent fit.

The same existing absolute quality limits apply to this surface: every row
within 25%, and at least half each family's rows within 25% when the family
has at least five rows. The within-10% family share remains diagnostic.
The candidate's fitted score uses uniform rows on its active local surface.
Its holdout uses the separately recorded weighting rule over held local
grains. Their shared cap does not make the losses directly comparable; no
ranking of fitted versus holdout losses is reported.

## 4. Assemble the release directory

```bash
uv run --no-sync python tools/assemble_uk_dense_release_dir.py \
  --candidate-dir <candidate-dir> --spine-h5 <spine.h5> --out-dir releases
```

Add `--incumbent-manifest <incumbent-dir>/incumbent_local_surface_manifest.json`
only to attach the optional incumbent comparison; without it, any score or
evaluation in the candidate directory is ignored (with a note on stderr).

Assembly requires `release_role: "dense"` in the candidate manifest (as does
the pre-flight; a candidate built before the role existed is rebuilt, never
grandfathered), verifies the hash join (every manifest output against its
bytes, the spine against its pin, the gate report against the Logbook build
id, and the full gate report `outputs.full_gate_report` against its digest),
requires the manifest's `staging_delivery` receipt (the run's version 2 staging
telemetry evidence, copied into `build_manifest.json` as `staging`, where
the assembler's build checks refuse a run whose uploads never arrived unless
`--allow-missing-staging` is given, as on the national lane), re-runs the
candidate pre-flight, names the build after the run's
attempt id in both manifests (`release` and `build`; the release manifest
also records `built_at` and the built-with packages at its top level and each
file's `role`, and no artifact pins a revision), clones the H5 beside itself
as `microcosm_uk_2024_25_dense.h5`, stages
`build_manifest.json`, `release_manifest.json`, `calibration_diagnostics.json`,
`gate_summary.json`, `uk_source_coverage.json`, `uk_local_gates.json`,
the original `rowwise_candidate_manifest.json`,
`source_calibration_diagnostics.json` and `sha256sums.txt` (plus
`score_vs_incumbent.json`, `incumbent_surface_evaluation.json` and
`incumbent_manifest.json` when the comparison is attached), plus the build's
Orrery inputs, `graph.schema.json`, `graph.execution.json` and each
`upstream-<sha256>.json` its manifest registers under `orrery/`, listed as
`orrery_input` artifacts under the roles the emitter submits them to the
collector with ([UK graph inputs](orrery-publication.md)), validates the
directory with
`microcosm.data.contract.validate_release_dir`, and only then renames it into
`releases/microcosm-uk-2024-25-dense/`. It refuses an upstream file whose
name doesn't carry the file's SHA-256, as the national assembler does.
Re-assembling requires removing the previous directory first. The JSON summary names the release folder, the
build and the dataset; it prints no publication commands, since `local`
verifies, stages and uploads the folder (§5).

A release directory ships per-area support figures (rows, Kish ESS and
distinct sources, and their minima) in `uk_local_gates.json`, the
diagnostics and the candidate manifest: María's ruling of 2026-10-26 dropped
their withholding and the validator's disclosure walk with it (microcosm#1301).
The release goes only to the licensed private repository.

The manifest's `reviewed_limitations` record what the release does not claim,
and the contract checks them against the coverage: `engine_measurement`
always; `no_out_of_sample_claim` or `rotated_holdout` (`claim: report_only`);
`no_incumbent_comparison` or `incumbent_surface_diagnostic`; and
`size_doctrine` for a sized release. The coverage's holdout and size records,
and the `engine_measurement` and `size_doctrine` limitations, must restate the
shipped candidate manifest: an edited coverage cannot switch between
`no_out_of_sample_claim` and `rotated_holdout`, report a holdout loss the
candidate did not measure, or change the size.

The manifest also names every reviewed exclusion the gates stood on, as
`reviewed_exclusion:<gate>:<name>` for `uk_target_fit`, `uk_local_target_fit`
and `uk_input_mass_parity`, and as `area_support_exclusion:<level>/<code>`
beside the `area_support` block's `below_floor` codes. The assembler reads the
first from the full gate report and records the names per gate in the
coverage's `signed_deferrals.reviewed_exclusions`. The contract requires
exactly those limitations; it checks the `uk_local_target_fit` names and the
`below_floor` areas against `uk_local_gates.json`, and requires the
`area_support` block. The full gate report is not shipped, so the build records
the names each of the three gates stood on in the candidate manifest
(`reviewed_exclusions_stood_on`), which the release ships and hash-joins, and
the contract holds the coverage's names to that record: a hand edit that drops
a `uk_target_fit` or `uk_input_mass_parity` name from both the coverage and the
limitations is refused. Each limitation carries the exclusion's name and its
register reason, copied verbatim; the gate's measured error for the row is not
copied, but a reason can cite figures of its own (the input-mass register's
reasons cite national totals).

Assembly and every later directory validation require measured clean code
(`code.git_dirty` exactly `false`) and full measure-exclusion provenance.
Approval and expiry dates must be valid ISO dates and in force on the current
validation date; expiry-day validation is allowed, the following day is not.
The upload path invokes this validator again before uploading bytes, and
repeats its warnings. Separate support
and binding adjudications keep their own policies. The gate thresholds and
existing approvals have not been widened or renewed.

## 5. Verify, stage and upload

`local` ends in three steps, as `all` does for the national release.

- `verify` runs `microcosm-verify-release-build` on the release folder, with
  the final build's folder as the artifact root and the run's part files of
  check results: the build's `calibration`, `national`, `local` and
  `local_diagnostic`, the candidate pre-flight's `local_release`, and the
  spine's own. It writes the build's `check_results.json` and
  `verification_report.json` into the folder. A report that fails (exit 1)
  is an outcome of the run, not a failed step.
- `stage` stages the verified folder as one bundle under the staged-bundle
  repository's `staged/<build>-v<verified_at>/`
  (`microcosm-stage-release-build`), and records the run ID in `state.json`.
  The build itself stages only its run files; a build its checks blocked
  also stages its own bundle, which a finished one leaves to this step.
  `--no-staging` skips it.
- `upload` runs only when the report's build group passed and the report
  names a release candidate. `microcosm-publish-release-build` checks the
  folder against the release contract again, hands every file to the
  emitter, and lists the build in `releases.json`, making it the dense
  release's current build when its verification report allows it; `local`
  passes no `--make-current`. It refuses at once when `HF_HUB_OFFLINE` or
  `TRANSFORMERS_OFFLINE` is set, and the emitter refuses a change to the
  current build while a `latest*.json` pointer file is in the repository
  (`POINTER_FILES_PRESENT`). Running `local` again after an upload that
  finished changes nothing: the step reads `releases.json` and its own
  record in `state.json`. An upload that exits with an accepted code while
  `releases.json` doesn't list the build is recorded as failed, so the next
  run uploads again.

A build whose verification report keeps it from becoming current stays
uploaded and not current (exit 5). To make it current anyway, promote it with
`microcosm-publish-release-build <release folder> --promote --forced-reason
"<why>"` ([automatic promotion](automatic-promotion.md)); adding
`--make-current` to the upload is refused.

Before `verify`, `local` refuses a reference that was withdrawn since it was
resolved, since the build's input-mass and surface checks read it.

## Promotion is a separate change

Making the dense release (or a sparse successor via the L0 penalty, #762 I10)
the default dataset is a registry and contract change with its own review;
nothing in this runbook changes the repository's default release.
