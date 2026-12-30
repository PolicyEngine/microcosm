# County Files final build runbook (microcosm#1661)

This runbook is for the operator who runs the final County Files build: the
ACS staging (R1), the 2024 county release (R2), then the projection to 2026
and 2027. It runs on the next US national build as its donor, on
policyengine-us 2.180.7 (microcosm#1985). The proof of concept (#1660,
#1647) ran with a temporary setup. None of it is used here: no patched donor,
no `--allow-default-donor-column`, and a published donor manifest.

The final run starts once the national build is certified and published.
Before that, the same commands run files-only as a rehearsal (section 5).

Route A runs this build itself after its national builds, unless
`LOCAL_AREA=0`, with the run's own dense build, uploaded and never made
current, as its donor: step 1, step 2's reviewed-fill check (not its county
AGI support check, whose minimum-support moves materialize makes itself) and
step 3 as its `local-` stages, then
verification, staging and upload of the release ("The US local-area build"
in [the driver's README](../tools/route_a/README.md#the-us-local-area-build)).
This runbook is the same build by hand, on a national build a person picks.

## 1. Host and checkout

- Memory: 128 GiB. Peaks on the 5 December build, on the national built at
  `12693b9db` (345,942 households): R1 35.3 GiB, the AGI check 42.7 GiB, R2
  materialize 43.5 GiB, calibrate 44.3 GiB, qa 31.4 GiB. The AGI measurement
  predates the filing and take-up calculations. Earlier full
  materialize runs peaked at 75.6 to 93.9 GB ([the rung doc](us-acs-local-county-rung.md)).
  Run nothing heavy beside it.
- Time: 13 h 35 min on the 5 December build, with 8 or more cores to use:
  R1 2 h 3 min, the two checks 5 min, R2 11 h 28 min (step 3). The checks'
  5 minutes also predate the AGI check's filing and take-up calculations.
  R2's SNAP take-up pre-passes, which that build predates, add up to about
  4.5 hours at its pace (step 3).
- CPU: start every step from a Terminal, on mains power with the lid open, and
  under `caffeinate -ims` so that the machine stays awake. `ps -o pri,%cpu -p
  <pid>` shows a PRI of about 31 and several hundred percent while R1 draws. A
  PRI of 4 is macOS's background band, where the draw ran 4 to 7 times slower
  in a test; `taskpolicy -B` did not lift it, so stop the step and start it
  again from a Terminal.
- Disk: keep about 100 GB free. On the proof of concept the staging H5 was
  about 11.5 GB and the calibrated file about 10.6 GB; with this donor each is
  larger, and package writes a copy of the release.
- Checkout: a clean worktree at the commit María names, outside which `$RUN`
  and every log live. R2 records the commit, and package refuses a dirty tree
  (an untracked file counts). Run `uv sync --python 3.14 --all-packages
  --locked --extra us` there (policyengine-us 2.180.7), then
  `uv run --no-sync` for every command.

## 2. Inputs

```bash
export RUN=/abs/path/county-files-final                    # outside the checkout
export ACS_INPUTS=/abs/path/acs-pums-archives              # outside the checkout
export DONOR_H5=/abs/path/microcosm_us_2024.h5              # the national build's H5
export DONOR_MANIFEST=/abs/path/release_manifest.json       # its certified release manifest
export DONOR_SNAP_TAKE_UP=/abs/path/us_snap_state_take_up.json  # beside that manifest
export LADDER=/abs/path/us_puma_ladder_2020.npz             # SHA-256 39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8
export FEED=/abs/path/us-chronicle-feed-00151520/consumer_facts.jsonl
export FEED_SHA256=6742db9372cbe67247a87ef45403380d062f6fee9c6b0206cd635f0eeb67e5b5
export COUNTY_FACTS=/abs/path/us-chronicle-county-facts-00151520/consumer_facts.jsonl
export COUNTY_FACTS_SHA256=d5c7b63e57b2ad7d8f2da84b1ccc9703f641052aa4e6eb766b7d08cd2a10abfa
export PYTHONUNBUFFERED=1
```

- The donor is the national build's dataset (`microcosm_us_2024.h5`) and its
  release manifest from `releases/microcosm-us-2024-national/<build>/`, from
  the Hub once published or from the certified build's folder. R1 checks the
  H5's SHA-256 against the manifest's one microdata artifact.
- `us_snap_state_take_up.json` is the donor's SNAP take-up report, which
  certification writes in the same release folder. R2's materialize reads
  its `fill_propensity` record, the fill factors the donor's SNAP stage
  measured, and records the file's SHA-256 (microcosm#1712). A donor built
  before microcosm#2125 stores factors by liquid assets alone; one built
  after it stores a joint table by income relative to poverty and liquid
  assets, and its ACS units are placed by their own income. A national
  built before `b225af4479` has no such record, `12693b9db` among them, and
  materialize refuses its file in its first minutes.
- The ladder is the one the proof of concept used. A copy is in the public
  `policyengine/populace-us-staging` dataset at
  `inputs/us-puma-ladder/39a2ab2a/`.
- The feed is the pin in `us/chronicle_feed.json`: Chronicle
  `00151520f356529d93725ccda1167d9fa2cb6454` (microcosm#1760), 64,347 rows,
  the Census Vintage 2025 state age groups included (microcosm#1528). Build it
  with `uv run --no-sync python tools/build_us_chronicle_feed.py
  --chronicle-root <a clean Chronicle checkout at 00151520> --out <dir>
  --skip-artifact` ([the re-pin guide](us-chronicle-feed-repin.md)). `$FEED`
  is the `consumer_facts.jsonl` it writes. Materialize checks its bytes
  against `$FEED_SHA256`, the pin's `facts_sha256`, so it refuses a feed
  built at another commit or scope. It is not the national build's feed: the
  national built at `12693b9db` was calibrated on the feed at Chronicle
  `41b2fb2`, which this commit's compile refuses (`UnreviewedRestampError`).
- The county facts are the pin in `us/chronicle_county_facts.json`, at the
  same Chronicle commit: 180,326 rows. Build them with the same tool and
  `--scope packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts_scope.json`
  (about 8 minutes; [the re-pin guide](us-chronicle-feed-repin.md) gives the
  whole command). The loader refuses a file whose digest or row count is not
  the pin's, such as the 5 December build's county facts, built at Chronicle
  `3e9d3a0`.
- R1 fetches the pinned ACS PUMS archives into `$ACS_INPUTS` (its
  `--inputs-dir`) and the pinned SIPP 2023 file (3.73 GB) into its cache
  under `~/.cache/microcosm` on first use. Keep `$ACS_INPUTS` outside the
  checkout, as `$RUN` is: a file anywhere in the checkout but its
  git-ignored `inputs/` folder makes the tree dirty, and R2's clean-tree
  checks and package then refuse.

## 3. Before you start

One data entry, María's ruling, must be committed before R2's calibrate
starts. Calibrate fixes the commit that package accepts, so commit it before
calibrate, never while it runs. It is in for the published national
`populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z`:

- the reviewed-fill register re-reviewed on 2.180.7 (microcosm#1985),
  with `reviewed_against` at the installed engine. Finalize refuses without
  it.

In a Route A run the reviewed-fill check runs before materialize, at
`LOCAL_COMMIT`. A fill the register has no ruling for stops the run with
exit 6, naming the check's report: add the ruling to
`packages/microcosm-build/src/microcosm/build/us_runtime/acs_local_reviewed_fill_consumers.yaml`,
merge it, and rerun the driver on the same `RUN_ROOT` with `LOCAL_COMMIT`
set to that pushed commit. The run keeps every finished stage and runs the
check, and the steps from materialize on, at that commit.

### The donor's limitations

A national donor can pass five limitations on to R2. R2's materialize
measures each one on the donor that R1 recorded, and records it as a
diagnostic stage of the `local` part in `check_results/materialize.json`.
A diagnostic stage never stops a build. Finalize keeps a limitation in the
release's register unless its check passed. A kept limitation's reason gives
the figures its check measured, or says that they were not measured and why.
No one rules on a new donor by hand, and no list in the tool names one. The
thresholds are in `us/checks.json`. They reproduce the reviews of the
nationals built at `12693b9db` (30 Nov 2026) and `36d85b031` (17 Dec 2026),
which kept the miscellaneous-income loss side and the tip-return count and
dropped the other three:

- `ssi_aged_band_collapse_inherited` (microcosm#507), stage
  `local.donor_aged_ssi`: the weighted SSI recipients aged 65 and over in the
  `ssi_take_up_delivery` gate of the donor's manifests, against SSA's count.
  It drops when they fall short by no more than the SSI take-up delivery
  tolerance, 5%.
- `miscellaneous_income_loss_side_donor_defect` (microcosm#393), stage
  `local.donor_miscellaneous_loss`: the donor H5's weighted tax units whose
  `miscellaneous_income` nets a loss, against SOI's Table 1.4 count of
  returns with an "other income" net loss, from the latest tax year in
  `--feed`. It drops at no more than 1.25 times that count.
- `tips_return_count_carrier_deficit_inherited`, stage
  `local.donor_tip_returns`: the donor H5's weighted tax units with
  `tip_income`, against SOI's Form W-2 Box 7 number of returns in `--feed`.
  It drops when they fall short by no more than 25%. The reason also gives
  the tips amount target from the donor's calibration diagnostics.
- `donor_sparse_selection_training_set`, stage
  `local.donor_sparse_selection`: whether the donor's manifests record a
  sparse default dataset. It drops for a dense one.
- `social_security_cps_reporters_erased_inherited` (microcosm#1178), stage
  `local.donor_social_security`: the erasure of CPS-reported Social Security
  that microcosm#1186 fixed where a national base is built. Where the donor
  H5 marks its PUF-support rows, materialize runs the per-record check of
  `tools/check_us_donor_social_security.py` (microcosm#2111), and the
  limitation drops when it passes. Marks that cannot be resolved (an
  assembled table without its source IDs, a channel value that is neither
  role) count as marks: the check cannot run, and the limitation stays.
  Where the H5 marks none, it drops only when both hold:
  - at least 77.9% of the donor's weighted people aged 65 and over receive
    Social Security in the model. That is the share who reported it on the
    CPS among the PUF-support records of the national default whose
    reporters were erased.
  - none of the donor's CPS reporters has lost every Social Security
    component, the standard the per-record check applies.

  Both reviewed donors, the nationals built on 27 November and 16 December
  2026, mark their PUF-support rows.

  A pass of the per-record check means no CPS reporter is erased in any role
  and each primary PUF copy's components cover the reported amount after
  removing the inferred rescaling factors. Coverage allows a relative
  shortfall up to 1e-6. Every comparison uses binary64 arithmetic. A
  shortfall or factor spread within rounding of the 1e-6 limit can fall on
  either side of it, as can a comparison involving subnormal amounts.
  Support clone 1 is primary. On a legacy table with only a channel column,
  every PUF-support row counts as primary. A pass does not establish that
  #1186 ran, that tail copies kept their amounts or that the components
  match the CPS split. Any definite fault in any role gives `fail`, and a
  result with no definite fault that cannot be decided gives
  `inconclusive`: the limitation stays for either. The command runs the
  same check on its own, for a donor before R1.

Materialize reads the donor from the staging summary's `base` block: the H5
at the path R1 recorded, and the release manifest R1 recorded, with the
build manifest and `calibration_diagnostics.json` beside it, and SOI's two
counts from `--feed`. Where the files are not at those paths, materialize
takes them from `--donor-h5`, `--donor-release-manifest`,
`--donor-build-manifest` and `--donor-calibration-diagnostics`, and checks
each as it checks the recorded one. A Modal run needs them, because R1
recorded its own container's paths, and so does a run whose release manifest
came from the Hugging Face cache: R1 records the cache's content-named file,
which has nothing beside it, and materialize prints that it found no build
manifest or calibration diagnostics there. A file that is not on the machine
leaves the figures it gives unmeasured, and so does a value the donor cannot
give: a missing value
in a column a figure sums, a repeated household ID, a band recorded without
its target. Materialize prints why, the stage records it as its reason, and
the register's reason repeats it. A file that is there but cannot be read, or
is not what R1 recorded, stops materialize: an H5 whose bytes are not R1's
digest, or a manifest whose microdata digest is not it. Under `--checks skip`,
which records no outcome, materialize does not read the donor, and all five
limitations stay. The check results keep counts of records, weighted counts
and totals, and shares, over the whole donor, its support roles and its
primary PUF copies, and figures the donor's manifests and calibration
diagnostics record. They hold no record ID or row value, and no weighted
total of the erased reporters.

## 4. Steps

The commands below run on the build machine. Step 1, step 2's AGI check and
step 3 can also run on Modal, each from a plan that takes the same settings:
see [County and district builds](us-modal-stage-runbook.md#county-and-district-builds).
A Modal build may skip the AGI check, because materialize makes it too. It may
not skip step 2's check of the reviewed fills, which runs on your machine
before materialize. A Modal materialize measures the donor's limitations only
from the donor files its plan gives as inputs (section 3); without them,
finalize keeps all five as not measured.

### Step 1: R1, the staging (about 2 hours)

```bash
POPULACE_ACS_POOL_PEAK_LIMIT_BYTES=100000000000 \
POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES=100000000000 \
uv run --no-sync python tools/build_us_acs_multispine_base.py \
  --base-h5 "$DONOR_H5" --donor-release-manifest "$DONOR_MANIFEST" \
  --out-h5 "$RUN/acs_multispine_staging.h5" \
  --summary "$RUN/acs_multispine_staging.summary.json" \
  --inputs-dir "$ACS_INPUTS" --puma-ladder "$LADDER" \
  --period 2024 --seed 0 --geography-seed 0 --acs-share 0.5 \
  --n-estimators 32 --max-targets-per-fit 8 --chunksize 100000 \
  --donor-channel auto --location-rule legacy \
  --hours-under15-policy us_hours_under15_zero_completion_v1
```

The district build (microcosm#1730) runs this command with `--acs-share 0.8`
(microcosm#1727). The County Files use 0.5, as written. R2 records the share
without checking it, so for the district build, check it when R1 ends, before
step 2. The check exits 1 unless the summary records 0.8:

```bash
uv run --no-sync python -c '
import json, sys
share = json.load(open(sys.argv[1]))["orchestration"]["acs_share"]
sys.exit(0 if share == float(sys.argv[2]) else f"ACS share {share}, expected {sys.argv[2]}")
' "$RUN/acs_multispine_staging.summary.json" 0.8
```

- `--location-rule legacy` keeps each donor's own `block_v1` tract, district,
  county and 2023 county. The ACS rows get the PUMA ladder's counties, as in
  the proof of concept. The summary records the donor's rule
  (`base.location`) and the engine (`engine_versions`).
- R1 checks the donor in its first minutes: the work columns,
  `strike_benefits`, the partnership and S-corp split, the SPM role, the
  take-up inputs, complete WIC take-up decisions, and the ESI employer
  premium with the raw ASEC coverage fields and CPS record id on every donor
  row (microcosm#454). A refusal there means the donor lacks one. Stop and
  send the log.
- Never pass `--allow-esi-premium-gaps` to R1, or `--checks report` or
  `--checks skip` to R2: each records red ESI checks, or none, instead of
  failing, for diagnostic runs only, and a release built with one cannot be
  published as the County Files.
- R1 writes nothing until it ends and can't resume. Its log shows progress
  only through 9 near-discrete notes on this donor: 3 with 14 distinct values,
  3 with 13, then 3 with 16 near the end of the fits.
- R1 transfers the ESI premium onto ACS rows and draws their WIC take-up with
  the national generator before pooling (microcosm#1154); R2 draws the ACS
  tax units' EITC take-up in its take-up stage. R1 also fits the shared
  transfer's tax families on every donor row and reads the ACS retirement and
  investment answers on the donor's scale, and it records the staging's start
  by spine and by state (microcosm#2022). The summary carries both
  (`acs_local_tax_scale_predictors`, `acs_local_start_receipts`). None of
  them needs a flag.
- R1 then draws the ACS rows' bank, bond and stock assets again, in a call of
  their own that reads household SNAP receipt: the donor's `receives_snap`
  and the ACS `FS` answer (microcosm#1712). It checks the donor's
  `receives_snap` in its first minutes, and the summary carries the call's
  receipt (`acs_local_snap_asset_predictors`). This needs no flag either.

### Step 2: the two checks

```bash
uv run --no-sync python tools/check_us_acs_local_reviewed_fills.py \
  --staging-summary "$RUN/acs_multispine_staging.summary.json" \
  --out "$RUN/reviewed_fills_precheck.json"
uv run --no-sync python tools/check_us_acs_county_agi_support.py \
  --feed "$FEED" --seed 0 --hh-chunk 20000 \
  --h5 "$RUN/acs_multispine_staging.h5" \
  --staging-summary "$RUN/acs_multispine_staging.summary.json" \
  --county-column county_fips_2023 --puma-ladder "$LADDER" --county-min-support 3 \
  --out "$RUN/county_agi_support.json"
```

- Both must exit 0. A fill without a register entry (exit 2) needs a ruling
  and a commit before step 3. The AGI check applies R2's minimum-support
  moves, its SOI support included. Exit 2 or 3 names the counties R2 would
  refuse. Stop and send both reports.

### Step 3: R2, the 2024 county release (11 h 28 min on 5 December)

```bash
r2() {
  uv run --no-sync python tools/build_us_acs_local_release.py "$@" \
    --staging-h5 "$RUN/acs_multispine_staging.h5" \
    --staging-summary "$RUN/acs_multispine_staging.summary.json" \
    --checkpoint-dir "$RUN/checkpoints" --ladder "$LADDER" \
    --out-h5 "$RUN/populace_us_2024_acs_local.h5" \
    --families snap,medicaid,soi,age,aca,ssa --geographies state,cd,county --soi-mode state_county \
    --county-column county_fips_2023 --county-holdout-fraction 0.1 \
    --county-holdout-salt acs-local-county-v1 --county-min-support 3 \
    --county-target-loss-cap 10 --county-max-weight-ratio 5 --hh-chunk 20000 --seed 0
}
clean() { test -z "$(git status --porcelain)" || { git status --porcelain; echo "dirty tree"; return 1; }; }
clean && r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" \
  --donor-snap-take-up "$DONOR_SNAP_TAKE_UP" \
  --county-facts "$COUNTY_FACTS" --county-facts-sha256 "$COUNTY_FACTS_SHA256" --sample-fraction 1.0
clean && r2 --stage calibrate
r2 --stage qa
r2 --stage finalize
clean && r2 --stage package --out "$RUN/release" --no-staging
```

- Materialize refuses a staging made on another engine in its first
  minutes. It then computes each household's AGI (minutes) and runs minimum
  support, SOI support included (`county_support.json`). On 5 December the
  SSI and Medicaid take-up pre-pass took 3 h 17 min and the engine pass
  4 h 57 min: materialize 8 h 19 min in all, then calibrate 48 min, qa
  2 h 14 min, finalize 3 min and package 2 min. That build had no ACA
  take-up, state age groups or SSA rows.
- Before the AGI, after the SSI and Medicaid take-up, materialize draws the
  ACS tax units' ACA take-up and plan ratio after one more engine pre-pass
  (time not measured yet) and writes `acs_local_aca_take_up.npz` to the
  checkpoint (microcosm#1720). Reported subsidized coverage (HIMRKS)
  anchors take-up, thinned by a keyed draw where a state's anchors exceed
  its remaining CMS APTC recipient count; as on the donor, the other takers
  follow each state's CMS 2024 FPL-band mix (microcosm#1905). Its grade in
  `run_identity.json` is report-only: it never stops the run.
- After the ACA take-up, materialize assigns the ACS SPM units' SNAP take-up
  with the national's state stage (microcosm#1712) and writes
  `acs_local_snap_take_up.npz` to the checkpoint. Two more engine pre-passes
  come first, over the donor households and then the ACS households, for
  each unit's share of 2024's months with a SNAP benefit. Timed one batch at
  a time on Colorado's rows and carried to the full file, in batches of
  20,000 households, they take between about 16 minutes and about 4.5 hours,
  depending on the engine's pace on the machine; the worker pool runs batches
  side by side where memory allows. No full run has timed them yet. A unit
  with `receives_snap` takes up. Staging sets it from the household's `FS`
  answer, which says only that someone in the housing unit received SNAP,
  so `FS` constrains which of the household's SPM units carry it. Of the
  units with a SNAP month in 2024, the others are drawn to each state's FNS
  households less the donor rows' part, ordered by the donor's fill
  factors: liquid assets for an asset-only donor, and for a joint donor each
  unit's own income relative to poverty and its household's liquid assets.
  A unit with
  no SNAP month draws at the state's full
  rate: its FNS households over the donor and ACS units with a SNAP
  benefit, counted by month. Its gate stops the run on a failure, before
  the engine pass. Finalize's take-up gate reports the share of all ACS SPM
  units taking SNAP up without grading it.
- `age` in `--families` adds the Census Vintage 2025 state age groups, fifteen
  in each state and DC, and moves each state's population total to the same
  estimates; each district total is the sum of its ACS age bands nested in
  them (microcosm#2036), and the county totals keep their ladder shares of
  it (microcosm#1528; [the state age groups](us-acs-local-state-age.md)).
- `aca` in `--families` adds the CMS 2024 Marketplace APTC recipients of each
  state and DC, 51 rows: the counts the ACA take-up above aims at, so the
  solve targets them too instead of being free to move the takers' weights
  away from them (microcosm#1994; [the target sets](us-target-sets.md)).
- `ssa` in `--families` adds SSA's state SSI rows to the targets: 51
  recipient counts and 51 payment totals, without the age bands
  (microcosm#1973; [the target sets](us-target-sets.md)). qa records SSI
  recipients and payments against SSA by state, nationally and by age band
  in `spine_qa.json` (`ssa_ssi_comparison`). It records and never refuses.
  SSA's state recipient counts are about 10% above the recipients the
  take-up stage assigns, because it assigns 0.38M under 18 against SSA's
  1.00M. Without SSA's age bands, calibration raises recipients of every age
  to meet the state counts, so adults should end above SSA's counts for
  their bands; `ssa_ssi_comparison` records by how much.
- Materialize holds county targets out of calibration in whole blocks, one
  state's rows of one family (SOI returns, SOI AGI or ACS households), when
  the block's hash falls below `--county-holdout-fraction`. A state keeps at
  most one held block: when more of its blocks draw below the fraction, the
  lowest draw stays held and the others train (microcosm#1982;
  [the county rung](us-acs-local-county-rung.md)). The 5 December build had
  no cap and held 18 blocks and 1,052 rows, all three of New York's families
  and two of Washington's among them. With the cap the same draw holds 15
  blocks and 889 rows. `county_holdout` in `run_identity.json` records the cap
  and the blocks it returned to training.
- If the reviewed-fill register is not in the checkout yet, commit it after
  materialize and before calibrate (section 3). The `clean` check before
  calibrate then holds. Calibrate checks no donor against a list of reviewed
  donors, since none exists (microcosm#2420): materialize measures the
  donor's five limitations, and finalize writes the release's register from
  them ("The donor's limitations" in section 3).
- QA's engine pass over each chunk also feeds two SNAP reports
  (microcosm#1712), and package ships them in the release:
  `us_snap_caseload_composition_holdout.json`, the national's held-out
  composition report (#1714) over every row and for each spine apart, and
  `us_snap_state_fit.json`, the calibration's state SNAP households and
  benefits, target against fitted, beside the composition's figures for each
  state. Both are informational and never graded; `spine_qa.json` records the
  sha256 of each.
- Package stages its run's files to the staging repository unless it is
  given `--no-staging`, as here: by hand, the machine's Hugging Face
  credential is not the builder's. Route A's `local-package` stage runs it
  under the builder's token and stages them (`tools/route_a/README.md`, "The
  US local-area build"). `package_result.json` names no publication command;
  the commands that verify, stage and upload the build are in [the Modal
  runbook](us-modal-stage-runbook.md).
- One stage per process, so a stop resumes at its stage.
- `r2` and `clean` are shell functions, so the block runs the same in bash
  and zsh, the macOS default shell.

### Step 4: the publisher's preflight (seconds; publishes nothing)

```bash
uv run --no-sync microcosm-publish-release-build "$RUN/release/releases/microcosm-us-2024-local" \
  --repo-id policyengine/populace-us --artifact-root "$RUN/release" --preflight-only
```

- It must print a valid result. This runs the local-area release contract,
  which R2 does not run itself. Do not publish: publication is María's call
  with Max.

### Step 5: the projection to 2026 and 2027

Follow [the projection guide](us-local-annual-projection.md#running-it-on-the-2024-county-build)
with `$PKG=$RUN/release`, on policyengine-us 2.180.7 (the build's
`built_with_model_package`). Two of its steps are not automated (#1627):
step 3, each projected year's household measures, and step 4, the acceptance
report. The report needs six passing checks per year (schema, source
identity, year, demographics, input aggregates and runtime), and their
criteria are not set yet, a tolerance for county and state share drift among
them. Until they are, the 2024 county release can be published without the
projected years.

### R2 alone, on an existing staging

R2 can run again on a staging R1 has already written:

1. Keep that run's folder as it is. Make a new `$RUN` and hard-link or copy
   the staging into it: `acs_multispine_staging.h5` and
   `acs_multispine_staging.summary.json`. R2 reads the staging and never
   writes it.
2. Run the two checks (step 2) at this commit. The AGI check applies this
   commit's county rows.
3. Run step 3 from materialize. The later stages refuse checkpoints from a
   materialize before microcosm#1760, such as the 5 December one.
4. To weight the SSA rows differently afterwards, run calibrate again with
   `--target-family-loss-multiplier ssa=<value>`, then qa, finalize and
   package: about 3 hours, with no new materialize.

The staging has to come from an R1 with microcosm#1720's staging stages, on
this commit's engine. The 5 December staging predates both: 25 columns those
stages fill are null on its ACS rows (`NEVER_DEFAULT_FILLED`), and it ran
policyengine-us 2.145.3, where this commit runs 2.180.7 (microcosm#1985). So
the reviewed-fill check of step 2 refuses it on both counts, as materialize
would.

## 5. The rehearsal, before certification ends (files only)

Run steps 1 to 4 on the built but not yet certified national H5, without
`--donor-release-manifest`. Use production settings: R1 is deterministic,
so its staging and both checks' results are the final run's. Expected
differences from the final run:

- The staging records `donor_release: null`, so materialize finds no donor
  manifest. The aged SSI band and the sparse selection are then not
  measured, and the register keeps both as not measured. The other three are
  measured from the H5, and the tip-return reason gives no tips amount
  target.
- The preflight refuses `donor_release` null. Any other refusal is a finding.
- Until the re-reviewed register is in the checkout, finalize refuses the
  engine mismatch. It writes `gate_summary.json` first, so read the other
  gates there. Package and the preflight then need a run whose calibrate ran
  at a commit with the register, since package refuses another commit.

The PUF-derived donor stays on the build laptop until it is published, so
the rehearsal runs there.

## 6. What to send, and when to stop

Send the logs and JSON records after step 2, and after step 4 or any stop.
Keep the H5s and the donor Social Security check's JSON private. The command
below collects every JSON under `$RUN`, so keep that report outside `$RUN`
unless you explicitly exclude it from the archive.

```bash
( cd "$RUN" && out="$HOME/county-files-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" && find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.csv' \) -not -name '*.h5' -print0 | tar -czf "$out" --null -T - && echo "$out" )
```

Stop, keep every file, and send it when:

- R1 refuses the donor;
- a check exits other than 0;
- a stage refuses;
- the preflight is invalid (other than the rehearsal's `donor_release`
  refusal).
