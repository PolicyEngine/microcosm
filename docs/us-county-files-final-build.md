# County Files final build runbook (microcosm#1661)

This runbook is for the operator who runs the final County Files build: the
ACS staging (R1), the 2024 county release (R2), then the projection to 2026
and 2027. It runs on the next US national build as its donor, on
policyengine-us 2.247.2 and policyengine-core 3.49.44 ([US lock](../uv.lock)).
The proof of concept (#1660,
#1647) ran with a temporary setup. None of it is used here: no patched donor,
no `--allow-default-donor-column`, and a published donor manifest.

For states and congressional districts use the
[state and district runbook](us-state-district-files-build.md). Changing
only the ACS share here would still fit county tax targets with a county cap.

The final run starts once the national build is certified and published.
Before that, the same commands run files-only as a rehearsal (section 5).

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
  --locked --extra us` there, then
  `uv run --no-sync` for every command.

## 2. Inputs

```bash
export RUN=/abs/path/county-files-final                    # outside the checkout
export ACS_INPUTS=/abs/path/acs-pums-archives              # outside the checkout
export DONOR_H5=/abs/path/microcosm_us_2024.h5              # the national build's H5
export DONOR_MANIFEST=/abs/path/release_manifest.json       # its certified release manifest
export DONOR_SNAP_TAKE_UP=/abs/path/us_snap_state_take_up.json  # with build_record.json beside it
export LADDER=/abs/path/us_puma_ladder_2020.npz             # SHA-256 39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8
export FEED=/abs/path/us-chronicle-feed-54378082/consumer_facts.jsonl
export FEED_SHA256=3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e
export COUNTY_FACTS=/abs/path/us-chronicle-county-facts-54378082/consumer_facts.jsonl
export COUNTY_FACTS_SHA256=d5c7b63e57b2ad7d8f2da84b1ccc9703f641052aa4e6eb766b7d08cd2a10abfa
export PYTHONUNBUFFERED=1
```

- The donor is the national build's dataset (`microcosm_us_2024.h5`) and its
  release manifest from `releases/microcosm-us-2024-national/<build>/`, from
  the Hub once published or from the certified build's folder. R1 checks the
  H5's SHA-256 against the manifest's one microdata artifact.
- `us_snap_state_take_up.json` is the donor's SNAP take-up report, which
  certification writes in the same release folder. Materialize also needs the
  national `build_record.json`. The published release holds neither file. For a
  build that was staged, `policyengine/populace-us-staging` holds the report
  under `runs/<build>-certify/` and the record under `runs/<build>/`, in newer
  runs each in `artifacts/` there. **Copy both into one folder and give the
  report's path there.** In the certified build's own folder the record lies
  directly above `releases/`, which materialize finds too; a second record
  beside the report must agree with it.
  Materialize checks the dataset digest, the full SNAP record and the
  manifest build ID against that record. It reads
  its `fill_propensity` record, the fill factors the donor's SNAP stage
  measured, and records the file's SHA-256 (microcosm#1712). A donor built
  before microcosm#2125 stores factors by liquid assets alone; one built
  after it stores a joint table by income relative to poverty and liquid
  assets, and its ACS units are placed by their own income. A national
  built before `b225af4479` has no such record, `12693b9db` among them, and
  materialize refuses its file in its first minutes.
- The ladder is the one the proof of concept used. A copy is in the
  `policyengine/populace-us-staging` dataset at
  `inputs/us-puma-ladder/39a2ab2a/`.
- The [main pin](../packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json)
  names Chronicle `54378082153bd53c80a3edb230e3bab53cd5372d`, 85,124 rows,
  the Census Vintage 2025 state age groups included (microcosm#1528). Build it
  with `uv run --no-sync python tools/build_us_chronicle_feed.py
  --chronicle-root <a clean Chronicle checkout at 54378082> --out <dir>
  --skip-artifact` ([the re-pin guide](us-chronicle-feed-repin.md)). `$FEED`
  is the `consumer_facts.jsonl` it writes. Materialize checks its bytes
  against `$FEED_SHA256` and requires that argument to match the pin's
  `facts_sha256`. Identical bytes can come from different commits or scopes.
  For example, the
  national built at `12693b9db` was calibrated on the feed at Chronicle
  `41b2fb2`, which this commit's compile refuses (`UnreviewedRestampError`).
- The [county pin](../packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts.json) is at the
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

Two data entries, both María's rulings, must be committed before R2's
calibrate starts. Calibrate fixes the commit that package accepts, so commit
them before calibrate, never while it runs. Both are in for the published
national `populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z`:

- the reviewed-fill register reviewed on 2.247.2,
  with `reviewed_against` at the installed engine. Finalize refuses without
  it.
- the national donor's entry keyed by **build ID** in `REVIEWED_DONOR_LINEAGES`
  (`tools/build_us_acs_local_release.py`), from the review below. Calibrate
  refuses the staging without it, and finalize does again. R1 and
  materialize do not need it, so for another national donor they can run
  while its evidence is reviewed.

### The donor's lineage review

R2's inherited limitations describe the Build O donor. For a new national
build, each one is kept or dropped from that build's own evidence, one ruling
per item. The entry maps each one that holds to the reason that evidence
gives, which the release writes in place of the Build O text; the release
drops the others. For the national built at `12693b9db` the
miscellaneous-income loss side and the tip-return count hold, and the build
is in `DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`:

- `ssi_aged_band_collapse_inherited` (microcosm#507): the aged SSI
  baseline. Compare the build's weighted SSI recipients aged 65 and over with
  SSA's count. It holds if the aged band still falls well short of it.
- `miscellaneous_income_loss_side_donor_defect` (microcosm#393): the
  prevalence of a negative `miscellaneous_income` against SOI's loss-return
  prevalence. It holds while that distortion remains.
- `tips_return_count_carrier_deficit_inherited`: the tip-return count
  against its ledger target, in the build's calibration diagnostics. It holds
  if the build still misses it by a material margin.
- `donor_sparse_selection_training_set`: the donor manifest's microdata
  artifact. It holds only for a sparse selection, and drops for a dense
  full-row donor.
- `social_security_cps_reporters_erased_inherited` (microcosm#1178) covers
  the erasure of CPS-reported Social Security that microcosm#1186 fixed
  where a national base is built. Run
  `tools/check_us_donor_social_security.py` on the donor's published H5.
  The central deny-list check reads the file first and may read the whole
  household table. The CLI's own loader selects only the person columns it
  needs, household IDs and weights. Keep the JSON under the same access rules
  as the H5 because a small cell can reveal a record's value. Write it outside
  `$RUN` or explicitly exclude it from the archive in section 6.

  A pass means no CPS reporter is erased in any role and each primary PUF
  copy's components cover the reported amount after removing the inferred
  rescaling factors. Coverage allows a relative shortfall up to 1e-6.
  Every comparison uses binary64 arithmetic. A shortfall or factor spread
  within rounding of the 1e-6 limit can fall on either side of it, as can a
  comparison involving subnormal amounts.
  Support clone 1 is primary. On a legacy table with only a channel column,
  every PUF-support row counts as primary. A pass does not establish that
  #1186 ran, that tail copies kept their amounts or that the components
  match the CPS split.

  If the check passes (exit 0), add the donor's build ID to
  `DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE` in the release tool. That suppresses
  the limitation. Finalize also drops it when the donor has a reviewed entry
  in `REVIEWED_DONOR_LINEAGES` that omits the limitation. Keep both registers
  consistent with the evidence. The release never runs the check.
  Any definite fault in any role gives `fail` (exit 1). An erased
  ASEC-only reporter is enough, and a short primary PUF copy fails even
  alongside an undetermined one. Only when there are no definite faults can
  the result be `inconclusive` (exit 1). This happens when no primary PUF copy
  reports Social Security or when a primary's coverage is undetermined because
  a required factor is unavailable or its unscaled total is non-finite. The tool
  refuses an H5 without valid support-role metadata (exit 2). An inconclusive
  result or a refusal calls for other evidence.

## 4. Steps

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

Check the county share before step 2. R2 records it without checking it.

```bash
uv run --no-sync python -c '
import json, sys
share = json.load(open(sys.argv[1]))["orchestration"]["acs_share"]
sys.exit(0 if share == float(sys.argv[2]) else f"ACS share {share}, expected {sys.argv[2]}")
' "$RUN/acs_multispine_staging.summary.json" 0.5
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
- Never pass `--allow-esi-premium-gaps`, to R1 or R2: it records red ESI
  gates instead of failing, for diagnostic runs only, and a release built
  with it cannot be published as the County Files.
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
- After the tax and asset draws, R1 sets ACS dependents' investment and
  retirement totals from age 15 to their own answers. It caps alimony and
  miscellaneous income at adjusted other income, removes business income
  already counted in self-employment and sets capital gains and other
  unasked tax items to zero. The step uses no random numbers. Later steps
  that read these amounts can also change: the car-loan draw and the SSI
  disability flag in R1, then SSI, Medicaid, marketplace and SNAP take-up
  in R2.
  Other households can change as well. One national share scales every ACS
  household's qualified car-loan interest. County support moves a set number
  of households, and take-up fills set counts. Calibration solves all the
  weights together. To compare with a file built without this step, first check
  `acs_local_auto_loans.qualified_share` in the two staging summaries and
  `minimum_support.moves_sha256` in the two `county_support.json` files.
  Check `acs_local_dependent_income` and `acs_local_dependent_income_gate`
  in the summary. Expect zero people in `under_15_cleared` because the
  transfers already clear those draws. A failed gate stops staging before
  export. A small sample can fail it because no filer in it holds one of the
  three kinds of income. R2 refuses a staging run made without this step.
- R1 then takes farm rent (`farm_rent_income`) off ACS returns until gains and
  losses are each no more common than on the donor's returns, by weight. A share
  that is already lower stays, because the step never adds a holder. The national
  base does the same with its tax-file copies
  ([US PUF donor aging](us-puf-donor-aging.md#rent-royalties-and-farm-rent-in-the-national-base)),
  but the tax draw gives farm rent to too many ACS people again, and no target
  names farm rent alone. The step uses the national rule's function with an order of its
  own, which doesn't look at the amounts. A return is a head and spouse together.
  Dependents keep their farm rent, which is part of their own investment answer.
  Nobody gains farm rent, no kept amount changes, and no other column changes in
  R1. Only with `--own-investment`, which this build leaves off, do the other
  investment amounts make up for it ([state rental targets](acs-local-rental.md)).
  The return that crosses the donor's share stays, so a small sample can end
  a little above it. A sign that no donor return has goes to nobody.
  Check `acs_local_farm_rent_holders` and `acs_local_farm_rent_holders_gate` in
  the summary: the first gives the holders and their share by sign for the
  donor's returns and for the ACS returns before and after. The gate counts them
  again on the finished file and stops staging if the shares differ. R2 refuses a
  staging run made without this step. `acs_local_start_receipts` shows farm rent
  too.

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
  moves, its SOI support included. In its report, exit 2 flags risk and
  exit 3 means R2 would refuse unsupported counties or counties outside the
  ladder. A command-line usage error can also exit 2 without a report.
  Stop on either and send the available evidence.

### Step 3: R2, the 2024 county release (11 h 28 min on 5 December)

The last county build used 1,500 solver steps, a run-wide loss cap of 10
and three workers for the take-up engine runs. The worker request below
also applies to household chunks. Check the actual pool plans in
`materialize_rss.json`. Run one stage at a time and stop on any failure.

```bash
export MICROCOSM_LOCAL_MATERIALIZE_WORKERS=3
r2() {
  uv run --no-sync python tools/build_us_acs_local_release.py "$@" \
    --staging-h5 "$RUN/acs_multispine_staging.h5" \
    --staging-summary "$RUN/acs_multispine_staging.summary.json" \
    --checkpoint-dir "$RUN/checkpoints" --ladder "$LADDER" \
    --out-h5 "$RUN/populace_us_2024_acs_local.h5" \
    --families snap,medicaid,soi,age,aca,ssa --geographies state,cd,county --soi-mode state_county \
    --county-column county_fips_2023 --county-holdout-fraction 0.1 \
    --county-holdout-salt acs-local-county-v1 --county-min-support 3 \
    --county-target-loss-cap 10 --county-max-weight-ratio 5 --hh-chunk 20000 --seed 0 --epochs 1500
}
clean() { test -z "$(git status --porcelain)" || { git status --porcelain; echo "dirty tree"; return 1; }; }
clean && r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" \
  --donor-snap-take-up "$DONOR_SNAP_TAKE_UP" \
  --county-facts "$COUNTY_FACTS" --county-facts-sha256 "$COUNTY_FACTS_SHA256" --sample-fraction 1.0
clean && r2 --stage calibrate
r2 --stage qa
r2 --stage finalize
clean && r2 --stage package --out "$RUN/release"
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
- If the register or the donor's lineage entry is not in the checkout yet,
  commit it after materialize and before calibrate (section 3). The `clean`
  check before calibrate then holds, and calibrate refuses a donor without
  its entry before it solves.
- QA's engine pass over each chunk also feeds two SNAP reports
  (microcosm#1712), and package ships them in the release:
  `us_snap_caseload_composition_holdout.json`, the national's held-out
  composition report (#1714) over every row and for each spine apart, and
  `us_snap_state_fit.json`, the calibration's state SNAP households and
  benefits, target against fitted, beside the composition's figures for each
  state. Both are informational and never graded; `spine_qa.json` records the
  sha256 of each.
- After fixing the cause, rerun the failed stage and its successors.
  Only calibrate reads `--resume`. It warm-starts from matching
  `weights_latest.npz` toward the requested total steps. Without the flag
  it solves from scratch. After a settings change omit the flag. Use a new
  checkpoint for changed inputs and a fresh `--out` after a partial package.
- `r2` and `clean` are shell functions, so the block runs the same in bash
  and zsh, the macOS default shell.

### Step 4: the publisher's preflight (seconds; publishes nothing)

```bash
uv run --no-sync microcosm-publish-release-build "$RUN/release/releases/microcosm-us-2024-local" \
  --repo-id policyengine/populace-us --artifact-root "$RUN/release" --preflight-only
```

- It must print a valid result. Package already runs the release contract,
  including its data checks. This separate preflight checks upload readiness.
  Do not publish.

### Step 5: the projection to 2026 and 2027

Follow [the projection guide](us-local-annual-projection.md#running-it-on-the-2024-county-build)
with `$PKG=$RUN/release`, on policyengine-us 2.247.2 (the build's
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

The staging has to come from an R1 with microcosm#1720's staging stages and
the dependents' own-answers step, on this commit's engine. Materialize refuses
an earlier staging, such as the 19 December one.

The 5 December staging also predates microcosm#1720 and this engine: 25 columns
those stages fill are null on its ACS rows (`NEVER_DEFAULT_FILLED`), and it
ran policyengine-us 2.145.3. So the reviewed-fill check of step 2 refuses it on both
counts, as materialize would.

## 5. The rehearsal, before certification ends (files only)

Run steps 1 and 2 on the built national H5 without
`--donor-release-manifest`. Proceed to step 3 only with the matching SNAP
report and build record. Materialize refuses without them.

- The staging records `donor_release: null`. So neither calibrate nor
  finalize asks for the donor's `REVIEWED_DONOR_LINEAGES` entry, and
  finalize writes the Build O limitations.
- Package stops at its own release contract because `donor_release` is null.
  Skip publisher preflight. For the final run repeat staging with the
  manifest and every downstream step in a fresh directory.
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
- the preflight is invalid.
