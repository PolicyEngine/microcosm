# Build the 2024 state and congressional district files

Use this route for a full local release with **state and district SOI
targets**. The [county runbook](us-county-files-final-build.md) fits a
different set of tax targets and uses a different loss cap. Run each
command from the root of a clean checkout. Stop on the first error. Keep
the inputs, logs, checkpoint and release in private storage outside git.

## Prepare the inputs

Install the US engine and its core together from [uv.lock](../uv.lock).
Use a new run directory. Replace the paths with absolute paths. The donor
H5, release manifest and SNAP report must come from one certified national
build. Keep its `build_record.json` beside the report or in the national
output root above `releases/`. Use the same PUMA ladder throughout. Build
the [main feed](../packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json)
as in the [Chronicle guide](us-chronicle-feed-repin.md). No county facts
are needed.

The repository does not record the production district step count or
take-up worker count. Fill in **DISTRICT_EPOCHS** and **DISTRICT_WORKERS**
with the agreed positive integers and save them in the run log. The latter
requests workers for both take-up batches and household chunks. Check actual
counts in the materialize report. Leave memory and core limits unset for
host detection. Use the packaged ACS source manifest and the standard
pinned caches for SIPP, CPS ORG and SCF. Allow space for first-use downloads,
the staging and calibrated H5s, the checkpoint and a packaged copy.

```bash
uv sync --all-packages --locked --extra us
export RUN=/abs/path/new-district-run
export ACS_INPUTS=/abs/path/acs-pums-archives
export DONOR_H5=/abs/path/microcosm_us_2024.h5
export DONOR_MANIFEST=/abs/path/release_manifest.json
export DONOR_SNAP_TAKE_UP=/abs/path/us_snap_state_take_up.json
export LADDER=/abs/path/us_puma_ladder_2020.npz
export FEED=/abs/path/consumer_facts.jsonl
export FEED_SHA256=3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e
export DISTRICT_EPOCHS=
export DISTRICT_WORKERS=
mkdir -p "$RUN"
```

## Stage the donor and ACS records

```bash
uv run --no-sync python tools/build_us_acs_multispine_base.py \
  --base-h5 "$DONOR_H5" --donor-release-manifest "$DONOR_MANIFEST" \
  --out-h5 "$RUN/acs_multispine_staging.h5" \
  --summary "$RUN/acs_multispine_staging.summary.json" \
  --inputs-dir "$ACS_INPUTS" --puma-ladder "$LADDER" \
  --period 2024 --seed 0 --geography-seed 0 --acs-share 0.8 \
  --location-rule legacy --location-seed 0 --location-clones 1 \
  --n-estimators 32 --max-targets-per-fit 8 --chunksize 100000 \
  --donor-channel auto --hours-under15-policy us_hours_under15_zero_completion_v1
uv run --no-sync python tools/check_us_acs_local_reviewed_fills.py \
  --staging-summary "$RUN/acs_multispine_staging.summary.json" \
  --out "$RUN/reviewed_fills_precheck.json"
```

Staging verifies the donor digest and required columns, draws transfers
for the 2024 ACS one-year spine, checks dependent income and employer
premiums, and writes the pooled H5 and summary. Use the full file without
donor allowances, a block ladder or diagnostic waivers. If a source or
gate fails, correct it and repeat staging from the beginning. Check that
`orchestration.acs_share` is **0.8** in the summary before proceeding.
The precheck compares staging fills with the reviewed register. Resolve
any missing review or engine mismatch and rerun it until it exits zero.

## Build the local release

Define this shell function once. Keep the same options for every stage.
The six families cover SNAP, Medicaid, SOI, age, marketplace APTC and SSA
SSI. Holding out 10% by hash of state and SOI concept family lets the
calibration report compare held district targets with a pro-rata baseline.
Use the national concept budgets without multiplier overrides. Adam
conserves mass at learning rate 0.02, caps each weight at five times its
own starting value and uses no external anchor. District effective sample
size (ESS) is report-only. Leave all escape hatches off.

```bash
export MICROCOSM_LOCAL_MATERIALIZE_WORKERS="${DISTRICT_WORKERS:?set DISTRICT_WORKERS}"
r2() {
  uv run --no-sync python tools/build_us_acs_local_release.py "$@" \
    --staging-h5 "$RUN/acs_multispine_staging.h5" \
    --staging-summary "$RUN/acs_multispine_staging.summary.json" \
    --checkpoint-dir "$RUN/checkpoints" --ladder "$LADDER" \
    --out-h5 "$RUN/populace_us_2024_acs_local.h5" \
    --out-summary "$RUN/populace_us_2024_acs_local.summary.json" \
    --gate-report "$RUN/checkpoints/gate_summary.json" \
    --families snap,medicaid,soi,age,aca,ssa --geographies state,cd --soi-mode state_cd \
    --cd-holdout-fraction 0.1 --sample-fraction 1.0 --sample-seed 578 \
    --hh-chunk 40000 --batch 5000 --seed 0 \
    --epochs "${DISTRICT_EPOCHS:?set DISTRICT_EPOCHS}" --epoch-batch 400 \
    --max-weight-ratio 5 --weight-bound-reference own --target-loss-cap 1 \
    --target-weight-rule concept_budget --l2-lambda 0 --l2-basis record \
    --l2-anchor initial --mass-parametrization projection \
    --district-ess-relative-floor 0.25 --district-ess-floor 15
}
```

### Materialize

```bash
r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" \
  --donor-snap-take-up "$DONOR_SNAP_TAKE_UP"
```

Materialize reads staging, the ladder, facts and donor SNAP report.
It checks both engine versions, the staged ladder digest, the pinned
feed digest and the national record's donor and SNAP evidence. Missing
stage receipts, unsupported geography or a failed take-up gate also stop
it. Inspect `run_identity.json` and `materialize_rss.json` in the checkpoint.
Keep the structure H5, take-up files, `target_registry.json`,
`target_matrix.npz` and `target_roles.json` together.

### Calibrate

Before calibrate, commit a reviewed entry for this donor in
`REVIEWED_DONOR_LINEAGES` in `tools/build_us_acs_local_release.py`. The
key is the national **build ID**, distinct from the release name. Follow
the [lineage review](us-county-files-final-build.md#the-donors-lineage-review).
Keep the checkout clean and at this commit through package.

```bash
r2 --stage calibrate
```

Calibrate refuses an unreviewed donor or incompatible checkpoint. It fits
training rows from the checkpoint and applies the weights to the staged
data. Keep `weights_latest.npz`, `calibration_summary.json` and the
calibrated H5. Inspect the loss, weight bounds, ESS and holdout scores.

### QA

```bash
r2 --stage qa
```

QA checks the calibrated artifact against the checkpoint, runs the engine
and writes `spine_qa.json`, `us_snap_caseload_composition_holdout.json`
and `us_snap_state_fit.json`. Investigate engine or artifact errors.
The SSI comparison and SNAP composition reports are informational.

### Finalize

```bash
r2 --stage finalize
```

Finalize checks staging, the calibrated H5, calibration and QA evidence.
Read `gate_summary.json` for failures such as missing fill reviews,
geography gaps and premium inconsistencies. Check the finalized summary's
limitations and review any ESS flags before packaging.

### Package

```bash
r2 --stage package --out "$RUN/release"
```

Package verifies the commit, full sample, artifact hashes, gates, stored
inputs, SPM composition and release contract. It writes
`microcosm_us_2024_acs_local.h5` under the release root and the manifests,
evidence and checksums under `releases/microcosm-us-2024-local/`.
Stop here. Packaging does not upload the release.

## Restart after a stop

Preserve logs and failed outputs. Correct the cause, repeat the first
affected stage, then every later one. Replace missing engine records by
rerunning their producer with the locked US environment. For changed
inputs use a fresh checkpoint. Only calibrate can warm-start with
`--resume`, using matching saved weights and solver settings toward the
same total epoch count. Omit it to start a fresh solve. After a package
failure choose a new empty output root.
