# County Files final build runbook (microcosm#1661)

This runbook is for the operator who runs the County Files build: the ACS
staging, the 2024 county release (R2), then the projection to 2026 and 2027.
Its donor is the national build certified on 17 December 2026
(`populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z`), on
policyengine-us 2.180.7 (microcosm#1985). The proof of concept (#1660,
#1647) ran with a temporary setup. None of it is used here: no patched donor,
no `--allow-default-donor-column`, and the donor's certified release
manifest.

The congressional district build (microcosm#1730) ran the staging on this
donor on 17 December 2026. Step 1 takes that staging, or runs R1 for a new
one (section 3, C2). The County Files build starts once the district build's
package and preflight have ended: nothing heavy runs beside a stage.

The commands were checked against `claude/us-district-build-prep` at
`15dab735d3` (18 December 2026).
`packages/microcosm-build/tests/engine_free/us/test_us_county_files_runbook.py`
reads this file and parses each command with the tool's own parser, so a flag
that a later commit removes fails that test.

## 1. Host and checkout

- Memory: 128 GiB. Peaks of each step's largest process: on the district
  build of 17 December, on this donor
  (345,942 households, 1,875,610 with the ACS rows): R1 45.7 GiB, R2
  materialize 48.3 GiB beside 3 worker processes, calibrate 21.3 GiB; on the
  5 December county build, on the national built at `12693b9db`: R1
  35.3 GiB, the AGI check 42.7 GiB, materialize 43.5 GiB in one process,
  calibrate 44.3 GiB, qa 31.4 GiB. That AGI measurement predates the check's
  take-up passes (section 3, C3). Run nothing heavy beside a step.
- Time on 17 December, in district mode: R1 28.9 min, materialize 6 h 4 min
  with 3 workers, calibrate 1 h 51 min at 1,500 epochs, qa 2 h 3 min,
  finalize 2 min. Time on 5 December, in county mode: R1 2 h 3 min, the two
  checks 5 min, R2 11 h 28 min (step 3 gives each stage). No county-mode R2
  has run since 5 December, so both are a guide, not a forecast.
- CPU and power: start every step from a Terminal, on mains power with the
  lid open. R1's command, the AGI check and each R2 stage run under
  `caffeinate -ims`, so the Mac does not sleep while they run. `ps -o
  pri,%cpu -p <pid>` shows a PRI of about 31 and several hundred percent
  while R1 draws. A PRI of 4 is macOS's background band, where the draw ran
  4 to 7 times slower in a test; `taskpolicy -B` did not lift it, so stop
  the step and start it again from a Terminal.
- Disk: keep about 100 GB free. On 5 December the staging H5 was 14.0 GB,
  and package writes a copy of the release.
- Checkout: a clean worktree at the commit María names (section 3, C1),
  outside which `$RUN` and every log live. R2 records the commit, and
  package refuses a dirty tree (an untracked file counts) and a calibrated
  file another commit wrote. Run `uv sync --python 3.14 --all-packages
  --locked --extra us` there (policyengine-us 2.180.7), then `uv run
  --no-sync` for every command, each from the checkout's root. If the
  checkout moves to a later commit, run the same `uv sync` line again, never
  a bare `uv sync`, which strips the environment of the workspace packages
  and the US extra.
- Shell: start from a shell with no `PYTHONPATH`, `PYTHONHOME`,
  `PYTHONSTARTUP` or `UV_PROJECT_ENVIRONMENT` set.

## 2. Inputs

```bash
export RUN=/abs/path/county-files-build
export DISTRICT_RUN=/abs/path/district-build
export ACS_INPUTS=/abs/path/acs-pums-archives
export NATIONAL_OUT=/abs/path/national-build/release-out/BUILD_ID
export DONOR_DIR="$NATIONAL_OUT/releases/microcosm-us-2024-national"
export DONOR_H5="$NATIONAL_OUT/artifacts/microcosm_us_2024.h5"
export DONOR_MANIFEST="$DONOR_DIR/release_manifest.json"
export DONOR_SNAP_TAKE_UP="$DONOR_DIR/us_snap_state_take_up.json"
export LADDER=/abs/path/us_puma_ladder_2020.npz
export CHRONICLE=/abs/path/chronicle
export FEED=/abs/path/district-feed/consumer_facts.jsonl
export FEED_SHA256=$(uv run --no-sync python -c 'import json; print(json.load(open("packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json"))["facts_sha256"])')
export COUNTY_FACTS=/abs/path/county-facts/consumer_facts.jsonl
export COUNTY_FACTS_SHA256=$(uv run --no-sync python -c 'import json; print(json.load(open("packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts.json"))["facts_sha256"])')
export PYTHONUNBUFFERED=1
mkdir -p "$RUN/logs"
```

- The lines carry no comments, so the block pastes into zsh as it is. Paste
  it in the checkout's root, where the two digests read the pins, and again
  in each new Terminal. `$RUN` and `$ACS_INPUTS` are folders outside the
  checkout: a file anywhere in the checkout but its git-ignored `inputs/`
  folder makes the tree dirty, and R2's clean-tree checks and package then
  refuse.
- `$DISTRICT_RUN` is the district build's run folder, which holds the
  staging step 1 takes. A run that makes its own staging with R1 does not
  read it.
- `$NATIONAL_OUT` is the national build's `release-out/<build ID>` folder in
  its run folder. Certification leaves the build's manifests and its SNAP
  take-up report in `releases/microcosm-us-2024-national/` there
  (`$DONOR_DIR`) and the H5 in `artifacts/`, until the publish command
  uploads them into one build folder. For a published build downloaded from
  the Hub, set `DONOR_DIR` to its build folder and `DONOR_H5` to the H5 in
  it. Only R1 reads the H5 and the release manifest, and it checks the H5's
  SHA-256 against the manifest's one microdata artifact.
- `us_snap_state_take_up.json` is the donor's SNAP take-up report, which
  certification writes in the same release folder. R2's materialize reads
  its `fill_propensity` record, the liquid-asset factors the donor's SNAP
  stage measured, and records the file's SHA-256 (microcosm#1712). A national
  built before `b225af4479` has no such record, `12693b9db` among them, and
  materialize refuses its file in its first minutes.
- The ladder is the one the proof of concept used, SHA-256
  `39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8`. A copy
  is in the private `policyengine/populace-us-staging` dataset at
  `inputs/us-puma-ladder/39a2ab2a/`.
- `$CHRONICLE` is a clean Chronicle checkout at
  `00151520f356529d93725ccda1167d9fa2cb6454`, the commit of both pins.
- The feed is the pin in `us/chronicle_feed.json`, which `$FEED_SHA256`
  reads from the checkout. At `15dab735d3` it is `0211cf41…7fc0`: 82,695
  rows, 363,355,411 bytes (microcosm#2036), the Census Vintage 2025 state
  age groups included (microcosm#1528). The district build built that file
  ([its runbook](us-district-build.md), section 2), so `$FEED` names the
  district build's copy. Materialize checks its bytes against
  `$FEED_SHA256`, so it refuses a feed built at another commit or scope. It
  is not the national build's feed: the national of 17 December read the
  feed from before microcosm#2036.
- The county facts are the pin in `us/chronicle_county_facts.json`, at the
  same Chronicle commit: 180,326 rows, about 922 MB, SHA-256
  `d5c7b63e…abfa`. The district build reads no county facts, so build them
  once, offline, in the build checkout (about 8 minutes). The folder of
  `$COUNTY_FACTS` must not exist yet. `--python 3.13` runs Chronicle as the
  feed was built ([the re-pin guide](us-chronicle-feed-repin.md)):

```bash
uv run --no-sync python tools/build_us_chronicle_feed.py \
  --scope packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts_scope.json \
  --chronicle-root "$CHRONICLE" --chronicle-command "uv run --frozen --python 3.13 chronicle" \
  --out "$(dirname "$COUNTY_FACTS")" --skip-artifact
```

- It writes `$COUNTY_FACTS`. The loader refuses a file whose digest or row
  count is not the pin's, such as the 5 December build's county facts, built
  at Chronicle `3e9d3a0`. Materialize reads the feed and the county facts,
  and the AGI check the feed, so keep both until materialize has ended.
- R1 fetches the pinned ACS PUMS archives into `$ACS_INPUTS` (its
  `--inputs-dir`) and the pinned SIPP 2023 file (3.73 GB) into its cache
  under `~/.cache/microcosm` on first use.

## 3. Settings that are María's calls

Each line below is a placeholder until it holds María's ruling. Replace
every `MARIA_TO_SET` with the value the table's last column gives. The
commands that read a setting refuse to start while one is not filled in.

```bash
export ACS_SHARE=MARIA_TO_SET
export R2_EPOCHS=MARIA_TO_SET
export R2_SSA_MULTIPLIER=MARIA_TO_SET
export MICROCOSM_LOCAL_MATERIALIZE_WORKERS=MARIA_TO_SET
settled() { if env | grep -q '=MARIA_TO_SET$'; then env | grep '=MARIA_TO_SET$'; echo "rulings not filled in"; return 1; fi; }
```

| | Setting | Variable and values | Measured | María |
| --- | --- | --- | --- | --- |
| C1 | The build commit | No variable: the checkout. A commit that holds the `household.bedrooms` entry of the reviewed-fill register, the lineage entry of the national of 17 December and the two ACA anchor columns of the stored-input register (microcosm#2164). `15dab735d3`, the district build's commit from calibrate on, holds all three. `main` at `04a16e1dc7` holds none of them | The district build's package refused, after finalize, at a commit without the anchor columns | 18 December 2026: `15dab735d3` |
| C2 | The staging, and with it the ACS share | `ACS_SHARE`: `0.8`, with the district build's staging, where the ACS rows hold 80% of the household weight (step 1), or `0.5`, the 5 December build's share, with a new R1 | The share changes household weights and no row, and the county support moves count rows. No county solve has run at 0.8. R1 took 28.9 min on 17 December | 18 December 2026: `0.8`, the district build's staging |
| C3 | The county AGI check before materialize | No variable: step 2's second command runs, or is left out | With the feed, the check runs materialize's SSI and Medicaid take-up and its ACA take-up before it computes the AGI, each in one process: it has no worker pool. In one process the SSI and Medicaid pre-pass took 3 h 17 min on 5 December, and the ACA pre-pass 1 h 59 min on 17 December. The check as a whole has not been timed since they joined it. Materialize runs the same passes, makes the same support moves and refuses the same counties before its engine pass | 18 December 2026: left out |
| C4 | Epochs | `R2_EPOCHS`: `800` (the tool's default, and the 5 December county build's) or `1500` (the district build's) | On 5 December the county solve took 39 of calibrate's 48 minutes, at 800 epochs on 16,440 rows. Nothing is measured past 800 on county rows | 18 December 2026: `1500` |
| C5 | The SSA rows' weight | `R2_SSA_MULTIPLIER`: empty for none, or a number | qa records SSI recipients and payments against SSA (`ssa_ssi_comparison`, step 3). The district build ran `ssa` with no multiplier; the national build runs it at 4 | 18 December 2026: none |
| C6 | How materialize's engine passes run | `MICROCOSM_LOCAL_MATERIALIZE_WORKERS`: `3`, `auto` (11 workers on a 128 GiB machine with 12 or more cores) or `serial` | With `3`, the district build's materialize took 6 h 4 min on 17 December. `serial` took 8 h 19 min on 5 December, before the ACA and SNAP take-up passes. `auto` has not run at this size | 18 December 2026: `3` |
| C7 | Which build becomes current for `microcosm-us-2024-local` | No variable. The district build and the County Files package as builds of the same release, with the same dataset file name | | Open, with Max |

- Her rulings of 18 December 2026: the build commit is `15dab735d3`, the
  staging is the district build's at a share of 0.8, the county AGI check is
  left out, the epochs are 1,500, the SSA rows have no multiplier and
  materialize runs 3 workers. With `1500` the solve runs batches of 400,
  400, 400 and 300 epochs. C7 is open.
- C1: calibrate records the commit and package accepts no other, so the
  stages from calibrate to package run at one commit. Section 4 gives the
  two data entries that commit needs.
- C2: R2 records the share without checking it, so step 1 checks the
  staging against `ACS_SHARE`. A new share needs a new R1.
- C4 and C5 are calibrate's settings: "Solving again on the same
  materialize" changes them without a new materialize.
- C6: the pooled and the serial run write the same checkpoint, byte for
  byte apart from run metadata ([the district runbook](us-district-build.md),
  section 3, M9, gives the memory each plans).
- The families (`snap,medicaid,soi,age,aca,ssa`), the geographies
  (`state,cd,county`), the county hold-out (0.1), the minimum county support
  (3), the county solver profile (a loss cap of 10 and 5 times each row's
  own weight), the seeds (0) and `--hh-chunk 20000` are written into step
  3's command.

## 4. Before calibrate: the two data entries

Two data entries, both María's rulings, must be committed before R2's
calibrate starts. Calibrate fixes the commit that package accepts, so commit
them before calibrate, never while it runs. At `15dab735d3` both are in for
the national of 17 December, and for the published national
`populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z`:

- the reviewed-fill register re-reviewed on 2.180.7 (microcosm#1985),
  with `reviewed_against` at the installed engine, and with the
  `household.bedrooms` entry that this donor's staging needs. Finalize
  refuses without it.
- the national donor's entry in `REVIEWED_DONOR_LINEAGES`
  (`tools/build_us_acs_local_release.py`), from the review below. Calibrate
  refuses the staging without it, and finalize does again. R1 and
  materialize do not need it, so for another national donor they can run
  while its evidence is reviewed.

### The donor's lineage review

R2's inherited limitations describe the Build O donor. For a new national
build, each one is kept or dropped from that build's own evidence, one ruling
per item. The entry maps each one that holds to the reason that evidence
gives, which the release writes in place of the Build O text; the release
drops the others. For the national built at `12693b9db` and for the
national of 17 December, the miscellaneous-income loss side and the
tip-return count hold, and each build is in
`DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`.
[The district runbook](us-district-build.md) (section 4) gives the review's
commands. The five limitations and what each ruling compares:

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
  `$RUN` or explicitly exclude it from the archive in section 7.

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
  `DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE` in the release tool. The limitation
  drops only then, because the release reads that register and never runs the
  check. Any definite fault in any role gives `fail` (exit 1). An erased
  ASEC-only reporter is enough, and a short primary PUF copy fails even
  alongside an undetermined one. Only when there are no definite faults can
  the result be `inconclusive` (exit 1). This happens when no primary PUF copy
  reports Social Security or when a primary's coverage is undetermined because
  a required factor is unavailable or its unscaled total is non-finite. The tool
  refuses an H5 without valid support-role metadata (exit 2). An inconclusive
  result or a refusal calls for other evidence.

## 5. Steps

### Step 1: the staging

**From the district build** (C2 at `0.8`). Keep the district build's folder
as it is, and give the staging a second name in `$RUN`:

```bash
test ! -e "$RUN/acs_multispine_staging.h5" \
  && ln "$DISTRICT_RUN/acs_multispine_staging.h5" "$RUN/acs_multispine_staging.h5" \
  && cp "$DISTRICT_RUN/acs_multispine_staging.summary.json" "$RUN/acs_multispine_staging.summary.json"
```

- `ln` makes a hard link, which takes no space and needs `$RUN` on the
  volume of `$DISTRICT_RUN`. On another volume, copy the H5 with `cp`
  instead. R2 reads the staging and never writes it.
- The staging has to come from an R1 with microcosm#1720's staging stages,
  on this commit's engine, as the district build's does. The 5 December
  staging predates both, so step 2's reviewed-fill check refuses it, as
  materialize would.

**With R1** (C2 at `0.5`, or no staging on this donor; 28.9 min on
17 December):

```bash
( set -o pipefail
  settled && POPULACE_ACS_POOL_PEAK_LIMIT_BYTES=100000000000 \
  POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES=100000000000 \
  caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/build_us_acs_multispine_base.py \
    --base-h5 "$DONOR_H5" --donor-release-manifest "$DONOR_MANIFEST" \
    --out-h5 "$RUN/acs_multispine_staging.h5" \
    --summary "$RUN/acs_multispine_staging.summary.json" \
    --inputs-dir "$ACS_INPUTS" --puma-ladder "$LADDER" \
    --period 2024 --seed 0 --geography-seed 0 --acs-share "$ACS_SHARE" \
    --n-estimators 32 --max-targets-per-fit 8 --chunksize 100000 \
    --donor-channel auto --location-rule legacy \
    --hours-under15-policy us_hours_under15_zero_completion_v1 \
    2>&1 | tee "$RUN/logs/r1.log" )
```

- `--location-rule legacy` keeps each donor's own `block_v1` tract, district,
  county and 2023 county. The ACS rows get the PUMA ladder's counties, as in
  the proof of concept. The summary records the donor's rule
  (`base.location`) and the engine (`engine_versions`).
- R1 checks the donor in its first minutes: the work columns,
  `strike_benefits`, the partnership and S-corp split, the SPM role, the
  take-up inputs, complete WIC take-up decisions, the SPM units' SNAP receipt
  (`receives_snap`, microcosm#1712), and the ESI employer premium with the
  raw ASEC coverage fields and CPS record id on every donor row
  (microcosm#454). A refusal there means the donor lacks one. Stop and send
  the log.
- Never pass an `--allow-…` option, `--max-households` or
  `--source-manifest`, to R1 or R2: each is for diagnostic runs, and a
  release built with one cannot be published as the County Files.
- R1 writes nothing until it ends and can't resume. Its output goes to the
  screen and to `$RUN/logs/r1.log`, which ends with `/usr/bin/time -l`'s
  wall time and `maximum resident set size`.
  [The district runbook](us-district-build.md) (step 1) gives what R1 draws
  on the ACS rows.

**Either way, read the share the staging records.** R2 records it without
checking it. The command exits 1 unless the summary records `ACS_SHARE`:

```bash
settled && uv run --no-sync python -c '
import json, sys
s = json.load(open(sys.argv[1]))
share = s["orchestration"]["acs_share"]
print("acs_share:", share)
print("donor_release:", json.dumps(s["base"]["donor_release"]))
print("engine_versions:", json.dumps(s["engine_versions"]))
sys.exit(0 if share == float(sys.argv[2]) else "ACS share %s, expected %s" % (share, sys.argv[2]))
' "$RUN/acs_multispine_staging.summary.json" "$ACS_SHARE"
```

- `donor_release` names the national build and its release, and
  `engine_versions` the engine the checkout locks. Materialize refuses a
  staging made on another engine.

### Step 2: the checks

The reviewed-fill check (52 s on 5 December):

```bash
uv run --no-sync python tools/check_us_acs_local_reviewed_fills.py \
  --staging-summary "$RUN/acs_multispine_staging.summary.json" \
  --out "$RUN/reviewed_fills_precheck.json"
```

- It must exit 0. A fill without a register entry (exit 2) needs a ruling
  and a commit before step 3. Stop and send the report.

The county AGI check, when María has asked for it (C3):

```bash
( set -o pipefail
  caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/check_us_acs_county_agi_support.py \
    --feed "$FEED" --expect-feed-sha256 "$FEED_SHA256" --seed 0 --hh-chunk 20000 \
    --h5 "$RUN/acs_multispine_staging.h5" \
    --staging-summary "$RUN/acs_multispine_staging.summary.json" \
    --county-column county_fips_2023 --puma-ladder "$LADDER" --county-min-support 3 \
    --out "$RUN/county_agi_support.json" \
    2>&1 | tee "$RUN/logs/county_agi_check.log" )
```

- It must exit 0. It applies R2's minimum-support moves, its SOI support
  included. Exit 2 or 3 names the counties R2 would refuse. Stop and send the
  report.
- With the feed it first assigns the ACS rows' SSI, Medicaid and ACA take-up
  as materialize does, each after an engine pre-pass in one process (C3
  gives their times). Materialize runs them again, then computes the same
  AGI and makes the same moves before its engine pass, so a county the check
  would name stops materialize there too.

### Step 3: R2, the 2024 county release (11 h 28 min on 5 December)

```bash
r2() {
  ( set -o pipefail
    caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/build_us_acs_local_release.py "$@" \
      --staging-h5 "$RUN/acs_multispine_staging.h5" \
      --staging-summary "$RUN/acs_multispine_staging.summary.json" \
      --checkpoint-dir "$RUN/checkpoints" --ladder "$LADDER" \
      --out-h5 "$RUN/populace_us_2024_acs_local.h5" \
      --families snap,medicaid,soi,age,aca,ssa --geographies state,cd,county --soi-mode state_county \
      --county-column county_fips_2023 --county-holdout-fraction 0.1 \
      --county-holdout-salt acs-local-county-v1 --county-min-support 3 \
      --county-target-loss-cap 10 --county-max-weight-ratio 5 \
      --epochs "$R2_EPOCHS" \
      ${R2_SSA_MULTIPLIER:+--target-family-loss-multiplier} ${R2_SSA_MULTIPLIER:+ssa=$R2_SSA_MULTIPLIER} \
      --hh-chunk 20000 --seed 0 \
      2>&1 | tee -a "$RUN/logs/r2_$2.log" )
}
clean() { test -z "$(git status --porcelain)" || { git status --porcelain; echo "dirty tree"; return 1; }; }
```

Materialize:

```bash
settled && clean && r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" --donor-snap-take-up "$DONOR_SNAP_TAKE_UP" --county-facts "$COUNTY_FACTS" --county-facts-sha256 "$COUNTY_FACTS_SHA256" --sample-fraction 1.0
```

Calibrate to package, once materialize has ended and both data entries are
in the checkout (section 4):

```bash
settled && clean && r2 --stage calibrate \
  && r2 --stage qa \
  && r2 --stage finalize \
  && settled && clean && r2 --stage package --out "$RUN/release"
```

- **The targets.** `--soi-mode state_county` with `--geographies
  state,cd,county` is the county surface
  ([the target sets](us-target-sets.md)). Every family binds at state level:
  the SNAP, Medicaid and IRS SOI state rows, the Census age groups, the CMS
  APTC recipients and SSA's SSI rows. The county rows are each state SOI
  row's county shares (returns and adjusted gross income) and the ACS
  households of each state and county. The population rows are the states',
  the 436 congressional districts' and the counties'. A county and a
  district each nest in a state and not in each other. The county rows split
  the state rows, and this surface keeps no district SOI row and no district
  age band: its district rows are the population rows alone.
- With `county` in `--geographies` the tool applies the county solver
  profile to every row: a loss cap of 10, and a weight bound of 5 times each
  row's own weight.
- **Materialize** (6 h 4 min in district mode on 17 December, with 3
  workers; 8 h 19 min in county mode on 5 December, in one process). It
  refuses, in its first minutes, a feed or county facts whose bytes are not
  the pin's, a donor SNAP report without its `fill_propensity` record, and a
  staging made on another engine. It then assigns the ACS rows' SSI and
  Medicaid take-up after an engine pre-pass (1 h 54 min on 17 December).
- After the SSI and Medicaid take-up, materialize draws the
  ACS tax units' ACA take-up and plan ratio after one more engine pre-pass
  (1 h 59 min on 17 December) and writes `acs_local_aca_take_up.npz` to the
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
  side by side where memory allows. On 17 December they took 45 minutes with
  3 workers. A unit
  with `receives_snap` takes up. Staging sets it from the household's `FS`
  answer, which says only that someone in the housing unit received SNAP,
  so `FS` constrains which of the household's SPM units carry it. Of the
  units with a SNAP month in 2024, the others are drawn to each state's FNS
  households less the donor rows' part, ordered by the donor's
  liquid-asset factors. A unit with no SNAP month draws at the state's full
  rate: its FNS households over the donor and ACS units with a SNAP
  benefit, counted by month. Its gate stops the run on a failure, before
  the engine pass. Finalize's take-up gate reports the share of all ACS SPM
  units taking SNAP up without grading it.
- After the take-up, materialize computes each household's AGI (minutes)
  and runs minimum support, SOI support included (`county_support.json`). It
  refuses a county it cannot support there, before its last pass. That pass
  runs the engine over every household chunk to build the target matrix
  (1 h 20 min on 17 December, with 3 workers; 4 h 57 min on 5 December).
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
- Materialize fixes the geographies, the families and each row's role: a
  later stage cannot change them.
- **Calibrate** (48 min on 5 December, at 800 epochs). It refuses a donor
  without its lineage entry before it solves. If the register or the entry
  is not in the checkout yet, bring it in after materialize has ended and
  before calibrate starts (section 4); the `clean` check then holds.
  Calibrate reads the commit when it starts and refuses to write if the
  checkout has moved since.
- **qa** (2 h 3 min on 17 December, 2 h 14 min on 5 December) runs the engine
  over the calibrated file a chunk at a time, in one process. Its pass also
  feeds two SNAP reports
  (microcosm#1712), and package ships them in the release:
  `us_snap_caseload_composition_holdout.json`, the national's held-out
  composition report (#1714) over every row and for each spine apart, and
  `us_snap_state_fit.json`, the calibration's state SNAP households and
  benefits, target against fitted, beside the composition's figures for each
  state. Both are informational and never graded; `spine_qa.json` records the
  sha256 of each.
- **Finalize** (3 min) writes the gate report,
  `$RUN/checkpoints/gate_summary.json`, and stops on a hard gate failure. It
  writes the report first, so read the other gates there.
- **Package** (2 min) refuses a dirty tree, a calibrated file that another
  commit wrote, a staging built with `--max-households`, a sample rung, and
  an existing `$RUN/release/releases/microcosm-us-2024-local`.
- The second command runs its four stages one after another and stops at
  the first that fails. Each stage is one process, so a stop resumes at its
  stage: run the same line from that stage on. Materialize starts again
  from its beginning. A package refusal that only a new commit fixes is the
  exception: see "Packaging at a new commit" below.
- With both data entries in the checkout before materialize starts, as at
  `15dab735d3`, the two commands can run unattended as one: join them with
  `&&`.
- Each stage's output goes to the screen and to `$RUN/logs/r2_<stage>.log`,
  which ends with `/usr/bin/time -l`'s wall time and `maximum resident set
  size`. That figure is the largest single process, so for a pooled
  materialize read the workers in `$RUN/checkpoints/materialize_rss.json`
  and `run_identity.json` too.
- `r2`, `clean` and `settled` are shell functions, so the blocks run the
  same in bash and zsh, the macOS default shell.

### Step 4: the publisher's preflight (minutes; publishes nothing)

```bash
uv run --no-sync microcosm-publish-release-build "$RUN/release/releases/microcosm-us-2024-local" \
  --repo-id policyengine/populace-us --artifact-root "$RUN/release" --preflight-only
```

- It must print a valid result. This runs the local-area release contract,
  which R2 does not run itself. Do not publish: publication, and which build
  of the release becomes current (C7), are María's calls with Max.
- Before the result it simulates 2,000 of the release's households in a
  throwaway environment that `uv` builds with the release's own packages
  from PyPI, so keep the network on.

### Step 5: the projection to 2026 and 2027

Follow [the projection guide](us-local-annual-projection.md#running-it-on-the-2024-county-build)
with `$PKG=$RUN/release`, on policyengine-us 2.180.7 (the build's
`built_with_model_package`). Two of its steps are not automated (#1627):
step 3, each projected year's household measures, and step 4, the acceptance
report. The report needs six passing checks per year (schema, source
identity, year, demographics, input aggregates and runtime). Their criteria
are on microcosm#922 (17 December 2026), the tolerances for county and state
share drift among them. Until both years pass, the 2024 county release can be
published without the projected years.

### Solving again on the same materialize

C4 and C5 are calibrate's settings. To solve again with another value, copy
`$RUN/checkpoints/calibration_summary.json` and `$RUN/logs` aside, change
the variable, and run step 3's second command: about 3 hours on the
5 December times, with no new materialize. The families, the geographies and
the hold-out need a new materialize, and the share needs a new R1.

### Packaging at a new commit

Package refuses a calibrated H5 that another commit wrote, so a package
refusal that only a new commit fixes (a register entry, as on the district
build) is not met by running package again at that commit. Bring the commit
into the checkout and run the `uv sync` line from section 1 again. Keep
`$RUN/checkpoints` as it is, `weights_latest.npz` and
`calibration_summary.json` above all, and the shell's settings as they were.
Every stage appends to its log, so copy `$RUN/logs` aside first. Then run
calibrate with `--resume`, and qa, finalize and package after it:

```bash
settled && clean && r2 --stage calibrate --resume \
  && r2 --stage qa \
  && r2 --stage finalize \
  && settled && clean && r2 --stage package --out "$RUN/release"
```

- With the saved weights at `--epochs`, calibrate solves nothing: its log
  shows `RESUME from` the epochs of C4, then `calibration already complete`,
  and no `batch` line. It computes the evidence in `calibration_summary.json`
  again from the checkpoint and the saved weights, refuses if that differs,
  and writes the calibrated H5 again under the new commit (about 8 minutes
  on the district build).
- The write changes the H5's bytes, and qa and finalize are bound to them,
  so both run again.
- Without `--resume`, or without `weights_latest.npz`, calibrate deletes its
  outputs and solves again from the start. If calibrate refuses the saved
  weights or the summary, stop and send the log. Do not delete the weights.

## 6. The rehearsal, before certification ends (files only)

This section is for a national that is built and not yet certified. The
national of 17 December is certified, so its build runs steps 1 to 4 as
written, with no rehearsal.

Run steps 1 to 4 on the built but not yet certified national H5, with R1 and
without `--donor-release-manifest`. Use production settings: R1 is
deterministic, so its staging and both checks' results are the final run's.
Expected differences from the final run:

- The staging records `donor_release: null`. So neither calibrate nor
  finalize asks for the donor's `REVIEWED_DONOR_LINEAGES` entry, and
  finalize writes the Build O limitations.
- The preflight refuses `donor_release` null. Any other refusal is a finding.
- Until the re-reviewed register is in the checkout, finalize refuses the
  engine mismatch. It writes `gate_summary.json` first, so read the other
  gates there. Package and the preflight then need a run whose calibrate ran
  at a commit with the register, since package refuses another commit.

The PUF-derived donor stays on the build laptop until it is published, so
the rehearsal runs there.

## 7. What to send, and when to stop

Send the logs and JSON records after step 2, once calibrate has ended, and
after step 4 or any stop. Keep the H5s and the donor Social Security check's
JSON private. The command below collects every JSON under `$RUN`, so keep
that report outside `$RUN` unless you explicitly exclude it from the archive.

```bash
( cd "$RUN" && out="$HOME/county-files-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" && find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.csv' \) -not -name '*.h5' -print0 | tar -czf "$out" --null -T - && echo "$out" )
```

Stop, keep every file, and send it when:

- R1 refuses the donor;
- step 1's reading of the share exits other than 0;
- a check exits other than 0;
- a stage refuses;
- the preflight is invalid (other than the rehearsal's `donor_release`
  refusal).
