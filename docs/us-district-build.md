# Congressional district build runbook (microcosm#1730)

This runbook is for the operator who runs the congressional district build
once the US national build has ended: the ACS staging (R1) at an ACS share of
0.8, the 2024 release in district mode (R2), and the publisher's preflight.
The donor is the national build. The [County Files runbook](us-county-files-final-build.md)
covers the county build, which runs the same two tools with other options.

The district build differs from the County Files build in five ways:

- R1 runs with `--acs-share 0.8` (microcosm#1727), where the County Files use
  0.5.
- R2 runs with `--soi-mode state_cd` and `--geographies state,cd`. It takes
  no county option, no county facts file and no county AGI check.
- A tenth of the district SOI blocks is held out of the fit by default
  (`--cd-holdout-fraction`), and calibrate scores them.
- Calibrate records what the weights do to each district (microcosm#2026),
  and finalize has a district ESS gate.
- Ten settings are María's calls (section 3). The commands refuse to start
  while one is not filled in.

The commands were checked against `main` at `add0b7504f` (17 December 2026),
and the donor's paths against the national that certification left on the
build laptop on 17 December.
`packages/microcosm-build/tests/engine_free/us/test_us_district_build_runbook.py`
reads this file and parses each command with the tool's own parser, so a flag
that a later commit removes fails that test.

## 1. Host and checkout

- Memory: 128 GiB. Peaks on the 5 December build, on the national built at
  `12693b9db` (345,942 households, 1,875,610 with the ACS rows): R1 35.3 GiB,
  the reviewed-fill check 2.5 GiB, R2 materialize 43.5 GiB, calibrate
  44.3 GiB, qa 31.4 GiB, finalize 36.3 GiB, package 31.8 GiB. That
  materialize ran its engine passes in one process. They now run in worker
  processes (section 3, M9), and no run of this size has measured them.
  Run nothing heavy beside the build.
- Time on the 5 December build: R1 2 h 3 min, the reviewed-fill check 52 s,
  R2 11 h 28 min (step 4 gives each stage). Section 7 lists what has changed
  since and has no measured time. R2's SNAP take-up pre-passes are one such
  change: the County Files runbook puts them between about 16 minutes and
  about 4.5 hours.
- CPU and power: start every step from a Terminal, on mains power with the
  lid open. R1's command and each R2 stage run under `caffeinate -ims`, so
  the Mac does not sleep while they run. On 5 December qa stopped when the
  battery ran out and had to start again. `ps -o pri,%cpu -p <pid>` shows a
  PRI of about 31 and several hundred percent while R1 draws; a PRI of 4 is
  macOS's background band, so stop the step and start it again from a
  Terminal.
- Disk: keep about 100 GB free. On 5 December the staging H5 was 14.0 GB, and
  package writes a copy of the release.
- Checkout: a clean worktree at the commit María names (M1), outside which
  `$RUN` and every log live. R2 records the commit, and package refuses a
  dirty tree (an untracked file counts) and a calibrated file another commit
  wrote. Run `uv sync --python 3.14 --all-packages --locked --extra us` there
  (policyengine-us 2.180.7), then `uv run --no-sync` for every command, each
  from the checkout's root. If the checkout moves to a later commit, run the
  same `uv sync` line again, never a bare `uv sync`, which strips the
  environment of the workspace packages and the US extra.
- Shell: start from a shell with no `PYTHONPATH`, `PYTHONHOME`,
  `PYTHONSTARTUP` or `UV_PROJECT_ENVIRONMENT` set.

## 2. Inputs

```bash
export RUN=/abs/path/district-build
export DONOR_REVIEW=/abs/path/district-donor-review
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
export PYTHONUNBUFFERED=1
mkdir -p "$RUN/logs" "$DONOR_REVIEW"
```

| Input | Read by | SHA-256 | Bytes | Where it comes from |
| --- | --- | --- | --- | --- |
| National build H5, `microcosm_us_2024.h5` | R1, the lineage review, the Social Security check | the one microdata artifact of `release_manifest.json` | | `$NATIONAL_OUT/artifacts/` |
| Its `release_manifest.json`, `build_manifest.json` and `calibration_diagnostics.json` | R1 (the release manifest), the lineage review (all three) | | | `$NATIONAL_OUT/releases/microcosm-us-2024-national/` |
| Its `us_snap_state_take_up.json`, the national's SNAP take-up report | R2 materialize | materialize records it | | the same folder, where certification writes it |
| PUMA ladder, `us_puma_ladder_2020.npz` (119th Congress plan, 436 districts) | R1, R2 | `39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8` | 446,791 | `policyengine/populace-us-staging`, `inputs/us-puma-ladder/39a2ab2a/` |
| Chronicle feed, `consumer_facts.jsonl` | R2 materialize, the lineage review | the checkout's pin (`$FEED_SHA256`) | | built offline in the checkout, below |
| ACS PUMS 2024 1-year, `csv_hus.zip` | R1 | `8281008e53de98f0ef81e7a2ee5a8725991dda1ecfd2713ead73246425e515d0` | 251,500,587 | R1 fetches it into `$ACS_INPUTS/<sha256>/` |
| ACS PUMS 2024 1-year, `csv_pus.zip` | R1 | `afdc6d90c6e2f0bab365ed32d95ba4c4d8ac651162f46ac7861295b2dc469894` | 602,847,146 | R1 fetches it into `$ACS_INPUTS/<sha256>/` |
| SIPP 2023, `pu2023.csv` | R1: SSI disability criteria, voluntary filing | `5c30439e365fc26483318ef61d1d8f4bb2f0e9d6bb47c22c06756a7698733ee2` | 3,726,010,471 | R1's cache, or `--sipp-donor` |
| SIPP 2023 tip extract, `pu2023_slim.csv` | R1: tips | `1f0bcb8e045ef1118e8eba4b4a2997bdaaf947bd0dd09d41fa7c7d5657a3d7d5` | 65,649,523 (the size is not pinned) | R1's cache, or `--sipp-tip-donor` |
| CPS ORG 2024 wages, `census_cps_org_2024_wages.csv.gz` | R1: overtime | content `d74600236cfdd34033d487cd9d82f6eb00b1858ba28de17f4f985f2aec516f86` | | R1's cache, built from the twelve 2024 Census basic monthly files on first use, or `--org-wages-donor` |
| SCF 2022 summary extract, `rscfp2022.dta` | R1: car loans | `ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a` | 34,487,960 | R1's cache, or `--scf-summary-extract` |
| SCF 2022 full extract, `p22i6.dta` | R1: car loans | `61e2fceb1594e4009eb996d6e25d38a5d8e4874930fc2bfce3c87ffa6946ad0a` | 236,952,250 | R1's cache, or `--scf-full-extract` |

- The lines carry no comments, so the block pastes into zsh as it is. Paste
  it in the checkout's root, where `$FEED_SHA256` reads the pin, and again in
  each new Terminal. `$RUN`, `$DONOR_REVIEW` and `$ACS_INPUTS` are folders
  outside the checkout.
- `$NATIONAL_OUT` is the national build's `release-out/<build ID>` folder in
  its run folder. Certification leaves the build's manifests and its SNAP
  take-up report in `releases/microcosm-us-2024-national/` there
  (`$DONOR_DIR`, the `release_dir` of the national's `ROUTE_A_DONE.json`)
  and the H5 in `artifacts/` (its `artifact_root`), until the publish
  command uploads them into one build folder. For a published build
  downloaded from the Hub, set `DONOR_DIR` to its build folder and
  `DONOR_H5` to the H5 in it.
- `$CHRONICLE` is a clean Chronicle checkout at
  `00151520f356529d93725ccda1167d9fa2cb6454`, the one the national's feed
  was built from.
- `$DONOR_REVIEW` holds the JSON files of the donor's review (section 4).
  A small cell in one of them can reveal a single record's weight, so they
  stay under the same access rules as the H5. That is why they are outside
  `$RUN`, whose JSON files section 8 collects.
- The donor is the national build's dataset and manifests. R1 checks the
  H5's SHA-256 against the release manifest's one microdata artifact, and
  the lineage review (section 4) checks it again against both manifests.
- `us_snap_state_take_up.json` is the national's SNAP take-up report, which
  certification writes in the national build's folder. Materialize reads
  its `fill_propensity` record, the liquid-asset factors the national's SNAP
  stage measured, and records the file's SHA-256 (microcosm#1712). In its
  first minutes it refuses a command without the file and a file without
  the record. A national built before `b225af4479` has no such record.
- R1 reads each donor file from its cache under `~/.cache/microcosm`,
  fetches a missing one on first use, and checks every digest before it
  fetches the ACS archives. The national build reads the same donor files
  from the same cache.
- Keep `$ACS_INPUTS` and `$RUN` outside the checkout: a file anywhere in the
  checkout but its git-ignored `inputs/` folder makes the tree dirty, and
  R2's clean-tree checks and package then refuse.
- The district build reads no county facts file.

**The feed.** It is the pin of the build commit, which `$FEED_SHA256` reads
from the checkout. On `main` at `add0b7504f` it is `0211cf41…7fc0`: 82,695
rows, 363,355,411 bytes (microcosm#2036). Before that PR it was
`6742db93…e5b5`: 64,347 rows, 276,426,680 bytes. Both are built from the same
Chronicle commit, and the build checkout's scope file decides the rows
([the re-pin guide](us-chronicle-feed-repin.md)). A national built at a
commit without microcosm#2036, as the national of 17 December was, read the
earlier feed, so its feed file is not this one. Build the feed once, offline,
in the build checkout and before section 4. The folder of `$FEED` must not
exist yet. `--python 3.13` runs Chronicle as the national's feed was built:

```bash
uv run --no-sync python tools/build_us_chronicle_feed.py \
  --chronicle-root "$CHRONICLE" --chronicle-command "uv run --frozen --python 3.13 chronicle" \
  --out "$(dirname "$FEED")" --skip-artifact
```

It writes `$FEED`. The lineage review refuses, within a minute, a feed whose
bytes are not the pin's, and so does materialize in its first minutes. Only
materialize reads it, so keep it until materialize has ended.

## 3. Settings that are María's calls

Each line below is a placeholder until María confirms it. Replace every
`MARIA_TO_SET` with her ruling. The table gives the options, what was
measured, and her word of 16 December 2026 where she has given one. The
measurements are the district calibration solves on the 5 December files
(`state_cd` rows, fold 0, 800 epochs): directions for this build, not its
figures.

```bash
export R2_FAMILIES=MARIA_TO_SET
export R2_SSA_MULTIPLIER=MARIA_TO_SET
export R2_POPULATION_MULTIPLIER=MARIA_TO_SET
export R2_BOUND_REFERENCE=MARIA_TO_SET
export R2_MAX_WEIGHT_RATIO=MARIA_TO_SET
export R2_TARGET_LOSS_CAP=MARIA_TO_SET
export R2_EPOCHS=MARIA_TO_SET
export R2_CD_HOLDOUT=MARIA_TO_SET
export R2_ESS_FLOOR=MARIA_TO_SET
export R2_ESS_RELATIVE_FLOOR=MARIA_TO_SET
export R2_ESS_BLOCKING=MARIA_TO_SET
export MICROCOSM_LOCAL_MATERIALIZE_WORKERS=MARIA_TO_SET
settled() { if env | grep -q '=MARIA_TO_SET$'; then env | grep '=MARIA_TO_SET$'; echo "rulings not filled in"; return 1; fi; }
```

| | Setting | Variable and values | Measured | María, 16 December |
| --- | --- | --- | --- | --- |
| M1 | The build commit, and with it the feed and the district target set | No variable: the checkout. A commit at or after `main`'s `7b5d0f9f33`, from which R2 takes `--donor-snap-take-up`, that holds this runbook and its review script (microcosm#2164) and, by the time calibrate starts, the donor's lineage entry (section 4). It holds microcosm#2036, with which `state_cd` compiles 41,681 targets with the default families (26,489 before it). That PR scores the district rows with a recorded concept gap without training them, compiles ten more district measures, the AGI classes from $100,000 up, the returns with itemized deductions and 7,848 ACS district age bands, and takes each district's population row from the sum of its ACS 2024 age bands | The three target sets solved gave the same ESS within 2%. Training the district rows the rule allows took them from 29.8% to 91.2% within 10%. No solve has run on the 41,681 rows | microcosm#2036 merged on 16 December, as she expected. The commit is still to name |
| M2 | Families in the fit | `R2_FAMILIES`: `snap,medicaid,soi,age,aca` (the default) or `snap,medicaid,soi,age,aca,ssa`, which adds 51 SSI recipient counts and 51 payment totals. In `state_cd`, `age` brings the ACS district age bands with the state age groups. `R2_SSA_MULTIPLIER`: empty for none, or a number, and only with `ssa` in `R2_FAMILIES` | Not measurable on the 5 December files: they hold no `age`, `aca` or `ssa` row. Without `ssa` no row holds SSI in the fit (microcosm#1973). The County Files run `ssa` with no multiplier; the national build runs it at 4 | "The other defaults", read as the default families. `ssa` has no answer |
| M3 | The `census_population` multiplier | `R2_POPULATION_MULTIPLIER`: empty for none, or 4 | At 4, from a share of 0.8: no district population more than 5% from its row (33 before), ESS +4.7%, loss +6.8%, trained district tax rows within 10% from 94.2% to 92.7%, CTC amount rows from 96.0% to 86.5%. Both solves ran on district rows at their 2020 shares; none has run on the ACS 2024 rows of microcosm#2036 | None: leave it empty |
| M4 | The weight bound | `R2_BOUND_REFERENCE` and `R2_MAX_WEIGHT_RATIO`: `own` and `5` (the default: 5 times each row's own weight), or `district_mean` and `40` (40 times the district's mean weight) | At 40 times the district mean, with the 0.8 weights cut to the ceiling and no solve: ESS +10%, lowest district ESS over distinct households from 207 to 250, state rows within 10% down 0.2 points. At 20 times: ESS +47%, state rows down 2.6 points | The default: `own` and `5` |
| M5 | The loss cap | `R2_TARGET_LOSS_CAP`: `1.0` (the default). The 5 December county build ran at 10, through the county profile | Not compared on one surface | The default: `1.0` |
| M6 | Epochs | `R2_EPOCHS`: `800` (the default) or `1500` | At a share of 0.8, from epoch 400 to 800 the loss fell by 14.7%, the trained rows within 10% rose from 91.7% to 94.6% and ESS fell by 5.5% (237,263 to 224,234). Nothing is measured past 800. On 5 December the solve took 39 of calibrate's 48 minutes, at 800 epochs on 16,440 rows | She proposed `1500`. To confirm |
| M7 | The district hold-out | `R2_CD_HOLDOUT`: `0.1` (the default in `state_cd`) or `0` | The rows of held units end about 51% within 10%, against 94% for the rows that train. 4,133 more trained district rows moved ESS by 0.6% | "The other defaults", read as `0.1`. To confirm |
| M8 | The district ESS gate | `R2_ESS_FLOOR`: `15` (the default) or the floor she sets. `R2_ESS_RELATIVE_FLOOR`: `0.25` (the default, a share of the starting ESS) or `0`, which turns that check off. `R2_ESS_BLOCKING`: empty for a report-only gate (the default), `1` for a blocking one | At a share of 0.8 the lowest district ESS is 248 over rows and 207 over distinct households. 45 districts end under 0.25 of their starting ESS (6 at a share of 0.5), with a higher ESS than at 0.5 in all but 5 districts. One district's ESS moves by up to 9% between two runs of one solve | Open |
| M9 | How materialize's engine passes run | `MICROCOSM_LOCAL_MATERIALIZE_WORKERS`: `3`, `auto` (the formula: 11 workers on a 128 GiB machine with 12 or more cores) or `serial` | `serial` on 5 December: 8 h 19 min and 43.5 GiB. No run of this size has measured the worker pools | Open |
| M10 | Which build becomes current for `microcosm-us-2024-local` | No variable. The district build and the County Files package as builds of the same release, with the same dataset file name | | Open |

- Her words of 16 December: the share is 0.8, the other settings keep the
  tool's defaults, and she proposed 1,500 epochs. The defaults are an empty
  `R2_POPULATION_MULTIPLIER`, `own`, `5`, `1.0`, `800`, `0.1`, `15`, `0.25`
  and an empty `R2_ESS_BLOCKING`. With `1500` the solve runs batches of 400,
  400, 400 and 300 epochs.
- M8's floors read ESS over rows. The gate also reports the same floors over
  distinct source households, and that report never blocks. A blocking gate
  needs the same three values at finalize and at package, which the `r2`
  function of step 4 gives.
- M9: the pooled and the serial run write the same checkpoint, byte for
  byte apart from run metadata. The memory budget is 75% of memory, 96 GiB
  (`--memory-budget`). With `auto` the household chunks run in 11 workers,
  each stopped above 8.2 GiB; its chunk then runs once more, and a second
  stop ends materialize. With `3` they run in 3 workers, each stopped above
  30 GiB. The take-up runs plan 16 GiB a worker beside the materialize
  process: with `3` that is within the budget while the process holds
  48 GiB or less (its peak for the whole stage was 43.5 GiB on 5 December).
  The 8 GiB and 16 GiB a worker are planning figures, not measurements of
  this stage.
- The share is decided: 0.8. The location rule (`legacy`), the seeds (0)
  and `--hh-chunk 20000` are the 5 December build's.

## 4. Before calibrate: the donor's lineage review

Two data entries, both María's rulings, must be committed before R2's
calibrate starts. Calibrate fixes the commit that package accepts, so commit
them before calibrate, never while it runs:

- the reviewed-fill register, reviewed on the installed engine. Finalize
  refuses without it. It is in for policyengine-us 2.180.7 (microcosm#1985).
- the national donor's entry in `REVIEWED_DONOR_LINEAGES`
  (`tools/build_us_acs_local_release.py`). Calibrate refuses the staging
  without it, and finalize does again. R1 and materialize do not need it, so
  they can run while the review is done.

The review reads the national build's folder and prints the figures each of
the five inherited limitations is ruled on
([the limitations and their tests](us-county-files-final-build.md#the-donors-lineage-review)).
It rules on nothing:

```bash
uv run --no-sync python tools/review_us_national_donor_lineage.py \
  --release-dir "$DONOR_DIR" --h5 "$DONOR_H5" --feed "$FEED" \
  --out "$DONOR_REVIEW/donor_lineage_review.json"
```

- It checks the H5's SHA-256 against the manifests and the feed's against
  the checkout's pin, and exits 2 with `Refused:` on a mismatch. On the
  27 November national it took under a minute and 3 GB. `--h5` names the H5
  in the artifact root; without it the review looks for the H5 beside the
  manifests, where a published build keeps it.
- It prints, for each limitation, the figures its test names: the weighted
  SSI recipients aged 65 and over against SSA's count; the weighted tax
  units with a net `miscellaneous_income` loss against SOI's Table 1.4 loss
  returns; the weighted tax units with tips against SOI's Form W-2 Box 7
  returns, and the tips amount's fit; whether the build is a dense full-row
  donor; and Social Security among people aged 65 and over, build-wide, by
  support role and for the primary PUF copies, with the CPS reporters who
  hold no Social Security component.

The fifth limitation, the erasure of CPS-reported Social Security, has a
check of its own as well (microcosm#2111). Run it on the same H5:

```bash
uv run --no-sync python tools/check_us_donor_social_security.py "$DONOR_H5" \
  --label "$(basename "$NATIONAL_OUT")" \
  --out "$DONOR_REVIEW/donor_social_security_check.json"
```

- It exits 0 on a pass: no CPS reporter is erased in either support role,
  and each primary PUF copy's components cover its reported amount. On the
  27 November national it passed, in under a minute and 3 GB. It exits 1 on
  a failure or an inconclusive reading, and 2 when it refuses the file, as
  it does an H5 without valid support-role metadata.
  [The County Files runbook](us-county-files-final-build.md#the-donors-lineage-review)
  gives what a pass shows and what it does not.
- The build goes into `DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE` by hand, and
  only after a pass: the release reads that set and never runs the check.
  After a failure the limitation holds. An inconclusive reading or a refusal
  calls for other evidence.

Send María the lines both commands print and the two JSON files, and send
them to her only (section 2). With her rulings, the review command prints
the register entry ready to paste, says whether the build goes into
`DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE` once the check has passed, and
writes the rulings beside the figures:

```bash
uv run --no-sync python tools/review_us_national_donor_lineage.py \
  --release-dir "$DONOR_DIR" --h5 "$DONOR_H5" --feed "$FEED" \
  --holds miscellaneous_income_loss_side_donor_defect \
  --holds tips_return_count_carrier_deficit_inherited \
  --out "$DONOR_REVIEW/donor_lineage_rulings.json"
```

`--holds none` prints the entry of a build on which no limitation holds.
The reasons it drafts are María's to edit. Send her
`donor_lineage_rulings.json` too: the commit that adds the entry is written
from it.

## 5. Steps

### Step 1: R1, the staging (2 h 3 min on 5 December)

```bash
( set -o pipefail
  POPULACE_ACS_POOL_PEAK_LIMIT_BYTES=100000000000 \
  POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES=100000000000 \
  caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/build_us_acs_multispine_base.py \
    --base-h5 "$DONOR_H5" --donor-release-manifest "$DONOR_MANIFEST" \
    --out-h5 "$RUN/acs_multispine_staging.h5" \
    --summary "$RUN/acs_multispine_staging.summary.json" \
    --inputs-dir "$ACS_INPUTS" --puma-ladder "$LADDER" \
    --period 2024 --seed 0 --geography-seed 0 --acs-share 0.8 \
    --n-estimators 32 --max-targets-per-fit 8 --chunksize 100000 \
    --donor-channel auto --location-rule legacy \
    --hours-under15-policy us_hours_under15_zero_completion_v1 \
    2>&1 | tee "$RUN/logs/r1.log" )
```

- The share sets how the staging's household weight divides between the ACS
  rows and the donor's rows: 0.8 gives the ACS rows 80% of it. It changes no
  row count. R2 records the share without checking it, so step 2 checks it.
- R1 checks the donor in its first minutes: the manifest's digest, the
  benefit participation inputs, the SPM role, the immigration and income
  columns, the SPM units' SNAP receipt (`receives_snap`, microcosm#1712),
  the SSI disability and work columns, that every column the transfer reads
  carries signal, and the ESI employer premium. It then verifies the SIPP
  file, the tip extract, the CPS ORG wage file and the SCF extracts, and
  only then fetches the ACS archives. A refusal there means the donor or a
  donor file lacks something. Stop and send the log.
- The two limits raise R1's own memory checks from their default of 30 GB
  to 100 GB, as on 5 December: the estimate of the pooled frame, and the
  estimate of the staging write, which was 49.0 GB then. R1 now writes the
  file a row range at a time, so its estimate is lower; the summary records
  it (`staging_export_peak_estimate_bytes`). The write's check comes at the
  end of the run, so keep both limits.
- Never pass an `--allow-…` option, `--max-households` or
  `--source-manifest`, to R1 or R2: each is for diagnostic runs. Package
  refuses a staging built with `--max-households`; nothing refuses one
  built from other ACS archives with `--source-manifest`.
- R1 writes nothing until it ends and can't resume. Its output goes to the
  screen and to `$RUN/logs/r1.log`, and the parentheses with `pipefail` keep
  R1's own exit status, which `caffeinate` passes on. `/usr/bin/time -l`
  prints the wall time and the `maximum resident set size` when R1 ends, the
  figures of the 5 December times and peaks. Its `peak memory footprint`
  line is `uv`'s own, not the build's.
- The command prints a deprecation warning: the staging tool stays for this
  release chain until microcosm#578 retires it.

### Step 2: read the staging summary

```bash
( set -o pipefail
uv run --no-sync python -c '
import json, statistics, sys
s = json.load(open(sys.argv[1]))
def show(name, value):
    print(name + ": " + json.dumps(value, indent=1, sort_keys=True))
share = s["orchestration"]["acs_share"]
show("acs_share", share)
show("donor_release", s["base"]["donor_release"])
show("engine_versions", s["engine_versions"])
show("rows", s["rows"])
show("spine_weight", {k: v["household_weight_total"] for k, v in s["spine_totals"].items()})
gates = {k: v["passed"] for k, v in s.items() if isinstance(v, dict) and "passed" in v}
show("gates", gates)
for key in ("acs_local_tips", "acs_local_overtime", "acs_local_auto_loans", "acs_local_voluntary_filing"):
    block = s[key]
    show(key, {k: block.get(k) for k in ("columns", "column", "filled_units", "unfilled_acs_units", "outcome", "qualified_share")})
r = s["acs_local_start_receipts"]
show("start_receipts", {k: r.get(k) for k in ("status", "error", "household_rows", "person_rows", "tax_unit_rows", "persons_without_tax_unit", "tax_units_spanning_households")})
lines = (r.get("districts") or {}).get("lines") or []
for spine in sorted({line["spine"] for line in lines}):
    mine = [line for line in lines if line["spine"] == spine]
    for field in ("kish_ess_source_households", "district_weight_share"):
        values = sorted(line[field] for line in mine if line[field] is not None)
        if values:
            show(spine + " " + field + " by district", {"districts": len(values), "lowest": values[0], "median": statistics.median(values), "highest": values[-1]})
problems = []
if share != float(sys.argv[2]):
    problems.append("ACS share %s, expected %s" % (share, sys.argv[2]))
problems += ["gate failed: " + name for name, passed in gates.items() if not passed]
if r.get("status") != "recorded":
    problems.append("start receipts: %s" % r.get("error"))
sys.exit("; ".join(problems) if problems else 0)
' "$RUN/acs_multispine_staging.summary.json" 0.8 2>&1 | tee "$RUN/logs/staging_reading.log" )
```

The command exits 1 unless the summary records a share of 0.8, every gate
it records passed, and the start receipts were recorded. Read what it
prints before step 4; it is also in `$RUN/logs/staging_reading.log`:

- `acs_share` is 0.8, and `spine_weight` shows the ACS spine with four
  times the donor spine's weight.
- `donor_release` names the national build and its release. `null` means R1
  ran without `--donor-release-manifest` (the rehearsal of section 6).
- `engine_versions` is the engine the checkout locks. Materialize refuses a
  staging made on another.
- `gates` lists every gate the summary records, each `true`.
  `acs_local_snap_asset_predictors_gate` is the newest: R1 draws the ACS
  rows' bank, bond and stock assets again in a call that reads household
  SNAP receipt (microcosm#1712), and the summary's
  `acs_local_snap_asset_predictors` holds that call's receipt, with the
  liquid-asset shares it records without grading.
- `acs_local_tips`, `acs_local_overtime` and `acs_local_auto_loans` are the
  ACS rows' tip income, FLSA overtime premium and car-loan interest, drawn
  from the donor's own models (microcosm#1720). Each lists the cells it
  filled and kept (`columns`) and its outcome on the ACS rows: the weighted
  share with a positive amount and the weighted total. `donor_summary`
  holds the model's own shares beside the bands it expects (for tips, a
  positive share between 0.1% and 3% and a listed occupation share between
  2% and 15%; for car loans, a balance share between 10% and 60%). They are
  recorded, never graded: a share outside its band does not stop R1, so
  read them here. `acs_local_auto_loans.qualified_share` is the share of
  car-loan interest that qualifies for the deduction, set on the ACS rows'
  own design weights.
- `acs_local_voluntary_filing` is the ACS tax units'
  `would_file_taxes_voluntarily`, which the filer population of the SOI
  targets reads (microcosm#2098). `unfilled_acs_units` should be 0, and
  `outcome` gives the weighted share on the ACS rows beside the donor's.
- `start_receipts` is the staging's start by spine, state and district
  (microcosm#2022). `persons_without_tax_unit` and
  `tax_units_spanning_households` should be 0. The two lines for each spine
  give, across districts, the ESS over distinct source households of that
  spine's rows and its share of the district's weight. The ACS spine holds
  0.8 of the staging's weight, and its share of one district's weight
  differs by district.

### Step 3: the reviewed-fill check (52 s on 5 December)

```bash
uv run --no-sync python tools/check_us_acs_local_reviewed_fills.py \
  --staging-summary "$RUN/acs_multispine_staging.summary.json" \
  --out "$RUN/reviewed_fills_precheck.json"
```

- It must exit 0. A fill without a register entry (exit 2) needs a ruling
  and a commit before step 4. Stop and send the report.
- The County Files' AGI support check does not run: it grades county rows.

### Step 4: R2, the 2024 district release (11 h 28 min on 5 December, in county mode)

```bash
r2() {
  ( set -o pipefail
    caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/build_us_acs_local_release.py "$@" \
      --staging-h5 "$RUN/acs_multispine_staging.h5" \
      --staging-summary "$RUN/acs_multispine_staging.summary.json" \
      --checkpoint-dir "$RUN/checkpoints" --ladder "$LADDER" \
      --out-h5 "$RUN/populace_us_2024_acs_local.h5" \
      --families "$R2_FAMILIES" --geographies state,cd --soi-mode state_cd \
      --cd-holdout-fraction "$R2_CD_HOLDOUT" \
      --weight-bound-reference "$R2_BOUND_REFERENCE" --max-weight-ratio "$R2_MAX_WEIGHT_RATIO" \
      --target-loss-cap "$R2_TARGET_LOSS_CAP" --epochs "$R2_EPOCHS" \
      ${R2_POPULATION_MULTIPLIER:+--target-family-loss-multiplier} ${R2_POPULATION_MULTIPLIER:+census_population=$R2_POPULATION_MULTIPLIER} \
      ${R2_SSA_MULTIPLIER:+--target-family-loss-multiplier} ${R2_SSA_MULTIPLIER:+ssa=$R2_SSA_MULTIPLIER} \
      --district-ess-floor "$R2_ESS_FLOOR" --district-ess-relative-floor "$R2_ESS_RELATIVE_FLOOR" \
      ${R2_ESS_BLOCKING:+--district-ess-gate-blocking} \
      --hh-chunk 20000 --seed 0 \
      2>&1 | tee -a "$RUN/logs/r2_$2.log" )
}
clean() { test -z "$(git status --porcelain)" || { git status --porcelain; echo "dirty tree"; return 1; }; }
```

Materialize:

```bash
settled && clean && r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" --donor-snap-take-up "$DONOR_SNAP_TAKE_UP" --sample-fraction 1.0
```

Calibrate to package, once materialize has ended and the donor's lineage
entry is in the checkout (section 4):

```bash
settled && clean && r2 --stage calibrate \
  && r2 --stage qa \
  && r2 --stage finalize \
  && settled && clean && r2 --stage package --out "$RUN/release"
```

- `--geographies state,cd` with `--soi-mode state_cd` is the district
  surface. Do not add `county` to `--geographies`: the release tool then
  applies the county solver profile, a loss cap of 10 on every row.
- **Materialize** (8 h 19 min on 5 December, in one process). It refuses, in
  its first minutes, a feed whose bytes are not the pin's, a donor SNAP
  report without its `fill_propensity` record, and a staging made on another
  engine or without the staging stages R2 reads. It then assigns the ACS
  rows' SSI and Medicaid take-up after an engine pre-pass (3 h 17 min on
  5 December), and the ACS tax units' ACA take-up after one more (not
  measured yet). It assigns the ACS SPM units' SNAP take-up after two more,
  over the donor households and then the ACS households (microcosm#1712).
  The County Files runbook puts those two between about 16 minutes and about
  4.5 hours, and no full run has timed them. A failed SNAP take-up gate
  stops materialize there. Last, it runs the engine over every household
  chunk to build the target matrix (4 h 57 min on 5 December). The SSI and
  Medicaid pre-pass, the SNAP pre-passes and the last pass now run in worker
  processes (M9). It draws the district hold-out and fixes each row's role:
  a later stage cannot change M2 or M7.
- **Calibrate** (48 min on 5 December). It refuses a donor without its
  lineage entry before it solves. If the entry is not in the checkout yet,
  bring it in after materialize has ended and before calibrate starts
  (section 4); the `clean` check then holds. Calibrate reads the commit when
  it starts and refuses to write if the checkout has moved since. It writes
  `calibration_summary.json`, which step 5 reads.
- **qa** (2 h 14 min on 5 December) runs the engine over the calibrated
  file a chunk at a time, in one process. It records SSI recipients and
  payments in `spine_qa.json` (`ssa_ssi_comparison`): against SSA's national
  age bands, and against SSA's state figures when `ssa` is in the fit. It
  records and never refuses. The same pass feeds two SNAP reports that
  package ships with the release, `us_snap_caseload_composition_holdout.json`
  and `us_snap_state_fit.json` (microcosm#1712). Neither is graded.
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
- With the lineage entry in the checkout before materialize starts, the two
  commands can run unattended as one: join them with `&&`.
- Each stage's output goes to the screen and to `$RUN/logs/r2_<stage>.log`,
  which ends with `/usr/bin/time -l`'s wall time and `maximum resident set
  size`. That figure is the largest single process, so for a pooled
  materialize read the workers in `$RUN/checkpoints/materialize_rss.json`
  and `run_identity.json` too.
- `r2`, `clean` and `settled` are shell functions, so the block runs the
  same in bash and zsh.

### Step 5: read the district records

```bash
( set -o pipefail
uv run --no-sync python -c '
import json, sys
summary = json.load(open(sys.argv[1] + "/calibration_summary.json"))
def show(name, value):
    print(name + ": " + json.dumps(value, indent=1, sort_keys=True))
show("solve", {k: summary.get(k) for k in ("n_targets", "n_holdout_targets", "epochs", "initial_loss", "final_loss", "fraction_within_10pct", "effective_sample_size", "realized_max_weight_ratio", "total_wall_seconds", "peak_rss_gb")})
for label in ("design", "calibrated"):
    origin = summary["weight_origin"][label]
    show(label + " ESS", {k: origin.get(k) for k in ("rows", "effective_sample_size_rows", "distinct_households", "effective_sample_size_distinct_households", "weight_share_by_spine")})
    show(label + " district ESS", origin.get("district_effective_sample_size_summary"))
    show(label + " donor weight share by district", origin.get("donor_weight_share_by_district_distribution"))
fit = summary.get("fit_by_family_level_role") or {}
for cell in fit.get("cells", []):
    within = {label: cell[label]["fraction_within_10pct"] for label in ("design", "calibrated") if label in cell}
    print("fit: %s / %s / %s, %s rows, within 10%%: %s" % (cell["family"], cell["geography_level"], cell["role"], cell["rows"], json.dumps(within)))
held = summary.get("cd_holdout") or {}
show("district hold-out", {k: held.get(k) for k in ("n_targets", "calibrated", "design_weights", "pro_rata_baseline", "calibrated_beats_pro_rata_share")})
' "$RUN/checkpoints" 2>&1 | tee "$RUN/logs/district_reading.log" )
```

Run it once calibrate has ended, from a second Terminal with section 2's
exports; qa can be running. It prints to the screen and to
`$RUN/logs/district_reading.log`. Nothing in it stops the build:

- `solve` gives the rows that trained and the rows held out, the loss
  before and after, the share of trained rows within 10% and the ESS.
- `district ESS` gives, at the starting weights (`design`) and at the
  calibrated ones, the lowest, 10th percentile, median, 90th percentile and
  highest district ESS, over rows and over distinct source households, and
  how many districts are under 100, 150 and 200.
- Each `fit` line gives one family at one level in one role (trained, held
  out or scored only): its rows and the share within 10% at the starting
  and at the calibrated weights.
- `district hold-out` scores the held rows at the calibrated weights, at
  the starting weights and under a pro-rata split of each state row.
- After finalize, `gates.district_ess_collapse` in
  `$RUN/checkpoints/gate_summary.json` holds the gate's result at M8's
  floors, and the release's reviewed limitations state it
  (`district_effective_sample_size_gate`).

### Step 6: the publisher's preflight (minutes; publishes nothing)

```bash
uv run --no-sync microcosm-publish-release-build "$RUN/release/releases/microcosm-us-2024-local" \
  --repo-id policyengine/populace-us --artifact-root "$RUN/release" --preflight-only
```

- It must print a valid result. This runs the local-area release contract,
  which R2 does not run itself. Do not publish: publication, and which build
  of the release becomes current (M10), are María's calls with Max.
- Before the result it simulates 2,000 of the release's households in a
  throwaway environment that `uv` builds with the release's own packages
  from PyPI, so keep the network on.

### Solving again on the same materialize

M3 to M6 are calibrate's settings. To solve again with another value, copy
`$RUN/checkpoints/calibration_summary.json` and `$RUN/logs` aside, change
the variable, and run step 4's second command. That is about 3 hours on the
5 December times, with no new materialize. M8 is finalize's setting: run
that command from finalize on. M2 and M7 need a new materialize, and the
share needs a new R1.

### Packaging at a new commit

Package refuses a calibrated H5 that another commit wrote, so a package
refusal that only a new commit fixes (a register entry, as on 17 December)
is not met by running package again at that commit. Bring the commit into
the checkout and run the `uv sync` line from section 1 again. Keep
`$RUN/checkpoints` as it is, `weights_latest.npz` and
`calibration_summary.json` above all, and the shell's `R2_*` settings as
they were. Every stage appends to its log, so copy `$RUN/logs` aside first.
Then run calibrate with `--resume`, and qa, finalize and package after it:

```bash
settled && clean && r2 --stage calibrate --resume \
  && r2 --stage qa \
  && r2 --stage finalize \
  && settled && clean && r2 --stage package --out "$RUN/release"
```

- With the saved weights at `--epochs`, calibrate solves nothing. Its log
  shows `RESUME from 1500 epochs` (M6), then `calibration already complete
  at 1500 epochs`, and no `batch` line. It computes the evidence in
  `calibration_summary.json` again from the checkpoint and the saved
  weights, refuses if that differs, and writes the calibrated H5 again under
  the new commit. On 17 December the part of calibrate outside the solve
  took about 8 minutes, and the solve 1 h 43 min.
- The write changes the H5's bytes, and qa and finalize are bound to them,
  so both run again: 2 h 3 min and 2 min on 17 December.
- Without `--resume`, or without `weights_latest.npz`, calibrate deletes its
  outputs and solves again from the start, and its weights are no longer
  the ones step 5 read. If calibrate refuses the saved weights or the
  summary, stop and send the log. Do not delete the weights.

## 6. The rehearsal, before certification ends (files only)

This section is for a national that is built and not yet certified. The
national of 17 December is certified, so its build runs section 4 and
steps 1 to 6 as written, with no rehearsal.

Run steps 1 to 6 on the built but not yet certified national H5, without
`--donor-release-manifest`. Use production settings: R1 is deterministic, so
its staging and the checks' results are the final run's. Expected
differences from the final run:

- The staging records `donor_release: null`. So neither calibrate nor
  finalize asks for the donor's lineage entry, and finalize writes the
  Build O limitations.
- The preflight refuses `donor_release` null. Any other refusal is a
  finding.
- Materialize needs the national's `us_snap_state_take_up.json`, which
  certification writes. Until that file is in the national build's folder,
  the rehearsal ends after step 3.

The PUF-derived donor stays on the build laptop until it is published, so
the rehearsal runs there. Never publish a rehearsal's release.

## 7. What runs for the first time

No R1 or R2 of this size has run since 5 December. Since then:

- R1 draws the ACS rows' tips, overtime premium and car-loan interest
  (microcosm#1720), their voluntary filing (microcosm#1754), the tax
  families of the shared transfer on every donor row (microcosm#2022), the
  ACS transfer's fix of microcosm#2038, the SPM units of adult nonrelatives
  (microcosm#2122) and the liquid assets again with household SNAP receipt
  (microcosm#1712), and writes the staging H5 in row ranges.
- R2 runs on policyengine-us 2.180.7 (2.145.3 on 5 December), draws the ACA
  take-up and the SNAP take-up (microcosm#1712), and compiles the `age` and
  `aca` rows, the `ssa` rows when M2 has them, and the filer population of
  the SOI rows (microcosm#2098).
- The district target set is microcosm#2036's: 41,681 compiled targets with
  the default families, the 7,848 ACS district age bands among them, and
  each district's population row summed from those bands. No solve has run
  on it.
- Materialize's engine passes run in worker processes.
- qa writes its two SNAP reports.
- The 5 December build ran in county mode: it compiled county rows and no
  district SOI row, and its times are that mode's.

So the 5 December times are a guide, not a forecast.

## 8. What to send, and when to stop

Send the logs and JSON records after step 3, after step 5, and after step 6
or any stop, never the H5s. The command collects every JSON under `$RUN`.
The donor review's JSON files are in `$DONOR_REVIEW` and go to María only
(section 4):

```bash
( cd "$RUN" && out="$HOME/district-build-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" && find . -type f \( -name '*.json' -o -name '*.log' -o -name '*.csv' \) -not -name '*.h5' -print0 | tar -czf "$out" --null -T - && echo "$out" )
```

Stop, keep every file, and send it when:

- R1 refuses the donor or a donor file;
- step 2 or step 3 exits other than 0;
- a stage refuses;
- the preflight is invalid (other than the rehearsal's `donor_release`
  refusal).
