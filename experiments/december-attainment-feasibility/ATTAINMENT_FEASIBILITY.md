# State education targets on the December 16, 2026 US national file

**Status: not answered. The feasibility check has not run.** The session that
prepared this page could not download the national file, its calibration file or
manifests, or the Census CPS ASEC files. Its network settings refuse
`huggingface.co` and `www2.census.gov` (HTTP 403 from the session's proxy). So this
page does not say which cells can't be reached, how much merging classes helps
under the weight limit, or whether the education join passes on this file.

| | |
|---|---|
| Date | 2026-12-23 |
| File asked about | `populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z` |
| File sha256 (as given; **not checked**, file not downloaded) | `e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864` |
| Code commit read | `36d85b031e01b474348bd121de3048b219fbf05a` |

## What was and wasn't done

| Step | Result |
|---|---|
| 1. Join and its check on the December file | Not run |
| 2. The 357 cells at starting and final weights | Not run |
| 3. Reach of each cell, and the joint problems | Not run. The solver's limits were read from the code (below) |
| 4. The same for 255 cells | Not run |
| 5. State shares at the final weights | Not run for December. Tables for an older release are below |

## What the code says

These come from reading the code at the commit above. Nothing was executed.

- **The weight limit is 5 by default.** `--max-weight-ratio` defaults to 5.0 in
  `tools/build_us_fiscal_refresh_release.py`. It is a hard limit for each household:
  final weight at most 5 times `initial_household_weight` in the calibration file.
  *Inferred:* the December build used the default. Its manifest, which would
  confirm that, could not be read.
- **The total weight is also fixed.** The build calibrates with `mass="conserve"`, so
  the household weights must sum to their starting total. A joint feasibility test
  needs that constraint as well as the limit of 5.
- **There is no lower limit** in the solve beyond weights staying above zero.
- **State population by age is in the calibration's inputs.** The feed scope at that
  commit holds the 51 Census PEP state age-group record sets.
- **The December commit's feed has no S1501 rows.** They joined the feed later, in
  #2252. The completeness check accepts zero attainment cells when the feed carries
  no S1501 rows. *Inferred:* a build at that commit with
  `--cps-educational-attainment` would add the column, bind none of the 357 targets
  and not stop. A build that is meant to use them needs the feed from #2252 or later.
- **The join refuses; it does not drop people.** One person without a `PERIDNUM`, with
  a key missing from the Census file, or with a different household, line number or
  age stops the stage. So a completed join means that everyone matched. The code
  pins Census files for income years 2022 to 2025.

## Older evidence: the September 15 release

**This is a different file and does not answer the question.** The repository already
holds a receipt for `populace-us-2024-spm-20260915` (57,240 households; the December
file has 345,942), at that release's final weights. The two CSV tables here regroup it.

| At the September final weights | Seven classes (357 cells) | Five classes (255 cells) |
|---|---:|---:|
| Average share gap | 2.29 pp | 2.33 pp |
| Largest share gap | 10.84 pp (MS, high school) | 10.84 pp (MS, high school) |
| Weighted total as a ratio to target, lowest to highest | 0.247 to 1.833 | 0.332 to 1.406 |
| Cells more than 25% from target | 111 | 34 |
| Cells more than 50% from target | 31 | 1 |
| Cells with under 30 records | 13 | 1 |
| Fewest records | 4 (VT, below 9th grade) | 25 (VT, below a diploma) |

- Merging classes there removed most of the large misses in level and most of the thin
  cells. It did not shrink the average or largest gap in shares.
- That receipt also reweighted each state to its seven cells alone, with no weight
  limit. In 18 states, the largest household adjustment passed 5 times the
  September final weight, up to 131 times in Louisiana. That does not show those
  states are infeasible at 5: the method picks one solution and does not look for one
  under the limit. It also measures from final weights, not starting weights.

*Inferred, from September only:* the likeliest trouble in a real release is the
below-9th-grade cells in states with few records, and some college against
associate's, where the CPS and the ACS classify people differently. December may
differ, because it has six times as many households and other weights.

## What a completed check will still leave out

A joint test of the attainment cells, even with state population by age, leaves out
the thousands of other targets the release fits with the same weights. Infeasible
there means infeasible in a release. Feasible there does not mean that a release
reaches the targets.

## To finish

Rerun where `huggingface.co` (with its file-download hosts) and `www2.census.gov` are
reachable. The national file is 2.6 GB.

## Files

- `september_7_class_cells.csv` and `september_5_class_cells.csv`: state totals, record
  counts and shares for the **September** release. Household counts are blank for
  merged classes, because one household can hold both. The receipt has no starting
  weights and no effective sample size for each cell.
- `september_receipt_tables.py`: builds both from
  `experiments/receipts/297-cps-educational-attainment-s1501.json`.
