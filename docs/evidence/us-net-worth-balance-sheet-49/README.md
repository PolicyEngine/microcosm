# US net-worth balance sheet (#49): evidence

The receipts and scripts that the PR note for #49 cites. Each receipt is a script's output as written. The note labels each number it takes from them **Observed**, **Arithmetic** or **Inferred**.

## Inputs

- **Release.** `populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9`, published 2026-11-15 (`receipts/release_publish_date.json`). The file is `releases/microcosm-us-2024-national/populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9/microcosm_us_2024.h5` in the Hugging Face dataset `policyengine/populace-us` at commit `f188b6a5f9277ee2cec8ce06043f9315cc9e4502`: 2,509,287,855 bytes, sha256 `2d9c8586c45c32e5ca27357317f4de93b526cc51dd28b15b71ed43e47e142e79` (`receipts/release_file.json`).
- **SCF.** The 2022 summary extract `rscfp2022.dta`, sha256 `ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a`, as `source_stages.json` pins it. The loaded donor table hashes `6bfe34e1…` (`receipts/donor_hash.json`).
- **Engine.** policyengine-us 2.180.7, as `packages/microcosm-build/src/microcosm/build/us/engine_abi.lock.json` pins it.
- **Fit libraries.** scikit-learn 1.9.1 and quantile-forest 1.5.0, from `uv.lock`.

## Receipts

Dates are UTC. "Commit not recorded" marks an early run whose output does not name the commit.

| Receipt | Script | What it measures | Run |
|---|---|---|---|
| `release_replay.json` | `release_replay.py` | The balance-sheet draw on the release, with the release's own liquid leaves, at two seeds | `75faea6aa8`, 2026-12-12 |
| `release_scf_leaves.json` | `release_scf_leaves.py` | The same draw with freshly drawn SCF liquid leaves | `75faea6aa8`, 2026-12-12 |
| `release_control.json` | `release_control.py` | Today's direct net-worth draw on the eight shared predictors, redrawn at five seeds | `75faea6aa8`, 2026-12-12 |
| `donor_hash.json` | `donor_hash.py` | The SCF donor table's digest as this branch's loader builds it | `75faea6aa8`, 2026-12-12 |
| `shared_children_release.json` | `shared_children_release.py` | Whether the shared child count matches the carried one on the release | `75faea6aa8`, 2026-12-12 |
| `holdout/split_{0,1,2}.json` | `holdout_joint_vs_direct.py` | The family-split SCF holdout: the chained draw against the direct draw, three splits | `75faea6aa8`, 2026-12-12 |
| `holdout/table.md` | `holdout_table.py` | The note's holdout table, from the three split files | from the splits |
| `release_liquid_vs_nw.json` | `release_liquid_vs_nw.py` | The weighted share of households whose liquid assets exceed net worth, in the release and in the SCF | 2026-12-09; commit not recorded |
| `release_publish_date.json` | none | The release's publishing commit and date, from the Hugging Face tree API | read 2026-12-12 |
| `release_file.json` | none | The release file's size and sha256 at that commit, from the same API | read 2026-12-12 |
| `sipp_balance_sheet.json` | `sipp_balance_sheet.py` | The SIPP 2023 December household balance sheet: its identities, and non-liquid wealth by liquid level against the SCF, binned on the household recodes and on the reference person's own holdings (survey measures, not the QRF draw) | `28f2170172`, 2026-12-12; reran (see Errata) |
| `loader_check.json` | `loader_check.py` | The production SCF loader on the pinned extract: identity gaps, sentinels, shares | 2026-12-09; commit not recorded; no forest |
| `scf_identities_output.txt` | `scf_identities.py` | The SCF summary extract's balance-sheet identities and column signs | 2026-12-09; commit not recorded |
| `fill_consumers.json` | `fill_consumers.py` | The means-tested consumers each new input reaches in the engine | `3d42652784`, 2026-12-11 |
| `eaedc_subgraph.json` | `eaedc_subgraph.py` | The dependency subgraph from `household_other_real_estate_equity` to each register program | `3d42652784`, 2026-12-11 |
| `equity_readers.json` | `equity_readers.py` | The engine files that read each of the three equity inputs | 2026-12-11; engine source only |
| `property_value_consumers.json` | `property_value_consumers.py` | The engine files that read `assessed_property_value` or `primary_residence_value` | 2026-12-11; engine source only |
| `engine_readers.json` | `engine_readers.py` | The engine files that name each balance-sheet input and `net_worth` | 2026-12-12; engine source only |
| `z1_b101_20260319.json` | none | Federal Reserve Z.1 table B.101, release of 2026-03-19: the lines the note uses | read 2026-12-10 |
| `fred_BOGZ1FL192090005Q.json` | none | FRED series BOGZ1FL192090005Q | read 2026-12-10 |

The replays, control, donor hash, child-count check and holdout also ran at `c011da123c`, before main's #1835 merged. Every recorded measurement matched; only timings and the donor receipt's `head` (the commit it ran at) differed. The receipts hold summary statistics, so this is equality of measurements, not a row-by-row comparison of the draws. The two engine walks ran at `3d42652784`; the later commits change neither the engine pin nor the walked inputs.

## Rerunning

The scripts are as they ran, apart from fixes for the repo's `ruff check`: import order, unused imports, one statement per line. Their syntax trees otherwise match the scripts that ran, apart from `sipp_balance_sheet.py`'s input path (see Errata); comments added since leave the trees unchanged. `scf_identities.py` ran as `scf_identities2.py`. `scf_load.py` is a helper that four of them import; Python finds it beside them unless the author's local scripts folder, which they put first on `sys.path`, exists. The scripts read local paths: the release and the SIPP file from a Hugging Face cache, and the SCF extract from microcosm's cache keyed by its sha256. Point those at your own copies. The run commits predate this folder (`75faea6aa8`, `c011da123c` and `3d42652784` do not contain it). Copy `scripts/` outside the checkout first, or check the run commit out in a separate worktree, set `S` to the copy, and run from that commit's repository root in its virtual environment. `donor_hash.py` records the checked-out commit in `head`, so a rerun anywhere else changes that field. The SIPP rerun ran this folder's `sipp_balance_sheet.py` from outside the checkout at `28f2170172`, whose own copy of that script is the earlier one; use the copy here. The runs used these commands, where `S` is this folder's `scripts/` and `R` is `receipts/`:

```bash
# From the repository root
python $S/donor_hash.py $R/donor_hash.json
python $S/shared_children_release.py $R/shared_children_release.json
HOLDOUT_LEAN=1 python $S/holdout_joint_vs_direct.py $R/holdout 0 1 2
python $S/holdout_table.py $R/holdout > $R/holdout/table.md
python $S/loader_check.py > $R/loader_check.json
python $S/scf_identities.py > $R/scf_identities_output.txt
python $S/fill_consumers.py > $R/fill_consumers.json
python $S/eaedc_subgraph.py $R/eaedc_subgraph.json
python -I $S/engine_readers.py $R/engine_readers.json
python $S/equity_readers.py $R/equity_readers.json
python $S/property_value_consumers.py $R/property_value_consumers.json
SIPP_PU2023_CSV=<path to pu2023.csv> python $S/sipp_balance_sheet.py $R/sipp_balance_sheet.json
python $S/release_liquid_vs_nw.py <release h5> $R/release_liquid_vs_nw.json
# From scripts/
python release_replay.py $R/release_replay.json 0 1
python release_scf_leaves.py $R/release_scf_leaves.json --chain 0 1
python release_control.py $R/release_control.json 0 1 2 3 4
```

## Errata

- `release_control.py`'s docstring calls the gap between the control and the release's own draw the weight-selection effect. The control also differs from that draw in the child count, two public-pension inputs the release file lacks (read as 0) and the code and libraries it ran with; the note's Measurements section says what the replay can separate.
- `scf_identities_output.txt` line 11 says to divide by 5. Do not: the extract's `wgt` already sums to 131.3M families over all five implicates (the file's last line), so the totals it prints are population totals ($139.1T net worth).
- `sipp_balance_sheet.py` first ran on 2026-12-10 with its three `*_eq_person_sum` checks and its medical-debt check reading the reference person's own fields instead of the household sums it joins, and with the SIPP side of its bins labelled production leaves. The receipt here is the corrected script's rerun at `28f2170172` on 2026-12-12. The four corrected checks change: the bank, stock-and-fund and bond recodes miss their members' sums by over $1 for 0.56%, 0.07% and 0.03% of households, where the first run's comparison with one person's figure gave 55%, 13% and 4%, and unsecured debt plus medical debt misses for 0.13% instead of 5.1%. The bins' definition string changes too. It adds `households_checked`, the medical-debt check on the reference person's own figure (5.1%), and non-liquid wealth by the reference person's own liquid holdings; every other value is unchanged.
- `sipp_balance_sheet.py` ran with the cached file's absolute path written into the script. That path names the retired data package's Hugging Face repository, which the repo's live-tree check forbids, so the copy here reads the same path from `SIPP_PU2023_CSV`. Nothing else in the script changed.

- `sipp_balance_sheet.json`'s key `other_re_incl_rental (SIPP RENT+RE | SCF oresre+nnresre gross)` mislabels its SCF side. `nnresre` is nonresidential real-estate equity, net of its debt: it is signed, and the extract's debt identity has no nonresidential term (`scf_identities_output.txt`). So the key's 0.70 sets SIPP's gross values ($8.74T) against gross other residential value plus net nonresidential equity ($12.44T). With equity on both sides, SIPP `THEQ_RENT + THEQ_RE` ($6.79T) against `oresre − resdbt + nnresre` ($11.04T, `resdbt` from `scf_identities_output.txt`), the ratio is 0.61 (**Arithmetic**). The note cites 0.61.
- `release_replay.json`'s `weighted_nonzero_share.home_equity_households` is the weighted share of households with a nonzero drawn residence value (`scf_primary_residence_value != 0`), not with nonzero home equity: an owner whose drawn value equals its debt counts. The note does not use it; its 65.25% is `owner_share`. Equity is in `record_nonzero_share.home_equity` (person records, householders only): 0.264213 and 0.264204 of the 907,863 person records, that is 239,869 and 239,861 householders in seeds 0 and 1, hold nonzero equity, so 362 and 370 of the 240,231 owner households (`tenure_type_counts`) hold none (**Arithmetic**). The receipt does not record how many of those draw a value equal to their debt.
- `sipp_balance_sheet.json`'s `nonliquid_by_reference_person_liquid_bin.definition` drops a pair of parentheses. Non-liquid wealth there is household net worth − (`THVAL_BANK` + `THVAL_STMF` + `THVAL_BOND`), as the script computes it (`nw - s_liq`) and as the household-binned definition writes it.
