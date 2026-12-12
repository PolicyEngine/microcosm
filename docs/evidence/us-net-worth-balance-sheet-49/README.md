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
| `sipp_balance_sheet.json` | `sipp_balance_sheet.py` | The SIPP 2023 December household balance sheet: its identities, and non-liquid wealth by liquid level against the SCF | 2026-12-10; commit not recorded |
| `loader_check.json` | `loader_check.py` | The production SCF loader on the pinned extract: identity gaps, sentinels, shares | 2026-12-09; commit not recorded; no forest |
| `scf_identities_output.txt` | `scf_identities.py` | The SCF summary extract's balance-sheet identities and column signs | 2026-12-09; commit not recorded |
| `fill_consumers.json` | `fill_consumers.py` | The means-tested consumers each new input reaches in the engine | `3d42652784`, 2026-12-11 |
| `eaedc_subgraph.json` | `eaedc_subgraph.py` | The dependency subgraph from `household_other_real_estate_equity` to each register program | `3d42652784`, 2026-12-11 |
| `equity_readers.json` | `equity_readers.py` | The engine files that read each of the three equity inputs | 2026-12-11; engine source only |
| `property_value_consumers.json` | `property_value_consumers.py` | The engine files that read `assessed_property_value` or `primary_residence_value` | 2026-12-11; engine source only |
| `engine_readers.json` | `engine_readers.py` | The engine files that name each balance-sheet input and `net_worth` | 2026-12-12; engine source only |
| `z1_b101_20260319.json` | none | Federal Reserve Z.1 table B.101, release of 2026-03-19: the lines the note uses | read 2026-12-10 |
| `fred_BOGZ1FL192090005Q.json` | none | FRED series BOGZ1FL192090005Q | read 2026-12-10 |

The replays, control, donor hash, child-count check and holdout also ran at `c011da123c`, before main's #1835 merged. Every value matched; only timings differed. The two engine walks ran at `3d42652784`; the later commits change neither the engine pin nor the walked inputs.

## Rerunning

The scripts are as they ran, apart from fixes for the repo's `ruff check`: import order, unused imports, one statement per line. Their syntax trees otherwise match the scripts that ran. `scf_identities.py` ran as `scf_identities2.py`. `scf_load.py` is a helper that four of them import, and Python finds it beside them. The scripts read local paths: the release and the SIPP file from a Hugging Face cache, and the SCF extract from microcosm's cache keyed by its sha256. Point those at your own copies. Use the repo's virtual environment, at the commit in the table. The runs used these commands, where `S` is this folder's `scripts/` and `R` is `receipts/`:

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
python $S/sipp_balance_sheet.py $R/sipp_balance_sheet.json
python $S/release_liquid_vs_nw.py <release h5> $R/release_liquid_vs_nw.json
# From scripts/
python release_replay.py $R/release_replay.json 0 1
python release_scf_leaves.py $R/release_scf_leaves.json --chain 0 1
python release_control.py $R/release_control.json 0 1 2 3 4
```
