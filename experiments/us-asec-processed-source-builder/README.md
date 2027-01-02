# Processed ASEC builder: differential receipts

These receipts cover `microcosm.build.us_runtime.asec_processed_source` and
`tools/build_us_asec_processed_source.py`, Microcosm's builder for the
processed CPS ASEC inputs (`census_cps_YYYY.h5`). The builder replaces the
archived US data package's `CensusCPS` loader, at a revision that reproduces
the pinned 2024 file (`40314a75`, #824) plus the income-year 2025 patch
(`9f177ddd`). No one recorded which revision wrote that file;
`experiments/us-asec-2025-source` shows that `40314a75` and `cabe62d2` both
reproduce it. `docs/us-asec-source-pins.md` describes the builder; this folder
shows that it reproduces the pinned files.

The real-data runs do not run in CI. The rebuilds need the full Census
archives and the pinned processed files, which CI does not download, and the
tax-unit differential needs the archived construction's own environment. CI
runs `test_us_asec_processed_source.py` on synthetic archives, including the
golden cases generated here, and on synthetic data it tests the scripts'
receipt guards, `characterize_older_pins.store_structure` and
`count_family_keys.count_family_keys`.

## Inputs

Each input was hashed before use and matched its pin.

| Input | SHA-256 | Pin |
|---|---|---|
| `asecpub23csv.zip` (income 2022) | `d2e00025…` | `ASEC_EDUCATION_ASSISTANCE_ARCHIVES[2022]` |
| `asecpub24csv.zip` (income 2023) | `cdb39cda…` | `[2023]` |
| `asecpub25csv.zip` (income 2024) | `318845a2…` | `[2024]` |
| `asecpub26csv.zip` (income 2025) | `fe819d0d…` | `[2025]` |
| `census_cps_2022.h5` | `7ccca976…` | `ASEC_SOURCE_ARTIFACTS[2022]` |
| `census_cps_2023.h5` | `cb578173…` | `[2023]` |
| `census_cps_2024.h5` | `ec36604c…` | `[2024]` |
| `census_cps_2025.h5` | `4c5a3218…` | `[2025]` |

## Rebuilds against the pins

`receipts/build_YYYY.json` came from `tools/build_us_asec_processed_source.py --compare-to-pinned`, run on 2026-12-23 and 2026-12-24 at commit `0d8ccb355` with a clean tree (`environment.microcosm_commit`, `environment.microcosm_tree_dirty`). Each receipt records the SHA-256 of the builder module and the tool (`environment.builder_sha256`). The pull request's later commits change only receipts, documentation and `scripts/compare_builder_revisions.py`. `receipts/characterize_YYYY.json` and `receipts/family_keys.json` came from the same runs.

The runs used pandas 3.0.3, PyTables 3.11.1, NumPy 2.4.6 and microunit 0.1.0 on Python 3.13.9. They ran engine-free, with policyengine-us blocked from import as in the engine-free CI group. Peak memory was at most 2.1 GB per build, and each build took between 26 and 33 seconds (`elapsed_seconds`).

HDF5 files are not byte-deterministic, so a rebuilt file's SHA-256 (`output.sha256`) changes from run to run and identifies only that run's file. The comparison judges the tables.

| Income year | Pinned file | Result |
|---|---|---|
| 2024 | `ec36604c…` | All five tables equal |
| 2025 | `4c5a3218…` | All five tables equal |
| 2022 | `7ccca976…` | `family`, `household` and `spm_unit` equal; `person` and `tax_unit` differ by design (below) |
| 2023 | `cb578173…` | `family`, `household` and `spm_unit` equal; `person` and `tax_unit` differ by design (below) |

"Equal" means two checks pass:
- the tables are equal as pandas frames (`assert_frame_equal(check_exact=True)`);
- they are equal column by column in HDF5 storage: dataset class, atom (an enumeration's members and its default to the bit included), filters, chunk shape, byte order, user attributes, block variety, bit-identical values, axes and frame attributes, with block labels that label the columns exactly once, no repeated label, no node or named datatype outside the frames, and the same attributes on the root and any group outside the frames. A store holding an attribute PyTables cannot read, or a user attribute with no value other than fixed-length text, is refused.

Only pandas' grouping of same-dtype columns into blocks differs, for `household` and `spm_unit`. pandas 3 orders the blocks differently from pandas 2.3, and readers place columns by label.

Each receipt also records the tax-unit input audit. In every year it finds:
- none of the refused structures;
- each household in contiguous rows, with exactly one reference person;
- among married spouse-present people, no one-sided spouse pointer and no
  pointer to an absent line (the audit does not count other people's
  pointers, which form no pair);
- every construction column present once, with a supported dtype, and no
  repeated or missing index label.

### The 2022 and 2023 pins

These pins predate loader commit `40314a75`. They were written with an older person column list and with Census's own tax units. `receipts/characterize_YYYY.json` (from `scripts/characterize_older_pins.py`) confirms the difference is confined to that:

- Every person column the pin carries is equal as pandas compares columns (`Series.equals`, which does not tell `0.0` from `-0.0`), in the same order, except `TAX_ID`.
- The two stores' structure differs only where the design changes it (`store_structure`): the same keys, no node or named datatype outside the frames, the same attributes above the frames, and in `person` and `tax_unit` the same frame attributes, block labels that label the columns exactly once, frames pandas reads, every shared column but `TAX_ID` stored alike, and the person index stored alike. Not compared: `TAX_ID`'s storage, the person column-label dataset (it gains the added columns), and the `tax_unit` column labels and index (it loses ten columns, and its rows differ); the rebuilt `tax_unit` holds only `TAX_ID`.
- The rebuild's `CENSUS_TAX_ID` equals the pin's `TAX_ID`.
- The rebuild adds the columns the older list lacked: 25 for 2022, 24 for 2023.
- The pin's `tax_unit` table is `person[TAX_UNIT_COLUMNS].groupby(TAX_ID).sum()` with the `TAX_ID` index copied into a column, the pre-#824 loader's rule.
- The rebuild holds exactly the five tables, and its person columns are exactly the builder's.
- The rebuild's own tax units are sound. Re-running the construction on its person table reproduces its `TAX_ID`, its `tax_unit` table equals that reconstruction, and each unit lies in one household.

The constructed units differ from Census's for 9,717 people in 2022 and 9,534 in 2023. The rebuild has 75,797 units in 2022 and 75,608 in 2023, against Census's 77,656 and 77,426.

The pins stay the build inputs. A rebuild of either year is a newer-schema file, not a replacement.

## Family keys

`receipts/family_keys.json` comes from `scripts/count_family_keys.py`. It verifies each archive against its pin and counts how the loader's key, `FH_SEQ * 10 + FFPOS`, meets the (household, family) pairs. It records counts, the key columns' dtypes (`int64` in every file) and whether the builder's guard accepts the file. It accepts all four, and the key drops no family row with a person.

| Income year | Largest `FFPOS` | Pairs sharing a key | Family rows the key keeps without a person | Person pairs with no family row | Family rows with no person |
|---|---|---|---|---|---|
| 2022 | 8 | 0 | 0 | 0 | 2,082 |
| 2023 | 8 | 0 | 0 | 0 | 2,000 |
| 2024 | 10 | 0 | 0 | 0 | 2,050 |
| 2025 | 11 | 2, sharing one key; both have persons | 0 | 0 | 1,871 |

So the builder's family-key check refuses none of these four years, and in each of them the key keeps exactly the family rows whose pair has a person. Their number (`family_rows_with_a_person`) equals the `family` rows in each `receipts/build_YYYY.json`. The key matches none of the family rows with no person, so the loader dropped them, and so does the builder.

## Tax units against the archived construction

`receipts/tax_unit_differential.json`, from `scripts/differential_tax_units.py`
(seed 20260928). It generates 20,000 synthetic households (65,556 people) with
`scripts/household_cases.py`. The generator stresses the construction with:
- one-sided and dangling spouse pointers;
- pointers to absent lines;
- invalid relationship codes (0, 6, 99);
- incomes on both sides of each year's dependent income limit;
- disability, enrollment and school codes 0-2.

Every household gets unique line numbers and contiguous rows, as Census
files do.

The receipt records the archived checkout, not the builder's commit. It was made
on 2026-10-11 with the builder as of `b46a644b4`, and committed in `166f9d0cb`.
It wasn't regenerated with the others, because its archived side needs the
PolicyEngine-US 1.729.0 wheel, which is no longer on PyPI. Instead,
`receipts/builder_revisions.json`, from `scripts/compare_builder_revisions.py`,
compares the builder at `b46a644b4` with the current one on the same 20,000
households. Every person gets the same `TAX_ID` and role from both, in all four
years, so the agreement below holds for the current builder.

The differential assigns tax units twice for each income year 2022-2025:
- **Archived.** The loader's `tax_unit_construction.py` at `9f177ddd` (equal to
  `40314a75`), under pandas 2.3.3. Its rule helpers are
  `policyengine_us.tools.tax_unit_construction` from the PolicyEngine-US
  1.729.0 wheel. The receipt records the SHA-256 of that module and of its
  exemption-amount parameter.
- **Builder.** `construct_asec_tax_units` (microunit 0.1.0), under pandas 3.0.3.

`TAX_ID` and role agree person by person in all four years. The households
whose units change between consecutive years, where only the income limit
changes, are 14, 17 and 13. So the cases reach the qualifying-relative income
test.

Two probes break the construction's preconditions: a spouse chain, and a
disabled adult naming their own line as parent. The archived construction
raises `StopIteration` on both; the builder refuses both with a `ValueError`
naming the household.

The golden cases in
`packages/microcosm-build/tests/fixtures/us_asec_tax_unit_golden_cases.csv`
are 400 of these households, with the archived construction's `TAX_ID` and
role computed on that subset:
- every household whose units change between years;
- for each kind of tolerated spouse-pointer anomaly, the 20 lowest-numbered
  households that have it (all of them if fewer);
- the lowest-numbered households, to make up the 400.

The filler households carry anomalies too, so the fixture holds more than 20
of some kinds.

## Reproduce

```bash
# characterize_older_pins.py, count_family_keys.py and
# compare_builder_revisions.py refuse an existing receipt; the tool and the
# differential overwrite theirs.
# Rebuild and compare one year (the tool hashes the archive and the pin first).
uv run python tools/build_us_asec_processed_source.py --income-year 2024 \
    --archive <dir>/asecpub25csv.zip --output /tmp/census_cps_2024.h5 \
    --compare-to-pinned --receipt /tmp/build_2024.json

# Explain an older pin. First rebuild 2022 as above, from asecpub23csv.zip to
# /tmp/census_cps_2022.h5; that comparison exits 1, since person and tax_unit
# differ by design.
uv run python experiments/us-asec-processed-source-builder/scripts/characterize_older_pins.py \
    --year 2022 --rebuilt /tmp/census_cps_2022.h5 --pinned <pinned census_cps_2022.h5> \
    --receipt /tmp/characterize_2022.json

# Count how the loader's family key meets each year's files (counts only).
uv run python experiments/us-asec-processed-source-builder/scripts/count_family_keys.py \
    --archive-dir <dir> --receipt /tmp/family_keys.json

# Compare the builder with the revision the differential used.
uv run python experiments/us-asec-processed-source-builder/scripts/compare_builder_revisions.py \
    --receipt /tmp/builder_revisions.json

# Tax-unit differential and golden cases.
uv run python experiments/us-asec-processed-source-builder/scripts/differential_tax_units.py \
    --archived-python <checkout>/.venv/bin/python --archived-root <checkout at 9f177ddd> \
    --archived-policyengine-us <unpacked policyengine-us 1.729.0 wheel> \
    --receipt experiments/us-asec-processed-source-builder/receipts/tax_unit_differential.json \
    --fixture packages/microcosm-build/tests/fixtures/us_asec_tax_unit_golden_cases.csv
```

The archived side needs only pandas 2.3.3, NumPy and PyYAML in its
interpreter. The runner loads the two construction modules, and the
PolicyEngine-US helper module, without running either package's `__init__`.
