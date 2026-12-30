# US base build: pinned CPS ASEC inputs

The base stage of `tools/build_us_puf_support_base.py` reads processed CPS
ASEC files, one per income year, through `--asec-h5 YEAR=PATH`. Four income
years are pinned: 2022, 2023, 2024 and 2025. A new build pools the newest three
(the default pool). Until 18 September 2026 the 2022-2024 files existed in one
untracked directory on one build machine, and the build recorded their digests
without comparing them to anything.

Files are named by income year. The survey year is the income year plus one:
`census_cps_2025.h5` is the ASEC 2026 (`asecpub26csv.zip`).

## Where the files live

The files are in the public Hugging Face dataset repository
[`policyengine/microcosm-us-sources`](https://huggingface.co/datasets/policyengine/microcosm-us-sources)
(CC BY 4.0; they derive from public Census Bureau files). Microcosm addresses
each file at the revision of the upload that added it, never by branch. A later
upload therefore cannot move what a build reads, and adding a year does not
change the URL an earlier year resolves to.

`microcosm.build.us_runtime.asec_sources` owns the coordinates:

| Income year | File | Revision | SHA-256 | Bytes |
|---|---|---|---|---|
| 2022 | `census_cps_2022.h5` | `78acc83e…` | `7ccca976284bb47815d84460cc4f75a0a65d26d7754ab0a0f417de351b3d474e` | 301,129,278 |
| 2023 | `census_cps_2023.h5` | `78acc83e…` | `cb57817327799f42b741caed5f9be94d04021c2e6809c1ad7bd0686da5428d88` | 299,036,610 |
| 2024 | `census_cps_2024.h5` | `78acc83e…` | `ec36604cb735a660b51b0b2f90be27d803b5878f3464fb30d0eacead59c1260d` | 323,994,739 |
| 2025 | `census_cps_2025.h5` | `efe5e210…` | `4c5a32188b6acfbcfbeb9f5d719d3847873887b72ebdbb19bc402c16e0a64e58` | 304,753,967 |

The revisions are `78acc83ea8b099a97cb0d658bbed91ea75aae8b0` (2026-09-18: the
2022-2024 files, mirrored unchanged) and
`efe5e2107b252506ea9b868071967cf73cc410bc` (2026-09-27: the 2025 file; the
three earlier files' bytes are unchanged at this revision).

The 2022-2024 digests are also recorded as hermetic-input evidence in
`ecps_parity_known_gaps.json`, which describes the historical Build J inputs.
`test_us_asec_sources.py` asserts that the evidence and the pins agree for
every year the evidence names.

## The default pool

`asec_sources.ASEC_DEFAULT_POOL_INCOME_YEARS` is `(2023, 2024, 2025)`. It is
derived as the newest three pinned income years, not written out, so pinning a
2026 file moves it to `(2024, 2025, 2026)`.

Income year 2022 left the default on 27 September 2026, for two reasons:

- It is the oldest vintage.
- Its processed file carries only 2 of the 18 `NOW_*` at-interview coverage
  recodes (`NOW_GRP`, `NOW_MRK`; microcosm #720). Its reported-coverage inputs
  depend on `asec_census_person_columns` restoring reviewed recodes from the
  Census archive. The 2025 file carries all 18. Income year 2023 has the same
  gap and stays in the default until a newer year displaces it.

2022 stays pinned, fetchable and accepted by every registry, so a historical
income-2022..2024 build remains byte-reproducible. Pass its years explicitly.

### Route A

Route A pools the default years from the first certified build after November
2026 (Max's d2603, 7 November 2026). The pool covers the driver,
`tools/route_a/route_a.sh`, and its Modal base template,
`docs/us-modal-stage-route-a-rerun-base-plan.json` (registration
`us-puf-support-base-income-2023-2025`). Both pass the years newest first and
write every year and pin out. `test_route_a_asec_pool.py` fails when their
years leave the default pool or a pin leaves its registry, so the PR that pins
a 2026 file moves Route A too, or must say why not.

Until then Route A pooled 2022-2024, through the November 2026 certified
build. Each of those builds keeps the driver of its own commit, and main keeps
their Modal registrations, `us-puf-support-base` and
`us-puf-support-base-rerun`, so their plans still validate. The pull request
that set the default pool said Route A was not affected because it passes
explicit paths. That held for the driver of that time, which named 2022-2024;
it no longer holds.

A default-pool base build passes the three processed files with their pins
and, for offline runs, the three Census archives:

```bash
uv run python tools/fetch_us_asec_sources.py   # prints the --asec-h5 / --asec-h5-sha256 lines
PYTHONHASHSEED=0 uv run python tools/build_us_puf_support_base.py \
  --asec-h5 2023=… --asec-h5-sha256 2023=cb578173… \
  --asec-h5 2024=… --asec-h5-sha256 2024=ec36604c… \
  --asec-h5 2025=… --asec-h5-sha256 2025=4c5a3218… \
  --asec-education-source 2023=asecpub24csv.zip \
  --asec-education-source 2024=asecpub25csv.zip \
  --asec-education-source 2025=asecpub26csv.zip \
  --asec-2023-weeks-unemployed-source asecpub23csv.zip \
  …
```

`--asec-education-source` years without a mapping are fetched from Census and
verified against the same pins. The last flag is explained under "What a
2022-free pool still reads".

### Every pooled year needs four registries

A pooled income year needs its processed H5 and its Census survey archive. The
archive is used for four things: the `ED_VAL` and `PAW_TYP` sidecars, the SPM
independence role, and the #720 person-column restore. Each of these is pinned
per income year:

| Registry | Module | 2025 value (measured from `asecpub26csv.zip`) |
|---|---|---|
| `ASEC_SOURCE_ARTIFACTS` | `asec_sources` | the H5 above |
| `ASEC_EDUCATION_ASSISTANCE_ARCHIVES` | `education_assistance_source` | archive `fe819d0d…` (139,103,894 bytes); `pppub26.csv` `f7892069…` (259,887,437 bytes, crc32 `477a9e19`); 134,729 rows; 2,574 `ED_VAL` > 0 |
| `ASEC_SPM_ROLE_SOURCES` | `spm_role_source` | 55,401 SPM units |
| `ASEC_PUBLIC_ASSISTANCE_TYPE_AUDIT_PINS` | `public_assistance_type_source` | `PAW_TYP` counts (134,163, 317, 223, 26); 566 PAW-positive; 343 TANF-typed |

`test_every_pinned_year_is_pinned_in_every_year_keyed_registry` requires the
four key sets to be equal. A year missing from any of them therefore fails in
CI, not partway through a build. Each loader re-derives its values from the
archive and refuses a mismatch. Each one accepted the 2025 archive when run
against the local copy on 27 September 2026.

The loaders' default `income_years` is the default pool. Every caller in the
build passes the pooled years explicitly, so the default applies only to a
bare call.

## Income year 2025

`census_cps_2025.h5` was built on 27 September 2026 from
`asecpub26csv.zip` (139,103,894 bytes, SHA-256 `fe819d0d…`, Last-Modified 15
September 2026). It was built by the loader that produced the pinned 2024 file:
the archived US data package's `CensusCPS` at commit `40314a75`. That package
is archived, so it cannot take a PR. Instead, one commit on Max's fork of it
(`9f177ddd`, branch `census-cps-2025`) adds the income-year 2025 URL and stops
requesting `SPM_BBSUBVAL`. The experiment README links both commits.

The recipe, receipts and schema diff are in
[`experiments/us-asec-2025-source/`](../experiments/us-asec-2025-source/README.md).
In brief:

- **Loader choice.** Rebuilt from `asecpub25csv.zip`, `40314a75` reproduces
  every table of the pinned `census_cps_2024.h5` exactly. The later archived
  head `42ed5d45` adds seven person columns, among them `ED_VAL`, which
  `fill_asec_education_assistance_source` refuses to overwrite.
- **Schema.** Relative to 2024, only the Census-side changes appear:
  - `person` (161 columns) and `spm_unit` (38) lack `SPM_BBSUBVAL`, which the
    ASEC 2026 file no longer publishes. It is omitted, not zero-filled.
  - `household` (153) drops six broadband and child-care-problem columns and
    adds `HTCC_PROBLOSS` and `HXCC_PROBLOSS`.
  - No Microcosm reader uses any of these columns.
  - All 18 `NOW_*` recodes are present, with codes {1, 2}.
- **Size.** 53,344 households and 134,729 persons, against 55,762 and 142,125
  for 2024. The default pool holds 165,357 households and 421,119 persons; the
  old pool held 168,852 and 432,523.
- **Rotation.** 16,601 of the 53,344 households (31.1%; 31.5% weighted by
  `HSUP_WGT`) share an `H_IDNUM` with the income-2024 file. The links are real:
  the reference person's sex agrees on 98.3% of linked pairs, and their age
  advances by 0-2 years on 96.4%, against 49% and 5% for random pairs. 39,927
  persons (29.6%) share a `PERIDNUM`.
- **County identification.** 41.7% of households (45.4% weighted) have a
  nonzero `GTCO`, against 41.3% (45.3%) for 2024. The file codes 307 distinct
  counties; the income-2024 file codes 280.

## Fetching

`fetch_asec_source(year)` returns a verified local path. It first checks the
archived US data repository checkout's storage directory and
`~/.cache/microcosm/asec/`, to spare a 300 MB transfer on machines that already
hold the file. Otherwise it downloads the file at its own pinned revision
through `huggingface_hub`. Every candidate, the download included, must match
the pinned byte length and SHA-256 before it is returned; a download that does
not raises `ValueError`. Passing `cache_dir` skips the convenience copies and
downloads into that `huggingface_hub` cache.

`tools/fetch_us_asec_sources.py` resolves files and prints the builder's
arguments, one year per line:

- With no arguments it resolves the default pool.
- `--all-pinned` resolves every pinned year.
- Explicit years resolve exactly those years.

```bash
uv run python tools/fetch_us_asec_sources.py                 # 2023 2024 2025
uv run python tools/fetch_us_asec_sources.py 2022 2023 2024  # historical pool
```

## Verifying in the build

`--asec-h5-sha256 YEAR=SHA256`, passed once per year, makes the builder refuse
a `--asec-h5` input whose bytes differ from the declared digest. The check runs
in `main()` before any stage, so a wrong input refuses in seconds rather than
surfacing as drift hours later.

Every pin is parsed and checked before any file is read. Each of the following
refuses with a message naming the value:

- a pin without `--asec-h5`;
- a value that is not `YEAR=SHA256`;
- a year that is not an integer;
- a digest that is not 64 hexadecimal characters;
- a year named twice;
- a year that no `--asec-h5` mapping provides;
- for a year with a canonical pin, a declared digest that differs from it. The
  flag can narrow nothing and re-pin nothing, and 2025 now has a canonical pin.

Once any year is pinned, every `--asec-h5` year must be pinned, so a build is
either fully pinned or not pinned at all. Then each pinned file is hashed in
year order; a missing file and a digest mismatch refuse the same way.

The pins are locked into the checkpoint `run_config` (`asec_h5_sha256`, a
`{year: digest}` mapping with the digest lower-cased). A resume with different
pins refuses, and an equivalently spelled pin resumes. The raw values are
forwarded to every staged child process.

The flag is opt-in. Fixture-driven tests build from synthetic
`census_cps_*.h5` files and are not held to the production digests. A certified
from-scratch build passes it for every pooled year; nothing enforces that yet,
and the US release build rule is where it belongs.

## What a 2022-free pool still reads

The `source_construction` and `pre_clone_enrichment` stages ran on the real
2023/2024/2025 files, fully pinned, at commit `e96165359` on 28 September 2026
(see the experiment README). Things that still name income year 2022 or the old pool:

- **The LKWEEKS sidecar.** The builder loads the income-2022 sidecar
  `asecpub23csv.zip` in every mode. It fetches the file when
  `--asec-2023-weeks-unemployed-source` is omitted, and records it as the
  `LKWEEKS` source pin. For a pool without 2022 the repair fills no rows,
  because every other file carries `LKWEEKS`. The raw-stage checkpoint
  validator requires a non-empty `LKWEEKS` pin list, so the sidecar cannot
  simply be dropped. Pass the local archive when building offline. Route A
  passes no path: its prefetch stage fills the fetcher's cache, and its Modal
  template stages the archive as `asec_weeks_unemployed_zip` to seed that
  cache, so a local and a Modal base lock the same run config.
- **The generated spec.** `us/spec/sources.yaml` `asec_raw_stage` still pins
  the income-2022..2024 raw-stage checkpoint (`51e9fafc…`) and its
  `asec_2022/2023/2024` authorities. That checkpoint is the certified lineage
  and is unchanged. The first default-pool base build produces the checkpoint
  to pin next.
- **The support-spine spec.** `us/support_spine.json` (spec mode, not the
  production path) declares two sources, the target year and the year before.
- **Money.** The pooled person tables carry nominal dollars of each income
  year, as they did for 2022-2024; no base-build stage restates them by source
  year. `target_aging` ages calibration targets, not survey records. The mean
  income year of the default pool is 2024, the target year; for the old pool
  it was 2023.
- **Prior-year income.** The cohort with no prior-year link inside the pool
  moves from 2022 to 2023.
- **Arrival year.** `immigration._ARRIVAL_YEAR_MIDPOINTS` is shared across
  vintages. Census re-bins `PEINUSYR`'s top codes every year:
  - ASEC 2025: code 28 = 2022-2025.
  - ASEC 2026: code 28 = 2022-2023, and a new code 29 = 2024-2026.

  28 → 2023 stays inside both intervals. 29 → 2024 clamps the 1,121 most
  recent arrivals of 2025 to the 2024 target year (zero years in the US).

## Operator note: source-enrichment producer identity

`education_assistance_source.py`, `public_assistance_type_source.py`,
`spm_role_source.py` and `tools/build_us_spm_role_enrichment.py` are in the
source-enrichment producer inventories (`source_enrichment.PRODUCER_SOURCE_FILES`
and `RECEIPT_QUALIFICATION_SOURCE_FILES`). Publication checks each file's bytes
in the current checkout against the build's recorded hashes. The income-2025
registry entries in the PR that pinned it changed those bytes, so any SPM-role or
reported-receipt candidate built earlier must be certified and published from
a checkout of its own recorded producer commit, not from `main`. The same holds
after any later change to one of these files, such as microcosm#1204's change to
the archive cache. The published
`populace-us-2024-spm-20260915` and `populace-us-2024-spm-receipts-20260923`
are unaffected.

## Building a processed file

The pinned files were written by the archived US data package's `CensusCPS`
loader, which takes no changes. Microcosm now builds them itself:
`microcosm.build.us_runtime.asec_processed_source` is the library, and
`tools/build_us_asec_processed_source.py` the command line.

```bash
uv run python tools/build_us_asec_processed_source.py \
    --income-year 2024 --output /tmp/census_cps_2024.h5 \
    --archive ~/data/asecpub25csv.zip --compare-to-pinned \
    --receipt /tmp/build_2024.json
```

### Input

The builder reads the Census public-use archive for survey year
`income_year + 1` (`asecpubYYcsv.zip`). Before it reads any member, it checks
the archive's byte length and SHA-256, and its person member's name, byte
length and CRC-32, against the income year's pin in
`education_assistance_source.ASEC_EDUCATION_ASSISTANCE_ARCHIVES`. The person
file's row count must also equal the pinned count. A year without a pin is
refused. Without `--archive`, the archive comes from the education-assistance
cache (`~/.cache/microcosm/cps/asec_education`), which downloads and verifies
it if it is absent. The cache writes the archive and its extracted person
file each through a fresh temporary file of its own beside it, so it opens,
replaces or removes no other existing file; a symlink at either name whose
target is missing counts as no file, and the cache replaces the link, never
its target. The kept files get the mode a plain `open` gives under the
umask; where the file system refuses that change, they keep the mode they
were created with.

### Output

It writes the loader's five tables, as pandas `HDFStore` fixed-format frames,
in the loader's order:

| Table | Rows | Columns |
|---|---|---|
| `person` | every person record | the requested person, SPM and tax columns the file carries, in file order; then `CENSUS_TAX_ID` |
| `family` | families with a person record | every family column |
| `household` | households with a person record | every household column |
| `tax_unit` | one per constructed tax unit | `TAX_ID`, ascending from 1 |
| `spm_unit` | one per SPM unit, indexed by `SPM_ID` | the SPM columns, from the unit's first person row |

- **Missing values.** A field pandas reads as missing is 0, in identifier
  columns too, as in the loader: an empty field or one of pandas' default
  missing-value tokens (`NA`, `NULL`, `#N/A` and the like). pandas' parser
  also ends a field at an embedded NUL byte; the builder does not check for
  one.
- **Households.** `household` keeps the household rows that have a person.
  A person whose household has no household row is kept in `person`; the
  builder does not check that every person's household has one.
- **Optional columns.** An optional person column the file lacks (a `NOW_*`
  coverage recode or `PTOTVAL`) is added as zeros. Any other missing column
  refuses the build and names the column.
- **`SPM_BBSUBVAL`.** It is requested only for income years 2021-2024, the
  files that publish it. For income year 2025 it is omitted, not zero-filled.
- **`TAX_ID`.** `CENSUS_TAX_ID` keeps Census's tax unit, and `TAX_ID` is the
  constructed one.
- **Family key.** `family` keeps the loader's key, `FH_SEQ * 10 + FFPOS`
  matched to `PH_SEQ * 10 + PF_SEQ` and computed as the loader did, in the
  columns' own dtypes, so it selects the loader's rows. The key assumes
  one-digit family positions: household 47's family 1 and household 46's
  family 11 share key 471. Where both families have persons, the key keeps
  the same rows as matching (household, family) pairs. Where only one has,
  the key would keep the other too, a family with no person. In a float
  column, or past 2**53, its arithmetic can also round, so that it drops a
  family with a person. The builder requires the four key columns to be
  NumPy integer, `float32` or `float64` columns holding integers within
  2**53 - 1, and refuses records on which the key's rows differ from the
  families with a person, in either direction; the refusal names up to ten
  (household, family) pairs for each direction. In the Census files for
  income years 2022-2025, the four columns are `int64`, only the 2025 file
  has a shared key, one, and both of its families have persons. The key
  keeps exactly the family rows with a person in every file, and every
  person's family has a family row
  (`experiments/us-asec-processed-source-builder/receipts/family_keys.json`).
- **Dtypes.** Text columns and a text index in pandas 3's default `str`
  dtype are stored as `object`, as the loader stored them. The writer takes
  only the builder's `AsecProcessedTables`, so no mapping of tables (with a
  misspelled or missing key, say) reaches it. The container does not vouch
  for the tables inside it, so the writer checks each one: before writing
  anything, it refuses a table the loader could not have written. That is a
  table with an extension dtype (the nullable `string`, `Int64` and
  `boolean` dtypes a Frame uses, categoricals and Arrow included; only the
  default `str` is converted), a missing value in a column or the index, or
  an `object` column holding anything but `str` and `int`. So no Frame
  dtype reaches the file.

### Tax units

Tax units come from `microunit.construct_tax_units` in its `policyengine`
mode. It is the constructor `microcosm.frame.units` already uses, and a
refactor of the construction the loader called. Since microunit 0.1.7,
these builds can assign adult relatives, including the reference person and
married couples, as dependents. They use `TRDINT_VAL` for gross interest
when available and keep total money income for support. Comparisons with
the old loader below describe the earlier 0.1.0 construction. The
qualifying-relative gross income limit is the IRS exemption amount for the
income year. The builder refuses a year for which microunit
publishes no amount: $5,050 for 2024, $5,200 for 2025 and $5,300 for 2026 are
published.

Both constructions check that the structure columns are present and read
each structure value with `int()`, so text such as `"34.0"` raises in both.
Beyond that, the construction assumes six things it does not check. The
builder checks them on the person table as the reader gives it: pandas has
already renamed a repeated CSV header (`A_AGE.1`), and the reader has filled
an empty field with 0.

1. **Supported dtypes.** Each column it reads appears once, with a NumPy
   integer, `float32` or `float64` dtype in native byte order; `bool` too
   outside the structure columns. microunit converts every income and flag
   column to float. The loader's construction converts incomes and
   enrollment flags with `pd.to_numeric` but compares the disability flags
   as they are, so the two read some values of another dtype differently:
   a disability flag of text `"1"`, or an Arrow decimal flag of
   1.00000000000000001, is disabled in one and not the other. pandas cannot
   index by some dtypes (`float16`, big-endian). The builder refuses any
   other dtype by its type, before reading its values: extension dtypes
   (nullable, Arrow, decimal, categorical), `object` (Python numbers
   included), `float16`, complex and non-native byte orders.
2. **Exact numbers.** The structure columns (household, line, age, marital
   status, spouse, parents, relationship) are present and hold integers no
   larger in magnitude than 2**53 - 1. The other columns hold finite
   numbers, and no value is missing. It truncates structure columns with
   `int()`, so lines 1.1 and 1.2 would become one line. Outside this domain
   microunit and the loader's construction read a record differently:
   - microunit reads an infinite income as the largest finite one, and the
     loader's keeps it infinite;
   - the loader's construction reads rows with `iterrows`, whose rows take
     the columns' common dtype: float64 where a 64-bit integer column meets
     a float64 one, so lines 2**53 and 2**53 + 1 become one line there.
3. **A unique index with no missing label.** The loader's construction
   attached units by index label, and microunit works by row position. The
   loader's no-spouse marker is `None`, so a `None` label reads as no
   spouse there, and a `NaN` label raises `KeyError`.
4. **Unique lines.** Line numbers are unique within a household.
5. **One pair per person.** No person is in two married pairs. Both
   constructions convert every person's `A_SPOUSE` with `int()`, but only
   married spouse-present people (`A_MARITL` 1 or 2, positive `A_SPOUSE`)
   form pairs. Such a person is paired with the member their `A_SPOUSE`
   names if that member is married spouse-present too, whether or not the
   pointer is returned. A chain (A names B, B names C) therefore puts B in
   two pairs.
6. **No self parent.** No person names their own line as a parent.

A repeated line or a person in two pairs can leave a unit without a head, as
can a self parent pointer when that person also passes the qualifying-child
age test. The construction then drops a person from a unit or raises
`StopIteration`. The builder checks all six first (`audit_tax_unit_inputs`)
and refuses records that fail. A refusal of a column names the column and
says whether its dtype is unsupported or a value is out of range. A
refusal of repeated lines, a second pair or a self parent pointer names up
to ten of the households. It refuses every self parent pointer, a broader
rule than that case needs.

The audit also counts two things it does not refuse:

- **Interleaved households.** Households whose rows are not contiguous. There
  the loader's construction attached unit ids to the wrong rows, while
  microunit gives each row its own unit. A line-by-line comparison of the
  two implementations finds two kinds of difference:
  - how they coerce values, which the domain rule above excludes;
  - how they attach unit ids to rows, which matters only here.

  So on contiguous households in that domain the two assign the same units
  wherever the loader's construction completes. It raises on some input the
  builder accepts, such as an index level named `PH_SEQ`; the Census
  reader's default index has no name.
- **Reference persons.** Households without exactly one reference person. With
  two, both constructions depend on row order.

Every pinned Census year (income 2022-2025) has:
- none of the refused structures;
- each household in contiguous rows, with exactly one reference person;
- among married spouse-present people, no one-sided spouse pointer and no
  pointer to an absent line. The audit does not count the pointers of other
  people, which form no pair.

The audit is recorded in each build receipt.

### pandas 3

The loader ran pandas 2.3, and Microcosm runs pandas 3. The builder keeps the
loader's column types in two places where pandas 3 would differ:

- **Identifiers.** `PERIDNUM` (22 digits) and `H_IDNUM` (20 digits) are read
  as text. pandas 3 parses digit strings too wide for 64 bits into Python
  integers and drops leading zeros; about 30% of `PERIDNUM` values start with
  `0`. Any other column that wide keeps its text too.
- **Text columns.** They are stored as `object` columns, and a text index as
  an `object` index. A column in pandas 3's `str` dtype would be stored as a
  one-dimensional block. pandas 3 reads `object` text back as `str`, so the
  stored form shows in the file, not in the frame read back.

### Comparing with a pinned file

HDF5 files are not byte-deterministic, so a rebuild matches tables, not
SHA-256. `compare_asec_processed_stores` (and `--compare-to` or
`--compare-to-pinned`) first reads the HDF5 storage of every frame in both
stores, then compares each shared table in two ways:

1. **As frames.** `assert_frame_equal(check_exact=True)`, plus per-column
   dtype and value checks. A frame pandas cannot read (two blocks labelling
   one column, say) is recorded under `frame_read_error` and makes the
   stores unequal.
2. **As HDF5 storage, column by column.** Each column must have the same:
   - dataset class, atom (type, kind, size, shape, an enumeration's members
     and its default to the bit, so a NaN's payload counts), compression
     filters, chunk shape and byte order;
   - user attributes on its values;
   - variety, and its block's label dataset's filters, byte order and user
     attributes;
   - block dimensions;
   - bit-identical values.

   Numeric data compares byte for byte as stored. Each value in an object
   column compares by its type and every bit, so a float's sign counts and a
   NaN equals itself; columns are compared by SHA-256 of these bits. The
   column labels and the index must be identical in the same storage
   properties, attributes and values, and so must the frame's attributes,
   the block count's type included.

Columns are matched by label. Block labels are read as pandas reads them,
by the `kind` it records (text decoded with the frame's encoding, pickled
labels, numbers, day ordinals for dates), and identified by type and value,
so `1`, `1.0`, `"1"` and `b"1"` are four labels however they print. The
block labels must label the column axis exactly once
(`labels_cover_axis`).

Attributes here are the user attributes pandas writes and reads. PyTables'
own system attributes (`CLASS`, `VERSION`, `TITLE`) are not compared.

How pandas groups same-dtype columns into blocks may differ, and so may the
block count. Readers place columns by label, and pandas 3 groups household
and SPM-unit columns in a different order from pandas 2.3. The grouping is
reported (`block_layout_equal`) but does not make the stores unequal. A
label dataset's class, atom width and chunk shape follow the labels grouped
with it, so they are not compared. Its `kind` attribute is compared, and
it too follows the labels grouped with it when they mix types (numbers and
text), so for such labels a regrouping does make the stores unequal; text
labels, the builder's, are unaffected.

The stores are unequal if a column label appears twice in a frame, if a
frame's group holds anything besides its axes and blocks, if the file holds
a node outside its pandas frames (PyTables' hidden nodes included) or a
named datatype, or if the root or any other group outside the frames has
different user attributes in the two files. The comparator reads
fixed-format frames with a single-level index and columns. It counts an
index's rows by its values, so a mixed `object` index, which pandas stores
as one pickled array, compares like any other. It refuses, with an error,
a frame in either store that it cannot read that way: a MultiIndex, an
empty frame (no rows or no columns, or a dataset pandas reads as its
empty-array placeholder, one whose `shape` attribute has a zero), datetime
or timedelta column labels, a block with no label, or a values dataset with
a `shape` attribute, which pandas would read as an empty array of that
shape instead of its data. It also refuses a store in which any node holds
an attribute PyTables cannot read (an opaque, enumerated, reference, or
variable-length one that is not text, for example), which PyTables reads
as `None`, or a user attribute with no value at all (a null dataspace)
other than fixed-length text. PyTables reads a number with no value as
zero, or as whatever memory held, without flagging it, so it could compare
equal to a real value, and it crashes on variable-length text with no
value. Fixed-length text with no value is allowed: PyTables writes every
empty `str` attribute that way, its own `TITLE` and the `name` pandas gives
an axis named `""` among them, and reads it back as empty text. System
attributes are not compared.

The tool exits with status 1 when the stores differ. It refuses:
- an existing output without `--overwrite`, and even with it one that holds
  a pinned input's bytes: a processed file's, a Census archive's, or an
  extracted Census person file's. A symlink at the output counts as an
  existing output, even if its target is missing, and `--overwrite` replaces
  the link, not its target;
- an output that is the archive, the comparison reference, or a file the
  archive cache keeps for any registered income year (each year's archive
  and person file, in `--cache-dir` or else the default cache, which is
  checked with `--archive` too, since a later run without `--archive` reads
  it, and a run for another year reads that year's);
- a receipt that is any of those or the output;
- a comparison reference that does not exist or is one of the cache's files.

These checks run before anything is downloaded or built, except that a
`--compare-to-pinned` reference is checked once it is fetched. The library
entry point, `build_asec_processed_source`, makes the same output checks
before it fetches the archive. Paths are resolved first (symlinks and `..`,
a missing directory followed by `..` as it will be once created). Two that
then exist are compared as files, so a hard link counts. Otherwise they match
if they are equal ignoring case, or if their nearest existing directories are
one directory (reached, say, through macOS's `/System/Volumes/Data`) and the
rest matches ignoring case. The output is checked against the archive again
once the archive is resolved. The writer resolves the output's directory,
repeats its own checks and creates its temporary file in that directory, and
the tool checks the receipt again just before writing it.

### Evidence

Receipts are in `experiments/us-asec-processed-source-builder/`.

| Income year | Against the pinned file |
|---|---|
| 2024 | All five tables equal. |
| 2025 | All five tables equal. |
| 2022, 2023 | `family`, `household` and `spm_unit` equal. `person` and `tax_unit` differ by design, because these files predate loader commit `40314a75`. |

For 2022 and 2023:

- Every pinned person column other than `TAX_ID` is equal as pandas
  compares columns (`Series.equals`, which does not tell `0.0` from
  `-0.0`), and in the same order.
- The rebuild's `CENSUS_TAX_ID` equals the pinned `TAX_ID`.
- The two stores' structure differs only where the design changes it: the
  same keys, no node or named datatype outside the frames, the same
  attributes above the frames, and in `person` and `tax_unit` the same frame
  attributes, block labels that label the columns exactly once, frames
  pandas reads, every shared column but `TAX_ID` stored alike, and the
  person index stored alike. Not compared, because the design changes
  them: `TAX_ID`'s storage, the person column-label dataset (it gains the
  added columns), and the `tax_unit` column labels and index (it loses ten
  columns, and its rows differ). The rebuilt `tax_unit` holds only
  `TAX_ID`.
- The rebuild adds the columns the older list lacked.
- The pinned `tax_unit` is the older loader's per-Census-tax-unit sum of the
  ten tax columns.
- The rebuild holds exactly the five tables, and its person columns are
  exactly the builder's.
- The rebuild's own tax units are sound: re-running the construction on its
  person table reproduces its `TAX_ID`, its `tax_unit` table equals that
  reconstruction, and each unit lies in one household.

The pins stay the build inputs. A rebuild of either year is a newer-schema
file, not a replacement.

On 20,000 seeded synthetic households, the builder's tax units equal the
archived construction's, run in its own environment, person by person for
income years 2022-2025. The synthetic households cover one-sided spouse
pointers, pointers to absent lines, invalid relationship codes and incomes
on both sides of each year's limit. CI checks 400 of them as golden cases,
chosen in this order:
- every household whose units change with the income limit;
- for each kind of tolerated spouse-pointer anomaly, the 20 lowest-numbered
  households that have it (all of them if fewer);
- the lowest-numbered households, to make up the 400.

The filler households carry anomalies too, so the fixture holds more than 20
of some kinds.

### Adding an ASEC year

For ASEC 2027 (income year 2026):

1. **Pin the archive.** Add `asecpub27csv.zip` to
   `ASEC_EDUCATION_ASSISTANCE_ARCHIVES`. Every field is required, including the
   person member's size and SHA-256 and the three `ED_VAL` figures. In the same
   edit, add the year to:
   - the `units` counts in `spm_role_source`: the number of distinct `SPM_ID`
     values. Without it, importing the builder raises `KeyError`;
   - `ASEC_PUBLIC_ASSISTANCE_TYPE_AUDIT_PINS`;
   - `ASEC_PENSION_AUDIT_PINS`.

   Then run each registry's loader on the archive. With `--archive`, the builder
   doesn't check the member's SHA-256, the `ED_VAL`, `PAW_TYP` and pension
   figures, or the SPM unit count.
2. **Check the limit.** microunit must publish the year's dependent gross
   income limit. $5,300 for 2026 is published.
3. **Control.** Rebuild the previous year with `--compare-to-pinned`; it must
   report every table equal.
4. **Build.** Build the new year. If Census dropped a required column, the
   build refuses and names it. If it dropped an optional one (a `NOW_*`
   coverage recode or `PTOTVAL`), the build zero-fills it and lists it in
   the receipt's `zero_filled_columns`, so check that list. Decide from
   Census's change list whether to omit a dropped column for the new year,
   as `SPM_BBSUBVAL` is for 2025, or to stop.
5. **Pin the output.** Upload the file to `policyengine/microcosm-us-sources`
   in its own commit, and pin its bytes and revision in
   `ASEC_SOURCE_ARTIFACTS`. This moves the default pool to 2024-2026, so the
   same PR must move Route A or say why not (see "The default pool" and
   "Route A" above).
