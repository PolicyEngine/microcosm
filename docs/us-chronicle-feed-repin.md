# Re-pin the US Chronicle consumer feed

One reviewed declaration, `us/chronicle_feed.json`, names the Chronicle
commit, the scope file and the feed digest the US fiscal target registry
compiles from. `us/chronicle_feed_scope.json` names, for every (record set,
period) pair the feed keeps, the Chronicle source package that emits it and
the year to build that package with. `tools/build_us_chronicle_feed.py`
rebuilds the feed from those two. Two runs with the same scope and commit
produce the same bytes. The target-parity resources (`us/target_parity_manifest.json`,
`us/target_parity_feed_families.json`) restate the feed digest;
`tools/build_us_target_parity_manifest.py` refuses to regenerate them against
any other feed, and `test_us_chronicle_feed.py` fails if the parity resources,
the generator and the pin disagree, or if the scope file changes without a
new pin. The Modal base's plan template
(`docs/us-modal-stage-route-a-rerun-base-plan.json`) names the pinned file too:
a re-pin moves its `base_ledger_facts` entry, and `test_route_a_asec_pool.py`
fails until it does.

## Rebuild it on GitHub

A full rebuild writes many gigabytes of working files, so let GitHub do it.
The workflow `.github/workflows/us-chronicle-feed.yml` looks at every pull
request to `main`. When a pin, a scope file, the tool or the workflow changed,
it checks out Chronicle at each scope's commit and rebuilds both files. It then
compares the commit, the scope, the row count and the hash with the pins.
Once both files match, it regenerates the parity files and runs the tests that
compile the targets from a feed. Those tests skip in the ordinary checks, which
have no feed.

To move the pins:

1. Change `source_commit`, and the pairs if needed, in both scope files, so
   that the main feed and the county facts stay at one commit. Open a draft
   pull request. The check fails, because the pins still name the old files.
2. Download the artifacts `us-chronicle_feed` and `us-chronicle_county_facts`.
   Each holds `consumer_facts.jsonl` and `receipt.json`, and GitHub keeps them
   for a week.
3. Copy the commit, scope hash, row count and file hash from each receipt into
   its pin.
4. Regenerate the parity resources with the main feed's file, and give
   `DEFAULT_FEED_NAME` in `tools/build_us_target_parity_manifest.py` its name.
   The parity tool refuses the county file. Update the values that
   `test_us_chronicle_feed.py` and `test_us_chronicle_county_facts.py` pin.
   Add the new feed's report to the chain in `test_us_esi_premiums.py`. Give
   `base_ledger_facts` in `docs/us-modal-stage-route-a-rerun-base-plan.json`
   the new file's name and hash.
5. Push. The check passes when the rebuilt files are the pinned ones, the
   parity files are current and the compile tests agree. When only the parity
   files are old, the artifact `us-target-parity` holds the new ones.

## The county facts pin (microcosm#922)

The ACS-local county rung (`tools/us_acs_local_county_surface.py`) reads
county-grain facts: IRS SOI county returns and AGI for tax year 2023, Census
PEP county population vintage 2024, and the ACS 2020-2024 5-year county tables
B01003, B11001, B19001, B19013, B19025, B19051 and B19061. They have their own
pin, `us/chronicle_county_facts.json`, with scope
`us/chronicle_county_facts_scope.json` (scope name `us_county_facts`), beside
the main pin. No fiscal compile reads them, and the main feed, its scope and
the target-parity resources do not move when they do.

They are separate because of size. The ACS county rows keep both estimate and
margin-of-error rows in one record set, about 5.2 KB per row, and the eight
ACS record sets come to 170,896 rows and 886 MB. The whole county file is
922 MB; the main feed at `41b2fb2` is 171.7 MB. Folding the county facts into
the main feed would grow it to about 1.09 GB (6.4x; 6.2x for the ACS rows
alone). Measured at the compile and parse sites, that would raise a compile's
peak memory from 2.8 GB to 6.7 GB and keep about 3.2 GB more resident in every
fiscal-refresh run, which holds the parsed feed for its whole length, while
only county builds read the rows. A main-feed rebuild with them also
exceeded the build machine's 3.5 GB folder cap. These were measured on the build
machine on 2026-11-13; the run notes are not in this repository.

- **Commit.** The main pin's, Chronicle main `54378082`. The first pin was at
  `3e9d3a0694e8ca7e31ed5319c3ceb1bde92b12e0` (merged 2026-11-12). Both pins
  are on the `chronicle.consumer_fact.v5` contract (schema digest
  `acd33a09…`).
- **Pairs.** 10 (record set, period) pairs from nine packages, built at their
  own years (2023: `packages/irs_soi/county_2023`; 2024:
  `packages/census/pep_county_2024` and the seven
  `packages/census/acs5_b*_county_2024` packages; B01003 has two record sets). The scopes share no pair,
  and `test_us_chronicle_county_facts.py` refuses a change that adds one to
  both.
- **Build.** The same builder with the county scope:

  ```bash
  uv run python tools/build_us_chronicle_feed.py --scope packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts_scope.json --chronicle-root <clean Chronicle checkout at the scope's commit> --chronicle-command "uv run --frozen --python 3.13 chronicle" --pin packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts.json --out <dir> --skip-artifact
  ```

  `--python 3.13` matters on a fresh checkout: without it, `uv` can pick a
  newer Python for which Chronicle's locked wheels do not exist. With `--pin`,
  the builder fails when the commit, the scope, the row count or the SHA256
  differs from the pin's. Without it, the builder never reads the pin. It
  writes the file and the receipt first, so a run that is meant to move the pin
  fails too, and its receipt holds the new values.

  The current pin's build, at `54378082`, holds 180,326 rows (922 MB), SHA256
  `d5c7b63e57b2ad7d8f2da84b1ccc9703f641052aa4e6eb766b7d08cd2a10abfa`. To check
  the pin, run the command above at the scope's commit. The US facts feed
  workflow does this for every pull request targeting `main` that changes a
  pin, a scope, the builder or the workflow.

  History: the first build, at `3e9d3a0`, also wrote 180,326 rows, SHA256
  `67b0998aa2ee1aeed6637dab6a846f405246706508074b1c1b5bab7bd98c8bea`. Its
  output folder peaked at 2.89 GB under a disk-cap watcher that deleted each
  finished package's intermediates. Nine of its ten record sets matched an
  earlier build at Chronicle `c32c0b0` row for row, keying each row by record
  set, period type, period value, source row and source column and comparing
  value, unit, measure and geography; PEP county was not in that build.
  `c32c0b0` is on no branch of the Chronicle remote and that build's output
  has been deleted, so the comparison cannot be re-run.
- **Reading it.** `us_runtime/county_facts.load_us_county_facts` first hashes
  the file and refuses it unless its digest and row count are the pin's, so a
  wrong file is named as such before any row is parsed. A second pass hashes
  the bytes again while parsing; it refuses a row that is not a JSON object,
  is on another row contract, is at a geography level other than county or is
  outside the scope's pairs, and a file that changed between the passes. It
  drops the 78 Puerto Rico municipios (state 72) with a count and projects
  each kept row to the fields the rung reads. The file on disk keeps
  Chronicle's bytes.
- **Tool flags.** County runs pass `--county-facts <file>
  --county-facts-sha256 <pin digest>`, and `--feed-sha256`. The county digest
  must be the pin's. `--feed-sha256` is only the operator's digest of the
  `--feed` file; the tool checks the file against it, not against the main
  pin.
  The run identity records the main feed's digest (`feed_sha256`) and the
  county facts receipt, which carries the county pin.
- **Where the file lives.** Not in git. The repository holds only the pin:
  the file's digest and row count (the file is 922,268,386 bytes) and the scope. An operator builds the
  file with the command above at the pinned commit, or copies a build
  machine's copy, and passes its path with `--county-facts`; the loader's
  digest check is what makes either acceptable.
- **What it holds that the rung must handle.** SOI county 2022, the year of the
  first pin, has 3,143
  counties and no Kalawao (15005). ACS B19013 (median household income) has no
  row for De Baca County (35011) and is a median, so it is a diagnostic, not a
  linear target. B01003 carries margin-of-error rows for only some counties.
  Connecticut appears as its nine planning regions (09110-09190) in every
  package. The rung declares one SOI cell for Kalawao and Maui (15009), so the
  SOI county rows split the 50 states and DC into 6,286 county targets: two for
  each of 3,143 cells ([the rung's page](us-acs-local-county-rung.md)). Any
  other county missing from SOI is refused.

  The raw county sums are not the state parents, so the rung uses the county
  rows only as shares and rescales them to the parents. At the first pin,
  before the shared cell, the rung refused Hawaii. The other 49 states and DC
  gave 6,278 targets. Their county AGI fell short of the state parent by up to
  5% (Montana), and their returns differed by at most 0.05%.

A later main re-pin can fold these pairs into the main scope only by retiring
the county pin in the same change.

When the main feed moves to a new Chronicle commit, rebuild and re-pin the
county facts at that commit so a US build reads one Chronicle base. Both
pins now name `54378082` (microcosm#2307), after `b3e7b412`, `00151520`,
`e24e290e` and `13294b93`. The county facts built at `00151520`, `b3e7b412`
and `54378082` have the bytes of the last build at `e24e290e`, so only their
commit and scope digest moved. Widening only
the main feed's scope leaves the county pin unchanged, as it did for the
district tables (microcosm#1731) and state attainment (microcosm#297).

The optional `ny_place_shares` family uses a separate bare feed.
`chronicle_ny_place_share_facts.json` pins 992 rows at Chronicle `dc974d9e`.
Its scope covers four TY2024 New York AGI ranges for full-year residents.
Those shares are a proxy for the TY2023 federal AGI bands. Keep the family
off by default pending a matched calibration and held-out comparison.

On each feed change, run `test_us_chronicle_ny_place_share_facts.py`.
Review the three commits together, check the consumer schema and confirm
that the New York pairs still appear in neither other scope. Rebuild any
changed New York scope at its declared commit with the feed builder's
`--skip-artifact` and `--scope` options before updating its pin.

## A re-pin onto a newer row contract

The US feed is on `chronicle.consumer_fact.v5` since the re-pin to
`13294b93` (it was on v3 before); Chronicle `main` writes v5 since
PolicyEngine/chronicle#377. The US pin
loader refuses a pin whose `consumer_fact_schema_versions` names a row contract
that `microcosm.build.chronicle_epoch` does not declare (microcosm#1509). The
pin describes a bare feed, so the full feed-pin check cannot run on it;
instead the fiscal-refresh release tool and `tools/build_us_target_parity_manifest.py`,
after their digest checks, refuse rows on an undeclared row contract and, on
the committed feed, rows whose contracts are not exactly the pin's list
(`require_us_chronicle_feed_row_contracts`). So set the list from the rebuilt
feed's rows at a re-pin: `tools/build_us_chronicle_feed.py` does not write it,
and the parity generator, which the rebuild runs, refuses a stale list. v5 is
declared, and its schema digest is `acd33a09…`.

v5 rows may carry `package_dimension_value_labels`, a package's own wording of
a value where it differs from Chronicle's label. The congressional-district
vintage translation (`us_runtime/congressional_district_vintage.py`:
`_translated_fact_shell` and `_state_total_proxy_source_district_fact`) copies
each source row whole and rewrites only the geography, the layout and the
group-by entry of `dimension_value_labels`. So after a re-pin onto v5, a
derived district row keeps any package wording keyed by the source row's value
ids (the 118th-Congress district, or the state row's value), not the derived
row's. No code reads the field, so no label, value or refusal changes; v4's
`geography.publisher_name` is copied the same way.

## The 2026-12-22 re-pin for ACS S1501 state attainment (microcosm#297)

Chronicle `b3e7b412` already includes the ACS 2024 1-year S1501 table.
This re-pin widens the main feed's scope at that commit. The county facts
keep their pin.

- **Scope.** `us/chronicle_feed_scope.json` adds 51 calendar-year 2024 pairs
  from `packages/census/acs_s1501_state_2024` at build year 2024. Each
  record set covers people aged 25 and over in one of the 50 states or DC.
  The model excludes Puerto Rico. The scope omits ages 18 to 24 because the
  ACS counts dormitory residents in the state of their college and the CPS
  counts them in their parents' households.
- **Rows.** The new record sets add 408 rows. In each state and DC, the
  seven attainment classes sum to the published total. Removing those record
  sets reproduces the previous feed byte for byte (83,816 rows, SHA-256
  `cff73fb0…`).
  [The feed comparison](../experiments/us-feed-s1501-297/compare.json)
  and [the added rows](../experiments/us-feed-s1501-297/added_rows.json)
  show that the feed gained only S1501 rows. The BEA health insurance
  anchors stay the same.
- **How it was built.** The first build stopped partway. The 46 package runs
  it had finished were kept after every file matched the size and hash that
  Chronicle recorded for it. The other 34 were built one at a time with
  `chronicle build-bundle --slim`. The row selection and sort are
  `tools/build_us_chronicle_feed.py`'s own.
- **Default build.** [The registry comparison](../experiments/us-feed-s1501-297/registry_comparison.md)
  found the same 34,738 targets and values on both feeds.
  `us/target_parity_feed_families.json` now counts 16,140 facts in
  `census_acs.acs1_2024`. The parity manifest keeps the family
  `off_by_default`.
- **Opt-in build.** `--cps-educational-attainment` adds 357
  `census_educational_attainment` targets. Census PEP already supplies the
  population levels, so the compiler skips the S1501 totals.
  [The attainment check](../experiments/us-feed-s1501-297/check_attainment.py)
  compared each state and class with the feed and the `target` in
  `experiments/receipts/297-cps-educational-attainment-s1501.json`.
  [The results](../experiments/us-feed-s1501-297/attainment_comparison.json)
  show 357 exact matches.

## The 2026-12-23 re-pin: Chronicle 54378082 (microcosm#2307)

The US feed and the county facts move to Chronicle main `54378082` (the merge
of PolicyEngine/chronicle#506, 23 December 2026).

- **What Chronicle changed.**
  - chronicle#505: Table 1.4 reads five more lines for tax years 2020 to
    2023: business net income and business net loss, the net capital loss
    and the IRA deduction (amount and returns), and the number of returns
    with a deduction for self-employed retirement plans. Table 2.1 gains
    itemized gifts by AGI class for tax year 2023, in total, in cash and
    other than cash.
  - chronicle#506: the national file of Historic Table 2 for tax year 2023
    gains the nonrefundable and refundable education credits, amount and
    returns.
  - The other merges change no row of the scope.
- **Scope.** One pair joins, the Table 2.1 record set of gifts by AGI class:
  1,252 pairs in the same 80 package runs. The county scope moves only its
  commit.
- **Build.** GitHub built both files on microcosm#2307: 85,124 rows,
  373,611,386 bytes, `facts_sha256` `3b10aa45…`, in 24 minutes. The
  county facts are byte for byte the earlier builds (`d5c7b63e…`, 180,326
  rows).
- **The rows.** No row leaves and no value changes. 900 rows join: 720 from
  Table 1.4, 136 from Table 2.1 and 44 from Historic Table 2. 5,226 rows
  differ in `layout.record_set_spec_hash`, which no key reads: 4,560 from
  Table 1.4, 627 from the national file of Historic Table 2 and 39 from
  Table 2.1. Two of them, the all-returns gift rows of Table 2.1, also name
  another key for one source cell.
- **The targets.** The compile binds no new row and moves no target. The
  four compiles that `test_us_fiscal_target_registers.py` pins, aged and
  unaged, with and without the student loan targets, keep their counts,
  versions and digests: 34,737 targets without student loans and 34,867 with
  them. On microcosm#2307 GitHub ran that test and the other tests that read
  a feed on the new files. Each new line needs its own entry in the target
  registers before it can bind.
- **Parity resources.** Regenerated: 31 compiled families and 69 reviewed
  exclusions over 99 feed families, as before. Table 1.4 has 5,280 rows (4,560
  before), Table 2.1 175 (39) and Historic Table 2 6,332 (6,288).
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds
  (`experiments/us-feed-54378082/anchor_rows.json`).

## The 2026-12-17 re-pin: Chronicle b3e7b412 (microcosm#2147)

The PUF donor aging of microcosm#2147 anchors more donor columns on Table 1.4
lines that Chronicle added after `00151520`. The US feed and the county facts
move to Chronicle main `b3e7b412` (the merge of PolicyEngine/chronicle#497,
17 December 2026; 13 merges after `00151520`, with no change of
`pyproject.toml` or `uv.lock`).

- **What Chronicle changed.**
  - chronicle#474 and chronicle#497: Table 1.4 reads seven more all-returns
    lines, amount and returns, for tax years 2020 to 2023: tax-exempt
    interest, total pensions and annuities (chronicle#474), taxable refunds
    of state and local income taxes, the net gain and the net loss from the
    sale of property other than capital assets (Form 4797), total Social
    Security benefits and the student loan interest deduction
    (chronicle#497). chronicle#497 leaves out the educator expense and
    health savings account deductions: the IRS marks some of their cells
    "**", combined with another cell to prevent disclosure.
  - chronicle#464: the Census PEP national single-year age package adds the
    age 0 row (microcosm#1888).
  - The other merges change no row of the scope.
- **Scope.** The same 1,200 pairs and 79 package runs: the new rows are in
  record sets that the scope already holds. The commit and the last sentence
  of the rule move.
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `b3e7b412`, with no network: 83,816 rows, 368,075,884 bytes,
  all on `chronicle.consumer_fact.v5`, `facts_sha256` `cff73fb0…`, in about
  17 minutes. Two builds gave the same bytes, the second from the committed
  scope (`d7277626…`). Give the Chronicle command
  `--python 3.13` (`uv run --frozen --offline --python 3.13 chronicle`): on
  the fresh checkout `uv` took Python 3.15, for which `pydantic-core` 2.41.5
  has no wheel, and its source build failed. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_b3e7b41.jsonl`.
  The county facts built at `b3e7b412` are byte for byte the earlier builds
  (`d5c7b63e…`, 180,326 rows): only the commit of their pin and the digest of
  their scope move.
- **The rows.** No row leaves and no value changes. 1,121 rows join: 1,120
  Table 1.4 rows (280 for each tax year from 2020 to 2023: the seven lines,
  amount and returns, over 20 AGI classes) and the national age 0 row. The
  other 3,440 rows of the four Table 1.4 record sets and the 19 rows of the
  national age record set differ only in `layout.record_set_spec_hash`, which
  no key reads.
- **The pair.** The compile refused the new feed at once: the Table 1.4
  tax-exempt interest rows are national totals of the concepts of the
  Historic Table 2 US rows (`irs_soi.tax_exempt_interest` and
  `irs_soi.returns_with_tax_exempt_interest`), so two targets took each of
  the two calibration cells. The declaration now names the Table 1.4 row as
  the control of the tax-exempt interest pair (amount and returns), as for
  the other Table 1.4 lines. The pair passed its concept check: one Chronicle
  concept over all returns, and the two tables within 3% in one tax year.
  The Historic Table 2 US row is 0.9914 (amount) and 0.9919 (returns) of the
  Table 1.4 row in tax year 2022, and 0.9755 and 0.9783 in tax year 2023 (see
  [US target nesting](us-target-nesting.md)).
- **The other six lines bind no target.** The register of SOI measures
  (`us/fiscal_target_registers.json`) gives them no model variable. The PUF
  donor aging reads the new lines as anchors (`us/puf_donor_aging.json`,
  [US PUF donor aging](us-puf-donor-aging.md)).
- **Parity resources.** Regenerated on the new feed: 31 compiled families and
  69 reviewed exclusions over 99 feed families, as before. The Table 1.4
  family has 4,560 rows (3,440 before) and the national age family 20 (19).
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds.
  `test_us_esi_premiums.py` follows
  `experiments/us-feed-b3e7b412/anchor_rows.json` as its last row-changing
  report.
- **The compile change**, from `tools/compare_us_target_registries.py`: the
  code before this change on the `00151520` district feed (`0211cf41…`)
  against the code after it on this feed, at the build year 2024
  (`experiments/us-feed-b3e7b412/registry_comparison.json`):

  | Source | Level | Before | After | Changed (ratio) | New | Gone |
  |---|---|---:|---:|---|---:|---:|
  | District file | district | 25,706 | 25,706 | 858 (1.022 to 1.025) | 0 | 0 |
  | Historic Table 2, state broad totals | state | 2,601 | 2,601 | 102 (1.022 to 1.025) | 0 | 0 |
  | Historic Table 2, US rows | country | 41 | 39 | 0 | 0 | 2 |
  | Table 1.4 | country | 33 | 35 | 0 | 2 | 0 |
  | Census PEP, national age | country | 18 | 19 | 0 | 1 | 0 |
  | 42 other groups | | 6,338 | 6,338 | 0 | 0 | 0 |
  | **Total** | | **34,737** | **34,738** | **960** | **3** | **2** |

  The 2 Table 1.4 rows of tax-exempt interest bind in place of the 2
  Historic Table 2 US rows. The 51 state rows of each measure take the
  pair's factor, 1.0251 (amount) and 1.0222 (returns), and the district rows
  follow their state rows (429 of each measure). The national age 0 row is a
  new target beside the 0 to 4 band, which microcosm#1888 asked for. `full`
  holds 34,738 targets and `national_state` 6,458 (6,457 before).

## The 2026-12-10 district re-pin: the district targets' tables at `00151520` (microcosm#1731)

The district targets of microcosm#1731 need three more kinds of rows: the
district file's AGI classes from $100,000 up, and the ACS 2024 1-year
district tables S0101 (age bands) and B11001 (households). Chronicle stays at
`00151520`, which carries all three; the scope adds their record sets, and
the US feed is built again from it. The county facts do not move.

- **Scope.** 1,200 pairs (759 before) and 79 package runs (77 before). The
  441 new pairs:
  - the district file's three AGI-class record sets from $100,000 up
    (`agi_100k_to_200k`, `agi_200k_to_500k` and `agi_500k_plus`, tax year
    2023), in the district file's run of 2023;
  - the 437 S0101 district age record sets, one for each district of the
    119th Congress, DC's seat and Puerto Rico's included;
  - the B11001 district households record set.

  The two ACS packages run at build year 2024 (the two new runs).
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `00151520`, with no network: 82,695 rows, 363,355,411 bytes,
  all on `chronicle.consumer_fact.v5`, `facts_sha256` `0211cf41…`. The tools
  expect it at
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_0015152_districts.jsonl`
  on the build host.
- **The rows.** No row leaves, and every row of the earlier feed is in this
  one byte for byte. 18,348 rows join: 2,616 of the district AGI classes
  (872 in each: 436 districts, returns and AGI), 7,866 S0101 rows (437
  districts, 18 bands each) and 7,866 B11001 rows (437 districts, 18 each).
- **The compile change**, from `tools/compare_us_target_registries.py`: the
  code before this change on the earlier feed (`6742db93…`) against the code
  after it on this feed, at the build year 2024
  (`experiments/us-feed-00151520-district-targets/registry_comparison.json`):

  | Source | Level | Before | After | Same | New | Gone |
  |---|---|---:|---:|---:|---:|---:|
  | District file, AGI classes | district | 0 | 2,574 | 0 | 2,574 | 0 |
  | 44 other groups | | 31,630 | 31,630 | 31,630 | 0 | 0 |
  | **Total** | | **31,630** | **34,204** | **31,630** | **2,574** | **0** |

  The 2,574 class rows are 429 districts for each class and measure; the
  seven at-large states leave, as for the all-income rows ([US target
  nesting](us-target-nesting.md), "One call over the SOI levels"). No other
  target moves. The comparison reads the national compile. The ACS local
  release's compile also holds the 7,848 S0101 bands (436 districts; Puerto
  Rico's 18 rows leave, since it has no state row) as shares of the Census
  Vintage 2025 state age groups ([US target nesting](us-target-nesting.md),
  "The district age bands"). No compile builds a target from a B11001 row.
  `full` keeps 34,204 targets and `national_state` 6,353, with its version.
  (The returns with itemized deductions of microcosm#1731 later took them to
  34,685 and 6,405, on the same feed; see [US target sets](us-target-sets.md).)
- **Parity resources.** Regenerated on the new feed.
  `census_acs.acs1_2024` (15,732 facts) is a new feed family, a reviewed
  exclusion `off_by_default`: the S0101 bands bind only in the ACS local
  release, and the B11001 rows nowhere yet. `irs_soi.congressional_district_2023`
  goes from 46,216 to 48,832 facts and stays compiled. The manifest has 29
  compiled families and 71 reviewed exclusions (70 before), over 99 feed
  families (98 before).
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds.
  `test_us_esi_premiums.py` follows
  `experiments/us-feed-00151520-district-targets/anchor_rows.json` as its
  sixth row-changing report.

## The 2026-12-10 re-pin: Chronicle 00151520 (microcosm#1760)

Max asked on microcosm#1760 for a re-pin that brings the packages of
PolicyEngine/chronicle#472 and #473 as fenced exclusions: the feed carries
their rows, and no target is built from them. Chronicle main was at
`00151520` (26 commits after `e24e290e`, with no change of `pyproject.toml`
or `uv.lock`). The US feed and the county facts moved there together.

- **What Chronicle changed.**
  - chronicle#463 (`f8c125dd`): Table 1.4 reads the all-returns lines of
    taxable interest, ordinary and qualified dividends and taxable income
    (amount and returns), for tax years 2020 to 2023, with the ids, concepts
    and labels of Historic Table 2.
  - chronicle#472 and chronicle#473: five US packages. They are USDA FNS WIC
    participation and costs and school food program costs (fiscal year
    2024), SSA OASDI Table 5.J1 (2024), and the HUD Picture of Subsidized
    Households, US and state (December 2024).
  - chronicle#468 and chronicle#469 are for New Zealand only. chronicle#471
    adds two raw source files with their pins, and no package.
- **Scope.** 759 pairs (705 and 54) and 77 package runs (72 and 5). The 54
  pairs are the record sets of the 2024 period of the five packages: 50 HUD
  record sets (24 US and 26 state, December 2024), the WIC costs and
  participation and the school food costs (fiscal year 2024; the two FNS
  packages run at build year 2025), and the SSA benefits by area (calendar
  year 2024). The scope keeps only their 2024 period. The Table 1.4 record
  sets were already in the scope.
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `00151520`, with no network: 64,347 rows, 276,426,680 bytes,
  all on `chronicle.consumer_fact.v5`, `facts_sha256` `6742db93…`. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_0015152.jsonl`.
  The county facts built at `00151520` are byte for byte the earlier builds
  (`d5c7b63e…`, 180,326 rows): only the commit of their pin and the digest
  of their scope move.
- **The rows.** No row leaves. 3,513 rows join: 2,652 HUD, 640 Table 1.4
  (160 for each tax year from 2020 to 2023), 208 SSA, 8 school food and 5
  WIC. The other 2,800 rows of the four Table 1.4 record sets differ only
  in `layout.record_set_spec_hash`, which no key reads.
- **The pairs.** The compile refused the new feed at once: the Table 1.4
  row of taxable interest is a national total over the state rows' own
  universe, beside the Table 4.3 control of the declared universe bridge
  ("declare it as the control of the pair"). The declaration now names the
  Table 1.4 row as the control of taxable interest (amount and returns),
  and five more pairs join under Table 1.4: ordinary and qualified dividends
  (amount and returns) and the returns with taxable income. Each pair passed
  its concept check: one Chronicle concept over all returns, and in one tax
  year the two tables agree within 1.7% (see [US target
  nesting](us-target-nesting.md)). The taxable income amount stays under
  Table 1.2: in tax year 2023 Tables 1.2 and 1.4 give one value
  (11,944,446,990,000 dollars), so the rule of one target for each cell keeps
  the Table 1.2 row and records the Table 1.4 row on it
  (`ledger_cell_also_given_by`).
- **Parity resources.** Regenerated on the new feed. The four new families
  are fenced reviewed exclusions, and no target is built from them:
  - `usda_fns.wic`: `input_side`. WIC receipt is a model input
    (`takes_up_wic_if_eligible`);
  - `usda_fns.school_food`: `deferred`;
  - `ssa_supplement.oasdi_estimated_benefits_paid`: `deferred`
    (microcosm#2003);
  - `hud.psh2024`: `deferred` (the us-data loader
    `db/etl_housing_assistance.py`).

  The us-data families `wic.national_summary` and `hud.housing_assistance`
  leave the list of families whose source the feed does not carry
  (`_SOURCE_ABSENT_US_DATA_FAMILIES`): the feed carries it now, fenced.
  `irs_soi.table_4_3` compiles no target now, so it is a `superseded`
  exclusion. The manifest has 29 compiled families and 70 reviewed
  exclusions (30 and 67 before), over 98 feed families.
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds.
  `test_us_esi_premiums.py` follows
  `experiments/us-feed-00151520/anchor_rows.json` as its fifth row-changing
  report.
- **The compile change**, from `tools/compare_us_target_registries.py`: the
  code before this change on the `e24e290e` feed (`db8c24db…`) against the
  code after it on this feed, at the build year 2024
  (`experiments/us-feed-00151520/registry_comparison.json`):

  | Source | Level | Before | After | Changed (ratio) | New | Gone |
  |---|---|---:|---:|---|---:|---:|
  | District file | district | 20,987 | 20,987 | 2,574 (1.002 to 1.02) | 0 | 0 |
  | Historic Table 2, state AGI rows | state | 1,422 | 1,422 | 1,014 (1.002 to 1.02) | 0 | 0 |
  | Historic Table 2, state broad totals | state | 2,550 | 2,550 | 357 (1.002 to 1.02) | 0 | 0 |
  | Historic Table 2, US rows | country | 46 | 41 | 20 (1.002 to 1.02) | 0 | 5 |
  | Table 1.4 | country | 26 | 33 | 0 | 7 | 0 |
  | Table 4.3 | country | 2 | 0 | 0 | 0 | 2 |
  | 39 other groups | | 2,307 | 2,307 | 0 | 0 | 0 |
  | **Total** | | **27,340** | **27,340** | **3,965** | **7** | **7** |

  The 7 Table 1.4 rows bind in place of the 5 Historic Table 2 US rows of the
  new pairs and the 2 Table 4.3 rows. The 51 state rows of each new pair
  take its factor (1.0045 to 1.0168), and the district rows of the four
  dividend measures follow their state rows (429 each). Taxable interest
  keeps its rows: its 51 state rows, 507 state slices and 10 US AGI bands of
  each measure, and its 429 district rows, move by the ratio of the new
  factor to the old, 1.0022 (amount) and 1.0202 (returns). `full` keeps
  27,340 targets and `national_state` 6,353.

## The 2026-12-10 merge: the Census Vintage 2025 state age groups at `e24e290e` (microcosm#1528)

Main pinned the Census Vintage 2025 state age groups of microcosm#1528 at
Chronicle `13294b93` (main's re-pin, below). This branch had moved the pin to
`e24e290e` and the SOI rows to tax year 2023 (the next two sections). The
merge keeps `e24e290e` and the scope of tax year 2023, and adds main's 51
pairs: Chronicle `e24e290e` carries the package of PolicyEngine/chronicle#417
too.

- **Scope.** 705 pairs (654 and main's 51) and 72 package runs. The package
  joins the 2024 runs.
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `e24e290e`, with no network: 60,834 rows, 258,044,749 bytes,
  all on `chronicle.consumer_fact.v5`, `facts_sha256` `db8c24db…`. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_e24e290_ty2023_age.jsonl`.
  The new suffix keeps the tax-year-2023 build (`…_ty2023.jsonl`,
  `b49adecb…`) beside it.
- **The rows.** Without the 816 new rows, the feed is the tax-year-2023 feed
  line for line and in order. The 816 rows are the ones of main's re-pin
  (`experiments/us-feed-census-age-bands/added_rows.json`): sixteen for each
  state and DC, the fifteen age groups and the all-ages total, all from
  source `census_pep` (`experiments/us-feed-e24e290e-census-age-bands/`).
- **The compile.** The national compile reads none of the new rows: `full`
  and `national_state` keep their counts and versions (27,340
  `0556df040b7f` and 6,353 `13c14c2ccffd`). The ACS local-area release's
  compile always holds the 765 age groups (`state_age_band_targets`), and its
  population tier takes each state's total from them, the newest Census
  estimate that the compile holds (decision 4 of microcosm#1760). Against the
  sum of the state's Vintage 2024 age rows, a state's total moves by -1.56%
  (District of Columbia) to +0.68% (New York), median -0.04%, and the US
  total by -0.03% (340,110,988 to 340,003,797 residents).
- **Parity resources.** Regenerated on the new feed
  (`tools/build_us_target_parity_manifest.py`, one compile). The feed-family
  inventory gains `census_pep.v2025` (816 facts), and the manifest gains its
  `off_by_default` reviewed exclusion: 30 compiled families and 67 reviewed
  exclusions (66 before). No other entry moves.
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds.
  `test_us_esi_premiums.py` follows
  `experiments/us-feed-e24e290e-census-age-bands/compare.json` as its fourth
  row-changing report, with the source `census_pep` and the namespace
  `census_pep.v2025.cy2024.state_resident_population_age_bands.`.

## The 2026-12-08 move to tax year 2023 (microcosm#1760)

Ruled on 8 December 2026. The feed stays at Chronicle `e24e290e`, and the
scope moves the IRS SOI state, US and district rows from tax year 2022 to tax
year 2023. Chronicle gives each of those packages a twin of tax year 2023
with the same measure ids. The national tables that control the state rows
(Publication 1304 Tables 1.1, 1.2, 1.4 and 2.1) are of tax year 2023, so a
state row and its national control are now of one tax year. The district
file of tax year 2023 is on the 118th Congress's plan, so the compile reads
the packaged 118th->119th crosswalk (sha256 `e3b65d94…`,
[the crosswalk page](../packages/microcosm-build/src/microcosm/build/us_runtime/data/CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK.md)).
The stacked multispine pool, which names its crosswalk by file and sha256, and
Route A's `block_v1` base keep the 117th crosswalk. Route A's `legacy` base
draws districts from the same file of tax year 2023, so its command passes the
118th crosswalk (microcosm#2113).

- **Scope.** 654 pairs (705 before). The pairs of tax year 2023 replace
  those of tax year 2022 for Historic Table 2 (the US record set and the 51
  state broad and 51 state EITC record sets), the four US rows of the state
  file (`state_2023`) and the district file (`congressional_district_2023`).
  The 51 state AGI-band record sets of tax year 2022 leave, because the
  pairs of tax year 2023 (in the scope since microcosm#940) carry the same
  measures.
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `e24e290e`, with no network: 60,018 rows (62,290 before), all
  on `chronicle.consumer_fact.v5`, `facts_sha256` `b49adecb…`. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_e24e290_ty2023.jsonl`.
  The district file of tax year 2023 has no EITC amount: Chronicle leaves
  out IRS column A59660, whose units are mixed (chronicle#449). The four
  EITC amounts by number of children are there, and they add up to the
  total.
- **County facts.** The county file of tax year 2023, the tax year of the
  state rows that the county rows nest in: 180,326 rows, `facts_sha256`
  `d5c7b63e…`, scope `40f31852…`. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/us-county-facts-e24e290-ty2023/`.
  Both county files have rows for the same 3,143 counties.
- **Exclusions and critical targets.** The 19 support exclusions of
  Historic Table 2 move to their cells of tax year 2023
  (`us/fiscal_target_registers.json`); each reason is about the support of
  the base data, which does not depend on the tax year. Each US critical
  target names the Historic Table 2 US row of both tax years, because a
  release carries one. Where a newer national table holds the level, the
  requirement also names its row (the earned income credit at Table 2.5, the
  taxable Social Security rows at Table 1.4), and a pinned-feed test holds
  every requirement to a `national_state` row (review of microcosm#2014).
- **Parity resources.** Regenerated on the new feed: 32 compiled families
  and 64 reviewed exclusions, as before. `irs_soi.historic_table_2` holds
  6,288 facts (8,124 before), and the district family holds 46,216 (46,652).
  Since one national row holds each column (fixes 1 and 3, ruled 4 December
  2026), `irs_soi.filing_season_week47` and `irs_soi.state_2023` compile no
  target, and the manifest lists them as reviewed exclusions: 30 compiled
  families and 66 reviewed exclusions.
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds
  (`experiments/us-feed-e24e290e-ty2023/anchor_rows.json`, the third
  row-changing report that `test_us_esi_premiums.py` follows).
- **The compile change**, from `tools/compare_us_target_registries.py`: the
  code before this change on the feed of tax year 2022 against the code after
  it on this feed, at the build year 2024
  (`experiments/us-feed-e24e290e-ty2023/registry_comparison.md`). "Renamed"
  is the same quantity at the same place under a new tax year:

  | Source | Level | Before | After | Changed, renamed or not (ratio) | New | Gone |
  |---|---|---:|---:|---|---:|---:|
  | District file, tax year 2022 | district | 21,306 | 0 | | 0 | 21,306 |
  | District file, tax year 2023 | district | 0 | 20,987 | | 20,987 | 0 |
  | Historic Table 2, state AGI bands | state | 1,320 | 1,422 | 1,218 (0.426 to 1.315) | 204 | 102 |
  | Historic Table 2, state rows | state | 2,652 | 2,652 | 2,652 (-4.58 to 49.4) | 0 | 0 |
  | Historic Table 2, state EITC | state | 510 | 510 | 510 (0.864 to 1.132) | 0 | 0 |
  | Historic Table 2, US rows | country | 50 | 50 | 50 (0.615 to 1.183) | 0 | 0 |
  | State file, US row of the EITC with three children or more | country | 1 | 1 | 1 (1.024) | 0 | 0 |
  | 42 other groups | | 1,814 | 1,814 | 0 | 0 | 0 |
  | **Total** | | **27,653** | **27,436** | **4,431** | **21,191** | **21,408** |

  - **The state AGI bands.** The package of tax year 2023 splits the top
    band of taxable interest at $1 million: 102 state rows of the
    `500k_plus` band leave and 204 rows of the `500k_to_1m` and `1m_plus`
    bands come. The 408 band rows of row 3 keep their names: they are shares
    of their state total, which is now the state's own total of tax year
    2023 times the national factor (0.952 to 1.050 of before). Every ratio
    below 0.64 is a taxable-interest row of the band under $1 (the lowest,
    0.426).
  - **The state rows** move by the state's own change between the two years
    over the nation's, and more where a value is small or near zero: New
    York's rental and royalty income changes sign, and the District of
    Columbia's is 49 times its value of tax year 2022. Hawaii's qualified
    dividends amount, the outlier of tax year 2022, is 0.41 of its value
    then.
  - **The district rows** are of another record set, so the tool shows them
    as gone and new. `experiments/us-feed-e24e290e-ty2023/match_district_rows.py`
    matches them by seat of the 119th plan and measure
    (`district_rows.json`): 20,871 rows are on both sides, with a median
    ratio of 0.998 (0.705 to 1.265 for 90% of them; rental and royalty
    income has the extremes, as at the state level). 435 rows are only
    before: the EITC amount (427) and the capital-gains amount of Arkansas
    and Iowa (8), whose states are outside the band in tax year 2023. 116
    rows are only after: Montana's two districts (98, at large on the 117th
    plan) and 18 rows of Hawaii, Utah and Washington, whose states were
    outside the band in tax year 2022.

  `national_state` goes from 6,347 to 6,449 (the 102 band rows), and so do
  the local surfaces with state rows.

## The 2026-12-07 re-pin: Chronicle e24e290e (microcosm#1760)

PolicyEngine/chronicle#461 merged as `e24e290e` (4 December 2026). The
Historic Table 2 US packages read the contributions deduction (`N19700` and
`A19700`, Schedule A line 14) at the US row of every AGI class, for tax years
2022 and 2023, with the ids, concepts and labels that Table 2.1 and the state
packages use. Between `13294b93` and `e24e290e` Chronicle main has only
chronicle#461 and two timestamp-anchor commits; the district packages change
in comments only. The US feed and the county facts moved there together.

- **Scope.** The same 705 pairs; only the commit moves. The scope holds
  `irs_soi.ty2022.historic_table_2.us` and no tax-year-2023 US record set, so
  the feed gains the 22 tax-year-2022 rows (two measures, 11 AGI classes) and
  none of tax year 2023.
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `e24e290e`, with no network: 62,290 rows (62,268 before), all
  on `chronicle.consumer_fact.v5`, `facts_sha256` `26655814…`. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_e24e290.jsonl`.
  The other 605 rows of that US record set differ only in
  `layout.record_set_spec_hash`, which hashes the whole record set and enters
  no key; no pin reads it. The county facts built at `e24e290e` are byte for
  byte the earlier builds (`67b0998a…`, 180,326 rows).
- **Parity resources.** Regenerated on the new feed: 32 compiled families and
  64 reviewed exclusions, as before; `irs_soi.historic_table_2` holds 8,124
  facts (8,102 before).
- **ESI anchor.** The three BEA B4923C rows are the same in both feeds
  (`experiments/us-feed-e24e290e/anchor_rows.json`, the second row-changing
  report that `test_us_esi_premiums.py` follows).
- **The compile change**, from `tools/compare_us_target_registries.py`: the
  code before this change on the `13294b93` feed against the code after it on
  this feed, at the build year 2024
  (`experiments/us-feed-e24e290e/registry_comparison.json`):

  | Source | Level | Before | After | Changed (ratio) | Gone |
  |---|---|---:|---:|---|---:|
  | Historic Table 2, US rows | country | 53 | 49 | 0 | 4 |
  | Historic Table 2, state rows | state | 2,601 | 2,601 | 306 (0.931 to 0.997) | 0 |
  | District file | district | 21,800 | 21,800 | 872 (0.931 to 0.971) | 0 |
  | 45 other groups | | 3,645 | 3,645 | 0 | 0 |
  | **Total** | | **28,099** | **28,095** | **1,178** | **4** |

  The national-to-state pass takes six more pairs under Table 2.1 (the
  charitable deduction, the limited state and local taxes deduction and the
  real estate taxes deduction; returns and amount; see [US target
  nesting](us-target-nesting.md)). Their Historic Table 2 US rows stop
  binding: the four of SALT and real estate taxes, and the two charitable
  rows that this feed brings, at once. The state rows of the three
  quantities take the factor, and the district rows of the charitable
  deduction follow it (SALT and real estate taxes have no district target).
  `national_state` goes from 6,197 to 6,295 targets: four US rows fewer, and
  the 102 charitable state rows, which a known gap held out, bind again.

## The 2026-12-08 re-pin on main: Census Vintage 2025 state age groups (microcosm#1528)

This is main's pin before the merge above.

microcosm#1528 binds the Census Vintage 2025 state population by age group as
ACS local-area calibration targets
([the state age groups note](us-acs-local-state-age.md)). Its compile reads
them from the pinned feed, so the feed has to carry them.
PolicyEngine/chronicle#417 added the package
`packages/census/pep_2025_state_age_bands` (`census-pep-2025-state-age-bands`),
and Chronicle `13294b93`, the commit of both pins, carries it. So this re-pin
moves no commit: the scope takes 51 pairs, the feed is rebuilt at `13294b93`,
and the county facts pin stays as it is.

The scope adds 51 pairs, one per state and DC, each the record set
`census_pep.v2025.cy2024.state_resident_population_age_bands.<ff>` at period
2024 and built at 2024, the package's own year. The scope has 756 pairs and
73 package runs; the package joins the 2024 runs.

Built at `13294b93` with `tools/build_us_chronicle_feed.py --skip-artifact`
(63,084 rows, 267,307,806 bytes, `facts_sha256` `9a5b1f96…`), and compared with the
feed of 30 November by `experiments/us-feed-agi-age-labels/compare_feeds.py`
(report in `experiments/us-feed-census-age-bands/compare.json`; the added
rows, with their source, in `added_rows.json`):

- the feed keeps all 62,268 rows of the 30 November feed: the same keys, and
  no field of any of them changes. Dropping the 816 new rows leaves that feed
  byte for byte and in order (`2e880fd3…`);
- it adds 816 rows, every one from source `census_pep`, in the 51 new pairs:
  sixteen per state, the fifteen age groups and the all-ages total. They are
  on `chronicle.consumer_fact.v5` like every other row, so the pin keeps its
  row contract and schema digest;
- compiled at 2024 as the release does, both feeds give the same 28,048
  targets in the same order, with no changed field, the same registry
  version (`129b1df58dee`) and the same `national_state` surface (6,146
  targets, `5d9b9a958936`). No `census_pep.v2025` fact compiles by default:
  `state_age_band_targets=True` binds the 765 age groups, adds no other
  target and changes none (28,152 to 28,917 in the ACS local release's
  compile; 28,048 to 28,813 since microcosm#1720, which drops the stale SOI
  premium tax credit rows from it), and the ACS local release reads the 51
  all-ages rows as state totals;
- the parity resources change in the feed digest, and the feed carries one
  new family (`census_pep.v2025`, 94 feed families). The generator
  declares it an `off_by_default` reviewed exclusion, so the manifest counts
  32 compiled families and 65 reviewed exclusions. The feed has no label
  variants, as before.

The B4923C anchor test (`test_us_esi_premiums.py`) follows this report after
the one of the 30 November re-pin: it names its listing, the source
`census_pep` and the namespace
`census_pep.v2025.cy2024.state_resident_population_age_bands.`.

The feed file keeps its name, `consumer_facts_us_13294b9.jsonl`: the name is
the Chronicle commit's. A copy of the 30 November build under that name has
the previous digest, and every reader of the pin refuses it by its digest, so
build the file again from the scope.

The feed holds no Vintage 2024 state total. Chronicle dropped those 51 rows
in PolicyEngine/chronicle#417, since Vintage 2025 publishes the same line
(PolicyEngine/chronicle#397), and the feed of 30 November is already past
that drop: the state record sets of `census_pep.v2024` hold 918 rows, 18 age
groups in each state and DC. The all-ages rows of Vintage 2025 are the feed's
only state totals.

An earlier form of this change (5 November 2026) pinned `e86a83bb`, one
cherry-pick of chronicle#417 on `41b2fb2b` (Chronicle branch
`feed/us-41b2fb2-pep-2025-state-age`, tag `microcosm-us-feed-1528-v1`). Main
never held that pin, and nothing in this repository reads the branch or the
tag.

## The 2026-11-30 re-pin: Chronicle 13294b93 (microcosm#1760)

PolicyEngine/chronicle#451 merged as `13294b93` (28 November 2026). It
removes the IRS congressional-district file's own state and US total rows
where another Chronicle package gives the same quantity, keeps the at-large
areas as district rows, and reads the district file's SALT and premium tax
credit from the right IRS columns. The same commit carries the vintage review
of chronicle#449 (true tax years, chronicle#117) and its source revisions.
The US feed and the county facts moved there together, on 30 November 2026.

- **Scope.** Today's record sets and tax years, 705 pairs (706 before), 72
  package runs. Nine record sets carry their true tax year at `13294b93`, so
  their pairs take it: the district file, the four `state_2022` US rows and
  the two IRA tables (TY2022), and the W-2 401(k) and designated Roth tables
  (TY2020). The TY2023 copy of the W-2 tips table goes, because its TY2020
  pair is in the scope. The JCT tax expenditures for 2024 are the
  fiscal-year record set `jct.tax_expenditures.fy2024`: the 44 references
  take the new ids, and the 11 values are the same. The district file's kept
  totals are in new record sets (`..._state_totals`, `..._us_total`) that the
  scope leaves out: no measure Microcosm binds needs them.
- **Build.** `tools/build_us_chronicle_feed.py --skip-artifact` from a clean
  checkout at `13294b93`, with no network: the packages' raw files are in the
  Chronicle repository. 62,268 rows, all on `chronicle.consumer_fact.v5`,
  `facts_sha256` `2e880fd3…`. Home:
  `~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_13294b9.jsonl`.
  The county facts built at `13294b93` are byte for byte the `3e9d3a0` build
  (`67b0998a…`, 180,326 rows).
- **What the compile needed** (microcosm#1760):
  - the District of Columbia's district is seat `98` (`1198`) at Chronicle, as
    at the Census Bureau; the district translation and the household district
    distribution read seat `98` at seat `00`, Microcosm's at-large convention;
  - the TY2023 state AGI-band package now carries taxable interest, and the
    scope holds no TY2023 national Historic Table 2 row, so those slices would
    displace the TY2022 rows and then be dropped by the stale-interest rebase.
    A slice that the rebase would drop no longer takes part in the
    newest-vintage selection, so the 810 TY2022 rows stay;
  - Historic Table 2 names the QBI deduction `qbi_amount`/`qbi_claims`; the
    two SOI measure maps take those ids, so its state rows are targets and the
    parents of the district rows;
  - a new register, `deferred_district_measures`, holds 14 district measures
    out of the compile: twelve would be new district targets (CTC, real
    estate taxes, taxable income, wages, and SALT and PTC, which read the
    right column now), and the district file's renamed mortgage interest
    (`mortgage_interest_paid_*`, column A19300) binds no variable under its
    new id. Table 2.1 keeps its national `interest_paid_deduction` target;
  - the restamp register is empty: no fact of the feed is restamped;
  - the district file has no US row, so the capital-gains share denominator
    of its rows is the sum of its own district rows (one file, each district
    one time, and each district of the current plan).
- **What moved.** The release compile: 31,748 to 28,116 targets;
  `national_state` 6,102 to 6,316 (+204 Historic Table 2 state rows of
  charitable contributions and the QBI deduction, +2 national QBI rows, +8
  Table 1.4 partnership and S corporation rows). The state SSI targets take
  SSA's own workbook: the pinned file's 51 state payment totals summed to more
  than its own US row. SNAP, BEA and Z.1 values move with chronicle#449's
  source revisions. The parity resources keep 32 compiled families and 64
  reviewed exclusions.
- **After the re-pin.** The national-to-state pass of microcosm#1760
  (decision 2, 1 December 2026) is not a part of the re-pin, and it moves
  these counts again: 28,116 to 28,101 and 6,316 to 6,301. Fifteen national
  SOI rows stop binding beside a newer Publication 1304 row, and the state
  rows of those quantities take the level of the newer row
  ([US target nesting](us-target-nesting.md), "National to state"). One
  group of rows that the re-pin brought in cannot be met together with the
  only national row of its quantity, and `national_state` holds it out: the
  102 Historic Table 2 state rows of the charitable deduction.
  `national_state` then has 6,199 targets ([US target
  nesting](us-target-nesting.md), "Three Schedule A items under Table
  2.1"). The re-pin of 7 December 2026 retired the hold-out.

### The compile change, by source

A review of the change asked for this account, so that a reader can see that
no row left by accident. It compares two compiled registries at the build
year 2024: the code before the re-pin (`b4c276c23`) on the feed of `41b2fb2`,
and the code of microcosm#1760 on the feed of `13294b93`. Rows are grouped by
their source and their level.

**The release compile (`full`): 31,748 to 28,116 at the re-pin.**

| Source | Level | Before | After | Change | Reason |
|---|---|---:|---:|---:|---|
| District file | district | 22,672 | 21,800 | -872 | 52 measures to 50, for the same 436 districts. The two measures of the interest paid deduction left. The file's column A19300 is mortgage interest paid, so Chronicle now names it `mortgage_interest_paid_*`, and it binds no variable until its variable is decided |
| District file | state | 2,601 | 0 | -2,601 | 51 measures for 51 states. chronicle#451 removes the district file's own state rows. The parent of a district row is the Historic Table 2 state row (ruled 27 Nov 2026) |
| District file | country | 49 | 0 | -49 | chronicle#451 removes the district file's own US rows |
| Historic Table 2 state rows that stood in for a district | district | 324 | 0 | -324 | 36 measures for 9 areas: Alaska, Delaware, the District of Columbia, North Dakota, South Dakota, Vermont, Wyoming and the two districts of Montana. The old district file had no district row for a state with one district in its plan, so the district translation made one from the Historic Table 2 state row. The file now holds these areas as district rows, and no stand-in is made |
| Historic Table 2 | state | 2,397 | 2,601 | +204 | 4 measures for 51 states, new in Chronicle's state package: the charitable deduction and the QBI deduction, amounts and returns |
| Historic Table 2 | country | 65 | 67 | +2 | The two US rows of the QBI deduction |
| Publication 1304 Table 1.4 | country | 18 | 26 | +8 | Partnership and S corporation net income and net loss, amounts and returns, new in the package |
| Every other source and level (36 groups) | | 3,622 | 3,622 | 0 | The same count in each group. 13 rows have a new id and the same value: 11 JCT rows (`cy2024` to `fy2024`), the Social Security tips row (stamped tax year 2020, its true year) and one `state_2022` EITC row (stamped 2022) |
| **Total** | | **31,748** | **28,116** | **-3,632** | |

The 14 deferred district measures (6,104 rows in the feed) are not a
removal of 6,104 rows. Twelve of them are new in the district file (5,232
rows): the old feed did not hold them, so they were never compiled, and they
do not enter this count. The other two are the mortgage interest measures
(872 rows), which are the -872 of the first line.

**After the re-pin: 28,116 to 28,101.** The national-to-state pass stops 15
national rows from binding: 14 Historic Table 2 US rows (67 to 53) and the
`state_2022` copy of the US return count.

**The production national mode (`national_state`): 6,102 to 6,199.** Rows
are matched by their id.

| | Targets | What they are |
|---|---:|---|
| The same id and the same value | 4,817 | |
| A new id and the same value | 13 | The 11 JCT rows, the tips row and the `state_2022` EITC row above |
| The same id and another value | 1,257 | 714 state rows of the 14 quantities of the national-to-state pass (0.978 to 1.122 of the old value); 408 state AGI band rows that follow their state total (1.004 to 1.006); 102 state SSI rows on SSA's own workbook (0.77 to 1.58); 28 state and 2 national SNAP rows, 2 BEA rows and 1 Z.1 row, with the source revisions of chronicle#449 |
| New | 112 | 102 Historic Table 2 state rows of the QBI deduction, the 2 US rows of the QBI deduction and the 8 Table 1.4 rows |
| Gone | 15 | The 15 national rows of the national-to-state pass |

So 4,830 of the 6,102 targets of the old surface have the value they had.
A comparison of a build on this feed with a build before it can use them to
tell a side effect from the new feed.

## The 2026-11-03 re-pin: Federal Student Aid loan portfolio tables (microcosm#1074)

microcosm#1357 binds Federal Student Aid's loan portfolio tables as
calibration targets in builds that carry the imputed federal student loan
balances (`--scf-education-debt`). Its compile reads them from the pinned
feed, so the feed has to carry them. PolicyEngine/chronicle#347 added the
six `packages/ed_fsa` packages to Chronicle main. The pin moved from
`a9026cc` to `41b2fb2b864a28c0eda03322b77a97ef147dfa3c` (Chronicle branch
`feed/us-a9026cc-ed-fsa-1103`, tag `microcosm-us-feed-1074-v1`), which is
`a9026cc` plus a cherry-pick of chronicle#347's commit `4448a7c96` and
nothing else, not Chronicle main. That commit also adds a Census ACS S1501
state package and changes `chronicle/source_package.py` and
`chronicle/sources/rows.py`; the scope leaves the ACS package out.

The scope adds 66 pairs, one per (record set, period) the six packages emit:
each record set has one quarter-end month, 2025-12, 2026-03 or 2026-06. All
66 are built at 2026, the only year the packages' manifests carry a file
for, so 2026 is the earliest emitting year for the 2025-12 pairs and the own
year for the rest. The scope has 706 pairs and 72 package runs; the six
packages join the 2026 run.

| Package | Pairs | Rows |
|---|---:|---:|
| `packages/ed_fsa/dl_portfolio_by_repayment_plan_fy2026_q3` | 36 | 227 |
| `packages/ed_fsa/portfolio_by_age_fy2026_q2` | 4 | 24 |
| `packages/ed_fsa/portfolio_by_debt_size_fy2026_q2` | 4 | 36 |
| `packages/ed_fsa/portfolio_by_loan_type_fy2026_q3` | 12 | 42 |
| `packages/ed_fsa/portfolio_by_location_fy2026_q2` | 1 | 108 |
| `packages/ed_fsa/portfolio_summary_fy2026_q3` | 9 | 24 |

Built at `41b2fb2b` with `tools/build_us_chronicle_feed.py --skip-artifact`
(40,642 rows, `facts_sha256` `1d45a89c…`), and compared with the `a9026cc`
feed by `experiments/us-feed-agi-age-labels/compare_feeds.py` (report in
`experiments/us-feed-ed-fsa/compare.json`; the added rows, with their
source, in `added_rows.json`):

- the feed keeps all 40,181 `a9026cc` rows: the same keys, and no field of
  any of them changes. Dropping the 66 new pairs' rows leaves #1343's feed
  byte for byte and in order (`4d89e4a4…`);
- it adds 461 rows, every one from source `ed_fsa`, in the 66 new pairs;
- compiled at 2024 as the release does (packaged CD crosswalk, age targets,
  Medicaid substitutions), both feeds give the same 33,250 targets in the
  same order, with no changed field, the same registry version
  (`b8d571e91c22`) and the same `national_state` surface (6,102 targets,
  `3aa2a0830e7d`). No `ed_fsa` fact compiles by default: microcosm#1357's
  `student_loan_targets=True` binds 136 of the 461, and nothing else binds
  any;
- the parity resources change in the feed name and digest, and the feed
  carries 11 new families (`ed_fsa.*`, 93 feed families). The generator
  declares them `off_by_default` reviewed exclusions under one fence for the
  `ed_fsa` namespace, so the counts are 32 compiled and 64 reviewed
  exclusions. The feed's label variants are unchanged (only `age` =
  `age_20` and `age_21`).

**The schema stamp stays v3.** Every row, old and new, carries
`chronicle.consumer_fact.v3`: the exporter at this commit stamps every row
with one constant (`CONSUMER_FACT_SCHEMA_VERSION`,
`chronicle/consumer_contract.py:35`, the last entry of
`CONSUMER_FACT_ROW_CONTRACTS`, `chronicle/epoch.py:171-176`), and it ends at
v3. The session that cut the commit found that chronicle#347's export at its
merge commit `acbedb5` stamps the same rows v4, that v4 entered Chronicle
main in `0ec21e5`, which would restamp every feed row v4, and that apart from
the stamp all 461 `ed_fsa` rows are that export byte for byte (Chronicle
branch `hub-notes/ed-fsa-feed-cut-1103`, `notes/ed-fsa-feed-cut-1103/NOTES.md`).
The 244 rows of microcosm#1357's test fixture match this feed's rows the
same way.
So the pin keeps `consumer_fact_schema_versions: ["chronicle.consumer_fact.v3"]`,
and `consumer_fact_schema_sha256` stays `bdb51e2a…`: Chronicle's
`policyengine_chronicle/schemas/consumer_fact.v3.schema.json`, the file
whose bytes that field hashes (`policyengine_chronicle/schema.py:59-70`), is
identical at `a9026cc` and `41b2fb2b`. The US loader carries a row's stamp
without checking it (`ledger_artifact.py`, `_load_fact_rows`); since
microcosm#1509 the release tool and the target-parity tool check the stamps
against the pin (see "A re-pin onto a newer row contract").

The B4923C anchor test follows the committed re-pin reports to the pin
(`test_us_esi_premiums.py`). A report may now add rows when it names a
listing of the keys it adds, the one source they all come from and the
record-set namespace they all sit in (`ed_fsa.` here); added rows from any
other source or in any other namespace, or rows added without a listing,
still fail it. The test declares the namespace rather than reading it from
the source, because a source's record sets need not sit in a namespace of
its name.

The feed's home on the build machine is
`~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_41b2fb2.jsonl`.

## The 2026-10-27 re-pin: one label per dimension value (microcosm#1343)

The `cf9ece2` feed labelled three dimension values two ways, so compiled
targets that select the same value id showed it under two names. Each value
now carries the one wording microcosm#1343 chose:

| Dimension = value | Before (package) | After |
|---|---|---|
| `us:statutes/26/62#adjusted_gross_income` = `under_1` | "No adjusted gross income and deficit" (`soi-filing-season-week47-2024-eitc-total`, the IRS column header); "No adjusted gross income" (seven other IRS SOI packages) | "No adjusted gross income" |
| `us:statutes/26/62#adjusted_gross_income` = `all` | "All returns" (`soi-historic-table-2`, `soi-table-1-1`); "All returns, total" (`soi-table-1-2`, `-1-4`, `-2-1`, `-4-3`) | "All returns, total" |
| `age` = `85_plus` | "Age 85 and over" (`census-pep-2024-national-age-sex`); "Age 85 plus" (`census-pep-2024-state-age-sex`) | "Age 85 plus" |

The pin moved from `cf9ece2` to `a9026cc`, a commit that is `cf9ece2` plus
three label-only commits (Chronicle branch `feed/us-cf9ece2-agi-age-labels`,
tag `microcosm-us-feed-1343-v1`), not Chronicle main. The three commits were
first written on `51aa40f` (branch `feed/us-51aa40f-agi-age-labels`, head
`9b91e8b`, never pinned on main); after microcosm#1189 moved the pin to
`cf9ece2`, they were cherry-picked onto it without conflicts, since they and
`cf9ece2`'s two commits change different files:

- the week-47 change of PolicyEngine/chronicle#377 (`6d74e42`), without the
  `build-bundle` label check that PR adds;
- `soi-historic-table-2` and `soi-table-1-1` relabel their `all` rows. Table
  1.1's row had no `expected_row_header`, so its row-header check compared the
  label with the IRS text in cell A10; the row now names that text
  ("All returns") explicitly, so the check is unchanged. Chronicle's tests
  that pin Table 1.1's `record_set_spec_hash`, the checked-in consumer fact
  sample built from its first rows, and that sample's pinned digest move
  with it; at `a9026cc` they pass unchanged from the `51aa40f` branch;
- `census-pep-2024-national-age-sex` relabels its `85_plus` row.

Every package's checks of the publisher's text (row and column headers,
guard cells, the single-year age sequence) are unchanged.
`soi-historic-table-2-state-broad-2022` keeps "All returns" for `state` =
`all` (chronicle#267): that is the `state` dimension, which no other feed
package labels. The feed still labels `age` = `age_20` and `age_21` two ways
(Census population projections and ACS B01001), but no compiled target
selects those values; they are outside this change.

Built at `a9026cc` from the same 640 scope pairs (only the scope's
`source_commit` changes), and compared with the `cf9ece2` feed by
`experiments/us-feed-agi-age-labels/compare_feeds.py` (report in
`compare.json`):

- the feed keeps the same 40,181 `aggregate_fact_key`s and every value,
  key and constraint, including the three B4923C facts. 816 rows change, in
  six record sets, and only in label fields and `layout.record_set_spec_hash`,
  which covers row labels: the value label and `layout.groupby_value_label`
  on 66 rows (2 `under_1`, 63 `all`, 1 `85_plus`), and the hash on every row
  of the six record sets;
- compiled at 2024 as the release does (packaged CD crosswalk, age targets,
  Medicaid substitutions), both feeds give the same 33,250 targets in the
  same order with the same values. 50 targets change, each only in its
  hierarchy dimension's `value_label` and its
  `metadata["ledger_layout_groupby_value_label"]`: 2 `under_1`, 47 `all`,
  1 `85_plus`. The registry version moves from `dde00e855af8` to
  `b8d571e91c22` and the `national_state` surface (6,102 targets) from
  `3fad14f85468` to `3aa2a0830e7d`, because the version hashes the
  hierarchy labels;
- no dimension value in the compiled targets carries two labels any more;
- the parity resources change in the feed name and digest, and the
  feed-family inventory gains `dimension_value_label_variants`: every
  dimension value the feed labels more than one way, with its labels. On
  this feed that is only `age` = `age_20` and `age_21`. The generator writes
  it from the feed, and `test_us_chronicle_feed.py` checks the committed
  listing in CI, where the label test above skips for want of the feed. A
  later re-pin built on a Chronicle commit without the three label commits
  lists those values again and fails there. The family counts are unchanged:
  32 compiled, 53 reviewed exclusions, 82 feed families;
- the same tool, run at `cf9ece2` with that commit's scope file, reproduced
  its `054e5684…` byte for byte.

These are the same row and target changes the label commits made on the
`51aa40f` feed (`965a29ac…` to `e477e04a…`, 21 October 2026).

Chronicle main (`272c987`, 25 October 2026) still has all three old
labels in these packages. PolicyEngine/chronicle#377 gives the three values
the same wording on main through its label register
(`chronicle/dimension_values/canonical_labels.json`); until it merges, a
re-pin onto main (#1030) must carry these labels or lose them.

## The 2026-10-11 re-pin: BEA private group health insurance (microcosm#454)

Decision d1317 made BEA NIPA Table 7.8 line 17 (series B4923C) the scale
anchor of the `meps_esi_premiums` stage (`docs/us-esi-employer-premiums.md`)
and asked for the feed to carry the banked fact. The pin moved from `51aa40f`
to `cf9ece2`, a commit that is `51aa40f` plus two commits (Chronicle branch
`feed/us-51aa40f-esi-b4923c`, tag `microcosm-us-feed-454-v1`), not Chronicle
main:

- The digit-text guard match from Chronicle main's `aa3e4de3`, and nothing
  else from that commit. BEA's Section 7 workbook writes its year headers as
  text (`'2024'`), and at `51aa40f` no guard could match them. Only a guard
  that used to fail can pass, so every package that built before builds the
  same cells.
- The `bea-nipa-private-group-health-insurance` package as
  PolicyEngine/chronicle#331 merged it to main, with its concept evidence
  (BEA's estimates cover active and retired employees). The test file drops
  main's artifact-year restamp test, whose guard (chronicle#292) postdates
  this base, and the package is not added to the US poverty hard-target
  coverage contract, as on main.

The scope adds three pairs, `bea_nipa.cy<year>.private_group_health_insurance`
for 2023, 2024 and 2025, each built at its own year (640 pairs, 66 package
runs). Built at `cf9ece2`:

- the feed keeps all 40,178 `51aa40f` rows byte for byte (joined on
  `aggregate_fact_key`) and adds exactly the three B4923C facts: $923,195M,
  $977,034M and $1,027,929M, each from `Section7All_xls.xlsx` (sha256
  `de1c34e3…`);
- compiled at 2024 with the packaged CD crosswalk and the Medicaid
  substitutions, with target aging on and again with it off, the registry is
  the same ordered list of targets on both feeds, name, value and metadata
  (33,250 targets with aging on). B4923C is not compiled into a target: the stage scales to it,
  and whether to calibrate the column is decision d1264. The target-parity
  manifest lists it as a `deferred` reviewed exclusion (82 feed families, 32
  compiled, 53 reviewed exclusions; it was a source-absent family before);
- two independent rebuilds gave the same `facts_sha256`.

The comparison scripts and their reports are in
`experiments/us-esi-454/feed-repin/`. The release tool now refuses a feed
whose B4923C values differ from the stage's pinned anchor
(`us_esi_premiums_anchor_feed_mismatches`); a diagnostic run under
`--allow-unpinned-feed` continues, records the check as failed and waived, and
records the difference in `esi_premiums.json` (in the report, for a dry run).
A run with `--checks report` also continues and records it as a failure. The
release tool's `--allow-esi-premium-gaps` went in 2.1 · 4. A later re-pin that changes other rows
(microcosm#1192 re-dates the W-2 item facts) must carry the three B4923C
pairs and redo the row comparison against its own previous feed.

## The 2026-10-04 re-pin: TY2023 state AGI bands (microcosm#940)

The state x AGI-band targets of #940 need the TY2023 Historic Table 2 state
file, whose $500k-$1M and $1M+ classes are separate facts
(PolicyEngine/chronicle#291). The pin moved from `c5e5bf8` to `51aa40f`, a
commit that is `c5e5bf8` plus only that package (Chronicle branch
`feed/us-c5e5bf8-state-agi-2023`, tag `microcosm-us-feed-940-v1`), not to
Chronicle main:

- At Chronicle main the artifact-year restamp guard (chronicle#292) stops
  building the TY2022 and TY2020 files at `--year 2023`, so ten scoped pairs
  (the congressional-district file, the W-2 tips and 401(k) items, the IRA
  tables, the `state_2022` US rows) produce no row, and chronicle#304 renames
  the Historic Table 2 and district-file capital-gains concepts. Adopting
  those is microcosm#1030's re-pin and needs its own decisions.
- Built at `51aa40f`, the feed keeps all 39,158 `c5e5bf8` cells with equal
  values and no changed field, and adds exactly the 1,020 TY2023 state AGI
  cells (`irs_soi.ty2023.historic_table_2.state_agi.<st>`, 51 new scope
  pairs). Compiled at 2024 with the packaged CD crosswalk, aging and the
  Medicaid substitutions, every target other than the state AGI bands is
  identical on both feeds, name, value and metadata; the bands go from 306
  TY2022 rows to 408 TY2023 rows. The comparison script and its report are in
  `experiments/940-state-agi-bands/feed-repin/`.
- A later re-pin to Chronicle main carries the 51 pairs over: chronicle#291
  adds the same package to main.

## Why the feed moved (2026-09-18)

`_validate_chronicle_hierarchy_labels`
(`packages/microcosm-build/src/microcosm/build/ledger_targets.py`) requires
exactly one Chronicle-owned label for every dimension a target selects on and
refuses to substitute the identifier. The previous pin,
`consumer_facts_buildn_v9_4.jsonl` (`b3c08356…`, cut 23 July 2026), carries
no `dimension_labels`, so target compilation on main refused it. Chronicle
main has written the labels since its #267 (14 September 2026); this pin is
the first labelled US export.

## The pin

| Field | Value |
|---|---|
| Chronicle commit | `54378082153bd53c80a3edb230e3bab53cd5372d` (Chronicle main) |
| Feed file | `consumer_facts_us_5437808.jsonl`, 85,124 rows, 373,611,386 bytes |
| `facts_sha256` | `3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e` |
| Consumer fact schema | `chronicle.consumer_fact.v5`, schema file sha256 `acd33a09…` |
| Scope | 1,252 (record set, period) pairs in 80 package runs over build years 2020 to 2029 |
| `scope_sha256` | `908f35d6d869e85b96480c44600cfe3086bca19bf52a407ac10eb4ef0db3787d` |
| Consumer artifact | none: built with `--skip-artifact`, a bare feed (`manifest_sha256` and `artifact_schema_version` are null; see below) |

The previous pins were `b3e7b412fafea1b480a7741db7e59079f85ea02f` with the
S1501 state tables (`consumer_facts_us_b3e7b41_s1501.jsonl`, 84,224 rows,
369,868,113 bytes, `facts_sha256` `7aaf816b…`, 1,251 pairs, 80 runs),
the same commit without them
(`consumer_facts_us_b3e7b41.jsonl`, 83,816 rows, 368,075,884 bytes,
`facts_sha256` `cff73fb0…`, 1,200 pairs, 79 runs),
`00151520f356529d93725ccda1167d9fa2cb6454` with the
district tables (`consumer_facts_us_0015152_districts.jsonl`, 82,695 rows,
363,355,411 bytes, `facts_sha256` `0211cf41…`, 1,200 pairs, 79 runs), the
same commit without the district tables (`consumer_facts_us_0015152.jsonl`, 64,347 rows, 276,426,680
bytes, `facts_sha256` `6742db93…`, 759 pairs, 77 runs),
`e24e290e131a067b82c04b591c5d1378b341dcad` with the Vintage 2025 state age
groups and the scope of tax year 2023 (`consumer_facts_us_e24e290_ty2023_age.jsonl`,
60,834 rows, 258,044,749 bytes, `facts_sha256` `db8c24db…`, 705 pairs, 72
runs), the same commit with the
scope of tax year 2023 and no age groups
(`consumer_facts_us_e24e290_ty2023.jsonl`, 60,018 rows,
246,432,477 bytes, `facts_sha256` `b49adecb…`, 654 pairs, 71 runs), the same
commit with the scope of tax year 2022 (`consumer_facts_us_e24e290.jsonl`,
62,290 rows, 255,780,715 bytes, `facts_sha256` `26655814…`, 705 pairs, 72
runs), on main `13294b93baf9f18d347312827de2f95e8c14a62d` with the Vintage
2025 age groups (`consumer_facts_us_13294b9.jsonl`, 63,084 rows, 267,307,806
bytes, `facts_sha256` `9a5b1f96…`, 756 pairs, 73 runs), the same commit
without them (a file of the same name, 62,268 rows, 255,695,534 bytes,
`facts_sha256` `2e880fd3…`, v5, 705 pairs, 72 runs),
`41b2fb2b864a28c0eda03322b77a97ef147dfa3c`
(`consumer_facts_us_41b2fb2.jsonl`, 40,642 rows, 171,661,396 bytes,
`facts_sha256` `1d45a89c…`, v3, 706 pairs, 72 runs; tag
`microcosm-us-feed-1074-v1`), `a9026cc8f80307af0c4527fdb3779fab32ffad9f`
(`consumer_facts_us_a9026cc.jsonl`, 40,181 rows, 169,056,411 bytes,
`facts_sha256` `4d89e4a4…`, 640 pairs, 66 runs; tag
`microcosm-us-feed-1343-v1`), `cf9ece2e7be11158c21fdc4dd38b44d92db552f6`
(`consumer_facts_us_cf9ece2.jsonl`, 40,181 rows, 169,055,585 bytes,
`facts_sha256` `054e5684…`, the same 640 pairs and 66 runs; tag
`microcosm-us-feed-454-v1`), `51aa40fd28e2ca81937752515e773d123fecfb71`
(`consumer_facts_us_51aa40f.jsonl`, 40,178 rows, 169,038,757 bytes,
`facts_sha256` `965a29ac…`, 637 pairs, 63 runs; tag
`microcosm-us-feed-940-v1`) and, before it,
`c5e5bf8aa84960c1a200ee47303b19c953092d0f` (`consumer_facts_us_c5e5bf8.jsonl`,
39,158 rows, `facts_sha256` `b8543739…`, 586 pairs, 62 runs); the rest of
this document describes the 2026-09-18 rebuild unless it says otherwise.

The feed is too large for the repository. By default,
`tools/build_us_target_parity_manifest.py` looks for it at
`~/PolicyEngine/_buildh-runtime/inputs/consumer_facts_us_5437808.jsonl`.
The commands below regenerate it from the pinned Chronicle commit and scope.

## Scope rule

The feed keeps exactly the 586 (record set, period) pairs of the previous
pin, so the family surface the release parity gate reviews does not move in
this change: 32 compiled families and 52 reviewed exclusions before and after,
the same 81 feed families. Widening the feed to Chronicle's newer US packages
is a separate, deliberate change with its own compile-or-fence review per
family. Scoping by record set alone is wrong: it pulls extra Medicaid months
into the snapshot families.

`chronicle build-bundle` takes one `--year`, and some packages are
year-specific (IRS SOI Table 1.4 emits one tax year per run) while others
are year-independent (BEA NIPA emits the same rows for every year). The scope
file records one build year per pair: the pair's own period year when the
package emits the pair for that year, otherwise the earliest export year
that emits it. `experiments/us-chronicle-feed-repin/derive_scope.py` is the
one-time derivation, from the previous pin's pairs and the September
exports; the builder verifies every choice again and refuses a run that does
not emit its pair.

Whole-year bundles are not used: at this commit `build-bundle --year 2020`
and `--year 2021` exit 1 because `census-population-projections-2023` fails
its row criteria for those years, and a whole year takes about twenty
minutes where a targeted package run takes one or two seconds.

## Rebuild

```bash
uv run python tools/build_us_chronicle_feed.py --chronicle-root ~/PolicyEngine/chronicle --out /tmp/us-feed --replace --skip-artifact
```

The checkout must be clean at the scope's commit. The tool runs one
`chronicle build-bundle --year Y --source <package> …` per build year (ten
runs, 62 packages), reads each package's own `consumer_facts.jsonl`, keeps a
row only from the run its pair is scoped to, refuses a pair with no row or
two rows with one `aggregate_fact_key` and different bytes, sorts by
`aggregate_fact_key`, and writes `consumer_facts.jsonl` plus `receipt.json`
(commands, row count, digests). Measured 18 September 2026: 7 minutes 35
seconds; two independent runs gave the same `facts_sha256`, and `cmp` found
the files byte-identical. The same digest came out of the September scratch
assembly from whole-year bundles, so the targeted runs reproduce what the
whole bundles emit.

Then copy the feed to its home, regenerate the parity resources and run the
parity tests:

```bash
uv run python tools/build_us_target_parity_manifest.py
```

```bash
uv run pytest packages/microcosm-build/tests/engine_free/shared/test_release_target_parity.py packages/microcosm-build/tests/engine_free/us/test_us_chronicle_feed.py packages/microcosm-build/tests/engine_free/us/test_us_eitc_table_2_5_irs_reconciliation.py
```

`test_us_eitc_table_2_5_irs_reconciliation.py` runs its EITC checks in CI on a
fixture that copies the feed's 274 Table 2.5 and filing-season EITC rows byte
for byte. Its last test fails when a re-pin changes any of those rows, and that
test's docstring says how to refresh the fixture.

Then run the critical-target test on the new feed. CI does not set
`MICROCOSM_US_CHRONICLE_FACTS`, so CI skips this test, and a re-pin is when a
row that a critical requirement names can stop binding or get a new name:

```bash
MICROCOSM_US_CHRONICLE_FACTS=<new feed> uv run pytest "packages/microcosm-build/tests/engine_free/us/test_us_target_sets.py::test_pinned_feed_every_critical_requirement_matches_a_national_state_row"
```

The release gate and the publish contract refuse a release that has no row for
a requirement of `microcosm.data.us_critical_targets`. The release gate reads
the calibration diagnostics, so without this test the refusal comes only at the
end of a build (review of microcosm#2014).

Last, compare the compiled registry before and after the re-pin, target by
target (microcosm#1760). `write` compiles a registry as the pinned target-set
tests do; it uses only entry points that older checkouts also have, so the
"before" registry comes from a worktree of the code before the change, on its
own feed:

```bash
uv run --project <worktree before> python tools/compare_us_target_registries.py write --feed <feed before> --out before.jsonl.gz
```

```bash
uv run python tools/compare_us_target_registries.py write --feed <feed after> --out after.jsonl.gz
```

```bash
uv run python tools/compare_us_target_registries.py compare before.jsonl.gz after.jsonl.gz --out experiments/us-feed-<sha>/registry_comparison.json --markdown experiments/us-feed-<sha>/registry_comparison.md
```

The report (`microcosm.build.registry_comparison`) groups the targets by source
(the Ledger record-set spec) and level, and classes each one as the same, a
new value (with the range of the ratios), the same quantity under a new
period label, new or gone. Commit it with the re-pin, and explain each group
that moved in the re-pin's section of this page.

## What moved and what did not

Fact keys were re-derived between Chronicle generations (334 of 37,405
`aggregate_fact_key`s match), so the comparison joins on what identifies a
cell in the source table: record set, period, `layout.source_row_id` and
`layout.source_column_id`
(`experiments/us-chronicle-feed-repin/value_diff.py`, report in
`value_diff.json`).

- Every one of the previous pin's 37,399 cells is in the new feed with the
  same value: 37,399 shared, 37,399 equal, 0 different, 0 only in the
  previous pin.
- The previous pin carried 6 duplicate cells (`cbo.revenue_projection.ty2023`
  income by source, each twice); the new feed carries each once. That is why
  `cbo.revenue_projection` counts 24 rows where it counted 30.
- The new feed adds 1,759 cells the previous pin lacked, all in record sets
  the pin already had: IRS SOI Table 1.4 for tax years 2020, 2021 and 2022
  (578, 540 and 523), Table 1.1 for 2022 (76), Medicaid state enrollment for
  2024-12 and 2025-12 (20 each), W-2 Social Security tips for 2023 (2). Five
  feed-family row counts move accordingly: `irs_soi.table_1_4` 679 to 2,320,
  `irs_soi.table_1_1` 84 to 160, `cms_medicaid.state_enrollment` 475 to 515,
  `irs_soi.form_w2_social_security_tips` 4 to 6, `cbo.revenue_projection` 30
  to 24.
- The 15 `semantic_fact_key` matches whose values differed in an earlier
  comparison (`irs_soi.ty2022.historic_table_2.us`) are duplicate semantic
  keys, not revisions: on the cell join no shared value differs.
- Every row carries `dimension_labels`; the previous pin carried none.

Compiling the new feed through `compile_us_fiscal_target_registry(
target_period=2024, age_targets=True, packaged CD vintage crosswalk)` and
`apply_us_medicaid_enrollment_substitutions` gives 32,867 targets in 32
families in 11.9 seconds, every target with a hierarchy, against the July
register's 32,842. The previous pin cannot compile on main, so the two
registers are not compared target by target; the only input difference is
the added rows above, since every shared cell is equal.

**Erratum (23 September 2026, microcosm#956).** The added rows did move the
target surface. Two reviewed fences reopened, and the route A release
(`8f63bf000`) failed its zero-support and SOI Table 1.4 gates on the rows
that leaked:

- Twenty of the added Medicaid cells per month are direct
  `total_chip_enrollment` rows for exactly the twenty M-CHIP states that #321
  fences. The fence lived only in the combined-minus-Medicaid CHIP
  derivation, so the 2024-12 rows compiled as `chip_enrolled` targets (the
  2025-12 rows fall after the 2024 target period).
- The Table 1.4 cells for tax years 2020-2022 bypassed #564. Its four
  `other_income` exclusions were keyed to the ty2023 ids, so latest-vintage
  selection calibrated the ty2022 rows in their place.

The fix drops every CMS CHIP row for an M-CHIP state after latest-vintage
selection, scopes the #564 entries to every vintage, and makes the compile
refuse any other fallback to another vintage of an excluded cell unless the
id is a reviewed bypass (`US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES`).
`us_source_coverage.json` now records the concrete ids each rule drops or
allows (`fiscal_target_exclusion_receipt`). The one reviewed bypass was the
ty2020 W-2 Box 7 tips return count, which falls back past the #451 ty2023
exclusion. The route A remediation plan found it calibrated in the certified
parent `populace-us-2024-spm-receipts-20260923` too, and the committed
incumbent scorecard shows it at -52%
(`experiments/replacement_scorecard/incumbent_48b9d479.md`), so it is not a
re-pin effect. Decision d179 (25 September) ruled to enforce #451 at every
vintage: the ty2023 entry joined `US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS`,
and the bypass register is now empty.

On this feed, compiled as above and then narrowed with
`--target-surface national_state`, the surface diff is 24 targets removed,
none added and none changed: the 2024-12 CHIP rows for AK CA DC HI IL KY MD
ME MI MN NC ND NE NH NM OH OK SC VT WY, and the ty2022
`table_1_4.all.other_income_net_{income,loss}_{amount,returns}` rows. The
compiled register goes from 32,867 to 32,843 targets, and the
`national_state` surface from 5,719 targets (registry `d5f9d854fe11`) to
5,695 (`386fac439e77`). Decision d179 then removed the ty2020 tips return
count, the only change: 32,842 compiled targets and 5,694 in
`national_state` (`d315c75804ef`).

**Erratum (27 September 2026, microcosm#1035).** Row order changed too. The
new feed is sorted by the re-derived `aggregate_fact_key`s, and the
capital-gains rebase kept the first of two equal-period controls. The
congressional-district US row (TY2022 data stamped ty2023) now sorted ahead of
Table 1.4 ty2023. It took over the returns control and raised the 51 Historic
Table 2 state return counts from 12,289,836 to 29,599,604. The control is now
chosen by concept and period alone
([us-soi-capital-gains-concepts.md](us-soi-capital-gains-concepts.md)). The
counts are unchanged and `national_state` is `65e4dde11c83` on this feed. On
the 2026-10-04 `51aa40f` re-pin, whose capital-gains cells are identical, the
same 60 return counts move and `national_state` goes from `e1f9906bf0e0` to
`882f4764a248` at 6,102 targets.

**Follow-up (microcosm#1038).** On the `full` surface, the
congressional-district file's capital-gains rows are shares of its US row
scaled to the same control, and the US row retires (#1040). The package's
four mislabeled columns are dropped (#1224): N18425/A18425 (state and local
income taxes), read as the limited SALT deduction, and N85530/A85530
(additional Medicare tax), read as the premium tax credit. On the `51aa40f`
feed that leaves 31,784 compiled targets, all of them on `full`
(`6e1ac91262bc`). `national_state` keeps its 6,102 targets and values and
moves from `882f4764a248` to `84504a7afd57` only because its 102 Historic
Table 2 capital-gains rows now name their share denominator in
`soi_share_total_source_record_id`.

**On the `41b2fb2` feed** (25 November 2026), with microcosm#1035, #1038 and
#1030 merged together, the release compile keeps 31,748 targets (`full`
`4cc4cfb7a147`, from 33,250 at `bf021cdc9749`), and `national_state` keeps
6,102 at `4dfe25b1238a` (from `c698e70d33ce`).

- Besides the 1,466 specs above, 36 Historic Table 2 SALT and
  premium-tax-credit rows leave `full`. The crosswalk copies a state row to an
  at-large district only for a measure that the district file carries. Once
  the mislabeled columns are dropped before the crosswalk, the district file
  carries no SALT or premium-tax-credit rows, so the copies of those measures
  for the nine at-large districts go too. Each copy repeated its state row.
- In `national_state`, 52 values move. The 51 Historic Table 2 state
  net-capital-gains return counts move ×0.415203: they sum to 12,289,836
  against the national Table 1.4 target of 12,392,020, from 29,599,604. The
  W-2 Box 7 tips amount moves from $28,280,884,269 to $34,287,530,779.

The labelled feed exposed one latent defect in microcosm, fixed in this
change: `apply_us_medicaid_enrollment_substitutions` built Rhode Island's
substituted spec by cloning a neighbouring state's spec and kept that state's
hierarchy, so the substituted `TargetSpec` refused with a hierarchy whose
target id was not its own. `_substituted_hierarchy` now derives the
hierarchy from the template with the substituted state's geography, label
and target id, and the register entry carries a reviewed `state_name`
(`_geography_fallback_label` is UK-only, so the label cannot be derived from
the FIPS code).

## Restamped packages

Five Chronicle packages in this feed restamp their data: 26,893 observation
facts carry a later period than their publisher file describes. A Chronicle
package can pin one file with `artifact.artifact_year` and still render
`{year}` into its period, record ids and vintage from the build year. The
scope builds these five at 2023, so each emits its pinned file as `ty2023`.
PolicyEngine/chronicle#117 reported the congressional-district case in July.
microcosm#1030 found the other four, and PolicyEngine/chronicle#292 (merged
2026-09-28) refuses these builds at source. The `51aa40f` pin is `c5e5bf8`
plus one package, so it still carries all five.

| Package | File | Data year | Facts stamped ty2023 |
|---|---|---|---|
| `soi-congressional-district-2022` | `22incd.csv` | TY2022 | 26,880 |
| `soi-w2-statistics-2020` | `20in04w2all.xlsx` | TY2020 | 5 |
| `soi-state-2022` | `22in54us.xlsx` | TY2022 | 4 |
| `soi-ira-roth-contributions-2022` | `22in06ira.xlsx` | TY2022 | 2 |
| `soi-ira-traditional-contributions-2022` | `22in05ira.xlsx` | TY2022 | 2 |

The data years come from the files themselves: the title cells ("Tax Year
2020", "Tax Year 2022"), cell-for-cell equality with the ty2020 W-2 twins,
and the TY2022 county file for the congressional-district data.

**When it started.** The previous pin already carried 26,891 of these facts:
- every congressional-district, state and IRA row;
- the ty2023 W-2 taxpayer count, 401(k) and Roth 401(k) rows.

The 2026-09-18 re-pin added the other two: the ty2023 tips amount and return
count. These are the "W-2 Social Security tips for 2023 (2)" cells listed
under [What moved and what did not](#what-moved-and-what-did-not). Before
them, the only tips amount was the ty2020 row, which would have aged on the
chained SOI wages bridge from 2020. The previous pin cannot compile on main,
so that is read from the code, not observed. The restamped row won
latest-vintage selection and aged on the direct CBO ratio from 2023,
reaching $28.28B at 2024 instead of the $34.29B it gets aged from its data
year.

**What the compile does** (`us_runtime/source_vintage.py`). Two rules detect a
restamp:
- the fact's `source.source_sha256` is a registered file and its period is
  after that file's data year;
- its `source.raw_r2_key` names an earlier year than its period.

Each detected fact must match a reviewed `US_RESTAMPED_SOURCE_PACKAGES` entry,
or the compile refuses. For matching specs, the readings that aging and the
period contract use move to the data year:
- `source_period`;
- `uprating_to_period`, for specs rebased onto a restamped control;
- `uprating_from_period`, for a restamped row rebased as a share of a
  restamped total of the same package, stamp and data year (the total its
  rebase names in `soi_share_total_source_record_id`).

A share's `uprating_to_period`, where its aging starts, stays at the control's
period. The stamp cancels in row / total, and the level and its period are
the control's. Starting the aging at the data year instead would apply the
control's growth from the data year to its own period twice: for the
congressional-district capital-gains shares that microcosm#1040 proposes,
x0.761. Any other rebased restamp refuses the compile: one with no named
total, a truthful total, or a total from another package, stamp or data year.

The stamp is kept in `source_vintage_stamped_period` (and, for a share's
reading period, `uprating_from_period_vintage_stamped_period`). Values and
target names do not change. Two readings still see the stamp, because moving them would
change which fact wins:
- **Latest-vintage selection.** The compile refuses where a restamp would
  outrank a truthful fact dated after its data year.
- **The choice of a rebase control.**

A restamped fact inside an aging growth index is refused outright.

The key-year rule is exact for single-year IRS files. A multi-year release
keyed by its publication year can carry later columns: BEA's 2024-keyed
`SAINC.zip` has a 2025 column. A truthful build of such a column needs a
`US_LATER_PERIOD_OBSERVATION_EXEMPTIONS` entry.

**On this feed** (`51aa40f`), compiled as the release does:

- **`national_state`** keeps 6,102 targets, and its registry moves from
  `e1f9906bf0e0` to `61f5cac06310`. On `c5e5bf8`, before the 408 state
  AGI-band rows, it moved from `d315c75804ef` to `884bc45ef335` at 5,694; every
  figure below is the same on both feeds.
  - One value moves: the W-2 Box 7 tips amount, from $28,280,884,269 to
    $34,287,530,779 (+21.2%).
  - 53 specs change metadata only: 51 Historic Table 2 net-capital-gains
    return counts rebased onto the congressional-district US row, and the two
    `state_2022` counts. Counts do not age.
  - The 51 rebased counts now read `uprating_from_period` and
    `uprating_to_period` 2022: a same-year rescale of TY2022 shares onto the
    TY2022 CD file's total.
- **Full surface.** 13,176 congressional-district-file dollar targets age from
  TY2022 instead of 2023.
  - The 23 measures that age on the CBO AGI series (AGI, income tax, the EITC
    amounts, taxable interest, dividends, pensions, SALT and the rest) move
    +3.05%.
  - Net capital gains move -23.9%, because the SOI Table 1.4 chain records
    their TY2022 to TY2023 fall.
  - Qualified dividends (+8.4%) and Schedule C and partnership income (-0.5%)
    move mostly because their series changes: with no SOI bridge for them, the
    aging model falls back to the AGI chain from 2022.
  - These are changes relative to aging from the data year under the current
    series policy, not realized growth. Taxable interest rose ×2.35 from
    TY2022 to TY2023 in Table 1.4, far above the AGI link (#117).
- **Metadata only.**
  - 13,614 count specs change `source_period`: 13,612 CD-file counts plus the
    two `state_2022` counts above.
  - 9 more rebased counts are CD-classified and full-surface only.
- **No target.** The 401(k), Roth 401(k), IRA, `state_2022` AGI and EITC
  amount rows compile none.

`test_pinned_feed_restamp_register_matches_the_feed` checks the register
against this feed in both directions. It runs where the feed is present and
skips in CI. A re-pin on a Chronicle commit that stamps truthfully leaves
entries that match nothing, and the test fails until they are deleted. At that
re-pin the scope moves these pairs to their data years (`ty2022`, and `ty2020`
for W-2). IRS has also published TY2023 Historic Table 2 and IRA tables, which
would give true `ty2023` facts.

Two things needed a decision before that re-pin:

- **The Historic Table 2 capital-gains returns control.** The CD US row won a
  same-period tie on feed order. Stamped truthfully, it would lose to Table
  1.4 ty2023, which counts returns with a taxable net gain (a different
  population), and the 51 `national_state` counts would fall 58.5%. The 51
  state counts summed to 2.39× the national Table 1.4 target of the same
  compiled variable. Since microcosm#1036 (decision d468) the control is
  chosen by concept: no restamped row is a capital-gains control, and the
  60 control corrections above are gone.
- **`SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID`**, which names the `ty2023`
  record set. This one is still open.

One mis-stamp runs the other way and is out of reach of both rules.
`bea-regional-state-personal-income-components-2024` reads the 2024 column
under a `cy2023` stamp (416 facts). No target compiles from it, but
`bea_regional.state_wages_salaries` is a deferred parity family. Activating it
before chronicle#292 would calibrate 2024 wages as cy2023.

## The consumer artifact is refused at this commit

`chronicle build-consumer-artifact` validates every row against
`consumer_fact.v3`, whose `concept_alignment` object has required `authority`
since Chronicle `cafc583`. `build-bundle` at `c5e5bf8` emits 994 rows whose
`concept_alignment` has `relation: source_label` and no `authority`, in three
packages: `cms-medicaid-chip-monthly-enrollment-dataset` (515),
`census-b01001-female-age-2023` (468) and `jct-tax-expenditures-2024` (11).
So the artifact step refuses (`Consumer fact row 228 … failed schema
validation at 'concept_alignment': 'authority' is a required property`), and
this pin is a bare feed: `manifest_sha256` and `artifact_schema_version` are
null, and `load_us_chronicle_feed().is_bare_feed` is true.

What that means for releases: the `--base-h5` arm of
`tools/build_us_fiscal_refresh_release.py` accepts a bare
`consumer_facts.jsonl` (`--ledger-facts` with `--ledger-facts-sha256`); the
`--exact-k` arm requires `--ledger-manifest-sha256` and therefore an
artifact directory, and cannot use this pin until Chronicle either records
an `authority` for those alignments or relaxes the schema for
`source_label` relations. That is a Chronicle decision, tracked as
[PolicyEngine/chronicle#277](https://github.com/PolicyEngine/chronicle/issues/277);
the builder fails closed without `--skip-artifact`, and a later pin at a
commit that fixes it records the manifest digest in the same declaration.
