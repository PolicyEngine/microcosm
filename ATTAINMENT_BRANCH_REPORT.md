# December 16 release: education targets, two branches

Both branches start from `36d85b031e01b474348bd121de3048b219fbf05a`. Neither
carries this report. No national build was run, and no pull request was opened.

| Branch | Commit | S1501 cells |
|---|---|---:|
| `release/december-attainment-357` | `f972f046b7b70f17d6a00df829cb7f33dee22465` | 357 (seven classes) |
| `release/december-attainment-255` | `acb93c2a0867c5e5e58d08f766230bf7e087f011` | 255 (five classes) |

The first branch is three commits: `812ede2a` (Route A), `5ba33984` (the feed)
and `f972f046` (a shellcheck fix to the Route A port).
The second is one commit on top of it. The lock file, project files, engine
version, solver settings and seeds are the same as at the start commit.

## The facts feed

`tools/build_us_chronicle_feed.py --skip-artifact` built it in one run from a
clean checkout of PolicyEngine/chronicle at
`00151520f356529d93725ccda1167d9fa2cb6454`.

| | Predicted | Built |
|---|---|---|
| Rows | 64,755 | 64,755 |
| Bytes | 278,218,909 | 278,218,909 |
| sha256 | `525e2027…` | `525e2027db281968c78c999e03521c3dadd7b16dc4e395ff8a12009ce98f868d` |

The prediction holds exactly. The scope has 810 pairs in 78 package runs (759
and 77 before). Taking the 408 S1501 rows out gives the start commit's feed byte
for byte (64,347 rows, `6742db93…`).

The feed file is not in the repository (278 MB). Rebuild it with the command in
`docs/us-chronicle-feed-repin.md`; the builder needs about 20 GB of free disk.

## With the education option off, the 6,535 targets are the same

The repo's compile step runs without the base file or a build. The start
commit's code compiled its own feed, and each branch's code compiled the new
feed. All three used the release tool's surface selection (`national_state`) with the
Federal Student Aid targets on and the education option off.

| | Start commit | Branch 1 | Branch 2 |
|---|---:|---:|---:|
| Targets on the release surface | 6,535 | 6,535 | 6,535 |
| Registry version | `724b4c2c61f9` | `724b4c2c61f9` | `724b4c2c61f9` |
| Names not in the start commit's set, or missing from it | | 0 | 0 |
| Values that differ from the start commit's | | 0 | 0 |

Every field of every target is equal, and so is their order. The script and
result are on branch 1: `experiments/us-feed-00151520-s1501/release_surface.py`
and `release_surface.json`. The repo's own comparison tool also finds the same
27,392 targets in the default compile.

## With the option on

| | Branch 1 | Branch 2 |
|---|---:|---:|
| Targets added | 357 | 255 |
| Published S1501 rows counted, each once | 357 | 357 |
| Sum of the added targets | 235,910,719 | 235,910,719 |
| Sum of the published state totals | 235,910,719 | 235,910,719 |

The published rows also equal the 357 targets in the original receipt,
`experiments/receipts/297-cps-educational-attainment-s1501.json`.

## Choices I made

- **The Route A port leaves out more than the release tool.** It takes the
  `BASE_FROM_RUN` part of `route_a.sh` and its driver tests. It leaves out the
  source commit's README section, so I reworded one comment in the script that
  pointed there.
- **How a merged class is built.** Each merged target is the sum of its two
  published counts, through the compiler's existing `sum` operation. It refuses
  to compile unless it finds exactly two rows. The names are the ones S1501 uses
  for the same pairs in its 18-to-24 rows: `less_than_high_school_graduate` and
  `some_college_or_associates_degree`.
- **The completeness check.** It still requires every reviewed cell exactly once,
  now 255. If only the second row of a pair is in the feed, no target is built
  for that cell, and this check is what refuses it. The release tool runs it on
  every build with the option on.
- **Metadata on a merged target.** The compiler copies descriptive Ledger fields,
  such as the source record id, from one of the two rows. The class list, the
  value and both member fact keys are right.
- **The merge is recorded as still open** in `docs/us-fact-to-target.md`.
- **Changelog.** Branch 1 adds two fragments and edits the existing education one.
  Branch 2 edits that one again.
- **Evidence files.** Branch 1 adds `experiments/us-feed-00151520-s1501/`, as
  #2252 did. `test_us_esi_premiums.py` reads two of its files.

## Before a build uses either branch

- Set `FEED`, `FEED_SHA` and `FEED_BYTES` to the new feed. The defaults for the
  last two in `route_a.sh` name an older feed.
- Set `BASE_FROM_RUN` to the accepted run's directory, and give the new run its
  own `RUN_ROOT`.
- Add `--cps-educational-attainment` to `RELEASE_EXTRA_ARGS`. Without
  `--attainment-asec-source`, the release fetches the pinned ASEC archives from
  census.gov.
- These commits are not on `main`, so Route A refuses them unless
  `REQUIRE_ON_MAIN=0`.
- With the option on, the earlier run's compiled target frame will not match, so
  the release compiles its targets again.

## Tests

`<feed>` is the new feed file. All runs used Python 3.13 and
`uv sync --all-packages --locked --extra us`. Paths are under
`packages/microcosm-build/tests/engine_free/`. Each file ran as
`MICROCOSM_US_CHRONICLE_FACTS=<feed> .venv/bin/python -m pytest <path>`.

| File | Branch 1 | Branch 2 |
|---|---|---|
| `us/test_us_chronicle_feed.py` | 34 passed | 34 passed |
| `us/test_us_esi_premiums.py` | 222 passed | 222 passed |
| `shared/test_release_target_parity.py` | 42 passed | 42 passed |
| `us/test_route_a_driver.py` | 164 passed | 164 passed |
| `us/test_us_educational_attainment.py` | 37 passed | 44 passed |
| `us/test_us_fiscal_targets.py` | 260 passed | 260 passed |
| `us/test_us_fiscal_refresh_builder.py` | 558 passed | 558 passed |
| `us/test_us_target_sets.py` | 37 passed, 3 skipped | 37 passed, 3 skipped |
| `us/test_us_fiscal_target_registers.py` | 22 passed | 22 passed |
| `us/test_us_soi_congressional_district_vintage.py` | 52 passed | 52 passed |
| `us/test_us_cross_grain_coverage.py` | 9 passed | 9 passed |
| `us/test_us_certification_scores_against_national_release.py` | 10 passed | 10 passed |
| `us/test_us_spec_bundle.py` | 5 passed | 5 passed |
| `us/test_us_spec_engine_repin.py` | 18 passed | 18 passed |
| `shared/test_spec_engine_country_bundles.py` | 25 passed | 25 passed |
| `shared/test_spec_source_citations.py` | 145 passed | 145 passed |
| `shared/test_country_spec.py` | 150 passed | 150 passed |
| `us/test_us_chronicle_county_facts.py` | 48 passed | not run |
| `us/test_us_chronicle_child_environment.py` | 6 passed | not run |
| `us/test_us_soi_state_agi_bands.py` | 30 passed | not run |
| `us/test_us_eitc_table_2_5_irs_reconciliation.py` | 15 passed | not run |
| `us/test_us_acs_local_release_tool.py` | 418 passed | not run |
| `us/test_us_acs_local_sparse_cd.py` | 45 passed | not run |
| `us/test_us_acs_local_surface_bytes.py` | 2 passed, 3 skipped | not run |
| `us/test_us_release_gate_preflight.py` | 91 passed | not run |
| `us/test_us_target_nesting_county.py` | 11 passed, 3 skipped | not run |
| `us/test_us_target_nesting_district.py` | 11 passed | not run |
| `us/test_us_national_soi_nesting.py` | 60 passed | not run |
| `us/test_us_cross_grain_declarations.py` | 68 passed | not run |

The skipped tests need files I don't have: the PUMA ladder or the county facts.
Some tests also look for the feed at the default path in
`tools/build_us_target_parity_manifest.py`, so I linked it there. The Route A
file ran with shellcheck 0.12.0 installed; its shellcheck test skips without it.

The Route A file and the first two checks below ran on the final commits. The
other runs came before the shellcheck fix, which changes only `route_a.sh`.

Checks, on both branches:

| Command | Branch 1 | Branch 2 |
|---|---|---|
| `python tools/repin_us_spec_engine_contracts.py --check` | exit 0 | exit 0 |
| `python tools/repin_us_pool_engine_contracts.py --check` | exit 0, "contracts are current" | exit 0, "contracts are current" |
| `python tools/spec_engine_coverage.py --check` | exit 0, 52,342 of 52,342 fields | exit 0, 52,342 of 52,342 fields |
| `ruff check .` | passed | passed |
| `python tools/ci_test_plan.py verify` | ok | ok |

`python tools/ci_test_plan.py verify-workflow` also passed on branch 1. I took
"both spec-engine pin checks" to mean the first two, and ran the third as well.

Three problems came up on the way:

- The first test run on branch 1 failed two tests. They expected 68 reviewed
  exclusions, and the regenerated parity manifest has 69, because the S1501 rows
  are a new fenced family. I updated both numbers.
- The ported Route A code failed the driver's shellcheck test on one line
  (SC2015). I rewrote that line with the same behaviour, in its own commit, and
  ran its copy path by hand, once with the copy working and once failing.
- One combined test run lost a worker because the machine ran out of memory. I
  stopped that run and ran each file again on its own. The table has those runs.

## Not done

- **The full test suite and the US engine tests.** I ran only the files above.
- **Anything that needs the base file:** the release dry run, loading the base
  through `BASE_FROM_RUN` on a real run, and adding the education column to the
  real base. The driver tests use small stand-in files.
- **`docs/us-county-files-final-build.md`** still gives the old feed's digest and
  row count. It covers a separate build, and #2252 left it alone too.
- **One comment in `tools/build_us_fiscal_refresh_release.py`** still says 357 on
  branch 2. I left the release tool untouched on both branches.
