# December education targets: four review fixes on two branches

| Branch | Was | Now |
|---|---|---|
| `release/december-attainment-357` | `f972f046b7b70f17d6a00df829cb7f33dee22465` | `1b92c86ea720bb844631cb2379c111c1d9144ae2` |
| `release/december-attainment-255` | `acb93c2a0867c5e5e58d08f766230bf7e087f011` | `a9cd2a757a2c48ee6907c9ffd86233438d24b9c5` |

Both were plain pushes. The 357 branch gained one commit, with fixes 1 to 3.
The 255 branch gained its cherry-pick (`9211054d7`) and one commit for fix 4.
Nothing stopped the work. No build ran, and the new checks haven't seen the real
base file or the real feed.

**A launch with `BASE_FROM_RUN` now needs one more setting:**
`BASE_FROM_RUN_SHA256=<sha256 of the accepted base H5>`. Without it the driver
exits 64.

## What changed

Line numbers in `tools/route_a/route_a.sh` are the same on both branches.

| Fix | Where | Change |
|---|---|---|
| 1 | `route_a.sh:152-162` | `BASE_FROM_RUN_SHA256` is required with `BASE_FROM_RUN`: 64 lowercase hex characters. The driver exits 64 if it is missing, malformed, set alone, or not what `BASE_FROM_RUN/base.sha256` records. |
| 1, 2 | `route_a.sh:295` | The input check hashes the base file against the setting, as a new input, `accepted_base_h5`. `--resolve` therefore checks it too. |
| 1, 2 | `route_a.sh:1418-1429` | Before the preflight and the release, every invocation hashes the base file again and compares both digests with the setting. Timestamps play no part. |
| 2 | `route_a.sh:1430-1437` | Without `BASE_FROM_RUN`, the old timestamp rule is unchanged. |
| 3 | `route_a.sh:1072` | The planner no longer gets `base` when `BASE_FROM_RUN` is set. |
| 1 to 3 | `route_a.sh:142-151, 290-292, 1057-1058, 1315-1316`; `changelog.d/route-a-base-from-run.added.md` | Comments and the changelog fragment. |
| 4 (255 only) | `fiscal_targets.py:694, 5324` | After the references compile, each merged cell must have exactly one published row for each of its two classes. The two rows must share state, age band, period type and period value. Otherwise the compile raises `ValueError`. |

`fiscal_targets.py` is in
`packages/microcosm-build/src/microcosm/build/us_runtime/`.

## Choices I made

- **A base file with the wrong hash exits 1, not 64** (2 under `--resolve`). The
  file is hashed by the input check, after the settings checks, and a mismatch
  there stops the run before any stage starts. Every other refusal in fix 1
  exits 64.
- **The base is hashed three times in a full run:** twice by the input check
  (before and after the wait for the overnight chain) and once before the
  release. `--certify` and `--probe` on an accepted build skip the input check,
  so there it is hashed once.
- **A run that already built its own base keeps its own `base.sha256`**
  (`route_a.sh:1429`). Overwriting it would leave the wrong digest trusted if
  `BASE_FROM_RUN` were later unset.
- **Fix 4 counts every row in the cell's record set, whatever its year.** An
  older row beside a good pair is refused, though the old code summed that pair
  correctly.
- **A second-class row with no first-class row still builds no target.** The
  existing completeness check refuses it, as before.

## New tests, and whether they fail on the old code

I ran the new test files against the old `route_a.sh` and the old
`fiscal_targets.py`. Every new test failed there.

| Test | Fix | On the old code |
|---|---|---|
| `test_base_from_run_needs_the_launchers_digest` (missing, empty, short, uppercase, newline, alone, wrong) | 1 | all 7 fail: the driver starts |
| `test_a_base_record_that_disagrees_with_the_launchers_digest_is_refused` | 1 | fails: the driver starts |
| `test_a_replaced_base_with_an_older_timestamp_is_refused` | 2 | fails: the replaced file is accepted |
| `test_a_base_this_run_built_keeps_its_own_record` | 2 | fails: the old code stops with a digest mismatch |
| `test_the_planner_plans_no_base_stage_for_a_run_on_another_runs_base` | 3 | fails: `base` is planned |
| `test_a_merged_cell_refuses_a_doubled_class` (both merged cells) | 4 | both fail: the compile succeeds |
| `test_a_merged_cell_refuses_rows_from_two_years` (both merged cells) | 4 | both fail: the compile succeeds |

- The two-years test also checks one row of each class, a year apart. The old
  code already refused that case ("expected 2 members but resolved 1"). The test
  fails on the old code because of the older row beside a good pair.
- Three existing `BASE_FROM_RUN` tests and their helper now pass the new
  setting. One of them is renamed to
  `test_a_run_on_another_runs_base_reads_only_that_base_and_the_release_inputs`,
  since the base file is now an input.

## Test results

Python 3.13.18, `uv sync --all-packages --locked --extra us`, shellcheck 0.9.0.
One file at a time, each split over four pytest workers (`-n 4`). Paths are under
`packages/microcosm-build/tests/engine_free/`.

| File | 357 | 255 |
|---|---|---|
| `us/test_route_a_driver.py` | 175 passed | 175 passed |
| `us/test_us_educational_attainment.py` | 37 passed | 48 passed |
| `us/test_us_fiscal_targets.py` | 243 passed, 17 skipped | 243 passed, 17 skipped |
| `us/test_us_fiscal_refresh_builder.py` | 556 passed, 2 skipped | 556 passed, 2 skipped |
| `shared/test_release_target_parity.py` | 40 passed, 2 skipped | 40 passed, 2 skipped |
| `ruff check .` | passed | passed |
| `python tools/ci_test_plan.py verify` | ok | ok |

All 21 skips on each branch need the 278 MB feed, which I didn't build. The
shellcheck test ran. The 255 runs also set `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1`; the 357 runs did not.

## Left out

- `route_a.env.example` and the Route A README don't mention `BASE_FROM_RUN`, so
  I added nothing there. The setting is described in `route_a.sh:142-151`.
- `docs/us-fact-to-target.md` still says each sum needs "exactly its two rows".
  That is still true, but it doesn't mention the class check.
- `ATTAINMENT_BRANCH_REPORT.md` is unchanged. Its launch steps predate
  `BASE_FROM_RUN_SHA256`.
