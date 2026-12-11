# ACS pool bedroom classifier

This increment adds an opt-in donor preparation and CPS draw kernel in
`microcosm.build.us_runtime.acs_bedrooms`. It does not activate the draw in a
build. Native ACS bedroom mapping from `91aa971754` remains unchanged, as do
Route A, release input requirements, the existing rent operator and its gate.

## Training and draws

`prepare_acs_bedroom_donor(mapped_acs.frame, vintage=2024)` consumes the full
mapped ACS source before pool sampling. It uses raw household `WGTP`, not
resolved frame weights. Only occupied housing units (`TYPEHUGQ == 1`,
`NP > 0`) with positive finite weights, observed `BDSP` and `FBDSP == 0`
enter training. An absent allocation column is an error; a missing allocation
flag excludes that household. An optional boolean `household_mask` further
restricts the cohort before ranks are calculated. Preparation changes no
source cells, including allocated native bedroom counts. When the frame
carries `person.source_year`, every eligible donor member must record 2024;
the default vintage argument cannot override contradictory source evidence.

Donor categories retain the entire observed integer `BDSP` support, 0 through
99, without collapsing top codes. Fits consume donors in `SERIALNO` order.
Both surveys supply state, household size, number of children under 18 and
head age. Coarse tenure combines owners with and without a mortgage, since
CPS household tenure does not distinguish them; renters and no-cash tenure
remain distinct.

Renters have their own weighted `CategoricalClassifier` fit. Its additional
predictors are rent rank and a missing-rent indicator. Other households use
a separate fit on demographics and coarse tenure. Both use the repository's
boosted/spline-logit mixture, with early stopping disabled so no validation
split can omit a rare bedroom category. An unseen predictor category uses
the classifier's explicit `ignore` encoding. A missing donor tenure cohort
is an error, not a fallback to another cohort.

Rent ranks use the same formula separately within ACS and CPS states:

`(weight at lower rents + half the weight at equal rent) / observed-rent weight`

ACS supplies adjusted monthly contract rent (`acs_monthly_contract_rent`);
CPS supplies annual `pre_subsidy_rent` on the household head. The two dollar
distributions are never pooled. Ties share ranks; missing rents contribute
no denominator mass and enter the classifier at rank 0.5 with their missing
indicator set. Zero rent is an observed value. Negative or infinite renter
amounts are refused. Ranks are calculated on the entire eligible cohort,
including households whose bedroom value is already complete.

`with_cps_bedrooms(frame, donor, seed=...)` fills only missing bedroom cells.
It draws from fitted conditional probabilities using `predict_from_uniforms`
and `stable_identity_uniforms`, with the stream name
`cps_bedrooms_from_acs_2024`. The key is the pool's preserved
`household_source_id`, or `household_id` on a standalone pre-clone frame.
Keys must be unique integers. The operator does not read or consume rent
draws. Row permutations and structural-ID changes that retain the source
identity leave its draws unchanged. Changing the eligible rent distribution
can change probabilities; this is a full-cohort operation, not a chunked
prediction API.

The operator is source-blind: its caller supplies the CPS projection or an
explicit household mask. It preserves existing bedroom cells, excluded
households, other columns, entity IDs, weights, strata, links and metadata.
It runs before physical cloning; clones inherit the result rather than
requesting new draws with repeated source IDs.

## Integration increment

1. In `tools/build_us_multispine_pool.py`, prepare the bedroom donor from
   `mapped_acs.frame` before sampling, carry it in `_LoadedInputs`, and pass
   it through both the fresh and assembled-resume paths alongside the rent
   donor. Older source checkpoints lacking `FBDSP` need newly prepared
   source inputs for this classifier.
2. Add an `acs_bedroom_donor` argument to
   `prepare_multispine_source_inputs_for_clone`. Its existing housing
   callback should call `with_us_housing_inputs` first, then
   `with_cps_bedrooms` on the returned frame with `POOL_RANDOM_SEED`.
   Run the latter even when the legacy housing gate made the first a no-op.
3. Extend the **pool-specific** housing output family with
   `household.bedrooms`. Continue using the existing nonblank `PERIDNUM`
   evidence projection and entity-ID output merge, so ACS rows, including
   missing GQ bedroom cells, never receive CPS draws. Do not expand the
   global `US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS`, which release input coverage
   also imports. Add bedrooms to
   `_POOL_PRE_CLONE_NATIVE_COMPLETE_OUTPUTS["household"]` to avoid a later
   redundant ACS transfer.
4. Bind the new donor provenance, predictor/rank semantics, classifier
   settings and randomness stream into checkpoint identity, and invalidate
   old completed materializations. At this branch's base, the relevant
   materializer versions are 7 (`POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION`)
   and 13 (`_STACKED_CHECKPOINT_MATERIALIZER_VERSION`). Review their version
   ledger requirements when wiring the kernel.
5. Regenerate affected pool provisioning counts/digests through
   `tools/repin_us_pool_engine_contracts.py` in the authorized exact engine
   environment. Add pool-scoped bedroom completeness/support diagnostics;
   the existing five-input housing signal gate cannot certify bedrooms.

None of these coordinator, checkpoint, pin or gate changes is included here.
This increment does not alter Route A or make bedrooms a release-required
input.

## Lane verification

The synthetic test module is
`packages/microcosm-build/tests/engine_free/us/test_us_acs_bedrooms.py`.
It covers source exclusions and weights, count support, tied and missing rent
ranks, conditional probability draws, cohort preservation, donor/person/
household order invariance, and structural-ID remapping with stable source IDs.
It also includes a tiny real-classifier test for CI.

Pytest was **not run**: this lane had neither a supplied GO nor an exact
existing environment. No real data, engine runs, installs, downloads or
GitHub writes were used. Runtime behavior is inferred from source inspection
until CI runs these tests. The separate plan containing d3965's ruling was
not available in the checkout or located in this lane; independent comparison
with that exact ruling remains outstanding. This implementation follows the
supplied pool-first brief and the preceding native-mapping increment.

Checks ran from the assigned workspace. Python/Ruff commands used a 60-second
`/usr/bin/perl -e 'alarm 60; exec @ARGV'` timeout wrapper.

| Check | Command (after the timeout wrapper, where applicable) | Result |
| --- | --- | --- |
| Syntax | `/usr/bin/python3 -c 'import ast; from pathlib import Path; paths = [Path("packages/microcosm-build/src/microcosm/build/us_runtime/acs_bedrooms.py"), Path("packages/microcosm-build/tests/engine_free/us/test_us_acs_bedrooms.py")]; [ast.parse(p.read_text(), filename=str(p)) for p in paths]; print("AST syntax OK: 2 files")'` | Ran, rc 0 |
| Lint | `env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /opt/homebrew/bin/ruff check --no-cache packages/microcosm-build/src/microcosm/build/us_runtime/acs_bedrooms.py packages/microcosm-build/tests/engine_free/us/test_us_acs_bedrooms.py` | Ran, rc 0 |
| Format | `/opt/homebrew/bin/ruff format --no-cache --check packages/microcosm-build/src/microcosm/build/us_runtime/acs_bedrooms.py packages/microcosm-build/tests/engine_free/us/test_us_acs_bedrooms.py` | Ran, rc 0 |
| Test ownership | `/usr/bin/python3 tools/ci_test_plan.py verify` | Ran, rc 0; 1,228 test files, verification OK |
| Whitespace | `git diff --no-index --check -- /dev/null <new-file>` for each of the four new files | Ran, rc 1 for new-file differences, no whitespace diagnostics |

The four files are the runtime and test above, this note, and
`changelog.d/d3965-cps-bedroom-classifier.added.md`.
Staging and committing were attempted but **blocked**, rc 128: the sandbox
could not create the linked worktree's `index.lock` in
`/Users/maxghenis/PolicyEngine/microcosm/.git/worktrees/microcosm2/`.
All changes remain uncommitted in the assigned worktree.
