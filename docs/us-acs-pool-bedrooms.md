# ACS pool bedroom classifier

The US multispine pool retains the bedroom counts that the 2024 American
Community Survey (ACS) provides. It draws missing counts for eligible
Current Population Survey (CPS) households after preparing tenure and rent.
The pool uses `microcosm.build.us_runtime.acs_bedrooms` for these draws.
Route A, release input requirements and the existing rent gate stay unchanged.

## Training and draws

`prepare_acs_bedroom_donor(mapped_acs.frame, vintage=2024)` consumes the full
mapped ACS source before pool sampling. It uses the original ACS household weight
(`WGTP`). Only occupied housing units (`TYPEHUGQ == 1`,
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
mixture of boosted trees and spline logistic regression, with early stopping disabled so no validation
split can omit a rare bedroom category. An unseen predictor category uses
the classifier's explicit `ignore` encoding. The classifier raises an error if a
required tenure cohort has no donors.

Rent ranks use the same formula separately within ACS and CPS states:

`(weight at lower rents + half the weight at equal rent) / observed-rent weight`

ACS supplies adjusted monthly contract rent (`acs_monthly_contract_rent`);
CPS supplies annual `pre_subsidy_rent` on the household head. Each survey uses its
own distribution. Ties share ranks. Missing rents contribute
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
can change probabilities; this is a full-cohort operation.

The operator is source-blind: its caller supplies the CPS projection or an
explicit household mask. It preserves existing bedroom cells, excluded
households, other columns, entity IDs, weights, strata, links and metadata.
It runs before physical cloning so clones inherit the original draw.

## Pool integration

`_load_inputs` prepares the donor from the full `mapped_acs.frame` before
`assemble_stacked_spine` samples households. `_LoadedInputs` carries it to
both pool builders. An assembled resume calls `_load_acs_bedroom_donor`,
which uses the same `_load_mapped_acs` path and the verified original ACS
household/person archives. It does not train on the sampled checkpoint.
Completed transferred/simulated resumes need no donor reload. Historical
source inputs lacking `FBDSP` must be prepared anew; the allocation flag is
never inferred.

The existing pre-clone housing callback runs tenure/rent first, then bedrooms
at `POOL_RANDOM_SEED`, including when the five-input housing gate already
passes. The source chain retains its nonblank `PERIDNUM` projection and its
entity-ID merge. Within that CPS projection the new draw requires known
tenure, positive integer state, observed nonnegative member ages, observed
head flags, exactly one head, and finite nonnegative household weight. An
explicit `TYPEHUGQ` must be 1; missing union-created CPS values are allowed.
Incomplete households are excluded from both draws and rent ranks. Missing
rent remains supported; invalid negative/infinite rent remains an error.
The classifier's numerical and fitting behavior is unchanged.

Only the pool output family gains `household.bedrooms`. It is also marked
complete after pre-clone preparation, preventing a later ACS transfer from
filling GQ nulls. Native ACS counts, including allocated counts, zero and high
codes, stay untouched. Physical clones inherit their source draw. Callers
omitting the optional donor retain the original housing callback/output
family. No shared release requirement was added.

The housing callback's `kernel_receipt.bedrooms` records eligible/excluded,
drawn and complete household counts, observed count support and its verdict.
It refuses an eligible missing/noninteger/out-of-range output. These checks
cover completeness and support in the pool. Evaluating predictive accuracy
requires separate evidence.

## Checkpoint compatibility

The stage ledger advances from 7 to 8 because the housing callback now
fills bedroom counts. The stacked checkpoint identity advances from 13 to
14. Both checkpoint families record `pool_code.acs_bedroom_contract`,
which describes the donor selection, predictors, rent ranks, classifier,
random stream and draw order. Archive hashes identify the actual ACS inputs.

A checkpoint created under the previous contract requires a rebuild.
The legacy checkpoint envelope and terminal H5 format keep their versions.

## Checking the generated contracts

Use the environment pinned in `uv.lock`. The pool check verifies the remaining
stage manifest and the count of projection inputs by source. Compare those
counts with the expected breakdown in
`test_remaining_stage_manifest_enumerates_every_simulation_projection_input`
when the engine or the set of provisioned inputs changes.

```bash
uv run --offline --no-sync python tools/repin_us_pool_engine_contracts.py --check
uv run --offline --no-sync python tools/repin_us_spec_engine_contracts.py --check
uv run --offline --no-sync python tools/generate_us_bundle_from_constants.py --check
uv run --offline --no-sync python tools/spec_engine_coverage.py --check
uv run --offline --no-sync python tools/ci_test_plan.py verify
```
