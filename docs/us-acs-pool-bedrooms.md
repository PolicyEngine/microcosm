# ACS pool bedroom classifier

The multispine pool prepares an ACS 2024 donor and draws missing CPS bedroom
counts through `microcosm.build.us_runtime.acs_bedrooms`. Native ACS bedroom
mapping from `91aa971754` remains unchanged, as do Route A, release input
requirements, the existing rent operator and its gate. This implements the
pool-first scope supplied with d3965; it does not activate bedrooms on Route A.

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
It refuses an eligible missing/noninteger/out-of-range output. This is a
pool-only completeness/support check, not evidence of classifier accuracy
and not an extension of the existing rent signal gate.

## Checkpoint and attestation follow-up

The stage ledger moves **7 → 8** and stacked checkpoint identity **13 → 14**.
The existing ledger explicitly requires a bump when a kernel inside a named
callback changes. Both checkpoint families now bind
`pool_code.acs_bedroom_contract`: donor provenance/eligibility/order, predictor
and rank definitions, actual classifier settings, identity stream and
pre-clone application semantics. Existing verified ACS archive hashes bind
the donor bytes. Old identities cannot resume as bedroom-complete artifacts.
The legacy checkpoint envelope version and terminal H5 format versions stay
unchanged; the new contract changes the legacy identity digest as well.

The authored F0 generator, schema, projection and inventory now carry the
same contract and stacked version. **Generated attestations remain stale in
this lane.** No new hash or provisioning count has been guessed. Before this
branch can pass its attestation checks, an authorized host must have an
existing environment matching this checkout's `uv.lock`, including
policyengine-us **2.180.7**, policyengine-core **3.43.0**, and Python 3.13/3.14.
The agent guide's older engine-version prose is not the executable pin.
The lane had no checkout `.venv`, did not install one, and did not run any
repinner, even in check mode.

From this checkout, with that environment already selected and host-side
load/local_start authorization, run in order (outside this lane):

```bash
uv run --offline --no-sync python tools/repin_us_pool_engine_contracts.py
uv run --offline --no-sync python tools/repin_us_spec_engine_contracts.py --legacy-only
uv run --offline --no-sync python tools/generate_us_bundle_from_constants.py
uv run --offline --no-sync python tools/repin_us_spec_engine_contracts.py
uv run --offline --no-sync python tools/spec_engine_coverage.py
```

The pool repinner observes `POOL_PROJECTION_INPUT_PROVISION_COUNTS` and
`POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256` in `us_runtime/multispine_pool.py`,
along with its other existing engine contracts. Copy its **observed**
projection provisioning counts into the independently frozen Counter in
`test_us_multispine_pool.py::test_remaining_stage_manifest_enumerates_every_simulation_projection_input`;
the repinner does not rewrite that test literal. Do not predict which other
counts change. If it detects stale ABI input, follow its existing engine-lock
regeneration path in the same exact environment.

The legacy-only bootstrap checks the existing `source_stages.json` resource
pins in the generator and test fixtures; that shared resource is unchanged
by this integration. The remaining sequence regenerates the US bundle
(`spine.pipeline_contract` and its manifests), `field_usage.py` pointer
counts/digests and total field counts, `inventory_coverage.py`'s full-checkpoint
hash, mirrored spec hashes
in tests, `tools/spec_engine_coverage.py`'s pointer-inventory hash, and
`docs/evidence/spec-engine/us-f0-coverage.json`. Review only the values those
tools actually derive. The shared release input coverage manifest and Route A
are outside this change and must not be regenerated to add bedrooms.

Then verify the regenerated state using the same prerequisite:

```bash
uv run --offline --no-sync python tools/repin_us_pool_engine_contracts.py --check
uv run --offline --no-sync python tools/repin_us_spec_engine_contracts.py --check
uv run --offline --no-sync python tools/spec_engine_coverage.py --check
```

These commands are follow-up instructions, **not run** in this lane. The pool
repinner's check mode itself uses temporary edits, so it was also prohibited.
