# US local-area annual projections

The County Files ([microcosm#922](https://github.com/PolicyEngine/microcosm/issues/922))
need the county-calibrated 2024 local-area build projected to 2026 and 2027.
`microcosm.build.us_annual_static_aging` does this from a build of the local
release, `microcosm-us-2024-local`, as it does for national builds
([the national guide](us-annual-static-aging.md)). The candidate it writes is
assembled as a build of the release `microcosm-us-2024-local-annual`.

## What the builder takes

The builder reads the base build from its folder (`--base-build-dir`): its
`release_manifest.json`, `build_manifest.json` and, when present,
`sha256sums.txt`. Both manifests must name release `microcosm-us-2024-local`
and the same build. The dataset is the build's one microdata artifact,
`microcosm_us_2024_acs_local` in `microcosm_us_2024_acs_local.h5`; a local
build claims no default dataset. The release tool's package stage writes the
H5 beside `releases/`, not in the build folder, so `--base-artifact-root` names
the directory that holds it. A build downloaded from the Hub has its H5 in its
folder and needs no root.

The builder refuses the base before writing anything when the H5's SHA-256
differs from the one the release manifest records, or from the one the
ledger lists. It reads the base build's ID (the candidate's
`parent_release`) and its dataset key from the manifests, so a local base
takes no `--base-h5`, `--base-sha256`, `--parent-release` or `--base-dataset`.

The H5 must be the local release's own layout: the six entity tables in fixed
format, written by `microcosm.build.us_runtime.h5_io.write_nullable_us_h5`,
a `_time_period` of 2024, the artifact-metadata row
`{"artifact_kind": "calibrated_local_area_artifact", "entity_hdf_format":
"fixed_nullable", "household_weight_kind": "calibrated"}`, and
`household_weight` as the only stored weight. Every base and projected
household weight must be finite and strictly positive.

## What it writes

`--years 2026 2027` writes exactly those two years. Without `--years`, the
builder writes every year after the base year through `--end-year`. Each
projected year's H5 is `microcosm_us_<year>_acs_local.h5`, under the key
`microcosm_us_<year>_acs_local`. The base H5 is not copied into the
candidate. The candidate directory holds only:

- `annual_manifest.json`, the candidate manifest, written last;
- `build_status.json`;
- `microcosm_us_<year>_acs_local.h5` and `projection_<year>.json` for each
  projected year.

Each projected year has the base's six fixed-format tables, column order,
rows, metadata row and root attributes (the `block_v1` location attributes
when the base has them), with `_time_period` set to the year. Acceptance
allows the four Social Security person columns to change names together
as described below. The builder checks the
written file round trip, its stored column order, its metadata row and its
root attributes. It also checks that policyengine-us's `USSingleYearDataset`
opens the file at its year.

The builder's `_verify_native_local` guard refuses a requested year that
differs from the file's stored year. The upstream `USSingleYearDataset`
constructor itself reads the stored period without enforcing a requested
period, and an unbounded `Microsimulation` can extend a single-year input.
Engine callers must select the correct file and bound its projection window
with `us_dataset_through`. The fixture workflow test checks own-year input
calculations with that bounded dataset. Acceptance also supplies the
earlier-year inputs that policy formulas read.

The candidate manifest has `layout: "fixed_nullable"`, and these entries:

- `base`: the dataset key, the year (2024), `parent_release` (the base
  build's ID), `release` (`microcosm-us-2024-local`), the path and the
  SHA-256 of the base H5.
- `settings`: the national settings plus `years`, the projected years.
- `metadata.dataset_years`: maps the base key to the year map, for example
  `{"2024": "microcosm_us_2024_acs_local", "2026": "microcosm_us_2026_acs_local",
  "2027": "microcosm_us_2027_acs_local"}`.
- `artifacts`: each year's file name, SHA-256, year, row counts, columns,
  round-trip receipt and per-year receipt. The base's entry has
  `source: "base_build"`. The assembler takes that file from the base build,
  not from the candidate.

Any downstream household-measures sidecar must identify the projected file by
its name and SHA-256. This builder and the assembler do not create or attach
those sidecars. Adding materialized columns to an H5 changes its hash and
column inventory; a separate delivery export must define and validate that
schema, rather than mutating a hash-bound annual candidate in place.

## What the projection changes

Static aging changes two things, as on the national line
([static aging](static-aging.md)):

- **Household weights.** The weights are recalibrated toward a target for
  each SSA age-by-sex cell: its 2024 weighted count times SSA's projected
  national growth for that cell. The target is anchored on the frame, so the
  2024 calibration is kept and only the growth is applied. It is a
  calibration target, not an identity: a cell's projected count can miss it,
  within the calibration's fit and the weight cap below.
- **Monetary amounts.** Each column that follows an engine uprating series
  gets one national factor, the same for every county. The factor depends on
  the kind of series:
  - **A national total** (a CBO or IRS SOI aggregate). The factor is
    `growth × base weighted total / reweighted total`: the column's 2024
    values summed nationally under the 2024 weights, divided by the same
    values summed under the new weights. The column's national weighted
    total then grows by exactly the series' growth, and the factor absorbs
    only what the reweighting did not. For example, a $100 amount whose
    household weight moves from 1 to 1.1, under growth of 1.2, becomes
    $100 × 1.2 / 1.1 = $109.09, not $120. A column with both positive
    amounts and losses gets two such factors, one solved over its positive
    amounts and one over its losses, so every value keeps its sign.
  - **A per-person rate or a price index.** The factor is the index's ratio,
    projected year over 2024.

  A county's projected total for a column therefore moves with both its own
  reweighting and the national factor.

It imposes no state or county target. State and county totals and shares
therefore move only through each household's age-sex composition. A county
with more people in fast-growing cells gains share. By default the builder
caps each weight at 5 times its 2024 weight (`--max-weight-ratio`). The
projection does not re-target state or county totals, and it adds no county-level
re-targeting. County rows still sum to their state by construction, because
each household keeps its one county and state. The 2024 county calibration's
fit to public county targets is not re-imposed in later years.

Each year's `projection_<year>.json` records the drift in
`geography_shares`. For `state_fips`, and for `county_fips_2023` (or
`county_fips` when the household table lacks it), it lists each value's 2024
and projected weighted household share, and the largest absolute change in
any value's share.

Every projected year is a forecast from the 2024 base. That includes 2026,
and 2027 is three years after the base year.

Static aging changes nothing else. Apart from the household weights, every
column the year's uprating did not factor is checked equal to the base's, in value and dtype, before the year is
written. That covers ids, memberships, every geography column (`state_fips`,
`county_fips`, `county_fips_2023`, `congressional_district_geoid`, `puma`,
`block_geoid`, `tract_geoid`, `place_fips`, `sldu`, `sldl`, `cbsa_code`) and
the person attributes: age, relationships, work indicators, industry and
occupation. A factor on a geography column, on `age` or `is_female`, on an
`is_*` flag, on `worked_last_year`, or on a relationship, industry or
occupation column is refused. The builder
stores every factored column as float64 in projected years, including one
the base stores as an integer or as float32. Record IDs do not
track individual lives across years.

**Age cells.** The local frame mixes single-year ACS ages with CPS-coded
donor ages, where 80 stands for 80–84 and 85 for 85 and over. Aging pools
every age the CPS way, 80–84 at 80 and 85 and over at 85, matching SSA's
cells (`age_top=85`, `age_bands={80: 84}`). The pooling happens in a
projection-only column of a slim aging frame. The stored `age` column is
unchanged.

## Running it on the 2024 county build

These are the steps for the real build. Publication is a separate, reviewed
step.

1. **Gather the inputs.**
   - `$PKG`: the release tool's `--out` directory from the 2024 county build,
     holding `releases/microcosm-us-2024-local/` and
     `microcosm_us_2024_acs_local.h5`.
   - `$CHRONICLE`: a checkout of PolicyEngine/chronicle at or after the
     commit Microcosm pins. The builder takes SSA's 2024 Trustees Report
     table and CBO's January 2026 comparison file from it, each checked
     against the pin ([national guide](us-annual-static-aging.md)). To use
     another SSA file, pass `--ssa-csv` with its reviewed `--ssa-sha256`.
   - A clean policyengine-us checkout at the version the base build lists
     as `built_with_model_package`, installed in the environment. A local
     build lists no compatible-package ranges, so the projection must run on
     the base's own policyengine-us and policyengine-core versions.
2. **Build the candidate:**

   ```sh
   uv run --no-sync python -m microcosm.build.us_annual_static_aging \
     --base-build-dir "$PKG/releases/microcosm-us-2024-local" \
     --base-artifact-root "$PKG" \
     --chronicle-root "$CHRONICLE" \
     --model-source "$MODEL_SOURCE" --model-commit "$MODEL_COMMIT" \
     --model-version "$MODEL_VERSION" \
     --output-dir "$CANDIDATE" \
     --base-year 2024 --end-year 2027 --years 2026 2027
   ```

3. **Compute each year's household measures.** Use
   [the household measures tool](us-county-files-schema.md) on the 2024
   base and both projected H5s. Keep the CSVs and receipts together in a
   separate directory (`$MEASURES`). Reuse the base pair if it already
   exists for that exact H5. The projection builder and assembler leave
   these files separate.
4. **Measure and review acceptance.** Set the limits before reviewing a
   run. Keep the same limits if a year is rerun with raking. Use
   `--limits county-files` to set all ten criteria together. Explicit
   limits may tighten them. Both outputs record the setting and effective
   limits. Without this setting, four numeric limits are required and the
   other criteria are optional as shown below. All numeric limits are
   inclusive, finite and nonnegative. Use fractions for shares and errors.
   A zero target requires exactly zero.

   The example enables every optional check. Receipt replays run regardless
   of the options set. The runner checks demographic cells, geography
   shares and any reported effective sample size (ESS) ratio against the
   stored data. It also checks any supplied household measures sidecars.
   Omitted optional checks show `not_run` in the evidence. Omitting the
   index factor limit keeps the required total limit in force for factors.

   | County Files criterion | Option or existing check |
   | --- | --- |
   | All age-by-sex cells (164 on the full series) and any enabled marital cells | Required `--max-demographic-relative-error` per cell |
   | Under 18, 18–64, 65 and over, and total population | Optional `--max-age-group-relative-error` on each sum across both sexes |
   | Household effective sample size relative to 2024 | Optional `--min-effective-sample-size-ratio` |
   | No skipped or zero-source cells | Optional `--require-no-skipped-cells` requires two empty lists in each projection receipt |
   | State household shares | `--max-state-share-change` is required even when the criteria set no absolute limit. Pass `1` to make it non-binding. Optional `--max-state-share-relative-change` divides absolute change by that state's 2024 share |
   | County household shares | Required `--max-county-share-change` bounds absolute change on `county_fips_2023` when present, otherwise `county_fips` |
   | National totals | Required `--max-total-relative-error` checks each sign against its 2024 weighted total times series growth |
   | Rate or price indices | Use `--max-index-factor-relative-error 0` for exact equality. Each stored factor must equal the ratio of the receipt's index levels exactly as a float, which the builder meets because it divides the same stored levels. Without the preset, a positive value allows that relative error. Omit it to use `--max-total-relative-error` |
   | Household weight bounds, including raking | The builder's bounds always apply. Optional `--max-weight-ratio-ceiling` also caps the recorded upper bound and actual ratios |
   | Tables, columns, row counts, carried values and stored year | `schema`, `input_aggregates` and `year` |
   | Published base and SSA/CBO files | `source_identity` checks the base build and H5 digest. `demographics` checks the candidate's input digests and applicable Chronicle and vintage pins |
   | Load each year at the declared versions and bound the simulation to that year | `year` and `runtime` |
   | Finite measures for every household and verified sidecars | `runtime` scores every household. Optional `--require-household-measures` requires a `--household-measures` pair per year. `household_measures.status: passed` means the runner verified the sidecars and recorded the differences. No tolerance applies to those differences |

   ```sh
   uv run --no-sync python tools/us_annual_projection_acceptance.py \
     --base-build-dir "$PKG/releases/microcosm-us-2024-local" \
     --base-artifact-root "$PKG" --candidate-dir "$CANDIDATE" \
     --chronicle-root "$CHRONICLE" \
     --require-household-measures \
     --household-measures 2024 \
       "$MEASURES/microcosm_us_2024_acs_local.household_measures.csv.gz" \
       "$MEASURES/microcosm_us_2024_acs_local.household_measures.json" \
     --household-measures 2026 \
       "$MEASURES/microcosm_us_2026_acs_local.household_measures.csv.gz" \
       "$MEASURES/microcosm_us_2026_acs_local.household_measures.json" \
     --household-measures 2027 \
       "$MEASURES/microcosm_us_2027_acs_local.household_measures.csv.gz" \
       "$MEASURES/microcosm_us_2027_acs_local.household_measures.json" \
     --limits county-files \
     --out-evidence "$ACCEPTANCE_EVIDENCE" --out-report "$ACCEPTANCE_REPORT"
   ```

   Use trusted, stationary copies of the files and the intended US model
   and Core environment. Omit `--base-artifact-root` when the build folder
   holds its H5. `--chronicle-root` can relocate the builder's pinned
   checkout. Otherwise the runner uses the recorded paths. Any explicit
   population CSVs must still be available at their recorded paths.

   The runner checks every declared year, including 2024. It reuses the
   builder's helpers for frame anchoring, scaling and geography shares.
   A pass confirms that the files follow the builder's method and match
   its receipts. It cannot establish whether the target method is right.
   The runner checks the H5 and receipt digests, stored and native-loader
   years, all six fixed tables, column order, dtypes, row counts, metadata and root
   attributes. The evidence lists each file's actual Social Security names
   under `schema.social_security_columns`. Only `social_security_retirement`,
   `social_security_disability`, `social_security_survivors` and
   `social_security_dependents` can also appear with the suffix `_reported`.
   A file with these columns must use one complete set. The runner refuses
   both names for one benefit, mixed sets and missing columns. It matches
   the two spellings when it compares a year with the base or reads a
   receipt, and uses the reported names for carried values and totals. Each
   manifest must name the columns that its own file holds. Column positions
   and type checks still apply.

   The runner reads from the installed US model which columns scale, by
   which series, whether each series is a national total or an index, and
   its levels in 2024 and the projected year. It refuses a receipt that
   differs on any of these, or whose years aren't integers. A projected
   year must store each of those columns as float64, which is what the
   builder's `apply_scale` returns, and every other column in the base's
   dtype. The evidence lists each scaled column that the base stores in
   another dtype under `schema.promoted`.
   The runner counts people at their
   household weights, derives targets from the pinned population series
   and checks every original cell against the receipt, including cells
   pooled by raking. It checks carried columns exactly, applies each year's
   factors to base amounts (including separate gains and losses) and measures
   state and county drift. Replayed demographic cells and geography shares
   must match the receipt exactly.

   For 2024, **demographics and input aggregates compare the base with
   itself**. Its own weighted counts set the targets, all factors are one
   and share drift is zero. Structural errors can still fail these checks.
   A pass says nothing about the base's fit to SSA or CBO. That assessment
   belongs to base certification.

   When enabled, the age-group check records observed and target counts
   and relative errors from `demographic_fit` alone. The relative state
   check records the largest change and its state. The runner always
   copies both cell lists from the projection receipt. A missing or null
   list fails the empty-list requirement.

   The runner records Kish's effective sample size, `(sum w)² / sum(w²)`,
   for both household weight vectors and their projected-to-base ratio.
   It reuses the calibration library's `_effective_sample_size`, which the
   builder's `weight_shift` also calls, so ESS agreement provides no
   independent check of the formula. A reported
   `weight_shift.effective_sample_size_ratio` must agree to relative
   tolerance `1e-9` even without a minimum, and a `null` ratio fails. The
   builder leaves the ratio null only when it can't compute an ESS, and the
   runner's own calculation then fails first. Any minimum applies to the
   measured ratio. Only projected years have a receipt, an ESS floor and
   weight bounds.

   Each projection records the observed weight ratio range and the bounds
   in force. Fixed bounds use `settings.max_weight_ratio` and any
   `settings.min_weight_ratio`. A bounded ladder solve uses the receipt's
   `bounds.lower` and `bounds.upper`. Only a retained unbounded solve gets
   the builder's margin, from `bounds.box[0] × (1 − 1e-12)` through
   `bounds.box[1] × (1 + 1e-12)`. The optional ceiling has no margin.

   The runner calculates growth as the projection year's level divided
   by 2024's level in the receipt's `totals` or `indices`. It also applies
   `--max-total-relative-error` to every factored row and weighted total
   against the recorded factors. Offsetting row errors cannot hide a miss.
   The installed model must give the same levels. The runner compares
   package versions, so it can't detect an edited model that keeps its
   version.

   The runtime check constructs policyengine-us's `Microsimulation`
   directly in whole-household batches and checks the installed country
   and Core versions. It records policyengine.py's version under
   `installed_versions.policyengine` when installed (`null` otherwise).
   It does not run or certify that wrapper.

   **Loader assumption.** Acceptance supplies the current file and all
   earlier declared files. It uses the `_reported` inputs for all years in
   memory so the engine can run each benefit formula. In policyengine-us
   2.180.7 an old name in an initial dataset supplies a fallback for the
   reported input. A later assignment to the old name overrides the
   formula. The H5 files are read only.
   For the 2024, 2026, 2027 family the engine
   extends 2024 only through 2025. A County Files loader must reproduce
   that layout to match the accepted policy lookbacks. A declared 2025
   file supplies its own inputs. The evidence lists declared and extended
   years separately. No inputs extend beyond the calculation year.

   Supply `--household-measures YEAR CSV_GZ RECEIPT` once per declared
   year, including 2024. Without `--require-household-measures` the run
   can also pass with all pairs omitted. The runner checks each receipt's
   `engine.policyengine_us` and `engine.policyengine_core` against the
   candidate's runtime versions. It checks the year, filenames and SHA-256
   digests of the H5 and CSV, then the sidecar's schema, identities and
   exact household coverage. It joins by `household_id` and compares
   earnings, gross income, net income and all five components with the
   multi-year calculation.
   The shipped measures use only the year's own file, so policy lookbacks
   can give different results.

   Each year's `runtime.household_measures` evidence records the largest
   absolute and relative differences without identifying individual households.
   Relative differences divide by the absolute multi-year value. Matching
   zeros give zero. A nonzero difference against zero gives an unbounded
   relative difference, written as `null`.

   For each measure the evidence also counts households whose absolute
   difference exceeds one dollar and gives their share of total household
   weight. Across all batches it sums published minus multi-year values
   and the absolute differences, using the year's own household weights.
   Each weighted sum is also divided by the weighted multi-year national
   total for that measure. Both shares are `null` when that total is zero.
   **None of these differences has a pass/fail limit.**
   The full simulation still runs without sidecars. The report and
   evidence summarize the comparison in `household_measures.status` as
   `not_run` or `passed`. If a required pair is missing or a comparison
   fails, the evidence says `failed` and the runner writes no report.

   Review `$ACCEPTANCE_EVIDENCE` for the measurements and any failures.
   After validating arguments and output paths, the runner clears any
   previous report at that path. A failed check exits nonzero and leaves
   no passing report. Only a complete pass
   writes the schema-1 `us_annual_projection_acceptance` report, including
   the tolerances and SHA-256 digests of the evidence and candidate
   manifest. For failures forming or calculating batches, reading or
   validating household measures, linking entities or resolving weights,
   the runner reports the exception type and omits its original message.
   Errors outside an individual check use `runner_error`.
   The validator does not grade the extra summary fields. The report's
   `model` must contain exactly `version`, `commit` and
   `source_tree_sha256`. Keep the evidence separately for review. The
   assembler takes only the report.

5. **Assemble the build:**

   ```sh
   uv run --no-sync python tools/assemble_us_annual_release_dir.py \
     --base-build-dir "$PKG/releases/microcosm-us-2024-local" \
     --base-artifact-root "$PKG" \
     --candidate-dir "$CANDIDATE" --acceptance "$ACCEPTANCE_REPORT" \
     --out "$ASSEMBLY_DIR"
   ```

   This writes `$ASSEMBLY_DIR/releases/microcosm-us-2024-local-annual/`.
   It prints the build and the publish and promote commands.

   The assembler copies the annual build's release and build manifest
   claims (reviewed limitations, package versions, gates and the rest) and
   every artifact entry from the base build's local folder. Before the
   hand-over, the publish command downloads both manifests of the base
   build from the Hub into a new, empty cache, never from the Hub client's
   own cache, which returns a cached file whose ETag is unchanged without
   hashing it. It refuses the annual build unless every claim it inherited
   equals the published one and every artifact entry it carries, kind and
   role included, equals the published entry. It also refuses any artifact
   that neither the published base build nor the annual projection declares
   (the projection manifest, the acceptance report, and the H5 and receipt
   of each projected year `metadata.dataset_years` declares), such as a
   file added to the base folder after publication. Last, it refuses a base
   build that the repository's `releases.json` has withdrawn or does not
   list, as for a national base, reading `releases.json` into a new, empty
   cache as well, so a copy cached before a withdrawal cannot stand in for
   it when the Hub cannot be asked. Assemble from an unedited copy of the
   published base build.

**Acceptance resources.** Run acceptance alone on the 128 GiB host with
fast local storage. The file checks hold the base and one year at a time.
The runtime pass reloads the current year, retains only changed columns
from earlier files and computes all measures in batches of 5,000 households.
For 1.6 million households in each of three years, allow for 960 batch
simulations plus H5 reads and hashing. The runner prints each batch time
and records it in the evidence. At 30 seconds per batch, for example,
simulation alone would take about eight hours. The full runtime pass has
not been timed.

**Builder memory.** Two runs in December 2026, each projecting 1,875,610 households
to 2026 and 2027 from a 13.7 GB base H5, peaked at 94 GB and 98 GB of memory.
Run the builder alone on a 128 GiB host.

Before those runs we estimated 55 to 80 GB, for a 10 GB H5. In that estimate,
S is the base frame's size in memory: about the H5's size on disk, or more if
its text columns expand in memory. The peak comes inside the per-year export,
which holds about five full copies of the tables:

- the frame;
- the export copy;
- the base-year dataset;
- the year's tables;
- the year's dataset.

On top of those sit the slim aging frame, a fraction of S, and about 2 GB of
cell counts and engine objects. That comes to roughly 5.3 × S + 2 GB, or 55
to 80 GB. The calibration result's frame
shares the calibrated frame's tables instead of copying them, and the result is
released before the export. The write and the loader check each hold
about 2.5 × S.

**Builder wall time.** On 22 December 2026 the builder projected 1,875,610
households to 2026 and 2027 in 12.4 minutes on a Modal host with 8 cores and
128 GiB. The run peaked at 94 GB of memory. Before any run at this scale we
estimated 30 to 60 minutes for two years on an otherwise idle host. In that
estimate, the setup takes about 5 to 10 minutes: loading and hashing the
base, building the tax-benefit system, and the uprating map. Each year takes
about 12 to 25 minutes:

- calibration, 300 epochs over 1.6 million household weights and 164 cells,
  a few minutes;
- the export copies and the carried-column check;
- the fixed-format write and its round-trip read;
- the native reload.
