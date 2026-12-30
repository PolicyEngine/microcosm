# US annual static-aging candidates

`microcosm.build.us_annual_static_aging.build_annual_static_aging` creates a local
candidate containing one native single-year H5 for each year from the source year
through the requested end year (2035 by default). It reuses `static_aging` and
`multi_year_dataset`; it does not run the base calibration graph or publish data.

The same builder projects a build of the local-area release,
`microcosm-us-2024-local`, for the County Files; see
[US local-area annual projections](us-local-annual-projection.md). This page
covers the national line.

The inputs are an exact base H5 SHA256 and the ID of the base build it comes
from (`--parent-release`), the base build's dataset key (`--base-dataset`), the
population files (a PolicyEngine/chronicle checkout, `--chronicle-root`, or an
SSA population CSV with its exact SHA256), and the version, full commit, and
clean source checkout of the imported PolicyEngine-US model. Instead of the first three,
`--base-build-dir` can name the base build's folder: the builder reads the
H5's file name, its SHA-256, the build ID and the dataset key from the
build's manifests, and refuses an H5 whose bytes differ from them. When the
H5 is not in the folder, `--base-artifact-root` names the directory that
holds it. The two forms cannot be mixed. `--years Y [Y ...]` writes exactly
those projected years instead of every year through `--end-year`. The base
copy and the year map's base entry stay, and `settings.years` records the
choice. The national release contract still requires every year from the
base year through the last, so a national candidate built with `--years`
assembles only when those years are contiguous from the year after the
base. The caller supplies the base
build claim; assembly and publication authenticate that build and its base SHA
separately. The numerical environment must contain the reviewed model and
Microcosm packages.

After setting the input paths and reviewed pins, use the CLI in that environment:

```sh
uv run --no-sync python -m microcosm.build.us_annual_static_aging \
  --base-h5 "$BASE_H5" --base-sha256 "$BASE_SHA256" \
  --parent-release "$BASE_BUILD" --base-dataset "$BASE_DATASET" \
  --chronicle-root "$CHRONICLE" \
  --model-source "$MODEL_SOURCE" --model-commit "$MODEL_COMMIT" \
  --model-version "$MODEL_VERSION" --output-dir "$NEW_OUTPUT_DIR" \
  --base-year 2024 --end-year 2035
```

`$BASE_DATASET` is the key of the base build's dataset in its release manifest
(`default_datasets.national`): `microcosm_us_2024` for a new national build,
which is the default, or `populace_us_2024` for one of the builds the US switch
moved into folders. The base year's H5 and the family take that key. Each
projected year's H5 is `microcosm_us_<year>`, written as
`microcosm_us_<year>.h5`.

`$CHRONICLE` is a checkout of
[PolicyEngine/chronicle](https://github.com/PolicyEngine/chronicle) at or
after the commit Microcosm pins. Microcosm ships a pin of the two
population files Chronicle registers raw-only
(`microcosm/build/us_ss_area_population_pins.json`, package data generated from
Chronicle's manifests at that commit): SSA's 2024 Trustees Report table
(`ssa-trustees-population-tr2024`, `SSPopJul_TR2024.csv`) and CBO's January
2026 Social Security area projection (`cbo-ss-area-population-2026-01`,
`ss_area_population_2026-01.csv`). For each, the builder reads the
checkout's manifest at the pinned path and refuses it unless it is the
pinned registration (source and package ids, raw-only) of exactly one file
with the pinned name, vintage, size and SHA-256, and gives no key twice.
The manifest and the file must be regular files, not links, inside the
checkout, and the file's bytes must have the pinned size and digest. Both
files are checked, whether or not the build uses them, so a checkout that
differs from the pin is refused even when explicit arguments stand in for
its files. Each checkout file is read once: the build checks and parses
those bytes, never reading the path again before its end-of-build
recheck. The build then takes SSA's table as `--ssa-csv`
with its pinned digest and CBO's file as `--vintage-cbo-csv` (and, under
`--demographic-source cbo`, as `--cbo-csv` with its pinned digest). An
argument given explicitly takes precedence over the checkout's file. A
build from a checkout writes the same weights and tables as one given the
same files by path; under the default SSA source, its receipts also carry
the comparison below.
`inputs.chronicle` in the candidate manifest records the pin's commit, the
checkout's path and, for each registration the build took a file from,
which arguments it supplied (none, when explicit arguments stand in for
both files). The builder does not check the checkout's own commit; the
digests are what it checks. Without `--chronicle-root`, `--ssa-csv` and
`--ssa-sha256` are required, as before.

The builder uses the frame-anchored demographic targets, SSA ages 80–84 pooled at
80 and 85+ pooled at 85, 300 calibration epochs, seed 0, and a maximum weight ratio
of 5. `--aging-method raking` replaces the Adam calibration with bounded raking
([static aging](static-aging.md#weight-method)): the weights nearest the base
weights that meet every target the year keeps to `--margin-tolerance` (at
the ladder's pooling rung, a pooled cell's target stands in for the single
cells inside it).

- `--distance-form` picks what that distance sums over: `count` (default)
  sums it over households; `mean` sums it over persons, so each household
  moves on its members' mean multiplier
  ([distance form](static-aging.md#distance-form)).
- `--raking-bounds ladder` (the default) sets each year's household weight
  ratio bounds from its cell growth and, when every rung at a pooling step
  fails (a proof of infeasibility, a stalled solve or a numerical failure),
  pools single ages below 80 into five-year bands
  ([bounds ladder](static-aging.md#bounds-ladder)). It refuses
  `--min-weight-ratio` and `--max-weight-ratio`.
- `--raking-bounds fixed` keeps each household's ratio between
  `--min-weight-ratio` (default 0) and `--max-weight-ratio` (default 5).

A year whose cells raking cannot meet within such bounds fails the build:
with `RakingInfeasibleError` only when no such weights are proven to exist,
and otherwise with `RakingConvergenceError` or `RakingError`, saying the
cells are not proven infeasible
([fails closed](static-aging.md#weight-method)). `--marital-margin`
adds the marital-status split within each age band of 15 and over and sex;
it maps CPS `A_MARITL` codes 1, 2, 3 and 6 (married, including separated) to
married, 4 to widowed, 5 to divorced and 7 to never married, and refuses a base
without `A_MARITL` or a person aged 15 or over whose code it does not map.
That view, `A_MARITL_SS_AREA_STATUS`, is derived beside the CPS code table
`A_MARITL_STATUS` in `microcosm.build.cps_constants`, which imports only the
standard library, so importing the builder does not load
`microcosm.build.us_runtime`. A year in which a marital cell with a
positive count, in an age-sex group with a positive target, gets a target
that float64 rounds to 0 or below its smallest normal value stops the
build, naming the year, the group and the cell
([nested margins](static-aging.md#nested-margins)), and so does an age-sex
or marital cell whose frame-anchored target, from positive counts, is 0 or
below that value ([anchoring](static-aging.md#anchoring)). A cell the
population file counts 0 in the year is not refused.

Every base person must hold an age and sex cell the population file names:
a base whose persons hold any other cell stops the build before any year is
aged. So no person falls outside the cells, and the static-aging library's
`uncovered` record ([receipts](static-aging.md#receipts)), which counts such
persons and is always zero here, is not written to the receipts. The SSA
file's `Year` and `Age` labels are read as text and must be whole numbers
written in digits, as CBO's are ([anchoring](static-aging.md#anchoring)).

`--social-security-factor pooled`, the national line's default, gives the
Social Security columns (retirement, disability, survivors and dependents) one
shared factor over their sum ([column groups](static-aging.md#column-groups));
`per_column`, a legacy option and the local-area line's default, solves each
column's own factor, as earlier builds did. A stored `social_security` sum
borrows the pooled factor; any other column the engine maps to the Social
Security total fails the build until it is declared a member or a borrower.

Before any calibration, a pooled build makes two more checks, each of which
fails the build:

- The installed engine must grow all four types and the `social_security`
  sum by one national total, whichever of them the base stores. A
  declaration split across totals, or a column with no series or an index,
  fails, and the error names each column's series. Without this check, an
  engine that moved one type to another total would let a base storing that
  type pool it alone, while another type's reported twin kept a factor of
  its own.
- A stored `social_security` must equal the sum of the types the base
  stores on every person, to a relative 1e-12 of the larger of the stored
  sum's magnitude and the types' magnitudes summed (four float32 machine
  epsilons, about 4.8e-7, when a column is float32). A float64 sum of four
  values rounds by at most about 3.3e-16 of that scale on each side, so the
  tolerance admits rounding and a few further float64 steps, and a person
  whose types are all zero needs a sum of exactly zero. A person whose
  stored sum and types are finite but whose magnitudes sum past float64's
  largest value (about 1.8e308), as types of opposite signs near that value
  can while their sum stays finite, also fails: no relative tolerance of an
  infinite scale bounds the gap, so the check refuses rather than accept
  any stored value. Each error names the column, the number of persons and
  the first of them. A sum that also holds a type the base does not store
  would take a factor solved without that type. Its weighted total would
  then grow by the series' growth times its own weighted-total ratio over
  the stored types' (each ratio is the total under the year's weights over
  the total under the base weights, and the sum's is undefined when its
  base-year total is zero; [column groups](static-aging.md#column-groups)),
  so it would miss the series' growth, up or down, unless the two ratios
  happen to match. With retirement `[100, 0]` alone beside a sum
  `[100, 100]` and growth 1.2, weights moving from `[1, 1]` to `[2, 1]` give
  the factor 0.6 and take the sum's weighted total from 200 to 180 instead
  of 240; weights moving to `[1, 2]` give 1.2 and take it to 360. The check
  reads no weights, so it refuses such a sum whichever way the weights move.

`--demographic-source` names the file behind the age and sex cells and the
marital split: `ssa` (default, `--ssa-csv`) or `cbo`, CBO's Social Security
area population projection (`--cbo-csv` with `--cbo-sha256`; its `single`
status is never married). `--cbo-csv` is only the weights' file under the
CBO source; with the SSA source it is refused. One file feeds the weights
(the age and sex cells and, with `--marital-margin`, the marital split):
`--ssa-csv` under the SSA source, `--cbo-csv` under the CBO source. Under
the CBO source the SSA file is still needed (`--ssa-csv`, or the checkout's
file under `--chronicle-root`): the build checks its SHA-256 at the start
and the end and records it (`inputs.ssa`), but never parses it. The build checks the CBO file's SHA-256 at the start and the end, like
SSA's. For the weights it reads the weights' file once at the start (or
takes the bytes read from the checkout), checks the digest of those bytes
and parses the same bytes, never the path again, so a file swapped after the check (and restored before the end)
cannot reach the weights. The comparison file below is read separately,
for the receipts' comparison only, and never feeds the weights, even when
it is the weights' own CBO file, read a second time (a checkout's CBO file
serving both is read once, and its bytes serve both).

`--vintage-cbo-csv` names the file the receipts compare the weights' growth
with: CBO's January 2026 Social Security area projection
(`ss_area_population_2026-01.csv`), a comparison baseline pinned apart from
the model. The receipts do not attest that the selected model's factor series
were built from it: the model's parameter metadata can cite several vintages
without saying which supplied a value. Its bytes must hash to
`CBO_JANUARY_2026_SHA256` in `microcosm.build.us_annual_static_aging`
(`9f0d8b90...3dfe0`, taken from the Chronicle pin that
[PolicyEngine/chronicle#471](https://github.com/PolicyEngine/chronicle/pull/471)
registered), whatever `--cbo-sha256` says. `--chronicle-root` supplies this
file unless `--vintage-cbo-csv` names one. The build reads the file once, checks
those bytes before it parses them and parses the same bytes, and checks the
path again at the end; any other file stops the build before it writes
anything. Without `--chronicle-root` or `--vintage-cbo-csv`, under the CBO
source, `--cbo-csv` serves for the comparison when its `--cbo-sha256` is
that digest; the build then reads that file a second time, for the
comparison, and checks those bytes in the same way.
Without such a file, each receipt records the comparison as not made, with
the reason. The standard build above (`--chronicle-root`) makes the
comparison. A build given `--ssa-csv` alone, with neither
`--chronicle-root` nor `--vintage-cbo-csv`, has no such file, so its
receipts record the comparison as not made.

The build records all settings in the manifest. Every projected year starts
from the original frame; years are calculated and serialized individually to
avoid retaining the entire budget window in memory.

The source-year H5 is copied byte for byte. Projected files preserve all six
entities, columns, rows, IDs, and unscaled inputs. Household weights and mapped
monetary inputs change according to the existing static-aging operator. Signed
income inputs retain their separate positive and negative scale factors. Each
annual H5 uses root entity tables and an explicit `_time_period` equal to its
year. Logical and native-loader round trips compare all table values. Consumers
must select the exact annual file and year; its inputs are already projected.
On the national line the current publication contract requires table-format
storage with direct HDF fields. Fixed-format inputs, including missing nullable
booleans that require that storage format, are rejected before building and
need a separate certified layout contract. The local-area line writes the local
release's own fixed nullable layout instead.

The output directory must be new. A failed attempt retains its partial files and
`build_status.json`; rerunning requires another directory. `annual_manifest.json`
is written last, after all years finish and source/input hashes are rechecked.
It contains:

- `base`: source dataset, year, base build ID (`parent_release`), path, and
  SHA256.
- `inputs`, `model`, and `runtime`: SSA pin (`inputs.ssa`), the weights' CBO
  file under the CBO source (`inputs.cbo`), the vintage comparison file when
  one is read (`inputs.vintage_cbo`), the Chronicle registrations a
  `--chronicle-root` build took them from (`inputs.chronicle`), model commit
  and source hashes, actual
  implementation hashes (the marital code table's module among them), and
  dependency versions.
- `metadata.dataset_years`: a map from the source dataset to year-keyed annual
  dataset names, including the preserved source year.
- `artifacts`: annual names mapped to relative H5 paths, hashes, years, entity row
  counts, ordered columns, and round-trip receipts.
- Per-year projection receipt paths and hashes, containing the actual factors,
  parameter series, demographic targets and achievements, calibration fit, and
  the weight shift from the base weights (KL and chi-square distance, weight
  ratio range, effective sample size, share of households changed and largest
  cell error, with `unavailable` giving the reason for any null distance,
  effective sample size, weight-ratio statistic or cell error: a value
  float64 cannot hold is null with its reason, never 0, infinite or NaN);
  with `--marital-margin`, the marital cells' fit.
  Each receipt also carries:
  - `person_distance`: the KL and chi-square distance of the person-level
    weights from the base, beside Lagrange-dual lower bounds over weights
    that meet each cell to within `bound_tolerance`, with
    `unavailable_bounds` giving the reason for any null bound ("proven
    infeasible" only when a positive-target cell is held only by persons
    with a zero base weight) and `unavailable_distances` the reason for any
    null distance ([person-level bounds](static-aging.md#person-level-bounds),
    [distances in float64](static-aging.md#distances-in-float64)). A raking
    year's distances sit at or above its bounds, up to float64 rounding; an
    Adam year's can sit below them.
  - `skipped_cells`: every cell no record with positive weight holds,
    demographic or marital, under either method, each with its share of the
    projected population, the reason and the value the solver targets it at
    (`solver_target`, at pooling step 0: a year the ladder keeps at a pooled
    step targets the pooled cells instead); a marital row also names its
    age-sex group, its share of the group and the cells that carry the
    group's target. Each row's `unavailable` gives the reason for a null
    share (one below float64's smallest normal value) and is empty
    otherwise ([receipts](static-aging.md#receipts)).
  - `zero_source_cells`: cells a positive-weight person holds that the
    population file counts zero in both the base year and the year; each
    keeps the base's count. A held cell the file grows from zero stops the
    build ([anchoring](static-aging.md#anchoring)).
  - `bounds` (raking with the ladder): the rung the year used, its ratio
    bounds, the box built from the cell-growth range, any pooled cells and
    each attempt. A year whose growth range or box float64 cannot hold as
    0 or a normal number stops the build before any solve, naming the cells
    ([bounds ladder](static-aging.md#bounds-ladder)).
  - `raking` (raking only): the solve's iterations and its largest relative
    cell error, recomputed over the original cell matrix.
  - `composition` for the base and the projected weights: living-alone and
    married shares at 65+ and 85+ by sex, the share of persons 65+ who live
    with someone at least 20 years younger, mean household size and, with
    `A_MARITL`, widowed and never-married counts at 60+ and 65+. Without
    `--marital-margin` the weights target none of these. With it, the marital
    cells' targets imply the married shares and the widowed and
    never-married counts at 65+, and the 60+ counts except ages 60-64 (which
    share the 55-64 band), as closely as the year's fit meets those cells
    (raking to its tolerance, Adam approximately, a skipped cell not at
    all), so those check the fit rather than an untargeted outcome. The
    living-alone and multigenerational shares and mean household size stay
    untargeted either way. `marital_codes` records whether the base stores
    `A_MARITL` and, if it does, its `coverage` (the weighted share of
    persons whose code the mapping maps), `unmapped_persons` and up to ten
    `unmapped_codes`. A marital statistic is null, with its reason in
    `married_share_unavailable` or `unavailable`, when the base has no
    `A_MARITL` or any person in its population holds an unmapped code, a
    missing one included: a share over the mapped codes alone would leave
    those persons out. A share or mean is also null, with its reason, when
    its group has no weight (the group's count is then 0), or when the
    quotient is past float64's largest value or nonzero and below its
    smallest normal value; a share, count or mean is null when a weighted
    sum is past float64's largest value (two households of `1e308` made a
    married share of one half come out 0): a married
    share's reason is in `married_share_unavailable`, which is null exactly
    when the share is given, and every other one in the record's top-level
    `unavailable`, keyed by its path; on ordinary weights that is empty.
  - `geography_shares`: each state's (and, where the base has one, each
    county's) weighted household share in the base and the year, with the
    largest change, on the national line as on the local one. Weights
    whose total is not finite in float64 (two households of `1e308` made
    each share 0), or that give a value a positive share below float64's
    smallest normal value, stop the build, naming the cause, rather than
    write a share of 0 or one that lost its digits.
  - `column_groups` (with pooled Social Security factors): each group's
    series growth, its shared factor, its borrowers and its pooled totals.
  - `ungrouped_shared_series`: the national totals that more than one column
    follows outside every group (such as wages and taxable pensions), with
    those columns. Each still solves its own factor; grouping them is a
    follow-up.
  - `vintages`: the population paths the year rests on.
    `demographic` is the file behind the weights' cells (path, SHA-256,
    source, its population in the year and its growth since the base year).
    `weights` is the weights' own growth, targeted and achieved; the weights
    take each cell's growth, not the file's level, so their targeted growth
    averages the cells' growths over the frame's age-sex mix, where the
    file's growth averages them over the file's. A frame mix that matches
    the file's is enough for the two to agree, but not needed: when every
    cell grows at one rate they agree whatever the mix.
    `factor_demographics` is the comparison with CBO's January 2026 Social
    Security area projection (`vintage` `cbo_2026_01`), the pinned
    comparison baseline; it does not attest that the model's factors were
    built from that projection. It
    always names the `required_sha256` and says whether it was `compared`;
    when it was, it gives the file's path, SHA-256, source, population in
    the year and growth since the base year, and when it was not, the
    `reason`. `growth_ratio` is the weights' targeted growth over that
    growth, and is null when the comparison was not made. `aggregate` is
    PolicyEngine-US's population series, with each total's uprating chain
    and the references in each chain parameter's metadata block (not those
    attached to single values);
    `policyengine_us_growth_ratio` and `population_ratio` compare the
    weights with that series. `references` lists what each chain
    parameter's metadata cites; the receipt does not say which vintage the
    series or the totals follow. The record shows each gap; it does not
    remove one. A population, growth or ratio float64 cannot give is null,
    never 0, infinite or NaN, and does not stop the year: one over a zero
    denominator (a file that counts nobody in the base year, as an all-zero
    file does: its held cells then each keep the frame's count, since a
    file that grows a held cell from zero stops the build earlier, under
    [anchoring](static-aging.md#anchoring)), a sum or quotient past
    float64's largest value, a nonzero quotient below its smallest normal
    value, or a ratio of a withheld growth. `unavailable`
    gives the reason for each null value, keyed by its path
    (`demographic.growth`, `growth_ratio`). It is empty when the comparison
    is made and nothing is withheld. On ordinary counts each value is the
    plain quotient, and the `unavailable` of a build with neither
    `--chronicle-root` nor `--vintage-cbo-csv` (nor, under the CBO source,
    a `--cbo-csv` with the January 2026 digest) holds only `growth_ratio`,
    since it makes no comparison.

A complete candidate is not a certified release. It is published only as a
build of its own release, after a separate acceptance report passes and the
assembler below checks that the candidate, the report and the base build
belong together. This module supplies no certification override.

## Qualification and publication order

An annual family is published as a build of the release
`microcosm-us-2024-annual` in the US repository, `policyengine/populace-us`.
That release has the role `national` in `releases.json`, but it is never the
repository's default release, so publishing or promoting an annual build never
changes what `microcosm.data.load("us")` loads.

1. Qualify the base build under its existing contract with the intended
   country, Core, policyengine.py and calculator wheels. The base is a
   calibrated build of `microcosm-us-2024-national` that is already published
   in its folder, `releases/microcosm-us-2024-national/<base build>/`; the
   annual build runs the same contract on the base's files again. The
   published builds the switch moved into folders fail the current national
   contract, so in practice the base is a build made since. A source
   enrichment cannot be a base yet: its contract accepts an enrichment build
   only in the national release, so it refuses one in the annual release.
2. Build the candidate from the base build's H5 with the command above, giving
   the base build's ID as `--parent-release` and its dataset key as
   `--base-dataset`.
3. Run independent acceptance checks on the candidate's files. For every
   declared year, the base year included, record schema, source identity,
   year, demographics, input aggregates, and runtime acceptance. The runtime
   checks must use the intended policyengine.py and model, and must give the
   policy formulas the earlier years' annual inputs they read. Write the
   result as a schema-1 `us_annual_projection_acceptance` report with status
   `passed`, bound to the SHA-256 of the candidate's `annual_manifest.json`,
   to the model's commit and source hash, and to the country and Core
   versions.
4. Assemble the build. Download the base build's folder, with its H5, to a
   local directory, then run:

   ```sh
   uv run --no-sync python tools/assemble_us_annual_release_dir.py \
     --base-build-dir "$BASE_BUILD_DIR" --candidate-dir "$NEW_OUTPUT_DIR" \
     --acceptance "$ACCEPTANCE_REPORT" --out "$ASSEMBLY_DIR"
   ```

   The assembler refuses a candidate made from another build, with another
   base dataset key or another base SHA-256, and an acceptance report bound to
   another candidate manifest. It writes
   `$ASSEMBLY_DIR/releases/microcosm-us-2024-annual/`, holding the base
   build's files unchanged except its two manifests, plus the candidate
   manifest (`annual_manifest.json`), the acceptance report
   (`annual_acceptance.json`) and every per-year receipt. The H5 files go to
   `$ASSEMBLY_DIR/artifacts/`: the base-year H5 under the base build's file
   name, and one `microcosm_us_<year>.h5` for each projected year. Every file
   is a bare file name in the build's folder, and nothing pins a revision.
   The build ID is `<base build>-annual-<YYYYMMDDTHHMMSSZ>-<hex8>`, where the
   time is when the assembler ran, in UTC, and `<hex8>` is the first eight
   hex digits of the candidate manifest's SHA-256. The release manifest
   records the year map, the keys of the candidate manifest and the
   acceptance report, and `metadata.annual_projection_base`, which names the
   base build by `repo_id`, `release`, `build`, `path` and `sha256`. The
   assembler checks the result with the release contract, which runs the base
   build's own checks on the carried files and the annual checks on the added
   ones, requires every year from the base year through the last declared
   year so that policy lookbacks have their annual inputs, and moves it into
   place only if it passes. It prints the build, the release directory and the
   two commands to run next.
5. Publish with the printed `publish_command`. Before anything is handed to
   the emitter, the command reads the base build's `release_manifest.json` on
   the Hub, from its folder at `main`, and refuses unless its dataset has the
   base-year H5's file name and SHA-256, and every other file it declares,
   apart from the manifests and `sha256sums.txt`, is in the annual build's
   manifest with the same path and SHA-256, and unless `releases.json` lists
   the base build and has not withdrawn it. A Hub that cannot be asked (a
   403, or a server error after retries) stops the command with that error.
   Publishing does not make the build
   current. To make it the annual release's current build, run the printed
   `promote_command` after review, or add `--make-current` to the publish
   command. Either changes only the annual release.
6. Certify policyengine.py against the annual build, naming its release,
   `microcosm-us-2024-annual`, and its build. Certification must keep the
   complete year map and each year's exact file and SHA-256. Then release
   policyengine.py and update its consumers.

This route never makes an annual build the default. It augments the
same accepted base population; it does not promote another agent's new graph
candidate. A later graph release can supply a new base only after passing its
own qualification, followed by a fresh annual build and acceptance.

**Loading a year's file.** `microcosm.data.load` and `microcosm.data.download`
do not load annual files. They select a dataset through the registry by country,
year and variant. The US has two 2024 entries, which read
`microcosm-us-2024-national` and, with `variant="local"`,
`microcosm-us-2024-local`; no entry reads an annual release. From a national
build they load its `default_datasets.national` file, which in an annual build
is the base year's.
Read a projected year from the build's folder instead: download
`releases/microcosm-us-2024-annual/<build>/microcosm_us_<year>.h5` from
`policyengine/populace-us` at `main`, check its SHA-256 against that folder's
`release_manifest.json`, install a model and Core version that manifest lists
as compatible, and pass the file's path to `USSingleYearDataset`. A build
folder never changes once published, so the path names the same bytes for
good. Once policyengine.py is certified against the annual build, it makes
this selection for its users.
