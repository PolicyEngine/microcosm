# The release contract

What a Microcosm build must be before anyone may serve it, for every country.
A build reaches users in three steps, the same for the US and the UK:

1. **The build and its checks.** The country's builder makes the build, and
   `tools/certify_build.py` certifies it. Every check of what the data shows
   runs in this step.
2. **Upload and promotion.** `microcosm-publish-release-build` hands the
   certified build to the emitter, which writes it into its own folder on
   Hugging Face, and a promotion makes it the release's current build.
   Upload runs the checks that do not read the data, plus a basic
   simulation.
3. **policyengine.py's certification.** policyengine.py pins a published
   build in its bundle. That step belongs to policyengine.py and exists for
   compatibility.

The commands for each step are in the
[national build runbook](national-build-runbook.md). This document says what
each step checks, writes and refuses, and then states the five contracts, C1
to C5, each in the step that enforces it, with what its version 1 still
plans.

Nothing in this document refuses anything. It, its golden fixtures and their
tests describe and freeze; they do not change what publishes. Each statement
about what the code does cites the function that does it. Statements about
policyengine.py name the commit they were read at.

## History

Max ruled ARCH-1 yes on 2026-10-15 (cos d1160). The ruling adopted one
release contract for every country, frozen at the shape of the UK national
release, and set 2026-11-06 as the date from which publishing refuses a
build that does not conform. From that date `microcosm-publish-release-build`
refused a build that failed C1 as the code enforced it, or that recorded
progress uploads it never delivered (C3). Decision cos d1161 closed the five
pull requests of the graph-native branches (#1011, #995, #996, #999 and
#1002) on 2026-10-15 and kept the branches. This document replaced the
planning file `docs/us-uk-release-path.md`, which never reached main. Two of
that file's rules carry over: record every reference period explicitly
instead of reading it from a file name (C1's declared identity), and make
every dashboard and release verdict refer to the same bytes (C1's SHA-256
bindings).

On 2026-12-02 Anthony agreed the three steps above, and microcosm#1880,
#1871, #1882, #1875, #1890, #1972 and #1977 moved the checks into them. Max
decides when the version-1 refusals of C1 to C4 start.

## Step 1: the build and its checks

### The builders

| Country | Builder | Its build folder |
| --- | --- | --- |
| US | `tools/route_a/route_a.sh`, which drives `tools/build_us_fiscal_refresh_release.py` | the builder's `--out`: `build_record.json` at the top, the dataset and weights in `artifacts/`, the build's reports in `build/` |
| UK | `tools/run_uk_cut.py`, which runs the spine build, the national calibration (`microcosm-build-uk`), the comparison with a reference build and the reform validation (`tools/validate_uk_reforms.py`) | `<work dir>/cuts/<label>-<commit>/`, in the same layout, with UK-only folders (`spine/`, `reference/`, `logs/`) beside it |

A build stops once it has written its dataset, its reports and
`build_record.json`. Nothing it writes can be published until it is
certified.

### Certification: `tools/certify_build.py`

`tools/certify_build.py <build folder>` certifies a finished US or UK
national build. It reads `build_record.json`: a record of `kind`
`microcosm_us_national_build_record` is a US build, and a record with no
`kind` whose pipeline is `uk-frs-calibration` is a UK build. It refuses
anything else.

- **US.** It calls `certify_main` in `tools/build_us_fiscal_refresh_release.py`
  with the folder and the US options unchanged. Certification runs at the
  build's own commit, or at a descendant that changes only files
  certification never runs (`_certifying_commit`), from a clean worktree,
  with the packages the build was built with. It runs the checks after
  export on the written dataset, compares the build with a build of
  `microcosm-us-2024-national`, chooses the tier, and writes the release
  folder `releases/<release>/` with both manifests. The certified tier, the
  default, places the build in `microcosm-us-2024-national` and refuses a
  build that recorded failed release checks. `--evidence-release` places it
  in `microcosm-us-2024-evidence` instead, and needs an owner issue for
  every failure (`--evidence-failure-owners`, then the register
  `evidence_failure_owners.json`). A build certified at either tier is never
  certified again.
- **UK.** It refuses the US-only options, takes every input from the build
  folder and from `<work dir>/inputs/`, and runs the UK certification
  (`microcosm.build.uk_runtime.release_cut_certifier`). Certification runs
  its own checks of the spine, the reform validation, the clone index and
  the score receipt (part `national_release` of `uk/checks.json`), then the
  UK national checks over the calibrated dataset (part `national`), writing
  each part's `*.check_results.json`, and composes the
  record from three check reports: the spine build's (`spine_gates.json`),
  the calibration step's (`terminal_gates.json`) and its own
  (`release_cut_gates.json`). It then runs the UK assembly
  (`tools/assemble_uk_release_dir.py`), so the folder ends with
  `releases/microcosm-uk-2024-25-national/`. `tools/run_uk_cut.py` runs this
  as its one `certify` step, after its `reform-validation` step.

Either way the release folder holds both manifests, every check report and
`release_certification.json`, and is ready for step 2. The command replaced
`tools/certify_us_national_build.py` and `tools/certify_uk_release_cut.py`,
which are gone.

The checks certification runs:

| Check | US | UK |
| --- | --- | --- |
| The build's recorded release checks | the build record's failed release checks, which refuse the certified tier | every check in each of the three reports' parts of `uk/checks.json` (`spine`, `calibration`, `national`) must have passed, and the parts' spec SHA-256 values must match the pins in `contract.py` |
| Universal Credit coverage (#1880) | none | `uk_universal_credit_coverage`, a release-blocking entry in `uk/checks.json` run in the national calibration step: Universal Credit benefit units and spend in Great Britain each within 10% of the figure the build calibrates to |
| Reform validation (#1875 for the UK) | `reform_validation.json`, written by the build; required | `reform_validation.json`, from seven of HMRC's ready-reckoner changes; refused when missing, scored on another file, naming another release, or lacking a configured reform or a finite effect (`uk_reform_validation_record` in `microcosm.build.uk_runtime.release_certification`). No difference from HMRC's figure refuses a build |
| Comparison with a build of the release (#1890 for the US) | `tools/score_us_release_head_to_head.py` scores the build and the release's current build (or the listed build `--reference-build` names) on one target registry; the scorecard is `us_certification_comparison.json`. No threshold applies | `score_vs_reference.json`, against the release's current build or a pinned one, and what changed since a fixed baseline build (`since_baseline`) |
| The data checks upload used to run (#1882) | the US critical-target set (`_check_us_critical_target_fit`), source coverage (`_check_source_coverage_diagnostics`), stored inputs (`_check_us_stored_input_evidence`) | none |
| Reform validation complete, and progress uploads delivered (#1882) | `complete_build_checks`, below | `complete_build_checks`, run by the assembly |

### The build's checks: `complete_build_checks`

Every command that finishes a calibrated build (not a source enrichment,
which runs its own contract in full at upload) calls `complete_build_checks`
(`microcosm/data/build_checks.py`) once both manifests are written: US
certification, the UK national and dense assemblers, the US annual
assembler (`tools/assemble_us_annual_release_dir.py`), the `package` stage of
the US local-area builder (`tools/build_us_acs_local_release.py`) and the
spec-driven assembler (`microcosm.build.spec_release_assembly`, which BE's
builds use). It:

1. refuses a reform validation that skipped its out-of-sample reforms
   (`reform_validation_failure`), and, in US certification, a missing one,
   unless given `--allow-incomplete-reform-validation`;
2. refuses progress uploads that never reached the staging repository
   (`staging_failure`, through `staging_undelivered`), unless given
   `--allow-missing-staging`;
3. runs the release contract with its data checks (`validate_release_dir`,
   or `validate_evidence_release_dir` for the evidence release);
4. writes a `build_checks` object into `build_manifest.json`: its schema
   version, the build, the command and the overrides it was given.

An annual build carries its base build's reform validation and staging
record, which the base's checks judged, so its assembler skips the first
two refusals. `tools/certify_build.py` takes `--allow-missing-staging` for
either country and `--allow-incomplete-reform-validation` for a US build
only, and lists the overrides it was given in the record's `overrides`. For
a UK build it gives `--allow-missing-staging` to the assembly too, and
without it refuses a build whose progress uploads never arrived before it
certifies anything.

US certification writes the record before its final build checks run.
When those checks refuse a build after scoring, the record and both
manifests stay, the build manifest carries no `build_checks`, and the
attempt is added to `certification_failures.json`. Upload runs those checks
for such a build (step 2).

### What step 1 writes

| File | Written by | What it holds |
| --- | --- | --- |
| `build_manifest.json` | US certification; the UK assembly | the code (with each part's policy digest, `code.check_parts`, once the part files exist), runtime, dataset and calibration records, the check results, the staging record and `build_checks` (C1, C3) |
| `release_manifest.json` | the same | the release, the build, the compatible packages, and every artifact by role and SHA-256 (C1, C2) |
| `release_certification.json` | US certification; the UK certification | the certification record (C1), listed in the release manifest under the key `release_certification` |
| the check reports, the reform validation and the comparison report | the build and certification | each named in the record by file name and SHA-256 |
| `certification_failures.json` | US certification | each failed attempt (kind `microcosm_us_certification_failures`), beside the release folder |

### The Social Security columns in US release files

A US release file's person table stores a person's four Social Security
amounts as `social_security_retirement_reported`,
`social_security_disability_reported`, `social_security_survivors_reported`
and `social_security_dependents_reported`: the inputs policyengine-us reads,
from which it computes `social_security_retirement` and the other three.
Microcosm's build code uses the names without `_reported`.
`microcosm.data.us_stored_names` holds the four pairs. Every build that
writes a US release file from its frame (the national release, the
local-area release and the projected years of an annual build), and every
place that builds a policyengine-us dataset from Microcosm's tables, renames
the person table's columns with `stored_tables` (or `stored_columns`, or
`stored_layout` for a record of each table's columns), at the same positions,
except the local-area release, whose streamed write stores the four renamed
columns at the end of the person table. A tool that hands a written file to
policyengine-us as it is (the household measures, the reform validation, the
release simulation script) passes the file's own names, which policyengine-us
reads either way. Every reader that hands a release file's tables to build
code, the local-area staging builder's `--base-h5` reader, the transport donor
reader and the post-export probe included, renames them back with
`build_tables` (or `build_columns`). A file written before this rule stores
the names without `_reported`, and the readers accept it.

A source enrichment (`microcosm.data.h5_enrichment`,
`microcosm.data.h5_boolean_append`) keeps its parent's names: it copies its
pinned parent file byte for byte and appends one column, so an enrichment of a
parent written before this rule stores the names without `_reported`, and its
own check does not refuse them. The household samplers
(`tools/sample_us_export_households.py`, `tools/sample_us_base_households.py`)
write their subsample through the release writer, which stores the
`_reported` names, and compare it with its source under those names. The
release schema manifest (`tools/us_release_schema_manifest.py`) lists the four
pairs as declared renames. The operator's command
`python -m microcosm.data.stored_inputs` reports what the engine does not
define, as source enrichment's check does; the four names without `_reported`
are refused by the two release checks below, not by that command.

The national release's stored-input check (`_stored_input_gate_failures` on
the export frame, `_written_stored_input_verdict_mismatch` on the written
file) and the local-area release's `package` stage (`_require_stored_inputs`,
which calls `require_h5_stored_inputs` with
`refuse_social_security_build_names=True`) refuse a file that stores one of
the four names without `_reported` on any table, with a line that names the
`_reported` column to store (`old_name_failures`). The national check lists
each such column in its `refused` list, with one failure line each. Source
enrichment's check leaves that option off.

An annual build's base year is its base build's file, unchanged. Its projected
years store the `_reported` names, so over a base written before this rule
the two differ in those four names only. The annual projection checks
(`_check_native_identity` and `_check_fixed_native_identity` in
`microcosm.data.annual_projections`) and the annual candidate reader
(`microcosm.build.us_annual_candidate`) accept that difference, and each
year's `columns` record names its own file's columns.

### Other builds

Only US national, US evidence and UK national builds go through
`tools/certify_build.py`. The others finish in their own command, which
calls `complete_build_checks` (or runs its own contract), and carry no
certification record of their own:

| Build | Command that finishes it |
| --- | --- |
| US local-area (`microcosm-us-2024-local`) | the `package` stage of `tools/build_us_acs_local_release.py` |
| US annual and local-annual projections | `tools/assemble_us_annual_release_dir.py`; an annual build carries its base build's record unchanged |
| US source enrichments (into the national release and `microcosm-us-2024-receipt-donor`) | `tools/build_us_spm_role_enrichment.py`, `tools/build_us_receipt_enrichment_release.py`; their contract is `validate_source_enrichment_candidate` |
| US compatibility recertifications | none: Microcosm no longer makes them, and upload and the contract refuse one ([the recertification page](us-compatibility-recertification.md)) |
| UK dense (`microcosm-uk-2024-25-dense`) | `tools/assemble_uk_dense_release_dir.py`; its check report, `uk_local_gates.json`, is its verdict |
| BE (`BE_RELEASES`) | `tools/assemble_spec_release_dir.py`, which also verifies, stages and uploads the build |

## Step 2: upload and promotion

### Upload: `microcosm-publish-release-build`

`microcosm-publish-release-build <release folder>`
(`microcosm.build.release_publication`) is the only command that publishes
a build. It refuses, in this order, before it hands anything to an emitter:

1. a release folder whose name `publishes_to_build_folder` rejects (`main`);
2. what `publication_refusal` (`microcosm/data/release.py`) refuses: first a
   US compatibility recertification, which Microcosm no longer publishes
   (`publish_release_build` refuses one first too, through
   `_refuse_recertification`), then the
   output of a build marked as a smoke run and, for a build without a `build_checks`
   record only, an incomplete reform validation and undelivered staging,
   each unless given its override flag; either flag for a build whose checks
   already ran;
3. `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE`, which the emitter would
   inherit (`_refuse_offline`);
4. a release manifest that does not name the folder's release, a build and
   one repository (`build_folder_identity`);
5. any `latest*.json` file in the repository (`_refuse_pointer_files`);
6. for a build whose own certification record names it and whose build
   manifest has no `build_checks` record (a US certification its final
   checks refused), the build checks, which it then records with the
   command `microcosm-publish-release-build` and the overrides given here
   together with those the record lists (`complete_build_checks_at_upload`);
   `--preflight-only` skips this step;
7. a build that breaks its release contract, names a repository other than
   `--repo-id`, declares a role other than its US release's role in
   `US_RELEASES`, ships a file whose SHA-256 differs from its manifest,
   omits a required donor receipt or supplies invalid donor evidence
   (`prepare_build_folder_release`);
8. an annual build whose base build is not served as the annual build
   carries it (`require_base_publication`), or whose base build is withdrawn
   or not listed in `releases.json` (`require_offered_build`);
9. a build whose basic simulation refuses it (below);
10. an emitter whose credential cannot write the repository
    (`write_access_problem`).

`--preflight-only` runs the rest and reads nothing from the Hub: it skips
items 3, 5, 6, 8 and 10.

**What upload checks.** For a build with a `build_checks` record,
`prepare_build_folder_release` passes `data_checks=False` to the contract.
The contract then skips the US critical-target set, the US source-coverage
checks, the US stored-input check (with the two manifests' agreement on the
`gate_evidence` and `stored_inputs` blocks and the build manifest's
policyengine-us runtime) and a local-area build's check results in
`gate_summary.json`. It still checks the required files, both manifests,
their agreement, the certification record and the SHA-256 of every file.

Publication preparation also validates any supplied `transport_donor_evidence`
after hashing artifacts, even when `build_checks` is recorded. The draft
consumer binds the receipt to the release, build and dataset. It compares the
recorded graph digests and selected profiles across both manifests and
refuses measurement-only fills. It does not inspect graph bytes.
Only the repository selects mandatory IDs through its
`TRANSPORT_DONOR_EVIDENCE_RELEASES` set, initially empty pending producer
binding and identity migration. Existing US/UK graphless routes and historic
reads are unchanged. The [draft protocol and transition](release-donor-evidence-draft.md)
records the current BE omission gap and the work required before activation.

Three kinds of build still get data checks at upload:

- a build without a `build_checks` record: one made before builds recorded
  their checks, and a US certification its final checks refused, gets the
  whole contract;
- a UK dense build gets its whole contract either way
  (`_validate_uk_dense_release_dir` takes no `data_checks` argument);
- a source enrichment gets its own contract in full either way.

**The basic simulation** (`microcosm.build.release_simulation`). After the
contract and an annual build's base check, upload simulates each of the build's local
dataset files; an annual build simulates each projected year's file, not
its base year's. Each file runs in a throwaway environment
(`uv run --isolated`) with the model package and policyengine-core versions
the release manifest says the build was built with and the Python
version the build manifest records (`runtime.python`, else
`code.runtime.python`, else, for a build that records none such as a UK
dense build, the command's own). The environment runs
`microcosm.build.release_simulation_script`: a random sample of 2,000
households (`SAMPLE_HOUSEHOLDS`) drawn with the seed `SAMPLE_SEED`, their
weights scaled to the file's total weight, and the weighted total of each
output in `OUTPUTS` for the year the file stores:

| Country | Outputs |
| --- | --- |
| both | `household_net_income`, `income_tax` |
| UK | `universal_credit`, `child_benefit`, `state_pension`, `pension_credit`, `housing_benefit` |
| US | `snap`, `ssi`, `eitc`, `refundable_ctc`, `social_security` |

`require_passed` refuses the build when the environment or the script
fails, or an output has an error, a missing value, no total, or a zero or
negative total. Nothing is compared with targets. A BE build is not
simulated, and the reason is printed; no option skips the simulation for
any other build. `--preflight-only` runs it. The
result is the `simulation` block of the command's JSON output and one line
on stderr.

**The hand-over.** The command hands the emitter a `PublishRelease`
request: the repository, the release, the build, the release's role,
whether to make the build current, and each file with its role and SHA-256.
The emitter's release writer (in the separately installed
`microcosm-emitter`) commits the build's folder, `releases/<release>/<build>/`,
and its entry in `releases.json` in one commit.

**The check after the hand-over.** Once the upload has landed,
`_check_hub_copies` compares the SHA-256 that Hugging Face reports for each
file at the receipt's commit with the file handed over (for a file kept out
of LFS, its git blob SHA-1). The JSON output reports it as
`check_after_hand_over`. A difference exits 1, says what differs and what to
do (withdraw the build), and undoes nothing. A check that could not run
says so and advises repeating it.

### Promotion

Publication of a release whose builds are not verified lists a build without
making it current. Such a build becomes current in one of three ways:

- `microcosm-promote-release-build <repository> <release> <build>`
  (`promote_main`, `promote_build`);
- `microcosm-publish-release-build <release folder> --promote`
  (`promote_release_build`), which reads only the repository, release and
  build names from the folder's manifest and then calls `promote_build`;
- `--make-current` at publication.

For a release whose builds are verified (`release_is_verified`), the build's
verification report decides both instead
([automatic promotion](automatic-promotion.md)): upload refuses a folder
whose report is missing, no longer matches its files, is not a release
candidate's or failed its build group, and makes the build current without
`--make-current` exactly when the report passed, lists no waived outcome and
compared the build with the current build `releases.json` names; a
`--make-current` the report does not allow is refused. A promotion names the
report's SHA-256 and, without `--forced-reason`, makes current only such a
build.

`promote_build` refuses a release `publishes_to_build_folder` rejects, any
`latest*.json` file, and a build `releases.json` does not list or lists as
withdrawn. It downloads the build's manifests from its folder, refuses a
compatibility recertification (which a consumer loads with `build=`), then
downloads the build's dataset files, refuses a file whose SHA-256 differs
from the release manifest, and runs the same basic simulation
(`_simulate_published`). A BE build downloads no dataset file. It runs
neither the release contract nor `publication_refusal`. It then hands the emitter a `PromoteBuild` request.
Once the promotion has landed, `_check_promotion` checks that, for a release
the registry names, `microcosm.data.load` with no build named, run in a
throwaway environment with the build's versions, returns the promoted
build; for any other release (the registry names no BE release) it checks
that `releases.json` names the build as current. A failed check exits 1, says
what to do (make the previous current build current again), and undoes
nothing. Making an older build current again is the same promotion.

`--make-current` gets the upload's checks only: it neither downloads the
build again nor runs `_check_promotion`. An upload that makes a verified
build current runs `_check_promotion` once the Hub's SHA-256 values match.

`microcosm-withdraw-release-build <repository> <release> <build>`
(`withdraw_release_build`) sets a build's `withdrawn` flag. The emitter
refuses to withdraw the current build or a build the record does not list.

### The collector

Every change names its own release and build for the collector
(`collector_provenance`), and the emitter submits to it once the change has
landed:

| Change | What the emitter submits | What it names |
| --- | --- | --- |
| Upload, with or without `--make-current` | the build's calibration diagnostics, both manifests and, when present, `parent_build_manifest.json`, `reform_validation.json` and `verification_report.json`; when the upload makes its build current, also the `releases.json` of its commit, as a `releases-record` submission | the uploaded build |
| Promotion, including making an older build current again | `releases.json` at the commit the receipt reports, as a `releases-record` submission | the release's current build after the change |
| Withdrawal | `releases.json`, as a `releases-record` submission | the current build it left in place |

The command waits for the collector to accept the submission and prints its
status. A collector that receives nothing or refuses it is a warning and
never fails the change. A change that leaves the release with no current
build sends nothing (`NO_CURRENT_BUILD`). Every `releases-record` submission
says what the change was (`provenance.promotion`): a publication, a promotion
or a withdrawal, the build current before it, the withdrawn build, the
SHA-256 of the verification report a promotion names or a publication adds,
and the forced reason.

### Builds certified before `tools/certify_build.py`

Upload accepts two older certification formats, for builds certified before
`tools/certify_build.py` existed, only until Anthony says no such build
remains:

- a US national or evidence build with no `release_certification.json`
  whose two manifests both carry a `certification` block
  (`_check_old_format_us_certification`);
- a UK national record of kind `uk_release_certification` at schema 4
  (`_check_old_format_uk_release_certification`).

Formats the code refused before then stay refused: UK schemas 2 and 3, and
a US build with neither the record nor the block.

## Step 3: policyengine.py's certification

policyengine.py serves the build its bundle manifest pins. Its
`scripts/bundle.py certify-data` reads a published build's release manifest
from its folder at the commit that published it and records the
certification in the bundle; `validate_release_manifest`
(`src/policyengine/provenance/certification.py`) decides the compatibility
basis (C2). The step belongs to policyengine.py, not Microcosm, and checks
compatibility only. For both countries, policyengine.py's
`scripts/bundle.py certify-build` prepares the certification pull request
from a policyengine.py checkout and runs `certify-data` itself
([Certifying a build](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#certifying-a-build),
[Regional routes](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#regional-routes),
[Microcosm certification runbook](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/runbooks/microcosm-certification.md)).

Read at policyengine.py `f49e8e9` (2026-12-04), bundle 6.22.2 pins both
countries by build folder: the UK build
`uk-frs-calibration-attempt-20261203T195135Z-6608c43f` of
`microcosm-uk-2024-25-national` on the built basis, and the US build
`populace-us-2024-spm-20260915` of `microcosm-us-2024-national` on the
`legacy_compatible_model_package` basis.

## The five contracts

| | Contract | Freezes | Step | Enforced today by | Golden fixture |
| --- | --- | --- | --- | --- | --- |
| C1 | Release manifest and certification | the release folder's files, both manifests and the certification record | 1, with its upload checks in 2 | `validate_release_dir` (`microcosm/data/contract.py`), which `complete_build_checks` runs in step 1 with its data checks and `prepare_build_folder_release` runs in step 2; `validate_evidence_release_dir` for `microcosm-us-2024-evidence` | `v1/c1/` |
| C2 | Loader compatibility | one rule admitting a model and Core version against a release | 2 and 3 | `microcosm.data.loader` and policyengine.py, separately | none |
| C3 | Staging and run outcome | how a build records and delivers its end | 1 | `complete_build_checks` through `staging_undelivered`; `publication_refusal` in step 2 for a build without a `build_checks` record | the staging fixtures |
| C4 | Logbook | one durable row for each build attempt that ends | 1 | nothing refuses on it | none |
| C5 | Publish and registry | the build-folder layout, `releases.json`, release names and the registry | 2 | `microcosm-publish-release-build`, `microcosm-promote-release-build`, `prepare_build_folder_release`, `publishes_to_build_folder`, the emitter's release writer, `parse_releases_record` and `microcosm.data.registry` | `v1/c5/` |

### C1: the release manifest and certification

#### Today

`validate_release_dir(release_dir)` holds the release contract. Step 1 runs
it with its data checks; step 2 runs only its upload checks for a build that
recorded its own (see [What upload checks](#upload-microcosm-publish-release-build)).
A build of `microcosm-us-2024-evidence` answers to
`validate_evidence_release_dir` instead. Promotion runs no contract.

The validator reads the release's name from the folder. For a release that
publishes each build into its own folder, the folder carries the release's
name, such as `microcosm-us-2024-national`. `publishes_to_build_folder`
lists those releases: the UK national and dense releases, each UK
local-area release the registry names, the six US releases in `US_RELEASES`
and BE's two releases in `BE_RELEASES`. For a build in the tagged layout
the folder carries the build's id, such as `populace-us-2024-<sha>-<date>`.

Before it dispatches, the validator refuses a UK local-area name that no
registry entry names (`_refuse_unregistered_uk_local_release`), a
build-folder build that declares annual years outside the two annual
releases (`_refuse_misplaced_annual_years`, `US_ANNUAL_BASE_RELEASES`), and a
build of `microcosm-us-2024-receipt-donor` that is not a source enrichment
(`_refuse_a_receipt_donor_that_is_not_an_enrichment`). It then dispatches in
three steps:

1. **Release type.** `source_enrichment` goes to
   `validate_source_enrichment_candidate`, and
   `compatibility_recertification` is refused: Microcosm no longer publishes
   compatibility recertifications
   ([the recertification page](us-compatibility-recertification.md)). An absent
   `release_type`, or `calibration`, means a calibration build; any other
   value is refused. A declared annual projection is checked by
   `validate_annual_projection_extension`.
2. **Dataset role.** `dataset_role` is `national_default` (also when
   absent) or `non_default_local_area`. A local-area build goes to
   `_validate_local_area_release_dir`, or to `_validate_uk_dense_release_dir`
   for the UK dense release.
3. **The release name.** Everything else keys on the folder's name:
   - `required_release_files(release_id)` adds `us_source_coverage.json` for
     a US release, `terminal_gates.json` (the calibration step's check
     report) for a UK exact-k id (`populace-uk-<year>-<tier>-k<N>`),
     `release_certification.json` for `microcosm-uk-2024-25-national`, and
     returns `BE_REQUIRED_RELEASE_FILES` (adding `source_coverage.json`,
     `demographics.json` and `reform_validation.json`) for a BE release.
     `is_us_release` accepts the six `US_RELEASES` names and any
     `populace-us-` id. Any other name gets the three base files:
     `build_manifest.json`, `release_manifest.json` and
     `calibration_diagnostics.json`. The validator skips the diagnostics
     file when the release manifest records that generating it failed
     (`_calibration_diagnostics_required`).
   - `_expected_model_package(release_id)` names `policyengine-us` for a US
     release, `policyengine-uk` for a name that starts `microcosm-uk-` or
     `populace-uk-`, and `None` otherwise, which skips the model-package
     checks.
   - `publishes_to_build_folder(release_id)` chooses how both manifests name
     the build.
   - The US critical-target, stored-input, source-coverage and dataset-file
     checks fire on `is_us_release`; the UK identity checks fire on the
     `populace-uk-` prefix and the exact-k pattern.

**The manifests.** A `calibration` build in the national-default role must
carry:

- **`build_manifest.json`**: `code` with `repository`, a 40-character
  `git_commit` and `git_dirty: false`; `runtime` with resolved `python`,
  `policyengine-core` and, when the name implies one, the model package;
  `dataset` and `calibration` with file names and SHA-256 values; and a
  `gates` object, the build's check results (`_check_build_manifest`). In a
  build folder it carries `release`, equal to the folder's name, and
  `build`, and none of the retired fields `build_id`, `attempt_id` and
  `cut_tag` (`_check_build_folder_identity`). The build's name must match
  the emitter interface's identifier rule (`_SAFE_IDENTIFIER_RE`): a letter
  or digit, then up to 127 letters, digits, dots, underscores or hyphens.
- **`release_manifest.json`**: `schema_version` 1
  (`RELEASE_MANIFEST_SCHEMA_VERSION`); a non-empty `compatible_core_packages`
  list that includes the built Core version and, when the name implies a
  model package, a `compatible_model_packages` list that includes the built
  model version; `data_package`; and `default_datasets.national` naming a
  `microdata` artifact (`_check_release_manifest`). In a build folder it
  also carries `release` and `build` (`_check_build_folder_builds_agree`
  refuses two manifests that name different builds), `built_at`,
  `built_with_core_package` and `built_with_model_package`
  (`_check_build_folder_release_details`), and `artifacts`, each with
  `kind`, a bare file name as `path`, `repo_id`, `sha256` and `role`, and no
  `revision` (`_check_build_folder_artifacts`). `release_artifact_role`
  fixes the role: `dataset` for the microdata, `calibration_weights` for
  the weights, for an Orrery input (kind `orrery_input`) the role its bare
  file name gives it (`orrery_schema` for `graph.schema.json`,
  `execution_overlay` for `graph.execution.json`, `orrery_upstream` for each
  `upstream-<sha256>.json`; any other file name is refused), otherwise the
  artifact's key.

**The check results and the verification report.** A build of the US
national, US local-area, UK national or UK dense release may ship
`check_results.json` and `verification_report.json`, listed together in the
release manifest under the keys `check_results` and `verification_report`
with kind `diagnostics` (`_ships_check_results_and_report`; one without the
other is refused). The build manifest's `code` then records `git_commit` and
`check_parts`: for each part the contract lists for the release
(`_BUILD_MANIFEST_CHECK_PARTS`), the `run.policy_sha256` that the part's own
file recorded, which the build's writer copied (US national `national` and
`national_release`; US local-area `local`; UK national `calibration`,
`national_feed`, `national` and `national_release`; UK dense `calibration`,
`national`, `local`, `local_diagnostic` and `local_release`).
The map is keyed by release and `release_type`; the key with no
`release_type` covers every `release_type` the release has no key of its
own for. A source enrichment (`release_type` `source_enrichment`) of the US
national release or of `microcosm-us-2024-receipt-donor` has one part,
`source_enrichment`, and the source-enrichment branch of `validate_release_dir`
checks its two files the same way, after `validate_source_enrichment_candidate`
(`_check_source_enrichment_check_results`); an enrichment that lists neither
is checked as before.
`_check_check_results_and_report` requires that:

- both files parse with `CheckResultsV1` and `VerificationReportV1`
- the report names the release, the build both manifests name and the
  release's country, and the check results name that country
- the report's `build_commit` is the build manifest's `code.git_commit`
- every part ran under the country's `checks.json`
- `code.check_parts` names exactly the release's parts, each with the
  digest its part records in `check_results.json`; a part from another run
  (the US `base`, `pool` and `release_check_preflight`, the UK `spine`) is
  compared with nothing
- the report's `check_results` names `check_results.json` with its SHA-256,
  and each of its `data_files` is a file the release manifest lists, with
  the same SHA-256, covering every microdata file and
  `calibration_diagnostics.json` when the release ships it
- the build group passed, in the least strict mode of every part but the
  promotion parts (`least_strict_check_group_mode`), and agrees with those
  parts' results: each part finished, and the group's `blocking` names
  exactly the entries whose outcome blocks, the rule the verification
  command computes the group by

A build that ships them needs none of the older check reports they replace:
`gate_summary.json` in either local-area release and the UK national build's
three check reports. The certification record no longer has to name its
check reports, and the verdict readers of the replaced files are skipped, as
is the US source coverage's stored verdict; the checks that recompute from
the data files run either way. Two check reports a US national record names
stay required, as the task's design keeps them: `us_source_coverage.json`,
from which `_check_us_fiscal_source_consistency` recomputes, and, with data
checks, `stored_inputs.json`, which `_check_us_stored_input_evidence` still
reads, verdict included. A build of either annual release carries its base
build's two files unchanged, and the contract checks them against the base
build (`_check_annual_build_s_base_report`): the report must name the base
release and the build `metadata.annual_projection_base` names, cover the
copied `check_results.json`, and record that the base's build group passed,
since an annual build may be assembled from a base folder that was never
uploaded. The rest of the report, which describes the base build, is not
checked against the annual build. `release_certification.json` stays required where it is today,
with its tier, its dataset digest and file name, its UK part digests, spec
pins and diagnostics digest, its reform validation, its comparison and its
overrides still checked (the record still supplies the tier, the overrides
and the comparison, so it must describe the files the folder ships), and so does the UK dense
`uk_local_gates.json`; release candidacy is required through those files,
and the report's `release_candidate` is compared with nothing. A US
local-area build ships neither file: its package step refuses a sample
build before it writes anything, and the contract has never checked its
candidacy, with or without the new files. A build that
lists neither file is checked as before.

A new US build declares exactly one microdata file, its release's
(`US_RELEASE_DATASET_FILES`; `microcosm_us_2024.h5` for a national build);
an annual build declares its base build's H5 and one H5 for each projected
year (`_check_us_release_dataset_file`, `_check_us_annual_dataset_files`).
A BE build runs on the Axiom rules engine and EUROMOD, not on PolicyEngine
packages: it records each engine in `engines` (`_check_be_engines`), need not
carry the PolicyEngine package records, and declares each file BE's contract
adds as an artifact under its own key (`_check_be_release_artifacts`). A
build that the one-time move to build folders took from its tag carries
`migrated_from`; the tool that moved them is gone, and its last version is
in Git history at `d3b7f4b4a`.

The UK national and dense assemblers build both manifests themselves. The US
tools build tagged-shape manifests and then call `rewrite_release_dir`
(`microcosm.data.build_folder_manifests`), which rewrites them for a build
folder. The US annual assembler copies its base build's manifests and
changes `release` and `build`.

**The certification record.** `release_certification.json` is one record
for a certified US national, US evidence or UK national build: kind
`microcosm_release_certification`, schema 1, composed by
`compose_release_certification` (`microcosm.data.release_certification`).
Its fields, in order (`RELEASE_CERTIFICATION_FIELDS`), are `schema_version`,
`kind`, `country`, `release`, `build`, `tier` (`certified`, or `evidence`
for the evidence release only), `certified`, `dataset` (file name, SHA-256,
size), `code` (the repository and clean commit that certified),
`build_commit`, `changed_since_build`, `build_record` (the SHA-256 of
`build_record.json`'s bytes, in both countries), `checks` (each check report
by file name and SHA-256), `reform_validation`, `comparison` (the build
compared with, and its report by file name and SHA-256) and `overrides`,
followed by exactly one country part, `us` or `uk`. The release manifest
lists the record under the key `release_certification`; the record never
names the manifests.

The validator requires a record of `microcosm-uk-2024-25-national` (through
`required_release_files`) and of a build of `microcosm-us-2024-national` or
the evidence release (unless the older format is present). Whatever the
name, it also refuses a national calibration build that carries
`release_cut_gates.json`, or a `terminal_gates.json` whose `posture` is
`calibration_seam`, without a record. An annual build carries its base
build's record and is not checked against it again.
`_check_release_certification` requires:

- the record's shape (`release_certification_shape_failures`);
- the release's country, the release, the build both manifests name, and
  the release's tier;
- that the release manifest lists the record and every file the record
  names, with the SHA-256 the record records, and that each file is in the
  folder with those bytes;
- that `dataset.sha256` and `dataset.filename` equal the release manifest's
  national dataset; `dataset.size_bytes` and `build_record.sha256` get only
  the shape check, since no manifest records a size and no release ships the
  build record;
- once the build manifest carries `build_checks` for the build, that
  `build_checks.overrides` includes every override the record lists
  (`_check_build_checks_list_the_record_s_overrides`). The record's
  `overrides` (`RELEASE_CERTIFICATION_OVERRIDES`) may be both build-check
  flags for a US build and `--allow-missing-staging` alone for a UK build.

Then each country part gets its own checks:

- **US** (`_check_us_part_of_release_certification`): the record names, in
  `checks`, every report of the US check set
  (`RELEASE_CERTIFICATION_US_CHECK_FILES`) that the release manifest lists,
  names `reform_validation.json` in `reform_validation` whenever the
  manifest lists it, and names `us_certification_comparison.json` in
  `comparison.report` whenever the manifest lists it. The `us` part holds
  `evidence_failure_owners` (present at the evidence tier, `null`
  otherwise) and `comparison_summary` (each build's weighted loss and how
  many targets each fits more closely), which the shape check requires
  exactly when the record names a comparison.
- **UK** (`_check_uk_part_of_release_certification`): `checks` are exactly
  the three reports, `spine`, `calibration_seam` and `release_cut`, each with
  its SHA-256; `reform_validation` names `reform_validation.json`;
  `comparison` names the reference build (its build, file name, SHA-256,
  built-with policyengine-uk version, and whether it was the current build or
  a pinned one) and `score_vs_reference.json`. The `uk` part records the
  parent spine's SHA-256, what changed since a fixed baseline build
  (`_check_uk_certification_since_baseline`) and the three `parts`. Each
  part's scoped spec SHA-256 values must match the pins in `contract.py`
  (`_UK_CERTIFICATION_PART_DIGESTS`), and every check in its scope must have
  passed: `statuses` equals `{"passed": <the number of checks in the scope>}`.
  `uk.spec` must match the full spec's pins, and `uk.diagnostics_sha256` the
  release's `calibration_diagnostics.json`.

The record carries no signature: SHA-256 values tie it and the reports it
names to the release (#1871 removed the HMAC signatures).

**The older formats.** For a build certified before the shared record, the
validator accepts the formats in
[Builds certified before `tools/certify_build.py`](#builds-certified-before-toolscertify_buildpy).
`_check_old_format_uk_release_certification` runs
`_check_uk_release_certification` (sixteen fields, the integer
`schema_version` 4, `shippable: true`, the same content checks, and a
`reform_validation` entry with the reforms' ids),
`_check_uk_certification_evidence_binding` (each report, the score
comparison and the reform validation against the SHA-256 the record
records) and `_check_uk_certification_manifest_binding` (the release
manifest lists the record and those files, and `candidate.sha256` equals
the national dataset's). `_check_old_format_us_certification` requires the
`certification` block in both manifests.

A BE build that the one-time move tool moved from an untagged folder on
`main` carries in `migrated_from` the old folder, the commit that last
changed it and that manifest's SHA-256. Its `artifacts` lists the files its
folder holds, each with its `path`, `repo_id`, `role` and `sha256` but no
`kind`, and `unpublished_artifacts` keeps, unchanged, the map the old
manifest had, which declares files of the builder's output folder that were
never published. Such a folder holds no dataset, so the validator's
build-folder checks (a `kind` on every artifact, a default dataset artifact)
do not hold for it: it meets the emitter interface's checks and the
collector's daily check that every listed file is in the folder and every
file is listed, and nothing loads it as a dataset.

#### The id-string keying, and how C1 version 1 keys by declared country instead

Every country-specific check hangs off the release name. Two consequences
follow, and `test_release_contract_keying.py` executes the keying behind
both:

- **A new country fails open.** An NZ or AM release, a BE name outside
  `BE_RELEASES` such as `microcosm-be-2024-national`, or a US release of
  another vintage such as `microcosm-us-2025-national`, gets only the three
  base files and no model-package expectation: no certification, no source
  coverage, no `compatible_model_packages` check. It validates against the
  weakest contract by default.
- **No other country can publish into a build folder.**
  `publishes_to_build_folder` names only the UK national, dense and
  registered local-area releases, the six US releases and BE's two
  releases. `microcosm-publish-release-build` refuses any other name, for
  publication and promotion alike: its `main` checks
  `publishes_to_build_folder` first, `build_folder_identity` refuses the
  same names inside `publish_release_build` and `promote_release_build`, and
  `promote_build` checks it before anything else. So no command publishes a
  new country's release until it joins `publishes_to_build_folder`.

The registry also disagrees with the name about the year. It files the UK
national release under `("uk", 2025, "compact")`, while the name says
`2024-25`; the entry's `release` field carries the name.
`test_release_contract_keying.py` pins the mismatch.

#### Version 1, planned for M3: dispatch on the declared country

Schema 1 covers both the tagged and the build-folder layout, and only
`publishes_to_build_folder` tells them apart. Version 1 keeps the schema
number as the trigger: the pull request that adds the declared identity
bumps the release manifest to schema 2, and from then the build-folder
writers write 2. None of it is in the code: `RELEASE_MANIFEST_SCHEMA_VERSION`
is 1, and no manifest records a `producer`.

1. **A declared identity**, required on every new build:

   ```json
   {
     "schema_version": 2,
     "release": "microcosm-uk-2024-25-national",
     "build": "<the build's name>",
     "country": "uk",
     "vintage": "2024-25",
     "line": "national",
     "dataset_role": "national_default",
     "producer": {"tool": "tools/assemble_uk_release_dir.py", "commit": "<40-hex>"}
   }
   ```

   `line` is the plan's field name for the release series. `dataset_role`
   stops being optional, and `producer` names the tool that made the build.
2. **One country table** replaces the name tests. Each registered country
   declares its model package, the files its releases add to the base set,
   its country-specific checks, the release series it may publish and its
   Hugging Face repository. `required_release_files`,
   `_expected_model_package`, `is_us_release`, `publishes_to_build_folder`
   and every exact-k and constant-name test read the table through the
   declared country. A schema-2 US build then cannot skip the US checks by
   choosing another name.
3. **Unknown countries fail closed.** A new country's release joins the
   table, `publishes_to_build_folder` and the registry in the pull request
   that authorizes its first publication.
4. **The validator derives the name.** A schema-2 release's name must equal
   `microcosm-<country>-<vintage>-<series>` rendered from the declared
   fields, and the folder's name must equal it. The loader checks the
   manifest's declared fields against the registry entry before it loads.
5. **One vintage string.** The registry entry carries the vintage, which
   removes the `2025` versus `2024-25` mismatch.
6. **Grandfathering is a frozen list of published builds**: the (release,
   build) pairs each repository's `releases.json` lists at the switch, and
   tagged builds that never moved. `microcosm-publish-release-build` then
   refuses a new schema-1 build.

#### The frozen shape

C1 freezes what the UK national release ships: one build folder,
`releases/microcosm-uk-2024-25-national/<build>/`, holding:

- `build_manifest.json` and `release_manifest.json` in the shape of
  [`v1/c1/microcosm-uk-2024-25-national/`](#golden-fixtures), which
  `uk_national_release_manifests` in `tools/assemble_uk_release_dir.py`
  builds;
- `calibration_diagnostics.json`;
- `release_certification.json`;
- the three check reports, the score comparison and the reform validation,
  each of which the record names by SHA-256.

The UK dense and local-area releases carry no certification record
(`_UK_DENSE_REQUIRED_RELEASE_FILES` and `LOCAL_AREA_REQUIRED_RELEASE_FILES`
name none); the plan has not said whether they will.

US national builds carry the same record. The US golden,
[`v1/c1/microcosm-us-2024-national/`](#golden-fixtures), freezes the two
manifests the US builder writes for a run given only its required arguments
and a staging block, without a record, so it freezes a shape, not a
conforming release. Route A's base and the ACS local-area release tool act
on the entries of their parts of `us/checks.json` (`base` and `local`); the
other US builders evaluate their parts' entries beside their own checks and
compare the results, without acting on them.

### C2: loader compatibility

#### Today: two rules

**microcosm.data's loader.** `_package_certification` reads
`compatible_model_packages` and `compatible_core_packages` from the release
manifest of a build in its folder, keeps each entry that names the package,
refuses a specifier PEP 440 cannot parse, and refuses the release unless an
entry remains and the built version satisfies one of them. A manifest
without one of the two keys at all certifies that package for the version
the build was built with: the specifier is `==<version>`, read from
`built_with_model_package` or `built_with_core_package`, and a manifest
without that field is refused. Every published US local-area build is such a
manifest, since the local-area contract asks for neither list.
policyengine.py's `_release_model_basis` also reads an absent list as the
built-with version alone, but compares the version strings themselves, so it
refuses an installed `1.764.6+local` or `1.764.6.0` for a build of `1.764.6`,
which `==` admits, as it does for the `==` pins national builds declare. A
key that is present keeps the first rule, whatever it holds. At load,
`_enforce_package_compatibility` refuses unless the installed model package
and `policyengine-core` each satisfy one of their specifiers. Only `load`
runs that check: `download`, `resolve_certified` and `download_certified`
read and verify the same manifest and leave the installed versions alone.

**The release validator.** `_check_release_manifest` runs
`_check_compatible_package_entries` on every national-role build, whatever
its `release_type`. For a name with no expected model package it checks only
the Core list. The local-area contract checks neither list
(`_check_local_area_release_manifest`). The check requires a non-empty list,
a name and a valid specifier on each entry, an entry for the package, and
the built version inside one of its specifiers. An entry may declare
`basis: publisher_claim` with a `declared_by`. The check does not require a
wider entry to declare that basis, and it accepts a Core range.

A source enrichment asks for more (`validate_source_enrichment_candidate`):
each list must be the exact pin `=={version}` unless the report declares a
publisher claim, which `compatibility_claim_entry` builds with its declarer,
the tested version and bounds above and below; Core always takes an exact
pin. The one published compatibility recertification carries its parent's
entries plus a `publisher_claim` for a newer policyengine-us and
policyengine-core. The contract now refuses a recertification, and no
command makes one current, so a loader reaches it only through `build=`.

**policyengine.py** (read at `f49e8e9`). `validate_release_manifest` admits a
model version on one of three bases: the built version
(`built_with_model_package`), a `compatible_model_packages` specifier
(`legacy_compatible_model_package`), or, given a `qualified_pair_id`,
policyengine.py's own qualification of that exact model, Core and data
release (`qualified_exact_pair`). Given a Core version,
`_check_core_compatibility` requires it to equal the built Core or fall under
a claim, unless the qualified pair covers it; `core_claim_warning` reports,
without refusing, a bundle Core pin outside the release's claims.

#### Version 1, planned for M2: one rule

For a release and an installed (package, version), where the package is the
declared country's model package or `policyengine-core`:

1. **Entries.** At least one `compatible_<kind>_packages` entry for the
   package, each specifier valid under PEP 440.
2. **Exact pins and claims.** An exact pin is `==V` or `===V` with no
   wildcard, where `Version(V) == Version(built)`. Every other entry is a
   claim: it declares `basis: publisher_claim` and a `declared_by`, contains
   the built version, and has bounds above and below.
3. **Core** takes exact pins only.
4. **Admission.** A loader admits the installed version when it equals the
   built version under PEP 440 equality, local label included, or satisfies a
   claim. Containment in an exact pin is not enough, because `2.0.0+local`
   satisfies `==2.0.0`.
5. **Basis.** `built_with_model_package` for the first case,
   `publisher_claim` for the second.
6. **Older manifests.** Both loaders keep today's rule for schema 1, so
   adopting version 1 changes no load of a published build.

Still open:

- **Local-area and dense builds.** The validator checks neither list for
  them; version 1 checks both under rules 1 to 3.
- **The source-enrichment route.** The source-enrichment contract requires
  schema 1, so it fails once the schema becomes 2. The plan does not yet say
  whether it changes. (Microcosm no longer makes compatibility
  recertifications; the one published keeps schema 1, which rule 6 leaves
  loading as it does today.)
- **policyengine.py's qualified exact pair.** Rules 4 and 5 have no such
  case. Either version 1 names it as a basis only a consumer can apply, or
  policyengine.py drops it.

### C3: staging and run outcome

#### Today

- **The delivery record.** `build_manifest.json` may carry a `staging`
  block. In version 2 it carries exactly `contract_version` (2), `enabled`,
  `mode`, `run_id`, `configured_repository`, `upload_attempts`,
  `upload_successes`, `read_back`, `last_error_code` and `opt_out_reason`.
  The delivery record stays at version 2 while the staging documents carry
  version 3 (`STAGING_CONTRACT_VERSION` and `STAGING_DOCUMENT_VERSION` in
  `staging_v2.py`).
- **The documents.** Every producer writes staging version 3 through
  `StagingRunBundleWriterV2`, which adds a `blocked` status beside `running`,
  `completed` and `failed`: the UK producers, and the US fiscal-refresh tool
  for its builds and their certifications. A US build whose release checks
  fail once its record is written closes its run `blocked`. The ACS-local
  tool writes no staging documents. The writer hands the run's files to the
  build's emitter, which commits them to the staging repository with the
  build's own Hugging Face credential.
- **The run outcome.** `microcosm.build.run_outcome` decides once how a build
  ended (`completed`, `blocked`, `failed`, `interrupted`, `terminated`,
  `aborted`) and derives the staging status and the Logbook disposition from
  that. The UK full build, spine build and row-wise staging use it; on the US
  side `program_telemetry` and the fiscal-refresh tool use it to classify a
  failure, and no US tool takes a Logbook disposition from it.
- **The emitter.** The emitter is the separately installed
  `microcosm-emitter` command; microcosm-build depends only on
  `microcosm-emitter-interface` (`>=0.25.0,<1`). The adapter,
  `microcosm.build.telemetry_emitter`, starts it as the build's child process
  with two modules, telemetry and the Hugging Face hand-over, and never
  starts one older than `MINIMUM_EMITTER_VERSION`, which it reads from
  `minimum_emitter_version.json` (0.25.0). Commands outside a build
  (`tools/stage_uk_rowwise_candidate.py`, `tools/run_uk_cut.py`,
  `microcosm-publish-release-build`, `microcosm-stage-release-build`) start
  a short-lived emitter with only the Hugging Face module
  (`start_bundle_emitter`).
- **Required telemetry.** The emitter runs best effort unless
  `MICROCOSM_TELEMETRY_REQUIRED` is `1`, when the adapter raises
  `TelemetryRequiredError` before the build does any work if it cannot use
  the emitter; any value other than unset, `0` or `1` raises `ValueError`.
  The Modal stage runner (`tools/modal_us_stage_plan.py`) sets `1` unless the
  plan sets `0`. Delivery to the collector refuses neither a build nor a
  release.
- **Where staging is checked.** In step 1, `staging_undelivered` refuses a
  build whose manifest records staging it intended and never delivered: an
  empty block, a version-2 record in `local_only` mode or with a failed
  read-back, or an enabled run with no successful upload. It passes a
  disabled record with a non-empty reason, and a manifest with no `staging`
  key (a US ACS-local build publishes that way). In step 2,
  `publication_refusal` repeats the check only for a build without a
  `build_checks` record. Promotion checks nothing here.

#### Version 1 (planned)

- **Each build answers for what it ran.** A build that ran a producer ships
  that run's final staging document (`progress.json`) as an artifact the
  release manifest names; the build manifest binds it by SHA-256 and records
  its `run_outcome`, and upload refuses any outcome other than `completed`. A
  derived build (an annual projection or a source enrichment) ships a
  reference to its parent (release, build and the
  SHA-256 of both of the parent's manifests) and its own step's outcome
  record, and no staging or Logbook record another run wrote. Today no
  refusal covers a derived build: the receipt-donor enrichment pins only its
  parent's release manifest, and an annual build carries its base's
  `staging` block, which the base's checks judged.
- A build that ran a producer may not opt out of staging.
- A command re-delivers a build's staging bundle after a staging outage and
  writes `staging_redelivery.json`, which the release manifest names; upload
  accepts the build only if the receipt's read-back passed and its SHA-256
  matches the shipped `progress.json`.
- Upload never requires telemetry delivery.

### C4: the Logbook

#### Today

`microcosm.build.logbook.record_build_attempt` validates a row of 17 fields
(`LOGBOOK_ROW_FIELDS`), writes it as `<row_digest>.json` into the caller's
local folder of rows (file fsync, atomic rename, folder fsync), and only then
attempts a remote insert. It raises on a local failure and returns a remote
one. Rows form a chain: `row_digest` is the SHA-256 of the canonical JSON of
every other field followed by `prev_row_digest`. The disposition is one of
`BUILD_DISPOSITIONS`, and `run_outcome.logbook_disposition` maps each outcome
onto one.

The UK full build, spine build, row-wise drivers and the UK certification
write rows, and the UK certification chains its row on the national build's:
`tools/certify_build.py` reads the national build's row
(`national_logbook_row` in `tools/run_uk_cut.py`) and passes its digest to
the certifier (`logbook_prev_row_digest`). On the US side only
`tools/build_us_multispine_pool.py` writes a row; the fiscal-refresh tool,
the ACS-local tool, the annual assembler and `program_telemetry` write none.

Only the UK dense release records a row: its assembler copies the last row's
`build_id`, `row_digest` and `prev_row_digest` into
`uk_source_coverage.json`. No validator reads that record, the row itself
does not ship, and no command in step 2 reads a Logbook row.

#### Version 1 (planned)

- Every build attempt that ends writes one row through
  `record_build_attempt`, with its disposition from
  `logbook_disposition(run_outcome)`.
- The producer copies that row into the release folder as `<row_digest>.json`
  when `record_build_attempt` returns, the release manifest names it, and the
  build manifest records `logbook.row_digest`.
- Upload refuses a build that ran a producer when its shipped row is
  missing, is not a valid row, or does not hash to that digest. It does not
  require the remote insert. A derived build ships no row of its own.

### C5: publish and registry

#### Today

Every release that `publishes_to_build_folder` names publishes each build
into its own folder, `releases/<release>/<build>/`, through
`microcosm-publish-release-build`, and changes its current build only
through the commands in [Promotion](#promotion) (step 2). The repository's
`releases.json` records each release's builds and names the current one. No
repository holds a `latest*.json` file, and Microcosm neither reads nor
writes one.

- **The releases.** The UK national release `microcosm-uk-2024-25-national`,
  the dense release `microcosm-uk-2024-25-dense`, each local-area release
  `microcosm-uk-2024-25-local-k<N>` that a UK registry entry names, the six
  US releases and BE's `microcosm-be-2025-national` and
  `microcosm-be-2026-national`. `microcosm-us-2024-national` holds every US
  national build: calibrated builds, SPM source enrichments, exact-k builds
  and the one compatibility recertification published before Microcosm
  stopped making them. `microcosm-us-2024-local` holds the
  ACS local-area builds, `microcosm-us-2024-receipt-donor` the
  reported-receipt source enrichments, `microcosm-us-2024-evidence` the
  evidence-tier builds, and `microcosm-us-2024-annual` and
  `microcosm-us-2024-local-annual` the annual projections. `US_RELEASES`
  gives each US release its role in `releases.json` (`local_area` for the
  two local releases, `national` for the others), and `RELEASE_ROLES` maps a
  build's `dataset_role` onto those roles. No UK or BE release is tied to a
  role: a build takes the role its `dataset_role` gives it.
- **`releases.json`.** `parse_releases_record` reads it under the writer's
  rules: exactly the keys `schema_version` (the integer 1), `default` (a
  listed release or `null`) and `releases`; for each release its `role`, its
  `current` build or `null`, and each build's `published_at` and
  `withdrawn`; a current build that the record lists and has not withdrawn;
  at most 4 MiB. The record carries no country or vintage. Only the
  emitter's release writer changes it.
- **The registry.** `microcosm.data.registry.REGISTRY` maps
  `(country, year, variant)` to a `DatasetSpec` naming the repository, the
  dataset file, the engine class, the `release` and the
  `staged_bundle_repo`, the repository that receives staged bundles of the
  release's builds under `staged/<run ID>/` (the country's staging
  repository, for the US and the UK releases alike; see
  [staged bundles](staged-bundles.md)).
  `spec_for_release` finds the one entry that names a release. It holds five
  entries:
  - `("uk", 2023, "compact")`: release `populace-uk-2023`, the June 2023
    build, which `publishes_to_build_folder` does not name, so it takes no
    new build;
  - `("uk", 2025, "compact")`: release `microcosm-uk-2024-25-national`;
  - `("uk", 2025, "dense")`: release `microcosm-uk-2024-25-dense`;
  - `("us", 2024, "compact")`: release `microcosm-us-2024-national`, whose
    builds declare `microcosm_us_2024.h5` or `populace_us_2024.h5`;
  - `("us", 2024, "local")`: release `microcosm-us-2024-local`, whose
    builds declare `populace_us_2024_acs_local.h5` or
    `microcosm_us_2024_acs_local.h5`, and carry no compatibility lists
    (C2).

  The registry names no UK local-area release, so `publishes_to_build_folder`
  admits no `microcosm-uk-2024-25-local-k<N>` name yet, and
  `validate_release_dir` and `microcosm-publish-release-build` refuse one.
  The pull request that authorizes a `k`'s first publication adds its
  registry entry, keyed `("uk", 2025, "local-k<N>")`, before its first build
  can validate. The US local-area key `("us", 2024, "local")` is separate.
- **How the loader resolves an entry.** `_resolve_certified_release` reads
  the repository's `releases.json`. `_resolve_build_folder_release` takes the
  release's current build, or the listed build that `build=` pins (a
  withdrawn one loads with a warning), and reads its `release_manifest.json`
  from its folder. `_certified_release_from_manifest` refuses a manifest that
  names another release or build, declares another role, pins a revision on
  an artifact, or declares a dataset whose role, repository or file name the
  entry does not allow. The loader refuses an entry whose repository has no
  `releases.json`, and ignores the record's `default`: the registry chooses
  the release.
- **A promotion's check.** A promotion of a build of a release the registry
  names is checked by loading it (`_check_promotion`), for every such
  release, the US local-area release included: the load reads the dataset
  file three times (its SHA-256, every table into memory, its SHA-256
  again), and a US local-area file is 9.8 GB to 13.3 GB.
- **The gaps.** The registry has no entry for the other US releases
  (`-receipt-donor`, `-evidence`, `-annual` and `-local-annual`), BE's
  releases or any UK local-area release, so `microcosm.data.load` reaches
  none of them, and a promotion of one is checked against `releases.json`
  instead of a load. `microcosm-verify-release-build` likewise reads the
  current build of a BE release from the `releases.json` of the repository
  BE's release contract names, instead of the registry's entry. BE's
  releases have no entry because there is no
  policyengine-be package, and a BE build without compatibility lists would
  need `built_with_core_package` to be certified, which a BE build need not
  carry (`contract.py`, `_check_build_folder_release_details`).

#### Version 1 (planned)

Version 1 is the build-folder shape for every country and release, which the
code meets for every release `publishes_to_build_folder` names. What
remains:

- **One grammar for release names.** A new release takes the name
  `microcosm-<country>-<vintage>-<series>`, rendered from C1's declared
  identity, where the series comes from a closed list for each country: UK
  `national`, `dense`, and `local-k<N>` for each `N` the registry names; US
  `national`, `local`, `receipt-donor`, `evidence`, `annual` and
  `local-annual`. Version 1 fixes no grammar for build names beyond the
  emitter interface's identifier rule.
- **New countries.** NZ's and AM's `release_contract.json` (under
  `packages/microcosm-build/src/microcosm/build/`) already name
  `releases.json` and build folders; neither country has a release in
  `publishes_to_build_folder` or a registry entry yet. BE now declares a
  transport graph and its release contract names the spec-driven assembler;
  the existing BE identities also retain graphless legacy publication
  coverage. The [donor-evidence transition](release-donor-evidence-draft.md)
  must resolve that coexistence before mandatory transport checks are enabled.
- **The default.** Nothing in this repository sets `releases.json`'s
  `default` in a live record, and nothing checks that it agrees with the
  registry.
- **Every file any consumer serves has a registry entry** (the US
  local-area release `microcosm-us-2024-local` has one now), and each entry
  declares its vintage (`DatasetSpec` has no vintage field).
- **policyengine.py mirrors the registry.** A check there asserts that every
  bundle `data_releases` entry resolves, by release and build, through a
  registry entry.
- **Publishing enforces C1 to C4.** `microcosm-publish-release-build`
  refuses a build without a certification, a build that ran a producer and
  ships no `run_outcome` of `completed` or no Logbook row, a derived build
  without what C3 version 1 asks of it, and an unknown country. Today it
  checks no `run_outcome` and no Logbook row. The UK dense release ships no
  certification record: its verdict is `uk_local_gates.json`, and the plan
  does not yet say whether that counts as one.
- **The evidence release** answers to `validate_evidence_release_dir`; its
  builds carry schema `1-evidence`, which the loader refuses, and version 1
  neither admits it to the contract nor retires it.

## The parity rule

The rule from microcosm#378 governs every move of a stage from an existing
implementation onto the shared path, such as moving the US national build
onto the UK national build's chain of stages or the US source stages onto
`run_graph`:

- **The existing implementation stays authoritative** until the new stage
  proves parity on a pinned fixture run.
- **Data, check and export stages need byte-identical outputs.**
- **Solver stages need declared tolerance bands**, because there is a
  measured nondeterminism floor (microcosm#307). A solve proved
  deterministic on a platform must produce bitwise-equal weights on it.

The pull request that deletes the existing stage records the pinned fixture,
the declared tolerance and the parity verdict. This section supersedes
#378's rule.

## Golden fixtures

`packages/microcosm-data/tests/fixtures/release_contract/v1/` freezes C1 and C5
in bytes, the way `packages/microcosm-build/tests/fixtures/staging/` freezes the
staging documents. Each manifest golden and each `releases.json` holds the
bytes that the writer of the same file in a real build gives for the
generator's synthetic inputs, and `writers.json` names that writer. The
folder holds ten files:

| File | Contract | Writers, as `writers.json` names them, in call order (the last one serializes) |
| --- | --- | --- |
| `c1/microcosm-uk-2024-25-national/build_manifest.json` and `release_manifest.json` | C1 | `uk_national_release_manifests`, then `_write_json`, both in `tools/assemble_uk_release_dir.py`. The assembler's `_stage_and_finalize` calls the same two |
| `c1/microcosm-us-2024-national/build_manifest.json` and `release_manifest.json` | C1 | `_build_manifests`, then `_finish_build_folder_release`, both in `tools/build_us_fiscal_refresh_release.py`, then `rewrite_release_dir` (`microcosm.data.build_folder_manifests`), which `_finish_build_folder_release` calls. The builder's `_main` calls the first two |
| `c1/inventory.json` | C1 | The generator's `_c1_inventory`: what `microcosm.data.contract` requires of the UK national release (its role, whether it publishes into build folders, the required files, the retired build fields, the release manifest's schema version), the constants of the older UK record (kind `uk_release_certification`, schema 4: `_UK_RELEASE_CERTIFICATION_*`, `_UK_CERTIFICATION_*`), and the files the assembler ships (`_EVIDENCE`) |
| `c5/uk/releases.json` and `c5/us/releases.json` | C5 | `add_build` and `make_current` (`microcosm_emitter_interface.releases`), `dataclasses.replace`, then `ReleasesRecord.serialize` |
| `c5/registry.json` | C5 | The generator's `_c5_registry`: every field of every `DatasetSpec` in `REGISTRY`, and the registry's default variant |
| `writers.json` | | The generator's `_writers`, which writes the generator's `WRITERS` table |
| `SHA256SUMS` | | The generator. It lists the other nine files |

`tools/generate_release_contract_fixtures.py` writes them. Its `--check`
regenerates them into a temporary folder, compares every byte with the
committed folder and names each file that differs. The generator refuses a
run whose files its `WRITERS` table does not cover exactly.

**The UK national golden.** The generator calls
`uk_national_release_manifests` with synthetic inputs and replaces nothing
else: the clock, the runtime versions, the commit and each certification
part's status counts arrive as arguments. Each SHA-256 is the SHA-256 of
`release-contract-fixture:<name>`, and the build's name,
`uk-frs-calibration-attempt-20260101T000000Z-00000000`, takes the form of a
calibration attempt id. The parts' counts, `{"passed": 3}`, `{"passed": 2}`
and `{"passed": 4}`, give the build manifest three passing parts. The
staging block holds a successful version-2 delivery in the form
`validate_staging_delivery` returns. The release manifest's SPI Public Use
Tape marker (microcosm#1095) names one synthetic stage, with the live study
number (SN 9638) and conditions that
`microcosm.build.uk_runtime.spi_dependency` writes.

**The US national golden.** The generator runs the US builder's own
`_build_manifests` on stub input files, then `_finish_build_folder_release`,
so `rewrite_release_dir` writes the bytes. It replaces seven globals of the
builder's module, which its docstring names:

- `_runtime_versions` returns synthetic package versions;
- `_git_output` returns one synthetic commit for `rev-parse HEAD`;
- `datetime` becomes a clock fixed at `2026-01-01T00:00:00+00:00`;
- `_release_gate_failures`, `_release_zero_support_target_failures`,
  `_release_critical_target_fit_failures` and
  `_release_soi_table_1_4_national_dollar_fit_failures` return no failures, so
  the build manifest records `gates.calibration.passed: true` and an empty
  `failures`.

The stub dataset and calibration files hold `release-contract-fixture:<name>`.
The three JSON files the builder hashes (`calibration_diagnostics.json`,
`us_source_coverage.json` and `us_ssi_take_up.json`) each hold
`{"release_contract_fixture": "<file name>"}`. The US manifests embed live
constants of the builder on purpose: the `gate_evidence` keys
(`US_RELEASE_GATE_EVIDENCE_FILES`, each `not_evaluated`), the documented
absent inputs (`US_DOCUMENTED_ABSENT_INPUTS`), the calibration diagnostics'
schema version (`CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION`), the fiscal-target
exclusion receipt's key, the dataset and calibration keys and file names,
and the repository id (`policyengine/populace-us`). For each optional value
the call leaves out, `_build_manifests` writes its default, and the build
manifest's `gates` holds only the four entries it always writes:
`calibration`, `target_compilation`, `target_profile_coverage` and
`documented_absent_inputs`.

**The two records.** Each `releases.json` holds the country's national
release with one build, the build its C1 golden names, published at the
fixture instant, not withdrawn and current. `add_build(make_current=False)`
lists the build, as an upload does; `make_current` makes it current, as a
promotion does; `dataclasses.replace(default=...)` names the national release
as the record's `default`, since the interface has no function that sets it;
`ReleasesRecord.serialize` writes the bytes. Each release takes the role
`national`.

**What the goldens leave out.** No fixture holds a certification record or a
check report, because both bind SHA-256 values of the UK check spec that most
pull requests change (`_UK_GATE_BATTERY_POLICY_SHA256`,
`_UK_GATE_BATTERY_GATES_MANIFEST_SHA256` and `_UK_GATE_BATTERY_SPEC_FINGERPRINT`
for an exact-record-count release's one `terminal_gates.json`, which declares
every stage but `calibration.household_base` and `national_release.final`;
`_UK_CHECK_FILE_POLICY_SHA256`, `_UK_CHECK_FILE_GATES_MANIFEST_SHA256` and
`_UK_CHECK_FILE_SPEC_FINGERPRINT` for the whole check file a certification
record names; and `_UK_CERTIFICATION_PART_DIGESTS`). `test_no_fixture_holds_a_certification`
checks that no fixture file is named `release_certification.json`, that no
document's `kind` is `uk_release_certification`, and that no document
carries an `attestation` or a `signature` key at any depth. The assembler's
own tests assemble and validate a full national release folder with a
record.

Each golden build folder holds only its two manifests, and its test pins
exactly the refusals its omissions draw:

- The UK golden leaves out the dataset, the weights and the seven files the
  assembler ships beside the manifests. `validate_release_dir` refuses it for
  the two required ones, `calibration_diagnostics.json` and
  `release_certification.json`, and for nothing else
  (`test_uk_national_golden_is_refused_only_for_the_files_it_omits`).
- The US golden leaves out the dataset, the weights,
  `calibration_diagnostics.json`, `us_source_coverage.json`,
  `us_ssi_take_up.json`, `stored_inputs.json` and `release_certification.json`.
  `validate_release_dir` refuses it for six things
  (`test_us_national_golden_is_refused_only_for_the_files_it_omits`): the two
  missing required files, the missing certification record, and three for
  the stored-input result, which each manifest records as `not_evaluated` and
  the release manifest does not declare.

Both pairs of manifests pass `_check_build_manifest`,
`_check_release_manifest` and `_check_cross_manifest_consistency` with no
failure.

The tests:

- `packages/microcosm-data/tests/engine_free/shared/test_release_contract_fixtures.py`
  imports `microcosm.data` and neither the emitter interface nor
  `microcosm.build`. It pins every byte through `SHA256SUMS`, checks
  `writers.json` against `SHA256SUMS`, passes both pairs of manifests through
  the manifest checks, pins each golden's refusals, checks the build-folder
  layout, compares the inventory with the contract's live constants and the
  files the UK release manifest ships, reads each `releases.json` with
  `parse_releases_record`, selects each national artifact through the
  loader, and compares `registry.json` with the live registry.
- `packages/microcosm-data/tests/engine_free/shared/test_release_contract_keying.py`:
  executable statements of today's name keying, which C1 version 1 replaces.
- `packages/microcosm-build/tests/engine_free/shared/test_release_contract_fixture_generation.py`
  runs the generator's `--check`, checks that every writer `writers.json`
  names exists and that the real build code still calls each manifest
  golden's writers, rebuilds each `releases.json` and compares it byte for
  byte, and runs a Hypothesis property over up to 60 generated inputs that
  `uk_national_release_manifests` meets the contract for any valid input.
- `test_assembled_release_has_the_release_contract_golden_shape` in
  `packages/microcosm-build/tests/engine_free/uk/test_uk_release_assembler.py`:
  a real assembly's manifests match the golden key for key and type for type,
  and its folder holds exactly the inventory's `release_directory_files`.

**Regenerate** when the contract changes on purpose, in the pull request that
changes it and this document:

```bash
uv run python tools/generate_release_contract_fixtures.py
```

Any of these changes fails `--check` until the pull request regenerates the
fixtures: what the UK assembler's or the US builder's manifest writers write
for the generator's call (including `_write_json`'s and
`rewrite_release_dir`'s serialization and the live constants above); the
contract's required files, certification constants, roles, artifact roles or
retired fields; the emitter interface's `add_build`, `make_current` or
`ReleasesRecord.serialize` (the repository requires
`microcosm-emitter-interface>=0.25.0,<1`); the registry; and the generator's
`WRITERS` table or synthetic inputs. That failure is the freeze working. A
consumer that vendors the fixtures should pin the SHA-256 of `SHA256SUMS`.

## Retire list

What the 2026-10-09 plan and later decisions retired, and what stays:

| Item | State |
| --- | --- |
| `tools/certify_us_national_build.py`, `tools/certify_uk_release_cut.py` | Removed; `tools/certify_build.py` replaced both (#1972) |
| HMAC signatures on UK check reports and the UK certification, and `microcosm.data.gate_signing_keys` | Removed (#1871); SHA-256 values tie the reports to the build |
| The tagged publisher `microcosm-publish-release`, `tools/publish_release.sh`, and the `latest*.json` readers and writers | Removed (#1796, #1794); a tagged build that never moved into a folder stays readable at its tag, and the loader reads none |
| The one-time tool that moved repositories to build folders | Removed once the US, UK and BE repositories had moved; last version at `d3b7f4b4a` |
| `format_uk_release_id`, `UKReleaseIdentity`, `apply_uk_release_identity` | Removed (#1285); the UK release names and the tier vocabulary stay, and the contract still validates existing exact-k ids |
| The staging version-1 writer | Removed (#1135); `staging_undelivered` keeps its version-1 branch for builds certified before |
| The graph-native drafts (#893, #935, #945, #949, #950), and #1011, #995, #996, #999, #1002 | Closed unmerged; the second group's branches kept (cos d1161) |
| The US evidence release, `microcosm-us-2024-evidence` | A named exception: neither admitted to the contract nor retired. Whoever retires it must first find its readers in the code |
| `tools/build_uk_rowwise_dataset.py` | Kept as a separate driver |
