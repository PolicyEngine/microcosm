# microcosm-diagnostics

`microcosm-diagnostics` owns the versioned calibration-diagnostics models,
runtime validation, and the only atomic JSON writer for current documents.
Solver adapters assemble a typed schema-8 model, but they do not write the
artifact directly: the writer publishes it as schema 9. Release assemblers
validate and copy current documents without rewriting them; compatibility code
may still adapt historical schema-6 and schema-7 documents. The package also
owns the check results and verification report models and the check values that
every package shares. It deliberately does not depend on the calibration solver
or distribution packages.

## Schemas 8 and 9

Producers assemble schema 8 (`CalibrationDiagnosticsV8`), in which every target
row carries its provider, category, geography and dimension labels. Schema 9
(`CalibrationDiagnosticsV9`) is what the writer publishes: the same document
with each of those labels declared once, in a top-level `hierarchy_catalogs`
object, and referred to by ID from `targets[].hierarchy` (`category_id`,
`geography_id`, `dimensions[].id` and `value_id`; the target's own label stays
on the row). One identifier therefore cannot carry two labels in a published
file. Every other field is schema 8's.

`catalog_calibration_diagnostics` builds the catalogs from the rows, listing
entries in the order the rows first use them. It refuses
(`HierarchyLabelConflictError`) a document whose rows give one identifier more
than one label, or one geography more than one level, unless a
`HierarchyLabelChoices` names the label: per geography ID, per dimension value,
or, for dimensions whose values are geography IDs (Chronicle's `geography`),
the label of the geography with that ID. A choice applies only where the rows
disagree. The writer reports a refusal as the failure code `label_conflict`
and writes nothing. `expand_calibration_diagnostics` rebuilds the schema-8
document from a schema-9 one. Releases published before schema 9 keep their
schema-8 files, and `parse_calibration_diagnostics` reads both.

Both schemas include typed UK extension models for the shipped-weight summary,
zero-weight strata, geography-level pass rates, observation bases, family and
area fit summaries, and measured or explicitly skipped rotated holdout runs.
The models reject undeclared fields and reconcile counts, shares, ratios, fold
summaries, and shared top-level values before serialization. Solver options,
target metadata, and build provenance remain explicitly extensible JSON
mappings because their keys are producer-defined; every stable diagnostics
record has a declared model. Historical schema-6 and schema-7 UK documents
retain a read-only compatibility validator in `microcosm-data`; it is not used
for current production or validation.

Every current model rejects `NaN`, positive infinity, and negative infinity at
any nesting depth. Producers may convert a calculated value to `null` when
`null` explicitly means that the measurement is unavailable, but values that
reach validation as non-finite numbers fail construction. The writer validates
the schema-9 document it builds, so a non-finite value introduced into a
schema-8 model after construction is refused there, and it serializes with
non-finite output disabled.

## JSON Schemas

`calibration_diagnostics_v9_json_schema()` and
`calibration_diagnostics_v8_json_schema()` generate Draft 2020-12 JSON Schemas
from `CalibrationDiagnosticsV9` and `CalibrationDiagnosticsV8`, for consumers
that check the file without importing these models. The models remain the
authority. Their cross-field reconciliations (including, for schema 9, that
every row refers to catalog entries that exist), finite-number and
non-blank-text checks, and strict integers cannot be written in a schema
generated this way. Each schema's description lists these rules
(`CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_GAPS`,
`CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_GAPS`), and a test fails if a model
validator is added without being listed. Complete validation still goes
through `parse_calibration_diagnostics`.

The generated schemas are committed, and shipped in the wheel, at

`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/calibration_diagnostics.v9.schema.json`

for the documents current builds publish, and at

`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/calibration_diagnostics.v8.schema.json`

for documents published before schema 9.
`load_calibration_diagnostics_v9_json_schema()` and
`load_calibration_diagnostics_v8_json_schema()` read them. After changing a
model, regenerate both with
`uv run --no-sync python tools/generate_calibration_diagnostics_json_schema.py`;
`--check` reports a stale file without writing, and `--schema-version` limits
the tool to one of them. A test fails while a committed file differs from
freshly generated output, and the US, UK and transport build tests validate the
diagnostics they write against the schema-9 file.

## Check results and verification report

`CheckResultsV1` models `check_results.json`, schema 1: a build's check
results. It holds one or more parts of the country's `checks.json` (for
example the US `base`, `pool` and `national` parts), each with the check file
it ran (path from the repository root, SHA-256 of its bytes, and its
`version`), its run settings (`release_candidate`, `reduced_build`,
`synthetic_smoke`, `mode`, `conditions`, `waivers` and `policy_sha256`),
whether it is `finished`, the stage it `stopped_at`, and each stage's status
and entry outcomes. The `mode` is `enforce` (a blocking failure stops the
build), `report` (the checks run and are recorded, and nothing stops) or `skip`
(no check ran, so the part has no stages). Each outcome records its status,
whether it blocks the build, whether a waiver or a reduced build
(`reduced_build_record`) excused a failure the check measured, and the check's
failures and details.

`VerificationReportV1` models `verification_report.json`, schema 1: the one
overall result of verifying a build for a release. It names the release, the
build, the commit the build was made at and the commit of the code that
verified it, and records the `verdict` (`passed` or `failed`), whether the
build is a release candidate, each reduced part's reduction, the `build` and
`promotion` groups' modes and verdicts with the entries that block and the
entries whose failure a waiver excused (`waived`), and the SHA-256 of the
build's `check_results.json` and of each data file the verdict covers. A waived
outcome never blocks, so it leaves the verdict as it is; automatic promotion
refuses a build that has one. Their paths are relative to the build folder; neither the model nor the
schema checks that, so a reader that opens them must.

The `build` group's mode is the least strict of the modes its parts ran in:
`skip` when any of them was skipped, otherwise `report` when any only recorded,
otherwise `enforce`. `least_strict_check_group_mode` gives it. The report's model
doesn't read `check_results.json`, so it can't check that; the release contract
does, leaving out the promotion parts. The report's `release_candidate` is true
exactly when the release's deciding part ran as a release candidate and no part
is reduced: `report_release_candidate` gives it, and `RELEASE_CANDIDACY_PARTS`
names each release's deciding part (`national_release` for the two national
releases, `local` for the two local-area releases, and `source_enrichment` for
a source-enrichment build of the US national release or of the
reported-receipt donor release), keyed by the release and its release
manifest's `release_type`; `release_candidacy_part` looks it up. A skipped group's verdict is `failed`, so a reader that looks
only at the verdict never takes it as passed.

`microcosm.diagnostics.check_constants` holds the one definition of the five
outcome statuses, the four stage statuses, the two criticalities, the two
size-dependence classes, the three modes a group of checks can run in, and the
four detail keys the runner writes when a check could not measure. The two
models, the check runner, the check file parser, the release contract and the UK
Orrery gate summary import the ones they use from there.

`check_results_v1_json_schema()` and `verification_report_v1_json_schema()`
generate Draft 2020-12 JSON Schemas from the two models, for the emitter, the
collector, the dashboard and .py, which don't install this package. As for the
calibration diagnostics schemas, the models remain the authority: each
schema's description lists the rules they enforce that it doesn't express
(`CHECK_RESULTS_V1_JSON_SCHEMA_GAPS`,
`VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS`), and a test fails if a model
validator is added without being listed. The schemas are committed, and
shipped in the wheel, at

`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/check_results.v1.schema.json`

and

`packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/verification_report.v1.schema.json`.

After changing a model, regenerate both with
`uv run --no-sync python tools/generate_check_results_json_schemas.py`;
`--check` reports a stale file without writing, and `--out-dir` writes or
checks them in another directory. A test fails while a committed file differs
from freshly generated output. A fixture of each of the four releases' two
files is in `packages/microcosm-diagnostics/tests/fixtures/check_results/` and
`tests/fixtures/verification_report/`.
